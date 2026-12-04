"""全量机制调度的冻结、试跑外推、独立审阅和失败关闭；不请求服务。"""

import pytest

from datagen.knowledge import full_mechanism as m


def test_output_guard_and_frozen_snapshot(tmp_path):
    with pytest.raises(ValueError, match="full_mechanism"):
        m.guard_output(tmp_path)
    assert m.guard_output(m.OUTPUT / "pilot") == m.OUTPUT / "pilot"
    path = tmp_path / "frozen.json"
    m.freeze(path, {"a": 1})
    m.freeze(path, {"a": 1})
    with pytest.raises(ValueError, match="不同内容"):
        m.freeze(path, {"a": 2})


def test_batches_split_before_request_limit_without_truncation(monkeypatch):
    from datagen.knowledge import mechanism_contract as contract

    def writer(packet):
        if len(packet["materials"]) > 2:
            raise ValueError("请求超过49152字节输入预留")
        return [
            {"role": "system", "content": "固定"},
            {"role": "user", "content": "完整证据"},
        ]

    monkeypatch.setattr(contract, "writer_messages", writer)
    materials = [{"entity_id": str(i)} for i in range(5)]
    assert [[r["entity_id"] for r in batch] for batch in m.batches(materials)] == [
        ["0", "1"],
        ["2", "3"],
        ["4"],
    ]


def test_projection_allocates_writer_and_review_usage_by_entity(tmp_path):
    rows, materials, groups = [], [], []
    for category, count in m.PILOT_COUNTS.items():
        ids = [f"{category.upper()}_{i}" for i in range(count)]
        groups.append(
            [{"category": category, "entity_id": entity_id} for entity_id in ids]
        )
        for entity_id in ids:
            rows.append(
                {
                    "entity_id": entity_id,
                    "category": category,
                    "submitted": 1,
                    "kept": 1,
                }
            )
            materials.append({"entity_id": entity_id, "category": category})
    m.lean.dump(tmp_path / "pilot/group/result.json", {"per_entity": rows})
    m.lean.dump(tmp_path / "materials.json", materials)
    m.lean.dump(tmp_path / "pilot/batches.json", groups)
    for i, ids in enumerate(groups):
        m.lean.dump(
            tmp_path / f"rpc/pilot_{i:04d}.writer.receipt.json",
            {
                "request_id": f"pilot_{i:04d}.writer",
                "usage": {"totalTokens": 100 * len(ids)},
            },
        )
        for entity in ids:
            entity_id = entity["entity_id"]
            m.lean.dump(
                tmp_path / f"rpc/{entity_id}.receipt.json",
                {
                    "request_id": f"pilot_{i:04d}.review.{entity_id.lower()}",
                    "usage": {"totalTokens": 200},
                },
            )
    # An actual smoke bill is counted but is not extrapolated once per entity.
    m.lean.dump(
        tmp_path / "smoke/smoke.receipt.json",
        {"request_id": "smoke", "usage": {"totalTokens": 10}},
    )
    result = m.summarize_phase(tmp_path, "pilot")
    assert result["entities_completed"] == 50
    assert result["pilot_tokens"] == 15000
    assert result["all_actual_tokens_so_far"] == 15010
    assert result["projected_total_tokens"] == 300 * 1073
    assert result["projected_with_20pct_reserve"] == 300 * 1073 * 1.2
    assert all(
        row["mean_tokens_per_entity"] == 300 for row in result["categories"].values()
    )


def test_full_run_requires_pilot_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "OUTPUT", tmp_path)
    m.lean.dump(tmp_path / "materials.json", [])
    m.lean.dump(tmp_path / "plan.json", {"materials_sha256": m.sha([])})
    m.lean.dump(
        tmp_path / "pilot_projection.json",
        {"entities_completed": 50, "projected_with_20pct_reserve": m.BUDGET + 1},
    )
    with pytest.raises(ValueError, match="1亿"):
        m.run("remaining", tmp_path)


def test_partial_delivery_never_claims_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "OUTPUT", tmp_path)
    with pytest.raises(ValueError, match="1073"):
        m.export(tmp_path)
    assert not (tmp_path / "data_card.json").exists()


def test_receipts_include_failed_paid_calls(tmp_path):
    m.lean.dump(
        tmp_path / "rpc/a.receipt.json",
        {"status": "success", "usage": {"totalTokens": 123}},
    )
    m.lean.dump(
        tmp_path / "rpc/b.receipt.json",
        {"status": "failed", "usage": {"totalTokens": 45}},
    )
    assert m.usage_total(tmp_path) == 168
    assert len(m.receipts(tmp_path)) == 2


def test_unknown_usage_stops_instead_of_counting_zero(tmp_path):
    m.lean.dump(
        tmp_path / "bad.receipt.json",
        {"status": "failed", "usage": {"totalTokens": None}},
    )
    with pytest.raises(ValueError, match="真实usage"):
        m.usage_total(tmp_path)


def test_unsettled_started_blocks_new_work(tmp_path):
    marker = tmp_path / "rpc/pending/started.json"
    m.lean.dump(marker, {"request_id": "pending"})
    with pytest.raises(ValueError, match="未结算"):
        m.assert_settled(tmp_path)
    m.lean.dump(marker.parent / "pending.receipt.json", {"status": "failed"})
    m.assert_settled(tmp_path)


def test_export_rejects_unknown_usage_components_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "OUTPUT", tmp_path)
    m.lean.dump(
        tmp_path / "partial.receipt.json",
        {
            "usage": {
                "input": None,
                "output": 1,
                "cacheRead": 0,
                "cacheWrite": 0,
                "totalTokens": 1,
            }
        },
    )
    with pytest.raises(ValueError, match="分项未知"):
        m.export(tmp_path)
    assert not (tmp_path / "qa.jsonl").exists()


def test_excluded_pilot_is_never_published(tmp_path):
    assert m.published_phases(tmp_path) == ("pilot", "remaining")
    m.lean.dump(tmp_path / "pilot_excluded.json", {"training_eligible": False})
    assert m.published_phases(tmp_path) == ("remaining",)


def test_formal_round_rewrites_all_entities_after_pilot_exclusion(
    tmp_path, monkeypatch
):
    from datagen.knowledge import mechanism_materials

    counts = dict.fromkeys(m.COUNTS, 1)
    rows = [
        {"category": category, "entity_id": category.upper(), "evidence": []}
        for category in counts
    ]
    monkeypatch.setattr(m, "OUTPUT", tmp_path)
    monkeypatch.setattr(m, "COUNTS", counts)
    monkeypatch.setattr(m, "PILOT_COUNTS", counts)
    monkeypatch.setattr(mechanism_materials, "prepare_materials", lambda: rows)
    m.lean.dump(tmp_path / "pilot_excluded.json", {"training_eligible": False})
    plan = m.prepare(tmp_path)
    assert plan["pilot_training_eligible"] is False
    assert len(plan["remaining_entities"]) == 4
    assert len(plan["pilot_entities"]) == 4


def test_batch_native_binding_precedes_independent_review(tmp_path, monkeypatch):
    from datagen.knowledge import mechanism_contract as contract

    materials = [{"entity_id": "A"}, {"entity_id": "B"}]
    raw = {"documents": [{"entity_id": key, "claims": []} for key in ("A", "B")]}
    calls = []
    monkeypatch.setattr(
        contract,
        "writer_messages",
        lambda packet: [{"role": "user", "content": "draft"}],
    )
    monkeypatch.setattr(
        m,
        "call",
        lambda messages, directory, request_id: (
            calls.append(request_id)
            or (raw if request_id.endswith("writer") else {"reviewed": True})
        ),
    )

    def bind(packet, draft):
        packet["generated_checks"] = [{"entity_id": "A", "id": "native"}]

    def validate(packet, draft):
        assert packet["generated_checks"][0]["id"] == "native"

    def review_messages(packet, draft):
        assert len(packet["materials"]) == 1
        assert len(draft["documents"]) == 1
        return [
            {"role": "system", "content": "独立审稿"},
            {"role": "user", "content": "固定材料及待审"},
        ]

    def assemble(packet, draft, review):
        assert review == {"reviewed": True}
        entity_id = packet["materials"][0]["entity_id"]
        return {
            "documents": [],
            "rejected": [],
            "per_entity": [{"entity_id": entity_id, "kept": 0}],
        }

    monkeypatch.setattr(m, "bind_checks", bind)
    monkeypatch.setattr(m.lean, "validate_draft", validate)
    monkeypatch.setattr(contract, "review_messages", review_messages)
    monkeypatch.setattr(contract, "assemble", assemble)
    result = m.process_batch(materials, "pilot", 0, tmp_path)
    assert len(result["per_entity"]) == 2
    assert calls == ["pilot_0000.writer", "pilot_0000.review.a", "pilot_0000.review.b"]
    m.process_batch(materials, "pilot", 0, tmp_path)
    assert len(calls) == 3


@pytest.mark.parametrize(
    "reason", ["断言引用未提供的证据", "exam选项重复，无法有唯一答案"]
)
def test_invalid_candidate_is_dropped_without_repairing_or_dropping_siblings(
    monkeypatch, reason
):
    from datagen.knowledge import mechanism_contract as contract

    packet = {"materials": [{"entity_id": "A"}]}
    draft = {
        "documents": [
            {
                "entity_id": "A",
                "claims": [
                    {"id": "bad", "text": "原始坏稿"},
                    {"id": "good", "text": "原始好稿"},
                ],
            }
        ]
    }
    monkeypatch.setattr(m.lean, "validate_draft", lambda packet, draft: None)
    monkeypatch.setattr(
        contract,
        "_candidate_errors",
        lambda packet, draft, doc, claim, material: (
            [reason] if claim["id"] == "bad" else []
        ),
    )
    clean, rejected = m.filter_structural(packet, draft)
    assert [row["id"] for row in clean["documents"][0]["claims"]] == ["good"]
    assert len(draft["documents"][0]["claims"]) == 2
    assert rejected[0]["claim"] == draft["documents"][0]["claims"][0]
    assert rejected[0]["prevalidation_rejected"] is True
    result = {
        "documents": [],
        "rejected": [],
        "per_entity": [{"entity_id": "A", "submitted": 1, "kept": 1}],
    }
    result = m.add_structural_rejections(result, "A", rejected)
    assert result["per_entity"][0]["submitted"] == 2
    assert result["per_entity"][0]["kept"] == 1
    assert len(result["rejected"]) == 1
