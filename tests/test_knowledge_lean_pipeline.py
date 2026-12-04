"""无自由探索的生产请求、复核隔离与预算记账。"""

import copy
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import lean_pipeline as module


def material() -> dict[str, Any]:
    return {
        "entity_id": "BASH",
        "category": "cards",
        "name_zh": "痛击",
        "facts": {},
        "description": "",
        "notes": {},
        "evidence": [
            {
                "id": "e1",
                "path": "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards/ironclad/bash.rs",
                "start_line": 1,
                "end_line": 60,
                "code": "生产片段",
            }
        ],
        "check_catalog": [
            {
                "id": "b1",
                "description": "普通伤害",
                "spec": {
                    "id": "b1",
                    "template": "card_damage",
                    "scenario": {"deck": ["BASH"]},
                    "steps": [{"op": "play", "card": "BASH", "target": 0}],
                    "checks": [
                        {
                            "key": "damage",
                            "path": "enemy_hp",
                            "measure": "loss",
                            "expected": 8,
                        }
                    ],
                },
            }
        ],
    }


def draft() -> dict[str, Any]:
    return {
        "documents": [
            {
                "entity_id": "BASH",
                "summary": "伤害先结算。",
                "claims": [
                    {
                        "id": "1",
                        "text": "痛击先造成伤害，再施加易伤。",
                        "evidence_ids": ["e1"],
                        "check_ids": ["b1"],
                        "qa": {"question": "先伤害还是先易伤？", "answer": "先伤害。"},
                        "exam": {
                            "question": "如何结算？",
                            "options": {
                                "A": "先伤害后易伤",
                                "B": "反过来",
                                "C": "同时",
                                "D": "均不发生",
                            },
                            "answer": "A",
                        },
                    }
                ],
            }
        ]
    }


def review() -> dict[str, Any]:
    return {
        "documents": [
            {
                "entity_id": "BASH",
                "summary_verdict": "成立",
                "claims": [
                    {
                        "id": "1",
                        "verdict": "成立",
                        "reason": "有据。",
                        "qa_verdict": "成立",
                        "exam_verdict": "成立",
                        "check_verdict": "实证匹配",
                        "check_reason": "验证先后差异。",
                    }
                ],
            }
        ]
    }


@pytest.fixture
def packet(tmp_path):
    return module.load(module.prepare([material()], tmp_path)[0])


def test_prepare_native_version_no_tools_and_short_inputs(packet):
    c = packet["materials"][0]["check_catalog"][0]
    assert c["status"] == "passed"
    assert c["spec"]["scenario"]["game_version"] == "v0.111.0"
    for stage in ("draft", "review"):
        messages = module.prompt(packet, stage, draft())
        assert [m["role"] for m in messages] == ["system", "user"]
        assert module.check_input(messages) <= module.INPUT_BYTES
    assert "撰写者" not in module.prompt(packet, "review", draft())[0]["content"]


def test_input_bound_and_output_location():
    with pytest.raises(ValueError, match="49152"):
        module.check_input([{"role": "user", "content": "中" * 30000}])
    with pytest.raises(ValueError, match="生成物"):
        module.output_path(Path("local/no"))


def test_partial_check_support_is_explicit_review_only(packet):
    r = review()
    r["documents"][0]["claims"][0]["check_verdict"] = "仅复核"
    result = module.assemble(packet, draft(), r)
    assert result["documents"][0]["claims"][0]["verification"] == "仅复核"
    assert result["per_entity"][0]["verified"] == 0


@pytest.mark.parametrize("field", ["verdict", "qa_verdict", "exam_verdict"])
def test_any_rejection_cannot_enter_training(packet, field):
    r = review()
    r["documents"][0]["claims"][0][field] = "不成立"
    result = module.assemble(packet, draft(), r)
    assert not result["documents"]
    assert len(result["rejected"]) == 1


def test_failed_engine_cannot_be_downgraded_to_review_only(packet):
    packet["materials"][0]["check_catalog"][0]["execution"]["status"] = "failed"
    r = review()
    r["documents"][0]["claims"][0]["check_verdict"] = "仅复核"
    assert not module.assemble(packet, draft(), r)["documents"]


def test_unbound_source_or_duplicate_review_fails_closed(packet):
    invalid = copy.deepcopy(packet)
    invalid["materials"][0]["evidence"][0]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="源码已变更"):
        module.validate_draft(invalid, draft())
    r = review()
    r["documents"].append(copy.deepcopy(r["documents"][0]))
    with pytest.raises(ValueError, match="复核实体重复"):
        module.assemble(packet, draft(), r)


def test_dowsing_has_no_play_questions(packet):
    p, d = copy.deepcopy(packet), draft()
    p["materials"][0]["entity_id"] = d["documents"][0]["entity_id"] = "DOWSING"
    d["documents"][0]["claims"][0]["qa"]["question"] = "打出探寻后造成多少伤害？"
    with pytest.raises(ValueError, match="不可打出"):
        module.validate_draft(p, d)


def test_openai_cache_is_already_part_of_prompt_tokens():
    normalized = module.api_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 80},
        }
    )
    assert normalized["usage"] == {
        "input": 20,
        "output": 20,
        "cacheRead": 80,
        "cacheWrite": 0,
        "totalTokens": 120,
    }
    with pytest.raises(ValueError, match="真实usage"):
        module.api_usage(None)


def test_actual_batch_accounting_and_independent_sessions():
    rows = [
        {
            "entity_id": category,
            "category": category,
            "submitted": 1,
            "kept": 1,
            "verified": 1,
            "review_rejected": 0,
        }
        for category in module.COUNTS
    ]
    ledger = [
        {
            "stage": stage,
            "entity_ids": list(module.COUNTS),
            "model_calls": 1,
            "session_id": stage,
            "usage": {"totalTokens": 400, "cacheRead": 200},
        }
        for stage in ("draft", "review")
    ]
    report = module.measured_report([{"per_entity": rows}], ledger)
    assert report["total_tokens"] == 800
    assert report["projected_tokens"] == 214400
    assert report["full_hard_bound"] < 50_000_000
    ledger[1]["session_id"] = "draft"
    with pytest.raises(ValueError, match="独立请求"):
        module.measured_report([{"per_entity": rows}], ledger)


def test_changed_claim_requires_new_review(tmp_path, packet):
    directory = tmp_path / "delivery"
    path = directory / "batches/batch_000.json"
    module.dump(path, packet)
    module.dump(path.with_suffix(".draft.json"), draft())
    module.dump(path.with_suffix(".review.json"), review())
    module.dump(path.with_suffix(".draft_request.json"), module.prompt(packet, "draft"))
    module.dump(
        path.with_suffix(".review_request.json"),
        module.prompt(packet, "review", draft()),
    )
    changed = draft()
    changed["documents"][0]["claims"][0]["text"] = "被篡改的规则。"
    module.dump(path.with_suffix(".draft.json"), changed)
    with pytest.raises(ValueError, match="重新调用独立复核"):
        module.export(directory)
