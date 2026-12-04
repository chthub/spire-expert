"""隐藏机制合同回归：只用临时材料和mock，不联网、不运行模拟器。"""

from __future__ import annotations

import copy
import hashlib
import json
import socket
from typing import Any

import pytest

import datagen.knowledge.mechanism_contract as m


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("合同不得联网、执行模拟器或自行绑定检查")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(m.auto_checks, "run_check", forbidden)
    monkeypatch.setattr(m.lean, "run_check", forbidden)
    monkeypatch.setattr(m.auto_checks, "bind_checks", forbidden)


def claim(short_count=1, identity="timing") -> dict[str, Any]:
    variants = [
        {
            "question": "痛击的伤害会吃到它本次新施加的易伤吗？",
            "answer": "否",
            "answer_format": "short",
        },
        {
            "question": "痛击先造成伤害，还是先给目标施加易伤？",
            "answer": "先造成伤害，再施加易伤。",
            "answer_format": "natural",
        },
        {
            "question": "目标原先没有易伤，痛击基础伤害为8时这次扣多少生命？",
            "answer": "8×1=8，扣8点生命。",
            "answer_format": "natural",
        },
        {
            "question": "目标原先没有易伤，痛击会先给它上易伤再结算伤害吗？",
            "answer": "否" if short_count == 2 else "不会，先结算伤害。",
            "answer_format": "short" if short_count == 2 else "natural",
        },
        {
            "question": "为什么痛击不能用自己刚施加的易伤放大本次伤害？",
            "answer": "因为伤害结算早于易伤施加。",
            "answer_format": "natural",
        },
    ]
    return {
        "id": identity,
        "text": "痛击先造成伤害，再给目标施加易伤。",
        "evidence_ids": ["e1"],
        "check_ids": [],
        "check_specs": [],
        "qa": copy.deepcopy(variants[0]),
        "qa_variants": variants,
        "exam": {
            "question": "使用痛击时，哪一种事件顺序符合结算流程？",
            "options": {
                "A": "先扣生命，后施加易伤",
                "B": "先施加易伤，后扣生命",
                "C": "扣生命与施加易伤同时",
                "D": "只扣生命，不施加易伤",
            },
            "answer": "A",
        },
    }


def decision(identity="timing", **changes) -> dict[str, Any]:
    return {
        "id": identity,
        "verdict": "成立",
        "factual_verdict": "成立",
        "novelty_verdict": "隐藏机制",
        "qa_verdict": "成立",
        "qa_verdicts": [
            {"index": i, "verdict": "成立", "reason": f"第{i}条问答及格式正确。"}
            for i in range(5)
        ],
        "exam_verdict": "成立",
        "check_verdict": "仅源码",
        "check_reason": "源码支持先后顺序，未有引擎实证。",
        "error_kinds": [],
        "reason": "已审全部正文、隐藏性、五QA、选项真实性、唯一性与对称性。",
        **changes,
    }


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(m.lean, "ROOT", tmp_path)
    source = tmp_path / "source.rs"
    source.write_text("fn bash() { damage(8); vulnerable(2); }\n")
    material = {
        "entity_id": "BASH",
        "category": "cards",
        "name_zh": "痛击",
        "name_en": "Bash",
        "description": "造成8点伤害，施加2层易伤。",
        "facts": {},
        "notes": {},
        "short_answer_count": 1,
        "evidence": [
            {
                "id": "e1",
                "path": "source.rs",
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "code": source.read_text(),
                "start_line": 1,
                "end_line": 1,
            }
        ],
        "check_catalog": [],
        "scenario_hint": {"game_version": "v0.111.0", "deck": ["BASH"]},
    }
    packet = {
        "auto_checks": True,
        "materials": [material],
        "generated_checks": [],
        "game_version": "v0.111.0",
    }
    draft = {
        "documents": [
            {"entity_id": "BASH", "summary": "伤害先于易伤。", "claims": [claim()]}
        ]
    }
    review = {
        "documents": [
            {"entity_id": "BASH", "summary_verdict": "成立", "claims": [decision()]}
        ]
    }
    return packet, draft, review


def bind_mocked(bundle, monkeypatch, status="passed"):
    """模拟主调度在本模块外调用真实bind_checks，只有引擎执行mock。"""
    packet, draft, review = bundle
    c = draft["documents"][0]["claims"][0]
    c["check_ids"] = ["author.temporary.id"]
    c["check_specs"] = [
        {
            "template": "card_damage",
            "scenario": {"deck": ["BASH"]},
            "steps": [{"op": "play", "card": "BASH"}],
            "checks": [
                {"key": "damage", "path": "enemy_hp", "measure": "loss", "expected": 8}
            ],
        }
    ]
    # 不reload模块；只为模拟外部调度调用测试开始时保留的原函数。
    with monkeypatch.context() as local:
        local.setattr(
            m.auto_checks,
            "run_check",
            lambda spec: {"status": status, "observations": {"damage": 8}},
        )
        # 原函数由测试模块开始时保留，合同入口自身仍被禁止调用。
        ORIGINAL_BIND(packet, draft)
    return packet, draft, review


# 保存原函数仅供mock外部调度；测试夹具会禁止合同入口自行调用它。
ORIGINAL_BIND = m.auto_checks.bind_checks


def test_writer_five_variants_hidden_only_and_no_tools(bundle):
    packet, _, _ = bundle
    before = copy.deepcopy(packet)
    messages = m.writer_messages(packet)
    assert [row["role"] for row in messages] == ["system", "user"]
    assert all(set(row) == {"role", "content"} for row in messages)
    system = messages[0]["content"]
    for text in (
        "0—2",
        "0条完全允许",
        "禁止复述牌面",
        "short_answer_count",
        "30%",
        "计算类short只输出结果",
        "先写算式再给结果",
        "是非",
        "对比",
        "具体情境",
        "对称",
        "不复述",
        "模板不同",
    ):
        assert text in system
    body = json.loads(messages[1]["content"])
    schema = body["输出结构"]["documents"][0]["claims"][0]
    assert len(schema["qa_variants"]) == 5
    assert schema["qa"] == schema["qa_variants"][0]
    assert schema["check_specs"] == m.auto_checks.SCHEMA
    assert body["参数化检查说明"] == m.auto_checks.INSTRUCTIONS
    assert body["材料"][0]["short_answer_count"] == 1
    assert packet == before


def test_writer_and_independent_review_preserve_all_bilingual_descriptions(bundle):
    packet, draft, _ = bundle
    material = packet["materials"][0]
    descriptions = {
        "zhs": {
            "base": "造成8点伤害，施加2层易伤。",
            "upgraded": "造成10点伤害，施加3层易伤。",
        },
        "eng": {
            "base": "Deal 8 damage, then apply 2 Vulnerable.",
            "upgraded": "Deal 10 damage, then apply 3 Vulnerable.",
        },
    }
    material["descriptions"] = copy.deepcopy(descriptions)
    before = copy.deepcopy((packet, draft))
    for messages in (m.writer_messages(packet), m.review_messages(packet, draft)):
        sent = json.loads(messages[1]["content"])["材料"][0]
        assert sent["description"] == material["description"]
        assert sent["descriptions"] == descriptions
        assert "then" in sent["descriptions"]["eng"]["base"]
        assert "then" in sent["descriptions"]["eng"]["upgraded"]
    assert (packet, draft) == before


def test_review_fresh_complete_blind_and_pure(bundle, monkeypatch):
    packet, draft, _ = bind_mocked(bundle, monkeypatch)
    packet["writer_messages"] = "SECRET_WRITER_CONTEXT"
    packet["arm"] = "SECRET_AUTHOR"
    draft["documents"][0]["arm"] = "SECRET_AUTHOR"
    draft["documents"][0]["claims"][0]["prior_review"] = "SECRET_DECISION"
    before = copy.deepcopy((packet, draft))
    messages = m.review_messages(packet, draft)
    assert [row["role"] for row in messages] == ["system", "user"]
    assert "SECRET" not in json.dumps(messages)
    body = json.loads(messages[1]["content"])
    compact_check = body["实际执行结果"][0]
    original_check = packet["generated_checks"][0]
    for key in ("entity_id", "id", "status", "observations", "reason"):
        assert compact_check[key] == original_check[key]
    assert "execution" not in compact_check and "spec" not in compact_check
    assert (
        body["待审"]["documents"][0]["claims"][0]["qa_variants"]
        == draft["documents"][0]["claims"][0]["qa_variants"]
    )
    for term in (
        "fresh",
        "全部正文",
        "唯一性及可信度",
        "完整实证/部分实证/仅源码",
        "不自动重审",
    ):
        assert term in messages[0]["content"]
    assert len(body["输出结构"]["documents"][0]["claims"][0]["qa_verdicts"]) == 5
    assert (packet, draft) == before
    assert m.review_messages(packet, draft) == messages


def test_review_compacts_only_duplicate_configuration_preserving_engine_evidence(
    bundle, monkeypatch
):
    packet, draft, _ = bind_mocked(bundle, monkeypatch)
    generated = packet["generated_checks"][0]
    execution = generated["execution"]
    execution.update(
        source={"scenario": {"duplicated": "中" * 50000}, "engine_build": "本地保留"},
        trace=[
            {
                "step": 1,
                "requested": {"op": "play", "card": "BASH"},
                "legal_action": {"action": "play", "card_index": 0},
            }
        ],
        snapshot_count=2,
    )
    before = copy.deepcopy(packet)
    messages = m.review_messages(packet, draft)
    compact = json.loads(messages[1]["content"])["实际执行结果"][0]
    assert compact["observations"] == execution["observations"]
    assert compact["trace"] == execution["trace"] and compact["snapshot_count"] == 2
    assert all(
        key not in compact for key in ("source", "execution", "spec", "scenario")
    )
    assert m.lean.check_input(messages) <= 49152
    assert packet == before
    assert m.assemble(*bundle)["documents"][0]["claims"][0]["engine_results"] == [
        execution
    ]


def test_review_sequence_results_and_failures_preserved_without_duplicate_observations(
    bundle, monkeypatch
):
    packet, draft, _ = bind_mocked(bundle, monkeypatch)
    generated = packet["generated_checks"][0]
    sequences = [
        {
            "id": "first",
            "status": "passed",
            "observations": [{"actual": 8}],
            "trace": [{"step": 1}],
            "snapshot_count": 2,
        },
        {"id": "second", "status": "rejected", "reason": "真实非法步骤"},
    ]
    generated.update(status="rejected", observations=sequences, reason="顺序组失败")
    generated["execution"] = {
        "status": "rejected",
        "sequences": sequences,
        "same_initial_observation": True,
        "reason": "顺序组失败",
    }
    compact = json.loads(m.review_messages(packet, draft)[1]["content"])[
        "实际执行结果"
    ][0]
    assert compact["sequences"] == sequences
    assert (
        compact["same_initial_observation"] is True and compact["status"] == "rejected"
    )
    assert compact["reason"] == "顺序组失败" and "observations" not in compact
    assert not m.assemble(*bundle)["documents"]


def test_lean_validation_used_after_binding(bundle, monkeypatch):
    packet, draft, _ = bind_mocked(bundle, monkeypatch)
    real = m.lean.validate_draft
    calls = []

    def validate(p, d):
        assert p["generated_checks"]
        assert d["documents"][0]["claims"][0]["check_ids"] == ["bash.timing.0"]
        calls.append(True)
        return real(p, d)

    monkeypatch.setattr(m.lean, "validate_draft", validate)
    m.review_messages(packet, draft)
    m.assemble(*bundle)
    assert len(calls) >= 2


@pytest.mark.parametrize("short_count", [1, 2])
def test_exact_entity_quota_and_full_claim_roundtrip(bundle, short_count):
    packet, draft, review = bundle
    packet["materials"][0]["short_answer_count"] = short_count
    draft["documents"][0]["claims"] = [claim(short_count)]
    before = copy.deepcopy(bundle)
    m.review_messages(packet, draft)
    result = m.assemble(packet, draft, review)
    kept = result["documents"][0]["claims"][0]
    original = draft["documents"][0]["claims"][0]
    assert all(kept[key] == original[key] for key in m.CLAIM_FIELDS)
    assert kept["evidence"] == packet["materials"][0]["evidence"]
    assert kept["review"] == review["documents"][0]["claims"][0]
    assert kept["engine_results"] == [] and kept["verification"] == "仅源码"
    assert "summary" not in result["documents"][0]
    assert result["rejected"] == []
    assert result["per_entity"][0] == {
        "entity_id": "BASH",
        "name": "痛击",
        "category": "cards",
        "submitted": 1,
        "kept": 1,
        "verified": 0,
        "partial": 0,
        "source_only": 1,
        "error_kinds": {},
    }
    assert bundle == before


@pytest.mark.parametrize("bad", [None, 0, 3, True, 1.0, "1"])
def test_invalid_short_quota_is_packet_error(bundle, bad):
    packet, draft, review = bundle
    packet["materials"][0]["short_answer_count"] = bad
    for action in (
        lambda: m.writer_messages(packet),
        lambda: m.review_messages(packet, draft),
        lambda: m.assemble(packet, draft, review),
    ):
        with pytest.raises(ValueError, match="short_answer_count"):
            action()


def test_missing_short_quota_fails_closed(bundle):
    del bundle[0]["materials"][0]["short_answer_count"]
    with pytest.raises(ValueError, match="short_answer_count"):
        m.writer_messages(bundle[0])


def test_zero_claim_entity_still_returned_and_reviewed(bundle):
    packet, draft, review = bundle
    draft["documents"][0]["claims"] = []
    review["documents"][0]["claims"] = []
    assert (
        json.loads(m.review_messages(packet, draft)[1]["content"])["待审"]["documents"][
            0
        ]["claims"]
        == []
    )
    result = m.assemble(packet, draft, review)
    assert result["documents"] == result["rejected"] == []
    assert result["per_entity"][0]["submitted"] == result["per_entity"][0]["kept"] == 0


def test_two_entity_alternating_quota_30_percent(bundle):
    packet, draft, review = bundle
    other = copy.deepcopy(packet["materials"][0])
    other.update(entity_id="SURVIVOR", name_zh="幸存者", short_answer_count=2)
    packet["materials"].append(other)
    draft["documents"].append(
        {"entity_id": "SURVIVOR", "summary": "", "claims": [claim(2)]}
    )
    review["documents"].append(
        {"entity_id": "SURVIVOR", "summary_verdict": "成立", "claims": [decision()]}
    )
    result = m.assemble(packet, draft, review)
    qas = [
        q for d in result["documents"] for c in d["claims"] for q in c["qa_variants"]
    ]
    assert len(qas) == 10 and sum(q["answer_format"] == "short" for q in qas) == 3
    assert sum(r["submitted"] for r in result["per_entity"]) == 2


@pytest.mark.parametrize("field", m.CLAIM_FIELDS[1:])
def test_missing_claim_element_rejected_without_repair(bundle, field):
    packet, draft, review = bundle
    del draft["documents"][0]["claims"][0][field]
    before = copy.deepcopy(draft)
    result = m.assemble(packet, draft, review)
    assert not result["documents"]
    assert field in result["rejected"][0]["reason"]
    assert result["rejected"][0]["claim"] == before["documents"][0]["claims"][0]
    assert draft == before


@pytest.mark.parametrize(
    "bad",
    [
        "答案：否",
        "是否",
        "不是",
        "8点",
        "8×1=8",
        '{"answer":8}',
        "AB",
        "1/2",
        " 否",
        "否。",
        "",
    ],
)
def test_short_answer_must_be_bare_value(bundle, bad):
    packet, draft, review = bundle
    c = draft["documents"][0]["claims"][0]
    c["qa_variants"][0]["answer"] = bad
    c["qa"] = copy.deepcopy(c["qa_variants"][0])
    result = m.assemble(packet, draft, review)
    assert not result["documents"] and result["rejected"]


@pytest.mark.parametrize("answer", ["0", "-2", "2.5", "A", "b", "是", "否"])
def test_short_answer_allowed_values(bundle, answer):
    c = bundle[1]["documents"][0]["claims"][0]
    c["qa_variants"][0]["answer"] = answer
    c["qa"] = copy.deepcopy(c["qa_variants"][0])
    assert m.assemble(*bundle)["documents"]


@pytest.mark.parametrize(
    "issue",
    [
        "four",
        "six",
        "qa_mismatch",
        "duplicate",
        "format",
        "quota",
        "missing_answer",
        "extra_key",
        "empty_question",
    ],
)
def test_qa_contract_rejects_whole_candidate(bundle, issue):
    c = bundle[1]["documents"][0]["claims"][0]
    variants = c["qa_variants"]
    if issue == "four":
        variants.pop()
    elif issue == "six":
        variants.append(copy.deepcopy(variants[-1]))
    elif issue == "qa_mismatch":
        c["qa"]["answer"] = "是"
    elif issue == "duplicate":
        variants[4]["question"] = variants[1]["question"]
    elif issue == "format":
        variants[4]["answer_format"] = "json"
    elif issue == "quota":
        variants[4].update(answer_format="short", answer="是")
    elif issue == "missing_answer":
        del variants[4]["answer"]
    elif issue == "extra_key":
        variants[4]["comment"] = "多余"
    else:
        variants[4]["question"] = ""
    result = m.assemble(*bundle)
    assert not result["documents"] and len(result["rejected"]) == 1


@pytest.mark.parametrize(
    "issue", ["three", "duplicate", "no_answer", "empty_option", "same_train_stem"]
)
def test_exam_structural_failures_reject(bundle, issue):
    c = bundle[1]["documents"][0]["claims"][0]
    exam = c["exam"]
    if issue == "three":
        del exam["options"]["D"]
    elif issue == "duplicate":
        exam["options"]["D"] = exam["options"]["A"]
    elif issue == "no_answer":
        exam["answer"] = "AB"
    elif issue == "empty_option":
        exam["options"]["B"] = ""
    else:
        exam["question"] = c["qa_variants"][2]["question"]
    assert not m.assemble(*bundle)["documents"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("verdict", "不成立"),
        ("factual_verdict", "不成立"),
        ("factual_verdict", "无法判断"),
        ("novelty_verdict", "描述直接给出"),
        ("novelty_verdict", "无法判断"),
        ("qa_verdict", "不成立"),
        ("exam_verdict", "无法判断"),
        ("check_verdict", "实证匹配"),
        ("reason", ""),
        ("check_reason", ""),
        ("error_kinds", ["unsupported"]),
        ("error_kinds", ["novelty_error"]),
        ("error_kinds", ["made_up"]),
    ],
)
def test_each_independent_review_gate_is_required(bundle, field, value):
    bundle[2]["documents"][0]["claims"][0][field] = value
    result = m.assemble(*bundle)
    assert not result["documents"] and result["rejected"][0]["reason"]
    assert result["rejected"][0]["review"][field] == value


@pytest.mark.parametrize("index", range(5))
def test_all_five_qa_verdicts_gate_retention(bundle, index):
    bundle[2]["documents"][0]["claims"][0]["qa_verdicts"][index]["verdict"] = "不成立"
    result = m.assemble(*bundle)
    assert not result["documents"] and f"QA {index}" in result["rejected"][0]["reason"]


@pytest.mark.parametrize(
    "issue",
    ["missing", "short", "duplicate_index", "reordered", "no_reason", "boolean_index"],
)
def test_review_qa_entries_must_be_explicit_and_aligned(bundle, issue):
    r = bundle[2]["documents"][0]["claims"][0]
    if issue == "missing":
        del r["qa_verdicts"]
    elif issue == "short":
        r["qa_verdicts"].pop()
    elif issue == "duplicate_index":
        r["qa_verdicts"][4]["index"] = 0
    elif issue == "reordered":
        r["qa_verdicts"].reverse()
    elif issue == "boolean_index":
        r["qa_verdicts"][0]["index"] = False
    else:
        r["qa_verdicts"][3]["reason"] = ""
    assert not m.assemble(*bundle)["documents"]


@pytest.mark.parametrize(
    "level,verified,partial,source",
    [("完整实证", 1, 0, 0), ("部分实证", 0, 1, 0), ("仅源码", 0, 0, 1)],
)
def test_evidence_levels_and_engine_results(
    bundle, monkeypatch, level, verified, partial, source
):
    packet, draft, review = bind_mocked(bundle, monkeypatch)
    review["documents"][0]["claims"][0]["check_verdict"] = level
    result = m.assemble(packet, draft, review)
    c = result["documents"][0]["claims"][0]
    assert c["verification"] == level
    assert c["engine_results"] == [packet["generated_checks"][0]["execution"]]
    assert [
        result["per_entity"][0][k] for k in ("verified", "partial", "source_only")
    ] == [verified, partial, source]


@pytest.mark.parametrize(
    "status", ["failed", "rejected", "review_only", "unsupported", "unknown"]
)
@pytest.mark.parametrize("level", ["完整实证", "部分实证", "仅源码"])
def test_nonpassed_execution_never_downgraded(bundle, monkeypatch, status, level):
    packet, draft, review = bind_mocked(bundle, monkeypatch, status)
    review["documents"][0]["claims"][0]["check_verdict"] = level
    result = m.assemble(packet, draft, review)
    assert not result["documents"]
    rejected = result["rejected"][0]
    assert status in rejected["reason"]
    assert rejected["engine_results"][0]["status"] == status
    assert rejected["review"]["factual_verdict"] == "成立"
    assert result["per_entity"][0]["verified"] == 0


@pytest.mark.parametrize("level", ["完整实证", "部分实证"])
def test_no_results_cannot_be_claimed_as_engine_verified(bundle, level):
    bundle[2]["documents"][0]["claims"][0]["check_verdict"] = level
    assert not m.assemble(*bundle)["documents"]


@pytest.mark.parametrize(
    "issue",
    [
        "unbound",
        "spec_changed",
        "text_changed",
        "execution_missing",
        "top_status_changed",
        "reference_missing",
    ],
)
def test_bound_checks_cannot_be_replaced_or_forged(bundle, monkeypatch, issue):
    packet, draft, _ = bind_mocked(bundle, monkeypatch)
    c = draft["documents"][0]["claims"][0]
    generated = packet["generated_checks"][0]
    if issue == "unbound":
        packet["generated_checks"] = []
    elif issue == "spec_changed":
        c["check_specs"][0]["checks"][0]["expected"] = 999
    elif issue == "text_changed":
        c["text"] += "另一个事实。"
    elif issue == "execution_missing":
        del generated["execution"]
    elif issue == "top_status_changed":
        generated["status"] = "unsupported"
    else:
        c["check_ids"] = []
    assert not m.assemble(*bundle)["documents"]


@pytest.mark.parametrize("field", ["evidence_ids", "check_ids"])
def test_unknown_references_fail_in_review_and_reject_in_assemble(bundle, field):
    packet, draft, _ = bundle
    draft["documents"][0]["claims"][0][field] = ["invented"]
    with pytest.raises(ValueError):
        m.review_messages(packet, draft)
    result = m.assemble(*bundle)
    assert not result["documents"] and result["rejected"]


def test_source_hash_is_checked_even_when_zero_claims(bundle):
    packet, draft, review = bundle
    packet["materials"][0]["evidence"][0]["sha256"] = "stale"
    draft["documents"][0]["claims"] = review["documents"][0]["claims"] = []
    for action in (
        lambda: m.writer_messages(packet),
        lambda: m.review_messages(packet, draft),
        lambda: m.assemble(*bundle),
    ):
        with pytest.raises(ValueError, match="生产源码已变更"):
            action()


@pytest.mark.parametrize(
    "issue",
    [
        "missing_entity",
        "duplicate_entity",
        "unknown_entity",
        "missing_claim",
        "duplicate_claim",
        "unknown_claim",
        "no_summary_review",
    ],
)
def test_independent_review_must_cover_every_claim_exactly(bundle, issue):
    rows = bundle[2]["documents"]
    if issue == "missing_entity":
        rows.clear()
    elif issue == "duplicate_entity":
        rows.append(copy.deepcopy(rows[0]))
    elif issue == "unknown_entity":
        rows[0]["entity_id"] = "UNKNOWN"
    elif issue == "missing_claim":
        rows[0]["claims"].clear()
    elif issue == "duplicate_claim":
        rows[0]["claims"].append(copy.deepcopy(rows[0]["claims"][0]))
    elif issue == "unknown_claim":
        rows[0]["claims"][0]["id"] = "unknown"
    else:
        del rows[0]["summary_verdict"]
    with pytest.raises(ValueError):
        m.assemble(*bundle)


def test_bad_candidate_does_not_remove_good_sibling_and_errors_counted(bundle):
    packet, draft, review = bundle
    good = claim(identity="good")
    good["text"] = "痛击不会在伤害结算前移除目标已有易伤。"
    draft["documents"][0]["claims"].append(good)
    review["documents"][0]["claims"].append(decision("good"))
    bad = review["documents"][0]["claims"][0]
    bad.update(
        verdict="不成立",
        factual_verdict="不成立",
        error_kinds=["factual_error", "missing_condition"],
    )
    result = m.assemble(packet, draft, review)
    assert [c["id"] for c in result["documents"][0]["claims"]] == ["good"]
    assert len(result["rejected"]) == 1
    assert result["per_entity"][0]["submitted"] == 2
    assert result["per_entity"][0]["error_kinds"] == {
        "factual_error": 1,
        "missing_condition": 1,
    }
    assert result["rejected"][0]["review"] == bad


def test_more_than_two_claims_rejects_entity_without_silent_truncation(bundle):
    for i in range(2):
        bundle[1]["documents"][0]["claims"].append(claim(identity=f"extra{i}"))
        bundle[2]["documents"][0]["claims"].append(decision(f"extra{i}"))
    result = m.assemble(*bundle)
    assert not result["documents"] and len(result["rejected"]) == 3
    assert result["per_entity"][0]["submitted"] == 3


def test_dowsing_all_variants_checked_not_only_first(bundle):
    packet, draft, review = bundle
    packet["materials"][0]["entity_id"] = draft["documents"][0]["entity_id"] = review[
        "documents"
    ][0]["entity_id"] = "DOWSING"
    draft["documents"][0]["claims"][0]["qa_variants"][4]["question"] = (
        "打出探寻造成多少伤害？"
    )
    result = m.assemble(*bundle)
    assert not result["documents"] and "不可打出" in result["rejected"][0]["reason"]


def test_exact_duplicate_claims_keep_only_first(bundle):
    packet, draft, review = bundle
    draft["documents"][0]["claims"].append(claim(identity="later"))
    review["documents"][0]["claims"].append(decision("later"))
    body = json.loads(m.review_messages(packet, draft)[1]["content"])
    assert len(body["待审"]["documents"][0]["claims"]) == 2
    result = m.assemble(packet, draft, review)
    assert [c["id"] for c in result["documents"][0]["claims"]] == ["timing"]
    assert "duplicate" in result["rejected"][0]["reason"]


def test_semantic_duplicate_marked_by_reviewer_rejects_whole_later_claim(bundle):
    packet, draft, review = bundle
    later = claim(identity="later")
    later["text"] = "易伤要等痛击造成伤害以后才施加。"
    draft["documents"][0]["claims"].append(later)
    review["documents"][0]["claims"].append(
        decision("later", verdict="不成立", error_kinds=["duplicate"])
    )
    result = m.assemble(packet, draft, review)
    assert [c["id"] for c in result["documents"][0]["claims"]] == ["timing"]
    assert result["rejected"][0]["claim"] == later
    assert result["per_entity"][0]["error_kinds"] == {"duplicate": 1}


def test_novelty_and_duplicate_policy_for_all_categories(bundle):
    packet, draft, _ = bundle
    for messages in (m.writer_messages(packet), m.review_messages(packet, draft)):
        system = messages[0]["content"]
        for term in (
            "药水",
            "遗物",
            "卡牌",
            "敌人",
            "阶段边界",
            "死亡结算",
            "生命或伤害表",
            "模板",
            "表述",
        ):
            assert term in system
    review_system = m.review_messages(packet, draft)[0]["content"]
    assert "duplicate" in review_system and "字符串不等仍可能重复" in review_system


def test_same_fact_augmentation_and_reserved_exam_structure_are_explicit(bundle):
    packet, draft, _ = bundle
    for messages in (m.writer_messages(packet), m.review_messages(packet, draft)):
        system = messages[0]["content"]
        for rule in (
            "允许同一事实、同一条件的自然不同问法",
            "不要求五QA引入五条新规则",
            "仅前缀变化、逐字重复或纯同义词替换",
            "不能仅因事实、条件或答案相同判重复",
            "空手是否选牌与是否需要确认空选择",
            "共用实体、规则、数值或场景主题本身允许",
            "仅换数字再改成MCQ",
        ):
            assert rule in system
    writer = m.writer_messages(packet)[0]["content"]
    for rule in (
        "先为闭卷预留一种完整推理结构",
        "训练不占用该完整推理模板",
        "由结果反查满足条件的场景",
        "选择反例",
        "补全时间顺序",
        "若闭卷用条件反查，训练只用正向解释、是非、对比、具体情境",
    ):
        assert rule in writer
    reviewer = m.review_messages(packet, draft)[0]["content"]
    for rule in (
        "reason指出训练QA索引",
        "共享的完整推理结构及变量槽位",
        "给定哪些条件槽位",
        "目标槽位",
        "推理方向及步骤",
        "实际槽位对应",
        "不能只因共用实体、规则、数值、场景主题或选项含相同结论判重",
        "不能只凭题型名称判不同",
    ):
        assert rule in reviewer


def test_same_empty_hand_fact_natural_qa_augmentation_is_not_auto_rejected(bundle):
    packet, draft, review = bundle
    c = draft["documents"][0]["claims"][0]
    c["text"] = "空手触发弃牌时，弃牌分支自动结束，不需要提交空选择。"
    c["qa_variants"] = [
        {
            "question": "空手触发弃牌时还需要选牌吗？",
            "answer": "否",
            "answer_format": "short",
        },
        {
            "question": "为什么空手触发弃牌后不用继续操作？",
            "answer": "因为空手分支自动结束。",
            "answer_format": "natural",
        },
        {
            "question": "空手触发弃牌时，直接继续和等待确认空选择，实际走哪一种？",
            "answer": "直接继续，不等待确认空选择。",
            "answer_format": "natural",
        },
        {
            "question": "空手触发弃牌时是否需要确认一个空选择？",
            "answer": "不需要，空手分支自动结束。",
            "answer_format": "natural",
        },
        {
            "question": "此刻手里0张牌，触发弃牌后要怎么继续？",
            "answer": "无需操作，流程自动继续。",
            "answer_format": "natural",
        },
    ]
    c["qa"] = copy.deepcopy(c["qa_variants"][0])
    c["exam"] = {
        "question": "已观察到弃牌流程不等待选择就继续，哪一种已知场景能解释这个结果？",
        "options": {
            "A": "手中无牌，进入空手自动结束分支",
            "B": "手中有可选牌，正在等待确认分支",
            "C": "手中有多张牌，正在等待选择分支",
            "D": "手中有多张牌，正在等待取消分支",
        },
        "answer": "A",
    }
    r = review["documents"][0]["claims"][0]
    r["reason"] = (
        "五QA从是非、解释、对比和具体情境增强同一空手边界事实；exam由观察结果反查场景，训练均为正向。"
    )
    before = copy.deepcopy(bundle)
    body = json.loads(m.review_messages(packet, draft)[1]["content"])
    assert body["待审"]["documents"][0]["claims"][0]["qa_variants"] == c["qa_variants"]
    result = m.assemble(packet, draft, review)
    assert result["documents"][0]["claims"][0]["qa_variants"] == c["qa_variants"]
    assert result["rejected"] == [] and bundle == before


@pytest.mark.parametrize("mode", ["prefix", "synonym"])
def test_reviewer_flagged_cosmetic_qa_repetition_still_rejects_whole_claim(
    bundle, mode
):
    _, draft, review = bundle
    c = draft["documents"][0]["claims"][0]
    c["qa_variants"][4]["question"] = (
        "请问，" + c["qa_variants"][1]["question"]
        if mode == "prefix"
        else c["qa_variants"][1]["question"].replace("先造成伤害", "先导致伤害")
    )
    r = review["documents"][0]["claims"][0]
    reason = "QA 4与QA 1仅增加前缀或纯同义词替换，没有自然提问角度的变化。"
    r.update(
        verdict="不成立", qa_verdict="不成立", error_kinds=["qa_error"], reason=reason
    )
    r["qa_verdicts"][4].update(verdict="不成立", reason=reason)
    before = copy.deepcopy(bundle)
    result = m.assemble(*bundle)
    assert not result["documents"] and len(result["rejected"]) == 1
    assert result["rejected"][0]["review"]["factual_verdict"] == "成立"
    assert result["rejected"][0]["review"]["reason"] == reason
    assert result["rejected"][0]["claim"] == c and bundle == before


def test_reviewer_flagged_numeric_swap_mcq_template_still_rejects_without_fact_error(
    bundle,
):
    _, draft, review = bundle
    c = draft["documents"][0]["claims"][0]
    c["exam"] = {
        "question": "目标原先没有易伤，痛击基础伤害为10时这次扣多少生命？",
        "options": dict(zip("ABCD", ("10", "12", "15", "18"), strict=True)),
        "answer": "A",
    }
    r = review["documents"][0]["claims"][0]
    reason = (
        "与训练QA 2共享完整结构：给定[目标易伤状态s、基础伤害d]→求[本次扣血h]，"
        "同样先按已有状态计算伤害再施加易伤；s均为无易伤，d从8换10，目标槽位h不变，"
        "只增加四选一呈现，属于模板重叠。事实、唯一性及对称性成立。"
    )
    r.update(
        verdict="不成立",
        exam_verdict="不成立",
        error_kinds=["exam_error"],
        reason=reason,
    )
    before = copy.deepcopy(bundle)
    result = m.assemble(*bundle)
    assert not result["documents"] and len(result["rejected"]) == 1
    rejected = result["rejected"][0]
    assert rejected["review"]["reason"] == reason
    assert rejected["review"]["factual_verdict"] == "成立"
    assert rejected["error_kinds"] == ["exam_error"]
    assert result["per_entity"][0]["error_kinds"] == {"exam_error": 1}
    assert bundle == before


def test_reverse_exam_may_share_rule_numbers_and_scenario_with_forward_training(bundle):
    packet, draft, review = bundle
    c = draft["documents"][0]["claims"][0]
    c["exam"] = {
        "question": "基础伤害8的痛击实际扣血8且随后施加易伤，哪一种结算场景与此观察一致？",
        "options": {
            "A": "原先无易伤，先伤害后施加易伤",
            "B": "原先无易伤，先施加易伤后伤害",
            "C": "原先已有易伤，先伤害后施加易伤",
            "D": "原先已有易伤，先施加易伤后伤害",
        },
        "answer": "A",
    }
    review["documents"][0]["claims"][0]["reason"] = (
        "训练QA 2为给定状态s和基础伤害d求扣血h；exam给定d与观察h、状态变化，反查相符场景s及顺序。"
        "共用痛击、数值8和易伤主题，但完整推理方向与目标槽位不同。四项对称且唯一答案成立。"
    )
    m.review_messages(packet, draft)
    result = m.assemble(packet, draft, review)
    assert result["documents"] and result["rejected"] == []
    assert result["documents"][0]["claims"][0]["exam"] == c["exam"]


def test_writer_and_review_treat_visible_facts_as_card_face_information(bundle):
    packet, draft, _ = bundle
    packet["materials"][0]["facts"] = {
        "base": {"cost": 2, "type": "Skill", "flags": ["Exhaust"]},
        "upgraded": {"cost": 2, "type": "Skill", "flags": []},
    }
    for messages in (m.writer_messages(packet), m.review_messages(packet, draft)):
        system = messages[0]["content"]
        assert (
            "facts中的费用、类型、flags/关键词及升级前后这些可见值均属于牌面已直接给出的信息"
            in system
        )
        assert "RAINBOW升级移除消耗不能因description漏写而纳入" in system
        assert (
            json.loads(messages[1]["content"])["材料"][0]["facts"]
            == packet["materials"][0]["facts"]
        )
    assert (
        "此类候选的novelty_verdict应为描述直接给出并整条淘汰"
        in m.review_messages(packet, draft)[0]["content"]
    )


def test_summary_verdict_does_not_train_summary_or_change_claims(bundle):
    bundle[2]["documents"][0]["summary_verdict"] = "不成立"
    result = m.assemble(*bundle)
    assert result["documents"] and "summary" not in result["documents"][0]


def test_model_material_drops_only_validation_metadata_and_preserves_scope(bundle):
    packet, draft, _ = bundle
    material = packet["materials"][0]
    evidence = material["evidence"][0]
    evidence.update(
        code_sha256=hashlib.sha256(evidence["code"].encode()).hexdigest(),
        reconstruction={"cache": "缓存" * 50000},
        game_version="v0.111.0",
        parent_signature="fn on_play(state: &mut CombatState)",
        parent_scope="impl PlayCard",
        unit_kind="production_fragment",
    )
    material["notes"] = {
        "description_source": {"path": "cards.json", "sha256": "本地文件指纹"},
        "numeric_sources": [{"path": "numeric.json", "cache_sha256": "缓存指纹"}],
        "description_omissions": ["中文省略了先伤害后易伤的顺序"],
        "public_boundary": "仅本实体作用域，不能泛化",
    }
    before = copy.deepcopy((packet, draft))
    for messages in (m.writer_messages(packet), m.review_messages(packet, draft)):
        sent = json.loads(messages[1]["content"])["材料"][0]
        assert sent["evidence"] == [
            {k: evidence[k] for k in m.EVIDENCE_FIELDS if k in evidence}
        ]
        assert sent["evidence"][0]["code"] == evidence["code"]
        assert sent["evidence"][0]["parent_signature"] == evidence["parent_signature"]
        assert sent["notes"]["description_source"] == {"path": "cards.json"}
        assert sent["notes"]["numeric_sources"] == [{"path": "numeric.json"}]
        assert (
            sent["notes"]["description_omissions"]
            == material["notes"]["description_omissions"]
        )
        assert sent["notes"]["public_boundary"] == material["notes"]["public_boundary"]
    assert (packet, draft) == before
    assert (
        m.assemble(*bundle)["documents"][0]["claims"][0]["evidence"]
        == material["evidence"]
    )
    evidence["sha256"] = "本地仍需验证"
    with pytest.raises(ValueError, match="生产源码已变更"):
        m.review_messages(packet, draft)


def test_review_input_budget_is_separate_from_writer_and_exactly_measured(bundle):
    packet, draft, _ = bundle
    # 同一份完整源码：writer超过原预留时拒绝，独审在单独预留内可继续。
    material = packet["materials"][0]
    source = m.lean.ROOT / material["evidence"][0]["path"]
    source.write_text("// " + "中" * 16000 + "\\n")
    evidence = material["evidence"][0]
    evidence.update(
        code=source.read_text(), sha256=hashlib.sha256(source.read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="49152"):
        m.writer_messages(packet)
    messages = m.review_messages(packet, draft)
    bound = m.check_review_input(messages)
    assert 49152 < bound <= 65536
    assert bound == len(m.lean.compact(messages).encode("utf-8")) + 1024
    assert (
        json.loads(messages[1]["content"])["材料"][0]["evidence"][0]["code"]
        == source.read_text()
    )
    with pytest.raises(ValueError, match="49152"):
        m.lean.check_input(messages)


def test_review_input_helper_refuses_over_budget_without_mutation():
    messages = [{"role": "user", "content": "中" * 23000}]
    before = copy.deepcopy(messages)
    with pytest.raises(ValueError, match="65536.*禁止截断证据"):
        m.check_review_input(messages)
    assert messages == before


def test_request_bound_is_not_bypassed_by_truncating_evidence(bundle):
    packet, draft, _ = bundle
    packet["materials"][0]["evidence"][0]["code"] = "中" * 50000
    for action in (
        lambda: m.writer_messages(packet),
        lambda: m.review_messages(packet, draft),
    ):
        with pytest.raises(ValueError, match="禁止截断证据"):
            action()
