"""讲解数据的证据、独立复核、实证门禁与真实usage统计。"""

import copy
import json
from typing import Any

import pytest

from datagen.knowledge import explanations as module


def fixture_document() -> dict[str, Any]:
    path = "third_party/spire-mentor/sts2-rs/crates/sts2-core/src/energy_cost.rs"
    lines = (module.ROOT / path).read_text().splitlines()
    quote = "pub const MAX_COST_MODS: usize = 8;"
    line = lines.index(quote) + 1
    return {
        "entity_id": "FIXTURE",
        "category": "cards",
        "title": "测试牌",
        "summary": "测试规则成立。",
        "claims": [
            {
                "id": "fixture_rule",
                "text": "测试规则成立。",
                "evidence": [
                    {"path": path, "start_line": line, "end_line": line, "quote": quote}
                ],
                "train_qa": [
                    {"question": "测试规则怎样？", "answer": "测试规则成立。"}
                ],
                "exam": {
                    "question": "哪个结论符合测试规则？",
                    "choices": {
                        "A": "成立",
                        "B": "不成立",
                        "C": "另一个结论",
                        "D": "第四个结论",
                    },
                    "answer": "A",
                },
                "engine_check": "fixture_check",
            }
        ],
    }


def decisions_for(documents):
    return [
        {
            "id": r["id"],
            "fingerprint": r["fingerprint"],
            "entity_id": r["entity_id"],
            "kind": r["kind"],
            "verdict": "成立",
            "reason": "单元测试固定复核记录，不用于真实讲解。",
        }
        for r in module.review_items(documents)
    ]


def checks():
    return {
        "fixture_check": {
            "passed": True,
            "observed": 1,
            "expected": 1,
            "game_version": "v0.111.0",
            "fixture": "unit_test",
        }
    }


def test_source_comment_cannot_support_assertion():
    evidence = fixture_document()["claims"][0]["evidence"]
    proof = evidence[0]
    proof.update(start_line=1, end_line=1, quote="A card's energy cost")
    with pytest.raises(ValueError, match="生产代码"):
        module.checked_evidence(evidence)


def test_missing_evidence_wrong_path_wrong_line_or_quote_fails():
    with pytest.raises(ValueError, match="没有源码证据"):
        module.checked_evidence([])
    evidence = fixture_document()["claims"][0]["evidence"]
    for changes in (
        {"path": "AGENTS.md"},
        {"start_line": 0},
        {"quote": "unrelated_production_code"},
    ):
        modified = [{**evidence[0], **changes}]
        with pytest.raises(ValueError):
            module.checked_evidence(modified)


def test_review_binds_all_answers_and_exact_source_content():
    documents = [fixture_document()]
    items = module.review_items(documents)
    assert {r["kind"] for r in items} == {"summary", "claim", "qa", "exam"}
    assert all(r["fingerprint"] and r["evidence"] for r in items)
    approved = decisions_for(documents)
    changed = copy.deepcopy(documents)
    changed[0]["claims"][0]["train_qa"][0]["answer"] = "改写后待复核。"
    with pytest.raises(ValueError, match="尚未获得"):
        module.assemble(changed, approved, checks())


def test_unreviewed_rejected_and_failed_runtime_cannot_enter_training():
    documents = [fixture_document()]
    approved = decisions_for(documents)
    with pytest.raises(ValueError, match="尚未获得"):
        module.assemble(documents, [], checks())
    rejected = copy.deepcopy(approved)
    next(r for r in rejected if r["kind"] == "claim")["verdict"] = "不成立"
    with pytest.raises(ValueError, match="没有通过复核"):
        module.assemble(documents, rejected, checks())
    insufficient = copy.deepcopy(approved)
    next(r for r in insufficient if r["kind"] == "claim")["verdict"] = "代码不足以判断"
    with pytest.raises(ValueError, match="没有通过复核"):
        module.assemble(documents, insufficient, checks())
    failed = checks()
    failed["fixture_check"]["passed"] = False
    with pytest.raises(ValueError, match="没有通过复核"):
        module.assemble(documents, approved, failed)


def test_conflicting_verdict_or_statement_misbinding_fails_closed():
    documents = [fixture_document()]
    approved = decisions_for(documents)
    conflict = copy.deepcopy(next(r for r in approved if r["kind"] == "claim"))
    conflict["verdict"] = "不成立"
    with pytest.raises(ValueError, match="冲突复核"):
        module.assemble(documents, approved + [conflict], checks())
    mismatch = copy.deepcopy(approved)
    mismatch[0]["statement"] = "错绑了另一版原文。"
    with pytest.raises(ValueError, match="原文与指纹不对应"):
        module.assemble(documents, mismatch, checks())


def test_rejected_derived_question_excludes_rule():
    documents = [fixture_document()]
    approved = decisions_for(documents)
    next(r for r in approved if r["kind"] == "exam")["verdict"] = "不成立"
    with pytest.raises(ValueError, match="没有通过复核"):
        module.assemble(documents, approved, checks())


def test_summary_falls_back_only_to_approved_claim():
    documents = [fixture_document()]
    approved = decisions_for(documents)
    next(r for r in approved if r["kind"] == "summary")["verdict"] = "不成立"
    result = module.assemble(documents, approved, checks())
    document = result["documents"][0]
    assert document["metadata"]["summary_origin"] == "fixture_rule"
    assert document["text"].count("测试规则成立。") == 2


def test_training_text_has_no_provenance_and_exam_stays_four_options():
    documents = [fixture_document()]
    result = module.assemble(documents, decisions_for(documents), checks())
    doc, qa, exam = result["documents"][0], result["qa"][0], result["exam"][0]
    assert doc["loss_mode"] == "full_text" and qa["loss_mode"] == "completion_only"
    assert "source_sha256" not in doc["text"] and "energy_cost.rs" not in doc["text"]
    assert "source_sha256" not in qa["completion"][0]["content"]
    assert len(exam["choices"]) == 4
    assert exam["choices"][exam["answer"]] == "成立"
    assert qa["metadata"]["engine_result"]["passed"]
    assert result["per_entity"][0]["review_submitted_claims"] == 1
    from datagen.knowledge import MECHANISM_EXAM_SYSTEM, MECHANISM_QA_SYSTEM
    from eval.knowledge_exam import build_messages

    assert qa["prompt"][0]["content"] == MECHANISM_QA_SYSTEM
    assert build_messages(exam)[0]["content"] == MECHANISM_EXAM_SYSTEM
    items = {item["kind"]: item for item in module.review_items(documents)}
    assert items["qa"]["system_prompt"] == qa["prompt"][0]["content"]
    assert items["exam"]["system_prompt"] == build_messages(exam)[0]["content"]


def test_changed_question_system_requires_new_independent_review(monkeypatch):
    documents = [fixture_document()]
    approved = decisions_for(documents)
    monkeypatch.setattr(module, "MECHANISM_QA_SYSTEM", "实际提示变更后重新复核。")
    with pytest.raises(ValueError, match="尚未获得"):
        module.assemble(documents, approved, checks())


def test_rejection_history_is_counted_after_rewrite():
    documents = [fixture_document()]
    previous = {
        "id": "fixture_rule",
        "fingerprint": "old-fingerprint",
        "entity_id": "FIXTURE",
        "kind": "claim",
        "verdict": "不成立",
        "reason": "前次版本有反例。",
    }
    result = module.assemble(documents, [previous] + decisions_for(documents), checks())
    stats = result["per_entity"][0]
    assert stats["review_submitted_claims"] == 2
    assert stats["review_rejected_claims"] == 1


def test_actual_session_usage_includes_cached_tokens_without_double_counting_reasoning(
    tmp_path,
):
    path = tmp_path / "session.jsonl"
    rows = [
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "provider": "fixture",
                "model": "model",
                "usage": {
                    "input": 10,
                    "output": 6,
                    "cacheRead": 20,
                    "reasoning": 3,
                    "totalTokens": 36,
                },
            },
        }
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    result = module.session_usage(path)
    assert result["usage"]["totalTokens"] == 36
    assert result["usage"]["reasoning"] == 3
    assert result["model_calls"] == 1
    assert result["session_sha256"]
    path.write_text("{}")
    with pytest.raises(ValueError, match="实际模型usage"):
        module.session_usage(path)


def test_usage_budget_requires_separate_sessions_and_both_stages():
    documents = [
        {"entity_id": category, "category": category}
        for category in ("cards", "relics", "potions", "monsters", "engine")
    ]
    ids = [d["entity_id"] for d in documents]
    usage = {"totalTokens": 100, "input": 60, "output": 10, "cacheRead": 30}
    manifest = [
        {"stage": stage, "entity_ids": ids, "usage": usage, "session_id": stage}
        for stage in ("draft", "review")
    ]
    budget = module.model_budget(documents, manifest)
    assert budget["per_entity"]["cards"]["total"] == 40
    assert budget["projected_entity_tokens"] == 1072 * 40
    invalid = copy.deepcopy(manifest)
    invalid[1]["session_id"] = "draft"
    with pytest.raises(ValueError, match="不同的实际会话"):
        module.model_budget(documents, invalid)
    with pytest.raises(ValueError, match="缺少写作或独立复核"):
        module.model_budget(documents, manifest[:1])


def test_production_explanations_if_generated():
    directory = module.PREVIEW
    report_path = directory / "explanation_report.json"
    if not report_path.exists():
        return
    report = json.loads(report_path.read_text())
    assert len(report["per_entity"]) == 23
    assert report["entity_assertions"] > 0
    assert report["engine_verified"]["denominator"] == report["entity_assertions"]
    rows = [
        json.loads(line)
        for line in (directory / "explanations.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 23
    assert sum(r["metadata"]["category"] == "engine" for r in rows) == 3
    for row in rows:
        for claim in row["metadata"]["claims"]:
            assert claim["review"]["verdict"] == "成立"
            assert claim["evidence"]
            if claim["engine_check"]:
                assert claim["engine_result"]["passed"]
    assert report["model_budget"]["projected_entity_tokens"] > 0
