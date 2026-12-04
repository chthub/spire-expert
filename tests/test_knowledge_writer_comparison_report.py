"""撰写对照的离线报告：严格账本、否决分母与原子覆盖。"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from datagen.knowledge.writer_comparison_report import build_report, render_markdown


def usage() -> dict[str, int]:
    return {
        "input": 10,
        "output": 20,
        "cacheRead": 30,
        "cacheWrite": 40,
        "totalTokens": 100,
    }


def claim(identity: str, kind: str = "full") -> dict[str, Any]:
    return {
        "id": identity,
        "global_id": identity,
        "text": "先造成伤害，再施加易伤。",
        "evidence_ids": ["src1"],
        "evidence": [{"id": "src1", "path": "bash.rs", "start_line": 10}],
        "check_ids": ["case1"] if kind != "none" else [],
        "engine_results": [{"status": "passed"}] if kind != "none" else [],
        "verification": "引擎实证" if kind == "full" else "仅复核",
        "review": {
            "verdict": "成立",
            "qa_verdict": "成立",
            "exam_verdict": "成立",
            "check_verdict": "实证匹配" if kind == "full" else "仅复核",
        },
    }


def entry(stage: str, arm: str, identity: str) -> dict[str, Any]:
    return {
        "stage": stage,
        "arm": arm,
        "request_id": identity,
        "entity_ids": ["BASH"],
        "usage": usage(),
    }


def group(identity: str, gpt: list[str], qwen: list[str]) -> dict[str, Any]:
    return {
        "id": identity,
        "entity_id": "BASH",
        "rule_text": identity,
        "gpt_claim_ids": gpt,
        "qwen_claim_ids": qwen,
        "atomic": True,
        "relation": "equivalent",
    }


@pytest.fixture
def data() -> dict[str, Any]:
    arms = {}
    for name in ("gpt", "qwen27b"):
        arms[name] = {
            "raw_candidates": 1,
            "exact_unique_candidates": 1,
            "constraint_rejected": [],
            "results": [
                {
                    "documents": [{"entity_id": "BASH", "claims": [claim(name)]}],
                    "rejected": [],
                    "per_entity": [
                        {
                            "entity_id": "BASH",
                            "submitted": 1,
                            "kept": 1,
                            "review_rejected": 0,
                        }
                    ],
                }
            ],
            "writer_usage": [entry("write", name, f"{name}-write")],
        }
    arms["qwen27b"]["local_stats"] = {
        "wall_seconds": 2.0,
        "request_latency_seconds": [1.5, 1.5, 1.5],
        "requests": 3,
        "samples": 3,
        "thinking": False,
    }
    return {
        "arms": arms,
        "gpt_ledger": [
            entry("write", "gpt", "gpt-write"),
            entry("review", "gpt", "gpt-review"),
            entry("review", "qwen27b", "qwen-review"),
            entry("semantic_match", "shared", "fresh-match"),
        ],
        "coverage_groups": [group("damage-before-vulnerable", ["gpt"], ["qwen27b"])],
        "coverage_note": "新鲜独立匹配；只比较当前已通过候选。",
    }


def test_true_cache_totals_local_and_engineering_separate(data):
    data["engineering_ledger"] = [entry("engineering", "shared", "dev")]
    report = build_report(data)
    costs = report["costs"]
    assert costs["actual_gpt_usage"] == {
        "input": 40,
        "output": 80,
        "cacheRead": 120,
        "cacheWrite": 160,
        "totalTokens": 400,
    }
    assert costs["local_writer_usage"]["totalTokens"] == 100
    assert costs["engineering"]["usage"]["totalTokens"] == 100
    assert costs["production"]["gpt"]["gpt_usage"]["totalTokens"] == 200
    assert costs["production"]["qwen27b"]["gpt_usage"]["totalTokens"] == 100
    assert costs["production"]["gpt"]["gpt_tokens_per_retained_rule"]["value"] == 200
    assert report["local_stats"]["wall_seconds"] == 2
    assert costs["actual_gpt_cost_usd"] is None
    assert report["sample_entities"] == 1
    assert "未执行全量" in report["scope"]
    assert "原文" in render_markdown(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("field", ["qa_verdict", "exam_verdict"])
def test_qa_and_exam_errors_count_as_rejected_even_if_claim_verdict_passes(data, field):
    arm = data["arms"]["gpt"]
    arm["raw_candidates"] = arm["exact_unique_candidates"] = 2
    result = arm["results"][0]
    bad = claim("bad")
    bad["review"][field] = "不成立"
    result["rejected"] = [{"entity_id": "BASH", "claim": bad, "review": bad["review"]}]
    result["per_entity"][0]["submitted"] = 2
    # assemble的review_rejected仍是0，报告从完整rejected列表取数。
    report = build_report(data)
    row = report["arms"]["gpt"]
    assert row["gpt_review_passed"] == 1
    assert row["gpt_review_rejected"] == 1
    assert row["review_rejection_rate"]["value"] == 0.5
    assert row["engine_excluded_after_review"] == 0
    assert row["rejected_count"] == 1
    assert row["rejection_rate"] == {
        "numerator": 1,
        "denominator": 2,
        "value": 0.5,
        "note": None,
    }


def test_gpt_review_passed_but_engine_failed_remains_finally_excluded(data):
    arm = data["arms"]["qwen27b"]
    arm.update(raw_candidates=2, exact_unique_candidates=2)
    result = arm["results"][0]
    result["per_entity"][0]["submitted"] = 2
    bad = claim("c003")
    bad.pop("engine_results")
    bad.pop("verification")
    bad["check_specs"] = [{"checks": [{"expected": 1}]}]
    verdict = bad.pop("review")
    verdict["check_reason"] = (
        "执行failed：expected数值1，actual布尔true；三项判词仍成立。"
    )
    result["rejected"] = [{"entity_id": "BASH", "claim": bad, "review": verdict}]
    before = copy.deepcopy(data)
    report = build_report(data)
    row = report["arms"]["qwen27b"]
    assert row["gpt_review_passed"] == 2
    assert row["gpt_review_rejected"] == 0
    assert row["review_rejection_rate"]["numerator"] == 0
    assert row["review_rejection_rate"]["denominator"] == 2
    assert row["review_rejection_rate"]["value"] == 0
    assert row["engine_excluded_after_review"] == 1
    assert row["retained"] == 1
    assert row["rejected_count"] == 1
    assert row["final_acceptance_rate"]["value"] == 0.5
    assert row["final_rejection_rate"]["value"] == 0.5
    entity = row["per_entity"][0]
    assert entity["gpt_review_passed"] == 2
    assert entity["engine_excluded_after_review"] == 1
    assert entity["final_acceptance_rate"]["denominator"] == 2
    assert row["rejected"][0]["review"]["verdict"] == "成立"
    assert data == before
    markdown = render_markdown(report)
    assert "GPT三项审稿通过" in markdown
    assert "审过后引擎排除" in markdown
    assert "最终验收率" in markdown


def test_manual_exclusion_after_review_is_not_engine_exclusion(data):
    arm = data["arms"]["gpt"]
    arm.update(raw_candidates=2, exact_unique_candidates=2)
    result = arm["results"][0]
    result["per_entity"][0]["submitted"] = 2
    result["rejected"] = [
        {
            "entity_id": "BASH",
            "claim": claim("manually-excluded"),
            "manual_review": {"reason": "人工进一步排除，保留原独审判词"},
        }
    ]
    row = build_report(data)["arms"]["gpt"]
    assert row["gpt_review_passed"] == 2
    assert row["gpt_review_rejected"] == 0
    assert row["engine_excluded_after_review"] == 0
    assert row["other_excluded_after_review"] == 1
    assert row["final_acceptance_rate"]["value"] == 0.5


def test_full_partial_none_are_distinct_and_paraphrases_not_new_rules(data):
    arm = data["arms"]["qwen27b"]
    arm["raw_candidates"] = 6
    arm["exact_unique_candidates"] = 3
    result = arm["results"][0]
    result["documents"][0]["claims"] = [
        claim("qwen27b"),
        claim("partial", "partial"),
        claim("none", "none"),
    ]
    result["per_entity"][0].update(submitted=3, kept=3)
    data["coverage_groups"][0]["qwen_claim_ids"] += ["partial", "none"]
    report = build_report(data)
    arm_report = report["arms"]["qwen27b"]
    assert arm_report["engine_evidence"] == {"full": 1, "partial": 1, "none": 1}
    assert arm_report["retained"] == 3
    assert arm_report["effective_distinct_rules"] == 1
    assert arm_report["exact_duplicates_removed"] == 3


@pytest.mark.parametrize("name", ["gpt", "qwen27b"])
def test_pre_review_semantic_dedup_conservation_and_shared_cost(data, name):
    arm = data["arms"][name]
    arm.update(
        raw_candidates=8, exact_unique_candidates=6, semantic_unique_candidates=2
    )
    arm["constraint_rejected"] = [{"entity_id": "BASH", "reason": "硬约束"}]
    dedup = entry("semantic_match", "shared", "blind-pre-review-dedup")
    dedup.update(substage="pre_review_dedup", cost_usd=0.2)
    data["gpt_ledger"].insert(0, dedup)
    data["gpt_ledger"][-1]["repeat_reason"] = "审前去重完成后，对通过候选做最终覆盖比较"
    report = build_report(data)
    row = report["arms"][name]
    assert row["raw_candidates"] == 8
    assert row["exact_unique_candidates"] == 6
    assert row["exact_duplicates_removed"] == 2
    assert row["semantic_unique_candidates"] == 2
    assert row["semantic_duplicates_removed"] == 4
    assert row["constraint_rejected_count"] + row["submitted"] == 2
    assert row["constraint_rejection_rate"]["denominator"] == 2
    assert row["constraint_rejection_rate"]["value"] == 0.5
    costs = report["costs"]
    assert costs["actual_gpt_usage"]["totalTokens"] == 500
    substages = costs["by_stage"]["semantic_match"]["by_substage"]
    assert substages["pre_review_dedup"]["usage"]["totalTokens"] == 100
    assert substages["coverage_comparison"]["usage"]["totalTokens"] == 100
    assert costs["production"]["gpt"]["gpt_usage"]["totalTokens"] == 200
    assert costs["production"]["qwen27b"]["gpt_usage"]["totalTokens"] == 100
    for allocation in costs["pre_review_dedup_deployment_allocation"].values():
        assert allocation["allocated_gpt_tokens"] == 50
        assert allocation["allocated_cost_usd"] == pytest.approx(0.1)
    markdown = render_markdown(report)
    assert "审前语义去重候选" in markdown
    assert "pre_review_dedup：100" in markdown
    assert "固定取原顺序第一条" in markdown


@pytest.mark.parametrize("semantic", [-1, 2])
def test_semantic_candidate_count_must_be_between_zero_and_exact(data, semantic):
    data["arms"]["gpt"]["semantic_unique_candidates"] = semantic
    with pytest.raises(ValueError, match="semantic_unique_candidates|超过精确去重"):
        build_report(data)


def test_semantic_candidate_conservation_cannot_use_exact_count(data):
    data["arms"]["gpt"]["semantic_unique_candidates"] = 0
    with pytest.raises(ValueError, match="审前语义去重数与约束拒绝"):
        build_report(data)


def test_pre_review_dedup_usage_cannot_replace_final_coverage_usage(data):
    data["gpt_ledger"][-1]["substage"] = "pre_review_dedup"
    with pytest.raises(ValueError, match="新鲜语义比较"):
        build_report(data)


def test_semantic_removed_candidates_require_actual_dedup_usage(data):
    data["arms"]["gpt"].update(
        raw_candidates=2, exact_unique_candidates=2, semantic_unique_candidates=1
    )
    with pytest.raises(ValueError, match="pre_review_dedup实际usage"):
        build_report(data)


def test_constraint_rejection_has_own_denominator(data):
    arm = data["arms"]["gpt"]
    arm.update(raw_candidates=4, exact_unique_candidates=2)
    arm["constraint_rejected"] = [{"entity_id": "BASH", "reason": "硬约束"}]
    report = build_report(data)
    assert report["arms"]["gpt"]["constraint_rejection_rate"]["value"] == 0.5
    assert report["arms"]["gpt"]["rejection_rate"]["value"] == 0


@pytest.mark.parametrize(
    "change", ["missing", "inconsistent", "zero", "negative", "bool"]
)
def test_missing_and_invalid_usage_fail_closed(data, change):
    row = data["gpt_ledger"][1]
    if change == "missing":
        del row["usage"]
    elif change == "inconsistent":
        row["usage"]["totalTokens"] += 1
    elif change == "zero":
        row["usage"] = dict.fromkeys(row["usage"], 0)
    elif change == "negative":
        row["usage"]["input"] = -1
    else:
        row["usage"]["input"] = True
    with pytest.raises(ValueError, match="usage"):
        build_report(data)


def test_openai_prompt_cache_not_counted_twice(data):
    data["arms"]["gpt"]["writer_usage"][0]["usage"] = {
        "prompt_tokens": 80,
        "completion_tokens": 20,
        "total_tokens": 100,
        "prompt_tokens_details": {"cached_tokens": 30},
    }
    data["gpt_ledger"][0]["usage"] = {
        "input": 50,
        "output": 20,
        "cacheRead": 30,
        "cacheWrite": 0,
        "totalTokens": 100,
    }
    costs = build_report(data)["costs"]
    assert costs["by_stage"]["write"]["usage"]["totalTokens"] == 100
    assert costs["actual_gpt_usage"]["totalTokens"] == 400


def test_duplicate_billing_and_hidden_retries_fail(data):
    duplicate = copy.deepcopy(data["gpt_ledger"][1])
    data["gpt_ledger"].append(duplicate)
    with pytest.raises(ValueError, match="重复计费"):
        build_report(data)
    duplicate["request_id"] = "new-request"
    with pytest.raises(ValueError, match="重复计费"):
        build_report(data)
    duplicate["repeat_reason"] = "首次复核失败后重审，原调用保留"
    assert build_report(data)["costs"]["actual_gpt_usage"]["totalTokens"] == 500


def test_writer_mirror_mismatch_and_missing_review_and_match_usage(data):
    for stage in ("write", "review", "semantic_match"):
        invalid = copy.deepcopy(data)
        invalid["gpt_ledger"] = [
            e for e in invalid["gpt_ledger"] if e["stage"] != stage
        ]
        with pytest.raises(ValueError, match="usage|ledger"):
            build_report(invalid)


def test_zero_candidates_rates_null_explained(data):
    for arm in data["arms"].values():
        arm.update(raw_candidates=0, exact_unique_candidates=0)
        arm["results"][0].update(documents=[], rejected=[], per_entity=[])
        arm["writer_usage"] = []
    data.update(gpt_ledger=[], coverage_groups=[])
    report = build_report(data)
    for arm in report["arms"].values():
        assert arm["rejection_rate"]["value"] is None
        assert "分母为0" in arm["rejection_rate"]["note"]
    assert "null，分母为0" in render_markdown(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "problem",
    ["missing", "wrong_id", "entity", "arm", "duplicate_group", "rejected_id"],
)
def test_bad_or_incomplete_coverage_fails_closed(data, problem):
    groups = data["coverage_groups"]
    if problem == "missing":
        groups[0]["qwen_claim_ids"] = []
    elif problem == "wrong_id":
        groups[0]["gpt_claim_ids"] = ["does-not-exist"]
    elif problem == "entity":
        groups[0]["entity_id"] = "ANGER"
    elif problem == "arm":
        groups[0]["gpt_claim_ids"] = ["qwen27b"]
    elif problem == "duplicate_group":
        groups.append(copy.deepcopy(groups[0]))
    else:
        groups[0]["gpt_claim_ids"].append("rejected-candidate")
    with pytest.raises(ValueError, match="coverage"):
        build_report(data)


@pytest.mark.parametrize(
    "field,value",
    [("atomic", False), ("relation", "contains"), ("relation", "partial")],
)
def test_partial_containment_is_not_equivalence(data, field, value):
    data["coverage_groups"][0][field] = value
    with pytest.raises(ValueError, match="原子规则"):
        build_report(data)


def test_explicit_atomic_confirmation_required(data):
    del data["coverage_groups"][0]["atomic"]
    with pytest.raises(ValueError, match="原子规则"):
        build_report(data)


def test_broader_claim_splits_shared_and_unique_atomic_rules(data):
    data["arms"]["gpt"]["results"][0]["documents"][0]["claims"][0]["text"] = (
        "先伤害后易伤，伤害受力量加成。"
    )
    data["coverage_groups"].append(group("strength-bonus", ["gpt"], []))
    report = build_report(data)
    assert report["coverage"]["shared_count"] == 1
    assert report["coverage"]["gpt_only_count"] == 1
    assert report["arms"]["gpt"]["effective_distinct_rules"] == 2
    unique = report["coverage"]["gpt_only"][0]
    assert unique["gpt_claim_ids"] == ["gpt"]
    assert unique["claim_references"]["gpt"][0]["evidence_ids"] == ["src1"]
    assert "力量" in unique["claim_references"]["gpt"][0]["text"]
    assert (
        report["costs"]["production"]["gpt"]["gpt_tokens_per_retained_rule"]["value"]
        == 100
    )


def test_report_does_not_mutate_input_and_optional_dollars(data):
    for row in data["gpt_ledger"]:
        row["cost_usd"] = 0.1
    before = copy.deepcopy(data)
    report = build_report(data)
    assert data == before
    assert report["costs"]["actual_gpt_cost_usd"] == pytest.approx(0.4)
    assert report["costs"]["production"]["qwen27b"]["gpt_cost_usd"] == pytest.approx(
        0.1
    )


def test_assemble_incomplete_or_unreviewed_claims_fail(data):
    result = data["arms"]["gpt"]["results"][0]
    result["per_entity"][0]["submitted"] = 2
    with pytest.raises(ValueError, match="送审数"):
        build_report(data)
    result["per_entity"][0]["submitted"] = 1
    del result["documents"][0]["claims"][0]["review"]["qa_verdict"]
    with pytest.raises(ValueError, match="独审"):
        build_report(data)


def test_parallel_latency_cannot_replace_wall_and_engineering_double_count(data):
    invalid = copy.deepcopy(data)
    del invalid["arms"]["qwen27b"]["local_stats"]["wall_seconds"]
    with pytest.raises(ValueError, match="wall_seconds"):
        build_report(invalid)
    data["engineering_ledger"] = [copy.deepcopy(data["gpt_ledger"][0])]
    with pytest.raises(ValueError, match="重复计费"):
        build_report(data)
