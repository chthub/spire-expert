"""C类错题与训练原题的完整ID连接、全部证据条件和key非exact复核。"""

from copy import deepcopy

import pytest

from train.sft.knowledge.coverage import load_rows
from train.sft.knowledge.errors30 import ROOT, SNAPSHOT
from train.sft.knowledge.transfer import (
    NONEXACT_REVIEWS,
    analyze_transfer,
    review_training,
)


@pytest.fixture(scope="module")
def reports():
    return {name: analyze_transfer(name) for name in NONEXACT_REVIEWS}


@pytest.mark.parametrize(
    ("run", "c_total", "raw_all", "validated_all", "exact_all", "some_failed"),
    [
        ("full_qa_lr1e-5", 50, 49, 49, 49, 1),
        ("lora_qa_lr2e-4", 68, 56, 56, 49, 12),
        ("full_qa_lr5e-5", 72, 72, 69, 69, 3),
        ("lora_entity_lr2e-4", 57, 50, 50, 50, 7),
    ],
)
def test_transfer_counts(
    reports, run, c_total, raw_all, validated_all, exact_all, some_failed
):
    summary = reports[run]["summary"]
    assert summary["c_content_error_total"] == c_total
    assert (
        summary["raw_training_judge"]["all_evidence_qa_correct_but_closed_book_wrong"]
        == raw_all
    )
    assert (
        summary["manual_validated_training_key"][
            "all_evidence_qa_correct_but_closed_book_wrong"
        ]
        == validated_all
    )
    assert (
        summary["manual_validated_training_key"]["some_evidence_qa_not_correct"]
        == some_failed
    )
    assert (
        summary["reference_exact_match_lower_bound"][
            "all_evidence_qa_exact_but_closed_book_wrong"
        ]
        == exact_all
    )
    assert validated_all + some_failed == c_total


def test_each_c_has_nonempty_full_id_matched_evidence(reports):
    for report in reports.values():
        for row in report["questions"]:
            assert row["attribution"] == "c"
            assert row["evidence_qa_ids"]
            refs = row["training_qa_evidence"]
            assert [ref["qa_id"] for ref in refs] == row["evidence_qa_ids"]
            assert row["all_evidence_qa_key_correct"] == all(
                ref["training_judge_correct"] for ref in refs
            )
            assert row["all_evidence_qa_reference_exact"] == all(
                ref["reference_exact_match"] for ref in refs
            )
            assert row["all_evidence_qa_validated_correct"] == all(
                ref["key_pass_validated_after_review"] for ref in refs
            )


def test_nonexact_key_pass_all_reviewed_and_high_lr_false_positives(reports):
    assert reports["full_qa_lr1e-5"]["manual_key_pass_nonexact_reviews"] == []
    assert len(reports["lora_qa_lr2e-4"]["manual_key_pass_nonexact_reviews"]) == 7
    assert all(
        ref["key_pass_validated_after_review"]
        for ref in reports["lora_qa_lr2e-4"]["manual_key_pass_nonexact_reviews"]
    )
    high = reports["full_qa_lr5e-5"]
    reviews = high["manual_key_pass_nonexact_reviews"]
    assert len(reviews) == 3
    assert all(ref["original_key_false_positive"] for ref in reviews)
    assert high["training_qa_summary"]["training_judge_correct"] == 198
    assert high["training_qa_summary"]["validated_key_pass_after_review"] == 195
    changed = {
        row["question_id"]
        for row in high["questions"]
        if row["all_evidence_qa_key_correct"]
        and not row["all_evidence_qa_validated_correct"]
    }
    assert changed == {
        "exam/ANGER/application",
        "exam/MUMMIFIED_HAND/hidden",
        "explanation/mummified_hand_paid_priority/exam",
    }


def test_main_99_and_public_engine_8_remain_separate(reports):
    expected = {
        "full_qa_lr1e-5": (46, 45, 4, 4),
        "lora_qa_lr2e-4": (66, 54, 2, 2),
        "full_qa_lr5e-5": (67, 64, 5, 5),
        "lora_entity_lr2e-4": (55, 49, 2, 1),
    }
    for run, (entity_c, entity_transfer, engine_c, engine_transfer) in expected.items():
        entity = reports[run]["by_scope"]["trained_entity"]
        engine = reports[run]["by_scope"]["public_engine"]
        assert entity["c_content_error_total"] == entity_c
        assert (
            entity["manual_validated_training_key"][
                "all_evidence_qa_correct_but_closed_book_wrong"
            ]
            == entity_transfer
        )
        assert engine["c_content_error_total"] == engine_c
        assert (
            engine["manual_validated_training_key"][
                "all_evidence_qa_correct_but_closed_book_wrong"
            ]
            == engine_transfer
        )


def test_transfer_does_not_fix_wrong_mc_choice(reports):
    row = next(
        row
        for row in reports["full_qa_lr1e-5"]["questions"]
        if row["question_id"] == "exam/REAVE/introduction"
    )
    assert row["answer"] == "B"
    assert row["closed_book_content"] == "正确答案是C。"
    assert row["all_evidence_qa_reference_exact"]
    assert row["diagnosis"] == "transfer_or_task_expression_failure"


def test_mixed_bucket_does_not_claim_all_queried_facts_forgotten(reports):
    report = reports["lora_qa_lr2e-4"]
    ref = next(
        row
        for row in report["manual_c_referenced_key_fail_reviews"]
        if row["qa_id"] == "train/PRECISE_CUT/intro/0"
    )
    assert "费用0错写1" in ref["manual_key_fail_review_reason"]
    assert "伤害13/16" in ref["manual_key_fail_review_reason"]
    assert "不能直接全归" in report["metadata"]["diagnosis_limit"]


def test_new_nonexact_reply_requires_manual_review():
    rows = load_rows(ROOT / "full_qa_lr1e-5" / SNAPSHOT / "summary.graded.jsonl")
    training = deepcopy(
        {row["id"]: row for row in rows if row["set_name"] == "training_qa"}
    )
    row = training["train/MEMENTO_MORI/intro/0"]
    row["training_judge"]["reference_exact_match"] = False
    with pytest.raises(ValueError, match="集合改变"):
        review_training("full_qa_lr1e-5", training)


def test_code_transfer_uses_840_and_zero_nonexact_key_pass(reports):
    report = reports["lora_entity_lr2e-4"]
    assert report["metadata"]["global_step"] == 840
    assert report["metadata"]["training_files"] == [
        "qa.jsonl",
        "entity_documents.jsonl",
    ]
    assert report["manual_key_pass_nonexact_reviews"] == []
    assert report["training_qa_summary"]["training_judge_correct"] == 190
    assert report["training_qa_summary"]["reference_exact_match"] == 190
    assert report["training_qa_summary"]["key_pass_nonexact_reviewed"] == 0
    assert report["training_qa_summary"]["referenced_key_fail_reviewed"] == 3
