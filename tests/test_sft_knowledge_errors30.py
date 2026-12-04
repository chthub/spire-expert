"""30轮归因：逐题人工式语义记录、评分漏判/误判、范围和来源不变性。"""

from pathlib import Path

import pytest

from train.sft.knowledge.errors30 import (
    FULL_REVIEW,
    HASHES,
    REVIEWS,
    ROOT,
    SNAPSHOT,
    analyze_run,
    parse_reviews,
)


@pytest.fixture(scope="module")
def reports():
    return {name: analyze_run(name) for name in REVIEWS}


@pytest.mark.parametrize(
    (
        "run",
        "counts",
        "false_negative",
        "false_positive",
        "entity_correct",
        "engine_correct",
    ),
    [
        ("full_qa_lr1e-5", {"a": 3, "b": 2, "c": 50, "d": 52}, 12, 3, 50, 2),
        ("lora_qa_lr2e-4", {"a": 4, "b": 7, "c": 68, "d": 28}, 10, 2, 25, 3),
        ("full_qa_lr5e-5", {"a": 4, "b": 7, "c": 72, "d": 24}, 10, 1, 24, 0),
        ("lora_entity_lr2e-4", {"a": 3, "b": 5, "c": 57, "d": 41}, 13, 2, 39, 3),
    ],
)
def test_complete_manual_semantic_counts(
    reports, run, counts, false_negative, false_positive, entity_correct, engine_correct
):
    report = reports[run]
    summary = report["summary"]
    assert summary["total"] == 107
    expected_strict = 1 if run == "lora_entity_lr2e-4" else 0
    assert summary["strict_correct"] == expected_strict
    assert summary["counts"] == counts
    assert sum(counts.values()) == 107 - expected_strict
    assert summary["grader_false_negative"] == false_negative
    assert summary["grader_false_positive"] == false_positive
    assert summary["semantic_correct_after_review"] == (
        summary["loose_correct_before_review"] + false_negative - false_positive
    )
    assert report["by_scope"]["trained_entity"]["total"] == 99
    assert report["by_scope"]["public_engine"]["total"] == 8
    assert (
        report["by_scope"]["trained_entity"]["semantic_correct_after_review"]
        == entity_correct
    )
    assert (
        report["by_scope"]["public_engine"]["semantic_correct_after_review"]
        == engine_correct
    )


def test_all_107_replies_have_individual_reason(reports):
    for report in reports.values():
        assert len(report["questions"]) == 107
        assert len({row["question_id"] for row in report["questions"]}) == 107
        for row in report["questions"]:
            assert row["semantic_review_reason"]
            assert row["content"] == row["raw_content"].removesuffix("<|im_end|>")
            assert row["attribution"] == (
                "correct"
                if row["strict_correct"]
                else "d"
                if row["semantic_correct"]
                else row["coverage"]
            )


def test_do_not_reinterpret_wrong_mc_letters(reports):
    rows = {row["question_id"]: row for row in reports["full_qa_lr1e-5"]["questions"]}
    reave = rows["exam/REAVE/introduction"]
    assert reave["answer"] == "B"
    assert reave["content"] == "正确答案是C。"
    assert reave["attribution"] == "c"
    assert not reave["grader_false_negative"]


def test_correct_paraphrases_not_forced_into_c(reports):
    cases = [
        ("full_qa_lr1e-5", "explanation/echo_no_self_retroactive/exam"),
        ("full_qa_lr1e-5", "explanation/fire_ignores_strength/exam"),
        ("full_qa_lr1e-5", "explanation/lagavulin_birth_hp/exam"),
        ("lora_qa_lr2e-4", "explanation/reave_random_draw_position/exam"),
        ("lora_qa_lr2e-4", "explanation/engine.damage.block_after_modifiers/exam"),
        ("lora_qa_lr2e-4", "explanation/engine.status.strength_addition/exam"),
        ("full_qa_lr5e-5", "exam/MUMMIFIED_HAND/application"),
        ("full_qa_lr5e-5", "exam/NIBBIT/introduction"),
    ]
    for run, identifier in cases:
        row = next(
            row for row in reports[run]["questions"] if row["question_id"] == identifier
        )
        assert row["attribution"] == "d"
        assert row["grader_false_negative"]
        assert not row["loose_correct"]


def test_correct_numbers_with_conflicting_calculations_are_not_format_only(reports):
    for run, identifier in [
        ("full_qa_lr1e-5", "exam/SHRINKER_BEETLE/application"),
        ("full_qa_lr1e-5", "explanation/echo_stacks_widen_window/exam"),
        ("full_qa_lr1e-5", "explanation/engine.damage.single_floor/exam"),
        ("lora_qa_lr2e-4", "exam/NIBBIT/application"),
        ("full_qa_lr5e-5", "exam/DEXTERITY_POTION/numeric/0"),
    ]:
        row = next(
            row for row in reports[run]["questions"] if row["question_id"] == identifier
        )
        assert row["loose_correct"]
        assert row["grader_false_positive"]
        assert row["attribution"] != "d"


def test_each_class_has_two_full_original_examples_and_d_prefers_loose_true(reports):
    for report in reports.values():
        for label in "abcd":
            examples = report["examples_by_class"][label]["examples"]
            assert len(examples) == 2
            for row in examples:
                assert row["attribution"] == label
                assert row["question"] and row["content"]
                assert row["evidence_qa"] or row["evidence_docs"]
                if label == "d":
                    assert not row["strict_correct"] and row["loose_correct"]


def test_single_ambiguous_extra_is_disclosed(reports):
    report = reports["full_qa_lr1e-5"]
    assert report["summary"]["ambiguous_extra_claim_count"] == 1
    assert report["summary"]["semantic_correct_without_ambiguous_extra"] == 51
    row = next(row for row in report["questions"] if row["extra_claim_ambiguity"])
    assert row["question_id"] == "explanation/reave_soul_upgrade/exam"
    assert row["semantic_confidence"] == "core_clear_extra_ambiguous"


def test_high_lr_truncation_is_not_hidden(reports):
    report = reports["full_qa_lr5e-5"]
    assert report["summary"]["truncated"] == 1
    row = next(row for row in report["questions"] if row["truncated"])
    assert (
        row["question_id"]
        == "explanation/engine.damage.strength_before_multipliers/exam"
    )
    assert row["finish_reason"] == "length"
    assert row["attribution"] == "a"
    assert not row["semantic_correct"]


def test_missing_per_question_review_is_rejected():
    with pytest.raises(ValueError, match="全部107"):
        parse_reviews("1|OK|只有一条")
    with pytest.raises(ValueError, match="重复"):
        parse_reviews(FULL_REVIEW + "\n1|ERR|重复")


def test_new_snapshot_cannot_reuse_manual_review(tmp_path):
    run = "full_qa_lr1e-5"
    target = tmp_path / run / SNAPSHOT
    target.mkdir(parents=True)
    for name in HASHES[run]:
        (target / name).write_bytes((ROOT / run / SNAPSHOT / name).read_bytes())
    path = target / "predictions.jsonl"
    path.write_text(path.read_text().replace("正确答案是B。", "正确答案是A。", 1))
    with pytest.raises(ValueError, match="快照发生改变"):
        analyze_run(run, Path(tmp_path))


def test_code_run_840_and_one_strict_correct_outside_error_classes(reports):
    report = reports["lora_entity_lr2e-4"]
    assert report["metadata"]["global_step"] == 840
    assert report["metadata"]["entity_documents_in_training"]
    assert report["metadata"]["training_files"] == [
        "qa.jsonl",
        "entity_documents.jsonl",
    ]
    assert not report["metadata"]["engine_documents_in_training"]
    assert report["summary"]["strict_error_total"] == 106
    correct = [row for row in report["questions"] if row["attribution"] == "correct"]
    assert len(correct) == 1
    assert correct[0]["question_id"] == "explanation/nibbit_hiss_strength/exam"
    assert sum(report["summary"]["counts"].values()) == 106


def test_code_loose_pass_with_wrong_additional_claim_is_not_d(reports):
    report = reports["lora_entity_lr2e-4"]
    wrong = {
        row["question_id"]
        for row in report["questions"]
        if row["grader_false_positive"]
    }
    assert wrong == {
        "explanation/anger_copy_upgrade/exam",
        "explanation/shrinker_birth_hp/exam",
    }
