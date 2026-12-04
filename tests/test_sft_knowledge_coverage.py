"""冻结知识审计的范围、证据充分性和选择题标签回归；不调用模型/模拟器。"""

import json
from pathlib import Path

import pytest

from train.sft.knowledge.coverage import (
    DEFAULT_INPUT,
    EXPLANATION_RULES,
    FROZEN_SHA256,
    QUALITY_RULES,
    attach_probes,
    build_coverage,
    build_quality,
    evidence,
    load_rows,
    run,
    training_text,
    validate_audit,
)


@pytest.fixture(scope="module")
def audited():
    names = (
        "qa.jsonl",
        "entity_documents.jsonl",
        "exam.jsonl",
        "explanation_exam.jsonl",
    )
    inputs = {name: load_rows(DEFAULT_INPUT / name) for name in names}
    coverage = build_coverage(*(inputs[name] for name in names))
    quality = build_quality(inputs["explanation_exam.jsonl"])
    return inputs, coverage, quality


def test_exact_107_scope_and_99_learning_curve(audited):
    inputs, coverage, quality = audited
    validate_audit(coverage, quality)
    entities = {
        row["metadata"]["entity_id"] for row in inputs["entity_documents.jsonl"]
    }
    trained = [row for row in coverage if row["entity_id"] in entities]
    public_engine = [row for row in coverage if row["entity_id"] not in entities]
    assert len(trained) == 99
    assert len(public_engine) == 8
    assert len(EXPLANATION_RULES) == 42
    assert len(QUALITY_RULES) == 42
    assert {
        label: sum(row["coverage"] == label for row in trained) for label in "abc"
    } == {
        "a": 2,
        "b": 7,
        "c": 90,
    }
    assert {
        label: sum(row["coverage"] == label for row in public_engine) for label in "abc"
    } == {
        "a": 2,
        "b": 1,
        "c": 5,
    }


def test_all_evidence_is_actual_training_text(audited):
    inputs, coverage, _ = audited
    samples = {row["id"]: row for rows in inputs.values() for row in rows}
    for row in coverage:
        for ref in row["evidence_qa"] + row["evidence_docs"]:
            assert ref["file"] in {"qa.jsonl", "entity_documents.jsonl"}
            assert ref["quote"] in training_text(samples[ref["id"]])
            assert inputs[ref["file"]][ref["jsonl_line"] - 1]["id"] == ref["id"]
        assert row["model_error_attribution"] == "pending_model_reply"


def test_evidence_rejects_numeric_coincidence(audited):
    inputs, _, _ = audited
    sample = inputs["qa.jsonl"][0]
    assert "9" in training_text(sample)
    with pytest.raises(ValueError, match="实际训练文本"):
        evidence(sample, "qa.jsonl", 1, "小啃兽生命9点")


def test_application_not_missing_just_because_answer_changes(audited):
    _, coverage, _ = audited
    by_id = {row["question_id"]: row for row in coverage}
    for identifier, answer in (
        ("exam/MEMENTO_MORI/application", 16),
        ("exam/VAJRA/application", 6),
        ("explanation/fuzzy_acid_base_damage/exam", "D"),
        ("explanation/aeonglass_laser_strength_per_hit/exam", "C"),
    ):
        assert by_id[identifier]["coverage"] == "c"
        assert by_id[identifier]["fact_mode"] == "application"
        assert by_id[identifier]["answer"] == answer


def test_multiturn_and_ascension_conditions_are_explicit(audited):
    _, coverage, _ = audited
    by_id = {row["question_id"]: row for row in coverage}
    assert by_id["explanation/aeonglass_increasing_strength/exam"]["coverage"] == "b"
    assert by_id["explanation/fuzzy_inhale_strength/exam"]["coverage"] == "c"
    assert by_id["explanation/nibbit_hiss_strength/exam"]["coverage"] == "c"
    assert "A9起才加3" in "".join(
        by_id["explanation/nibbit_hiss_strength/exam"]["needed_facts"]
    )
    assert by_id["explanation/shrinker_infinite_duration/exam"]["coverage"] == "b"
    assert "amount: -1" in str(
        by_id["explanation/shrinker_infinite_duration/exam"]["evidence_docs"]
    )


def test_partial_unpowered_and_negative_preview_are_not_full_proof(audited):
    _, coverage, _ = audited
    by_id = {row["question_id"]: row for row in coverage}
    assert by_id["explanation/fire_ignores_strength/exam"]["coverage"] == "b"
    assert by_id["explanation/block_ignores_dexterity_frail/exam"]["coverage"] == "a"
    assert by_id["explanation/precise_signed_before_strength/exam"]["coverage"] == "a"
    assert by_id["explanation/engine.damage.single_floor/exam"]["evidence_qa_ids"] == []


def test_primary_labels_are_exclusive_and_not_all_logic_is_bad(audited):
    _, _, quality = audited
    counts = {
        label: sum(row["primary_label"] == label for row in quality)
        for label in (
            "general/common_sense",
            "stem_cues",
            "implausible_distractors",
            "requires_specific_game_fact",
        )
    }
    assert counts == {
        "general/common_sense": 2,
        "stem_cues": 2,
        "implausible_distractors": 3,
        "requires_specific_game_fact": 35,
    }
    assert sum(counts.values()) == 42
    for row in quality:
        assert len(row["options"]) == 4
        assert row["primary_label"] in row["labels"]
        correct = [option for option in row["options"] if option["is_correct"]]
        assert len(correct) == 1
        assert correct[0]["option"] == row["correct_option"]


def test_report_artifacts_and_frozen_hashes(tmp_path):
    result = run(DEFAULT_INPUT, tmp_path)
    assert result["coverage"] == {"a": 4, "b": 8, "c": 95}
    data = json.loads((tmp_path / "coverage.json").read_text())
    assert data["metadata"]["source_sha256"] == FROZEN_SHA256
    assert data["metadata"]["engine_documents_used"] is False
    assert data["summary"]["total"] == 107
    assert data["summary"]["learning_curve_total"] == 99
    assert sum(row["scope"] == "public_engine" for row in data["questions"]) == 8
    assert len(data["a_gaps"]) == 4
    assert (tmp_path / "explanation_quality.md").exists()


def test_frozen_inputs_must_not_silently_reuse_old_rules(tmp_path):
    names = (
        "qa.jsonl",
        "entity_documents.jsonl",
        "exam.jsonl",
        "explanation_exam.jsonl",
    )
    for name in names:
        (tmp_path / name).write_bytes((DEFAULT_INPUT / name).read_bytes())
    qa_path = tmp_path / "qa.jsonl"
    qa_path.write_text(
        qa_path.read_text().replace("铭记死亡是什么牌？", "同数字的新实体？", 1)
    )
    with pytest.raises(ValueError, match="SHA256"):
        run(tmp_path, tmp_path / "audit")


def test_readonly_probe_does_not_change_labels(audited):
    inputs, _, _ = audited
    probe_dir = Path("outputs/sft/knowledge-retention/probes")
    if not (probe_dir / "base_original_http.jsonl").exists():
        pytest.skip("只读HTTP探针尚未落盘")
    quality = build_quality(inputs["explanation_exam.jsonl"])
    before = [
        (row["question_id"], row["primary_label"], row["labels"][:]) for row in quality
    ]
    summary = attach_probes(quality, probe_dir)
    assert before == [
        (row["question_id"], row["primary_label"], row["labels"]) for row in quality
    ]
    assert summary["original_correct"] == 26
    assert summary["anonymous_correct"] == 25
    assert summary["changed_questions"] == 39
    assert summary["paired_transitions"]["original_correct_anonymous_correct"] == 24
    assert summary["used_as_training_coverage_evidence"] is False
