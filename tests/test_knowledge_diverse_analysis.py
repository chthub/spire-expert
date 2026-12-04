"""多样化短训汇总：仅合成周期文件，禁止模型/GPU调用。"""

from __future__ import annotations

import csv
import hashlib
import json
from xml.etree import ElementTree

import pytest

from train.sft.knowledge import diverse_analysis as analysis
from train.sft.knowledge import retention


def json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


def jsonl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values)
    )


def question(identifier, answer: int | str = 6, category="cards"):
    return {
        "id": identifier,
        "category": category,
        "question_type": "numeric",
        "character": None,
        "question": "结果是多少？",
        "answer": answer,
    }


@pytest.fixture
def experiment(tmp_path):
    root = tmp_path / "experiment"
    data = root / "input"
    jsonl(data / "exam.jsonl", [question(f"q{i}") for i in range(99)])
    jsonl(
        data / "explanation_exam.jsonl",
        [question(f"e{i}", category="engine") for i in range(8)],
    )
    original = retention.load_data(data, include_training=False)["exam"]
    jsonl(data / "paired_exam.jsonl", [{**item, "answer": 9} for item in original])
    jsonl(
        data / "transfer_exam.jsonl", [question(f"q{i}", answer=2) for i in range(10)]
    )
    jsonl(data / "qa.jsonl", [])
    json_file(
        data / "evaluation_manifest.json",
        {
            "source_files": {
                name: {"sha256": hashlib.sha256((data / name).read_bytes()).hexdigest()}
                for name in ("exam.jsonl", "explanation_exam.jsonl")
            }
        },
    )
    snapshots = []
    for old_run in analysis.RUNS.values():
        for epoch in (0, 5, 10):

            def metric(correct):
                return {
                    "correct": correct,
                    "accuracy_denominator": 99,
                    "total": 99,
                    "accuracy": correct / 99,
                }

            snapshots.append(
                {
                    "model": old_run,
                    "epoch": epoch,
                    "global_step": epoch,
                    "phase": "baseline" if epoch == 0 else "periodic",
                    "sets": {
                        "exam": {
                            "entity": {
                                "complete": True,
                                "observed": 99,
                                "strict": metric(20 + epoch),
                                "loose": metric(30 + epoch),
                                "truncated": 0,
                            }
                        }
                    },
                }
            )
    old = tmp_path / "canonical-old-summary.json"
    json_file(
        old,
        {
            "loose_grader_version": analysis.exam.LOOSE_GRADER_VERSION,
            "snapshots": snapshots,
        },
    )
    return root, old


def snapshot(root, run, epoch, phase="periodic", errors=False):
    step = epoch * 10
    directory = (
        root / run / "periodic-eval" / f"step-{step:08d}-epoch-{epoch:09.4f}-{phase}"
    )
    data = retention.load_data(root / "input", include_training=False)
    raw = []
    for name in analysis.SET_COUNTS:
        for item in data[name]:
            record = {
                "set_name": name,
                "id": item["id"],
                "content": json.dumps({"答案": item["answer"]}, ensure_ascii=False),
                "raw_content": "保留实际原文",
                "finish_reason": "stop",
                "epoch": epoch,
                "global_step": step,
                "phase": phase,
                "max_new_tokens": 1024,
                "generation_batch_size": 4,
            }
            if errors and name == "exam" and item["id"] == "q0":
                record["content"] = "答案为6。"
            if errors and name == "exam" and item["id"] == "q1":
                record["finish_reason"] = "length"
            raw.append(record)
    _, summary = retention.score_records(root / "input", raw)
    jsonl(directory / "predictions.jsonl", raw)
    json_file(directory / "summary.json", summary)
    json_file(
        directory / "event.json",
        {
            "epoch": epoch,
            "global_step": step,
            "phase": phase,
            "set_rows": analysis.SET_COUNTS,
            "generation": {
                "do_sample": False,
                "use_model_defaults": False,
                "batch_size_limit": 4,
                "cuda_autocast_dtype": "bfloat16",
            },
        },
    )
    return directory


def test_partial_report_counts_per_set_format_and_limit_without_fake_zeros(experiment):
    root, old = experiment
    snapshot(root, "lora_qa", 0, "baseline")
    snapshot(root, "lora_qa", 5, errors=True)
    pending = root / "lora_qa/periodic-eval/incomplete"
    pending.mkdir()
    (pending / "predictions.jsonl").write_text("{unfinished")
    report = analysis.build_report(root, old, root / "analysis")
    assert report["status"] == "provisional"
    assert report["collection_issues"] == []
    assert report["runs"]["full_qa"]["latest_epoch"] is None
    row = report["curves"][-1]
    assert row["old99_strict_correct"] == 97
    assert row["old99_loose_correct"] == 99
    assert row["old99_format_errors"] == row["old99_output_limit"] == 1
    assert row["paired107_strict_correct"] == 107
    assert row["transfer10_strict_correct"] == 10
    assert row["old99_denominator"] == 99
    assert sum(item["new_available"] for item in report["same_epoch_comparisons"]) == 2
    # 相同ID在exam/paired/transfer分别保留；原文导出仍有224条，未合并为107条。
    selected = root / "analysis/selected/lora_qa/best.raw.jsonl"
    assert len(retention.read_jsonl(selected)) == 224
    review = retention.read_jsonl(selected.with_name("best.review.jsonl"))
    assert [row["answer"] for row in review if row["id"] == "q0"] == [6, 9, 2]
    assert all(row["raw_content"] == "保留实际原文" for row in review)


def test_final_requires_three_reports_and_deduplicates_periodic_final(experiment):
    root, old = experiment
    for run in analysis.RUNS:
        for epoch in range(11):
            snapshot(root, run, epoch, "baseline" if epoch == 0 else "periodic")
        if run != "full_qa":
            snapshot(root, run, 10, "final")
        json_file(
            root / run / "training-report.json",
            {"status": "completed", "final_save_skipped": run == "full_qa"},
        )
    report = analysis.build_report(root, old, root / "analysis")
    assert report["status"] == "final"
    assert len(report["curves"]) == 33
    assert report["completed_snapshot_count"] == report["expected_snapshot_count"] == 33
    assert all(not run["missing_epochs"] for run in report["runs"].values())
    assert report["output_token_parameters"]["entity99_records_checked"] == 3267
    assert report["output_token_parameters"]["max_new_tokens_values"] == [1024]
    assert report["output_token_parameters"]["do_sample_values"] == [False]
    assert all(row["new_available"] for row in report["same_epoch_comparisons"])
    assert report["runs"]["lora_qa"]["epoch10"]["phase"] == "final"
    assert report["runs"]["full_qa"]["checkpoint_policy"] == "curve_only_no_checkpoint"
    assert all(run["best_curve_point"]["epoch"] == 0 for run in report["runs"].values())
    assert len(list(csv.DictReader((root / "analysis/curves.csv").open()))) == 33
    ElementTree.parse(root / "analysis/curves.svg")
    assert (root / "analysis/RESULTS.json").is_file()
    assert (root / "analysis/selected/full_qa/epoch10.raw.jsonl").is_file()
    assert analysis.main(["--root", str(root), "--old-summary", str(old)]) == 0


def test_complete_event_with_duplicate_same_set_is_reported_not_counted(experiment):
    root, old = experiment
    directory = snapshot(root, "lora_code", 0, "baseline")
    raw = retention.read_jsonl(directory / "predictions.jsonl")
    jsonl(directory / "predictions.jsonl", [*raw, raw[0]])
    report = analysis.build_report(root, old, root / "analysis")
    assert report["curves"] == []
    assert len(report["collection_issues"]) == 1
    assert "重复" in report["collection_issues"][0]["error"]
    assert report["status"] == "provisional"


def test_changed_output_budget_is_detected_from_raw_records(experiment):
    root, old = experiment
    directory = snapshot(root, "lora_qa", 0, "baseline")
    raw = retention.read_jsonl(directory / "predictions.jsonl")
    raw[0]["max_new_tokens"] = 512
    jsonl(directory / "predictions.jsonl", raw)
    report = analysis.build_report(root, old, root / "analysis")
    assert report["status"] == "provisional"
    assert report["curves"] == []
    assert "1024" in report["collection_issues"][0]["error"]


def test_training_reports_do_not_hide_missing_intermediate_epochs(experiment):
    root, old = experiment
    for run in analysis.RUNS:
        for epoch in (0, 5, 10):
            snapshot(root, run, epoch, "baseline" if epoch == 0 else "periodic")
        json_file(root / run / "training-report.json", {"status": "completed"})
    report = analysis.build_report(root, old, root / "analysis")
    assert report["status"] == "provisional"
    assert all(
        run["missing_epochs"] == [1, 2, 3, 4, 6, 7, 8, 9]
        for run in report["runs"].values()
    )


def test_changed_main_input_rejected_even_if_question_count_unchanged(experiment):
    root, old = experiment
    path = root / "input/exam.jsonl"
    path.write_text(path.read_text().replace("结果是多少", "篡改题面", 1))
    with pytest.raises(ValueError, match="旧冻结"):
        analysis.build_report(root, old, root / "analysis")


@pytest.mark.parametrize(
    "content,expected_flags",
    [
        (
            '{"答案":"6"}',
            {
                "typed_schema_errors",
                "protocol_errors",
                "numeric_wrong_type",
                "expected_number_actual_string",
                "numeric_as_string",
                "numeric_as_string_value_matches_expected",
            },
        ),
        (
            '{"答案":"9"}',
            {
                "typed_schema_errors",
                "protocol_errors",
                "numeric_wrong_type",
                "expected_number_actual_string",
                "numeric_as_string",
                "numeric_as_string_value_differs",
            },
        ),
        (
            '{"答案":"A"}',
            {
                "typed_schema_errors",
                "protocol_errors",
                "numeric_wrong_type",
                "expected_number_actual_string",
                "numeric_as_letter",
            },
        ),
        (
            '{"答案":true}',
            {"typed_schema_errors", "protocol_errors", "numeric_wrong_type"},
        ),
        (
            '{"答案":null}',
            {"typed_schema_errors", "protocol_errors", "numeric_wrong_type"},
        ),
        ('{"答案":9}', set()),  # 错误数值使用正确类型：不属于协议错误。
        ('{"答案":6}', set()),
        ('{"答案":6,"答案":9}', {"parse_errors", "protocol_errors"}),
        ("not JSON", {"parse_errors", "protocol_errors"}),
        ("[6]", {"typed_schema_errors", "protocol_errors", "object_shape_errors"}),
        ("6", {"typed_schema_errors", "protocol_errors", "object_shape_errors"}),
        (
            '{"答案":"6","extra":1}',
            {
                "typed_schema_errors",
                "protocol_errors",
                "object_shape_errors",
                "numeric_wrong_type",
                "expected_number_actual_string",
                "numeric_as_string",
                "numeric_as_string_value_matches_expected",
            },
        ),
    ],
)
def test_number_protocol_diagnostics_distinguish_parse_types_and_literal_value(
    content, expected_flags
):
    result = analysis.protocol_diagnostic(content, question("q"))
    assert {key for key, value in result["flags"].items() if value} == expected_flags
    assert not (
        result["flags"]["parse_errors"] and result["flags"]["typed_schema_errors"]
    )
    assert "semantic_D" not in result


@pytest.mark.parametrize(
    "answer,invalid,wrong_type,as_number",
    [
        ("A", False, False, False),  # 合法枚举但与金标B不同，不属于协议错误。
        ("B", False, False, False),
        ("Z", True, False, False),
        ("b", True, False, False),
        ("B ", True, False, False),
        (2, True, True, True),
        (True, True, True, False),
        (["B"], True, True, False),
    ],
)
def test_choice_enum_shape_diagnostics_do_not_assign_semantic_correctness(
    answer, invalid, wrong_type, as_number
):
    item = {
        **question("choice", answer="B"),
        "choices": {"A": "甲", "B": "乙", "C": "丙", "D": "丁"},
    }
    result = analysis.protocol_diagnostic(json.dumps({"答案": answer}), item)["flags"]
    assert result["choice_invalid_enum"] is invalid
    assert result["choice_wrong_type"] is wrong_type
    assert result["choice_as_number"] is as_number
    assert result["typed_schema_errors"] is invalid
    assert result["parse_errors"] is False


def test_protocol_counts_and_evidence_do_not_change_scores_or_source(experiment):
    root, old = experiment
    path = root / "input/exam.jsonl"
    items = retention.read_jsonl(path)
    items[2] = {
        **items[2],
        "answer": "B",
        "choices": {"A": "甲", "B": "乙", "C": "丙", "D": "丁"},
    }
    jsonl(path, items)
    manifest_path = root / "input/evaluation_manifest.json"
    manifest = analysis.load_json(manifest_path)
    manifest["source_files"]["exam.jsonl"]["sha256"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    json_file(manifest_path, manifest)
    directory = snapshot(root, "lora_qa", 3)
    raw_path = directory / "predictions.jsonl"
    raw = retention.read_jsonl(raw_path)
    replacements = {
        "q0": '{"答案":"6"}',
        "q1": '{"答案":"9"}',
        "q2": '{"答案":"Z"}',
        "q3": '{"答案":"A"}',
        "q4": "not JSON",
        "q5": '{"答案":6,"extra":true}',
    }
    for row in raw:
        if row["set_name"] == "exam" and row["id"] in replacements:
            row["content"] = replacements[row["id"]]
    jsonl(raw_path, raw)
    _, original_scores = retention.score_records(root / "input", raw)
    json_file(directory / "summary.json", original_scores)
    original_raw = raw_path.read_bytes()
    report = analysis.build_report(root, old, root / "analysis")
    row = report["curves"][0]
    assert row["old99_parse_errors"] == 1
    assert row["old99_typed_schema_errors"] == 5
    assert row["old99_protocol_errors"] == 6
    assert row["old99_numeric_as_string"] == 2
    assert row["old99_numeric_as_string_value_matches_expected"] == 1
    assert row["old99_numeric_as_string_value_differs"] == 1
    assert row["old99_numeric_as_letter"] == 1
    assert row["old99_choice_invalid_enum"] == 1
    assert row["old99_format_errors"] == 2
    scores = original_scores["snapshots"][0]["sets"]["exam"]["entity"]
    assert row["old99_strict_correct"] == scores["strict"]["correct"]
    assert row["old99_loose_correct"] == scores["loose"]["correct"]
    assert raw_path.read_bytes() == original_raw
    evidence = retention.read_jsonl(root / "analysis/protocol-diagnostics.jsonl")
    assert len(evidence) == 6 and all(
        item["semantic_D_assigned"] is False for item in evidence
    )
    wrong_string = next(item for item in evidence if item["id"] == "q1")
    assert wrong_string["flags"]["numeric_as_string_value_differs"] is True
    assert "schema/99" in analysis.markdown(report)
    assert "diagnostic_schema_definition" in report


def test_historical_comparison_only_reads_matching_three_runs(experiment):
    _root, old = experiment
    rows = analysis.historical_rows(old)
    assert len(rows) == 9
    assert rows[("lora_code", 5)]["old_run"] == "lora_entity_lr2e-4"
    assert rows[("full_qa", 10)]["strict_correct"] == 30
    assert rows[("full_qa", 10)]["format_errors"] is None
