import ast
import csv
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest

from train.sft.knowledge import full_round1_analysis as analysis


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


@pytest.fixture
def round_root(tmp_path):
    items = [
        {
            "id": "q0",
            "category": "cards",
            "question_type": "effect",
            "question": "说明",
            "answer": "效果",
        },
        {
            "id": "q1",
            "category": "cards",
            "question_type": "upgrade",
            "question": "升级变化",
            "answer": 0,
        },
        {
            "id": "q2",
            "category": "monsters",
            "question_type": "hp_change",
            "question": "生命差",
            "answer": 3,
        },
        {
            "id": "q3",
            "category": "cards",
            "question_type": "reverse",
            "question": "反查",
            "choices": {"A": "甲", "B": "乙"},
            "answer": "A",
        },
        {
            "id": "q4",
            "category": "cards",
            "question_type": "number",
            "question": "单点",
            "answer": 2,
        },
        {
            "id": "q5",
            "category": "cards",
            "question_type": "rule",
            "question": "判断",
            "answer": False,
        },
    ]
    mid = [items[1], items[3]]
    data = tmp_path / "input"
    data.mkdir()
    for name, rows in (("exam.jsonl", items), ("mid_exam.jsonl", mid)):
        (data / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
    scorer = data / "scoring/knowledge_exam.py"
    scorer.parent.mkdir()
    scorer.write_text('raise RuntimeError("analysis must never import scorer")\n')
    put(
        data / "freeze_manifest.json",
        {
            "files": {
                "exam.jsonl": {"sha256": analysis.digest(data / "exam.jsonl")},
                "scoring/knowledge_exam.py": {"sha256": analysis.digest(scorer)},
            }
        },
    )
    put(
        data / "mid_exam_manifest.json",
        {
            "size": len(mid),
            "source_sha256": analysis.digest(data / "exam.jsonl"),
            "mid_sha256": analysis.digest(data / "mid_exam.jsonl"),
            "selected_ids": [row["id"] for row in mid],
        },
    )
    return tmp_path, items, mid


def evaluation(
    root,
    items,
    *,
    phase="full-eval",
    name="baseline",
    kind="baseline",
    checkpoint=None,
    adapter=None,
    marker=None,
    correct=(),
    loose=None,
    text="full",
):
    directory = (
        root / "evaluations" / ("full" if phase == "full-eval" else "mid") / name
    )
    directory.mkdir(parents=True)
    generation = {
        "phase": phase,
        "dtype": "bfloat16",
        "temperature": 0,
        "max_tokens": 1024,
        "submission_batch_size": len(items),
        "max_num_seqs": 128,
    }
    correct, loose = set(correct), set(correct if loose is None else loose)
    common = {
        "kind": kind,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "source_adapter": str(adapter) if adapter else None,
        "snapshot": marker,
        "generation": generation,
    }
    raw, graded = [], []
    for item in items:
        record = {
            "id": item["id"],
            "messages": [
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": item["question"],
                            **(
                                {"choices": item["choices"]}
                                if "choices" in item
                                else {}
                            ),
                        },
                        ensure_ascii=False,
                    ),
                }
            ],
            "content": text + item["id"],
            "finish_reason": "stop",
            "actual_batch_size": len(items),
            **common,
        }
        raw.append(record)
        graded.append(
            {
                **record,
                "item": item,
                "strict": {"correct": item["id"] in correct},
                "loose": {"correct": item["id"] in loose},
            }
        )
    for name_file, rows in (
        ("predictions.jsonl", raw),
        ("summary.graded.jsonl", graded),
    ):
        (directory / name_file).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
    count = len(items)
    source_name = "exam.jsonl" if phase == "full-eval" else "mid_exam.jsonl"
    summary = {
        "phase": phase,
        "complete": True,
        "expected": count,
        "observed": count,
        "input_sha256": analysis.digest(root / "input" / source_name),
        "scoring_sha256": analysis.digest(root / "input/scoring/knowledge_exam.py"),
        "base_loose_version": "retention-extract-v2",
        "typed_wrapper_version": "full-r1-typed-wrapper-v1",
        "typed_wrapper_source_sha256": "wrapper",
        "strict": analysis.metric(
            sum(row["strict"]["correct"] for row in graded), count
        ),
        "loose": analysis.metric(sum(row["loose"]["correct"] for row in graded), count),
        "generation_seconds": 3,
        **common,
    }
    put(directory / "summary.json", summary)
    put(
        directory / "DONE.json",
        {
            "status": "completed",
            "summary": str(directory / "summary.json"),
            "input_sha256": summary["input_sha256"],
        },
    )
    return directory


def populate_run(root, mid, run, *, tie=False, seal=True):
    markers, directories = {}, {}
    for step in (2, 4, 5):
        checkpoint = root / run / f"checkpoint-{step}"
        marker: dict[str, Any] = {
            "run_dir": str(root / run),
            "checkpoint": str(checkpoint),
            "global_step": step,
            "epoch": step / 5,
            "kind": "full" if run == "full_qa_3e" else "adapter",
            "phase": "checkpoint",
        }
        markers[step] = marker
        put(checkpoint / "snapshot-ready.json", marker)
        correct = (
            [row["id"] for row in mid]
            if step == 4 or (tie and step == 2)
            else [mid[0]["id"]]
            if step == 2
            else []
        )
        directories[step] = evaluation(
            root,
            mid,
            phase="mid-select",
            name=f"{run}-{step}",
            kind=marker["kind"],
            checkpoint=checkpoint,
            marker=marker,
            correct=correct,
            loose=[row["id"] for row in mid],
            text=f"mid{step}",
        )
    put(
        root / run / "final/snapshot-ready.json",
        {**markers[5], "checkpoint": str(root / run / "final"), "phase": "final"},
    )
    put(
        root / run / "training-report.json",
        {
            "status": "completed",
            "optimizer_steps": 5,
            "checkpointing": {"every_optimizer_steps": 2},
            "runtime_seconds": {
                "training": 120,
                "total": 130,
                "save": 2,
                "periodic_evaluation": 0,
            },
        },
    )
    best = 2 if tie else 4
    if seal:
        summary = analysis.read(directories[best] / "summary.json")
        put(
            root / "selections" / f"{run}.json",
            {
                "run": run,
                "step": best,
                "epoch": best / 5,
                "checkpoint": markers[best]["checkpoint"],
                "summary": str(directories[best] / "summary.json"),
                "strict": summary["strict"],
                "loose": summary["loose"],
                "complete_curve": True,
            },
        )
    return markers, directories, best


def test_partial_missing_not_zero_and_only_done_used(round_root):
    root, items, _ = round_root
    baseline = evaluation(root, items, correct=[])
    incomplete = root / "evaluations/full/not-published"
    put(incomplete / "summary.json", {"complete": True})
    result = analysis.collect(root)
    assert result["status"] == "partial"
    assert result["full_groups_completed"] == 1
    assert result["groups"]["baseline"]["full"]["strict"]["correct"] == 0
    assert result["groups"]["lora_qa_3e"]["full"] is None
    assert result["issues"] == []
    assert baseline.is_dir()
    analysis.emit(result, root / "analysis")
    with (root / "analysis/full-results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["strict_correct"] == "" and rows[1]["total"] == ""
    ElementTree.parse(root / "analysis/curves.svg")


def test_breakdowns_calculation_and_choice_crosses(round_root):
    root, items, _ = round_root
    evaluation(root, items, correct=["q1", "q3"], loose=["q1", "q2", "q3"])
    full = analysis.collect(root)["groups"]["baseline"]["full"]
    breakdown = full["breakdowns"]
    assert len(breakdown["content_type"]) == 5
    assert {
        row["calculation_answer"]: row["strict"]["total"]
        for row in breakdown["calculation_answer"]
    } == {"zero": 1, "nonzero": 1}
    assert {
        row["calculation_answer"]: row["strict"]["correct"]
        for row in breakdown["calculation_answer"]
    } == {"zero": 1, "nonzero": 0}
    assert (
        sum(
            row["strict"]["total"]
            for row in breakdown["category_x_question_type_x_content_type_x_choice"]
        )
        == 6
    )
    assert (
        next(
            row
            for row in breakdown["content_type_x_choice"]
            if row["content_type"] == "反查"
        )["choice"]
        is True
    )


def test_complete_requires_six_full_and_five_complete_curves(round_root):
    root, items, mid = round_root
    evaluation(root, items, name="baseline-queued")
    evaluation(root, mid, phase="mid-select", name="baseline-mid", correct=["q1"])
    for run in analysis.RUNS:
        markers, _, best = populate_run(root, mid, run)
        native = Path(markers[best]["checkpoint"])
        evaluation(
            root,
            items,
            name=run,
            kind="full",
            checkpoint=native if run == "full_qa_3e" else root / "merged" / run,
            adapter=None if run == "full_qa_3e" else native,
            marker=markers[best] if run == "full_qa_3e" else None,
            correct=["q1"],
        )
    result = analysis.collect(root)
    assert result["issues"] == []
    assert result["status"] == "complete"
    assert result["full_groups_completed"] == 6 and result["curves_completed"] == 5
    assert result["curves"]["lora_qa_3e"]["observed_points"] == 3
    assert result["curves"]["lora_qa_3e"]["training"]["training_minutes"] == 2
    assert result["curves"]["lora_qa_3e"]["final"]["step"] == 5
    (root / "evaluations/mid/lora_qa_3e-2/DONE.json").unlink()
    partial = analysis.collect(root)
    assert partial["status"] == "partial" and partial["curves_completed"] == 4


def test_best_tie_earlier_and_no_baseline_in_trained_curve(round_root):
    root, _, mid = round_root
    populate_run(root, mid, "lora_qa_3e", tie=True)
    evaluation(
        root,
        mid,
        phase="mid-select",
        name="baseline-mid",
        correct=[row["id"] for row in mid],
    )
    result = analysis.collect(root)
    curve = result["curves"]["lora_qa_3e"]
    assert curve["best"]["step"] == 2
    assert [p["step"] for p in curve["curve"]] == [2, 4, 5]


def test_projection_records_changes_and_provenance_without_text_copy(round_root):
    root, items, mid = round_root
    markers, _, best = populate_run(root, mid, "lora_qa_3e")
    evaluation(
        root,
        items,
        name="lora_qa_3e",
        kind="full",
        checkpoint=root / "merged/lora_qa_3e",
        adapter=Path(markers[best]["checkpoint"]),
        correct=["q1"],
        loose=["q1", "q3"],
        text="deployed",
    )
    before = analysis.digest(root / "evaluations/full/lora_qa_3e/predictions.jsonl")
    result = analysis.collect(root)
    projected = result["groups"]["lora_qa_3e"]["mid_projection"]
    assert projected["strict"]["full_projection"]["correct"] == 1
    assert projected["strict"]["independent_mid"]["correct"] == 2
    assert projected["strict"]["delta_correct"] == -1
    assert projected["response_text_changed"] == {"count": 2, "denominator": 2}
    assert projected["actual_submission_batch_sizes"] == {
        "full_projection": {"6": 2},
        "independent_mid": {"2": 2},
    }
    assert all(
        "content" not in row and "question" not in row
        for row in projected["difference_evidence"]
    )
    assert projected["full_weight"]["source_adapter"] == markers[best]["checkpoint"]
    assert (
        analysis.digest(root / "evaluations/full/lora_qa_3e/predictions.jsonl")
        == before
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "input_sha",
        "score_count",
        "denominator",
        "wrong_phase",
        "wrong_grader",
        "wrong_version",
        "raw_content",
        "raw_kind",
        "missing_raw_row",
        "duplicate_id",
    ],
)
def test_invalid_published_results_audited_not_accepted(round_root, mutation):
    root, items, _ = round_root
    directory = evaluation(root, items, correct=["q1"])
    summary = analysis.read(directory / "summary.json")
    if mutation == "input_sha":
        summary["input_sha256"] = "bad"
    elif mutation == "score_count":
        summary["strict"] = analysis.metric(2, 6)
    elif mutation == "denominator":
        summary["strict"]["total"] = 5
    elif mutation == "wrong_phase":
        summary["phase"] = "mid-select"
    elif mutation == "wrong_grader":
        summary["scoring_sha256"] = "bad"
    elif mutation == "wrong_version":
        summary["typed_wrapper_version"] = "changed"
    else:
        path = directory / "predictions.jsonl"
        rows = [analysis.loads(line) for line in path.read_text().splitlines()]
        if mutation == "raw_content":
            rows[0]["content"] = "changed"
        elif mutation == "raw_kind":
            rows[0]["kind"] = "adapter"
        elif mutation == "missing_raw_row":
            rows.pop()
        else:
            rows[1]["id"] = rows[0]["id"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    put(directory / "summary.json", summary)
    result = analysis.collect(root)
    assert result["full_groups_completed"] == 0
    assert result["status"] == "partial" and result["issues"]


def test_duplicate_full_is_not_auto_selected(round_root):
    root, items, _ = round_root
    evaluation(root, items, name="baseline-a", correct=["q1"])
    evaluation(root, items, name="baseline-b", correct=["q1", "q2"])
    result = analysis.collect(root)
    assert result["groups"]["baseline"]["status"] == "ambiguous"
    assert result["groups"]["baseline"]["full"] is None


def test_sealed_selection_mismatch_stays_partial(round_root):
    root, _, mid = round_root
    populate_run(root, mid, "lora_qa_3e")
    path = root / "selections/lora_qa_3e.json"
    seal = analysis.read(path)
    seal["step"] = 2
    put(path, seal)
    result = analysis.collect(root)
    assert result["curves"]["lora_qa_3e"]["status"] == "invalid"
    assert result["issues"]


def test_frozen_input_tampering_is_fatal(round_root):
    root, _, _ = round_root
    path = root / "input/exam.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA"):
        analysis.collect(root)


def test_time_exports_keep_loop_and_total_markdown_uses_total(round_root):
    root, _, mid = round_root
    populate_run(root, mid, "lora_qa_3e")
    result = analysis.collect(root)
    analysis.emit(result, root / "analysis")
    exported = analysis.read(root / "analysis/RESULTS.json")
    timing = exported["curves"]["lora_qa_3e"]["training"]
    assert timing["training_seconds"] == 120
    assert timing["total_seconds"] == 130
    assert timing["training_minutes"] == 2
    assert timing["total_minutes"] == pytest.approx(130 / 60)
    assert (
        "runtime_seconds.training" in exported["time_definitions"]["training_minutes"]
    )
    assert "runtime_seconds.total" in exported["time_definitions"]["total_minutes"]
    with (root / "analysis/full-results.csv").open() as stream:
        rows = {row["run"]: row for row in csv.DictReader(stream)}
    assert float(rows["lora_qa_3e"]["training_minutes"]) == 2
    assert float(rows["lora_qa_3e"]["total_minutes"]) == pytest.approx(130 / 60)
    assert rows["baseline"]["training_minutes"] == ""
    assert rows["baseline"]["total_minutes"] == ""
    assert rows["lora_entity_3e"]["training_minutes"] == ""
    assert rows["lora_entity_3e"]["total_minutes"] == ""
    markdown = (root / "analysis/RESULTS.md").read_text()
    assert "总耗时分钟" in markdown
    assert "预处理、模型载入、训练循环及最终保存" in markdown
    main_row = next(
        line for line in markdown.splitlines() if line.startswith("| lora_qa_3e |")
    )
    assert "| 2.17 |" in main_row
    assert "| 2.00 |" not in main_row


def test_missing_total_is_not_replaced_by_training_time(round_root):
    root, _, mid = round_root
    populate_run(root, mid, "lora_qa_3e")
    path = root / "lora_qa_3e/training-report.json"
    report = analysis.read(path)
    del report["runtime_seconds"]["total"]
    put(path, report)
    result = analysis.collect(root)
    assert result["curves"]["lora_qa_3e"]["training"]["training_minutes"] == 2
    assert result["curves"]["lora_qa_3e"]["training"]["total_minutes"] is None
    analysis.emit(result, root / "analysis")
    with (root / "analysis/full-results.csv").open() as stream:
        row = next(row for row in csv.DictReader(stream) if row["run"] == "lora_qa_3e")
    assert float(row["training_minutes"]) == 2
    assert row["total_minutes"] == ""
    main_row = next(
        line
        for line in (root / "analysis/RESULTS.md").read_text().splitlines()
        if line.startswith("| lora_qa_3e |")
    )
    assert "| — |" in main_row
    assert "| 2.00 |" not in main_row


def test_cli_is_one_shot_cpu_and_does_not_import_prohibited_components(round_root):
    root, _, _ = round_root
    assert analysis.main(["--root", str(root)]) == 0
    assert analysis.read(root / "analysis/RESULTS.json")["status"] == "partial"
    tree = ast.parse(Path(analysis.__file__).read_text())
    imports = [
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ]
    imports += [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    assert not any(
        name.startswith(
            (
                "torch",
                "vllm",
                "eval",
                "sim",
                "datagen",
                "train.sft.knowledge.full_round1_eval",
            )
        )
        for name in imports
    )
