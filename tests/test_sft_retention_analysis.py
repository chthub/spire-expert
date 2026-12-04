"""记忆实验汇总不重复计分，曲线保留严格／宽松口径。"""

import json
from pathlib import Path

import pytest

from train.sft.knowledge.retention_analysis import (
    curve_rows,
    curves_svg,
    gather_predictions,
)


def snapshot(root: Path, run: str, directory: str, phase: str, *, complete=True):
    target = root / run / "periodic-eval" / directory
    target.mkdir(parents=True)
    row = {
        "global_step": 125,
        "epoch": 5,
        "set_name": "exam",
        "id": "q",
        "phase": phase,
        "content": phase,
    }
    (target / "predictions.jsonl").write_text(json.dumps(row) + "\n")
    if complete:
        (target / "event.json").write_text("{}")
    return row


def test_gather_uses_completed_snapshots_distinct_models_and_final_priority(tmp_path):
    snapshot(tmp_path, "a", "1-periodic", "periodic")
    snapshot(tmp_path, "a", "2-final", "final")
    snapshot(tmp_path, "b", "1-periodic", "periodic")
    snapshot(tmp_path, "b", "2-partial", "final", complete=False)
    (tmp_path / "a/training-report.json").write_text('{"epochs_completed":5}')
    rows, reports = gather_predictions(tmp_path)
    assert len(rows) == 2
    assert {row["model"]: row["content"] for row in rows} == {
        "a": "final",
        "b": "periodic",
    }
    assert reports == {"a": {"epochs_completed": 5}}


def test_gather_rejects_missing_completed_generation(tmp_path):
    snapshot(tmp_path, "a", "partial", "periodic", complete=False)
    with pytest.raises(ValueError, match="已完成"):
        gather_predictions(tmp_path)


def row(model="a", epoch=5, total=99):
    return {
        "model": model,
        "epoch": epoch,
        "strict_correct": 50,
        "loose_correct": 60,
        "entity_denominator": total,
    }


def test_svg_keeps_both_metrics_and_escapes_model_names():
    svg = curves_svg([row("<model>", 0), row("<model>", 5)])
    assert "严格正确率" in svg and "宽松正确率" in svg
    assert "&lt;model&gt;" in svg and "<model>" not in svg
    assert svg.count("<polyline") == 2
    assert "nan" not in svg.lower()


def test_svg_requires_full_entity_denominator():
    with pytest.raises(ValueError, match="99"):
        curves_svg([row(total=98)])


def test_curve_rows_distinguish_unscheduled_original_questions():
    metric = {"strict": {"correct": 1}, "loose": {"correct": 2}, "observed": 99}
    data = {
        "snapshots": [
            {
                "model": "a",
                "epoch": 0,
                "global_step": 0,
                "sets": {
                    "exam": {
                        "entity": metric,
                        "public_engine": {**metric, "observed": 8},
                    },
                    "training_qa": {"all": {"status": "not_scheduled", "observed": 0}},
                },
            }
        ]
    }
    actual = curve_rows(data)[0]
    assert actual["original_status"] == "not_scheduled"
    assert actual["original_key_correct"] is None
    assert actual["original_denominator"] == 0
