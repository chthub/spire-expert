"""新旧 closed set 隔离：只消费合成文本，不加载模型、rubric 或 GPU。"""

from __future__ import annotations

import json

import pytest

from eval import knowledge_exam as exam
from train.sft.knowledge import retention


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def question(identifier="same", answer=6, **extra):
    return {
        "id": identifier,
        "category": "cards",
        "question_type": "numeric",
        "character": None,
        "question": "旧题？",
        "answer": answer,
        **extra,
    }


@pytest.fixture
def data_dir(tmp_path):
    write_jsonl(tmp_path / "exam.jsonl", [question()])
    write_jsonl(
        tmp_path / "explanation_exam.jsonl", [question("engine", category="engine")]
    )
    write_jsonl(
        tmp_path / "paired_exam.jsonl",
        [
            question(answer=9, question="修订题？"),
            question("engine", answer=10, category="engine", question="修订引擎题？"),
        ],
    )
    write_jsonl(
        tmp_path / "transfer_exam.jsonl", [question(answer=2, question="留出参数题？")]
    )
    write_jsonl(
        tmp_path / "qa.jsonl",
        [
            {
                "id": "train1",
                "prompt": [{"role": "user", "content": "训练问题"}],
                "completion": [{"role": "assistant", "content": "训练标准答案"}],
                "metadata": {"answer_value": "不应在closed评分时尝试构建rubric"},
            }
        ],
    )
    # 辅助和开放题不在本轮自动评分范围，不能自动当作额外 closed set 读入。
    (tmp_path / "auxiliary_exam.jsonl").write_text("not auto-scored\n")
    (tmp_path / "open_exam.jsonl").write_text("not auto-scored\n")
    return tmp_path


def record(set_name, identifier="same", answer=6, **extra):
    return {
        "set_name": set_name,
        "id": identifier,
        "content": json.dumps({"答案": answer}, ensure_ascii=False),
        "finish_reason": "stop",
        "epoch": 1,
        "global_step": 2,
        **extra,
    }


def test_load_data_adds_only_available_closed_sets_and_keeps_ids_local(data_dir):
    data = retention.load_data(data_dir)
    assert list(data) == ["exam", "training_qa", "paired", "transfer"]
    assert data["exam"][0]["answer"] == 6
    assert data["paired"][0]["answer"] == 9
    assert data["transfer"][0]["answer"] == 2
    for filename in retention.EXTRA_CLOSED_SETS.values():
        (data_dir / filename).unlink()
    assert list(retention.load_data(data_dir)) == ["exam", "training_qa"]


def test_closed_spec_does_not_read_QA_or_build_rubrics(data_dir, monkeypatch):
    (data_dir / "qa.jsonl").unlink()
    monkeypatch.setattr(
        retention,
        "build_rubrics",
        lambda *args: pytest.fail("closed-only 不得构建rubric"),
    )
    spec = retention.prepare_spec(data_dir, closed_only=True)
    assert set(spec["sets"]) == {"exam", "paired", "transfer"}
    data = retention.load_data(data_dir, include_training=False)
    for name, entries in spec["sets"].items():
        assert [entry["messages"] for entry in entries] == [
            exam.build_messages(item) for item in data[name]
        ]
        assert all(entry["max_new_tokens"] == 1024 for entry in entries)
        assert all(
            set(entry) == {"id", "messages", "max_new_tokens"} for entry in entries
        )
    assert not (data_dir / "training-rubrics.json").exists()


def test_all_closed_sets_use_frozen_grader_and_correct_per_set_answers(
    data_dir, monkeypatch
):
    monkeypatch.setattr(
        retention, "load_rubrics", lambda *args: pytest.fail("不得加载训练原题rubric")
    )
    raw = [
        record("exam"),
        record("exam", "engine"),
        record("paired", answer=9),
        record("paired", "engine", answer=10),
        record("transfer", answer=2),
    ]
    rows, summary = retention.score_records(data_dir, raw)
    assert (
        summary["loose_grader_version"]
        == exam.LOOSE_GRADER_VERSION
        == "retention-extract-v2"
    )
    assert len(rows) == 5
    assert all(row["strict"]["correct"] and row["loose"]["correct"] for row in rows)
    sets = summary["snapshots"][0]["sets"]
    for name, count in (("exam", 2), ("paired", 2), ("transfer", 1)):
        assert sets[name]["all"]["expected"] == count
        assert sets[name]["all"]["strict"]["accuracy_denominator"] == count
        assert sets[name]["entity"]["expected"] == 1
    assert sets["exam"]["public_engine"]["expected"] == 1
    assert sets["paired"]["public_engine"]["expected"] == 1
    assert sets["transfer"]["public_engine"]["expected"] == 0
    assert sets["transfer"]["public_engine"]["strict"]["accuracy"] is None
    assert sets["training_qa"]["all"]["status"] == "not_scheduled"
    assert "strict" not in sets["training_qa"]["all"]
    assert not (data_dir / "training-rubrics.json").exists()


def test_same_id_in_extra_set_uses_new_messages_and_truncation_policy(data_dir):
    data = retention.load_data(data_dir)
    with pytest.raises(ValueError, match="messages"):
        retention.score_records(
            data_dir,
            [record("paired", answer=9, messages=exam.build_messages(data["exam"][0]))],
        )
    rows, summary = retention.score_records(
        data_dir,
        [
            record("paired", answer=9, finish_reason="length"),
            record("transfer", answer=2),
        ],
    )
    assert rows[0]["strict"]["correct"] is False
    assert rows[0]["loose"]["correct"] is True
    assert summary["snapshots"][0]["sets"]["paired"]["all"]["truncated"] == 1
    assert rows[1]["strict"]["correct"] is True


def test_duplicate_ids_rejected_within_set_but_not_across_sets(data_dir):
    rows, _ = retention.score_records(
        data_dir,
        [record("exam"), record("paired", answer=9), record("transfer", answer=2)],
    )
    assert len(rows) == 3
    with pytest.raises(ValueError, match="重复"):
        retention.score_records(
            data_dir, [record("paired", answer=9), record("paired", answer=9)]
        )
    write_jsonl(data_dir / "transfer_exam.jsonl", [question(), question()])
    with pytest.raises(ValueError, match="重复"):
        retention.load_data(data_dir)


def test_closed_prepare_and_score_cli_round_trip(data_dir, monkeypatch):
    monkeypatch.setattr(
        retention, "load_rubrics", lambda *args: pytest.fail("closed-only 不加载rubric")
    )
    assert (
        retention.main(["prepare", "--data-dir", str(data_dir), "--closed-only"]) == 0
    )
    spec = json.loads((data_dir / "eval-spec.json").read_text())
    assert set(spec["sets"]) == {"exam", "paired", "transfer"}
    raw = data_dir / "predictions.jsonl"
    write_jsonl(
        raw, [record("exam"), record("paired", answer=9), record("transfer", answer=2)]
    )
    target = data_dir / "summary.json"
    assert (
        retention.main(
            [
                "score",
                "--data-dir",
                str(data_dir),
                "--input",
                str(raw),
                "--output",
                str(target),
            ]
        )
        == 0
    )
    summary = json.loads(target.read_text())
    assert summary["records"] == 3
    assert summary["snapshots"][0]["sets"]["paired"]["all"]["strict"]["correct"] == 1
    assert target.with_suffix(".graded.jsonl").is_file()
