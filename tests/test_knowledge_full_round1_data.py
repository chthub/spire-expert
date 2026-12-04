import json
from collections import Counter

import pytest

from train.sft.knowledge import full_round1_data as data


def test_allocation_exact_proportional_and_minimum():
    populations = {
        ("cards", "number"): 999,
        ("cards", "rule"): 1,
        ("monsters", "hp_change"): 100,
    }
    allocated = data.allocate(populations, 100)
    assert sum(allocated.values()) == 100
    assert all(1 <= allocated[key] <= populations[key] for key in populations)
    assert allocated[("cards", "number")] == 90


@pytest.mark.parametrize("size", [0, 1, 1200])
def test_invalid_sample_size(size):
    with pytest.raises(ValueError):
        data.allocate({("a", "b"): 10, ("c", "d"): 10}, size)


def test_sample_preserves_native_records_and_source_lines(tmp_path):
    records = [
        {
            "id": str(i),
            "category": "cards" if i < 20 else "monsters",
            "question_type": "number" if i % 2 else "hp_change",
            "question": "测试",
            "answer": i,
        }
        for i in range(30)
    ]
    source = tmp_path / "exam.jsonl"
    source.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    )
    (tmp_path / "freeze_manifest.json").write_text(
        json.dumps({"files": {"exam.jsonl": {"sha256": data.sha256(source)}}})
    )
    first = data.sample_mid(tmp_path, size=10)
    before = (tmp_path / "mid_exam.jsonl").read_bytes()
    second = data.sample_mid(tmp_path, size=10)
    assert first == second
    assert before == (tmp_path / "mid_exam.jsonl").read_bytes()
    assert first["size"] == 10
    assert all(s["selected"] >= 1 for s in first["strata"])
    assert data.questions(tmp_path / "mid_exam.jsonl") == [
        records[n - 1] for n in first["source_line_numbers_1_based"]
    ]
    assert Counter(first["selected_ids"]).most_common(1)[0][1] == 1
    assert first["training_eligible"] is False


def test_existing_mid_is_never_silently_overwritten(tmp_path):
    source = tmp_path / "exam.jsonl"
    source.write_text(
        '{"id":"x","category":"cards","question_type":"number","answer":1}\n'
    )
    (tmp_path / "freeze_manifest.json").write_text(
        json.dumps({"files": {"exam.jsonl": {"sha256": data.sha256(source)}}})
    )
    (tmp_path / "mid_exam.jsonl").write_text("different\n")
    with pytest.raises(ValueError, match="禁止覆盖"):
        data.sample_mid(tmp_path, size=1)


def test_verify_detects_byte_change(tmp_path):
    source = tmp_path / "qa.jsonl"
    source.write_text("original")
    (tmp_path / "freeze_manifest.json").write_text(
        json.dumps({"files": {"qa.jsonl": {"sha256": data.sha256(source)}}})
    )
    data.verify(tmp_path)
    source.write_text("changed")
    with pytest.raises(ValueError, match="SHA"):
        data.verify(tmp_path)


@pytest.mark.parametrize(
    ("native", "expected"),
    [
        ("number", "单点数值"),
        ("hp_values", "单点数值"),
        ("hp_change", "计算应用"),
        ("upgrade", "计算应用"),
        ("reverse", "反查"),
        ("effect", "介绍"),
        ("hp_boundary", "判断/规则"),
    ],
)
def test_content_dimensions_follow_actual_question(native, expected):
    assert data.content_type({"question_type": native}) == expected


def test_freeze_copies_and_verifies_then_ignores_later_source_changes(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    source.mkdir()
    counts = dict.fromkeys(data.EXPECTED_COUNTS, 1)
    monkeypatch.setattr(data, "EXPECTED_COUNTS", counts)
    for name in data.COPY_FILES:
        (source / name).write_text("{}\n" if name.endswith(".jsonl") else "metadata")
    (source / "validation.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "file_sha256": {name: data.sha256(source / name) for name in counts},
            }
        )
    )
    (source / "config_manifests.json").write_text(
        json.dumps({"qa_only": {"trainer_ready": True}})
    )
    root = tmp_path / "frozen"
    manifest = data.freeze(source, root)
    assert manifest["status"] == "frozen"
    assert (root / "input/scoring/knowledge_exam.py").is_file()
    (source / "qa.jsonl").write_text("future rework")
    assert data.freeze(source, root) == manifest
    assert (root / "input/qa.jsonl").read_text() == "{}\n"


def test_freeze_rejects_unready_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "BUILDING").touch()
    (source / "validation.json").write_text('{"status":"passed"}')
    (source / "config_manifests.json").write_text('{"qa_only":{"trainer_ready":false}}')
    with pytest.raises(ValueError, match="ready"):
        data.freeze(source, tmp_path / "root")
