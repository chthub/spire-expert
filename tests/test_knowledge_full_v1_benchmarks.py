"""辅助闭卷协议克隆的输入与发布边界。"""

from pathlib import Path

import pytest

from datagen.knowledge import full_v1 as v1


def source_files(directory: Path) -> None:
    item = {
        "id": "exam/application",
        "category": "cards",
        "character": "ironclad",
        "entity_id": "ANGER",
        "question_type": "application",
        "question": "基础伤害6，力量2，无其他修正，伤害多少？",
        "answer": 8,
        "metadata": {"game_version": "v0.111.0"},
    }
    for name in ("paired_exam.jsonl", "transfer_exam.jsonl"):
        v1.full.write_jsonl(directory / name, [item])


def test_revised_benchmarks_preserve_sources_and_gold(tmp_path: Path) -> None:
    source, output = tmp_path / "old", tmp_path / "new"
    source_files(source)
    before = v1.hashes(source)
    receipt = v1.revised_benchmarks(output, source)
    assert v1.hashes(source) == before
    assert [r["policy_changed_questions"] for r in receipt["datasets"]] == [1, 1]
    for name in ("paired_exam.jsonl", "transfer_exam.jsonl"):
        old, new = v1.read_rows(source / name)[0], v1.read_rows(output / name)[0]
        assert old["question"] == new["question"]
        assert old["answer"] == new["answer"]
        assert new["metadata"]["answer_policy"] == v1.CALCULATION_POLICY
    with pytest.raises(FileExistsError):
        v1.revised_benchmarks(output, source)


def test_revised_benchmarks_refuse_source_output_collision(tmp_path: Path) -> None:
    source_files(tmp_path)
    before = v1.hashes(tmp_path)
    with pytest.raises(ValueError, match="覆盖"):
        v1.revised_benchmarks(tmp_path, tmp_path)
    assert v1.hashes(tmp_path) == before
