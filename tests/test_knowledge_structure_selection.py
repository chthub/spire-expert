"""完整候选保留、每事实少量入训及模板隔离。"""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.structure import characters, full, selection


def _candidates(facts: int = 3) -> list[dict[str, Any]]:
    kinds = ("direct", "boolean", "scenario", "comparison", "reverse")
    return [
        {
            "id": f"{fact}/{index}",
            "prompt": [{"content": f"事实{fact}的{index}号问题？"}],
            "completion": [{"content": "原答案。"}],
            "metadata": {
                "fact_id": f"fact/{fact}",
                "category": "character_basics",
                "question_kind": kinds[index % 5],
                "answer_type": "explanation" if index % 5 == 0 else "number",
            },
        }
        for fact in range(facts)
        for index in range(10)
    ]


def test_select_five_per_fact_covers_styles_and_preserves_all_candidates() -> None:
    rows = _candidates()
    original = deepcopy(rows)
    training, unused = selection.select(rows)
    assert (training, unused) == selection.select(deepcopy(original))
    assert Counter(row["metadata"]["fact_id"] for row in training) == dict.fromkeys(
        ("fact/0", "fact/1", "fact/2"), 5
    )
    assert len(training) == len(unused) == 15
    assert {row["id"] for row in training}.isdisjoint(row["id"] for row in unused)
    assert {row["id"] for row in training + unused} == {row["id"] for row in original}
    originals = {row["id"]: row for row in original}
    for row in training + unused:
        assert row["prompt"] == originals[row["id"]]["prompt"]
        assert row["completion"] == originals[row["id"]]["completion"]
    for fact in ("fact/0", "fact/1", "fact/2"):
        subset = [row for row in training if row["metadata"]["fact_id"] == fact]
        assert {row["metadata"]["question_kind"] for row in subset} == {
            "direct",
            "boolean",
            "scenario",
            "comparison",
            "reverse",
        }
        assert any(row["metadata"]["answer_type"] == "explanation" for row in subset)
    assert all(
        row["metadata"]["training_eligible"]
        and row["metadata"]["template_split"] == "train"
        for row in training
    )
    assert all(
        not row["metadata"]["training_eligible"]
        and row["metadata"]["template_split"] == "template_pool"
        for row in unused
    )
    stats = selection.statistics(training)["character_basics"]
    assert stats["facts"] == 3 and stats["qa"] == 15
    assert stats["min_questions_per_fact"] == stats["max_questions_per_fact"] == 5
    assert stats["non_direct_qa"] == stats["short_answer_candidates"] == 12


def test_select_retains_two_non_direct_questions_when_only_one_style_available() -> (
    None
):
    rows = _candidates(1)
    for index, row in enumerate(rows):
        row["metadata"]["question_kind"] = "direct" if index < 6 else "boolean"
    selected, _ = selection.select(rows)
    assert sum(row["metadata"]["question_kind"] != "direct" for row in selected) >= 2


def test_prefer_unused_question_texts_across_records() -> None:
    rows = _candidates(2)
    for row in rows:
        row["prompt"][-1]["content"] = f"共享问题{row['id'].split('/')[-1]}？"
    selected, _ = selection.select(rows)
    assert (
        len({row["prompt"][-1]["content"] for row in selected}) == len(selected) == 10
    )


def test_reject_insufficient_candidates() -> None:
    with pytest.raises(ValueError, match="候选不足"):
        selection.select(_candidates(1)[:4])


def test_export_keeps_complete_character_candidates_with_selected_indices(
    tmp_path: Path,
) -> None:
    exported = full.export(characters.build_full_records(), tmp_path)
    unused = [
        json.loads(line)
        for line in (tmp_path / "qa_template_pool.jsonl").read_text().splitlines()
    ]
    evidence = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in (tmp_path / "records.jsonl").read_text().splitlines()
        )
    }
    assert len(exported["qa"]) == len(unused) == 320
    assert sum(len(row["qa"]) for row in evidence.values()) == 640
    for row in exported["qa"]:
        meta = row["metadata"]
        assert (
            meta["item_index"]
            in evidence[meta["record_id"]]["metadata"]["training_qa_indices"]
        )
    for row in unused:
        meta = row["metadata"]
        assert not meta["training_eligible"]
        assert (
            meta["item_index"]
            not in evidence[meta["record_id"]]["metadata"]["training_qa_indices"]
        )
        assert (
            row["prompt"][-1]["content"]
            == evidence[meta["record_id"]]["qa"][meta["item_index"]]["question"]
        )
        assert meta["response_format"] == "natural"
