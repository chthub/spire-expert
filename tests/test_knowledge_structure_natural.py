"""自然问法、短答案格式与来源覆盖的跨类别公共校验。"""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.structure import characters, full, natural, short_answers
from datagen.knowledge.structure.natural_characters import rewrite


def test_five_characters_all_facts_have_ten_distinct_questions() -> None:
    records = [natural.rewrite_record(row) for row in characters.build_full_records()]
    assert len(records) == 5
    assert sum(len(row["qa"]) for row in records) == 640
    for row in records:
        quality = natural.validate_record(row)
        assert quality["min_questions_per_fact"] == 10
        assert quality["question_kinds"]["boolean"] > 0
        assert quality["question_kinds"]["scenario"] > 0
        assert natural.rewrite_record(row) == row
        for qa in row["qa"]:
            assert not any(
                word in qa["question"] or word in qa["answer"]
                for word in natural.FORBIDDEN
            )
    gold = [
        qa for row in records for qa in row["qa"] if qa["fact_id"].endswith("/gold")
    ]
    assert len(gold) == 50
    assert all("涅奥" not in qa["answer"] for qa in gold)


def test_character_scenarios_keep_creation_and_resource_conditions() -> None:
    rows = [qa for record in characters.build_full_records() for qa in rewrite(record)]
    energy = [
        qa
        for qa in rows
        if qa["fact_id"].endswith("/energy") and "有3能量" in qa["question"]
    ]
    assert len(energy) == 15
    assert all("没有其他能量增减" in qa["question"] for qa in energy)
    creates = [
        qa for qa in rows if "首次打出未升级淬炼刀刃会生成什么牌" in qa["question"]
    ]
    assert len(creates) == 1 and "还没有君王之剑" in creates[0]["question"]
    existing = next(qa for qa in rows if "再打淬炼刀刃会多造一把吗" in qa["question"])
    assert existing["format_answer"] == "否"


def test_character_rewrite_keeps_source_record_unchanged() -> None:
    row = characters.build_full_records()[0]
    before = deepcopy(row)
    qas = rewrite(row)
    assert row == before
    assert len(qas) == 110
    assert {idx for qa in qas for idx in qa["source_qa_indices"]} <= set(
        range(len(row["qa"]))
    )


@pytest.mark.parametrize(
    "item",
    [
        {
            "question": "有几个？",
            "answer_type": "number",
            "format_answer": "一共有十个。",
        },
        {
            "question": "它叫什么？",
            "answer_type": "name",
            "format_answer": "它叫甲。还会触发另一个效果。",
        },
        {"question": "有哪些？", "answer_type": "names", "format_answer": []},
        {
            "question": "会触发吗？",
            "answer_type": "boolean",
            "format_answer": "不会，除非有其他效果。",
        },
        {
            "question": "哪个？",
            "answer_type": "choice",
            "format_answer": "AB",
            "choices": dict(zip("ABCD", ["甲", "乙", "丙", "丁"], strict=True)),
        },
        {
            "question": "为什么？",
            "answer_type": "explanation",
            "format_answer": "一整段解释。",
        },
        {
            "question": "有几层？什么时候减？",
            "answer_type": "number",
            "format_answer": 3,
        },
    ],
)
def test_reject_long_or_invalid_format_answers(item: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        natural.validate_short(item)


def test_all_short_formats_keep_only_typed_values_and_never_format_explanations(
    tmp_path: Path,
) -> None:
    exported = full.export(characters.build_full_records(), tmp_path)
    rows = exported["qa"]
    formats = Counter(row["metadata"]["response_format"] for row in rows)
    assert len(rows) == 320
    assert len(rows) - formats["natural"] == round(len(rows) * 0.3)
    assert any(fmt.startswith("json_") for fmt in formats)
    assert formats["number"] > 0 and formats["yes_no"] > 0
    assert formats["choice_letter"] > 0 and formats["name"] > 0
    for row in rows:
        meta = row["metadata"]
        answer = row["completion"][0]["content"]
        if meta["response_format"] == "natural":
            continue
        assert meta["answer_type"] != "explanation"
        if meta["response_format"].startswith("json_"):
            parsed = json.loads(answer)
            assert set(parsed) == {meta["json_key"]}
            value = parsed[meta["json_key"]]
            assert value == meta["response_value"]
            if isinstance(value, str):
                assert len(value) <= 32 and not any(c in value for c in "。；\n")
        elif meta["response_value_type"] == "names":
            assert answer == "、".join(meta["response_value"])
        else:
            assert answer == str(meta["response_value"])
        if "format_choices" in meta:
            assert set(meta["format_choices"]) == set("ABCD")
            assert len(set(meta["format_choices"].values())) == 4
            assert meta["response_value"] in meta["format_choices"]


def test_formatting_selection_is_reproducible_and_shortage_does_not_format_long_answers() -> (
    None
):
    rows = []
    items = {}
    for i in range(10):
        ident = str(i)
        row = {
            "id": ident,
            "prompt": [{"content": "有几张？"}],
            "completion": [{"content": "10张。"}],
            "metadata": {"response_format": "natural"},
        }
        item = (
            {"question": "有几张？", "answer_type": "number", "format_answer": 10}
            if i == 0
            else {"question": "为什么？", "answer_type": "explanation"}
        )
        rows.append(row)
        items[ident] = item
    duplicate = deepcopy(rows)
    report = short_answers.apply(rows, items)
    assert short_answers.apply(duplicate, items) == report
    assert duplicate == rows
    assert report["formatted_qa"] == report["eligible_short_qa"] == 1
    assert report["target_formatted_qa"] == 3


def test_random_samples_are_actual_rows_and_cover_two_per_category() -> None:
    rows = []
    for category in full.preview.CATEGORIES:
        for i in range(7):
            rows.append(
                {
                    "id": f"{category}/{i}",
                    "metadata": {"category": category},
                    "prompt": [{"content": f"问题{i}？"}],
                    "completion": [{"content": f"答案{i}。"}],
                }
            )
    result = full.random_samples(rows)
    assert result == full.random_samples(rows)
    assert len(result["rows"]) == 12
    assert Counter(row["category"] for row in result["rows"]) == dict.fromkeys(
        full.preview.CATEGORIES, 2
    )
    originals = {row["id"]: row for row in rows}
    for row in result["rows"]:
        assert row["question"] == originals[row["id"]]["prompt"][-1]["content"]
        assert row["answer"] == originals[row["id"]]["completion"][0]["content"]
