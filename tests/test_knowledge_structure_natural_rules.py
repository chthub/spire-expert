"""两类规则的自然问答：逐事实十问、源答案组覆盖及18个数值条件。"""

from __future__ import annotations

import copy
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.structure import natural_rules, natural_terms, rules, world

Record = dict[str, Any]


@pytest.fixture(scope="module")
def records() -> list[Record]:
    return rules.build_full_records() + [
        r for r in world.build_full_records() if r["category"] == "encounter_rules"
    ]


@pytest.fixture(scope="module")
def rewritten(records: list[Record]) -> dict[str, list[Record]]:
    return {r["id"]: natural_rules.rewrite(r) for r in records}


def test_exact_scope_and_original_records_unchanged(records: list[Record]) -> None:
    before = copy.deepcopy(records)
    assert len(records) == 31
    assert sum(r["category"] == "general_rules" for r in records) == 29
    assert sum(r["category"] == "encounter_rules" for r in records) == 2
    for record in records:
        assert natural_rules.rewrite(record) == natural_rules.rewrite(record)
    assert records == before


def test_each_fact_has_ten_distinct_substantive_questions(
    rewritten: dict[str, list[Record]],
) -> None:
    fact_count = 0
    qa_count = 0
    kinds = {"direct", "boolean", "comparison", "scenario", "reverse"}
    for record_id, rows in rewritten.items():
        assert len({r["question"] for r in rows}) == len(rows)
        by_fact: dict[str, list[Record]] = defaultdict(list)
        for row in rows:
            assert row["question_kind"] in kinds
            assert row["fact_id"].startswith(record_id + ".")
            by_fact[row["fact_id"]].append(row)
        for fact, questions in by_fact.items():
            fact_count += 1
            assert len(questions) >= 10, fact
            assert len({q["question"] for q in questions}) == len(questions)
            assert (
                sum(q["question_kind"] in kinds - {"direct"} for q in questions) * 10
                >= len(questions) * 4
            )
            assert any(q["question_kind"] == "boolean" for q in questions)
            assert all(fact not in q["question"] + q["answer"] for q in questions)
        qa_count += len(rows)
    assert fact_count == 61
    assert qa_count == 617


def test_every_original_answer_group_has_source_indices(
    records: list[Record], rewritten: dict[str, list[Record]]
) -> None:
    for record in records:
        covered_answers = set()
        for row in rewritten[record["id"]]:
            indices = row["source_qa_indices"]
            assert isinstance(indices, list) and indices
            assert all(type(i) is int and 0 <= i < len(record["qa"]) for i in indices)
            covered_answers.update(record["qa"][i]["answer"] for i in indices)
        assert covered_answers == {q["answer"] for q in record["qa"]}


def test_short_answer_types_are_true_short_answers(
    rewritten: dict[str, list[Record]],
) -> None:
    supported = {"number", "name", "names", "boolean", "choice", "explanation"}
    for rows in rewritten.values():
        for row in rows:
            assert isinstance(row["question"], str) and isinstance(row["answer"], str)
            assert len(row["answer"]) <= 90
            answer_type = row.get("answer_type", "explanation")
            assert answer_type in supported
            if answer_type == "explanation":
                assert "format_answer" not in row
                continue
            value = row["format_answer"]
            if answer_type == "number":
                assert type(value) in {int, float}
                assert math.isfinite(value)
                assert row["answer"] == str(value)
            elif answer_type == "boolean":
                assert value in {"是", "否"}
                assert row["answer"].startswith(value)
            elif answer_type == "name":
                assert type(value) is str and 0 < len(value) <= 12
                assert row["answer"] == value
            elif answer_type == "names":
                assert isinstance(value, list) and value
                assert all(type(name) is str and name for name in value)
            else:
                assert value in "ABCD"
                assert set(row["choices"]) == set("ABCD")
    rows = rewritten["structure.rules.ascension_6"]
    pair = next(q for q in rows if "两个进阶的下一次删牌价格分别" in q["question"])
    assert pair["answer_type"] == "explanation" and "format_answer" not in pair


def test_player_language_and_independent_exam_questions(
    records: list[Record], rewritten: dict[str, list[Record]]
) -> None:
    banned = (
        "谈到",
        "我有个问题",
        "我想弄清",
        "请围绕",
        "帮我核对",
        "完整信息",
        "具体规则是什么",
        "出现位置与分类",
        "附魔目标与叠加",
        "生产实现",
        "源码",
        "字段",
        "format_answer",
        "JSON",
    )
    for record in records:
        exams = {q["question"] for q in record["exam"]}
        original_answers = {q["answer"] for q in record["qa"]}
        for row in rewritten[record["id"]]:
            assert row["question"] not in exams
            visible = row["question"] + row["answer"]
            assert not re.search(r"[A-Za-z_]", visible)
            assert not any(phrase in visible for phrase in banned)
            assert not row["question"].startswith(record["title"] + "：")
            assert len(row["answer"]) < 90
            assert row["answer"] not in {a for a in original_answers if len(a) > 45}


def test_all_18_numerical_conditions_preserved(
    records: list[Record], rewritten: dict[str, list[Record]]
) -> None:
    case_count = 0
    for record in records:
        metadata = record["metadata"]
        for i, case in enumerate(metadata.get("calculation_cases", [])):
            case_count += 1
            rows = [
                q
                for q in rewritten[record["id"]]
                if q.get("calculation_case_index") == i
            ]
            assert len(rows) == 10
            assert len({q["fact_id"] for q in rows}) == 1
            index = metadata["calculation_qa_indices"][i]
            assert all(q["source_qa_indices"] == [index] for q in rows)
            group = metadata["calculation_group"]
            assert all(q["calculation_group"] == group for q in rows)
            values = {q["format_answer"] for q in rows if q["answer_type"] == "number"}
            expected_keys = {
                "hand": ["drawn", "overflow"],
                "shuffle": ["answer"],
                "damage": ["damage", "hp_loss"],
                "block": ["answer"],
                "ascension_low": ["healed", "after"],
                "ascension_mid": ["normal", "advanced"],
            }[group]
            assert {case[k] for k in expected_keys} <= values
            if group == "damage":
                assert all(
                    "目标生命充足" in q["question"] and "战斗持续" in q["question"]
                    for q in rows
                )
            if group == "ascension_low":
                assert all(
                    "进阶2" in q["question"] and "其他治疗" in q["question"]
                    for q in rows
                )
    assert case_count == 18


def test_adjacent_ascensions_and_inserted_encounters(
    rewritten: dict[str, list[Record]],
) -> None:
    for level in range(1, 11):
        rows = rewritten[f"structure.rules.ascension_{level}"]
        assert any(f"进阶{level}比{level - 1}" in q["question"] for q in rows)
    distribution = rewritten["world/rule/distribution"]
    inserted = {
        q["question"]: q["answer"] for q in distribution if "插入" in q["question"]
    }
    assert any("第一幕" in q and "事件" in q for q in inserted)
    assert any("第二幕巢穴" in q and a == "弱小" for q, a in inserted.items())
    assert any("第三幕荣耀" in q and a == "强大" for q, a in inserted.items())
    assert any(
        "问号变成普通" in q["question"] and q["format_answer"] == "强大"
        for q in distribution
    )


@pytest.mark.parametrize("ident", ["retain", "ethereal", "exhaust", "innate"])
def test_keyword_adapter_reuses_terms_and_restores_rule_fact_mapping(
    ident: str, records: list[Record], monkeypatch: pytest.MonkeyPatch
) -> None:
    record = copy.deepcopy(
        next(r for r in records if r["id"] == f"structure.rules.{ident}")
    )
    record["metadata"]["facts"][0]["qa_indices"] = [2, 0, 1]
    before = copy.deepcopy(record)
    rewrite_terms = natural_terms.rewrite
    seen: list[Record] = []

    def spy(adapted: Record) -> list[Record]:
        seen.append(copy.deepcopy(adapted))
        return rewrite_terms(adapted)

    monkeypatch.setattr(natural_terms, "rewrite", spy)
    rows = natural_rules.rewrite(record)
    assert len(seen) == 1
    assert seen[0]["id"] == f"term/{ident}"
    assert seen[0]["qa"] == record["qa"]
    assert seen[0]["exam"] == record["exam"]
    assert len(rows) == 10
    expected_questions = {r["question"] for r in rewrite_terms(seen[0])}
    assert {r["question"] for r in rows} == expected_questions
    for row in rows:
        assert row["fact_id"] == f"{record['id']}.rule"
        assert row["source_qa_indices"] == [2, 0, 1]
        assert row["source_fact_index"] == 0
        assert row["source_indices"] == list(range(len(record["metadata"]["sources"])))
    assert record == before


def test_full_draw_distinguishes_direct_draw_from_playing_draw_card(
    rewritten: dict[str, list[Record]],
) -> None:
    rows = rewritten["structure.rules.full_draw"]
    direct = next(r for r in rows if "直接要求抽3张" in r["question"])
    assert direct["format_answer"] == 1
    plays = [
        r for r in rows if "快速检索" in r["question"] and r["answer_type"] == "number"
    ]
    assert len(plays) == 2
    assert any("手牌9张" in r["question"] and r["format_answer"] == 2 for r in plays)
    assert any("共10张" in r["question"] and r["format_answer"] == 1 for r in plays)
    assert all(r["source_qa_indices"] == [0, 1, 2] for r in plays)


def test_rewrite_only_reads_passed_facts(
    monkeypatch: pytest.MonkeyPatch, records: list[Record]
) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("改写不得额外读取文件")

    monkeypatch.setattr(Path, "read_text", forbidden)
    for record in records:
        assert natural_rules.rewrite(record)
    hand = copy.deepcopy(
        next(r for r in records if r["id"] == "structure.rules.hand_limit")
    )
    for qa in hand["qa"]:
        qa["answer"] = qa["answer"].replace("10张", "12张")
    assert natural_rules.rewrite(hand)[0]["format_answer"] == 12


def test_rejects_other_categories_or_grouped_preview(records: list[Record]) -> None:
    invalid = copy.deepcopy(records[0])
    invalid["category"] = "enemy_locations"
    with pytest.raises(ValueError, match="仅支持"):
        natural_rules.rewrite(invalid)
    invalid = copy.deepcopy(records[0])
    invalid["metadata"]["facts"] *= 2
    with pytest.raises(ValueError, match="独立成文"):
        natural_rules.rewrite(invalid)
    for record in records:
        json.dumps(natural_rules.rewrite(record), ensure_ascii=False, allow_nan=False)
