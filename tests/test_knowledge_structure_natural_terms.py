"""核心术语自然问答：82个原事实独立覆盖，短答类型与反问条件。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter, defaultdict
from typing import Any

import pytest

from datagen.knowledge.structure import terms
from datagen.knowledge.structure.natural_terms import rewrite


@pytest.fixture(scope="module")
def records() -> list[dict[str, Any]]:
    # 改写只读离线事实；测试不启动SpireEnv、不运行引擎检查。
    records = copy.deepcopy([*terms._specs(), *terms._additional_specs()])
    for record in records:
        record["metadata"]["engine_checks"] = {
            "original": {"actual": [1, 2], "seed": 20}
        }
    assert len(records) == 34
    return records


@pytest.fixture(scope="module")
def rewritten(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {record["id"]: rewrite(record) for record in records}


def test_every_source_fact_has_ten_distinct_natural_questions(
    records: list[dict[str, Any]], rewritten: dict[str, list[dict[str, Any]]]
) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        rows = rewritten[record["id"]]
        assert len(rows) == 10 * len(record["metadata"]["fact_groups"])
        assert len({row["question"] for row in rows}) == len(rows)
        for row in rows:
            groups[row["fact_id"]].append(row)
    assert len(groups) == 82
    assert sum(map(len, groups.values())) == 820
    for rows in groups.values():
        assert len(rows) >= 10
        assert len({row["question"] for row in rows}) == len(rows)
        specialized = sum(
            row["question_kind"] in {"boolean", "comparison", "scenario", "reverse"}
            for row in rows
        )
        assert specialized / len(rows) >= 0.4
        assert any(row["question_kind"] == "reverse" for row in rows)
        assert any(row["question_kind"] == "boolean" for row in rows)


def test_source_indices_cover_every_original_answer_group(
    records: list[dict[str, Any]], rewritten: dict[str, list[dict[str, Any]]]
) -> None:
    for record in records:
        seen: set[int] = set()
        answer_groups: dict[str, set[int]] = defaultdict(set)
        for index, original in enumerate(record["qa"]):
            answer_groups[original["answer"]].add(index)
        for row in rewritten[record["id"]]:
            indices = row["source_qa_indices"]
            assert indices and all(type(index) is int for index in indices)
            assert all(0 <= index < len(record["qa"]) for index in indices)
            seen.update(indices)
            fact_index = row["source_fact_index"]
            fact = record["metadata"]["fact_groups"][fact_index]
            assert all(
                record["qa"][index]["question"] in fact["questions"]
                for index in indices
            )
            assert row["source_indices"] == fact["source_indices"]
            assert row["fact_id"] == f"{record['id']}/fact/{fact_index}"
        assert all(indices & seen for indices in answer_groups.values())
        assert seen == set(range(len(record["qa"])))


def test_short_answers_are_genuinely_typed(
    rewritten: dict[str, list[dict[str, Any]]],
) -> None:
    counts = Counter()
    for rows in rewritten.values():
        for row in rows:
            assert isinstance(row["question"], str) and row["question"]
            assert isinstance(row["answer"], str) and row["answer"]
            assert len(row["answer"]) <= 100
            assert row["question_kind"] in {
                "direct",
                "boolean",
                "comparison",
                "scenario",
                "reverse",
            }
            answer_type = row["answer_type"]
            counts[answer_type] += 1
            if answer_type == "number":
                assert type(row["format_answer"]) in {int, float}
            elif answer_type == "boolean":
                assert row["format_answer"] in {"是", "否"}
            elif answer_type == "name":
                assert isinstance(row["format_answer"], str)
                assert row["answer"] == row["format_answer"] + "。"
            elif answer_type == "names":
                values = row["format_answer"]
                assert isinstance(values, list) and values
                assert all(isinstance(value, str) and value for value in values)
                assert row["answer"] == "、".join(values) + "。"
            else:
                assert answer_type == "explanation"
                assert "format_answer" not in row
            assert not re.search(r"[A-Za-z_]", row["question"] + row["answer"])
    assert {"number", "boolean", "name", "names", "explanation"} <= counts.keys()


def test_no_generic_wrappers_headings_or_exam_reuse(
    records: list[dict[str, Any]], rewritten: dict[str, list[dict[str, Any]]]
) -> None:
    forbidden = (
        "谈到",
        "我有个问题",
        "我想弄清",
        "请围绕",
        "帮我核对",
        "完整信息",
        "具体规则是什么",
        "出现位置与分类",
        "附魔目标与叠加",
        "请按题目条件计算：",
        "我想核对这个数值：",
        "fact/",
        "term/",
        "核验",
        "引擎",
        "注册",
        "钳零",
        "跳过标记",
    )
    for record in records:
        exams = {exam["question"] for exam in record["exam"]}
        for row in rewritten[record["id"]]:
            assert row["question"] not in exams
            assert not row["question"].startswith(record["title"] + "：")
            assert not any(
                word in row["question"] + row["answer"] for word in forbidden
            )
            assert "格式指令" not in row["question"]
            assert "JSON" not in row["question"]


def test_rewrite_keeps_source_records_immutable_and_ids_stable(
    records: list[dict[str, Any]],
) -> None:
    for record in records:
        before = copy.deepcopy(record)
        first = rewrite(record)
        assert record == before
        assert rewrite(record) == first
        first[0]["source_indices"].append(999)
        first[0]["source_qa_indices"].append(999)
        assert record == before
        assert 999 not in rewrite(record)[0]["source_indices"]
        assert 999 not in rewrite(record)[0]["source_qa_indices"]


@pytest.mark.parametrize("slug", ["vulnerable", "weak", "frail"])
def test_duration_fresh_player_enemy_and_existing_stacks_are_distinguished(
    rewritten: dict[str, list[dict[str, Any]]], slug: str
) -> None:
    first = [row for row in rewritten[f"term/{slug}"] if row["source_fact_index"] == 0]
    player = next(row for row in first if "玩家原本没有" in row["question"])
    enemy = next(row for row in first if "敌人原本没有" in row["question"])
    existing = next(row for row in first if "首次跳过已经用完" in row["question"])
    fresh_addition = next(row for row in first if "尚未经过第一次" in row["question"])
    assert player["format_answer"] == 2
    assert enemy["format_answer"] == 1
    assert existing["format_answer"] == 2
    assert fresh_addition["format_answer"] == 3
    assert all(
        "敌方回合结束" in row["question"]
        for row in (player, enemy, existing, fresh_addition)
    )


def test_each_numerical_case_keeps_its_own_fact_id_and_uses_metadata_values(
    records: list[dict[str, Any]], rewritten: dict[str, list[dict[str, Any]]]
) -> None:
    for slug in (
        "vulnerable",
        "weak",
        "frail",
        "strength",
        "dexterity",
        "poison",
        "doom",
        "lightning",
        "frost",
        "dark",
        "plasma",
        "glass",
        "focus",
        "summon",
        "energy",
        "intangible",
    ):
        groups = defaultdict(list)
        for row in rewritten[f"term/{slug}"]:
            if row["source_fact_index"] > 0:
                groups[row["fact_id"]].append(row)
        assert len(groups) == 3
        assert all(len(rows) == 10 for rows in groups.values())
    for slug, scope in (("weak", "普通攻击伤害"), ("frail", "受其影响的卡牌格挡")):
        numeric_rows = [
            row for row in rewritten[f"term/{slug}"] if row["source_fact_index"] > 0
        ]
        assert len(numeric_rows) == 30
        assert all(scope in row["question"] for row in numeric_rows)
    intangible = next(record for record in records if record["id"] == "term/intangible")
    for index, fact in enumerate(intangible["metadata"]["fact_groups"][1:], 1):
        hits, damage, _ = [int(value) for value in re.findall(r"\d+", fact["answer"])]
        comparisons = [
            row
            for row in rewritten["term/intangible"]
            if row["source_fact_index"] == index and "少失去" in row["question"]
        ]
        assert len(comparisons) == 1
        assert (
            f"两种情况下的起始生命都大于{hits * damage}" in comparisons[0]["question"]
        )
    strength = copy.deepcopy(
        next(record for record in records if record["id"] == "term/strength")
    )
    strength["metadata"]["fact_groups"][1]["answer"] = (
        "基础攻击伤害11点，持有7点力量，没有其他修正，实际攻击伤害为18点。"
    )
    changed = [row for row in rewrite(strength) if row["source_fact_index"] == 1]
    assert changed[0]["format_answer"] == 18
    assert "11" in changed[0]["question"] and "7" in changed[0]["question"]
    assert len({row["fact_id"] for row in changed}) == 1


def test_multi_part_answers_are_explanations_not_single_number(
    rewritten: dict[str, list[dict[str, Any]]],
) -> None:
    pairs = [
        row
        for slug in ("term/focus", "term/summon", "term/poison")
        for row in rewritten[slug]
        if "分别是多少" in row["question"] or "各是多少" in row["question"]
    ]
    assert pairs
    assert all(
        row["answer_type"] == "explanation" and "format_answer" not in row
        for row in pairs
    )
    orbs = next(row for row in rewritten["term/orbs"] if row["answer_type"] == "names")
    assert orbs["format_answer"] == ["闪电", "冰霜", "黑暗", "等离子", "玻璃"]


def test_generated_json_contains_provenance_only_in_non_visible_fields(
    rewritten: dict[str, list[dict[str, Any]]],
) -> None:
    for rows in rewritten.values():
        json.dumps(rows, ensure_ascii=False, allow_nan=False)
        for row in rows:
            assert row["fact_id"] not in row["question"] + row["answer"]
            assert "source_qa_indices" not in row["question"] + row["answer"]


def test_routing_and_malformed_source_fail_explicitly(
    records: list[dict[str, Any]],
) -> None:
    other = copy.deepcopy(records[0])
    other["id"] = "afflictions/BOUND"
    with pytest.raises(ValueError, match="仅处理"):
        rewrite(other)
    empty = copy.deepcopy(records[0])
    empty["metadata"]["fact_groups"] = []
    with pytest.raises(ValueError, match="没有源事实"):
        rewrite(empty)
    damaged = copy.deepcopy(records[0])
    damaged["metadata"]["fact_groups"][1]["answer"] = "数值丢失"
    with pytest.raises(ValueError, match="数值结构变化"):
        rewrite(damaged)
    unlinked = copy.deepcopy(records[0])
    unlinked["metadata"]["fact_groups"][0]["questions"] = ["未关联的问题"]
    with pytest.raises(ValueError, match="没有对应的原QA"):
        rewrite(unlinked)
