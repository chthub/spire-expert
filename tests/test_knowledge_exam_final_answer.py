"""宽松评分的最终答案提取（merged_v3_1）与题库作答指令修订。"""

from __future__ import annotations

from typing import Any

import pytest

from eval import knowledge_exam as grader


def choice_item(answer: str = "C") -> dict[str, Any]:
    return {
        "id": "q",
        "category": "powers",
        "question_type": "hidden_mechanism",
        "character": None,
        "question": "哪一项？",
        "choices": {"A": "甲", "B": "乙", "C": "丙", "D": "丁"},
        "answer": answer,
        "metadata": {},
    }


@pytest.mark.parametrize(
    ("content", "letter"),
    [
        ("答案是：**C**", "C"),
        ("正确答案是：**C**\n\n解析：A 选项与 B 选项都不对", "C"),
        ("选 C", "C"),
        ("C.", "C"),
        ("**C**", "C"),
        ("先看A和B……因此选C。", "C"),
        ("我认为选A，但最终答案是C", "C"),
        ('```json\n{"答案": "C"}\n```', "C"),
        ("选A还是选B？", None),
    ],
)
def test_final_choice(content: str, letter: str | None) -> None:
    assert grader.final_choice(content) == letter
    if letter:
        assert grader.grade_question_loose(content, choice_item(letter))["correct"]


def test_choice_final_marker_overrides_mentions() -> None:
    result = grader.grade_question_loose(
        "A 和 B 都提到了，但正确答案：B", choice_item("B")
    )
    assert result["correct"] and result["extraction_status"] == "final_marker"
    assert not grader.grade_question_loose("正确答案：B", choice_item("C"))["correct"]


@pytest.mark.parametrize(
    ("content", "value"),
    [
        ("**答案：16 点**。", 16),
        ("计算：6+10=16\n16点。", 16),
        ("最终结果为 -3", -3),
        ("没有数字", None),
    ],
)
def test_final_number(content: str, value: int | None) -> None:
    assert grader.final_number(content) == value
    item = {"answer": 16, "question": "多少？", "metadata": {}}
    if value == 16:
        assert grader.grade_question_loose(content, item)["correct"]


@pytest.mark.parametrize(
    ("content", "value"),
    [
        ("**否**。理由如下", False),
        ("答案：是", True),
        ("对，会叠加。", True),
        ("不成立。", False),
        ("可能吧", None),
    ],
)
def test_final_yes_no(content: str, value: bool | None) -> None:
    assert grader.final_yes_no(content) is value
    if value is not None:
        item = {
            "answer": value,
            "question": "吗？",
            "metadata": {"yes_no_equivalent": True},
        }
        assert grader.grade_question_loose(content, item)["correct"]


def test_legacy_loose_and_strict_unchanged() -> None:
    # 旧函数行为不变：严格分仍要求完整 JSON，grade_answer_loose 未改动。
    assert not grader.grade_answer("答案是：**C**", "C")["correct"]
    assert grader.grade_answer('{"答案":"C"}', "C")["correct"]


def test_revision_states_format_and_keeps_answers() -> None:
    from datagen.knowledge.merged_v3 import revise_v3_1 as rv

    item = {
        **choice_item("A"),
        "system_prompt": "你熟悉《杀戮尖塔2》v0.111.0，用自然简洁的中文回答。未另行说明时没有其他实体的额外效果，目标有足够生命承受伤害。",
        "metadata": {"source_class": "mechanism"},
    }
    assert rv.format_stated(item) == (False, "未要求JSON答案")
    new = rv.revise(item)
    assert rv.format_stated(new)[0]
    assert (
        "自然" not in new["system_prompt"] and "目标有足够生命" in new["system_prompt"]
    )
    assert new["answer"] == item["answer"] and new["question"] == item["question"]
    combo = {
        "id": "c",
        "category": "combo_l1",
        "question_type": "combo_pairs",
        "character": None,
        "question": "掉几点血？\n只输出JSON，键为：结果、变化。",
        "answer": {"结果": 3, "变化": 1},
        "system_prompt": "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答；未另行说明时没有其他加成。",
        "metadata": {"source_class": "combo_l1", "answer_policy": "json_object"},
    }
    assert not rv.format_stated(combo)[0]
    assert rv.format_stated(rv.revise(combo))[0]
    boolean = {
        "id": "b",
        "category": "cards",
        "question_type": "rule",
        "character": None,
        "question": "成立吗？",
        "answer": True,
        "metadata": {"source_class": "base"},
    }
    assert rv.format_stated(boolean) == (False, "未写明true/false")
    assert rv.format_stated(rv.revise(boolean))[0]


def upgrade_item() -> dict[str, Any]:
    return {
        "id": "u",
        "category": "cards",
        "question_type": "upgrade_effect",
        "character": "silent",
        "question": "请分别写出磨蚀升级前和升级后的效果。",
        "answer": "升级前：获得1点敏捷。 获得4点荆棘。升级后：获得1点敏捷。 获得6点荆棘。",
    }


@pytest.mark.parametrize(
    "content",
    [
        '{"升级前": "获得1点敏捷。 获得4点荆棘。", "升级后": "获得1点敏捷。 获得6点荆棘。"}',
        '{"upgrade_before": "获得1点敏捷。 获得4点荆棘。", "upgrade_after": "获得1点敏捷。 获得6点荆棘。"}',
        '{"答案": {"升级前": "获得1点敏捷。 获得4点荆棘。", "升级后": "获得1点敏捷。 获得6点荆棘。"}',
        "原本：获得1点敏捷。 获得4点荆棘。\n升级后：获得1点敏捷。 获得6点荆棘。",
        '{"升级前": "获得1点敏捷。 获得4点荆棘。升级后": "获得1点敏捷。 获得6点荆棘。"}',
    ],
)
def test_upgrade_pair_forms_loose_only(content: str) -> None:
    item = upgrade_item()
    assert grader.grade_question_loose(content, item)["correct"]
    assert not grader.grade_question(content, item)["correct"]


@pytest.mark.parametrize(
    "content",
    [
        '{"答案": "获得1点敏捷。 获得4点荆棘。"}',
        '{"升级前": "获得1点敏捷。 获得4点荆棘。", "升级后": "获得1点敏捷。 获得5点荆棘。"}',
    ],
)
def test_upgrade_pair_half_or_wrong_rejected(content: str) -> None:
    assert not grader.grade_question_loose(content, upgrade_item())["correct"]


def free_item() -> dict[str, Any]:
    return {
        "id": "f",
        "category": "cards",
        "question_type": "effect",
        "character": "ironclad",
        "question": "不考虑其他加成，燃烧未升级时的完整效果是什么？",
        "answer": "获得2点力量。",
    }


@pytest.mark.parametrize(
    ("content", "correct"),
    [
        ('{"答案": "获得2点力量。', True),
        ('{"答案": "获得2点力量。"', True),
        ('{"答案": "获得2点力量。}', True),
        ('{"答案": "获得3点力量。', False),
    ],
)
def test_unclosed_json_free_answer_loose(content: str, correct: bool) -> None:
    item = free_item()
    assert grader.grade_question_loose(content, item)["correct"] is correct
    assert not grader.grade_question(content, item)["correct"]
