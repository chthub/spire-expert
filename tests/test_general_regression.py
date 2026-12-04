"""通用回归集（eval.general_regression 与 datagen.general_regression_v1）的测试。"""

from __future__ import annotations

import random
from typing import Any

from datagen import general_regression_v1 as G
from eval import general_regression as E


def it(checks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "x",
        "section": "instruction",
        "category": "c",
        "question": "q",
        "checks": checks,
    }


def test_format_checks() -> None:
    bullets = it([{"type": "bullets", "count": 3, "only": True}])
    assert E.grade_question("- a\n- b\n- c", bullets)["correct"]
    assert not E.grade_question("好的：\n- a\n- b\n- c", bullets)["correct"]
    assert E.grade_question_loose("好的：\n- a\n- b\n- c", bullets)["correct"]
    js = it(
        [
            {
                "type": "json_object",
                "keys": ["人名", "城市"],
                "values": {"人名": "李明", "城市": "杭州"},
            }
        ]
    )
    assert E.grade_question('{"人名": "李明", "城市": "杭州"}', js)["correct"]
    assert not E.grade_question('{"人名": "李明", "城市": "成都"}', js)["correct"]
    assert E.grade_question_loose('```json\n{"人名": "李明", "城市": "杭州"}\n```', js)[
        "correct"
    ]
    multi = it(
        [
            {"type": "max_chars", "value": 10},
            {"type": "starts_with", "value": "总之"},
            {"type": "ends_with", "value": "。"},
        ]
    )
    result = E.grade_question("总之这样。", multi)
    assert result["correct"] and result["checks_passed"] == 3
    assert not E.grade_question("总之这样做比较好但是太长了。", multi)["correct"]
    upper = it([{"type": "upper_english"}])
    assert (
        E.grade_question("HELLO WORLD.", upper)["correct"]
        and not E.grade_question("Hello.", upper)["correct"]
    )


def test_answer_checks() -> None:
    num = it([{"type": "answer_number", "value": 42}])
    assert E.grade_question("6×7=42\n42", num)["correct"]
    assert (
        not E.grade_question("答案是42", num)["correct"]
        and E.grade_question_loose("答案是42", num)["correct"]
    )
    assert not E.grade_question_loose("答案是41", num)["correct"]
    choice = it([{"type": "answer_choice", "value": "B", "labels": list("ABCD")}])
    assert (
        E.grade_question("B", choice)["correct"]
        and E.grade_question_loose("答案：B。因为……", choice)["correct"]
    )
    tf = it([{"type": "answer_yes_no", "value": False, "words": ["对", "错"]}])
    assert (
        E.grade_question("错", tf)["correct"]
        and E.grade_question_loose("不对，因为……", tf)["correct"]
    )
    assert not E.grade_question_loose("对", tf)["correct"]
    lst = it([{"type": "answer_list", "value": ["3", "9", "17"]}])
    assert (
        E.grade_question("3, 9, 17", lst)["correct"]
        and not E.grade_question("3, 17, 9", lst)["correct"]
    )


def test_generated_items_self_consistent() -> None:
    items = (G.instruction_items(random.Random(1)) + G.math_items(random.Random(2))
             + G.reading_items(random.Random(3)) + G.structured_items(random.Random(4)))  # fmt: skip
    assert len(items) > 700
    for record in items:
        record = {"id": "x", **record}
        assert E.grade_question(record["reference"], record)["correct"], record[
            "question"
        ][:80]


def test_math_values_are_exact() -> None:
    for record in G.math_items(random.Random(2)):
        value = record["checks"][0]["value"]
        assert isinstance(value, (int, float))
        if record["category"] == "arithmetic":
            expr = (
                record["question"]
                .split("：", 1)[1]
                .split("\n")[0]
                .replace("×", "*")
                .replace("÷", "/")
                .replace("−", "-")
            )
            assert eval(expr) == value


def test_loose_number_marker_without_number() -> None:
    """正文里“结果/答案”后面不紧跟数字（如“将结果乘以4”）不算作答；末行以标记开头却不是数才判没作答。"""
    assert E.loose_number("计算过程如下：\n1. 40＋33＝73\n2. 然后将结果乘以 4：73×4＝292\n\n292") == 292
    assert E.loose_number("结果为：\n$$ 773 $$\n\n773") == 773
    assert E.loose_number("先算括号，结果如下。\n答案：16") == 16
    assert E.loose_number("算了一下。\n答案：无法确定") is None
    assert E.loose_number("答案是3，也可能答案是5") is None
    num = it([{"type": "answer_number", "value": 292}])
    assert E.grade_question_loose("将结果乘以4：73×4＝292\n292", num)["correct"]
