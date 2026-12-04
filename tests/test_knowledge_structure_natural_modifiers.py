"""修饰自然问答只改写已核对事实；不写数据、不读取人工预览。"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from copy import deepcopy
from typing import Any

import pytest

from datagen.knowledge.structure.modifiers import build_records
from datagen.knowledge.structure.natural_modifiers import rewrite

Record = dict[str, Any]


@pytest.fixture(scope="module")
def material() -> list[tuple[Record, list[Record]]]:
    return [(record, rewrite(record)) for record in build_records()]


def test_all_29_records_and_all_original_fact_groups_are_preserved(
    material: list[tuple[Record, list[Record]]],
) -> None:
    assert len(material) == 29
    totals: Counter[str] = Counter()
    for record, rows in material:
        ident = record["id"]
        expected = {
            f"{ident}/fact/{i}" for i in range(len(record["metadata"]["facts"]))
        } | {
            f"{ident}/calculation/{i}"
            for i in range(len(record["metadata"]["calculation_cases"]))
        }
        assert {r["fact_id"] for r in rows} == expected
        covered = {i for r in rows for i in r["source_qa_indices"]}
        original_answers = {q["answer"] for q in record["qa"]}
        assert {record["qa"][i]["answer"] for i in covered} == original_answers
        for row in rows:
            assert row["source_qa_indices"]
            assert all(
                type(i) is int and 0 <= i < len(record["qa"])
                for i in row["source_qa_indices"]
            )
        totals.update({"facts": len(expected), "qa": len(rows)})
    assert totals == {"facts": 111, "qa": 1110}


def test_tainted_questions_distinguish_affliction_from_skill_card_name(
    material: list[tuple[Record, list[Record]]],
) -> None:
    questions = [row["question"] for _, rows in material for row in rows]
    assert not any("污染技能" in question for question in questions)
    contexts = [
        question for question in questions if question.startswith("我原本没有污染状态")
    ]
    assert contexts and all("带污染侵蚀的技能牌" in question for question in contexts)


def test_each_group_has_ten_unique_specialized_questions_and_four_non_direct(
    material: list[tuple[Record, list[Record]]],
) -> None:
    allowed = {"direct", "boolean", "comparison", "scenario", "reverse"}
    for record, rows in material:
        groups: dict[str, list[Record]] = defaultdict(list)
        for row in rows:
            groups[row["fact_id"]].append(row)
        for ident, questions in groups.items():
            assert len(questions) >= 10, ident
            assert len({q["question"] for q in questions}) == len(questions), ident
            assert all(q["question_kind"] in allowed for q in questions)
            assert sum(
                q["question_kind"] != "direct" for q in questions
            ) * 10 >= 4 * len(questions)
            # 一组不能仅用十个前后缀包装同一个长答案。
            assert len({q["answer"] for q in questions}) >= 4
        assert len({q["question"] for q in rows}) == len(rows), record["id"]


def test_types_short_answers_and_no_format_instructions(
    material: list[tuple[Record, list[Record]]],
) -> None:
    allowed = {"number", "name", "names", "boolean", "choice", "explanation"}
    for _, rows in material:
        for row in rows:
            assert isinstance(row["question"], str) and row["question"].strip()
            assert isinstance(row["answer"], str) and row["answer"].strip()
            kind = row.get("answer_type", "explanation")
            assert kind in allowed
            if kind == "explanation":
                assert "format_answer" not in row
            else:
                value = row["format_answer"]
                if kind == "number":
                    assert type(value) in (int, float) and math.isfinite(value)
                elif kind == "boolean":
                    assert value in ("是", "否")
                    assert row["answer"].startswith(value) or row["answer"].startswith(
                        (
                            "会",
                            "不会",
                            "能",
                            "不能",
                            "可以",
                            "不",
                            "有效",
                            "要",
                            "需要",
                            "都",
                            "一样",
                            "相同",
                        )
                    )
                elif kind == "names":
                    assert isinstance(value, list) and value
                    assert all(isinstance(v, str) and v and len(v) <= 20 for v in value)
                elif kind == "name":
                    assert isinstance(value, str) and 0 < len(value) <= 20
                else:
                    assert value in "ABCD" and set(row["choices"]) == set("ABCD")
            assert "只输出" not in row["question"]
            assert "格式指令" not in row["question"]


def test_natural_player_wording_and_exam_separation(
    material: list[tuple[Record, list[Record]]],
) -> None:
    forbidden = re.compile(
        r"谈到.{0,20}我有个问题|我想弄清|请围绕|帮我核对|具体规则是什么|"
        r"出现位置与分类|附魔目标与叠加|请解释这一机制|请按题目条件计算|"
        r"我想核对这个数值|源码|引擎|枚举|内部字段|递归|只输出|JSON"
    )
    for record, rows in material:
        exams = {q["question"] for q in record["exam"]}
        for row in rows:
            question = row["question"]
            assert question not in exams
            assert not forbidden.search(question), question
            assert not forbidden.search(row["answer"]), row["answer"]
            assert not re.search(r"[A-Za-z_]", question + row["answer"])
            assert row["fact_id"] not in question
            assert not question.startswith(record["title"] + "：")


@pytest.mark.parametrize(
    ("ident", "required"),
    [
        ("enchantments/GLAM", "牌和重放每一次打完，战斗都还没结束"),
        ("enchantments/SPIRAL", "牌和重放每一次打完，战斗都还没结束"),
        ("enchantments/SOWN", "打完战斗也还没结束"),
        ("enchantments/SWIFT", "战斗从出牌到抽完都没结束"),
        ("enchantments/GOOPY", "两次打完战斗都没结束"),
        ("afflictions/TAINTED", "它一直活着"),
    ],
)
def test_calculations_keep_required_combat_and_living_source_conditions(
    material: list[tuple[Record, list[Record]]],
    ident: str,
    required: str,
) -> None:
    _, rows = next(pair for pair in material if pair[0]["id"] == ident)
    calculations = [r for r in rows if "/calculation/" in r["fact_id"]]
    assert len(calculations) == 30
    assert all(required in row["question"] for row in calculations)


def test_specific_names_eligibility_and_numeric_case_answers(
    material: list[tuple[Record, list[Record]]],
) -> None:
    by_id = {r["id"]: rows for r, rows in material}
    assert any(
        q["format_answer"] == "电球头"
        for q in by_id["afflictions/GALVANIZED"]
        if "format_answer" in q
    )
    assert any(
        q.get("format_answer") == ["固有", "保留"]
        for q in by_id["enchantments/ROYALLY_APPROVED"]
    )
    for record, rows in material:
        if record["id"].startswith("enchantments/"):
            repeated = next(
                q
                for q in rows
                if q["question"]
                == f"已经有{record['title']}的牌，再附一次同种附魔能叠层吗？"
            )
            assert repeated["format_answer"] == "否"
            assert repeated["answer"] == "否，相同附魔也不能重复赋予。"
            assert not any("同一张牌可以再叠一层" in q["question"] for q in rows)
        for i, case in enumerate(record["metadata"]["calculation_cases"]):
            ident = f"{record['id']}/calculation/{i}"
            group = [q for q in rows if q["fact_id"] == ident]
            assert group[0]["answer_type"] == "number"
            assert group[0]["format_answer"] == case["answer_value"]
    # 任意牌型与额外条件分开，不把所有附魔说成只能给攻击牌。
    assert any("能够提供格挡的牌" in q["answer"] for q in by_id["enchantments/NIMBLE"])
    assert any(
        "只能选" not in q["answer"] and "技能牌" in q["answer"]
        for q in by_id["enchantments/IMBUED"]
    )


def test_rewrite_does_not_mutate_record_and_is_deterministic() -> None:
    record = next(r for r in build_records() if r["id"] == "enchantments/SOWN")
    original = deepcopy(record)
    first = rewrite(record)
    assert record == original
    assert rewrite(record) == first
    first[0]["answer"] = "修改返回值"
    first[0]["source_qa_indices"].append(9999)
    assert rewrite(record)[0]["answer"] != "修改返回值"
    assert record == original


def test_all_numeric_corrections_give_the_right_number_in_natural_answers(
    material: list[tuple[Record, list[Record]]],
) -> None:
    for _, rows in material:
        for row in rows:
            if "/calculation/" not in row["fact_id"]:
                continue
            assert not re.search(
                r"连续打出1张|全部技能结算期间|各次结算及所有重放期间|角色原无污染|总层数|总执行数|本题",
                row["question"],
            )
            if row.get("format_answer") == "否":
                assert row["answer"] != "否。"
                assert re.search(r"\d", row["answer"]), row
    _, rows = next(pair for pair in material if pair[0]["id"] == "afflictions/TAINTED")
    wrong = next(
        q
        for q in rows
        if q["fact_id"].endswith("/calculation/0")
        and q["question"].endswith("我身上会到3层污染吗？")
    )
    assert "我打出一张带污染侵蚀的技能牌" in wrong["question"]
    assert "它一直活着" in wrong["question"]
    assert wrong["answer"] == "否，只会得到2层污染。"
    assert wrong["answer_type"] == "boolean" and wrong["format_answer"] == "否"


def test_health_loss_conditions_and_closed_comparison_types(
    material: list[tuple[Record, list[Record]]],
) -> None:
    by_id = {r["id"]: rows for r, rows in material}
    for row in by_id["afflictions/GALVANIZED"]:
        if "/calculation/" in row["fact_id"]:
            assert "打完牌我还活着，至少剩6点血" in row["question"]
    loss = next(
        q
        for q in by_id["enchantments/CORRUPTED"]
        if "自伤会扣我多少生命" in q["question"]
    )
    assert "牌本身打完后我还活着，至少剩2点生命" in loss["question"]
    assert loss["format_answer"] == 2
    closed = next(
        q
        for q in by_id["enchantments/ROYALLY_APPROVED"]
        if q["question"] == "王室认证会改变能量费用或增加重放吗？"
    )
    assert closed["answer_type"] == "boolean" and closed["format_answer"] == "否"
    assert closed["answer"] == "都不会。"
    compared = next(
        q
        for q in by_id["enchantments/INKY"]
        if q["question"] == "墨影放在小刀和其他牌上，施加虚弱一样吗？"
    )
    assert compared["answer_type"] == "boolean" and compared["format_answer"] == "否"
    assert "其他牌不会因此自动施加虚弱" in compared["answer"]


def test_reverse_name_questions_do_not_name_the_answer(
    material: list[tuple[Record, list[Record]]],
) -> None:
    for _, rows in material:
        for row in rows:
            if row["question_kind"] == "reverse" and row["answer_type"] == "name":
                assert row["format_answer"] not in row["question"], row
    by_id = {record["id"]: rows for record, rows in material}
    death = next(
        q
        for q in by_id["afflictions/HEXED"]
        if "施加者还活着，打倒它的同伴" in q["question"]
    )
    assert death["format_answer"] == "否"
    assert "解除对应的恶咒" in death["answer"]
    clone = next(
        q for q in by_id["enchantments/CLONE"] if q["question_kind"] == "reverse"
    )
    assert "佩尔的增生组织" in clone["question"] and clone["format_answer"] == "克隆"
    # 明确询问两种选择的比较题照常保留两者名称。
    assert any(
        "本能翻倍和力量加法，哪个在前" in q["question"]
        for q in by_id["enchantments/INSTINCT"]
    )


def test_reject_unrelated_category_without_reading_files() -> None:
    with pytest.raises(ValueError, match="不是侵蚀或附魔"):
        rewrite({"id": "powers/GRAVITY"})
