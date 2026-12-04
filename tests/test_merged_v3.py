"""merged_v3：计算题生成、是非统一、题库标注、通用规则核对与评分器扩展。"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.merged_v3 import calc, exam, rules, sources
from eval import knowledge_exam as grader

MERGED = Path(__file__).resolve().parents[1] / "data/knowledge/v0/merged_v3"


# ---------------------------------------------------------------- 计算题


@pytest.mark.parametrize(
    ("base", "times", "cond", "add", "block", "text", "total"),
    [
        (
            6,
            1,
            calc.Cond(strength=3, vulnerable=True, weak=True),
            3,
            False,
            "（6＋3）×0.75×1.5＝10.125，向下取整为10",
            10,
        ),
        (
            5,
            2,
            calc.Cond(strength=3, vulnerable=True, weak=True),
            3,
            False,
            "（5＋3）×0.75×1.5＝9；共2段，9×2＝18",
            18,
        ),
        (12, 1, calc.Cond(vulnerable=True), 0, False, "12×1.5＝18", 18),
        (
            5,
            1,
            calc.Cond(dexterity=2, frail=True),
            2,
            True,
            "（5＋2）×0.75＝5.25，向下取整为5",
            5,
        ),
        (5, 1, calc.Cond(dexterity=3), 3, True, "5＋3＝8", 8),
    ],
)
def test_formula_writes_expression_before_result(
    base, times, cond, add, block, text, total
):
    assert calc.formula(base, times, cond, add=add, block=block) == (text, total)


def test_multiplier_is_single_floor():
    cond = calc.Cond(strength=1, vulnerable=True, weak=True)
    assert cond.multiplier() == Fraction(9, 8)
    # （9＋1）×1.125＝11.25 → 11；逐步取整会得到10。
    assert calc.attack_value(9, 1, cond) == 11


def test_engine_measure_matches_model_for_strike():
    plain = calc.measure_card("STRIKE_IRONCLAD", False, calc.Cond())
    assert plain is not None and plain["damage"] == plain["base_damage"] == 6
    cond = calc.Cond(strength=3, vulnerable=True, weak=True)
    measured = calc.measure_card("STRIKE_IRONCLAD", True, cond)
    assert measured is not None and measured["damage"] == calc.attack_value(9, 1, cond)


def test_fit_card_pairs_upgrades_and_rejects_scaling_cards():
    fit = calc.fit_entity(("cards", "TWIN_STRIKE"))
    assert fit["kinds"]["attack"] == {
        False: {"base": 5, "times": 2},
        True: {"base": 7, "times": 2},
    }
    train = [f for f in fit["facts"] if f["split"] == "train"]
    assert 4 <= len(train) <= 6
    assert {f["upgraded"] for f in train} == {False, True}
    assert "attack" not in calc.fit_entity(("cards", "PERFECTED_STRIKE"))["kinds"]


def test_qa_rows_are_trainer_format_with_short_format_only_last_line():
    fit = calc.fit_entity(("cards", "STRIKE_IRONCLAD"))
    fact = calc.fact_from_record(next(f for f in fit["facts"] if f["split"] == "train"))
    rows = calc.qa_rows(fact)
    assert len(rows) == calc.PHRASINGS_PER_FACT
    assert len({r["prompt"][1]["content"] for r in rows}) == len(rows)
    for row in rows:
        assert [m["role"] for m in row["prompt"] + row["completion"]] == [
            "system",
            "user",
            "assistant",
        ]
        answer = row["completion"][0]["content"]
        assert answer.startswith(fact.explanation)
        if row["metadata"]["answer_format"] == "calculation_last_line":
            assert answer.splitlines()[-1] == str(fact.answer)
        else:
            assert str(fact.answer) in answer.splitlines()[-1]


def test_exam_item_uses_last_line_policy_and_grades():
    fit = calc.fit_entity(("cards", "STRIKE_IRONCLAD"))
    fact = calc.fact_from_record(next(f for f in fit["facts"] if f["split"] == "exam"))
    item = calc.exam_item(fact)
    grader._answer_policy(item)
    assert grader.grade_question(f"{fact.explanation}\n{fact.answer}", item)["correct"]
    assert not grader.grade_question(f"{fact.explanation}\n{fact.answer + 1}", item)[
        "correct"
    ]
    train_templates = set(calc.ATTACK_TEMPLATES)
    assert not any(t in train_templates for t in calc.ATTACK_EXAM_TEMPLATES)


def test_potion_modifier_subset_is_engine_derived():
    fit = calc.fit_entity(("potions", "BLOCK_POTION"))
    assert fit["kinds"]["block"] == {"base": 12, "applies": []}
    assert all(
        "不影响" in f["explanation"]
        for f in fit["facts"]
        if f["cond"]["dexterity"] or f["cond"]["frail"]
    )


# ---------------------------------------------------------------- 是非统一与题库


def _qa(user: str, answer: str) -> dict[str, Any]:
    return {
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": user},
        ],
        "completion": [{"role": "assistant", "content": answer}],
        "metadata": {},
    }


def test_unify_yes_no_rewrites_json_value_and_instruction():
    row = _qa(
        "对吗？\n用JSON作答，只保留“答案”这个键，值写“是”或“否”。", '{"答案": "否"}'
    )
    assert sources.unify_yes_no(row)
    assert json.loads(row["completion"][0]["content"]) == {"答案": False}
    assert "true或false" in row["prompt"][1]["content"]
    plain = _qa("对吗？\n只回答“是”或“否”。", "是")
    assert not sources.unify_yes_no(plain)


def test_instruction_free_keeps_question_sentence():
    text = "只按顺序打出契约终结，再痛击，打掉的生命是多少？只输出JSON，键为：伤害。"
    assert (
        exam.instruction_free(text)
        == "只按顺序打出契约终结，再痛击，打掉的生命是多少？"
    )
    assert (
        exam.skeleton("进阶8的永世沙漏初始生命上限是多少？")
        == "进阶〈N〉的〈E〉初始生命上限是多少？"
    )


def _item(**kw):
    base = {
        "id": "x",
        "category": "cards",
        "question_type": "number",
        "character": "silent",
        "question": "q？",
        "answer": 1,
        "metadata": {"source_class": "base"},
    }
    base.update(kw)
    return base


def test_exam_skill_and_low_information():
    assert exam.exam_skill(_item(answer=True)) == "yes_no"
    assert exam.exam_skill(_item(question_type="upgrade")) == "calc_simple"
    assert (
        exam.exam_skill(
            _item(
                metadata={
                    "source_class": "base",
                    "answer_policy": "calculation_last_line",
                    "steps": 3,
                }
            )
        )
        == "calc_multi"
    )
    assert exam.exam_skill(_item(metadata={"source_class": "combo_l2"})) == "combo_l2"
    assert exam.exam_skill(_item()) == "recall"
    assert exam.low_information(
        _item(answer=0, question="磨蚀未升级时的星星费用是多少？")
    )
    assert not exam.low_information(
        _item(answer=0, character="regent", question="星星费用是多少？")
    )


def test_mid_set_is_deterministic_and_stratified():
    items = []
    for cls in ("base", "structure"):
        for skill in ("recall", "yes_no"):
            for i in range(200 if cls == "base" else 20):
                items.append(
                    _item(
                        id=f"{cls}-{skill}-{i}",
                        metadata={"source_class": cls, "exam_skill": skill},
                    )
                )
    a, report = exam.mid_set(items, size=120, seed=1)
    b, _ = exam.mid_set(items, size=120, seed=1)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert len(a) == 120
    assert {
        (s["source_class"], s["exam_skill"]) for s in report["strata"] if s["chosen"]
    } == {
        ("base", "recall"),
        ("base", "yes_no"),
        ("structure", "recall"),
        ("structure", "yes_no"),
    }


# ---------------------------------------------------------------- 评分器扩展


@pytest.mark.parametrize(
    ("content", "expected", "correct"),
    [
        ('{"答案":true}', True, True),
        ('{"答案":"是"}', True, True),
        ('{"答案":"否"}', True, False),
        ('{"答案":"true"}', False, False),
        ('{"答案":false}', "否", True),
        ('{"答案":1}', True, False),
        ('{"答案":true}', 1, False),
    ],
)
def test_yes_no_equivalence(content, expected, correct):
    assert grader.grade_answer(content, expected, yes_no=True)["correct"] is correct
    item = {"answer": expected, "metadata": {"yes_no_equivalent": True}}
    assert grader.grade_question(content, item)["correct"] is correct


def test_legacy_items_keep_strict_boolean_type():
    assert not grader.grade_answer('{"答案":"是"}', True)["correct"]
    assert not grader.grade_question('{"答案":"false"}', {"answer": False})["correct"]
    assert grader.grade_question('{"答案":false}', {"answer": False})["correct"]


def test_json_object_policy_and_loose_fence():
    item = {
        "id": 1,
        "category": "combo_l1",
        "question_type": "combo_pairs",
        "character": None,
        "question": "q",
        "answer": {"结果": 23, "变化": 5},
        "metadata": {"answer_policy": "json_object"},
    }
    assert grader._answer_policy(item) == "json_object"
    assert grader.grade_question('{"变化":5,"结果":23}', item)["correct"]
    assert grader.grade_question('{"结果":23}', item)["error"]["type"] == "format_error"
    assert not grader.grade_question('```json\n{"结果":23,"变化":5}\n```', item)[
        "correct"
    ]
    assert grader.grade_question_loose('```json\n{"结果":23,"变化":5}\n```', item)[
        "correct"
    ]
    assert grader.grade_question_loose('{"答案":{"结果":23,"变化":5}}', item)["correct"]
    with pytest.raises(ValueError):
        grader._answer_policy({**item, "answer": 3})


def test_loose_yes_no_and_metadata_breakdown():
    item = {
        "id": 1,
        "category": "c",
        "question_type": "rule",
        "character": None,
        "question": "q",
        "answer": False,
        "metadata": {
            "exam_skill": "yes_no",
            "source_class": "base",
            "template_seen": "unseen",
        },
    }
    assert grader.grade_question_loose("否。", item)["correct"]
    assert grader.grade_question_loose('```json\n{"答案": "否"}\n```', item)["correct"]
    assert not grader.grade_question_loose("是", item)["correct"]
    _rows, summary = grader.run_exam([item], mock="perfect")
    assert summary["by_exam_skill"][0]["exam_skill"] == "yes_no"
    assert summary["by_template_seen"][0]["correct"] == 1
    _legacy, legacy_summary = grader.run_exam(
        [{**item, "metadata": {}}], mock="perfect"
    )
    assert "by_exam_skill" not in legacy_summary


# ---------------------------------------------------------------- 通用规则


@pytest.mark.parametrize(
    "topic", ["damage_order", "block_order", "generated_hooks", "explicit_shuffle"]
)
def test_general_rule_checks_pass(topic):
    result = rules.CHECKS[topic]()
    assert result["verdict"] == "pass", result


def test_rule_topics_cover_remaining_sixteen():
    audited = json.loads(
        (sources.DATA / "general_rules_native_audit.json").read_text()
    )["record_ids"]
    topics = {f"structure.rules.{t}" for t in rules.TOPICS}
    assert len(topics) == 16 and not topics & set(audited)
    assert len(topics | set(audited)) == 29


# ---------------------------------------------------------------- 落盘产物（存在时）


@pytest.mark.skipif(
    not (MERGED / "config_manifests.json").exists(), reason="merged_v3 未生成"
)
def test_merged_loads_with_trainer_reader():
    from train.sft.knowledge_data import load_rows

    rows, report = load_rows(MERGED, "qa_only")
    assert report["sample_types"] == {"qa": len(rows)}
    classes = {r["metadata"]["source_class"] for r in rows}
    assert classes == set(sources.SOURCE_CLASSES)
    assert not any(
        r["metadata"].get("question_type") in ("upgrade", "hp_change")
        and r["metadata"].get("answer_value") == 0
        for r in rows
    )


@pytest.mark.skipif(not (MERGED / "exam.jsonl").exists(), reason="merged_v3 未生成")
def test_merged_exam_loads_and_is_annotated():
    items = grader.load_questions(MERGED / "exam.jsonl")
    assert all(
        "exam_skill" in i["metadata"] and "template_seen" in i["metadata"]
        for i in items
    )
    assert all(
        i["metadata"].get("yes_no_equivalent")
        for i in items
        if type(i["answer"]) is bool
    )
    assert not any(
        i.get("question_type") in ("upgrade", "hp_change") and i["answer"] == 0
        for i in items
    )
    mid = grader.load_questions(MERGED / "mid_exam.jsonl")
    assert len(mid) == exam.MID_SIZE
    assert not any(i["metadata"].get("low_information") for i in mid)


def test_instruction_filter_keeps_content_words():
    assert (
        exam.instruction_free("盾墙只给一名高塔炮手吗？\n只答是或否。")
        == "盾墙只给一名高塔炮手吗？"
    )
    assert (
        exam.instruction_free("是否只保留最后一张的效果？")
        == "是否只保留最后一张的效果？"
    )
    assert exam.instruction_free("伤害多少？\n答案只写“是”或“否”。") == "伤害多少？"


# ---------------------------------------------------------------- 组合题重写与清理


def test_combo_render_is_natural_and_keeps_answers():
    from datagen.knowledge.merged_v3 import combo_render

    rows, stats = combo_render.rendered(1, "train")
    assert stats["kept"] > 16000
    flagged = sum(1 for r in rows if r["metadata"].get("no_diff_no_reason"))
    assert flagged <= 0.05 * stats["kept"]
    banned = ("1000000", "统一生命起点", "合法菜单", "候选槽位", "前置", "v0.111.0。")
    for row in rows[:500]:
        question = row["messages"][1]["content"]
        assert not any(b in question for b in banned), question
        c = row["metadata"]["four_cells"]
        assert row["answer"]["结果"] == c["AB"]


def test_combo_render_identify_choice_matches():
    from datagen.knowledge.merged_v3 import combo_render

    rows, _ = combo_render.rendered(4, "train")
    for row in rows[:300]:
        text = row["messages"][2]["content"]
        if not text.startswith("{"):
            assert text.startswith(f"选{row['answer']['选项']}")


def test_cleanup_predicates_and_rewrite():
    from datagen.knowledge.merged_v3 import cleanup

    assert cleanup.low_info_question("磨蚀未升级时需要多少颗星星？", 0, "silent")
    assert not cleanup.low_info_question("星星费用是多少？", 0, "regent")
    assert cleanup.low_info_question(
        "在进阶3，没有其他加成时，小啃兽初次出现时拥有多少点格挡？", 0, None
    )
    assert not cleanup.low_info_question("小啃兽初次出现时拥有多少点格挡？", 5, None)
    row = {"metadata": {"entity_id": "FAKE_ANCHOR"}}
    assert cleanup.mentions_excluded(row, "")
    assert cleanup.mentions_excluded({"metadata": {}}, "持有锚？？？时")
    assert not cleanup.mentions_excluded({"metadata": {}}, "持有锚时")
    qa = [
        {
            "id": "x",
            "prompt": [
                {"role": "system", "content": "s"},
                {
                    "role": "user",
                    "content": "进阶0—7的永世沙漏这次选消退，能只看招式名称就忽略它的具体数值和附加效果吗？",
                },
            ],
            "completion": [
                {"role": "assistant", "content": "不能。每段基础伤害22点。"}
            ],
            "metadata": {"source_class": "batch2"},
        }
    ]
    out, report = cleanup.rewrite_skeletons(qa)
    assert (
        out[0]["prompt"][1]["content"]
        == "进阶0—7的永世沙漏用消退时，具体打多少、附带什么？"
    )
    assert out[0]["completion"][0]["content"] == "每段基础伤害22点。"
    assert report["rewritten"] == {"batch2": 1}


def test_power_exam_supplement_uses_existing_facts():
    from datagen.knowledge.merged_v3 import cleanup

    items = cleanup.supplement_power_exam([])
    assert items and all(
        i["answer"] is True and i["metadata"]["basis_fact_text"] in i["question"]
        for i in items
    )
    assert not any(i["entity_id"] in cleanup.EXCLUDED_ONLY for i in items)


def test_combo_layer4_identification_only_and_no_decomposition():
    from datagen.knowledge.merged_v3 import combo_render

    for layer in (1, 4):
        rows, stats = combo_render.rendered(layer, "train")
        for row in rows[:800]:
            q, a = row["messages"][1]["content"], row["messages"][2]["content"]
            assert "交互量" not in json.dumps(row["answer"], ensure_ascii=False)
            assert "各自效果" not in q and "协同或抵消" not in q
            assert "单独＋" not in a and "单独－" not in a and "叠在一起" not in a
            assert "选可选的第一张" not in q
    assert stats["dropped"].get("交互量问法已去掉", 0) > 0
