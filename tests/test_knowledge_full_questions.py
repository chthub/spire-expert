"""全量接口用微型已核实 records 测试；不启动游戏、模型或最终导出。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from typing import Any

import pytest

from datagen.knowledge.full_questions import (
    EXAM_TEMPLATES,
    TRAIN_TEMPLATES,
    audit_json_answer_types,
    audit_numeric_upgrade_pairs,
    audit_question_semantics,
    complete_numeric_upgrade_evidence,
    coverage_report,
    make_questions,
)
from datagen.knowledge.generate import SYSTEM

Record = dict[str, Any]
SOURCE = {"kind": "engine_execution", "detail": "测试用已核实事实"}


def fact(key: str, value: Any, **extra: Any) -> Record:
    return {
        "key": key,
        "label": "不能直接拼入题面的内部标题",
        "value": value,
        "source": SOURCE.copy(),
        **extra,
    }


def entity(category: str, identity: str, name: str, **extra: Any) -> Record:
    return {
        "category": category,
        "id": identity,
        "name_zh": name,
        "name_en": identity.title().replace("_", " "),
        "character": "shared",
        "rarity": None,
        "type": None,
        "target": None,
        "game_version": "v0.111.0",
        "facts": [],
        "descriptions": {},
        **extra,
    }


@pytest.fixture
def records() -> list[Record]:
    cards = [
        fact(key, value, variant=variant)
        for variant, cost, damage, block, flags in (
            ("base", 1, 6, 3, ["Exhaust"]),
            ("upgraded", 0, 9, 5, []),
        )
        for key, value in (
            ("base_cost", cost),
            ("base_damage", damage),
            ("base_block", block),
            ("flags", flags),
            ("card_type", "Attack"),
            ("target_type", "AnyEnemy"),
        )
    ]
    hp = [
        fact(key, value, ascension=a)
        for a in range(11)
        for key, value in (
            ("hp_min", 20 if a < 8 else 22),
            ("hp_max", 24 if a < 8 else 27),
        )
    ]
    return [
        entity(
            "cards",
            "STRIKE",
            "打击",
            can_upgrade=True,
            character="ironclad",
            rarity="common",
            type="Attack",
            target="AnyEnemy",
            facts=cards,
            descriptions={
                "zhs": {
                    "base": "造成6点伤害，获得3点格挡。消耗。",
                    "upgraded": "造成9点伤害，获得5点格挡。",
                }
            },
        ),
        entity(
            "potions",
            "FIRE_POTION",
            "火焰药水",
            rarity="common",
            facts=[fact("damage", 20)],
            descriptions={"zhs": {"base": "对一个敌人造成20点伤害。"}},
        ),
        entity(
            "relics",
            "BURNING_BLOOD",
            "燃烧之血",
            character="ironclad",
            rarity="starter",
            facts=[fact("heal", 6)],
            descriptions={"zhs": "每次战斗结束后，恢复6点生命。"},
        ),
        entity(
            "monsters",
            "NIBBIT",
            "尼比特",
            type="normal",
            facts=hp,
            description_kind="scope_summary",
            descriptions={"zhs": "内部范围说明，不能当效果题。"},
        ),
        entity(
            "cards",
            "DOWSING",
            "探寻",
            character="quest",
            rarity="Quest",
            type="Quest",
            facts=[
                fact("base_cost", -2, variant="base"),
                fact("base_damage", 99, variant="base"),
                fact("executed_damage", 99, variant="upgraded"),
                fact("star_cost", 0, variant="base"),
                fact("base_block", 0, variant="base"),
                fact("flags", ["Unplayable"], variant="base"),
            ],
            descriptions={"zhs": {"base": "任务完成时获得奖励。"}},
        ),
        entity(
            "cards",
            "SQUEEZE",
            "榨取",
            can_upgrade=True,
            character="necrobinder",
            type="Attack",
            facts=[
                fact("base_damage", 30, variant="base"),
                fact("calculated_damage", 36, variant="upgraded"),
                fact(
                    "executed_damage",
                    25,
                    variant="base",
                    scope="无其他加成、场上只有奥斯提时。",
                ),
                fact(
                    "executed_damage",
                    30,
                    variant="upgraded",
                    scope="无其他加成、场上只有奥斯提时。",
                ),
            ],
            descriptions={
                "zhs": {"base": "造成30点伤害。", "upgraded": "造成36点伤害。"}
            },
        ),
    ]


def text(row: Record) -> str:
    return row["prompt"][1]["content"] + "\n" + row["completion"][0]["content"]


def test_interface_schema_complete_entities_and_no_side_effects(records):
    original = copy.deepcopy(records)
    qa, exam = make_questions(records)
    assert records == original
    expected = {e["id"] for e in records}
    assert {r["metadata"]["entity_id"] for r in qa} == expected
    assert {r["entity_id"] for r in exam} == expected
    assert len({r["id"] for r in qa + exam}) == len(qa + exam)
    for row in qa:
        assert row["sample_type"] == "qa"
        assert row["loss_mode"] == "completion_only"
        assert [p["role"] for p in row["prompt"]] == ["system", "user"]
        assert row["prompt"][0]["content"] == SYSTEM
        assert [p["role"] for p in row["completion"]] == ["assistant"]
        assert row["metadata"]["template_split"] == "train"
        assert row["metadata"]["answer_sources"]
    for row in exam:
        assert row["question"] and "answer" in row
        assert row["metadata"]["template_split"] == "exam"
        assert row["metadata"]["answer_sources"]
        if row.get("choices"):
            assert set(row["choices"]) == set("ABCD")
            assert len(set(row["choices"].values())) == 4
            assert row["answer"] in row["choices"]


def test_templates_and_actual_questions_are_disjoint(records):
    assert set(TRAIN_TEMPLATES.values()).isdisjoint(EXAM_TEMPLATES.values())
    qa, exam = make_questions(records)
    assert {r["prompt"][1]["content"] for r in qa}.isdisjoint(
        r["question"] for r in exam
    )
    assert {r["metadata"]["template_id"] for r in qa}.isdisjoint(
        r["metadata"]["template_id"] for r in exam
    )
    forbidden = re.compile(
        r"\b(?:base_cost|base_damage|AnyEnemy|Attack|STRIKE|FIRE_POTION|DOWSING|SQUEEZE)\b"
    )
    for row in qa:
        assert not forbidden.search(text(row))
        assert "不能直接拼入题面的内部标题" not in text(row)
        assert "engine_execution" not in text(row)
    assert all(not forbidden.search(r["question"]) for r in exam)


def test_all_verified_basic_facts_covered_in_both_splits(records):
    qa, exam = make_questions(records)
    report = coverage_report(records, qa, exam)
    assert report["entities_total"] == len(records)
    for row in report["entities"]:
        if row["entity_id"] in {"DOWSING", "SQUEEZE"}:
            continue
        assert row["covered_facts"] == {
            "train": row["facts_total"],
            "exam": row["facts_total"],
        }
        assert row["uncovered_numeric"] == {"train": [], "exam": []}
    damage = next(
        r
        for r in qa
        if r["metadata"]["entity_id"] == "STRIKE"
        and r["metadata"]["question_type"] == "upgrade"
        and r["metadata"]["answer_value"] == 3
    )
    assert "6点" in text(damage) and "9点" in text(damage)


def test_discrete_hp_uses_exact_set_and_does_not_infer_continuous_range():
    e = entity(
        "monsters",
        "SEGMENT",
        "千足虫节段",
        facts=[
            fact("hp_min", 40, ascension=0),
            fact("hp_max", 44, ascension=0),
            fact("hp_values", [44, 40, 42], ascension=0),
            fact("initial_block", 5, ascension=0),
            fact("initial_power.UNKNOWN", 2, ascension=0),
        ],
    )
    qa, exam = make_questions([e])
    assert all(
        row["metadata"]["question_type"] not in {"hp_range", "hp_boundary", "hp_change"}
        for row in qa
    )
    assert all("40至44点之间" not in text(row) for row in qa)
    sets = [row for row in exam if row["question_type"] == "hp_values"]
    assert len(sets) == 1 and sets[0]["answer"] == [40, 42, 44]
    assert any("40、42、44" in text(row) for row in qa)
    block = [row for row in qa if row["metadata"]["fact_indices"] == [3]]
    assert len(block) == 1 and "进阶0" in text(block[0])
    report = coverage_report([e], qa, exam)
    assert report["covered_facts"] == {"train": 4, "exam": 4}
    assert report["unknown_keys"] == {"initial_power.UNKNOWN": 1}
    assert report["entities"][0]["uncovered_numeric"] == {"train": [4], "exam": [4]}


@pytest.mark.parametrize(
    "values,verified", [([40, 42, 44], False), ([], True), ([40, 40, 44], True)]
)
def test_unverified_or_invalid_discrete_set_does_not_turn_bounds_into_interval(
    values, verified
):
    e = entity(
        "monsters",
        "SEGMENT",
        "千足虫节段",
        facts=[
            fact("hp_min", 40, ascension=0),
            fact("hp_max", 44, ascension=0),
            fact("hp_values", values, ascension=0, verified=verified),
        ],
    )
    qa, exam = make_questions([e])
    assert all(
        row["metadata"]["question_type"] not in {"hp_range", "hp_boundary", "hp_values"}
        for row in qa
    )
    assert {row["question_type"] for row in exam} >= {"hp_min", "hp_max"}
    assert coverage_report([e], qa, exam)["covered_facts"] == {"train": 2, "exam": 2}


def test_hp_all_ascensions_boundary_and_change(records):
    qa, exam = make_questions(records)
    hp_rows = [r for r in exam if r["entity_id"] == "NIBBIT"]
    for a in range(11):
        lower = next(
            r
            for r in hp_rows
            if r["question_type"] == "hp_min" and f"进阶{a}时" in r["question"]
        )
        upper = next(
            r
            for r in hp_rows
            if r["question_type"] == "hp_max" and f"进阶{a}时" in r["question"]
        )
        assert lower["answer"] == (20 if a < 8 else 22)
        assert upper["answer"] == (24 if a < 8 else 27)
        boundary = [
            r
            for r in hp_rows
            if r["question_type"] == "hp_boundary" and f"进阶{a}的" in r["question"]
        ]
        assert {r["answer"] for r in boundary} == {True, False}
    changes = [r for r in hp_rows if r["question_type"] == "hp_change"]
    assert len(changes) == 1
    assert changes[0]["answer"] == 3
    assert "进阶8" in changes[0]["question"]
    assert any(r["metadata"]["question_type"] == "hp_range" for r in qa)


def test_short_formats_are_scalar_legal_reproducible_and_not_intros(records):
    qa, exam = make_questions(records, seed=123)
    assert (qa, exam) == make_questions(records, seed=123)
    assert (qa, exam) != make_questions(records, seed=456)
    short = [r for r in qa if r["metadata"]["answer_format"] != "natural"]
    assert len(short) == round(len(qa) * 0.3)
    assert len(qa) - len(short) > len(short)
    for row in short:
        metadata = row["metadata"]
        assert metadata["short_eligible"]
        assert metadata["question_type"] not in {
            "introduction",
            "effect",
            "upgrade_effect",
            "upgrade",
            "keywords",
            "hp_range",
        }
        answer = row["completion"][0]["content"]
        fmt = metadata["answer_format"]
        if fmt == "json":
            parsed = json.loads(answer)
            assert set(parsed) == {"答案"}
            assert type(parsed["答案"]) is type(metadata["answer_value"])
            assert parsed["答案"] == metadata["answer_value"]
            assert len(str(parsed["答案"])) <= 30
        elif fmt == "number":
            assert float(answer) == metadata["answer_value"]
        elif fmt == "boolean":
            assert answer in {"是", "否"}
        elif fmt == "choice":
            assert answer in {"A", "B"}
        else:
            assert fmt == "name" and answer == metadata["answer_value"]
    assert all(
        r["metadata"]["answer_format"] == "natural"
        for r in qa
        if r["metadata"]["question_type"] == "introduction"
    )


def test_json_short_answers_preserve_native_bool_and_pass_strict_grader(records):
    from eval.knowledge_exam import grade_answer

    qa, _ = make_questions(records, seed=123)
    rows = [row for row in qa if row["metadata"]["answer_format"] == "json"]
    bool_rows = [row for row in rows if type(row["metadata"]["answer_value"]) is bool]
    assert {row["metadata"]["answer_value"] for row in bool_rows} == {True, False}
    for row in rows:
        answer = row["completion"][0]["content"]
        gold = row["metadata"]["answer_value"]
        assert type(json.loads(answer)["答案"]) is type(gold)
        assert grade_answer(answer, gold)["correct"] is True


def test_dowsing_and_squeeze_do_not_teach_preview_damage(records):
    qa, exam = make_questions(records)
    dowsing = [r for r in qa if r["metadata"]["entity_id"] == "DOWSING"]
    assert all(
        r["metadata"]["question_type"]
        not in {"number", "unplayable", "keywords", "upgrade"}
        for r in dowsing
    )
    assert all("99" not in text(r) for r in dowsing)
    assert any("任务牌" in text(r) for r in dowsing)
    squeeze = [r for r in qa if r["metadata"]["entity_id"] == "SQUEEZE"]
    assert all("36" not in text(r) for r in squeeze)
    assert all("显示的伤害" not in text(r) for r in squeeze)
    assert any(r["metadata"]["answer_value"] == 25 for r in squeeze)
    report = coverage_report(records, qa, exam)
    reasons = report["uncovered_reasons"]
    assert reasons["squeeze_preview_not_execution"] == 2
    assert reasons["dowsing_not_a_playable_attack"] == 6


def test_unknown_unverified_and_nested_numeric_not_claimed_covered():
    e = entity(
        "relics",
        "TEST_RELIC",
        "测试遗物",
        facts=[
            fact("mystery", 137),
            fact("nested_unknown", {"count": 23}),
            fact("heal", 917, verified=False),
            fact("strength", 18, status="pending"),
        ],
        metadata={"unverified_variables": ["UnknownDamage"]},
        descriptions={"zhs": {"base": "恢复{UnknownDamage}点生命。"}},
    )
    qa, exam = make_questions([e])
    assert all(
        "137" not in text(r) and "917" not in text(r) and "UnknownDamage" not in text(r)
        for r in qa
    )
    assert all(not r["metadata"]["fact_indices"] for r in qa + exam)
    report = coverage_report([e], qa, exam)
    assert report["unknown_keys"] == {"mystery": 1, "nested_unknown": 1}
    assert report["numeric_facts"] == 4
    assert report["covered_facts"] == {"train": 0, "exam": 0}
    assert report["entities"][0]["uncovered_numeric"] == {
        "train": [0, 1, 2, 3],
        "exam": [0, 1, 2, 3],
    }


def test_reverse_unique_in_explicit_candidate_range_and_symmetric_choices():
    entities = [
        entity("potions", f"POTION_{i}", name, descriptions={"zhs": {"base": effect}})
        for i, (name, effect) in enumerate(
            (
                ("火焰药水", "造成20点伤害。"),
                ("格挡药水", "获得12点格挡。"),
                ("力量药水", "获得2点力量。"),
                ("敏捷药水", "获得2点敏捷。"),
                ("另一瓶火焰药水", "造成20点伤害。"),
            )
        )
    ]
    qa, exam = make_questions(entities)
    reverse = [r for r in exam if r["question_type"] == "reverse"]
    assert len(reverse) == 5
    effects = {e["name_zh"]: e["descriptions"]["zhs"]["base"] for e in entities}
    for row in reverse:
        correct = row["choices"][row["answer"]]
        options = list(row["choices"].values())
        assert sum(effects[name] == effects[correct] for name in options) == 1
        assert all(name in effects for name in options)
        assert all("因为" not in name for name in options)
    train_reverse = [r for r in qa if r["metadata"]["question_type"] == "reverse"]
    assert all("只考虑" in r["prompt"][1]["content"] for r in train_reverse)
    ambiguous = [
        entity(
            "potions",
            f"SAME_{i}",
            f"同效药水{i}",
            descriptions={"zhs": {"base": "恢复5点生命。"}},
        )
        for i in range(4)
    ]
    q, x = make_questions(ambiguous)
    assert all(r["metadata"]["question_type"] != "reverse" for r in q)
    assert all(r["question_type"] != "reverse" for r in x)


def test_unresolvable_same_role_names_are_reported_without_internal_id_fallback():
    records = [
        entity(
            "potions",
            f"DISTINCT_{i}",
            name,
            name_en="",
            descriptions={"zhs": {"base": effect}},
        )
        for i, (name, effect) in enumerate(
            (
                ("同名药水", "获得1点力量。"),
                ("同名药水", "获得2点敏捷。"),
                ("火焰药水", "造成20点伤害。"),
                ("格挡药水", "获得12点格挡。"),
                ("生命药水", "恢复5点生命。"),
                ("抽牌药水", "抽3张牌。"),
            )
        )
    ]
    with pytest.raises(ValueError, match="无法用类别、角色及原生英文名自然区分"):
        make_questions(records)
    report = coverage_report(records, [], [])
    assert len(report["ambiguous_entities"]) == 2
    assert {row["entity_id"] for row in report["ambiguous_entities"]} == {
        "DISTINCT_0",
        "DISTINCT_1",
    }
    assert all(
        "DISTINCT" not in row["display_name"] for row in report["ambiguous_entities"]
    )


@pytest.mark.parametrize("other_english", ["", "Fire Potion"])
def test_missing_or_duplicate_native_english_cannot_naturally_resolve_group(
    other_english,
):
    records = [
        entity("potions", "PRIVATE_A", "同名药水", name_en="Fire Potion"),
        entity("potions", "PRIVATE_B", "同名药水", name_en=other_english),
    ]
    with pytest.raises(ValueError, match="无法用类别、角色及原生英文名自然区分"):
        make_questions(records)
    assert len(coverage_report(records, [], [])["ambiguous_entities"]) == 2


def test_cross_category_same_chinese_and_english_name_has_unique_prompts():
    records = [
        entity(
            "relics",
            "BYRDPIP",
            "鸟宝宝",
            name_en="Byrdpip",
            descriptions={"zhs": {"base": "战斗开始时获得1点力量。"}},
        ),
        entity(
            "monsters",
            "BYRDPIP",
            "鸟宝宝",
            name_en="Byrdpip",
            descriptions={"zhs": {"base": "初始生命为10点。"}},
        ),
    ]
    qa, exam = make_questions(records)
    intro = [row for row in qa if row["metadata"]["question_type"] == "introduction"]
    assert {row["prompt"][1]["content"] for row in intro} == {
        "请向刚接触游戏的玩家介绍鸟宝宝（遗物）。",
        "请向刚接触游戏的玩家介绍鸟宝宝（敌人）。",
    }
    identity = [row for row in qa if row["metadata"]["question_type"] == "identity"]
    assert len({row["prompt"][1]["content"] for row in identity}) == 2
    assert any("遗物“Byrdpip”" in row["prompt"][1]["content"] for row in identity)
    assert any("敌人“Byrdpip”" in row["prompt"][1]["content"] for row in identity)
    assert coverage_report(records, qa, exam)["ambiguous_entities"] == []


def test_same_category_same_role_name_uses_native_english_not_internal_id():
    records = [
        entity(
            "potions",
            "PRIVATE_A",
            "同名药水",
            name_en="Fire Potion",
            descriptions={"zhs": {"base": "造成20点伤害。"}},
        ),
        entity(
            "potions",
            "PRIVATE_B",
            "同名药水",
            name_en="Block Potion",
            descriptions={"zhs": {"base": "获得12点格挡。"}},
        ),
    ]
    qa, exam = make_questions(records)
    intros = [row for row in qa if row["metadata"]["question_type"] == "introduction"]
    assert any("同名药水（Fire Potion）" in text(row) for row in intros)
    assert any("同名药水（Block Potion）" in text(row) for row in intros)
    assert all("PRIVATE_" not in text(row) for row in qa)
    assert all("PRIVATE_" not in row["question"] for row in exam)
    assert not coverage_report(records, qa, exam)["ambiguous_entities"]


def test_nonunique_english_reverse_name_question_is_omitted():
    records = [
        entity("potions", "POTION_A", "火焰药水", name_en="Fire Potion"),
        entity("potions", "POTION_B", "格挡药水", name_en="Fire Potion"),
    ]
    qa, exam = make_questions(records)
    assert all(row["metadata"]["question_type"] != "identity" for row in qa)
    assert sum(row["question_type"] == "identity" for row in exam) == 2
    assert {row["metadata"]["entity_id"] for row in qa} == {"POTION_A", "POTION_B"}


def test_same_chinese_name_qualified_by_character():
    entities = [
        entity(
            "cards",
            f"STRIKE_{character.upper()}",
            "打击",
            character=character,
            type="Attack",
        )
        for character in ("ironclad", "silent")
    ]
    qa, exam = make_questions(entities)
    for row in qa:
        if row["metadata"]["question_type"] != "identity":
            expected = (
                "铁甲战士的打击"
                if row["metadata"]["character"] == "ironclad"
                else "静默猎手的打击"
            )
            assert expected in row["prompt"][1]["content"]
    assert all("的打击" in row["question"] for row in exam)


def test_unplayable_negative_x_cost_and_missing_variant_fallback():
    e = entity(
        "cards",
        "TASK",
        "任务",
        type="Skill",
        facts=[
            fact("base_cost", -2, variant="base"),
            fact("flags", ["Unplayable"], variant="base"),
        ],
    )
    qa, exam = make_questions([e])
    assert any(
        r["question_type"] == "unplayable" and r["answer"] is False for r in exam
    )
    assert all("-2" not in text(r) for r in qa)
    x = entity(
        "cards",
        "X_CARD",
        "能量技能",
        is_x_cost=True,
        facts=[fact("base_cost", -1, variant="base")],
    )
    q, _ = make_questions([x])
    assert any("X费" in text(r) for r in q)
    assert all("-1" not in text(r) for r in q)


def test_negative_cost_requires_x_evidence_and_unplayable_takes_priority():
    curse = entity(
        "cards",
        "CURSE",
        "诅咒",
        type="Curse",
        is_x_cost=False,
        facts=[
            fact("base_cost", -1, variant="base"),
            fact("flags", ["Unplayable"], variant="base"),
        ],
    )
    qa, exam = make_questions([curse])
    assert all("采用X费" not in text(row) for row in qa)
    assert any("不能主动打出" in text(row) for row in qa)
    report = coverage_report([curse], qa, exam)
    assert report["covered_facts"] == {"train": 2, "exam": 2}
    ambiguous = entity(
        "cards", "NEGATIVE", "负费用卡牌", facts=[fact("base_cost", -1, variant="base")]
    )
    q, x = make_questions([ambiguous])
    assert all(row["metadata"]["question_type"] != "number" for row in q)
    assert coverage_report([ambiguous], q, x)["uncovered_reasons"] == {
        "unknown_cost_semantics": 1
    }
    x_fact = entity(
        "cards",
        "X_COST",
        "能量卡牌",
        facts=[
            fact("base_cost", -1, variant="base"),
            fact("is_x_cost", True, variant="base"),
        ],
    )
    q, _ = make_questions([x_fact])
    assert any("采用X费" in text(row) for row in q)


def test_cannot_upgrade_ignores_fake_upgrade_variants():
    e = entity(
        "cards",
        "NO_UPGRADE",
        "不可升级卡牌",
        type="Attack",
        can_upgrade=False,
        facts=[
            fact("base_damage", 6, variant="base"),
            fact("base_damage", 99, variant="upgraded"),
        ],
        descriptions={"zhs": {"base": "造成6点伤害。", "upgraded": "造成99点伤害。"}},
    )
    qa, exam = make_questions([e])
    assert all("99" not in text(row) and "升级后" not in text(row) for row in qa)
    assert all("升级后" not in row["question"] for row in exam)
    assert coverage_report([e], qa, exam)["uncovered_reasons"] == {"not_upgradable": 1}
    e.pop("can_upgrade")
    e["facts"].append(fact("upgradable", False, variant="base"))
    q, x = make_questions([e])
    assert all("99" not in text(row) for row in q)
    assert any(row["question_type"] == "rule" and row["answer"] is False for row in x)


def test_empty_minimal_input_and_incomplete_hp():
    assert make_questions([]) == ([], [])
    minimal = entity("cards", "MINIMAL", "基础卡", name_en="")
    qa, exam = make_questions([minimal])
    assert len(qa) == len(exam) == 2
    assert exam[0]["answer"] == "卡牌"
    e = entity(
        "monsters", "MONSTER", "测试敌人", facts=[fact("hp_min", 10, ascension=0)]
    )
    qa, exam = make_questions([e])
    assert any(r["question_type"] == "hp_min" for r in exam)
    assert all(r["question_type"] != "hp_max" for r in exam)
    assert all(r["metadata"]["question_type"] != "hp_boundary" for r in qa)


def test_non_finite_values_and_invalid_hp_are_reported_not_taught():
    e = entity(
        "monsters",
        "BAD_HP",
        "测试敌人",
        facts=[
            fact("hp_min", 20, ascension=0),
            fact("hp_max", 10, ascension=0),
            fact("hp_min", 17, ascension=11),
            fact("heal", float("nan")),
            fact("block", True),
        ],
    )
    qa, exam = make_questions([e])
    report = coverage_report([e], qa, exam)
    assert report["covered_facts"] == {"train": 0, "exam": 0}
    assert report["uncovered_reasons"] == {
        "no_question_generated": 2,
        "invalid_hp_bound": 1,
        "non_numeric_value": 2,
    }


def test_echo_form_zero_pod_fields_are_not_damage_or_block_questions():
    e = entity(
        "cards",
        "ECHO_FORM",
        "回响形态",
        type="Power",
        can_upgrade=True,
        facts=[
            fact("base_cost", 3, variant="base"),
            fact("base_damage", 0, variant="base"),
            fact("base_block", 0, variant="base"),
            fact("base_cost", 3, variant="upgraded"),
            fact("base_damage", 0, variant="upgraded"),
            fact("base_block", 0, variant="upgraded"),
        ],
        descriptions={
            "zhs": {
                "base": "你每回合打出的第一张牌会被打出两次。",
                "upgraded": "你每回合打出的第一张牌会被打出两次。",
            }
        },
    )
    qa, exam = make_questions([e])
    assert all("伤害" not in text(row) and "格挡" not in text(row) for row in qa)
    assert all(
        "伤害" not in row["question"] and "格挡" not in row["question"] for row in exam
    )
    assert any("打出两次" in text(row) for row in qa)
    report = coverage_report([e], qa, exam)
    assert report["uncovered_reasons"] == {"non_display_pod_zero": 4}
    assert report["covered_facts"] == {"train": 2, "exam": 2}
    assert report["entities"][0]["uncovered_numeric"] == {
        "train": [1, 2, 4, 5],
        "exam": [1, 2, 4, 5],
    }


@pytest.mark.parametrize("pod_damage", [0, 9])
def test_memento_mori_dynamic_effect_separate_from_pod_base(pod_damage):
    e = entity(
        "cards",
        "MEMENTO_MORI",
        "铭记死亡",
        type="Attack",
        facts=[
            fact("base_cost", 0, variant="base"),
            fact("base_damage", pod_damage, variant="base"),
            fact("base_block", 0, variant="base"),
            fact("calculation_base", 9, variant="base"),
            fact("calculated_damage_count0_1", [9, 13], variant="base"),
        ],
        descriptions={
            "zhs": {"base": "造成9点伤害。本回合每丢弃过一张牌，则增加4点额外伤害。"}
        },
    )
    qa, exam = make_questions([e])
    assert any("增加4点额外伤害" in text(row) for row in qa)
    assert all(
        "实际伤害" not in text(row) and "实际造成" not in text(row) for row in qa
    )
    assert all(
        "牌面伤害" not in row["question"] and "实际伤害" not in row["question"]
        for row in exam
    )
    damage_qa = [row for row in qa if row["metadata"]["fact_indices"] == [1]]
    damage_exam = [row for row in exam if row["metadata"]["fact_indices"] == [1]]
    if pod_damage:
        assert len(damage_qa) == len(damage_exam) == 1
        assert "伤害的基础值" in damage_qa[0]["prompt"][1]["content"]
        assert "伤害基础值" in damage_exam[0]["question"]
        assert damage_exam[0]["answer"] == 9
    else:
        assert not damage_qa and not damage_exam
    # 零费用仍是有意义的数值事实，与默认零伤害/格挡严格区分。
    cost = [row for row in exam if row["metadata"]["fact_indices"] == [0]]
    assert len(cost) == 1 and cost[0]["answer"] == 0
    report = coverage_report([e], qa, exam)
    assert report["uncovered_reasons"]["non_display_pod_zero"] == (
        1 if pod_damage else 2
    )
    assert report["unknown_keys"] == {
        "calculation_base": 1,
        "calculated_damage_count0_1": 1,
    }
    assert all(
        3 not in row["metadata"]["fact_indices"]
        and 4 not in row["metadata"]["fact_indices"]
        for row in qa + exam
    )


def test_nonzero_pod_block_is_explicitly_a_base_value():
    e = entity(
        "cards",
        "DEFEND",
        "防御",
        type="Skill",
        facts=[fact("base_block", 5, variant="base")],
    )
    qa, exam = make_questions([e])
    query = next(row for row in qa if row["metadata"]["fact_indices"] == [0])
    assert "格挡的基础值" in query["prompt"][1]["content"]
    assert any("格挡基础值" in row["question"] for row in exam)
    assert "实际" not in text(query)


def test_unknown_action_scope_and_probe_dispatch_not_normal_play():
    e = entity(
        "cards",
        "SCOPED_CARD",
        "条件卡牌",
        facts=[
            fact("executed_damage", 25),
            fact("executed_damage", 70, scope="独立Rust probe固定夹具、直接调用分派。"),
            fact("probe_executed_damage", 98, scope="分派执行结果"),
            fact("base_damage", 6),
        ],
    )
    qa, exam = make_questions([e])
    assert all(
        "70" not in text(row) and "25" not in text(row) and "98" not in text(row)
        for row in qa
    )
    assert all("probe" not in text(row) and "分派" not in text(row) for row in qa)
    assert any(row["metadata"]["answer_value"] == 6 for row in qa)
    report = coverage_report([e], qa, exam)
    assert report["unknown_keys"] == {"probe_executed_damage": 1}
    assert report["uncovered_reasons"] == {
        "missing_action_scope": 1,
        "unreadable_scope": 1,
        "unknown_key": 1,
    }
    e["facts"][0]["question_scope"] = "没有其他加成，手中没有其他牌时。"
    q, _ = make_questions([e])
    assert any(row["metadata"]["answer_value"] == 25 for row in q)


def test_partial_description_not_called_complete_and_keyword_localization():
    e = entity(
        "cards",
        "PARTIAL",
        "部分效果卡牌",
        facts=[fact("flags", ["Sly"], variant="base")],
        descriptions={"zhs": {"base": "抽1张牌。"}},
        metadata={
            "keyword_names_zh": {"Sly": "奇巧"},
            "description_omissions": [
                {"lang": "zhs", "variant": "base", "fields": ["Damage"]}
            ],
            "unavailable_variables": [{"field": "Damage", "candidate": 98765}],
        },
    )
    qa, exam = make_questions([e])
    assert all(row["metadata"]["question_type"] != "effect" for row in qa)
    assert all("抽1张牌" not in text(row) and "98765" not in text(row) for row in qa)
    assert any("奇巧" in text(row) for row in qa)
    assert all("狡猾" not in text(row) for row in qa)
    report = coverage_report([e], qa, exam)
    assert report["unavailable_variables_total"] == 1
    assert report["entities"][0]["description_omissions"]
    assert report["entities_with_questions"] == {"train": 1, "exam": 1}


def test_no_filter_on_natural_game_content():
    e = entity(
        "relics",
        "LOOP",
        "测试遗物",
        descriptions={"zhs": {"base": "效果可无限循环触发。"}},
    )
    qa, _ = make_questions([e])
    assert any("无限循环" in text(r) for r in qa)


def test_template_types_are_meaningful_without_internal_title_prefix(records):
    qa, _ = make_questions(records)
    counts = Counter(r["metadata"]["question_type"] for r in qa)
    assert counts["introduction"] == len(records)
    assert counts["upgrade"] and counts["hp_boundary"] and counts["hp_change"]
    assert all(
        not r["prompt"][1]["content"].startswith(
            ("单点：", "反向：", "比较：", "事实：")
        )
        for r in qa
    )


def test_pair_audit_includes_equal_values_and_each_condition():
    e = entity(
        "cards",
        "PAIR",
        "配对牌",
        can_upgrade=True,
        facts=[
            fact(
                "base_cost",
                cost,
                variant=variant,
                question_scope=f"初始能量为{energy}点",
            )
            for energy in (3, 4)
            for variant, cost in (("base", 1), ("upgraded", 1))
        ],
    )
    qa, exam = make_questions([e])
    report = audit_numeric_upgrade_pairs([e], qa, exam)
    assert report["teachable_pairs"] == report["equal_value_pairs"] == 2
    assert report["covered_pairs"] == {"train": 2, "exam": 2}
    assert report["fully_paired_cards"] == {"train": 1, "exam": 1}
    assert len({row["id"] for row in qa + exam}) == len(qa + exam)
    upgraded = [row for row in exam if row["question_type"] == "upgrade"]
    assert len(upgraded) == 2
    assert all(row["answer"] == 0 for row in upgraded)
    assert all(
        row["metadata"]["answer_policy"] == "calculation_last_line" for row in upgraded
    )
    train = [row for row in qa if row["metadata"]["question_type"] == "upgrade"]
    assert all(
        "1 - 1 = 0" in text(row) and row["completion"][0]["content"].endswith("\n0")
        for row in train
    )
    assert audit_question_semantics([e], qa, exam)["issues"] == []


@pytest.mark.parametrize("condition", ["question_scope", "ascension", "conditions"])
def test_pair_audit_does_not_pair_different_conditions(condition):
    e = entity(
        "cards",
        "CONDITIONS",
        "条件牌",
        can_upgrade=True,
        facts=[
            fact(
                "base_damage",
                6,
                variant="base",
                **{condition: 0 if condition == "ascension" else "目标一"},
            ),
            fact(
                "base_damage",
                9,
                variant="upgraded",
                **{condition: 1 if condition == "ascension" else "目标二"},
            ),
        ],
    )
    qa, exam = make_questions([e])
    assert not any(row["question_type"] == "upgrade" for row in exam)
    report = audit_numeric_upgrade_pairs([e], qa, exam)
    assert report["missing_evidence_groups"] == 2
    assert {tuple(row["missing_variants"]) for row in report["missing_evidence"]} == {
        ("base",),
        ("upgraded",),
    }


def test_factories_and_different_descriptions_do_not_prove_legal_upgrade():
    e = entity(
        "cards",
        "FACTORY",
        "工厂牌",
        type="Attack",
        facts=[
            fact("base_damage", 6, variant="base"),
            fact("base_damage", 99, variant="upgraded"),
        ],
        descriptions={"zhs": {"base": "造成6点伤害。", "upgraded": "造成99点伤害。"}},
        metadata={"native_pod": {"base": {"upgradable": False}}},
    )
    for metadata in (e["metadata"], {}):
        e["metadata"] = metadata
        qa, exam = make_questions([e])
        assert all("99" not in text(row) for row in qa)
        report = audit_numeric_upgrade_pairs([e], qa, exam)
        assert report["legally_upgradable_cards"] == 0
        assert len(report["illegal_factory_upgrades"]) == 1


def test_no_synthetic_upgrade_from_unavailable_candidate_or_identical_description():
    e = entity(
        "cards",
        "MISSING",
        "缺证牌",
        can_upgrade=True,
        facts=[fact("heal", 5, variant="base")],
        descriptions={"zhs": {"base": "恢复5点生命。", "upgraded": "恢复5点生命。"}},
        metadata={
            "unavailable_variables": [
                {
                    "field": "Heal",
                    "variant": "upgraded",
                    "candidate": 5,
                    "reason": "未执行",
                    "legal_variant": True,
                }
            ]
        },
    )
    original = copy.deepcopy(e)
    completed, supplement = complete_numeric_upgrade_evidence([e])
    assert completed == [e] == [original] and supplement["added_facts"] == 0
    qa, exam = make_questions(completed)
    report = audit_numeric_upgrade_pairs(completed, qa, exam)
    assert report["missing_evidence_groups"] == 1
    assert report["unavailable_variables_total"] == 1
    assert not any(row["question_type"] == "upgrade" for row in exam)


def test_stored_pod_proves_missing_zero_cost_not_non_display_zero_damage():
    source = {**SOURCE, "observation_path": "saved_observation.json"}
    e = entity(
        "cards",
        "POD",
        "观测牌",
        can_upgrade=True,
        facts=[
            fact("base_cost", 1, variant="base", source=source),
            fact("base_damage", 6, variant="base", source=source),
        ],
        metadata={"native_pod": {"upgraded": {"cost": 0, "damage": 0}}},
    )
    original = copy.deepcopy(e)
    completed, report = complete_numeric_upgrade_evidence([e])
    assert e == original
    assert report["added_facts"] == 1
    added = completed[0]["facts"][-1]
    assert (added["key"], added["value"], added["variant"]) == (
        "base_cost",
        0,
        "upgraded",
    )
    assert added["source"]["metadata_path"] == "metadata.native_pod.upgraded.cost"
    qa, exam = make_questions(completed)
    assert audit_numeric_upgrade_pairs(completed, qa, exam)["covered_pairs"] == {
        "train": 1,
        "exam": 1,
    }
    again, report = complete_numeric_upgrade_evidence(completed)
    assert again == completed and report["added_facts"] == 0


def test_explicit_variant_independent_evidence_can_prove_same_value():
    e = entity(
        "cards",
        "INDEPENDENT",
        "同值牌",
        can_upgrade=True,
        facts=[
            fact(
                "heal",
                5,
                variant="base",
                source={
                    **SOURCE,
                    "variant_independent": True,
                    "applies_to_variants": ["base", "upgraded"],
                },
            )
        ],
    )
    completed, report = complete_numeric_upgrade_evidence([e])
    assert report["added_facts"] == 1
    qa, exam = make_questions(completed)
    pairs = audit_numeric_upgrade_pairs(completed, qa, exam)
    assert pairs["equal_value_pairs"] == 1
    assert pairs["covered_pairs"] == {"train": 1, "exam": 1}


def test_zero_pod_excluded_and_unknown_verified_numeric_explicitly_reported():
    e = entity(
        "cards",
        "GAPS",
        "缺口牌",
        can_upgrade=True,
        facts=[
            fact("base_damage", 0, variant=variant) for variant in ("base", "upgraded")
        ]
        + [
            fact("mystery", 5, variant="base"),
            fact("heal", 5, variant="base", verified=False),
        ],
    )
    qa, exam = make_questions([e])
    report = audit_numeric_upgrade_pairs([e], qa, exam)
    assert report["teachable_pairs"] == 0
    assert report["excluded_groups"]["non_display_pod_zero"] == 1
    assert report["missing_evidence_groups"] == 2
    assert any(
        row["key"] == "mystery" and row["reason"] == "unknown_key"
        for row in report["excluded"]
    )


@pytest.mark.parametrize(
    "key,label,source_field",
    [
        ("strength", "提供格挡", "Strength"),
        ("block", "提供格挡", "Heal"),
        ("heal", "造成伤害", "Heal"),
        ("damage", "造成伤害", "Block"),
    ],
)
def test_fact_key_label_source_attribute_mismatches_rejected(key, label, source_field):
    e = entity(
        "potions",
        "BAD",
        "错误药水",
        facts=[fact(key, 33, label=label, source={**SOURCE, "field": source_field})],
    )
    qa, exam = make_questions([e])
    assert all(not row["metadata"]["fact_indices"] for row in qa + exam)
    audit = audit_question_semantics([e], qa, exam)
    assert audit["fact_field_mismatches"] == 1
    assert coverage_report([e], qa, exam)["uncovered_reasons"] == {
        "semantic_field_mismatch": 1
    }


@pytest.mark.parametrize(
    "family,question",
    [
        ("move1_gain_block", "永世沙漏使用消退时，自身力量净增加多少层？"),
        ("heal", "治疗药水造成多少点伤害？"),
        ("damage", "火焰药水提供多少点格挡？"),
        ("strength", "力量药水恢复多少生命？"),
    ],
)
def test_semantic_audit_checks_natural_wording_and_multiple_choice(family, question):
    e = entity("monsters", "AEONGLASS", "永世沙漏", facts=[fact(family, 33)])
    metadata = {
        "category": "monsters",
        "entity_id": "AEONGLASS",
        "character": "shared",
        "fact_indices": [0],
        "answer_value": 33,
    }
    qa = [{"id": "bad-qa", "metadata": metadata, "prompt": [{}, {"content": question}]}]
    exam = [
        {
            "id": "bad-exam",
            "metadata": metadata,
            "question": question,
            "choices": {"A": 33},
            "answer": "A",
        }
    ]
    audit = audit_question_semantics([e], qa, exam)
    assert audit["counts"]["train"]["mislabeled_rows"] == 1
    assert audit["counts"]["exam"]["mislabeled_rows"] == 1


def test_semantic_audit_ignores_condition_attribute_and_handles_negative_cost_rule():
    e = entity(
        "cards",
        "X",
        "能量牌",
        can_upgrade=True,
        facts=[
            fact("block", 5, question_scope="力量为2且敌人有格挡"),
            fact("base_cost", -1),
            fact("is_x_cost", True),
        ],
    )
    qa, exam = make_questions([e])
    assert audit_question_semantics([e], qa, exam)["issues"] == []


def test_conflicting_numeric_evidence_is_not_taught_or_silently_overwritten():
    e = entity(
        "cards",
        "CONFLICT",
        "矛盾牌",
        can_upgrade=True,
        facts=[
            fact("base_cost", 1, variant="base"),
            fact("base_cost", 2, variant="base"),
            fact("base_cost", 0, variant="upgraded"),
        ],
    )
    qa, exam = make_questions([e])
    assert not any(row["metadata"]["fact_indices"] in ([0], [1]) for row in qa)
    assert not any(row["question_type"] == "upgrade" for row in exam)
    assert audit_numeric_upgrade_pairs([e], qa, exam)["excluded_groups"] == {
        "conflicting_values": 1
    }


def test_paired_coverage_requires_both_direct_questions_not_only_comparison():
    e = entity(
        "cards",
        "DIRECT",
        "单点牌",
        can_upgrade=True,
        facts=[
            fact("base_cost", 1, variant="base"),
            fact("base_cost", 0, variant="upgraded"),
        ],
    )
    qa, exam = make_questions([e])
    qa = [row for row in qa if row["metadata"]["fact_indices"] != [1]]
    report = audit_numeric_upgrade_pairs([e], qa, exam)
    assert report["covered_pairs"] == {"train": 0, "exam": 1}


def test_calculation_policy_does_not_replace_memory_or_choice_protocol(records):
    qa, exam = make_questions(records)
    for row in qa:
        if row["metadata"]["question_type"] in {"upgrade", "hp_change"}:
            assert row["metadata"]["answer_policy"] == "calculation_last_line"
            answer = row["completion"][0]["content"]
            assert " = " in answer and answer.splitlines()[-1] == str(
                row["metadata"]["answer_value"]
            )
            metadata = row["metadata"]
            assert metadata["short_eligible"] is None
            assert metadata["answer_format"] == "natural"
            source = next(e for e in records if e["id"] == metadata["entity_id"])
            facts = [source["facts"][i] for i in metadata["fact_indices"]]
            if metadata["question_type"] == "hp_change":
                assert answer.startswith("生命上限差值 = ")
                facts = [fact for fact in facts if fact["key"] == "hp_max"]
            else:
                assert answer.startswith("升级差值 = ")
            old, new = [fact["value"] for fact in facts]
            assert (
                f"{new} - {old} = {metadata['answer_value']}" in answer.splitlines()[0]
            )
        else:
            assert "answer_policy" not in row["metadata"]
    for row in exam:
        if row["question_type"] in {"upgrade", "hp_change"}:
            assert row["metadata"]["answer_policy"] == "calculation_last_line"
            assert row["answer_type"] == "number"
        else:
            assert "answer_policy" not in row["metadata"]
            assert "answer_type" not in row


def test_generated_calculations_load_prompt_and_grade_through_eval(records, tmp_path):
    from eval.knowledge_exam import (
        CALCULATION_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
        build_messages,
        grade_question,
        load_questions,
    )

    qa, exam = make_questions(records)
    path = tmp_path / "generated_exam.jsonl"
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in exam) + "\n",
        encoding="utf-8",
    )
    loaded = load_questions(path)
    assert loaded == exam
    train = {row["id"]: row for row in qa}
    kinds = set()
    for row in loaded:
        if row["metadata"].get("answer_policy") != "calculation_last_line":
            assert "answer_type" not in row
            continue
        kinds.add(row["question_type"])
        assert row["answer_type"] == "number" and "choices" not in row
        assert build_messages(row)[0]["content"] == CALCULATION_SYSTEM_PROMPT
        completion = train[row["id"].replace("exam/", "qa/", 1)]["completion"][0][
            "content"
        ]
        assert grade_question(completion, row)["correct"] is True
        assert grade_question(f"计算过程\n{row['answer'] + 1}", row)["correct"] is False
    assert kinds == {"upgrade", "hp_change"}
    memory = next(row for row in loaded if row["question_type"] == "number")
    assert build_messages(memory)[0]["content"] == SYSTEM_PROMPT
    assert (
        grade_question(json.dumps({"答案": memory["answer"]}), memory)["correct"]
        is True
    )
    assert grade_question(str(memory["answer"]), memory)["correct"] is False


def test_existing_production_definition_proves_missing_same_value():
    definition = {
        "evidence_kind": "production_definition",
        "game_version": "v0.111.0",
        "sources": [SOURCE],
        "value_kind": "numeric",
        "value": 1,
    }
    e = entity(
        "cards",
        "ECHO_FORM",
        "回响形态",
        can_upgrade=True,
        facts=[
            fact(
                "echo_form",
                1,
                variant="base",
                source={
                    **SOURCE,
                    "evidence_kind": "production_definition",
                    "field": "EchoForm",
                },
            )
        ],
        metadata={
            "card_production_definitions": {"upgraded": {"EchoForm": definition}}
        },
    )
    completed, report = complete_numeric_upgrade_evidence([e])
    assert report["added_facts"] == 1
    assert completed[0]["facts"][-1]["source"]["metadata_path"].endswith(
        "upgraded.EchoForm"
    )
    qa, exam = make_questions(completed)
    assert audit_numeric_upgrade_pairs(completed, qa, exam)["equal_value_pairs"] == 1
    definition["verified"] = False
    assert complete_numeric_upgrade_evidence([e])[1]["added_facts"] == 0


@pytest.mark.parametrize(
    "identity,key,clause",
    [
        ("BLAZE", "strength", "另一名玩家"),
        ("COORDINATE", "strength", "本回合给予其他玩家"),
        ("DEMON_FORM", "strength", "回合开始"),
        ("RUPTURE", "strength", "自己回合失去生命"),
        ("FADE", "dexterity", "另一名玩家"),
        ("SPUR", "heal", "奥斯提"),
        ("CACOPHONY", "damage", "抽牌计数触发"),
    ],
)
def test_static_parameters_keep_target_and_trigger_in_paired_questions(
    identity, key, clause
):
    source = {
        **SOURCE,
        "evidence_kind": "production_definition",
        "game_version": "v0.111.0",
        "sources": [SOURCE],
    }
    e = entity(
        "cards",
        identity,
        "效果牌",
        can_upgrade=True,
        facts=[
            fact(
                key,
                value,
                variant=variant,
                ascension=5,
                source=source,
                scope="v0.111.0生效Rust生产定义；不作为执行观测。具体语义及版本依据见source。",
            )
            for variant, value in (("base", 5), ("upgraded", 7))
        ],
    )
    qa, exam = make_questions([e])
    direct = [row for row in qa if row["metadata"]["question_type"] == "number"]
    assert len(direct) == 2 and all(clause in text(row) for row in direct)
    comparison = next(row for row in exam if row["question_type"] == "upgrade")
    assert clause in comparison["question"] and "进阶5" in comparison["question"]
    assert audit_question_semantics([e], qa, exam)["issues"] == []


def test_semantic_audit_checks_natural_completion_attribute_and_gold():
    e = entity("potions", "BLOCK", "护甲药水", facts=[fact("block", 12)])
    qa, exam = make_questions([e])
    row = next(row for row in qa if row["metadata"]["fact_indices"] == [0])
    row["metadata"]["answer_format"] = "natural"
    row["completion"][0]["content"] = "它提供12点力量。"
    row["metadata"]["answer_value"] = 33
    audit = audit_question_semantics([e], qa, exam)
    assert audit["counts"]["train"]["mislabeled_rows"] == 1
    assert {issue["reason"] for issue in audit["issues"]} == {
        "completion_attribute_mismatch",
        "answer_value_mismatch",
    }


def test_diversity_fact_keys_are_explicitly_unchecked_not_zero_errors():
    rows = [
        {"id": f"diverse/{i}", "metadata": {"fact_key": "move1_gain_block"}}
        for i in range(568)
    ]
    report = audit_question_semantics([], rows, [])
    train = report["counts"]["train"]
    assert train["checked_rows"] == 0
    assert train["skipped_rows"] == 568
    assert train["skip_reasons"] == {"diversity_fact_key_without_fact_indices": 568}
    assert train["status"] == "not_checked"
    assert train["mislabeled_rows"] is None
    assert len(report["skipped"]) == 568


def test_merged_audit_checks_only_full_links_and_retains_skip_denominators(records):
    qa, exam = make_questions(records)
    original = audit_question_semantics(records, qa, exam)
    rows = [
        {"id": f"diverse/{i}", "metadata": {"fact_key": "move1_gain_block"}}
        for i in range(568)
    ]
    merged = audit_question_semantics(records, qa + rows, exam)
    train = merged["counts"]["train"]
    assert train["checked_rows"] == original["counts"]["train"]["checked_rows"]
    assert train["rows_total"] == len(qa) + 568
    assert train["skip_reasons"]["diversity_fact_key_without_fact_indices"] == 568
    assert train["status"] == "partial" and train["mislabeled_rows"] == 0
    assert (
        audit_numeric_upgrade_pairs(records, qa + rows, exam)["covered_pairs"]
        == audit_numeric_upgrade_pairs(records, qa, exam)["covered_pairs"]
    )


def test_hp_change_gold_audited_as_upper_bound_difference(records):
    qa, exam = make_questions(records)
    target = next(row for row in exam if row["question_type"] == "hp_change")
    target["answer"] += 1
    report = audit_question_semantics(records, qa, exam)
    assert any(
        issue["row_id"] == target["id"] and issue["reason"] == "answer_value_mismatch"
        for issue in report["issues"]
    )


def test_json_audit_uses_each_style_gold_without_changing_raw_rows(records):
    qa, _ = make_questions(records)
    qa += [
        {
            "id": "letter",
            "metadata": {
                "format": "json",
                "answer_value": 33,
                "format_answer_value": "D",
            },
            "completion": [{"content": '{"答案":"D"}'}],
        },
        {
            "id": "numeric",
            "metadata": {
                "format": "json",
                "answer_value": "D",
                "format_answer_value": 33,
            },
            "completion": [{"content": '{"答案":33}'}],
        },
    ]
    original = copy.deepcopy(qa)
    audit = audit_json_answer_types(qa)
    assert qa == original
    assert audit["status"] == "passed"
    assert audit["json_rows"] == audit["passed_rows"]
    assert audit["bool_rows"] > 0 and audit["bool_as_string_rows"] == 0
    assert audit["by_style"]["diversity"] == 2
    qa += [
        {
            "id": "bad-bool",
            "metadata": {"answer_format": "json", "answer_value": False},
            "completion": [{"content": '{"答案":"否"}'}],
        }
    ]
    audit = audit_json_answer_types(qa)
    assert audit["failed_rows"] == audit["bool_as_string_rows"] == 1
    assert audit["issues"][0]["expected_type"] == "bool"
    assert audit["issues"][0]["actual_type"] == "str"


@pytest.mark.parametrize(
    "completion",
    [
        '{"答案":true,"答案":true}',
        '{"答案":NaN}',
        '{"答案":Infinity}',
        '{"答案":1e999}',
        '说明：{"答案":true}',
        '{"答案":true,"多余":1}',
        "true",
        '{"答案":1}',
        '{"答案":"true"}',
    ],
)
def test_json_audit_strict_parser_rejects_bad_protocol_and_bool_type(completion):
    qa = [
        {
            "id": "bad",
            "metadata": {"answer_format": "json", "answer_value": True},
            "completion": [{"content": completion}],
        }
    ]
    report = audit_json_answer_types(qa)
    assert report["status"] == "failed" and report["failed_rows"] == 1
    assert report["passed_rows"] == 0


def test_json_audit_missing_diversity_format_gold_fails_instead_of_fallback():
    qa = [
        {
            "id": "missing",
            "metadata": {"format": "json", "answer_value": "A"},
            "completion": [{"content": '{"答案":"A"}'}],
        }
    ]
    report = audit_json_answer_types(qa)
    assert report["failed_rows"] == report["missing_gold_rows"] == 1
    assert report["checked_rows"] == report["passed_rows"] == 0
    assert report["issues"][0]["reason"] == "missing_gold"
    assert audit_json_answer_types([])["status"] == "not_checked"
