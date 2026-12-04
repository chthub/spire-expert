"""通用规则：生产定位、样例协议、版本/种子和CPU边界回归。"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from datagen.knowledge import (
    applications,
    check_engine_explanations,
    lean_checks,
    source,
)
from datagen.knowledge.structure import rules
from sim.env import SpireEnv


@pytest.fixture(scope="module")
def records() -> list[dict[str, Any]]:
    return rules.build_records()


def test_inventory_is_source_first_and_honest() -> None:
    catalog = rules.inventory()
    assert catalog["category"] == "general_rules"
    assert catalog["game_version"] == "v0.111.0"
    assert catalog["total_entities"] == len(catalog["rules"]) == 29
    assert catalog["selected_entities"] == 21
    assert catalog["coverage"] == {
        "numerator": 21,
        "denominator": 29,
        "unit": "已列规则主题",
    }
    assert len(catalog["uncovered"]) == 8
    assert catalog["outside_scope"]
    assert {f"ascension_{i}" for i in range(11)} <= {r["id"] for r in catalog["rules"]}
    assert all(
        r["sources"] and "qa" not in r and "exam" not in r for r in catalog["rules"]
    )
    assert catalog["full_estimate_documents"] == 29
    assert catalog["full_estimate_qa"] == 105
    assert catalog["full_estimate_exam"] == 29
    oral = catalog["oral_checks"]
    assert len(oral) == 1
    assert oral[0]["claim"] == "手牌上限为10张"
    assert oral[0]["result"] == "相符"
    assert (
        oral[0]["actual"]
        == "通常最多持有10张手牌，满手时抽牌停止；向手牌生成的新牌进入弃牌堆。"
    )
    assert "HAND_LIMIT: usize = 10;" in oral[0]["evidence"][0]["quote"]


@pytest.mark.parametrize(
    "rule_id",
    [
        "explicit_shuffle",
        "cost_expiry",
        "generated_hooks",
        "turn_end_hand",
        "retain",
        "ethereal",
        "exhaust",
        "innate",
    ],
)
def test_deferred_rules_can_be_generated_on_demand(rule_id: str) -> None:
    record = rules.rule_record(rule_id)
    assert record["category"] == "general_rules"
    assert len(record["qa"]) == 3
    assert len({q["question"] for q in record["qa"]}) == 3
    assert len(record["exam"]) == 1
    assert record["metadata"]["sources"]
    assert record["metadata"]["facts"][0]["id"] == rule_id
    questions = {q["question"] for q in record["qa"]}
    assert record["exam"][0]["question"] not in questions
    texts = [record["title"], record["text"]]
    for qa in record["qa"]:
        texts.extend([qa["question"], qa["answer"]])
    for exam in record["exam"]:
        texts.append(exam["question"])
        if "choices" in exam:
            assert set(exam["choices"]) == set("ABCD")
            assert exam["answer"] in exam["choices"]
            texts.extend(exam["choices"].values())
        else:
            assert type(exam["answer"]) is int
    assert not re.search(r"[A-Za-z_]", "\n".join(texts))


def test_keywords_have_explicit_cross_category_sources() -> None:
    catalog = rules.inventory()
    by_id = {row["id"]: row for row in catalog["rules"]}
    cross = catalog["keyword_cross_sources"]
    assert {row["rule_id"] for row in cross} == {
        "retain",
        "ethereal",
        "exhaust",
        "innate",
    }
    for row in cross:
        assert row["term_record_id"] == f"term/{row['rule_id']}"
        assert row["term_module"] == "datagen/knowledge/structure/terms.py"
        assert row["sources"] == by_id[row["rule_id"]]["sources"]
        assert row["note"]
    added = {"turn_end_hand", "retain", "ethereal", "exhaust", "innate"}
    assert all(by_id[ident]["selected"] is False for ident in added)
    assert added.isdisjoint(
        fact["id"]
        for record in rules.build_records()
        for fact in record["metadata"]["facts"]
    )


def test_full_and_preview_document_units_are_explicit() -> None:
    catalog = rules.inventory()
    all_records = [rules.rule_record(r["id"]) for r in catalog["rules"]]
    assert len(all_records) == catalog["full_estimate_documents"] == 29
    topic_qa = sum(len(r["qa"]) for r in all_records)
    calculation_qa = sum(len(v["qa"]) for v in rules._calculations().values())
    assert topic_qa == 87
    assert calculation_qa == 18
    assert topic_qa + calculation_qa == catalog["full_estimate_qa"] == 105
    assert catalog["full_estimate_qa"] >= sum(
        len(r["qa"]) for r in rules.build_records()
    )
    assert "包含当前6组" in catalog["estimate_basis"]
    assert "未计入" not in catalog["estimate_basis"]
    assert (
        sum(len(r["exam"]) for r in all_records) == catalog["full_estimate_exam"] == 29
    )
    assert len(rules.build_records()) == catalog["preview_documents"] == 9
    assert "分组" in catalog["preview_document_unit"]
    assert "单独成文" in catalog["full_document_unit"]
    with pytest.raises(ValueError, match="未知通用规则主题"):
        rules.rule_record("unknown")


def test_schema_chinese_and_disjoint_templates(records: list[dict[str, Any]]) -> None:
    assert len(records) == 9
    assert len({r["id"] for r in records}) == len(records)
    all_questions: set[str] = set()
    for record in records:
        assert record["category"] == "general_rules"
        assert set(record) == {
            "id",
            "category",
            "title",
            "text",
            "qa",
            "exam",
            "metadata",
        }
        assert len(record["qa"]) >= 3 and record["exam"]
        body = [record["title"], record["text"]]
        qa_questions = {qa["question"] for qa in record["qa"]}
        assert len(qa_questions) == len(record["qa"])
        assert not all_questions & qa_questions
        all_questions.update(qa_questions)
        for qa in record["qa"]:
            assert isinstance(qa["answer"], str)
            body.extend([qa["question"], qa["answer"]])
        for exam in record["exam"]:
            assert exam["question"] not in qa_questions
            body.append(exam["question"])
            if "choices" in exam:
                assert set(exam["choices"]) == set("ABCD")
                assert len(set(exam["choices"].values())) == 4
                assert exam["answer"] in exam["choices"]
                body.extend(exam["choices"].values())
            else:
                assert type(exam["answer"]) is int
        assert not re.search(r"[A-Za-z_]", "\n".join(body))
        assert record["metadata"]["game_version"] == "v0.111.0"
        assert "total_entities" not in record["metadata"]
    assert sum(len(r["qa"]) for r in records) == 81
    assert sum(len(r["exam"]) for r in records) == 21


def test_every_fact_has_three_paraphrases_and_production_sources(
    records: list[dict[str, Any]],
) -> None:
    expected = {r["id"] for r in rules.inventory()["rules"] if r["selected"]}
    found = set()
    for record in records:
        assert record["metadata"]["sources"]
        for fact in record["metadata"]["facts"]:
            found.add(fact["id"])
            assert len(fact["qa_indices"]) >= 3
            assert all(record["qa"][i]["question"] for i in fact["qa_indices"])
            assert fact["exam_indices"]
            assert fact["sources"]
            assert all(s in record["metadata"]["sources"] for s in fact["sources"])
    assert found == expected
    production: dict[str, list[str]] = {}
    for rule in rules.inventory()["rules"]:
        for evidence in rule["sources"]:
            assert evidence["path"].startswith(source.BASE)
            assert "/tests/" not in evidence["path"]
            if evidence["path"] not in production:
                raw = (source.ROOT / evidence["path"]).read_text()
                production[evidence["path"]] = source.production_rust(raw).splitlines()
            lines = production[evidence["path"]]
            start, end = evidence["start_line"], evidence["end_line"]
            assert evidence["quote"] == "\n".join(lines[start - 1 : end])
            assert evidence["quote"].strip()
            assert not any(
                t.kind == "comment" for t in source.scan_rust(evidence["quote"])
            )
            assert "#[test]" not in evidence["quote"]
            assert "decompiled/" not in evidence["quote"]


def test_inventory_does_not_generate_records_or_run_games(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("清单或文档生成不应启动游戏或反向调用记录生成")

    with monkeypatch.context() as context:
        context.setattr(rules, "build_records", forbidden)
        context.setattr(SpireEnv, "reset", forbidden)
        context.setattr(lean_checks, "run_check", forbidden)
        assert rules.inventory()["rules"]
    monkeypatch.setattr(SpireEnv, "reset", forbidden)
    monkeypatch.setattr(lean_checks, "run_check", forbidden)
    assert rules.build_records() == rules.build_records()
    json.dumps(rules.build_records(), ensure_ascii=False, allow_nan=False)


def test_three_numeric_groups_and_independent_exam_conditions(
    records: list[dict[str, Any]],
) -> None:
    groups = {r["id"].rsplit(".", 1)[1]: r for r in records}
    for group in (
        "hand",
        "shuffle",
        "damage",
        "block",
        "ascension_low",
        "ascension_mid",
    ):
        cases = groups[group]["metadata"]["calculation_cases"]
        assert len(cases) >= 3
        assert len({json.dumps(c, sort_keys=True) for c in cases}) == len(cases)
        assert groups[group]["metadata"]["calculation_sources"]
    assert [c["damage"] for c in groups["damage"]["metadata"]["calculation_cases"]] == [
        7,
        10,
        12,
    ]
    assert [
        c["hp_loss"] for c in groups["damage"]["metadata"]["calculation_cases"]
    ] == [7, 6, 10]
    assert [c["answer"] for c in groups["block"]["metadata"]["calculation_cases"]] == [
        5,
        6,
        7,
    ]
    assert 4 not in {
        c["strength"] for c in groups["damage"]["metadata"]["calculation_cases"]
    }
    assert 4 not in {
        c["dexterity"] for c in groups["block"]["metadata"]["calculation_cases"]
    }
    assert 23 not in {
        c["hp"] for c in groups["ascension_low"]["metadata"]["calculation_cases"]
    }
    assert 2 not in {
        c["used"] for c in groups["ascension_mid"]["metadata"]["calculation_cases"]
    }


def test_cpu_native_hand_draw_generate_shuffle_turn_boundaries() -> None:
    specs = rules.boundary_check_specs()
    assert len(specs) == 5
    assert all(s["scenario"]["seed"] >= 20 for s in specs)
    assert all(s["scenario"]["game_version"] == "v0.111.0" for s in specs)
    # 15格挡面对12伤害仍应余3；终态为0才能辨别回合初清除，避免只测到受击耗尽。
    clear_spec = next(s for s in specs if s["id"].endswith("block_clear"))
    state = lean_checks._scenario(clear_spec["scenario"])
    initial = lean_checks.ENGINE.state_to_dict(state)
    assert initial["encounter"][0]["intents"] == [
        {"kind": "Attack", "amount": 12, "effective_amount": 12}
    ]
    result = lean_checks.run_checks(specs)
    assert result["status"] == "passed", result
    assert result["counts"] == {"passed": 5}


@pytest.mark.parametrize("ascension", range(11))
def test_spire_env_all_ascension_starting_boundaries(ascension: int) -> None:
    env = SpireEnv().reset(
        seed=200 + ascension,
        character="Ironclad",
        ascension=ascension,
        game_version="v0.111.0",
        neow_start=False,
        mode="agent",
    )
    rm: Any = env.rm
    assert env.game_version == rm.game_version == "v0.111.0"
    assert env.seed >= 20
    assert rm.ascension_level == ascension
    assert rm.max_hp == 80
    assert rm.current_hp == (64 if ascension >= 2 else 80)
    assert rm.gold == 99
    assert rm.max_potion_slots() == (2 if ascension >= 4 else 3)
    assert rm.master_deck().count("AscendersBane") == (1 if ascension >= 5 else 0)


@pytest.mark.parametrize(
    "strength,block,expected", [(1, 0, 7), (3, 4, 6), (5, 2, 10), (4, 3, 8)]
)
def test_damage_calculations_against_engine(
    strength: int, block: int, expected: int
) -> None:
    # 复用旧引擎讲解的夹具；明确标记前提覆盖，伤害本身由合法出牌执行。
    fixture = applications._Fixture(seed=240 + strength, deck=["ANGER"])
    fixture.patch(
        player_powers={"STRENGTH": strength, "WEAK": 1},
        enemy_powers={"VULNERABLE": 1},
        enemy_block=block,
    )
    before = fixture.snapshots[-1]["encounter"][0]["hp"]
    fixture.play("ANGER")
    assert fixture.cs.game_version == "v0.111.0"
    assert before - fixture.snapshots[-1]["encounter"][0]["hp"] == expected


@pytest.mark.parametrize("dexterity,expected", [(2, 5), (3, 6), (5, 7), (4, 6)])
def test_block_calculations_against_engine(dexterity: int, expected: int) -> None:
    fixture = applications._Fixture(
        seed=250 + dexterity, deck=["DEFEND_IRONCLAD"], potions=["BLOCK_POTION"]
    )
    fixture.patch(player_powers={"DEXTERITY": dexterity, "FRAIL": 1})
    fixture.play("DEFEND_IRONCLAD")
    assert fixture.snapshots[-1]["player"]["block"] == expected
    fixture.drink()
    assert fixture.snapshots[-1]["player"]["block"] == expected + 12
    assert fixture.cs.game_version == "v0.111.0"


def test_enemy_hp_and_attack_ascension_thresholds() -> None:
    observed: dict[int, dict[str, Any]] = {}
    for ascension in (7, 8, 9):
        state = lean_checks._scenario(
            {"seed": 280, "game_version": "v0.111.0", "ascension": ascension}
        )
        wire = lean_checks.ENGINE.state_to_dict(state)
        observed[ascension] = wire["encounter"][0]
    # 同一敌人和种子，8阶生命增加2，9阶保持生命但攻击从12变13。
    assert observed[8]["max_hp"] == observed[7]["max_hp"] + 2
    assert observed[9]["max_hp"] == observed[8]["max_hp"]
    assert observed[7]["intents"][0]["amount"] == 12
    assert observed[8]["intents"][0]["amount"] == 12
    assert observed[9]["intents"][0]["amount"] == 13


def test_reuse_old_engine_explanation_regressions_with_explicit_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fixture(**scenario: Any) -> applications._Fixture:
        return applications._Fixture(seed=270, **scenario)

    monkeypatch.setattr(check_engine_explanations, "_fixture", fixture)
    for check in (
        check_engine_explanations._strength_order,
        check_engine_explanations._single_floor,
        check_engine_explanations._block_order,
    ):
        result = check()
        assert result["passed"], result
        assert result["game_version"] == "v0.111.0"
        assert all(
            c["scenario"]["seed"] >= 20 for c in result["fixture"]["cases"].values()
        )
