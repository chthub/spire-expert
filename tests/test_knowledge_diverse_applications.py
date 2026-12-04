"""正常v111成组应用题：重放、数值多样性与四项知识缺口。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import datagen.knowledge.diverse_applications as diverse
from datagen.knowledge import lean_checks as lean

Record = dict[str, Any]


@pytest.fixture(scope="module")
def cases() -> list[Record]:
    return diverse.application_cases()


@pytest.fixture(scope="module")
def rules() -> list[Record]:
    return diverse.common_rule_rows()


@pytest.mark.parametrize(
    ("entity", "answers"),
    [
        ("MEMENTO_MORI", [9, 11, 13, 16, 21, 26]),
        ("PRECISE_CUT", [13, 16, 7, 10, 2, 5]),
        ("REAVE", [10, 13, 11, 14, 19, 24]),
        ("ANGER", [6, 8, 7, 9, 13, 16]),
        ("ECHO_FORM", [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]),
    ],
)
def test_six_distinct_training_answers(
    cases: list[Record], entity: str, answers: list[int]
) -> None:
    train = [r for r in cases if r["entity_id"] == entity and r["split"] == "train"]
    assert [r["answer"] for r in train] == answers
    assert len(set(answers)) == 6
    assert [r["upgraded"] for r in train] == [False, True] * (len(train) // 2)
    for left, right in zip(train[::2], train[1::2], strict=True):
        ignored = {"upgraded", "base_damage", "signed_base"}
        assert {k: v for k, v in left["parameters"].items() if k not in ignored} == {
            k: v for k, v in right["parameters"].items() if k not in ignored
        }


def test_schema_and_independent_replay(
    cases: list[Record], rules: list[Record]
) -> None:
    assert len(cases) == 48
    assert Counter(r["split"] for r in cases) == {"train": 36, "exam": 12}
    assert len({r["id"] for r in cases + rules}) == len(cases + rules)
    for row in cases + rules:
        assert isinstance(row["question"], str) and row["question"]
        assert isinstance(row["answer_text"], str) and row["answer_text"]
        answer = (
            row["answer_value"] if row["category"] == "common_rules" else row["answer"]
        )
        assert type(answer) is int
        assert row["source"]["kind"] == "engine_execution"
        assert Path(row["source"]["path"]).is_file()
        fixture = row["source"]["fixture"]
        assert (
            fixture["game_version"] == fixture["scenario"]["game_version"] == "v0.111.0"
        )
        assert fixture["scenario"]["seed"] >= 20
        assert all(e["operation"] == "action" for e in fixture["events"])
        assert diverse.replay_fixture(fixture) == answer


def _condition(row: Record) -> tuple[str, str]:
    # 升级/原生基础伤害不改变场景条件归属；训练与exam必须条件分离。
    parameters = {
        k: v
        for k, v in row["parameters"].items()
        if k not in {"upgraded", "base_damage", "signed_base"}
    }
    return row["entity_id"], json.dumps(parameters, sort_keys=True)


def test_exam_conditions_disjoint_from_all_training(
    cases: list[Record], rules: list[Record]
) -> None:
    train = {_condition(r) for r in cases + rules if r["split"] == "train"}
    exam = {_condition(r) for r in cases if r["split"] == "exam"}
    assert train.isdisjoint(exam)


def test_no_wire_restore_or_synthetic_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("禁止从wire恢复状态")

    monkeypatch.setattr(lean.ENGINE, "state_from_dict", forbidden)
    scenario_factory, action_selector = lean._scenario, lean._action
    versions: list[str] = []
    operations: list[str] = []

    def normal_scenario(config: Record) -> Any:
        versions.append(config["game_version"])
        assert set(config) <= lean.SCENARIO_KEYS
        assert all(isinstance(c, str) for c in config["deck"])
        return scenario_factory(config)

    def legal_action(cs: Any, step: Record) -> Record:
        operations.append(step["op"])
        action = action_selector(cs, step)
        assert action in cs.legal_actions()
        return action

    monkeypatch.setattr(lean, "_scenario", normal_scenario)
    monkeypatch.setattr(lean, "_action", legal_action)
    diverse.application_cases()
    diverse.common_rule_rows()
    diverse.block_absorption_cases()
    assert versions and set(versions) == {"v0.111.0"}
    assert set(operations) == {"play", "choose", "drink", "end_turn"}


def test_signed_precise_and_real_nine_card_hand(
    cases: list[Record], rules: list[Record]
) -> None:
    precise = [
        r
        for r in cases
        if r["entity_id"] == "PRECISE_CUT" and r["parameters"]["other_hand_cards"] == 8
    ]
    assert [r["answer"] for r in precise] == [2, 5]
    assert [r["parameters"]["signed_base"] for r in precise] == [-3, 0]
    for row in precise:
        fixture = row["source"]["fixture"]
        assert len(fixture["scenario"]["deck"]) == 9
        assert fixture["scenario"]["potions"] == ["FLEX_POTION"]
        assert fixture["events"][0]["step"] == {"op": "drink", "slot": 0}
    assert [
        r["answer_value"]
        for r in rules
        if r["rule_id"] == "precise_signed_before_strength"
    ] == [2, 5]


def test_unpowered_potion_and_powered_defend(rules: list[Record]) -> None:
    block = [r for r in rules if r["rule_id"] == "block_ignores_dexterity_frail"]
    assert len(block) == 8
    by_condition = {
        (
            r["parameters"]["dexterity"],
            r["parameters"]["frail"],
            r["parameters"]["unpowered"],
        ): r["answer_value"]
        for r in block
    }
    assert by_condition == {
        (0, False, True): 12,
        (0, True, True): 12,
        (2, False, True): 12,
        (2, True, True): 12,
        (0, False, False): 5,
        (0, True, False): 3,
        (2, False, False): 7,
        (2, True, False): 5,
    }


def test_damage_order_and_discriminating_single_floor(rules: list[Record]) -> None:
    strength = [
        r for r in rules if r["rule_id"] == "engine.damage.strength_before_multipliers"
    ]
    assert [r["answer_value"] for r in strength] == [13, 13, 18, 24]
    single_floor = [r for r in rules if r["rule_id"] == "engine.damage.single_floor"]
    assert [r["answer_value"] for r in single_floor] == [10, 11, 14, 19]
    for row in single_floor:
        p = row["parameters"]
        intermediate_floor = ((p["base_damage"] + p["strength"]) * 3 // 4) * 3 // 2
        assert row["answer_value"] != intermediate_floor
        scenario = row["source"]["fixture"]["scenario"]
        assert "DOUBT" in scenario["deck"]
        assert "WEAK_POTION" not in scenario["potions"]
        assert row["source"]["fixture"]["events"][0]["step"] == {"op": "end_turn"}


@pytest.mark.parametrize("energy", range(3, 9))
def test_echo_upgrade_mechanically_equal_at_same_energy(energy: int) -> None:
    observations = []
    for upgraded in (False, True):
        lantern = energy % 2 == 0
        n = (energy - 3 - int(lantern)) // 2
        f = diverse._Fixture(
            character="Defect",
            deck=["ECHO_FORM" + ("+1" if upgraded else "")],
            relics=["LANTERN"] if lantern else [],
            potions=["ENERGY_POTION"] * n,
        )
        for _ in range(n):
            f.step("drink", slot=0)
        assert f.value("energy") == energy
        f.step("play", card="ECHO_FORM")
        observations.append(
            (f.value("energy"), f.value("player_power", power="ECHO_FORM"))
        )
    assert observations == [(energy - 3, 1)] * 2


def test_supplements_and_common_code_sources(rules: list[Record]) -> None:
    supplements = diverse.entity_supplements()
    assert set(supplements) == {"PRECISE_CUT", "BLOCK_POTION"}
    assert Counter(r["rule_id"] for r in rules) == {
        "precise_signed_before_strength": 2,
        "block_ignores_dexterity_frail": 8,
        "engine.damage.strength_before_multipliers": 4,
        "engine.damage.single_floor": 4,
    }
    sources = [s for r in rules for s in r["source"]["code_sources"]]
    sources += [s for r in supplements.values() for s in r["sources"]]
    for source in sources:
        assert source["game_version"] == "v0.111.0"
        assert Path(source["path"]).is_file()
        assert source["text"].strip()
        assert "//" not in source["text"]
        assert "decompiled" not in source["text"]
    block_code = "\n".join(s["text"] for s in supplements["BLOCK_POTION"]["sources"])
    assert "PowerKind::Dexterity" in block_code and "PowerKind::Frail" in block_code
    assert "UNPOWERED" in block_code
    precise_code = "\n".join(s["text"] for s in supplements["PRECISE_CUT"]["sources"])
    assert "base_damage.saturating_add(self.additive)" in precise_code
    assert "div_euclid" in precise_code and "after_cap.max(0)" in precise_code


def test_natural_answers_exclude_code_and_fixture_process(
    cases: list[Record], rules: list[Record]
) -> None:
    natural = [r["answer_text"] for r in cases + rules]
    natural.append(diverse.memento_exhaust_exam_case()["answer_text"])
    natural += [r["text"] for r in diverse.entity_supplements().values()]
    for answer in natural:
        assert not re.search(r"[A-Za-z_][A-Za-z0-9_]*", answer), answer
        assert not any(
            word in answer for word in ("合法选牌", "牌面预览", "夹具", "正常开局")
        )
    assert all(r["source"]["code_reason"] for r in rules)
    block = [r for r in rules if r["rule_id"] == "block_ignores_dexterity_frail"]
    assert all(
        "不受敏捷或脆弱修改" in r["answer_text"]
        for r in block
        if r["parameters"]["unpowered"]
    )
    assert all(
        "先加敏捷" in r["answer_text"] and "最后向下取整" in r["answer_text"]
        for r in block
        if not r["parameters"]["unpowered"]
    )


def test_rule_source_reason_does_not_enter_answer(cases: list[Record]) -> None:
    original = copy.deepcopy(cases[0])
    reason = "ctx.props.is_powered()与UNPOWERED分支"
    row = diverse._rule(original, "example", "0", reason)
    assert row["answer_text"] == original["answer_text"]
    assert row["source"]["code_reason"] == reason
    assert "code_reason" not in original["source"]


def test_fixture_replay_detects_tampering(cases: list[Record]) -> None:
    fixture = copy.deepcopy(cases[0]["source"]["fixture"])
    fixture["observed_after"] += 1
    with pytest.raises(AssertionError, match="观测不一致"):
        diverse.replay_fixture(fixture)


def test_memento_exhaust_standalone_evidence(cases: list[Record]) -> None:
    row = diverse.memento_exhaust_exam_case()
    assert row["answer"] == 9 and row["split"] == "exam"
    assert row["id"] not in {r["id"] for r in cases}
    assert len(cases) == 48
    fixture = row["source"]["fixture"]
    assert diverse.replay_fixture(fixture) == 9
    assert [e["step"] for e in fixture["events"]] == [
        {"op": "play", "card": "TRUE_GRIT"},
        {"op": "choose", "card": "DEFEND_IRONCLAD"},
        {"op": "play", "card": "MEMENTO_MORI"},
    ]
    v = fixture["verification"]
    assert v["cards_exhausted_this_turn"] == 1
    assert v["cards_discarded_this_turn"] == 0
    assert v["native_calculated_value"] == 9
    assert (
        v["initial_energy"],
        v["energy_before_memento"],
        v["energy_after_memento"],
    ) == (3, 2, 1)
    assert (v["true_grit_cost"], v["memento_cost"]) == (1, 1)
    assert (fixture["observed_before"], fixture["observed_after"]) == (46, 37)
    assert "唯一确定" in v["discard_count_evidence"]


def test_preview_writer_is_json_roundtrippable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(diverse, "PREVIEW", tmp_path)
    diverse.main()
    assert len(json.loads((tmp_path / "application_cases.json").read_text())) == 48
    assert len(json.loads((tmp_path / "common_rule_rows.json").read_text())) == 18
    assert set(json.loads((tmp_path / "entity_supplements.json").read_text())) == {
        "PRECISE_CUT",
        "BLOCK_POTION",
    }
