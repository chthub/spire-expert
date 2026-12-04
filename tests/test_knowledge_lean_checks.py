"""统一检查器只运行原生场景和合法动作；禁止JSON恢复牌实例。"""

from __future__ import annotations

import copy
import json

import pytest

from datagen.knowledge import lean_checks as lean


def _spec(template, deck=None, steps=None, checks=None, **scenario):
    return {
        "id": "fixture",
        "template": template,
        "scenario": {"deck": deck or ["ANGER"], **scenario},
        "steps": steps or [],
        "checks": checks or [],
    }


def _observation(path, expected, **kwargs):
    return {"key": path, "path": path, "expected": expected, **kwargs}


@pytest.mark.parametrize("index", [1, -1, True, "initial"])
def test_invalid_snapshot_is_rejected_not_review_only(index):
    spec = _spec(
        "sequence",
        checks=[_observation("block", 0, after=index)],
    )
    result = lean.run_check(spec)
    assert result["status"] == "rejected"
    assert "快照编号" in result["reason"]


@pytest.mark.parametrize("upgraded,damage,preview", [(False, 25, 30), (True, 30, 36)])
def test_squeeze_native_actual_damage_and_preview_discrepancy(
    upgraded, damage, preview
):
    spec = _spec(
        "card_damage",
        ["SQUEEZE+1" if upgraded else "SQUEEZE"],
        [{"op": "play", "card": "SQUEEZE"}],
        [
            _observation("enemy_hp", damage, measure="loss"),
            _observation(
                "card",
                preview,
                card="SQUEEZE",
                pile="hand",
                field="calculated_value",
                after=0,
            ),
        ],
        character="Necrobinder",
        relics=["BOUND_PHYLACTERY"],
    )
    result = lean.run_check(spec)
    assert result["status"] == "passed", result
    readings = result["observations"]
    assert readings[1]["actual"] - readings[0]["actual"] == (6 if upgraded else 5)
    assert result["source"]["kind"] == "engine_execution"
    assert result["game_version"] == "v0.111.0"
    assert result["trace"][0]["legal_action"]["action"] == "play"


def test_squeeze_missing_osty_is_not_faked_into_damage():
    spec = _spec(
        "card_damage",
        ["SQUEEZE"],
        [{"op": "play", "card": "SQUEEZE"}],
        [_observation("enemy_hp", 25, measure="loss")],
        character="Necrobinder",
    )
    result = lean.run_check(spec)
    assert result["status"] == "failed"
    assert result["observations"][0]["actual"] == 0


def test_dowsing_play_is_rejected():
    spec = _spec(
        "card_damage",
        ["DOWSING"],
        [{"op": "play", "card": "DOWSING"}],
        [_observation("enemy_hp", 1, measure="loss")],
    )
    result = lean.run_check(spec)
    assert result["status"] == "rejected"
    assert "合法匹配数为0" in result["reason"]
    spec["steps"] = []
    assert lean.run_check(spec)["status"] == "rejected"


def test_powers_obtained_by_real_card_and_retained_after_turn():
    spec = _spec(
        "end_turn_retention",
        ["INFLAME", "ANGER"],
        [{"op": "play", "card": "INFLAME"}, {"op": "end_turn"}],
        [
            _observation("player_power", 2, power="STRENGTH", measure="delta"),
            _observation("player_power", 2, power="STRENGTH", after=1),
            _observation(
                "player_power", 0, power="STRENGTH", measure="delta", before=1
            ),
        ],
    )
    assert lean.run_check(spec)["status"] == "passed"


@pytest.mark.parametrize(
    "card,kind,pile,field,expected",
    [
        ("SURVIVOR", "discard_from_hand", "discard_pile", "count", 1),
        ("TRUE_GRIT+1", "exhaust_from_hand", "exhaust_pile", "count", 1),
        ("ARMAMENTS", "upgrade_in_hand", "hand", "upgraded", True),
    ],
)
def test_choose_by_public_choice_options(card, kind, pile, field, expected):
    spec = _spec(
        "sequence",
        [card, "BASH", "ANGER"],
        [
            {"op": "play", "card": card},
            {"op": "choose", "card": "BASH", "choice_kind": kind},
        ],
        [_observation("card", expected, card="BASH", pile=pile, field=field)],
    )
    result = lean.run_check(spec)
    assert result["status"] == "passed", result


def test_headbutt_selects_from_discard_to_draw():
    spec = _spec(
        "sequence",
        ["ANGER", "HEADBUTT"],
        [
            {"op": "play", "card": "ANGER"},
            {"op": "play", "card": "HEADBUTT"},
            {"op": "choose", "card": "ANGER", "pile": "discard_pile"},
        ],
        [_observation("card_count", 1, card="ANGER", pile="draw_pile")],
    )
    result = lean.run_check(spec)
    assert result["status"] == "passed", result


def test_generated_card_is_counted_across_piles():
    spec = _spec(
        "generated_card",
        ["ANGER"],
        [{"op": "play", "card": "ANGER"}],
        [
            _observation("card_count", 1, card="ANGER", measure="delta"),
            _observation("card_pile", 2, card="ANGER", measure="count"),
        ],
    )
    assert lean.run_check(spec)["status"] == "passed"


def test_different_action_orders_clone_the_same_observation():
    spec = _spec("sequence", ["DEFEND_IRONCLAD", "BODY_SLAM"])
    spec["sequences"] = [
        {
            "id": "block_first",
            "steps": [
                {"op": "play", "card": "DEFEND_IRONCLAD"},
                {"op": "play", "card": "BODY_SLAM"},
            ],
            "checks": [
                _observation("enemy_hp", 5, measure="loss"),
                _observation("energy", 3, after=0),
            ],
        },
        {
            "id": "attack_first",
            "steps": [
                {"op": "play", "card": "BODY_SLAM"},
                {"op": "play", "card": "DEFEND_IRONCLAD"},
            ],
            "checks": [
                _observation("enemy_hp", 0, measure="loss"),
                _observation("energy", 3, after=0),
            ],
        },
    ]
    result = lean.run_check(spec)
    assert result["status"] == "passed", result
    assert result["same_initial_observation"] is True
    assert [s["observations"][0]["actual"] for s in result["sequences"]] == [5, 0]


def test_block_delta_and_opening_hp_cap():
    block = _spec(
        "block_delta",
        ["DEFEND_IRONCLAD"],
        [{"op": "play", "card": "DEFEND_IRONCLAD"}],
        [_observation("block", 5, measure="delta")],
    )
    heal = _spec(
        "heal_cap",
        hp=79,
        max_hp=80,
        relics=["BLOOD_VIAL"],
        checks=[_observation("hp", 80), _observation("max_hp", 80)],
    )
    assert lean.run_checks([block, heal])["counts"] == {"passed": 2}


def test_draw_count_energy_and_multiple_turn_trigger():
    opening = _spec(
        "draw_count",
        ["ANGER"] * 8,
        relics=["LANTERN", "ODDLY_SMOOTH_STONE"],
        checks=[
            _observation("hand_count", 5),
            _observation("energy", 4),
            _observation("player_power", 1, power="DEXTERITY"),
        ],
    )
    flower = _spec(
        "sequence",
        ["ANGER"],
        [{"op": "end_turn"}, {"op": "end_turn"}],
        [_observation("energy", 4)],
        relics=["HAPPY_FLOWER"],
    )
    result = lean.run_checks([opening, flower])
    assert result["status"] == "passed", result


def test_orichalcum_trigger_with_no_player_block():
    spec = _spec(
        "end_turn_retention",
        ["ANGER"],
        [{"op": "end_turn"}],
        [_observation("hp", 6, measure="loss")],
        relics=["ORICHALCUM"],
    )
    assert lean.run_check(spec)["status"] == "passed"


def test_potion_slot_and_enemy_power_are_observed():
    spec = _spec(
        "power_delta",
        steps=[{"op": "drink", "slot": 1}],
        potions=["VULNERABLE_POTION", "WEAK_POTION"],
        checks=[_observation("enemy_power", 3, power="WEAK", measure="delta")],
    )
    result = lean.run_check(spec)
    assert result["status"] == "passed", result


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"template": "rewrite_card"}, "模板"),
        ({"scenario": {"strength": 3}}, "公开参数"),
        ({"scenario": {"monsters": ["NOT_A_REAL_SPECIES"]}}, "场景构造失败"),
        ({"checks": [_observation("rng_cursor", 0)]}, "观测路径"),
    ],
)
def test_unsupported_specs_are_review_only(change, reason):
    spec = _spec("draw_count", checks=[_observation("hand_count", 1)])
    spec.update(change)
    result = lean.run_check(spec)
    assert result["status"] == "review_only", result
    assert reason in result["reason"]


def test_wrong_version_and_illegal_setup_are_rejected():
    spec = _spec(
        "draw_count", game_version="v0.107.1", checks=[_observation("hand_count", 1)]
    )
    assert lean.run_check(spec)["status"] == "rejected"
    spec = _spec(
        "sequence",
        steps=[{"op": "patch", "energy": 100}],
        checks=[_observation("energy", 100)],
    )
    assert lean.run_check(spec)["status"] == "review_only"


def test_boolean_upgrade_check_does_not_equal_number_one():
    spec = _spec(
        "sequence", ["BASH+1"], checks=[_observation("card_upgraded", 1, card="BASH")]
    )
    assert lean.run_check(spec)["status"] == "failed"


def test_all_cards_native_and_fixed_version_without_restoration(monkeypatch):
    calls = []
    original = lean.ENGINE.build_scenario_state

    def record(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("禁止从JSON或默认构造器创建引擎牌")

    monkeypatch.setattr(lean.ENGINE, "build_scenario_state", record)
    monkeypatch.setattr(lean.ENGINE, "state_from_dict", forbidden)
    monkeypatch.setattr(lean.ENGINE, "CombatState", forbidden)
    spec = _spec(
        "card_damage",
        ["SQUEEZE"],
        [{"op": "play", "card": "SQUEEZE"}],
        [_observation("enemy_hp", 25, measure="loss")],
        character="Necrobinder",
        relics=["BOUND_PHYLACTERY"],
    )
    untouched = copy.deepcopy(spec)
    result = lean.run_check(spec)
    assert result["status"] == "passed"
    assert spec == untouched
    assert len(calls) == 1 and calls[0]["game_version"] == "v0.111.0"
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_batch_keeps_failures_review_only_and_rejections_separate():
    good = _spec("draw_count", checks=[_observation("hand_count", 1)])
    wrong = _spec("draw_count", checks=[_observation("hand_count", 99)])
    review = {**good, "template": "not_supported"}
    rejected = _spec(
        "card_damage",
        ["DOWSING"],
        [{"op": "play", "card": "DOWSING"}],
        [_observation("enemy_hp", 25, measure="loss")],
    )
    result = lean.run_checks([good, wrong, review, rejected])
    assert result["counts"] == {
        "passed": 1,
        "failed": 1,
        "review_only": 1,
        "rejected": 1,
    }
    assert result["status"] == "failed"
