"""十个卡牌／药水的机制夹具；仅CPU、单进程、显式v0.111.0。

不读取讲解中的答案；每次重新建局并提交合法战斗动作。手牌设置只移动引擎
生成的卡牌，用于大手牌与随机插入的边界，不修改卡牌数值或结算计数。
"""

from __future__ import annotations

import copy
from typing import Any

from datagen.knowledge import applications as app
from datagen.knowledge import facts

VERSION = "v0.111.0"
Record = dict[str, Any]


def _snapshot(f: app._Fixture) -> Record:
    return facts._serialize(f.cs)


def _power(f: app._Fixture, name: str) -> int:
    return facts._powers(_snapshot(f)["player"]).get(name, 0)


def _hand_setup(f: app._Fixture, *, all_cards: bool = False, card: str = "") -> None:
    """设置手牌前提；保留所有引擎生成的卡牌与属性。"""
    wire = _snapshot(f)
    hand, draw = wire["deck"]["hand"], wire["deck"]["draw_pile"]
    if all_cards:
        hand.extend(draw)
        draw.clear()
    elif not any(c["id"] == card for c in hand):
        index = next(i for i, c in enumerate(draw) if c["id"] == card)
        hand[0], draw[index] = draw[index], hand[0]
    f.cs = app.ENGINE.state_from_dict(wire)
    if f.cs.game_version != VERSION:
        raise ValueError("手牌夹具版本不符")
    f.events.append({"operation": "setup_hand", "all_cards": all_cards, "card": card})
    f.snapshots.append(_snapshot(f))


def _damage(f: app._Fixture, card: str) -> int:
    before = _snapshot(f)["encounter"][0]["hp"]
    f.play(card)
    return before - _snapshot(f)["encounter"][0]["hp"]


def _fixture(f: app._Fixture) -> Record:
    return {
        "game_version": VERSION,
        "scenario": copy.deepcopy(f.scenario),
        "events": copy.deepcopy(f.events),
    }


def _result(observed: Any, expected: Any, fixtures: list[Record]) -> Record:
    return {
        "passed": observed == expected,
        "observed": observed,
        "expected": expected,
        "game_version": VERSION,
        "fixture": {"cases": fixtures, "engine_build": app.ENGINE.build_info()},
    }


def run_checks() -> dict[str, Record]:
    """返回15项真实执行检查；数值预期独立写明，不从讲解JSON读取。"""
    checks: dict[str, Record] = {}

    observed, fixtures = {}, []
    for mode in ("untouched", "played", "exhausted", "discarded"):
        support = {
            "untouched": [],
            "played": [],
            "exhausted": ["TRUE_GRIT+1"],
            "discarded": ["SURVIVOR"],
        }[mode]
        f = app._Fixture(character="Silent", deck=["MEMENTO_MORI", "ANGER", *support])
        if mode == "played":
            f.play("ANGER")
        elif mode == "exhausted":
            f.play("TRUE_GRIT")
            f.discard("ANGER")  # choose接口也用于消耗选择；动作由引擎决定。
        elif mode == "discarded":
            f.play("SURVIVOR")
            f.discard("ANGER")
        before = _snapshot(f)
        observed[mode] = {
            "damage": _damage(f, "MEMENTO_MORI"),
            "exhaust_count": len(before["deck"]["exhaust_pile"]),
        }
        fixtures.append(_fixture(f))
    checks["memento_discard_events"] = _result(
        observed,
        {
            "untouched": {"damage": 9, "exhaust_count": 0},
            "played": {"damage": 9, "exhaust_count": 0},
            "exhausted": {"damage": 9, "exhaust_count": 1},
            "discarded": {"damage": 13, "exhaust_count": 0},
        },
        fixtures,
    )

    observed, fixtures = [], []
    for upgraded in (False, True):
        f = app._Fixture(
            character="Silent",
            deck=["MEMENTO_MORI" + ("+1" if upgraded else ""), "SURVIVOR", "ANGER"],
        )
        f.play("SURVIVOR")
        f.discard("ANGER")
        preview = next(
            c["calculated_value"]
            for c in _snapshot(f)["deck"]["hand"]
            if c["id"] == "MEMENTO_MORI"
        )
        f.end_turn()
        observed.append(
            {"before_end": preview, "next_turn_damage": _damage(f, "MEMENTO_MORI")}
        )
        fixtures.append(_fixture(f))
    checks["memento_turn_reset"] = _result(
        observed,
        [
            {"before_end": 13, "next_turn_damage": 9},
            {"before_end": 16, "next_turn_damage": 11},
        ],
        fixtures,
    )

    observed, fixtures = {}, []
    for label, other in (
        ("alone", []),
        ("attack", ["ANGER"]),
        ("skill", ["DEFEND_IRONCLAD"]),
        ("power", ["ECHO_FORM_CARD"]),
    ):
        f = app._Fixture(character="Silent", deck=["PRECISE_CUT", *other])
        observed[label] = _damage(f, "PRECISE_CUT")
        fixtures.append(_fixture(f))
    checks["precise_other_cards"] = _result(
        observed, {"alone": 13, "attack": 11, "skill": 11, "power": 11}, fixtures
    )

    observed, fixtures = [], []
    for strength in (0, 2, 5):
        f = app._Fixture(character="Silent", deck=["PRECISE_CUT"] + ["ANGER"] * 8)
        _hand_setup(f, all_cards=True)
        f.patch(player_powers={"STRENGTH": strength})
        observed.append(
            {
                "other_cards": len(_snapshot(f)["deck"]["hand"]) - 1,
                "strength": strength,
                "damage": _damage(f, "PRECISE_CUT"),
            }
        )
        fixtures.append(_fixture(f))
    checks["precise_signed_before_strength"] = _result(
        observed,
        [
            {"other_cards": 8, "strength": s, "damage": d}
            for s, d in ((0, 0), (2, 0), (5, 2))
        ],
        fixtures,
    )

    observed, fixtures = [], []
    positions = []
    for seed in range(8):
        f = app._Fixture(
            character="Necrobinder", deck=["REAVE"] + ["ANGER"] * 9, seed=seed
        )
        _hand_setup(f, card="REAVE")
        f.patch(enemy_hp=500, enemy_max_hp=500)
        f.play("REAVE")
        deck = _snapshot(f)["deck"]
        draw_souls = [i for i, c in enumerate(deck["draw_pile"]) if c["id"] == "SOUL"]
        positions.extend(draw_souls)
        observed.append(
            {
                "draw_souls": len(draw_souls),
                "hand_souls": sum(c["id"] == "SOUL" for c in deck["hand"]),
                "draw_count": len(deck["draw_pile"]),
            }
        )
        fixtures.append(_fixture(f))
    checks["reave_random_draw_position"] = _result(
        {"cases": observed, "multiple_positions": len(set(positions)) > 1},
        {
            "cases": [{"draw_souls": 1, "hand_souls": 0, "draw_count": 6}] * 8,
            "multiple_positions": True,
        },
        fixtures,
    )
    # 具体位置属于测试夹具诊断，不进入训练题面。
    checks["reave_random_draw_position"]["fixture"]["observed_positions"] = positions

    observed, fixtures = [], []
    for upgraded in (False, True):
        f = app._Fixture(
            character="Necrobinder", deck=["REAVE" + ("+1" if upgraded else "")]
        )
        f.patch(enemy_hp=500, enemy_max_hp=500)
        f.play("REAVE")
        observed.append(
            [
                c["upgraded"]
                for c in _snapshot(f)["deck"]["draw_pile"]
                if c["id"] == "SOUL"
            ]
        )
        fixtures.append(_fixture(f))
    checks["reave_soul_upgrade"] = _result(observed, [[False], [True]], fixtures)

    observed, fixtures = [], []
    for upgraded in (False, True):
        f = app._Fixture(deck=["ANGER" + ("+1" if upgraded else "")])
        f.play("ANGER")
        copies = [c for c in _snapshot(f)["deck"]["discard_pile"] if c["id"] == "ANGER"]
        observed.append(
            {
                "upgrades": [c["upgraded"] for c in copies],
                "distinct_cards": len({c["stable_idx"] for c in copies}),
            }
        )
        fixtures.append(_fixture(f))
    checks["anger_copy_upgrade"] = _result(
        observed,
        [
            {"upgrades": [False, False], "distinct_cards": 2},
            {"upgrades": [True, True], "distinct_cards": 2},
        ],
        fixtures,
    )

    f = app._Fixture(character="Defect", deck=["ANGER"] * 3)
    f.patch(player_powers={"ECHO_FORM": 2}, enemy_hp=500, enemy_max_hp=500)
    states = [_snapshot(f)]
    damages = []
    for _ in range(3):
        damages.append(_damage(f, "ANGER"))
        states.append(_snapshot(f))
    f.end_turn()
    damages.append(_damage(f, "ANGER"))
    states.append(_snapshot(f))
    echo_fixture = _fixture(f)
    boundary_observed, boundary_fixtures = [], []
    for enemy_hp in (500, 6):
        b = app._Fixture(character="Defect", deck=["ANGER"])
        b.patch(
            player_powers={"ECHO_FORM": 2}, enemy_hp=enemy_hp, enemy_max_hp=enemy_hp
        )
        app.ENGINE.set_damage_trace(True)
        try:
            b.play("ANGER")
            rows = app.ENGINE.take_damage_trace()
            dropped = app.ENGINE.damage_trace_dropped()
        finally:
            app.ENGINE.set_damage_trace(False)
        wire = _snapshot(b)
        boundary_observed.append(
            {
                "initial_enemy_hp": enemy_hp,
                "enemy_hp": wire["encounter"][0]["hp"],
                "attack_plays": wire["player"]["cards_played_this_turn"][0],
                "damage_events": len(rows),
                "hp_losses": [row["hp_loss"] for row in rows],
                "trace_dropped": dropped,
                "victory": wire["phase"] == "Victory",
            }
        )
        fixture = _fixture(b)
        fixture["damage_trace"] = rows
        fixture["damage_trace_dropped"] = dropped
        boundary_fixtures.append(fixture)
    checks["echo_stacks_widen_window"] = _result(
        {
            "damages": damages,
            "attack_boundaries": boundary_observed,
            "layers": [facts._powers(w["player"]).get("ECHO_FORM", 0) for w in states],
            "combat_continues": all(
                w["player"]["hp"] > 0 and w["encounter"][0]["hp"] > 0 for w in states
            ),
        },
        {
            "damages": [12, 12, 6, 12],
            "layers": [2] * 5,
            "combat_continues": True,
            "attack_boundaries": [
                {
                    "initial_enemy_hp": initial,
                    "enemy_hp": remaining,
                    "attack_plays": plays,
                    "damage_events": plays,
                    "hp_losses": [6] * plays,
                    "trace_dropped": 0,
                    "victory": victory,
                }
                for initial, remaining, plays, victory in (
                    (500, 488, 2, False),
                    (6, 0, 1, True),
                )
            ],
        },
        [echo_fixture, *boundary_fixtures],
    )

    f = app._Fixture(character="Defect", deck=["ECHO_FORM_CARD", "ANGER"])
    f.patch(enemy_hp=500, enemy_max_hp=500)
    f.play("ECHO_FORM_CARD")
    layers = _power(f, "ECHO_FORM")
    same_turn = _damage(f, "ANGER")
    f.end_turn()
    next_turn = _damage(f, "ANGER")
    checks["echo_no_self_retroactive"] = _result(
        {
            "layers": layers,
            "same_turn_damage": same_turn,
            "next_turn_damage": next_turn,
        },
        {"layers": 1, "same_turn_damage": 6, "next_turn_damage": 12},
        [_fixture(f)],
    )

    observed, fixtures = [], []
    for bottles in (1, 2):
        f = app._Fixture(potions=["FLEX_POTION"] * bottles + ["STRENGTH_POTION"])
        f.patch(player_powers={"STRENGTH": 3})
        for _ in range(bottles):
            f.drink()
        temporary = _power(f, "STRENGTH")
        f.drink()
        combined = _power(f, "STRENGTH")
        f.end_turn()
        observed.append(
            {
                "after_flex": temporary,
                "after_strength": combined,
                "next_turn": _power(f, "STRENGTH"),
                "temporary_marker": _power(f, "FLEX_POTION"),
            }
        )
        fixtures.append(_fixture(f))
    other_observed, other_fixtures = [], []
    for potion in ("FIRE_POTION", "FLEX_POTION"):
        b = app._Fixture(potions=[potion], relics=["REPTILE_TRINKET"])
        b.patch(player_powers={"STRENGTH": 3}, enemy_hp=500, enemy_max_hp=500)
        b.drink()
        before_end = {
            name: _power(b, name)
            for name in ("STRENGTH", "FLEX_POTION", "REPTILE_TRINKET")
        }
        b.end_turn()
        after_end = {
            name: _power(b, name)
            for name in ("STRENGTH", "FLEX_POTION", "REPTILE_TRINKET")
        }
        other_observed.append(
            {
                "potion": potion,
                "before_end": before_end,
                "after_end": after_end,
                "strength_lost": before_end["STRENGTH"] - after_end["STRENGTH"],
            }
        )
        other_fixtures.append(_fixture(b))
    checks["flex_reverts_only_temporary"] = _result(
        {"permanent_additions": observed, "other_temporary_source": other_observed},
        {
            "permanent_additions": [
                {
                    "after_flex": 8,
                    "after_strength": 10,
                    "next_turn": 5,
                    "temporary_marker": 0,
                },
                {
                    "after_flex": 13,
                    "after_strength": 15,
                    "next_turn": 5,
                    "temporary_marker": 0,
                },
            ],
            "other_temporary_source": [
                {
                    "potion": potion,
                    "before_end": {
                        "STRENGTH": strength,
                        "FLEX_POTION": flex,
                        "REPTILE_TRINKET": 3,
                    },
                    "after_end": {
                        "STRENGTH": 3,
                        "FLEX_POTION": 0,
                        "REPTILE_TRINKET": 0,
                    },
                    "strength_lost": lost,
                }
                for potion, strength, flex, lost in (
                    ("FIRE_POTION", 6, 0, 3),
                    ("FLEX_POTION", 11, 5, 8),
                )
            ],
        },
        [*fixtures, *other_fixtures],
    )

    observed, fixtures = [], []
    for block in (6, 25):
        f = app._Fixture(potions=["FIRE_POTION"])
        f.patch(enemy_block=block, enemy_hp=500, enemy_max_hp=500)
        before = _snapshot(f)["encounter"][0]["hp"]
        f.drink()
        enemy = _snapshot(f)["encounter"][0]
        observed.append(
            {"hp_loss": before - enemy["hp"], "remaining_block": enemy["block"]}
        )
        fixtures.append(_fixture(f))
    checks["fire_respects_block"] = _result(
        observed,
        [{"hp_loss": 14, "remaining_block": 0}, {"hp_loss": 0, "remaining_block": 5}],
        fixtures,
    )

    observed, fixtures = [], []
    for strength in (0, 10):
        f = app._Fixture(potions=["FIRE_POTION"])
        f.patch(player_powers={"STRENGTH": strength}, enemy_hp=500, enemy_max_hp=500)
        f.drink()
        observed.append(500 - _snapshot(f)["encounter"][0]["hp"])
        fixtures.append(_fixture(f))
    checks["fire_ignores_strength"] = _result(observed, [20, 20], fixtures)

    for potion, power, check_id in (
        ("DEXTERITY_POTION", "DEXTERITY", "dexterity_adds_to_existing"),
        ("STRENGTH_POTION", "STRENGTH", "strength_adds_to_existing"),
    ):
        observed, fixtures = [], []
        for initial in (-2, 0, 4):
            f = app._Fixture(potions=[potion])
            f.patch(player_powers={power: initial})
            f.drink()
            observed.append(_power(f, power))
            fixtures.append(_fixture(f))
        checks[check_id] = _result(observed, [0, 2, 6], fixtures)

    observed, fixtures = [], []
    for dexterity, frail in ((5, 0), (-3, 0), (0, 1), (5, 1)):
        f = app._Fixture(potions=["BLOCK_POTION"])
        f.patch(player_block=4, player_powers={"DEXTERITY": dexterity, "FRAIL": frail})
        f.drink()
        observed.append(_snapshot(f)["player"]["block"])
        fixtures.append(_fixture(f))
    checks["block_ignores_dexterity_frail"] = _result(
        observed, [16, 16, 16, 16], fixtures
    )
    return checks
