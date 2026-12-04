"""公共引擎讲解的作者实证：独立CPU战斗、合法动作，显式v0.111.0。"""

from __future__ import annotations

import copy
import json
from typing import Any

from datagen.knowledge import applications as app
from datagen.knowledge import facts

VERSION = "v0.111.0"
Record = dict[str, Any]


def _fixture(**scenario: Any) -> app._Fixture:
    if facts.VERSION != VERSION:
        raise ValueError("机制夹具版本不符")
    return app._Fixture(**scenario)


def _powers_at(f: app._Fixture, name: str, indices: list[int]) -> list[int]:
    return [facts._powers(f.snapshots[i]["player"]).get(name, 0) for i in indices]


def _damage_at(f: app._Fixture, indices: list[int]) -> list[int]:
    return [
        f.snapshots[i - 1]["encounter"][0]["hp"] - f.snapshots[i]["encounter"][0]["hp"]
        for i in indices
    ]


def _record(
    cases: dict[str, app._Fixture],
    observed: Record,
    expected: Record,
    *,
    measurements: Record,
    contrasts: Record | None = None,
) -> Record:
    """夹具仅记前提、动作和读数位置；对照是假设算法的算术值，不冒充执行。"""
    for f in cases.values():
        if f.cs.game_version != VERSION:
            raise ValueError("执行后版本不符")
    return {
        "passed": observed == expected,
        "observed": observed,
        "expected": expected,
        "game_version": VERSION,
        "fixture": {
            "game_version": VERSION,
            "engine_build": app.ENGINE.build_info(),
            "cases": {
                name: {
                    "scenario": copy.deepcopy(f.scenario),
                    "events": copy.deepcopy(f.events),
                }
                for name, f in cases.items()
            },
            "measurements": measurements,
            "counterfactual_arithmetic": contrasts or {},
        },
    }


def _attack(*, strength: int, weak: bool, vulnerable: bool, block: int = 0):
    f = _fixture(deck=["ANGER"])
    f.patch(
        player_powers={"STRENGTH": strength, **({"WEAK": 1} if weak else {})},
        enemy_powers={"VULNERABLE": 1} if vulnerable else {},
        enemy_block=block,
    )
    f.play("ANGER")
    return f


def _strength_order() -> Record:
    cases = {
        "weak": _attack(strength=3, weak=True, vulnerable=False),
        "vulnerable": _attack(strength=3, weak=False, vulnerable=True),
        "both": _attack(strength=3, weak=True, vulnerable=True),
    }
    return _record(
        cases,
        {name: _damage_at(f, [2]) for name, f in cases.items()},
        {"weak": [6], "vulnerable": [13], "both": [10]},
        measurements={name: {"damage_events": [2]} for name in cases},
        contrasts={
            "actual_formula": "floor((6+3)*multiplier)",
            "strength_after_multipliers": {
                "weak": (6 * 3 // 4) + 3,
                "vulnerable": (6 * 3 // 2) + 3,
                "both": (6 * 9 // 8) + 3,
            },
        },
    )


def _single_floor() -> Record:
    f = _attack(strength=3, weak=True, vulnerable=True)
    return _record(
        {"combined": f},
        {"combined": _damage_at(f, [2])},
        {"combined": [10]},
        measurements={"combined": {"damage_events": [2]}},
        contrasts={
            "combined_single_floor": (6 + 3) * 3 * 3 // (4 * 2),
            "floor_after_weak_then_vulnerable": ((6 + 3) * 3 // 4) * 3 // 2,
            "floor_after_vulnerable_then_weak": ((6 + 3) * 3 // 2) * 3 // 4,
        },
    )


def _block_order() -> Record:
    cases = {
        "partial": _attack(strength=3, weak=True, vulnerable=True, block=4),
        "full": _attack(strength=3, weak=True, vulnerable=True, block=12),
    }
    observed = {
        name: {
            "hp_loss": _damage_at(f, [2])[0],
            "block_after": f.snapshots[-1]["encounter"][0]["block"],
        }
        for name, f in cases.items()
    }
    return _record(
        cases,
        observed,
        {
            "partial": {"hp_loss": 6, "block_after": 0},
            "full": {"hp_loss": 0, "block_after": 2},
        },
        measurements={name: {"damage_and_block_event": 2} for name in cases},
        contrasts={
            "actual_partial": (9 * 9 // 8) - 4,
            "block_before_both_multipliers": (9 - 4) * 9 // 8,
            "block_between_weak_and_vulnerable_without_early_floor": (9 * 3 - 4 * 4)
            * 3
            // (4 * 2),
            "block_between_vulnerable_and_weak_without_early_floor": (9 * 3 - 4 * 2)
            * 3
            // (2 * 4),
        },
    )


def _strength_stack() -> Record:
    f = _fixture(potions=["FLEX_POTION", "FLEX_POTION", "STRENGTH_POTION"])
    f.patch(player_powers={"STRENGTH": 3})
    for _ in range(3):
        f.drink()
    indices = [1, 2, 3, 4]
    return _record(
        {"stack": f},
        {
            "stack": {
                "STRENGTH": _powers_at(f, "STRENGTH", indices),
                "FLEX_POTION": _powers_at(f, "FLEX_POTION", indices),
            }
        },
        {"stack": {"STRENGTH": [3, 8, 13, 15], "FLEX_POTION": [0, 5, 10, 10]}},
        measurements={
            "stack": {"power_events": indices, "powers": ["STRENGTH", "FLEX_POTION"]}
        },
    )


def _temporary_revert() -> Record:
    cases = {}
    observed = {}
    expected = {}
    measurements = {}
    for permanent in (False, True):
        name = "later_permanent_gain" if permanent else "no_later_gain"
        potions = ["FLEX_POTION", "FLEX_POTION"]
        if permanent:
            potions.append("STRENGTH_POTION")
        f = _fixture(potions=potions)
        f.patch(player_powers={"STRENGTH": 3})
        for _ in potions:
            f.drink()
        before_end = len(f.events)
        f.end_turn()
        f.end_turn()
        indices = [before_end, before_end + 1, before_end + 2]
        cases[name] = f
        observed[name] = {
            "STRENGTH": _powers_at(f, "STRENGTH", indices),
            "FLEX_POTION": _powers_at(f, "FLEX_POTION", indices),
        }
        expected[name] = {
            "STRENGTH": [15, 5, 5] if permanent else [13, 3, 3],
            "FLEX_POTION": [10, 0, 0],
        }
        measurements[name] = {
            "power_events": indices,
            "powers": ["STRENGTH", "FLEX_POTION"],
        }
    return _record(cases, observed, expected, measurements=measurements)


def _echo_snapshot() -> Record:
    fresh = _fixture(character="Defect", deck=["ECHO_FORM_CARD"])
    fresh.play("ECHO_FORM_CARD")
    spent = _fixture(character="Defect", deck=["ECHO_FORM_CARD", "ANGER"])
    spent.patch(player_powers={"ECHO_FORM": 1})
    spent.play("ANGER")
    spent.play("ECHO_FORM_CARD")
    return _record(
        {"fresh": fresh, "spent": spent},
        {
            "fresh": {"ECHO_FORM": _powers_at(fresh, "ECHO_FORM", [0, 1])},
            "spent": {"ECHO_FORM": _powers_at(spent, "ECHO_FORM", [1, 2, 3])},
        },
        {"fresh": {"ECHO_FORM": [0, 1]}, "spent": {"ECHO_FORM": [1, 1, 2]}},
        measurements={
            "fresh": {"power_events": [0, 1], "powers": ["ECHO_FORM"]},
            "spent": {"power_events": [1, 2, 3], "powers": ["ECHO_FORM"]},
        },
        contrasts={"read_after_card_effect_would_give": {"fresh": 2, "spent": 3}},
    )


def _echo_first_n() -> Record:
    f = _fixture(character="Defect", deck=["ANGER"] * 3)
    f.patch(player_powers={"ECHO_FORM": 2}, enemy_hp=1000, enemy_max_hp=1000)
    for _ in range(3):
        f.play("ANGER")
    return _record(
        {"two_layers": f},
        {"two_layers": _damage_at(f, [2, 3, 4])},
        {"two_layers": [12, 12, 6]},
        measurements={"two_layers": {"damage_events": [2, 3, 4]}},
        contrasts={
            "two_extra_plays_on_first_card_only": [18, 6, 6],
            "replays_count_toward_first_n": [12, 6, 6],
        },
    )


def _echo_turn_reset() -> Record:
    f = _fixture(character="Defect", deck=["ANGER"] * 2)
    f.patch(player_powers={"ECHO_FORM": 1}, enemy_hp=1000, enemy_max_hp=1000)
    f.play("ANGER")
    f.play("ANGER")
    f.end_turn()
    f.play("ANGER")
    return _record(
        {"across_turns": f},
        {"across_turns": _damage_at(f, [2, 3, 5])},
        {"across_turns": [12, 6, 12]},
        measurements={"across_turns": {"damage_events": [2, 3, 5]}},
        contrasts={"no_turn_reset": [12, 6, 6]},
    )


def run_checks() -> dict[str, Record]:
    """每次调用均重新建局并执行全部断言；不缓存、不开模型或GPU。"""
    return {
        "engine.damage.strength_order": _strength_order(),
        "engine.damage.single_floor": _single_floor(),
        "engine.damage.block_order": _block_order(),
        "engine.status.strength_stack": _strength_stack(),
        "engine.status.temporary_revert": _temporary_revert(),
        "engine.play.echo_snapshot": _echo_snapshot(),
        "engine.play.echo_first_n": _echo_first_n(),
        "engine.play.echo_turn_reset": _echo_turn_reset(),
    }


if __name__ == "__main__":
    results = run_checks()
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
    raise SystemExit(0 if all(r["passed"] for r in results.values()) else 1)
