"""五遗物、五敌人的讲解样例执行检查；仅CPU、显式v0.111.0。

此模块验证夹具中的实际行为，不承担独立内容复核。所有动作均经合法动作
接口提交；仅题面前提通过applications的序列化夹具设置，不模拟机制效果。
"""

from __future__ import annotations

import copy
from typing import Any

from datagen.knowledge import applications, facts

Record = dict[str, Any]
Fixture = applications._Fixture
VERSION = "v0.111.0"


def _wire(f: Fixture) -> Record:
    if f.cs.game_version != VERSION:
        raise ValueError("检查夹具版本不符")
    return facts._serialize(f.cs)


def _power(f: Fixture, name: str, owner: str = "enemy") -> int:
    w = _wire(f)
    creature = w["player"] if owner == "player" else w["encounter"][0]
    return facts._powers(creature).get(name, 0)


def _cost(f: Fixture, card: str, pile: str = "hand") -> int:
    return next(c["cost_override"] for c in _wire(f)["deck"][pile] if c["id"] == card)


def _cost_details(f: Fixture, card: str) -> Record:
    value = next(c for c in _wire(f)["deck"]["hand"] if c["id"] == card)
    model = value.get("cost_mods", {})
    return {
        "effective": value["cost_override"],
        "local": value["base_cost"],
        "printed_base": model.get("base", value["base_cost"]),
        "modifiers": copy.deepcopy(model.get("mods", [])),
    }


def _mummified_hand_surcharge_fixture(*, enabled: bool) -> Fixture:
    f = Fixture(
        deck=["INFLAME", "DEFEND_IRONCLAD", "ANGER"],
        relics=["MUMMIFIED_HAND"] if enabled else [],
    )
    f.patch(player_powers={"BORROWED_TIME": 1, "FREE_ATTACK": 1})
    wire = _wire(f)
    card = next(c for c in wire["deck"]["hand"] if c["id"] == "DEFEND_IRONCLAD")
    # 牌面基础费1，另有直到打出才失效的局部0费；全局加费仍可在局部0后生效。
    values = {"base_cost": 0, "cost_mods": {"base": 1, "mods": [[0, 9]]}}
    card.update(copy.deepcopy(values))
    f.cs = facts.sts2_rs.state_from_dict(wire)
    _wire(f)  # 重建后验证版本；不直接设置触发结果。
    f.events.append(
        {
            "operation": "setup_card_cost",
            "card": "DEFEND_IRONCLAD",
            "values": copy.deepcopy(values),
        }
    )
    f.snapshots.append(_wire(f))
    return f


def _fixture(f: Fixture) -> Record:
    return {
        "scenario": copy.deepcopy(f.scenario),
        "events": copy.deepcopy(f.events),
        "game_version": VERSION,
    }


def _result(observed: Any, expected: Any, fixtures: list[Record]) -> Record:
    return {
        "passed": observed == expected,
        "observed": observed,
        "expected": expected,
        "game_version": VERSION,
        "fixture": {
            "runs": fixtures,
            "engine_build": facts.sts2_rs.build_info(),
        },
    }


def _relic_checks() -> dict[str, Record]:
    # 复用既有真实应用场景，独立重放；期望值另列，避免自比生成答案。
    expected_replays = {
        "ANCHOR": [15, 18],
        "VAJRA": [3, 6],
        "BURNING_BLOOD": [76, 80],
        "BAG_OF_PREPARATION": [7, 6],
        "MUMMIFIED_HAND": [0, 0],
    }
    replay_values: dict[str, list[int]] = {key: [] for key in expected_replays}
    replay_fixtures: dict[str, list[Record]] = {key: [] for key in expected_replays}
    for case in applications._relics():
        key = case["entity_id"]
        replay_values[key].append(applications.replay_case(case))
        replay_fixtures[key].append(case["source"]["fixture"])

    results = {}
    for entity, check_id, read in (
        ("ANCHOR", "anchor_opening_block", lambda f: _wire(f)["player"]["block"]),
        ("VAJRA", "vajra_opening_strength", lambda f: _power(f, "STRENGTH", "player")),
    ):
        values, fixtures = [], list(replay_fixtures[entity])
        for relics in ([], [entity]):
            f = Fixture(relics=relics)
            opening = read(f)
            f.end_turn()
            values.append([opening, read(f)])
            fixtures.append(_fixture(f))
        expected = [[0, 0], [10, 0]] if entity == "ANCHOR" else [[0, 0], [1, 1]]
        results[check_id] = _result(
            {"opening_and_next_turn": values, "replays": replay_values[entity]},
            {"opening_and_next_turn": expected, "replays": expected_replays[entity]},
            fixtures,
        )

    values, fixtures = [], list(replay_fixtures["BURNING_BLOOD"])
    for relics, hp, kill in (
        ([], 70, True),
        (["BURNING_BLOOD"], 70, False),
        (["BURNING_BLOOD"], 80, True),
    ):
        f = Fixture(deck=["ANGER"], relics=relics)
        f.patch(player_hp=hp, player_max_hp=80, enemy_hp=1 if kill else 40)
        f.play("ANGER")
        values.append(_wire(f)["player"]["hp"])
        fixtures.append(_fixture(f))
    results["burning_blood_victory_heal"] = _result(
        {"controls": values, "replays": replay_values["BURNING_BLOOD"]},
        {"controls": [70, 70, 80], "replays": [76, 80]},
        fixtures,
    )

    values, fixtures = [], list(replay_fixtures["BAG_OF_PREPARATION"])
    for relics in ([], ["BAG_OF_PREPARATION"]):
        f = Fixture(deck=["DEFEND_IRONCLAD"] * 15, relics=relics)
        counts = [len(_wire(f)["deck"]["hand"])]
        for _ in range(2):
            f.end_turn()
            counts.append(len(_wire(f)["deck"]["hand"]))
        values.append(counts)
        fixtures.append(_fixture(f))
    results["bag_first_turn_only"] = _result(
        {"hands": values, "replays": replay_values["BAG_OF_PREPARATION"]},
        {"hands": [[5, 5, 5], [7, 5, 5]], "replays": [7, 6]},
        fixtures,
    )

    # 正费用牌与零费用牌同场，跨种子重复；非能力牌、无遗物均为阴性对照。
    values, fixtures = [], list(replay_fixtures["MUMMIFIED_HAND"])
    for seed in range(8):
        f = Fixture(
            deck=["ECHO_FORM_CARD", "DEFEND_IRONCLAD", "ANGER"],
            relics=["MUMMIFIED_HAND"],
            seed=seed,
        )
        f.play("ECHO_FORM_CARD")
        values.append(_cost(f, "DEFEND_IRONCLAD"))
        fixtures.append(_fixture(f))
    controls = []
    for relics, played in (([], "ECHO_FORM_CARD"), (["MUMMIFIED_HAND"], "ANGER")):
        f = Fixture(deck=[played, "DEFEND_IRONCLAD"], relics=relics)
        f.play(played)
        controls.append(_cost(f, "DEFEND_IRONCLAD"))
        fixtures.append(_fixture(f))
    surcharge = []
    for enabled in (False, True):
        f = _mummified_hand_surcharge_fixture(enabled=enabled)
        before = _cost_details(f, "DEFEND_IRONCLAD")
        f.play("INFLAME")
        after = _cost_details(f, "DEFEND_IRONCLAD")
        anger_cost = _cost(f, "ANGER")
        energy = _wire(f)["player"]["energy"]
        f.play("DEFEND_IRONCLAD")
        surcharge.append(
            {
                "before": before,
                "after": after,
                "anger_effective": anger_cost,
                "energy_paid": energy - _wire(f)["player"]["energy"],
            }
        )
        run = _fixture(f)
        run["boundary"] = "局部0费后仍执行全局加费；无遗物与有遗物配对"
        run["cost_fields"] = {
            "effective": "引擎解析后的实际能量费",
            "local": "应用局部修正后的能量费",
            "printed_base": "局部修正模型中保留的牌面基础费",
            "modifiers": "局部费用修正；标记9为直到打出，13为本回合或直到打出",
        }
        fixtures.append(run)
    initial_cost = {
        "effective": 1,
        "local": 0,
        "printed_base": 1,
        "modifiers": [[0, 9]],
    }
    surcharge_expected = [
        {
            "before": initial_cost,
            "after": initial_cost,
            "anger_effective": 0,
            "energy_paid": 1,
        },
        {
            "before": initial_cost,
            "after": {
                "effective": 1,
                "local": 0,
                "printed_base": 1,
                "modifiers": [[0, 9], [0, 13]],
            },
            "anger_effective": 0,
            "energy_paid": 1,
        },
    ]
    results["mummified_hand_paid_priority"] = _result(
        {
            "paid_costs": values,
            "controls": controls,
            "replays": replay_values["MUMMIFIED_HAND"],
            "global_surcharge_boundary": surcharge,
        },
        {
            "paid_costs": [0] * 8,
            "controls": [1, 1],
            "replays": [0, 0],
            "global_surcharge_boundary": surcharge_expected,
        },
        fixtures,
    )
    f = Fixture(deck=["ECHO_FORM_CARD", "DEFEND_IRONCLAD"], relics=["MUMMIFIED_HAND"])
    costs = [_cost_details(f, "DEFEND_IRONCLAD")]
    f.play("ECHO_FORM_CARD")
    costs.append(_cost_details(f, "DEFEND_IRONCLAD"))
    f.end_turn()  # 未打出的防御在小牌组洗牌后重抽；读取费用修正与基础费。
    costs.append(_cost_details(f, "DEFEND_IRONCLAD"))
    expiry_fixtures = [_fixture(f)]
    f = _mummified_hand_surcharge_fixture(enabled=True)
    boundary_costs = [_cost_details(f, "DEFEND_IRONCLAD")]
    borrowed_time = [_power(f, "BORROWED_TIME", "player")]
    f.play("INFLAME")
    boundary_costs.append(_cost_details(f, "DEFEND_IRONCLAD"))
    borrowed_time.append(_power(f, "BORROWED_TIME", "player"))
    f.end_turn()
    boundary_costs.append(_cost_details(f, "DEFEND_IRONCLAD"))
    borrowed_time.append(_power(f, "BORROWED_TIME", "player"))
    run = _fixture(f)
    run["boundary"] = "本回合免费修正与全局加费同时失效，原有直到打出0费仍保留"
    expiry_fixtures.append(run)
    normal_cost = {"effective": 1, "local": 1, "printed_base": 1, "modifiers": []}
    results["mummified_hand_turn_expiry"] = _result(
        {
            "costs": costs,
            "global_surcharge_expiry": boundary_costs,
            "borrowed_time": borrowed_time,
        },
        {
            "costs": [
                normal_cost,
                {"effective": 0, "local": 0, "printed_base": 1, "modifiers": [[0, 13]]},
                normal_cost,
            ],
            "global_surcharge_expiry": [
                initial_cost,
                {
                    "effective": 1,
                    "local": 0,
                    "printed_base": 1,
                    "modifiers": [[0, 9], [0, 13]],
                },
                {"effective": 0, "local": 0, "printed_base": 1, "modifiers": [[0, 9]]},
            ],
            "borrowed_time": [1, 1, 0],
        },
        expiry_fixtures,
    )
    return results


def _hp_check(monster: str, low: tuple[int, int], high: tuple[int, int]) -> Record:
    # 观察每一档、多个种子；区间端点由讲解的Rust证据给定，不从抽样反推。
    observed, expected, fixtures = [], [], []
    for ascension in range(11):
        bounds = low if ascension < 8 else high
        samples = []
        for seed in range(32):
            f = Fixture(monster=monster, ascension=ascension, seed=seed)
            enemy = _wire(f)["encounter"][0]
            samples.append([enemy["hp"], enemy["max_hp"]])
        seen = sorted({pair[0] for pair in samples})
        observed.append(
            {
                "ascension": ascension,
                "seen": seen,
                "hp_equals_max": all(a == b for a, b in samples),
            }
        )
        expected.append(
            {
                "ascension": ascension,
                "seen": list(range(bounds[0], bounds[1] + 1)),
                "hp_equals_max": True,
            }
        )
        fixtures.append(
            {
                "scenario": {"monster": monster, "ascension": ascension},
                "seeds": list(range(32)),
                "samples": samples,
            }
        )
    return _result(observed, expected, fixtures)


def _shrink_check() -> Record:
    observed, fixtures = [], []
    for ascension in range(11):
        f = Fixture(monster="SHRINKER_BEETLE", ascension=ascension)
        amounts = [_power(f, "SHRINK", "player")]
        for _ in range(5):
            f.end_turn()
            amounts.append(_power(f, "SHRINK", "player"))
        observed.append(amounts)
        fixtures.append(_fixture(f))
    return _result(observed, [[0, -1, -1, -1, -1, -1]] * 11, fixtures)


def _buff_check(monster: str, move: str, base: int, deadly: int) -> Record:
    observed, expected, fixtures = [], [], []
    for ascension in range(11):
        f = Fixture(monster=monster, ascension=ascension)
        row = []
        for _ in range(3):
            f.reach(move)
            before = _power(f, "STRENGTH")
            f.end_turn()
            row.append(_power(f, "STRENGTH") - before)
        observed.append(row)
        gain = base if ascension < 9 else deadly
        expected.append([gain] * 3)
        fixtures.append(_fixture(f))
    return _result(observed, expected, fixtures)


def _fuzzy_damage_check() -> Record:
    observed, expected, fixtures = [], [], []
    for ascension in range(11):
        f = Fixture(monster="FUZZY_WURM_CRAWLER", ascension=ascension)
        row, wanted = [], []
        base = 4 if ascension < 9 else 6
        for _ in range(7):
            w = _wire(f)
            move = w["encounter"][0]["move_state"]
            strength = _power(f, "STRENGTH")
            intent = f.cs.telegraph()[0][0]
            hp = w["player"]["hp"]
            f.end_turn()
            if move in {"FIRST_ACID_GOOP", "ACID_GOOP"}:
                row.append([intent["amount"], strength, hp - _wire(f)["player"]["hp"]])
                wanted.append([base, strength, base + strength])
        observed.append(row)
        expected.append(wanted)
        fixtures.append(_fixture(f))
    return _result(observed, expected, fixtures)


def _sleep_check() -> Record:
    observed, expected, fixtures = [], [], []
    for ascension in range(11):
        f = Fixture(monster="LAGAVULIN_MATRIARCH", ascension=ascension)
        row = []
        for _ in range(5):
            w = _wire(f)
            move = w["encounter"][0]["move_state"]
            asleep = _power(f, "ASLEEP")
            hp = w["player"]["hp"]
            f.end_turn()
            row.append([move, asleep, hp - _wire(f)["player"]["hp"]])
        observed.append(row)
        expected.append(
            [
                ["SLEEP", 3, 0],
                ["SLEEP", 2, 0],
                ["SLEEP", 1, 0],
                ["SLASH", 0, 19 if ascension < 9 else 21],
                ["DISEMBOWEL", 0, 18 if ascension < 9 else 20],
            ]
        )
        fixtures.append(_fixture(f))
    return _result(observed, expected, fixtures)


def _wake_check() -> Record:
    observed, fixtures = [], []
    for ascension in range(11):
        row = []
        for block in (6, 5, 0):  # 愤怒基础伤害6：完全格挡、一点穿透、完全穿透。
            f = Fixture(
                monster="LAGAVULIN_MATRIARCH", ascension=ascension, deck=["ANGER"]
            )
            f.patch(enemy_block=block)
            f.play("ANGER")
            w = _wire(f)
            now = [
                w["encounter"][0]["move_state"],
                _power(f, "ASLEEP"),
                _power(f, "PLATING"),
            ]
            hp = w["player"]["hp"]
            f.end_turn()
            now += [
                hp - _wire(f)["player"]["hp"],
                _wire(f)["encounter"][0]["move_state"],
            ]
            row.append(now)
            fixtures.append(_fixture(f))
        observed.append(row)
    return _result(
        observed,
        [
            [
                ["SLEEP", 3, 12, 0, "SLEEP"],
                ["WAKE_UP_MOVE", 0, 0, 0, "SLASH"],
                ["WAKE_UP_MOVE", 0, 0, 0, "SLASH"],
            ]
        ]
        * 11,
        fixtures,
    )


def _aeonglass_strength_check() -> Record:
    observed, expected, fixtures = [], [], []
    for ascension in range(11):
        f = Fixture(monster="AEONGLASS", ascension=ascension)
        gains, totals, intents = [], [], []
        for _ in range(4):
            f.reach("INCREASING_INTENSITY_MOVE")
            before = _power(f, "STRENGTH")
            intents.append(
                next(i["amount"] for i in f.cs.telegraph()[0] if i["kind"] == "Buff")
            )
            f.end_turn()
            total = _power(f, "STRENGTH")
            gains.append(total - before)
            totals.append(total)
        observed.append({"gains": gains, "totals": totals, "buff_intents": intents})
        start = 3 if ascension < 9 else 4
        wanted = list(range(start, start + 4))
        expected.append(
            {
                "gains": wanted,
                "totals": [sum(wanted[: i + 1]) for i in range(4)],
                "buff_intents": wanted,
            }
        )
        fixtures.append(_fixture(f))
    return _result(observed, expected, fixtures)


def _aeonglass_lasers_check() -> Record:
    observed, expected, fixtures = [], [], []
    # 在第一次眼部激光前给定力量，避免后续凋萎的回合结束扣血混入伤害。
    for ascension in range(11):
        for strength in (0, 3, 7):
            f = Fixture(monster="AEONGLASS", ascension=ascension)
            f.reach("EYE_LASERS_MOVE")
            f.patch(enemy_powers={"STRENGTH": strength})
            intent = f.cs.telegraph()[0][0]
            hp = _wire(f)["player"]["hp"]
            f.end_turn()
            observed.append(
                [intent["amount"], intent["times"], hp - _wire(f)["player"]["hp"]]
            )
            base = 11 if ascension < 9 else 12
            expected.append([base, 2, 2 * (base + strength)])
            fixtures.append(_fixture(f))
    return _result(observed, expected, fixtures)


def run_checks() -> dict[str, Record]:
    """重新执行所有18项机制检查；返回可JSON序列化的实测值和独立期望值。"""
    checks = _relic_checks()
    checks.update(
        {
            "shrinker_infinite_duration": _shrink_check(),
            "shrinker_birth_hp": _hp_check("SHRINKER_BEETLE", (38, 40), (40, 42)),
            "nibbit_hiss_strength": _buff_check("NIBBIT", "HISS", 2, 3),
            "nibbit_birth_hp": _hp_check("NIBBIT", (42, 46), (44, 48)),
            "fuzzy_inhale_strength": _buff_check("FUZZY_WURM_CRAWLER", "INHALE", 7, 7),
            "fuzzy_acid_base_damage": _fuzzy_damage_check(),
            "lagavulin_natural_sleep": _sleep_check(),
            "lagavulin_damage_wake": _wake_check(),
            "lagavulin_birth_hp": _hp_check(
                "LAGAVULIN_MATRIARCH", (222, 222), (233, 233)
            ),
            "aeonglass_increasing_strength": _aeonglass_strength_check(),
            "aeonglass_laser_strength_per_hit": _aeonglass_lasers_check(),
            "aeonglass_birth_hp": _hp_check("AEONGLASS", (512, 512), (535, 535)),
        }
    )
    return checks
