"""第一批全量的独立原生抽查；只读既有数值审计，另执行正常构造和合法动作。"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import sts2_rs

from datagen.knowledge.lean_checks import VERSION, _action, _scenario, _wire

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
ENGINE: Any = sts2_rs


def _power(wire: Record, key: str, *, enemy: bool = False) -> int:
    owner = wire["encounter"][0] if enemy else wire["player"]
    return sum(p["amount"] for p in owner.get("powers", []) if p["name"] == key)


def audit(entities: list[Record]) -> Record:
    directory = ROOT / "gamedb/v0.111.0"
    native = json.loads((directory / "engine_observations.json").read_text())
    binding = json.loads((directory / "binding_observations.json").read_text())
    numeric = json.loads((directory / "numeric_audit.json").read_text())
    if any(value["version"] != VERSION for value in (native, binding, numeric)):
        raise ValueError("数值审计版本不符")
    native_cards = {row["id"]: row for row in native["cards"]}
    bindings = {row["id"]: row for row in binding["cards"]}
    cards = [
        entity
        for entity in entities
        if entity["category"] == "cards"
        and native_cards[entity["id"]]["variants"][0]["upgradable"]
    ]
    selected = random.Random(20261117).sample(cards, min(32, len(cards)))
    cases = []
    for offset, entity in enumerate(selected):
        for upgraded in (False, True):
            target = next(
                row
                for row in bindings[entity["id"]]["variants"]
                if row["upgraded"] == upgraded
            )
            character = str(entity.get("character", "ironclad")).lower()
            if character not in {
                "ironclad",
                "silent",
                "defect",
                "regent",
                "necrobinder",
            }:
                character = "ironclad"
            config = {
                "seed": 1000 + offset,
                "game_version": VERSION,
                "character": character.title(),
                "deck": [
                    native_cards[entity["id"]]["engine_id"] + ("+1" if upgraded else "")
                ],
                "relics": [],
            }
            state = _scenario(config)
            card = _wire(state)["deck"]["hand"][0]
            observations = [
                {
                    "key": key,
                    "actual": card[key],
                    "expected": target[key],
                    "status": "passed" if card[key] == target[key] else "failed",
                }
                for key in ("base_cost", "base_damage", "base_block")
            ]
            cases.append(
                {
                    "id": f"construction/{entity['id']}/{int(upgraded)}",
                    "entity_id": entity["id"],
                    "game_version": state.game_version,
                    "seed": config["seed"],
                    "setup": config,
                    "execution_kind": "native_construction_getters",
                    "scope": "只检查实例基础属性，不声称执行了该牌效果或覆盖全部机制。",
                    "observations": observations,
                    "status": "passed"
                    if all(row["status"] == "passed" for row in observations)
                    else "failed",
                }
            )

    potion_cases = [
        ("FIRE_POTION", "enemy_hp_loss", 20),
        ("BLOCK_POTION", "block_gain", 12),
        ("STRENGTH_POTION", "STRENGTH", 2),
        ("DEXTERITY_POTION", "DEXTERITY", 2),
        ("FLEX_POTION", "STRENGTH", 5),
        ("WEAK_POTION", "enemy_WEAK", 3),
        ("VULNERABLE_POTION", "enemy_VULNERABLE", 3),
    ]
    for offset, (ident, key, expected) in enumerate(potion_cases):
        config = {
            "seed": 1100 + offset,
            "game_version": VERSION,
            "deck": ["DEFEND_IRONCLAD"],
            "potions": [ident],
            "relics": [],
        }
        state = _scenario(config)
        before = _wire(state)
        action = _action(state, {"op": "drink", "slot": 0})
        state.apply(action)
        after = _wire(state)
        if key == "enemy_hp_loss":
            actual = before["encounter"][0]["hp"] - after["encounter"][0]["hp"]
        elif key == "block_gain":
            actual = after["player"]["block"] - before["player"]["block"]
        else:
            power = key.removeprefix("enemy_")
            actual = _power(after, power, enemy=key.startswith("enemy_")) - _power(
                before, power, enemy=key.startswith("enemy_")
            )
        cases.append(
            {
                "id": f"potion/{ident}",
                "entity_id": ident,
                "game_version": state.game_version,
                "seed": config["seed"],
                "setup": config,
                "legal_action": action,
                "execution_kind": "native_scenario_legal_drink",
                "observations": [
                    {
                        "key": key,
                        "actual": actual,
                        "expected": expected,
                        "status": "passed" if actual == expected else "failed",
                    }
                ],
                "status": "passed" if actual == expected else "failed",
            }
        )

    for offset, (ident, key, expected) in enumerate(
        (
            ("VAJRA", "STRENGTH", 1),
            ("ANCHOR", "block", 10),
            ("BAG_OF_PREPARATION", "hand", 7),
        )
    ):
        config = {
            "seed": 1200 + offset,
            "game_version": VERSION,
            "deck": ["DEFEND_IRONCLAD"] * 12,
            "relics": [ident],
        }
        state = _scenario(config)
        wire = _wire(state)
        actual = (
            _power(wire, key)
            if key == "STRENGTH"
            else wire["player"]["block"]
            if key == "block"
            else len(wire["deck"]["hand"])
        )
        cases.append(
            {
                "id": f"relic/{ident}",
                "entity_id": ident,
                "game_version": state.game_version,
                "seed": config["seed"],
                "setup": config,
                "execution_kind": "native_scenario_start_hook",
                "observations": [
                    {
                        "key": key,
                        "actual": actual,
                        "expected": expected,
                        "status": "passed" if actual == expected else "failed",
                    }
                ],
                "status": "passed" if actual == expected else "failed",
            }
        )
    observations = [
        observation for case in cases for observation in case["observations"]
    ]
    if any(case["status"] != "passed" for case in cases):
        raise ValueError(
            "全量发布前原生抽查不一致："
            + json.dumps(
                [case for case in cases if case["status"] != "passed"],
                ensure_ascii=False,
            )
        )
    cached_checks = {}
    for category in ("cards", "relics", "potions"):
        rows = (
            numeric["cards"]["variants"] if category == "cards" else numeric[category]
        )
        checks = [check for row in rows for check in row.get("checks", [])]
        cached_checks[category] = {
            "entities_or_variants": len(rows),
            "fields": len(checks),
            "statuses": dict(Counter(check["status"] for check in checks)),
            "evidence_kinds": dict(
                Counter(check.get("evidence_kind", "unspecified") for check in checks)
            ),
        }
    monster_builds = 0
    for entity in entities:
        if entity["category"] != "monsters":
            continue
        by_level: dict[int, dict[str, Any]] = {}
        for fact in entity["facts"]:
            if "ascension" in fact:
                by_level.setdefault(fact["ascension"], {})[fact["key"]] = fact["value"]
        for sample in entity["verification"]["samples"]:
            expected = by_level[sample["ascension"]]
            if (
                not expected["hp_min"] <= sample["hp"] <= expected["hp_max"]
                or sample["block"] != expected["initial_block"]
            ):
                raise ValueError(f"敌人原生观测与事实不一致：{entity['id']}")
            if "hp_values" in expected and sample["hp"] not in expected["hp_values"]:
                raise ValueError(f"敌人生命不在生产可取集合：{entity['id']}")
            monster_builds += 1
    return {
        "summary": {
            "status": "passed",
            "fresh_cases": len(cases),
            "fresh_passed_cases": len(cases),
            "fresh_assertions": len(observations),
            "fresh_passed_assertions": len(observations),
            "cached_numeric_checks": cached_checks,
            "monster_generation_checks": {
                "entities": sum(
                    entity["category"] == "monsters" for entity in entities
                ),
                "native_builds": monster_builds,
                "passed_hp_and_block": monster_builds,
                "seeds": [20, 21, 22],
                "ascensions": list(range(11)),
                "scope": "事实生成器实际原生构造记录；静态表达式给区间，独立种子只核对落区间，不以有限抽样推断完整区间。",
            },
            "scope": "当前原生构造属性、合法药水动作和遗物开战钩子抽查；不把基本属性相符冒称所有机制均实证。敌人生命验证及生产定义补充见各事实的来源与目录。",
        },
        "current_engine_build": ENGINE.build_info(),
        "cached_source_sha256": numeric["source_sha256"],
        "cases": cases,
    }
