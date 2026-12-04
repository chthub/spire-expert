"""缺口补充只接受生产代码语义证据，禁止把候选数据库当答案。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import full_item_overrides as module
from datagen.knowledge.source import production_rust

# 人工逐字段复核的定义参数；与 numeric_audit.database 无关。
EXPECTED = {
    "BIG_MUSHROOM": {"Cards": 2},
    "BONE_TEA": {"Combats": 1},
    "BOOMING_CONCH": {"Energy": 1},
    "CLOAK_CLASP": {"Block": 1},
    "DARKSTONE_PERIAPT": {"MaxHp": 6},
    "DAUGHTER_OF_THE_WIND": {"Block": 1},
    "EMBER_TEA": {"Combats": 5, "StrengthPower": 2},
    "FISHING_ROD": {"Combats": 3},
    "FORGOTTEN_SOUL": {"Damage": 1},
    "FRAGRANT_MUSHROOM": {"HpLoss": 15, "Cards": 2},
    "FRESNEL_LENS": {"NimbleAmount": 2},
    "HAND_DRILL": {"VulnerablePower": 2},
    "FAKE_HAPPY_FLOWER": {"Turns": 5, "Energy": 1},
    "HEFTY_TABLET": {"Cards": 3},
    "INFUSED_CORE": {"ExtraDamage": 1},
    "JOSS_PAPER": {"ExhaustAmount": 5},
    "KALEIDOSCOPE": {"Cards": 2},
    "LAVA_ROCK": {"Relics": 2},
    "LOST_WISP": {"Damage": 8},
    "NEOWS_BONES": {"Relics": 2, "Curses": 1},
    "NEW_LEAF": {"Cards": 1},
    "FAKE_ORICHALCUM": {"Block": 3},
    "PAELS_TEARS": {"Energy": 2},
    "PAELS_TOOTH": {"Cards": 5},
    "PAELS_WING": {"Sacrifices": 2},
    "PENDULUM": {"Turns": 3, "Cards": 1},
    "PHIAL_HOLSTER": {"Potions": 2},
    "PRECISE_SCISSORS": {"Cards": 1},
    "PRISMATIC_GEM": {"Energy": 1},
    "PUMPKIN_CANDLE": {"Energy": 1, "CombatCount": 5},
    "ROYAL_POISON": {"Damage": 4},
    "SEAL_OF_GOLD": {"Gold": 3, "Energy": 1},
    "SERE_TALON": {"Wishes": 3},
    "SILVER_CRUCIBLE": {"Cards": 3},
    "FAKE_STRIKE_DUMMY": {"ExtraDamage": 1},
    "SWORD_OF_STONE": {"Elites": 5},
    "TEA_OF_DISCOURTESY": {"DazedCount": 2},
    "THE_BOOT": {"DamageThreshold": 4, "DamageMinimum": 5},
    "CHOSEN_CHEESE": {"MaxHp": 1},
    "VELVET_CHOKER": {"Energy": 1},
    "FAKE_VENERABLE_TEA_SET": {"Energy": 1},
    "WAR_HAMMER": {"Cards": 4},
    "WHISPERING_EARRING": {"Energy": 1},
    "WINGED_BOOTS": {"Rooms": 3},
    "WONGOS_MYSTERY_TICKET": {"Repeat": 3, "RemainingCombats": 5},
}


@pytest.fixture(scope="module")
def rows() -> dict[module.Key, module.Record]:
    return module.overrides()


@pytest.fixture(scope="module")
def pending() -> list[module.Record]:
    return module.unresolved()


def test_exact_reviewed_numeric_inventory(
    rows: dict[module.Key, module.Record],
) -> None:
    expected = {
        ("relics", entity, field): value
        for entity, fields in EXPECTED.items()
        for field, value in fields.items()
    }
    assert len(expected) == len(rows) == 54
    assert {key: row["value"] for key, row in rows.items()} == expected
    assert all(type(row["value"]) is int for row in rows.values())
    assert all(row["value_kind"] == "numeric" for row in rows.values())


def test_each_override_has_locatable_production_sources(
    rows: dict[module.Key, module.Record],
) -> None:
    files: dict[str, tuple[bytes, list[str]]] = {}
    for (category, entity, field), row in rows.items():
        assert category == "relics" and field
        assert row["evidence_kind"] == "production_definition"
        assert row["game_version"] == "v0.111.0"
        assert row["validation_note"] and row["validation_scope"]
        assert row["sources"]
        assert row["value_anchor"]
        assert any(row["value_anchor"] in s["quote"] for s in row["sources"])
        assert any(f'"{entity}"' in s["quote"] for s in row["sources"])
        for source in row["sources"]:
            path = source["path"]
            assert path.startswith(module.CRATES)
            assert "/src/" in path and path.endswith(".rs")
            assert "/tests/" not in path and "/gamedb/" not in path
            if path not in files:
                raw = (module.ROOT / path).read_bytes()
                files[path] = raw, production_rust(raw.decode()).splitlines()
            raw, lines = files[path]
            first, last = source["start_line"], source["end_line"]
            assert 1 <= first <= last <= len(lines)
            assert source["quote"] == "\n".join(lines[first - 1 : last]).strip()
            assert source["sha256"] == hashlib.sha256(raw).hexdigest()
            assert source["game_version"] == "v0.111.0"
            assert source["quote"].strip()
            assert "//" not in source["quote"]
            assert "#[test]" not in source["quote"]
            assert "decompiled" not in source["quote"]


def test_field_semantics_and_version_selection(
    rows: dict[module.Key, module.Record],
) -> None:
    def evidence(entity: str, field: str) -> str:
        return "\n".join(s["quote"] for s in rows["relics", entity, field]["sources"])

    hand = evidence("HAND_DRILL", "VulnerablePower")
    assert "fn dispatch_after_block_broken" in hand
    assert "state.game_version >= crate::GameVersion::V0_111_0" in hand
    assert "fn after_block_broken_hand_drill_v0111" in hand
    assert "fn listener_hand_drill" not in hand  # 旧伤害handler在v111已禁用。
    seal = evidence("SEAL_OF_GOLD", "Gold")
    assert "seal_of_gold_cost(state.game_version)" in seal
    assert "GameVersion::V0_111_0 | sts2_core::GameVersion::V0_113_0 => 3" in seal
    pendulum = evidence("PENDULUM", "Turns")
    assert "on_before_hand_draw_pendulum" in pendulum
    assert "on_modify_hand_draw_pendulum" in pendulum
    assert "const PENDULUM_TURNS: i32 = 3;" in pendulum
    assert "current_draw + 1" in evidence("PENDULUM", "Cards")
    assert "turn_number() != 1 || !state.is_elite" in evidence(
        "BOOMING_CONCH", "Energy"
    )
    assert "hand_size" in evidence("CLOAK_CLASP", "Block")
    assert "upgrade_random_cards_stable(2)" in evidence("FRAGRANT_MUSHROOM", "Cards")
    assert "counter < WONGOS_COMBATS_NEEDED" in evidence(
        "WONGOS_MYSTERY_TICKET", "RemainingCombats"
    )
    assert "*c = (*c - 1).max(0)" in evidence("PUMPKIN_CANDLE", "CombatCount")
    fishing = evidence("FISHING_ROD", "Combats")
    assert "exit_combat: Some(crate::run_bridge::exit_combat)" in fishing
    assert "!combat.is_elite" in fishing and "!combat.is_boss" in fishing
    assert "rs.master_deck[deck_idx].upgrade_for(version)" in fishing


def test_derived_values_are_explicit(rows: dict[module.Key, module.Record]) -> None:
    boot = rows["relics", "THE_BOOT", "DamageThreshold"]
    assert boot["derivation"] == "integer_strict_upper_bound_minus_one"
    assert boot["value_anchor"] == "amount < 5"
    assert boot["value"] == 5 - 1
    assert (
        rows["relics", "CLOAK_CLASP", "Block"]["derivation"] == "identity_coefficient"
    )
    for entity, field in (
        ("INFUSED_CORE", "ExtraDamage"),
        ("FAKE_STRIKE_DUMMY", "ExtraDamage"),
        ("PUMPKIN_CANDLE", "Energy"),
    ):
        row = rows["relics", entity, field]
        assert row["derivation"] == "bool_to_integer"
        assert row["value"] == int(True)
        assert "i32::from(" in row["value_anchor"]


def test_complete_audit_partition_without_confusing_icons_with_numbers(
    rows: dict[module.Key, module.Record], pending: list[module.Record]
) -> None:
    audit = json.loads((module.ROOT / "gamedb/v0.111.0/numeric_audit.json").read_text())
    unavailable = {
        (category, row["id"], check["field"])
        for category in ("relics", "potions")
        for row in audit[category]
        for check in row["checks"]
        if check["status"] == "unavailable"
    }
    unresolved_keys = {(r["category"], r["id"], r["field"]) for r in pending}
    assert len(unavailable) == 68
    assert len(unresolved_keys) == len(pending) == 14
    assert not rows.keys() & unresolved_keys
    assert rows.keys() | unresolved_keys == unavailable
    assert Counter(r["value_kind"] for r in pending) == {
        "numeric": 1,
        "string": 8,
        "presentation": 5,
    }
    assert all("value" not in row and row["reason"] for row in pending)
    foul = next(row for row in pending if row["id"] == "FOUL_POTION")
    assert foul["field"] == "Gold" and "未实现" in foul["reason"]
    assert "deal_damage_to_player_and_all_alive_enemies" in foul["sources"][0]["quote"]
    assert "gain_gold" not in foul["sources"][0]["quote"]
    # BoneTea.Combats 在原审计中 database=null，生产计数仍能独立确定为数值1。
    bone = next(row for row in audit["relics"] if row["id"] == "BONE_TEA")
    assert (
        next(c for c in bone["checks"] if c["field"] == "Combats")["database"] is None
    )
    assert rows["relics", "BONE_TEA", "Combats"]["value_kind"] == "numeric"


def test_no_database_or_service_or_data_write_dependency(
    monkeypatch: pytest.MonkeyPatch, rows: dict[module.Key, module.Record]
) -> None:
    original = Path.read_bytes

    def only_production(path: Path) -> bytes:
        assert str(path).startswith(str(module.ROOT / module.CRATES))
        assert path.suffix == ".rs"
        return original(path)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("overrides不应读取DB、写文件或执行进程")

    monkeypatch.setattr(Path, "read_bytes", only_production)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "write_bytes", forbidden)
    # 模块没有引入请求SDK／subprocess；接口只读取上面的生产路径。
    assert module.overrides() == rows


@pytest.mark.parametrize(
    ("relative", "old", "new"),
    [
        (
            "sts2-core/src/relic_effects/booming_conch.rs",
            "state.gain_energy(1);",
            "state.gain_energy(9);",
        ),
        (
            "sts2-core/src/relic_effects/booming_conch.rs",
            "on_after_side_turn_start_booming_conch as AfterSideTurnStartFn",
            "on_modify_hand_draw_booming_conch as AfterSideTurnStartFn",
        ),
        (
            "sts2-core/src/relic_effects/helpers.rs",
            "const BIG_MUSHROOM_DRAW_PENALTY: i32 = 2;",
            "const BIG_MUSHROOM_DRAW_PENALTY: i32 = 9;",
        ),
        (
            "sts2-core/src/relic_effects/pendulum.rs",
            "current_draw + 1",
            "current_draw + 2",
        ),
        (
            "sts2-core/src/hooks.rs",
            "crate::RelicKind::WhisperingEarring\n        | crate::RelicKind::SpikedGauntlets",
            "crate::RelicKind::WhisperingEarring => 9,\n        crate::RelicKind::SpikedGauntlets",
        ),
        (
            "sts2-content/src/relics/event_reward.rs",
            "if amount > 0 && amount < 5 {",
            "if amount > 0 && amount < 6 {",
        ),
    ],
)
def test_source_or_registration_changes_fail_closed_without_modifying_upstream(
    monkeypatch: pytest.MonkeyPatch, relative: str, old: str, new: str
) -> None:
    original = Path.read_bytes
    target = module.ROOT / module.CRATES / relative
    assert old in original(target).decode()

    def changed(path: Path) -> bytes:
        raw = original(path)
        return raw.decode().replace(old, new).encode() if path == target else raw

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ValueError):
        module.overrides()
