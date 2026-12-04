"""只检验角色基础新增模块。"""
import inspect
import json
from collections import Counter
from typing import Any

import pytest
import sts2_rs

from datagen.knowledge import structure_characters as module
from sim.env import SpireEnv


@pytest.fixture(scope="module")
def sample() -> dict[str, Any]:
    return module.build()


@pytest.mark.parametrize("character,hp,strikes,defends,extras,relic", [
    ("Ironclad", 80, 5, 4, ("Bash",), "BURNING_BLOOD"),
    ("Silent", 70, 5, 5, ("Neutralize", "Survivor"), "RING_OF_THE_SNAKE"),
    ("Defect", 75, 4, 4, ("Zap", "Dualcast"), "CRACKED_CORE"),
    ("Necrobinder", 66, 4, 4, ("Bodyguard", "Unleash"), "BOUND_PHYLACTERY"),
    ("Regent", 75, 4, 4, ("FallingStar", "Venerate"), "DIVINE_RIGHT"),
])
def test_independent_seeds_all_ascensions(sample: dict[str, Any], character: str, hp: int,
                                          strikes: int, defends: int, extras: tuple[str, ...], relic: str) -> None:
    expected = {f"Strike{character}": strikes, f"Defend{character}": defends,
                **dict.fromkeys(extras, 1)}
    # 与生成器的种子不重叠，直接调用环境独立检查全部进阶。
    for ascension in range(11):
        deck = {**expected, **({"AscendersBane": 1} if ascension >= 5 else {})}
        for seed in (101, 149, 211):
            env = SpireEnv().reset(seed, character, ascension, game_version="v0.111.0", neow_start=True)
            rm = env.rm
            assert rm is not None and rm.game_version == "v0.111.0"
            assert rm.current_event_name() == "Neow" and rm.phase() == "event"
            row = sample["inventory"][character][ascension]
            assert dict(Counter(rm.master_deck())) == row["deck"] == deck
            assert rm.max_hp == row["max_hp"] == hp
            assert rm.current_hp == row["hp"] == (hp if ascension < 2 else hp * 4 // 5)
            assert rm.gold == row["gold"] == 99
            assert rm.relics() == row["relics"] == [f"RELIC.{relic}"]
            assert rm.max_potion_slots() == row["potion_slots"] == (3 if ascension < 4 else 2)


def test_real_combat_and_not_opening_hand(sample: dict[str, Any]) -> None:
    checks = sample["verification"]["checks"]
    for character in module.CHARACTERS:
        assert sum(sample["inventory"][character][0]["deck"].values()) > checks[character]["hand_count"]
    iron = checks["Ironclad"]
    assert iron["victory_hp_after"] - iron["victory_hp_before"] == 6
    assert checks["Silent"]["hand_count"] == 7
    assert checks["Silent"]["second_hand_count"] == 5
    assert checks["Defect"]["first"]["orbs"][0]["type"] == "Lightning"
    assert checks["Defect"]["first"]["orb_slots"] == 3
    osty = checks["Necrobinder"]
    assert osty["first"]["osty"]["alive"]
    assert osty["after_card"]["osty"]["hp"] == osty["after_card"]["osty"]["max_hp"] == 6
    assert osty["second"]["osty"]["max_hp"] == 7
    assert osty["third"]["osty"]["hp"] == osty["third"]["osty"]["max_hp"] == 1
    regent = checks["Regent"]
    assert regent["first"]["stars"] == 3
    assert regent["after_card"]["stars"] == regent["second"]["stars"] == 1
    assert regent["after_card"]["energy"] == regent["second"]["energy"] == 3
    assert regent["energy_spent"]["energy"] == 2


def test_no_restore_and_explicit_version(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("禁止从字典构造战斗")
    monkeypatch.setattr(sts2_rs, "state_from_dict", forbidden)
    monkeypatch.setattr(sts2_rs, "parse_state_dict_py", forbidden)
    calls = []
    original = SpireEnv.reset
    def reset(self: SpireEnv, *args: Any, **kwargs: Any) -> SpireEnv:
        assert kwargs["game_version"] == "v0.111.0"
        calls.append(kwargs)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(SpireEnv, "reset", reset)
    result = module.build()
    assert len(result["records"]) == 5 and len(calls) == 172
    assert sum(call["neow_start"] for call in calls) == 165
    source = inspect.getsource(module)
    for token in ("state_from_dict", "debug_", "set_player", "RunManager(", "build_scenario"):
        assert token not in source


def test_forge_and_sly_execute_in_v111(sample: dict[str, Any]) -> None:
    checks = sample["verification"]["checks"]
    forge = checks["Regent"]["forge"]
    assert forge["game_version"] == "v0.111.0"
    assert forge["forge_amount"] == 8
    assert forge["generated_blade"]["id"] == "SOVEREIGN_BLADE"
    assert forge["generated_blade"]["base_damage"] == 18
    assert forge["target_hp_before"] - forge["target_hp_after"] == 18
    assert (forge["energy_before"], forge["energy_after_forge"], forge["energy_after_blade"]) == (3, 2, 0)
    sly = checks["Silent"]["sly"]
    assert sly["game_version"] == "v0.111.0"
    assert sly["executed"] and not sly["compatibility_flag_only"]
    assert sly["discarded_card"]["base_cost"] == 2
    assert sly["before"]["energy"] == sly["after"]["energy"] == 3
    assert any(p["name"] == "SNEAKY" for p in sly["after"]["powers"])
    assert not any(p["name"] == "SNEAKY" for p in sly["end_turn_control"]["powers"])
    assert sample["verification"]["mechanism_names"]["sly"]["zhs"] == "奇巧"
    assert sample["verification"]["mechanism_names"]["forge"]["zhs"] == "铸造"


def test_schema_and_production_sources(sample: dict[str, Any]) -> None:
    assert set(sample) == {"records", "inventory", "differences", "verification"}
    assert len(sample["records"]) == 5
    json.dumps(sample, ensure_ascii=False, allow_nan=False)
    for record in sample["records"]:
        assert record["category"] == "character_basics"
        assert len(record["qa"]) >= 2 and len(record["exam"]) >= 1
        assert record["metadata"]["game_version"] == "v0.111.0"
        prose = record["text"] + json.dumps([record["qa"], record["exam"]], ensure_ascii=False)
        assert "源码" not in prose and "BODYGUARD" not in prose and "FALLING_STAR" not in prose
        for source in record["metadata"]["sources"]:
            lines = (module.ROOT / source["path"]).read_text().splitlines()
            selected = lines[source["start_line"] - 1:source["end_line"]]
            assert selected and all("//" not in line for line in selected)
            assert "#[test]" not in "\n".join(selected) and "/tests/" not in source["path"]
