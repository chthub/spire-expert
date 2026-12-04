"""当前幕身份与已公开首领的定位单测；显式跳过 Neow，不代表正常整局。"""
from __future__ import annotations

import json
from copy import deepcopy

import pytest

from sim.descriptions import Descriptions
from sim.env import SpireEnv
from sim.render_audit import capture_fallbacks
from sim.visible_context import visible_context


class ContextGuard:
    """只允许幕身份所需的三个接口，其他方法一律拒绝。"""

    def __init__(self, rm, **overrides):
        self._rm = rm
        self._overrides = overrides
        self.reads = []

    def __getattr__(self, name):
        assert name in {"act_index", "act1", "full_map"}, f"读取了非必要或未来接口：{name}"
        self.reads.append(name)
        return self._overrides[name] if name in self._overrides else getattr(self._rm, name)


@pytest.mark.parametrize("seed,act_id,zh,en,boss_id", [
    (0, "OVERGROWTH", "密林", "Overgrowth", "VANTOM_BOSS"),
    (1, "OVERGROWTH", "密林", "Overgrowth", "THE_KIN_BOSS"),
    (12, "OVERGROWTH", "密林", "Overgrowth", "CEREMONIAL_BEAST_BOSS"),
    (13, "UNDERDOCKS", "暗港", "Underdocks", "LAGAVULIN_MATRIARCH_BOSS"),
    (5, "UNDERDOCKS", "暗港", "Underdocks", "SOUL_FYSH_BOSS"),
    (6, "UNDERDOCKS", "暗港", "Underdocks", "WATERFALL_GIANT_BOSS"),
])
@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_first_act_variants_use_actual_seeded_boss(seed, act_id, zh, en, boss_id, lang):
    env = SpireEnv().reset(seed, neow_start=False)
    raw_boss = env.rm.full_map()["boss"]
    env.rm = ContextGuard(env.rm)
    descriptions = Descriptions(lang)
    result = visible_context(env, descriptions)
    assert result["act_number"] == 1 and result["act_id"] == act_id
    assert result["act_name"] == (zh if lang == "zhs" else en)
    assert "warnings" not in result
    assert result["bosses"] == [{"id": boss_id, "name": descriptions.name("encounters", boss_id),
                                  "position": {"col": raw_boss["col"], "row": raw_boss["row"]},
                                  "slot": "boss", "verified": True}]
    json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize("act,act_id,zh,en", [(2, "HIVE", "巢穴", "Hive"), (3, "GLORY", "荣耀", "Glory")])
@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_later_acts_use_current_identity_not_first_act(act, act_id, zh, en, lang):
    env = SpireEnv().reset(5, neow_start=False)
    env.rm.debug_place_on_map(act, 3, 0, [], 0, 0)
    boss = env.rm.full_map()["boss"]
    env.rm = ContextGuard(env.rm)
    result = visible_context(env, Descriptions(lang))
    assert result["act_number"] == act and result["act_id"] == act_id
    assert result["act_name"] == (zh if lang == "zhs" else en)
    assert "act1" not in env.rm.reads
    assert result["bosses"][0]["id"] == boss["id"]
    assert result["bosses"][0]["verified"] and "warnings" not in result


def test_final_act_double_boss_uses_both_current_map_identities():
    env = SpireEnv().reset(0, ascension=10, neow_start=False)
    env.rm.debug_place_on_map(3, 3, 0, [], 0, 0)
    current_map = env.rm.full_map()
    env.rm = ContextGuard(env.rm)
    result = visible_context(env, Descriptions())
    assert [boss["slot"] for boss in result["bosses"]] == ["boss", "second_boss"]
    assert [boss["id"] for boss in result["bosses"]] == [current_map[key]["id"] for key in ("boss", "second_boss")]
    assert "warnings" not in result


@pytest.mark.parametrize("setup", ["map", "combat", "event", "rest", "reward", "boss_relic", "shop"])
def test_phase_does_not_change_known_act_or_boss(setup):
    env = SpireEnv().reset(5, neow_start=False)
    expected = visible_context(env, Descriptions())
    if setup == "combat":
        env.step(env.legal_actions()[0])
        assert env.in_combat
    elif setup == "event":
        env.rm.debug_enter_event("AbyssalBaths")
    elif setup == "rest":
        env.rm.debug_enter_rest_site()
    elif setup == "reward":
        env.rm.debug_open_card_offer(["Bash"])
    elif setup == "boss_relic":
        env.rm.debug_open_boss_relic(["Anchor", "BurningBlood"])
    elif setup == "shop":
        env.rm.debug_open_shop({"cards": [], "relics": [], "potions": [], "removal_cost": 75, "removal_used": False})
    env.rm = ContextGuard(env.rm)
    assert visible_context(env, Descriptions()) == expected


def test_visible_context_is_readonly_and_never_reads_oracles():
    env = SpireEnv().reset(6, neow_start=False)
    rm = env.rm
    original_map, counters = rm.full_map(), rm.rng_counters()
    original_state = (rm.phase(), rm.current_hp, rm.gold, rm.master_deck_detailed())
    guarded_map = deepcopy(original_map)
    env.rm = ContextGuard(rm, full_map=lambda: guarded_map)
    first = visible_context(env, Descriptions())
    assert first == visible_context(env, Descriptions())
    assert guarded_map == original_map == rm.full_map()
    assert counters == rm.rng_counters()
    assert original_state == (rm.phase(), rm.current_hp, rm.gold, rm.master_deck_detailed())
    assert set(env.rm.reads) <= {"act_index", "act1", "full_map"}


@pytest.mark.parametrize("node", [None, {"col": 3, "row": 16, "kind": "Vantom"},
                                  {"col": 3, "row": 16, "id": "UNKNOWN_BOSS", "kind": "Vantom"}])
def test_missing_boss_identity_is_not_guessed_from_kind_or_pool(node):
    env = SpireEnv().reset(5, neow_start=False)
    raw_map = env.rm.full_map()
    raw_map["boss"] = node
    env.rm = ContextGuard(env.rm, full_map=lambda: raw_map)
    with capture_fallbacks() as audit:
        result = visible_context(env, Descriptions())
    assert audit and "warnings" not in result
    assert all(not boss["verified"] and boss["id"] is None for boss in result["bosses"])
    assert "Vantom" not in json.dumps(result)
    assert "墨影幻灵" not in json.dumps(result, ensure_ascii=False)


def test_missing_map_retains_act_name_but_does_not_recover_boss_from_future_data():
    env = SpireEnv().reset(5, neow_start=False)
    env.rm = ContextGuard(env.rm, full_map=lambda: None)
    with capture_fallbacks() as audit:
        result = visible_context(env, Descriptions())
    assert result["act_name"] == "暗港" and result["bosses"] == [] and "warnings" not in result
    assert [row["category"] for row in audit] == ["act_map"]


def test_known_boss_from_wrong_act_is_not_silently_accepted():
    env = SpireEnv().reset(5, neow_start=False)
    raw_map = env.rm.full_map()
    raw_map["boss"]["id"] = "VANTOM_BOSS"
    env.rm = ContextGuard(env.rm, full_map=lambda: raw_map)
    with capture_fallbacks() as audit:
        result = visible_context(env, Descriptions())
    assert result["bosses"][0]["verified"] is False and "warnings" not in result
    assert result["bosses"][0]["name"] == "首领身份未知"
    assert [row["category"] for row in audit] == ["boss_identity"]


def test_boss_encounter_names_use_shared_aliases():
    env = SpireEnv().reset(5, neow_start=False)
    descriptions = Descriptions(names={"SOUL_FYSH_BOSS": "甲首领", "UNDERDOCKS": "甲地图"})
    result = visible_context(env, descriptions)
    assert result["bosses"][0]["name"] == "甲首领"
    assert result["act_name"] == "甲地图"


def test_unknown_act_does_not_default_to_first_act():
    env = SpireEnv().reset(5, neow_start=False)
    env.rm = ContextGuard(env.rm, act_index=4, full_map=lambda: None)
    with capture_fallbacks() as audit:
        result = visible_context(env, Descriptions())
    assert result["act_id"] is None and result["act_name"] == "地图名称未知"
    assert "act1" not in env.rm.reads and "warnings" not in result
    assert {row["category"] for row in audit} == {"act_name", "act_map"}
    assert all(word not in json.dumps(result, ensure_ascii=False) for word in ("未核验", "未校验", "尚未", "unverified"))


def test_before_reset_raises_clear_error():
    with pytest.raises(RuntimeError, match="尚未 reset"):
        visible_context(SpireEnv(), Descriptions())


@pytest.mark.parametrize("phase", ["treasure", "run_over", "combat", "event"])
def test_context_does_not_inspect_phase_or_require_legal_actions(phase):
    env = SpireEnv().reset(6, neow_start=False)
    expected = visible_context(env, Descriptions())
    # phase 即使存在也不许读取；局面身份不依赖动作／屏幕是否仍在运行。
    env.rm = ContextGuard(env.rm, phase=lambda: phase)
    assert visible_context(env, Descriptions()) == expected
    assert "phase" not in env.rm.reads
