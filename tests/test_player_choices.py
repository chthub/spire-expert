"""公开动作菜单、合法阶段和实际结算。"""

import pytest
import sts2_rs

from sim.actions import execute_action, plan_menu, prepare_actions
from sim.env import GAME_VERSION, CombatTeacher, SpireEnv, Teacher

LAYOUTS = ["full", "brief", "compact"]


def potion_action(kind, slot=0):
    return {"action": kind, "potion_slot": slot}


def staged_fight(mode="agent", potions=None):
    env = SpireEnv().reset(47, mode=mode, neow_start=False)
    combat = sts2_rs.build_scenario_state(
        seed=47, character="Ironclad", deck=["STRIKE_IRONCLAD"] * 6,
        encounter="NIBBITS_NORMAL", hp=80, max_hp=80, relics=[],
        potions=potions or ["FIRE_POTION"], game_version=GAME_VERSION,
    )
    env.rm.debug_enter_combat(combat, "monster")
    return env


def enemy_hp(env):
    return [enemy["hp"] for enemy in sts2_rs.state_to_dict(env.combat_state())["encounter"]]


def test_fire_potion_targets_both_enemies_and_keeps_null_compatibility():
    env = staged_fight()
    actions = [a for a in env.legal_actions() if a["action"] == "drink_potion"]
    assert [a["target_index"] for a in actions] == [0, 1]
    before = enemy_hp(env)
    for i, action in enumerate(actions):
        branch = env.clone()
        assert branch.step(action) == "advanced"
        after = enemy_hp(branch)
        assert before[i] - after[i] == 20
        assert after[1 - i] == before[1 - i]
        assert not branch.rm.potions()
    assert env.step({**actions[0], "target_index": 15}) == "invalid_target"
    assert enemy_hp(env) == before and env.rm.potions()
    assert env.step({**actions[0], "target_index": None}) == "advanced"
    assert enemy_hp(env) == [before[0] - 20, before[1]]


def test_search_visits_target_actions_and_parity_keeps_legacy_search():
    for mode, targets in [("agent", {0, 1}), ("parity", {None})]:
        env = staged_fight(mode)
        rows = env.mcts(sims=120)
        assert {r["action"]["target_index"] for r in rows if r["action"]["action"] == "drink_potion"} == targets
        # 根并行同样遵守动作协议；老师从未把丢弃当成搜索候选。
        picked = env.rm.mcts_pick_action(sims=120, threads=2)
        assert picked in env.legal_actions()
        action = CombatTeacher(sims=120).step(env)["action"]
        assert action["action"] != "discard_potion"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_drink_outside_combat_and_compact_plan_keep_side_actions(layout):
    env = SpireEnv().reset(47, mode="agent")
    env.rm.set_player(hp=30)
    env.rm.debug_set_potion_state(["BLOOD_POTION", "FRUIT_JUICE"])
    menu = prepare_actions(env, map_layout=layout)
    use_blood = potion_action("use_potion")
    label = menu.labels[menu.actions.index(use_blood)]
    assert label == ("用鲜血药水" if layout == "compact" else "使用药水 鲜血药水")
    assert env.step(use_blood) == "advanced"
    assert env.phase == "event" and env.rm.current_hp == 46
    assert env.step(use_blood) == "advanced"
    assert env.rm.current_hp == 51 and env.rm.max_hp == 85
    assert use_blood not in env.legal_actions()
    env = SpireEnv().reset(47, mode="agent", neow_start=False)
    env.rm.debug_place_on_map(1, 3, 0, [], 0, 0)
    env.rm.debug_set_potion_state(["BLOOD_POTION"])
    menu = prepare_actions(env, map_layout="compact")
    assert use_blood in plan_menu(menu, "制定本幕计划路线", None).actions


def test_potion_phase_and_event_locks():
    use = potion_action("use_potion")
    discard = potion_action("discard_potion")
    for mode in ("agent", "parity"):
        env = SpireEnv().reset(47, mode=mode)
        env.rm.debug_set_potion_state(["FAIRY_IN_A_BOTTLE", "FIRE_POTION"])
        assert use not in env.legal_actions() and env.step(use) == "invalid_for_phase"
        assert (discard in env.legal_actions()) == (mode == "agent")
    env = staged_fight(potions=["BLOOD_POTION"])
    assert use not in env.legal_actions() and env.step(use) == "invalid_for_phase"
    assert env.step(discard) == "advanced" and not env.rm.potions()
    for event in ("RANWID_THE_ELDER", "STONE_OF_ALL_TIME", "THE_FUTURE_OF_POTIONS"):
        env = SpireEnv().reset(47, mode="agent", neow_start=False)
        env.rm.debug_set_potion_state(["BLOOD_POTION"])
        env.rm.debug_enter_event(event)
        assert not any(a in env.legal_actions() for a in (use, discard))
        assert env.step(use) == env.step(discard) == "invalid_for_phase"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_full_shop_discard_then_purchase(layout):
    env = SpireEnv().reset(47, ascension=4, mode="agent", neow_start=False)
    env.rm.set_player(gold=100)
    env.rm.debug_set_potion_state(["BLOCK_POTION", "FOUL_POTION"])
    env.rm.debug_open_shop({"cards": [], "relics": [], "potions": [
        {"id": "FirePotion", "price": 40, "available": True}],
        "removal_cost": 75, "removal_used": True})
    buy = {"action": "shop_buy_potion", "idx": 0}
    discard = potion_action("discard_potion")
    menu = prepare_actions(env, map_layout=layout)
    assert buy not in menu.actions
    assert menu.labels[menu.actions.index(discard)] == ("弃格挡药水" if layout == "compact" else "丢弃药水 格挡药水")
    # 老师的评分界面过滤补充动作，价格不变。
    Teacher(sims=10).agent.evaluate(env.rm)
    execute_action(env, discard)
    assert env.rm.gold == 100 and buy in env.legal_actions()
    execute_action(env, buy)
    assert env.rm.gold == 60 and len(env.rm.potions()) == 2
    use_foul = next(a for a in env.legal_actions() if a["action"] == "use_potion")
    execute_action(env, use_foul)
    assert env.rm.gold == 160 and env.phase == "shop"


def enter_chest(seed, **kwargs):
    env = SpireEnv().reset(seed, neow_start=False, **kwargs)
    rows = env.rm.full_map()["rows"]
    for row in rows:
        for parent in row:
            for child in parent["children"]:
                col, target_row = child["col"], child["row"]
                if target_row < len(rows) and any(n["col"] == col and n["type"] == "Treasure" for n in rows[target_row]):
                    env.rm.debug_place_on_map(1, parent["col"], parent["row"], [], parent["row"], parent["row"])
                    gold = env.rm.gold
                    execute_action(env, {"action": "move", "col": col})
                    assert 42 <= env.rm.gold - gold <= 52
                    return env
    pytest.fail("未找到宝箱")


def test_skip_chest_preserves_gold_and_does_not_trigger_pickup():
    for seed in range(20, 160):
        env = enter_chest(seed, mode="agent")
        if env.rm.treasure_relic() == "Strawberry":
            break
    else:
        pytest.fail("未抽到草莓")
    before = env.summary()
    for layout in LAYOUTS:
        menu = prepare_actions(env, map_layout=layout)
        assert menu.labels == ("拿取【草莓】", "放弃【草莓】")
        assert "草莓" in menu.prompt()
    skip = env.clone()
    execute_action(skip, {"action": "skip_relic"})
    take = env.clone()
    assert Teacher(sims=10).step(take)["action"] == {"action": "pick_relic_reward"}
    assert take.rm.max_hp == before["max_hp"] + 7
    assert take.rm.gold == skip.rm.gold == before["gold"]
    assert skip.rm.max_hp == before["max_hp"] and not any(r.endswith(".STRAWBERRY") for r in skip.rm.relics())
    assert skip.phase == take.phase == "map_choice"
    old = enter_chest(seed, mode="agent", player_choices=False)
    assert old.summary() == take.summary() and old.rm.relics() == take.rm.relics()
