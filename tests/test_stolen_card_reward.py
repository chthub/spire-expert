"""U33：原生战斗结算、三种公开布局与老师兼容性。"""

import hashlib
import json
from collections import Counter

import pytest
import sts2_rs

from datagen.knowledge.hidden_rules_v1 import (
    HOPPER_VERIFY_SEED,
    HopperCard,
    hopper_fixture,
)
from sim.actions import (
    execute_action,
    parse_decision,
    prepare_actions,
    resolve_decision,
)
from sim.env import CombatTeacher, SpireEnv, Teacher

RECLAIM = {"action": "reclaim_stolen_card"}
SKIP = {"action": "skip_stolen_card"}
SKIP_REGULAR = {"action": "pick_card_reward", "idx": None}
END_TURN = {"action": "end_turn"}


def hopper_run(**kwargs):
    seed = HOPPER_VERIFY_SEED
    env = SpireEnv().reset(seed, mode="agent", neow_start=False, player_choices=False, **kwargs)
    cards = (
        HopperCard("BATTLE_TRANCE", upgraded=True),
        HopperCard("STRIKE_IRONCLAD", pile="手牌"),
        *(HopperCard("STRIKE_IRONCLAD") for _ in range(4)),
    )
    assert env.rm.debug_set_master_deck([
        {"id": cards[0].id, "upgraded": True, "enchantment": "SWIFT", "enchantment_amount": 1},
        *(c.id for c in cards[1:]),
    ]) == []
    env.rm.debug_enter_combat(hopper_fixture(seed, 0, cards, hp=1), "monster")
    return env


def deck(env):
    return list(zip(env.rm.master_deck_detailed(), env.rm.master_deck_enchantments(), strict=True))


def strike(env):
    execute_action(env, next(a for a in env.legal_actions()
                             if a["action"] == "play_card" and a.get("target_index") == 0))


@pytest.mark.parametrize("layout", ["full", "brief", "compact"])
@pytest.mark.parametrize("choice", [RECLAIM, SKIP])
def test_stolen_card_can_be_claimed_or_skipped_from_the_menu(layout, choice):
    env = hopper_run(interactive_stolen_card_reward=True)
    before, gold = deck(env), env.rm.gold
    execute_action(env, END_TURN)
    assert deck(env) == before[1:]
    strike(env)
    assert env.phase == "card_reward"
    assert env.rm.gold > gold  # 金币先结算，普通卡牌奖励在专属牌奖后。
    assert env.legal_actions() == [RECLAIM, SKIP]
    assert deck(env) == before[1:]
    assert env.rm.stolen_card_reward() == ("BattleTrance", True, ("SWIFT", 1))
    assert env.step(SKIP_REGULAR) == "invalid_for_phase"
    reward_cards = env.rm.card_reward_option_ids()
    rng = env.rm.rng_counters()

    menu = prepare_actions(env, map_layout=layout)
    prompt = menu.prompt()
    assert "取回你被偷走的牌。" in prompt
    assert "战斗专注" in prompt
    assert "迅速" in prompt
    assert "这张牌不再回到牌组" in prompt
    number = menu.actions.index(choice) + 1
    decision = parse_decision(json.dumps({"动作": number}, ensure_ascii=False), menu)
    branch = env.clone()
    action = resolve_decision(branch, menu, decision)
    assert action == choice
    execute_action(branch, action)
    expected = before if choice == RECLAIM else before[1:]
    assert Counter(deck(branch)) == Counter(expected)
    if choice == RECLAIM:
        assert deck(branch)[-1] == before[0]  # 取回原实例，追加到牌组末尾。
    assert env.legal_actions() == [RECLAIM, SKIP]  # 克隆的结算不会改变原局面。
    assert SKIP_REGULAR in branch.legal_actions()
    assert branch.rm.card_reward_option_ids() == reward_cards
    assert branch.rm.rng_counters() == rng
    assert branch.rm.stolen_card_reward() is None
    assert branch.step(choice) == "invalid_for_phase"
    execute_action(branch, SKIP_REGULAR)
    assert branch.phase == "map_choice"
    assert Counter(deck(branch)) == Counter(expected)


@pytest.mark.parametrize("escape", [True, False])
def test_stolen_card_choice_requires_a_killed_thief_holding_a_card(escape):
    env = hopper_run(interactive_stolen_card_reward=True)
    before = deck(env)
    if escape:
        for _ in range(5):
            execute_action(env, END_TURN)
    else:
        strike(env)  # 首次偷牌前击杀，不产生专属奖励。
    assert deck(env) == (before[1:] if escape else before)
    assert env.rm.stolen_card_reward() is None
    assert SKIP_REGULAR in env.legal_actions()
    assert RECLAIM not in env.legal_actions()
    assert SKIP not in env.legal_actions()


def test_potion_swap_is_resolved_before_the_stolen_card_reward():
    env = hopper_run(interactive_stolen_card_reward=True, interactive_potion_swap=True)
    execute_action(env, END_TURN)
    strike(env)
    env.rm.debug_set_potion_state(["FIRE_POTION"] * 3, ["BLOCK_POTION"])
    assert env.rm.stolen_card_reward() is None
    assert env.step(RECLAIM) == "invalid_for_phase"
    assert all(a["action"] == "potion_swap" for a in env.legal_actions())
    execute_action(env, {"action": "potion_swap", "discard_slot": None})
    assert env.legal_actions() == [RECLAIM, SKIP]


def test_default_claims_stolen_card_without_a_decision():
    env = hopper_run()
    before = deck(env)
    execute_action(env, END_TURN)
    strike(env)
    assert deck(env) == before[1:] + before[:1]
    assert SKIP_REGULAR in env.legal_actions()
    assert RECLAIM not in env.legal_actions()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fingerprint(env):
    rm, phase = env.rm, env.phase
    state = {
        "summary": env.summary(), "actions": env.legal_actions(), "room": rm.current_room(), "coord": rm.map_coord(),
        "relics": rm.relics(), "potions": rm.potions(), "deck": rm.master_deck_detailed(),
        "enchants": rm.master_deck_enchantments(), "rarity_offset": rm.card_rarity_offset,
    }
    if phase == "combat":
        combat = sts2_rs.state_to_dict(env.combat_state())
        combat["deck"]["draw_pile"] = sorted(combat["deck"].get("draw_pile", []), key=digest)
        state["combat"] = {k: v for k, v in combat.items() if k not in ("rng", "rng_counters")}
    if phase == "card_reward":
        state["rewards"] = {
            "bundles": rm.card_reward_bundles(), "relics": rm.relic_reward_ids(), "cards": rm.card_reward_option_ids(),
            "upgrades": rm.card_reward_option_upgraded(), "enchants": rm.card_reward_option_enchantments(),
        }
    if phase == "shop":
        state["shop"] = rm.shop_inventory()
    if phase == "event":
        state["event"] = (rm.current_event_name(), rm.event_option_infos())
    return digest(state)


# 进阶 0，诚实战斗搜索 200／首领 400。
# 六局均实际被偷牌，其中五局击杀并取回，一局放逃。
# 铁甲战士种子 23 的指纹含变形灵林谷第二次变化的原牌候选。
@pytest.mark.parametrize(("character", "seed", "steps", "expected"), [
    ("Defect", 21, 715, "aad58b9ed85d3d1a51e9cdf6978307e494f40c4bf810a5701492fd97df992c41"),
    ("Ironclad", 21, 567, "ecdacf085762b82056b8e2a9856242ee3dcb80668b90f1288ccda7725741d3c7"),
    # 熵的修复改变了第 102 步有无色药水时的出牌；仍在第 537 步结束。
    ("Ironclad", 23, 537, "014c1a480f4bc26e39519268f02437a937ae7282e99ff30965f3c6766f0321f9"),
    ("Necrobinder", 27, 683, "d4abb3415ed88fe06021e3b49f8e7029fdee86eb81d5b4f0cf529bab02fe5398"),
    ("Regent", 24, 484, "c2c6829049b7f68d8d8c254143ff77b59e589bfadbfab499143767873523b684"),
    ("Silent", 28, 1006, "90e4374ecf52a1cb621021dcad0ff859566734d638c2e70c24eef03196cda2ca"),
])
def test_ppo_default_full_run_trajectory(character, seed, steps, expected, monkeypatch):
    monkeypatch.setenv("STS2_RUNAI_HONEST", "belief")
    monkeypatch.delenv("STS2_RUNAI_MCTS_OVERRIDES", raising=False)
    env = SpireEnv().reset(seed, character, mode="agent", player_choices=False)
    teacher = Teacher(seed=0, sims=200, boss_sims=400)
    combat = CombatTeacher(seed=0, sims=200, boss_sims=400)
    fingerprint(env)  # 事件在老师决策前已载入，与基线相同。
    track = []
    for _ in range(steps):
        record = (combat if env.in_combat else teacher).step(env)
        assert record is not None and record.get("action") is not None
        track.append((record["action"], fingerprint(env)))
    assert env.is_over
    assert digest(track) == expected
