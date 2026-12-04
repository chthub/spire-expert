"""U44：用真实战斗结算检查自选奖励与三种观察布局。"""
import io
import json
import os
from pathlib import Path

import pytest
import sts2_rs

from datagen.knowledge.hidden_rules_v1 import (
    HOPPER_VERIFY_SEED,
    HopperCard,
    hopper_fixture,
)
from eval.compact_conversation import (
    CompactRoomConversation,
    reconstruct_compact,
    reward_option_key,
)
from eval.run_game import run_game
from sim.actions import prepare_actions
from sim.compact_view import parse_compact_text
from sim.descriptions import Descriptions
from sim.env import SpireEnv, Teacher
from sim.json_samples import finish_neow
from sim.reward_menu import COMPACT_REWARD_TITLES, REWARD_VERBS
from sim.strategic import _canonical
from strategic_prompt import USER_INPUT_HEADER


def fight(room="monster", *, seed=HOPPER_VERIFY_SEED, full=False, stolen=False, two=False,
          mode="agent", player_choices: bool | None = True, neow_start=False):
    env = SpireEnv().reset(seed, neow_start=neow_start, mode=mode, player_choices=player_choices)
    if neow_start:
        finish_neow(env)
        env.step(next(a for a in env.legal_actions() if a["action"] == "move"))
    env.enable_compact_battle_summary()
    cards = [HopperCard("BATTLE_TRANCE", upgraded=True), HopperCard("STRIKE_IRONCLAD", pile="手牌"),
             *(HopperCard("STRIKE_IRONCLAD") for _ in range(4))]
    env.rm.debug_set_master_deck([{"id": c.id, "upgraded": c.upgraded} for c in cards])
    env.rm.force_add_relic("WHITE_BEAST_STATUE")
    if two:
        env.rm.force_add_relic("PRAYER_WHEEL")
    combat = hopper_fixture(seed, 0, tuple(cards), hp=1)
    if full:
        raw = sts2_rs.state_to_dict(combat)
        raw["player"]["potions"] = ["FIRE_POTION", "BLOCK_POTION", "STRENGTH_POTION"][:env.rm.max_potion_slots()]
        combat = sts2_rs.state_from_dict(raw)
    env.rm.debug_enter_combat(combat, room)
    if stolen:
        env.step({"action": "end_turn"})
    gold = env.rm.gold
    action = next(a for a in env.legal_actions() if a["action"] == "play_card" and a.get("target_index") == 0)
    env.step(action)
    assert env.rm.gold > gold
    return env


def select(env, kind, *, skip=False, idx=None, nth=0):
    slot = [r["slot"] for r in env.rm.reward_menu() if r["kind"] == kind][nth]
    action = {"action": "skip_reward" if skip else "claim_reward", "slot": slot}
    if not skip:
        action["idx"] = idx
    assert action in env.legal_actions()
    env.step(action)


@pytest.mark.parametrize("layout", ["full", "brief", "compact"])
def test_rewards_render_and_drop_without_taking_a_belt_slot(layout):
    env = fight()
    menu = prepare_actions(env, map_layout=layout)
    assert {r["kind"] for r in env.rm.reward_menu()} == {"potion", "cards"}
    if layout == "compact":
        rewards = env.rm.reward_menu()
        names = Descriptions("zhs")
        potion = names.name("potions", rewards[0]["id"])
        card = names.name("cards", rewards[1]["cards"][0]["id"])
        assert {f"领取 {potion}", f"跳过 {potion}", f"选 {card}", "跳过这组卡牌", "离开（放弃剩余奖励）"} <= set(menu.labels)
    else:
        assert {"领取奖励1", "放弃奖励1", "领取奖励2第1张", "离开（放弃剩余奖励）"} <= set(menu.labels)
    assert "自选奖励" in menu.prompt()
    select(env, "potion", skip=True)
    assert not env.rm.potions()
    select(env, "cards", skip=True)
    assert env.rm.reward_menu() == []
    env.step({"action": "leave_rewards"})
    assert env.phase == "map_choice"


def test_full_belt_keeps_reward_until_a_slot_is_freed():
    env = fight(full=True, neow_start=True)
    potions = env.rm.potions()
    reward = next(r for r in env.rm.reward_menu() if r["kind"] == "potion")
    assert {"action": "claim_reward", "slot": reward["slot"], "idx": None} not in env.legal_actions()
    menu = prepare_actions(env, map_layout="compact")
    assert "药水栏已满" in menu.prompt()
    env.step(next(a for a in menu.actions if a["action"] == "discard_potion"))
    menu = prepare_actions(env, map_layout="compact")
    assert not any(a["action"] == "discard_potion" for a in menu.actions)
    select(env, "potion")
    assert len(env.rm.potions()) == len(potions)
    assert reward["id"] in env.rm.potions()
    menu = prepare_actions(env, map_layout="compact")
    assert menu.snapshot["当前决策"]["标题"] == "卡牌奖励（三选一）"
    assert menu.actions[-1]["action"] == "skip_reward" and menu.labels[-1] == "跳过"
    assert not any(a["action"] == "discard_potion" for a in menu.actions)
    assert any(a["action"] == "discard_potion" for a in env.legal_actions())
    env.step({"action": "leave_rewards"})
    assert any(a["action"] == "discard_potion" for a in prepare_actions(env, map_layout="compact").actions)


def test_compact_empty_rewards_auto_leave_even_with_auto_single_disabled():
    env = fight(full=True, neow_start=True)
    select(env, "potion", skip=True)
    select(env, "cards", skip=True)
    menu = prepare_actions(env, map_layout="compact")
    assert menu.actions == ({"action": "leave_rewards"},)
    assert menu.labels == ("离开",)
    assert menu.snapshot["当前决策"]["选项"][-1] == {"动作": 1, "说明": "离开"}

    def unexpected_request(_):
        pytest.fail("没有剩余奖励时不应提问")

    stream = io.StringIO()
    result = run_game(env, unexpected_request, stream, max_steps=1, map_layout="compact", auto_single_action=False)
    assert result["status"] == "max_steps" and result["requests"] == 0 and result["auto_steps"] == 1
    assert env.phase == "map_choice"
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [row["说明"] for row in rows if row["类型"] == "自动执行"] == ["离开"]


@pytest.mark.parametrize("take", [True, False])
def test_elite_order_and_relic_can_be_declined(take):
    env = fight("elite")
    other = env.clone()
    assert env.rm.rng_counters() == other.rm.rng_counters()
    relic = next(r["id"] for r in env.rm.reward_menu() if r["kind"] == "relic")
    if take:
        select(env, "relic")
        select(env, "cards", idx=0)
        select(other, "cards", idx=0)
        select(other, "relic")
    else:
        select(env, "relic", skip=True)
        select(other, "cards", skip=True)
        select(other, "relic", skip=True)
    for run in (env, other):
        assert (f"RELIC.{_canonical(relic)}" in run.rm.relics()) is take
        run.step({"action": "leave_rewards"})
        assert run.phase == "map_choice"


@pytest.mark.parametrize("skip", [False, True])
def test_stolen_instance_and_two_independent_card_groups(skip):
    env = fight(stolen=True, two=True)
    assert [r["kind"] for r in env.rm.reward_menu()].count("cards") == 2
    menu = prepare_actions(env, map_layout="compact")
    assert all(f"第{group}组 选 " in menu.prompt() for group in (1, 2, 3))
    assert all("动作" in row for row in menu.snapshot["当前决策"]["选项"])
    before = env.rm.master_deck_detailed()
    select(env, "special", skip=skip)
    after = env.rm.master_deck_detailed()
    assert len(after) - len(before) == int(not skip)
    if not skip:
        assert after[-1][1]
    select(env, "cards", idx=0, nth=1)
    select(env, "cards", skip=True)
    assert len(env.rm.master_deck_detailed()) - len(after) == 1
    env.step({"action": "leave_rewards"})
    assert env.phase == "map_choice"


def test_egg_updates_open_cards_without_rerolling():
    env = fight("elite", seed=48002)
    early = env.clone()
    rewards_before = env.rm.reward_menu()
    cards = next(row for row in rewards_before if row["kind"] == "cards")
    assert next(row for row in rewards_before if row["kind"] == "relic")["id"] == "ToxicEgg"
    assert not cards["cards"][0]["upgraded"]
    rng = env.rm.rng_counters()
    select(env, "relic")
    revised = next(row for row in env.rm.reward_menu() if row["kind"] == "cards")
    assert [x["id"] for x in revised["cards"]] == [x["id"] for x in cards["cards"]]
    assert revised["cards"][0]["upgraded"] and env.rm.rng_counters() == rng
    select(env, "cards", idx=0)
    select(early, "cards", idx=0)
    select(early, "relic")
    assert env.rm.master_deck_detailed()[-1][1]
    assert not early.rm.master_deck_detailed()[-1][1]


def test_open_deck_pick_preempts_reward_menu_and_then_resumes():
    env = fight("elite")
    remaining = env.rm.reward_menu()
    env.rm.debug_queue_deck_removals(1)
    assert env.rm.reward_menu() is None
    assert env.rm.take_action({"action": "leave_rewards"}) == "invalid_for_phase"
    env.step(next(a for a in env.legal_actions() if a["action"] == "remove_deck_card"))
    assert env.rm.reward_menu() == remaining


def test_same_room_followup_only_shows_changes():
    env = fight()
    first = prepare_actions(env, map_layout="compact")
    assert "回合" in first.snapshot["当前房间"]
    conversation = CompactRoomConversation(lambda _: 1, limit=16384, max_output=512)
    messages, _ = conversation.prepare(env._battle_room(), first.full_payload())
    assert all("动作" in row for row in first.snapshot["当前决策"]["选项"])
    assert "奖励1 " not in messages[-1]["content"]
    assert all("）：" in row["说明"] for row in first.snapshot["当前决策"]["选项"] if row["说明"].startswith("选 "))
    conversation.reply('{"理由":"保留药水。","动作":1}')
    select(env, "potion")
    after = prepare_actions(env, map_layout="compact")
    messages, metadata = conversation.prepare(env._battle_room(), after.full_payload())
    assert metadata["room_round"] == 2 and reconstruct_compact(messages) == after.full_payload()
    followup = messages[-1]["content"]
    assert "局面更新" in followup and "奖励1 稳定血清" not in followup
    assert "当前决策: 卡牌奖励（三选一）" in followup
    assert "- 1: 选 " in followup and "- 4: 跳过" in followup
    assert "奖励2" not in followup and "离开" not in followup and "）：" not in followup
    assert "玩家" in followup and "当前房间" not in followup


@pytest.mark.parametrize("kind,title", [("potion", "药水奖励"), ("relic", "遗物奖励")])
def test_compact_single_item_uses_named_claim_and_skip(kind, title):
    env = fight("elite")
    for item in env.rm.reward_menu():
        if item["kind"] != kind:
            env.step({"action": "skip_reward", "slot": item["slot"]})
    item, = env.rm.reward_menu()
    name = Descriptions("zhs").name("potions" if kind == "potion" else "relics", item["id"])
    menu = prepare_actions(env, map_layout="compact")
    assert menu.snapshot["当前决策"]["标题"] == title
    assert menu.labels == (f"领取 {name}", f"跳过 {name}")
    assert f"- 1: 领取 {name}：" in menu.prompt()
    assert f"- 2: 跳过 {name}" in menu.prompt().splitlines()[-1].strip()
    assert "奖励1" not in menu.prompt() and "放弃剩余奖励" not in menu.prompt()


def test_compact_single_potion_full_belt_can_discard_or_skip():
    env = fight(full=True)
    select(env, "cards", skip=True)
    blocked = prepare_actions(env, map_layout="compact")
    assert blocked.snapshot["当前决策"]["标题"] == "药水奖励"
    assert "药水栏已满；腾出空位后可领取）：" in blocked.prompt()
    assert blocked.labels[0].startswith("跳过 ")
    assert all(a["action"] == "discard_potion" for a in blocked.actions[1:])
    env.step(blocked.actions[1])
    available = prepare_actions(env, map_layout="compact")
    assert [a["action"] for a in available.actions] == ["claim_reward", "skip_reward"]


def test_reward_description_changes_and_segment_restart():
    def payload(label):
        return {"公开局面": {"概要": "测试", "当前决策": {"标题": "卡牌奖励（选一）", "选项": [
            {"动作": 1, "说明": label}, {"动作": 2, "说明": "跳过"},
        ]}}}

    conversation = CompactRoomConversation(lambda _: 1, limit=1024, max_output=512, round_limit=3)
    for i, label in enumerate(("选 头槌（1费）：获得效果甲。", "选 头槌（0费）：获得效果乙。"), 1):
        full = payload(label)
        messages, meta = conversation.prepare("room", full)
        assert meta["room_round"] == i and label in messages[-1]["content"]
        assert reconstruct_compact(messages) == full
        conversation.reply('{"动作":1}')
    messages, _ = conversation.prepare("room", full)
    assert label not in messages[-1]["content"] and reconstruct_compact(messages) == full
    conversation.reply('{"动作":1}')
    messages, meta = conversation.prepare("room", full)
    assert meta["context_reset_reason"] == "room_round_limit" and label in messages[-1]["content"]
    assert reconstruct_compact(messages) == full


def test_reward_descriptions_in_seven_actual_conversations():
    path = os.environ.get("STS2_COMPACT_REVIEW_LOG_ROOT")
    if not path:
        pytest.skip("用 STS2_COMPACT_REVIEW_LOG_ROOT 指向七局人工验收日志")
    logs = sorted(Path(path).glob("seed-*/model.jsonl"))
    assert len(logs) == 7
    for log in logs:
        segment = None
        seen = {}
        inspected_pages = 0
        for line in log.read_text().splitlines():
            request = json.loads(line)
            if request["类型"] != "模型输出":
                continue
            if request["conversation_segment"] != segment:
                segment = request["conversation_segment"]
                seen.clear()
            messages = request["messages"]
            snapshot = request["紧凑公开局面"]
            assert reconstruct_compact(messages)["公开局面"] == snapshot
            wire = parse_compact_text(messages[-1]["content"].split(USER_INPUT_HEADER + "\n", 1)[1])
            delta = wire.get("公开局面", wire.get("局面更新", {}))
            page = delta.get("当前决策")
            if not page or page["标题"] not in COMPACT_REWARD_TITLES:
                continue
            inspected_pages += 1
            options = page["选项"]
            assert all("动作" in row for row in options)
            full_options = {row["动作"]: row["说明"] for row in snapshot["当前决策"]["选项"]}
            next_seen = seen.copy()
            for option in options:
                actual = option["说明"]
                expected = full_options[option["动作"]]
                key = reward_option_key(expected)
                if not key.startswith(("选 ", "领取 ", "跳过 ")) or key.startswith("领取 移除"):
                    continue
                if key.startswith("跳过 ") and any(
                    reward_option_key(other) == "领取 " + key.removeprefix("跳过 ") for other in full_options.values()
                ):
                    continue  # 同页领取行已写明此奖励。
                head, sep, description = expected.partition("：")
                assert sep and description.strip(), (log, request["步"], expected)
                if key.startswith("选 "):
                    assert "费" in head, (log, request["步"], expected)
                face = expected.split("组 ", 1)[1] if expected.startswith("第") else expected
                if "：" not in actual:
                    assert seen.get(key) == face, (log, request["步"], actual, expected)
                else:
                    assert actual == expected
                    next_seen[key] = face
            seen = next_seen
        assert inspected_pages > 0


def test_crystal_sphere_rewards_share_one_menu():
    env = SpireEnv().reset(26, mode="agent", neow_start=False, excluded_events=None, player_choices=True)
    env.rm.debug_enter_event("CRYSTAL_SPHERE")
    env.step({"action": "event_choice", "idx": 0})
    assert [row["kind"] for row in env.rm.reward_menu()] == ["potion", "cards"]
    select(env, "cards", idx=0)
    select(env, "potion", skip=True)
    env.step({"action": "leave_rewards"})
    assert env.phase == "map_choice" and not env.rm.potions()


def test_boss_rewards_precede_next_act_and_legacy_does_not_offer_menu():
    env = fight("boss")
    assert env.rm.act_index == 1 and env.rm.reward_menu()
    env.step({"action": "leave_rewards"})
    assert env.rm.reward_menu() is None
    assert env.phase == "boss_relic" or env.rm.act_index > 1
    for mode, choices in (("parity", None), ("parity", True), ("agent", False), ("agent", None)):
        old = fight(mode=mode, player_choices=choices)
        assert old.rm.reward_menu() is None
        assert old.rm.potions()


def test_agent_defaults_allow_ppo_to_drive_an_entire_run(monkeypatch):
    monkeypatch.setenv("STS2_RUNAI_HONEST", "belief")
    env = SpireEnv().reset(20, mode="agent")
    teacher = Teacher(seed=0, sims=8, boss_sims=16)
    rewards_seen = 0
    for _ in range(2000):
        if env.is_over:
            break
        legal = env.legal_actions()
        assert not REWARD_VERBS.keys() & {action["action"] for action in legal}
        rewards_seen += env.phase == "card_reward"
        record = teacher.step(env)
        assert record and record["action"]["action"] not in REWARD_VERBS
    assert rewards_seen and env.is_over


def test_ppo_rejects_opted_in_reward_page_without_mutating_it():
    env = fight()
    teacher = Teacher(seed=0, sims=8)
    rm = env.rm
    assert rm is not None
    before = rm.reward_menu()
    assert before
    for method in (teacher.agent.step, teacher.agent.evaluate, teacher.agent.evaluate_with_actions):
        with pytest.raises(ValueError, match="PPO 老师不能处理自选奖励"):
            method(rm)
        assert rm.reward_menu() == before
