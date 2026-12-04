"""房间对话回放、先古子页改写和真实战斗摘要。"""
import io
import json

import pytest

import eval.run_game as runner
from eval.compact_conversation import CompactRoomConversation, reconstruct_compact
from eval.llm_client import ModelReply
from sim.actions import prepare_actions
from sim.compact_battle import battle_summary_fields, summarize_battle
from sim.compact_route_variants import candidate_numbers_for_path
from sim.compact_view import fallback_plan_route, split_plan_line
from sim.descriptions import Descriptions
from sim.env import CombatTeacher, SpireEnv, Teacher
from sim.map_view import public_map_from_env


def test_field_update_removal_room_and_round_limit():
    base = {"公开局面": {"概要": "v0.111.0|铁甲战士", "玩家": "50/80|金币100|药水（0/2）: 无", "计划路线": "尚未制定"},
            "合法动作": [{"动作": 1, "说明": "购买"}]}
    changed = {"公开局面": {**base["公开局面"], "玩家": "50/80|金币5|药水（0/2）: 无",
                         "自动": ["付出 95 金币换取遗物", "获得遗物：红头骨"]}, "本步规则": "选择目标。"}
    chat = CompactRoomConversation(len, 100, 1, round_limit=2)
    first, _ = chat.prepare((1, 2), base)
    chat.reply('{"动作":1}')
    second, meta = chat.prepare((1, 2), changed)
    assert meta["room_round"] == 2 and "50/80|金币5" in second[-1]["content"]
    assert "尚未制定" not in second[-1]["content"] and reconstruct_compact(second) == changed
    assert "  自动: 付出 95 金币换取遗物\n  自动: 获得遗物：红头骨" in second[-1]["content"]
    chat.reply("非法回复")
    repair, meta = chat.prepare((1, 2), changed, repair="上次输出不合法：动作不合法。")
    assert repair[1:2] == first[1:] and repair[-2]["content"] == "非法回复"
    assert reconstruct_compact(repair) == changed and not meta["context_reset"]
    chat.reply('{"动作":1}')
    anchor, meta = chat.prepare((1, 2), base)
    assert len(anchor) == 2 and meta["context_reset_reason"] == "room_round_limit"
    assert reconstruct_compact(anchor) == base
    _, meta = chat.prepare((1, 3), base)
    assert meta["context_reset_reason"] == "room_changed"


def test_walked_plan_line_is_resent_only_when_remaining_plan_changes():
    route = "战(1,1)→?事(2,2)→战(1,3)→火(0,4)→首领(3,5)"
    current = "战(1,3)|普通战斗|小啃兽|2回合"
    base = {"公开局面": {"概要": "v0.111.0|铁甲战士", "当前房间": current, "计划路线": route, "玩家": "50/80"}}
    chat = CompactRoomConversation(len, 100, 1)
    first, _ = chat.prepare((1, 3), base)
    assert reconstruct_compact(first) == base
    chat.reply('{"动作":1}')
    after_choice = {"公开局面": {**base["公开局面"], "玩家": "55/80"}}
    second, _ = chat.prepare((1, 3), after_choice)
    assert "计划路线" not in second[-1]["content"]
    assert reconstruct_compact(second) == after_choice
    chat.reply('{"动作":1}')
    rewritten_route = route.replace("火(0,4)", "火(2,4)")
    after_rewrite = {"公开局面": {**after_choice["公开局面"], "计划路线": rewritten_route}}
    third, _ = chat.prepare((1, 3), after_rewrite)
    assert f"  计划路线: {rewritten_route}" in third[-1]["content"]
    restored = reconstruct_compact(third)
    assert restored == after_rewrite
    snapshot = restored["公开局面"]
    assert split_plan_line(snapshot["计划路线"], snapshot["当前房间"]) == (
        "战(1,1)→?事(2,2)", "战(1,3)→火(2,4)→首领(3,5)",
    )
    assert split_plan_line(route, "店(1,4)|商店") is None
    assert split_plan_line("尚未制定", "先古(3,0)|先古之民") is None


@pytest.mark.parametrize("reject", [False, True])
def test_ancient_child_rewrites_before_first_move(monkeypatch, reject):
    env = SpireEnv().reset(20, mode="agent", player_choices=True)
    initial = prepare_actions(env, map_layout="compact", full_plan_map=True)
    graph = public_map_from_env(env)
    assert initial.ancient_plan and len(initial.plan_moves) > 1
    picks = [candidate_numbers_for_path(initial.variant_paths, fallback_plan_route(graph, [move]))
             for move in (initial.plan_moves[0], initial.plan_moves[-1])]
    assert all(p is not None for p in picks)
    calls = []
    real_choice = runner.take_ancient_choice
    if reject:
        monkeypatch.setattr(runner, "take_ancient_choice", lambda game, action: len(calls) > 1 and real_choice(game, action))

    def reply(messages):
        calls.append(messages)
        assert env.floor == 0 and env.rm.map_coord() is None
        state = reconstruct_compact(messages)["公开局面"]
        assert "路线候选（本幕完整地图）" in state
        assert "|" not in state["计划路线"]
        if env.phase == "event":
            number = next(i for i, label in enumerate(initial.labels, 1) if "万花筒" in label)
            return ModelReply(json.dumps({"动作": number, **picks[0]}, ensure_ascii=False))
        assert "路线候选" not in messages[-1]["content"]
        title = "卡牌奖励（三选一）" if len(calls) == 3 + reject else "自选奖励"
        assert state["当前决策"]["标题"] == title
        return ModelReply(json.dumps({"动作": 1, **(picks[1] if len(calls) == 3 + reject else {})}, ensure_ascii=False))

    stream = io.StringIO()
    # 先古后续页保留改写路线的机会；两组牌领完后还能在离开页改写。
    result = runner.run_game(env, reply, stream, max_steps=5, map_layout="compact", token_count=len)
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert result["status"] == "max_steps" and result["invalid_outputs"] == reject, rows[-2:]
    assert len(calls) == 4 + reject and env.rm.map_coord()[0] == initial.plan_moves[-1]["col"]
    for row in (r for r in rows if r["类型"] == "模型输出"):
        assert reconstruct_compact(row["messages"])["公开局面"] == row["公开局面"]
    assert any(r["类型"] == "自动执行" and "首步" in r["说明"] for r in rows)


@pytest.mark.parametrize("teacher", [CombatTeacher, Teacher])
def test_battle_summary_retained_on_reward_and_missing_on_new_floor(teacher):
    env = SpireEnv().reset(35, mode="agent", player_choices=False)
    env.step(env.legal_actions()[0])
    env.enable_compact_battle_summary()
    env.step(env.legal_actions()[0])
    executor = teacher(sims=16, boss_sims=16)
    for _ in range(100):
        if not env.in_combat:
            break
        executor.step(env)
    assert env.phase == "card_reward"
    snapshot = prepare_actions(env, map_layout="compact").snapshot
    room = snapshot["当前房间"]
    assert "小啃兽|" in room and "回合|掉血" in room and "结束生命" not in room
    assert snapshot["玩家"].startswith(f"{env.rm.current_hp}/")
    assert isinstance(prepare_actions(env, map_layout="full").snapshot["当前房间"], dict)
    env.step(next(a for a in env.legal_actions() if a.get("action") == "pick_card_reward" and a.get("idx") is None))
    assert env.compact_finished_battle() is not None
    env.step(next(a for a in env.legal_actions() if a["action"] == "move"))
    assert env.compact_finished_battle() is None


def test_damage_counts_hits_not_net_hp_and_omits_unverified():
    def hit(before, after):
        return {"kind": "damage", "receiver": {"kind": "player"}, "hp_before": before, "hp_after": after}
    end = {"turn": 3, "player": {"hp": 17}}
    rows = [hit(20, 15), {"kind": "potion", "potion": "BLOOD_POTION"}, hit(24, 17)]
    summary = summarize_battle((), end, rows, 20)
    assert battle_summary_fields(summary, Descriptions("zhs")) == ["3回合", "掉血12", "用药：鲜血药水"]
    assert summarize_battle((), {"turn": 3, "player": {"hp": 16}}, rows, 20).hp_lost is None
    assert summarize_battle((), end, rows, 21).hp_lost is None
    assert summarize_battle((), end, None, 20).hp_lost is None
