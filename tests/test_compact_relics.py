"""紧凑页只展示可核对的遗物图标值。"""

import json

from sim.actions import prepare_actions
from sim.compact_relics import finished_counts
from sim.compact_view import _relic_text, parse_compact_relics, parse_compact_text
from sim.env import CombatTeacher, SpireEnv
from sim.json_samples import finish_neow
from sim.map_view import public_map_from_env


def relic_rows(env):
    menu = prepare_actions(env, map_layout="compact")
    payload = parse_compact_text(menu.prompt().split("\n", 1)[1])
    assert payload == json.loads(menu.prompt(format="json").split("\n", 1)[1])
    return {r["名称"]: r.get("可见计数") for r in
            parse_compact_relics(menu.snapshot["概要"].rsplit("|", 2)[1])}


def test_suffix_round_trip_names_digits_and_underscores():
    rows = [{"名称": "开心小花", "可见计数": 0}, {"名称": "名称_12"},
            {"名称": "名称_12", "可见计数": 2, "蜡制": True}, {"名称": "名称_甲2"},
            {"名称": "名称9", "可见计数": 3}, {"名称": r"斜线\_7", "可见计数": 1}]
    assert _relic_text(rows) == r"开心小花_0, 名称\_12, 名称\_12_2（蜡制）, 名称_甲2, 名称9_3, 斜线\\\_7_1"
    assert parse_compact_relics(_relic_text(rows)) == rows
    assert parse_compact_relics("无") == []
    assert _relic_text([{"名称": "蜡制品", "可见计数": 3, "已熔化": True}]) == "蜡制品（已熔化）"


def test_boots_counts_only_live_uses():
    env = finish_neow(SpireEnv().reset(32, "Ironclad", mode="agent"))
    assert relic_rows(env)["羽翼之靴"] == 3
    for remaining, p in zip((2, 1, 0), ((0, 1), (2, 2), (0, 3)), strict=True):
        env.rm.debug_place_on_map(act=1, col=p[0], row=p[1], visited=[p], act_floor=p[1], total_floor=p[1])
        graph = public_map_from_env(env, full=True)
        ordinary = {q[0] for q in graph.nodes[p].children}
        env.step(next(a for a in env.legal_actions() if a["action"] == "move" and a["col"] not in ordinary))
        landed = env.rm.map_coord()
        env.rm.debug_place_on_map(act=1, col=landed[0], row=landed[1], visited=[landed],
                                  act_floor=landed[1], total_floor=landed[1])
        assert relic_rows(env)["羽翼之靴"] == (remaining or None)


def test_cross_battle_counts_follow_real_exit_and_keep_other_layouts():
    env = finish_neow(SpireEnv().reset(32, "Ironclad", mode="agent"))
    for k in ("HAPPY_FLOWER", "FAKE_HAPPY_FLOWER", "PEN_NIB", "NUNCHAKU", "PENDULUM", "POLLINOUS_CORE",
              "TUNING_FORK", "JOSS_PAPER", "GALACTIC_DUST", "IRON_CLUB", "SWORD_OF_STONE", "EMBER_TEA", "POCKETWATCH"):
        env.rm.force_add_relic(k)
    before = {layout: prepare_actions(env, map_layout=layout).prompt() for layout in ("full", "brief")}
    initial = relic_rows(env)
    assert initial["开心小花"] == initial["双截棍"] == initial["摆动球"] == 0
    assert initial["石之剑"] == 0 and initial["余烬茶"] == 5 and initial["怀表"] is None
    assert {layout: prepare_actions(env, map_layout=layout).prompt() for layout in before} == before
    env.step(env.legal_actions()[0])
    teacher = CombatTeacher(sims=32, boss_sims=32)
    for _ in range(50):
        if not env.in_combat:
            break
        teacher.step(env)
    assert env.phase == "card_reward"
    after = relic_rows(env)
    assert after["开心小花"] == after["摆动球"] == 2
    assert after["钢笔尖"] == after["双截棍"] == 5
    assert after["余烬茶"] == 4 and after["石之剑"] == 0 and after["怀表"] is None
    assert relic_rows(env.clone()) == after


def test_counted_relic_obtained_on_combat_exit_uses_initial_count():
    env = finish_neow(SpireEnv().reset(32, "Ironclad", mode="agent"))
    relic_rows(env)
    env.step(env.legal_actions()[0])
    before = env._movement_context()
    assert env.in_combat
    teacher = CombatTeacher(sims=32, boss_sims=32)
    for _ in range(50):
        if not env.in_combat:
            break
        teacher.step(env)
    assert env.phase == "card_reward"
    # 复现精英自动领奖：战斗快照写出后、本次战斗结算完成前取得金纸。
    assert env.rm.force_add_relic("JOSS_PAPER")
    env._record_movement(before, None)
    assert relic_rows(env)["金纸"] == 0


def test_finished_wire_filters_hidden_and_unreliable_values(monkeypatch):
    import sts2_rs

    class Finish:
        def combat_state(self):
            return object()

    rows = [{"id": "HAPPY_FLOWER", "counter": 5}, {"id": "PENDULUM"},
            {"id": "BURNING_BLOOD", "counter": 192834}, {"id": "EMBER_TEA"},
            {"id": "JOSS_PAPER", "counter": 2, "is_melted": True},
            {"id": "IRON_CLUB", "counter": 3, "is_wax": True},
            {"id": "PEN_NIB", "counter": True}, {"id": "SWORD_OF_STONE", "counter": 3}]
    monkeypatch.setattr(sts2_rs, "state_to_dict", lambda _: {"phase": "Victory", "player": {"relics": rows}})
    owned = {r["id"] for r in rows}
    assert finished_counts(Finish(), owned) == {"HAPPY_FLOWER": 2, "PENDULUM": 0, "SWORD_OF_STONE": 2}
    assert finished_counts(Finish(), owned - {"HAPPY_FLOWER"}) == {"PENDULUM": 0, "SWORD_OF_STONE": 2}
