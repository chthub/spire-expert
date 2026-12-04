"""正式模型观察、路线组解析与真实执行的跨模块回归。"""
from __future__ import annotations

import copy
import json

import pytest
import yaml

from sim.actions import Decision, prepare_actions, resolve_decision
from sim.env import SpireEnv
from sim.json_render import JsonRenderer
from sim.json_samples import finish_neow
from sim.map_view import public_map_from_env, stable_map_encoding
from sim.mapfmt import encode_map, room_label
from sim.render import Renderer


def _ready():
    return finish_neow(SpireEnv().reset(0))


def _public_state(env):
    return (env.summary(), copy.deepcopy(env.visible_map()), env.legal_actions(),
            copy.deepcopy(env.rm.rng_counters()))


@pytest.mark.parametrize("seed,count", [(0, 7), (23, 10)])
def test_live_projection_default_ten_and_equivalent_serialization(seed, count):
    env = SpireEnv().reset(seed)
    state = Renderer().observe(env)
    projected = state["地图"]
    assert "可达路线" not in projected
    assert projected["原生路线"] and len(projected["路线候选"]) == count
    assert "坐标映射" not in json.dumps(state, ensure_ascii=False)
    assert "飞行0至0次" not in Renderer().render(env)
    assert "飞鞋剩余次数" not in projected
    for candidate in projected["路线候选"]:
        assert "飞行次数范围" not in candidate
        assert set(candidate["房间计数"]) == {"篝火", "精英", "商店", "问号", "普通战斗"}
    assert yaml.safe_load(Renderer().render(env)) == json.loads(JsonRenderer().render(env)) == state
    assert "可前往列" not in json.dumps(state, ensure_ascii=False)
    assert "available_columns" not in json.dumps(Renderer("eng").observe(env))


def test_model_candidate_number_and_displayed_expression_bind_same_first_moves():
    env = _ready()
    state = Renderer().observe(env)
    expression = state["地图"]["路线候选"][0]["表达式"]
    before = _public_state(env)
    env.set_route_group("候选1")
    actions = env.route_group_actions()
    assert actions and all(a in env.legal_actions() for a in actions)
    assert env.route_plan == ()
    assert _public_state(env) == before
    env.set_route_group(expression)
    assert env.route_group_actions() == actions
    plan = copy.deepcopy(env.route_group)
    # 正式观察不能因显示‘计划状态’而修改已绑定计划或重新采样游戏。
    for lang in ("zhs", "eng"):
        snapshot = Renderer(lang).observe(env)
        assert snapshot
        assert env.route_group == plan
    assert _public_state(env) == before


def test_free_group_union_is_not_limited_to_one_candidate_family_and_clone_isolated():
    env = _ready()
    left = "A→?→店→战→战→?→?→精→宝1→火→战→精→战→战→火1→首领"
    right = "C→战→战→?→战→火→战→火→宝4→?→精→火→战→精→火3→首领"
    env.set_route_group(f"({left})/({right})")
    actions = env.route_group_actions()
    assert {a["col"] for a in actions} == {0, 6}
    original_plan = copy.deepcopy(env.route_group)
    clone = env.clone()
    assert clone.rm is not None
    assert clone.route_group is not env.route_group
    with pytest.raises(ValueError, match="多个合法首步"):
        clone.step_route_group()
    assert clone.route_group == original_plan
    chosen = next(a for a in actions if a["col"] == 6)
    clone.step(chosen)
    assert clone.rm.map_coord() == (6, 1)
    assert env.route_group == original_plan and env.phase == "map_choice"
    assert clone.in_combat and clone.route_group_actions() == []
    combat = Renderer().observe(clone)
    assert "原生路线" not in combat["地图"] and "路线候选" not in combat["地图"]
    assert "路线组" in combat["当前计划路线"]
    assert "飞行0" not in combat["当前计划路线"]


def _positioned(seed, coord):
    env = SpireEnv().reset(seed, neow_start=False)  # 仅用于定位公开图的独立解析夹具。
    assert env.rm is not None
    env.rm.debug_place_on_map(act=1, col=coord[0], row=coord[1], visited=[coord],
                             act_floor=coord[1], total_floor=coord[1])
    return env


def _coordinate_path(graph, first):
    result = []
    here = first
    while True:
        node = graph.nodes[here]
        result.append(room_label(node.kind, here))
        if not node.children:
            return result
        here = node.children[0]


def test_full_map_alias_binds_the_displayed_room_and_stays_out_of_messages():
    env = _positioned(23, (3, 3))
    actual = public_map_from_env(env)
    full = public_map_from_env(env, full=True)
    aliases = stable_map_encoding(full).aliases
    target = (2, 4)
    assert aliases[target] == "F" and encode_map(actual).aliases.get(target) != "F"
    path = _coordinate_path(actual, target)
    expression = "→".join(["F", *path[1:]])
    with pytest.raises(ValueError, match="未知房间|不存在的别名"):
        env.set_route_group(expression)
    plan = env.set_route_group(expression, aliases=aliases)
    assert {step.position for step in plan.next_steps} == {target}
    menu = prepare_actions(env)
    assert menu._route_aliases == aliases
    assert "F：" in str(menu.snapshot["地图"]["原生路线"])
    assert "_route_aliases" not in menu.prompt() + menu.prompt(format="json") + repr(menu)
    assert "aliases" not in json.dumps(menu.payload(), ensure_ascii=False)
    assert resolve_decision(env, menu, Decision(route=expression))["col"] == 2
    legacy = prepare_actions(env, stable_map=False)
    assert legacy._route_aliases is None
    legacy_name = encode_map(actual).aliases[target]
    legacy_expression = "→".join([legacy_name, *path[1:]])
    assert resolve_decision(env, legacy, Decision(route=legacy_expression))["col"] == 2


def test_full_alias_for_unreachable_room_is_rejected_instead_of_binding_pruned_collision():
    env = _positioned(0, (6, 6))
    actual = public_map_from_env(env)
    aliases = stable_map_encoding(public_map_from_env(env, full=True)).aliases
    assert aliases[(5, 7)] == "N" and (5, 7) not in actual.nodes
    assert encode_map(actual).aliases[(6, 7)] == "N"
    expression = "→".join(["N", *_coordinate_path(actual, (6, 7))[1:]])
    legacy = env.set_route_group(expression)
    assert {step.position for step in legacy.next_steps} == {(6, 7)}
    before = copy.deepcopy(env.route_group)
    menu = prepare_actions(env)
    with pytest.raises(ValueError, match="不可实现分支"):
        resolve_decision(env, menu, Decision(route=expression))
    assert env.route_group == before
    with pytest.raises(ValueError, match="不可实现分支"):
        env.set_route_group(expression, aliases=aliases)
    assert env.route_group == before
    # 候选编号与精确候选匹配不受完整图的入口命名影响。
    candidate = menu.snapshot["地图变化"]["路线候选"][0]
    by_id = env.set_route_group(candidate["编号"], aliases=aliases)
    by_expression = env.set_route_group(candidate["表达式"], aliases=aliases)
    assert by_id.next_steps == by_expression.next_steps
    assert {step.position for step in by_id.next_steps} == {(6, 7)}


def test_invalid_group_does_not_replace_bound_plan_and_point_plan_clears_group():
    env = _ready()
    env.set_route_group(1)
    plan = copy.deepcopy(env.route_group)
    with pytest.raises(ValueError):
        env.set_route_group("战→不存在房间→首领")
    assert env.route_group == plan
    env.set_route_plan([])
    assert env.route_group is None
