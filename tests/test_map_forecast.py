"""前方概况：独立小图穷举、有限飞鞋、绑定计划与只读性。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from typing import Any, cast

import pytest

from sim.env import SpireEnv
from sim.map_forecast import forward_overview, shortest_target_steps
from sim.map_view import public_map_from_env
from sim.mapfmt import PublicMap, PublicNode
from sim.route_groups import bind_route_group

TARGETS = ("RestSite", "Elite", "Shop", "Treasure", "Boss")


def make_graph(edges, kinds, *, current=(0, 0), flights=0, visited=()):
    positions = set(edges) | set(kinds)
    positions.update(p for children in edges.values() for p in children)
    return PublicMap(
        {
            p: PublicNode(
                p,
                kinds.get(p, "Monster"),
                tuple(edges.get(p, ())),
                p in visited or p == current,
                p == current,
            )
            for p in positions
        },
        current,
        "测试地图",
        {},
        flights,
    )


def enumerate_paths(graph):
    """独立逐路径穷举，包含死路；不用生产搜索或资源边函数。"""
    paths = []

    def walk(position, remaining, path):
        paths.append(tuple(path))
        for target in graph.nodes:
            if target[1] != position[1] + 1:
                continue
            linked = target in graph.nodes[position].children
            if linked or remaining > 0:
                walk(target, remaining - int(not linked), [*path, target])

    if graph.current is not None:
        walk(graph.current, graph.flight_charges_left, [])
    return paths


def oracle(graph, paths):
    result: dict[str, int | None] = dict.fromkeys(TARGETS)
    for path in paths:
        for steps, p in enumerate(path, 1):
            kind = graph.nodes[p].kind
            if kind in result:
                old = result[kind]
                if old is None or steps < old:
                    result[kind] = steps
    return result


def group_paths(plan):
    """逐完整乘积路径穷举，保留控制状态和飞鞋状态。"""
    paths = []

    def walk(i, path):
        if i in plan.accepting:
            paths.append(tuple(path))
        for edge in plan.edges:
            if edge.source == i:
                walk(edge.target, [*path, plan.states[edge.target].position])

    for i in plan.cursor:
        walk(i, [])
    return paths


@pytest.mark.parametrize("flights", [0, 1, 2])
def test_all_small_dags_match_independent_exhaustive_paths(flights):
    # 1024 个公开图 × 三种预算，涵盖五类目标、问号与不连通分支。
    positions = [(c, row) for row in range(1, 4) for c in range(2)]
    kinds = dict(zip(positions, (*TARGETS, "Unknown"), strict=True))
    kinds[(0, 0)] = "RestSite"  # 当前房间不能作为零步目标。
    possible = [
        (a, b) for a in [(0, 0), *positions] for b in positions if b[1] == a[1] + 1
    ]
    assert len(possible) == 10
    for mask in product((False, True), repeat=len(possible)):
        edges = {}
        for enabled, (a, b) in zip(mask, possible, strict=True):
            if enabled:
                edges.setdefault(a, []).append(b)
        graph = make_graph(edges, kinds, flights=flights)
        assert shortest_target_steps(graph) == oracle(graph, enumerate_paths(graph))


def test_two_offpath_moves_need_two_charges_and_ordinary_moves_are_free():
    edges = {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (1, 1): [(1, 2)]}
    kinds = {(1, 1): "Shop", (2, 2): "Elite", (1, 2): "Treasure"}
    one = make_graph(edges, kinds, flights=1)
    # Elite 可由正常第一步后飞到；计划先去商店后，余量不足再去精英。
    assert shortest_target_steps(one)["Elite"] == 2
    assert shortest_target_steps(
        one,
        point_plan=((1, 1),),
        plan_act=1,
    ) == {"RestSite": None, "Elite": None, "Shop": 1, "Treasure": 2, "Boss": None}
    two = replace(one, flight_charges_left=2)
    assert shortest_target_steps(two, point_plan=((1, 1),), plan_act=1)["Elite"] == 2


def branching_graph(flights=0):
    return make_graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(1, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(0, 3), (1, 3)],
            (0, 3): [(0, 4)],
            (1, 3): [(0, 4)],
        },
        {
            (0, 1): "RestSite",
            (1, 1): "Unknown",
            (0, 2): "Elite",
            (1, 2): "Shop",
            (0, 3): "Treasure",
            (1, 3): "RestSite",
            (0, 4): "Boss",
        },
        flights=flights,
    )


@pytest.mark.parametrize("flights", [0, 1, 2])
def test_every_feasible_point_prefix_then_all_successors(flights):
    graph = branching_graph(flights)
    assert graph.current is not None
    all_paths = enumerate_paths(graph)
    for prefix in all_paths:
        if not prefix:
            continue
        # 按已知可行前缀过滤独立穷举；包含前缀后的所有合法路径。
        permitted = [p for p in all_paths if p[: len(prefix)] == prefix]
        expected = oracle(graph, permitted)
        for plan in (prefix, (graph.current, *prefix)):
            assert shortest_target_steps(graph, point_plan=plan, plan_act=1) == expected


def test_point_prefix_can_end_before_a_branch_without_losing_future_targets():
    graph = branching_graph()
    result = shortest_target_steps(graph, point_plan=((1, 1),), plan_act=1)
    assert result == {"RestSite": 3, "Elite": None, "Shop": 2, "Treasure": 3, "Boss": 4}


@pytest.mark.parametrize(
    "plan,plan_act",
    [
        (((1, 1),), 2),  # 跨幕。
        (((1, 1),), None),
        (((99, 1),), 1),  # 缺失节点。
        (((0, 2),), 1),  # 跨行。
        (((0, 1), (0, 1)), 1),  # 重复节点。
        (((0, 1), (1, 2)), 1),  # 超过飞鞋预算。
        ((("秘密", 1),), 1),  # 非法坐标不应泄漏。
    ],
)
def test_invalid_point_plans_fall_back_to_unplanned(plan, plan_act):
    graph = branching_graph()
    assert shortest_target_steps(graph, point_plan=plan, plan_act=plan_act) == oracle(
        graph,
        enumerate_paths(graph),
    )


def test_point_plan_validates_history_without_charging_past_flights_twice():
    graph = branching_graph()
    graph.current = (1, 2)
    for p, n in list(graph.nodes.items()):
        graph.nodes[p] = replace(
            n, visited=p in {(0, 0), (0, 1), (1, 2)}, current=p == graph.current
        )
    plan = ((0, 0), (0, 1), (1, 2), (1, 3))  # 历史非连线已发生。
    result = shortest_target_steps(graph, point_plan=plan, plan_act=1)
    assert result == {
        "RestSite": 1,
        "Elite": None,
        "Shop": None,
        "Treasure": None,
        "Boss": 2,
    }
    # 历史中一个点未访问：偏离计划，应恢复全部合法后继。
    graph.nodes[(0, 1)] = replace(graph.nodes[(0, 1)], visited=False)
    assert shortest_target_steps(graph, point_plan=plan, plan_act=1)["Treasure"] == 1


def correlated_graph(flights=0):
    return make_graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2)],
            (0, 2): [(0, 3), (1, 3)],
            (0, 3): [(0, 4)],
            (1, 3): [(0, 4)],
        },
        {(1, 1): "Unknown", (0, 3): "Elite", (1, 3): "Shop", (0, 4): "Boss"},
        flights=flights,
    )


def test_group_preserves_correlations_after_reconverging_at_same_position():
    graph = correlated_graph()
    plan = bind_route_group(graph, "(战→战→精→首领)/(?→战→店→首领)")
    assert shortest_target_steps(graph, group_plan=plan) == oracle(
        graph, group_paths(plan)
    )
    for first, allowed, forbidden in [
        ((0, 1), "Elite", "Shop"),
        ((1, 1), "Shop", "Elite"),
    ]:
        branch = deepcopy(plan)
        branch.advance(first, 0, 1)
        branch.advance((0, 2), 0, 1)
        current = replace(graph, current=(0, 2))
        result = shortest_target_steps(current, group_plan=branch)
        assert result == oracle(current, group_paths(branch))
        assert result[allowed] == 1 and result[forbidden] is None
        assert shortest_target_steps(current)[forbidden] == 1


def test_group_can_keep_multiple_syntax_states_in_current_cursor():
    graph = correlated_graph()
    plan = bind_route_group(graph, "(战→战→精→首领)/(战→战→店→首领)")
    plan.advance((0, 1), 0, 1)
    plan.advance((0, 2), 0, 1)
    assert len(plan.cursor) == 2
    graph.current = (0, 2)
    result = shortest_target_steps(graph, group_plan=plan)
    assert result == oracle(graph, group_paths(plan))
    assert result["Elite"] == result["Shop"] == 1


@pytest.mark.parametrize("choice", [1, "战(0,1)→战→精→首领", "?(1,1)→战→店→首领"])
def test_candidate_and_free_groups_match_exhaustive_product_paths(choice):
    graph = correlated_graph(flights=1)
    plan = bind_route_group(graph, choice)
    before = deepcopy(plan)
    assert shortest_target_steps(graph, group_plan=plan) == oracle(
        graph, group_paths(plan)
    )
    assert plan == before


def test_group_merge_keeps_distinct_remaining_flight_states():
    graph = correlated_graph(flights=1)
    graph.nodes[(0, 0)] = replace(graph.nodes[(0, 0)], children=((0, 1),))
    graph.nodes[(0, 2)] = replace(graph.nodes[(0, 2)], children=((0, 3),))
    plan = bind_route_group(
        graph,
        "(战(0,1)→战→店〔飞1〕→首领)/(?〔飞1〕→战→精→首领)",
    )
    assert {s.flights_left for s in plan.states.values() if s.position == (0, 2)} == {
        0,
        1,
    }
    assert shortest_target_steps(graph, group_plan=plan) == oracle(
        graph, group_paths(plan)
    )
    for first, remaining, allowed, forbidden in [
        ((0, 1), 1, "Shop", "Elite"),
        ((1, 1), 0, "Elite", "Shop"),
    ]:
        branch = deepcopy(plan)
        branch.advance(first, remaining, 1)
        branch.advance((0, 2), remaining, 1)
        current = replace(graph, current=(0, 2), flight_charges_left=remaining)
        result = shortest_target_steps(current, group_plan=branch)
        assert result == oracle(current, group_paths(branch))
        assert result[allowed] == 1 and result[forbidden] is None


def test_group_flight_resource_is_not_reset_at_merge_or_prefix():
    graph = correlated_graph(flights=1)
    # 第一房有普通连线；第二房飞到额外节点后，普通到精英。
    graph.nodes[(2, 2)] = PublicNode((2, 2), "Treasure", ((0, 3),))
    plan = bind_route_group(graph, "战(0,1)→宝(2,2)〔飞1〕→精→首领")
    assert shortest_target_steps(graph, group_plan=plan) == oracle(
        graph, group_paths(plan)
    )
    plan.advance((0, 1), 1, 1)
    plan.advance((2, 2), 0, 1)
    current = replace(graph, current=(2, 2), flight_charges_left=0)
    assert shortest_target_steps(current, group_plan=plan) == {
        "RestSite": None,
        "Elite": 1,
        "Shop": None,
        "Treasure": None,
        "Boss": 2,
    }


@pytest.mark.parametrize(
    "failure", ["act", "position", "flights", "kind", "edge", "invalid"]
)
def test_invalid_group_uses_all_legal_paths_and_never_mutates_plan(failure):
    graph = correlated_graph(flights=1)
    plan = bind_route_group(graph, "战(0,1)→战→精→首领")
    if failure == "position":
        graph.current = (1, 1)
    elif failure == "flights":
        graph.flight_charges_left = 0
    elif failure == "kind":
        graph.nodes[(0, 3)] = replace(graph.nodes[(0, 3)], kind="RestSite")
    elif failure == "edge":
        graph.nodes[(0, 2)] = replace(graph.nodes[(0, 2)], children=((1, 3),))
    elif failure == "invalid":
        plan.invalidate("测试失效")
    before_plan, before_graph = deepcopy(plan), deepcopy(graph)
    result = shortest_target_steps(
        graph,
        group_plan=plan,
        act=2 if failure == "act" else 1,
        point_plan=((0, 1),),
        plan_act=1,  # 失效组不会启用旧点计划。
    )
    assert result == oracle(graph, enumerate_paths(graph))
    assert plan == before_plan and graph == before_graph


def test_unknown_current_and_unreachable_targets_are_not_inferred():
    graph = make_graph(
        {(0, 0): [(0, 1)], (0, 1): [(0, 2)]},
        {(0, 0): "RestSite", (0, 1): "Unknown", (0, 2): "Unknown", (1, 1): "Boss"},
    )
    assert shortest_target_steps(graph) == dict.fromkeys(TARGETS)
    assert shortest_target_steps(PublicMap({})) == dict.fromkeys(TARGETS)
    assert shortest_target_steps(replace(graph, current=None)) == dict.fromkeys(TARGETS)


def overview_env(monkeypatch, graph, *, relics=()) -> Any:
    # 若算法触及真实未来、隐藏房型或任意引擎方法，该桩会立即失败。
    class PublicEngineOnly:
        act_index = 1

        def relics(self):
            return list(relics)

        def __getattr__(self, name):
            pytest.fail(f"禁止读取隐藏引擎接口：{name}")

    env = SimpleNamespace(
        rm=PublicEngineOnly(), route_plan=(), route_plan_act=None, route_group=None
    )

    def public_only(actual, *, full=False):
        assert actual is env and full is True
        return graph

    monkeypatch.setattr("sim.map_forecast.public_map_from_env", public_only)
    return env


def test_overview_localization_double_boss_and_actual_remaining_rows(monkeypatch):
    graph = make_graph(
        {(0, 7): [(0, 8)], (0, 8): [(0, 9)]},
        {(0, 7): "RestSite", (0, 8): "Boss", (0, 9): "Boss", (2, 12): "Unknown"},
        current=(0, 7),
        flights=2,
    )
    env = overview_env(monkeypatch, graph)
    zh = forward_overview(cast(SpireEnv, env))
    en = forward_overview(cast(SpireEnv, env), lang="eng")
    assert zh == {
        "当前位置": "火(0,7)",
        "最少步数": {"篝火": "无", "精英": "无", "商店": "无", "宝箱": "无", "首领": 1},
        "本幕剩余层数": 5,
        "飞鞋余量": 2,
        "范围": "所有可达路径",
    }
    assert en == {
        "current_position": "RestSite(0,7)",
        "minimum_steps": {
            "campfire": "None",
            "elite": "None",
            "shop": "None",
            "treasure": "None",
            "boss": 1,
        },
        "remaining_act_rows": 5,
        "flight_charges_left": 2,
        "scope": "all reachable paths",
    }
    graph.current = (0, 8)
    assert forward_overview(cast(SpireEnv, env))["最少步数"]["首领"] == 1
    graph.current = (0, 9)
    assert forward_overview(cast(SpireEnv, env))["最少步数"]["首领"] == "无"


@pytest.mark.parametrize(
    "relics,present",
    [((), False), (("WINGED_BOOTS",), True), (("Relic.WINGED_BOOTS",), True)],
)
def test_exhausted_boots_still_show_zero_but_absent_boots_omit_field(
    monkeypatch, relics, present
):
    env = overview_env(monkeypatch, branching_graph(), relics=relics)
    result = forward_overview(cast(SpireEnv, env))
    assert ("飞鞋余量" in result) is present
    if present:
        assert result["飞鞋余量"] == 0


def test_empty_map_and_missing_current_have_explicit_localized_defaults(monkeypatch):
    env = overview_env(monkeypatch, PublicMap({}))
    assert forward_overview(cast(SpireEnv, env)) == {
        "当前位置": "无",
        "最少步数": dict.fromkeys(("篝火", "精英", "商店", "宝箱", "首领"), "无"),
        "本幕剩余层数": "无",
        "范围": "所有可达路径",
    }
    with pytest.raises(ValueError, match="语言"):
        forward_overview(cast(SpireEnv, env), lang="fra")


def test_public_api_passes_bound_point_and_group_plans_and_is_readonly(monkeypatch):
    graph = correlated_graph()
    env = overview_env(monkeypatch, graph)
    env.route_plan, env.route_plan_act = ((1, 1),), 1
    assert forward_overview(cast(SpireEnv, env))["最少步数"]["精英"] == 3
    assert forward_overview(cast(SpireEnv, env))["范围"] == "当前有效计划"
    env.route_group = bind_route_group(graph, "?→战→店→首领")
    before_plan, before_graph = deepcopy(env.route_group), deepcopy(graph)
    assert forward_overview(cast(SpireEnv, env))["最少步数"]["精英"] == "无"
    assert forward_overview(cast(SpireEnv, env))["范围"] == "当前有效计划"
    assert (
        forward_overview(cast(SpireEnv, env), lang="eng")["scope"]
        == "current valid plan"
    )
    assert env.route_group == before_plan and graph == before_graph
    assert env.route_plan == ((1, 1),) and env.route_plan_act == 1


def test_scope_for_invalid_and_exhausted_point_or_completed_group(monkeypatch):
    graph = correlated_graph()
    env = overview_env(monkeypatch, graph)
    env.route_plan, env.route_plan_act = ((99, 1),), 1
    assert forward_overview(cast(SpireEnv, env))["范围"] == "所有可达路径"
    env.route_plan = ((0, 0),)
    assert forward_overview(cast(SpireEnv, env))["范围"] == "所有可达路径"
    plan = bind_route_group(graph, "战(0,1)→战→精→首领")
    env.route_group = plan
    plan.invalidate("失效")
    assert forward_overview(cast(SpireEnv, env))["范围"] == "所有可达路径"
    plan = bind_route_group(graph, "战(0,1)→战→精→首领")
    for p in ((0, 1), (0, 2), (0, 3), (0, 4)):
        plan.advance(p, 0, 1)
    assert plan.status == "completed"
    graph.current = (0, 4)
    env.route_group = plan
    before = deepcopy(plan)
    result = forward_overview(cast(SpireEnv, env))
    assert result["范围"] == "所有可达路径"
    assert result["最少步数"]["首领"] == "无"
    assert env.route_group == before


def test_real_environment_public_map_only_cpu_and_readonly():
    env = SpireEnv().reset(23)
    graph = public_map_from_env(env, full=True)
    before_map = deepcopy(env.visible_map())
    before_plan = env.route_plan, env.route_plan_act, deepcopy(env.route_group)
    expected = oracle(graph, enumerate_paths(graph))
    zh = forward_overview(env)
    assert list(zh["最少步数"].values()) == [
        expected[k] if expected[k] is not None else "无" for k in TARGETS
    ]
    assert env.visible_map() == before_map
    assert (env.route_plan, env.route_plan_act, env.route_group) == before_plan
