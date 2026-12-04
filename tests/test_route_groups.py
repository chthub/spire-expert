"""路线组绑定、NFA 相关性、语言包含验证与真实环境单步推进。"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace

import pytest

from sim.descriptions import Descriptions
from sim.env import SpireEnv, Teacher
from sim.map_candidates import generate_route_candidates
from sim.map_view import map_presentation, public_map_from_env
from sim.mapfmt import KINDS, PublicMap, PublicNode, encode_map
from sim.route_groups import bind_route_group, route_group_context_id
from sim.routes import route_view


def graph(edges, kinds=None, *, current=(0, 0), flights=0):
    positions = set(edges) | {p for children in edges.values() for p in children}
    kinds = kinds or {}
    last = max(p[1] for p in positions)
    return PublicMap(
        {
            p: PublicNode(
                p,
                kinds.get(p, "Boss" if p[1] == last else "Monster"),
                tuple(edges.get(p, ())),
                p == current,
                p == current,
            )
            for p in sorted(positions, key=lambda p: (p[1], p[0]))
        },
        current,
        "测试地图",
        {},
        flights,
    )


def paths(plan):
    """只用于小图穷举，读取乘积图而不是原图的路径并集。"""
    result = set()
    outgoing = defaultdict(list)
    for edge in plan.edges:
        outgoing[edge.source].append(edge)

    def visit(i, prefix):
        if i in plan.accepting:
            result.add(tuple(prefix))
        for edge in outgoing[i]:
            visit(
                edge.target,
                [*prefix, (plan.states[edge.target].position, edge.flight_cost)],
            )

    for i in plan.cursor:
        visit(i, [])
    return result


def finish_opening(env):
    teacher = Teacher(seed=0, sims=10, boss_sims=10)
    for _ in range(100):
        if env.phase == "map_choice":
            return env
        assert not env.in_combat and not env.is_over
        teacher.step(env)
    pytest.fail("先古阶段未正常结束")


def diamond():
    return graph(
        {(0, 0): [(0, 1), (1, 1)], (0, 1): [(0, 2)], (1, 1): [(0, 2)]},
        {(1, 1): "Unknown"},
    )


def test_current_candidate_number_dict_and_exact_expression_bind_same_family():
    g = diamond()
    family = generate_route_candidates(g, k=10).routes[0]
    for choice in (
        1,
        "1",
        "候选1",
        {"candidate": 1},
        {"候选": "候选1"},
        {"expression": family.expression},
        family.expression,
    ):
        plan = bind_route_group(g, choice)
        assert plan.source == "候选1"
        assert paths(plan) == {(((0, 1), 0), ((0, 2), 0)), (((1, 1), 0), ((0, 2), 0))}
        assert len(plan.next_steps) == 2


def test_explicit_aliases_only_change_free_expression_location_not_candidate_matching():
    g = diamond()
    names = encode_map(g).aliases
    left, right = (0, 1), (1, 1)
    label = names[left]
    aliases = {**names, left: names[right], right: label}
    original = bind_route_group(g, f"{label}→首领")
    remapped = bind_route_group(g, f"{label}→首领", aliases=aliases)
    assert {step.position for step in original.next_steps} == {left}
    assert {step.position for step in remapped.next_steps} == {right}
    family = generate_route_candidates(g).routes[0]
    for choice in (1, "候选1", family.expression):
        assert paths(bind_route_group(g, choice, aliases=aliases)) == paths(bind_route_group(g, choice))
    # 完整图入口名可以解析，但当前位置或历史节点不能成为下一房。
    for name in ("起点", "入口1"):
        with pytest.raises(ValueError, match="不可实现分支"):
            bind_route_group(g, f"{name}→首领", aliases={(0, 0): name})


@pytest.mark.parametrize("flights,marker,valid", [(0, "", False), (0, "〔飞1〕", False), (1, "", False), (1, "〔飞1〕", True)])
def test_explicit_aliases_do_not_bypass_ordinary_edges_or_flight_budget(flights, marker, valid):
    g = graph({(0, 0): [(0, 1)], (0, 1): [(0, 2)], (1, 1): [(0, 2)]}, flights=flights)
    expression = f"Z{marker}→首领"
    if valid:
        plan = bind_route_group(g, expression, aliases={(1, 1): "Z"})
        assert {(step.position, step.flight_cost) for step in plan.next_steps} == {((1, 1), 1)}
    else:
        with pytest.raises(ValueError, match="不可实现分支|飞鞋超预算"):
            bind_route_group(g, expression, aliases={(1, 1): "Z"})


def test_free_expression_outside_top_ten_is_legal():
    edges = {
        (0, 0): [(c, 1) for c in range(12)],
        **{(c, 1): [(0, 2)] for c in range(12)},
    }
    g = graph(edges, {(c, 1): "Treasure" for c in range(12)})
    assert len(generate_route_candidates(g, k=10).routes) == 10
    plan = bind_route_group(g, "宝12→首领")
    assert plan.source == "自定义表达式"
    assert plan.next_steps[0].position == (11, 1)
    assert paths(plan) == {(((11, 1), 0), ((0, 2), 0))}


def test_free_group_may_mix_campfire_counts_and_supply_skeletons():
    g = graph(
        {(0, 0): [(0, 1), (1, 1)], (0, 1): [(0, 2)], (1, 1): [(0, 2)]},
        {(0, 1): "RestSite"},
    )
    plan = bind_route_group(g, "(火→首领)/(战→首领)")
    assert len(paths(plan)) == 2
    assert {step.position for step in plan.next_steps} == {(0, 1), (1, 1)}


def test_multistep_choices_obey_slash_precedence_and_square_brackets():
    g = graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(1, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(0, 3)],
        },
        {(1, 1): "Unknown", (0, 2): "Unknown"},
    )
    plan = bind_route_group(g, "[(战->?)/(?->战)] -> 首领")
    assert paths(plan) == {
        (((0, 1), 0), ((0, 2), 0), ((0, 3), 0)),
        (((1, 1), 0), ((1, 2), 0), ((0, 3), 0)),
    }
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "战/?→战/?→首领")


def test_invalid_explicit_branch_is_not_silently_intersected_away():
    g = diamond()
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "战/精→首领")
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "战/?/火→首领")
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "?→店→首领")


def test_correlated_paths_at_same_physical_room_keep_distinct_nfa_states():
    g = graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2)],
            (0, 2): [(0, 3), (1, 3)],
            (0, 3): [(0, 4)],
            (1, 3): [(0, 4)],
        },
        {(1, 1): "Unknown", (0, 3): "Elite", (1, 3): "Shop"},
    )
    expr = "(战→战→精→首领)/(?→战→店→首领)"
    plan = bind_route_group(g, expr)
    assert len(paths(plan)) == 2
    mid = [state for state in plan.states.values() if state.position == (0, 2)]
    assert len(mid) == 2 and len({state.automaton_state for state in mid}) == 2
    left, right = deepcopy(plan), deepcopy(plan)
    left.advance((0, 1), 0, 1)
    left.advance((0, 2), 0, 1)
    assert {step.position for step in left.next_steps} == {(0, 3)}
    right.advance((1, 1), 0, 1)
    right.advance((0, 2), 0, 1)
    assert {step.position for step in right.next_steps} == {(1, 3)}
    left.advance((1, 3), 0, 1)
    assert left.status == "deviated" and left.next_steps == ()


def test_language_inclusion_checks_whole_branch_not_just_live_syntax_edges():
    g = graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(1, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(1, 3)],
            (0, 3): [(0, 4)],
            (1, 3): [(0, 4)],
        },
        {(1, 1): "Unknown", (0, 3): "Elite", (1, 3): "Shop"},
    )
    assert len(paths(bind_route_group(g, "(战→战→精→首领)/(?→战→店→首领)"))) == 2
    # 四个语法组合中两个不存在；每个房型/每条语法边单独都能出现在某条合法路线中。
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "战/?→战→精/店→首领")


def test_alias_chest_and_final_campfire_bind_actual_single_rooms():
    g = graph(
        {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (0, 2): [(0, 3)]},
        {(0, 1): "Treasure", (0, 2): "RestSite"},
    )
    e = encode_map(g)
    assert e.chests == {(0, 1): "宝1"} and e.final_campfires == {(0, 2): "火1"}
    plan = bind_route_group(g, "(宝1)->火1->首领")
    assert paths(plan) == {(((0, 1), 0), ((0, 2), 0), ((0, 3), 0))}
    assert (
        "宝1" not in plan.remaining_expression()
        and "火1" not in plan.remaining_expression()
    )


def test_native_letters_locate_one_room_instead_of_expanding_native_definition():
    g = diamond()
    encoded = encode_map(g)
    alias = encoded.aliases[(0, 1)]
    plan = bind_route_group(g, f"{alias}→首领")
    assert paths(plan) == {(((0, 1), 0), ((0, 2), 0))}
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, f"{alias}→战→首领")


def test_bound_coordinates_survive_new_alias_and_chest_numbering_after_prune():
    g = graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(1, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(0, 3)],
        },
        {(0, 2): "Treasure", (1, 2): "Treasure"},
    )
    old = encode_map(g)
    entry = old.aliases[(1, 1)]
    plan = bind_route_group(g, f"{entry}→宝2→首领")
    plan.advance((1, 1), 0, 1)
    kept = {(1, 1), (1, 2), (0, 3)}
    pruned = replace(
        g,
        current=(1, 1),
        nodes={
            p: replace(n, current=p == (1, 1)) for p, n in g.nodes.items() if p in kept
        },
    )
    assert encode_map(pruned).chests == {(1, 2): "宝1"}
    assert plan.reconcile(pruned, 1)
    assert plan.next_steps[0].position == (1, 2)
    assert "宝2" not in plan.remaining_expression()


def test_unknown_room_is_not_a_wildcard():
    g = graph({(0, 0): [(0, 1)]})
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "?→首领")


def test_double_boss_must_reach_last_boss():
    g = graph(
        {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (0, 2): [(0, 3)]},
        {(0, 2): "Boss", (0, 3): "Boss"},
    )
    with pytest.raises(ValueError, match="最终首领"):
        bind_route_group(g, "战→首领")
    plan = bind_route_group(g, "(战)→首领→首领")
    plan.advance((0, 1), 0, 1)
    plan.advance((0, 2), 0, 1)
    assert plan.status == "active"
    plan.advance((0, 3), 0, 1)
    assert plan.status == "completed" and plan.next_steps == ()
    with pytest.raises(ValueError, match="已到达"):
        bind_route_group(graph({(0, 0): []}), 1)


def test_no_implicit_flight_and_explicit_marker_only_for_nonordinary_edge():
    g = graph(
        {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (1, 1): [(0, 2)]},
        {(1, 1): "Unknown"},
        flights=1,
    )
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "?→首领")
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "战〔飞1〕→首领")
    ordinary = bind_route_group(g, "(战)→首领")
    assert all(edge.flight_cost == 0 for edge in ordinary.edges)
    flight = bind_route_group(g, "?〔飞1〕→首领")
    assert flight.next_steps[0].flight_cost == 1
    flight.advance((1, 1), 0, 1)
    assert flight.flights_left == 0 and flight.status == "active"
    g.flight_charges_left = 0
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "?〔飞1〕→首领")


def test_cannot_join_resource_states_to_exceed_budget():
    g = graph(
        {
            (0, 0): [(0, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2)],
            (0, 2): [(0, 3)],
            (0, 3): [(0, 4)],
            (1, 3): [(0, 4)],
        },
        {(1, 1): "Unknown", (1, 3): "Elite"},
        flights=1,
    )
    expr = "(战→战→精〔飞1〕→首领)/(?〔飞1〕→战→战→首领)"
    plan = bind_route_group(g, expr)
    assert len(paths(plan)) == 2
    assert all(sum(cost for _, cost in path) == 1 for path in paths(plan))
    with pytest.raises(ValueError, match="不可实现"):
        bind_route_group(g, "?〔飞1〕→战→精〔飞1〕→首领")


def test_compact_bilingual_summaries_preserve_flight_cost():
    g = graph(
        {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (1, 1): [(0, 2)]},
        {(1, 1): "RestSite"},
        flights=1,
    )
    plan = bind_route_group(g, "火〔飞1〕→首领")
    zh, en = plan.summary(compact=True), plan.summary(compact=True, lang="eng")
    assert zh["next_steps"] == en["next_steps"]
    assert zh["next_steps"][0]["flight_cost"] == 1
    assert "〔飞1〕" in zh["text"] and "[flight 1]" in en["text"]
    assert zh["remaining_expression"] == en["remaining_expression"] == ""
    ordinary = bind_route_group(diamond(), 1)
    assert (
        "飞行0" not in ordinary.summary()["text"]
        and "flight 0" not in ordinary.summary(lang="eng")["text"]
    )


@pytest.mark.parametrize(
    "choice",
    [
        True,
        0,
        -1,
        "候选999",
        "随便走",
        "ZZZZ→首领",
        "战//?→首领",
        "(战→首领]",
        "战→",
        "战〔飞2〕→首领",
        {"x": 1},
        {"candidate": 1, "expression": "战"},
    ],
)
def test_bad_input_rejected(choice):
    with pytest.raises(ValueError):
        bind_route_group(diamond(), choice)


def test_local_definitions_preserve_syntax_and_current_candidate_identity():
    plan = bind_route_group(diamond(), "战(0,1)→引1\n引1：首领(0,2)")
    assert paths(plan) == {(((0, 1), 0), ((0, 2), 0))}
    env = SpireEnv().reset(0)
    candidates = generate_route_candidates(public_map_from_env(env), k=10)
    index = next(
        i for i, family in enumerate(candidates.routes, 1) if "引" in family.expression
    )
    plan = env.set_route_group(candidates.routes[index - 1].expression)
    assert plan.source == f"候选{index}"
    assert plan.next_steps == env.set_route_group(index).next_steps


def test_coordinate_atoms_disambiguate_same_kind_first_steps_and_validate_kind():
    g = graph({(0, 0): [(0, 1), (2, 1)], (0, 1): [(0, 2)], (2, 1): [(0, 2)]})
    plan = bind_route_group(g, "战(2,1)→首领(0,2)")
    assert paths(plan) == {(((2, 1), 0), ((0, 2), 0))}
    plan = bind_route_group(g, "战(0,1)/战(2,1)→首领(0,2)")
    assert {s.position for s in plan.next_steps} == {(0, 1), (2, 1)}
    for expression in ("?(2,1)→首领(0,2)", "战(1,1)→首领(0,2)"):
        with pytest.raises(ValueError, match="不可实现"):
            bind_route_group(g, expression)


def test_coordinate_rooms_and_local_reference_flight_suffix():
    g = graph(
        {
            (0, 0): [(0, 1)],
            (0, 1): [(0, 2)],
            (2, 1): [(0, 2)],
            (0, 2): [(0, 3)],
            (0, 3): [(0, 4)],
        },
        {(2, 1): "Unknown", (0, 2): "Treasure", (0, 3): "RestSite"},
        flights=1,
    )
    inline = bind_route_group(g, "?(2,1)〔飞1〕→宝(0,2)→火(0,3)→首领(0,4)")
    local = bind_route_group(
        g, "引1〔飞1〕\n引1：?(2,1)→引2\n引2：宝(0,2)→火(0,3)→首领(0,4)"
    )
    assert (
        paths(inline)
        == paths(local)
        == {(((2, 1), 1), ((0, 2), 0), ((0, 3), 0), ((0, 4), 0))}
    )
    assert local.next_steps[0].flight_cost == 1


@pytest.mark.parametrize(
    "expression",
    [
        "战(0)→首领",
        "战(0,1,2)→首领",
        "战(-1,1)→首领",
        "战(0,1.0)→首领",
        "战→引1",
        "引1\n引1：引2\n引2：引1",
        "引1\n引1：战\n引1：首领",
    ],
)
def test_malformed_coordinates_or_local_definitions_are_rejected(expression):
    with pytest.raises(ValueError):
        bind_route_group(diamond(), expression)


def test_local_definition_expansion_is_bounded():
    expression = (
        "引1\n"
        + "\n".join(f"引{i}：引{i + 1}/引{i + 1}" for i in range(1, 20))
        + "\n引20：战→首领"
    )
    with pytest.raises(ValueError, match="上限"):
        bind_route_group(diamond(), expression)


def test_context_token_rejects_old_number_in_a_new_state():
    g = diamond()
    token = route_group_context_id(g, 1)
    assert (
        bind_route_group(g, {"candidate": 1, "context_id": token}).context_id == token
    )
    with pytest.raises(ValueError, match="过期"):
        bind_route_group(g, {"candidate": 1, "context_id": token}, act=2)
    changed = replace(
        g,
        current=(0, 1),
        nodes={p: replace(n, current=p == (0, 1)) for p, n in g.nodes.items()},
    )
    with pytest.raises(ValueError, match="过期"):
        bind_route_group(changed, {"candidate": 1, "context_id": token})


def test_state_and_input_limits_fail_clearly_without_path_enumeration(monkeypatch):
    from sim import route_groups

    g = diamond()
    for text in (
        "战" * (route_groups.MAX_TEXT_LENGTH + 1),
        "(" * (route_groups.MAX_NESTING + 1)
        + "战"
        + ")" * (route_groups.MAX_NESTING + 1),
        "→".join(["战"] * (route_groups.MAX_TOKENS + 1)),
    ):
        with pytest.raises(ValueError, match="上限"):
            bind_route_group(g, text)
    monkeypatch.setattr(route_groups, "MAX_LANGUAGE_STATES", 1)
    with pytest.raises(ValueError, match="语言验证"):
        bind_route_group(g, "(战)→首领")
    monkeypatch.setattr(route_groups, "MAX_LANGUAGE_STATES", 30000)
    monkeypatch.setattr(route_groups, "MAX_PRODUCT_STATES", 1)
    with pytest.raises(ValueError, match="乘积"):
        bind_route_group(g, "(战)→首领")


def test_exponentially_many_physical_paths_keep_a_small_product_graph():
    edges = {(0, 0): [(0, 1), (1, 1)]}
    for row in range(1, 40):
        for col in range(2):
            edges[col, row] = [(0, row + 1), (1, row + 1)] if row < 39 else [(0, 40)]
    g = graph(edges)
    plan = bind_route_group(g, "→".join(["战"] * 39 + ["首领"]))
    assert len(plan.states) == len(g.nodes) == 80
    count = {}
    for i in sorted(
        plan.states, key=lambda i: plan.states[i].position[1], reverse=True
    ):
        count[i] = (
            1
            if i in plan.accepting
            else sum(count[e.target] for e in plan._outgoing[i])
        )
    assert count[next(iter(plan.cursor))] == 2**39


def test_real_env_binding_and_queries_have_no_rng_or_event_side_effects():
    env = SpireEnv().reset(0)
    assert env.rm is not None
    before = (
        deepcopy(env.visible_map()),
        env.rm.rng_counters(),
        env.phase,
        env.rm.map_coord(),
    )
    plan = env.set_route_group("候选1")
    saved = deepcopy(plan)
    assert env.route_group_actions() == []  # 先古事件阶段不能偷偷 materialize_event。
    summary = env.route_group_summary()
    assert summary is not None and summary["status"] == "active"
    assert (
        env.visible_map(),
        env.rm.rng_counters(),
        env.phase,
        env.rm.map_coord(),
    ) == before
    assert env.route_group == saved


def test_supplied_public_graph_avoids_any_second_map_read_and_summary_is_pure(
    monkeypatch,
):
    env = SpireEnv().reset(0)
    plan = env.set_route_group(1)
    public = public_map_from_env(env)
    before = deepcopy(plan)
    changed = replace(public, flight_charges_left=public.flight_charges_left + 1)

    def forbidden(*args, **kwargs):
        raise AssertionError("不应重复读取公开图")

    monkeypatch.setattr(env, "visible_map", forbidden)
    preview = env.route_group_summary(public_graph=changed)
    assert preview is not None and preview["status"] == "invalid"
    assert env.route_group == before and plan.status == "active"
    again = env.route_group_summary(public_graph=public)
    assert again is not None and again["status"] == "active"
    # route_view 使用同次 visible/public_graph，不再读取 env.visible_map。
    visible = SpireEnv().reset(0).visible_map()
    assert visible is not None
    view = route_view(env, visible, Descriptions(), public_graph=public)
    assert "已选路线组" in view["planned_route"] and env.route_group == before


def test_real_group_rejects_ambiguous_step_and_explicit_move_retains_remainder():
    env = finish_opening(SpireEnv().reset(0))
    left = "A→?→店→战→战→?→?→精→宝1→火→战→精→战→战→火1→首领"
    right = "C→战→战→?→战→火→战→火→宝4→?→精→火→战→精→火3→首领"
    plan = env.set_route_group(f"({left})/({right})")
    assert {step.position for step in plan.next_steps} == {(0, 1), (6, 1)}
    actions = env.route_group_actions()
    assert {a["col"] for a in actions} == {0, 6}
    twin = env.clone()
    before_cursor = plan.cursor
    with pytest.raises(ValueError, match="多个合法首步"):
        env.step_route_group()
    assert plan.cursor == before_cursor
    assert env.rm is not None and twin.rm is not None
    assert env.rm.map_coord() == twin.rm.map_coord()
    action = next(a for a in actions if a["col"] == 0)
    env.step(action)
    assert env.rm is not None and env.rm.map_coord() == (0, 1) and env.in_combat
    assert (
        plan.current == (0, 1)
        and plan.cursor != before_cursor
        and plan.status == "active"
    )
    assert twin.route_group is not None
    assert (
        twin.route_group.current == (3, 0) and twin.route_group.cursor == before_cursor
    )
    assert env.route_group_actions() == []
    summary = env.route_group_summary(compact=True)
    assert (
        summary is not None
        and summary["remaining_expression"] == ""
        and "计划" in summary["text"]
    )
    with pytest.raises(ValueError, match="map_choice"):
        env.step_route_group()


def test_real_normal_step_and_teacher_native_step_both_follow_group_cursor():
    env = finish_opening(SpireEnv().reset(23))
    env.set_route_group(1)
    action = env.route_group_actions()[0]
    twin = env.clone()
    env.step(action)
    assert env.route_group is not None and env.rm is not None
    assert env.route_group.current == env.rm.map_coord()

    class NativeOneStep:
        def step(self, rm):
            rm.take_action(action)
            return {"action": action}

    teacher = Teacher(seed=0, sims=10, boss_sims=10)
    teacher.agent = NativeOneStep()
    teacher.step(twin)
    assert twin.route_group is not None and twin.rm is not None
    assert twin.route_group.current == twin.rm.map_coord()
    assert twin.route_group.cursor == env.route_group.cursor


def test_real_flight_step_updates_resource_cursor_after_engine_consumes_one_charge():
    # 独立定位夹具用于验证真实移动扣费；不作为整局基线。
    env = SpireEnv().reset(0, neow_start=False)
    assert env.rm is not None
    env.rm.force_add_relic("WINGED_BOOTS")
    env.rm.debug_place_on_map(
        act=1, col=0, row=1, visited=[(0, 1)], act_floor=1, total_floor=1
    )
    public = public_map_from_env(env)
    encoded = encode_map(public)
    assert public.current is not None
    first = next(
        p
        for p in sorted(public.nodes)
        if p[1] == public.current[1] + 1
        and p not in public.nodes[public.current].children
    )
    path = [first]
    while public.nodes[path[-1]].children:
        path.append(min(public.nodes[path[-1]].children))
    expression = "→".join(
        encoded.aliases.get(p, KINDS[public.nodes[p].kind])
        + ("〔飞1〕" if i == 0 else "")
        for i, p in enumerate(path)
    )
    plan = env.set_route_group(expression)
    assert env.flight_charges_left == 3
    actions = env.route_group_actions()
    assert len(actions) == 1 and actions[0]["col"] == first[0]
    action = env.step_route_group()
    assert action == actions[0]
    assert env.flight_charges_left == plan.flights_left == 2
    assert env.rm.map_coord() == plan.current == first and plan.status == "active"


def test_real_deviation_is_not_a_new_candidate_lookup():
    env = finish_opening(SpireEnv().reset(0))
    plan = env.set_route_group(1)
    outside = next(
        a
        for a in env.legal_actions()
        if a["action"] == "move" and a not in env.route_group_actions()
    )
    env.step(outside)
    assert plan.status == "deviated" and "偏离" in plan.reason
    assert plan.source == "候选1" and env.route_group_actions() == []
    summary = env.route_group_summary()
    assert summary is not None and summary["status"] == "deviated"


def test_cross_act_or_teleport_preview_is_invalid_without_query_mutation():
    env = finish_opening(SpireEnv().reset(0))
    plan = env.set_route_group(1)
    before = deepcopy(plan)
    assert env.rm is not None
    env.rm.debug_place_on_map(
        act=2, col=3, row=0, visited=[], act_floor=0, total_floor=17
    )
    preview = env.route_group_summary()
    assert preview is not None and preview["status"] == "invalid"
    assert env.route_group == before
    # 实际动作记录才使原计划失效，查询不根据新地图重解释候选1。
    env._record_movement(None, None)
    assert plan.status == "invalid" and plan.source == "候选1"


def test_coordinate_plan_and_group_plan_are_mutually_exclusive_and_atomic():
    env = SpireEnv().reset(0)
    env.set_route_plan([(3, 0), (0, 1)])
    with pytest.raises(ValueError):
        env.set_route_group("精→首领")
    assert env.route_plan == ((3, 0), (0, 1)) and env.route_group is None
    plan = env.set_route_group(1)
    assert env.route_plan == () and env.route_plan_act is None
    with pytest.raises(ValueError):
        env.set_route_plan([(False, 1)])
    assert env.route_group is plan
    with pytest.raises(ValueError):
        env.set_route_group("战→引9\n引9：不存在房间")
    assert env.route_group is plan
    env.set_route_plan([(3, 0), (0, 1)])
    assert env.route_group is None and env.route_plan_act == 1
    env.set_route_group(1)
    env.reset(23)
    assert env.route_group is None and env.route_plan == ()


def test_formal_candidate_expression_and_number_have_identical_first_steps():
    env = finish_opening(SpireEnv().reset(23))
    view = map_presentation(public_map_from_env(env))
    assert len(view["route_candidates"]) == 10
    for candidate in view["route_candidates"]:
        by_id = env.set_route_group(candidate["index"])
        by_expr = env.set_route_group(candidate["expression"])
        assert by_id.next_steps == by_expr.next_steps
        assert paths(by_id) == paths(by_expr)


def test_battle_route_view_contains_only_plan_summary_not_full_remainder():
    env = finish_opening(SpireEnv().reset(0))
    env.set_route_group(1)
    env.step_route_group()
    summary = env.route_group_summary(compact=True)
    visible = env.visible_map()
    assert visible is not None and summary is not None
    view = route_view(
        env, visible, Descriptions(), public_graph=public_map_from_env(env)
    )
    assert summary["text"] in view["planned_route"]
    assert "引1：" not in view["planned_route"]
    assert "已选路线组（计划" in view["planned_route"]
