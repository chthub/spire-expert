"""辅助路线组：先分组再 top-k，坐标拓扑/有限飞鞋均与穷举对照。"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace

import pytest

from sim.env import SpireEnv
from sim.map_candidates import (
    RouteChoice,
    RouteExpression,
    RouteLine,
    RouteReference,
    RouteRoom,
    RouteSeries,
    RouteState,
    SupplyStop,
    generate_route_candidates,
)
from sim.map_view import public_map_from_env, public_map_snapshot
from sim.mapfmt import (
    KINDS,
    PublicMap,
    PublicNode,
    encode_map,
    map_from_snapshot,
    terminal_campfire_labels,
)


def make_graph(edges, kinds=None, *, current=(0, 0), flights=0):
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


def rank(skeleton, graph):
    return (
        -sum(stop.kind == "RestSite" for stop in skeleton),
        tuple(
            (stop.row, -1 if stop.position is None else stop.position[0])
            for stop in skeleton
        ),
    )


def skeleton_key(position, graph):
    kind = graph.nodes[position].kind
    if kind not in {"RestSite", "Treasure", "Boss"}:
        return None
    return SupplyStop(
        kind,
        position[1],
        None if position in terminal_campfire_labels(graph) else position,
    )


def enumerate_input(graph):
    """仅供小图真值：枚举合法有限资源路径，每个坐标路径唯一确定飞行成本。"""
    last = max(p[1] for p, n in graph.nodes.items() if n.kind == "Boss")
    finals = {p for p, n in graph.nodes.items() if n.kind == "Boss" and p[1] == last}
    rows = defaultdict(set)
    for p in graph.nodes:
        rows[p[1]].add(p)
    paths = []

    def visit(p, remaining, path):
        if p in finals:
            paths.append(tuple(path))
            return
        normal = set(graph.nodes[p].children)
        targets = normal | (rows[p[1] + 1] if remaining else set())
        for child in targets:
            cost = int(child not in normal)
            visit(child, remaining - cost, [*path, (child, cost)])

    visit(graph.current, graph.flight_charges_left, [])
    grouped = defaultdict(set)
    for path in paths:
        skeleton = tuple(
            stop for p, _ in path if (stop := skeleton_key(p, graph)) is not None
        )
        grouped[skeleton].add(path)
    return dict(sorted(grouped.items(), key=lambda item: rank(item[0], graph)))


def enumerate_family(family):
    """从 AST 解码的状态图枚举，不能偷偷返回输入缓存 moves。"""
    nodes, moves = family.decode()
    outgoing = defaultdict(list)
    for move in moves:
        outgoing[move.source].append(move)
    paths = set()

    def visit(state, path):
        if not outgoing[state]:
            assert nodes[state] == "Boss"
            paths.add(tuple(path))
            return
        for move in outgoing[state]:
            visit(move.target, [*path, (move.target.position, move.flight_cost)])

    visit(family.start, [])
    return paths


def assert_exact(graph, k=5):
    original = deepcopy(graph)
    expected = enumerate_input(graph)
    candidates = generate_route_candidates(graph, k=k)
    assert graph == original
    assert candidates.validate()
    assert [route.skeleton for route in candidates.routes] == list(expected)[:k]
    for family in candidates.routes:
        paths = expected[family.skeleton]
        assert enumerate_family(family) == paths
        assert family.path_count == len(paths)
        assert family.first_steps == tuple(
            sorted({path[0][0] for path in paths}, key=lambda p: (p[1], p[0]))
        )
        assert family.campfires == sum(
            stop.kind == "RestSite" for stop in family.skeleton
        )
        for kind in ("RestSite", "Elite", "Shop", "Unknown", "Monster"):
            values = [
                sum(graph.nodes[p].kind == kind for p, _ in path) for path in paths
            ]
            assert family.room_counts[kind] == (min(values), max(values))
        flights = [sum(cost for _, cost in path) for path in paths]
        assert (family.min_flights, family.max_flights) == (min(flights), max(flights))
        assert all(
            sum(graph.nodes[p].kind == "RestSite" for p, _ in path) == family.campfires
            for path in paths
        )
        assert family.validate(graph)
        assert parse_candidate_expression(family, graph).decode() == family.decode()
    return candidates


def test_monster_unknown_diamond_is_one_complete_family():
    graph = make_graph(
        {(0, 0): [(0, 1), (1, 1)], (0, 1): [(0, 2)], (1, 1): [(0, 2)]},
        {(1, 1): "Unknown"},
    )
    result = assert_exact(graph)
    assert len(result.routes) == 1
    route = result.routes[0]
    assert route.path_count == 2 and route.campfires == 0
    assert route.expression == "战(0,1)/?(1,1)→首领(0,2)"
    assert "辅助候选" in result.text and "?仍为未知房" in result.text
    assert "坐标/资源绑定" not in result.text
    assert "坐标/资源绑定" in result.bindings_text


def test_same_kind_first_steps_all_have_coordinates_without_splitting_family():
    graph = make_graph(
        {
            (0, 0): [(0, 1), (1, 1), (2, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2)],
            (2, 1): [(0, 2)],
            (0, 2): [(0, 3)],
            (0, 3): [(0, 4)],
            (0, 4): [(0, 5)],
            (0, 5): [(0, 6)],
        },
        {(0, 2): "Unknown", (0, 3): "RestSite", (0, 4): "Treasure", (0, 5): "RestSite"},
    )
    result = assert_exact(graph)
    assert len(result.routes) == 1
    route = result.routes[0]
    assert route.first_steps == ((0, 1), (1, 1), (2, 1))
    assert route.path_count == 3
    assert route.expression == (
        "战(0,1)/战(1,1)/战(2,1)→?→火→宝(0,4)→火(0,5)→首领(0,6)"
    )
    assert re.search(r"宝\d+|火\d+", route.expression) is None


def test_correlated_rooms_do_not_create_cross_combinations():
    graph = make_graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(1, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(0, 3)],
        },
        {(1, 1): "Unknown", (0, 2): "Unknown"},
    )
    route = assert_exact(graph).routes[0]
    assert route.path_count == 2
    assert route.expression == "(战(0,1)→?)/(?(1,1)→战)→首领(0,3)"
    assert "战/?→战/?" not in route.expression


def test_shared_entry_with_external_edge_remains_a_real_reference():
    graph = make_graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2), (1, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(0, 3)],
        }
    )
    route = assert_exact(graph).routes[0]
    assert route.path_count == 3
    assert len(route.decode()[0]) == len(graph.nodes)
    assert "引" in route.expression
    for line in route.ast:
        first = (
            line.expression.items[0]
            if isinstance(line.expression, RouteSeries)
            else line.expression
        )
        assert isinstance(first, RouteRoom) and first.state == line.entry


@pytest.mark.parametrize("kind", ["RestSite", "Treasure", "Boss"])
def test_different_nonterminal_supply_positions_are_not_merged(kind):
    graph = make_graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2)],
            (0, 2): [(0, 3)],
        },
        {(0, 1): kind, (1, 1): kind},
    )
    result = assert_exact(graph)
    assert len(result.routes) == 2
    assert all(route.path_count == 1 for route in result.routes)
    assert result.routes[0].skeleton != result.routes[1].skeleton


def test_terminal_campfire_coords_merge_only_as_skeleton_key_and_all_counts_survive():
    graph = make_graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(1, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(1, 3)],
            (0, 3): [(0, 4)],
            (1, 3): [(0, 4)],
        },
        {
            (0, 1): "Elite",
            (1, 1): "Monster",
            (0, 2): "Shop",
            (1, 2): "Unknown",
            (0, 3): "RestSite",
            (1, 3): "RestSite",
        },
    )
    result = assert_exact(graph)
    assert len(result.routes) == 1
    route = result.routes[0]
    assert route.path_count == 2
    assert route.skeleton == (
        SupplyStop("RestSite", 3, None),
        SupplyStop("Boss", 4, (0, 4)),
    )
    assert route.final_campfires == {(0, 3): "火1", (1, 3): "火2"}
    assert len(route.decode()[0]) == len(graph.nodes)
    assert (
        RouteState((0, 3), 0) in route.decode()[0]
        and RouteState((1, 3), 0) in route.decode()[0]
    )
    assert all(isinstance(state.position, tuple) for state in route.decode()[0])
    assert route.room_counts == {
        "RestSite": (1, 1),
        "Elite": (0, 1),
        "Shop": (0, 1),
        "Unknown": (0, 1),
        "Monster": (0, 1),
    }
    assert "商店0—1" in result.text and "极值不保证同时可达" in result.text
    assert "火(0,3)" in route.expression and "火(1,3)" in route.expression
    assert parse_candidate_expression(route, graph).decode() == route.decode()


def test_optional_elite_shop_variants_remain_in_one_nonterminal_supply_family():
    graph = make_graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2)],
            (0, 2): [(0, 3)],
        },
        {(0, 1): "Elite", (1, 1): "Shop", (0, 2): "Treasure"},
    )
    result = assert_exact(graph)
    assert len(result.routes) == 1 and result.routes[0].path_count == 2
    assert result.routes[0].room_counts["Elite"] == (0, 1)
    assert result.routes[0].room_counts["Shop"] == (0, 1)
    assert result.routes[0].expression == "精(0,1)/店(1,1)→宝(0,2)→首领(0,3)"


def test_group_first_then_topk_instead_of_five_paths_then_dedup():
    edges = {(0, 0): [(col, 1) for col in range(8)]}
    edges.update({(col, 1): [(0 if col < 7 else 1, 2)] for col in range(8)})
    edges.update({(0, 2): [(0, 3)], (1, 2): [(0, 3)], (0, 3): [(0, 4)]})
    graph = make_graph(edges, {(0, 2): "RestSite", (1, 2): "RestSite"})
    result = assert_exact(graph, k=2)
    assert [route.path_count for route in result.routes] == [7, 1]


def test_current_campfire_is_not_counted():
    graph = make_graph(
        {(0, 0): [(0, 1)], (0, 1): [(0, 2)]}, {(0, 0): "RestSite", (0, 1): "RestSite"}
    )
    route = assert_exact(graph).routes[0]
    assert route.campfires == 1
    assert route.skeleton == (
        SupplyStop("RestSite", 1, None),
        SupplyStop("Boss", 2, (0, 2)),
    )
    assert route.expression == "火(0,1)→首领(0,2)"


def test_current_is_terminal_campfire_and_all_room_counts_exclude_it():
    graph = make_graph({(0, 0): [(0, 1)]}, {(0, 0): "RestSite"})
    route = assert_exact(graph).routes[0]
    assert route.final_campfires == {(0, 0): "火1"}
    assert route.skeleton == (SupplyStop("Boss", 1, (0, 1)),)
    assert route.campfires == 0 and all(
        span == (0, 0) for span in route.room_counts.values()
    )
    assert route.expression == "首领(0,1)"


def test_already_final_boss_returns_empty_with_reason():
    graph = make_graph({(0, 0): []}, {(0, 0): "Boss"})
    result = generate_route_candidates(graph)
    assert result.routes == ()
    assert "已经是最终首领" in result.reason and result.reason in result.text
    assert result.validate()


def test_double_boss_routes_continue_to_last_boss():
    graph = make_graph(
        {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (0, 2): [(0, 3)]},
        {(0, 1): "RestSite", (0, 2): "Boss", (0, 3): "Boss"},
    )
    route = assert_exact(graph).routes[0]
    assert route.skeleton == (
        SupplyStop("RestSite", 1, None),
        SupplyStop("Boss", 2, (0, 2)),
        SupplyStop("Boss", 3, (0, 3)),
    )
    assert route.expression.endswith("首领(0,2)→首领(0,3)")
    graph.nodes = {
        p: replace(n, current=p == (0, 2), visited=p == (0, 2))
        for p, n in graph.nodes.items()
        if p[1] >= 2
    }
    graph.current = (0, 2)
    route = assert_exact(graph).routes[0]
    assert route.expression == "首领(0,3)" and route.skeleton == (
        SupplyStop("Boss", 3, (0, 3)),
    )


@pytest.mark.parametrize("kinds", [("Elite", "Shop"), ("Shop", "Elite")])
def test_ties_only_use_skeleton_row_column_and_are_dict_order_independent(kinds):
    graph = make_graph(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(1, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(0, 3)],
        },
        {(0, 1): kinds[0], (1, 1): kinds[1], (0, 2): "Treasure", (1, 2): "Treasure"},
    )
    before = assert_exact(graph)
    assert before.routes[0].skeleton[0].position == (0, 2)
    reversed_graph = replace(
        graph,
        nodes={
            p: replace(n, children=n.children[::-1])
            for p, n in reversed(graph.nodes.items())
        },
    )
    after = generate_route_candidates(reversed_graph)
    assert before == after


@pytest.mark.parametrize("k", [0, 1, 2, 5, 9, 100])
def test_arbitrary_nonnegative_k(k):
    graph = make_graph(
        {
            (0, 0): [(c, 1) for c in range(8)],
            **{(c, 1): [(0, 2)] for c in range(8)},
            (0, 2): [(0, 3)],
        },
        {(c, 1): "RestSite" for c in range(8)},
    )
    result = assert_exact(graph, k=k)
    assert len(result.routes) == min(k, 8)
    if k == 0:
        assert "k=0" in result.reason


@pytest.mark.parametrize("k", [-1, True, False, 2.0, "5", None])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="非负整数"):
        generate_route_candidates(make_graph({(0, 0): [(0, 1)]}), k=k)


def test_missing_current_and_boss_raise_clear_errors():
    graph = make_graph({(0, 0): [(0, 1)]})
    graph.current = None
    graph.nodes = {p: replace(n, current=False) for p, n in graph.nodes.items()}
    with pytest.raises(ValueError, match="当前位置"):
        generate_route_candidates(graph)
    graph.current = (0, 0)
    graph.nodes = {p: replace(n, kind="Monster") for p, n in graph.nodes.items()}
    with pytest.raises(ValueError, match="最终首领"):
        generate_route_candidates(graph)
    with pytest.raises(ValueError, match="不能为空"):
        generate_route_candidates(PublicMap({}))


def test_unreachable_last_boss_does_not_stop_at_an_earlier_boss():
    graph = make_graph({(0, 0): [(0, 1)], (1, 2): []}, {(0, 1): "Boss", (1, 2): "Boss"})
    result = assert_exact(graph)
    assert result.routes == () and "无法" in result.reason


def test_finite_flights_keep_resources_and_do_not_create_two_flight_path():
    graph = make_graph(
        {
            (0, 0): [(0, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2)],
            (0, 2): [(0, 3)],
            (0, 3): [(0, 4)],
            (1, 3): [(0, 4)],
        },
        {(1, 1): "Unknown"},
        flights=1,
    )
    route = assert_exact(graph).routes[0]
    assert route.path_count == 3
    assert (route.min_flights, route.max_flights) == (0, 1)
    assert (
        RouteState((0, 2), 0) in route.state_nodes
        and RouteState((0, 2), 1) in route.state_nodes
    )
    assert {move.target.position: move.flight_cost for move in route.first_moves} == {
        (0, 1): 0,
        (1, 1): 1,
    }
    assert "〔飞1〕" in route.expression
    assert all(sum(cost for _, cost in path) <= 1 for path in enumerate_family(route))
    graph.flight_charges_left = 0
    exhausted = assert_exact(graph).routes[0]
    assert exhausted.path_count == 1 and exhausted.max_flights == 0
    assert "〔飞1〕" not in exhausted.expression


def test_terminal_fire_layer_keeps_multiple_coordinates_and_flight_resources():
    graph = make_graph(
        {
            (0, 0): [(0, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(0, 3)],
        },
        {(0, 2): "RestSite", (1, 2): "RestSite"},
        flights=1,
    )
    result = assert_exact(graph)
    assert len(result.routes) == 1 and result.routes[0].path_count == 3
    route = result.routes[0]
    assert route.skeleton[0] == SupplyStop("RestSite", 2, None)
    assert {state for state in route.state_nodes if state.position[1] == 2} == {
        RouteState((0, 2), 0),
        RouteState((0, 2), 1),
        RouteState((1, 2), 0),
    }
    assert (route.min_flights, route.max_flights) == (0, 1)
    assert parse_candidate_expression(route, graph).validate(graph)


def test_invalid_terminal_fire_override_is_rejected_instead_of_forcing_merge():
    graph = make_graph({(0, 0): [(0, 1)], (0, 1): [(0, 2)]}, {(0, 1): "RestSite"})
    labels = terminal_campfire_labels(graph)
    assert generate_route_candidates(
        graph, final_campfires=labels
    ) == generate_route_candidates(graph)
    for wrong in ({}, {(0, 1): "火2"}, {(0, 0): "火1"}):
        with pytest.raises(ValueError, match="末层篝火编号"):
            generate_route_candidates(graph, final_campfires=wrong)


def test_flight_can_add_known_campfire_but_only_next_row():
    edges = {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (1, 1): [(0, 2)], (0, 2): [(0, 3)]}
    graph = make_graph(edges, {(1, 1): "RestSite", (0, 2): "RestSite"}, flights=1)
    result = assert_exact(graph)
    assert result.routes[0].campfires == 2
    assert result.routes[0].first_steps == ((1, 1),)
    assert result.routes[0].first_moves[0].flight_cost == 1
    assert result.routes[0].min_flights == result.routes[0].max_flights == 1
    assert all(
        move.target.position[1] == move.source.position[1] + 1
        for route in result.routes
        for move in route.moves
    )
    assert all(
        move.source.flights_left - move.target.flights_left == move.flight_cost
        for route in result.routes
        for move in route.moves
    )


def test_path_count_and_topk_match_exhaustive_small_random_dags_with_flights():
    rng = random.Random(2131)
    for _ in range(45):
        edges = {(0, 0): [(0, 1)]}
        for row in range(1, 4):
            for col in range(2):
                edges[col, row] = [
                    (c, row + 1) for c in range(2 if row < 3 else 1) if rng.randrange(3)
                ]
        edges[0, 4] = []
        kinds = {
            (c, r): rng.choice(
                ("Monster", "Unknown", "RestSite", "Elite", "Shop", "Treasure")
            )
            for r in range(1, 4)
            for c in range(2)
        }
        for flights in (0, 1, 2):
            graph = make_graph(edges, kinds, flights=flights)
            for k in (1, 3, 7):
                assert_exact(graph, k=k)


def test_exponential_physical_paths_are_counted_by_bounded_state_dp():
    edges = {(0, 0): [(0, 1), (1, 1)]}
    for row in range(1, 40):
        for col in range(2):
            edges[col, row] = [(0, row + 1), (1, row + 1)] if row < 39 else [(0, 40)]
    graph = make_graph(edges)
    result = generate_route_candidates(graph)
    assert len(result.routes) == 1
    assert result.routes[0].path_count == 2**39
    assert result.dp_states == len(graph.nodes)
    assert result.dp_entries == result.dp_states
    assert result.routes[0].validate(graph)
    assert len(result.text) < 5000


def test_no_side_effects_or_hidden_field_reads_and_native_alias_stays_internal():
    graph = make_graph({(0, 0): [(0, 1)], (0, 1): [(0, 2)]}, {(0, 1): "Unknown"})

    class MapWithHiddenFuture(PublicMap):
        @property
        def hidden_future(self):
            raise AssertionError("不应读取隐藏未来")

    graph = MapWithHiddenFuture(
        graph.nodes,
        graph.current,
        graph.name,
        graph.boss_names,
        graph.flight_charges_left,
    )
    before = deepcopy(graph)
    result = generate_route_candidates(graph, aliases={(0, 1): "AM"})
    assert graph == before
    assert "隐藏未来" not in result.text + result.bindings_text
    assert "AM" not in result.text
    assert "下一房入口" not in result.text
    assert result.routes[0].expression == "?(0,1)→首领(0,2)"


def test_decoding_comes_from_ast_and_detects_tampering():
    graph = make_graph({(0, 0): [(0, 1)], (0, 1): [(0, 2)]})
    route = generate_route_candidates(graph).routes[0]
    expected = route.decode()
    stripped = replace(route, state_nodes={}, moves=(), expression="", bindings_text="")
    assert stripped.decode() == expected
    with pytest.raises(ValueError, match="拓扑"):
        stripped.validate()
    with pytest.raises(ValueError, match="计数"):
        replace(route, path_count=99).validate()
    with pytest.raises(ValueError, match="房间数量范围"):
        replace(
            route, room_counts={**route.room_counts, "Monster": (99, 99)}
        ).validate()


def parse_candidate_expression(route, graph):
    """独立解析房型/关键坐标、优先级和飞鞋标记，并从审计绑定恢复资源状态。"""
    sources = route.expression.splitlines()
    bindings = [
        line for line in route.bindings_text.splitlines() if line.startswith("式")
    ]
    assert len(sources) == len(bindings)
    decoded = []
    for i, (source, bound) in enumerate(zip(sources, bindings, strict=True)):
        source = source.split("：", 1)[-1]
        states = [
            (RouteState((int(c), int(r)), int(remaining)), int(cost))
            for c, r, remaining, cost in re.findall(
                r"\((\d+),(\d+);余(\d+);入飞([01])\)", bound
            )
        ]
        if i == 0:
            assert states.pop(0) == (route.start, 0)
        tokens = re.findall(
            r"〔飞1〕|引\d+|(?:先古|首领|[战精火店宝?])(?:\(\d+,\d+\))?|[→/()\[\]]",
            source,
        )
        assert "".join(tokens) == source
        index = atom_index = 0

        def primary(tokens=tokens, states=states) -> RouteExpression:
            nonlocal index, atom_index
            token = tokens[index]
            index += 1
            if token in ("(", "["):
                value = sequence()
                assert tokens[index] == (")" if token == "(" else "]")
                index += 1
                return value
            cost = int(index < len(tokens) and tokens[index] == "〔飞1〕")
            index += cost
            state, bound_cost = states[atom_index]
            atom_index += 1
            assert cost == bound_cost
            if token.startswith("引"):
                return RouteReference(state, cost)
            room = re.fullmatch(r"(先古|首领|[战精火店宝?])(?:\((\d+),(\d+)\))?", token)
            assert room is not None
            label, col, row = room.groups()
            kind = next(k for k, v in KINDS.items() if v == label)
            positioned = (
                state.position in route.first_steps
                or state.position in route.final_campfires
                or kind in {"Treasure", "Boss"}
            )
            assert (col is not None) == positioned
            if col is not None:
                assert (int(col), int(row)) == state.position
            return RouteRoom(state, kind, cost)

        def choice(tokens=tokens) -> RouteExpression:
            nonlocal index
            items = [primary()]
            while index < len(tokens) and tokens[index] == "/":
                index += 1
                items.append(primary())
            return items[0] if len(items) == 1 else RouteChoice(tuple(items))

        def sequence(tokens=tokens) -> RouteExpression:
            nonlocal index
            items = [choice()]
            while index < len(tokens) and tokens[index] == "→":
                index += 1
                items.append(choice())
            return items[0] if len(items) == 1 else RouteSeries(tuple(items))

        expression = sequence()
        assert index == len(tokens) and atom_index == len(states)
        if i == 0:
            expression = RouteSeries(
                (
                    RouteRoom(route.start, graph.nodes[route.start.position].kind),
                    expression,
                )
            )
        decoded.append(RouteLine(route.ast[i].entry, expression))
    return replace(route, ast=tuple(decoded))


@pytest.mark.parametrize("flights", [0, 1, 2])
def test_final_rendering_parses_to_exact_same_legal_resource_graph(flights):
    graph = make_graph(
        {
            (0, 0): [(0, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(0, 2)],
            (0, 2): [(0, 3)],
            (0, 3): [(0, 4)],
            (1, 3): [(0, 4)],
        },
        {(1, 1): "Unknown"},
        flights=flights,
    )
    result = assert_exact(graph)
    for route in result.routes:
        assert parse_candidate_expression(route, graph).decode() == route.decode()
        assert parse_candidate_expression(route, graph).validate(graph)


def all_skeleton_dp(graph):
    """真实小地图的独立不限组数 DP 作为对照，不枚举物理路径。"""
    best = {}
    for p in sorted(graph.nodes, key=lambda p: (p[1], p[0]), reverse=True):
        counts = Counter()
        if graph.nodes[p].kind == "Boss" and not graph.nodes[p].children:
            counts[()] = 1
        for child in graph.nodes[p].children:
            stop = skeleton_key(child, graph)
            prefix = (stop,) if stop is not None else ()
            for signature, count in best[child].items():
                counts[prefix + signature] += count
        best[p] = counts
    return dict(
        sorted(best[graph.current].items(), key=lambda item: rank(item[0], graph))
    )


@pytest.mark.parametrize("seed", [0, 23])
def test_real_seed_top_ten_is_computed_by_dp_not_hardcoded(seed):
    env = SpireEnv().reset(seed)
    snapshot = public_map_snapshot(public_map_from_env(env))
    original_snapshot, original_map = deepcopy(snapshot), deepcopy(env.visible_map())
    graph = map_from_snapshot(snapshot)
    native = encode_map(graph)
    expected = all_skeleton_dp(graph)
    result = generate_route_candidates(
        graph,
        aliases=native.aliases,
        chests=native.chests,
        final_campfires=native.final_campfires,
    )
    assert [route.skeleton for route in result.routes] == list(expected)[:10]
    assert [route.path_count for route in result.routes] == list(expected.values())[:10]
    assert result.routes[0].campfires == 4
    assert all(route.validate(graph) for route in result.routes)
    assert all(
        parse_candidate_expression(route, graph).decode() == route.decode()
        for route in result.routes
    )
    assert graph == map_from_snapshot(snapshot)
    assert snapshot == original_snapshot and env.visible_map() == original_map
    assert len(result.routes) == min(10, len(expected))
    if seed == 23:
        assert "下一房入口" not in result.text
        assert result.routes[0].expression.startswith("战(4,1)→战→战→战/?→战→火")
        assert "(店→火(2,15))/(战→火(0,15))→首领(3,16)" in result.routes[0].expression
        assert len(expected) == 17
        assert [route.campfires for route in result.routes[:5]] == [4, 3, 3, 3, 3]
        assert [route.path_count for route in result.routes[:5]] == [4, 6, 4, 4, 4]
        assert result.routes[0].room_counts == {
            "RestSite": (4, 4),
            "Elite": (1, 1),
            "Shop": (0, 1),
            "Unknown": (1, 2),
            "Monster": (6, 8),
        }
        assert result.routes[1].room_counts["Elite"] == (1, 2)
    else:
        assert len(expected) == 7
        assert [route.campfires for route in result.routes[:5]] == [4, 4, 3, 3, 3]
        assert [route.path_count for route in result.routes[:5]] == [10, 12, 10, 20, 24]
