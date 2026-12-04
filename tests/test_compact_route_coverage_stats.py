"""列全候选的独立核对：宝箱拼接、两房配对、真实地图与对照预览。"""

from itertools import product

from scripts.compact_route_coverage_stats import (
    act_graph,
    all_segments,
    cap_hits,
    distributions,
    expand_two_room,
    merge_two_rooms,
    reachable_from,
)
from sim.actions import plan_menu, prepare_actions
from sim.compact_route_variants import complete_candidates, join_variant
from sim.compact_routes import BACK, FRONT, WHOLE, _merge_diamonds, covered_paths
from sim.env import SpireEnv
from sim.json_samples import finish_neow
from sim.map_view import public_map_from_env
from sim.mapfmt import PublicMap, PublicNode


def test_split_counts_only_combinations_through_same_chest():
    start = (3, 0)
    left, right = (1, 1), (4, 1)
    a, b = (1, 2), (4, 2)
    c, d, e = (1, 3), (2, 3), (4, 3)
    boss = (3, 4)
    full = PublicMap({start: PublicNode(start, "Ancient", (left, right)),
                      left: PublicNode(left, "Monster", (a, b)), right: PublicNode(right, "Monster", (b,)),
                      a: PublicNode(a, "Treasure", (c, d)), b: PublicNode(b, "Treasure", (e,)),
                      c: PublicNode(c, "Monster", (boss,)), d: PublicNode(d, "Monster", (boss,)),
                      e: PublicNode(e, "Monster", (boss,)), boss: PublicNode(boss, "Boss", ())}, start)
    rows, n = all_segments(full, full, columns=frozenset({1, 4}))
    assert {k: len(v) for k, v in rows.items()} == {FRONT: 3, BACK: 3}
    assert n == len(covered_paths(rows, full)) == 4
    rows, n = all_segments(full, full, columns=frozenset({4}))
    assert n == 1 and rows == {FRONT: (((start,), (right,), (b,)),), BACK: (((b,), (e,), (boss,)),)}
    partial = reachable_from(full, e)
    assert all_segments(partial, full, columns=frozenset({3})) == ({BACK: (((e,), (boss,)),)}, 1)


def test_two_room_merge_keeps_pairs_and_single_room_diamonds():
    start, a, b, c, d, merge, e, f, boss = (3, 0), (1, 1), (4, 1), (1, 2), (4, 2), (3, 3), (1, 4), (4, 4), (3, 5)
    full = PublicMap({start: PublicNode(start, "Ancient", (a, b)),
                      a: PublicNode(a, "Monster", (c,)), b: PublicNode(b, "Monster", (d,)),
                      c: PublicNode(c, "Unknown", (merge,)), d: PublicNode(d, "Monster", (merge,)),
                      merge: PublicNode(merge, "Monster", (e, f)), e: PublicNode(e, "Elite", (boss,)),
                      f: PublicNode(f, "Monster", (boss,)), boss: PublicNode(boss, "Boss", ())}, start)
    rows, n = all_segments(full, full, columns=frozenset({1, 4}))
    current = _merge_diamonds(full, rows[WHOLE])
    assert n == len(rows[WHOLE]) == 4 and len(current) == 2
    hypothetical = merge_two_rooms({WHOLE: current})[WHOLE]
    assert len(hypothetical) == 1
    expected = {(start, *first, merge, last, boss) for first, last in product(((a, c), (b, d)), (e, f))}
    assert expand_two_room(hypothetical) == expected


def test_complex_map_has_no_row_cap_and_covers_all_physical_paths():
    env = finish_neow(SpireEnv().reset(65, "Ironclad", 0, mode="agent"))
    menu = plan_menu(prepare_actions(env, map_layout="compact", full_plan_map=True), "制定本幕计划路线", None)
    paths = menu.variant_paths
    assert list(paths) == [FRONT, BACK] and sum(map(len, paths.values())) > 40
    assert "原生路线" not in menu.snapshot and "地图范围" not in menu.snapshot
    graph = public_map_from_env(env)
    raw, count = all_segments(graph, public_map_from_env(env, full=True),
                              columns=frozenset(a["col"] for a in menu.plan_moves))
    actual = {path for i, front in enumerate(paths[FRONT], 1) for j, back in enumerate(paths[BACK], 1)
              if front[-1] == back[0] for path in expand_two_room((join_variant(paths, {FRONT: i, BACK: j}),))}
    assert actual == covered_paths(raw, graph) and len(actual) == count


def test_double_boss_route_ends_at_last_boss():
    env = SpireEnv().reset(20, ascension=10, mode="agent")
    graph = act_graph(env, 3)
    assert graph.current is not None
    rows, n = all_segments(graph, graph, columns=frozenset(p[0] for p in graph.nodes[graph.current].children))
    boss_rows = sorted(p[1] for p, node in graph.nodes.items() if node.kind == "Boss")
    assert len(boss_rows) == 2 and all(route[-1][0][1] == boss_rows[-1] for route in rows[BACK])
    assert n == len(covered_paths(rows, graph))
    paths = complete_candidates(graph, graph, frozenset(p[0] for p in graph.nodes[graph.current].children),
                                cut="two", two_room=True)
    assert all(route[-1] in {p for p, node in graph.nodes.items() if node.kind == "Boss" and p[1] == boss_rows[-1]}
               for route in expand_two_room(paths[BACK]))


def test_distribution_and_cap_include_exact_boundary():
    assert distributions([8, 2, 4, 6]) == [2, 2, 4, 6, 8, 8, 8]
    assert cap_hits([9, 10, 11, 40, 41]) == [2, 3, 3, 3, 3, 3, 3, 4]
