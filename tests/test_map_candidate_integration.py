"""真实地图的独立穷举真值；生产候选算法不得依赖这种全路径枚举。"""

from __future__ import annotations

import re
from collections import defaultdict
from copy import deepcopy

import pytest

from sim.env import SpireEnv
from sim.map_candidates import SupplyStop, generate_route_candidates
from sim.map_view import public_map_from_env
from sim.mapfmt import KINDS, Coord, PublicMap, encode_map

_SUPPLY = {"RestSite", "Treasure", "Boss"}
_COUNTS = ("RestSite", "Elite", "Shop", "Unknown", "Monster")


def _small_oracle(graph: PublicMap):
    """这两张固定小图只有97/176条路径，测试中完整枚举以核查top-k组。"""
    assert graph.current is not None
    first_boss_row = min(p[1] for p, node in graph.nodes.items() if node.kind == "Boss")
    first_boss = {
        p
        for p, node in graph.nodes.items()
        if node.kind == "Boss" and p[1] == first_boss_row
    }
    last_campfires = {
        p for p, node in graph.nodes.items() if p[1] == first_boss_row - 1
    }
    assert len(first_boss) == 1
    assert all(
        graph.nodes[p].kind == "RestSite" and set(graph.nodes[p].children) == first_boss
        for p in last_campfires
    )
    groups: dict[tuple[SupplyStop, ...], list[tuple[Coord, ...]]] = defaultdict(list)

    def walk(p: Coord, prefix: tuple[Coord, ...]):
        path = (*prefix, p)
        if not graph.nodes[p].children:
            assert graph.nodes[p].kind == "Boss"
            signature = tuple(
                SupplyStop(
                    graph.nodes[q].kind, q[1], None if q in last_campfires else q
                )
                for q in path[1:]
                if graph.nodes[q].kind in _SUPPLY
            )
            groups[signature].append(path)
        else:
            for q in graph.nodes[p].children:
                walk(q, path)

    walk(graph.current, ())
    return groups


@pytest.mark.parametrize(
    "seed,total,fire_counts", [(0, 97, [4, 4, 3, 3, 3]), (23, 176, [4, 3, 3, 3, 3])]
)
def test_real_top_five_groups_match_independent_complete_oracle(
    seed, total, fire_counts
):
    graph = public_map_from_env(SpireEnv().reset(seed))
    native = encode_map(graph)
    before_graph = deepcopy(graph)
    before_aliases = dict(native.aliases)
    before_chests = dict(native.chests)
    families = generate_route_candidates(
        graph,
        k=5,
        aliases=native.aliases,
        chests=native.chests,
        final_campfires=native.final_campfires,
    )
    oracle = _small_oracle(graph)
    assert sum(map(len, oracle.values())) == total

    def score(signature):
        return sum(stop.kind == "RestSite" for stop in signature)

    expected = sorted(
        oracle,
        key=lambda signature: (
            -score(signature),
            tuple(
                (s.row, s.kind, -1 if s.position is None else s.position[0])
                for s in signature
            ),
        ),
    )[:5]
    assert [family.skeleton for family in families.routes] == expected
    assert [family.campfires for family in families.routes] == fire_counts
    for family in families.routes:
        members = oracle[family.skeleton]
        assert family.path_count == len(members)
        assert set(family.first_steps) == {path[1] for path in members}
        # 关键坐标只改变显示，不改变同层末火归组或任何物理路径。
        expected_positions = set(family.first_steps) | {
            p
            for path in members
            for p in path[1:]
            if graph.nodes[p].kind in {"Treasure", "Boss"}
            or p in native.final_campfires
        }
        shown_positions = {
            (int(c), int(r))
            for c, r in re.findall(r"\((\d+),(\d+)\)", family.expression)
        }
        assert shown_positions == expected_positions
        for p in family.first_steps:
            assert f"{KINDS[graph.nodes[p].kind]}({p[0]},{p[1]})" in family.expression
        assert re.search(r"宝\d+|火\d+", family.expression) is None
        assert family.min_flights == family.max_flights == 0
        expected_counts = {}
        for kind in _COUNTS:
            values = [
                sum(graph.nodes[p].kind == kind for p in path[1:]) for path in members
            ]
            expected_counts[kind] = (min(values), max(values))
        assert family.room_counts == expected_counts
    assert any(family.path_count > 1 for family in families.routes)
    assert any("/" in family.expression for family in families.routes)
    assert (
        graph == before_graph
        and native.aliases == before_aliases
        and native.chests == before_chests
    )
    if seed == 23:
        # 两个4火尾部合为1个骨架，末火虽同层归组，实际坐标与店/战选择仍各自保留。
        assert len(oracle) == 17
        assert [r.path_count for r in families.routes] == [4, 6, 4, 4, 4]
        top = families.routes[0]
        assert "战/?" in top.expression or "?/战" in top.expression
        for p in native.final_campfires:
            if any(p in path for path in oracle[top.skeleton]):
                assert f"火({p[0]},{p[1]})" in top.expression
        assert top.room_counts == {
            "RestSite": (4, 4),
            "Elite": (1, 1),
            "Shop": (0, 1),
            "Unknown": (1, 2),
            "Monster": (6, 8),
        }


def test_library_k_preserves_prefix_between_requested_limits():
    graph = public_map_from_env(SpireEnv().reset(23))
    five = generate_route_candidates(graph, k=5)
    ten = generate_route_candidates(graph, k=10)
    assert len(ten.routes) == 10
    assert [r.skeleton for r in ten.routes[:5]] == [r.skeleton for r in five.routes]
    assert [r.path_count for r in ten.routes[:5]] == [r.path_count for r in five.routes]
