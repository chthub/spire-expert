"""紧凑选路页的完整分段候选、两房配对与执行绑定。"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache
from itertools import pairwise, product
from typing import Any

from sim.compact_routes import (
    BACK,
    FRONT,
    WHOLE,
    Path,
    Segments,
    _merge_diamonds,
    candidate_rows,
    terminal_fires,
)
from sim.map_candidates import COUNTED_KINDS
from sim.mapfmt import KINDS, Coord, PublicMap, _chest_cut, room_label
from sim.route_groups import RouteGroupPlan, bind_route_group

CUT_LABELS = {
    "two": "两段",
    "min-width": "前段最少房间行",
    "bottleneck": "前段首个公共窄口",
    "both-bottlenecks": "前后段各取首个公共窄口",
    "both-min-widths": "前后段各取最少房间行",
    "first-elite": "首个精英层前",
}
CUT_MODES = tuple(CUT_LABELS)
ROUTE_SECTIONS = ("起步段", "宝箱前中段", "宝箱后中段", "收尾段")
# None 占据两房分支的第二格；分叉第一格保存配对房间。
type Tile = tuple[Path, ...]
type TwoRoomRow = tuple[Tile | None, ...]
type VariantSegments = dict[str, tuple[TwoRoomRow, ...]]

def all_segments(graph: PublicMap, full: PublicMap, *, columns: frozenset[int]) -> tuple[Segments, int]:
    """枚举普通路径，先分段再枚举；全程数由各宝箱两侧路径数相乘后加总。"""
    if graph.flight_charges_left:
        raise ValueError("列全统计只计普通连线，不计飞鞋")
    start = graph.current
    if start is None or not columns:
        raise ValueError("需要当前房间和至少一个合法首步")
    boss_row = max(p[1] for p, n in graph.nodes.items() if n.kind == "Boss")
    finals = frozenset(p for p, n in graph.nodes.items() if p[1] == boss_row and n.kind == "Boss")
    cut = _chest_cut(full)

    @cache
    def paths(p: Coord, goals: frozenset[Coord]) -> tuple[Path, ...]:
        if p in goals:
            return ((p,),)
        return tuple((p, *tail) for c in sorted(graph.nodes[p].children)
                     if p != start or c[0] in columns for tail in paths(c, goals))

    def rank(path: Path):
        return -sum(graph.nodes[p].kind == "RestSite" for p in path[1:]), path

    def singleton(rows):
        return tuple(tuple((p,) for p in path) for path in sorted(rows, key=rank))

    if cut is None or start[1] >= cut:
        tail = paths(start, finals)
        return {WHOLE if cut is None else BACK: singleton(tail)}, len(tail)
    chests = {p: paths(p, finals) for p, n in graph.nodes.items() if p[1] == cut and n.kind == "Treasure"}
    fronts = paths(start, frozenset(p for p, suffix in chests.items() if suffix))
    counts = Counter(path[-1] for path in fronts)
    backs = [path for p in counts for path in chests[p]]
    return {FRONT: singleton(fronts), BACK: singleton(backs)}, sum(n * len(chests[p]) for p, n in counts.items())


def expand_two_room(rows: tuple[TwoRoomRow, ...]) -> set[Path]:
    return {tuple(p for route in choices for p in route)
            for row in rows for choices in product(*(tile for tile in row if tile is not None))}


def merge_two_rooms(rows: Segments) -> dict[str, tuple[TwoRoomRow, ...]]:
    """单房压缩后，合并两条连续、各差两房且立刻相汇的路径。

    两房绑定成同一个选择，不能交叉组合。每次只合并前后都完全相同的两行；
    已有单房分岔不拆开。按位置和已有行序确定地合并至不能再并。
    """
    out = {}
    for section, routes in rows.items():
        merged: list[TwoRoomRow] = [tuple(tuple((p,) for p in options) for options in row) for row in routes]
        while merged:
            changed = False
            for i in range(1, len(merged[0]) - 2):
                buckets: dict[tuple[TwoRoomRow, TwoRoomRow], list[tuple[int, Tile]]] = defaultdict(list)
                for j, row in enumerate(merged):
                    left, a, b, right = row[i - 1:i + 3]
                    if any(tile is None or len(tile) != 1 or len(tile[0]) != 1 for tile in (left, right)) or not a:
                        continue
                    if b is None and len(a[0]) == 2:
                        chunk = a
                    elif len(a) == len(a[0]) == 1 and b is not None and len(b) == len(b[0]) == 1:
                        chunk = ((a[0][0], b[0][0]),)
                    else:
                        continue
                    key = (row[:i], row[i + 2:])
                    for k, previous in buckets[key]:
                        if any(x[0] == y[0] or x[1] == y[1] for x in previous for y in chunk):
                            continue
                        merged[k] = (*key[0], previous + chunk, None, *key[1])
                        del merged[j]
                        changed = True
                        break
                    if changed:
                        break
                    buckets[key].append((j, chunk))
                if changed:
                    break
            if not changed:
                break
        out[section] = tuple(merged)
    return out


def cut_segments(full: PublicMap, rows: Segments, mode: str) -> Segments:
    """仅在固定的地图行设接口；同一坐标拼接等价于原图走法。"""
    if mode not in CUT_MODES:
        raise ValueError("未知候选分段方式")
    result = {}
    for name, routes in rows.items():
        if (mode == "two" or not routes or name == WHOLE
                or (name == BACK and mode not in {"both-bottlenecks", "both-min-widths"})):
            result[name] = routes
            continue
        widths = [len({route[i][0] for route in routes}) for i in range(len(routes[0]))]
        inside = range(1, len(widths) - 1)
        if mode in {"min-width", "both-min-widths"}:
            cut = min(inside, key=lambda i: (widths[i], abs(2 * i + 1 - len(widths)), i), default=None)
        elif mode in {"bottleneck", "both-bottlenecks"}:
            fork = next((i for i, width in enumerate(widths) if width > 1), len(widths))
            cut = next((i for i in inside if i > fork and widths[i] == 1), None)
        else:
            chest = _chest_cut(full)
            assert chest is not None
            elite = min((p[1] for p, n in full.nodes.items() if n.kind == "Elite" and p[1] < chest), default=0)
            cut = elite - 1 - routes[0][0][0][1]
            if cut not in inside:
                cut = None
        if cut is None:
            result[name] = routes
            continue
        a, b = ROUTE_SECTIONS[:2] if name == FRONT else ROUTE_SECTIONS[2:]
        result[a] = tuple(dict.fromkeys(route[:cut + 1] for route in routes))
        result[b] = tuple(dict.fromkeys(route[cut:] for route in routes))
    return result


def variant_routes(graph: PublicMap, rows: Segments, *, two_room: bool) -> VariantSegments:
    compact = {part: _merge_diamonds(graph, routes) for part, routes in rows.items()}
    if two_room:
        return merge_two_rooms(compact)
    return {key: tuple(tuple(tuple((p,) for p in options) for options in route) for route in routes)
            for key, routes in compact.items()}


def move_targets(graph: PublicMap, columns: frozenset[int], *, can_fly: bool) -> tuple[tuple[Coord, ...], tuple[Coord, ...]]:
    """引擎已给出的合法列中，分别取普通连线与下一行非连线房间。"""
    current = graph.current
    if current not in graph.nodes:
        return (), ()
    children = tuple(p for p in graph.nodes[current].children if p[0] in columns)
    flights = tuple(sorted(p for p in graph.nodes
                           if p[1] == current[1] + 1 and p[0] in columns and p not in children)
                    ) if can_fly and graph.flight_charges_left else ()
    return children, flights


def candidate_graph(full: PublicMap, first: tuple[Coord, ...]) -> PublicMap:
    """只在列候选时替换首步边；之后只遍历真实普通连线。"""
    start = full.current
    if start not in full.nodes or not first:
        return replace(full, nodes={}, flight_charges_left=0)
    nodes = {start: replace(full.nodes[start], children=first)}
    pending = list(first)
    while pending:
        p = pending.pop()
        if p not in nodes:
            nodes[p] = full.nodes[p]
            pending.extend(nodes[p].children)
    return replace(full, nodes=nodes, flight_charges_left=0)


def complete_candidates(graph: PublicMap, full: PublicMap, columns: frozenset[int], *,
                        cut: str, two_room: bool) -> VariantSegments:
    """列全指定首步下的路线；无有效宝箱截面时用单段全程。"""
    if graph.current not in graph.nodes or not columns:
        return {}
    last = max((p[1] for p, n in full.nodes.items() if n.kind == "Boss"), default=-1)
    if not any(n.kind == "Boss" and p[1] == last for p, n in graph.nodes.items()):
        return {}
    raw, count = all_segments(graph, full, columns=columns)
    return variant_routes(graph, cut_segments(full, raw, cut), two_room=two_room) if count else {}


def first_rooms(row: TwoRoomRow) -> tuple[Coord, ...]:
    assert row[1] is not None
    return tuple(p[0] for p in row[1])


def _anchor(tile: Tile | None) -> Coord:
    if tile is None or len(tile) != 1 or len(tile[0]) != 1:
        raise ValueError("分段接口必须是单个房间")
    return tile[0][0]


def join_variant(rows: VariantSegments, numbers: dict[str, int]) -> TwoRoomRow:
    if not rows or numbers.keys() != rows.keys():
        raise ValueError("请填写全部路段编号")
    joined: TwoRoomRow = ()
    for part, choices in rows.items():
        index = numbers[part]
        if type(index) is not int or not 1 <= index <= len(choices):
            raise ValueError(f"{part}编号不在本次列表中")
        row = choices[index - 1]
        if joined and _anchor(joined[-1]) != _anchor(row[0]):
            raise ValueError(f"{part}接口坐标不匹配")
        joined = (*joined, *row[1:]) if joined else row
    return joined


def candidate_numbers_for_path(rows: VariantSegments, text: str) -> dict[str, int] | None:
    """脚本把一条带完整坐标的具体路线映射回当前列表编号。"""
    path = tuple((int(x), int(y)) for x, y in re.findall(r"\(([0-9]+),([0-9]+)\)", text))
    numbers = {}
    start = 0
    for part, choices in rows.items():
        for number, row in enumerate(choices, 1):
            if all(tile is None or any(path[start + i:start + i + len(branch)] == branch for branch in tile)
                   for i, tile in enumerate(row)):
                if not start and len(first_rooms(row)) > 1:
                    numbers["首步列"] = path[1][0]
                numbers[part] = number
                start += len(row) - 1
                break
        else:
            return None
    return numbers if start + 1 == len(path) else None


def candidate_variant_rows(graph: PublicMap, full: PublicMap, rows: VariantSegments, *,
                           legacy_counts: bool = False) -> dict[str, list[dict[str, Any]]]:
    # 只有单房分岔时复用原有坐标消歧。
    if set(rows) <= {FRONT, BACK, WHOLE} and all(tile is not None and len(tile[0]) == 1
                                                 for routes in rows.values() for row in routes for tile in row):
        single = {part: tuple(tuple(tuple(p[0] for p in tile) for tile in row if tile is not None) for row in routes)
                  for part, routes in rows.items()}
        return candidate_rows(graph, single, full_graph=full, ranges=not legacy_counts)
    indegree = Counter(p for node in full.nodes.values() for p in node.children)
    fires = terminal_fires(graph)
    result: dict[str, list[dict[str, Any]]] = {}
    for index, (part, routes) in enumerate(rows.items()):
        include_start = index > 0 or bool(routes and graph.nodes[_anchor(routes[0][0])].kind == "Treasure")
        include_end = index < len(rows) - 1

        def expression(row: TwoRoomRow, force: bool = False, *,
                       include_start: bool = include_start, include_end: bool = include_end) -> str:
            text = []
            for i, tile in enumerate(row):
                if tile is None or (not i and not include_start):
                    continue
                # 末火由前一房唯一确定；只合并展示，底层仍绑定原坐标配对。
                common_fire = not legacy_counts and len(tile[0]) == 2 and all(path[-1] in fires for path in tile)
                shown = tuple(path[:1] for path in tile) if common_fire else tile
                kinds = [tuple(graph.nodes[p].kind for p in branch) for branch in shown]
                alternatives = []
                for path, signature in zip(shown, kinds, strict=True):
                    labels = []
                    for j, (p, kind) in enumerate(zip(path, signature, strict=True)):
                        coords = (i + j == 1 or (not i and include_start) or (i == len(row) - 1 and include_end)
                                  or kind in {"Treasure", "Boss"} or indegree[p] > 1 or force or kinds.count(signature) > 1)
                        interface = (not i and include_start) or (i == len(row) - 1 and include_end)
                        labels.append(room_label(kind, p) if coords and (p not in fires or interface) else KINDS[kind])
                    branch = "→".join(labels)
                    alternatives.append(f"({branch})" if len(path) == 2 else branch)
                text.append("/".join(alternatives))
                if common_fire:
                    text.append("火")
            return "→".join(text)

        strings = [expression(row) for row in routes]
        repeated = Counter(strings)
        result[part] = [{"编号": i, "说明": f"{text if repeated[text] == 1 else expression(row, True)} | "
                                         + _variant_counts(graph, row, legacy=legacy_counts)}
                        for i, (row, text) in enumerate(zip(routes, strings, strict=True), 1)]
    return result


def _variant_counts(graph: PublicMap, row: TwoRoomRow, *, legacy: bool) -> str:
    forks = sum(bool(tile and len(tile) > 1) for tile in row[1:])
    text = []
    for label, kind in zip("火精店问怪", COUNTED_KINDS, strict=True):
        fixed, seq = 0, 0
        differences = []
        for tile in row[1:]:
            if tile is None:
                continue
            seq += len(tile) > 1
            values = [sum(graph.nodes[p].kind == kind for p in path) for path in tile]
            if len(set(values)) == 1:
                fixed += values[0]
            else:
                differences.append((seq, values))
        if not legacy:
            low = fixed + sum(min(values) for _, values in differences)
            high = fixed + sum(max(values) for _, values in differences)
            count = str(low) if low == high else f"{low}–{high}"
        elif forks == 1 and differences:
            count = "/".join(str(fixed + value) for value in differences[0][1])
        else:
            count = str(fixed) + "".join(f"+第{i}岔" + "/".join(map(str, values)) for i, values in differences)
        text.append(label + count)
    return " ".join(text)


def bind_variant(graph: PublicMap, act: int, row: TwoRoomRow, columns: set[int], first_col: int | None,
                 *, fly: bool = False) -> RouteGroupPlan:
    tiles = [tile for tile in row if tile is not None]
    if len(tiles) < 2 or graph.current != _anchor(tiles[0]):
        raise ValueError("路线起点不匹配")
    if any(p not in graph.nodes for tile in tiles for path in tile for p in path):
        raise ValueError("路线包含当前不可达的房间")
    if len(tiles[1]) > 1 and first_col is None:
        raise ValueError("候选首步有多个房间，请填写首步列")
    if first_col is not None:
        tiles[1] = tuple(path for path in tiles[1] if path[0][0] == first_col)
    if not tiles[1] or any(p[0][0] not in columns for p in tiles[1]):
        raise ValueError("候选首步不合法")
    if fly and not graph.flight_charges_left:
        raise ValueError("飞鞋次数已用完")
    for i, (previous, tile) in enumerate(pairwise(tiles)):
        if any((b in graph.nodes[a].children) == (fly and i == 0) or b[1] != a[1] + 1
               for a, b in product((p[-1] for p in previous), (p[0] for p in tile))):
            raise ValueError("候选首步或后续连线不合法")
        if any(b not in graph.nodes[a].children for path in tile for a, b in pairwise(path)):
            raise ValueError("候选分岔无普通连线")
    expression = []
    for i, tile in enumerate(tiles[1:]):
        branches = ["→".join(room_label(graph.nodes[p].kind, p) + ("〔飞1〕" if fly and i == j == 0 else "")
                             for j, p in enumerate(path)) for path in tile]
        expression.append("/".join(f"({p})" if len(tile) > 1 and len(tile[0]) == 2 else p for p in branches))
    return bind_route_group(graph, "→".join(expression), act=act, candidate_count=0)
