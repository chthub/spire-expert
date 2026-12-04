"""紧凑布局的具体路线、分段显示和末火投影；不改变执行图。"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from functools import cache
from itertools import combinations, pairwise, product
from typing import Any

from sim.map_candidates import COUNTED_KINDS, RouteState, _transitions
from sim.mapfmt import (
    KINDS,
    Coord,
    PublicMap,
    _chest_cut,
    room_label,
    terminal_campfire_labels,
)

CANDIDATE_LIMIT = 10
FRONT, BACK, WHOLE = "前半程", "后半程", "全程"
NUMBER_FIELDS = {FRONT: FRONT, BACK: BACK, WHOLE: "候选"}
type Path = tuple[Coord, ...]
type Route = tuple[tuple[Coord, ...], ...]
type Segments = dict[str, tuple[Route, ...]]
# 给压缩后空出的行找后续候选，同时给飞鞋地图的搜索设上限。
RANK_WINDOW = 8 * CANDIDATE_LIMIT


def terminal_fires(graph: PublicMap) -> frozenset[Coord]:
    """只在入场无选择时抽象；飞鞋、实际分岔或异常地图保留坐标。"""
    if not graph.nodes or graph.flight_charges_left:
        return frozenset()
    fires = frozenset(terminal_campfire_labels(graph))
    if fires:
        row = next(iter(fires))[1]
        if any(len(node.children) != 1 or node.children[0] not in fires
               for p, node in graph.nodes.items() if p[1] == row - 1):
            return frozenset()
    return fires


def _ranked_and_chest_paths(
    graph: PublicMap, first_columns: frozenset[int], cut: int | None,
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    bosses = [p for p, node in graph.nodes.items() if node.kind == "Boss"]
    if not bosses or graph.current is None or not first_columns:
        return (), ()
    last_row = max(p[1] for p in bosses)
    finals = {p for p in bosses if p[1] == last_row}
    start, outgoing = _transitions(graph, finals)

    @cache
    def best(state: RouteState) -> tuple[tuple[int, int, Path], ...]:
        if state.position in finals:
            return ((0, 0, (state.position,)),)
        paths = []
        for move in outgoing[state]:
            target = move.target.position
            if state == start and target[0] not in first_columns:
                continue
            fire = graph.nodes[target].kind == "RestSite"
            paths.extend((score - fire, cost + move.flight_cost, (state.position, *path))
                         for score, cost, path in best(move.target))
        return tuple(sorted(paths)[:RANK_WINDOW])

    ranked = tuple(path for _, _, path in best(start) if len(path) > 1)
    if cut is None or start.position[1] >= cut or not ranked:
        return ranked, ()

    # 每种剩余飞鞋次数都保留最佳前段；全局前若干条可能都不经过某个宝箱。
    prefixes: dict[RouteState, tuple[int, int, Path]] = {start: (0, 0, (start.position,))}
    chest_paths: dict[Coord, tuple[tuple[int, int, Path], Path]] = {}
    for state in sorted(outgoing, key=lambda s: s.position[1]):
        if state not in prefixes or state.position[1] > cut:
            continue
        score, spent, path = prefixes[state]
        if state.position[1] == cut:
            suffixes = best(state)
            if suffixes:
                entry = prefixes[state], (*path, *suffixes[0][2][1:])
                prior = chest_paths.get(state.position)
                if prior is None or entry < prior:
                    chest_paths[state.position] = entry
            continue
        for move in outgoing[state]:
            target = move.target.position
            if state == start and target[0] not in first_columns:
                continue
            prefix = score - (graph.nodes[target].kind == "RestSite"), spent + move.flight_cost, (*path, target)
            previous = prefixes.get(move.target)
            if previous is None or prefix < previous:
                prefixes[move.target] = prefix
    reserved = tuple(chest_paths[p][1] for p in sorted(chest_paths))
    return ranked, reserved


def _merge_diamonds(graph: PublicMap, rows: tuple[Route, ...]) -> tuple[Route, ...]:
    """只合并同前驱、同后继的普通边；其余各行选项必须完全一样。"""
    merged = list(rows)
    while True:
        for i, j in combinations(range(len(merged)), 2):
            a, b = merged[i], merged[j]
            differences = [k for k, (left, right) in enumerate(zip(a, b, strict=True)) if left != right]
            if not differences:
                del merged[j]
                break
            if len(differences) != 1:
                continue
            k = differences[0]
            if k == 0 or k == len(a) - 1 or len(a[k - 1]) != 1 or len(a[k + 1]) != 1:
                continue
            choices = tuple(dict.fromkeys(a[k] + b[k]))
            before, after = a[k - 1][0], a[k + 1][0]
            if not all(c in graph.nodes[before].children and after in graph.nodes[c].children for c in choices):
                continue
            merged[i] = (*a[:k], choices, *a[k + 1:])
            del merged[j]
            break
        else:
            return tuple(merged)


def candidate_segments(graph: PublicMap, full_graph: PublicMap, columns: frozenset[int]) -> Segments:
    """先保留每个宝箱的最佳可拼接路段，再按原排名填充。"""
    cut = _chest_cut(full_graph)
    paths, reserved = _ranked_and_chest_paths(graph, columns, cut)
    if not paths:
        return {}

    def split(path: Path) -> dict[str, Path]:
        if cut is None:
            return {WHOLE: path}
        if path[0][1] >= cut:
            return {BACK: path}
        index = cut - path[0][1]
        return {FRONT: path[:index + 1], BACK: path[index:]}

    out: Segments = dict.fromkeys(split(paths[0]), ())
    for path in (*reserved, *paths):
        entry = split(path)
        additions = {}
        for part, path in entry.items():
            if any(all(p in choices for p, choices in zip(path, row, strict=True)) for row in out[part]):
                continue
            row = tuple((p,) for p in path)
            additions[part] = _merge_diamonds(graph, (*out[part], row))
        if all(len(rows) <= CANDIDATE_LIMIT for rows in additions.values()):
            out.update(additions)
    return out


def covered_paths(segments: Segments, graph: PublicMap) -> set[Path]:
    """预览用：展开已展示行，统计可拼接且总飞鞋预算合法的不同路线。"""
    if not segments:
        return set()
    if FRONT in segments:
        routes = ((*front, *back[1:]) for front in segments[FRONT] for back in segments[BACK]
                  if front[-1] == back[0])
    else:
        routes = iter(next(iter(segments.values())))
    return {path for route in routes for path in product(*route)
            if sum(b not in graph.nodes[a].children for a, b in pairwise(path)) <= graph.flight_charges_left}


def candidate_rows(
    graph: PublicMap, segments: Segments, *, full_graph: PublicMap, ranges: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """汇合房按本幕完整公开图的普通边标坐标；保留末火和既有消歧规则。"""
    incoming = Counter(child for node in full_graph.nodes.values() for child in node.children)
    abstract = terminal_fires(graph)
    out = {}
    for section, paths in segments.items():
        tokens = []
        for route in paths:
            labels = []
            # 连续后段从宝箱写起；其余段隐藏当前位置，从下一房写起。
            offset = int(graph.nodes[route[0][0]].kind != "Treasure")
            for i in range(offset, len(route)):
                options = route[i]
                kinds = [graph.nodes[p].kind for p in options]
                labels.append([
                    (pos, room_label(kind, pos) if (pos not in abstract and
                     (i <= 1 or kind in {"Treasure", "Boss"} or incoming[pos] > 1
                      or kinds.count(kind) > 1)) else KINDS[kind],
                     "〔飞1〕" if i > 0 and pos not in graph.nodes[route[i - 1][0]].children else "")
                    for pos, kind in zip(options, kinds, strict=True)
                ])
            tokens.append(labels)

        def render(labels):
            return "→".join("/".join(label + cost for _, label, cost in options) for options in labels)
        while True:
            groups: dict[str, list[int]] = defaultdict(list)
            for i, labels in enumerate(tokens):
                groups[render(labels)].append(i)
            collisions = [ids for ids in groups.values() if len(ids) > 1]
            if not collisions:
                break
            for ids in collisions:
                index = next(j for j in range(len(tokens[ids[0]]))
                             if len({tuple(p for p, _, _ in tokens[i][j]) for i in ids}) > 1)
                for i in ids:
                    tokens[i][index] = [(p, room_label(graph.nodes[p].kind, p), cost)
                                        for p, _, cost in tokens[i][index]]
        rows = []
        for i, (route, labels) in enumerate(zip(paths, tokens, strict=True), 1):
            counts = " ".join(f"{label}{_count_kind(graph, route, kind, ranges=ranges)}" for label, kind in
                              zip("火精店问怪", COUNTED_KINDS, strict=True))
            rows.append({"编号": i, "说明": f"{render(labels)} | {counts}"})
        out[section] = rows
    return out


def _count_kind(graph: PublicMap, route: Route, kind: str, *, ranges: bool) -> str:
    fixed = 0
    varying = []
    split = 0
    for options in route[1:]:
        split += len(options) > 1
        values = [int(graph.nodes[p].kind == kind) for p in options]
        if len(set(values)) == 1:
            fixed += values[0]
        else:
            varying.append((split, values))
    if not varying:
        return str(fixed)
    if ranges:
        return f"{fixed + sum(min(v) for _, v in varying)}–{fixed + sum(max(v) for _, v in varying)}"
    if split == 1:
        return "/".join(str(fixed + v) for v in varying[0][1])
    return str(fixed) + "".join(f"+第{i}岔" + "/".join(map(str, values)) for i, values in varying)


def join_segments(segments: Segments, numbers: dict[str, int]) -> Route:
    """本页编号解析为保留菱形的路线；两段仅在同一宝箱拼接。"""
    if not segments or numbers.keys() != {NUMBER_FIELDS[part] for part in segments}:
        raise ValueError("请按本页填写全部路段编号")
    picked = []
    for part, paths in segments.items():
        number = numbers[NUMBER_FIELDS[part]]
        if type(number) is not int or not 1 <= number <= len(paths):
            raise ValueError(f"{part}编号不在本次列表中")
        picked.append(paths[number - 1])
    if len(picked) == 1:
        return picked[0]
    front, back = picked
    if front[-1] != back[0]:
        raise ValueError("前半程和后半程的宝箱坐标不匹配")
    return (*front, *back[1:])


def route_text(graph: PublicMap, path: Sequence[Coord]) -> str:
    return " ".join(room_label(graph.nodes[p].kind, p) for p in path)
