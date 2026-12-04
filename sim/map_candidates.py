"""按已知篝火数排序的辅助路线组；保留原图，未知房不推测结果。

先按补给骨架分组，再用分层 DAG 的 top-k 动态规划选组。末层篝火以同层键分组，实际坐标始终保留。
不枚举完整路径。飞鞋状态保留剩余次数；仅向下一行的非普通边耗一次。
候选拥有独立坐标 AST 和组内引用，不依赖原生地图别名展开，审计绑定另存。
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from itertools import pairwise

from sim.mapfmt import (
    KINDS,
    Coord,
    PublicMap,
    encode_map,
    room_label,
    terminal_campfire_labels,
)

SUPPLY_KINDS = frozenset({"RestSite", "Treasure", "Boss"})
COUNTED_KINDS = ("RestSite", "Elite", "Shop", "Unknown", "Monster")


@dataclass(frozen=True)
class SupplyStop:
    """补给骨架中的分组键；position=None 仅表示末层营火同层键，绝非物理节点。"""

    kind: str
    row: int
    position: Coord | None


type SupplySkeleton = tuple[SupplyStop, ...]


@dataclass(frozen=True)
class RouteState:
    position: Coord
    flights_left: int


@dataclass(frozen=True)
class RouteMove:
    source: RouteState
    target: RouteState
    flight_cost: int = 0


@dataclass(frozen=True)
class RouteRoom:
    state: RouteState
    kind: str
    arrival_flights: int = 0


@dataclass(frozen=True)
class RouteReference:
    state: RouteState
    arrival_flights: int = 0


@dataclass(frozen=True)
class RouteSeries:
    items: tuple[RouteExpression, ...]


@dataclass(frozen=True)
class RouteChoice:
    items: tuple[RouteExpression, ...]


type RouteExpression = RouteRoom | RouteReference | RouteSeries | RouteChoice


@dataclass(frozen=True)
class RouteLine:
    entry: RouteState
    expression: RouteExpression


@dataclass(frozen=True)
class RouteFamily:
    campfires: int
    path_count: int
    expression: str
    first_steps: tuple[Coord, ...]
    min_flights: int
    max_flights: int
    skeleton: SupplySkeleton
    first_moves: tuple[RouteMove, ...]
    start: RouteState
    state_nodes: dict[RouteState, str]
    moves: tuple[RouteMove, ...]
    terminal_states: tuple[RouteState, ...]
    ast: tuple[RouteLine, ...]
    bindings_text: str
    room_counts: dict[str, tuple[int, int]]
    final_campfires: dict[Coord, str]

    def decode(self) -> tuple[dict[RouteState, str], tuple[RouteMove, ...]]:
        """从坐标/资源绑定 AST 恢复完整组内状态图，不返回缓存 moves。"""
        return _decode(self.ast)

    def validate(self, graph: PublicMap | None = None) -> bool:
        nodes, moves = self.decode()
        if nodes != self.state_nodes or moves != self.moves:
            raise ValueError("路线表达式未恢复完整坐标/飞鞋状态拓扑")
        if graph is not None:
            if graph.current is None or self.start != RouteState(
                graph.current, graph.flight_charges_left
            ):
                raise ValueError("候选起点与当前坐标/飞鞋次数不一致")
            for state, kind in nodes.items():
                if (
                    state.position not in graph.nodes
                    or graph.nodes[state.position].kind != kind
                ):
                    raise ValueError("候选包含输入地图之外的房间")
            for move in moves:
                ordinary = (
                    move.target.position in graph.nodes[move.source.position].children
                )
                if move.flight_cost != int(not ordinary):
                    raise ValueError("飞鞋标记与输入普通边不一致")
        outgoing: dict[RouteState, list[RouteMove]] = defaultdict(list)
        for move in moves:
            if move.source not in nodes or move.target not in nodes:
                raise ValueError("路线存在悬空状态")
            if move.target.position[1] != move.source.position[1] + 1:
                raise ValueError("候选移动必须逐行前进")
            if (
                move.flight_cost not in (0, 1)
                or move.target.flights_left
                != move.source.flights_left - move.flight_cost
                or move.target.flights_left < 0
            ):
                raise ValueError("候选移动超过飞鞋预算")
            outgoing[move.source].append(move)
        terminal = {state for state in nodes if not outgoing[state]}
        if terminal != set(self.terminal_states) or any(
            nodes[state] != "Boss" for state in terminal
        ):
            raise ValueError("候选未完整到达最终首领")
        if graph is not None:
            final_row = max(
                p[1] for p, node in graph.nodes.items() if node.kind == "Boss"
            )
            if any(state.position[1] != final_row for state in terminal):
                raise ValueError("候选未继续到最后一场首领")
        counts: dict[RouteState, int] = {}
        skeletons: dict[RouteState, SupplySkeleton] = {}
        for state in sorted(nodes, key=_state_order, reverse=True):
            if state in terminal:
                counts[state], skeletons[state] = 1, ()
                continue
            keys = []
            counts[state] = 0
            for move in outgoing[state]:
                stop = _supply_stop(
                    move.target.position, nodes[move.target], self.final_campfires
                )
                prefix = (stop,) if stop is not None else ()
                keys.append(prefix + skeletons[move.target])
                counts[state] += counts[move.target]
            if not keys or any(key != keys[0] for key in keys):
                raise ValueError("同一候选合并了不同补给骨架")
            skeletons[state] = keys[0]
        if (
            counts.get(self.start) != self.path_count
            or skeletons.get(self.start) != self.skeleton
        ):
            raise ValueError("路线计数或补给骨架不一致")
        ranges = _room_ranges(nodes, moves, self.start)
        if ranges != self.room_counts:
            raise ValueError("候选房间数量范围不一致")
        if ranges["RestSite"] != (self.campfires, self.campfires):
            raise ValueError("同组候选的篝火数不一致")
        if graph is not None and self.final_campfires != terminal_campfire_labels(
            graph
        ):
            raise ValueError("末层篝火键与公开实际地图不一致")
        flights = [self.start.flights_left - state.flights_left for state in terminal]
        if (min(flights), max(flights)) != (self.min_flights, self.max_flights):
            raise ValueError("候选飞行次数范围不一致")
        first = tuple(sorted(outgoing[self.start], key=_move_order))
        if (
            first != self.first_moves
            or tuple(move.target.position for move in first) != self.first_steps
        ):
            raise ValueError("候选首步信息不一致")
        reached = {self.start}
        for state in sorted(nodes, key=_state_order):
            if state in reached:
                reached.update(move.target for move in outgoing[state])
        if reached != set(nodes):
            raise ValueError("候选混入不可达状态")
        return True


@dataclass(frozen=True)
class CandidateSet:
    routes: tuple[RouteFamily, ...]
    text: str
    bindings_text: str
    graph: PublicMap
    reason: str = ""
    dp_states: int = 0
    dp_entries: int = 0

    def validate(self) -> bool:
        for route in self.routes:
            route.validate(self.graph)
        ranks = [_rank(route.skeleton) for route in self.routes]
        if ranks != sorted(ranks) or len(
            {route.skeleton for route in self.routes}
        ) != len(self.routes):
            raise ValueError("候选分组重复或排序不正确")
        return True


def _order(p: Coord) -> tuple[int, int]:
    return p[1], p[0]


def _state_order(state: RouteState) -> tuple[int, int, int]:
    return (*_order(state.position), -state.flights_left)


def _move_order(move: RouteMove) -> tuple[int, int, int, int, int, int]:
    return (*_state_order(move.source), *_state_order(move.target))


def _supply_stop(
    position: Coord, kind: str, final_campfires: Mapping[Coord, str]
) -> SupplyStop | None:
    if kind not in SUPPLY_KINDS:
        return None
    return SupplyStop(
        kind, position[1], None if position in final_campfires else position
    )


def _rank(skeleton: SupplySkeleton) -> tuple[int, tuple[tuple[int, int], ...]]:
    return (
        -sum(stop.kind == "RestSite" for stop in skeleton),
        tuple(
            (stop.row, -1 if stop.position is None else stop.position[0])
            for stop in skeleton
        ),
    )


def _room_ranges(
    nodes: dict[RouteState, str], moves: tuple[RouteMove, ...], start: RouteState
) -> dict[str, tuple[int, int]]:
    """完整可行状态子图上的后缀 DP，计数排除当前房间；各类型分别取极值。"""
    outgoing: dict[RouteState, list[RouteMove]] = defaultdict(list)
    for move in moves:
        outgoing[move.source].append(move)
    values: dict[RouteState, dict[str, tuple[int, int]]] = {}
    for state in sorted(nodes, key=_state_order, reverse=True):
        values[state] = {}
        for kind in COUNTED_KINDS:
            spans = [
                (
                    values[move.target][kind][0] + int(nodes[move.target] == kind),
                    values[move.target][kind][1] + int(nodes[move.target] == kind),
                )
                for move in outgoing[state]
            ]
            values[state][kind] = (
                (min(lo for lo, _ in spans), max(hi for _, hi in spans))
                if spans
                else (0, 0)
            )
    return values[start]


def _transitions(
    graph: PublicMap, finals: set[Coord]
) -> tuple[RouteState, dict[RouteState, tuple[RouteMove, ...]]]:
    if graph.current is None:
        raise ValueError("生成路线候选需要明确的当前位置")
    start = RouteState(graph.current, graph.flight_charges_left)
    rows: dict[int, list[Coord]] = defaultdict(list)
    for p in sorted(graph.nodes, key=_order):
        rows[p[1]].append(p)
    pending = deque([start])
    outgoing: dict[RouteState, tuple[RouteMove, ...]] = {}
    while pending:
        state = pending.popleft()
        if state in outgoing:
            continue
        p = state.position
        normal = set(graph.nodes[p].children)
        targets = normal | (set(rows[p[1] + 1]) if state.flights_left else set())
        moves = []
        for child in sorted(targets, key=_order) if p not in finals else ():
            cost = int(child not in normal)
            target = RouteState(child, state.flights_left - cost)
            moves.append(RouteMove(state, target, cost))
            pending.append(target)
        outgoing[state] = tuple(moves)
    return start, outgoing


def _top_skeletons(
    graph: PublicMap,
    finals: set[Coord],
    outgoing: dict[RouteState, tuple[RouteMove, ...]],
    k: int,
    final_campfires: Mapping[Coord, str],
) -> dict[RouteState, dict[SupplySkeleton, int]]:
    """每状态保留 k 个不同骨架，同组路径数在截断之前精确相加。

    每条出边 prepend 的补给键是常量，保持子状态的完整总排序；子状态
    第 k 名之外至少已有 k 个不同前置骨架，因此不可能进入全局前 k。
    """
    best = {}
    for state in sorted(outgoing, key=_state_order, reverse=True):
        counts: dict[SupplySkeleton, int] = defaultdict(int)
        if state.position in finals:
            counts[()] = 1
        else:
            for move in outgoing[state]:
                p = move.target.position
                stop = _supply_stop(p, graph.nodes[p].kind, final_campfires)
                prefix = (stop,) if stop is not None else ()
                for skeleton, count in best[move.target].items():
                    counts[prefix + skeleton] += count
        best[state] = dict(sorted(counts.items(), key=lambda item: _rank(item[0]))[:k])
    return best


def _family_graph(
    graph: PublicMap,
    skeleton: SupplySkeleton,
    start: RouteState,
    outgoing: dict[RouteState, tuple[RouteMove, ...]],
    finals: set[Coord],
    final_campfires: Mapping[Coord, str],
) -> tuple[dict[RouteState, str], tuple[RouteMove, ...]]:
    edges: set[RouteMove] = set()
    nodes: dict[RouteState, str] = {}

    @cache
    def compatible(state: RouteState, index: int) -> bool:
        if state.position in finals:
            valid = index == len(skeleton)
            if valid:
                nodes[state] = graph.nodes[state.position].kind
            return valid
        found = False
        for move in outgoing[state]:
            p = move.target.position
            stop = _supply_stop(p, graph.nodes[p].kind, final_campfires)
            if stop is not None and (index == len(skeleton) or stop != skeleton[index]):
                continue
            if compatible(move.target, index + int(stop is not None)):
                edges.add(move)
                nodes[state] = graph.nodes[state.position].kind
                found = True
        return found

    if not compatible(start, 0):
        raise ValueError("已选补给骨架不存在完整兼容路径")
    return nodes, tuple(sorted(edges, key=_move_order))


def _series(*items: RouteExpression) -> RouteExpression:
    flat = tuple(
        child
        for item in items
        for child in (item.items if isinstance(item, RouteSeries) else (item,))
    )
    return flat[0] if len(flat) == 1 else RouteSeries(flat)


def _choice(items: list[RouteExpression]) -> RouteExpression:
    flat = tuple(
        child
        for item in items
        for child in (item.items if isinstance(item, RouteChoice) else (item,))
    )
    return flat[0] if len(flat) == 1 else RouteChoice(flat)


def _entries(expr: RouteExpression) -> tuple[RouteState, ...]:
    if isinstance(expr, (RouteRoom, RouteReference)):
        return (expr.state,)
    if isinstance(expr, RouteSeries):
        return _entries(expr.items[0])
    return tuple(state for item in expr.items for state in _entries(item))


def _arrival(expr: RouteExpression, cost: int) -> RouteExpression:
    if not cost:
        return expr
    if isinstance(expr, RouteRoom):
        return RouteRoom(expr.state, expr.kind, expr.arrival_flights + cost)
    if isinstance(expr, RouteReference):
        return RouteReference(expr.state, expr.arrival_flights + cost)
    if isinstance(expr, RouteSeries):
        return _series(_arrival(expr.items[0], cost), *expr.items[1:])
    return _choice([_arrival(item, cost) for item in expr.items])


@dataclass
class _Block:
    expression: RouteExpression
    children: dict[int, int]


def _compress(
    nodes: dict[RouteState, str], moves: tuple[RouteMove, ...]
) -> tuple[RouteLine, ...]:
    """串行及相同后继的支路归并；共享入口保留组内引用。状态含资源，绝不跨预算合并。"""
    ids = {state: i for i, state in enumerate(sorted(nodes, key=_state_order))}
    blocks = {
        ids[state]: _Block(RouteRoom(state, kind), {}) for state, kind in nodes.items()
    }
    for move in moves:
        blocks[ids[move.source]].children[ids[move.target]] = move.flight_cost
    serial = len(blocks)
    while True:
        parents: dict[int, set[int]] = {i: set() for i in blocks}
        for i, block in blocks.items():
            for child in block.children:
                parents[child].add(i)
        changed = False
        for i, block in list(blocks.items()):
            if len(block.children) == 1:
                child, cost = next(iter(block.children.items()))
                if len(parents[child]) == 1:
                    block.expression = _series(
                        block.expression, _arrival(blocks[child].expression, cost)
                    )
                    block.children = blocks[child].children.copy()
                    del blocks[child]
                    changed = True
                    break
            groups: dict[tuple[tuple[int, int], ...], list[int]] = defaultdict(list)
            for child in sorted(block.children):
                if len(parents[child]) == 1:
                    groups[tuple(sorted(blocks[child].children.items()))].append(child)
            group = next((g for g in groups.values() if len(g) > 1), None)
            if group:
                blocks[serial] = _Block(
                    _choice(
                        [
                            _arrival(blocks[c].expression, block.children[c])
                            for c in group
                        ]
                    ),
                    blocks[group[0]].children.copy(),
                )
                for child in group:
                    del block.children[child]
                    del blocks[child]
                block.children[serial] = 0
                serial += 1
                changed = True
                break
        if not changed:
            break
    parents = {i: set() for i in blocks}
    for i, block in blocks.items():
        for child in block.children:
            parents[child].add(i)
    kept = {i for i in blocks if len(parents[i]) != 1}

    def expand(i: int) -> RouteExpression:
        block = blocks[i]
        if not block.children:
            return block.expression
        tails = []
        for child, cost in sorted(
            block.children.items(),
            key=lambda item: min(
                map(_state_order, _entries(blocks[item[0]].expression))
            ),
        ):
            entries = _entries(blocks[child].expression)
            if child in kept:
                if len(entries) != 1:
                    raise ValueError("虚拟分支不能定义组内节点引用")
                tails.append(RouteReference(entries[0], cost))
            else:
                tails.append(_arrival(expand(child), cost))
        return _series(block.expression, _choice(tails))

    result = []
    for i in sorted(
        kept, key=lambda j: min(map(_state_order, _entries(blocks[j].expression)))
    ):
        entries = _entries(blocks[i].expression)
        if len(entries) != 1:
            raise ValueError("组内引用必须对应实际单入口房间")
        result.append(RouteLine(entries[0], expand(i)))
    return tuple(result)


def _decode(
    lines: tuple[RouteLine, ...],
) -> tuple[dict[RouteState, str], tuple[RouteMove, ...]]:
    nodes: dict[RouteState, str] = {}
    moves: set[RouteMove] = set()
    references: set[RouteState] = set()

    def visit(
        expr: RouteExpression,
    ) -> tuple[set[tuple[RouteState, int]], set[RouteState]]:
        if isinstance(expr, (RouteRoom, RouteReference)):
            if expr.arrival_flights not in (0, 1):
                raise ValueError("单次进入房间仅可消耗零或一次飞鞋")
            if isinstance(expr, RouteRoom):
                if expr.state in nodes and nodes[expr.state] != expr.kind:
                    raise ValueError("同状态的房型定义冲突")
                nodes[expr.state] = expr.kind
            else:
                references.add(expr.state)
            return {(expr.state, expr.arrival_flights)}, {expr.state}
        if not expr.items:
            raise ValueError("路线表达式不允许空分支")
        parts = [visit(item) for item in expr.items]
        if isinstance(expr, RouteChoice):
            return set().union(*(a for a, _ in parts)), set().union(
                *(b for _, b in parts)
            )
        for (_, ends), (starts, _) in pairwise(parts):
            moves.update(RouteMove(a, b, cost) for a in ends for b, cost in starts)
        return parts[0][0], parts[-1][1]

    for line in lines:
        starts, _ = visit(line.expression)
        first = (
            line.expression.items[0]
            if isinstance(line.expression, RouteSeries)
            else line.expression
        )
        if starts != {(line.entry, 0)} or not isinstance(first, RouteRoom):
            raise ValueError("组内定义必须从真实房间开始")
    if references - nodes.keys():
        raise ValueError("缺少组内节点引用定义")
    return nodes, tuple(sorted(moves, key=_move_order))


def _depth(expr: RouteExpression) -> int:
    if isinstance(expr, (RouteRoom, RouteReference)):
        return 0
    return max(
        (
            _depth(item)
            + int(isinstance(expr, RouteChoice) and isinstance(item, RouteSeries))
            for item in expr.items
        ),
        default=0,
    )


def _render(
    expr: RouteExpression, local: dict[RouteState, str], positioned: set[Coord]
) -> str:
    if isinstance(expr, (RouteRoom, RouteReference)):
        value = (
            local[expr.state]
            if isinstance(expr, RouteReference)
            else room_label(expr.kind, expr.state.position)
            if expr.state.position in positioned
            else KINDS[expr.kind]
        )
        return value + ("〔飞1〕" if expr.arrival_flights else "")
    if isinstance(expr, RouteSeries):
        return "→".join(_render(item, local, positioned) for item in expr.items)
    parts = []
    for item in expr.items:
        value = _render(item, local, positioned)
        if isinstance(item, RouteSeries):
            a, b = ("[", "]") if _depth(item) else ("(", ")")
            value = a + value + b
        parts.append(value)
    return "/".join(parts)


def _arrange_terminal_choices(
    expr: RouteExpression, final_campfires: Mapping[Coord, str]
) -> RouteExpression:
    """店/战后接末火的短支路按用户约定显示店支路在前，不改变组排序或图。"""
    if isinstance(expr, (RouteRoom, RouteReference)):
        return expr
    items = tuple(
        _arrange_terminal_choices(item, final_campfires) for item in expr.items
    )
    if isinstance(expr, RouteSeries):
        return RouteSeries(items)
    if len(items) == 2 and all(
        isinstance(item, RouteSeries)
        and len(item.items) == 2
        and isinstance(item.items[0], RouteRoom)
        and isinstance(item.items[1], RouteRoom)
        and item.items[1].state.position in final_campfires
        for item in items
    ):
        kinds = [
            item.items[0].kind
            for item in items
            if isinstance(item, RouteSeries) and isinstance(item.items[0], RouteRoom)
        ]
        if set(kinds) == {"Shop", "Monster"}:
            items = tuple(
                item
                for kind in ("Shop", "Monster")
                for item in items
                if isinstance(item, RouteSeries)
                and isinstance(item.items[0], RouteRoom)
                and item.items[0].kind == kind
            )
    return RouteChoice(items)


def _atoms(expr: RouteExpression) -> list[RouteRoom | RouteReference]:
    if isinstance(expr, (RouteRoom, RouteReference)):
        return [expr]
    return [atom for item in expr.items for atom in _atoms(item)]


def _make_family(
    graph: PublicMap,
    skeleton: SupplySkeleton,
    count: int,
    start: RouteState,
    outgoing: dict[RouteState, tuple[RouteMove, ...]],
    finals: set[Coord],
    final_campfires: Mapping[Coord, str],
) -> RouteFamily:
    nodes, moves = _family_graph(
        graph, skeleton, start, outgoing, finals, final_campfires
    )
    first = tuple(move for move in moves if move.source == start)
    positioned = {move.target.position for move in first} | {
        state.position
        for state, kind in nodes.items()
        if kind in {"Treasure", "Boss"} or state.position in final_campfires
    }
    ast = tuple(
        RouteLine(
            line.entry, _arrange_terminal_choices(line.expression, final_campfires)
        )
        for line in _compress(nodes, moves)
    )
    local = {line.entry: f"引{i}" for i, line in enumerate(ast[1:], 1)}
    root = ast[0].expression
    if ast[0].entry != start or not isinstance(root, RouteSeries):
        raise ValueError("候选缺少当前位置之后的房间")
    main = _series(*root.items[1:])
    expressions = [_render(main, local, positioned)]
    expressions += [
        f"{local[line.entry]}：{_render(line.expression, local, positioned)}"
        for line in ast[1:]
    ]
    bindings = []
    for i, line in enumerate(ast, 1):
        bindings.append(
            f"式{i}："
            + " ".join(
                f"({a.state.position[0]},{a.state.position[1]};余{a.state.flights_left};入飞{a.arrival_flights})"
                for a in _atoms(line.expression)
            )
        )
    # 第一式 AST 包含当前房间；展示从下一房开始，绑定显式说明这项差异。
    binding_text = (
        "首式绑定的第一个房间是当前房间（不在后续表达式显示）。\n"
        + "\n".join(bindings)
        + "\n"
    )
    terminals = tuple(
        sorted((state for state in nodes if state.position in finals), key=_state_order)
    )
    flights = [start.flights_left - state.flights_left for state in terminals]
    route = RouteFamily(
        -_rank(skeleton)[0],
        count,
        "\n".join(expressions),
        tuple(move.target.position for move in first),
        min(flights),
        max(flights),
        skeleton,
        first,
        start,
        nodes,
        moves,
        terminals,
        ast,
        binding_text,
        room_counts=_room_ranges(nodes, moves, start),
        final_campfires=dict(final_campfires),
    )
    route.validate(graph)
    return route


def _format_counts(counts: dict[str, tuple[int, int]]) -> str:
    labels: dict[str, str] = dict(
        zip(COUNTED_KINDS, ("篝火", "精英", "商店", "问号", "普通战斗"), strict=True)
    )
    return "；".join(
        labels[kind] + (str(lo) if lo == hi else f"{lo}—{hi}")
        for kind, (lo, hi) in counts.items()
    )


def _labels(
    values: Mapping[Coord, str], graph: PublicMap, *, chests: bool = False
) -> dict[Coord, str]:
    result = dict(values)
    for p, label in result.items():
        if (
            p not in graph.nodes
            or not isinstance(label, str)
            or not re.fullmatch(r"(?:[A-Z]+|当前|宝\d+|火\d+)", label)
        ):
            raise ValueError("入口/宝箱标签必须对应公开地图节点并采用原生别名")
        if chests and (
            graph.nodes[p].kind != "Treasure" or not re.fullmatch(r"宝\d+", label)
        ):
            raise ValueError("宝箱标签必须对应真实宝箱")
    return result


def generate_route_candidates(
    graph: PublicMap,
    *,
    k: int = 10,
    aliases: Mapping[Coord, str] | None = None,
    chests: Mapping[Coord, str] | None = None,
    final_campfires: Mapping[Coord, str] | None = None,
) -> CandidateSet:
    """从当前位置到最后一场公开首领，先精确分组，再选最多 k 组（默认10）。

    骨架包含宝箱、非末层营火与首领实际位置，以及核验通过的末火同层键。
    精英/商店/普通战斗/问号保留在组内；当前房间不计数。同火数只按骨架的
    固定行列字典序排序，没有隐含价值判断。末火同层键不是物理坐标节点。
    """
    if type(k) is not int or k < 0:
        raise ValueError("k 必须是非负整数")
    baseline = encode_map(graph)
    graph = baseline.graph
    if graph.current is None:
        raise ValueError("生成路线候选需要明确的当前位置")
    # 原生编号只作内部兼容校验；候选公开表达式以房型和关键坐标定位。
    _labels(baseline.aliases if aliases is None else aliases, graph)
    _labels(baseline.chests if chests is None else chests, graph, chests=True)
    if (
        final_campfires is not None
        and dict(final_campfires) != baseline.final_campfires
    ):
        raise ValueError("末层篝火编号必须与实际共同篝火层的行列编号一致")
    final_campfires = dict(baseline.final_campfires)
    bosses = [p for p, node in graph.nodes.items() if node.kind == "Boss"]
    if not bosses:
        raise ValueError("公开地图缺少最终首领节点，无法生成完整路线候选")
    last_row = max(p[1] for p in bosses)
    finals = {p for p in bosses if p[1] == last_row}
    header = [
        f"篝火路线候选：{graph.name or '当前地图'}",
        "仅为辅助候选，不删除原图选择，不声称实战最优；?仍为未知房。",
        "按后续已知篝火数降序；所有统计排除当前房间。同分只按补给骨架的固定行列字典序。",
        "补给骨架保留宝箱/非末层篝火/首领位置；核验过的末火层按同层键分组，精英/商店/战斗/未知房选择仍保留。",
        "房间数量范围分别取组内可行路径的最小/最大值，各范围的极值不保证同时可达。",
        "规则：/优先于→；括号包围多房间支路。首步全部列出；首步、宝箱、末尾篝火和首领标为房型(列,行)，其余只写房型。",
    ]
    if graph.flight_charges_left > 0:
        header.append(
            f"飞鞋剩余{graph.flight_charges_left}次；〔飞1〕表示进入该房间/组内引用耗1次，仅可前往下一行。"
        )
    reason = (
        "当前位置已经是最终首领，没有后续路线。"
        if graph.current in finals
        else ("k=0，未请求路线候选。" if not k else "")
    )
    if reason:
        return CandidateSet((), "\n".join([*header, reason]) + "\n", "", graph, reason)
    start, outgoing = _transitions(graph, finals)
    best = _top_skeletons(graph, finals, outgoing, k, final_campfires)
    routes = tuple(
        _make_family(graph, skeleton, count, start, outgoing, finals, final_campfires)
        for skeleton, count in best[start].items()
    )
    if not routes:
        reason = (
            "从当前位置无法在剩余飞鞋次数内到达最终首领。"
            if graph.flight_charges_left > 0
            else "从当前位置无法沿公开连线到达最终首领。"
        )
        header.append(reason)
    if any(len(route.ast) > 1 for route in routes):
        header.append(
            "引N仅引用本候选内定义的实际房间；冒号后的第一个房间即该入口"
            + ("，保留其余飞鞋次数状态。" if graph.flight_charges_left > 0 else "。")
        )
    bindings = []
    for i, route in enumerate(routes, 1):
        header += [
            "",
            f"【候选{i}：{_format_counts(route.room_counts)}；代表{route.path_count}条物理路径"
            + (
                f"；飞行{route.min_flights}至{route.max_flights}次"
                if graph.flight_charges_left > 0
                else ""
            )
            + "】",
            route.expression,
        ]
        bindings += [
            f"【候选{i}坐标/资源绑定】",
            "补给骨架："
            + "→".join(
                f"{stop.kind}@行{stop.row}:"
                + (
                    "同层末火"
                    if stop.position is None
                    else f"({stop.position[0]},{stop.position[1]})"
                )
                for stop in route.skeleton
            ),
            route.bindings_text,
        ]
    result = CandidateSet(
        routes,
        "\n".join(header) + "\n",
        "\n".join(bindings),
        graph,
        reason,
        len(best),
        sum(len(entries) for entries in best.values()),
    )
    result.validate()
    return result
