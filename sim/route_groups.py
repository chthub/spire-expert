"""路线组意图：当前候选或自由有限表达式，绑定公开图后逐步推进。

自由式先构建无环 NFA，再与（实际位置、剩余飞鞋）求乘积；合流时保留
NFA 状态，不能将不同前缀的后续选择拼接。另用物理状态集合的语言包含检查
拒绝任一不可实现的显式分支，不把用户表达式静默取交集。全程不枚举物理路径。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any

from sim.map_candidates import (
    RouteFamily,
    RouteMove,
    RouteState,
    _compress,
    _render,
    _series,
    generate_route_candidates,
)
from sim.mapfmt import KINDS, Coord, PublicMap, encode_map

if TYPE_CHECKING:
    from sim.env import SpireEnv

MAX_TEXT_LENGTH = 12000
MAX_TOKENS = 512
MAX_NESTING = 32
MAX_PRODUCT_STATES = 30000
MAX_PRODUCT_EDGES = 120000
MAX_LANGUAGE_STATES = 30000


@dataclass(frozen=True)
class GroupState:
    position: Coord
    flights_left: int
    automaton_state: int


@dataclass(frozen=True)
class GroupEdge:
    source: int
    target: int
    flight_cost: int


@dataclass(frozen=True)
class GroupStep:
    position: Coord
    flight_cost: int


@dataclass
class RouteGroupPlan:
    """可深复制的已绑定意图。cursor 是尚未消歧的乘积状态集合，不是一条路径。"""

    graph: PublicMap
    act: int
    context_id: str
    source: str
    original_expression: str
    states: dict[int, GroupState]
    edges: tuple[GroupEdge, ...]
    accepting: frozenset[int]
    cursor: frozenset[int]
    status: str = "active"
    reason: str = ""
    _outgoing: dict[int, tuple[GroupEdge, ...]] = field(
        default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        if not self._outgoing:
            outgoing: dict[int, list[GroupEdge]] = {i: [] for i in self.states}
            for edge in self.edges:
                outgoing[edge.source].append(edge)
            self._outgoing = {i: tuple(items) for i, items in outgoing.items()}

    @property
    def current(self) -> Coord:
        return self.states[min(self.cursor)].position

    @property
    def flights_left(self) -> int:
        return self.states[min(self.cursor)].flights_left

    @property
    def next_steps(self) -> tuple[GroupStep, ...]:
        if self.status != "active":
            return ()
        steps = {
            GroupStep(self.states[e.target].position, e.flight_cost)
            for i in self.cursor
            for e in self._outgoing[i]
        }
        return tuple(
            sorted(steps, key=lambda s: (s.position[1], s.position[0], s.flight_cost))
        )

    def invalidate(self, reason: str, *, deviated: bool = False) -> None:
        if self.status in {"active", "completed"}:
            self.status = "deviated" if deviated else "invalid"
            self.reason = reason

    def check_state(self, act: int, current: Coord | None, flights_left: int) -> bool:
        if self.status not in {"active", "completed"}:
            return False
        if act != self.act:
            self.invalidate("计划不属于当前幕，需重新规划")
        elif current != self.current or flights_left != self.flights_left:
            self.invalidate("当前位置或剩余飞鞋次数与计划游标不一致，需重新规划")
        return self.status in {"active", "completed"}

    def reconcile(self, graph: PublicMap, act: int) -> bool:
        """仅对照公开状态；正常可达剪枝不要求保留已经经过的节点。"""
        if not self.check_state(act, graph.current, graph.flight_charges_left):
            return False
        live = self._live_states()
        for i in live:
            state = self.states[i]
            node = graph.nodes.get(state.position)
            expected = self.graph.nodes[state.position]
            if node is None or node.kind != expected.kind:
                self.invalidate("公开地图房间已变化，需重新规划")
                return False
            for edge in self._outgoing[i]:
                target = self.states[edge.target].position
                ordinary = target in node.children
                if target not in graph.nodes or int(not ordinary) != edge.flight_cost:
                    self.invalidate("公开地图连线已变化，需重新规划")
                    return False
        return True

    def advance(self, position: Coord, flights_left: int, act: int) -> None:
        if self.status != "active":
            return
        if act != self.act:
            self.invalidate("已跨幕，需重新规划")
            return
        cursor = frozenset(
            e.target
            for i in self.cursor
            for e in self._outgoing[i]
            if self.states[e.target].position == position
            and self.states[e.target].flights_left == flights_left
        )
        if not cursor:
            self.invalidate("已偏离所选路线组，需重新规划", deviated=True)
            return
        self.cursor = cursor
        if cursor <= self.accepting:
            self.status = "completed"

    def _live_states(self) -> set[int]:
        live, pending = set(self.cursor), list(self.cursor)
        while pending:
            for edge in self._outgoing[pending.pop()]:
                if edge.target not in live:
                    live.add(edge.target)
                    pending.append(edge.target)
        return live

    def remaining_expression(self) -> str:
        """用自包含房型表达剩余计划，不沿用已裁剪地图重新编号的宝号/字母。

        仅排版时将不同乘积状态赋予内部坐标；执行与绑定始终使用 states 中真实
        坐标。组内引用区别资源和 NFA 控制状态，不能合并为普通物理路径并集。
        """
        if self.status == "completed":
            return "已到达计划的最终首领"
        if self.status != "active":
            return self.reason
        live = self._live_states() - set(self.cursor)
        if len(live) > 1000:
            return f"剩余{len(live)}个已绑定计划状态；完整分支保存在计划中，摘要不展开"
        root = RouteState((0, self.current[1]), self.flights_left)
        mapped = {
            i: RouteState(
                (i + 1, self.states[i].position[1]), self.states[i].flights_left
            )
            for i in live
        }
        nodes = {root: self.graph.nodes[self.current].kind}
        nodes.update(
            {mapped[i]: self.graph.nodes[self.states[i].position].kind for i in live}
        )
        moves = set()
        for i in live | set(self.cursor):
            source = root if i in self.cursor else mapped[i]
            for e in self._outgoing[i]:
                moves.add(RouteMove(source, mapped[e.target], e.flight_cost))
        lines = _compress(nodes, tuple(moves))
        names = {line.entry: f"引{i}" for i, line in enumerate(lines[1:], 1)}
        expr = lines[0].expression
        # 根节点仅是已到达的当前房间，不再作为后续房间打印。
        from sim.map_candidates import RouteSeries

        if not isinstance(expr, RouteSeries):
            return "无后续房间"
        body = _series(*expr.items[1:])
        # mapped 使用乘积状态的内部坐标；摘要保持房型，不能把内部坐标展示成游戏坐标。
        text = _render(body, names, set())
        text += "".join(
            f"\n{names[line.entry]}：{_render(line.expression, names, set())}"
            for line in lines[1:]
        )
        if len(text) > MAX_TEXT_LENGTH:
            return f"剩余{len(live)}个已绑定计划状态；表达式较长，完整分支保存在计划中"
        return text

    def summary(self, *, compact: bool = False, lang: str = "zhs") -> dict[str, Any]:
        steps = self.next_steps
        next_info = [
            {
                "position": {"column": step.position[0], "row": step.position[1]},
                "type": self.graph.nodes[step.position].kind,
                "flight_cost": step.flight_cost,
            }
            for step in steps
        ]
        if lang == "eng":
            state = {
                "active": "active",
                "completed": "completed",
                "invalid": "invalid; replanning required",
                "deviated": "deviated; replanning required",
            }[self.status]
            source = (
                "original candidate " + self.source.removeprefix("候选")
                if self.source.startswith("候选")
                else "custom expression"
            )
            text = f"Selected route-group plan ({source}): {state}"
            if self.status == "active":
                text += "; next room types: " + "/".join(
                    dict.fromkeys(
                        self.graph.nodes[s.position].kind
                        + (" [flight 1]" if s.flight_cost else "")
                        for s in steps
                    )
                )
            elif self.reason:
                text += " (" + self.reason + ")"
        else:
            state = {
                "active": "执行中",
                "completed": "已到达最终首领",
                "invalid": "需重新规划",
                "deviated": "已偏离，需重新规划",
            }[self.status]
            source = (
                "原" + self.source if self.source.startswith("候选") else self.source
            )
            text = f"已选路线组（计划，{source}）：{state}"
            if self.status == "active":
                text += "；下一房：" + "/".join(
                    dict.fromkeys(
                        KINDS[self.graph.nodes[s.position].kind]
                        + ("〔飞1〕" if s.flight_cost else "")
                        for s in steps
                    )
                )
            elif self.reason:
                text += "（" + self.reason + "）"
        expression = "" if compact else self.remaining_expression()
        if expression and self.status == "active":
            text += "\n" + expression
        return {
            "status": self.status,
            "reason": self.reason,
            "act": self.act,
            "context_id": self.context_id,
            "source": self.source,
            "current": self.current,
            "flight_charges_left": self.flights_left,
            "next_steps": next_info,
            "remaining_expression": expression,
            "text": text,
        }


@dataclass(frozen=True)
class _Atom:
    kind: str | None
    position: Coord | None
    cost: int
    label: str


@dataclass(frozen=True)
class _Sequence:
    items: tuple[_Syntax, ...]


@dataclass(frozen=True)
class _Choice:
    items: tuple[_Syntax, ...]


type _Syntax = _Atom | _Sequence | _Choice


def _normalize(text: str) -> str:
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(f"路线组表达式超过{MAX_TEXT_LENGTH}字符上限")
    return re.sub(r"\s+", "", text.replace("->", "→"))


def _expand_definitions(text: str) -> str:
    """局部引N只替换语法，不猜测坐标；限制展开长度并拒绝循环。"""
    parts = re.split(r"(引\d+)[:：]", text)
    definitions: dict[str, str] = {}
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        if name in definitions or not body:
            raise ValueError("路线组局部定义重复或为空")
        definitions[name] = body
    expanded: dict[str, str] = {}

    def expand(body: str, stack: tuple[str, ...]) -> str:
        def reference(match: re.Match[str]) -> str:
            name = match[0]
            if name not in definitions:
                raise ValueError(f"路线组局部定义缺失：{name}")
            if name in stack:
                raise ValueError("路线组局部定义含循环引用")
            if len(stack) >= MAX_NESTING:
                raise ValueError("路线组局部定义嵌套超过上限")
            if name not in expanded:
                expanded[name] = expand(definitions[name], (*stack, name))
            return "(" + expanded[name] + ")"

        result = re.sub(r"引\d+", reference, body)
        if len(result) > MAX_TEXT_LENGTH:
            raise ValueError("路线组局部定义展开超过字符上限")
        return result

    return expand(parts[0], ())


def _flight_prefix(syntax: _Syntax) -> _Syntax:
    """引用上的〔飞1〕标记其首房移动，保持每个分支的后续依赖。"""
    if isinstance(syntax, _Atom):
        if syntax.cost:
            raise ValueError("路线组首房飞鞋标记重复")
        return _Atom(syntax.kind, syntax.position, 1, syntax.label)
    if isinstance(syntax, _Sequence):
        return _Sequence((_flight_prefix(syntax.items[0]), *syntax.items[1:]))
    return _Choice(tuple(_flight_prefix(item) for item in syntax.items))


class _Parser:
    def __init__(self, text: str, aliases: dict[Coord, str]) -> None:
        self.text = _normalize(text)
        pattern = (
            r"(?:先古|首领|[战精店火宝?])\(\d+,\d+\)"
            r"|〔飞1〕|宝\d+|火\d+|起点|入口\d+|先古|首领|当前|[A-Z]+|[战精店火宝?]|[→/()\[\]]"
        )
        self.tokens = re.findall(pattern, self.text)
        if "".join(self.tokens) != self.text or not self.tokens:
            raise ValueError("路线组表达式含未知词或非法字符")
        if len(self.tokens) > MAX_TOKENS:
            raise ValueError(f"路线组表达式超过{MAX_TOKENS}个 token 上限")
        self.index = 0
        self.depth = 0
        self.aliases = {name: p for p, name in aliases.items()}

    def parse(self) -> _Syntax:
        expr = self.sequence()
        if self.index != len(self.tokens):
            raise ValueError("路线组括号或分隔符不匹配")
        return expr

    def sequence(self) -> _Syntax:
        items = [self.choice()]
        while self.index < len(self.tokens) and self.tokens[self.index] == "→":
            self.index += 1
            items.append(self.choice())
        return items[0] if len(items) == 1 else _Sequence(tuple(items))

    def choice(self) -> _Syntax:
        items = [self.primary()]
        while self.index < len(self.tokens) and self.tokens[self.index] == "/":
            self.index += 1
            items.append(self.primary())
        return items[0] if len(items) == 1 else _Choice(tuple(items))

    def primary(self) -> _Syntax:
        if self.index == len(self.tokens):
            raise ValueError("路线组表达式缺少房间或分支")
        token = self.tokens[self.index]
        self.index += 1
        if token in {"(", "["}:
            self.depth += 1
            if self.depth > MAX_NESTING:
                raise ValueError(f"路线组括号超过{MAX_NESTING}层上限")
            expr = self.sequence()
            expected = ")" if token == "(" else "]"
            if self.index == len(self.tokens) or self.tokens[self.index] != expected:
                raise ValueError("路线组括号不匹配")
            self.index += 1
            self.depth -= 1
            if self.index < len(self.tokens) and self.tokens[self.index] == "〔飞1〕":
                self.index += 1
                expr = _flight_prefix(expr)
            return expr
        coordinate = re.fullmatch(r"(.+)\((\d+),(\d+)\)", token)
        label = coordinate[1] if coordinate else token
        kind = next((kind for kind, short in KINDS.items() if short == label), None)
        position = (
            (int(coordinate[2]), int(coordinate[3]))
            if coordinate
            else self.aliases.get(token)
            if kind is None
            else None
        )
        if kind is None and position is None:
            raise ValueError(f"路线组含未知房间或当前地图不存在的别名：{token}")
        cost = int(
            self.index < len(self.tokens) and self.tokens[self.index] == "〔飞1〕"
        )
        self.index += cost
        return _Atom(kind, position, cost, token)


@dataclass
class _NFA:
    edges: dict[int, list[tuple[int, _Atom | None]]] = field(default_factory=dict)
    _closures: dict[int, frozenset[int]] = field(default_factory=dict)

    def node(self) -> int:
        i = len(self.edges)
        self.edges[i] = []
        return i

    def build(self, syntax: _Syntax) -> tuple[int, int]:
        start, end = self.node(), self.node()
        if isinstance(syntax, _Atom):
            self.edges[start].append((end, syntax))
        elif isinstance(syntax, _Choice):
            for item in syntax.items:
                a, b = self.build(item)
                self.edges[start].append((a, None))
                self.edges[b].append((end, None))
        else:
            previous = start
            for item in syntax.items:
                a, b = self.build(item)
                self.edges[previous].append((a, None))
                previous = b
            self.edges[previous].append((end, None))
        return start, end

    def closure(self, state: int) -> frozenset[int]:
        if state in self._closures:
            return self._closures[state]
        reached, pending = {state}, [state]
        while pending:
            for target, atom in self.edges[pending.pop()]:
                if atom is None and target not in reached:
                    reached.add(target)
                    pending.append(target)
        self._closures[state] = frozenset(reached)
        return self._closures[state]

    def visible(self, state: int) -> tuple[tuple[int, _Atom], ...]:
        return tuple(
            (target, atom)
            for source in sorted(self.closure(state))
            for target, atom in self.edges[source]
            if atom is not None
        )


def route_group_context_id(graph: PublicMap, act: int) -> str:
    """编号上下文的公开状态指纹；可随模型输出 context_id 拒绝过期编号。"""
    data = [
        act,
        graph.current,
        graph.flight_charges_left,
        [(p, n.kind, sorted(n.children)) for p, n in sorted(graph.nodes.items())],
    ]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()[
        :20
    ]


def _finals(graph: PublicMap) -> set[Coord]:
    bosses = [p for p, node in graph.nodes.items() if node.kind == "Boss"]
    if not bosses:
        raise ValueError("公开地图没有最终首领，无法绑定完整路线组")
    return {p for p in bosses if p[1] == max(q[1] for q in bosses)}


def _from_family(
    graph: PublicMap, family: RouteFamily, act: int, source: str, context_id: str
) -> RouteGroupPlan:
    family.validate(graph)
    ids = {
        state: i
        for i, state in enumerate(
            sorted(
                family.state_nodes,
                key=lambda s: (s.position[1], s.position[0], -s.flights_left),
            )
        )
    }
    states = {
        i: GroupState(state.position, state.flights_left, i) for state, i in ids.items()
    }
    return RouteGroupPlan(
        copy.deepcopy(graph),
        act,
        context_id,
        source,
        family.expression,
        states,
        tuple(
            GroupEdge(ids[m.source], ids[m.target], m.flight_cost) for m in family.moves
        ),
        frozenset(ids[s] for s in family.terminal_states),
        frozenset({ids[family.start]}),
    )


def _from_syntax(
    graph: PublicMap, syntax: _Syntax, text: str, act: int, context_id: str
) -> RouteGroupPlan:
    assert graph.current is not None
    machine = _NFA()
    root, end = machine.build(syntax)
    finals = _finals(graph)
    rows: dict[int, list[Coord]] = {}
    for p in sorted(graph.nodes, key=lambda p: (p[1], p[0])):
        rows.setdefault(p[1], []).append(p)

    @cache
    def matches(
        position: Coord, remaining: int, atom: _Atom
    ) -> tuple[tuple[Coord, int], ...]:
        normal = graph.nodes[position].children
        targets = rows.get(position[1] + 1, ()) if atom.cost else normal
        return tuple(
            (p, remaining - atom.cost)
            for p in targets
            if remaining >= atom.cost
            and int(p not in normal) == atom.cost
            and (atom.position is None or atom.position == p)
            and (atom.kind is None or graph.nodes[p].kind == atom.kind)
        )

    # 验证所有语法分支，而非只留下表达式和地图的交集。集合自动机的状态有明确上限。
    checked: set[tuple[int, frozenset[tuple[Coord, int]]]] = set()

    def include(control: int, physical: frozenset[tuple[Coord, int]]) -> None:
        key = control, physical
        if key in checked:
            return
        if len(checked) >= MAX_LANGUAGE_STATES:
            raise ValueError(
                f"路线组语言验证超过{MAX_LANGUAGE_STATES}状态上限，请缩小表达式"
            )
        checked.add(key)
        if end in machine.closure(control) and not any(
            p in finals for p, _ in physical
        ):
            raise ValueError("路线组含未到达最终首领的分支")
        for target, atom in machine.visible(control):
            following = frozenset(
                pair
                for p, remaining in physical
                for pair in matches(p, remaining, atom)
            )
            if not following:
                raise ValueError(f"路线组含不可实现分支或飞鞋超预算：{atom.label}")
            include(target, following)

    include(root, frozenset({(graph.current, graph.flight_charges_left)}))

    initial = GroupState(graph.current, graph.flight_charges_left, root)
    states, ids = {0: initial}, {initial: 0}
    edges: set[GroupEdge] = set()
    accepting = set()
    pending = [0]
    while pending:
        i = pending.pop()
        state = states[i]
        if end in machine.closure(state.automaton_state) and state.position in finals:
            accepting.add(i)
        for control, atom in machine.visible(state.automaton_state):
            for p, remaining in matches(state.position, state.flights_left, atom):
                target = GroupState(p, remaining, control)
                if target not in ids:
                    if len(ids) >= MAX_PRODUCT_STATES:
                        raise ValueError(
                            f"路线组乘积超过{MAX_PRODUCT_STATES}状态上限，请缩小表达式"
                        )
                    j = len(ids)
                    ids[target], states[j] = j, target
                    pending.append(j)
                edges.add(GroupEdge(i, ids[target], atom.cost))
                if len(edges) > MAX_PRODUCT_EDGES:
                    raise ValueError(
                        f"路线组乘积超过{MAX_PRODUCT_EDGES}条边上限，请缩小表达式"
                    )
    # 删去只属于物理歧义但无法到首领的匹配，不删任何语法分支（上一步已验证包含）。
    incoming: dict[int, set[int]] = {i: set() for i in states}
    for edge in edges:
        incoming[edge.target].add(edge.source)
    live, pending = set(accepting), list(accepting)
    while pending:
        for i in incoming[pending.pop()]:
            if i not in live:
                live.add(i)
                pending.append(i)
    if 0 not in live:
        raise ValueError("路线组没有完整可行路线")
    return RouteGroupPlan(
        copy.deepcopy(graph),
        act,
        context_id,
        "自定义表达式",
        text,
        {i: s for i, s in states.items() if i in live},
        tuple(
            sorted(
                (e for e in edges if e.source in live and e.target in live),
                key=lambda e: (e.source, e.target, e.flight_cost),
            )
        ),
        frozenset(accepting),
        frozenset({0}),
    )


def bind_route_group(
    graph: PublicMap,
    choice: int | str | dict[str, Any],
    *,
    act: int = 1,
    candidate_count: int = 10,
    aliases: dict[Coord, str] | None = None,
) -> RouteGroupPlan:
    """纯公开图绑定 API，便于测试或非环境调用；成功前不改变任何现有计划。

    dict 支持单个 candidate/候选/choice/route_group 或 expression/表达式字段，
    可另带 context_id 拒绝过期的候选上下文。任意合法非候选自由式也可绑定。
    支持房型(列,行)、旧房型/宝N/火N/入口别名及自包含引N局部定义。
    aliases 仅替换自由式的入口定位；候选及所有可达/飞鞋校验仍用当前 graph。
    输入上限为12000字符、512 token、32层括号；语言集合验证最多30000状态，
    坐标/资源/NFA乘积最多30000状态和120000条边。超过上限明确拒绝。
    """
    encoded = encode_map(graph)
    graph = encoded.graph
    if graph.current is None:
        raise ValueError("绑定路线组需要明确的当前位置")
    if graph.current in _finals(graph):
        raise ValueError("当前位置已到达最终首领，没有后续路线组")
    token = route_group_context_id(graph, act)
    if isinstance(choice, dict):
        context = choice.get("context_id", token)
        keys = set(choice) - {"context_id"}
        allowed = {
            "candidate",
            "候选",
            "candidate_id",
            "编号",
            "choice",
            "route_group",
            "路线组",
            "expression",
            "表达式",
        }
        if context != token:
            raise ValueError("候选上下文已过期，不能在新局面重新解释旧编号")
        if len(keys) != 1 or not keys <= allowed:
            raise ValueError("路线组字典必须提供唯一候选编号或表达式")
        key = next(iter(keys))
        value = choice[key]
        if key in {"expression", "表达式"} and not isinstance(value, str):
            raise ValueError("表达式字段必须是文本")
        if key in {"candidate", "候选", "candidate_id", "编号"} and not (
            type(value) is int
            or isinstance(value, str)
            and re.fullmatch(r"(?:候选)?[0-9]+", value.strip())
        ):
            raise ValueError("候选字段必须是当前候选编号")
        choice = value
    text = ""
    if type(choice) is int:
        number = choice
    elif isinstance(choice, str):
        text = _normalize(choice)
        match = re.fullmatch(r"(?:候选)?([0-9]+)", text)
        number = int(match[1]) if match else None
    else:
        raise ValueError("路线组必须是候选编号或完整表达式")
    candidates = generate_route_candidates(
        graph,
        k=candidate_count,
        aliases=encoded.aliases,
        chests=encoded.chests,
        final_campfires=encoded.final_campfires,
    )
    if number is not None:
        if not candidates.routes:
            raise ValueError("当前没有可行路线候选，不能使用编号")
        if not 1 <= number <= len(candidates.routes):
            raise ValueError(f"当前候选编号必须在1至{len(candidates.routes)}之间")
        return _from_family(
            graph, candidates.routes[number - 1], act, f"候选{number}", token
        )
    assert isinstance(choice, str)
    matching = [
        (i, family)
        for i, family in enumerate(candidates.routes, 1)
        if text == _normalize(family.expression)
    ]
    if len(matching) == 1:
        i, family = matching[0]
        return _from_family(graph, family, act, f"候选{i}", token)
    if len(matching) > 1 and "引" in text:
        raise ValueError("多个候选具有相同局部表达式，请用当前候选编号明确选择")
    syntax = _Parser(_expand_definitions(text), encoded.aliases if aliases is None else aliases).parse()
    return _from_syntax(graph, syntax, choice, act, token)


def plan_from_env(
    env: SpireEnv, choice: int | str | dict[str, Any], *, aliases: dict[Coord, str] | None = None,
) -> RouteGroupPlan:
    if env.rm is None:
        raise RuntimeError("请先调用 SpireEnv.reset()")
    from sim.map_view import public_map_from_env

    return bind_route_group(public_map_from_env(env), choice, act=env.rm.act_index, aliases=aliases)
