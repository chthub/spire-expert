"""公开地图的可逆表达式编码；只处理普通边，不展开飞鞋或推测问号。

表达式 AST 的每个 Room/Reference 均带原始坐标。decode_map 从 AST 重建
节点与边，不读取 graph.nodes；validate 同时检查坐标拓扑，不能只比房型序列。
压缩使用串行与同后继支路归并，不枚举完整路线。深度指分支括号嵌套层数，不计房间坐标括号。
"""

# ruff: noqa: TRY004 -- 解析/校验接口按约定统一抛 ValueError。
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, cast

type Coord = tuple[int, int]
KINDS = {
    "Monster": "战",
    "Elite": "精",
    "RestSite": "火",
    "Shop": "店",
    "Treasure": "宝",
    "Unknown": "?",
    "Ancient": "先古",
    "Boss": "首领",
}
_KIND_NAMES = {
    name: kind
    for kind, names in {
        "Monster": ("Monster", "普通战斗"),
        "Elite": ("Elite", "精英"),
        "RestSite": ("RestSite", "Rest site", "篝火"),
        "Shop": ("Shop", "商店"),
        "Treasure": ("Treasure", "宝箱"),
        "Unknown": ("Unknown", "未知"),
        "Ancient": ("Ancient", "先古之民"),
        "Boss": ("Boss", "首领"),
    }.items()
    for name in names
}


@dataclass(frozen=True)
class PublicNode:
    position: Coord
    kind: str
    children: tuple[Coord, ...]
    visited: bool = False
    current: bool = False


@dataclass
class PublicMap:
    nodes: dict[Coord, PublicNode]
    current: Coord | None = None
    name: str = ""
    boss_names: dict[Coord, str] = field(default_factory=dict)
    flight_charges_left: int = 0


def room_label(kind: str, position: Coord) -> str:
    """统一公开房间标识：房型(列,行)，坐标保持游戏原值。"""
    col, row = position
    return KINDS[kind] + f"({col},{row})"


def _order(p: Coord) -> tuple[int, int]:
    return p[1], p[0]


def _coord(value: object) -> Coord:
    if isinstance(value, dict):
        value = (
            value.get("column", value.get("列")),
            value.get("row", value.get("行")),
        )
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(type(n) is not int or n < 0 for n in value)
    ):
        raise ValueError("地图坐标必须是非负整数（列，行）")
    return cast(int, value[0]), cast(int, value[1])


def _get(obj: dict[str, Any], en: str, zh: str, default: Any = None) -> Any:
    if en in obj and zh in obj and obj[en] != obj[zh]:
        raise ValueError(f"地图字段冲突：{en}/{zh}")
    return obj.get(en, obj.get(zh, default))


def _flag(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("节点访问/当前位置标志必须是布尔值")
    return value


def _name(value: object) -> str:
    # 仅允许白名单名称字段，不把页面说明、计划路线、种子等任意字串带入结果。
    if not isinstance(value, str) or any(ord(c) < 32 for c in value):
        raise ValueError("公开地图/首领名称必须是单行文本")
    return value


def _validate_graph(graph: PublicMap) -> None:
    if not isinstance(graph, PublicMap) or not graph.nodes:
        raise ValueError("公开地图不能为空")
    if not isinstance(graph.nodes, dict) or not isinstance(graph.boss_names, dict):
        raise ValueError("公开地图节点和首领名称必须是字典")
    _name(graph.name)
    if type(graph.flight_charges_left) is not int or graph.flight_charges_left < 0:
        raise ValueError("飞鞋剩余次数必须是非负整数")
    flagged = []
    for p, node in graph.nodes.items():
        if _coord(p) != p or not isinstance(node, PublicNode) or node.position != p:
            raise ValueError("节点字典键与节点坐标不一致")
        if not isinstance(node.kind, str) or node.kind not in KINDS:
            raise ValueError("未知地图房型")
        _flag(node.visited)
        if _flag(node.current):
            flagged.append(p)
        if not isinstance(node.children, tuple):
            raise ValueError("后续节点必须是无重复坐标的 tuple")
        for child in node.children:
            if not isinstance(child, tuple):
                raise ValueError("后续节点坐标必须是 tuple")
            _coord(child)
        if len(set(node.children)) != len(node.children):
            raise ValueError("后续节点必须是无重复坐标的 tuple")
        for child in node.children:
            if child not in graph.nodes:
                raise ValueError("公开地图存在悬空边，缺少完整可达节点")
            if child[1] != p[1] + 1:
                raise ValueError("普通地图边必须逐行前进，不能同层、跨行或倒退")
    if graph.current is not None and (
        not isinstance(graph.current, tuple) or _coord(graph.current) not in graph.nodes
    ):
        raise ValueError("当前位置不在公开地图中")
    if len(flagged) > 1 or (flagged and flagged != [graph.current]):
        raise ValueError("当前位置与节点标志不一致")
    for p, name in graph.boss_names.items():
        _coord(p)
        if p in graph.nodes:
            if graph.nodes[p].kind != "Boss":
                raise ValueError("公开首领位置对应非首领节点")
        elif graph.current is None or p[1] >= graph.current[1]:
            raise ValueError("公开地图缺少完整的未来首领节点")
        # 双首领的第一场可能已被 route_view 剪除；只保留公开名字，不重建过去。
        _name(name)


def map_from_snapshot(snapshot: dict[str, Any]) -> PublicMap:
    """接受旧式 raw-map 的中英文 snapshot；不修改输入。

    紧凑模型 snapshot 仅在表达式中内嵌坐标，不含完整节点属性，文件请用 map_view.load_public_map 读取侧车。
    战斗 snapshot 没有完整 reachable_nodes，将明确报错。只抽取地图白名单字段，
    不读取计划路线、决策、RNG 或隐藏遭遇；输入已由 route_view 完成可达性剪枝。
    """
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot 必须是字典")
    raw = _get(snapshot, "map", "地图")
    if not isinstance(raw, dict):
        raise ValueError("snapshot 缺少公开地图")
    rows = _get(raw, "reachable_nodes", "可达路线")
    if not isinstance(rows, list) or not rows:
        raise ValueError("缺少完整非战斗可达节点，无法编码地图")
    nodes = {}
    for item in rows:
        if not isinstance(item, dict):
            raise ValueError("可达节点必须是字典")
        p = _coord(_get(item, "position", "位置"))
        if p in nodes:
            raise ValueError("地图存在重复坐标")
        kind = _get(item, "type", "类型")
        if not isinstance(kind, str) or kind not in _KIND_NAMES:
            raise ValueError("地图存在未知房型")
        children = _get(item, "children", "后续节点")
        if not isinstance(children, list):
            raise ValueError("缺少完整后续节点列表")
        nodes[p] = PublicNode(
            p,
            _KIND_NAMES[kind],
            tuple(_coord(c) for c in children),
            _flag(_get(item, "visited", "已访问", False)),
            _flag(_get(item, "current", "是否当前位置", False)),
        )
    flagged = [p for p, n in nodes.items() if n.current]
    room = _get(snapshot, "current_room", "当前房间", {})
    if not isinstance(room, dict):
        raise ValueError("当前房间必须是字典")
    position = _get(room, "position", "位置")
    current = (
        _coord(position)
        if position is not None
        else (flagged[0] if len(flagged) == 1 else None)
    )
    bosses = _get(raw, "bosses", "本幕最终Boss", [])
    if not isinstance(bosses, list):
        raise ValueError("公开首领必须是列表")
    boss_names = {}
    for boss in bosses:
        if not isinstance(boss, dict):
            raise ValueError("公开首领必须是字典")
        p = _coord(_get(boss, "position", "位置"))
        if p in boss_names:
            raise ValueError("公开首领存在重复坐标")
        boss_names[p] = _name(_get(boss, "name", "名称"))
    result = PublicMap(
        nodes,
        current,
        _name(_get(raw, "act_name", "地图名称", "")),
        boss_names,
        _get(raw, "flight_charges_left", "飞鞋剩余次数", 0),
    )
    _validate_graph(result)
    return result


@dataclass(frozen=True)
class Room:
    position: Coord
    kind: str
    visited: bool = False
    current: bool = False


@dataclass(frozen=True)
class Reference:
    position: Coord


@dataclass(frozen=True)
class Series:
    items: tuple[Expression, ...]


@dataclass(frozen=True)
class Choice:
    items: tuple[Expression, ...]


type Expression = Room | Reference | Series | Choice


@dataclass(frozen=True)
class MapLine:
    """entries 都是实际入口；多入口仅用于无冒号的宝箱来源合并。"""

    entries: tuple[Coord, ...]
    expression: Expression
    continuation: bool = False


@dataclass(frozen=True)
class MapSection:
    title: str
    lines: tuple[MapLine, ...]


@dataclass
class MapEncoding:
    graph: PublicMap
    aliases: dict[Coord, str]
    text: str
    max_depth: int
    unbounded_depth: int
    chests: dict[Coord, str]
    sections: tuple[MapSection, ...]
    # 独立审计文本；不属于模型地图展示。拓扑解码仍只读取坐标 AST。
    bindings_text: str = ""
    final_campfires: dict[Coord, str] = field(default_factory=dict)

    def decode(self) -> PublicMap:
        return decode_map(self)

    def validate(self) -> bool:
        restored = self.decode()
        _validate_graph(self.graph)
        if restored != self.graph:
            raise ValueError("表达式恢复的坐标、房型、共享关系或普通边与输入不一致")
        return True


def _series(*items: Expression) -> Expression:
    flat = tuple(
        child
        for item in items
        for child in (item.items if isinstance(item, Series) else (item,))
    )
    return flat[0] if len(flat) == 1 else Series(flat)


def _choice(items: list[Expression]) -> Expression:
    flat = tuple(
        child
        for item in items
        for child in (item.items if isinstance(item, Choice) else (item,))
    )
    return flat[0] if len(flat) == 1 else Choice(flat)


def _entries(expr: Expression) -> tuple[Coord, ...]:
    if isinstance(expr, (Room, Reference)):
        return (expr.position,)
    if isinstance(expr, Series):
        return _entries(expr.items[0])
    return tuple(p for item in expr.items for p in _entries(item))


def expression_depth(expr: Expression) -> int:
    """分支圆/方括号的嵌套深度；坐标括号不计，无分支括号的 a/b 为零层。"""
    if isinstance(expr, (Room, Reference)):
        return 0
    return max(
        (
            expression_depth(item)
            + int(isinstance(expr, Choice) and isinstance(item, Series))
            for item in expr.items
        ),
        default=0,
    )


def _letters(index: int) -> str:
    value = ""
    while index:
        index, rest = divmod(index - 1, 26)
        value = chr(65 + rest) + value
    return value


def terminal_campfire_labels(graph: PublicMap) -> dict[Coord, str]:
    """仅识别第一首领前一行的真实共同篝火层，按输入列顺序生成内部编号。

    公开展示使用 room_label 的坐标标识，不使用本函数的火N编号。
    该行必须非空、全部为 RestSite，且每个房间的普通后继恰为同一第一首领。
    双首领仍取第一场之前的营火；不满足条件时返回空字典，不凭固定行数猜测。
    """
    _validate_graph(graph)
    bosses = set(graph.boss_names) | {
        p for p, node in graph.nodes.items() if node.kind == "Boss"
    }
    if not bosses:
        return {}
    first_row = min(p[1] for p in bosses)
    first = [p for p in bosses if p[1] == first_row]
    if len(first) != 1 or first[0] not in graph.nodes:
        return {}
    rooms = [node for p, node in graph.nodes.items() if p[1] == first_row - 1]
    if not rooms or any(
        node.kind != "RestSite" or node.children != (first[0],) for node in rooms
    ):
        return {}
    return {
        node.position: f"火{i}"
        for i, node in enumerate(sorted(rooms, key=lambda n: _order(n.position)), 1)
    }


def _original_labels(graph: PublicMap) -> dict[Coord, str]:
    parents: dict[Coord, list[Coord]] = {p: [] for p in graph.nodes}
    for p, node in graph.nodes.items():
        for child in node.children:
            parents[child].append(p)
    starts = [
        p
        for p in sorted(graph.nodes, key=_order)
        if len(parents[p]) != 1 or len(graph.nodes[parents[p][0]].children) != 1
    ]
    # 当前节点不占 A。编号仅相对本次输入：切段不重编号，不猜已剪掉的节点。
    starts = [p for p in starts if p != graph.current]
    return {p: _letters(i) for i, p in enumerate(starts, 1)}


def _chest_cut(graph: PublicMap) -> int | None:
    rows: dict[int, list[PublicNode]] = defaultdict(list)
    for node in graph.nodes.values():
        rows[node.position[1]].append(node)
    candidates = [
        r for r, nodes in rows.items() if all(n.kind == "Treasure" for n in nodes)
    ]
    if len(candidates) != 1:
        return None
    row = candidates[0]
    parents = {c for n in graph.nodes.values() for c in n.children}
    # 必须是全图截面：不能有绕过宝箱的早终点，或宝箱之后另起的分支。
    if not any(p[1] < row for p in graph.nodes) or not any(
        p[1] > row for p in graph.nodes
    ):
        return None
    if any(
        (not n.children and p[1] < row) or (p not in parents and p[1] > row)
        for p, n in graph.nodes.items()
    ):
        return None
    return row


@dataclass
class _Block:
    expression: Expression
    children: set[int]


def _compile(
    nodes: dict[Coord, PublicNode],
    protected: set[Coord],
    terminals: set[Coord],
    final_campfires: set[Coord],
) -> tuple[MapLine, ...]:
    """DAG 串行/同后继支路归并。虚拟 choice 仅内联，永远不能成为节点别名。"""
    coords = sorted(nodes, key=_order)
    ids = {p: i for i, p in enumerate(coords)}
    blocks = {
        ids[p]: _Block(
            Room(p, n.kind, n.visited, n.current),
            {ids[c] for c in n.children if c in nodes},
        )
        for p, n in nodes.items()
    }
    serial = len(blocks)
    while True:
        parents: dict[int, set[int]] = {i: set() for i in blocks}
        for i, block in blocks.items():
            for child in block.children:
                parents[child].add(i)
        changed = False
        for i in list(blocks):
            block = blocks[i]
            if len(block.children) == 1:
                child = next(iter(block.children))
                target = blocks[child]
                if len(parents[child]) == 1 and not (
                    set(_entries(target.expression)) & protected
                ):
                    block.expression = _series(block.expression, target.expression)
                    block.children = target.children.copy()
                    del blocks[child]
                    changed = True
                    break
            groups: dict[frozenset[int], list[int]] = defaultdict(list)
            for child in sorted(block.children):
                target = blocks[child]
                if len(parents[child]) == 1 and not (
                    set(_entries(target.expression)) & protected
                ):
                    groups[frozenset(target.children)].append(child)
            group = next((g for g in groups.values() if len(g) > 1), None)
            if group:
                blocks[serial] = _Block(
                    _choice([blocks[c].expression for c in group]),
                    blocks[group[0]].children.copy(),
                )
                block.children.difference_update(group)
                block.children.add(serial)
                for child in group:
                    del blocks[child]
                serial += 1
                changed = True
                break
        if not changed:
            break
    parents = {i: set() for i in blocks}
    for i, block in blocks.items():
        for child in block.children:
            parents[child].add(i)
    kept = {
        i
        for i, block in blocks.items()
        if len(parents[i]) != 1 or set(_entries(block.expression)) & protected
    }

    def expression(i: int) -> Expression:
        block = blocks[i]
        if not block.children:
            return block.expression
        tails: list[Expression] = []
        for child in sorted(
            block.children,
            key=lambda k: min(map(_order, _entries(blocks[k].expression))),
        ):
            entry = _entries(blocks[child].expression)
            if len(entry) == 1 and entry[0] in terminals:
                tails.append(blocks[child].expression)
            elif child in kept:
                if len(entry) != 1:
                    raise ValueError("虚拟 choice 不能定义节点别名")
                tails.append(Reference(entry[0]))
            else:
                tails.append(expression(child))
        return _series(block.expression, _choice(tails))

    lines = []
    for i in sorted(
        kept, key=lambda k: min(map(_order, _entries(blocks[k].expression)))
    ):
        entry = _entries(blocks[i].expression)
        if len(entry) != 1:
            raise ValueError("节点定义必须有实际单入口")
        if entry[0] not in terminals:
            lines.append(
                MapLine(
                    entry,
                    expression(i),
                    nodes[entry[0]].kind == "Treasure" or entry[0] in final_campfires,
                )
            )
    return tuple(lines)


def _cuts(expr: Expression, limit: int, used: int = 0) -> set[Coord]:
    if isinstance(expr, (Room, Reference)):
        return set()
    result: set[Coord] = set()
    for child in expr.items:
        extra = int(isinstance(expr, Choice) and isinstance(child, Series))
        if used + extra > limit:
            result.update(_entries(child))
        else:
            result.update(_cuts(child, limit, used + extra))
    return result


def _merge_chest_sources(lines: tuple[MapLine, ...]) -> tuple[MapLine, ...]:
    groups: dict[Reference, list[MapLine]] = defaultdict(list)
    for line in lines:
        expr = line.expression
        if (
            line.continuation
            and isinstance(expr, Series)
            and isinstance(expr.items[-1], Reference)
        ):
            groups[expr.items[-1]].append(line)
    replacements: dict[Coord, MapLine] = {}
    omitted: set[Coord] = set()
    for suffix, group in groups.items():
        if len(group) < 2:
            continue
        prefixes = [
            _series(*line.expression.items[:-1])
            for line in group
            if isinstance(line.expression, Series)
        ]
        combined = MapLine(
            tuple(p for line in group for p in line.entries),
            _series(_choice(prefixes), suffix),
            True,
        )
        replacements[group[0].entries[0]] = combined
        omitted.update(line.entries[0] for line in group[1:])
    return tuple(
        replacements.get(line.entries[0], line)
        for line in lines
        if line.entries[0] not in omitted
    )


def _render_expr(
    expr: Expression, aliases: dict[Coord, str], chests: dict[Coord, str]
) -> str:
    if isinstance(expr, Room):
        return room_label(expr.kind, expr.position)
    if isinstance(expr, Reference):
        alias = aliases[expr.position]
        # 旧序号仅保留为内部绑定；公开引用直接写实际房型与坐标。
        if alias[:1] in ("宝", "火") and alias[1:].isdecimal():
            kind = "Treasure" if alias[0] == "宝" else "RestSite"
            return room_label(kind, expr.position)
        return alias
    if isinstance(expr, Series):
        return "→".join(_render_expr(item, aliases, chests) for item in expr.items)
    parts = []
    for item in expr.items:
        value = _render_expr(item, aliases, chests)
        if isinstance(item, Series):
            left, right = ("[", "]") if expression_depth(item) else ("(", ")")
            value = left + value + right
        parts.append(value)
    return "/".join(parts)


def _atoms(expr: Expression) -> list[Room | Reference]:
    if isinstance(expr, (Room, Reference)):
        return [expr]
    return [atom for item in expr.items for atom in _atoms(item)]


def encode_map(graph: PublicMap, *, max_depth: int | None = 2) -> MapEncoding:
    """编码输入的普通拓扑；max_depth 是硬上限，None 用于不限深度审计。

    超深时保护真实入口并重新归并，以节点引用替代嵌套。所有引用都可中途选择，
    表达式不是不可中断的动作宏。输入节点、边、元数据不会被修改。
    编号相对当前输入的最大单链层列顺序；不同裁剪 snapshot 不承诺相同字母。
    """
    _validate_graph(graph)
    if max_depth is not None and (type(max_depth) is not int or max_depth < 0):
        raise ValueError("max_depth 必须是非负整数或 None")
    # 规范边顺序，保留信息但不依赖调用方 dict/children 插入顺序。
    graph = PublicMap(
        {
            p: PublicNode(
                p, n.kind, tuple(sorted(n.children, key=_order)), n.visited, n.current
            )
            for p, n in graph.nodes.items()
        },
        graph.current,
        graph.name,
        dict(graph.boss_names),
        graph.flight_charges_left,
    )
    labels = _original_labels(graph)
    chests = {
        p: f"宝{i}"
        for i, p in enumerate(
            sorted(
                (p for p, n in graph.nodes.items() if n.kind == "Treasure"), key=_order
            ),
            1,
        )
    }
    final_campfires = terminal_campfire_labels(graph)
    named_rooms = {**chests, **final_campfires}
    cut = _chest_cut(graph)
    parents = {c for n in graph.nodes.values() for c in n.children}
    roots = set(graph.nodes) - parents
    protected = roots | set(named_rooms)
    if graph.current is not None:
        protected.add(graph.current)
        protected.update(graph.nodes[graph.current].children)
    specs = (
        [("全程", graph.nodes, set())]
        if cut is None
        else [
            (
                "前半程：到宝箱结束",
                {p: n for p, n in graph.nodes.items() if p[1] <= cut},
                {p for p in chests if p[1] == cut},
            ),
            (
                "后半程：从宝箱出发",
                {p: n for p, n in graph.nodes.items() if p[1] >= cut},
                set(),
            ),
        ]
    )

    def compile_sections() -> tuple[MapSection, ...]:
        return tuple(
            MapSection(
                title,
                _merge_chest_sources(
                    _compile(nodes, protected, terminals, set(final_campfires))
                ),
            )
            for title, nodes, terminals in specs
        )

    sections = compile_sections()
    unbounded = max(
        expression_depth(line.expression)
        for section in sections
        for line in section.lines
    )
    if max_depth is not None:
        while True:
            needed = set().union(
                *(
                    _cuts(line.expression, max_depth)
                    for section in sections
                    for line in section.lines
                )
            )
            if not needed:
                break
            if not needed - protected:
                # 合并宝箱来源本身可能增加一层；保留分行总可达到零层。
                sections = tuple(
                    MapSection(
                        title,
                        _compile(nodes, protected, terminals, set(final_campfires)),
                    )
                    for title, nodes, terminals in specs
                )
                needed = set().union(
                    *(
                        _cuts(line.expression, max_depth)
                        for section in sections
                        for line in section.lines
                    )
                )
                if not needed:
                    break
                if not needed - protected:
                    raise ValueError("表达式无法在实际入口处满足深度限制")
            protected.update(needed)
            sections = compile_sections()
    depth = max(
        expression_depth(line.expression)
        for section in sections
        for line in section.lines
    )
    aliases = dict(named_rooms)
    for section in sections:
        for line in section.lines:
            for p in line.entries:
                if p not in aliases:
                    aliases[p] = "当前" if p == graph.current else labels.get(p, "")
            for atom in _atoms(line.expression):
                if isinstance(atom, Reference) and atom.position not in aliases:
                    aliases[atom.position] = (
                        "当前"
                        if atom.position == graph.current
                        else labels.get(atom.position, "")
                    )
    # 深度保护可能在原始单链内部新增入口；新编号排在整图原始编号之后。
    serial = len(labels)
    for p in sorted(aliases, key=_order):
        if not aliases[p]:
            serial += 1
            aliases[p] = _letters(serial)
    header = [
        f"地图：{graph.name or '名称未提供'}",
        "首领："
        + (
            "、".join(
                f"{name}（列{p[0]}，行{p[1]}）"
                for p, name in sorted(
                    graph.boss_names.items(), key=lambda x: _order(x[0])
                )
            )
            or "名称未提供"
        ),
    ]
    header.append(
        "当前位置："
        + (
            room_label(graph.nodes[graph.current].kind, graph.current)
            if graph.current is not None
            else "未选择"
        )
    )
    header += [
        "规则：/优先于→；多房间支路用括号，嵌套外[]内()；冒号后的第一个房间就是别名对应节点。",
        "房型：战/精/火/店/宝/?/先古/首领；每个房间写作房型(列,行)。同坐标指同一实际房间；字母命名入口保留共享关系，引用可在任意房间中断。",
    ]
    if graph.flight_charges_left > 0:
        header.append(f"飞鞋剩余次数：{graph.flight_charges_left}；仅编码普通连线，不展开飞行。")
    if cut is not None:
        header.append(f"宝箱分界：行{cut}")
    bindings = [
        "别名坐标："
        + "；".join(
            f"{name}=({p[0]},{p[1]})"
            for p, name in sorted(aliases.items(), key=lambda x: _order(x[0]))
        )
    ]
    mappings = []
    number = 0
    for section in sections:
        header += ["", f"【{section.title}】"]
        for line in section.lines:
            number += 1
            prefix = "" if line.continuation else aliases[line.entries[0]] + "："
            header.append(prefix + _render_expr(line.expression, aliases, named_rooms))
            mappings.append(
                f"式{number}："
                + " ".join(
                    f"({a.position[0]},{a.position[1]})"
                    for a in _atoms(line.expression)
                )
            )
    bindings += ["", "坐标映射（按各式房间/引用出现顺序）：", *mappings]
    result = MapEncoding(
        graph,
        aliases,
        "\n".join(header) + "\n",
        depth,
        unbounded,
        chests,
        sections,
        bindings_text="\n".join(bindings) + "\n",
        final_campfires=final_campfires,
    )
    result.validate()
    return result


def decode_map(encoding: MapEncoding) -> PublicMap:
    """从最终带坐标 AST 恢复全部节点/普通边，不使用原图节点或原图边。"""
    rooms: dict[Coord, Room] = {}
    edges: set[tuple[Coord, Coord]] = set()
    references: set[Coord] = set()

    def visit(expr: Expression) -> tuple[set[Coord], set[Coord]]:
        if isinstance(expr, Reference):
            references.add(expr.position)
            return {expr.position}, {expr.position}
        if isinstance(expr, Room):
            if expr.position in rooms and rooms[expr.position] != expr:
                raise ValueError("同坐标房间定义冲突")
            rooms[expr.position] = expr
            return {expr.position}, {expr.position}
        if not expr.items:
            raise ValueError("表达式不得包含空序列或零房间 choice")
        branches = [visit(item) for item in expr.items]
        if isinstance(expr, Choice):
            return set().union(*(a for a, _ in branches)), set().union(
                *(b for _, b in branches)
            )
        for (_, ends), (starts, _) in pairwise(branches):
            edges.update((a, b) for a in ends for b in starts)
        return branches[0][0], branches[-1][1]

    for section in encoding.sections:
        for line in section.lines:
            starts, _ = visit(line.expression)
            first = (
                line.expression.items[0]
                if isinstance(line.expression, Series)
                else line.expression
            )
            if starts != set(line.entries) or (
                not line.continuation
                and (len(starts) != 1 or not isinstance(first, Room))
            ):
                raise ValueError("别名定义必须对应实际单入口房间")
    if references - rooms.keys():
        raise ValueError("表达式引用缺少房间定义")
    children: dict[Coord, list[Coord]] = {p: [] for p in rooms}
    for a, b in edges:
        children[a].append(b)
    header = encoding.graph
    graph = PublicMap(
        {
            p: PublicNode(
                p,
                room.kind,
                tuple(sorted(children[p], key=_order)),
                room.visited,
                room.current,
            )
            for p, room in rooms.items()
        },
        header.current,
        header.name,
        dict(header.boss_names),
        header.flight_charges_left,
    )
    _validate_graph(graph)
    return graph
