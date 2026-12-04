"""公开地图适配与模型投影；原始坐标图仅供执行、绘图和独立审计。

所有入口只读玩家已公开地图，不经 Renderer，也不调用 route_view。
原生表达式内嵌逐房坐标；完整节点属性及拓扑仍从经校验的同名 .map.json 读取。
"""

# ruff: noqa: TRY004 -- 与 mapfmt 的公开解析接口一致，统一用 ValueError。
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sim.mapfmt import (
    KINDS,
    MapEncoding,
    PublicMap,
    PublicNode,
    _render_expr,
    _validate_graph,
    encode_map,
    map_from_snapshot,
    room_label,
)
from sim.mapfmt import (
    _coord as _snapshot_coord,
)
from sim.routes import _TYPES, _coord, _graph, _order, _reachable

if TYPE_CHECKING:
    from sim.descriptions import Descriptions
    from sim.env import SpireEnv

_VERSION = "v0.111.0"


def public_map_from_visible(
    visible: dict[str, Any], context: dict[str, Any], flight_charges_left: int = 0,
    *, full: bool = False,
) -> PublicMap:
    """将同一次观察的公开地图/context 白名单化，保留实际可达节点与元数据。

    空地图返回 nodes={}，供展示层显式说明不可用；编码/候选接口仍拒绝空图。
    正剩余飞鞋保留未来公开房间，具体可行性由候选的有限资源状态检查。
    full=True 保留本幕全部公开节点供稳定主体/审计使用；执行层默认仍剪枝。
    """
    if type(flight_charges_left) is not int or flight_charges_left < 0:
        raise ValueError("飞鞋剩余次数必须是非负整数")
    for row in visible.get("rows", []):
        for raw in row:
            if isinstance(raw, dict) and _coord(raw) is not None:
                kind = raw.get("type")
                if not isinstance(kind, str) or kind not in KINDS:
                    raise ValueError("未知地图房型，不能视为玩家可见的问号房")
    nodes, current = _graph(visible)
    keep = set(nodes) if full else _reachable(nodes, current, flight_charges_left)
    bosses = {}
    for boss in context.get("bosses", []):
        position = _coord(boss.get("position"))
        if position is not None:
            bosses[position] = boss["name"]
    graph = PublicMap(
        {
            p: PublicNode(
                p,
                node["type"],
                tuple(c for c in node["children"] if c in keep),
                node["visited"],
                node["current"],
            )
            for p in sorted(keep, key=_order)
            for node in [nodes[p]]
        },
        current,
        context.get("act_name", ""),
        bosses,
        flight_charges_left,
    )
    if graph.nodes:
        _validate_graph(graph)
    return graph


def public_map_from_env(
    env: SpireEnv, descriptions: Descriptions | None = None, *, full: bool = False
) -> PublicMap:
    """直接从公开接口构图；默认实际可达，full=True 仅供整幕展示/审计。"""
    from sim.descriptions import Descriptions
    from sim.visible_context import visible_context

    if env.game_version != _VERSION:
        raise ValueError(f"公开地图仅支持 {_VERSION}")
    descriptions = descriptions if descriptions is not None else Descriptions("zhs")
    visible = env.visible_map() or {}
    context = visible_context(env, descriptions)
    return public_map_from_visible(visible, context, env.flight_charges_left, full=full)


def public_map_snapshot(graph: PublicMap, *, lang: str = "zhs") -> dict[str, Any]:
    """独立公开 raw-map 审计源；不是模型输入。保留旧 map_from_snapshot schema。"""
    if lang not in ("zhs", "eng"):
        raise ValueError("地图语言必须是 zhs 或 eng")
    _validate_graph(graph)
    zh = lang == "zhs"

    def key(en: str, cn: str) -> str:
        return cn if zh else en

    def position(p):
        return {key("column", "列"): p[0], key("row", "行"): p[1]}

    raw = {
        key("act_name", "地图名称"): graph.name,
        key("bosses", "本幕最终Boss"): [
            {key("name", "名称"): name, key("position", "位置"): position(p)}
            for p, name in sorted(
                graph.boss_names.items(), key=lambda item: _order(item[0])
            )
        ],
        key("flight_charges_left", "飞鞋剩余次数"): graph.flight_charges_left,
        key("reachable_nodes", "可达路线"): [
            {
                key("position", "位置"): position(p),
                key("type", "类型"): _TYPES[node.kind][0 if zh else 1],
                key("children", "后续节点"): [position(c) for c in node.children],
                key("visited", "已访问"): node.visited,
                key("current", "是否当前位置"): node.current,
            }
            for p, node in sorted(graph.nodes.items(), key=lambda item: _order(item[0]))
        ],
    }
    return {
        key("version", "游戏版本"): _VERSION,
        key("current_room", "当前房间"): {
            key("position", "位置"): position(graph.current)
            if graph.current is not None
            else None
        },
        key("map", "地图"): raw,
    }


def _native_routes(encoding, *, lang: str) -> list[dict[str, Any]]:
    titles = {
        "全程": "Full route",
        "前半程：到宝箱结束": "Before treasure (inclusive)",
        "后半程：从宝箱出发": "After treasure (starts at treasure)",
    }
    named = {**encoding.chests, **encoding.final_campfires}
    entries = {
        p: room_label(encoding.graph.nodes[p].kind, p)
        if p in named and label != "当前"
        else label
        for p, label in encoding.aliases.items()
    }
    return [
        {
            "stage": section.title if lang == "zhs" else titles[section.title],
            "lines": [
                ("" if line.continuation else entries[line.entries[0]] + "：")
                + _render_expr(line.expression, encoding.aliases, named)
                for line in section.lines
            ],
        }
        for section in encoding.sections
    ]


def stable_map_encoding(graph: PublicMap) -> MapEncoding:
    """完整公开图的规范编码：展示与自由式入口解析共用，忽略访问/当前位置。"""
    normalized = PublicMap(
        {p: PublicNode(p, n.kind, n.children) for p, n in graph.nodes.items()},
        name=graph.name, boss_names=dict(graph.boss_names),
    )
    encoding = encode_map(normalized)
    children = {child for node in normalized.nodes.values() for child in node.children}
    roots = sorted(normalized.nodes.keys() - children, key=_order)
    for i, root in enumerate(roots, 1):
        encoding.aliases[root] = "起点" if len(roots) == 1 else f"入口{i}"
    return encoding


def _stable_native_routes(graph: PublicMap, *, lang: str) -> list[dict[str, Any]]:
    return _native_routes(stable_map_encoding(graph), lang=lang)


def map_presentation(
    graph: PublicMap, *, lang: str = "zhs", k: int = 10,
    full_graph: PublicMap | None = None, stable_syntax: bool = False,
    native_encoding: MapEncoding | None = None,
) -> dict[str, Any]:
    """模型共享投影（内部英文 key）：原生逐房坐标、候选关键坐标，无审计绑定或资源 AST。

    native_routes=[{stage,lines}]；route_candidates=[{index,expression,
    room_counts:{campfires,elites,shops,unknowns,combats},path_count,
    flight_range?}]。计数为 int 或 [min,max]；flight_range 仅正剩余时输出。
    """
    from sim.map_candidates import COUNTED_KINDS, generate_route_candidates

    if lang not in ("zhs", "eng"):
        raise ValueError("地图语言必须是 zhs 或 eng")
    if type(k) is not int or k < 0:
        raise ValueError("k 必须是非负整数")
    zh = lang == "zhs"
    syntax = (
        "战/精/火/店/宝/?/先古/首领为房型，?未知；房型(列,行)定位节点。"
        "→顺序，/选择且优先于→；括号包支路，冒号定义入口，当前为当前位置，宝箱分段不重复计数。"
        "候选从下一房开始，只在全部首步及宝箱/末火/首领带坐标；按已知篝火数排序、补给骨架归组，非最优保证。"
        "引N为候选内引用。计数为整数或[最少,最多]，极值未必同时可达。"
        if zh
        else "战/精/火/店/宝/?/先古/首领 mean combat/elite/campfire/shop/treasure/unknown/ancient/boss; ? stays unknown. "
        "Room(column,row) locates a node. → sequences; / chooses and binds tighter; brackets enclose branches, colons define entries, 当前 marks the current position; count shared treasure once. "
        "Candidates start next room, coordinate every first step plus treasures/final campfires/bosses, rank by known campfires and group by supply skeleton, without optimality guarantees. "
        "引N is candidate-local. Counts are integers or [min,max]; extrema may not coincide."
    )
    if stable_syntax or graph.flight_charges_left > 0:
        syntax += (
            "原生图仅含普通连线；候选〔飞1〕表示进入下一行房间耗1次飞鞋，飞行范围为整条后续路径的消耗。"
            if zh
            else " Native routes contain ordinary edges only; 〔飞1〕 spends 1 flight charge entering the next row. Flight ranges count charges for the whole future path."
        )
    result: dict[str, Any] = {
        "route_syntax": syntax,
        "native_routes": [],
        "route_candidates": [],
    }
    if full_graph is not None:
        result["map_scope"] = (
            "本幕完整公开图，可能含已走过或不可达分支；可执行路线以当前合法动作和飞鞋余量为准。"
            if zh else "Full public act map; it may include past or unreachable branches. Follow current legal actions and remaining flight charges."
        )
        if full_graph.nodes:
            result["native_routes"] = _native_routes(
                native_encoding if native_encoding is not None else stable_map_encoding(full_graph), lang=lang
            )
    if not graph.nodes:
        result["route_note"] = (
            "地图不可用，未生成路线。"
            if zh
            else "Map unavailable; no routes generated."
        )
        return result
    encoding = encode_map(graph)
    if full_graph is None:
        result["native_routes"] = _native_routes(encoding, lang=lang)
    if graph.current is None:
        result["route_note"] = (
            "当前位置未知，未生成候选。"
            if zh
            else "Current position unavailable; no candidates generated."
        )
        return result
    if not any(node.kind == "Boss" for node in graph.nodes.values()):
        result["route_note"] = (
            "缺少公开最终首领，未生成完整候选。"
            if zh
            else "Public final boss unavailable; no complete candidates generated."
        )
        return result
    candidates = generate_route_candidates(
        graph,
        k=k,
        aliases=encoding.aliases,
        chests=encoding.chests,
        final_campfires=encoding.final_campfires,
    )
    count_keys = ("campfires", "elites", "shops", "unknowns", "combats")
    for i, route in enumerate(candidates.routes, 1):
        counts = {
            key: lo if lo == hi else [lo, hi]
            for key, kind in zip(count_keys, COUNTED_KINDS, strict=True)
            for lo, hi in [route.room_counts[kind]]
        }
        item: dict[str, Any] = {
            "index": i,
            "expression": route.expression,
            "room_counts": counts,
            "path_count": route.path_count,
        }
        if graph.flight_charges_left > 0:
            item["flight_range"] = [route.min_flights, route.max_flights]
        result["route_candidates"].append(item)
    if candidates.reason:
        result["route_note"] = (
            candidates.reason
            if zh
            else {
                "当前位置已经是最终首领，没有后续路线。": "Already at the final boss; no future route.",
                "k=0，未请求路线候选。": "k=0; no candidates requested.",
                "从当前位置无法在剩余飞鞋次数内到达最终首领。": "The final boss cannot be reached within remaining flight charges.",
                "从当前位置无法沿公开连线到达最终首领。": "The final boss cannot be reached along public connections.",
            }[candidates.reason]
        )
    return result


def _legacy_native_routes(encoding, *, lang: str) -> list[dict[str, Any]]:
    """仅从已校验侧车编码旧展示，用于只读兼容历史无坐标预览。"""
    named = {**encoding.chests, **encoding.final_campfires}

    def old_label(match: re.Match[str]) -> str:
        kind, col, row = match.groups()
        return named.get((int(col), int(row)), kind)

    return [
        {
            "stage": section["stage"],
            "lines": [
                re.sub(r"(先古|首领|[战精火店宝?])\((\d+),(\d+)\)", old_label, line)
                for line in section["lines"]
            ],
        }
        for section in _native_routes(encoding, lang=lang)
    ]


def load_public_map(path: Path) -> PublicMap:
    """读取 raw/新旧紧凑 JSON，逐项校验同名 .map.json，拒绝缺失/过期侧车。"""
    snapshot = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(snapshot, dict):
        raise ValueError("地图 JSON 必须是对象")
    raw = snapshot.get("map", snapshot.get("地图"))
    if not isinstance(raw, dict):
        raise ValueError("snapshot 缺少公开地图")
    version = snapshot.get("version", snapshot.get("游戏版本"))
    if version is not None and version != _VERSION:
        raise ValueError(f"公开地图仅支持 {_VERSION}")
    if "reachable_nodes" in raw or "可达路线" in raw:
        return map_from_snapshot(snapshot)
    native = raw.get("native_routes", raw.get("原生路线"))
    if not isinstance(native, list):
        raise ValueError("缺少原始公开地图或紧凑原生路线")
    if version != _VERSION:
        raise ValueError(f"紧凑地图主体版本必须是 {_VERSION}")
    sidecar = Path(path).with_suffix(".map.json")
    if sidecar == Path(path) or not sidecar.is_file():
        raise ValueError(f"紧凑地图缺少公开地图侧车：{sidecar}；不能从表达式猜测坐标")
    source = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("公开地图侧车必须是对象")
    if source.get("version", source.get("游戏版本")) != _VERSION:
        raise ValueError(f"公开地图侧车版本必须是 {_VERSION}")
    graph = map_from_snapshot(source)

    def read_position(value: object, *, boss: bool = False):
        # 仅展示层新增字符串位置；历史主体和审计侧车仍支持数值坐标。
        if not isinstance(value, str):
            return _snapshot_coord(value)
        match = re.fullmatch(r"(?:先古|首领|[战精火店宝?])\((\d+),(\d+)\)", value)
        if match is None:
            raise ValueError("房间位置记法不一致")
        point = (int(match[1]), int(match[2]))
        node = graph.nodes.get(point)
        kind = "Boss" if boss else node.kind if node is not None else None
        if kind is None or value != room_label(kind, point):
            raise ValueError("房间位置与公开地图房型不一致")
        return point

    lang = "zhs" if "地图" in snapshot else "eng"
    room = snapshot.get("current_room", snapshot.get("当前房间", {}))
    if not isinstance(room, dict):
        raise ValueError("当前房间必须是字典")
    position = room.get("position", room.get("位置"))
    current = None if position is None else read_position(position)
    stable_map = "map_scope" in raw or "地图范围" in raw
    encoding = encode_map(graph)
    expected_versions = (
        [_stable_native_routes(graph, lang=lang)] if stable_map else [
            _native_routes(encoding, lang=lang),
            _legacy_native_routes(encoding, lang=lang),
        ]
    )
    bosses = raw.get("bosses", raw.get("本幕最终Boss", []))
    if not isinstance(bosses, list):
        raise ValueError("公开首领必须是列表")
    body_bosses = {}
    for boss in bosses:
        if not isinstance(boss, dict):
            raise ValueError("公开首领必须是字典")
        position = boss.get("position", boss.get("位置"))
        if position is not None:
            p = read_position(position, boss=True)
            if p in body_bosses:
                raise ValueError("公开首领存在重复坐标")
            body_bosses[p] = boss.get("name", boss.get("名称"))
    if lang == "zhs":
        expected_versions = [
            [{"阶段": item["stage"], "表达式行": item["lines"]} for item in routes]
            for routes in expected_versions
        ]
    changes = snapshot.get("map_changes", snapshot.get("地图变化", {}))
    if not isinstance(changes, dict):
        raise ValueError("地图变化必须是字典")
    flights = changes.get("flight_charges_left", changes.get("飞鞋剩余次数",
                         raw.get("flight_charges_left", raw.get("飞鞋剩余次数", 0))))
    if (
        graph.current != current
        or graph.name != raw.get("act_name", raw.get("地图名称"))
        or native not in expected_versions
        or body_bosses != graph.boss_names
        or graph.flight_charges_left != flights
    ):
        raise ValueError(
            "公开地图侧车与主体的当前位置、地图名称、公开首领、原生表达式或飞鞋余量不一致"
        )
    return graph
