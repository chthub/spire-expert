"""公开地图的路线摘要与可达子图；不搜索隐藏房间，也不替玩家决定路线。"""
from __future__ import annotations

import copy
import json
from collections import deque
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sim.mapfmt import room_label

if TYPE_CHECKING:
    from sim.descriptions import Descriptions
    from sim.env import SpireEnv
    from sim.mapfmt import PublicMap

Coord = tuple[int, int]
_TYPES = {
    "Monster": ("普通战斗", "Monster"), "Elite": ("精英", "Elite"), "Boss": ("首领", "Boss"),
    "Shop": ("商店", "Shop"), "RestSite": ("篝火", "Rest site"), "Treasure": ("宝箱", "Treasure"),
    "Unknown": ("未知", "Unknown"), "Ancient": ("先古之民", "Ancient"),
}


def _coord(value: Any) -> Coord | None:
    if isinstance(value, dict):
        value = (value.get("col"), value.get("row"))
    if isinstance(value, (tuple, list)) and len(value) == 2 and all(type(n) is int for n in value):
        return value[0], value[1]
    return None


def _order(position: Coord) -> tuple[int, int]:
    return position[1], position[0]


def _graph(visible: dict[str, Any]) -> tuple[dict[Coord, dict[str, Any]], Coord | None]:
    """合并公开 boss 元节点，不修改入参，不保留非展示字段。"""
    nodes: dict[Coord, dict[str, Any]] = {}
    for row in visible.get("rows", []):
        for raw in row:
            if not isinstance(raw, dict):
                continue
            position = _coord(raw)
            if position is None:
                continue
            children = [_coord(child) for child in raw.get("children", [])]
            nodes[position] = {"type": raw.get("type", "Unknown"),
                               "children": [child for child in children if child is not None],
                               "visited": bool(raw.get("visited", False)), "current": bool(raw.get("current", False))}
    boss_positions: dict[str, Coord] = {}
    for slot in ("boss", "second_boss"):
        raw = visible.get(slot)
        if not isinstance(raw, dict):
            continue
        position = _coord(raw)
        if position is None:
            continue
        boss_positions[slot] = position
        node = nodes.setdefault(position, {"children": [], "visited": False, "current": False})
        node["type"] = "Boss"
        node["boss_id"] = raw.get("id")
        for flag in ("visited", "current"):
            if flag in raw:
                node[flag] = bool(raw[flag])
        if "children" in raw:
            node["children"] = [p for child in raw["children"] if (p := _coord(child)) is not None]
    first, second = boss_positions.get("boss"), boss_positions.get("second_boss")
    if (first is not None and second is not None and first in nodes and second in nodes
            and second[1] == first[1] + 1 and second not in nodes[first]["children"]):
        # full_map 的 boss 元节点不序列化 children，但 second_boss 的公开语义
        # 就是其下一场首领战（ActMap.attach_second_boss 的真实常规边）。
        # 仅补这条已知顺序，不制造任意飞行边。
        nodes[first]["children"].append(second)
    for node in nodes.values():
        node["children"] = sorted({child for child in node["children"] if child in nodes}, key=_order)
    current = _coord(visible.get("current_coord"))
    if current not in nodes:
        flagged = [position for position, node in nodes.items() if node["current"]]
        current = flagged[0] if len(flagged) == 1 else None
    for position, node in nodes.items():
        node["current"] = position == current
    return nodes, current


@lru_cache(maxsize=1)
def _encounter_names() -> dict[str, str]:
    path = Path(__file__).resolve().parents[1] / "gamedb" / "v0.111.0" / "encounters.json"
    aliases = {}
    for row in json.loads(path.read_text()):
        for alias in (row["id"], row["zhs"]["name"], row["eng"]["name"]):
            aliases[alias.casefold()] = row["id"]
    return aliases


def _reachable(nodes: dict[Coord, dict[str, Any]], current: Coord | None, flights: int) -> set[Coord]:
    if current is None:
        return set(nodes)  # 还未选择起点，不能剪掉任何可选分支。
    if flights > 0:
        # 有可用飞鞋时保守展示所有未来节点；这不表示能无限飞行。
        return {current} | {position for position in nodes if position[1] > current[1]}
    reached = {current}
    pending = deque([current])
    while pending:
        position = pending.popleft()
        for child in nodes[position]["children"]:
            if child[1] > position[1] and child not in reached:
                reached.add(child)
                pending.append(child)
    return reached


def _plan_suffix(plan: Any, plan_act: int | None, act: int, nodes: dict[Coord, dict[str, Any]],
                 current: Coord | None, flights: int) -> tuple[list[Coord], str | None]:
    """返回尚未走过且合法的计划后缀；错误码仅供本模块本地化。"""
    if plan_act != act:
        return [], "act"
    path = [_coord(position) for position in plan]
    if any(position is None or position not in nodes for position in path):
        return [], "node"
    # 之后只处理已验证的坐标，不把任意对象拼进展示文本。
    coordinates: list[Coord] = [position for position in path if position is not None]
    if len(set(coordinates)) != len(coordinates):
        return [], "adjacent"
    if any(b[1] != a[1] + 1 for a, b in pairwise(coordinates)):
        return [], "adjacent"
    prefix: list[Coord] = []
    if current is not None:
        past = [position for position in coordinates if position[1] < current[1]]
        if any(not nodes[position]["visited"] for position in past):
            return [], "deviation"
        if any(position[1] == current[1] and position != current for position in coordinates):
            return [], "deviation"
        if current in coordinates:
            suffix = coordinates[coordinates.index(current) + 1:]
        elif coordinates and coordinates[0][1] > current[1]:
            suffix = coordinates
        else:
            return [], "deviation"
        previous = current
    else:
        suffix = coordinates
        roots = sorted((position for position in nodes if position[1] == min(p[1] for p in nodes)), key=_order)
        if not suffix:
            return [], None
        if suffix[0] in roots:
            previous, suffix = suffix[0], suffix[1:]
            # 起点尚未访问，计划中的起点仍应展示。
            prefix = [previous]
        else:
            candidates = [root for root in roots if suffix[0][1] == root[1] + 1]
            connected = [root for root in candidates if suffix[0] in nodes[root]["children"]]
            if connected:
                previous = connected[0]
            elif candidates and flights:
                previous = candidates[0]
            else:
                return [], "adjacent" if not candidates else "flight"
            prefix = []
    remaining = flights
    for target in suffix:
        if target[1] != previous[1] + 1:
            return [], "adjacent"
        if target not in nodes[previous]["children"]:
            remaining -= 1
            if remaining < 0:
                return [], "flight"
        previous = target
    return (prefix + suffix if current is None else suffix), None


def route_view(env: SpireEnv, visible: dict[str, Any], descriptions: Descriptions, *, public_graph: PublicMap | None = None) -> dict[str, Any]:
    """返回计划文字及可达子图；历史只来自显式 visited/current，未来只来自传入计划。"""
    rm = env.rm
    if rm is None:
        raise RuntimeError("环境尚未 reset，无法展示路线")
    act = rm.act_index
    flights = env.flight_charges_left
    nodes, current = _graph(visible)
    lang = descriptions.lang

    def tr(zh: str, en: str) -> str:
        return zh if lang == "zhs" else en

    def label(position: Coord) -> str:
        node = nodes[position]
        kind = node["type"]
        text = room_label(kind, position)
        if kind == "Ancient" and act == 1 and position[1] == 0:
            text += "（" + descriptions.name("events", "NEOW") + "）"
        elif kind == "Boss":
            raw = node.get("boss_id")
            boss_id = _encounter_names().get(raw.casefold()) if isinstance(raw, str) else None
            name = descriptions.name("encounters", boss_id) if boss_id else tr("身份未核验", "identity unverified")
            text += "（" + name + "）"
        if position == current:
            text += tr("（当前位置）", " (current position)")
        return text

    history = sorted((position for position, node in nodes.items()
                      if node["visited"] and (current is None or position[1] <= current[1])), key=_order)
    if current is not None and current not in history:
        history.append(current)
        history.sort(key=_order)
    parts = [label(position) for position in history]
    plan = env.route_plan
    group = getattr(env, "route_group", None)
    if group is not None:
        summary: Any
        summary_method = getattr(env, "route_group_summary", None)
        if callable(summary_method):
            summary = summary_method(public_graph=public_graph, compact=bool(getattr(env, "in_combat", False)), lang=lang)
        else:
            preview = copy.deepcopy(group)
            preview.check_state(act, current, flights)
            summary = preview.summary(compact=bool(getattr(env, "in_combat", False)), lang=lang)
        if summary is not None:
            parts.append(summary["text"])
    elif not nodes:
        parts.append(tr("地图不可用，需重新规划", "Map unavailable; replanning required"))
    elif not plan:
        parts.append(tr("后续未规划", "Further route unplanned"))
    else:
        suffix, error = _plan_suffix(plan, env.route_plan_act, act, nodes, current, flights)
        if error:
            reasons = {
                "act": ("计划不属于当前幕", "plan belongs to another or unspecified act"),
                "node": ("计划含当前地图不存在的节点", "plan contains an unavailable node"),
                "adjacent": ("计划必须逐行前进，不能跨行或重复节点", "plan must advance one row at a time without repeats"),
                "deviation": ("已偏离原计划", "the original route was not followed"),
                "flight": ("非连线路段超过剩余飞鞋次数", "off-path moves exceed remaining flight charges"),
            }
            parts.append(tr("需重新规划", "Replanning required") + "（" + tr(*reasons[error]) + "）")
        else:
            parts.extend(label(position) for position in suffix)
            last = suffix[-1] if suffix else current
            if last is None or nodes[last]["children"]:
                parts.append(tr("后续未规划", "Further route unplanned"))
    keep = _reachable(nodes, current, flights)
    result: dict[str, Any] = {"planned_route": "→".join(parts), "reachable_nodes": [
        {"position": {"column": position[0], "row": position[1]},
         "type": tr(*_TYPES.get(nodes[position]["type"], ("未知节点", "Unknown node"))),
         "children": [{"column": child[0], "row": child[1]} for child in nodes[position]["children"] if child in keep],
         "visited": nodes[position]["visited"], "current": nodes[position]["current"]}
        for position in sorted(keep, key=_order)
    ]}
    if flights > 0:
        result["flight_charges_left"] = flights
    return result


def demo_route(env: SpireEnv, visible: dict[str, Any]) -> list[Coord]:
    """样例专用：按 BFS 与坐标顺序取一条常规连线路线，不声明最优、不消耗飞鞋。

    不写 env.route_plan；调用方必须显式设置演示计划。无法到达公开最终首领时返回空。
    """
    nodes, current = _graph(visible)
    if not nodes:
        return []
    starts = [current] if current is not None else sorted(
        (position for position in nodes if position[1] == min(p[1] for p in nodes)), key=_order)
    goal = _coord(visible.get("second_boss")) or _coord(visible.get("boss"))
    queue = deque((position, [position]) for position in starts)
    seen = set(starts)
    while queue:
        position, path = queue.popleft()
        if position == goal or (goal is None and not nodes[position]["children"]):
            return path
        for child in nodes[position]["children"]:
            if child[1] == position[1] + 1 and child not in seen:
                seen.add(child)
                queue.append((child, path + [child]))
    return []
