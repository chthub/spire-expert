"""公开地图的确定前方概况；只读计划，不预测问号房或替玩家选路。"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from sim.map_view import public_map_from_env
from sim.mapfmt import Coord, PublicMap, room_label
from sim.routes import _plan_suffix

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sim.env import SpireEnv
    from sim.route_groups import RouteGroupPlan

_TARGETS = {
    "RestSite": ("篝火", "campfire"),
    "Elite": ("精英", "elite"),
    "Shop": ("商店", "shop"),
    "Treasure": ("宝箱", "treasure"),
    "Boss": ("首领", "boss"),
}


def _target_forecast(
    graph: PublicMap,
    *,
    point_plan: Sequence[Coord] = (),
    plan_act: int | None = None,
    act: int = 1,
    group_plan: RouteGroupPlan | None = None,
) -> tuple[dict[str, int | None], bool]:
    """纯公开图计算：返回五种引擎房型的最少移动步数，缺省为 None。

    graph 应保留公开历史（供点计划 visited 校验）和未来节点。无当前位置时
    不猜起点，返回全部 None。组计划优先；副本 reconcile 失败时按未规划处理。
    点计划复用 route_view 的后缀校验，合法前缀结束后开放全部合法后继。
    普通搜索状态为（位置、剩余飞鞋），组计划保留完整乘积状态 ID。
    """
    distances: dict[str, int | None] = dict.fromkeys(_TARGETS)
    current = graph.current
    if current is None or current not in graph.nodes:
        return distances, False

    def record(position: Coord, steps: int) -> None:
        kind = graph.nodes[position].kind
        if kind in distances:
            old = distances[kind]
            if old is None or steps < old:
                distances[kind] = steps

    remaining, initial_steps = graph.flight_charges_left, 0
    constrained = False
    if group_plan is not None:
        preview = deepcopy(group_plan)
        if preview.reconcile(graph, act) and preview.status == "active":
            # 不按位置合并：同一物理合流点可能具有不同语法/资源后继。
            outgoing: dict[int, list[int]] = {}
            for edge in preview.edges:
                outgoing.setdefault(edge.source, []).append(edge.target)
            pending = deque((i, 0) for i in preview.cursor)
            seen = set(preview.cursor)
            while pending:
                source, steps = pending.popleft()
                for target in outgoing.get(source, ()):
                    if target not in seen:
                        seen.add(target)
                        record(preview.states[target].position, steps + 1)
                        pending.append((target, steps + 1))
            return distances, True
        # 组计划存在时，旧点计划不生效，与 route_view 的优先级一致。
    elif point_plan:
        nodes = {
            p: {
                "type": n.kind,
                "children": n.children,
                "visited": n.visited,
                "current": n.current,
            }
            for p, n in graph.nodes.items()
        }
        suffix, error = _plan_suffix(
            point_plan, plan_act, act, nodes, current, graph.flight_charges_left
        )
        if error is None:
            constrained = bool(suffix)
            remaining = graph.flight_charges_left
            for steps, target in enumerate(suffix, 1):
                remaining -= int(target not in graph.nodes[current].children)
                record(target, steps)
                current = target
            initial_steps = len(suffix)

    rows: dict[int, list[Coord]] = {}
    for position in graph.nodes:
        rows.setdefault(position[1], []).append(position)
    queue = deque([(current, remaining, initial_steps)])
    visited = {(current, remaining)}
    while queue:
        position, remaining, steps = queue.popleft()
        ordinary = graph.nodes[position].children
        targets = rows.get(position[1] + 1, ()) if remaining else ordinary
        for target in targets:
            cost = int(target not in ordinary)
            state = target, remaining - cost
            if state not in visited:
                visited.add(state)
                record(target, steps + 1)
                queue.append((*state, steps + 1))
    return distances, constrained


def shortest_target_steps(
    graph: PublicMap,
    *,
    point_plan: Sequence[Coord] = (),
    plan_act: int | None = None,
    act: int = 1,
    group_plan: RouteGroupPlan | None = None,
) -> dict[str, int | None]:
    """纯图最少步数；五种引擎房型为键，不可达为 None，不计当前房间。

    点前缀后开放后继；组计划保留语法/资源状态；失效或完成计划按未规划处理。
    不修改 graph 或计划。缺少当前位置时不猜起点，所有距离返回 None。
    """
    distances, _ = _target_forecast(
        graph, point_plan=point_plan, plan_act=plan_act, act=act, group_plan=group_plan
    )
    return distances


def forward_overview(env: SpireEnv, *, lang: str = "zhs") -> dict[str, Any]:
    """已本地化的 root forward_overview 字段，不执行动作或修改计划。

    中文键：当前位置、最少步数、本幕剩余层数、范围、可选飞鞋余量。
    英文键：current_position、minimum_steps、remaining_act_rows、scope、可选
    flight_charges_left。房间位置沿用统一坐标语法；英文房型使用引擎名。
    无地图/无当前位置时位置与剩余层数为“无”/“None”，距离同样标缺省。
    """
    if lang not in {"zhs", "eng"}:
        raise ValueError("地图语言必须是 zhs 或 eng")
    graph = public_map_from_env(env, full=True)
    rm = env.rm
    distances, constrained = _target_forecast(
        graph,
        point_plan=env.route_plan,
        plan_act=env.route_plan_act,
        act=rm.act_index if rm is not None else 1,
        group_plan=env.route_group,
    )
    zh = lang == "zhs"
    missing = "无" if zh else "None"
    position = graph.current
    location = missing
    remaining_rows: int | str = missing
    if position is not None and position in graph.nodes:
        kind = graph.nodes[position].kind
        location = (
            room_label(kind, position) if zh else f"{kind}({position[0]},{position[1]})"
        )
        remaining_rows = max(p[1] for p in graph.nodes) - position[1]
    result = {
        "当前位置" if zh else "current_position": location,
        "最少步数" if zh else "minimum_steps": {
            labels[0 if zh else 1]: missing
            if distances[kind] is None
            else distances[kind]
            for kind, labels in _TARGETS.items()
        },
        "本幕剩余层数" if zh else "remaining_act_rows": remaining_rows,
        "范围" if zh else "scope": (
            ("当前有效计划" if constrained else "所有可达路径")
            if zh
            else ("current valid plan" if constrained else "all reachable paths")
        ),
    }
    if graph.flight_charges_left or (
        rm is not None
        and any(r.rsplit(".", 1)[-1] == "WINGED_BOOTS" for r in rm.relics())
    ):
        result["飞鞋余量" if zh else "flight_charges_left"] = graph.flight_charges_left
    return result
