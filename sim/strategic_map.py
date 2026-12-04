"""工具页使用的整幕公开地图；未知房间只输出问号。"""
from typing import Any

from sim.mapfmt import PublicMap, room_label


def full_map_snapshot(graph: PublicMap) -> dict[str,Any]:
    from sim.map_view import _native_routes, stable_map_encoding
    return {section['stage']:section['lines'] for section in _native_routes(stable_map_encoding(graph),lang='zhs')}


def raw_map_snapshot(graph: PublicMap) -> dict[str,Any]:
    return {"当前坐标":room_label(graph.nodes[graph.current].kind,graph.current) if graph.current in graph.nodes else None,
            "飞行剩余次数":graph.flight_charges_left,
            "首领":[{"位置":room_label(graph.nodes[point].kind,point),"名称":name} for point,name in sorted(graph.boss_names.items(),key=lambda item:(item[0][1],item[0][0]))],
            "节点":[{"位置":room_label(node.kind,point),"后继":[room_label(graph.nodes[target].kind,target) for target in node.children]}
                    for point,node in sorted(graph.nodes.items(),key=lambda item:(item[0][1],item[0][0]))]}
