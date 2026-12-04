"""两种后端共用的当步飞行目标与完整后续普通路线。"""
from sim.compact_route_variants import candidate_graph, candidate_variant_rows, complete_candidates, move_targets
from sim.mapfmt import PublicMap, room_label


def flight_candidate_rows(graph: PublicMap, columns: frozenset[int]) -> dict:
    _, flights = move_targets(graph,columns,can_fly=True)
    result = {}
    for target in flights:
        display = candidate_graph(graph,(target,))
        variants = complete_candidates(display,graph,frozenset({target[0]}),cut="two",two_room=True)
        rows = candidate_variant_rows(display,graph,variants)
        for section, candidates in rows.items():
            result[f"飞至{room_label(graph.nodes[target].kind,target)}〔消耗1次飞行〕/{section}"] = candidates
    return result
