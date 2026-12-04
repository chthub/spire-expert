"""补充路线约束与不一致的计划。"""
from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

from datagen.strategic_reading.maps import paths
from sim.mapfmt import room_label
from sim.strategic_map import full_map_snapshot


def questions(graph):
    graph = replace(graph, nodes={p: replace(n, current=False, visited=False) for p, n in graph.nodes.items()})
    from sim.compact_view import format_compact_text
    header = format_compact_text({'局面更新': {'本幕完整地图': full_map_snapshot(graph)}})
    yield from definition_questions(graph, header)
    yield from candidate_progress(graph, header)
    parents = defaultdict(set)
    for p, node in graph.nodes.items():
        for q in node.children:
            parents[q].add(p)
    def label(p):
        return room_label(graph.nodes[p].kind, p)
    elites = {p for p, n in graph.nodes.items() if n.kind == 'Elite'}
    selected = {p for p in elites if any(graph.nodes[q].kind == 'RestSite' for q in parents[p] | {a for b in parents[p] for a in parents[b]})}
    independent = {p for p in elites if any(graph.nodes[q].kind == 'RestSite' for q, node in graph.nodes.items() if p in node.children or any(p in graph.nodes[c].children for c in node.children))}
    yield header, '约束_精英前篝火', '哪些精英存在一条来路，使前一格或前两格有篝火？按行、列排序。', [label(p) for p in sorted(selected, key=lambda p:(p[1],p[0]))], [label(p) for p in sorted(independent, key=lambda p:(p[1],p[0]))], 2
    for p in sorted(graph.nodes):
        ps = paths(graph, p)
        if len(ps) <= 16:
            for threshold in (0, 1, 3, 4):
                primary = sum(sum(graph.nodes[q].kind == 'RestSite' for q in r[1:]) >= threshold for r in ps)
                secondary = sum(len(set(r[1:]) & {q for q, n in graph.nodes.items() if n.kind == 'RestSite'}) >= threshold for r in ps)
                yield header, '约束_至少N篝火', f'从{label(p)}出发后至少经过{threshold}个篝火的完整普通路线有多少条？不计当前位置。', primary, secondary, 3
            through = sorted('→'.join(label(q) for q in r) for r in ps if any(graph.nodes[q].kind == 'Shop' for q in r[1:]))
            other = sorted('→'.join(label(q) for q in r) for r in ps if set(r[1:]) & {q for q,n in graph.nodes.items() if n.kind == 'Shop'})
            if through and len(through) <= 8:
                yield header, '约束_经过商店', f'列出从{label(p)}出发后经过商店、直到本图终点的全部普通路线。不计当前位置。', through, other, 3
        if len(ps) <= 32:
            def has_fire_before_elite(route):
                return any(graph.nodes[q].kind == 'Elite' and any(graph.nodes[a].kind == 'RestSite' for a in route[max(0, i-2):i]) for i, q in enumerate(route))
            selected_routes = [r for r in ps if has_fire_before_elite(r)]
            other_routes = [r for r in ps if any(graph.nodes[a].kind == 'RestSite' and graph.nodes[b].kind == 'Elite' and 1 <= j-i <= 2 for i, a in enumerate(r) for j, b in enumerate(r))]
            if selected_routes and len(selected_routes) <= 8:
                yield header, '约束_精英火前路线', f'列出从{label(p)}到终点的完整路线，其中至少有一个精英的前一格或前两格是篝火。', sorted('→'.join(label(q) for q in r) for r in selected_routes), sorted('→'.join(label(q) for q in r) for r in other_routes), 3
        if len(ps[0]) >= 3:
            route = ps[0]
            a, b = route[0], route[1]
            alternatives = [q for q in graph.nodes if q[1] == b[1] and q not in graph.nodes[a].children]
            if alternatives:
                altered = (a, alternatives[0], *route[2:])
                value = all(y in graph.nodes[x].children for x,y in pairwise(altered))
                edges = {(x,y) for x,n in graph.nodes.items() for y in n.children}
                yield header + '计划路线: ' + '→'.join(label(q) for q in altered) + '\n', '进度_计划不一致', '此计划是否每一步都有普通连线？', value, all(edge in edges for edge in pairwise(altered)), 2
        if len(ps) <= 8:
            incoming = [a for a, n in graph.nodes.items() if a[1] == p[1] - 1 and p not in n.children]
            if incoming:
                primary = sorted('→'.join(label(q) for q in r) for r in ps)
                stack: list[tuple[tuple[int, int], ...]] = [(p,)]
                independent = []
                while stack:
                    route = stack.pop()
                    children = graph.nodes[route[-1]].children
                    if children:
                        stack.extend((*route, c) for c in children)
                    else:
                        independent.append('→'.join(label(q) for q in route))
                yield header, '飞鞋_落点完整路线', f'羽翼之靴原有1次，从{label(incoming[0])}飞到无连线的{label(p)}，剩余0次。列出从落点（包含落点）到终点的全部完整普通路线。', primary, sorted(independent), 3


def definition_questions(graph, header):
    from itertools import product

    from sim.map_view import stable_map_encoding
    from sim.mapfmt import Choice, Reference, Room
    encoding = stable_map_encoding(graph)
    def expand(expr):
        if isinstance(expr, (Room, Reference)):
            return [(expr.position,)]
        if isinstance(expr, Choice):
            return [r for item in expr.items for r in expand(item)]
        return [tuple(p for part in parts for p in part) for parts in product(*(expand(item) for item in expr.items))]
    def render(routes):
        return sorted('→'.join(room_label(graph.nodes[p].kind, p) for p in r) for r in routes)
    for section in encoding.sections:
        for line in section.lines:
            if len(line.entries) != 1:
                continue
            start = line.entries[0]
            alias = encoding.aliases[start]
            if not alias.isascii() or not alias.isalpha():
                continue
            primary = expand(line.expression)
            if len(primary) > 8:
                continue
            goals = {r[-1] for r in primary}
            def walk(p, goals=goals):
                if p in goals:
                    return [(p,)]
                return [(p, *tail) for c in graph.nodes[p].children for tail in walk(c)]
            other = walk(start)
            yield header, '展开_代号定义路段', f'把地图中代号{alias}的这一条定义展开成各条坐标序列；遇到该定义内引用的其他代号入口就停止，不展开其他定义。', render(primary), render(other), 3


def candidate_progress(graph, header):
    from datagen.strategic_reading.maps import expand
    from sim.compact_route_variants import candidate_variant_rows, complete_candidates
    from sim.compact_view import format_compact_text
    if graph.current is None:
        return
    columns = frozenset(p[0] for p in graph.nodes[graph.current].children)
    rows = complete_candidates(graph, graph, columns, cut='two', two_room=True)
    rendered = candidate_variant_rows(graph, graph, rows)
    text = format_compact_text({'局面更新': {'本幕完整地图': full_map_snapshot(graph), '路线候选（本幕完整地图）': rendered}})
    for section, candidates in rows.items():
        if not candidates:
            continue
        first = expand(candidates[0])[0]
        if len(first) < 3:
            continue
        p = first[len(first)//2]
        primary = [i+1 for i,row in enumerate(candidates) if any(p in route for route in expand(row))]
        other = [i+1 for i,row in enumerate(candidates) if any(p in branch for tile in row if tile is not None for branch in tile)]
        yield text, '进度_候选仍相容', f'现在已经走到{room_label(graph.nodes[p].kind,p)}，{section}哪些候选包含此格、与当前位置相容？只列候选编号。', primary, other, 2
