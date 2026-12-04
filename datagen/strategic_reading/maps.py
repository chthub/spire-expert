"""公开地图出题：DFS枚举与反向动态规划分别计算答案。"""
from collections import Counter, deque
from dataclasses import replace
from functools import cache
from itertools import pairwise, product
from typing import Any, cast

from sim.compact_route_variants import candidate_variant_rows, complete_candidates
from sim.mapfmt import PublicMap, PublicNode, room_label

KINDS = {'monster': 'Monster', 'elite': 'Elite', 'rest_site': 'RestSite', 'shop': 'Shop',
         'treasure': 'Treasure', 'unknown': 'Unknown', 'boss': 'Boss', 'ancient': 'Ancient'}
COUNTED = {'火': 'RestSite', '精': 'Elite', '店': 'Shop', '问': 'Unknown', '怪': 'Monster'}


def generated(seed, character, act, ascension=10):
    import sts2_rs
    manager = cast(Any, sts2_rs).RunManager(seed=seed, character=character, ascension_level=ascension,
                                             game_version='v0.111.0', neow_start=True)
    rows = manager.act_map_for(act)
    nodes = {}
    # A10第三幕导出会重复首领坐标；保留所有实际导出的边，不能让空尾项覆盖连向第二首领的边。
    for row in rows:
        p = (row['col'], row['row'])
        kind = KINDS[row['point_type']]
        previous = nodes.get(p)
        if previous is not None and previous.kind != kind:
            raise ValueError('同坐标导出房型冲突')
        children = set(map(tuple, row['children'])) | (set(previous.children) if previous else set())
        nodes[p] = PublicNode(p, kind, tuple(sorted(children)))
    parents = {c for n in nodes.values() for c in n.children}
    roots = sorted(nodes.keys() - parents)
    if len(roots) != 1:
        if any(p[1] != 1 for p in roots):
            raise ValueError('生成图有非首行的独立入口')
        p = (3, 0)
        nodes[p] = PublicNode(p, 'Ancient', tuple(roots))
        roots = [p]
    return PublicMap(nodes, roots[0])


def paths(graph, start, stop=None):
    """逐条DFS；只在完整图/分段枚举中调用。"""
    if start == stop or not graph.nodes[start].children:
        return [(start,)]
    return [(start, *tail) for c in graph.nodes[start].children for tail in paths(graph, c, stop)]


def expand(row):
    return sorted({tuple(p for group in groups for p in group)
                   for groups in product(*(tile for tile in row if tile is not None))})


def questions(graph):
    # 元数据标记不进入题面，地图正文仍用项目正式渲染器。
    graph = replace(graph, nodes={p: replace(n, visited=False, current=False) for p, n in graph.nodes.items()})
    from sim.map_view import stable_map_encoding
    encoding = stable_map_encoding(graph)
    restored = encoding.decode()
    assert {p: (n.kind, set(n.children)) for p, n in graph.nodes.items()} == {
        p: (n.kind, set(n.children)) for p, n in restored.nodes.items()}
    from datagen.strategic_reading.map_text import decode
    from sim.compact_view import ACT_CANDIDATES, format_compact_text
    from sim.strategic_map import full_map_snapshot
    visible = full_map_snapshot(graph)
    recovered_rooms, recovered_edges = decode([line for lines in visible.values() for line in lines])
    assert recovered_rooms == {p: n.kind for p, n in graph.nodes.items()}
    assert recovered_edges == {(p, c) for p, n in graph.nodes.items() for c in n.children}
    header = format_compact_text({'局面更新': {'本幕完整地图': visible}})
    ordered = sorted(graph.nodes, key=lambda p: (p[1], p[0]))

    def label(p):
        return room_label(graph.nodes[p].kind, p)

    def labels(ps):
        return [label(p) for p in sorted(ps, key=lambda p: (p[1], p[0]))]

    for p, alias in encoding.aliases.items():
        if not alias.isascii() or not alias.isalpha():
            continue
        definition = next((line for lines in visible.values() for line in lines if line.startswith(alias + '：')), None)
        if definition:
            from datagen.strategic_reading.map_text import ROOM
            match = ROOM.match(definition.partition('：')[2])
            if match:
                yield header, '展开_代号入口', f'地图代号{alias}对应哪个实际房间？', label(p), label((int(match[2]), int(match[3]))), 1
                children = labels(graph.nodes[p].children)
                edges = [b for a, b in recovered_edges if a == p]
                yield header, '展开_代号后继', f'展开地图代号{alias}，入口下一步有哪些普通后继？', children, labels(edges), 2

    @cache
    def reachable(p):
        return {p} | {v for c in graph.nodes[p].children for v in reachable(c)}

    def bfs(p):
        seen = {p}
        queue = deque([p])
        while queue:
            for c in graph.nodes[queue.popleft()].children:
                if c not in seen:
                    seen.add(c)
                    queue.append(c)
        return seen

    @cache
    def terminal_count(p):
        return sum(terminal_count(c) for c in graph.nodes[p].children) if graph.nodes[p].children else 1

    for p in ordered:
        n = graph.nodes[p]
        brute = bfs(p)
        assert reachable(p) == brute
        if n.children:
            yield header, '连通_下一步', f'从{label(p)}沿普通连线下一步能到哪些格？按行、列排序。', labels(n.children), labels(c for c in restored.nodes[p].children), 1
            for offset in (2, 5):
                targets = [q for q in ordered if q[1] == p[1] + offset]
                if targets:
                    q = targets[(p[0] + offset) % len(targets)]
                    yield header, '连通_可达', f'从{label(p)}沿普通连线能否到{label(q)}？', q in reachable(p), q in brute, 2
            for name, kind in [('篝火', 'RestSite'), ('商店', 'Shop')]:
                targets = [q for q in reachable(p) if q != p and graph.nodes[q].kind == kind]
                value = min((q[1] - p[1] for q in targets), default=-1)
                queue = deque([(p, 0)])
                distances = []
                seen = set()
                while queue:
                    q, d = queue.popleft()
                    if q in seen:
                        continue
                    seen.add(q)
                    if d and graph.nodes[q].kind == kind:
                        distances.append(d)
                    queue.extend((c, d + 1) for c in graph.nodes[q].children)
                other = min(distances, default=-1)
                yield header, '约束_最近目标', f'从{label(p)}到下一个{name}最少移动几步？无路写-1。', value, other, 2
            targets = [q for q in ordered if q[1] == p[1] + 1]
            for charge in (0, 1, 2):
                allowed = set(n.children) | (set(targets) if charge else set())
                independent = {q for q in targets if q in n.children or charge > 0}
                yield header + f'当前位置: {label(p)}\n羽翼之靴剩余次数: {charge}\n', '飞鞋_合法目标', '现在下一步可前往哪些格？按行、列排序。', labels(allowed), labels(independent), 1
            offpath = [q for q in targets if q not in n.children]
            if offpath:
                q = offpath[0]
                yield header, '飞鞋_扣次', f'羽翼之靴原有2次，从{label(p)}飞往无连线的{label(q)}后还剩几次？', 1, 2 - int(q not in n.children), 1
                yield header, '飞鞋_落点后续', f'羽翼之靴原有1次，从{label(p)}飞往{label(q)}后，下一步可沿普通连线到哪些格？', labels(graph.nodes[q].children), labels(restored.nodes[q].children), 2
        if p[1] % 3 == 0:
            ps = paths(graph, p)
            yield header, '展开_路线数', f'从{label(p)}到本图终点共有多少条普通路线？', len(ps), terminal_count(p), 3
            route = ps[len(ps) // 2]
            route_line = '→'.join(label(q) for q in route)
            counts = {key: sum(graph.nodes[q].kind == kind for q in route) for key, kind in COUNTED.items()}
            counter = Counter(restored.nodes[q].kind for q in route)
            yield header + '具体路线: ' + route_line + '\n', '计数_具体路线', '这条具体路线各有多少火、精、店、问、怪？包含路线首格。', counts, {key: counter[kind] for key, kind in COUNTED.items()}, 1
            if len(route) > 2:
                i = len(route) // 2
                tail = [label(q) for q in route[i + 1:]]
                yield header + '计划路线: ' + route_line + '\n', '进度_剩余计划', f'已经走到{label(route[i])}，计划还剩哪些格（不含当前位置）？', tail, [label(q) for q in route if q[1] > route[i][1]], 1
                yield header + '计划路线: ' + route_line + '\n', '进度_计划一致', '此计划是否每一步都有普通连线？', True, all(b in restored.nodes[a].children for a, b in pairwise(route)), 2
            if len(ps) <= 256:
                selected = [r for r in ps if sum(graph.nodes[q].kind == 'RestSite' for q in r[1:]) >= 2]
                @cache
                def qualifying(q, remaining, start=p):
                    remaining = max(0, remaining - int(q != start and graph.nodes[q].kind == 'RestSite'))
                    children = graph.nodes[q].children
                    return sum(qualifying(c, remaining) for c in children) if children else int(remaining == 0)
                yield header, '约束_篝火路线数', f'从{label(p)}出发后至少经过2个篝火的普通路线有多少条？不计当前位置。', len(selected), qualifying(p, 2), 3
                if selected and len(selected) <= 8:
                    answer = sorted('→'.join(label(q) for q in r) for r in selected)
                    check = sorted('→'.join(label(q) for q in r) for r in ps if Counter(graph.nodes[q].kind for q in r[1:])['RestSite'] >= 2)
                    yield header, '约束_枚举路线', f'列出从{label(p)}出发后至少经过2个篝火的全部普通路线。不计当前位置。', answer, check, 3
            fires = [q for q in reachable(p) if q != p and graph.nodes[q].kind == 'RestSite']
            if fires:
                route_costs = [sum(graph.nodes[q].kind in {'Monster', 'Elite', 'Boss'} for q in r[1:-1]) for q in fires for r in paths(graph, p, q) if r[-1] == q and not any(graph.nodes[z].kind == 'RestSite' for z in r[1:-1])]
                @cache
                def before_fire(q, start=p):
                    if q != start and graph.nodes[q].kind == 'RestSite':
                        return 0
                    return min((int(graph.nodes[c].kind in {'Monster', 'Elite', 'Boss'}) + before_fire(c) for c in graph.nodes[q].children), default=10000)
                if route_costs:
                    yield header, '约束_火前战斗', f'从{label(p)}走到下一个篝火之前，最少还要打几场已知战斗？不计当前格，不预测问号。', min(route_costs), before_fire(p), 3
    # 使用同一套完整候选渲染函数；答案从分支坐标结构生成。
    start = graph.current
    if start is not None and graph.nodes[start].children:
        plain = replace(graph, flight_charges_left=0)
        columns = frozenset(c[0] for c in plain.nodes[start].children)
        rows = complete_candidates(plain, plain, columns, cut='two', two_room=True)
        rendered = candidate_variant_rows(plain, plain, rows)
        for section_index, (section, items) in enumerate(rows.items()):
            for i, row in enumerate(items):
                concrete = expand(row)
                if not concrete:
                    continue
                candidate_header = format_compact_text({'局面更新': {'本幕完整地图': visible, ACT_CANDIDATES: {section: [rendered[section][i]]}}})
                include_start = section_index > 0 or graph.nodes[concrete[0][0]].kind == 'Treasure'
                shown = concrete if include_start else [r[1:] for r in concrete]
                explicit = sorted('→'.join(label(p) for p in r) for r in shown)
                # 第二路径在原图DFS，按每个单/两格片段的资格过滤，独立于product展开。
                tiles = [tile for tile in row if tile is not None]
                starts = {path[0] for path in tiles[0]}
                ends = {path[-1] for path in tiles[-1]}
                def belongs(route, tiles=tiles):
                    offset = 0
                    for tile in tiles:
                        length = len(tile[0])
                        if tuple(route[offset:offset + length]) not in tile:
                            return False
                        offset += length
                    return offset == len(route)
                recovered = {r for start in starts for end in ends for r in paths(graph, start, end) if r[-1] == end and belongs(r)}
                assert set(concrete) == recovered
                independent_explicit = sorted('→'.join(label(p) for p in (r if include_start else r[1:])) for r in recovered)
                yield candidate_header, '候选_具体路线数', f'候选{i + 1}包含多少条不同的具体坐标路线？', len(concrete), len(recovered), 3
                if len(explicit) <= 8:
                    yield candidate_header, '候选_坐标展开', f'逐条列出候选{i + 1}的完整坐标路线。', explicit, independent_explicit, 3
                ranges = {key: [min(sum(graph.nodes[p].kind == kind for p in r[1:]) for r in concrete), max(sum(graph.nodes[p].kind == kind for p in r[1:]) for r in concrete)] for key, kind in COUNTED.items()}
                other = {key: [min(Counter(graph.nodes[p].kind for p in r[1:])[kind] for r in concrete), max(Counter(graph.nodes[p].kind for p in r[1:])[kind] for r in concrete)] for key, kind in COUNTED.items()}
                yield candidate_header, '候选_计数区间', '候选行中的火、精、店、问、怪，最小/最大数量分别是多少？', ranges, other, 3
