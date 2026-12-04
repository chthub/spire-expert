"""地图表达式：公开输入、实际入口、深度上限与坐标拓扑可逆性。"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from sim.descriptions import Descriptions
from sim.env import SpireEnv
from sim.map_depth_audit import audit_depths
from sim.map_view import public_map_from_env, public_map_snapshot
from sim.mapfmt import (
    KINDS,
    Choice,
    Coord,
    Expression,
    PublicMap,
    PublicNode,
    Reference,
    Room,
    Series,
    _render_expr,
    encode_map,
    expression_depth,
    map_from_snapshot,
    room_label,
    terminal_campfire_labels,
)
from sim.render import Renderer

ROOT = Path(__file__).resolve().parents[1]


def example() -> dict[str, Any]:
    return json.loads((ROOT / "log/JSON预览/03_密林地图.map.json").read_text())


def graph_from_edges(edges, kinds=None, *, current=None, flights=0):
    positions = set(edges) | {p for children in edges.values() for p in children}
    kinds = kinds or {}
    return PublicMap(
        {
            p: PublicNode(
                p,
                kinds.get(p, "Monster"),
                tuple(edges.get(p, ())),
                p == current,
                p == current,
            )
            for p in sorted(positions, key=lambda p: (p[1], p[0]))
        },
        current,
        "测试地图",
        {},
        flights,
    )


def topology(graph):
    return (
        {(p, n.kind, n.visited, n.current) for p, n in graph.nodes.items()},
        {(p, child) for p, n in graph.nodes.items() for child in n.children},
    )


def paths(graph):
    """DAG 动态规划计数，无需枚举所有完整路径。"""
    counts = {}
    children = {c for n in graph.nodes.values() for c in n.children}
    for p in sorted(graph.nodes, key=lambda p: (p[1], p[0]), reverse=True):
        counts[p] = (
            sum(counts[c] for c in graph.nodes[p].children)
            if graph.nodes[p].children
            else 1
        )
    return sum(counts[p] for p in graph.nodes if p not in children)


def atoms(expr):
    if isinstance(expr, (Room, Reference)):
        return [expr]
    return [a for child in expr.items for a in atoms(child)]


def bracket_depth(text):
    # 房间坐标圆括号是原子标识的一部分，不增加分支深度。
    text = re.sub(r"\(\d+,\d+\)", "", text)
    maximum = current = 0
    for char in text:
        if char in "([":
            current += 1
            maximum = max(maximum, current)
        elif char in ")]":
            current -= 1
    assert current == 0
    return maximum


def assert_roundtrip(graph, limit: int | None = 2):
    before = deepcopy(graph)
    encoding = encode_map(graph, max_depth=limit)
    assert graph == before
    assert topology(encoding.decode()) == topology(graph)
    assert encoding.validate()
    assert encoding.max_depth == max(
        expression_depth(line.expression) for s in encoding.sections for line in s.lines
    )
    if limit is not None:
        assert encoding.max_depth <= limit
    for section in encoding.sections:
        for line in section.lines:
            rendered = _render_expr(line.expression, encoding.aliases, encoding.chests)
            assert bracket_depth(rendered) == expression_depth(line.expression)
            for atom in atoms(line.expression):
                if isinstance(atom, Room):
                    assert room_label(atom.kind, atom.position) in rendered
            assert not re.search(r"[宝火]\d+", rendered)
            if not line.continuation:
                # 冒号必须直接定义一个真正房间，不能给匿名 choice/零长度节点起名。
                first = atoms(line.expression)[0]
                assert isinstance(first, Room) and first.position == line.entries[0]
                assert len(line.entries) == 1
    return encoding


@pytest.mark.parametrize("kind", KINDS)
def test_room_label_uses_original_column_and_row(kind):
    assert room_label(kind, (2, 11)) == KINDS[kind] + "(2,11)"


def test_render_reference_keeps_named_entries_and_replaces_internal_room_numbers():
    aliases = {(2, 9): "宝3", (4, 15): "火2", (1, 7): "F"}
    expression = Series(tuple(Reference(p) for p in aliases))
    before = deepcopy(aliases)
    # 三参数接口继续兼容 map_view._native_routes；命名字典只作内部绑定。
    assert _render_expr(expression, aliases, aliases) == "宝(2,9)→火(4,15)→F"
    assert aliases == before
    assert _render_expr(Room((2, 9), "Treasure"), {}, {(2, 9): "宝3"}) == "宝(2,9)"


def test_seed_zero_exact_topology_and_confirmed_aliases():
    snapshot = example()
    before = deepcopy(snapshot)
    graph = map_from_snapshot(snapshot)
    assert snapshot == before
    assert len(graph.nodes) == 60
    assert sum(len(n.children) for n in graph.nodes.values()) == 72
    assert paths(graph) == 97
    encoded = assert_roundtrip(graph)
    assert encoded.chests == {
        (0, 9): "宝1",
        (3, 9): "宝2",
        (4, 9): "宝3",
        (6, 9): "宝4",
    }
    expected = {
        (3, 0): "当前",
        (0, 1): "A",
        (3, 1): "B",
        (6, 1): "C",
        (5, 7): "M",
        (6, 8): "O",
        (3, 11): "R",
        (4, 12): "U",
        (6, 12): "V",
        (5, 13): "Y",
        (4, 14): "Z",
        (3, 16): "AD",
    }
    assert {p: encoded.aliases[p] for p in expected} == expected
    assert "【前半程：到宝箱结束】" in encoded.text
    assert "(宝(3,9)→战(3,10))/(宝(4,9)→火(4,10))→R" in encoded.text
    assert "宝(6,9)→[战(5,10)→(?(4,11)→U)/(战(5,11)→V)]/(?" in encoded.text
    assert not re.search(r"[宝火]\d+", encoded.text)
    assert "墨影幻灵" in encoded.text and "当前位置：先古(3,0)" in encoded.text
    assert "当前：先古(3,0)" in encoded.text
    assert "坐标映射" not in encoded.text and "别名坐标" not in encoded.text
    assert "坐标映射" in encoded.bindings_text and "别名坐标" in encoded.bindings_text
    assert encoded.max_depth == encoded.unbounded_depth == 2
    assert paths(encoded.decode()) == 97


def nested_graph(levels=5):
    """人工多层串并联图；每条边都逐行前进，旁路与嵌套支路等长。"""
    edges = {}
    serial = 0

    def node(row):
        nonlocal serial
        p = (serial, row)
        serial += 1
        edges[p] = []
        return p

    def region(level, row):
        root = node(row)
        if not level:
            return root, root
        left, end = region(level - 1, row + 1)
        bypass = [node(r) for r in range(row + 1, row + 2 * level)]
        sink = node(row + 2 * level)
        edges[root] = [left, bypass[0]]
        edges[end] = [sink]
        for a, b in zip(bypass, bypass[1:] + [sink], strict=True):
            edges[a] = [b]
        return root, sink

    region(levels, 0)
    return graph_from_edges(edges)


@pytest.mark.parametrize("limit", [0, 1, 2, 3, None])
def test_manual_deep_nesting_has_real_hard_limit(limit):
    graph = nested_graph()
    unlimited = assert_roundtrip(graph, None)
    assert unlimited.max_depth >= 4
    bounded = assert_roundtrip(graph, limit)
    assert bounded.unbounded_depth == unlimited.max_depth
    assert topology(bounded.decode()) == topology(unlimited.decode())
    if limit is not None and limit < unlimited.max_depth:
        assert len(bounded.aliases) > len(unlimited.aliases)
    # 只对表达式行核对括号；头部的坐标说明不是表达式嵌套。
    expressions = bounded.text.split("【全程】", 1)[1]
    assert bracket_depth(expressions) == bounded.max_depth


def test_external_entrance_to_diamond_is_not_anonymous_inline():
    # 左分支有外部入点 x；不能将 s→a/b→j 当作完全独立菱形吞掉 a。
    s, x, a, b, j = (0, 0), (1, 0), (0, 1), (1, 1), (0, 2)
    graph = graph_from_edges({s: [a, b], x: [a], a: [j], b: [j]})
    encoded = assert_roundtrip(graph)
    assert a in encoded.aliases
    assert any(
        isinstance(atom, Reference) and atom.position == a
        for section in encoded.sections
        for line in section.lines
        for atom in atoms(line.expression)
    )
    assert paths(encoded.decode()) == 3


def test_partial_diamond_and_same_kind_nodes_keep_shared_identity():
    s, a, b, c, j, k = (0, 0), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2)
    graph = graph_from_edges({s: [a, b, c], a: [j], b: [j], c: [j, k]})
    encoded = assert_roundtrip(graph)
    assert j in encoded.aliases  # c 仍有额外入口，不能匿名复制 j。
    assert len(encoded.decode().nodes) == 6
    assert paths(encoded.decode()) == 4
    assert set(encoded.decode().nodes) == {s, a, b, c, j, k}


def test_no_chests_unknown_remains_unknown_and_flights_are_not_edges():
    s, a, off, boss = (0, 0), (0, 1), (1, 1), (0, 2)
    graph = graph_from_edges(
        {s: [a], a: [boss], off: [boss]},
        {s: "Ancient", a: "Unknown", boss: "Boss"},
        current=s,
        flights=2,
    )
    graph.boss_names[boss] = "公开首领"
    encoded = assert_roundtrip(graph)
    assert encoded.chests == {}
    assert encoded.sections[0].title == "全程"
    assert "?" in encoded.text
    assert encoded.decode().flight_charges_left == 2
    assert (s, off) not in topology(encoded.decode())[1]
    assert "不展开飞行" in encoded.text


def test_chests_numbered_by_row_then_column_even_without_complete_cut():
    s, a, b, c, d = (0, 0), (2, 1), (1, 1), (0, 2), (2, 2)
    graph = graph_from_edges(
        {s: [a, b], a: [d], b: [c]}, {a: "Treasure", c: "Treasure", d: "Treasure"}
    )
    encoded = assert_roundtrip(graph)
    assert encoded.chests == {a: "宝1", c: "宝2", d: "宝3"}
    assert [s.title for s in encoded.sections] == ["全程"]


@pytest.mark.parametrize(
    "early_exit,late_root", [(False, False), (True, False), (False, True)]
)
def test_incomplete_chest_cross_section_falls_back(early_exit, late_root):
    s, a, b, c, d = (0, 0), (0, 1), (1, 1), (0, 2), (1, 2)
    graph = graph_from_edges(
        {s: [a, b], a: [c], b: [] if early_exit else [d]}, {c: "Treasure", d: "Monster"}
    )
    # 有同层非宝箱；早终点、晚起点也分别应阻止“完整截面”的切段。
    if early_exit or late_root:
        graph = graph_from_edges(
            {
                s: [a, b],
                a: [c],
                b: [] if early_exit else [d],
                c: [(0, 3)],
                **({(2, 3): [(2, 4)]} if late_root else {}),
            },
            {c: "Treasure", d: "Treasure"},
        )
    assert assert_roundtrip(graph).sections[0].title == "全程"


def test_current_after_chests_does_not_invent_past_rooms():
    graph = map_from_snapshot(example())
    current: Coord = (3, 11)
    reached: set[Coord] = {current}
    pending: list[Coord] = [current]
    while pending:
        for child in graph.nodes[pending.pop()].children:
            if child not in reached:
                reached.add(child)
                pending.append(child)
    graph.nodes = {
        p: replace(n, current=p == current, visited=p == current)
        for p, n in graph.nodes.items()
        if p in reached
    }
    graph.current = current
    encoded = assert_roundtrip(graph)
    assert encoded.chests == {}
    assert len(encoded.sections) == 1 and encoded.sections[0].title == "全程"
    assert all(p[1] >= current[1] for p in encoded.decode().nodes)


def test_dual_boss_names_and_sequential_boss_edge():
    s, b1, b2 = (0, 0), (0, 1), (0, 2)
    graph = graph_from_edges({s: [b1], b1: [b2]}, {b1: "Boss", b2: "Boss"})
    graph.boss_names = {b1: "首领甲", b2: "首领乙"}
    encoded = assert_roundtrip(graph)
    assert "首领甲" in encoded.text and "首领乙" in encoded.text
    assert encoded.decode().boss_names == graph.boss_names
    assert (b1, b2) in topology(encoded.decode())[1]


def test_decode_is_independent_of_stored_graph_nodes_and_detects_tampering():
    encoded = encode_map(map_from_snapshot(example()))
    expected = encoded.decode()
    # 只保留元数据头；解码器必须从 AST 恢复原图，不能原样返回缓存图。
    encoded.graph = replace(encoded.graph, nodes={})
    assert encoded.decode() == expected
    encoded.graph = expected
    first, *rest = encoded.sections
    line, *lines = first.lines
    expr = line.expression
    assert isinstance(expr, Series)
    altered = replace(
        line, expression=replace(expr, items=(expr.items[0], Reference((0, 2))))
    )
    encoded.sections = (replace(first, lines=(altered, *lines)), *rest)
    with pytest.raises(ValueError):
        encoded.validate()


@pytest.mark.parametrize("seed", [0, 1, 5, 17])
def test_real_env_bilingual_renderer_json_and_no_side_effects(seed):
    env = SpireEnv().reset(seed)  # 正常真实先古开局，不跳过先古。
    assert env.rm is not None
    before = (
        deepcopy(env.visible_map()),
        env.legal_actions(),
        deepcopy(env.rm.full_map()),
    )
    snapshots = [public_map_snapshot(public_map_from_env(env, Descriptions(lang)), lang=lang)
                 for lang in ("zhs", "eng")]
    for lang, snapshot in zip(("zhs", "eng"), snapshots, strict=True):
        copied = deepcopy(snapshot)
        graph = map_from_snapshot(snapshot)
        assert_roundtrip(graph)
        assert snapshot == copied
        assert graph == public_map_from_env(env, Descriptions(lang))
    assert topology(map_from_snapshot(snapshots[0])) == topology(
        map_from_snapshot(snapshots[1])
    )
    after = env.visible_map(), env.legal_actions(), env.rm.full_map()
    assert before == after


def test_snapshot_whitelist_ignores_arbitrary_unrelated_strings():
    snapshot = example()
    snapshot["当前计划路线"] = "秘密_任意字串"
    snapshot["地图"]["secret"] = "秘密_任意字串"
    snapshot["地图"]["可达路线"][0]["secret"] = "秘密_任意字串"
    assert "秘密_任意字串" not in encode_map(map_from_snapshot(snapshot)).text


@pytest.mark.parametrize(
    "snapshot", [{}, {"map": {}}, {"地图": {"可达路线": []}}, [], None]
)
def test_missing_or_empty_map_raises_clear_value_error(snapshot):
    with pytest.raises(ValueError):
        map_from_snapshot(snapshot)
    with pytest.raises(ValueError, match="不能为空"):
        encode_map(PublicMap({}))


def test_combat_snapshot_is_rejected_instead_of_inventing_map():
    # 明确标注独立战斗夹具，不是正常整局基线。
    env = SpireEnv().reset(0, neow_start=False)
    env.step(env.legal_actions()[0])
    with pytest.raises(ValueError, match="完整非战斗可达节点"):
        map_from_snapshot(Renderer().observe(env))


@pytest.mark.parametrize(
    "corruption,match",
    [
        ("duplicate", "重复坐标"),
        ("dangling", "悬空边"),
        ("skip", "逐行"),
        ("reverse", "逐行"),
        ("lateral", "逐行"),
        ("edge_duplicate", "无重复"),
        ("invalid_kind", "未知房型"),
        ("bad_coord", "坐标"),
        ("float_coord", "坐标"),
        ("flag", "布尔"),
        ("two_current", "不一致"),
        ("current_missing", "不在"),
        ("negative_flights", "非负整数"),
        ("no_children", "完整后续"),
    ],
)
def test_snapshot_strict_validation(corruption, match):
    snapshot = example()
    nodes = snapshot["地图"]["可达路线"]
    if corruption == "duplicate":
        nodes.append(deepcopy(nodes[0]))
    elif corruption == "dangling":
        nodes[0]["后续节点"] = [{"列": 99, "行": 1}]
    elif corruption in {"skip", "reverse", "lateral"}:
        nodes[1]["后续节点"] = [
            nodes[{"skip": 7, "reverse": 0, "lateral": 2}[corruption]]["位置"]
        ]
    elif corruption == "edge_duplicate":
        nodes[0]["后续节点"].append(deepcopy(nodes[0]["后续节点"][0]))
    elif corruption == "invalid_kind":
        nodes[0]["类型"] = "暗藏战斗"
    elif corruption in {"bad_coord", "float_coord"}:
        nodes[0]["位置"]["列"] = True if corruption == "bad_coord" else 3.0
    elif corruption == "flag":
        nodes[0]["已访问"] = "false"
    elif corruption == "two_current":
        nodes[1]["是否当前位置"] = True
    elif corruption == "current_missing":
        snapshot["当前房间"]["位置"]["列"] = 99
    elif corruption == "negative_flights":
        snapshot["地图"]["飞鞋剩余次数"] = -1
    elif corruption == "no_children":
        del nodes[0]["后续节点"]
    with pytest.raises(ValueError, match=match):
        map_from_snapshot(snapshot)


@pytest.mark.parametrize("limit", [-1, True, 2.0, "2"])
def test_invalid_depth_limit(limit):
    with pytest.raises(ValueError, match="max_depth"):
        encode_map(map_from_snapshot(example()), max_depth=limit)


def test_boss_flags_names_and_map_field_conflicts_rejected():
    snapshot = example()
    snapshot["map"] = {}
    with pytest.raises(ValueError, match="字段冲突"):
        map_from_snapshot(snapshot)
    snapshot = example()
    snapshot["地图"]["本幕最终Boss"][0]["名称"] = "首领\n伪造表达式"
    with pytest.raises(ValueError, match="单行"):
        map_from_snapshot(snapshot)


def test_dense_dag_does_not_enumerate_exponential_paths():
    edges = {
        (col, row): [(c, row + 1) for c in range(3)]
        for row in range(30)
        for col in range(3)
    }
    graph = graph_from_edges(edges)
    assert paths(graph) == 3**31
    encoded = assert_roundtrip(graph)
    assert len(encoded.text) < 40_000


def test_deterministic_under_dict_and_child_order_changes():
    graph = map_from_snapshot(example())
    permuted = replace(
        graph,
        nodes={
            p: replace(n, children=n.children[::-1])
            for p, n in reversed(graph.nodes.items())
        },
    )
    assert encode_map(graph).text == encode_map(permuted).text
    assert encode_map(graph).aliases == encode_map(permuted).aliases
    assert encode_map(graph).bindings_text == encode_map(permuted).bindings_text


def test_small_generated_topologies_roundtrip_without_path_enumeration():
    rng = random.Random(511)
    for _ in range(80):
        edges = {}
        for row in range(7):
            for col in range(3):
                edges[col, row] = [(c, row + 1) for c in range(3) if rng.randrange(3)]
        graph = graph_from_edges(edges)
        for limit in (0, 2, None):
            assert_roundtrip(graph, limit)


def parse_rendered_text(encoding):
    """独立递归下降解析最终文本，/ 的结合优先级高于 →，坐标取自输出映射。"""
    combined = encoding.text + encoding.bindings_text
    body, bindings = combined.split("别名坐标：", 1)
    _, mapping = bindings.split("坐标映射（按各式房间/引用出现顺序）：\n")
    expressions = []
    inside = False
    for line in body.splitlines():
        if line.startswith("【"):
            inside = True
        elif inside and line:
            expressions.append(line.split("：", 1)[-1])
    coordinates = [
        [(int(a), int(b)) for a, b in re.findall(r"\((\d+),(\d+)\)", line)]
        for line in mapping.splitlines()
        if line
    ]
    assert len(coordinates) == len(expressions)
    decoded_expressions = []
    for source, positions in zip(expressions, coordinates, strict=True):
        tokens = re.findall(
            r"(?:先古|首领|[战精火店宝?])\(\d+,\d+\)|当前|[A-Z]+|[→/()\[\]]", source
        )
        assert "".join(tokens) == source
        index = atom_index = 0

        def primary(tokens=tokens, positions=positions) -> Expression:
            nonlocal index, atom_index
            token = tokens[index]
            index += 1
            if token in ("(", "["):
                value = sequence()
                assert tokens[index] == (")" if token == "(" else "]")
                index += 1
                return value
            position = positions[atom_index]
            atom_index += 1
            explicit = re.fullmatch(r"(.+)\((\d+),(\d+)\)", token)
            if explicit:
                label, col, row = explicit.groups()
                assert position == (int(col), int(row))
                kind = next(kind for kind, value in KINDS.items() if value == label)
                node = encoding.graph.nodes[position]
                return Room(position, kind, node.visited, node.current)
            assert encoding.aliases[position] == token
            return Reference(position)

        def choice(tokens=tokens) -> Expression:
            nonlocal index
            items = [primary()]
            while index < len(tokens) and tokens[index] == "/":
                index += 1
                items.append(primary())
            return items[0] if len(items) == 1 else Choice(tuple(items))

        def sequence(tokens=tokens) -> Expression:
            nonlocal index
            items = [choice()]
            while index < len(tokens) and tokens[index] == "→":
                index += 1
                items.append(choice())
            return items[0] if len(items) == 1 else Series(tuple(items))

        decoded_expressions.append(sequence())
        assert index == len(tokens) and atom_index == len(positions)
    iterator = iter(decoded_expressions)
    return replace(
        encoding,
        sections=tuple(
            replace(
                section,
                lines=tuple(
                    replace(line, expression=next(iterator)) for line in section.lines
                ),
            )
            for section in encoding.sections
        ),
    )


@pytest.mark.parametrize("source", ["seed0", "deep", "partial"])
@pytest.mark.parametrize("limit", [0, 2, None])
def test_final_text_precedence_brackets_and_coordinate_binding(source, limit):
    graph = {
        "seed0": lambda: map_from_snapshot(example()),
        "deep": nested_graph,
        "partial": lambda: graph_from_edges(
            {
                (0, 0): [(0, 1), (1, 1), (2, 1)],
                (0, 1): [(0, 2)],
                (1, 1): [(0, 2)],
                (2, 1): [(0, 2), (1, 2)],
            }
        ),
    }[source]()
    encoding = encode_map(graph, max_depth=limit)
    parsed = parse_rendered_text(encoding)
    assert topology(parsed.decode()) == topology(graph)
    assert parsed.validate()


def test_partial_earlier_chest_does_not_end_unique_complete_cut_early():
    graph = graph_from_edges(
        {
            (0, 0): [(0, 1), (1, 1)],
            (0, 1): [(0, 2)],
            (1, 1): [(1, 2)],
            (0, 2): [(0, 3)],
            (1, 2): [(1, 3)],
            (0, 3): [(0, 4)],
            (1, 3): [(0, 4)],
        },
        {(0, 1): "Treasure", (0, 3): "Treasure", (1, 3): "Treasure"},
    )
    encoding = assert_roundtrip(graph)
    assert len(encoding.sections) == 2
    assert "宝箱分界：行3" in encoding.text
    assert encoding.chests == {(0, 1): "宝1", (0, 3): "宝2", (1, 3): "宝3"}
    assert topology(parse_rendered_text(encoding).decode()) == topology(graph)


def test_bindings_are_separate_audit_text_and_ast_decode_is_unchanged():
    graph = map_from_snapshot(example())
    encoding = encode_map(graph)
    assert encoding.bindings_text.startswith("别名坐标：")
    assert "当前=(3,0)" in encoding.bindings_text
    assert "式1：(3,0) (0,1) (3,1) (6,1)" in encoding.bindings_text
    assert "别名坐标" not in encoding.text and "坐标映射" not in encoding.text
    assert "=(" not in encoding.text and "式1：" not in encoding.text
    assert replace(encoding, text="", bindings_text="").decode() == encoding.graph
    assert parse_rendered_text(encoding).decode() == encoding.graph


def test_reference_only_alias_definition_is_rejected():
    encoding = encode_map(map_from_snapshot(example()))
    section = encoding.sections[0]
    line = section.lines[0]
    changed = replace(line, expression=Reference(line.entries[0]))
    encoding.sections = (
        replace(section, lines=(changed, *section.lines[1:])),
        *encoding.sections[1:],
    )
    with pytest.raises(ValueError, match="实际单入口"):
        encoding.decode()


def test_terminal_campfires_are_named_actual_nodes_with_arrow_continuations():
    graph = graph_from_edges(
        {(0, 0): [(0, 1), (2, 1)], (0, 1): [(1, 2)], (2, 1): [(1, 2)]},
        {(0, 1): "RestSite", (2, 1): "RestSite", (1, 2): "Boss"},
    )
    before = deepcopy(graph)
    labels = terminal_campfire_labels(graph)
    assert labels == {(0, 1): "火1", (2, 1): "火2"}
    encoding = assert_roundtrip(graph)
    assert encoding.final_campfires == labels
    assert {p: encoding.aliases[p] for p in labels} == labels
    assert "火(0,1)/火(2,1)→" in encoding.text
    assert not re.search(r"火\d+", encoding.text)
    assert topology(parse_rendered_text(encoding).decode()) == topology(graph)
    assert len(encoding.decode().nodes) == 4
    assert graph == before


def test_terminal_campfires_precede_first_boss_in_dual_boss_map():
    graph = graph_from_edges(
        {(0, 0): [(0, 1)], (0, 1): [(0, 2)], (0, 2): [(0, 3)]},
        {(0, 1): "RestSite", (0, 2): "Boss", (0, 3): "Boss"},
    )
    assert terminal_campfire_labels(graph) == {(0, 1): "火1"}
    assert assert_roundtrip(graph).final_campfires == {(0, 1): "火1"}


@pytest.mark.parametrize(
    "mode", ["mixed", "deadend", "different_bosses", "no_boss", "not_adjacent"]
)
def test_terminal_campfire_recognition_does_not_guess(mode):
    graph = graph_from_edges(
        {(0, 0): [(0, 1), (1, 1)], (0, 1): [(0, 2)], (1, 1): [(0, 2)]},
        {(0, 1): "RestSite", (1, 1): "RestSite", (0, 2): "Boss"},
    )
    if mode == "mixed":
        graph.nodes[(1, 1)] = replace(graph.nodes[(1, 1)], kind="Unknown")
    elif mode == "deadend":
        graph.nodes[(1, 1)] = replace(graph.nodes[(1, 1)], children=())
    elif mode == "different_bosses":
        graph.nodes[(1, 2)] = PublicNode((1, 2), "Boss", ())
        graph.nodes[(1, 1)] = replace(graph.nodes[(1, 1)], children=((1, 2),))
    elif mode == "no_boss":
        graph.nodes[(0, 2)] = replace(graph.nodes[(0, 2)], kind="Monster")
    else:
        graph.nodes[(0, 2)] = replace(
            graph.nodes[(0, 2)], kind="Monster", children=((0, 3),)
        )
        graph.nodes[(0, 3)] = PublicNode((0, 3), "Boss", ())
    assert terminal_campfire_labels(graph) == {}
    assert assert_roundtrip(graph).final_campfires == {}


def test_past_public_first_boss_prevents_guessing_camp_before_second():
    graph = graph_from_edges(
        {(0, 2): [(0, 3)]}, {(0, 2): "RestSite", (0, 3): "Boss"}, current=(0, 2)
    )
    graph.boss_names = {(0, 1): "第一首领", (0, 3): "第二首领"}
    assert terminal_campfire_labels(graph) == {}
    assert assert_roundtrip(graph).final_campfires == {}


def test_real_terminal_campfire_labels_match_coordinates_and_survive_decode():
    encoding = encode_map(map_from_snapshot(example()))
    assert encoding.final_campfires == {(1, 15): "火1", (4, 15): "火2", (6, 15): "火3"}
    assert "火(1,15)/火(4,15)/火(6,15)→AD" in encoding.text
    assert not re.search(r"火\d+", encoding.text)
    assert topology(parse_rendered_text(encoding).decode()) == topology(encoding.graph)


def test_pruned_first_boss_name_is_preserved_without_restoring_past_node():
    graph = graph_from_edges({(0, 2): []}, {(0, 2): "Boss"}, current=(0, 2))
    graph.boss_names = {(0, 1): "已打过的首领", (0, 2): "第二首领"}
    encoding = assert_roundtrip(graph)
    assert "已打过的首领" in encoding.text
    assert (0, 1) not in encoding.decode().nodes


def test_small_reproducible_depth_audit_and_cli(tmp_path):
    report = audit_depths(seeds=3, start_seed=0, ascension=0)
    assert report["sample_count"] == report["topology_exact_count"] == 3
    assert report["start_seed"] == 0 and report["end_seed_inclusive"] == 2
    assert report["unbounded_depth_distribution"] == {"2": 2, "3": 1}
    assert report["limited_depth_max"] <= 2
    assert report["aliases_limited_total"] > report["aliases_unbounded_total"]
    assert report["references_limited_total"] > report["references_unbounded_total"]
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.map_depth_audit",
            "--seeds",
            "3",
            "--ascension",
            "0",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    assert "已审计 3 个种子" in result.stdout
    assert json.loads(output.read_text()) == report


@pytest.mark.parametrize(
    "kwargs", [{"seeds": 0}, {"start_seed": -1}, {"ascension": 11}]
)
def test_audit_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        audit_depths(**kwargs)
