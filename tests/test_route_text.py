"""路线规范化与标准 YAML plain 续行；不建局、不搜索、不改私有 AST。"""
from __future__ import annotations

import json
from copy import deepcopy

import pytest
import yaml

from sim.json_render import format_json
from sim.mapfmt import PublicMap, PublicNode
from sim.render import format_text
from sim.route_groups import RouteGroupPlan, bind_route_group
from sim.route_text import normalize_route_scalars, split_route_scalar

EXPRESSION = "战(0,1)→引1\n引1：火(0,2)→引2\n引2：首领(0,3)"


def test_normalize_known_route_fields_only_without_mutating_or_reordering():
    snapshot = {
        "expression": EXPRESSION,
        "表达式": EXPRESSION,
        "planned_route": "当前(0,0)\n" + EXPRESSION,
        "当前计划路线": EXPRESSION,
        "remaining_expression": EXPRESSION,
        "剩余表达式": EXPRESSION,
        "说明": "真实\n\n正文\n",
        "其他值": [True, None, 1, 1.0, "123", {"note": EXPRESSION}],
        "表达式非字符串": {"expression": 0, "planned_route": ["不改\n文本"]},
    }
    before = deepcopy(snapshot)
    normalized = normalize_route_scalars(snapshot)
    assert snapshot == before
    assert list(normalized) == list(snapshot)
    assert normalized["expression"] == EXPRESSION.replace("\n", " ")
    assert normalized["表达式"] == normalized["expression"]
    assert normalized["说明"] == snapshot["说明"]
    assert normalized["其他值"] == snapshot["其他值"]
    assert normalized["其他值"] is not snapshot["其他值"]
    assert normalized["表达式非字符串"] == snapshot["表达式非字符串"]
    assert type(normalized["其他值"][0]) is bool
    assert type(normalized["其他值"][2]) is int and type(normalized["其他值"][3]) is float
    assert normalize_route_scalars(normalized) == normalized
    assert yaml.safe_load(format_text(normalized)) == json.loads(format_json(normalized))


@pytest.mark.parametrize("native,lines", [("native_routes", "lines"), ("原生路线", "表达式行")])
def test_native_route_lines_with_square_prefix_are_wrapped_but_other_lines_are_untouched(native, lines):
    expression = "[战(0,1)/?(1,1)]→首领(0,2)"
    snapshot = {"地图": {native: [{lines: [expression, "宝(0,9)→火(1,10)"]}]},
                "其他": {"lines": ["真实\n\n文本", expression]}}
    normalized = normalize_route_scalars(snapshot)
    assert normalized["地图"][native][0][lines] == [f"({expression})", "宝(0,9)→火(1,10)"]
    assert normalized["其他"] == snapshot["其他"]
    rendered = format_text(normalized)
    assert f"- ({expression})\n" in rendered
    assert "- 宝(0,9)→火(1,10)\n" in rendered
    assert yaml.safe_load(rendered) == normalized


@pytest.mark.parametrize("separator", ["\n", "\n\n", "\r\n", "\x85", "\u2028", "\u2029", "  "])
def test_definition_whitespace_and_ascii_colon_normalize_idempotently(separator):
    source = "  [战(0,1)→引1]" + separator + "引1:  火(0,2)→引2" + separator + "引2： 首领(0,3)  "
    expected = "([战(0,1)→引1]) 引1:火(0,2)→引2 引2：首领(0,3)"
    normalized = normalize_route_scalars({"表达式": source})
    assert normalized["表达式"] == expected
    assert split_route_scalar(expected) == ("([战(0,1)→引1])", "引1:火(0,2)→引2", "引2：首领(0,3)")
    assert " ".join(split_route_scalar(expected)) == expected
    assert normalize_route_scalars(normalized) == normalized
    text = format_text(normalized)
    assert text == "表达式:\n  ([战(0,1)→引1])\n  引1:火(0,2)→引2\n  引2：首领(0,3)\n"
    assert yaml.safe_load(text) == normalized


@pytest.mark.parametrize("value", [
    "宝(0,9)→火(1,10)", "战→引1\n引1：首领", "战→引1  引1：首领",
    "战→引1\t引1：首领", "战→引1\u2028引1：首领", " 引1：首领",
])
def test_split_does_not_normalize_or_fake_lossless_continuation(value):
    assert split_route_scalar(value) == (value,)


def test_raw_multiline_stays_multiline_unless_source_explicitly_normalizes():
    raw = {"表达式": EXPRESSION, "非路线": EXPRESSION}
    text = format_text(raw)
    assert yaml.safe_load(text) == raw
    assert "\\n" in text  # 必要引用保真实换行，不能直接裸续行后声称等价。
    normalized = normalize_route_scalars(raw)
    assert normalized["非路线"] == EXPRESSION
    assert normalized["表达式"] == " ".join(EXPRESSION.splitlines())


def test_no_reference_expression_stays_on_one_line_and_real_pipe_is_not_deleted():
    snapshot = normalize_route_scalars({"表达式": "[战(0,1)/?(1,1)]→首领(0,2)", "正文": "真实|内容", "特殊": "|-"})
    text = format_text(snapshot)
    assert text.startswith("表达式: ([战(0,1)/?(1,1)]→首领(0,2))\n")
    assert "正文: 真实|内容\n" in text
    assert yaml.safe_load(text) == snapshot
    assert all(token.style not in {"|", ">"} for token in yaml.scan(text) if isinstance(token, yaml.ScalarToken))


def route_paths(plan: RouteGroupPlan):
    result = set()
    outgoing = {}
    for edge in plan.edges:
        outgoing.setdefault(edge.source, []).append(edge)

    def walk(state, prefix):
        if state in plan.accepting:
            result.add(tuple(prefix))
        for edge in outgoing.get(state, []):
            target = plan.states[edge.target]
            walk(edge.target, [*prefix, (target.position, target.flights_left, edge.flight_cost)])

    for state in plan.cursor:
        walk(state, [])
    return result


@pytest.mark.parametrize("flights", [0, 1])
@pytest.mark.parametrize("has_definitions", [False, True])
def test_square_prefix_normalization_preserves_route_binding_legal_first_steps_and_resources(flights, has_definitions):
    edges = ((0, 1),) if flights else ((0, 1), (1, 1))
    graph = PublicMap({
        (0, 0): PublicNode((0, 0), "Ancient", edges, False, True),
        (0, 1): PublicNode((0, 1), "Monster", ((0, 2),)),
        (1, 1): PublicNode((1, 1), "Unknown", ((0, 2),)),
        (0, 2): PublicNode((0, 2), "Boss", ()),
    }, (0, 0), "测试图", {}, flights)
    graph_before = deepcopy(graph)
    marker = "〔飞1〕" if flights else ""
    main = f"[战(0,1)/?(1,1){marker}]"
    expression = main + ("→引1\n引1：首领(0,2)" if has_definitions else "→首领(0,2)")
    canonical = normalize_route_scalars({"expression": expression})["expression"]
    before = bind_route_group(graph, expression)
    after = bind_route_group(graph, canonical)
    assert before.next_steps == after.next_steps
    assert before.current == after.current and before.flights_left == after.flights_left
    assert route_paths(before) == route_paths(after)
    assert graph == graph_before
    assert yaml.safe_load(format_text({"expression": canonical}))["expression"] == canonical
