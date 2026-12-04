"""数值／短标记列表行内、路线 plain 续行；任意值标准 YAML 无损且不用块标量。"""
import copy
import json
import math

import pytest
import yaml

from sim.json_render import format_json
from sim.render import format_text
from sim.route_text import normalize_route_scalars


def assert_identical(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            assert_identical(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_identical(left, right)
    else:
        assert actual == expected
        if isinstance(expected, float) and expected == 0:
            assert math.copysign(1, actual) == math.copysign(1, expected)


def assert_roundtrip(state):
    before = copy.deepcopy(state)
    text = format_text(state)
    assert_no_block_scalars(text)
    assert_identical(yaml.safe_load(text), json.loads(format_json(state)))
    assert_identical(state, before)
    return text


def test_short_scalar_lists_at_all_nested_positions():
    state = {
        "数字范围": [0, 1],
        "关键词": ["消耗"],
        "遗物名称": ["燃烧之血", "飞翼之靴"],
        "对象列表": [{"编号": [0, 2], "下层": {"标量": [True, False, None]}}],
        "嵌套列表": [[0, 1], [], [{"关键词": ["虚无"]}]],
        "空列表": [],
    }
    text = assert_roundtrip(state)
    assert "数字范围: [0, 1]\n" in text
    assert "关键词: [消耗]\n" in text
    assert "遗物名称: [燃烧之血, 飞翼之靴]\n" in text
    assert "对象列表:\n- 编号: [0, 2]\n" in text
    assert "    标量: [true, false, null]\n" in text
    assert "嵌套列表:\n- [0, 1]\n- []\n- - 关键词: [虚无]\n" in text
    assert text.endswith("空列表: []\n")


def test_long_numeric_array_remains_one_line_without_width_wrapping():
    state = {"嵌套": [{"编号": list(range(100))}], "尾字段": "保留顺序"}
    lines = assert_roundtrip(state).splitlines()
    assert len(lines) == 3
    assert lines[1].startswith("- 编号: [") and lines[1].endswith("]")
    assert lines[2] == "尾字段: 保留顺序"


@pytest.mark.parametrize("width", [59, 60, 61])
def test_string_flow_sequence_60_character_boundary(width):
    values = ["消耗虚无"] * 9 + ["a" * (width - 56)]
    text = assert_roundtrip({"关键词": values})
    if width <= 60:
        line = text.splitlines()[0]
        assert line.startswith("关键词: [")
        assert len(line.removeprefix("关键词: ")) == width
    else:
        assert text.startswith("关键词:\n- 消耗虚无\n")
        assert len(text.splitlines()) == 11


@pytest.mark.parametrize("value", ["123", "true", "false", "null", "yes", "off", "~", "", "a: b", "a # b", "#标题", "[括号]", "{对象}"])
def test_ambiguous_strings_use_necessary_quotes_and_never_enter_flow_lists(value):
    text = assert_roundtrip({"列表": [value, "消耗"], "正文": value})
    assert text.startswith("列表:\n- ")
    node = yaml.compose(text)
    assert isinstance(node, yaml.MappingNode)
    sequence = node.value[0][1]
    assert isinstance(sequence, yaml.SequenceNode)
    assert sequence.value[0].style in {"'", '"'}
    assert node.value[1][1].style in {"'", '"'}


@pytest.mark.parametrize("values", [
    ["消耗"] * 100,
    ["字" * 17],
    ["生命 80/80", "遗物：", "无"],
    ["获得5点格挡。", "失去所有金币。变化2张牌。"],
    ["失去所有金币"],
    ["Burning Blood", "Winged Boots"],
    ["宝(0,9)→火(1,10)", "宝(3,9)→战(3,10)"],
    ["当前：先古(3,0)→A/B", "A：战(0,1)→?(0,2)"],
])
def test_sentences_expressions_and_long_token_lists_keep_block_sequence(values):
    text = assert_roundtrip({"内容": values})
    assert text.startswith("内容:\n- ")
    assert len(text.splitlines()) == len(values) + 1
    # 普通中文句子与坐标表达式用 plain scalar，不因 flow 上下文的逗号额外加引号。
    for value in values:
        assert f"- {value}\n" in text


@pytest.mark.parametrize("value,inline", [
    ("消耗虚无", True), ("涅奥的苦痛", False), ("失去所有金币", False),
    ("卡A12", True), ("卡A123", False),
    ("𠀀" * 4, True), ("𠀀" * 5, False),
    ("a" * 16, True), ("a" * 17, False),
])
def test_han_tokens_have_four_character_limit_and_other_tokens_sixteen(value, inline):
    text = assert_roundtrip({"列表": [value]})
    assert text == (f"列表: [{value}]\n" if inline else f"列表:\n- {value}\n")


def test_canonical_route_expression_uses_plain_continuation_without_markers():
    expression = "战(6,1)→火→引1\n引1：店→火(4,15)→引2\n引2：首领(3,16)"
    state = normalize_route_scalars({"路线候选": [{"编号": 1, "表达式": expression}]})
    assert state["路线候选"][0]["表达式"] == expression.replace("\n", " ")
    text = assert_roundtrip(state)
    assert text == (
        "路线候选:\n- 编号: 1\n  表达式:\n"
        "    战(6,1)→火→引1\n    引1：店→火(4,15)→引2\n    引2：首领(3,16)\n"
    )
    assert "\n\n" not in text and "\\n" not in text
    assert "'" not in text and '"' not in text


@pytest.mark.parametrize("value", [
    "首行\n次行", "首行\n\n次行", "首行\n次行\n", "首行\n次行\n\n",
    "\n首行\n次行", "\n", "\n\n", "\n\n首行\n次行\n\n",
])
def test_genuine_multiline_preserves_blank_lines_and_trailing_newlines(value):
    # 非路线的真实换行不能被 plain 续行折叠成空格，必要转义必须原样还原。
    text = assert_roundtrip({"先": [0, 1], "文本": value})
    assert '文本: "' in text
    assert "\\n" in text


@pytest.mark.parametrize("break_char", ["\n", "\r", "\r\n", "\x85", "\u2028", "\u2029"])
def test_unicode_line_breaks_preserve_exact_codepoints(break_char):
    value = f"首行{break_char}次行"
    text = assert_roundtrip({"列表": ["短标记", value], "末字段": value})
    assert text.startswith("列表:\n- 短标记\n-")
    assert '末字段: "' in text  # CR／NEL 等不能借 plain 折叠而丢失原码点。


@pytest.mark.parametrize("value", [
    "甲\u2028乙\n丙\u2029丁",
    "甲\x85乙\n丙\r\n丁",
    "主式\n\n引1：带尾空格 \n引2：保留末尾\n",
])
def test_mixed_unicode_breaks_and_source_whitespace_are_lossless(value):
    assert_roundtrip({"文本": value, "嵌套": [{"文本": value}]})


def test_real_quote_characters_are_not_stripped_from_plain_or_escaped_strings():
    state = {
        "正文": '保留"双引号"与\'单引号\'。',
        "表达式": '主式：保留"双引号"\n引1：保留\'单引号\'',
    }
    text = assert_roundtrip(state)
    assert '正文: 保留"双引号"与\'单引号\'。\n' in text
    assert '表达式: "' in text
    assert "\\n" in text


def test_ambiguous_string_types_and_float_precision():
    state = {
        "数字布尔空值": [0, -1, 10**30, True, False, None],
        "浮点": [1.0, -0.0, 0.12345678901234568, 1e-20, 1e20, 5e-324, 1.7976931348623157e308],
        "短数字样字符串": ["123", "true", "null", "false", ""],
        "数字样字符串": ["0", "01", "-1", "1.0", "1e-20", "~", "yes", "off", "2026-01-01"],
        "特殊符号": ["a: b", "a # b", "#开头", "[括号]", "{对象}", "a,b", "引号'\"", "空 格", "首领(3,14)", "中文🃏"],
    }
    text = assert_roundtrip(state)
    assert "数字布尔空值: [0, -1, 1000000000000000000000000000000, true, false, null]" in text
    assert "短数字样字符串:\n- '123'\n- 'true'\n" in text
    assert "- 首领(3,14)\n" in text
    assert "数字样字符串:\n- '0'\n" in text


def test_container_items_keep_block_but_their_scalar_children_are_inline():
    state = {
        "混合对象": [1, {"编号": [0, 2]}],
        "混合列表": ["短", [True, None]],
        "对象": [{"名称": "甲"}, {"名称": "乙"}],
    }
    text = assert_roundtrip(state)
    assert "混合对象:\n- 1\n- 编号: [0, 2]\n" in text
    assert "混合列表:\n- 短\n- [true, null]\n" in text
    assert text.endswith("对象:\n- 名称: 甲\n- 名称: 乙\n")


def assert_no_block_scalars(text):
    def visit(node):
        if isinstance(node, yaml.ScalarNode):
            assert node.style not in {"|", ">"}, node.value
        elif isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                visit(key)
                visit(value)
        else:
            assert isinstance(node, yaml.SequenceNode)
            for child in node.value:
                visit(child)
    visit(yaml.compose(text))


def test_ambiguous_keys_empty_strings_and_real_pipe_content_are_lossless():
    state = {"true": "123", "a: b": "#标题", "": "", "null": ["false", "消耗"], "符号": ["|", "|-", ">-", "正文|内容"]}
    text = assert_roundtrip(state)
    assert text.startswith("'true': '123'\n")
    assert yaml.safe_load(text)["符号"] == state["符号"]
    assert_no_block_scalars(text)


def test_genuine_multiline_preserves_tabs_and_line_end_spaces():
    text = assert_roundtrip({"文本": "主式 \n引1：保留\ttab\n引2：尾空格 "})
    assert text.startswith('文本: "')
    assert "\\n" in text and "\\t" in text


def test_custom_styles_do_not_change_global_safe_dumper():
    state = {"编号": [0, 1], "正文": "首行\n次行"}
    before = yaml.safe_dump(state, allow_unicode=True, sort_keys=False)
    assert format_text(state) == '编号: [0, 1]\n正文: "首行\\n次行"\n'
    assert yaml.safe_dump(state, allow_unicode=True, sort_keys=False) == before
    assert before.startswith("编号:\n- 0\n- 1\n")
