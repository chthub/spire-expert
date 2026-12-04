"""同一玩家可见状态的层级纯文本展示（YAML 样式）。

状态只由 ObservationBuilder 抽取。这里不读取模拟器字段、不补信息，
也不裁剪字段；与 JSON 版反序列化后逐字段、逐类型相等。
"""
from __future__ import annotations

from typing import Any
from unicodedata import name as unicode_name

import yaml

from sim.display_context import DisplayContext, RenderTooLong
from sim.env import SpireEnv
from sim.observation import ObservationBuilder
from sim.route_text import split_route_scalar


class _TextDumper(yaml.SafeDumper):
    """使用标准 YAML scalar；canonical 路线定义按 plain 续行展示，不用块标量。"""

    def write_plain(self, text: str, split: bool = True) -> None:
        parts = split_route_scalar(text)
        if len(parts) > 1 and not self.flow_level and not self.simple_key_context:
            # 每处物理换行恰好代表源值中的一个空格；safe_load 自然折叠还原。
            for part in parts:
                self.write_indent()
                super().write_plain(part, split=False)
        else:
            super().write_plain(text, split=split)


def _is_short_scalar(value: Any) -> bool:
    if isinstance(value, str):
        # 含汉字仅收最多4字的短标记；英文等最多16字符，句子与表达式逐项展开。
        contains_han = any(unicode_name(c, "").startswith((
            "CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-",
        )) for c in value)
        limit = 4 if contains_han else 16
        return len(value) <= limit and all(c.isalnum() or c in "_+-" for c in value)
    return value is None or isinstance(value, (int, float, bool))


def _inline_list(dumper: _TextDumper, values: list[Any]) -> bool:
    if all(value is None or isinstance(value, (int, float, bool)) for value in values):
        return True  # 编号、数值区间及纯数字数组保持行内，不按总宽度折行。
    if not all(_is_short_scalar(value) for value in values):
        return False
    if any(
        isinstance(value, str) and (
            not dumper.analyze_scalar(value).allow_flow_plain
            or dumper.resolve(yaml.ScalarNode, value, (True, False)) != "tag:yaml.org,2002:str"
        )
        for value in values
    ):
        return False  # 需引用以保留类型／语法的字符串不进入 flow。
    # 60 字符指含方括号的序列本身；标准 YAML 负责数字的精确表示。
    flow = yaml.safe_dump(
        values, allow_unicode=True, default_flow_style=True, width=float("inf"),
    ).strip()
    return len(flow) <= 60


def _represent_list(dumper: _TextDumper, values: list[Any]) -> yaml.SequenceNode:
    return dumper.represent_sequence(
        "tag:yaml.org,2002:seq", values, flow_style=_inline_list(dumper, values),
    )


def _represent_string(dumper: _TextDumper, value: str) -> yaml.ScalarNode:
    # 真正多行／Unicode换行必须无损转义，不能假装 plain 续行能保留原换行。
    # 其余歧义字符串交给标准 SafeDumper 的必要引用规则；绝不输出块标量。
    style = '"' if any(c in value for c in "\r\n\x85\u2028\u2029") else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_TextDumper.add_representer(list, _represent_list)
_TextDumper.add_representer(str, _represent_string)


def format_text(state: dict[str, Any]) -> str:
    """数值／短标记列表行内，句子逐项展开，canonical 路线用 plain 续行。"""
    # 不在序列化端规范化 snapshot；JSON 与文本共用源头规范化后的同一值。
    # 不按 width 折行，也不删末尾换行。
    return yaml.dump(
        state, Dumper=_TextDumper, allow_unicode=True, sort_keys=False,
        width=float("inf"),
    )


class Renderer(DisplayContext):
    """同一规范状态的纯文本序列化；JSON 版只覆盖 `_serialize`。"""

    def observe(
        self, env: SpireEnv, *, stable_order: bool = False,
        stable_map: bool = False, map_layout: str = "full",
    ) -> dict[str, Any]:
        return ObservationBuilder(self.lang, self.text.names).observe(
            env, stable_order=stable_order, stable_map=stable_map, map_layout=map_layout
        )

    def observe_combat(self, cs: Any, *, stable_order: bool = False) -> dict[str, Any]:
        return ObservationBuilder(self.lang, self.text.names).observe_combat(cs, stable_order=stable_order)

    def _serialize(self, state: dict[str, Any]) -> str:
        # 普通路线用 plain；真实多行／类型歧义值保留标准 YAML 必要引用和转义。
        # 无自定义对象／标签；safe_load 可以无损恢复，与 JSON 逐字段比较。
        return format_text(state)

    def _budget(self, text: str, in_combat: bool) -> None:
        if in_combat and self.token_count is not None:
            n = self.token_count(text)
            if n > self.max_combat_tokens:
                raise RenderTooLong(f"战斗局面 {n} token，超过 {self.max_combat_tokens}；未截断")

    def render(
        self, env: SpireEnv, *, stable_order: bool = False,
        stable_map: bool = False, map_layout: str = "full",
    ) -> str:
        state = self.observe(env, stable_order=stable_order, stable_map=stable_map, map_layout=map_layout)
        if map_layout == "compact" and type(self)._serialize is Renderer._serialize and "概要" in state:
            from sim.compact_view import format_compact_text

            text = format_compact_text({"公开局面": state})
        else:
            text = self._serialize(state)
        self._budget(text, env.in_combat)
        return text

    def render_combat(self, cs: Any, *, heading: str | None = None) -> str:
        if heading is not None:
            raise ValueError("独立战斗不接收格式专属标题；带地图信息请用 render(env)")
        text = self._serialize(self.observe_combat(cs))
        self._budget(text, True)
        return text
