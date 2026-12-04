"""开发侧静态回退记录；独立于玩家可见 snapshot，默认不收集。

调用方可用 ``with capture_fallbacks() as records: ...`` 包住一次观察构建。
按实际调用记录（包括描述缓存命中），去重与汇总由调用方完成。
仅用于当前顺序执行的进程；不保存游戏实例或隐藏状态。
"""
from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

_captures: list[list[dict[str, str]]] = []


@contextmanager
def capture_fallbacks() -> Generator[list[dict[str, str]]]:
    """收集此作用域发生的回退；嵌套捕获同时记录到内外列表。"""
    records: list[dict[str, str]] = []
    _captures.append(records)
    try:
        yield records
    finally:
        _captures.pop()


def note_fallback(category: str, *, entity: str = "", detail: str = "") -> None:
    """记录一个真实回退或缺失来源；未开启捕获时不保留任何记录。"""
    for records in _captures:
        records.append({"category": category, "entity": entity, "detail": detail})
