"""仅给短答案加格式约束；解释题保持自然语言。"""

from __future__ import annotations

import json
import math
import random
import re
from typing import Any

Record = dict[str, Any]
NAME_PUNCTUATION = re.compile(r"[。！？；：，,\n]")


def short_answer(item: Record) -> tuple[str, Any] | None:
    value = item.get("short_answer", item.get("answer_value"))
    kind = item.get("answer_kind")
    if kind is None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            kind = "number"
        elif isinstance(value, str) and value in tuple("ABCD") and "options" in item:
            kind = "choice"
    if (
        kind == "number"
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return kind, value
    if (
        kind == "choice"
        and isinstance(value, str)
        and value in tuple("ABCD")
        and "options" in item
    ):
        return kind, value
    if kind == "boolean" and value in ("是", "否"):
        return kind, value
    if (
        kind == "name"
        and isinstance(value, str)
        and 0 < len(value) <= 30
        and not NAME_PUNCTUATION.search(value)
    ):
        return kind, value
    if (
        kind == "names"
        and isinstance(value, list)
        and 0 < len(value) <= 8
        and all(
            isinstance(v, str) and 0 < len(v) <= 30 and not NAME_PUNCTUATION.search(v)
            for v in value
        )
        and sum(map(len, value)) <= 80
    ):
        return kind, value
    return None


def format_short(
    question: str, item: Record, rng: random.Random
) -> tuple[str, str, str]:
    short = short_answer(item)
    if short is None:
        raise ValueError("解释或长答案不能添加短答案格式指令")
    kind, value = short
    mode = rng.choice(("direct", "json", "direct_alt"))
    if mode == "json":
        key = rng.choice(("答案", "结果", "回答"))
        instruction = f"只输出JSON对象，键为“{key}”。"
        answer = json.dumps({key: value}, ensure_ascii=False, allow_nan=False)
    else:
        instructions = {
            "number": ("只答数字。", "只写数值，不加单位。"),
            "name": ("只答名称。", "只写名称，不补充解释。"),
            "names": ("只列名称，用顿号分隔。", "只给名称列表，用、分开。"),
            "boolean": ("只答是或否。", "答案只写“是”或“否”。"),
            "choice": ("只答选项字母。", "只写A、B、C、D中的一个字母。"),
        }
        instruction = instructions[kind][mode == "direct_alt"]
        answer = "、".join(value) if isinstance(value, list) else str(value)
    return question.rstrip() + "\n" + instruction, answer, mode + "_" + kind
