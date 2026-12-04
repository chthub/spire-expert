"""只给真正的短答案添加格式要求；解释题保持普通中文。"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from typing import Any

from datagen.knowledge.structure.natural import validate_short


def _rng(identifier: str) -> random.Random:
    return random.Random("structure-short-v2:" + identifier)


def _number_options(value: int, rng: random.Random) -> tuple[dict[str, str], str]:
    values = [value]
    for delta in (-1, 1, 2, -2, 3):
        candidate = value + delta
        if value >= 0 and candidate < 0:
            continue
        if candidate not in values:
            values.append(candidate)
        if len(values) == 4:
            break
    rng.shuffle(values)
    return dict(zip("ABCD", map(str, values), strict=True)), "ABCD"[values.index(value)]


def apply(
    rows: list[dict[str, Any]], items: dict[str, dict[str, Any]], fraction: float = 0.3
) -> dict[str, Any]:
    candidates = [row for row in rows if validate_short(items[row["id"]])]
    target = round(len(rows) * fraction)
    chosen = sorted(
        candidates,
        key=lambda row: hashlib.sha256(("short-v2:" + row["id"]).encode()).hexdigest(),
    )[:target]
    counts: Counter[str] = Counter()
    for row in chosen:
        item = items[row["id"]]
        kind, value = item["answer_type"], item["format_answer"]
        rng = _rng(row["id"])
        options: dict[str, str] | None = None
        if kind == "number" and type(value) is int and rng.random() < 0.22:
            options, value = _number_options(value, rng)
            kind = "choice"
        use_json = rng.random() < 0.4
        if kind == "number":
            key = rng.choice(("答案", "数量", "数值"))
            directive = rng.choice(
                (
                    "只答数字。",
                    "只写最终数值，不加单位。",
                    "给出一个数字即可，不用解释。",
                )
            )
            plain = str(value)
            fmt = "number"
        elif kind == "name":
            key = rng.choice(("答案", "名称"))
            directive = rng.choice(
                ("只答名称。", "只写名称，不作解释。", "答案只需这个名字。")
            )
            plain = value
            fmt = "name"
        elif kind == "names":
            key = rng.choice(("答案", "名称"))
            directive = rng.choice(
                (
                    "只列名称，用顿号分隔。",
                    "请只写名称列表，不解释效果。",
                    "名称之间用顿号隔开即可。",
                )
            )
            plain = "、".join(item["format_answer"])
            fmt = "names"
        elif kind == "boolean":
            key = rng.choice(("答案", "是否"))
            directive = rng.choice(
                ("只答是或否。", "答案写“是”或“否”。", "不用解释，只写是或否。")
            )
            plain = value
            fmt = "yes_no"
        else:
            key = rng.choice(("答案", "选项"))
            directive = rng.choice(
                (
                    "只答选项字母。",
                    "只写正确选项的字母。",
                    "用一个选项字母作答，不要解释。",
                )
            )
            plain = value
            fmt = "choice_letter"
        if use_json:
            value_hint = {
                "number": "数字",
                "name": "一个名称",
                "names": "名称数组",
                "boolean": "“是”或“否”",
                "choice": "一个选项字母",
            }[kind]
            directive = rng.choice(
                (
                    f"请输出JSON对象，键为“{key}”，值为{value_hint}。",
                    f"用JSON作答，只保留“{key}”这个键，值写{value_hint}。",
                )
            )
            answer = json.dumps({key: value}, ensure_ascii=False)
            fmt = "json_" + fmt
        else:
            answer = plain
        if options is not None:
            row["prompt"][-1]["content"] += "\n" + "\n".join(
                f"{letter}. {option}" for letter, option in options.items()
            )
        row["prompt"][-1]["content"] += "\n" + directive
        row["completion"][0]["content"] = answer
        row["metadata"].update(
            response_format=fmt,
            response_value_type=kind,
            response_value=value,
            format_instruction=directive,
        )
        if use_json:
            row["metadata"]["json_key"] = key
        if options is not None:
            row["metadata"]["format_choices"] = options
        counts[fmt] += 1
    return {
        "total_qa": len(rows),
        "eligible_short_qa": len(candidates),
        "formatted_qa": len(chosen),
        "target_formatted_qa": target,
        "formats": dict(counts),
    }
