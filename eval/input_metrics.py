"""统计请求的本地输入 token、相邻共同前缀与连续对话上下文。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval.token_count import DEFAULT_TOKENIZER, load_local_tokenizer
from eval.usage import request_usage, summarize_usage

LEGACY_SYSTEM_PROMPT = "你是《杀戮尖塔2》的战略决策者。依据本次公开局面选择合法动作，使用简体中文。"


def common_prefix_length(left: list[int], right: list[int]) -> int:
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right))


def actual_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """新日志直接取实际 messages；单步日志补采集客户端的固定系统消息。"""
    if "messages" in row:
        return row["messages"]
    return [
        {"role": "system", "content": LEGACY_SYSTEM_PROMPT},
        {"role": "user", "content": row["输入"]},
    ]


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    total = sum(row["input_tokens"] for row in rows)
    prefixes = sum(row["prefix_tokens"] for row in rows)
    pairs = [row for row in rows if row["has_previous"]]
    following = sum(row["input_tokens"] for row in pairs)
    resets = Counter(row["context_reset"] or "reset" for row in rows if row["is_context_reset"])
    result = {
        "requests": count,
        "total_input_tokens": total,
        "mean_input_tokens": total / count,
        "prefix_pairs": len(pairs),
        "prefix_tokens": prefixes,
        "following_input_tokens": following,
        "weighted_prefix_fraction": prefixes / following if following else 0.0,
        "mean_prefix_fraction": (
            sum(row["prefix_tokens"] / row["input_tokens"] for row in pairs) / len(pairs)
            if pairs else 0.0
        ),
        "cold_start_prefix_fraction": prefixes / total,
        "mean_added_input_tokens": (total - prefixes) / count,
        "mean_recomputed_input_tokens": (total - prefixes) / count,
        "recomputed_basis": "adjacent_token_prefix",
        "mean_new_user_content_tokens": sum(row["new_user_content_tokens"] for row in rows) / count,
        "peak_input_context_tokens": max(row["input_tokens"] for row in rows),
        "peak_context_with_reply_tokens": max(row["context_with_reply_tokens"] for row in rows),
        "context_resets": sum(resets.values()),
        "reset_reasons": dict(resets),
    }
    usage = summarize_usage(rows)
    usage.pop("request_usage")
    return result | usage


def measure_requests(
    records: list[dict[str, Any]],
    chat_tokens: Callable[[list[dict[str, str]], bool], list[int]],
    content_tokens: Callable[[str], list[int]],
) -> dict[str, Any]:
    """按实际相邻请求比较前缀，分布局统计；修复请求独立计数。"""
    config = next((row for row in records if row.get("类型") == "开始"), {})
    previous: list[int] = []
    per_request = []
    seen_segments: set[int] = set()
    for row in records:
        if row.get("类型") not in {"模型输出", "请求失败"}:
            continue
        messages = actual_messages(row)
        tokens = chat_tokens(messages, True)
        if not tokens:
            raise ValueError("请求的聊天模板 token 为空")
        prefix = common_prefix_length(previous, tokens) if per_request else 0
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        segment = row.get("conversation_segment")
        reset = type(segment) is int and segment not in seen_segments and bool(seen_segments)
        if type(segment) is int:
            seen_segments.add(segment)
        reply = (row.get("外部响应") or {}).get("content")
        committed = (
            chat_tokens([*messages, {"role": "assistant", "content": reply}], False)
            if isinstance(reply, str)
            else tokens
        )
        layout = row.get("map_layout", config.get("map_layout", "full"))
        if layout not in {"full", "brief", "compact"}:
            raise ValueError(f"未知地图布局：{layout}")
        per_request.append(
            {
                "step": row["步"],
                "attempt": row.get("尝试", 1),
                "input_tokens": len(tokens),
                "prefix_tokens": prefix,
                "added_input_tokens": len(tokens) - prefix,
                "recomputed_input_tokens": len(tokens) - prefix,
                "new_user_content_tokens": len(content_tokens(user)),
                "conversation_segment": segment,
                "context_reset": row.get("context_reset"),
                "map_layout": layout,
                "has_previous": bool(per_request),
                "is_context_reset": reset,
                "context_with_reply_tokens": len(committed),
                **request_usage(row),
            }
        )
        previous = tokens
    if not per_request:
        raise ValueError("日志中没有模型请求")
    layouts = dict.fromkeys(row["map_layout"] for row in per_request)
    return {
        "input_mode": config.get("input_mode", next(
            (row["input_mode"] for row in records if "input_mode" in row), "independent"
        )),
        "map_layout": next(iter(layouts)) if len(layouts) == 1 else "mixed",
        "stable_map": config.get("stable_map"),
        **_summarize(per_request),
        "by_layout": {
            name: _summarize([row for row in per_request if row["map_layout"] == name])
            for name in layouts
        },
        "per_request": per_request,
    }


def measure_log(path: Path, tokenizer_path: str = DEFAULT_TOKENIZER) -> dict[str, Any]:
    tokenizer = load_local_tokenizer(tokenizer_path)
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def chat(messages: list[dict[str, str]], generation: bool) -> list[int]:
        return list(
            tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=generation
            )
        )

    return {
        "log": str(path),
        "tokenizer": tokenizer_path,
        **measure_requests(
            records,
            chat,
            lambda text: tokenizer.encode(text, add_special_tokens=False),
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", type=Path, help="新建JSON统计文件")
    args = parser.parse_args(argv)
    result = [measure_log(path, args.tokenizer) for path in args.logs]
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
