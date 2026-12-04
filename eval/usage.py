"""服务端真实 token 计数；缺失保持 None，reasoning 是 output 的子项。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

TOKEN_FIELDS = ("cached_tokens", "output_tokens", "reasoning_tokens")


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def server_usage(usage: Mapping[str, Any] | None) -> dict[str, int | None]:
    """提取 OpenAI usage 的三个独立字段，绝不以本地估计补齐。"""
    usage = usage or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    output_details = usage.get("completion_tokens_details") or {}
    return {
        "cached_tokens": _count(prompt_details.get("cached_tokens")),
        "output_tokens": _count(usage.get("completion_tokens")),
        "reasoning_tokens": _count(output_details.get("reasoning_tokens")),
    }


def request_usage(row: Mapping[str, Any]) -> dict[str, int | None]:
    """读取新日志顶层字段，并兼容仅保留原始 usage 的旧日志。"""
    if row.get("类型") == "请求失败":
        return server_usage(None)
    response = row.get("外部响应") or {}
    fallback = server_usage(response.get("usage"))
    return {
        key: _count(row[key]) if key in row else fallback[key] for key in TOKEN_FIELDS
    }


def summarize_usage(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """只累加已报告计数，每个字段分别给出请求覆盖数和缺失数。"""
    result: dict[str, Any] = {"request_usage": [dict(row) for row in records]}
    for key in TOKEN_FIELDS:
        reported = [
            value for row in records if (value := _count(row.get(key))) is not None
        ]
        result[f"server_{key}"] = sum(reported) if reported else None
        result[f"{key}_reported_calls"] = len(reported)
        result[f"{key}_missing_calls"] = len(records) - len(reported)
    return result
