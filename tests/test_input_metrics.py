"""相邻前缀统计的分母、重开计数与本地 tokenizer 计数。"""

from __future__ import annotations

import pytest

from eval.input_metrics import (
    LEGACY_SYSTEM_PROMPT,
    actual_messages,
    common_prefix_length,
    measure_requests,
)
from eval.token_count import load_token_counter, message_token_ids


def test_prefix_length_handles_shorter_and_empty_inputs():
    assert common_prefix_length([1, 2], [1, 2, 3]) == 2
    assert common_prefix_length([1, 4], [1, 2, 3]) == 1
    assert common_prefix_length([], [1]) == 0


def test_metrics_denominators_resets_and_reply_peak():
    records = [
        {
            "类型": "模型输出", "步": i, "尝试": 1,
            "messages": [{"role": "user", "content": text}],
            "conversation_segment": segment,
            "context_reset": reason,
            "外部响应": {"content": "x"},
        }
        for i, (text, segment, reason) in enumerate(
            [("abc", 1, "initial"), ("abcd", 1, None), ("abZ", 2, "budget")], 1
        )
    ]
    result = measure_requests(
        records,
        lambda messages, generation: list(map(ord, "".join(m["content"] for m in messages))),
        lambda text: list(map(ord, text)),
    )
    assert result["requests"] == 3
    assert result["total_input_tokens"] == 10
    assert result["prefix_pairs"] == 2
    assert result["prefix_tokens"] == 5
    assert result["following_input_tokens"] == 7
    assert result["weighted_prefix_fraction"] == pytest.approx(5 / 7)
    assert result["mean_prefix_fraction"] == pytest.approx((3 / 4 + 2 / 3) / 2)
    assert result["mean_added_input_tokens"] == pytest.approx(5 / 3)
    assert result["peak_input_context_tokens"] == 4
    assert result["peak_context_with_reply_tokens"] == 5
    assert result["context_resets"] == 1
    assert result["reset_reasons"] == {"budget": 1}


def test_repair_requests_count_separately_and_same_segment_once():
    rows = [
        {"类型": kind, "步": 1, "尝试": attempt,
         "messages": [{"role": "user", "content": "test"}],
         "conversation_segment": 1, "context_reset": "initial"}
        for attempt, kind in ((1, "请求失败"), (2, "模型输出"))
    ]
    result = measure_requests(rows, lambda messages, generation: [1, 2], lambda text: [1])
    assert result["requests"] == 2
    assert result["context_resets"] == 0
    assert result["weighted_prefix_fraction"] == 1


def test_legacy_messages_use_collection_client_system_prompt():
    assert actual_messages({"输入": "当前输入"}) == [
        {"role": "system", "content": LEGACY_SYSTEM_PROMPT},
        {"role": "user", "content": "当前输入"},
    ]
    explicit = [{"role": "user", "content": "实际消息"}]
    assert actual_messages({"messages": explicit, "输入": "unused"}) == explicit


def test_empty_request_log_has_explicit_error():
    with pytest.raises(ValueError, match="没有模型请求"):
        measure_requests([], lambda messages, generation: [], lambda text: [])


def test_layout_breakdown_keeps_actual_adjacent_request_prefixes():
    records = [
        {"类型": "模型输出", "步": i, "map_layout": layout,
         "messages": [{"role": "user", "content": content}]}
        for i, (layout, content) in enumerate(
            [("full", "abc"), ("brief", "abcd"), ("full", "abZ")], 1
        )
    ]
    result = measure_requests(
        records,
        lambda messages, generation: list(map(ord, "".join(m["content"] for m in messages))),
        lambda text: list(map(ord, text)),
    )
    assert result["map_layout"] == "mixed"
    assert result["by_layout"]["full"]["requests"] == 2
    assert result["by_layout"]["full"]["weighted_prefix_fraction"] == pytest.approx(2 / 3)
    assert result["by_layout"]["brief"]["weighted_prefix_fraction"] == pytest.approx(3 / 4)
    assert result["mean_recomputed_input_tokens"] == result["mean_added_input_tokens"]
    assert result["mean_recomputed_input_tokens"] == pytest.approx(5 / 3)


def test_server_usage_preserves_zero_missing_and_output_subitems():
    records = [
        {"类型": "开始", "map_layout": "brief", "input_mode": "conversation"},
        {"类型": "模型输出", "步": 1, "输入": "one", "外部响应": {
            "usage": {"prompt_tokens_details": {"cached_tokens": 0},
                      "completion_tokens": 5,
                      "completion_tokens_details": {"reasoning_tokens": 2}},
        }},
        {"类型": "模型输出", "步": 2, "输入": "two", "外部响应": {"usage": None}},
        {"类型": "请求失败", "步": 3, "输入": "three"},
    ]
    result = measure_requests(records, lambda messages, generation: [1, 2], lambda text: [1])
    assert result["map_layout"] == "brief" and result["input_mode"] == "conversation"
    assert result["server_cached_tokens"] == 0
    assert result["server_output_tokens"] == 5
    assert result["server_reasoning_tokens"] == 2
    for name in ("cached", "output", "reasoning"):
        assert result[f"{name}_tokens_reported_calls"] == 1
        assert result[f"{name}_tokens_missing_calls"] == 2
    assert result["per_request"][0]["output_tokens"] == 5
    assert result["per_request"][1]["cached_tokens"] is None
    assert result["per_request"][2]["output_tokens"] is None


def test_usage_prefers_logged_fields_and_all_missing_stays_none():
    records = [{"类型": "模型输出", "步": 1, "输入": "one", "cached_tokens": 7,
                "output_tokens": 0, "reasoning_tokens": None}]
    result = measure_requests(records, lambda messages, generation: [1, 2], lambda text: [1])
    assert result["map_layout"] == "full"
    assert result["server_cached_tokens"] == 7 and result["server_output_tokens"] == 0
    assert result["server_reasoning_tokens"] is None
    assert result["reasoning_tokens_missing_calls"] == 1


def test_local_qwen_counter_uses_chat_template():
    messages = [{"role": "system", "content": "系统"}, {"role": "user", "content": "战(2,1)"}]
    assert load_token_counter()(messages) == len(message_token_ids(messages)) == 20
    assert len(message_token_ids(messages, add_generation_prompt=False)) < 20
