"""仅用本地 mock 检查真实 usage、缺失覆盖率与修复请求计数。"""

from __future__ import annotations

import io
import json

import pytest

from eval.llm_client import ModelCallError, ModelReply
from eval.run_baseline import aggregate, log_metrics
from eval.run_game import model_step, run_game
from eval.usage import request_usage, server_usage, summarize_usage
from sim.actions import prepare_actions
from sim.env import SpireEnv


@pytest.mark.parametrize(
    "usage,expected",
    [
        (None, (None, None, None)),
        ({}, (None, None, None)),
        ({"prompt_tokens": 100}, (None, None, None)),
        (
            {
                "prompt_tokens_details": None,
                "completion_tokens": None,
                "completion_tokens_details": None,
            },
            (None, None, None),
        ),
        (
            {
                "prompt_tokens_details": {"cached_tokens": None},
                "completion_tokens_details": {"reasoning_tokens": None},
            },
            (None, None, None),
        ),
        (
            {
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens": 0,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
            (0, 0, 0),
        ),
        (
            {
                "prompt_tokens_details": {"cached_tokens": 12},
                "completion_tokens": 9,
                "completion_tokens_details": {"reasoning_tokens": 7},
            },
            (12, 9, 7),
        ),
        ({"completion_tokens": 4}, (None, 4, None)),
        (
            {
                "prompt_tokens_details": {"cached_tokens": True},
                "completion_tokens": "4",
                "completion_tokens_details": {"reasoning_tokens": -1},
            },
            (None, None, None),
        ),
    ],
)
def test_extract_usage_preserves_zero_and_missing(usage, expected):
    assert tuple(server_usage(usage).values()) == expected


def test_summary_preserves_per_request_missing_and_output_subitems():
    records = [
        {"cached_tokens": 0, "output_tokens": 4, "reasoning_tokens": 3},
        {"cached_tokens": None, "output_tokens": 0, "reasoning_tokens": None},
        {"cached_tokens": 5, "output_tokens": None, "reasoning_tokens": 0},
    ]
    summary = summarize_usage(records)
    assert summary["request_usage"] == records
    assert summary["server_cached_tokens"] == 5
    assert summary["server_output_tokens"] == 4  # reasoning=3 已包含，不能再加。
    assert summary["server_reasoning_tokens"] == 3
    for key in ("cached_tokens", "output_tokens", "reasoning_tokens"):
        assert summary[f"{key}_reported_calls"] == 2
        assert summary[f"{key}_missing_calls"] == 1
    assert summarize_usage([])["server_cached_tokens"] is None
    assert summarize_usage([server_usage(None)])["server_output_tokens"] is None


def test_new_request_fields_take_precedence_and_old_logs_remain_readable():
    row = {
        "类型": "模型输出",
        "外部响应": {
            "usage": {
                "prompt_tokens_details": {"cached_tokens": 8},
                "completion_tokens": 4,
            }
        },
    }
    assert request_usage(row) == {
        "cached_tokens": 8,
        "output_tokens": 4,
        "reasoning_tokens": None,
    }
    assert request_usage({**row, "cached_tokens": None, "output_tokens": 0}) == {
        "cached_tokens": None,
        "output_tokens": 0,
        "reasoning_tokens": None,
    }
    assert request_usage({**row, "类型": "请求失败"}) == server_usage(None)


@pytest.mark.parametrize("mode", ["independent", "conversation"])
def test_repairs_and_transport_failures_are_in_game_usage_summary(tmp_path, mode):
    replies = iter(
        [
            ModelReply(
                "bad",
                usage={
                    "prompt_tokens": 15,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens": 4,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            ),
            ModelReply('{"动作":1}', usage={"completion_tokens": 0}),
            ModelCallError("Timeout", 0.1),
        ]
    )

    def call(request):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    stream = io.StringIO()
    result = run_game(
        SpireEnv().reset(0),
        call,
        stream,
        max_requests=3,
        max_steps=3,
        sims=1,
        boss_sims=1,
        auto_single_action=False,
        input_mode=mode,
        token_count=lambda messages: 1,
    )
    assert result["requests"] == 3 and result["invalid_outputs"] == 1
    assert result["transport_errors"] == 1
    assert result["server_cached_tokens"] == 0
    assert result["cached_tokens_reported_calls"] == 1
    assert result["cached_tokens_missing_calls"] == 2
    assert result["server_output_tokens"] == 4
    assert result["output_tokens_reported_calls"] == 2
    assert result["output_tokens_missing_calls"] == 1
    assert result["server_reasoning_tokens"] == 3
    assert [row["output_tokens"] for row in result["request_usage"]] == [4, 0, None]
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    requests = [row for row in rows if row["类型"] in {"模型输出", "请求失败"}]
    assert [row["cached_tokens"] for row in requests] == [0, None, None]
    assert requests[-1]["reasoning_tokens"] is None
    assert [row["attempt"] for row in result["request_usage"]] == [1, 2, 1]
    path = tmp_path / "game.jsonl"
    path.write_text(stream.getvalue())
    metrics = log_metrics(path)
    assert metrics["request_usage"] == result["request_usage"]
    for field in (
        "server_cached_tokens",
        "server_output_tokens",
        "server_reasoning_tokens",
        "cached_tokens_reported_calls",
        "cached_tokens_missing_calls",
        "output_tokens_reported_calls",
        "output_tokens_missing_calls",
    ):
        assert metrics[field] == result[field]
    assert metrics["output_tokens"] == 4  # completion 不依赖 prompt 是否有报告。
    assert metrics["usage_reported_calls"] == 1 and metrics["usage_missing_calls"] == 2
    combined = aggregate([{"model": {**result, **metrics}, "teacher": {}}])["model"]
    assert combined["server_output_tokens"] == 4
    assert combined["output_tokens_missing_calls"] == 1


def test_optional_usage_records_do_not_change_model_step_counts():
    env, stream = SpireEnv().reset(0), io.StringIO()
    records = []
    counts = model_step(
        env,
        prepare_actions(env),
        lambda prompt: ModelReply('{"动作":1}'),
        stream,
        step=1,
        request_budget=1,
        usage_records=records,
    )
    assert counts == {
        "requests": 1,
        "invalid_outputs": 0,
        "transport_errors": 0,
        "fallbacks": 0,
    }
    assert records == [{"step": 1, "attempt": 1, **server_usage(None)}]
    assert json.loads(stream.getvalue().splitlines()[0])["map_layout"] == "full"


def test_all_missing_game_usage_remains_none():
    result = run_game(
        SpireEnv().reset(0),
        lambda prompt: ModelReply('{"动作":1}'),
        io.StringIO(),
        max_steps=1,
        sims=1,
        boss_sims=1,
        token_count=lambda messages: 123,
    )
    assert result["requests"] == 1
    assert result["server_cached_tokens"] is result["server_output_tokens"] is None
    assert (
        result["cached_tokens_reported_calls"]
        == result["output_tokens_reported_calls"]
        == 0
    )
    assert (
        result["cached_tokens_missing_calls"]
        == result["output_tokens_missing_calls"]
        == 1
    )
