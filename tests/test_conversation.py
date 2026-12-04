"""对话字段重建、预算重开与临时修复，全部使用本地消息替身。"""

from __future__ import annotations

import copy
import io
import json
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from eval.conversation import ContextBudgetError, Conversation, reconstruct
from eval.llm_client import ModelCallError, ModelReply, mock_reply
from eval.run_game import model_step
from sim.actions import ActionMenu


def menu(*, act=1, hp=80, extra=None):
    snapshot = {
        "地图": {"幕数": act, "原生路线": ["稳定地图"]},
        "当前阶段": "事件",
        "玩家": {"生命": hp},
        "当前决策": {"页面说明": ["当前选项"]},
    }
    snapshot.update(extra or {})
    return ActionMenu(
        "event",
        ({"action": "event_choice", "idx": 0}, {"action": "event_choice", "idx": 1}),
        snapshot,
        ("第一项", "第二项"),
        stable_order=True,
    )


def counter(messages):
    return sum(len(message["content"]) for message in messages)


def session(**kwargs):
    return Conversation(
        token_count=counter,
        context_budget_tokens=100000,
        server_max_model_len=100000,
        max_output_tokens=32,
        **kwargs,
    )


def test_full_then_delta_reconstructs_snapshot_and_removes_disappeared_fields():
    history = [{"步": 2, "层数": 1, "说明": "打开宝箱"}]
    first = menu(extra={"自动执行步骤": history, "临时字段": "公开信息"})
    context = session()
    request = context.prepare(first)
    assert request.context_reset is False and request.context_segment == 1
    assert request.user.startswith(first.rules())
    assert reconstruct(request.messages) == first.snapshot
    context.commit(first, request, '{"动作":1}')
    saved = copy.deepcopy(context.messages)
    second = menu(hp=70)
    request = context.prepare(second)
    assert request.user.split("\n", 1)[0] == "本次变化："
    assert "本步规则" not in yaml.safe_load(request.user.split("\n", 1)[1])
    payload = yaml.safe_load(request.user.split("\n", 1)[1])
    assert "地图" not in payload["局面变化"]
    assert payload["局面变化"]["玩家"] == {"生命": 70}
    assert payload["移除字段"] == ["自动执行步骤", "临时字段"]
    assert payload["合法动作"] == second.public_actions()
    assert "当前任务" not in payload
    assert "当前决策" in payload["局面变化"]
    assert reconstruct(request.messages) == second.snapshot
    assert context.messages == saved
    context.commit(second, request, None)
    assert reconstruct(context.messages) == second.snapshot
    assert context.messages[-1]["role"] == "user"
    assert context.resets == 0


@pytest.mark.parametrize("before,after", [(True, 1), (1, 1.0)])
def test_delta_comparison_preserves_visible_value_types(before, after):
    first = menu(extra={"测试值": {"嵌套": [before]}})
    second = menu(extra={"测试值": {"嵌套": [after]}})
    context = session()
    context.commit(first, context.prepare(first), '{"动作":1}')
    request = context.prepare(second)
    changes = yaml.safe_load(request.user.split("\n", 1)[1])["局面变化"]
    assert "测试值" in changes
    restored = reconstruct(request.messages)
    assert type(restored["测试值"]["嵌套"][0]) is type(after)
    assert json.dumps(restored, ensure_ascii=False) == json.dumps(
        second.snapshot, ensure_ascii=False
    )


def test_cross_act_starts_new_full_anchor_and_drops_previous_messages():
    context = session()
    first = menu()
    context.commit(first, context.prepare(first), '{"动作":1}')
    second = menu(act=2, hp=50)
    request = context.prepare(second)
    assert request.context_reset and request.reset_reason == "跨幕"
    assert request.context_segment == 2 and context.resets == 1
    assert len(request.messages) == 2
    assert request.user.startswith(second.rules())
    assert "公开局面" in yaml.safe_load(request.user.split("\n", 1)[1])
    assert reconstruct(request.messages) == second.snapshot


def test_budget_uses_actual_messages_and_smaller_server_limit_and_resets():
    first, second = menu(), menu(hp=70)
    probe = session()
    probe.commit(first, probe.prepare(first), '{"理由":"' + "长" * 500 + '","动作":1}')
    anchor = session().prepare(second)
    limit = counter(anchor.messages) + 32
    counted = []

    def count(messages):
        counted.append(copy.deepcopy(messages))
        return counter(messages)

    context = Conversation(
        token_count=count,
        context_budget_tokens=100000,
        server_max_model_len=limit,
        max_output_tokens=32,
    )
    context.messages = copy.deepcopy(probe.messages)
    context.snapshot = copy.deepcopy(first.snapshot)
    context.act = 1
    request = context.prepare(second)
    assert len(counted) == 2 and len(counted[0]) == 4 and len(counted[1]) == 2
    assert request.context_reset and request.reset_reason == "上下文预算"
    assert request.input_tokens + 32 == limit
    assert context.resets == 1
    assert reconstruct(request.messages) == second.snapshot


@pytest.mark.parametrize("mode", ["independent", "conversation"])
def test_full_anchor_over_budget_raises_without_truncation(mode):
    context = Conversation(
        input_mode=mode,
        token_count=lambda messages: 99,
        context_budget_tokens=100,
        server_max_model_len=200,
        max_output_tokens=2,
    )
    current = menu()
    before = copy.deepcopy(current.snapshot)
    with pytest.raises(ContextBudgetError, match="完整输入99 tokens"):
        context.prepare(current)
    assert current.snapshot == before and context.resets == 0


def test_independent_requests_are_complete_and_do_not_accumulate_messages():
    context = session(input_mode="independent")
    for current in (menu(), menu(hp=70)):
        request = context.prepare(current)
        assert request.user == current.prompt()
        assert len(request.messages) == 2
        assert reconstruct(request.messages) == current.snapshot
        context.commit(current, request, '{"动作":1}')
    assert context.messages == [] and context.resets == 0


def test_repair_is_temporary_final_valid_reply_is_only_assistant_and_logs_are_actual():
    context, stream = session(), io.StringIO()
    first = menu()
    executed, calls = [], []
    env: Any = SimpleNamespace(step=executed.append, mode="parity")
    replies = iter(
        [
            ModelReply('{"动作":2}', finish_reason="length"),
            ModelReply('{"理由":"选择第一项","动作":1}', finish_reason="stop"),
        ]
    )

    def call(messages):
        calls.append(copy.deepcopy(messages))
        return next(replies)

    counts = model_step(
        env, first, call, stream, step=1, request_budget=2, conversation=context
    )
    assert counts["requests"] == 2 and counts["invalid_outputs"] == 1
    assert executed == [first.actions[0]]
    assert "上次输出不合法" in calls[1][-1]["content"]
    assert all("上次输出不合法" not in row["content"] for row in context.messages)
    assert [
        row["content"] for row in context.messages if row["role"] == "assistant"
    ] == ['{"理由":"选择第一项","动作":1}']
    assert reconstruct(context.messages) == first.snapshot
    logs = [json.loads(line) for line in stream.getvalue().splitlines()]
    outputs = [row for row in logs if row["类型"] == "模型输出"]
    for log, actual in zip(outputs, calls, strict=True):
        assert log["messages"] == actual
        assert log["输入"] == actual[-1]["content"]
        assert log["公开局面"] == first.snapshot
        assert log["conversation_segment"] == 1 and log["context_reset"] is None
    second = menu(hp=75)
    request = context.prepare(second)
    assert reconstruct(request.messages) == second.snapshot


def test_delta_repair_keeps_short_header_and_explicit_reason_instruction():
    context, first = session(), menu()
    context.commit(first, context.prepare(first), '{"动作":1}')
    current, calls = menu(hp=70), []
    replies = iter([ModelReply("bad"), ModelReply('{"理由":"选择第二项","动作":2}')])
    env: Any = SimpleNamespace(step=lambda action: None, mode="parity")

    def call(messages):
        calls.append(copy.deepcopy(messages))
        return next(replies)

    counts = model_step(
        env,
        current,
        call,
        io.StringIO(),
        step=2,
        request_budget=2,
        conversation=context,
    )
    assert counts["requests"] == 2 and counts["invalid_outputs"] == 1
    assert calls[0][-1]["content"].startswith("本次变化：\n")
    repair = calls[1][-1]["content"]
    assert "先给比较依据，再给合法动作JSON" in repair
    assert "简短" not in repair
    assert "本次变化：\n" in repair
    assert "具体事实" not in repair
    assert calls[1][1]["content"].startswith("本步输入：")
    assert context.messages[-2]["content"] == calls[0][-1]["content"]
    assert reconstruct(context.messages) == current.snapshot


@pytest.mark.parametrize("failure", ["invalid", "transport"])
def test_fallback_retains_original_user_without_fabricating_assistant(failure):
    context, current, stream = session(), menu(), io.StringIO()
    env: Any = SimpleNamespace(step=lambda action: None, mode="parity")

    def call(messages):
        if failure == "transport":
            raise ModelCallError("Timeout", 0.1)
        return ModelReply("bad")

    counts = model_step(
        env, current, call, stream, step=1, request_budget=2, conversation=context
    )
    assert counts["fallbacks"] == 1
    assert all(row["role"] != "assistant" for row in context.messages)
    assert all("上次输出不合法" not in row["content"] for row in context.messages)
    assert reconstruct(context.messages) == current.snapshot
    assert reconstruct(context.prepare(menu(hp=60)).messages) == menu(hp=60).snapshot
    if failure == "transport":
        log = json.loads(stream.getvalue().splitlines()[0])
        assert log["messages"][-1]["content"] == log["输入"]
        assert log["公开局面"] == current.snapshot


def test_repair_budget_can_reset_to_clean_full_anchor():
    current = menu()
    baseline = session()
    baseline.commit(current, baseline.prepare(current), '{"动作":1}')
    # 临时修复额外文本也参与计数：对话超过预算时，完整锚点可独立容纳。
    anchor = session().prepare(current, repair="修复。")
    context = Conversation(
        token_count=counter,
        context_budget_tokens=counter(anchor.messages) + 32,
        server_max_model_len=100000,
        max_output_tokens=32,
    )
    context.messages, context.snapshot, context.act = (
        baseline.messages,
        baseline.snapshot,
        1,
    )
    request = context.prepare(current, repair="修复。")
    assert request.reset_reason == "上下文预算"
    assert request.user.startswith("修复。")
    context.commit(current, request, '{"动作":1}')
    assert "修复。" not in context.messages[-2]["content"]
    assert reconstruct(context.messages) == current.snapshot


def test_mock_only_reads_last_user_legal_actions_from_delta():
    context = session()
    current = menu()
    context.commit(current, context.prepare(current), '{"动作":1}')
    request = context.prepare(menu(hp=60))
    assert json.loads(mock_reply(request.messages).content) == {"动作": 1}
