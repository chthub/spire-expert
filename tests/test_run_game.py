"""不访问模型服务的薄整局执行／日志边界回归。"""

from __future__ import annotations

import io
import json
from typing import Any

import pytest
import yaml

from eval.conversation import reconstruct
from eval.llm_client import ModelCallError, ModelReply, mock_reply
from eval.run_game import main, model_step, run_game
from sim.actions import prepare_actions
from sim.env import SpireEnv
from sim.json_render import format_json
from sim.json_samples import finish_neow
from sim.observation import ObservationBuilder
from sim.render import format_text


@pytest.fixture(autouse=True)
def _local_test_counter(monkeypatch):
    monkeypatch.setattr(
        "eval.token_count.load_token_counter", lambda path: lambda messages: 1
    )


def _records(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def _script(outputs):
    replies = iter(outputs)

    def call(prompt):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return ModelReply(
            reply,
            usage={"prompt_tokens": 123, "completion_tokens": 7},
            latency_seconds=0.01,
        )

    return call


def test_bad_output_repairs_once_and_records_actual_usage_output():
    env, stream = SpireEnv().reset(0), io.StringIO()
    counts = model_step(
        env,
        prepare_actions(env),
        _script(["bad", '{"动作":2}']),
        stream,
        step=1,
        request_budget=10,
    )
    records = _records(stream)
    assert counts == {
        "requests": 2,
        "invalid_outputs": 1,
        "transport_errors": 0,
        "fallbacks": 0,
    }
    assert records[-1]["来源"] == "repaired_model"
    assert records[-1]["选择"]["动作"] == 2
    outputs = [r["外部响应"] for r in records if r["类型"] == "模型输出"]
    assert [r["content"] for r in outputs] == ["bad", '{"动作":2}']
    assert outputs[0]["usage"] == {"prompt_tokens": 123, "completion_tokens": 7}


@pytest.mark.parametrize(
    "content", ['{"理由":"尚未写完', '{"理由":"看似完整的JSON","动作":2}']
)
def test_length_finish_repairs_even_valid_json_before_executing(monkeypatch, content):
    env, stream = SpireEnv().reset(0), io.StringIO()
    menu, executed, prompts = prepare_actions(env), [], []
    monkeypatch.setattr(env, "step", executed.append)
    replies = iter(
        [
            ModelReply(
                content,
                finish_reason="length",
                usage={"prompt_tokens": 100, "completion_tokens": 512},
            ),
            ModelReply(
                '{"理由":"明确选择第三项","动作":3}',
                finish_reason="stop",
                usage={"prompt_tokens": 140, "completion_tokens": 12},
            ),
        ]
    )

    def call(prompt):
        assert not executed
        prompts.append(prompt)
        return next(replies)

    counts = model_step(env, menu, call, stream, step=1, request_budget=2)
    assert counts == {
        "requests": 2,
        "invalid_outputs": 1,
        "transport_errors": 0,
        "fallbacks": 0,
    }
    assert executed == [menu.actions[2]]
    records = _records(stream)
    outputs = [row["外部响应"] for row in records if row["类型"] == "模型输出"]
    assert [reply["finish_reason"] for reply in outputs] == ["length", "stop"]
    assert outputs[0]["content"] == content
    assert outputs[0]["usage"]["completion_tokens"] == 512
    error = next(row["错误"] for row in records if row["类型"] == "非法输出")
    assert "截断" in error and "finish_reason=length" in error
    assert "先给比较依据，再给合法动作JSON" in prompts[1]
    assert "简短" not in prompts[1]
    assert "理由可省略" not in prompts[1]
    assert "截断" in prompts[1]
    assert records[-1]["来源"] == "repaired_model"


@pytest.mark.parametrize("budget,expected_requests", [(1, 1), (10, 2)])
def test_length_finish_never_exceeds_one_repair_and_falls_back(
    monkeypatch, budget, expected_requests
):
    env, stream = SpireEnv().reset(0), io.StringIO()
    menu, executed, prompts = prepare_actions(env), [], []
    monkeypatch.setattr(env, "step", executed.append)

    def call(prompt):
        assert not executed
        prompts.append(prompt)
        return ModelReply('{"动作":2}', finish_reason="length")

    counts = model_step(env, menu, call, stream, step=1, request_budget=budget)
    assert (
        counts["requests"]
        == counts["invalid_outputs"]
        == len(prompts)
        == expected_requests
    )
    assert counts["fallbacks"] == 1 and counts["transport_errors"] == 0
    assert executed == [menu.actions[0]]
    assert _records(stream)[-1]["来源"] == "invalid_fallback"


@pytest.mark.parametrize("budget,requests", [(10, 2), (1, 1)])
def test_invalid_outputs_fall_back_to_first_current_legal_action(budget, requests):
    env, stream = SpireEnv().reset(0), io.StringIO()
    menu = prepare_actions(env)
    expected = env.clone()
    expected.step(menu.actions[0])
    counts = model_step(
        env,
        menu,
        _script(['{"动作":999}', '{"动作":false}']),
        stream,
        step=1,
        request_budget=budget,
    )
    assert counts["requests"] == requests and counts["fallbacks"] == 1
    assert _records(stream)[-1]["来源"] == "invalid_fallback"
    assert env.rm is not None and expected.rm is not None
    assert env.rm.relics() == expected.rm.relics()


def test_transport_failure_is_explicit_and_not_retried_as_invalid_output():
    env, stream = SpireEnv().reset(0), io.StringIO()
    counts = model_step(
        env,
        prepare_actions(env),
        _script([ModelCallError("Timeout", 1.2)]),
        stream,
        step=1,
        request_budget=10,
    )
    records = _records(stream)
    assert counts == {
        "requests": 1,
        "invalid_outputs": 0,
        "transport_errors": 1,
        "fallbacks": 1,
    }
    assert records[0]["类型"] == "请求失败" and records[0]["耗时秒"] == 1.2
    assert records[-1]["来源"] == "transport_fallback"
    assert not any(r["类型"] == "模型输出" for r in records)


def test_unique_route_group_runs_one_step_and_invalid_group_repairs():
    env = finish_neow(SpireEnv().reset(0))
    menu, stream = prepare_actions(env), io.StringIO()
    env.set_route_group("候选1")
    assert len(env.route_group_actions()) == 1
    expected = env.route_group_actions()[0]
    counts = model_step(
        env,
        menu,
        _script(['{"路线组":"无此候选"}', '{"路线组":"候选1"}']),
        stream,
        step=1,
        request_budget=10,
    )
    assert counts["invalid_outputs"] == 1
    assert env.rm is not None
    assert env.rm.map_coord()[0] == expected["col"]
    assert env.floor == 1  # 只走一房间，不自动执行整组路线。
    assert (
        _records(stream)[-1]["选择"]["说明"]
        == menu.labels[menu.actions.index(expected)]
    )
    assert "规则" not in _records(stream)[-1]["选择"]


def test_ambiguous_route_repairs_once_with_explicit_nonminimum_move():
    env = finish_neow(SpireEnv().reset(0))
    env.set_route_group("候选1")
    old_group = env.route_group
    menu, stream = prepare_actions(env), io.StringIO()
    left = "战(0,1)→?→店→战→战→?→?→精→宝(0,9)→火→战→精→战→战→火(1,15)→首领"
    right = "战(6,1)→战→战→?→战→火→战→火→宝(6,9)→?→精→火→战→精→火(6,15)→首领"
    number = next(i for i, a in enumerate(menu.actions, 1) if a["col"] == 6)
    prompts = []

    def call(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            return ModelReply(json.dumps({"路线组": f"({left})/({right})"}))
        assert env.route_group is old_group and env.floor == 0
        assert "多个合法首步" in prompt
        for i, (action, label) in enumerate(
            zip(menu.actions, menu.labels, strict=True), 1
        ):
            if action["col"] in {0, 6}:
                assert f"{i}：{label}" in prompt
        return ModelReply(json.dumps({"动作": number}))

    counts = model_step(env, menu, call, stream, step=1, request_budget=10)
    assert counts == {
        "requests": 2,
        "invalid_outputs": 1,
        "transport_errors": 0,
        "fallbacks": 0,
    }
    assert env.rm is not None and env.rm.map_coord() == (6, 1)
    record = _records(stream)[-1]
    assert record["来源"] == "repaired_model"
    assert record["选择"] == {"动作": number, "说明": menu.labels[number - 1]}
    assert "最小列" not in stream.getvalue() and "固定列序" not in stream.getvalue()


class _SequenceEnv:
    neow_start = True
    game_version = "v0.111.0"
    character = "Necrobinder"
    mode = "parity"
    won = True

    def __init__(self, choices):
        self.choices = choices
        self.index = 0
        self.executed = []

    @property
    def floor(self):
        return self.index

    @property
    def is_over(self):
        return self.index == len(self.choices)

    @property
    def in_combat(self):
        return self.choices[self.index] == 0

    @property
    def phase(self):
        return "combat" if self.in_combat else "event"

    def legal_actions(self):
        return [
            {"action": "event_choice", "idx": i}
            for i in range(self.choices[self.index])
        ]

    def step(self, action):
        self.executed.append(action)
        self.index += 1


def _sequence_env(monkeypatch, choices):
    class Combat:
        def __init__(self, **kwargs):
            pass

        def step(self, env):
            env.step({"action": "combat"})
            return {"action": {}}

    monkeypatch.setattr("eval.run_game.CombatTeacher", Combat)
    monkeypatch.setattr(
        ObservationBuilder, "observe", lambda self, env, **kwargs: {"层数": env.floor}
    )
    env: Any = _SequenceEnv(choices)
    return env


def test_default_auto_steps_are_logged_then_exposed_once_in_same_snapshot(monkeypatch):
    env = _sequence_env(monkeypatch, [1, 1, 0, 2, 2])
    stream, snapshots = io.StringIO(), []

    def call(prompt):
        snapshot = yaml.safe_load(prompt.split("\n", 1)[1])["公开局面"]
        assert yaml.safe_load(format_text(snapshot)) == json.loads(
            format_json(snapshot)
        )
        snapshots.append(snapshot)
        return ModelReply('{"动作":1}')

    result = run_game(env, call, stream, sims=1, boss_sims=1)
    assert result["status"] == "victory"
    assert result["auto_single_action"] is True
    assert (
        result["auto_steps"] == 2 and result["requests"] == 2 and result["steps"] == 5
    )
    records = _records(stream)
    auto = [r for r in records if r["类型"] == "自动执行"]
    expected = [
        {"步": 1, "层数": 1, "说明": "选择事件选项（见当前决策说明）"},
        {"步": 2, "层数": 2, "说明": "选择事件选项（见当前决策说明）"},
    ]
    assert auto == [{"类型": "自动执行", **entry} for entry in expected]
    assert snapshots[0]["自动执行步骤"] == expected
    assert "自动执行步骤" not in snapshots[1]
    assert records[0]["auto_single_action"] is True and records[0]["auto_steps"] == 0
    assert records[-1]["auto_steps"] == 2


@pytest.mark.parametrize("mode", ["independent", "conversation"])
@pytest.mark.parametrize("layout", ["full", "brief"])
def test_both_input_modes_reach_terminal_with_auto_history_and_actual_message_logs(
    monkeypatch, mode, layout
):
    env = _sequence_env(monkeypatch, [1, 0, 2, 2])
    stream, sent = io.StringIO(), []

    def call(request):
        assert isinstance(request, str if mode == "independent" else list)
        sent.append(request)
        return mock_reply(request)

    result = run_game(
        env,
        call,
        stream,
        sims=1,
        boss_sims=1,
        input_mode=mode,
        map_layout=layout,
        token_count=lambda messages: 10,
    )
    assert (
        result["status"] == "victory"
        and result["requests"] == 2
        and result["auto_steps"] == 1
    )
    assert result["input_mode"] == mode and result["context_resets"] == 0
    assert result["map_layout"] == layout
    records = _records(stream)
    assert records[0]["map_layout"] == records[-1]["map_layout"] == layout
    logs = [row for row in records if row["类型"] == "模型输出"]
    assert all(row["map_layout"] == layout for row in logs)
    assert logs[0]["公开局面"]["自动执行步骤"] == [
        {"步": 1, "层数": 1, "说明": "选择事件选项（见当前决策说明）"}
    ]
    assert "自动执行步骤" not in logs[1]["公开局面"]
    assert all(reconstruct(row["messages"]) == row["公开局面"] for row in logs)
    assert all(row["input_tokens"] == 10 for row in logs)
    assert logs[0]["conversation_segment"] == 1
    assert logs[0]["context_reset"] is None
    for request, row in zip(sent, logs, strict=True):
        assert row["输入"] == (
            request if isinstance(request, str) else request[-1]["content"]
        )
        assert not any(message["content"] == "战斗执行" for message in row["messages"])


def test_conversation_cross_act_and_budget_error_are_logged(monkeypatch):
    env = _sequence_env(monkeypatch, [2, 2, 2])
    monkeypatch.setattr(
        ObservationBuilder,
        "observe",
        lambda self, env, **kwargs: {
            "地图": {"幕数": 1 if env.floor < 2 else 2},
            "层数": env.floor,
        },
    )
    stream = io.StringIO()
    result = run_game(
        env,
        mock_reply,
        stream,
        sims=1,
        boss_sims=1,
        input_mode="conversation",
        token_count=lambda messages: 10,
    )
    logs = [row for row in _records(stream) if row["类型"] == "模型输出"]
    assert result["status"] == "victory" and result["context_resets"] == 1
    assert [row["conversation_segment"] for row in logs] == [1, 1, 2]
    assert [row["context_reset"] for row in logs] == [None, None, "跨幕"]
    assert len(logs[-1]["messages"]) == 2
    env = _sequence_env(monkeypatch, [2])
    stream = io.StringIO()
    result = run_game(
        env,
        lambda request: pytest.fail("预算不足时不得请求"),
        stream,
        sims=1,
        boss_sims=1,
        token_count=lambda messages: 100,
        context_budget_tokens=110,
        max_output_tokens=11,
    )
    assert result["status"] == "error" and result["requests"] == 0
    error = next(row for row in _records(stream) if row["类型"] == "运行异常")
    assert error["错误类别"] == "ContextBudgetError" and "完整输入100" in error["错误"]


@pytest.mark.parametrize("mode", ["independent", "conversation"])
def test_repair_budget_error_preserves_actual_request_counts(monkeypatch, mode):
    env = _sequence_env(monkeypatch, [2])
    stream, calls = io.StringIO(), []

    def call(request):
        calls.append(request)
        return ModelReply("bad")

    result = run_game(
        env,
        call,
        stream,
        sims=1,
        boss_sims=1,
        input_mode=mode,
        token_count=lambda messages: (
            90 if "上次输出不合法" in messages[-1]["content"] else 50
        ),
        context_budget_tokens=100,
        max_output_tokens=20,
    )
    assert result["status"] == "error"
    assert result["requests"] == result["invalid_outputs"] == len(calls) == 1
    assert result["steps"] == 0 and not env.executed
    assert _records(stream)[-2]["错误类别"] == "ContextBudgetError"


def test_cli_passes_input_mode_layout_and_token_budgets(tmp_path, monkeypatch):
    seen = {}

    def fake_run(env, call, stream, **kwargs):
        seen.update(kwargs)
        return {"status": "victory", "transport_errors": 0}

    monkeypatch.setattr("eval.run_game.run_game", fake_run)
    assert (
        main(
            [
                "--mode",
                "mock",
                "--log",
                str(tmp_path / "game.jsonl"),
                "--input-mode",
                "conversation",
                "--map-layout",
                "brief",
                "--no-stable-order",
                "--no-stable-map",
                "--context-budget-tokens",
                "8192",
                "--server-max-model-len",
                "12000",
                "--max-tokens",
                "700",
                "--tokenizer-path",
                "models/local",
            ]
        )
        == 0
    )
    assert seen["input_mode"] == "conversation"
    assert seen["map_layout"] == "brief"
    assert seen["stable_order"] is seen["stable_map"] is False
    assert (
        seen["context_budget_tokens"] == 8192 and seen["server_max_model_len"] == 12000
    )
    assert seen["max_output_tokens"] == 700 and seen["tokenizer_path"] == "models/local"


def test_disabling_auto_keeps_one_request_per_strategy_step(monkeypatch):
    env = _sequence_env(monkeypatch, [1, 0, 1, 2])
    stream, prompts = io.StringIO(), []

    def call(prompt):
        prompts.append(prompt)
        assert "自动执行步骤" not in prompt
        return ModelReply('{"动作":1}')

    result = run_game(env, call, stream, sims=1, boss_sims=1, auto_single_action=False)
    assert result["status"] == "victory" and result["auto_steps"] == 0
    assert result["requests"] == len(prompts) == 3
    assert result["auto_single_action"] is False
    assert not any(r["类型"] == "自动执行" for r in _records(stream))


def test_exhausted_request_budget_still_allows_auto_and_combat(monkeypatch):
    env = _sequence_env(monkeypatch, [2, 1, 0, 1, 2])
    stream = io.StringIO()
    result = run_game(
        env, _script(['{"动作":1}']), stream, max_requests=1, sims=1, boss_sims=1
    )
    assert result["status"] == "max_requests" and not result["over"]
    assert (
        result["steps"] == 4 and result["auto_steps"] == 2 and result["requests"] == 1
    )
    assert len([r for r in _records(stream) if r["类型"] == "战斗执行"]) == 1


def test_auto_only_game_never_calls_model(monkeypatch):
    env = _sequence_env(monkeypatch, [1, 1])

    def forbidden(prompt):
        pytest.fail("唯一合法战略动作不得调用模型")

    result = run_game(
        env, forbidden, io.StringIO(), max_requests=1, sims=1, boss_sims=1
    )
    assert result["status"] == "victory" and result["requests"] == 0
    assert result["auto_steps"] == result["steps"] == 2


@pytest.mark.parametrize(
    "flag,enabled",
    [
        ([], True),
        (["--no-auto-single-action"], False),
        (["--auto-single-action"], True),
    ],
)
def test_cli_passes_auto_option_without_starting_game(
    tmp_path, monkeypatch, capsys, flag, enabled
):
    seen = {}

    def fake_run(env, call, stream, **kwargs):
        seen.update(kwargs)
        return {"status": "victory", "transport_errors": 0}

    monkeypatch.setattr("eval.run_game.run_game", fake_run)
    assert main(["--mode", "mock", "--log", str(tmp_path / "game.jsonl"), *flag]) == 0
    assert seen["auto_single_action"] is enabled
    assert seen["map_layout"] == "full"
    capsys.readouterr()


@pytest.mark.parametrize("decision_mode", ["agent", "parity"])
@pytest.mark.parametrize("seed", [0, 3])
@pytest.mark.parametrize("layout", ["full", "brief"])
@pytest.mark.parametrize("mode", ["independent", "conversation"])
def test_mock_full_game_reaches_real_terminal_through_text_parser(
    monkeypatch, seed, layout, mode, decision_mode
):
    env, stream = SpireEnv().reset(seed, mode=decision_mode), io.StringIO()
    assert env.rm is not None
    assert env.mode == env.rm.mode == decision_mode
    assert env.rm.current_event_name() == "Neow"
    env.seed = 987654321  # 环境元数据不能进入公开输入或日志。

    def forbidden_summary():
        pytest.fail("运行循环不得读取包含seed的summary")

    monkeypatch.setattr(env, "summary", forbidden_summary)
    prompts = []

    def call(prompt):
        prompts.append(prompt)
        assert "987654321" not in json.dumps(prompt)
        return mock_reply(prompt)

    result = run_game(
        env, call, stream, sims=20, boss_sims=20, auto_single_action=False,
        input_mode=mode, map_layout=layout,
    )
    assert result["status"] in ("death", "victory") and result["over"]
    assert result["requests"] == len(prompts) > 10
    assert (
        result["invalid_outputs"]
        == result["fallbacks"]
        == result["transport_errors"]
        == 0
    )
    records = _records(stream)
    assert records[0]["真实先古开局"] is True
    assert result["decision_mode"] == decision_mode
    assert all(row["decision_mode"] == decision_mode for row in records
               if row["类型"] in {"开始", "模型输出", "结束"})
    assert all("decision_mode" not in json.dumps(prompt) for prompt in prompts)
    assert "涅奥" in json.dumps(prompts[0], ensure_ascii=False)
    assert result["map_layout"] == layout
    assert records[0]["map_layout"] == records[-1]["map_layout"] == layout
    assert all(row["map_layout"] == layout for row in records if row["类型"] == "模型输出")
    assert "987654321" not in stream.getvalue()
    assert any(r["类型"] == "战斗执行" for r in records)
    moves = [
        r
        for r in records
        if r["类型"] == "战略执行" and r["选择"].get("说明", "").startswith("前往 ")
    ]
    assert moves and all("动作" in r["选择"] for r in moves)
    for forbidden in (
        "rng_counters",
        "combat_search",
        "stable_idx",
        '"seed"',
        "hidden_info",
        "NEOWS_TORMENT",
    ):
        assert forbidden not in stream.getvalue()


@pytest.mark.parametrize(
    "limits,status",
    [({"max_steps": 1}, "max_steps"), ({"max_requests": 1}, "max_requests")],
)
def test_limits_distinguished_from_terminal(limits, status):
    result = run_game(
        SpireEnv().reset(0),
        mock_reply,
        io.StringIO(),
        sims=5,
        boss_sims=5,
        auto_single_action=False,
        **limits,
    )
    assert result["status"] == status and not result["over"]


def test_unexpected_exception_is_not_a_death_or_model_success():
    def broken(prompt):
        raise RuntimeError("private-secret")

    stream = io.StringIO()
    result = run_game(SpireEnv().reset(0), broken, stream, sims=5, boss_sims=5)
    assert result["status"] == "error" and not result["over"]
    assert "private-secret" not in stream.getvalue()
    assert _records(stream)[-2]["错误类别"] == "RuntimeError"


def test_nonhonest_search_environment_rejected(monkeypatch):
    monkeypatch.setenv("STS2_RUNAI_HONEST", "0")
    with pytest.raises(ValueError, match="诚实"):
        run_game(SpireEnv().reset(0), mock_reply, io.StringIO())


def test_skipped_neow_fixture_rejected():
    with pytest.raises(ValueError, match="先古"):
        run_game(SpireEnv().reset(0, neow_start=False), mock_reply, io.StringIO())


@pytest.mark.parametrize("flags,decision_mode", [([], "agent"), (["--decision-mode", "parity"], "parity")])
def test_mock_cli_never_constructs_real_client(tmp_path, monkeypatch, capsys, flags, decision_mode):
    def forbidden(**kwargs):
        pytest.fail("mock模式不得构造真实客户端")

    monkeypatch.setattr("eval.run_game.OpenAIClient", forbidden)
    path = tmp_path / "run.jsonl"
    assert (
        main(
            [
                "--mode",
                "mock",
                "--log",
                str(path),
                "--sims",
                "20",
                "--boss-sims",
                "20",
                "--no-auto-single-action",
                *flags,
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["decision_mode"] == decision_mode
    assert result["over"] and result["requests"] > 0
    assert path.exists()


@pytest.mark.parametrize("mode", ["independent", "conversation"])
@pytest.mark.parametrize("layout", ["full", "brief"])
def test_layout_survives_repair_in_both_input_modes(monkeypatch, mode, layout):
    env = _sequence_env(monkeypatch, [2])
    stream = io.StringIO()
    result = run_game(
        env, _script(["bad", '{"动作":2}']), stream,
        input_mode=mode, map_layout=layout, sims=1, boss_sims=1,
    )
    assert result["status"] == "victory"
    assert result["requests"] == 2 and result["invalid_outputs"] == 1
    rows = [row for row in _records(stream) if row["类型"] == "模型输出"]
    assert [row["map_layout"] for row in rows] == [layout, layout]
    assert [row["input_mode"] for row in rows] == [mode, mode]
    assert "上次输出不合法" in rows[1]["输入"]
    assert rows[1]["公开局面"] == rows[0]["公开局面"]


def test_invalid_layout_rejected_before_execution():
    with pytest.raises(ValueError, match="map_layout"):
        run_game(SpireEnv().reset(0), mock_reply, io.StringIO(), map_layout="other")


@pytest.mark.parametrize("endpoint", [None, "https://api.example/v1"])
@pytest.mark.parametrize("mode", ["independent", "conversation"])
def test_endpoint_is_sticky_through_repair_and_only_in_metadata(monkeypatch, endpoint, mode):
    env = _sequence_env(monkeypatch, [2, 2])
    stream = io.StringIO()
    result = run_game(
        env, _script(["bad", '{"动作":2}', '{"动作":1}']), stream,
        endpoint=endpoint, input_mode=mode, sims=1, boss_sims=1,
    )
    assert result["status"] == "victory" and result["requests"] == 3
    assert result["endpoint"] == endpoint
    rows = _records(stream)
    relevant = [row for row in rows if row["类型"] in {"开始", "模型输出", "结束"}]
    assert len(relevant) == 5
    assert all(row["endpoint"] == endpoint for row in relevant)
    for row in relevant:
        if row["类型"] == "模型输出" and endpoint:
            assert endpoint not in json.dumps(
                [row["输入"], row["messages"], row["公开局面"]], ensure_ascii=False
            )


def test_transport_error_keeps_selected_endpoint_in_request_metadata(monkeypatch):
    env, stream = _sequence_env(monkeypatch, [2]), io.StringIO()
    model_step(
        env, prepare_actions(env), _script([ModelCallError("Timeout", 1)]), stream,
        step=1, request_budget=2, endpoint="https://api.example/v1",
    )
    assert _records(stream)[0]["endpoint"] == "https://api.example/v1"


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([], "https://env.example/v1"),
        (["--base-url", "https://single.example/v1"], "https://single.example/v1"),
        (["--base-url", "https://first.example/v1,https://second.example/v1",
          "--base-url", "https://third.example/v1"], "https://first.example/v1"),
    ],
)
def test_single_game_cli_selects_first_address_once_and_defaults_to_300(
    tmp_path, monkeypatch, flags, expected
):
    configs, games = [], []

    class Client:
        def __init__(self, **kwargs):
            configs.append(kwargs)

        def close(self):
            pass

    def fake_run(env, call, stream, **kwargs):
        games.append(kwargs)
        return {"status": "victory", "transport_errors": 0}

    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example/v1")
    monkeypatch.setattr(SpireEnv, "reset", lambda self, *args, **kwargs: self)
    monkeypatch.setattr("eval.run_game.OpenAIClient", Client)
    monkeypatch.setattr("eval.run_game.run_game", fake_run)
    assert main([
        "--mode", "api", "--seed", "17", "--model", "mock-model",
        "--api-key", "unused", "--log", str(tmp_path / "game.jsonl"), *flags,
    ]) == 0
    assert len(configs) == len(games) == 1
    assert configs[0]["base_url"] == games[0]["endpoint"] == expected
    assert configs[0]["timeout"] == 300


@pytest.mark.parametrize("decision_mode", ["agent", "parity"])
@pytest.mark.parametrize("transport", [False, True])
def test_decision_mode_is_metadata_only_in_repairs_and_failed_requests(decision_mode, transport):
    env, stream = SpireEnv().reset(0, mode=decision_mode), io.StringIO()
    assert env.rm is not None and env.rm.mode == decision_mode
    outputs = [ModelCallError("Timeout", 1)] if transport else ["bad", '{"动作":1}']
    counts = model_step(
        env, prepare_actions(env), _script(outputs), stream, step=1, request_budget=2
    )
    rows = [row for row in _records(stream) if row["类型"] in {"模型输出", "请求失败"}]
    assert len(rows) == (1 if transport else 2)
    assert all(row["decision_mode"] == decision_mode for row in rows)
    assert all("decision_mode" not in json.dumps([row["messages"], row["输入"], row["公开局面"]]) for row in rows)
    assert counts["fallbacks"] == counts["transport_errors"] == int(transport)
    assert counts["invalid_outputs"] == int(not transport)


@pytest.mark.parametrize("screen,prefix", [("upgrade", "升级牌"), ("smith", "锻造牌")])
def test_custom_mock_can_prefer_card_choices_without_changing_global_policy(screen, prefix):
    """局部回调示例：只偏好当前选牌屏；地图与篝火主菜单仍沿用mock_reply。"""
    env = finish_neow(SpireEnv().reset(0, mode="agent"))
    assert env.rm is not None
    if screen == "upgrade":
        env.rm.debug_queue_deck_upgrades(1)
    else:
        env.rm.debug_enter_rest_site()
        env.step({"action": "rest_option", "idx": 1})
    menu, stream = prepare_actions(env), io.StringIO()
    assert any(label.startswith(prefix) for label in menu.labels)

    def prefer_card(request):
        user = request if isinstance(request, str) else request[-1]["content"]
        payload = yaml.safe_load(user.split("\n", 1)[1])
        targets = payload["公开局面"].get("当前决策", {}).get("目标牌组", [])
        preferred = targets[0] if targets else None
        if preferred is None:
            return mock_reply(request)
        return ModelReply(json.dumps({"理由": "选择当前待升级的牌", "动作": preferred["动作"]}, ensure_ascii=False))

    counts = model_step(env, menu, prefer_card, stream, step=1, request_budget=2)
    assert counts == {"requests": 1, "invalid_outputs": 0, "transport_errors": 0, "fallbacks": 0}
    assert _records(stream)[-1]["选择"]["说明"].startswith(prefix)
    assert not any(a["action"] in {"upgrade_deck_card", "smith_card"} for a in env.legal_actions())
