"""配对批处理只使用mock／本地客户端替身，禁止请求真实服务。"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from eval import run_baseline as baseline
from eval.llm_client import ModelReply, mock_reply


def _terminal(won=False):
    return {
        "status": "victory" if won else "death",
        "over": True,
        "won": won,
        "transport_errors": 0,
    }


@pytest.fixture(autouse=True)
def _local_test_counter(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(
        "eval.token_count.load_token_counter", lambda path: lambda messages: 1
    )


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    value = json.loads(baseline.PROTOCOL.with_name("qwen3_4b_a0_v4.json").read_text())
    value["game"].update(sims=5, boss_sims=5, auto_single_action=False)
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(value))
    monkeypatch.setattr(baseline, "PROTOCOL", path)
    return value


def test_v5_layout_protocols_only_differ_in_necessary_identifiers():
    directory = Path(baseline.__file__).parent / "protocols"
    original = json.loads((directory / "qwen3_4b_a0_v4.json").read_text())
    protocols = []
    for layout in ("full", "brief"):
        value = json.loads((directory / f"qwen3_4b_a0_v5_{layout}.json").read_text())
        assert value["name"] == f"qwen3_4b_a0_v5_{layout}"
        assert value["seeds"] == list(range(20))
        assert value["game"]["input_mode"] == "independent"
        assert value["game"]["map_layout"] == layout
        assert {key: val for key, val in value["game"].items() if key != "map_layout"} == original["game"]
        metadata = {"name", "purpose", "game", "revision_note", "interpretation"}
        assert {key: val for key, val in value.items() if key not in metadata} == {
            key: val for key, val in original.items() if key not in metadata
        }
        value.pop("name")
        value.pop("purpose")
        value["game"].pop("map_layout")
        protocols.append(value)
    assert protocols[0] == protocols[1]
    assert baseline.PROTOCOL.name == "qwen3_4b_a0_v7_full.json"


@pytest.mark.parametrize("layout", ["full", "brief"])
@pytest.mark.parametrize("mode", ["independent", "conversation"])
def test_run_pair_passes_v5_layout_for_both_input_modes(tmp_path, monkeypatch, layout, mode):
    path = Path(baseline.__file__).parent / "protocols" / f"qwen3_4b_a0_v5_{layout}.json"
    protocol = json.loads(path.read_text())
    protocol["game"]["input_mode"] = mode
    seen = []

    def fake_run(env, call, stream, **game):
        seen.append(game)
        return {**_terminal(), "map_layout": game["map_layout"]}

    monkeypatch.setattr(baseline, "run_game", fake_run)
    monkeypatch.setattr(baseline, "reference", lambda env, protocol, path: _terminal())
    result = baseline.run_pair((0, protocol, {"output": str(tmp_path), "mode": "mock"}))
    assert seen[0]["map_layout"] == result["model"]["map_layout"] == layout
    assert seen[0]["input_mode"] == mode


def test_v4_protocol_registered_before_evaluation_is_unchanged():
    protocol = json.loads(baseline.PROTOCOL.with_name("qwen3_4b_a0_v4.json").read_text())
    assert protocol["seeds"] == list(range(20))
    assert (
        protocol["character"],
        protocol["ascension"],
        protocol["game_version"],
        protocol["neow_start"],
    ) == ("Ironclad", 0, "v0.111.0", True)
    assert protocol["game"] == {
        "max_steps": 10000,
        "max_requests": 1000,
        "sims": 1000,
        "boss_sims": 4000,
        "auto_single_action": True,
        "input_mode": "independent",
        "stable_order": True,
        "stable_map": True,
        "context_budget_tokens": 16384,
        "server_max_model_len": 16384,
        "max_output_tokens": 512,
        "tokenizer_path": "models/Qwen3-4B-Instruct-2507",
    }
    assert protocol["client"] == {"max_tokens": 512, "timeout": 120}
    assert (
        protocol["model"]["trained"] is False
        and protocol["model"]["dtype"] == "bfloat16"
    )
    assert "禁止进入SFT" in protocol["purpose"]
    assert "Teacher仅负责非战斗PPO战略" in protocol["reference"]
    assert "CombatTeacher(seed=0, sims=1000, boss_sims=4000)" in protocol["reference"]
    assert "HeuristicPolicy fallback" in protocol["reference"]
    assert protocol["name"] == "qwen3_4b_a0_v4"
    previous = json.loads(
        baseline.PROTOCOL.with_name("qwen3_4b_a0_v2.json").read_text()
    )
    assert "auto_single_action" not in previous["game"]
    assert {k: protocol["game"][k] for k in previous["game"]} == previous["game"]
    assert all(
        protocol[key] == previous[key]
        for key in previous
        if key not in {"name", "game", "revision_note", "interpretation"}
    )
    assert "模型行复用v1原始结果" in previous["revision_note"]
    original = json.loads(
        baseline.PROTOCOL.with_name("qwen3_4b_a0_v1.json").read_text()
    )
    assert (
        original["reference"] == "PPO战略+诚实MCTS战斗；相同游戏种子，老师初始化seed=0"
    )
    unchanged = set(original) - {"name", "reference"}
    assert all(previous[key] == original[key] for key in unchanged)
    assert "独立请求采用稳定字段顺序与稳定公开地图" in protocol["revision_note"]


@pytest.mark.parametrize("auto", [False, True])
def test_reference_routes_only_strategy_to_ppo_and_combat_to_shared_teacher(
    tmp_path, protocol, monkeypatch, auto
):
    protocol["game"]["auto_single_action"] = auto
    calls, constructors = [], {}
    phases = ["event", "combat", "map_choice", "combat"]

    class Environment:
        mode = "parity"
        index = 0
        floor = 0
        won = True

        @property
        def phase(self):
            return phases[self.index]

        @property
        def is_over(self):
            return self.index == len(phases)

        @property
        def in_combat(self):
            return self.phase == "combat"

    class Strategy:
        def __init__(self, **kwargs):
            constructors["strategy"] = kwargs

        def step(self, env):
            assert not env.in_combat
            calls.append(("PPO", env.phase))
            env.index += 1
            return {"action": {}}

    class Combat:
        def __init__(self, **kwargs):
            constructors["combat"] = kwargs

        def step(self, env):
            assert env.in_combat
            calls.append(("CombatTeacher", env.phase))
            env.index += 1
            return {"action": {}}

    monkeypatch.setattr(baseline, "Teacher", Strategy)
    monkeypatch.setattr(baseline, "CombatTeacher", Combat)
    env: Any = Environment()
    path = tmp_path / "teacher.jsonl"
    result = baseline.reference(env, protocol, path)
    assert result["status"] == "victory" and result["steps"] == 4
    assert result["floor"] == env.floor
    assert calls == [
        ("PPO", "event"),
        ("CombatTeacher", "combat"),
        ("PPO", "map_choice"),
        ("CombatTeacher", "combat"),
    ]
    assert constructors["combat"] == {
        "seed": 0,
        "sims": protocol["game"]["sims"],
        "boss_sims": protocol["game"]["boss_sims"],
    }
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["类型"] == "开始" and rows[-1]["类型"] == "结束"
    assert all(row["decision_mode"] == "parity" for row in rows)
    assert [row["执行者"] for row in rows if row["类型"] == "老师执行"] == [
        "PPO战略",
        "诚实CombatTeacher",
        "PPO战略",
        "诚实CombatTeacher",
    ]
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        baseline.reference(env, protocol, path)
    assert path.read_bytes() == before


def test_reference_only_entry_rejects_nonhonest_mode(tmp_path, protocol, monkeypatch):
    monkeypatch.setenv("STS2_RUNAI_HONEST", "0")
    with pytest.raises(ValueError, match="beliefdraw"):
        baseline.reference(
            baseline.SpireEnv().reset(0), protocol, tmp_path / "teacher.jsonl"
        )


def test_reference_diagnostic_clairvoyant_requires_explicit_env(tmp_path, protocol, monkeypatch):
    monkeypatch.delenv("STS2_RUNAI_HONEST", raising=False)
    with pytest.raises(ValueError, match="STS2_RUNAI_HONEST=0"):
        baseline.reference(baseline.SpireEnv().reset(0), protocol, tmp_path / "a.jsonl",
                           diagnostic_clairvoyant=True)


def test_reference_on_step_hook_and_diagnostic_label(tmp_path, protocol, monkeypatch):
    phases = ["event", "combat"]

    class Environment:
        mode, index, floor, won = "agent", 0, 0, False

        @property
        def phase(self):
            return phases[self.index]

        @property
        def is_over(self):
            return self.index == len(phases)

        @property
        def in_combat(self):
            return self.phase == "combat"

    class Agent:
        def __init__(self, **kwargs):
            pass

        def step(self, env):
            env.index += 1
            return {"action": {}}

    monkeypatch.setattr(baseline, "Teacher", Agent)
    monkeypatch.setattr(baseline, "CombatTeacher", Agent)
    monkeypatch.setenv("STS2_RUNAI_HONEST", "0")
    seen = []
    path = tmp_path / "teacher.jsonl"
    result = baseline.reference(Environment(), protocol, path, diagnostic_clairvoyant=True,
                                on_step=lambda env, phase, actor: seen.append((phase, actor)))
    assert result["steps"] == 2
    assert seen == [("event", "PPO战略"), ("combat", "上帝视角CombatTeacher（诊断）")]


def test_reference_diagnostic_solver_routes_combat_and_is_exclusive(tmp_path, protocol, monkeypatch):
    phases = ["event", "combat"]

    class Environment:
        mode, index, floor, won = "agent", 0, 0, False

        @property
        def phase(self):
            return phases[self.index]

        @property
        def is_over(self):
            return self.index == len(phases)

        @property
        def in_combat(self):
            return self.phase == "combat"

    class Agent:
        def __init__(self, **kwargs):
            self.calls = 0

        def step(self, env):
            self.calls += 1
            env.index += 1
            return {"action": {}}

    class ForbiddenCombatTeacher:
        def __init__(self, **kwargs):
            raise AssertionError("求解器开关下不应构造CombatTeacher")

    monkeypatch.setattr(baseline, "Teacher", Agent)
    monkeypatch.setattr(baseline, "CombatTeacher", ForbiddenCombatTeacher)
    monkeypatch.delenv("STS2_RUNAI_HONEST", raising=False)
    solver_agent = Agent()
    seen = []
    fake: Any = Environment()
    result = baseline.reference(fake, protocol, tmp_path / "s.jsonl", diagnostic_solver=solver_agent,
                                on_step=lambda env, phase, actor: seen.append((phase, actor)))
    assert result["steps"] == 2 and solver_agent.calls == 1
    assert seen == [("event", "PPO战略"), ("combat", "上帝视角整场求解器（诊断）")]
    monkeypatch.setenv("STS2_RUNAI_HONEST", "0")
    with pytest.raises(ValueError, match="不能同时启用"):
        baseline.reference(fake, protocol, tmp_path / "t.jsonl", diagnostic_clairvoyant=True,
                           diagnostic_solver=solver_agent)


def test_usage_only_sums_top_level_tokens_and_counts_repair_errors(tmp_path):
    path = tmp_path / "model.jsonl"
    rows = [
        {
            "类型": "模型输出",
            "尝试": 1,
            "外部响应": {
                "latency_seconds": 2,
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            },
        },
        {"类型": "自动执行", "步": 1, "层数": 1, "说明": "离开当前商店或篝火"},
        {"类型": "非法输出"},
        {
            "类型": "模型输出",
            "尝试": 2,
            "外部响应": {
                "latency_seconds": 3,
                "usage": {"prompt_tokens": 12, "completion_tokens": 2},
            },
        },
        {"类型": "战略执行", "来源": "repaired_model"},
        {"类型": "请求失败", "尝试": 1, "耗时秒": 5},
        {"类型": "战略执行", "来源": "transport_fallback"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    metrics = baseline.log_metrics(path)
    assert metrics["input_tokens"] == 22 and metrics["output_tokens"] == 6
    assert metrics["usage_reported_calls"] == 2
    assert metrics["requests"] == 3 and metrics["transport_errors"] == 1
    assert metrics["auto_steps"] == 1
    assert (
        metrics["invalid_outputs"]
        == metrics["repair_attempts"]
        == metrics["repaired_decisions"]
        == metrics["fallbacks"]
        == 1
    )
    assert metrics["request_latency_seconds"] == 10
    assert metrics["mean_request_latency_seconds"] == pytest.approx(10 / 3)


def test_empty_statistics_are_null_and_failures_not_normal_losses():
    empty = baseline.aggregate([])
    assert empty["model"]["win_rate"] is None
    assert empty["model"]["input_tokens"] is None
    assert empty["model"]["mean_request_latency_seconds"] is None
    pairs = [
        {"model": _terminal(True), "teacher": _terminal()},
        {"model": {"status": "error", "over": False}, "teacher": _terminal(True)},
        {"model": {**_terminal(True), "transport_errors": 1}, "teacher": _terminal()},
    ]
    result = baseline.aggregate(pairs)
    assert result["model"]["win_rate_denominator"] == result["model"]["wins"] == 1
    assert result["model"]["terminal_runs"] == 2 and result["model"]["failed_runs"] == 2
    assert result["paired"] == {
        "denominator": 1,
        "model_only_wins": 1,
        "teacher_only_wins": 0,
    }
    assert "NaN" not in json.dumps(result, allow_nan=False)


def test_single_seed_mock_cli_reaches_both_real_terminals(tmp_path, protocol):
    output = tmp_path / "results"
    assert (
        baseline.main(
            [
                "--mode",
                "mock",
                "--seeds",
                "0",
                "--workers",
                "1",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["preflight_ok"] and not summary["skipped_seeds"]
    assert summary["requested_seeds"] == [0]
    assert summary["protocol"] == {
        **protocol, "game": baseline.effective_game(protocol), "base_urls": [], "workers": 1,
        "decision_mode": "parity", "teacher_decision_mode": "parity",
    }
    assert all(
        baseline.valid(summary["runs"][0][role]) for role in ("model", "teacher")
    )
    model = summary["aggregate"]["model"]
    assert model["requests"] > 0 and model["usage_missing_calls"] == model["requests"]
    assert model["input_tokens"] is None and not model["token_totals_complete"]
    assert "模型输出" not in (output / "seed-00" / "teacher.jsonl").read_text()
    assert protocol["interpretation"] in (output / "report.txt").read_text()


def test_api_client_config_key_file_not_written_to_results(
    tmp_path, protocol, monkeypatch, capsys
):
    secret = "do-not-log-this-api-key"
    keyfile = tmp_path / "key"
    keyfile.write_text(secret)
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def __call__(self, prompt):
            reply = mock_reply(prompt)
            return ModelReply(
                reply.content,
                usage={"prompt_tokens": 5, "completion_tokens": 2},
                latency_seconds=0.1,
            )

        def close(self):
            captured["closed"] = True

    monkeypatch.setattr(baseline, "OpenAIClient", FakeClient)
    output = tmp_path / "api-test"
    assert (
        baseline.main(
            [
                "--seeds",
                "0",
                "--output",
                str(output),
                "--key-file",
                str(keyfile),
                "--base-url",
                "http://unused.invalid/v1",
                "--model",
                "qwen-test",
            ]
        )
        == 0
    )
    assert (
        captured["api_key"] == secret
        and captured["timeout"] == 120
        and captured["max_tokens"] == 512
    )
    assert captured["closed"]
    for file in output.rglob("*"):
        if file.is_file():
            assert secret not in file.read_text()
    assert secret not in capsys.readouterr().out
    metrics = json.loads((output / "summary.json").read_text())["aggregate"]["model"]
    assert metrics["input_tokens"] == metrics["requests"] * 5
    assert metrics["output_tokens"] == metrics["requests"] * 2
    assert metrics["token_totals_complete"]


@pytest.mark.parametrize(
    "version,expected", [("v1", False), ("v2", False), ("v3", True), ("v4", True)]
)
def test_run_pair_explicitly_applies_protocol_auto_flag(
    tmp_path, monkeypatch, version, expected
):
    path = Path(baseline.__file__).parent / "protocols" / f"qwen3_4b_a0_{version}.json"
    value = json.loads(path.read_text())
    seen = []

    def fake_run(env, call, stream, **game):
        seen.append(game)
        return {
            **_terminal(),
            "auto_steps": 0,
            "auto_single_action": game["auto_single_action"],
        }

    monkeypatch.setattr(baseline, "run_game", fake_run)
    monkeypatch.setattr(baseline, "reference", lambda env, protocol, path: _terminal())
    pair = baseline.run_pair((0, value, {"output": str(tmp_path), "mode": "mock"}))
    assert seen[0]["auto_single_action"] is expected
    assert pair["model"]["auto_single_action"] is expected
    assert pair["model"]["auto_steps"] == 0
    assert ("auto_single_action" in value["game"]) is (version in {"v3", "v4"})
    assert seen[0]["input_mode"] == "independent"
    assert seen[0]["map_layout"] == "full"
    assert seen[0]["stable_order"] is (version == "v4")
    assert seen[0]["stable_map"] is (version == "v4")
    assert seen[0]["max_output_tokens"] == value["client"]["max_tokens"]


@pytest.mark.parametrize(
    "version,flags,expected",
    [
        ("v1", [], False),
        ("v2", [], False),
        ("v3", [], True),
        ("v1", ["--auto-single-action"], True),
        ("v3", ["--no-auto-single-action"], False),
    ],
)
def test_cli_protocol_override_saves_effective_auto_value(
    tmp_path, monkeypatch, version, flags, expected
):
    source = (
        Path(baseline.__file__).parent / "protocols" / f"qwen3_4b_a0_{version}.json"
    )
    original = source.read_bytes()
    seen = []

    def fake_pair(task):
        seed, protocol, _config = task
        seen.append(protocol["game"]["auto_single_action"])
        return {
            "seed": seed,
            "model": {**_terminal(), "auto_steps": 3},
            "teacher": _terminal(),
        }

    monkeypatch.setattr(baseline, "run_pair", fake_pair)
    output = tmp_path / "override"
    assert (
        baseline.main(
            [
                "--mode",
                "mock",
                "--seeds",
                "0",
                "--protocol",
                str(source),
                "--output",
                str(output),
                *flags,
            ]
        )
        == 0
    )
    saved = json.loads((output / "protocol.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    assert seen == [expected]
    assert saved["protocol"]["game"]["auto_single_action"] is expected
    assert summary["protocol"]["game"]["auto_single_action"] is expected
    assert summary["aggregate"]["model"]["auto_steps"] == 3
    assert source.read_bytes() == original


def test_v4_cli_saves_effective_context_and_layout_options(tmp_path, monkeypatch):
    captured = []

    def fake_pair(task):
        seed, protocol, _config = task
        captured.append(protocol)
        return {"seed": seed, "model": _terminal(), "teacher": _terminal()}

    monkeypatch.setattr(baseline, "run_pair", fake_pair)
    output = tmp_path / "v4"
    assert (
        baseline.main(
            [
                "--mode",
                "mock",
                "--seeds",
                "0",
                "--output",
                str(output),
                "--input-mode",
                "conversation",
                "--map-layout",
                "brief",
                "--no-stable-order",
                "--no-stable-map",
                "--context-budget-tokens",
                "8192",
                "--server-max-model-len",
                "10000",
                "--max-output-tokens",
                "700",
                "--tokenizer-path",
                "models/local",
            ]
        )
        == 0
    )
    saved = json.loads((output / "protocol.json").read_text())["protocol"]
    assert saved == captured[0]
    assert saved["game"]["input_mode"] == "conversation"
    assert saved["game"]["map_layout"] == "brief"
    assert saved["game"]["stable_order"] is saved["game"]["stable_map"] is False
    assert saved["game"]["context_budget_tokens"] == 8192
    assert saved["game"]["server_max_model_len"] == 10000
    assert saved["game"]["max_output_tokens"] == saved["client"]["max_tokens"] == 700
    assert saved["game"]["tokenizer_path"] == "models/local"


def test_preflight_failure_prevents_parallel_or_remaining_calls(
    tmp_path, protocol, monkeypatch
):
    seen = []

    def failed(task):
        seen.append(task[0])
        return {
            "seed": task[0],
            "model": {"status": "max_requests", "over": False},
            "teacher": _terminal(),
        }

    monkeypatch.setattr(baseline, "run_pair", failed)
    output = tmp_path / "failure"
    assert baseline.main(["--mode", "mock", "--output", str(output)]) == 1
    summary = json.loads((output / "summary.json").read_text())
    assert seen == [0] and summary["skipped_seeds"] == list(range(1, 20))
    assert not summary["preflight_ok"]


def test_workers_only_start_after_single_seed_preflight(
    tmp_path, protocol, monkeypatch
):
    events = []

    def fake_pair(task):
        events.append(task[0])
        return {"seed": task[0], "model": _terminal(), "teacher": _terminal()}

    class Pool:
        def __init__(self, **kwargs):
            assert events == [0]
            assert kwargs["max_workers"] == 3

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, fn, task):
            future = Future()
            future.set_result(fn(task))
            return future

    monkeypatch.setattr(baseline, "run_pair", fake_pair)
    monkeypatch.setattr(baseline, "ProcessPoolExecutor", Pool)
    output = tmp_path / "workers"
    assert (
        baseline.main(
            [
                "--mode",
                "mock",
                "--seeds",
                "0-2",
                "--workers",
                "3",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert events == [0, 1, 2]
    summary = json.loads((output / "summary.json").read_text())
    assert [row["seed"] for row in summary["runs"]] == [0, 1, 2]


@pytest.mark.parametrize("seeds", ["", "20", "0,0", "3-1", "0-1-2", "-1", "a"])
def test_invalid_seed_subset_rejected_without_requests(tmp_path, seeds):
    with pytest.raises(SystemExit):
        baseline.main(
            ["--mode", "mock", "--seeds", seeds, "--output", str(tmp_path / "bad")]
        )


def test_v6_protocols_copy_v5_with_only_scheduling_and_timeout_changes():
    directory = Path(baseline.__file__).parent / "protocols"
    normalized = []
    for layout in ("full", "brief"):
        old = json.loads((directory / f"qwen3_4b_a0_v5_{layout}.json").read_text())
        new = json.loads((directory / f"qwen3_4b_a0_v6_{layout}.json").read_text())
        assert new["seeds"] == list(range(20))
        assert new["workers"] == 128 and new["client"]["timeout"] == 300
        assert new["base_urls"] == [
            f"http://127.0.0.1:{port}/v1" for port in (18101, 18110, 18111, 18112, 18113, 18114)
        ]
        assert new["name"] == f"qwen3_4b_a0_v6_{layout}"
        assert new == {
            **old, "name": new["name"], "base_urls": new["base_urls"], "workers": 128,
            "client": {**old["client"], "timeout": 300},
        }
        new.pop("name")
        new.pop("purpose")
        new["game"].pop("map_layout")
        normalized.append(new)
    assert normalized[0] == normalized[1]
    assert baseline.PROTOCOL.name == "qwen3_4b_a0_v7_full.json"


@pytest.mark.parametrize("timeout", [None, 17, 120, 300])
def test_effective_client_preserves_explicit_timeout_without_mutating_protocol(timeout):
    client = {"max_tokens": 512}
    if timeout is not None:
        client["timeout"] = timeout
    protocol = {"client": dict(client)}
    assert baseline.effective_client(protocol) == {
        "max_tokens": 512, "timeout": 60 if timeout is None else timeout
    }
    assert protocol["client"] == client


def test_old_protocol_without_new_fields_keeps_60_second_timeout_and_two_workers(
    tmp_path, protocol, monkeypatch
):
    protocol["client"].pop("timeout")
    source = tmp_path / "old.json"
    source.write_text(json.dumps(protocol))
    seen = []

    def fake_pair(task):
        seen.append(task)
        return {"seed": task[0], "model": _terminal(), "teacher": _terminal()}

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(baseline, "run_pair", fake_pair)
    output = tmp_path / "result"
    assert baseline.main(["--mode", "mock", "--seeds", "0", "--protocol", str(source),
                          "--output", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["workers"] == summary["protocol"]["workers"] == 2
    assert summary["protocol"]["base_urls"] == []
    assert summary["protocol"]["client"]["timeout"] == 60
    assert seen[0][2]["endpoint"] is None
    assert json.loads(source.read_text()) == protocol


@pytest.mark.parametrize("cli_workers,expected", [(None, 128), (1, 1), (128, 128)])
def test_cli_workers_override_v6_or_use_protocol_default(tmp_path, monkeypatch, cli_workers, expected):
    captured = []

    def fake_pair(task):
        captured.append(task)
        return {"seed": task[0], "model": _terminal(), "teacher": _terminal()}

    monkeypatch.setattr(baseline, "run_pair", fake_pair)
    source = Path(baseline.__file__).parent / "protocols/qwen3_4b_a0_v6_full.json"
    output = tmp_path / "workers"
    flags = [] if cli_workers is None else ["--workers", str(cli_workers)]
    assert baseline.main(["--mode", "mock", "--seeds", "0", "--protocol", str(source),
                          "--output", str(output), *flags]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["workers"] == summary["protocol"]["workers"] == expected
    assert captured[0][1]["client"]["timeout"] == 300


def test_workers_129_rejected_before_output_or_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "run_pair", lambda task: pytest.fail("不得开始评测"))
    output = tmp_path / "invalid"
    with pytest.raises(SystemExit):
        baseline.main(["--mode", "mock", "--workers", "129", "--output", str(output)])
    assert not output.exists()


@pytest.mark.parametrize(
    "protocol_urls,flags,expected",
    [
        (None, [], ["https://env.example/v1"]),
        (["https://protocol.example/v1"], [], ["https://protocol.example/v1"]),
        (["https://protocol.example/v1"],
         ["--base-url", "https://a.example/v1, https://b.example/v1",
          "--base-url", "https://c.example/v1"],
         ["https://a.example/v1", "https://b.example/v1", "https://c.example/v1"]),
    ],
)
def test_endpoint_precedence_cli_protocol_environment(
    tmp_path, protocol, monkeypatch, protocol_urls, flags, expected
):
    if protocol_urls is not None:
        protocol["base_urls"] = protocol_urls
    source = tmp_path / "source.json"
    source.write_text(json.dumps(protocol))
    seen = []

    def fake_pair(task):
        seen.append(task[2]["endpoint"])
        return {"seed": task[0], "model": _terminal(), "teacher": _terminal()}

    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example/v1")
    monkeypatch.setattr(baseline, "run_pair", fake_pair)
    output = tmp_path / "priority"
    assert baseline.main(["--mode", "mock", "--seeds", "19,4,16", "--workers", "1",
                          "--protocol", str(source), "--output", str(output), *flags]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["protocol"]["base_urls"] == expected
    assert seen == [expected[i % len(expected)] for i in range(3)]
    assert json.loads((output / "protocol.json").read_text())["protocol"]["base_urls"] == expected


def test_run_pair_constructs_one_sticky_client_and_records_endpoint(tmp_path, protocol, monkeypatch):
    clients, requests, passed = [], [], []
    endpoint = "https://selected.example/v1"

    class Client:
        def __init__(self, **kwargs):
            clients.append(kwargs)

        def __call__(self, prompt):
            requests.append((id(self), prompt))
            return ModelReply('{"动作":1}')

        def close(self):
            passed.append("closed")

    def fake_game(env, call, stream, **kwargs):
        assert kwargs["endpoint"] == endpoint
        call("第一步")
        call("修复")
        return _terminal()

    monkeypatch.setattr(baseline.SpireEnv, "reset", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(baseline, "OpenAIClient", Client)
    monkeypatch.setattr(baseline, "run_game", fake_game)
    monkeypatch.setattr(baseline, "reference", lambda *args: _terminal())
    result = baseline.run_pair((17, protocol, {
        "mode": "api", "output": str(tmp_path), "endpoint": endpoint,
        "base_url": "https://legacy-ignored.example/v1", "model": "mock", "key": "unused",
    }))
    assert len(clients) == 1 and clients[0]["base_url"] == endpoint
    assert len(requests) == 2 and requests[0][0] == requests[1][0]
    assert passed == ["closed"]
    assert result["endpoint"] == result["model"]["endpoint"] == endpoint
    assert result["teacher"]["endpoint"] is None
    saved = json.loads((tmp_path / "seed-17/summary.json").read_text())
    assert saved == result


@pytest.mark.parametrize("seeds", ["1,4,7,10,13,16", "17,14,11,8,5,2,16,13,10,7,4,1,15,12,9,6,3,0"])
def test_round_robin_and_concurrent_endpoint_quotas_include_preflight(
    tmp_path, protocol, monkeypatch, seeds
):
    urls = ["https://a.example/v1", "https://b.example/v1", "https://c.example/v1"]
    assignments, active, peak, inflight, request_peak = {}, Counter(), Counter(), Counter(), Counter()
    lock = threading.Lock()

    def fake_pair(task):
        seed, _protocol, config = task
        url = config["endpoint"]
        with lock:
            assignments[seed] = url
            active[url] += 1
            peak[url] = max(peak[url], active[url])
        for _ in range(3):  # 同一局内请求串行；修复请求也复用url。
            with lock:
                inflight[url] += 1
                request_peak[url] = max(request_peak[url], inflight[url])
            time.sleep(0.015)
            with lock:
                inflight[url] -= 1
        with lock:
            active[url] -= 1
        return {"seed": seed, "endpoint": url,
                "model": {**_terminal(), "endpoint": url}, "teacher": _terminal()}

    class Pool(ThreadPoolExecutor):
        def __init__(self, *, max_workers, mp_context):
            assert len(assignments) == 1  # preflight已结束且不重置分配位置。
            assert not any(active.values())
            assert mp_context.get_start_method() == "spawn"
            super().__init__(max_workers=max_workers)

    monkeypatch.setattr(baseline, "run_pair", fake_pair)
    monkeypatch.setattr(baseline, "ProcessPoolExecutor", Pool)
    output = tmp_path / "balanced"
    assert baseline.main([
        "--mode", "mock", "--seeds", seeds, "--workers", "6", "--output", str(output),
        "--base-url", ",".join(urls),
    ]) == 0
    requested = list(map(int, seeds.split(",")))
    assert [assignments[seed] for seed in requested] == [urls[i % 3] for i in range(len(requested))]
    assert Counter(assignments.values()) == dict.fromkeys(urls, len(requested) // 3)
    assert max(peak.values()) <= 2
    assert max(peak.values()) - min(peak.values()) <= 1
    assert max(request_peak.values()) <= 2
    assert max(request_peak.values()) - min(request_peak.values()) <= 1
    summary = json.loads((output / "summary.json").read_text())
    assert [row["endpoint"] for row in summary["runs"]] == [assignments[seed] for seed in requested]


def _process_mock_pair(task):
    """spawn子进程用的可pickle替身：无环境、模型或网络请求。"""
    seed, _protocol, config = task
    time.sleep(0.15)
    return {"seed": seed, "endpoint": config["endpoint"], "pid": os.getpid(),
            "model": _terminal(), "teacher": _terminal()}


def test_parallel_pairs_spawn_real_processes_with_fixed_task_endpoints(monkeypatch):
    monkeypatch.setattr(baseline, "run_pair", _process_mock_pair)
    tasks = [(seed, {}, {"endpoint": f"mock://endpoint-{index % 3}"})
             for index, seed in enumerate([19, 4, 7, 16, 13, 1])]
    results = baseline.parallel_pairs(tasks, workers=3)
    assert len(results) == 6
    assert all(row["pid"] != os.getpid() for row in results)
    assert len({row["pid"] for row in results}) >= 2
    expected = {seed: config["endpoint"] for seed, _, config in tasks}
    assert {row["seed"]: row["endpoint"] for row in results} == expected


@pytest.mark.parametrize("layout", ["full", "brief"])
def test_v7_reuses_v6_settings_with_explicit_agent_modes(layout):
    directory = Path(baseline.__file__).parent / "protocols"
    old = json.loads((directory / f"qwen3_4b_a0_v6_{layout}.json").read_text())
    new = json.loads((directory / f"qwen3_4b_a0_v7_{layout}.json").read_text())
    assert new["name"] == f"qwen3_4b_a0_v7_{layout}"
    assert new["decision_mode"] == new["teacher_decision_mode"] == "agent"
    assert new["workers"] == 128
    changed = {"name", "decision_mode", "teacher_decision_mode", "revision_note"}
    assert {k: v for k, v in new.items() if k not in changed} == {
        k: v for k, v in old.items() if k not in changed
    }


@pytest.mark.parametrize("model_mode,teacher_mode", [(None, None), ("agent", "parity"), ("parity", "agent"), ("agent", "agent")])
def test_run_pair_builds_separate_real_environments_in_selected_modes(
    tmp_path, protocol, monkeypatch, model_mode, teacher_mode
):
    for key, mode in (("decision_mode", model_mode), ("teacher_decision_mode", teacher_mode)):
        if mode is not None:
            protocol[key] = mode
    seen = []

    def check(env):
        assert env.rm is not None
        assert env.mode == env.rm.mode
        seen.append((env.mode, env.rm))
        return _terminal()

    monkeypatch.setattr(baseline, "run_game", lambda env, *args, **kwargs: check(env))
    monkeypatch.setattr(baseline, "reference", lambda env, *args: check(env))
    pair = baseline.run_pair((0, protocol, {"output": str(tmp_path), "mode": "mock"}))
    assert [row[0] for row in seen] == [model_mode or "parity", teacher_mode or "parity"]
    assert seen[0][1] is not seen[1][1]
    assert pair["decision_mode"] == pair["model"]["decision_mode"] == (model_mode or "parity")
    assert pair["teacher_decision_mode"] == pair["teacher"]["decision_mode"] == (teacher_mode or "parity")


@pytest.mark.parametrize("source_name,flags,expected", [
    ("qwen3_4b_a0_v7_full.json", [], ("agent", "agent")),
    ("qwen3_4b_a0_v6_full.json", [], ("parity", "parity")),
    ("qwen3_4b_a0_v1.json", [], ("parity", "parity")),
    ("qwen3_4b_a0_v7_brief.json", ["--decision-mode", "parity"], ("parity", "agent")),
    ("qwen3_4b_a0_v4.json", ["--teacher-decision-mode", "agent"], ("parity", "agent")),
    ("qwen3_4b_a0_v5_full.json", ["--decision-mode", "agent", "--teacher-decision-mode", "parity"], ("agent", "parity")),
])
def test_cli_saves_effective_decision_modes_without_changing_protocol_sources(
    tmp_path, monkeypatch, source_name, flags, expected
):
    source = baseline.PROTOCOL.with_name(source_name)
    original = source.read_bytes()
    captured = []

    def fake_pair(task):
        captured.append(task[1])
        return {"seed": task[0], "model": _terminal(), "teacher": _terminal()}

    monkeypatch.setattr(baseline, "run_pair", fake_pair)
    output = tmp_path / "modes"
    assert baseline.main(["--mode", "mock", "--seeds", "0", "--workers", "1",
                          "--protocol", str(source), "--output", str(output), *flags]) == 0
    summary = json.loads((output / "summary.json").read_text())
    saved = json.loads((output / "protocol.json").read_text())
    for record in (captured[0], summary, saved, summary["protocol"], saved["protocol"]):
        assert (record["decision_mode"], record["teacher_decision_mode"]) == expected
    assert source.read_bytes() == original


def test_v7_single_seed_mock_reaches_both_agent_terminals(tmp_path):
    protocol = json.loads(baseline.PROTOCOL.read_text())
    protocol["game"].update(sims=5, boss_sims=5)
    pair = baseline.run_pair((0, protocol, {"mode": "mock", "output": str(tmp_path)}))
    for role in ("model", "teacher"):
        assert baseline.valid(pair[role]), pair[role]
        assert pair[role]["decision_mode"] == "agent"
        rows = [json.loads(line) for line in (tmp_path / f"seed-00/{role}.jsonl").read_text().splitlines()]
        assert rows[0]["decision_mode"] == rows[-1]["decision_mode"] == "agent"
    assert pair["model"]["invalid_outputs"] == pair["model"]["fallbacks"] == pair["model"]["transport_errors"] == 0
