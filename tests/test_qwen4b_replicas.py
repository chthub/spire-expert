"""所有服务操作均用 mock subprocess，禁止访问真实 llmctl 或 GPU。"""

import ast
import subprocess
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from scripts import qwen4b_replicas as replicas

EXPECTED = (
    "sts2-qwen3-4b-local",
    "sts2-qwen3-4b-local-g0",
    "sts2-qwen3-4b-local-g1",
    "sts2-qwen3-4b-local-g2",
    "sts2-qwen3-4b-local-g3",
    "sts2-qwen3-4b-local-g4",
)
LLMCTL = "local/llmctl"
HEADER = "PROFILE CONTAINER STATE OWNER PORT DETAIL\n"


def status_row(profile: str, state: str = "running", health: str = "200") -> str:
    detail = f"since=2026-11-15T00:00:00 health={health}" if state == "running" else ""
    return f"{profile} {profile} {state} local 127.0.0.1:18101 {detail}\n"


def completed(stdout: str = "", returncode: int = 0, stderr: str = ""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


@pytest.fixture(autouse=True)
def run_mock(monkeypatch):
    fake = Mock(return_value=completed())
    monkeypatch.setattr(replicas.subprocess, "run", fake)
    yield fake
    # 每个测试即使失败也不可能执行真实服务命令；逐次检查调用边界。
    for invocation in fake.call_args_list:
        command = invocation.args[0]
        assert command[0] == LLMCTL
        assert invocation.kwargs == {
            "capture_output": True,
            "text": True,
            "check": False,
        }
        if command[1] == "status":
            assert command == [LLMCTL, "status"]
        else:
            assert command[1] in {"start", "stop"}
            assert len(command) == 3
            assert command[2] in EXPECTED


@pytest.mark.parametrize("action", ["start", "stop"])
def test_default_exactly_six(action, run_mock):
    assert replicas.PROFILES == EXPECTED
    assert replicas.main([action]) == 0
    assert run_mock.call_args_list == [
        call([LLMCTL, action, profile], capture_output=True, text=True, check=False)
        for profile in EXPECTED
    ]


@pytest.mark.parametrize("action", ["start", "stop"])
def test_replicas_only(action, run_mock):
    assert replicas.main([action, "--replicas-only"]) == 0
    assert [c.args[0][2] for c in run_mock.call_args_list] == list(EXPECTED[1:])


def test_explicit_selection_deduplicates(run_mock):
    selected = [EXPECTED[4], EXPECTED[0], EXPECTED[4]]
    assert replicas.main(["stop", "--profiles", *selected]) == 0
    assert [c.args[0][2] for c in run_mock.call_args_list] == selected[:2]


@pytest.mark.parametrize("action", ["start", "stop", "health"])
@pytest.mark.parametrize(
    "profile",
    ["sts2-qwen3-4b-local-g0-r2", "glm53-original", "../other", "unknown"],
)
def test_illegal_profile_rejected_before_any_call(action, profile, run_mock):
    with pytest.raises(SystemExit) as exc:
        replicas.main([action, "--profiles", EXPECTED[0], profile])
    assert exc.value.code == 2
    run_mock.assert_not_called()


@pytest.mark.parametrize(
    "arguments",
    [
        ["start", "--force"],
        ["create"],
        ["recreate"],
        ["health", "--replicas-only", "--profiles", EXPECTED[1]],
    ],
)
def test_unsupported_actions_and_options(arguments, run_mock):
    with pytest.raises(SystemExit) as exc:
        replicas.main(arguments)
    assert exc.value.code == 2
    run_mock.assert_not_called()


def test_health_calls_global_status_once_for_six(run_mock, capsys):
    run_mock.return_value = completed(HEADER + "".join(map(status_row, EXPECTED)))
    assert replicas.main(["health"]) == 0
    run_mock.assert_called_once_with(
        [LLMCTL, "status"], capture_output=True, text=True, check=False
    )
    assert capsys.readouterr().out.splitlines() == [
        f"{profile}: running health=200" for profile in EXPECTED
    ]


@pytest.mark.parametrize(
    "selection,selected",
    [(["--replicas-only"], EXPECTED[1:]), (["--profiles", EXPECTED[2]], EXPECTED[2:3])],
)
def test_health_filters_unselected_and_history(selection, selected, run_mock, capsys):
    unrelated = status_row("glm53-original", health="503")
    rows = "".join(
        status_row(p, "exited" if p not in selected else "running") for p in EXPECTED
    )
    history = "\nGPU (index, util, mem):\n  0, 0, 0\n\nLast actions:\n" + status_row(
        selected[0]
    )
    run_mock.return_value = completed(HEADER + unrelated + rows + history)
    assert replicas.main(["health", *selection]) == 0
    output = capsys.readouterr().out
    assert output.splitlines() == [f"{p}: running health=200" for p in selected]
    assert "glm53" not in output


@pytest.mark.parametrize("state", ["exited", "created", "absent"])
def test_health_not_running_has_distinct_exit_code(state, run_mock):
    run_mock.return_value = completed(HEADER + status_row(EXPECTED[0], state))
    assert replicas.main(["health", "--profiles", EXPECTED[0]]) == 3


@pytest.mark.parametrize(
    "health", ["503", "000", "000000", "200000", "", "200 health=503"]
)
def test_health_failure_even_when_status_exits_zero(health, run_mock):
    run_mock.return_value = completed(HEADER + status_row(EXPECTED[0], health=health))
    assert replicas.main(["health", "--profiles", EXPECTED[0]]) == 1


@pytest.mark.parametrize(
    "body",
    [
        "",
        "GPU (index, util, mem):\n\nLast actions:\n" + status_row(EXPECTED[0]),
        HEADER + status_row(EXPECTED[0]) * 2,
        HEADER + f"{EXPECTED[0]} malformed\n",
        HEADER + status_row(EXPECTED[0], "paused"),
        HEADER + status_row(EXPECTED[0]).replace("health=200", ""),
    ],
)
def test_health_missing_duplicate_or_invalid_state(body, run_mock):
    run_mock.return_value = completed(body)
    assert replicas.main(["health", "--profiles", EXPECTED[0]]) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_health_failure_takes_priority_over_stopped(reverse, run_mock):
    states = ["running", "exited"] if reverse else ["exited", "running"]
    run_mock.return_value = completed(
        HEADER
        + "".join(status_row(p, state, "503") for p, state in zip(EXPECTED, states))
    )
    assert replicas.main(["health", "--profiles", *EXPECTED[:2]]) == 1


def test_status_command_failure_is_not_healthy(run_mock):
    run_mock.return_value = completed(
        HEADER + "".join(map(status_row, EXPECTED)), 7, "失败\n"
    )
    assert replicas.main(["health"]) == 1


@pytest.mark.parametrize("action", ["start", "stop"])
def test_command_failure_continues_and_returns_nonzero(action, run_mock):
    run_mock.side_effect = [completed(returncode=1), *[completed()] * 5]
    assert replicas.main([action]) == 1
    assert run_mock.call_count == 6


@pytest.mark.parametrize("action", ["start", "stop", "health"])
def test_missing_llmctl_is_reported(action, run_mock):
    run_mock.side_effect = FileNotFoundError("假的 llmctl 不存在")
    assert replicas.main([action]) == 1


def test_script_has_only_standard_library_cli_imports():
    source = Path(replicas.__file__).read_text()
    tree = ast.parse(source)
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module)
    assert modules == {"argparse", "re", "subprocess", "sys", "collections.abc"}
    assert "--force" not in source
    assert "docker" not in source
    assert "curl" not in source
