"""独立机制请求的离线回归：所有 subprocess 调用均 mock，不访问模型。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from datagen.knowledge import mechanism_rpc as rpc

MESSAGES = [
    {"role": "system", "content": "只返回 JSON。\n保留本系统说明。"},
    {"role": "user", "content": "解释机制，保留 Unicode：\u2028\u2029。"},
]
USAGE = {"input": 31, "output": 17, "cacheRead": 5, "cacheWrite": 0, "totalTokens": 53}
COST = {
    "input": 0.001,
    "output": 0.002,
    "cacheRead": 0.0001,
    "cacheWrite": 0,
    "total": 0.0031,
}


def assistant(text: str = '{"ok":true}') -> dict[str, Any]:
    return {
        "role": "assistant",
        "model": "gpt-6.1-sol",
        "responseModel": "gpt-6.1-real",
        "provider": "openai-codex",
        "stopReason": "stop",
        "content": [
            {"type": "thinking", "thinking": "内部思考"},
            {"type": "text", "text": text},
        ],
        "usage": {**USAGE, "cost": COST, "reasoning": 12},
    }


def events(
    message: dict[str, Any] | None = None, session_id: str = "session-unique"
) -> list[dict[str, Any]]:
    message = assistant() if message is None else message
    return [
        {"type": "session", "id": session_id, "version": 3},
        {"type": "agent_start"},
        {"type": "turn_start"},
        {
            "type": "message_start",
            "message": {"role": "user", "content": MESSAGES[1]["content"]},
        },
        {
            "type": "message_end",
            "message": {"role": "user", "content": MESSAGES[1]["content"]},
        },
        {
            "type": "message_start",
            "message": {"role": "assistant", "content": [], "stopReason": "pending"},
        },
        {
            "type": "message_update",
            "usage": {**USAGE, "output": 1},
            "assistantMessageEvent": {
                "type": "text_delta",
                "delta": "部分文本",
                "contentIndex": 0,
            },
        },
        {"type": "message_end", "message": message},
        {"type": "turn_end", "message": message, "toolResults": []},
        {"type": "agent_end", "messages": [message], "willRetry": False},
        {"type": "agent_settled", "aborted": False},
    ]


def jsonl(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


@pytest.fixture
def cli(monkeypatch, tmp_path):
    source = tmp_path / "original-agent"
    source.mkdir()
    (source / "auth.json").write_text(
        json.dumps(
            {
                "openai-codex": {
                    "access": "saved-access-secret",
                    "refresh": "saved-refresh-secret",
                }
            }
        )
    )
    (source / "models-store.json").write_text("{}")
    (source / "APPEND_SYSTEM.md").write_text("不得继承的全局说明")
    (source / "settings.json").write_text(
        '{"retry":{"enabled":true},"cacheWarming":"idle"}'
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(source))
    monkeypatch.setenv("PI_PROVIDER", "openai-codex")
    monkeypatch.setenv("PI_MODEL", "gpt-6.1-sol")
    monkeypatch.setenv("PI_SESSION_ID", "parent-session")
    monkeypatch.setenv("PI_SESSION_FILE", "/parent/session.jsonl")
    monkeypatch.setenv("PI_CODING_AGENT_SESSION_DIR", "/parent/sessions")
    monkeypatch.setenv("OPENAI_API_KEY", 'synthetic-test-key')
    mock = Mock()

    def invoke(command, **kwargs):
        session_id = command[command.index("--session-id") + 1]
        session_dir = Path(command[command.index("--session-dir") + 1])
        (session_dir / "session.jsonl").write_text(
            jsonl(
                [
                    {"type": "session", "id": session_id},
                    {"type": "message", "message": assistant()},
                ]
            )
        )
        return subprocess.CompletedProcess(
            command, 0, jsonl(events(session_id=session_id)), ""
        )

    mock.side_effect = invoke
    monkeypatch.setattr(rpc.subprocess, "run", mock)
    return mock


def test_success_artifacts_and_isolation(cli, tmp_path):
    invoke = cli.side_effect

    def inspect(command, **kwargs):
        assert command[:4] == ["pi", "--print", "--mode", "json"]
        for flag in (
            "--no-tools",
            "--no-extensions",
            "--no-mcp",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--no-approve",
        ):
            assert flag in command
        assert not any(
            flag in command
            for flag in ("--continue", "--resume", "--session", "--api-key")
        )
        assert command[command.index("--provider") + 1] == "openai-codex"
        assert command[command.index("--model") + 1] == "gpt-6.1-sol"
        assert command[command.index("--thinking") + 1] == "high"
        system_file = Path(command[command.index("--system-prompt") + 1])
        assert system_file.read_text() == MESSAGES[0]["content"]
        assert kwargs["input"] == MESSAGES[1]["content"]
        assert kwargs["capture_output"] is True
        assert kwargs["timeout"] == rpc.TIMEOUT_SECONDS
        env = kwargs["env"]
        assert "PI_SESSION_ID" not in env
        assert "PI_SESSION_FILE" not in env
        assert "PI_CODING_AGENT_SESSION_DIR" not in env
        assert env["PI_OFFLINE"] == "1"
        agent = Path(env["PI_CODING_AGENT_DIR"])
        assert agent.parent == kwargs["cwd"]
        assert not (agent / "APPEND_SYSTEM.md").exists()
        assert (agent / "auth.json").is_symlink()
        assert (agent / "models-store.json").is_symlink()
        settings = json.loads((agent / "settings.json").read_text())
        assert settings["retry"] == {
            "enabled": False,
            "maxRetries": 0,
            "provider": {"maxRetries": 0},
        }
        assert settings["compaction"]["enabled"] is False
        assert settings["cacheWarming"] == "off"
        return invoke(command, **kwargs)

    cli.side_effect = inspect
    result = rpc.run_request(MESSAGES, tmp_path / "requests", "one")
    assert result["status"] == "success"
    assert result["response"] == {"ok": True}
    assert result["text"] == '{"ok":true}'
    assert result["usage"] == USAGE
    assert result["cost"] == COST
    assert result["usage_details"][0]["reasoning"] == 12
    assert result["model"] == "gpt-6.1-real"
    assert result["duration_seconds"] >= 0
    assert result["session_id"] != "parent-session"
    assert result["config"]["requested_max_tokens"] == 16384
    assert result["config"]["hard_max_tokens"] is None
    assert result["config"]["hard_max_tokens_configured"] is False
    root = tmp_path / "requests/one"
    for name in (
        "messages.json",
        "cli.jsonl",
        "stderr.txt",
        "session.json",
        "response.txt",
        "response.json",
        "one.receipt.json",
        "started.json",
    ):
        assert (root / name).is_file()
    assert json.loads((root / "messages.json").read_text()) == MESSAGES
    assert json.loads((root / "one.receipt.json").read_text()) == result
    assert result["session"]["files"]
    assert not (root / "auth.json").exists()


def test_receipt_is_reused_without_subprocess(cli, tmp_path):
    first = rpc.run_request(MESSAGES, tmp_path, "cached")
    assert rpc.run_request(MESSAGES, tmp_path, "cached") == first
    assert cli.call_count == 1


def test_started_without_receipt_never_resends(cli, tmp_path):
    root = tmp_path / "incomplete"
    root.mkdir()
    (root / "started.json").write_text('{"session_id":"previous-session"}')
    result = rpc.run_request(MESSAGES, tmp_path, "incomplete")
    assert result["status"] == "failed"
    assert result["session_id"] == "previous-session"
    assert result["errors"] == ["started_without_receipt_do_not_resend"]
    assert result["usage"]["totalTokens"] is None
    assert not (root / "incomplete.receipt.json").exists()
    cli.assert_not_called()


def test_fresh_sessions(cli, tmp_path):
    first = rpc.run_request(MESSAGES, tmp_path, "a", thinking="low")
    second = rpc.run_request(MESSAGES, tmp_path, "b")
    assert first["session_id"] != second["session_id"]
    assert first["session"]["session_dir"] != second["session"]["session_dir"]
    assert first["config"]["thinking"] == "low"
    assert cli.call_count == 2


@pytest.mark.parametrize(
    "messages",
    [
        [],
        MESSAGES[:1],
        MESSAGES[::-1],
        MESSAGES + [MESSAGES[1]],
        [{"role": "system", "content": ""}, MESSAGES[1]],
        [{"role": "system", "content": "s", "extra": "no"}, MESSAGES[1]],
        [{"role": "system", "content": []}, MESSAGES[1]],
    ],
)
def test_invalid_messages_do_not_call(cli, tmp_path, messages):
    with pytest.raises(ValueError):
        rpc.run_request(messages, tmp_path, "invalid")
    cli.assert_not_called()
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize(
    "request_id", ["../escape", "/absolute", ".", "..", "", "a/b", "a\\b"]
)
def test_unsafe_id(cli, tmp_path, request_id):
    with pytest.raises(ValueError):
        rpc.run_request(MESSAGES, tmp_path, request_id)
    cli.assert_not_called()


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"ok":true}\n```',
        ' \r\n```JSON\r\n{"ok":true}\r\n```\r\n ',
        '```\n{"ok":true}\n```',
        '{"value":"甲\u2028乙\u2029丙"}',
    ],
)
def test_lossless_json_fence_and_unicode(cli, tmp_path, text):
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess(
        [], 0, jsonl(events(assistant(text))), ""
    )
    result = rpc.run_request(MESSAGES, tmp_path, "fenced")
    assert result["status"] == "success"
    assert result["text"] == text
    assert (tmp_path / "fenced/response.txt").read_bytes().decode("utf-8") == text
    assert isinstance(result["response"], dict)


@pytest.mark.parametrize(
    "text",
    [
        '说明\n```json\n{"ok":true}\n```',
        '```json\n{"ok":true}\n```\n尾注',
        '{"ok":true} 尾注',
        "[]",
        "null",
        '{"x":NaN}',
        '{"x":Infinity}',
    ],
)
def test_invalid_response_preserves_usage_and_failure_receipt(cli, tmp_path, text):
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess(
        [], 0, jsonl(events(assistant(text))), ""
    )
    result = rpc.run_request(MESSAGES, tmp_path, "bad-json")
    assert result["status"] == "failed"
    assert "invalid_response_json_object" in result["errors"]
    assert result["text"] == text
    assert result["usage"] == USAGE
    assert rpc.run_request(MESSAGES, tmp_path, "bad-json") == result
    cli.assert_called_once()


@pytest.mark.parametrize(
    "stop", ["length", "toolUse", "error", "aborted", "pending", "deferred"]
)
def test_abnormal_stop(cli, tmp_path, stop):
    message = assistant()
    message["stopReason"] = stop
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess([], 0, jsonl(events(message)), "")
    result = rpc.run_request(MESSAGES, tmp_path, "stop")
    assert result["status"] == "failed"
    assert "abnormal_stop" in result["errors"]
    assert result["usage"] == USAGE


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "toolCall", "name": "bash"},
        {"type": "toolcall_start"},
        {"toolCalls": [{"name": "bash"}]},
        {"type": "tool_execution_start"},
        {"role": "toolResult"},
    ],
)
def test_any_tool_call_fails(cli, tmp_path, tool):
    records = events()
    records.insert(-1, tool)
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess([], 0, jsonl(records), "")
    result = rpc.run_request(MESSAGES, tmp_path, "tool")
    assert result["status"] == "failed"
    assert "tool_call_forbidden" in result["errors"]
    assert result["usage"] == USAGE


def test_multiple_assistants_sum_usage_once_each(cli, tmp_path):
    records = events()
    records[8:8] = [
        {"type": "message_start", "message": {"role": "assistant"}},
        {"type": "message_end", "message": assistant()},
    ]
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess([], 0, jsonl(records), "")
    result = rpc.run_request(MESSAGES, tmp_path, "multi")
    assert result["status"] == "failed"
    assert "assistant_count" in result["errors"]
    assert result["usage"] == {key: value * 2 for key, value in USAGE.items()}
    assert result["cost"]["total"] == COST["total"] * 2


@pytest.mark.parametrize(
    "event",
    [
        {"type": "auto_retry_start"},
        {"type": "compaction_start"},
        {"type": "summarization_retry_attempt_start"},
    ],
)
def test_retry_or_compaction_evidence_fails(cli, tmp_path, event):
    records = events()
    records.insert(-1, event)
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess([], 0, jsonl(records), "")
    result = rpc.run_request(MESSAGES, tmp_path, "auto")
    assert "automatic_work_forbidden" in result["errors"]
    assert result["status"] == "failed"
    cli.assert_called_once()


@pytest.mark.parametrize(
    "modify",
    [
        lambda e: e[:-1],
        lambda e: [x for x in e if x["type"] != "message_end"],
        lambda e: e[1:],
        lambda e: [x for x in e if x["type"] != "message_start"],
        lambda e: [x for x in e if x["type"] != "turn_start"],
        lambda e: e + [{"type": "turn_start"}],
        lambda e: e + [{"type": "message_end", "message": {"role": "user"}}],
    ],
)
def test_incomplete_stream_fails(cli, tmp_path, modify):
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess([], 0, jsonl(modify(events())), "")
    result = rpc.run_request(MESSAGES, tmp_path, "incomplete-stream")
    assert result["status"] == "failed"
    assert (tmp_path / "incomplete-stream/incomplete-stream.receipt.json").exists()


def test_partial_timeout_keeps_last_real_usage(cli, tmp_path):
    raw = jsonl(events()[:7]).encode()
    cli.side_effect = subprocess.TimeoutExpired(
        ["pi"], 1, output=raw, stderr=b"timeout"
    )
    result = rpc.run_request(MESSAGES, tmp_path, "timeout")
    assert result["status"] == "failed"
    assert "timeout_no_retry" in result["errors"]
    assert result["usage"] == {**USAGE, "output": 1}
    assert result["text"] == "部分文本"
    cli.assert_called_once()


def test_nonzero_and_malformed_jsonl_keep_usage(cli, tmp_path):
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess(
        [], 2, jsonl(events()) + "broken\n", "diagnostic"
    )
    result = rpc.run_request(MESSAGES, tmp_path, "exit")
    assert {"cli_exit_not_zero", "malformed_jsonl"} <= set(result["errors"])
    assert result["usage"] == USAGE
    assert (tmp_path / "exit/stderr.txt").read_text() == "diagnostic"
    assert result["status"] == "failed"


def test_missing_usage_is_unknown_not_zero(cli, tmp_path):
    message = assistant()
    del message["usage"]
    records = [event for event in events(message) if event["type"] != "message_update"]
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess([], 0, jsonl(records), "")
    result = rpc.run_request(MESSAGES, tmp_path, "missing")
    assert result["usage"] == dict.fromkeys(rpc.USAGE_KEYS)
    assert "missing_usage" in result["errors"]
    assert result["status"] == "failed"


def test_missing_model_is_not_success(cli, tmp_path):
    message = assistant()
    del message["model"]
    del message["responseModel"]
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess([], 0, jsonl(events(message)), "")
    result = rpc.run_request(MESSAGES, tmp_path, "missing-model")
    assert result["status"] == "failed"
    assert "missing_actual_model" in result["errors"]
    assert result["usage"] == USAGE


def test_spawn_failure_is_saved_without_exception_secret(cli, tmp_path):
    cli.side_effect = OSError('synthetic-test-key')
    result = rpc.run_request(MESSAGES, tmp_path, "spawn")
    assert result["status"] == "failed"
    assert "OSError" in result["errors"]
    assert result["usage"]["totalTokens"] is None
    assert "saved-access-secret" not in json.dumps(result)
    assert (tmp_path / "spawn/spawn.receipt.json").exists()


def test_stderr_and_raw_error_secrets_are_redacted(cli, tmp_path):
    records = events()
    records.insert(-1, {"type": "diagnostic", "error": "saved-access-secret"})
    cli.side_effect = None
    cli.return_value = subprocess.CompletedProcess(
        [],
        1,
        jsonl(records),
        'synthetic-test-key',
    )
    result = rpc.run_request(MESSAGES, tmp_path, "redacted")
    saved = "\n".join(
        path.read_text()
        for path in (tmp_path / "redacted").rglob("*")
        if path.is_file()
    )
    for secret in (
        "saved-access-secret",
        "saved-refresh-secret",
        'synthetic-test-key',
        "unknown-secret-token",
    ):
        assert secret not in saved
    assert "[REDACTED]" in saved
    assert result["usage"] == USAGE


def test_missing_model_env_does_not_call(cli, tmp_path, monkeypatch):
    monkeypatch.delenv("PI_MODEL")
    result = rpc.run_request(MESSAGES, tmp_path, "no-model")
    assert result["status"] == "failed"
    assert "missing_PI_PROVIDER_or_PI_MODEL" in result["errors"]
    cli.assert_not_called()


def test_cli_summary_omits_response_and_stderr(cli, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        ["mechanism_rpc", "--directory", str(tmp_path), "--request-id", "cli-smoke"],
    )
    assert rpc.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "success"
    assert summary["usage"] == USAGE
    assert "text" not in summary
    assert "response" not in summary
    cli.assert_called_once()
