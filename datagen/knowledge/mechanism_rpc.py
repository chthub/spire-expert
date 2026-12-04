"""通过独立 Pi CLI 请求生成机制 JSON；无工具、无历史、无自动重试。

产物位于 directory/request_id/。<request_id>.receipt.json 是可复用的最终台账；
started.json 独占创建，只有 started 的请求永不自动重发，避免重复计费。
凭据只在临时 agent 目录中引用，绝不复制到产物目录或命令行。
当前 Codex 后端不发送 max_output_tokens，16384 仅记录为预算期望值。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

USAGE_KEYS = ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
TIMEOUT_SECONDS = 900
THINKING_LEVELS = {"off", "minimal", "low", "medium", "high", "xhigh", "max"}


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _secrets(agent_dir: Path) -> set[str]:
    """仅用于本地脱敏，不输出凭据或包含凭据的异常。"""
    values = {
        value
        for key, value in os.environ.items()
        if re.search(r"key|token|secret|password|authorization", key, re.IGNORECASE)
        and len(value) >= 8
    }

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if (
                    re.search(
                        r"key|token|secret|password|authorization|access|refresh",
                        key,
                        re.IGNORECASE,
                    )
                    and isinstance(item, str)
                    and len(item) >= 8
                ):
                    values.add(item)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    for name in ("auth.json", "models.json"):
        try:
            visit(json.loads((agent_dir / name).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return values


def _redact(text: str, secrets: set[str]) -> str:
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
        escaped = json.dumps(secret, ensure_ascii=True)[1:-1]
        text = text.replace(escaped, "[REDACTED]")
    text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[REDACTED]", text)
    return text


def _number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _total(usages: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
    # 缺失数据保持 null，不把未知用量伪装为零。
    return {
        key: sum(u[key] for u in usages)
        if usages and all(_number(u.get(key)) for u in usages)
        else None
        for key in keys
    }


def _events(raw: str) -> tuple[list[dict[str, Any]], bool]:
    events = []
    malformed = False
    # JSONL 仅按 LF 分割；U+2028/U+2029 可以合法出现在 JSON 字符串里。
    for line in raw.split("\n"):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if isinstance(event, dict):
                events.append(event)
            else:
                malformed = True
        except ValueError:
            malformed = True
    return events, malformed


def _tool_call(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("type") in {"toolCall", "tool_use", "tool_call"}:
            return True
        if value.get("role") in {"tool", "toolResult"}:
            return True
        if value.get("toolCalls") or value.get("tool_calls"):
            return True
        if str(value.get("type", "")).startswith(("tool_execution_", "toolcall_")):
            return True
        return any(_tool_call(item) for item in value.values())
    return isinstance(value, list) and any(_tool_call(item) for item in value)


def _inspect(events: list[dict[str, Any]]) -> dict[str, Any]:
    assistants = []
    usages: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    finished = True
    starts = 0
    partial: dict[int, str] = {}
    for event in events:
        message = event.get("message", {})
        if not isinstance(message, dict):
            message = {}
        kind = event.get("type")
        if kind == "message_start" and message.get("role") == "assistant":
            starts += 1
            current = {}
            usages.append(current)
            finished = False
            partial = {}
        elif kind == "message_update":
            if current is None or finished:
                current = {}
                usages.append(current)
                finished = False
            if isinstance(event.get("usage"), dict):
                current.clear()
                current.update(event["usage"])
            delta = event.get("assistantMessageEvent", {})
            if isinstance(delta, dict):
                index = delta.get("contentIndex", 0)
                if isinstance(index, int) and delta.get("type") == "text_delta":
                    partial[index] = partial.get(index, "") + str(
                        delta.get("delta", "")
                    )
                elif isinstance(index, int) and delta.get("type") == "text_end":
                    partial[index] = str(delta.get("content", ""))
        elif kind == "message_end" and message.get("role") == "assistant":
            if current is None or finished:
                current = {}
                usages.append(current)
            if isinstance(message.get("usage"), dict):
                current.clear()
                current.update(message["usage"])
            finished = True
            assistants.append(message)
    last = assistants[-1] if assistants else {}
    content = last.get("content", [])
    text = (
        "".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
        if isinstance(content, list)
        else ""
    )
    if not assistants:
        text = "".join(partial[key] for key in sorted(partial))
    headers = [e for e in events if e.get("type") == "session"]
    settled = [e for e in events if e.get("type") == "agent_settled"]
    ended = [e for e in events if e.get("type") == "agent_end"]
    errors = []
    if len(headers) != 1 or not isinstance(headers[0].get("id"), str):
        errors.append("invalid_session_header")
    if len(assistants) != 1 or starts != 1:
        errors.append("assistant_count")
    if (
        any(
            sum(e.get("type") == kind for e in events) != 1
            for kind in ("agent_start", "turn_start", "turn_end")
        )
        or sum(
            e.get("type") == "message_end"
            and isinstance(e.get("message"), dict)
            and e["message"].get("role") == "user"
            for e in events
        )
        != 1
    ):
        errors.append("not_single_turn")
    model = last.get("responseModel") or last.get("model")
    if not isinstance(model, str) or not model:
        errors.append("missing_actual_model")
    if last.get("stopReason") != "stop":
        errors.append("abnormal_stop")
    if _tool_call(events):
        errors.append("tool_call_forbidden")
    if len(settled) != 1 or settled[0].get("aborted") is not False:
        errors.append("not_settled")
    if len(ended) != 1 or ended[0].get("willRetry") is not False:
        errors.append("invalid_agent_end")
    if any(
        str(e.get("type", "")).startswith(
            ("auto_retry_", "summarization_retry_", "compaction_")
        )
        for e in events
    ):
        errors.append("automatic_work_forbidden")
    usage = _total(usages, USAGE_KEYS)
    if any(value is None for value in usage.values()):
        errors.append("missing_usage")
    return {
        "text": text,
        "usage": usage,
        "usage_details": usages,
        "cost": _total(
            [u.get("cost", {}) for u in usages],
            ("input", "output", "cacheRead", "cacheWrite", "total"),
        ),
        "model": model,
        "provider": last.get("provider"),
        "effective_thinking": last.get("providerThinkingLevel")
        or last.get("thinkingLevel"),
        "session_id": headers[0].get("id") if len(headers) == 1 else None,
        "errors": errors,
    }


def _reject_constant(_value: str) -> Any:
    raise ValueError("非有限 JSON 数值")


def _response(text: str) -> dict[str, Any]:
    body = text.strip()
    fence = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n(.*)\r?\n```", body, re.DOTALL | re.IGNORECASE
    )
    if fence:
        body = fence[1]
    value = json.loads(body, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise TypeError("响应必须是 JSON 对象")
    return value


def run_request(
    messages: list[dict[str, str]],
    directory: Path,
    request_id: str,
    *,
    thinking: str = "high",
) -> dict[str, Any]:
    """每个 request_id 至多启动一次 CLI；失败也返回可计费核算的台账。

    usage 为 Pi 实际报告值；未知字段为 None。cost 为 Pi 报价计算值，
    不等同于供应商账单。硬输出上限未设置，调度器应保守预留预算。
    """
    if (
        not isinstance(messages, list)
        or len(messages) != 2
        or any(
            not isinstance(m, dict)
            or set(m) != {"role", "content"}
            or m.get("role") != role
            or not isinstance(m.get("content"), str)
            or not m["content"].strip()
            for m, role in zip(messages, ("system", "user"))
        )
    ):
        raise ValueError("messages 必须恰好为非空 system、user 两条文本消息")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", request_id):
        raise ValueError("request_id 必须是安全的单段文件名")
    if thinking not in THINKING_LEVELS:
        raise ValueError("不支持的 thinking 等级")
    root = (directory / request_id).resolve()
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / f"{request_id}.receipt.json"
    if receipt_path.exists():
        return json.loads(receipt_path.read_text(encoding="utf-8"))
    session_id = str(uuid.uuid4())
    config = {
        "provider": os.environ.get("PI_PROVIDER"),
        "model": os.environ.get("PI_MODEL"),
        "thinking": thinking,
        "requested_max_tokens": 16384,
        "hard_max_tokens": None,
        "hard_max_tokens_configured": False,
        "output_limit_note": "CLI 无 maxTokens 参数；当前 openai-codex 请求构造不发送 max_output_tokens。未设硬上限。",
        "auto_retry": False,
        "provider_max_retries": 0,
        "auto_compaction": False,
        "cache_warming": "off",
        "tools": [],
        "system_prompt_note": "替换默认 system；Pi 会附加独立工作目录的 cwd 小节，无 AGENTS 或历史。",
        "timeout_seconds": TIMEOUT_SECONDS,
    }
    result: dict[str, Any] = {
        "response": {},
        "text": "",
        "usage": dict.fromkeys(USAGE_KEYS),
        "session_id": session_id,
        "model": None,
        "duration_seconds": 0.0,
        "request_id": request_id,
        "status": "failed",
        "config": config,
        "receipt_path": str(receipt_path),
        "errors": [],
    }
    started = root / "started.json"
    try:
        with started.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "request_id": request_id,
                    "session_id": session_id,
                    "started_at": time.time(),
                    "config": config,
                },
                stream,
                ensure_ascii=False,
            )
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        if receipt_path.exists():
            return json.loads(receipt_path.read_text(encoding="utf-8"))
        result["errors"] = ["started_without_receipt_do_not_resend"]
        # 不伪造已完成 receipt，也不覆盖正在执行的请求的文件。
        try:
            result["session_id"] = json.loads(started.read_text(encoding="utf-8"))[
                "session_id"
            ]
        except (OSError, ValueError, KeyError):
            pass
        return result

    _write_json(root / "messages.json", messages)
    (root / "system.txt").write_text(messages[0]["content"], encoding="utf-8")
    sessions = root / "sessions"
    sessions.mkdir()
    source_agent = (
        Path(os.environ.get("PI_CODING_AGENT_DIR", "~/.pi/agent"))
        .expanduser()
        .resolve()
    )
    secrets = _secrets(source_agent)
    raw = stderr = ""
    returncode = None
    start = time.monotonic()
    try:
        if not config["provider"] or not config["model"]:
            result["errors"].append("missing_PI_PROVIDER_or_PI_MODEL")
        else:
            # 隔离全局 APPEND_SYSTEM、settings、扩展和缓存预热；仅引用认证及模型目录。
            with tempfile.TemporaryDirectory(prefix="mechanism-pi-") as temporary:
                work = Path(temporary)
                agent = work / "agent"
                agent.mkdir()
                for name in ("auth.json", "models.json", "models-store.json"):
                    source = source_agent / name
                    if source.is_file():
                        (agent / name).symlink_to(source)
                _write_json(
                    agent / "settings.json",
                    {
                        "retry": {
                            "enabled": False,
                            "maxRetries": 0,
                            "provider": {"maxRetries": 0},
                        },
                        "compaction": {"enabled": False},
                        "cacheWarming": "off",
                    },
                )
                env = os.environ.copy()
                for key in (
                    "PI_SESSION_ID",
                    "PI_SESSION_FILE",
                    "PI_CODING_AGENT_SESSION_DIR",
                ):
                    env.pop(key, None)
                env.update(
                    {
                        "PI_CODING_AGENT_DIR": str(agent),
                        "PI_OFFLINE": "1",
                        "PI_TELEMETRY": "0",
                        "PI_SKIP_VERSION_CHECK": "1",
                    }
                )
                command = [
                    "pi",
                    "--print",
                    "--mode",
                    "json",
                    "--provider",
                    str(config["provider"]),
                    "--model",
                    str(config["model"]),
                    "--thinking",
                    thinking,
                    "--system-prompt",
                    str(root / "system.txt"),
                    "--no-tools",
                    "--no-extensions",
                    "--no-mcp",
                    "--no-skills",
                    "--no-prompt-templates",
                    "--no-context-files",
                    "--no-approve",
                    "--session-dir",
                    str(sessions),
                    "--session-id",
                    session_id,
                ]
                completed = subprocess.run(
                    command,
                    input=messages[1]["content"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=work,
                    env=env,
                    timeout=TIMEOUT_SECONDS,
                    check=False,
                )
                raw, stderr, returncode = (
                    completed.stdout,
                    completed.stderr,
                    completed.returncode,
                )
    except subprocess.TimeoutExpired as exc:
        raw = (
            exc.stdout.decode("utf-8", "replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode("utf-8", "replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        result["errors"].append("timeout_no_retry")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        # 异常字符串可能含认证头；只记录类型，不输出消息。
        result["errors"].append(type(exc).__name__)
    result["duration_seconds"] = time.monotonic() - start
    secrets.update(_secrets(source_agent))  # OAuth 可能在本次调用中刷新。
    raw, stderr = _redact(raw, secrets), _redact(stderr, secrets)
    (root / "cli.jsonl").write_text(raw, encoding="utf-8")
    (root / "stderr.txt").write_text(stderr, encoding="utf-8")
    events, malformed = _events(raw)
    inspected = _inspect(events)
    result["errors"].extend(inspected.pop("errors"))
    result.update({key: value for key, value in inspected.items() if value is not None})
    result["returncode"] = returncode
    if returncode != 0:
        result["errors"].append("cli_exit_not_zero")
    if malformed:
        result["errors"].append("malformed_jsonl")
    try:
        result["response"] = _response(result["text"])
    except (ValueError, TypeError):
        result["errors"].append("invalid_response_json_object")
    session_files = sorted(sessions.glob("*.jsonl"))
    for path in session_files:
        session_raw = path.read_text(encoding="utf-8")
        sanitized = _redact(session_raw, secrets)
        if sanitized != session_raw:
            path.write_text(sanitized, encoding="utf-8")
    reference = {
        "session_id": result["session_id"],
        "session_dir": str(sessions),
        "files": [str(p) for p in session_files],
    }
    _write_json(root / "session.json", reference)
    result["session"] = reference
    (root / "response.txt").write_text(result["text"], encoding="utf-8")
    _write_json(root / "response.json", result["response"])
    result["status"] = "failed" if result["errors"] else "success"
    _write_json(receipt_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="仅测试一次独立、无工具 Pi JSON 请求；不重试"
    )
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--request-id", default="tiny-json")
    parser.add_argument("--thinking", choices=sorted(THINKING_LEVELS), default="high")
    args = parser.parse_args()
    receipt = run_request(
        [
            {
                "role": "system",
                "content": "只返回一个 JSON 对象，不要解释，不调用工具。",
            },
            {"role": "user", "content": '请精确返回 {"ok":true}。'},
        ],
        args.directory,
        args.request_id,
        thinking=args.thinking,
    )
    # 不打印响应、stderr、命令行或凭据，只打印台账摘要。
    print(
        json.dumps(
            {
                key: receipt[key]
                for key in (
                    "status",
                    "request_id",
                    "model",
                    "usage",
                    "duration_seconds",
                    "receipt_path",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0 if receipt["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
