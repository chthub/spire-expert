"""从中断房间的原始会话补读已返回计量，不补估未返回请求。"""

import json
from pathlib import Path


def recover(folder):
    folder = Path(folder)
    sessions = list((folder / "sessions").rglob("*.jsonl"))
    messages = []
    incomplete = []
    for path in sessions:
        lines = path.read_text(errors="replace").split("\n")
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                if any(x.strip() for x in lines[index + 1 :]):
                    raise
                incomplete.append(str(path))
                continue
            if entry.get("message"):
                messages.append(entry["message"])
    # 会话文件尚未形成时，RPC日志仍可提供message_end的已返回量。
    if not messages and (folder / "events.jsonl").exists():
        for line in (folder / "events.jsonl").read_text(errors="replace").split("\n"):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "message_end":
                messages.append(e.get("message", {}))
    requests = [
        dict(
            usage=m["usage"],
            stopReason=m.get("stopReason"),
            error=m.get("errorMessage"),
        )
        for m in messages
        if m.get("role") == "assistant" and m.get("usage")
    ]
    invalid = errors = 0
    for m in messages:
        if m.get("role") != "toolResult":
            continue
        text = "\n".join(
            c.get("text", "") for c in m.get("content", []) if isinstance(c, dict)
        )
        if "下一项不合法" in text:
            invalid += 1
        elif m.get("isError"):
            errors += 1
    info = dict(
        sessions=[str(p) for p in sessions],
        requests=requests,
        invalid=invalid,
        tool_errors=errors,
        retries=0,
        ended=False,
        exit=None,
        incomplete_last_lines=incomplete,
        usage_source="raw_session_recovery",
    )
    (folder / "recovered-summary.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2)
    )
    return info
