"""本地只读对局聊天浏览器：标准库HTTP服务，不调用模型或修改游戏。"""
from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import yaml

from public_menu import displayed_actions, page_actions

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).parent / "web"
NOTICE = "历史只读；模型负责战略，战斗由MCTS执行。原日志未保存逐张出牌。界面折叠和按钮不会发送给模型。"
SYSTEM_PROMPT = "你是《杀戮尖塔2》的战略决策者。依据本次公开局面选择合法动作，使用简体中文。"


def read_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_info(directory: Path) -> dict[str, Any]:
    summary = directory / "summary.json"
    if summary.is_file():
        result = json.loads(summary.read_text(encoding="utf-8")).get("model", {})
    else:
        rows = read_records(directory / "model.jsonl")
        result = next((r for r in reversed(rows) if r.get("类型") == "结束"), {})
    return {"id": directory.name, "seed": int(directory.name.removeprefix("seed-")),
            **{key: result.get(key) for key in ("status", "steps", "requests", "floor")},
            "auto_steps": result.get("auto_steps", 0)}


def discover(root: Path) -> dict[str, Path]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("日志目录不存在")
    return {directory.name: directory for directory in sorted(root.iterdir())
            if directory.is_dir() and re.fullmatch(r"seed-[0-9]+", directory.name)
            and (directory / "model.jsonl").is_file()
            and (directory / "model.jsonl").resolve().is_relative_to(root)
            and (not (directory / "summary.json").exists()
                 or (directory / "summary.json").resolve().is_relative_to(root))}


def request_context(row: dict[str, Any]) -> dict[str, Any]:
    return {"input": row.get("输入", ""), "messages": row.get("messages", []),
            "input_mode": row.get("input_mode", "independent"),
            **{key: row[key] for key in ("context_reset", "context_reset_reason", "conversation_segment") if key in row}}


def input_payload(text: str) -> dict[str, Any]:
    # 新消息可直接是YAML；旧消息首行为输出格式提示。
    for candidate in (text, text.partition("\n")[2]):
        try:
            payload = yaml.safe_load(candidate)
        except yaml.YAMLError:
            continue
        if isinstance(payload, dict):
            return payload
    return {}


def decision_record(row: dict[str, Any]) -> dict[str, Any]:
    context = request_context(row)
    payload = input_payload(context["input"])
    snapshot = row.get("公开局面", payload.get("公开局面", {}))
    if not isinstance(snapshot, dict):
        snapshot = {}
    message_payloads = [input_payload(message["content"]) for message in reversed(context["messages"])
                        if message.get("role") == "user" and isinstance(message.get("content"), str)]
    if not payload and message_payloads:
        payload = message_payloads[0]
    payloads = [row, payload, snapshot, *message_payloads]
    if page_actions(snapshot):
        extras = payload.get("合法动作", row.get("合法动作", []))
    else:
        extras = next((item["合法动作"] for item in payloads if isinstance(item.get("合法动作"), list)), [])
    actions = displayed_actions({"公开局面": snapshot, "合法动作": extras})
    player = snapshot.get("玩家", {})
    room = snapshot.get("当前房间", {})
    return {"kind": "decision", "step": row["步"], **context, "snapshot": snapshot,
            "phase": snapshot.get("当前阶段", "未记录阶段"), "floor": snapshot.get("层数"),
            "act": snapshot.get("幕数", snapshot.get("地图", {}).get("幕数")), "hp": player.get("生命"),
            "max_hp": player.get("最大生命"), "gold": player.get("金币"),
            "room": room.get("类型") if isinstance(room, dict) else room, "actions": actions,
            "replies": [], "errors": [], "execution": None}


def event_stream(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    decisions: dict[int, dict[str, Any]] = {}
    for row in records:
        kind = row.get("类型")
        if kind == "战斗执行":
            step, floor = row["步"], row["层数"]
            if (events and events[-1]["kind"] == "battle" and events[-1]["floor"] == floor
                    and events[-1]["end_step"] + 1 == step):
                battle = events[-1]
                battle["end_step"], battle["count"] = step, battle["count"] + 1
                battle["steps"].append({"step": step, "floor": floor})
            else:
                events.append({"kind": "battle", "start_step": step, "end_step": step,
                               "floor": floor, "count": 1, "steps": [{"step": step, "floor": floor}]})
        elif kind == "自动执行":
            events.append({"kind": "auto", "step": row["步"], "floor": row["层数"],
                           "description": row["说明"]})
        elif kind in {"模型输出", "请求失败", "战略执行", "非法输出"}:
            step = row["步"]
            if step not in decisions:
                decisions[step] = decision_record(row)
                events.append(decisions[step])
            decision = decisions[step]
            if kind == "模型输出":
                decision["replies"].append({"attempt": row.get("尝试", 1), **request_context(row),
                                            **row["外部响应"]})
            elif kind == "战略执行":
                decision["execution"] = {"source": row["来源"], "selection": row["选择"]}
            else:
                decision["errors"].append({"kind": kind, "attempt": row.get("尝试"),
                                           **(request_context(row) if kind == "请求失败" else {}),
                                           "message": row.get("错误", row.get("错误类别", "未记录错误"))})
        elif kind == "运行异常":
            events.append({"kind": "error", "step": row["步"], "message": row.get("错误类别", "运行异常")})
        elif kind == "结束":
            events.append({**row, "kind": "end"})
    return events


def model_label(root: Path) -> str:
    path = root / "protocol.json"
    if path.is_file():
        protocol = json.loads(path.read_text(encoding="utf-8"))
        return protocol.get("protocol", {}).get("model", {}).get("repository", "日志未注明模型")
    return "日志未注明模型"


def make_handler(log_root: Path) -> type[BaseHTTPRequestHandler]:
    runs = discover(log_root)
    assets = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
              "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value: Any, status: int = 200) -> None:
            self.send_body(json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), "application/json", status)

        def do_GET(self) -> None:
            path = unquote(urlsplit(self.path).path)
            try:
                if path in assets:
                    filename, mime = assets[path]
                    self.send_body((WEB / filename).read_bytes(), mime)
                elif path == "/favicon.ico":
                    self.send_body(b"", "image/x-icon", 204)
                elif path == "/api/runs":
                    self.send_json({"model": model_label(log_root), "notice": NOTICE,
                                    "runs": [run_info(directory) for directory in runs.values()]})
                elif path.startswith("/api/runs/") and path.removeprefix("/api/runs/") in runs:
                    directory = runs[path.removeprefix("/api/runs/")]
                    records = read_records(directory / "model.jsonl")
                    system_prompt = next((message["content"] for row in records for message in row.get("messages", [])
                                          if message.get("role") == "system"), None)
                    self.send_json({"run": run_info(directory),
                                    "start": next((r for r in records if r.get("类型") == "开始"), {}),
                                    "end": next((r for r in reversed(records) if r.get("类型") == "结束"), None),
                                    "system_prompt": system_prompt if system_prompt is not None else SYSTEM_PROMPT,
                                    "system_prompt_source": ("日志中的实际messages" if system_prompt is not None else
                                                             "采集代码中的固定系统提示；日志未逐次重复保存"),
                                    "events": event_stream(records)})
                else:
                    self.send_json({"error": "页面或对局不存在"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass  # 浏览器切换对局时可取消上一次读取。
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
                self.send_json({"error": "无法读取这份日志，请检查文件格式"}, 500)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, default=ROOT / "log/baseline_qwen4b_20_v1")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.log_root))
    print(f"对局聊天界面：http://{args.host}:{server.server_port}（只读，不调用模型）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
