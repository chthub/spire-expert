"""只读聊天浏览页：原文保留、时序与HTTP路径边界。"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

import pytest

from eval.viewer import decision_record, discover, event_stream, make_handler, run_info


def sample_records() -> list[dict[str, Any]]:
    prompt = '只输出JSON\n公开局面:\n  当前阶段: 地图选路\n  层数: 1\n  地图:\n    幕数: 1\n  玩家:\n    生命: 70\n    最大生命: 80\n    金币: 99\n合法动作:\n- 动作: 1\n  说明: 前往列2'
    return [
        {"类型": "开始", "版本": "v0.111.0"},
        {"类型": "模型输出", "步": 1, "尝试": 1, "输入": prompt,
         "外部响应": {"content": '{"动作":1,"理由":"<img src=x onerror=alert(1)>"}', "usage": None, "latency_seconds": 0.5}},
        {"类型": "战略执行", "步": 1, "来源": "model", "选择": {"动作": 1, "说明": "前往列2"}},
        {"类型": "战斗执行", "步": 2, "层数": 1},
        {"类型": "战斗执行", "步": 3, "层数": 1},
        {"类型": "战斗执行", "步": 4, "层数": 2},
        {"类型": "结束", "status": "victory", "steps": 4, "requests": 1, "floor": 2},
    ]


@pytest.mark.parametrize("content", [
    '{"理由":"<img src=x onerror=alert(1)>","动作":1}',
    '{"动作":1,"理由":"<img src=x onerror=alert(1)>"}',
    '{"动作":1}',
])
def test_events_preserve_original_input_reply_and_execution(content):
    rows = sample_records()
    rows[1]["外部响应"]["content"] = content
    events = event_stream(rows)
    assert [e["kind"] for e in events] == ["decision", "battle", "battle", "end"]
    decision = events[0]
    assert decision["input"] == rows[1]["输入"]
    assert decision["replies"][0]["content"] == rows[1]["外部响应"]["content"]
    assert decision["execution"]["selection"] == rows[2]["选择"]
    assert (decision["hp"], decision["gold"], decision["act"]) == (70, 99, 1)
    assert events[1]["count"] == 2 and events[1]["end_step"] == 3
    assert events[2]["count"] == 1
    assert "出牌" not in events[1]


@pytest.mark.parametrize("input_mode", ["independent", "conversation"])
@pytest.mark.parametrize("action_source", ["input", "messages", "snapshot"])
def test_new_request_uses_full_snapshot_and_current_actions(input_mode, action_source):
    row = sample_records()[1]
    actions = [{"动作": 2, "说明": "进入营火"}]
    delta = "变化:\n  金币: 120\n合法动作:\n- 动作: 2\n  说明: 进入营火"
    snapshot: dict[str, Any] = {"当前阶段": "地图选路", "层数": 18, "地图": {"幕数": 2},
                "玩家": {"生命": 50, "最大生命": 80, "金币": 120}, "角色": "铁甲战士",
                "遗物": ["燃烧之血"], "路线语法": "房型(列,行)", "地图变化": {"候选": ["候选1"]},
                "当前房间": {"类型": "营火"}}
    row.update({"输入": delta if action_source == "input" else "本次金币变化：120", "公开局面": snapshot,
                "messages": [{"role": "user", "content": "历史用户"}, {"role": "assistant", "content": "历史回复"},
                             {"role": "user", "content": delta if action_source == "messages" else "本次金币变化：120"}],
                "input_mode": input_mode, "context_reset": "act_changed", "conversation_segment": 2})
    if action_source == "snapshot":
        snapshot["合法动作"] = actions
    event = event_stream([row])[0]
    assert (event["phase"], event["floor"], event["act"], event["hp"], event["gold"], event["room"]) == (
        "地图选路", 18, 2, 50, 120, "营火")
    assert event["snapshot"] == snapshot and event["actions"] == actions
    assert event["input"] == row["输入"] and event["messages"] == row["messages"]
    assert event["input_mode"] == input_mode and event["context_reset"] == "act_changed"
    assert event["replies"][0]["messages"] == row["messages"]
    assert event["replies"][0]["conversation_segment"] == 2
    failed = {**row, "类型": "请求失败", "错误类别": "Timeout"}
    failed_event = event_stream([failed])[0]
    assert failed_event["actions"] == actions and failed_event["hp"] == 50
    assert failed_event["replies"] == []
    assert failed_event["errors"][0]["messages"] == row["messages"]
    assert failed_event["errors"][0]["input_mode"] == input_mode


def test_new_snapshot_wins_over_input_and_empty_actions_are_preserved():
    row = sample_records()[1]
    row["公开局面"] = {"当前阶段": "终局", "玩家": {}, "当前房间": "营火", "合法动作": []}
    event = decision_record(row)
    assert event["phase"] == "终局" and event["room"] == "营火"
    assert event["actions"] == [{"动作": 1, "说明": "前往列2"}]
    row["输入"] = "合法动作: []"
    assert decision_record(row)["actions"] == []


def test_auto_events_preserve_order_and_description_without_model_fields():
    rows = sample_records()
    auto = {"类型": "自动执行", "步": 3, "层数": 1, "说明": "继续\n原样 <说明> ```"}
    events = event_stream([*rows[:4], auto, {**rows[4], "步": 4}, rows[-1]])
    assert [e["kind"] for e in events] == ["decision", "battle", "auto", "battle", "end"]
    assert events[2] == {"kind": "auto", "step": 3, "floor": 1, "description": auto["说明"]}
    assert events[1]["count"] == events[3]["count"] == 1
    assert events[0]["replies"] == event_stream(rows)[0]["replies"]


@pytest.mark.parametrize("with_summary", [False, True])
@pytest.mark.parametrize("auto_steps", [None, 2])
def test_run_info_auto_steps_defaults_to_zero(tmp_path, with_summary, auto_steps):
    directory = tmp_path / "seed-01"
    directory.mkdir()
    result = sample_records()[-1]
    if auto_steps is not None:
        result["auto_steps"] = auto_steps
    (directory / "model.jsonl").write_text(json.dumps(result))
    if with_summary:
        (directory / "summary.json").write_text(json.dumps({"model": result}))
    assert run_info(directory)["auto_steps"] == (auto_steps or 0)


def test_repair_and_failed_request_preserve_attempts():
    rows = sample_records()
    first = rows[1]
    repaired = {**first, "尝试": 2, "外部响应": {"content": '{"动作":1}'}}
    events = event_stream([rows[0], first, {"类型": "非法输出", "步": 1, "尝试": 1, "错误": "编号非法"}, repaired, rows[2]])
    assert len(events) == 1 and len(events[0]["replies"]) == 2
    assert events[0]["errors"][0]["message"] == "编号非法"
    failed = event_stream([{"类型": "请求失败", "步": 1, "输入": first["输入"], "错误类别": "Timeout"}, rows[2]])
    assert failed[0]["replies"] == [] and failed[0]["errors"][0]["message"] == "Timeout"


@pytest.fixture
def viewer_server(tmp_path):
    directory = tmp_path / "seed-04"
    directory.mkdir()
    (directory / "model.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sample_records()))
    (directory / "summary.json").write_text(json.dumps({"model": {"status": "victory", "requests": 1, "steps": 4, "floor": 2}, "secret": "must-not-be-served"}))
    (tmp_path / "protocol.json").write_text(json.dumps({"protocol": {"model": {"repository": "Qwen/test"}}}))
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join()


def test_http_run_list_and_detail_are_read_only(viewer_server):
    opener = build_opener(ProxyHandler({}))
    with opener.open(viewer_server + "/api/runs") as response:
        listing = json.load(response)
    assert listing["model"] == "Qwen/test"
    assert listing["runs"] == [{"id": "seed-04", "seed": 4, "status": "victory", "steps": 4, "requests": 1, "floor": 2, "auto_steps": 0}]
    with opener.open(viewer_server + "/api/runs/seed-04") as response:
        detail = json.load(response)
    assert len(detail["events"]) == 4 and detail["end"]["status"] == "victory"
    assert "must-not-be-served" not in json.dumps(detail)
    assert "日志未逐次重复保存" in detail["system_prompt_source"]


@pytest.mark.parametrize("path", ["/../pyproject.toml", "/api/runs/../../runtime/qwen4b/secrets/api-key", "/api/runs/%2e%2e", "/models/config.json"])
def test_http_rejects_arbitrary_files(viewer_server, path):
    with pytest.raises(HTTPError) as error:
        build_opener(ProxyHandler({})).open(viewer_server + path)
    assert error.value.code == 404


def test_browser_auto_display_search_and_old_overview():
    node = shutil.which("node")
    if node is None:
        pytest.skip("浏览器脚本验收需要node")
    # 执行实际app.js，替换启动入口以避免HTTP请求；仅模拟本测试使用的DOM接口。
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
class Element {
  constructor() { this.children = []; this.dataset = {}; this.classList = { toggle() {} }; this.listeners = {}; }
  get childElementCount() { return this.children.length; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; this.valueText = ''; }
  set textContent(value) { this.valueText = String(value); this.children = []; }
  get textContent() { return (this.valueText || '') + this.children.map(n => n.textContent).join(''); }
  setAttribute() {}
  addEventListener(name, callback) { this.listeners[name] = callback; }
}
const elements = new Map();
global.document = {
  getElementById(id) { if (!elements.has(id)) elements.set(id, new Element()); return elements.get(id); },
  createElement() { return new Element(); }, createDocumentFragment() { return new Element(); },
  addEventListener() {},
};
global.window = { addEventListener() {}, matchMedia() { return { addEventListener() {} }; } };
const source = fs.readFileSync(process.argv[1], 'utf8');
vm.runInThisContext(source.replace('  loadRuns();',
  '  globalThis.viewerTest = { state, ui, renderEvents, renderOverview, renderReply, renderDecision };'));
const {state, ui, renderEvents, renderOverview, renderReply, renderDecision} = global.viewerTest;
for (const content of ['{"理由":"原文理由","动作":1}', '{"动作":1,"理由":"原文理由"}', '{"动作":1}']) {
  const reply = renderReply({content}, 0);
  const bubble = reply.children[1].children[1];
  assert.equal(bubble.children[0].textContent, JSON.parse(content)['理由'] ?? content);
  assert.equal(bubble.children[1].textContent, '模型选择 · 1');
}
for (const input_mode of ['independent', 'conversation']) {
  const event = {step: 8, floor: 18, act: 2, hp: 50, max_hp: 80, gold: 120, phase: '地图选路',
    room: '营火', input_mode, context_reset: 'act_changed', conversation_segment: 2,
    input: '本次新增变化', snapshot: {'角色': '铁甲战士', '地图变化': {'候选': ['候选1']}},
    actions: [{'动作': 2, '说明': '进入营火'}], replies: [{input: '本次新增变化', input_mode,
      content: '{"理由":"先休息","动作":2}', finish_reason: 'length',
      messages: [{role: 'user', content: '历史用户'}, {role: 'assistant', content: '历史回复'},
        {role: 'user', content: '本次新增变化'}]}]};
  const article = renderDecision(event);
  assert.match(article.textContent, /HP 50 \/ 80/);
  assert.match(article.textContent, /金币 120/);
  assert.match(article.textContent, /进入营火/);
  assert.match(article.textContent, /对话段：2/);
  assert.match(article.textContent, /上下文重开：act_changed/);
  assert.match(article.textContent, /结束原因 length/);
  assert.doesNotMatch(article.textContent, /历史用户|历史回复/);
  const descendants = node => [node, ...node.children.flatMap(descendants)];
  const details = descendants(article).filter(node => node.listeners.toggle);
  const userMessage = details.find(node => node.textContent === '展开本次新增用户消息');
  userMessage.open = true; userMessage.listeners.toggle();
  assert.match(userMessage.textContent, /本次新增变化/);
  const audit = details.find(node => node.textContent === '展开本次实际messages');
  audit.open = true; audit.listeners.toggle();
  assert.match(audit.textContent, /历史用户/);
  assert.match(audit.textContent, /历史回复/);
  const failed = renderDecision({...event, replies: [], errors: [{message: 'Timeout', input_mode,
    messages: event.replies[0].messages}]});
  assert.match(failed.textContent, /Timeout/);
  assert.match(failed.textContent, /展开本次实际messages/);
}
renderOverview({seed: 1});
assert.match(ui.metrics.textContent, /自动执行0步/);
renderOverview({seed: 1, auto_steps: 2});
assert.match(ui.metrics.textContent, /自动执行2步/);
state.detail = {events: [
  {kind: 'battle', floor: 1, start_step: 1, end_step: 1, count: 1},
  {kind: 'auto', step: 2, floor: 1, description: '继续\n<原样说明>'},
  {kind: 'battle', floor: 1, start_step: 3, end_step: 3, count: 1},
]};
renderEvents();
const cards = ui.conversation.children[0].children;
assert.match(cards[0].textContent, /战斗 MCTS/);
assert.equal(cards[1].textContent, '自动执行 · 第 2 步 · 第 1 层继续\n<原样说明>');
assert.match(cards[2].textContent, /战斗 MCTS/);
assert.equal(state.decisions.length, 0);
assert.doesNotMatch(ui.conversation.textContent, /模型回复|局面输入/);
state.query = '原样说明';
renderEvents();
assert.match(ui.conversation.textContent, /<原样说明>/);
assert.doesNotMatch(ui.conversation.textContent, /MCTS|没有找到/);
assert.match(ui.summary.textContent, /0\/0 个决策、1\/1 个自动执行/);
state.query = '无匹配';
renderEvents();
assert.match(ui.conversation.textContent, /没有找到匹配记录/);
"""
    result = subprocess.run(
        [node, "-e", script, str(Path(__file__).resolve().parents[1] / "eval/web/app.js")],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_discovery_rejects_log_symlink_outside_root(tmp_path):
    root, outside = tmp_path / "logs", tmp_path / "private.jsonl"
    root.mkdir()
    outside.write_text("private")
    directory = root / "seed-01"
    directory.mkdir()
    (directory / "model.jsonl").symlink_to(outside)
    assert discover(root) == {}
