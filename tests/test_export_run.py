"""阅读记录只整理既有公开日志，不补造战斗出牌。"""
from __future__ import annotations

import json
import re
from typing import Any

import pytest

from eval.export_run import export, fence, main


def records() -> list[dict[str, Any]]:
    prompt = '只输出JSON\n公开局面:\n  当前阶段: 地图选路\n  层数: 1\n  玩家:\n    生命: 70\n    最大生命: 80\n    金币: 99\n合法动作: []'
    return [
        {"类型": "开始", "版本": "v0.111.0", "角色": "Ironclad", "搜索次数": 1000, "首领搜索次数": 4000},
        {"类型": "模型输出", "步": 1, "尝试": 1, "输入": prompt,
         "外部响应": {"content": '{"动作":1,"理由":"原文理由"}', "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "latency_seconds": 0.5}},
        {"类型": "战略执行", "步": 1, "来源": "model", "选择": {"动作": 1, "说明": "前往列2"}},
        {"类型": "战斗执行", "步": 2, "层数": 1},
        {"类型": "战斗执行", "步": 3, "层数": 1},
        {"类型": "战斗执行", "步": 4, "层数": 2},
        {"类型": "结束", "steps": 4, "status": "victory"},
    ]


@pytest.mark.parametrize("content", [
    '{"理由":"原文理由","动作":1}',
    '{"动作":1,"理由":"原文理由"}',
    '{"动作":1}',
])
def test_all_strategy_text_preserved_and_battles_only_summarized(content):
    source = records()
    source[1]["外部响应"]["content"] = content
    text = export(source, source="local.jsonl", title="胜局")
    assert source[1]["输入"] in text
    assert source[1]["外部响应"]["content"] in text
    assert "第2—3步" in text and "连续执行2步" in text
    assert "第4—4步" in text and "未记录具体出牌" in text
    assert text.index("模型实际回复") < text.index("实际执行") < text.index("第2—3步") < text.index("## 终局")
    assert "MCTS战斗执行：3步" in text and "结果：通关" in text
    assert "自动执行：0步" in text


def test_compact_keeps_replies_and_choices_without_full_repeated_prompt():
    source = records()
    text = export(source, source="local.jsonl", title="主线", full_inputs=False)
    assert source[1]["输入"] not in text
    assert source[1]["外部响应"]["content"] in text
    assert "本步全部合法动作" in text and "前往列2" in text


@pytest.mark.parametrize("full_inputs", [False, True])
def test_auto_events_are_separate_ordered_and_have_no_model_text(full_inputs):
    source = records()
    description = "继续\n原样 <说明> ```"
    auto = {"类型": "自动执行", "步": 3, "层数": 1, "说明": description}
    source = [*source[:4], auto, {**source[4], "步": 4}, {**source[-1], "auto_steps": 1}]
    text = export(source, source="local.jsonl", title="自动执行", full_inputs=full_inputs)
    heading = "## 第3步 · 自动执行（第1层）"
    assert text.index("第2—2步") < text.index(heading) < text.index("第4—4步") < text.index("## 终局")
    auto_section = text.split(heading, 1)[1].split("### 第4—4步", 1)[0]
    assert description in auto_section
    assert "模型" not in auto_section and "MCTS" not in auto_section
    assert "模型请求：1次；战略执行：1步；自动执行：1步；MCTS战斗执行：2步" in text
    assert text.count("**模型实际回复**") == 1


@pytest.mark.parametrize("input_mode", ["independent", "conversation"])
@pytest.mark.parametrize("full_inputs", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_dual_input_modes_show_current_message_metadata_and_collapsed_audit(input_mode, full_inputs, failed):
    source = records()
    row = source[1]
    delta = "变化:\n  金币: 120\n合法动作:\n- 动作: 2\n  说明: 进入营火"
    row.update({"输入": delta, "公开局面": {"当前阶段": "地图选路", "层数": 18,
                "玩家": {"生命": 50, "最大生命": 80, "金币": 120}, "角色": "铁甲战士",
                "遗物": ["燃烧之血"], "地图变化": {"候选": ["候选1"]}},
                "messages": [{"role": "user", "content": "历史用户"}, {"role": "assistant", "content": "历史回复"},
                             {"role": "user", "content": delta}],
                "input_mode": input_mode, "context_reset": "token_budget", "conversation_segment": 3})
    if failed:
        row.update({"类型": "请求失败", "错误类别": "Timeout"})
        row.pop("外部响应")
    else:
        row["外部响应"]["finish_reason"] = "length"
    text = export(source, source="local.jsonl", title="双模式", full_inputs=full_inputs)
    assert "地图选路（第18层）" in text and "生命50/80；金币120" in text
    assert f"输入模式：`{input_mode}`" in text
    assert "对话段：3" in text and '上下文重开："token_budget"' in text
    assert "进入营火" in text and "展开本次实际messages" in text
    visible = re.sub(r"<details>[\s\S]*?</details>", "", text)
    assert "历史用户" not in visible and "历史回复" not in visible
    assert "历史用户" in text and "历史回复" in text
    if full_inputs or input_mode == "conversation":
        assert delta in text
    if failed:
        assert "Timeout" in text and "**模型实际回复**" not in text
    else:
        assert row["外部响应"]["content"] in text
        assert "结束原因：length" in text


def test_fence_preserves_embedded_backticks():
    text = "原文```仍然保留"
    block = fence(text, "json")
    assert block.startswith("````json\n") and text in block and block.endswith("\n````")


def test_cli_refuses_overwrite(tmp_path, monkeypatch):
    source, target = tmp_path / "game.jsonl", tmp_path / "game.md"
    source.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in records()))
    monkeypatch.setattr("sys.argv", ["export_run", "--input", str(source), "--output", str(target)])
    main()
    first = target.read_text()
    with pytest.raises(FileExistsError):
        main()
    assert target.read_text() == first
