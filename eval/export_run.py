"""把既有整局JSONL导出为人工阅读记录，不重跑模型或编造缺失的战斗动作。"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from eval.viewer import decision_record


def fence(text: str, language: str = "") -> str:
    longest = max((len(m[0]) for m in re.finditer(r"`+", text)), default=0)
    marker = "`" * max(3, longest + 1)
    return f"{marker}{language}\n{text}\n{marker}"


def export(records: list[dict[str, Any]], *, source: str, title: str, full_inputs: bool = True) -> str:
    counts = Counter(row["类型"] for row in records)
    begin = next(row for row in records if row["类型"] == "开始")
    end = next((row for row in reversed(records) if row["类型"] == "结束"), None)
    outcome = {"victory": "通关", "death": "死亡"}.get(str((end or {}).get("status", "")), "未正常终局")
    coverage = ("本记录逐步展示新增用户输入、模型原文回复和执行选择。" if full_inputs else
                "本页展示公开摘要、合法动作、连续对话新增用户输入、模型原文回复和执行选择。")
    lines = [f"# {title}", "",
             coverage + "自动执行按时间顺序单列，不含模型请求或回复。战斗按时间顺序显示MCTS执行摘要；原日志没有逐张出牌／目标／每次伤害，本页不补造这些内容。仅供人工审阅，禁止混入训练。", "",
             "输入模式逐步标注：independent为独立输入，conversation为连续对话。实际messages可展开查看。", "",
             f"- 来源：`{source}`（本地原始JSONL，未入Git）。",
             f"- 版本：{begin['版本']}；角色：{begin['角色']}；真实先古开局。",
             f"- 结果：{outcome}；总步数：{(end or {}).get('steps', '未记录')}。",
             f"- 模型请求：{counts['模型输出']}次；战略执行：{counts['战略执行']}步；自动执行：{counts['自动执行']}步；MCTS战斗执行：{counts['战斗执行']}步。",
             f"- MCTS预算：普通{begin['搜索次数']}次，首领{begin['首领搜索次数']}次。", "",
             "折叠区域展示完整输入或本步合法动作；回复与执行选择直接展示。理由保持模型原文，不作为已核实的游戏事实。", ""]
    battle: list[dict[str, Any]] = []

    def flush_battle() -> None:
        if battle:
            first, last = battle[0], battle[-1]
            lines.extend([f"### 第{first['步']}—{last['步']}步 · MCTS战斗", "",
                          f"层数{first['层数']}；连续执行{len(battle)}步。原日志只记录执行者与层数，未记录具体出牌。", ""])
            battle.clear()

    for row in records:
        kind = row["类型"]
        if kind == "战斗执行":
            if battle and (row["层数"] != battle[-1]["层数"] or row["步"] != battle[-1]["步"] + 1):
                flush_battle()
            battle.append(row)
            continue
        flush_battle()
        if kind in {"模型输出", "请求失败"}:
            decision = decision_record(row)
            show_message = full_inputs or decision["input_mode"] == "conversation"
            shown_input = decision["input"] if show_message else yaml.safe_dump(decision["actions"], allow_unicode=True, sort_keys=False)
            input_label = "展开本次新增用户消息" if show_message else "展开本步全部合法动作"
            lines.extend([f"## 第{row['步']}步 · {decision['phase']}（第{decision['floor']}层）", "",
                          f"生命{decision['hp']}/{decision['max_hp']}；金币{decision['gold']}；尝试{row.get('尝试', 1)}。", "",
                          f"输入模式：`{decision['input_mode']}`。", ""])
            for key, label in (("conversation_segment", "对话段"), ("context_reset", "上下文重开"),
                               ("context_reset_reason", "重开原因")):
                if key in decision:
                    lines.extend([f"{label}：{json.dumps(decision[key], ensure_ascii=False)}。", ""])
            lines.extend(["<details>", f"<summary>{input_label}</summary>", "",
                          fence(shown_input, "yaml"), "", "</details>", ""])
            if show_message:
                lines.extend(["<details>", "<summary>展开本步全部合法动作</summary>", "",
                              fence(yaml.safe_dump(decision["actions"], allow_unicode=True, sort_keys=False), "yaml"),
                              "", "</details>", ""])
            if decision["messages"]:
                lines.extend(["<details>", "<summary>展开本次实际messages</summary>", "",
                              fence(json.dumps(decision["messages"], ensure_ascii=False, indent=2), "json"), "", "</details>", ""])
            if kind == "模型输出":
                reply = row["外部响应"]
                lines.extend(["**模型实际回复**", "", fence(reply["content"], "json"), ""])
                if reply.get("finish_reason") not in {None, "stop"}:
                    lines.extend([f"结束原因：{reply['finish_reason']}。", ""])
                usage = reply.get("usage")
                if usage:
                    lines.extend([f"输入{usage.get('prompt_tokens')} token；输出{usage.get('completion_tokens')} token；请求耗时{reply['latency_seconds']:.3f}秒。", ""])
            else:
                error = {key: value for key, value in row.items() if key not in {"输入", "messages", "公开局面"}}
                lines.extend(["**原始错误记录**", "", fence(json.dumps(error, ensure_ascii=False, indent=2), "json"), ""])
        elif kind == "自动执行":
            lines.extend([f"## 第{row['步']}步 · 自动执行（第{row['层数']}层）", "",
                          fence(row["说明"]), ""])
        elif kind == "战略执行":
            lines.extend(["**实际执行**", "", fence(json.dumps(row["选择"], ensure_ascii=False, indent=2), "json"),
                          f"来源：`{row['来源']}`。", ""])
        elif kind in {"请求失败", "非法输出", "运行异常"}:
            lines.extend(["**原始错误记录**", "", fence(json.dumps(row, ensure_ascii=False, indent=2), "json"), ""])
        elif kind == "结束":
            lines.extend(["## 终局", "", fence(json.dumps(row, ensure_ascii=False, indent=2), "json"), ""])
    flush_battle()
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="真实模型整局阅读记录")
    parser.add_argument("--compact", action="store_true", help="省略重复全局输入，保留所有回复、合法动作与执行选择")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    text = export(records, source=str(args.input), title=args.title, full_inputs=not args.compact)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text)
    coverage = "完整战略输入／回复保留" if not args.compact else "完整战略回复／合法动作保留，完整输入另存"
    print(f"已导出：{args.output}，{len(text)}字符；{coverage}；战斗仅原有摘要。")


if __name__ == "__main__":
    main()
