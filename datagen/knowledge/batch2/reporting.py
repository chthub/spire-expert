"""第二批数据卡和完整阅读预览；不改变实体文档或源码排版。"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

Record = dict[str, Any]
LABELS = {"monsters": "敌人行为树", "events": "事件", "powers": "能力状态"}
REASONS = {
    "fixture_not_implemented": "所需条件夹具未完成",
    "engine_interface_cannot_simulate": "引擎接口不能推演",
    "unverified_conditional_execution": "条件推演尚未全部完成",
}


def _checks(stats: Record, prefix: str) -> str:
    checks = stats.get("checks", {})
    total = checks.get(prefix + "_checks", 0)
    return (
        f"{checks.get(prefix + '_passed', 0)}／{total}" if total else "未安排该类核对"
    )


def _pending(domains: dict[str, Record], *, detailed: bool) -> list[str]:
    lines: list[str] = []
    for category, domain in domains.items():
        groups: dict[str, list[Record]] = defaultdict(list)
        for row in domain.get("pending", []):
            groups[row["reason_category"]].append(row)
        if not groups:
            lines.append(f"- {LABELS[category]}：清单实体均完成登记的推演夹具。")
        for reason, items in groups.items():
            reason = REASONS.get(reason, reason)
            lines.append(f"- {LABELS[category]}／{reason}：{len(items)}个。")
            if detailed:
                for item in items:
                    lines.append(f"  - {item['name']}：{item['reason'].rstrip('。')}。")
    return lines


def render_data_card(
    domains: dict[str, Record], summary: Record, *, output: Path
) -> str:
    full = summary.get("artifact_scope") == "full_batch2"
    lines = [
        "# 机制知识第二批数据卡",
        "",
        "包含清单中全部实体的生产源码文档和可核对的事实问答；推演未完成的实体不生成计算题。引力不纳入清单。"
        if full
        else "包含三类修订样例的文档、事实问答与闭卷题；未生成全部清单。引力不纳入清单。",
        "",
        "## 数量与正文token",
        "",
        "| 类别 | 文档 | 文档token | 问答候选 | 实际入训问答 | 候选问答token | 闭卷题 | 闭卷题token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for category, s in summary["categories"].items():
        d, q, e = (s[k] for k in ("entity_documents", "qa", "exam"))
        lines.append(
            f"| {LABELS[category]} | {d['samples']} | {d['tokens']} | {q['samples']} | {q.get('training_eligible', 0)} | {q['tokens']} | {e['samples']} | {e['tokens']} |"
        )
    lines += [
        "",
        "token使用本地Qwen3-4B tokenizer计算正文，不包括证据元数据或chat模板；问答计system、题面和答案，闭卷题计题面及选项。",
        f"实际入训文档和问答正文共{sum(s[k].get('training_tokens', 0) for s in summary['categories'].values() for k in ('entity_documents', 'qa'))} token，已剔除全部人工留出。",
        "",
        "## 抽查与核对",
        "",
        "| 类别 | 引擎断言通过／执行断言 | 源码事实通过／逐事实核对 |",
        "|---|---:|---:|",
    ]
    for category, s in summary["categories"].items():
        lines.append(
            f"| {LABELS[category]} | {_checks(s, 'engine')} | {_checks(s, 'source')} |"
        )
    spot = summary.get("spot_checks", [])
    if spot:
        lines += ["", "独立重放抽查（同一已登记夹具，重新建局与执行）："]
        for check in spot:
            lines.append(
                f"- {LABELS[check['category']]}／{check['name']}：数据答案{check['expected']}，重放答案{check['observed']}。"
            )
    lines += [
        "",
        "引擎断言仅统计实际执行并比较结果的检查；源码核对单列，源码位置存在检查不计为行为验证。逐条结果和原始输入保存在各类 `entities.jsonl` 的 `evidence` 与 `audit`。",
        "",
        f"带格式指令的问答候选 {summary['format_qa']}／{summary['qa']}；只用于短数字、名称、名称列表、是／否或四选一字母，解释题使用自然语言。",
        "",
        "## 自然问法与实际入训",
        "",
        "每事实生成6个自然候选问法；仅将实际展示的固定预览及随机抽查问句留出，其他问法进入独立训练文件。",
        "",
        "| 类别 | 事实／情境组 | 每组实际入训问法范围 | 实际训练问答 |",
        "|---|---:|---|---:|",
    ]
    for category, stats in summary["categories"].items():
        audit = stats.get("training_variants", {})
        span = (
            f"{audit['min_training_variants']}—{audit['max_training_variants']}"
            if audit.get("training_facts")
            else "未入训"
        )
        lines.append(
            f"| {LABELS[category]} | {audit.get('facts', 0)} | {span} | {stats['qa'].get('training_eligible', 0)} |"
        )
    lines += [
        "",
        "实际训练问答的问法数量：",
        "",
        "| 类别 | 正向 | 反向 | 对比 | 是非 | 情境 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for category, stats in summary["categories"].items():
        styles = stats.get("training_variants", {}).get("question_styles", {})
        values = [
            styles.get(kind, 0)
            for kind in ("direct", "reverse", "comparison", "yes_no", "scenario")
        ]
        lines.append(
            "| " + LABELS[category] + " | " + " | ".join(map(str, values)) + " |"
        )
    lines += [
        "",
        "问法覆盖正向、反向、对比、是非与情境；不添加通用前后缀，不把文档小标题拼成问题。格式指令在直接短答与JSON键值之间变化。",
        "",
        "最终样例按种子20261116加类别随机抽4条，见`random_samples.json`；抽中后也作人工留出。只拒绝留出后每事实不足4问的组合，不按内容、长短或格式筛选。",
        "",
        "## 推演未完成的清单与原因",
        "",
        "下列实体仍有文档和源码事实问答；缺少已验证推演的条件不生成计算题。",
    ]
    lines += _pending(domains, detailed=True)
    lines += ["", "## 排除项", "", "| 实体 | 原因 |", "|---|---|"]
    excluded = summary.get("excluded", [])
    for row in excluded:
        lines.append(
            f"| {row.get('name', row['entity_id'])} | {row.get('reason', row.get('excluded_reason', ''))} |"
        )
    if not excluded:
        lines.append(
            "| 引力 | 用户确认没有获得途径；生产代码没有枚举注册之外的行为引用。 |"
        )
    candidates = [
        c for d in domains.values() for c in d.get("exclusion_candidates", [])
    ]
    if candidates:
        lines += ["", "待调度者复核的排除候选（当前保留）："]
        for row in candidates:
            lines.append(
                f"- {row.get('name', row['entity_id'])}：{row.get('reason', row.get('simulation_reason', ''))}"
            )
    eligible = sum(
        s[k].get("training_eligible", 0)
        for s in summary["categories"].values()
        for k in ("entity_documents", "qa")
    )
    lines += [
        "",
        "## 划分与使用",
        "",
        "- v0.111.0；建局与动作推进经过 `sim.env.SpireEnv`，夹具种子从20开始，0—19保留评测。",
        "- 闭卷题题面与训练模板分开，不进入训练。",
        "- 预览末尾6篇文档、其中实际展示的12条问答及最终随机抽查的12条问答均作人工留出，标记`training_eligible=false`；其他问法照常入训，每事实仍保留4—6条。",
        f"- 相同基础问句跨实体复用的副本也留出，本版额外{summary.get('review_question_copies_withheld', 0)}条；换输出格式不会使同题重新入训。",
        "- 训练读取`qa_train.jsonl`和`entity_documents_train.jsonl`，这些文件已实际剔除留出记录；`qa.jsonl`与`entity_documents.jsonl`保留完整候选供审计，不能再与训练文件拼接。",
        f"- 可用于训练的文档及问答记录合计{eligible}条；以每条 `metadata.training_eligible` 为准。",
        "- 不含9个统一排除事件、5个测试敌人模板及3个辅助或废弃事件规格。",
        "- `metadata.answer_sources` 的 `evidence_file` 相对本数据目录，按实体编号和证据索引查 `entities.jsonl`。",
        "",
        f"输出目录：`{output}`。",
        "",
    ]
    return "\n".join(lines)


def render_preview(
    domains: dict[str, Record],
    packed: dict[str, dict[str, list[Record]]],
    summary: Record,
    *,
    output: Path | None = None,
    show_ids: dict[str, tuple[str, ...]] | None = None,
) -> str:
    full = summary.get("artifact_scope") == "full_batch2"
    lines = [
        "# 机制知识第二批样例 v0",
        "",
        "包含三类全量清单的统计、推演覆盖及每类2个完整阅读例子；引力完全排除。"
        if full
        else "包含三类修订样例，每类2个完整阅读例子；引力完全排除。",
        "",
        "## 统计",
        "",
        "| 类别 | 实体／清单 | 文档token | 问答 | 闭卷题 | 正文token合计 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for category, s in summary["categories"].items():
        tokens = sum(s[k]["tokens"] for k in ("entity_documents", "qa", "exam"))
        lines.append(
            f"| {LABELS[category]} | {s['entities']}／{s['inventory_entities']} | {s['entity_documents']['tokens']} | {s['qa']['samples']} | {s['exam']['samples']} | {tokens} |"
        )
    lines += [
        "",
        f"格式指令候选 {summary['format_qa']}／{summary['qa']}；只约束短数字、名称或列表、是非与字母，解释使用自然语言。",
        "",
        "## 核对与推演覆盖",
        "",
    ]
    for category, s in summary["categories"].items():
        lines.append(
            f"- {LABELS[category]}：引擎断言 {_checks(s, 'engine')}；源码事实 {_checks(s, 'source')}。"
        )
    lines += _pending(domains, detailed=False)
    if output is not None:
        card = Path(
            os.path.relpath(
                output / "DATA_CARD.md",
                Path(__file__).resolve().parents[3] / "log/提示词预览",
            )
        )
        lines += ["", f"完整原因清单、排除项及抽查结果见[数据卡]({card.as_posix()})。"]
    lines += ["", "## 完整例子"]
    for category, domain in domains.items():
        by_id = {e["entity_id"]: e for e in domain["entities"]}
        ids = (show_ids or {}).get(category, ())
        examples = [by_id[i] for i in ids if i in by_id]
        if len(examples) < 2:
            examples = sorted(domain["entities"], key=lambda e: len(e["document"]))[:2]
        lines += ["", f"## {LABELS[category]}"]
        for index, entity in enumerate(examples):
            lines += ["", entity["document"].rstrip(), "", "### 训练问答"]
            rows = [
                r
                for r in packed[category]["qa"]
                if r["metadata"]["entity_id"] == entity["entity_id"]
            ]
            natural = [r for r in rows if not r["metadata"]["format_instruction"]]
            formatted = [r for r in rows if r["metadata"]["format_instruction"]]
            shown = (natural[:1] or rows[:1]) + (formatted[-1:] or natural[1:2])
            for row in shown:
                lines += [
                    "问：" + row["prompt"][1]["content"],
                    "答：" + row["completion"][0]["content"],
                ]
            if entity["exams"]:
                lines += ["", "### 闭卷题"]
                preferred = [
                    q for q in entity["exams"] if ("options" in q) == (index == 0)
                ]
                exam = (preferred or entity["exams"])[0]
                lines.append(exam["question"])
                if "options" in exam:
                    lines.extend(
                        f"{k}. {v}"
                        for k, v in zip("ABCD", exam["options"], strict=True)
                    )
                lines.append(
                    "标准答案：`"
                    + json.dumps({"答案": exam["answer"]}, ensure_ascii=False)
                    + "`"
                )
    return "\n".join(lines) + "\n"
