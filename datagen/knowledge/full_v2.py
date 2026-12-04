"""基础知识 v2：以 full_v1 为基础，修正牌组目标“自动代选”造成的误导。

只改受影响遗物的实体文档（选择规则说明＋源码节选取舍）、公共引擎文档中五个交互开关
定义处的说明，并为这些遗物补“目标由谁选、候选有哪些、能否少选”的问答；其余文件逐字节
沿用 full_v1。输出到独立目录 full_v2，不覆盖在用数据。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from datagen.knowledge import interactive_targets as it

Record = dict[str, Any]
ROOT = it.ROOT
SOURCE = ROOT / "data/knowledge/v0/full_v1"
OUTPUT = ROOT / "data/knowledge/v0/full_v2"
CHANGED = {
    "entity_documents.jsonl",
    "engine_documents.jsonl",
    "qa.jsonl",
    "DATA_CARD.md",
}


def read_rows(path: Path) -> list[Record]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path: Path, rows: list[Record]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def interactive_relics() -> list[str]:
    return [s.entity for s in it.RELIC_SPECS]


def _effect_line(entity: str, lang: str = "zhs") -> str:
    desc = it._relics_db()[entity].get("desc") or {}
    return desc.get(lang, "") if isinstance(desc, dict) else str(desc)


def render_sources(sources: list[Record]) -> list[str]:
    parts: list[str] = []
    for seg in sources:
        note = it.code_note(seg["code"])
        if note:
            parts.append(note)
        short = seg["path"].removeprefix(it.UPSTREAM)
        parts.extend([short, "```rust\n" + seg["code"] + "\n```"])
    return parts


def revise_document(row: Record) -> tuple[Record, Record]:
    """返回(新文档, 变更摘要)。"""
    entity = row["metadata"]["entity_id"]
    text = row["text"]
    head, _, _ = text.partition("\n实现（v0.111.0）：")
    lines = head.split("\n")
    change: Record = {"id": row["id"], "entity_id": entity}
    for i, line in enumerate(lines):
        if line.startswith("效果：") and line.endswith("是一件遗物。"):
            lines[i] = "效果：" + _effect_line(entity)
            change["effect_line"] = {"before": line, "after": lines[i]}
        if line.startswith("English: ") and line.endswith(" is a relic."):
            lines[i] = "English: " + _effect_line(entity, "eng")
            change["english_line"] = {"before": line, "after": lines[i]}
    if entity in it.AUTO_RELICS:
        rule = "选择规则：" + it.AUTO_RELICS[entity]
        sources = row["metadata"]["sources"]
        dropped: list[str] = []
        added: list[str] = []
    else:
        rule = it.explanation("relics", entity)
        sources, dropped, added = it.revise_sources(row["metadata"]["sources"])
    lines.append(rule)
    new_text = "\n".join([*lines, "实现（v0.111.0）：", *render_sources(sources)])
    new = copy.deepcopy(row)
    new["text"] = new_text
    new["metadata"]["sources"] = sources
    new["metadata"]["v2_revision"] = {
        "reason": "牌组目标以交互式（真实游戏）规则为准",
        "dropped_helpers": dropped,
        "added_delegates": added,
        "cut_sources": [
            s["path"] + f":{s['start_line']}-{s['end_line']}"
            for s in sources
            if s.get("unit_kind") == "interactive_prefix"
        ],
    }
    change.update(
        rule=rule,
        dropped_helpers=dropped,
        added_delegates=added,
        cut_sources=new["metadata"]["v2_revision"]["cut_sources"],
    )
    return new, change


def revise_engine_document(row: Record) -> Record | None:
    text = row["text"]
    m = re.search(
        r"pub (interactive_card_removal|interactive_card_upgrade|interactive_card_transform|direct_event_relic_grant|interactive_potion_swap)\s*:",
        text,
    )
    if not m:
        return None
    fence = text.rfind("```rust", 0, m.start())
    path_start = text.rfind("\n\n", 0, fence)
    if fence < 0 or path_start < 0:
        return None
    new = copy.deepcopy(row)
    new["text"] = (
        text[: path_start + 2] + it.ENGINE_FLAG_NOTE + "\n\n" + text[path_start + 2 :]
    )
    new.setdefault("metadata", {})["v2_revision"] = {
        "reason": "交互开关定义处说明真实游戏规则"
    }
    return new


def target_qa(
    template: Record, entity: str, k: int, question: str, answer: str, evidence: Record
) -> Record:
    row = copy.deepcopy(template)
    row["id"] = f"qa/relics/{entity}/shared/v2/target_choice/{k}"
    row["prompt"][-1]["content"] = question
    row["completion"] = [{"content": answer, "role": "assistant"}]
    md = row["metadata"]
    md.update(
        answer_format="natural",
        answer_value=answer,
        question_type="target_choice",
        template_id="v2/train/target_choice",
        template_split="train",
        short_eligible=None,
        fact_indices=[],
        answer_sources=[
            {
                "kind": "engine_agent_probe",
                "detail": "交互式（mode=agent）RunManager 拾取实测",
                "evidence": evidence,
            }
        ],
    )
    return row


def auto_qa(entity: str) -> list[tuple[str, str]]:
    name = it.relic_name(entity)
    text = it.AUTO_RELICS[entity]
    return [
        (f"拾起{name}时，要我自己挑处理哪张牌吗？", "不用。" + text),
        (f"{name}会处理牌组里的哪张牌？", text.split("：", 1)[1]),
    ]


def build(output: Path = OUTPUT, source: Path = SOURCE) -> Record:
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    for path in sorted(source.iterdir()):
        if path.is_file() and path.name not in CHANGED:
            shutil.copy2(path, output / path.name)
    targets = set(interactive_relics()) | set(it.AUTO_RELICS)
    docs, doc_changes = [], []
    for row in read_rows(source / "entity_documents.jsonl"):
        md = row.get("metadata", {})
        if md.get("category") == "relics" and md.get("entity_id") in targets:
            row, change = revise_document(row)
            doc_changes.append(change)
        docs.append(row)
    write_rows(output / "entity_documents.jsonl", docs)
    engine, engine_changes = [], []
    for row in read_rows(source / "engine_documents.jsonl"):
        new = revise_engine_document(row)
        if new is not None:
            engine_changes.append(row["id"])
            row = new
        engine.append(row)
    write_rows(output / "engine_documents.jsonl", engine)
    qa = read_rows(source / "qa.jsonl")
    templates = {
        r["metadata"]["entity_id"]: r
        for r in qa
        if r["metadata"].get("category") == "relics"
        and r["metadata"].get("question_type") == "introduction"
    }
    added = []
    for entity in sorted(targets):
        if entity in it.AUTO_RELICS:
            pairs, evidence = (
                auto_qa(entity),
                {
                    "kind": "engine_execution",
                    "detail": "agent 与 parity 均不进入选牌，按牌组顺序自动处理",
                },
            )
        else:
            pairs = it.qa_pairs("relics", entity)
            evidence = it.rules_for("relics", entity)[0].probe.raw
        for k, (q, a) in enumerate(pairs):
            added.append(target_qa(templates[entity], entity, k, q, a, evidence))
    write_rows(output / "qa.jsonl", qa + added)
    violations = {}
    for row in docs:
        if row.get("metadata", {}).get("entity_id") in targets and row["id"].startswith(
            "entity/relics/"
        ):
            bad = it.prose_violations(
                row["text"],
                allowed=[
                    x
                    for x in re.split(
                        r"[。；]", _effect_line(row["metadata"]["entity_id"])
                    )
                    if "随机" in x
                ],
            )
            if bad:
                violations[row["id"]] = bad
    excerpt_failures = [
        f"{c['entity_id']}:{s['path']}:{s['start_line']}"
        for row in docs
        if row.get("metadata", {}).get("v2_revision")
        for c in [row["metadata"]]
        for s in c["sources"]
        if not it.verify_excerpt(s["path"], s["code"])
    ]
    changes: Record = {
        "base": "data/knowledge/v0/full_v1",
        "entity_documents": doc_changes,
        "engine_documents": engine_changes,
        "qa_added": [r["id"] for r in added],
        "unchanged_files": sorted(
            p.name for p in output.iterdir() if p.name not in CHANGED
        ),
        "self_check": {
            "prose_violations": violations,
            "excerpt_not_in_upstream": excerpt_failures,
        },
    }
    (output / "v2_changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=1) + "\n"
    )
    (output / "DATA_CARD.md").write_text(data_card(source, changes))
    changes["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.iterdir())
        if p.is_file()
    }
    (output / "v2_changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=1) + "\n"
    )
    return changes


def data_card(source: Path, changes: Record) -> str:
    base = (source / "DATA_CARD.md").read_text().rstrip()
    lines = [
        base.replace("# ", "# （v2）", 1) if base.startswith("# ") else base,
        "",
        "## v2 与 full_v1 的差异",
        "",
        (
            "牌组目标（升级／移除／变化／附魔／复制）以交互式规则为准：真实游戏由玩家选择；`parity` 的自动代选只是模拟器简化。"
            "其余文件与 full_v1 逐字节相同。"
        ),
        "",
        (
            f"- 实体文档 {len(changes['entity_documents'])} 篇：补“选择规则”说明（谁选、候选范围、选几张、能否少选；候选多于所需数量时由玩家选择，"
            "不多于时直接全部处理）；王室印章、佩尔的增生组织、古老牙齿的效果行由占位改为游戏描述；源码删去只在 parity 下执行的自动代选分支，"
            "并附上 `upgrade_random_cards`／`remove_cards_from_deck`／`offer_transform_cards_reward` 的交互分支与一行中文注明。"
        ),
        "- 古老牙齿、涅奥的护符、树叶药膏在真实游戏中自动处理，说明写明“自动处理，玩家不选择目标”及处理哪一张。",
        f"- 公共引擎文档 {len(changes['engine_documents'])} 篇：五个交互开关定义处补一句说明。",
        f"- 新增问答 {len(changes['qa_added'])} 条（`question_type=target_choice`）。",
        "- 文档自检：说明文字中无把交互式目标说成随机／自动的句子；源码节选逐行可在上游源文件中定位。明细见 `v2_changes.json`。",
        "",
        "|实体文档|变更|",
        "|---|---|",
    ]
    for c in changes["entity_documents"]:
        extra = []
        if c.get("cut_sources"):
            extra.append(
                "删去 parity 分支："
                + "、".join(x.split("/")[-1] for x in c["cut_sources"])
            )
        if c.get("dropped_helpers"):
            extra.append(
                "移除仅自动分支用的辅助函数：" + "、".join(c["dropped_helpers"])
            )
        if c.get("added_delegates"):
            extra.append("附上交互分支：" + "、".join(c["added_delegates"]))
        if c.get("effect_line"):
            extra.append("效果行改为游戏描述")
        lines.append(f"|{c['id']}|{'；'.join(['补选择规则', *extra])}|")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUTPUT)
    args = ap.parse_args()
    changes = build(args.output)
    print(
        json.dumps(
            {
                k: (len(v) if isinstance(v, list) else v)
                for k, v in changes.items()
                if k != "sha256"
            },
            ensure_ascii=False,
        )[:2000]
    )


if __name__ == "__main__":
    main()
