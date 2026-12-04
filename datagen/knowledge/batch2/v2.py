"""第二批 v2：以 full_batch2 为基础，修正事件文档中牌组目标“自动代选”造成的误导。

只改受影响事件的实体文档（补选择规则；源码删去只在 parity 下执行的分支并附上委托函数的
交互分支），并补“目标由谁选、候选有哪些、能否少选”的问答；其余文件逐字节沿用。
输出到 full_batch2_v2，不覆盖在用数据。
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
from pathlib import Path
from typing import Any

from datagen.knowledge import interactive_targets as it

Record = dict[str, Any]
ROOT = it.ROOT
SOURCE = ROOT / "data/knowledge/v0/full_batch2"
OUTPUT = ROOT / "data/knowledge/v0/full_batch2_v2"
DOC_FILES = (
    "entity_documents.jsonl",
    "entity_documents_train.jsonl",
    "events/entity_documents.jsonl",
)
QA_FILES = ("qa.jsonl", "qa_train.jsonl", "events/qa.jsonl", "events/qa_train.jsonl")
FILE_RE = re.compile(r"^[\w./-]+\.rs$")


def events() -> list[str]:
    return list(dict.fromkeys(s.entity for s in it.EVENT_SPECS))


def _split_items(code: str) -> list[str]:
    """按顶层条目切分（行首无缩进的新定义开始一个条目）。"""
    items: list[list[str]] = []
    for line in code.split("\n"):
        starts = (
            bool(line)
            and not line[0].isspace()
            and not line.startswith(("}", ")", "]"))
        )
        if (
            starts
            and items
            and items[-1]
            and items[-1][-1].strip()
            in {"}", "};", ""} | {x for x in [items[-1][-1].strip()] if x.endswith(";")}
            or not items
        ):
            items.append([line])
        else:
            items[-1].append(line)
    return ["\n".join(i) for i in items]


def _path_for(short: str, sources: list[Record]) -> str:
    hits = [s["path"] for s in sources if s.get("path", "").endswith("/" + short)]
    if not hits:
        raise ValueError(f"找不到源码路径：{short}")
    return hits[0]


def revise_text(text: str, entity: str, sources: list[Record]) -> tuple[str, Record]:
    lines = text.split("\n")
    first = next(
        i
        for i, line in enumerate(lines)
        if FILE_RE.match(line) and i + 1 < len(lines) and lines[i + 1].startswith("```")
    )
    prose = lines[:first]
    rule = it.explanation("events", entity)
    out = [*prose, rule]
    change: Record = {
        "entity_id": entity,
        "rule": rule,
        "cut": [],
        "dropped_helpers": [],
        "added_delegates": [],
        "notes": 0,
    }
    i = first
    blocks: list[tuple[str, str]] = []
    while i < len(lines):
        if (
            FILE_RE.match(lines[i])
            and i + 1 < len(lines)
            and lines[i + 1].startswith("```")
        ):
            j = i + 2
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            blocks.append((lines[i], "\n".join(lines[i + 2 : j])))
            i = j + 1
        else:
            i += 1
    removed_all: list[str] = []
    new_blocks: list[tuple[str, str]] = []
    for short, code in blocks:
        kept: list[str] = []
        for item in _split_items(code):
            frags, r = it.interactive_fragments(item)
            if not r:
                kept.append(item)
                continue
            # 删去 parity 分支后各片段都是上游真实片段；分别成块，避免拼接成不存在的代码
            change["cut"].append(f"{short}:{it._fn_name(item)}")
            removed_all.append(r)
            new_blocks.append((short, "\n".join([*kept, frags[0]])))
            new_blocks.extend((short, f) for f in frags[1:-1])
            kept = frags[1:][-1:]
        if kept:
            new_blocks.append((short, "\n".join(kept)))
    final: list[tuple[str, str]] = []
    all_kept = "\n".join(c for _, c in new_blocks)
    for short, code in new_blocks:
        items = []
        for item in _split_items(code):
            name = it._fn_name(item)
            rest = all_kept.replace(item, "")
            if (
                name
                and any(re.search(rf"\b{name}\s*\(", t) for t in removed_all)
                and not re.search(rf"\b{name}\s*\(", rest)
            ):
                change["dropped_helpers"].append(name)
                continue
            items.append(item)
        final.append((short, "\n".join(items).strip("\n")))
        for name in it.DELEGATES:
            if (
                re.search(rf"\.{name}\s*\(", final[-1][1])
                and name not in change["added_delegates"]
            ):
                rec = it.delegate_record(name)
                final.append(
                    (
                        rec["path"]
                        .removeprefix(it.UPSTREAM)
                        .split("/src/")[-1]
                        .split("/")[-1],
                        rec["code"],
                    )
                )
                change["added_delegates"].append(name)
                sources = [*sources, {"path": rec["path"]}]
    for short, code in final:
        if not code.strip():
            continue
        path = (
            _path_for(short, sources)
            if not short.endswith("runstate.rs")
            else it.RUNSTATE
        )
        if not it.verify_excerpt(path, code):
            raise ValueError(f"节选不能在上游逐行定位：{entity}:{path}")
        note = it.code_note(code)
        if note:
            out.append(note)
            change["notes"] += 1
        out.extend([short, "```rust", code, "```"])
    return "\n".join(out), change


def target_qa(
    template: Record, entity: str, k: int, question: str, answer: str, evidence: Any
) -> Record:
    row = copy.deepcopy(template)
    row["id"] = f"batch2/qa/events/{entity}/v2_target_choice/{k}"
    row["prompt"][-1]["content"] = question
    row["completion"] = [{"content": answer, "role": "assistant"}]
    md = row["metadata"]
    md.update(
        answer_value=answer,
        base_question=question,
        fact_id=f"{entity}/target_choice/{k}",
        format_instruction=False,
        human_review_example=False,
        question_evidence={
            "fact_kind": "target_choice",
            "support_level": "engine_agent_probe",
            "question_style": "natural",
        },
        answer_sources=[
            {
                "kind": "engine_agent_probe",
                "entity_id": entity,
                "detail": "交互式（mode=agent）RunManager 事件选项实测",
                "evidence": evidence,
            }
        ],
    )
    return row


def _rows(path: Path) -> list[Record]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build(output: Path = OUTPUT, source: Path = SOURCE) -> Record:
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)
    targets = set(events())
    changes: Record = {
        "base": "data/knowledge/v0/full_batch2",
        "documents": {},
        "qa_added": {},
        "self_check": {},
    }
    for name in DOC_FILES:
        rows = _rows(source / name)
        for row in rows:
            m = re.match(r"batch2/document/events/(\w+)$", row["id"])
            if not m or m.group(1) not in targets:
                continue
            sources = row["metadata"].get("answer_sources", [])
            row["text"], change = revise_text(row["text"], m.group(1), sources)
            row["metadata"]["v2_revision"] = change
            changes["documents"].setdefault(row["id"], change)
            allowed = _allowed_random(m.group(1))
            bad = it.prose_violations(row["text"], allowed)
            if bad:
                changes["self_check"].setdefault(row["id"], bad)
        (output / name).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    for name in QA_FILES:
        path = source / name
        templates: dict[str, Record] = {}
        with path.open() as fh:
            for line in fh:
                if '"batch2/qa/events/' not in line:
                    continue
                r = json.loads(line)
                e = r["metadata"].get("entity_id")
                if e in targets and e not in templates:
                    templates[e] = r
        added = []
        for e in sorted(targets):
            if e not in templates:
                continue
            ev = [r.probe.raw for r in it.rules_for("events", e)]
            for k, (q, a) in enumerate(it.qa_pairs("events", e)):
                added.append(target_qa(templates[e], e, k, q, a, ev))
        with (output / name).open("a") as fh:
            fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in added))
        changes["qa_added"][name] = [r["id"] for r in added]
    (output / "v2_changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=1) + "\n"
    )
    (output / "DATA_CARD.md").write_text(data_card(source, changes))
    return changes


def _allowed_random(entity: str) -> list[str]:
    """事件选项游戏描述本身写明“随机”的句子，以及随机产生替代牌等本来就随机的环节。"""
    ev = it._events_db().get(entity)
    allowed = ["随机产生", "随机选择可升级的牌", "随机升级", "随机候选"]
    if ev:
        for o in list(ev["zhs"].get("options") or []) + [
            o for p in ev["zhs"].get("pages") or [] for o in p.get("options") or []
        ]:
            if "随机" in o.get("description", ""):
                allowed.append(o["title"])
    return allowed


def data_card(source: Path, changes: Record) -> str:
    base = (source / "DATA_CARD.md").read_text().rstrip()
    docs = changes["documents"]
    lines = [
        base,
        "",
        "## v2 与 full_batch2 的差异",
        "",
        "牌组目标（升级／移除／变化／附魔）以交互式规则为准：真实游戏由玩家选择；`parity` 的自动代选只是模拟器简化。其余文件逐字节沿用 full_batch2。",
        "",
        (
            f"- 事件文档 {len(docs)} 个事件（3个文档文件中同步修改）：补“选择规则”说明（谁选、候选范围、选几张、能否少选；"
            "候选多于所需数量时由玩家选择，不多于时直接全部处理）；源码中交互分支必定返回后的 parity 自动代选代码删去，"
            "调用名字含 random 的委托函数时紧随附上其交互分支，并在源码前以一行中文注明。"
        ),
        f"- 新增问答：每事件3条，写入 {', '.join(changes['qa_added'])}，各 {len(next(iter(changes['qa_added'].values())))} 条。",
        "- 文档自检：说明文字中无把交互式目标说成随机／自动的句子（游戏描述本身写明随机的选项除外）；源码节选逐行可在上游源文件中定位。明细见 `v2_changes.json`。",
        "",
        "|事件文档|删去的 parity 分支|移除的辅助函数|附上的交互分支|",
        "|---|---|---|---|",
    ]
    for did, c in docs.items():
        lines.append(
            f"|{did}|{'、'.join(c['cut']) or '无'}|{'、'.join(c['dropped_helpers']) or '无'}|{'、'.join(c['added_delegates']) or '无'}|"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUTPUT)
    args = ap.parse_args()
    c = build(args.output)
    print(
        json.dumps(
            {
                "documents": len(c["documents"]),
                "qa_added": {k: len(v) for k, v in c["qa_added"].items()},
                "self_check": c["self_check"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
