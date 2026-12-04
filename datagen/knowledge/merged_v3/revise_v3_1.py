"""merged_v3_1：只修订闭卷题库的作答指令，训练集与 merged_v3 定稿逐字节相同（硬链接）。

``uv run python -m datagen.knowledge.merged_v3 v3_1`` 生成 ``data/knowledge/v0/merged_v3_1/``；
``uv run python -m datagen.knowledge.merged_v3 regrade --predictions P.jsonl --output DIR``
用新评分（``eval.knowledge_exam`` 的 ``grade_question``／``grade_question_loose``）对已有
模型输出重新判分，不需要重新生成回答。

修订规则：每道题的 system 提示或题面必须写明判分要求的输出格式，并与 ``answer_policy`` 一致——
计算题由评测器自动换成“末行只写数值”的提示；组合题写明 JSON 键名；其余题写明
``{"答案":…}`` 以及取值形式（选项字母／数字／true 或 false／数组／文字）。原提示里
“用自然简洁的中文回答”这类与 JSON 判分冲突的说法删去，保留题设条件句。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datagen.knowledge.merged_v3.sources import DATA, read_jsonl
from eval import knowledge_exam as grader

Record = dict[str, Any]
SRC = DATA / "merged_v3"
OUT = DATA / "merged_v3_1"
EXAM_FILES = ("exam.jsonl", "mid_exam.jsonl", "mid_exam_manifest.json", "DATA_CARD.md")
HEAD = "回答《杀戮尖塔2》v0.111.0 的闭卷题。"
INSTRUCTIONS = {
    "choice": '只输出完整 JSON：{"答案":"选项字母"}，不要写解释。',
    "number": '只输出完整 JSON：{"答案":数字}，数字不加引号，不要写解释。',
    "bool": '只输出完整 JSON：{"答案":true} 或 {"答案":false}，不要写解释。',
    "list": '只输出完整 JSON：{"答案":[...]}，不要写解释。',
    "text": '只输出完整 JSON：{"答案":"……"}，答案写成一句完整的话。',
}
_NATURAL = re.compile(
    r"[，,；;]?用(?:简洁、自然|自然简洁|简洁自然|自然、简洁)的中文回答[^。；;]*[。；;]?"
)
_FAMILIAR = re.compile(r"你熟悉《杀戮尖塔2》v0\.111\.0[。，,]?")
_OLD_FORMAT = re.compile(r"只输出完整\s*JSON[^。]*。|选择题答字母，数值题答数字。")


def answer_kind(item: Record) -> str:
    answer = item["answer"]
    if item.get("choices"):
        return "choice"
    if type(answer) is bool:
        return "bool"
    if type(answer) in (int, float):
        return "number"
    if isinstance(answer, list):
        return "list"
    return "text"


def effective_prompt(item: Record) -> tuple[str, str]:
    messages = grader.build_messages(item)
    return messages[0]["content"], messages[1]["content"]


def format_stated(item: Record) -> tuple[bool, str]:
    """判分要求的格式是否已在提示中写明；返回（是否写明，缺什么）。"""
    policy = grader._answer_policy(item)
    system, user = effective_prompt(item)
    text = system + user
    if policy == grader.CALCULATION_LAST_LINE:
        return True, ""
    if policy == grader.JSON_OBJECT:
        keys = list(item["answer"])
        ok = "JSON" in item["question"] and all(k in item["question"] for k in keys)
        conflict = bool(_NATURAL.search(system))
        return ok and not conflict, "" if ok and not conflict else (
            "提示要求自然语言" if ok else "未写明JSON键名"
        )
    if "JSON" not in text or "答案" not in text:
        return False, "未要求JSON答案"
    if _NATURAL.search(system):
        return False, "提示同时要求自然语言"
    kind = answer_kind(item)
    word = {
        "choice": "字母",
        "number": "数字",
        "bool": "true",
        "list": "[",
        "text": "答案",
    }[kind]
    if word not in text:
        return (
            False,
            f"未写明{ {'choice': '选项字母', 'number': '数字', 'bool': 'true/false', 'list': '数组', 'text': '文字'}[kind] }",
        )
    return True, ""


def revise(item: Record) -> Record:
    new = json.loads(json.dumps(item, ensure_ascii=False))
    policy = grader._answer_policy(new)
    if policy == grader.CALCULATION_LAST_LINE:
        return new
    system = new.get("system_prompt") or ""
    context = _OLD_FORMAT.sub("", _NATURAL.sub("。", _FAMILIAR.sub("", system)))
    context = re.sub(r"。+", "。", context).strip("。 ")
    context = f"{context}。" if context else ""
    if policy == grader.JSON_OBJECT:
        keys = "、".join(item["answer"])
        new["system_prompt"] = (
            HEAD + context + f"只输出 JSON 对象，键为：{keys}，不要写解释。"
        )
        if "JSON" not in new["question"]:
            new["question"] += f"\n只输出JSON，键为：{keys}。"
    else:
        base = context or "数值默认指没有其他加成的牌面值。"
        new["system_prompt"] = HEAD + base + INSTRUCTIONS[answer_kind(new)]
    new.setdefault("metadata", {})["prompt_revision"] = "merged_v3_1"
    return new


def _link_tree(src: Path, dst: Path) -> int:
    count = 0
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        if path.is_dir() or rel.as_posix() in EXAM_FILES:
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(path, target)
        count += 1
    return count


def build() -> Record:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    linked = _link_tree(SRC, OUT)
    items = list(read_jsonl(SRC / "exam.jsonl"))
    before = Counter()
    reasons: dict[str, Counter[str]] = defaultdict(Counter)
    revised = []
    for item in items:
        ok, why = format_stated(item)
        cls = item["metadata"]["source_class"]
        if not ok:
            before[cls] += 1
            reasons[cls][why] += 1
        revised.append(revise(item))
    after = Counter(
        i["metadata"]["source_class"] for i in revised if not format_stated(i)[0]
    )
    data = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in revised).encode()
    (OUT / "exam.jsonl").write_bytes(data)
    lookup = {str(i["id"]): i for i in revised}
    mid = [lookup[str(i["id"])] for i in read_jsonl(SRC / "mid_exam.jsonl")]
    mid_data = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in mid).encode()
    (OUT / "mid_exam.jsonl").write_bytes(mid_data)
    manifest = json.loads((SRC / "mid_exam_manifest.json").read_text())
    manifest.update(
        mid_sha256=hashlib.sha256(mid_data).hexdigest(),
        exam_sha256=hashlib.sha256(data).hexdigest(),
        revision="merged_v3_1：只改作答指令",
    )
    (OUT / "mid_exam_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    mech = [i for i in revised if i["metadata"]["source_class"] == "mechanism"]
    report = {
        "linked_files": linked,
        "exam_items": len(revised),
        "format_unstated_before": dict(before),
        "format_unstated_reasons": {k: dict(v) for k, v in reasons.items()},
        "format_unstated_after": dict(after),
        "mechanism_system_prompt": mech[0]["system_prompt"] if mech else None,
        "exam_sha256": manifest["exam_sha256"],
        "mid_sha256": manifest["mid_sha256"],
    }
    (OUT / "prompt_revision.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    (OUT / "DATA_CARD.md").write_text(_card(report))
    return report


def _card(report: Record) -> str:
    rows = "\n".join(
        f"| {cls} | {n} | {json.dumps(report['format_unstated_reasons'][cls], ensure_ascii=False)} |"
        for cls, n in sorted(report["format_unstated_before"].items())
    )
    return f"""# 知识数据 merged_v3_1 数据卡

题库修订版。训练文件（`qa.jsonl`、`entity_documents.jsonl`、`engine_documents.jsonl`、`config_manifests.json`、`mixtures/`、`calc/` 等 {report["linked_files"]} 个文件）是 `merged_v3/` 定稿的硬链接，内容逐字节相同；其余说明见 `../merged_v3/DATA_CARD.md`。只有 `exam.jsonl`、`mid_exam.jsonl`（同一批题号与金标）及本卡不同。

## 修订内容

每道闭卷题的 system 提示或题面都写明判分要求的输出格式，并与 `answer_policy` 一致：

- 计算题（`calculation_last_line`）：评测器自动使用“先写一行算式，最后一行只写数值”的提示，未改。
- 组合题（`json_object`）：system 写明“只输出 JSON 对象，键为……”，题面保留键名说明。
- 其余题：system 写明 `{{"答案":…}}` 与取值形式（选项字母／数字／true 或 false／数组／完整的话），删去“用自然简洁的中文回答”这类与 JSON 判分冲突的说法，保留题设条件句。

修订前“判分要求的格式没有在提示里说明或与提示冲突”的题数（修订后为 {sum(report["format_unstated_after"].values())}）：

| 来源类别 | 题数 | 原因 |
| --- | ---: | --- |
{rows}

机制讲解类原提示只要求自然中文回答，导致长篇解释与截断；修订后提示为：`{report["mechanism_system_prompt"]}`。

`exam.jsonl` SHA `{report["exam_sha256"][:16]}…`，`mid_exam.jsonl` SHA `{report["mid_sha256"][:16]}…`（3000题，同 merged_v3 的题号）。

## 重新判分

宽松评分已补充“明确最终答案”的提取：选择题识别 `**C**`、“答案是 C”“正确答案：C”“选 C”“C.”等写法（忽略加粗与标点，最终答案标记优先，多个不同字母才算不唯一）；数值题识别“答案：16 点”、末行带单位或句号的唯一数值；是非题识别“答案：否”、以“是／否／对／错”开头的回答。已有模型输出可直接重判：

```bash
uv run python -m datagen.knowledge.merged_v3 regrade \\
  --exam data/knowledge/v0/merged_v3_1/exam.jsonl \\
  --predictions <predictions.jsonl> [--predictions ...] --output <输出目录>
```

输入为含 `id`、`content`、`finish_reason` 的逐题 JSONL（训练侧 `predictions.jsonl` 即可）；输出每个文件的 `*.regraded.jsonl` 与 `*.summary.json`（严格／宽松总分及按来源类别、题型分项、模板、类别的分项）。截断（`finish_reason` 不是 stop）两种口径都判错。
"""


def _stats(rows: list[Record]) -> Record:
    n = len(rows)
    return {
        "total": n,
        "strict": sum(r["strict_correct"] for r in rows),
        "loose": sum(r["loose_correct"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
    }


def regrade(
    exam_path: Path, predictions: list[Path], output: Path
) -> dict[str, Record]:
    items = {str(i["id"]): i for i in grader.load_questions(exam_path)}
    output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for path in predictions:
        graded = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            item = items.get(str(raw["id"]))
            if item is None:
                continue
            content = raw.get("content") or ""
            truncated = raw.get("finish_reason") not in (None, "stop")
            strict = grader.grade_question(content, item)
            loose = grader.grade_question_loose(content, item)
            graded.append(
                {
                    "id": raw["id"],
                    "strict_correct": bool(strict["correct"]) and not truncated,
                    "loose_correct": bool(loose["correct"]) and not truncated,
                    "truncated": truncated,
                    "loose_status": loose.get("extraction_status"),
                    "parsed_loose": loose.get("parsed_answer"),
                    "item": {k: item.get(k) for k in ("category", "question_type")}
                    | {
                        k: item["metadata"].get(k)
                        for k in ("source_class", "exam_skill", "template_seen")
                    },
                }
            )
        summary: Record = {
            "source": str(path),
            "exam": str(exam_path),
            **_stats(graded),
        }
        for dim in ("source_class", "exam_skill", "template_seen", "category"):
            groups: dict[Any, list[Record]] = defaultdict(list)
            for row in graded:
                groups[row["item"][dim]].append(row)
            summary[f"by_{dim}"] = {
                str(k): _stats(v)
                for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))
            }
        stem = (
            path.stem
            if path.parent.name in ("", ".")
            else f"{path.parent.name}.{path.stem}"
        )
        (output / f"{stem}.regraded.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in graded)
        )
        (output / f"{stem}.summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        summaries[str(path)] = summary
    return summaries
