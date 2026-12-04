"""第二批机制知识：独立预览及全量生成，不修改第一批主流程。"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from datagen.knowledge.batch2.answer_format import format_short, short_answer
from datagen.knowledge.batch2.audit import replay_spot_checks
from datagen.knowledge.batch2.qa_natural import rewrite_domain, training_variant_audit
from datagen.knowledge.batch2.reporting import render_data_card, render_preview
from datagen.knowledge.generate import json_text, qa_row, token_counter
from datagen.knowledge.generate import write_jsonl as _shared_write_jsonl
from sim.env import EXCLUDED_EVENT_IDS

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "data/knowledge/v0/preview_batch2"
FULL_OUTPUT = ROOT / "data/knowledge/v0/full_batch2"
PREVIEW = ROOT / "log/提示词预览/知识第二批样例_v0.md"
TOKENIZER = ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"
LABELS = {"monsters": "敌人行为树", "events": "事件", "powers": "能力状态"}
FULL_COUNTS = {"monsters": 116, "events": 57, "powers": 264}
SHOW_IDS = {
    "monsters": ("BYRDONIS", "LEAF_SLIME_M"),
    "events": ("BYRDONIS_NEST", "BUGSLAYER"),
    "powers": ("BARRICADE", "FEEL_NO_PAIN"),
}
VERSION = "v0.111.0"
NATURAL_VERSION = "natural-6-v1"
Record = dict[str, Any]
FORBIDDEN = re.compile(
    r"\b(?:[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+|AnyEnemy|Attack|Power|Skill|CreatureUid|Enemy|Buff|Debuff)\b"
)


def _write_text(path: Path, content: str) -> None:
    if path.is_file() and path.read_text() == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def write_jsonl(path: Path, rows: list[Record]) -> None:
    if not path.is_file() or path.read_text() != "".join(
        json_text(row) + "\n" for row in rows
    ):
        _shared_write_jsonl(path, rows)


def _dump(path: Path, value: Any) -> None:
    _write_text(
        path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def _public_text(entity: Record) -> list[str]:
    texts = [str(entity["name"])]
    for row in entity["qa"]:
        texts.extend((row["question"], row["answer"]))
        texts.extend(row.get("options", []))
    for row in entity["exams"]:
        texts.append(row["question"])
        texts.extend(row.get("options", []))
    return texts


def _scalar(item: Record) -> Any:
    short = short_answer(item)
    return short[1] if short is not None else None


def _choices(item: Record) -> None:
    if len(item["options"]) != 4 or len(set(item["options"])) != 4:
        raise ValueError("选择题需要四个不同的选项")
    value = _scalar(item) if _scalar(item) is not None else item.get("answer")
    if not isinstance(value, str) or value not in tuple("ABCD"):
        raise ValueError("选择题答案必须为单个字母")


def validate_domain(category: str, domain: Record, *, full: bool = False) -> None:
    """全量清单不能以缺少推演夹具为由丢弃文档和源码事实问答。"""
    entities = domain["entities"]
    ids = [e["entity_id"] for e in entities]
    inventory = domain["inventory"]
    if len(inventory) != len(set(inventory)) or len(ids) != len(set(ids)):
        raise ValueError(f"{category}实体或清单重复")
    if full:
        expected = FULL_COUNTS[category]
        if category == "powers":
            extras = {e["entity_id"] for e in domain.get("excluded", [])} - {"GRAVITY"}
            expected -= len(extras)
        if set(ids) != set(inventory) or len(ids) != expected:
            raise ValueError(f"{category}全量清单不完整：{len(ids)}／{expected}")
    elif not 15 <= len(entities) <= 20 or not set(ids) <= set(inventory):
        raise ValueError(f"{category}预览需要15—20个清单内实体")
    if category == "events" and set(inventory) & set(EXCLUDED_EVENT_IDS):
        raise ValueError("事件清单包含排除事件")
    if category == "powers" and "GRAVITY" in set(ids) | set(inventory):
        raise ValueError("引力不生成文档或题目")
    train_questions: set[str] = set()
    exam_questions: set[str] = set()
    for entity in entities:
        if entity["category"] != category or not entity["evidence"]:
            raise ValueError(f"{entity['entity_id']}缺少类别或复核证据")
        if not entity["qa"] or "```rust\n" not in entity["document"]:
            raise ValueError(f"{entity['entity_id']}缺少文档、源码或问答")
        for value in _public_text(entity):
            if FORBIDDEN.search(value):
                raise ValueError(
                    f"公开文本泄露内部标识：{entity['entity_id']}: {value}"
                )
        for row in entity["qa"]:
            if not row["question"].strip() or not row["answer"].strip():
                raise ValueError("训练问答不可为空")
            if "options" in row:
                _choices(row)
            train_questions.add(row["question"])
        for row in entity["exams"]:
            exam_questions.add(row["question"])
            if "options" in row:
                _choices(row)
            elif type(row["answer"]) not in (int, float) or not math.isfinite(
                row["answer"]
            ):
                raise ValueError("无选项闭卷题的答案必须为有限数值")
    if train_questions & exam_questions:
        raise ValueError("训练与闭卷题面重叠")


def _metadata(entity: Record, *, full: bool = False) -> Record:
    return {
        "game_version": VERSION,
        "category": entity["category"],
        "entity_id": entity["entity_id"],
        "artifact_scope": "full_batch2" if full else "human_preview",
        "training_eligible": full,
        "human_review_example": False,
        "answer_sources": [
            {
                "evidence_file": f"{entity['category']}/entities.jsonl",
                "entity_id": entity["entity_id"],
                "evidence_index": i,
                **{
                    k: value[k]
                    for k in (
                        "kind",
                        "path",
                        "start_line",
                        "end_line",
                        "line",
                        "game_version",
                        "version",
                        "seed",
                        "ascension",
                    )
                    if k in value
                },
            }
            for i, value in enumerate(entity["evidence"])
        ],
    }


def pack_domain(domain: Record, *, full: bool = False) -> dict[str, list[Record]]:
    docs: list[Record] = []
    qa: list[Record] = []
    exams: list[Record] = []
    for entity in domain["entities"]:
        identifier = entity["category"] + "/" + entity["entity_id"]
        meta = _metadata(entity, full=full)
        docs.append(
            {
                "id": f"batch2/document/{identifier}",
                "sample_type": "entity_document",
                "loss_mode": "full_text",
                "text": entity["document"],
                "metadata": {
                    **meta,
                    "training_eligible": full
                    and entity["entity_id"] not in SHOW_IDS[entity["category"]],
                    "human_review_example": entity["entity_id"]
                    in SHOW_IDS[entity["category"]],
                },
            }
        )
        entity_rows: list[Record] = []
        rng = random.Random("batch2-format/" + identifier)
        candidates = [
            i for i, item in enumerate(entity["qa"]) if _scalar(item) is not None
        ]
        target = min(round(len(entity["qa"]) * 0.3), len(candidates))
        chosen = (
            {
                candidates[i * (len(candidates) - 1) // (target - 1)]
                for i in range(target)
            }
            if target > 1
            else {candidates[0]}
            if target
            else set()
        )
        for i, item in enumerate(entity["qa"]):
            formatted = i in chosen
            question, answer = item["question"], item["answer"]
            value = _scalar(item)
            if "options" in item:
                question += "\n" + "\n".join(
                    f"{k}. {v}" for k, v in zip("ABCD", item["options"], strict=True)
                )
                answer = str(value)
            response_format = "natural"
            if formatted:
                question, answer, response_format = format_short(question, item, rng)
            row = qa_row(
                f"batch2/qa/{identifier}/{i}",
                {"id": entity["entity_id"], "category": entity["category"]},
                question,
                answer,
                meta["answer_sources"],
                str(item.get("question_type", "mechanism")),
                value,
            )
            row["metadata"].update(meta)
            row["metadata"].update(
                format_instruction=formatted,
                response_format=response_format,
                base_question=item["question"],
                fact_id=item.get("fact_id"),
                question_style=item.get("question_style", "direct"),
                question_revision=domain.get("question_revision", "legacy"),
                question_evidence={
                    k: v
                    for k, v in item.items()
                    if k not in {"question", "answer", "options"}
                },
            )
            qa.append(row)
            entity_rows.append(row)
        if entity["entity_id"] in SHOW_IDS[entity["category"]]:
            natural = [
                r for r in entity_rows if not r["metadata"]["format_instruction"]
            ]
            formatted_rows = [
                r for r in entity_rows if r["metadata"]["format_instruction"]
            ]
            reserved_rows = (natural[:1] or entity_rows[:1]) + (
                formatted_rows[-1:] or natural[1:2]
            )
            for row in reserved_rows:
                row["metadata"].update(
                    training_eligible=False, human_review_example=True
                )
        for i, item in enumerate(entity["exams"]):
            row = {
                "id": f"batch2/exam/{identifier}/{i}",
                "category": entity["category"],
                "entity_id": entity["entity_id"],
                "question": item["question"],
                "answer": item["answer"],
                "metadata": {
                    **meta,
                    "template_split": "exam",
                    "training_eligible": False,
                    "question_evidence": {
                        k: v
                        for k, v in item.items()
                        if k not in {"question", "answer", "options"}
                    },
                },
            }
            if "options" in item:
                row["choices"] = dict(zip("ABCD", item["options"], strict=True))
            exams.append(row)
    training_variant_audit(
        qa, require=full and domain.get("question_revision") == NATURAL_VERSION
    )
    return {"entity_documents": docs, "qa": qa, "exam": exams}


def training_text(row: Record) -> str:
    if "text" in row:
        return row["text"]
    if "prompt" in row:
        return "\n".join(m["content"] for m in row["prompt"] + row["completion"])
    return row["question"] + json.dumps(row.get("choices", {}), ensure_ascii=False)


def summarize(
    category: str,
    domain: Record,
    packed: dict[str, list[Record]],
    count: Callable[[str], int],
) -> Record:
    n, total = len(domain["entities"]), len(domain["inventory"])
    result: Record = {"entities": n, "inventory_entities": total}
    for kind, rows in packed.items():
        sizes = [count(training_text(row)) for row in rows]
        tokens = sum(sizes)
        result[kind] = {
            "samples": len(rows),
            "tokens": tokens,
            "training_tokens": sum(
                size
                for row, size in zip(rows, sizes, strict=True)
                if row["metadata"]["training_eligible"]
            ),
            "training_eligible": sum(r["metadata"]["training_eligible"] for r in rows),
            "estimated_full_samples": math.ceil(len(rows) * total / n),
            "estimated_full_tokens": math.ceil(tokens * total / n),
        }
    result["format_qa"] = sum(r["metadata"]["format_instruction"] for r in packed["qa"])
    result["pending_entities"] = len(domain["pending"])
    result["pending_categories"] = dict(
        Counter(p["reason_category"] for p in domain["pending"])
    )
    result["category"] = category
    result["training_variants"] = training_variant_audit(packed["qa"])
    result["response_formats"] = dict(
        Counter(
            r["metadata"].get("response_format", "natural")
            for r in packed["qa"]
            if r["metadata"]["training_eligible"]
        )
    )
    checks = {
        key: sum(
            e["audit"].get("check_summary", {}).get(key, 0) for e in domain["entities"]
        )
        for key in ("engine_checks", "engine_passed", "source_checks", "source_passed")
    }
    result["checks"] = checks
    result["support_levels"] = dict(
        Counter(
            str(e["audit"].get("support_level", "未分类")) for e in domain["entities"]
        )
    )
    return result


def _compact_document(document: str) -> str:
    """兼容旧调用名；原样保留源码与数值表，不压缩排版。"""
    return document


def random_samples(
    rows: list[Record],
    seed: int = 20261116,
    *,
    training_only: bool = True,
    holdout: bool = False,
) -> Record:
    """按类别固定种子抽四条；展示样例留出后仍须每事实至少四问。"""
    selected: list[Record] = []
    for category in LABELS:
        members = [r for r in rows if r["metadata"]["category"] == category]
        if not members:
            continue
        pool = [
            r
            for r in members
            if r["metadata"]["training_eligible"] or not training_only
        ]
        if len(pool) < 4:
            raise ValueError(f"{category}可抽样问答不足四条")
        rng = random.Random(f"{seed}:{category}")

        def fact_key(row):
            return row["metadata"]["entity_id"], row["metadata"]["fact_id"]

        available = Counter(fact_key(r) for r in pool)
        for _ in range(10000):
            picked = rng.sample(pool, 4)
            removed = Counter(fact_key(r) for r in picked)
            if not (holdout and training_only) or all(
                available[k] - n >= 4 for k, n in removed.items()
            ):
                break
        else:
            raise ValueError(f"{category}留出四条样例后无法保留每事实四问")
        if holdout:
            for row in picked:
                row["metadata"].update(
                    training_eligible=False,
                    human_review_example=True,
                    review_reason="最终随机人工样例",
                )
        selected.extend(picked)
    return {
        "sampling_seed": seed,
        "method": "按种子加类别抽四条；仅拒绝留出后每事实不足四问的抽样，不按内容、长度或格式筛选",
        "inspection_only": True,
        "rows": selected,
    }


def reserve_review_duplicates(packed: dict[str, dict[str, list[Record]]]) -> int:
    """共享能力问句可能跨实体复用；人工样例的相同问句也全部留出。"""
    rows = [r for section in packed.values() for r in section["qa"]]
    held = {
        r["metadata"]["base_question"]
        for r in rows
        if r["metadata"]["human_review_example"]
    }
    copied = 0
    for row in rows:
        if (
            row["metadata"]["training_eligible"]
            and row["metadata"]["base_question"] in held
        ):
            row["metadata"].update(
                training_eligible=False,
                human_review_example=True,
                review_reason="与人工样例问句相同",
            )
            copied += 1
    return copied


def generate(
    output: Path | None = None,
    preview: Path = PREVIEW,
    tokenizer: Path = TOKENIZER,
    *,
    full: bool = False,
    rephrase_existing: bool = False,
) -> Record:
    output = output or (FULL_OUTPUT if full else OUTPUT)
    if not output.resolve().is_relative_to(ROOT / "data/knowledge/v0"):
        raise ValueError("数据必须保存在data/knowledge/v0内")
    domains: dict[str, Record] = {}
    packed: dict[str, dict[str, list[Record]]] = {}
    stats: Record = {}
    count = token_counter(tokenizer)
    sample_rows: list[Record] = []
    for category in LABELS:
        if rephrase_existing:
            coverage = json.loads((output / category / "coverage.json").read_text())
            entities = [
                json.loads(line)
                for line in (output / category / "entities.jsonl")
                .read_text()
                .splitlines()
                if line.strip()
            ]
            domain = {**coverage, "entities": entities}
        else:
            module = importlib.import_module(f"datagen.knowledge.batch2.{category}")
            domain = module.generate(full=True) if full else module.generate()
        domain = rewrite_domain(category, domain)
        validate_domain(category, domain, full=full)
        domains[category], packed[category] = domain, pack_domain(domain, full=full)
        sample_rows.extend(
            random_samples(packed[category]["qa"], training_only=full, holdout=True)[
                "rows"
            ]
        )
        # 先保存原始执行证据；最后统一过滤跨实体复用的人工样例问句。
        write_jsonl(output / category / "entities.jsonl", domain["entities"])
        _dump(
            output / category / "coverage.json",
            {k: v for k, v in domain.items() if k != "entities"},
        )
    review_copies = reserve_review_duplicates(packed)
    for category, domain in domains.items():
        training_variant_audit(packed[category]["qa"], require=full)
        stats[category] = summarize(category, domain, packed[category], count)
        for kind, rows in packed[category].items():
            write_jsonl(output / category / f"{kind}.jsonl", rows)
        write_jsonl(
            output / category / "qa_train.jsonl",
            [r for r in packed[category]["qa"] if r["metadata"]["training_eligible"]],
        )
    train_questions = {
        q["question"] for d in domains.values() for e in d["entities"] for q in e["qa"]
    }
    exam_questions = {
        q["question"]
        for d in domains.values()
        for e in d["entities"]
        for q in e["exams"]
    }
    if train_questions & exam_questions:
        raise ValueError("跨类别的训练与闭卷题面重叠")
    summary: Record = {
        "game_version": VERSION,
        "artifact_scope": "full_batch2" if full else "human_preview",
        "reserved_eval_seeds": list(range(20)),
        "categories": stats,
        "qa": sum(s["qa"]["samples"] for s in stats.values()),
        "format_qa": sum(s["format_qa"] for s in stats.values()),
        "excluded": [e for d in domains.values() for e in d.get("excluded", [])],
    }
    summary["review_question_copies_withheld"] = review_copies
    summary["question_revision"] = NATURAL_VERSION
    summary["qa_train"] = sum(s["qa"]["training_eligible"] for s in stats.values())
    summary["example_ids"] = {k: list(v) for k, v in SHOW_IDS.items()}
    summary["spot_checks"] = replay_spot_checks(domains)
    for kind in ("entity_documents", "qa", "exam"):
        write_jsonl(
            output / f"{kind}.jsonl", [r for c in LABELS for r in packed[c][kind]]
        )
    write_jsonl(
        output / "qa_train.jsonl",
        [
            r
            for c in LABELS
            for r in packed[c]["qa"]
            if r["metadata"]["training_eligible"]
        ],
    )
    write_jsonl(
        output / "entity_documents_train.jsonl",
        [
            r
            for c in LABELS
            for r in packed[c]["entity_documents"]
            if r["metadata"]["training_eligible"]
        ],
    )
    samples = {
        "sampling_seed": 20261116,
        "method": "按种子加类别各随机抽四条并作人工留出；仅拒绝导致某事实不足四问的抽样，不按内容、长度或格式筛选",
        "inspection_only": True,
        "rows": sample_rows,
    }
    _dump(output / "random_samples.json", samples)
    summary["qa_sha256"] = hashlib.sha256(
        (output / "qa.jsonl").read_bytes()
    ).hexdigest()
    _dump(output / "summary.json", summary)
    _write_text(
        preview,
        render_preview(domains, packed, summary, output=output, show_ids=SHOW_IDS),
    )
    _write_text(
        output / "DATA_CARD.md", render_data_card(domains, summary, output=output)
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="生成完整清单；默认只生成修订预览"
    )
    parser.add_argument(
        "--rephrase-existing",
        action="store_true",
        help="复用已落盘核对结果，仅重写问法并重新打包",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preview", type=Path, default=PREVIEW)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    args = parser.parse_args()
    print(
        json.dumps(
            generate(
                args.output,
                args.preview,
                args.tokenizer,
                full=args.full,
                rephrase_existing=args.rephrase_existing,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
