"""机制讲解样例：原子证据、独立复核与实际引擎检查共同决定哪些文本入库。"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from datagen.knowledge import GAME_VERSION, MECHANISM_EXAM_SYSTEM, MECHANISM_QA_SYSTEM

ROOT = Path(__file__).resolve().parents[2]
PREVIEW = ROOT / "data/knowledge/v0/preview"
DRAFTS = PREVIEW / "explanation_drafts"
BATCHES = {
    "cards_potions": ("explanation_cards_potions.json", "check_cards_potions"),
    "relics_monsters": ("explanation_relics_monsters.json", "check_relics_monsters"),
    "engine": ("explanation_engine.json", "check_engine_explanations"),
}
VERDICTS = {"成立", "不成立", "代码不足以判断"}
SHOW = ("MEMENTO_MORI", "MUMMIFIED_HAND", "FLEX_POTION", "SHRINKER_BEETLE")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def load_drafts(batch: str | None = None) -> list[dict[str, Any]]:
    rows = []
    for name, (filename, _) in BATCHES.items():
        if batch is not None and name != batch:
            continue
        documents = json.loads((DRAFTS / filename).read_text(encoding="utf-8"))
        if not isinstance(documents, list):
            raise TypeError(f"{filename}须为文档数组")
        for document in documents:
            document = dict(document, batch=name)
            if not document.get("claims"):
                raise ValueError(f"{document['entity_id']}没有原子断言")
            rows.append(document)
    keys = [d["entity_id"] for d in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("讲解实体重复")
    ids = [c["id"] for d in rows for c in d["claims"]]
    if len(ids) != len(set(ids)):
        raise ValueError("讲解断言ID重复")
    return rows


@lru_cache(maxsize=64)
def _production_lines(path: str, modified_ns: int, size: int) -> tuple[str, list[str]]:
    from datagen.knowledge.source import production_rust

    text = Path(path).read_text(encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest(), production_rust(text).splitlines()


def checked_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not evidence:
        raise ValueError("断言没有源码证据")
    result = []
    for source in evidence:
        path = (ROOT / source["path"]).resolve()
        if (
            not path.is_relative_to(ROOT / "third_party/spire-mentor/sts2-rs/crates")
            or path.suffix != ".rs"
        ):
            raise ValueError("证据必须来自模拟器Rust源码")
        stat = path.stat()
        digest, lines = _production_lines(str(path), stat.st_mtime_ns, stat.st_size)
        start, end = source["start_line"], source["end_line"]
        if (
            type(start) is not int
            or type(end) is not int
            or not 1 <= start <= end <= len(lines)
        ):
            raise ValueError("源码证据行号无效")
        code = "\n".join(lines[start - 1 : end])
        quote = source.get("quote", "")
        if (
            not isinstance(quote, str)
            or len(quote.strip()) < 8
            or re.sub(r"\s+", "", quote) not in re.sub(r"\s+", "", code)
        ):
            raise ValueError(
                f"证据引文不在生产代码范围内：{source['path']}:{start}—{end}"
            )
        result.append({**source, "source_sha256": digest, "code": code})
    return result


def review_items(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for doc in documents:
        evidence = [e for claim in doc["claims"] for e in claim["evidence"]]
        drafts: list[dict[str, Any]] = [
            {
                "id": doc["entity_id"] + "__summary",
                "kind": "summary",
                "statement": doc["summary"],
                "evidence": evidence,
            }
        ]
        for claim in doc["claims"]:
            if not 1 <= len(claim.get("train_qa", [])) <= 2:
                raise ValueError(f"{claim['id']}应派生1—2条问答")
            question = claim["exam"]
            if (
                set(question["choices"]) != set("ABCD")
                or len(set(question["choices"].values())) != 4
                or question["answer"] not in question["choices"]
            ):
                raise ValueError(f"{claim['id']}应派生四选一题")
            if any(
                re.search(
                    r"选项[ABCD]|[ABCD][和与或、][ABCD]|以上(?:全部|都)|上述所有", value
                )
                for value in question["choices"].values()
            ):
                raise ValueError("选择题选项不能依赖打乱前的字母或相对位置")
            drafts.append(
                {
                    "id": claim["id"],
                    "kind": "claim",
                    "statement": claim["text"],
                    "evidence": claim["evidence"],
                }
            )
            for i, qa in enumerate(claim["train_qa"]):
                drafts.append(
                    {
                        "id": f"{claim['id']}__qa{i}",
                        "kind": "qa",
                        "statement": f"问题：{qa['question']}\n正确回答：{qa['answer']}",
                        "evidence": claim["evidence"],
                    }
                )
            drafts.append(
                {
                    "id": claim["id"] + "__exam",
                    "kind": "exam",
                    "statement": f"问题：{question['question']}\n选项：{_json(question['choices'])}\n唯一正确选项：{question['answer']}；其他三个选项均不符合题意。",
                    "evidence": claim["evidence"],
                }
            )
        for item in drafts:
            proof = checked_evidence(item["evidence"])
            evidence_for_hash = [
                {
                    k: s[k]
                    for k in (
                        "path",
                        "start_line",
                        "end_line",
                        "quote",
                        "source_sha256",
                    )
                }
                for s in proof
            ]
            item = {
                **item,
                "entity_id": doc["entity_id"],
                "game_version": GAME_VERSION,
                "evidence": proof,
            }
            fingerprint_payload = {
                "statement": item["statement"],
                "evidence": evidence_for_hash,
            }
            if item["kind"] in ("qa", "exam"):
                item["system_prompt"] = (
                    MECHANISM_QA_SYSTEM
                    if item["kind"] == "qa"
                    else MECHANISM_EXAM_SYSTEM
                )
                fingerprint_payload["system_prompt"] = item["system_prompt"]
            item["fingerprint"] = _hash(fingerprint_payload)
            items.append(item)
    if len({i["id"] for i in items}) != len(items):
        raise ValueError("复核条目ID重复")
    return items


def prepare_review(batch: str, output: Path = PREVIEW) -> Path:
    items = review_items(load_drafts(batch))
    path = output / "explanation_review_inputs" / f"{batch}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    sources = {}
    compact = []
    for item in items:
        references = []
        for proof in item["evidence"]:
            source_id = _hash(
                {
                    k: proof[k]
                    for k in ("path", "start_line", "end_line", "source_sha256")
                }
            )[:16]
            sources[source_id] = {k: v for k, v in proof.items() if k != "quote"}
            references.append({"source_id": source_id, "quote": proof["quote"]})
        compact_item = {k: v for k, v in item.items() if k != "system_prompt"}
        if item["kind"] in ("qa", "exam"):
            compact_item["question_system"] = item["kind"]
        compact.append({**compact_item, "evidence": references})
    path.write_text(
        json.dumps(
            {
                "game_version": GAME_VERSION,
                "question_systems": {
                    "qa": MECHANISM_QA_SYSTEM,
                    "exam": MECHANISM_EXAM_SYSTEM,
                },
                "sources": sources,
                "items": compact,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def load_reviews(directory: Path) -> list[dict[str, Any]]:
    decisions = []
    for path in sorted(directory.rglob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        records = value.get("items", []) if isinstance(value, dict) else value
        for row in records:
            if row.get("verdict") not in VERDICTS or not row.get("reason"):
                raise ValueError(f"复核结论无效：{path}")
            decisions.append({**row, "review_file": path.name})
    if not decisions:
        raise ValueError("机制讲解尚无独立复核结果")
    return decisions


def run_engine_checks() -> dict[str, dict[str, Any]]:
    results = {}
    for _, module in BATCHES.values():
        values = importlib.import_module(f"datagen.knowledge.{module}").run_checks()
        if results.keys() & values.keys():
            raise ValueError("机制检查ID重复")
        for key, value in values.items():
            if value.get("game_version") != GAME_VERSION:
                raise ValueError(f"{key}检查没有固定版本")
        results.update(values)
    return results


def session_usage(path: Path) -> dict[str, Any]:
    """仅汇总模型usage；不保存会话正文、工具参数或密钥。"""
    totals = dict.fromkeys(
        ("input", "output", "cacheRead", "cacheWrite", "reasoning", "totalTokens"), 0
    )
    models, messages = set(), 0
    raw = path.read_bytes()
    for line in raw.decode().splitlines():
        record = json.loads(line)
        message = record.get("message", {})
        if message.get("role") != "assistant" or not message.get("usage"):
            continue
        usage = message["usage"]
        for key in totals:
            number = usage.get(key, 0)
            if type(number) is not int or number < 0:
                raise ValueError(f"模型usage.{key}无效")
            totals[key] += number
        models.add(f"{message.get('provider')}/{message.get('model')}")
        messages += 1
    if not messages or not totals["totalTokens"]:
        raise ValueError("会话没有可读取的实际模型usage")
    return {
        "usage": totals,
        "models": sorted(models),
        "model_calls": messages,
        "session_id": path.stem,
        "session_sha256": hashlib.sha256(raw).hexdigest(),
    }


def model_budget(
    documents: list[dict[str, Any]], manifest: list[dict[str, Any]]
) -> dict[str, Any]:
    from datagen.knowledge.generate import COUNTS

    per_entity = {
        d["entity_id"]: {
            "draft": 0.0,
            "review": 0.0,
            "input": 0.0,
            "output": 0.0,
            "cacheRead": 0.0,
            "cacheWrite": 0.0,
        }
        for d in documents
    }
    draft_sessions = {e.get("session_id") for e in manifest if e["stage"] == "draft"}
    review_sessions = {e.get("session_id") for e in manifest if e["stage"] == "review"}
    if None in draft_sessions | review_sessions or draft_sessions & review_sessions:
        raise ValueError("撰写和独立复核必须来自不同的实际会话")
    for entry in manifest:
        identities = entry["entity_ids"]
        if not identities or entry["stage"] not in ("draft", "review"):
            raise ValueError("usage记录缺少阶段或分摊实体")
        usage = entry["usage"]
        if not usage.get("totalTokens"):
            raise ValueError("禁止用0代替缺失的模型usage")
        for identity in identities:
            per_entity[identity][entry["stage"]] += usage["totalTokens"] / len(
                identities
            )
            for key in ("input", "output", "cacheRead", "cacheWrite"):
                per_entity[identity][key] += usage.get(key, 0) / len(identities)
    for identity, row in per_entity.items():
        if not row["draft"] or not row["review"]:
            raise ValueError(f"{identity}缺少写作或独立复核usage")
        row["total"] = row["draft"] + row["review"]
        row["noncached_and_output"] = row["input"] + row["output"]
    projected = {}
    for category, population in COUNTS.items():
        identities = [d["entity_id"] for d in documents if d["category"] == category]
        total = sum(per_entity[i]["total"] for i in identities)
        projected[category] = {
            "sample_entities": len(identities),
            "population": population,
            "mean_tokens": total / len(identities),
            "projected_tokens": round(total / len(identities) * population),
            "projected_noncached_and_output": round(
                sum(per_entity[i]["noncached_and_output"] for i in identities)
                / len(identities)
                * population
            ),
            "projected_cache_read": round(
                sum(per_entity[i]["cacheRead"] for i in identities)
                / len(identities)
                * population
            ),
            "projected_output": round(
                sum(per_entity[i]["output"] for i in identities)
                / len(identities)
                * population
            ),
        }
    budget: dict[str, Any] = {
        "per_entity": per_entity,
        "by_category": projected,
        "projected_entity_tokens": sum(
            r["projected_tokens"] for r in projected.values()
        ),
        "projected_noncached_and_output_tokens": sum(
            r["projected_noncached_and_output"] for r in projected.values()
        ),
        "entity_noncached_and_output_tokens": sum(
            per_entity[d["entity_id"]]["noncached_and_output"]
            for d in documents
            if d["category"] != "engine"
        ),
        "entity_cache_read_tokens": sum(
            per_entity[d["entity_id"]]["cacheRead"]
            for d in documents
            if d["category"] != "engine"
        ),
        "entity_output_tokens": sum(
            per_entity[d["entity_id"]]["output"]
            for d in documents
            if d["category"] != "engine"
        ),
        "entity_model_tokens": sum(
            per_entity[d["entity_id"]]["total"]
            for d in documents
            if d["category"] != "engine"
        ),
        "engine_model_tokens": sum(
            per_entity[d["entity_id"]]["total"]
            for d in documents
            if d["category"] == "engine"
        ),
        "allocation": "专用撰写与独立复核子会话的实际usage，按同批实体数均摊；含证据检索、检查代码和测试修正，含缓存读取，不含调度主会话；全量按类别均值线性外推。",
        "sessions": manifest,
    }
    for key in (
        "entity_model_tokens",
        "entity_noncached_and_output_tokens",
        "entity_cache_read_tokens",
        "entity_output_tokens",
        "engine_model_tokens",
    ):
        budget[key] = round(budget[key])
    return budget


@lru_cache(maxsize=4)
def _characters(category: str) -> dict[str, str]:
    if category == "engine":
        return {}
    path = ROOT / "gamedb" / GAME_VERSION / f"{category}.json"
    return {
        row["id"]: row.get("character") or row.get("pool") or "shared"
        for row in json.loads(path.read_text(encoding="utf-8"))
    }


def assemble(
    documents: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    checks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    from datagen.knowledge.generate import qa_row

    items = review_items(documents)
    current = {(item["id"], item["fingerprint"]): item for item in items}
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for decision in decisions:
        key = decision["id"], decision["fingerprint"]
        if (
            key in current
            and decision.get("statement", current[key]["statement"])
            != current[key]["statement"]
        ):
            raise ValueError(f"{decision['id']}复核原文与指纹不对应")
        if (
            key in current
            and key in index
            and index[key]["verdict"] != decision["verdict"]
        ):
            raise ValueError(f"{decision['id']}同一指纹存在冲突复核，必须核对后重审")
        index[key] = decision
    reviews = {}
    for item in items:
        key = item["id"], item["fingerprint"]
        if key not in index:
            raise ValueError(f"{item['id']}内容尚未获得对应版本的独立复核")
        reviews[item["id"]] = index[key]
    final, qa, exam, statistics = [], [], [], []
    for document in documents:
        character = _characters(document["category"]).get(
            document["entity_id"], "shared"
        )
        retained, rejected = [], []
        for claim in document["claims"]:
            review = reviews[claim["id"]]
            approved_qa = [
                (i, pair)
                for i, pair in enumerate(claim["train_qa"])
                if reviews[f"{claim['id']}__qa{i}"]["verdict"] == "成立"
            ]
            rule_exam_review = reviews[claim["id"] + "__exam"]
            reason = review["reason"] if review["verdict"] != "成立" else ""
            if not approved_qa or rule_exam_review["verdict"] != "成立":
                reason = reason or "派生问答或选择题未通过独立复核"
            evidence = checked_evidence(claim["evidence"])
            check_id = claim.get("engine_check")
            actual = checks.get(check_id) if check_id else None
            if check_id and (actual is None or actual.get("passed") is not True):
                reason = reason or "引擎检查未通过"
            if not check_id and not claim.get("engine_check_reason"):
                raise ValueError(f"{claim['id']}未记录未实证原因")
            if reason:
                rejected.append(
                    {
                        "id": claim["id"],
                        "reason": reason,
                        "review": review,
                        "engine_check": actual,
                    }
                )
                continue
            retained.append(
                {
                    **claim,
                    "evidence": [
                        {k: v for k, v in s.items() if k != "code"} for s in evidence
                    ],
                    "review": review,
                    "engine_result": actual,
                    "approved_qa": approved_qa,
                }
            )
        if not retained:
            raise ValueError(
                f"{document['entity_id']}没有通过复核的规则，需改写后重新复核"
            )
        summary_review = reviews[document["entity_id"] + "__summary"]
        summary = (
            document["summary"]
            if summary_review["verdict"] == "成立"
            else retained[0]["text"]
        )
        body = f"# {document['title']}：机制讲解\n\n{summary}\n\n" + "\n".join(
            "- " + c["text"] for c in retained
        )
        final.append(
            {
                "id": "explanation/" + document["entity_id"],
                "sample_type": "mechanism_explanation",
                "loss_mode": "full_text",
                "text": body,
                "metadata": {
                    "game_version": GAME_VERSION,
                    "entity_id": document["entity_id"],
                    "category": document["category"],
                    "character": character,
                    "claims": retained,
                    "summary_review": summary_review,
                    "summary_origin": "reviewed_summary"
                    if summary_review["verdict"] == "成立"
                    else retained[0]["id"],
                    "rejected_claims": rejected,
                },
            }
        )
        for claim in retained:
            for i, pair in claim["approved_qa"]:
                entity = {
                    "id": document["entity_id"],
                    "category": document["category"],
                    "character": character,
                }
                row = qa_row(
                    f"explanation/{claim['id']}/qa{i}",
                    entity,
                    pair["question"],
                    pair["answer"],
                    claim["evidence"],
                    "mechanism_explanation",
                )
                row["prompt"][0]["content"] = MECHANISM_QA_SYSTEM
                row["metadata"].update(
                    claim_id=claim["id"],
                    review=reviews[f"{claim['id']}__qa{i}"],
                    engine_result=claim["engine_result"],
                )
                qa.append(row)
            choice = claim["exam"]
            correct = choice["choices"][choice["answer"]]
            values = list(choice["choices"].values())
            shift = int(_hash(claim["id"])[0:8], 16) % 4
            values = values[shift:] + values[:shift]
            choices = dict(zip("ABCD", values, strict=True))
            exam.append(
                {
                    "id": "explanation/" + claim["id"] + "/exam",
                    "category": document["category"],
                    "entity_id": document["entity_id"],
                    "character": character,
                    "question_type": "mechanism_explanation",
                    "question": choice["question"],
                    "choices": choices,
                    "answer": next(k for k, v in choices.items() if v == correct),
                    "metadata": {
                        "game_version": GAME_VERSION,
                        "claim_id": claim["id"],
                        "answer_sources": claim["evidence"],
                        "review": reviews[claim["id"] + "__exam"],
                        "engine_result": claim["engine_result"],
                    },
                }
            )
        entity_claims = [c for c in retained]
        statistics.append(
            {
                "entity_id": document["entity_id"],
                "category": document["category"],
                "title": document["title"],
                "draft_claims": len(document["claims"]),
                "retained_claims": len(retained),
                "engine_verified_claims": sum(
                    c["engine_result"] is not None for c in entity_claims
                ),
                "review_submitted_claims": sum(
                    d.get("kind") == "claim"
                    and d.get("entity_id") == document["entity_id"]
                    for d in index.values()
                ),
                "review_rejected_claims": sum(
                    d.get("kind") == "claim"
                    and d.get("entity_id") == document["entity_id"]
                    and d["verdict"] != "成立"
                    for d in index.values()
                ),
                "review_rejection_reasons": [
                    {
                        "id": d["id"],
                        "fingerprint": d["fingerprint"],
                        "reason": d["reason"],
                    }
                    for d in index.values()
                    if d.get("entity_id") == document["entity_id"]
                    and d.get("kind") == "claim"
                    and d["verdict"] != "成立"
                ],
                "excluded_claims": rejected,
                "derived_rejections": [
                    {
                        "id": item["id"],
                        "verdict": reviews[item["id"]]["verdict"],
                        "reason": reviews[item["id"]]["reason"],
                    }
                    for item in items
                    if item["entity_id"] == document["entity_id"]
                    and item["kind"] != "claim"
                    and reviews[item["id"]]["verdict"] != "成立"
                ],
            }
        )
    if {r["prompt"][1]["content"] for r in qa} & {r["question"] for r in exam}:
        raise ValueError("讲解派生训练题与闭卷题题面重叠")
    return {
        "documents": final,
        "qa": qa,
        "exam": exam,
        "per_entity": statistics,
        "system_prompt": MECHANISM_QA_SYSTEM,
    }


def build_explanations(output: Path, count: Callable[[str], int]) -> dict[str, Any]:
    from datagen.knowledge.generate import write_jsonl

    documents = load_drafts()
    categories = Counter(d["category"] for d in documents)
    if categories != Counter(
        {"cards": 5, "relics": 5, "potions": 5, "monsters": 5, "engine": 3}
    ):
        raise ValueError("讲解样例固定为20实体和3个引擎主题")
    decisions = load_reviews(output / "preview/explanation_reviews")
    checks = run_engine_checks()
    assembled = assemble(documents, decisions, checks)
    usage = json.loads(
        (output / "preview/explanation_usage.json").read_text(encoding="utf-8")
    )
    budget = model_budget(documents, usage)
    entity_stats = [s for s in assembled["per_entity"] if s["category"] != "engine"]
    total = sum(s["retained_claims"] for s in entity_stats)
    empirical = sum(s["engine_verified_claims"] for s in entity_stats)
    submitted = sum(s["review_submitted_claims"] for s in entity_stats)
    rejected = sum(s["review_rejected_claims"] for s in entity_stats)
    report = {
        "entity_assertions": total,
        "engine_verified": {
            "numerator": empirical,
            "denominator": total,
            "fraction": empirical / total,
        },
        "review_rejections": {
            "numerator": rejected,
            "denominator": submitted,
            "fraction": rejected / submitted,
        },
        "engine_theme_assertions": sum(
            s["retained_claims"]
            for s in assembled["per_entity"]
            if s["category"] == "engine"
        ),
        "engine_theme_verified": sum(
            s["engine_verified_claims"]
            for s in assembled["per_entity"]
            if s["category"] == "engine"
        ),
        "per_entity": assembled["per_entity"],
        "model_budget": budget,
        "length_tokens": {
            key: {
                "rows": len(assembled[key]),
                "tokens": sum(
                    count(r["text"])
                    if key == "documents"
                    else count(
                        "\n".join(m["content"] for m in r["prompt"] + r["completion"])
                    )
                    if key == "qa"
                    else count(r["question"] + _json(r["choices"]))
                    for r in assembled[key]
                ),
            }
            for key in ("documents", "qa", "exam")
        },
        "reviewed_items": len(review_items(documents)),
        "question_systems": {
            "training": MECHANISM_QA_SYSTEM,
            "exam": MECHANISM_EXAM_SYSTEM,
        },
        "check_results": checks,
        "batch_execution": "按类别每批5—10个实体开启新的撰写会话，生成原子断言与源码证据；对应检查在单进程CPU夹具执行。把断言、派生题与源码证据交给全新的独立复核会话，按内容指纹绑定结论；未通过项删除或改写后重新复核。逐批落盘并汇总usage，CPU并行进程不超过32。",
    }
    for key, filename in (
        ("documents", "explanations.jsonl"),
        ("qa", "explanation_qa.jsonl"),
        ("exam", "explanation_exam.jsonl"),
    ):
        write_jsonl(output / "preview" / filename, assembled[key])
    (output / "preview/explanation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "preview/explanation_manifest.json").write_text(
        _json(
            {
                "training_files": ["explanations.jsonl", "explanation_qa.jsonl"],
                "exam_file": "explanation_exam.jsonl",
                "loss_modes": {
                    "mechanism_explanation": "full_text",
                    "qa": "completion_only",
                },
                "stage": "preview",
                "documents": len(assembled["documents"]),
                "qa": len(assembled["qa"]),
                "exam": len(assembled["exam"]),
                "trainer_ready": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return {**assembled, "report": report}


def append_preview(path: Path, result: dict[str, Any]) -> None:
    from datagen.knowledge.generate import LABELS, _table

    report = result["report"]
    engine_id = next(
        d["metadata"]["entity_id"]
        for d in result["documents"]
        if d["metadata"]["category"] == "engine"
    )
    lines = [
        "## 大模型撰写并独立复核的机制讲解",
        "包含20个实体和3个公共主题。本节展示计算型卡牌、遗物、药水、敌人各1个完整例子及1个公共主题；其余讲解、派生题、源码证据、实证结果与复核记录保存在 `data/knowledge/v0/preview/`。",
    ]
    ratio, rejection = report["engine_verified"], report["review_rejections"]
    lines.append(
        f"20个实体保留{report['entity_assertions']}条原子断言；引擎实证{ratio['numerator']}/{ratio['denominator']}（{ratio['fraction']:.2%}，分母为保留断言）；复核否决{rejection['numerator']}/{rejection['denominator']}（{rejection['fraction']:.2%}，分母为提交复核的原子断言版本，包含改写重审）。概括句和派生题另行复核。"
    )
    budget = report["model_budget"]
    lines.extend(
        [
            f"3个公共主题另保留{report['engine_theme_assertions']}条原子断言，有引擎实证{report['engine_theme_verified']}/{report['engine_theme_assertions']}（分母为公共主题保留断言）。",
            "讲解派生题共用以下系统约定；复核使用的提示与实际训练、评测提示按同一指纹绑定：",
            MECHANISM_QA_SYSTEM,
            "讲解使用独立清单explanation_manifest.json，基础三份消融配置保持原有问答和源码组成。",
            f"20个实体的实际写作与复核用量合计{budget['entity_model_tokens']:,} token，其中缓存读取{budget['entity_cache_read_tokens']:,}，非缓存输入加输出{budget['entity_noncached_and_output_tokens']:,}，输出占{budget['entity_output_tokens']:,} token。",
            "撰写与复核模型："
            + "、".join(
                sorted(
                    {
                        model
                        for session in budget["sessions"]
                        for model in session["models"]
                    }
                )
            ),
        ]
    )
    lines.append(
        _table(
            [
                "实体／主题",
                "原子送审版本",
                "保留",
                "引擎实证",
                "原子复核否决",
                "写作模型token约",
                "复核模型token约",
                "非缓存输入＋输出约",
            ],
            [
                [
                    s["title"],
                    s["review_submitted_claims"],
                    s["retained_claims"],
                    s["engine_verified_claims"],
                    s["review_rejected_claims"],
                    round(budget["per_entity"][s["entity_id"]]["draft"]),
                    round(budget["per_entity"][s["entity_id"]]["review"]),
                    round(budget["per_entity"][s["entity_id"]]["noncached_and_output"]),
                ]
                for s in report["per_entity"]
            ],
        )
    )
    lines.extend(
        [
            budget["allocation"],
            _table(
                [
                    "类别",
                    "样例实体",
                    "第一批实体",
                    "每实体模型token约",
                    "全量模型token估算（含缓存）",
                    "其中非缓存输入＋输出",
                ],
                [
                    [
                        LABELS[k],
                        v["sample_entities"],
                        v["population"],
                        round(v["mean_tokens"]),
                        v["projected_tokens"],
                        v["projected_noncached_and_output"],
                    ]
                    for k, v in budget["by_category"].items()
                ],
            ),
            f"第一批1,072个实体的写作加复核模型用量估算：{budget['projected_entity_tokens']:,} token（含缓存读取），其中非缓存输入加输出约{budget['projected_noncached_and_output_tokens']:,} token。公共主题本轮实际消耗{round(budget['engine_model_tokens']):,}模型token，单列统计。",
            "### 全量批处理方案",
            report["batch_execution"],
        ]
    )
    rejections = [
        s
        for s in report["per_entity"]
        if s["excluded_claims"] or s["derived_rejections"]
    ]
    if rejections:
        lines.append("### 复核删除项")
        for s in rejections:
            for row in s["excluded_claims"]:
                lines.append(f"- {s['title']}：{row['reason']}")
            for row in s["derived_rejections"]:
                lines.append(f"- {s['title']}派生文本：{row['reason']}")
    for identity in (*SHOW, engine_id):
        document = next(
            d for d in result["documents"] if d["metadata"]["entity_id"] == identity
        )
        lines.extend([document["text"], "### 讲解派生训练问答"])
        for row in result["qa"]:
            if row["metadata"]["entity_id"] == identity:
                lines.extend(
                    [
                        "**" + row["prompt"][1]["content"] + "**",
                        row["completion"][0]["content"],
                    ]
                )
        lines.append("### 讲解派生闭卷题")
        for row in result["exam"]:
            if row["entity_id"] == identity:
                lines.extend(
                    [
                        row["question"],
                        "\n".join(f"- {k}. {v}" for k, v in row["choices"].items()),
                        "标准答案：`" + _json({"答案": row["answer"]}) + "`",
                    ]
                )
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n\n" + "\n\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-review", choices=list(BATCHES))
    args = parser.parse_args()
    if args.prepare_review:
        print(prepare_review(args.prepare_review))
    else:
        from datagen.knowledge.generate import token_counter

        result = build_explanations(
            ROOT / "data/knowledge/v0",
            token_counter(ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"),
        )
        print(
            json.dumps(
                {
                    k: result["report"][k]
                    for k in (
                        "entity_assertions",
                        "engine_verified",
                        "review_rejections",
                    )
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
