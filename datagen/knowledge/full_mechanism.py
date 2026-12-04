"""GPT 固定材料机制讲解：50 实体试跑、独立复核、CPU 实证与全量交付。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from datagen.knowledge import lean_pipeline as lean
from datagen.knowledge.auto_checks import bind_checks
from datagen.knowledge.generate import token_counter, training_text, write_jsonl

ROOT = lean.ROOT
OUTPUT = ROOT / "data/knowledge/v0/full_mechanism"
COUNTS = {"cards": 595, "relics": 298, "potions": 64, "monsters": 116}
PILOT_COUNTS = {"cards": 28, "relics": 14, "potions": 4, "monsters": 4}
BUDGET = 100_000_000
LABELS = {
    "cards": "卡牌",
    "relics": "遗物",
    "potions": "药水",
    "monsters": "敌人／生物",
}
Record = dict[str, Any]


def sha(value: Any) -> str:
    return hashlib.sha256(lean.compact(value).encode()).hexdigest()


def guard_output(directory: Path) -> Path:
    directory = directory.resolve()
    if not directory.is_relative_to(OUTPUT):
        raise ValueError("只允许写入 data/knowledge/v0/full_mechanism")
    return directory


def freeze(path: Path, value: Any) -> None:
    if path.exists():
        if lean.load(path) != value:
            raise ValueError(f"冻结文件已有不同内容：{path}")
    else:
        lean.dump(path, value)


def prepare(directory: Path = OUTPUT) -> Record:
    from datagen.knowledge.mechanism_materials import prepare_materials

    guard_output(directory)
    material_path = directory / "materials.json"
    if material_path.exists():
        materials = lean.load(material_path)
    else:
        materials = prepare_materials()
        if Counter(m["category"] for m in materials) != Counter(COUNTS):
            raise ValueError("全量实体计数不符")
        materials.sort(
            key=lambda m: (list(COUNTS).index(m["category"]), m["entity_id"])
        )
        for i, material in enumerate(materials):
            material["short_answer_count"] = 1 + i % 2
            for evidence in material["evidence"]:
                evidence["sha256"] = hashlib.sha256(
                    (ROOT / evidence["path"]).read_bytes()
                ).hexdigest()
        freeze(material_path, materials)
    if Counter(m["category"] for m in materials) != Counter(COUNTS):
        raise ValueError("冻结全量实体计数不符")
    rng = random.Random(20261116)
    pilot = []
    for category, count in PILOT_COUNTS.items():
        pilot.extend(
            {"category": category, "entity_id": entity_id}
            for entity_id in rng.sample(
                [m["entity_id"] for m in materials if m["category"] == category], count
            )
        )
    pilot_set = {(m["category"], m["entity_id"]) for m in pilot}
    pilot_training_eligible = not (directory / "pilot_excluded.json").exists()
    plan = {
        "game_version": "v0.111.0",
        "counts": COUNTS,
        "entities": sum(COUNTS.values()),
        "pilot_counts": PILOT_COUNTS,
        "pilot_entities": pilot,
        "remaining_entities": [
            {"category": m["category"], "entity_id": m["entity_id"]}
            for m in materials
            if not pilot_training_eligible
            or (m["category"], m["entity_id"]) not in pilot_set
        ],
        "materials_sha256": sha(materials),
        "pilot_training_eligible": pilot_training_eligible,
        "budget_tokens": BUDGET,
        "writer_samples_per_entity": 1,
        "review_independent": True,
        "gpu_usage": False,
        "retries": 0,
    }
    freeze(directory / "plan.json", plan)
    return plan


def packet_for(materials: list[Record], batch_id: str) -> Record:
    return {
        "batch_id": batch_id,
        "question_policy": "player_v2",
        "game_version": "v0.111.0",
        "auto_checks": True,
        "materials": copy.deepcopy(materials),
    }


def batches(materials: list[Record]) -> list[list[Record]]:
    from datagen.knowledge.mechanism_contract import writer_messages

    groups: list[list[Record]] = []
    pending: list[Record] = []
    for material in materials:
        trial = [*pending, material]
        too_large = len(trial) > 5 or len({row["entity_id"] for row in trial}) < len(
            trial
        )
        if not too_large:
            try:
                writer_messages(packet_for(trial, "size_check"))
            except ValueError as exc:
                if "请求超过" not in str(exc):
                    raise
                too_large = True
        if pending and too_large:
            groups.append(pending)
            pending = [material]
        else:
            pending = trial
        # Never truncate evidence. Oversize individual entities need source extraction fixes.
        lean.check_input(writer_messages(packet_for(pending, "size_check")))
    if pending:
        groups.append(pending)
    return groups


def receipts(directory: Path) -> list[Record]:
    result = []
    for path in sorted(directory.rglob("*.receipt.json")):
        value = lean.load(path)
        result.append({**value, "receipt_path": str(path.relative_to(directory))})
    return result


def usage_total(directory: Path) -> int:
    total = 0
    for receipt in receipts(directory):
        value = receipt.get("usage", {}).get("totalTokens")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(
                f"回执缺少真实usage，停止新请求：{receipt['receipt_path']}"
            )
        total += value
    return total


def assert_settled(directory: Path) -> None:
    for marker in directory.rglob("started.json"):
        started = lean.load(marker)
        receipt_path = marker.parent / f"{started['request_id']}.receipt.json"
        if not receipt_path.exists():
            raise ValueError(f"存在未结算请求，核对账单前禁止新请求：{marker}")


def budget_used(directory: Path) -> int:
    total = usage_total(directory)
    overhead_path = directory / "usage_overhead.json"
    if overhead_path.exists():
        overhead = lean.load(overhead_path)["usage"]["totalTokens"]
        if not isinstance(overhead, int) or overhead < 0:
            raise ValueError("工程与调度实际用量缺失")
        total += overhead
    return total


def call(messages: list[Record], directory: Path, request_id: str) -> Record:
    from datagen.knowledge.mechanism_rpc import run_request

    receipt_path = directory / request_id / f"{request_id}.receipt.json"
    if not receipt_path.exists() and budget_used(directory.parent) >= BUDGET:
        raise ValueError("实际累计token达到1亿，停止新请求")
    result = run_request(messages, directory, request_id, thinking="high")
    if result.get("status") not in {"success", "completed", "ok"}:
        raise RuntimeError(
            f"GPT 请求失败（回执已保留）：{request_id}: {result.get('errors', result.get('status'))}"
        )
    return result["response"]


def filter_structural(packet: Record, draft: Record) -> tuple[Record, list[Record]]:
    """结构无效候选整条拒绝，原稿不修复；其他候选继续独审。"""
    from datagen.knowledge.mechanism_contract import _candidate_errors

    lean.validate_draft(
        packet, {"documents": [{**doc, "claims": []} for doc in draft["documents"]]}
    )
    clean = copy.deepcopy(draft)
    materials = {row["entity_id"]: row for row in packet["materials"]}
    rejected = []
    for original, doc in zip(draft["documents"], clean["documents"], strict=True):
        doc["claims"] = []
        for claim in original["claims"]:
            errors = _candidate_errors(
                packet, draft, original, claim, materials[original["entity_id"]]
            )
            if errors:
                kind = (
                    "structural_reference"
                    if any("引用" in error for error in errors)
                    else "exam_error"
                    if any("exam" in error for error in errors)
                    else "structural_error"
                )
                rejected.append(
                    {
                        "entity_id": original["entity_id"],
                        "claim": copy.deepcopy(claim),
                        "review": {
                            "factual_verdict": "未复核：结构先验拒绝",
                            "error_kinds": [kind],
                        },
                        "error_kinds": [kind],
                        "reason": "；".join(errors),
                        "engine_results": [],
                        "prevalidation_rejected": True,
                    }
                )
            else:
                doc["claims"].append(copy.deepcopy(claim))
    lean.validate_draft(packet, clean)
    return clean, rejected


def add_structural_rejections(
    result: Record, entity_id: str, rejected: list[Record]
) -> Record:
    local = [row for row in rejected if row["entity_id"] == entity_id]
    if not local:
        return result
    result["rejected"].extend(copy.deepcopy(local))
    for row in result["per_entity"]:
        if row["entity_id"] == entity_id:
            row["submitted"] += len(local)
            counts = Counter(row.get("error_kinds", {}))
            counts.update(kind for failure in local for kind in failure["error_kinds"])
            row["error_kinds"] = dict(counts)
    return result


def process_batch(
    materials: list[Record], phase: str, index: int, directory: Path
) -> Record:
    from datagen.knowledge.mechanism_contract import (
        assemble,
        check_review_input,
        review_messages,
        writer_messages,
    )

    batch_id = f"{phase}_{index:04d}"
    target = directory / phase / batch_id
    done = target / "result.json"
    if done.exists():
        return lean.load(done)
    packet = packet_for(materials, batch_id)
    freeze(target / "packet.json", packet)
    draft = call(writer_messages(packet), directory / "rpc", f"{batch_id}.writer")
    freeze(target / "draft.raw.json", draft)
    checked_packet_path = target / "packet.checked.json"
    if checked_packet_path.exists():
        packet = lean.load(checked_packet_path)
        draft = lean.load(target / "draft.checked.json")
    else:
        draft = copy.deepcopy(draft)
        # Contract order: bind inline specs -> execute -> validate references -> independent review.
        bind_checks(packet, draft)
        freeze(target / "draft.checked.json", draft)
        freeze(checked_packet_path, packet)
    draft, structural = filter_structural(packet, draft)
    freeze(target / "draft.reviewable.json", draft)
    freeze(target / "prevalidation_rejected.json", structural)
    # Independent reviews use a complete entity's material and all its candidates,
    # with no writer conversation or chain of thought. This bounds context size.
    results = []
    docs = {doc["entity_id"]: doc for doc in draft["documents"]}
    for material in packet["materials"]:
        entity_id = material["entity_id"]
        part = {
            **packet,
            "materials": [material],
            "generated_checks": [
                c
                for c in packet.get("generated_checks", [])
                if c["entity_id"] == entity_id
            ],
        }
        part_draft = {"documents": [docs[entity_id]]}
        messages = review_messages(part, part_draft)
        check_review_input(messages)
        review_id = f"{batch_id}.review.{entity_id.lower()}"
        review = call(messages, directory / "rpc", review_id)
        freeze(target / f"{entity_id}.review.json", review)
        result = add_structural_rejections(
            assemble(part, part_draft, review), entity_id, structural
        )
        freeze(target / f"{entity_id}.result.json", result)
        results.append(result)
    merged = {
        key: [row for result in results for row in result[key]]
        for key in ("documents", "rejected", "per_entity")
    }
    freeze(done, merged)
    return merged


def run(phase: str, directory: Path = OUTPUT, workers: int = 12) -> Record:
    guard_output(directory)
    plan = lean.load(directory / "plan.json")
    materials = lean.load(directory / "materials.json")
    if sha(materials) != plan["materials_sha256"]:
        raise ValueError("冻结材料指纹不符")
    if phase == "remaining":
        projection = lean.load(directory / "pilot_projection.json")
        if (
            projection["entities_completed"] != 50
            or projection.get(
                "projected_all_including_known_overhead",
                projection["projected_with_20pct_reserve"],
            )
            > BUDGET
        ):
            raise ValueError("50实体试跑未完成或全量外推超过1亿token，停止")
    keys = "pilot_entities" if phase == "pilot" else "remaining_entities"
    selected = {(m["category"], m["entity_id"]) for m in plan[keys]}
    groups = batches(
        [m for m in materials if (m["category"], m["entity_id"]) in selected]
    )
    freeze(
        directory / phase / "batches.json",
        [
            [{"category": m["category"], "entity_id": m["entity_id"]} for m in group]
            for group in groups
        ],
    )
    errors = []
    # Recovery must settle all previous requests before any new paid work.
    assert_settled(directory)
    record_overhead(directory)
    if budget_used(directory) > BUDGET:
        raise ValueError("实际累计token超过1亿，停止")
    # Only the owning thread admits batches and maintains reservations; no locks.
    # 131072 tokens per request is a conservative budget reservation, not an API output cap.
    pending = iter(enumerate(groups))
    next_group = next(pending, None)
    futures: dict[Any, tuple[int, int]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while next_group is not None or futures:
            while next_group is not None and len(futures) < workers and not errors:
                index, group = next_group
                done_path = directory / phase / f"{phase}_{index:04d}" / "result.json"
                request_ids = [
                    f"{phase}_{index:04d}.writer",
                    *[
                        f"{phase}_{index:04d}.review.{material['entity_id'].lower()}"
                        for material in group
                    ],
                ]
                missing_calls = sum(
                    not (
                        directory / "rpc" / identity / f"{identity}.receipt.json"
                    ).exists()
                    for identity in request_ids
                )
                reserve = 0 if done_path.exists() else missing_calls * 131072
                in_flight = sum(value[1] for value in futures.values())
                if budget_used(directory) + in_flight + reserve > BUDGET:
                    if not futures:
                        raise ValueError("含在途预留的预算不足，停止新请求")
                    break
                futures[pool.submit(process_batch, group, phase, index, directory)] = (
                    index,
                    reserve,
                )
                next_group = next(pending, None)
            if not futures:
                break
            completed, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in completed:
                index, _reserve = futures.pop(future)
                try:
                    result = future.result()
                    print(
                        lean.compact(
                            {
                                "phase": phase,
                                "batch": index,
                                "entities": len(result["per_entity"]),
                                "kept": sum(r["kept"] for r in result["per_entity"]),
                            }
                        ),
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001 -- 保存错误，等待在途请求落账后统一失败。
                    errors.append(
                        {"batch": index, "error": f"{type(exc).__name__}: {exc}"}
                    )
                    print(lean.compact({"phase": phase, **errors[-1]}), flush=True)
            if errors:
                next_group = None
    lean.dump(directory / phase / "execution_errors.json", errors)
    report = summarize_phase(directory, phase)
    if errors:
        raise RuntimeError(f"{phase}有{len(errors)}批失败；已保存原始回执，未自动重试")
    return report


def summarize_phase(directory: Path, phase: str) -> Record:
    results = [lean.load(p) for p in sorted((directory / phase).glob("*/result.json"))]
    per_entity = [row for result in results for row in result["per_entity"]]
    report = {
        "phase": phase,
        "entities_completed": len(per_entity),
        "submitted": sum(r["submitted"] for r in per_entity),
        "kept": sum(r["kept"] for r in per_entity),
        "per_entity": per_entity,
        "actual_tokens_all_receipts": usage_total(directory),
    }
    lean.dump(directory / phase / "summary.json", report)
    if phase == "pilot" and len(per_entity) == 50:
        all_receipts = receipts(directory)
        phase_receipts = [
            r for r in all_receipts if str(r.get("request_id", "")).startswith("pilot_")
        ]
        by_entity = {(r["category"], r["entity_id"]): r for r in per_entity}
        allocated: Counter[str] = Counter()
        groups = lean.load(directory / phase / "batches.json")
        for receipt in phase_receipts:
            request_id = receipt["request_id"]
            batch_index = int(request_id.split(".")[0].split("_")[-1])
            entities = groups[batch_index]
            if ".review." in request_id:
                suffix = request_id.split(".review.")[1]
                entities = [
                    row for row in entities if row["entity_id"].lower() == suffix
                ]
            if not entities:
                raise ValueError("试跑账单无法归属实体")
            for entity in entities:
                allocated[entity["category"]] += receipt["usage"]["totalTokens"] / len(
                    entities
                )
        projection = {}
        for category, total_entities in COUNTS.items():
            denominator = sum(r["category"] == category for r in by_entity.values())
            if not denominator:
                raise ValueError("试跑缺类别")
            mean = allocated[category] / denominator
            projection[category] = {
                "pilot_entities": denominator,
                "tokens": allocated[category],
                "mean_tokens_per_entity": mean,
                "full_entities": total_entities,
                "projected_tokens": math.ceil(mean * total_entities),
            }
        total = sum(row["projected_tokens"] for row in projection.values())
        value: Record = {
            "entities_completed": 50,
            "categories": projection,
            "pilot_tokens": sum(r["usage"]["totalTokens"] for r in phase_receipts),
            "model_calls": len(phase_receipts),
            "drafted": sum(r["submitted"] for r in per_entity),
            "retained": sum(r["kept"] for r in per_entity),
            "all_actual_tokens_so_far": usage_total(directory),
            "projected_total_tokens": total,
            "projected_with_20pct_reserve": math.ceil(total * 1.2),
            "budget_tokens": BUDGET,
            "includes_cache_reads": True,
            "allocation": "作者批次真实usage按实体均摊；独审按单实体计；按类别均值外推全部1073实体，含试跑。工程及主调度另列。",
        }
        overhead_path = directory / "usage_overhead.json"
        known_overhead = (
            lean.load(overhead_path)["usage"]["totalTokens"]
            if overhead_path.exists()
            else 0
        )
        value["known_overhead_tokens"] = known_overhead
        value["projected_all_including_known_overhead"] = (
            value["projected_with_20pct_reserve"]
            + known_overhead
            + sum(
                r["usage"]["totalTokens"]
                for r in all_receipts
                if not str(r.get("request_id", "")).startswith("pilot_")
            )
        )
        lean.dump(directory / "pilot_projection.json", value)
        return value
    return report


def published_phases(directory: Path) -> tuple[str, ...]:
    return (
        ("remaining",)
        if (directory / "pilot_excluded.json").exists()
        else ("pilot", "remaining")
    )


def validated_results(directory: Path) -> list[Record]:
    """从冻结输入及实际独审回应重建结果，阻止未复核改稿进入交付。"""
    from datagen.knowledge.mechanism_contract import (
        assemble,
        review_messages,
        writer_messages,
    )

    results = []
    for phase in published_phases(directory):
        for path in sorted((directory / phase).glob("*/result.json")):
            target = path.parent
            original_packet = lean.load(target / "packet.json")
            batch_id = original_packet["batch_id"]
            writer_id = f"{batch_id}.writer"
            writer_root = directory / "rpc" / writer_id
            if lean.load(writer_root / "messages.json") != writer_messages(
                original_packet
            ):
                raise ValueError("作者实际请求与冻结材料不对应")
            writer_receipt = lean.load(writer_root / f"{writer_id}.receipt.json")
            if writer_receipt.get("status") != "success":
                raise ValueError("失败的作者回执不得进入交付")
            if writer_receipt["response"] != lean.load(target / "draft.raw.json"):
                raise ValueError("原稿与作者实际回执不对应")
            packet = lean.load(target / "packet.checked.json")
            draft, structural = filter_structural(
                packet, lean.load(target / "draft.checked.json")
            )
            if (target / "draft.reviewable.json").exists() and lean.load(
                target / "draft.reviewable.json"
            ) != draft:
                raise ValueError("结构过滤记录与原稿不符")
            docs = {d["entity_id"]: d for d in draft["documents"]}
            rebuilt = {key: [] for key in ("documents", "rejected", "per_entity")}
            for material in packet["materials"]:
                entity_id = material["entity_id"]
                part = {
                    **packet,
                    "materials": [material],
                    "generated_checks": [
                        c
                        for c in packet.get("generated_checks", [])
                        if c["entity_id"] == entity_id
                    ],
                }
                part_draft = {"documents": [docs[entity_id]]}
                request_id = f"{batch_id}.review.{entity_id.lower()}"
                review_root = directory / "rpc" / request_id
                receipt = lean.load(review_root / f"{request_id}.receipt.json")
                if receipt.get("status") != "success":
                    raise ValueError("失败的独审回执不得进入交付")
                if receipt["session_id"] == writer_receipt["session_id"]:
                    raise ValueError("撰写与复核会话不得相同")
                if lean.load(review_root / "messages.json") != review_messages(
                    part, part_draft
                ):
                    raise ValueError("候选或证据变动，须重新独立复核")
                if receipt["response"] != lean.load(
                    target / f"{entity_id}.review.json"
                ):
                    raise ValueError("独审文件与真实回执不对应")
                result = add_structural_rejections(
                    assemble(part, part_draft, receipt["response"]),
                    entity_id,
                    structural,
                )
                for key, values in rebuilt.items():
                    values.extend(result[key])
            if rebuilt != lean.load(path):
                raise ValueError("组装结果与冻结独审不符")
            results.append(rebuilt)
    return results


def export(directory: Path = OUTPUT) -> Record:
    guard_output(directory)
    assert_settled(directory)
    usage_total(directory)
    for receipt in receipts(directory):
        usage = receipt["usage"]
        if any(
            type(usage.get(key)) is not int or usage[key] < 0
            for key in ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
        ):
            raise ValueError("回执用量分项未知，核对前禁止发布")
        if (
            sum(usage[key] for key in ("input", "output", "cacheRead", "cacheWrite"))
            != usage["totalTokens"]
        ):
            raise ValueError("回执用量分项与总量不一致")
    all_results = validated_results(directory)
    entity_rows = [r for result in all_results for r in result["per_entity"]]
    if len(entity_rows) != sum(COUNTS.values()) or len(
        {(r["category"], r["entity_id"]) for r in entity_rows}
    ) != sum(COUNTS.values()):
        raise ValueError("全量1073实体未完整处理，禁止发布READY")
    material_index = {
        (m["category"], m["entity_id"]): m
        for m in lean.load(directory / "materials.json")
    }
    documents = [doc for result in all_results for doc in result["documents"]]
    rejected = [r for result in all_results for r in result["rejected"]]
    claims, qa, exam, evidence = [], [], [], []
    for doc in documents:
        material = material_index[doc["category"], doc["entity_id"]]
        for claim in doc["claims"]:
            identity = f"mechanism/{doc['category']}/{doc['entity_id']}/{claim['id']}"
            common = {
                "category": doc["category"],
                "entity_id": doc["entity_id"],
                "name_zh": material["name_zh"],
                "claim_id": claim["id"],
                "game_version": "v0.111.0",
                "verification": claim["verification"],
                "training_eligible": True,
                "preview_only": False,
                "source": "GPT固定材料撰写及全新独审",
            }
            claims.append({"id": identity, "text": claim["text"], "metadata": common})
            evidence.append(
                {
                    "id": identity,
                    "evidence": claim["evidence"],
                    "review": claim["review"],
                    "engine_results": claim["engine_results"],
                    "metadata": common,
                }
            )
            for i, item in enumerate(claim["qa_variants"]):
                qa.append(
                    {
                        "id": f"{identity}/qa/{i}",
                        "sample_type": "qa",
                        "loss_mode": "completion_only",
                        "prompt": [
                            {"role": "system", "content": lean.QA_SYSTEM},
                            {"role": "user", "content": item["question"]},
                        ],
                        "completion": [
                            {"role": "assistant", "content": item["answer"]}
                        ],
                        "metadata": {
                            **common,
                            "template_split": "train",
                            "answer_format": item["answer_format"],
                            "question_type": "hidden_mechanism",
                        },
                    }
                )
            test = claim["exam"]
            exam.append(
                {
                    "id": f"{identity}/exam",
                    "category": doc["category"],
                    "character": None,
                    "question_type": "hidden_mechanism",
                    "question": test["question"],
                    "choices": test["options"],
                    "answer": test["answer"],
                    "system_prompt": lean.QA_SYSTEM,
                    "metadata": {**common, "template_split": "exam"},
                }
            )
    train_questions = {row["prompt"][-1]["content"] for row in qa}
    if train_questions & {row["question"] for row in exam}:
        raise ValueError("训练与闭卷题干重叠")
    if len({row["id"] for row in qa}) != len(qa):
        raise ValueError("训练ID重复")
    if len(qa) != 5 * len(claims):
        raise ValueError("每条断言必须恰好5个实际训练变体")
    by_prompt: dict[str, str] = {}
    for row in qa:
        question, answer = row["prompt"][-1]["content"], row["completion"][0]["content"]
        if question in by_prompt and by_prompt[question] != answer:
            raise ValueError(f"同题不同答案：{row['id']}")
        by_prompt[question] = answer
    for name, rows in (
        ("assertions", claims),
        ("evidence", evidence),
        ("qa", qa),
        ("exam", exam),
        ("rejected", rejected),
    ):
        write_jsonl(directory / f"{name}.jsonl", rows)
    lean.dump(directory / "decisions.json", all_results)
    lean.dump(directory / "per_entity.json", entity_rows)
    count = token_counter(ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json")
    statistics = {}
    for kind, rows in (("assertions", claims), ("qa", qa), ("exam", exam)):
        texts = [
            training_text(row)
            if kind == "qa"
            else (
                row["text"]
                if kind == "assertions"
                else lean.compact(
                    {
                        "question": row["question"],
                        "choices": row["choices"],
                        "answer": row["answer"],
                    }
                )
            )
            for row in rows
        ]
        lengths = [count(text) for text in texts]
        by_category = {}
        for category in COUNTS:
            selected_lengths = [
                length
                for row, length in zip(rows, lengths, strict=True)
                if row["metadata"]["category"] == category
            ]
            by_category[category] = {
                "rows": len(selected_lengths),
                "tokens": sum(selected_lengths),
            }
        statistics[kind] = {
            "rows": len(rows),
            "tokens": sum(lengths),
            "by_category": by_category,
        }
        if kind == "qa":
            statistics[kind]["supervised_tokens"] = sum(
                count(row["completion"][0]["content"]) for row in rows
            )
    check_statuses: dict[str, Counter[str]] = {
        category: Counter() for category in COUNTS
    }
    for phase in published_phases(directory):
        for path in (directory / phase).glob("*/packet.checked.json"):
            packet = lean.load(path)
            local_categories = {
                material["entity_id"]: material["category"]
                for material in packet["materials"]
            }
            for check in packet.get("generated_checks", []):
                check_statuses[local_categories[check["entity_id"]]][
                    check["status"]
                ] += 1
    categories = {}
    for category, expected in COUNTS.items():
        submitted = [row for row in entity_rows if row["category"] == category]
        retained = [row for row in claims if row["metadata"]["category"] == category]
        failures = [
            row
            for result in all_results
            for row in result["rejected"]
            if any(
                entity["category"] == category
                and entity["entity_id"] == row["entity_id"]
                for entity in result["per_entity"]
            )
        ]
        reasons: Counter[str] = Counter()
        for failure in failures:
            kinds = failure.get("error_kinds") or failure.get("review", {}).get(
                "error_kinds"
            )
            if not kinds:
                kinds = [
                    "check_error"
                    if any(
                        r.get("status") != "passed"
                        for r in failure.get("engine_results", [])
                    )
                    else "review_contract_error"
                ]
            reasons.update(str(reason) for reason in kinds)
        levels = Counter(row["metadata"]["verification"] for row in retained)
        categories[category] = {
            "entities": expected,
            "entities_with_claims": len(
                {row["metadata"]["entity_id"] for row in retained}
            ),
            "drafted": sum(row["submitted"] for row in submitted),
            "retained": len(retained),
            "verification": dict(levels),
            "all_candidate_engine_check_statuses": dict(check_statuses[category]),
            "qa_rows": 5 * len(retained),
            "exam_rows": len(retained),
            "rejected": len(failures),
            "discard_reasons": dict(reasons),
        }
    ledger = receipts(directory)
    usage_total(directory)  # 未知usage不得伪装零或发布完整账单。
    lean.dump(directory / "usage.json", ledger)
    totals = {
        key: sum(int(r["usage"][key]) for r in ledger)
        for key in ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
    }
    usage_details = [
        detail for receipt in ledger for detail in receipt.get("usage_details", [])
    ]
    reasoning_tokens = (
        sum(detail["reasoning"] for detail in usage_details)
        if usage_details
        and all(isinstance(detail.get("reasoning"), int) for detail in usage_details)
        else None
    )
    short = sum(row["metadata"]["answer_format"] == "short" for row in qa)
    samples = []
    rng = random.Random(20261117)
    for category in COUNTS:
        pool = [row for row in claims if row["metadata"]["category"] == category]
        for row in rng.sample(pool, min(3, len(pool))):
            item = next(q for q in qa if q["id"].startswith(row["id"] + "/qa/"))
            samples.append(
                {
                    "category": category,
                    "name_zh": row["metadata"]["name_zh"],
                    "text": row["text"],
                    "question": item["prompt"][-1]["content"],
                    "answer": item["completion"][0]["content"],
                }
            )
    lean.dump(directory / "random_samples_12.json", samples)
    card: Record = {
        "status": "READY",
        "game_version": "v0.111.0",
        "categories": categories,
        "statistics": statistics,
        "short_answer_rows": short,
        "short_answer_denominator": len(qa),
        "short_answer_fraction": short / len(qa) if qa else None,
        "actual_usage": totals,
        "overhead_usage": record_overhead(directory)["usage"],
        "pilot_training_eligible": not (directory / "pilot_excluded.json").exists(),
        "excluded_diagnostic_runs": ["pilot", "protocol_check"],
        "reasoning_tokens_within_output": reasoning_tokens,
        "models": dict(Counter(str(r.get("model")) for r in ledger)),
        "model_calls": len(ledger),
        "pilot_projection": lean.load(directory / "pilot_projection.json"),
        "tokenizer": "models/Qwen3-4B-Instruct-2507/tokenizer.json",
        "sample_seed": 20261117,
        "training_variants_per_claim": 5,
        "all_assertions_independently_reviewed": True,
    }
    lean.dump(directory / "data_card.json", card)
    lines = [
        "# 机制讲解全量数据卡",
        "",
        "包含卡牌595、遗物298、药水64、敌人／生物116个实体的全新GPT机制候选、逐条独审、CPU实证与通过断言的训练问答及闭卷题；只纳入描述没有直接给出的机制，不含事件、能力专项、原有预览样例、本任务50实体试跑稿及10实体协议检查稿。",
        "",
        "状态：READY；版本：v0.111.0。每条通过断言实际入训5种问法、1道四选一闭卷题。",
        "",
        "|类别|实体|撰写断言|保留|完整实证／部分实证／仅源码|丢弃|",
        "|---|---:|---:|---:|---|---:|",
    ]
    for category, value in categories.items():
        levels = value["verification"]
        lines.append(
            f"|{LABELS[category]}|{value['entities']}|{value['drafted']}|{value['retained']}|{levels.get('完整实证', 0)}／{levels.get('部分实证', 0)}／{levels.get('仅源码', 0)}|{value['rejected']}|"
        )
    lines += [
        "",
        "丢弃原因按一条候选可有多个原因计数：",
        "",
        *[
            f"- {LABELS[category]}：{lean.compact(value['discard_reasons'])}"
            for category, value in categories.items()
        ],
        "",
        "|产物|条数|正文token|",
        "|---|---:|---:|",
    ]
    lines += [
        f"|{kind}|{values['rows']}|{values['tokens']}|"
        for kind, values in statistics.items()
    ]
    lines += [
        "",
        f"短答案格式题：{short}/{len(qa)}条训练问答（{short / len(qa):.1%}）。token使用本地Qwen3-4B tokenizer，QA计system/user/assistant正文，闭卷计题干、四选项及答案，不含元数据和chat控制token。",
        "",
        f"生成调用实际用量：{totals['totalTokens']:,} token，{len(ledger)}次请求；非缓存输入{totals['input']:,}、cacheRead {totals['cacheRead']:,}、cacheWrite {totals['cacheWrite']:,}、输出{totals['output']:,}。失败请求及RPC冒烟同计，reasoning含在output，独立reasoning计数{'缺失' if reasoning_tokens is None else reasoning_tokens}。工程与主调度截至本次落盘的用量为{card['overhead_usage']['totalTokens']:,} token，分项见usage_overhead.json；两项合计{totals['totalTokens'] + card['overhead_usage']['totalTokens']:,} token。",
        "",
        "## 方法与证据",
        "",
        "- 作者仅接收生成器抽取材料，无工具，每实体一次采样，允许0条。",
        "- 参数化检查先绑定并执行，再由全新请求逐条复核事实、描述新颖性、5条QA、试题唯一性及实证覆盖；作者对话与推理不进入复核。",
        "- 任何事实不成立、证据不足、描述直接给出、问答／试题不通过或执行失败均整条丢弃；不修稿凑数。",
        "- 完整实证／部分实证／仅源码分开计数，未经运行不标引擎通过；具体配置、原始执行状态、证据路径行号及SHA见evidence.jsonl。",
        "- 训练与闭卷题干完全不重叠，独审另核验问法及选项质量；QA的短格式标记只在元数据。",
        "- 全量材料、请求、原稿和独立裁定均保存；未复用人工验收预览文本，未修改正在训练的数据。",
        "",
    ]
    (directory / "DATA_CARD.md").write_text("\n".join(lines))
    return card


def record_overhead(directory: Path = OUTPUT) -> Record:
    """汇总指定工程子会话和主会话截至落盘时的真实账单，不复制消息正文。"""
    paths = []
    if os.environ.get("PI_SESSION_FILE"):
        paths.append(os.environ["PI_SESSION_FILE"])
    path_file = directory / "engineering_sessions.json"
    if path_file.exists():
        paths.extend(lean.load(path_file))
    keys = ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
    rows = []
    for path in dict.fromkeys(paths):
        entries = [
            json.loads(line)
            for line in Path(path).read_text().split("\n")
            if line.strip()
        ]
        messages = [
            entry["message"]
            for entry in entries
            if entry.get("type") == "message"
            and entry.get("message", {}).get("role") == "assistant"
        ]
        usage = {
            key: sum(int(message.get("usage", {}).get(key, 0)) for message in messages)
            for key in keys
        }
        rows.append(
            {
                "session_file": path,
                "assistant_messages": len(messages),
                "usage": usage,
                "latest_timestamp": messages[-1].get("timestamp") if messages else None,
            }
        )
    value = {
        "scope": "指定工程子会话及主会话截至本次落盘的已返回assistant账单",
        "sessions": rows,
        "usage": {key: sum(row["usage"][key] for row in rows) for key in keys},
    }
    lean.dump(directory / "usage_overhead.json", value)
    return value


def refresh_forecast(directory: Path = OUTPUT) -> Record:
    """补料字节增量按字节BPE上界计入，试跑另计，刷新全部工程实际用量。"""
    from datagen.knowledge.mechanism_contract import _material_view

    initial = lean.load(directory / "pilot_projection.initial.json")
    old = {
        (row["category"], row["entity_id"]): row
        for row in lean.load(directory / "pilot_materials/materials.json")
    }
    current = lean.load(directory / "materials.json")
    byte_delta = sum(
        max(
            0,
            len(lean.compact(_material_view(row)).encode())
            - len(
                lean.compact(
                    _material_view(old[row["category"], row["entity_id"]])
                ).encode()
            ),
        )
        for row in current
    )
    extra_input_bound = 2 * byte_delta  # 作者与独审各读一次，缓存仍计token。
    overhead = record_overhead(directory)["usage"]["totalTokens"]
    actual = usage_total(directory)
    value: Record = {
        **initial,
        "formal_entities": sum(COUNTS.values()),
        "formal_input_delta_tokens_bound": extra_input_bound,
        "known_overhead_tokens": overhead,
        "all_actual_tokens_so_far": actual,
        "pilot_training_eligible": False,
        "projected_formal_with_reserve_and_material_delta": initial[
            "projected_with_20pct_reserve"
        ]
        + extra_input_bound,
        "projected_all_including_known_overhead": initial[
            "projected_with_20pct_reserve"
        ]
        + extra_input_bound
        + overhead
        + actual,
        "allocation": "首次50实体按类别外推正式1073实体并加20%余量；补料正向UTF-8字节增量按作者与独审各一次的BPE上界额外预留；全部已发生调用及工程/主调度另计，试跑不入训。",
    }
    lean.dump(directory / "pilot_projection.json", value)
    if value["projected_all_including_known_overhead"] > BUDGET:
        raise ValueError("全量外推含补料及已知工程费用超过1亿，停止")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("prepare", "pilot", "remaining", "export", "summarize", "forecast"),
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare()
    elif args.command in {"pilot", "remaining"}:
        result = run(args.command, workers=args.workers)
    elif args.command == "export":
        result = export()
    elif args.command == "forecast":
        result = refresh_forecast()
    else:
        result = summarize_phase(OUTPUT, "pilot")
    print(lean.compact(result), flush=True)


if __name__ == "__main__":
    main()
