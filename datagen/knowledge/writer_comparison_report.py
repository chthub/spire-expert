"""20实体撰写对照的纯离线统计；不调用模型、不改输入或原报告。

coverage_groups由独立语义审稿导出。每组须为一个原子规则；一条较宽
claim可引用共同规则与独有规则多个组，不能把局部包含直接记为等价。
可选字段：arm.semantic_unique_candidates（默认等于exact_unique_candidates）、
ledger.substage=pre_review_dedup、ledger.cost_usd、engineering_ledger。
group.atomic/relation须显式确认；费用请求保留request_id/repeat_reason/attempt。
美元缺失时不推算美元。
writer_usage是写作账本的镜像，GPT生产费用只从gpt_ledger计一次。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

ARMS = ("gpt", "qwen27b")
STAGES = ("write", "review", "semantic_match")
TOKEN_KEYS = ("input", "output", "cacheRead", "cacheWrite", "totalTokens")


def _count(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label}必须为非负整数")
    return value


def _ratio(numerator: float, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
        "note": None if denominator else "分母为0，比例未定义，记null",
    }


def _usage(entry: dict[str, Any]) -> dict[str, int]:
    raw = entry.get("usage", entry)
    if raw is None:
        raise ValueError("缺少真实usage")
    if not isinstance(raw, dict):
        raise TypeError("usage必须为对象")
    # OpenAI prompt_tokens已包含缓存，Pi input不包含cacheRead。
    if "prompt_tokens" in raw:
        prompt = _count(raw["prompt_tokens"], "prompt_tokens")
        cached = _count(
            (raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "cached_tokens",
        )
        if cached > prompt:
            raise ValueError("usage缓存超过prompt_tokens")
        raw = {
            "input": prompt - cached,
            "output": raw.get("completion_tokens"),
            "cacheRead": cached,
            "cacheWrite": 0,
            "totalTokens": raw.get("total_tokens"),
        }
    if any(k not in raw for k in TOKEN_KEYS):
        raise ValueError("缺少真实usage分项，禁止补0")
    usage = {k: _count(raw[k], f"usage.{k}") for k in TOKEN_KEYS}
    if sum(usage[k] for k in TOKEN_KEYS[:-1]) != usage["totalTokens"]:
        raise ValueError("usage.totalTokens与四项之和不一致")
    if not usage["totalTokens"]:
        raise ValueError("缺少真实usage，不能以全0替代")
    return usage


def _sum_usage(entries: list[dict[str, Any]]) -> dict[str, int]:
    usages = [_usage(e) for e in entries]
    return {key: sum(u[key] for u in usages) for key in TOKEN_KEYS}


def _unique_calls(entries: list[dict[str, Any]]) -> None:
    identities: set[str] = set()
    fingerprints: set[str] = set()
    for entry in entries:
        identity = entry.get("request_id") or entry.get("session_id")
        fingerprint = json.dumps(entry, sort_keys=True, ensure_ascii=False)
        if (identity and identity in identities) or fingerprint in fingerprints:
            raise ValueError("重复计费：同一请求/会话或完全相同的usage记录")
        if identity:
            identities.add(identity)
        fingerprints.add(fingerprint)


def _money(entries: list[dict[str, Any]]) -> float | None:
    if not entries:
        return 0.0
    amounts = [e.get("cost_usd") for e in entries]
    for amount in amounts:
        if amount is not None and (
            type(amount) not in (float, int) or not math.isfinite(amount) or amount < 0
        ):
            raise ValueError("cost_usd必须为有限非负数")
    return (
        sum(a for a in amounts if a is not None)
        if all(a is not None for a in amounts)
        else None
    )


def _engine_kind(claim: dict[str, Any]) -> str:
    results = claim.get("engine_results", [])
    if any(r.get("status") in {"failed", "rejected"} for r in results):
        raise ValueError("引擎执行失败的claim不能保留")
    observed = bool(results) and all(r.get("status") == "passed" for r in results)
    if claim.get("verification") == "引擎实证":
        if not observed or claim["review"].get("check_verdict") != "实证匹配":
            raise ValueError("完整引擎实证缺少通过的执行结果或复核匹配")
        return "full"
    return "partial" if observed else "none"


def _arm_report(
    name: str, arm: dict[str, Any], claim_index: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    raw = _count(arm["raw_candidates"], "raw_candidates")
    unique = _count(arm["exact_unique_candidates"], "exact_unique_candidates")
    if unique > raw:
        raise ValueError("精确去重候选超过raw候选")
    semantic = _count(
        arm.get("semantic_unique_candidates", unique), "semantic_unique_candidates"
    )
    if semantic > unique:
        raise ValueError("审前语义去重候选超过精确去重候选")
    constraints = arm["constraint_rejected"]
    if not isinstance(constraints, list):
        raise TypeError("constraint_rejected必须保留原始列表")
    entities: dict[str, dict[str, Any]] = {}
    retained, rejected = [], []
    verification: Counter[str] = Counter()
    for result_number, result in enumerate(arm["results"]):
        for row in result["per_entity"]:
            entity = row["entity_id"]
            target = entities.setdefault(
                entity, {"entity_id": entity, "submitted": 0, "retained": 0}
            )
            target["submitted"] += _count(row["submitted"], "submitted")
        for doc_number, doc in enumerate(result["documents"]):
            entity = doc["entity_id"]
            if entity not in entities:
                raise ValueError("documents实体不在per_entity中")
            for claim_number, claim in enumerate(doc["claims"]):
                review = claim.get("review", {})
                if any(
                    review.get(k) != "成立"
                    for k in ("verdict", "qa_verdict", "exam_verdict")
                ):
                    raise ValueError("保留claim缺少独审或QA/exam未通过")
                identity = claim.get("global_id")
                if (
                    not isinstance(identity, str)
                    or not identity
                    or identity in claim_index
                ):
                    raise ValueError("保留claim的global_id缺失或重复")
                kind = _engine_kind(claim)
                verification[kind] += 1
                reference = {
                    "claim_id": identity,
                    "arm": name,
                    "entity_id": entity,
                    "text": claim["text"],
                    "evidence_ids": claim.get("evidence_ids", []),
                    "evidence": claim.get("evidence", []),
                    "check_ids": claim.get("check_ids", []),
                    "engine_results": claim.get("engine_results", []),
                    "verification": kind,
                    "source_index": (
                        f"arms.{name}.results[{result_number}].documents"
                        f"[{doc_number}].claims[{claim_number}]"
                    ),
                }
                claim_index[identity] = reference
                retained.append(identity)
                entities[entity]["retained"] += 1
        rejected.extend(result["rejected"])
    submitted = sum(row["submitted"] for row in entities.values())
    if submitted != len(retained) + len(rejected):
        raise ValueError("送审数与保留+否决数不一致，可能遗漏未审项")
    if semantic != submitted + len(constraints):
        raise ValueError("审前语义去重数与约束拒绝+送审数不一致，不能把未审候选当漏掉")
    review_passed_rejections: Counter[str] = Counter()
    engine_excluded: Counter[str] = Counter()
    for item in rejected:
        review = item.get("review", item["claim"].get("review", {}))
        fields = ("verdict", "qa_verdict", "exam_verdict")
        if any(review.get(k) not in {"成立", "不成立", "无法判断"} for k in fields):
            raise ValueError("否决项缺少完整GPT三项判词，不能计算审稿通过/拒绝数")
        if all(review[k] == "成立" for k in fields):
            review_passed_rejections[item["entity_id"]] += 1
            # assemble在三判词通过时只会因执行failed/rejected排除；
            # 后续人工排除有manual_review标记，不能归入引擎排除。
            if "manual_review" not in item:
                engine_excluded[item["entity_id"]] += 1
    for entity, row in entities.items():
        row["rejected"] = sum(r["entity_id"] == entity for r in rejected)
        if row["submitted"] != row["retained"] + row["rejected"]:
            raise ValueError("逐实体送审与保留+否决不一致")
        row["gpt_review_passed"] = row["retained"] + review_passed_rejections[entity]
        row["gpt_review_rejected"] = row["submitted"] - row["gpt_review_passed"]
        row["review_rejection_rate"] = _ratio(
            row["gpt_review_rejected"], row["submitted"]
        )
        row["engine_excluded_after_review"] = engine_excluded[entity]
        row["other_excluded_after_review"] = (
            review_passed_rejections[entity] - engine_excluded[entity]
        )
        row["rejection_rate"] = _ratio(row["rejected"], row["submitted"])
        row["final_rejection_rate"] = _ratio(row["rejected"], row["submitted"])
        row["final_acceptance_rate"] = _ratio(row["retained"], row["submitted"])
    if any(r["entity_id"] not in entities for r in rejected):
        raise ValueError("否决实体不在per_entity中")
    return {
        "raw_candidates": raw,
        "exact_unique_candidates": unique,
        "exact_duplicates_removed": raw - unique,
        "semantic_unique_candidates": semantic,
        "semantic_duplicates_removed": unique - semantic,
        "pre_review_dedup_applied": "semantic_unique_candidates" in arm,
        "constraint_rejected_count": len(constraints),
        "constraint_rejected": copy.deepcopy(constraints),
        "submitted": submitted,
        "retained": len(retained),
        "gpt_review_passed": len(retained) + sum(review_passed_rejections.values()),
        "gpt_review_rejected": len(rejected) - sum(review_passed_rejections.values()),
        "review_rejection_rate": _ratio(
            len(rejected) - sum(review_passed_rejections.values()), submitted
        ),
        "engine_excluded_after_review": sum(engine_excluded.values()),
        "other_excluded_after_review": sum(review_passed_rejections.values())
        - sum(engine_excluded.values()),
        "review_counting_note": "GPT审稿仅按正文/QA/exam三判词统计；assemble中三项均成立的执行排除另列，人工排除不计引擎失败，原始判词不变",
        # 不使用assemble.per_entity.review_rejected，它只统计claim.verdict。
        "rejected_count": len(rejected),
        "rejected": copy.deepcopy(rejected),
        "rejection_rate": _ratio(len(rejected), submitted),
        "final_rejection_rate": _ratio(len(rejected), submitted),
        "final_acceptance_rate": _ratio(len(retained), submitted),
        "constraint_rejection_rate": _ratio(len(constraints), semantic),
        "total_rejection_rate": _ratio(len(rejected) + len(constraints), semantic),
        "engine_evidence": {k: verification[k] for k in ("full", "partial", "none")},
        "retained_claim_ids": retained,
        "per_entity": list(entities.values()),
    }


def _coverage(
    groups: list[dict[str, Any]], claims: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    seen: set[str] = set()
    covered: set[str] = set()
    buckets: dict[str, list[dict[str, Any]]] = {
        "shared": [],
        "gpt_only": [],
        "qwen27b_only": [],
    }
    texts: set[tuple[str, str]] = set()
    for group in groups:
        identity, entity, text = group["id"], group["entity_id"], group["rule_text"]
        if not identity or identity in seen or not text.strip():
            raise ValueError("coverage group编号重复/缺失或规则为空")
        if group.get("atomic") is not True or group.get("relation") != "equivalent":
            raise ValueError("局部包含不能当等价：请拆到共同和独有的原子规则")
        normalized = (entity, " ".join(text.split()))
        if normalized in texts:
            raise ValueError("重复的语义规则组，不能把复述变体当新规则")
        texts.add(normalized)
        seen.add(identity)
        refs: dict[str, list[dict[str, Any]]] = {}
        for arm, key in (("gpt", "gpt_claim_ids"), ("qwen27b", "qwen_claim_ids")):
            ids = group[key]
            if not isinstance(ids, list) or len(set(ids)) != len(ids):
                raise ValueError("coverage claim_ids必须为去重列表")
            refs[arm] = []
            for cid in ids:
                if cid not in claims:
                    raise ValueError(f"coverage错ID或未通过claim: {cid}")
                claim = claims[cid]
                if claim["entity_id"] != entity or claim["arm"] != arm:
                    raise ValueError("coverage跨实体或跨组引用")
                refs[arm].append(copy.deepcopy(claim))
                covered.add(cid)
        if not any(refs.values()):
            raise ValueError("coverage规则未关联任何通过claim")
        bucket = (
            "shared"
            if all(refs.values())
            else "gpt_only"
            if refs["gpt"]
            else "qwen27b_only"
        )
        buckets[bucket].append({**copy.deepcopy(group), "claim_references": refs})
    if covered != set(claims):
        raise ValueError(
            f"coverage不完整，未匹配通过claim: {sorted(set(claims) - covered)}"
        )
    return {
        **buckets,
        "shared_count": len(buckets["shared"]),
        "gpt_only_count": len(buckets["gpt_only"]),
        "qwen27b_only_count": len(buckets["qwen27b_only"]),
        "union_count": len(groups),
        "basis": "仅统计独立语义审稿给出的原子规则；未匹配/未审项触发错误，不算遗漏",
    }


def _costs(
    data: dict[str, Any], arms: dict[str, dict[str, Any]], coverage: dict[str, Any]
) -> dict[str, Any]:
    ledger = data["gpt_ledger"]
    _unique_calls(ledger)
    stage_entities: dict[tuple[str, str], set[str]] = {}
    seen: set[tuple[str, str, str]] = set()
    for entry in ledger:
        stage, arm = entry["stage"], entry["arm"]
        if stage not in STAGES or arm not in (*ARMS, "shared"):
            raise ValueError("GPT账本stage/arm无效，工程子代理放engineering_ledger")
        if (stage == "write" and arm != "gpt") or (
            stage == "review" and arm == "shared"
        ):
            raise ValueError("GPT写作/独审归属无效")
        ids = entry["entity_ids"]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("费用账本缺少实体或实体重复")
        valid = {
            row["entity_id"]
            for name in (ARMS if arm == "shared" else (arm,))
            for row in arms[name]["per_entity"]
        }
        if not set(ids) <= valid:
            raise ValueError("费用账本含未知实体")
        for entity in ids:
            key = (stage, arm, entity)
            if key in seen and not any(
                entry.get(k) is not None
                for k in ("repeat_reason", "attempt", "sample_index")
            ):
                raise ValueError(
                    "同实体同阶段重复计费须明确repeat_reason/attempt/sample_index"
                )
            seen.add(key)
        stage_entities.setdefault((stage, arm), set()).update(ids)
        _usage(entry)
    for arm in ARMS:
        written = data["arms"][arm]["writer_usage"]
        if arms[arm]["raw_candidates"] and not written:
            raise ValueError("缺少实际writer_usage")
        _unique_calls(written)
        if arm == "gpt":
            write_ledger = [
                e for e in ledger if e["stage"] == "write" and e["arm"] == arm
            ]
            if _sum_usage(written) != _sum_usage(write_ledger):
                raise ValueError("GPT writer_usage与写作ledger不一致（只计ledger一次）")
            required = {row["entity_id"] for row in arms[arm]["per_entity"]}
            if not required <= stage_entities.get(("write", arm), set()):
                raise ValueError("缺少GPT实体实际写作usage")
        required_review = {
            row["entity_id"] for row in arms[arm]["per_entity"] if row["submitted"]
        }
        if not required_review <= stage_entities.get(("review", arm), set()):
            raise ValueError("缺少实体独审usage")
    matched_entities = {
        entity
        for entry in ledger
        if entry["stage"] == "semantic_match"
        and entry.get("substage") != "pre_review_dedup"
        for entity in entry["entity_ids"]
    }
    required_match = {
        group["entity_id"]
        for key in ("shared", "gpt_only", "qwen27b_only")
        for group in coverage[key]
    }
    if not required_match <= matched_entities:
        raise ValueError("缺少新鲜语义比较实际usage")
    by_stage = {}
    for stage in STAGES:
        entries = [e for e in ledger if e["stage"] == stage]
        by_stage[stage] = {
            "usage": _sum_usage(entries),
            "calls": len(entries),
            "cost_usd": _money(entries),
        }
    semantic_entries = [e for e in ledger if e["stage"] == "semantic_match"]
    pre_dedup = [e for e in semantic_entries if e.get("substage") == "pre_review_dedup"]
    if (
        any(arms[name]["semantic_duplicates_removed"] for name in ARMS)
        and not pre_dedup
    ):
        raise ValueError("审前语义去重已移除候选，但缺少pre_review_dedup实际usage")
    by_stage["semantic_match"]["by_substage"] = {}
    for substage in sorted(
        {e.get("substage") or "coverage_comparison" for e in semantic_entries}
    ):
        entries = [
            e
            for e in semantic_entries
            if (e.get("substage") or "coverage_comparison") == substage
        ]
        by_stage["semantic_match"]["by_substage"][substage] = {
            "usage": _sum_usage(entries),
            "calls": len(entries),
            "cost_usd": _money(entries),
        }
    dedup_allocation = {}
    for arm in ARMS:
        entries = [e for e in pre_dedup if e["arm"] in (arm, "shared")]
        allocated_tokens = sum(
            _usage(e)["totalTokens"] / (len(ARMS) if e["arm"] == "shared" else 1)
            for e in entries
        )
        allocated_dollars = _money(entries)
        if allocated_dollars is not None:
            allocated_dollars = sum(
                e["cost_usd"] / (len(ARMS) if e["arm"] == "shared" else 1)
                for e in entries
            )
        dedup_allocation[arm] = {
            "allocated_gpt_tokens": allocated_tokens,
            "allocated_cost_usd": allocated_dollars,
            "note": "shared审前语义去重费用在两组间各摊1/2；仅为部署成本参考，非独立运行报价，不计入生产统计",
        }
    production = {}
    for arm in ARMS:
        entries = [
            e for e in ledger if e["arm"] == arm and e["stage"] != "semantic_match"
        ]
        tokens = _sum_usage(entries)["totalTokens"]
        rules = arms[arm]["effective_distinct_rules"]
        production[arm] = {
            "gpt_usage": _sum_usage(entries),
            "gpt_cost_usd": _money(entries),
            "by_stage": {
                stage: _sum_usage([e for e in entries if e["stage"] == stage])
                for stage in ("write", "review")
            },
            "gpt_tokens_per_retained_rule": _ratio(tokens, rules),
            "gpt_tokens_per_entity": _ratio(tokens, len(arms[arm]["per_entity"])),
            "allocation_note": "含失败、否决、重审；按保留原子规则均摊，非单条规则实测调用费",
        }
        # 在每个entity内均摊该批次实际token，无法产出规则的费用另列，避免丢掉失败成本。
        per_entity: dict[str, float] = {}
        for entry in entries:
            for entity in entry["entity_ids"]:
                per_entity[entity] = per_entity.get(entity, 0.0) + _usage(entry)[
                    "totalTokens"
                ] / len(entry["entity_ids"])
        groups = coverage["shared"] + coverage[f"{arm}_only"]
        counts = Counter(group["entity_id"] for group in groups)
        production[arm]["per_rule_allocated_gpt_tokens"] = [
            {
                "group_id": group["id"],
                "tokens": per_entity[group["entity_id"]] / counts[group["entity_id"]],
            }
            for group in groups
        ]
        production[arm]["zero_rule_entity_gpt_tokens"] = sum(
            v for k, v in per_entity.items() if not counts[k]
        )
    engineering = data.get("engineering_ledger", [])
    _unique_calls(ledger + engineering)
    return {
        "actual_gpt_usage": _sum_usage(ledger),
        "actual_gpt_usage_including_engineering": _sum_usage(ledger + engineering),
        "actual_gpt_cost_usd": _money(ledger),
        "by_stage": by_stage,
        "production": production,
        "pre_review_dedup_deployment_allocation": dedup_allocation,
        "semantic_comparison_note": "审前语义去重与最终覆盖比较均为共享实验成本；不摊入任一生产方案每实体成本，部署参考另列",
        "local_writer_usage": _sum_usage(data["arms"]["qwen27b"]["writer_usage"]),
        "engineering": {
            "usage": _sum_usage(engineering),
            "cost_usd": _money(engineering),
            "calls": len(engineering),
        },
        "money_note": "缺cost_usd时美元费用为null，仅报告实测token，不把本地费用当0美元",
    }


def build_report(data: dict[str, Any]) -> dict[str, Any]:
    """校验后返回JSON可序列化报告；歧义/缺账/coverage不完整均抛ValueError。"""
    claims: dict[str, dict[str, Any]] = {}
    arms = {name: _arm_report(name, data["arms"][name], claims) for name in ARMS}
    entity_sets = [{r["entity_id"] for r in arms[name]["per_entity"]} for name in ARMS]
    if entity_sets[0] != entity_sets[1]:
        raise ValueError("两组实体范围不一致，不能把未运行实体当漏掉")
    coverage = _coverage(data["coverage_groups"], claims)
    for name in ARMS:
        arms[name]["effective_distinct_rules"] = (
            coverage["shared_count"] + coverage[f"{name}_only_count"]
        )
        arms[name]["union_coverage"] = _ratio(
            arms[name]["effective_distinct_rules"], coverage["union_count"]
        )
    costs = _costs(data, arms, coverage)
    local = copy.deepcopy(data["arms"]["qwen27b"].get("local_stats", {}))
    wall = local.get("wall_seconds")
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall < 0:
        raise ValueError("本地wall_seconds缺失或无效，不以并发latency之和替代")
    local["timing_note"] = (
        "wall_seconds为实际墙钟；request_latency_seconds逐请求记录，禁止求和充当wall"
    )
    missing_local = coverage["gpt_only_count"]
    missing_gpt = coverage["qwen27b_only_count"]
    evidence_summary = "；".join(
        f"{name}完整实证{arms[name]['engine_evidence']['full']}/{arms[name]['retained']}条保留claim，"
        f"部分{arms[name]['engine_evidence']['partial']}、无实证{arms[name]['engine_evidence']['none']}条"
        for name in ARMS
    )
    advice = (
        "建议保留GPT覆盖参照，先逐条审读并补齐27B遗漏规则后再验证替换"
        if missing_local
        else "27B在当前通过规则并集内没有覆盖缺口，可优先扩样验证；仍需计入独审及补齐实证成本"
    )
    recommendation = (
        f"当前样本：27B缺少GPT已覆盖的{missing_local}条原子规则，"
        f"GPT缺少27B已覆盖的{missing_gpt}条。"
        f"GPT方案生产{costs['production']['gpt']['gpt_usage']['totalTokens']} GPT token，"
        f"27B+GPT独审方案生产{costs['production']['qwen27b']['gpt_usage']['totalTokens']} GPT token。"
        f"{evidence_summary}。{advice}。"
        "全量谁撰写仍需覆盖与复核/实证成本的扩样配对结果；不能仅因本地写作不耗GPT token就选择27B。"
    )
    return {
        "scope": f"{len(entity_sets[0])}实体样本，GPT撰写 vs 本地27B多采样合并；未执行全量",
        "sample_entities": len(entity_sets[0]),
        "arms": arms,
        "coverage": coverage,
        "coverage_note": data.get("coverage_note", ""),
        "coverage_validation_note": "ID与全集覆盖已程序校验；原子性和语义等价由上层独立审稿负责，局部包含须拆组",
        "costs": costs,
        "local_stats": local,
        "recommendation": recommendation,
    }


def _fraction(value: dict[str, Any]) -> str:
    ratio = value["value"]
    return (
        f"{value['numerator']}/{value['denominator']}（null，分母为0）"
        if ratio is None
        else f"{value['numerator']}/{value['denominator']}（{ratio:.2%}）"
    )


def render_markdown(report: dict[str, Any]) -> str:
    """可嵌入parent报告的中文片段，独有规则保留原文、证据及输入索引。"""
    lines = [
        "## 撰写对照",
        "",
        report["scope"] + "。包含QA/exam否决和全部实际调用费用；不推算全量已完成。",
        "",
        "| 组 | raw候选 | 精确去重候选 | 审前语义去重候选 | 语义去除数 | 约束拒绝 | 送审 | GPT三项审稿通过 | GPT审稿否决/送审（审稿拒绝率） | 审过后引擎排除 | 最终保留 | 最终否决/送审（最终拒绝率） | 最终保留/送审（最终验收率） | 完整实证 | 部分实证 | 无实证 | 有效不同规则 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        arm = report["arms"][name]
        ev = arm["engine_evidence"]
        lines.append(
            f"| {name} | {arm['raw_candidates']} | {arm['exact_unique_candidates']} | "
            f"{arm['semantic_unique_candidates']} | {arm['semantic_duplicates_removed']} | "
            f"{arm['constraint_rejected_count']} | {arm['submitted']} | {arm['gpt_review_passed']} | "
            f"{_fraction(arm['review_rejection_rate'])} | {arm['engine_excluded_after_review']} | {arm['retained']} | "
            f"{_fraction(arm['final_rejection_rate'])} | {_fraction(arm['final_acceptance_rate'])} | "
            f"{ev['full']} | {ev['partial']} | {ev['none']} | {arm['effective_distinct_rules']} |"
        )
    lines.append("")
    lines.append(
        "GPT审稿通过仅要求正文、QA和exam三判词均成立；执行失败仍可导致最终排除。原始判词保持不变。"
    )
    for name in ARMS:
        arm = report["arms"][name]
        lines.append(
            f"{name}审过后其他排除（含人工排除）：{arm['other_excluded_after_review']}条。"
        )
        lines.append(
            f"{name}精确去重移除{arm['exact_duplicates_removed']}条；"
            f"约束拒绝/审前语义去重候选：{_fraction(arm['constraint_rejection_rate'])}；"
            f"总拒绝/审前语义去重候选：{_fraction(arm['total_rejection_rate'])}。"
        )
        lines.append(
            f"{name}审前语义去重：{'已执行' if arm['pre_review_dedup_applied'] else '未提供，候选数沿用精确去重数'}；"
            "只合完整条件和结论等价的候选，不判断真假，代表固定取原顺序第一条，原文保留在输入材料中。"
        )
    lines += [
        "",
        "完整实证要求执行全部通过且独审确认完整匹配；有通过的执行但未完整匹配记部分；其余记无实证。",
        "",
    ]
    for key, title in (
        ("shared", "两组共有"),
        ("gpt_only", "仅GPT"),
        ("qwen27b_only", "仅27B"),
    ):
        lines += [f"### {title}规则", ""]
        for group in report["coverage"][key]:
            lines.append(
                f"- [{group['id']}] {group['entity_id']}：{group['rule_text']}"
            )
            for name, refs in group["claim_references"].items():
                for ref in refs:
                    lines += [
                        f"  - {name} claim_ids: `{ref['claim_id']}`；原文：{ref['text']}",
                        f"    证据索引：`{json.dumps(ref['evidence_ids'], ensure_ascii=False)}`；检查索引：`{json.dumps(ref['check_ids'], ensure_ascii=False)}`；输入索引：`{ref['source_index']}`",
                    ]
        if not report["coverage"][key]:
            lines.append("- 无（全体通过claim均已匹配）。")
        lines.append("")
    costs = report["costs"]
    lines += [
        "### 实际成本",
        "",
        "GPT总量按input+output+cacheRead+cacheWrite求和；reasoning已含output，不再加算。",
        "",
    ]
    lines.append(
        f"GPT全部生产及实验usage：`{json.dumps(costs['actual_gpt_usage'], ensure_ascii=False)}`。"
    )
    for stage, row in costs["by_stage"].items():
        lines.append(
            f"- {stage}：{row['usage']['totalTokens']} GPT token，{row['calls']}条调用记录；美元：{row['cost_usd']}。"
        )
    for substage, row in costs["by_stage"]["semantic_match"]["by_substage"].items():
        lines.append(
            f"  - {substage}：{row['usage']['totalTokens']} GPT token，{row['calls']}条调用记录；美元：{row['cost_usd']}。"
        )
    for name, row in costs["pre_review_dedup_deployment_allocation"].items():
        lines.append(
            f"- {name}审前语义去重部署参考分摊：{row['allocated_gpt_tokens']} GPT token，美元：{row['allocated_cost_usd']}。{row['note']}。"
        )
    for name, row in costs["production"].items():
        ratio = row["gpt_tokens_per_retained_rule"]
        token_text = (
            "null（分母为0）" if ratio["value"] is None else f"{ratio['value']:.2f}"
        )
        lines.append(
            f"- {name}生产：{row['gpt_usage']['totalTokens']} GPT token；美元：{row['gpt_cost_usd']}；"
            f"每保留规则{token_text} GPT token（分母={ratio['denominator']}条语义去重规则）。"
        )
        lines.append(
            f"  - 写作/独审GPT分项：`{json.dumps(row['by_stage'], ensure_ascii=False)}`。"
        )
        for allocation in row["per_rule_allocated_gpt_tokens"]:
            lines.append(
                f"  - {allocation['group_id']}：{allocation['tokens']:.2f} GPT token（按实体均摊）。"
            )
        lines.append(
            f"  - 零保留规则实体成本：{row['zero_rule_entity_gpt_tokens']:.2f} GPT token，已计入生产总成本。"
        )
    lines += [
        "",
        costs["semantic_comparison_note"] + "。",
        costs["money_note"] + "。",
        f"本地写作token（不混进GPT）：`{json.dumps(costs['local_writer_usage'])}`。",
        f"27B实际墙钟：{report['local_stats']['wall_seconds']}秒；并发请求latency仅逐请求保留，不相加当wall。",
        f"本地统计：`{json.dumps(report['local_stats'], ensure_ascii=False)}`。",
        f"工程子代理单列（不计生产每实体）：`{json.dumps(costs['engineering'], ensure_ascii=False)}`。",
        "",
        "### 结论",
        "",
        report["recommendation"],
        "",
        report["coverage_validation_note"] + "。",
        str(report["coverage_note"]),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(render_markdown(build_report(json.loads(args.data.read_text()))))


if __name__ == "__main__":
    main()
