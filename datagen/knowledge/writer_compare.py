"""同20实体、固定材料、双撰写者的机制讲解对照；不生成全量。"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from datagen.knowledge import lean_pipeline as p
from datagen.knowledge.auto_checks import autonomous_materials, bind_checks

ROOT = p.ROOT
OUTPUT = p.DEFAULT / "writer_comparison"
EXAM_RULE = "四选一必须考具体游戏规则，题干不直接给出所问结论，四项形式对称，不能仅正确项带算式或推导。"


def messages(
    packet: dict[str, Any], stage: str, draft: Any = None
) -> list[dict[str, str]]:
    result = p.prompt(packet, stage, draft)
    result[0]["content"] += EXAM_RULE
    p.check_input(result)
    return result


def prepare(directory: Path = OUTPUT) -> dict[str, Any]:
    from datagen.knowledge.lean_materials import prepare_materials

    if (directory / "materials.json").exists():
        raise ValueError("已有冻结材料；不得覆盖或重复发送，后续步骤使用该快照")
    materials = autonomous_materials(prepare_materials())
    if len(materials) != 20:
        raise ValueError("本轮只准原降本20实体")
    p.dump(directory / "materials.json", materials)
    paths = p.prepare(materials, directory / "shared", batch_size=5)
    requests = []
    for path in paths:
        packet = p.load(path)
        packet["auto_checks"] = True
        p.dump(path, packet)
        requests.append(
            {"id": packet["batch_id"], "messages": messages(packet, "draft")}
        )
    # prepare将源码指纹写入冻结packet；复核必须复用请求实际包含的同一份材料。
    frozen = [m for path in paths for m in p.load(path)["materials"]]
    p.dump(directory / "materials.json", frozen)
    p.dump(directory / "writer_requests.json", requests)
    plan = {
        "entities": [m["entity_id"] for m in materials],
        "writer_batches": len(paths),
        "qwen_samples": 3,
        "gpt_samples": 1,
        "same_materials": True,
        "input_byte_bound": p.INPUT_BYTES,
        "gpt_output_limit": p.OUTPUT_TOKENS,
        "full_generation": False,
    }
    p.dump(directory / "plan.json", plan)
    return plan


def session_result(session: Path) -> tuple[str, dict[str, int], dict[str, str]]:
    entries = [
        json.loads(line) for line in session.read_text().splitlines() if line.strip()
    ]
    assistant = [
        e["message"]
        for e in entries
        if e.get("type") == "message"
        and e.get("message", {}).get("role") == "assistant"
    ]
    outputs = [
        part["text"]
        for m in assistant
        for part in m.get("content", [])
        if part.get("type") == "text"
    ]
    if not outputs:
        raise ValueError("子会话没有完整文本输出")
    usage = {
        k: sum(int(m.get("usage", {}).get(k, 0)) for m in assistant)
        for k in ("input", "output", "cacheRead", "cacheWrite", "totalTokens")
    }
    if (
        not usage["totalTokens"]
        or sum(usage[k] for k in ("input", "output", "cacheRead", "cacheWrite"))
        != usage["totalTokens"]
    ):
        raise ValueError("GPT子会话usage缺失或口径不一致")
    return (
        outputs[-1],
        usage,
        {
            "model": assistant[-1].get("model", ""),
            "provider": assistant[-1].get("provider", ""),
        },
    )


def ingest_session(
    session: Path,
    target: Path,
    *,
    stage: str,
    arm: str,
    entity_ids: list[str],
    directory: Path = OUTPUT,
) -> dict[str, Any]:
    if target.exists():
        raise ValueError("禁止覆盖已计费的模型结果")
    text, usage, model = session_result(session)
    target.with_suffix(".raw.txt").parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix(".raw.txt").write_text(text)
    ledger_path = directory / "gpt_ledger.json"
    ledger = p.load(ledger_path) if ledger_path.exists() else []
    identity = str(session)
    if any(e["session_id"] == identity for e in ledger):
        raise ValueError("同一GPT会话不能重复计费/绑定")
    entry = {
        "stage": stage,
        "arm": arm,
        "entity_ids": entity_ids,
        "session_id": identity,
        "request_id": str(target.relative_to(directory)),
        "usage": usage,
        **model,
    }
    ledger.append(entry)
    p.dump(ledger_path, ledger)
    # 先落账单和原文，解析失败也不能遗漏费用。
    value = json.loads(text)
    p.dump(target, value)
    return entry


def combine_gpt(directory: Path = OUTPUT) -> dict[str, Any]:
    docs = []
    for path in sorted(
        (directory / "gpt" / "drafts").glob("batch_[0-9][0-9][0-9].json")
    ):
        docs.extend(p.load(path)["documents"])
    result = {"documents": docs}
    expected = set(p.load(directory / "plan.json")["entities"])
    if {d["entity_id"] for d in docs} != expected or len(docs) != 20:
        raise ValueError("GPT撰写未覆盖恰好20实体")
    p.dump(directory / "gpt" / "merged.json", result)
    return result


def dedup_input(directory: Path = OUTPUT) -> dict[str, Any]:
    documents = []
    for arm in ("gpt", "qwen27b"):
        for doc in p.load(directory / arm / "merged.json")["documents"]:
            documents.append(
                {
                    "arm": arm,
                    "entity_id": doc["entity_id"],
                    "claims": [
                        {"id": c["id"], "text": c["text"]} for c in doc["claims"]
                    ],
                }
            )
    value = {
        "documents": documents,
        "schema": {
            "groups": [
                {
                    "arm": "gpt或qwen27b",
                    "entity_id": "实体",
                    "claim_ids": ["完整等价原文的所有id，单条也须独立一组"],
                }
            ]
        },
        "policy": "只在同组同实体内合并完整等价的规则；条件、数值、对象、时序必须相同，部分包含不能合并。无法确定就分开，宁多勿漏。仅按文本判断等价，不评真假、不改原文。每条候选必须恰好出现一次。",
    }
    p.dump(directory / "dedup_input.json", value)
    return value


def apply_dedup(directory: Path = OUTPUT) -> None:
    groups = p.load(directory / "dedup_response.json")["groups"]
    known = {
        (arm, d["entity_id"])
        for arm in ("gpt", "qwen27b")
        for d in p.load(directory / arm / "merged.json")["documents"]
    }
    if any((g["arm"], g["entity_id"]) not in known for g in groups):
        raise ValueError("语义去重包含未知组或实体")
    for arm in ("gpt", "qwen27b"):
        raw = p.load(directory / arm / "merged.json")
        deduped = copy.deepcopy(raw)
        used: set[tuple[str, str]] = set()
        for doc in deduped["documents"]:
            identity = doc["entity_id"]
            original = {c["id"]: c for c in doc["claims"]}
            retained = []
            for group in groups:
                if group["arm"] != arm or group["entity_id"] != identity:
                    continue
                ids = group["claim_ids"]
                if (
                    not ids
                    or len(ids) != len(set(ids))
                    or not set(ids) <= set(original)
                ):
                    raise ValueError("语义去重组包含错误ID")
                for id_ in ids:
                    key = identity, id_
                    if key in used:
                        raise ValueError("去重候选重复分组")
                    used.add(key)
                # 不从答案质量择优；总是取原采样顺序最早的完整候选。
                representative = next(c for c in doc["claims"] if c["id"] in ids)
                retained.append(representative)
            if {id_ for entity, id_ in used if entity == identity} != set(original):
                raise ValueError("语义去重遗漏候选")
            doc["claims"] = retained
        p.dump(directory / arm / "deduped.json", deduped)


def prepare_reviews(arm: str, directory: Path = OUTPUT) -> list[dict[str, Any]]:
    if arm not in {"gpt", "qwen27b"}:
        raise ValueError("未知撰写组")
    destination = directory / arm
    if (destination / "review_requests.json").exists():
        raise ValueError("已有复核请求快照，不重复准备或覆盖")
    exact = p.load(destination / "merged.json")
    raw = p.load(destination / "deduped.json")
    clean, excluded = p.filter_constraints(raw)
    materials = p.load(directory / "materials.json")
    raw_count = sum(len(d["claims"]) for d in raw["documents"])
    # 所有保留候选使用同一个参数模板入口，失败不能降级绕过。
    packet: dict[str, Any] = {
        "auto_checks": True,
        "materials": copy.deepcopy(materials),
    }
    bind_checks(packet, clean)
    p.validate_draft(packet, clean)
    p.dump(destination / "checked_packet.json", packet)
    p.dump(destination / "checked_draft.json", clean)
    p.dump(destination / "constraint_rejected.json", excluded)
    p.dump(
        destination / "candidate_counts.json",
        {
            "exact_unique_candidates": sum(
                len(d["claims"]) for d in exact["documents"]
            ),
            "semantic_unique_candidates": raw_count,
            "submitted": sum(len(d["claims"]) for d in clean["documents"]),
            "constraint_rejected": len(excluded),
        },
    )
    by_id = {m["entity_id"]: m for m in materials}
    requests = []
    chunk: list[dict[str, Any]] = []

    def make(
        selected: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]:
        ids = {d["entity_id"] for d in selected}
        part: dict[str, Any] = {
            "auto_checks": True,
            "materials": [by_id[d["entity_id"]] for d in selected],
            "generated_checks": [
                c for c in packet["generated_checks"] if c["entity_id"] in ids
            ],
        }
        draft = {"documents": selected}
        return part, draft, messages(part, "review", draft)

    def flush() -> None:
        if not chunk:
            return
        part, draft, prompt = make(chunk)
        ident = f"review_{len(requests):03d}"
        path = destination / "reviews" / ident
        p.dump(path.with_suffix(".packet.json"), part)
        p.dump(path.with_suffix(".draft.json"), draft)
        p.dump(path.with_suffix(".request.json"), prompt)
        requests.append(
            {
                "id": ident,
                "entity_ids": [d["entity_id"] for d in chunk],
                "messages": prompt,
            }
        )
        chunk.clear()

    for doc in clean["documents"]:
        try:
            make(chunk + [doc])
        except ValueError:
            if not chunk:
                raise
            flush()
            make([doc])
        if len(chunk) >= 5:
            flush()
        chunk.append(doc)
    flush()
    p.dump(destination / "review_requests.json", requests)
    return requests


def assemble_arm(arm: str, directory: Path = OUTPUT) -> list[dict[str, Any]]:
    destination = directory / arm
    results = []
    for req in p.load(destination / "review_requests.json"):
        stem = destination / "reviews" / req["id"]
        packet = p.load(stem.with_suffix(".packet.json"))
        draft = p.load(stem.with_suffix(".draft.json"))
        if p.load(stem.with_suffix(".request.json")) != messages(
            packet, "review", draft
        ):
            raise ValueError("待审材料或文本已改变")
        review = p.load(stem.with_suffix(".response.json"))
        result = p.assemble(packet, draft, review)
        for doc in result["documents"]:
            for claim in doc["claims"]:
                claim["global_id"] = f"{arm}/{doc['entity_id']}/{claim['id']}"
        results.append(result)
    p.dump(destination / "results.json", results)
    return results


def comparison_input(directory: Path = OUTPUT) -> dict[str, Any]:
    claims = []
    for arm in ("gpt", "qwen27b"):
        for result in p.load(directory / arm / "results.json"):
            for doc in result["documents"]:
                for c in doc["claims"]:
                    claims.append(
                        {
                            "id": c["global_id"],
                            "entity_id": doc["entity_id"],
                            "text": c["text"],
                            "evidence_ids": c["evidence_ids"],
                            "arm": arm,
                        }
                    )
    value = {
        "claims": claims,
        "schema": {
            "coverage_groups": [
                {
                    "id": "r001",
                    "entity_id": "原实体",
                    "rule_text": "从已通过文本取出的最小完整规则",
                    "gpt_claim_ids": [],
                    "qwen_claim_ids": [],
                    "atomic": True,
                    "relation": "equivalent",
                }
            ]
        },
        "policy": "只比较已通过的规则。每条claim至少出现一次；等价保留完整前提、数值、时序；部分包含必须拆成共同原子和单组新增部分，不能把未完整表达的条件算覆盖。不得由相同主题推断同一规则，不新增游戏事实。",
    }
    p.dump(directory / "coverage_input.json", value)
    return value


def report_data(directory: Path = OUTPUT) -> dict[str, Any]:
    ledger = p.load(directory / "gpt_ledger.json")
    rpc = p.load(directory / "qwen27b/rpc/results.json")
    normalized = p.load(directory / "qwen27b/normalized_results.json")
    local_usage = [
        {"request_id": f"local/{r['request_id']}/{r['sample']}", "usage": r["usage"]}
        for r in rpc["results"]
    ]
    arms = {}
    for arm in ("gpt", "qwen27b"):
        counts = p.load(directory / arm / "candidate_counts.json")
        merged = p.load(directory / arm / "merged.json")
        raw_count = sum(len(d["claims"]) for d in merged["documents"])
        if arm == "qwen27b":
            raw_count += len(merged["metadata"]["duplicates"])
        arms[arm] = {
            "raw_candidates": raw_count,
            "exact_unique_candidates": counts["exact_unique_candidates"],
            "semantic_unique_candidates": counts["semantic_unique_candidates"],
            "constraint_rejected": p.load(directory / arm / "constraint_rejected.json"),
            "results": p.load(directory / arm / "results.json"),
            "writer_usage": [x for x in ledger if x["stage"] == "write"]
            if arm == "gpt"
            else local_usage,
        }
    arms["qwen27b"]["local_stats"] = {
        "wall_seconds": rpc["wall_seconds"],
        "request_latency_seconds": [r["latency_seconds"] for r in rpc["results"]],
        "requests": len(rpc["results"]),
        "samples_per_batch": 3,
        "thinking": "medium",
        "temperature": 1.0,
        "strict_json_success": sum(r["status"] == "success" for r in normalized),
        "normalized_json_success": sum(
            r["normalized_status"] == "success" for r in normalized
        ),
        "failed_sample_count": sum(
            r["normalized_status"] != "success" for r in normalized
        ),
        "normalization_note": "仅剥离完整JSON围栏及外空白，保留原文；语法破损不修复、不重试。raw候选只计可解析响应，失败响应仍全额计费。",
    }
    data = {
        "arms": arms,
        "gpt_ledger": ledger,
        "coverage_groups": p.load(directory / "coverage_response.json")[
            "coverage_groups"
        ],
        "coverage_note": "同一修正后固定材料；GPT每批一次，27B每批三次。两组相同审前语义去重、独立GPT复核与参数化实证；多采样策略是本次允许的额外搜索预算。GPT通过新鲜Pi无工具请求，27B通过直接HTTP；Pi固定系统开销计入GPT真实usage。主调度会话不计；工程子代理另列。",
    }
    engineering = directory / "engineering_ledger.json"
    if engineering.exists():
        data["engineering_ledger"] = p.load(engineering)
    p.dump(directory / "comparison_data.json", data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "prepare-reviews", "assemble", "coverage")
    )
    parser.add_argument("--arm", choices=("gpt", "qwen27b"), default="gpt")
    args = parser.parse_args()
    if args.command == "prepare":
        print(p.compact(prepare()))
    elif args.command == "prepare-reviews":
        if args.arm == "gpt":
            combine_gpt()
        print(
            p.compact(
                [
                    {k: v for k, v in r.items() if k != "messages"}
                    for r in prepare_reviews(args.arm)
                ]
            )
        )
    elif args.command == "assemble":
        print(p.compact({"batches": len(assemble_arm(args.arm))}))
    else:
        print(p.compact({"claims": len(comparison_input()["claims"])}))


if __name__ == "__main__":
    main()
