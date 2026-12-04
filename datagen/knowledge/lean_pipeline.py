"""固定材料、每批一次撰写和一次独立复核；默认只准备请求，不请求服务。

全量输入为已抽取并校验的材料JSON列表；此模块不启动游戏对局或自由探索。
只在参数化实证步骤调用版本化独立场景。生成物始终位于data/knowledge/v0。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from datagen.knowledge.constraints import GAME_VERSION, validate_target
from datagen.knowledge.lean_checks import run_check

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "data/knowledge/v0/preview/lean"
COUNTS = {"cards": 595, "relics": 298, "potions": 64, "monsters": 115}
INPUT_BYTES = 49152
OUTPUT_TOKENS = 8192
BUDGET = 50_000_000
QA_SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0，用自然简洁的中文回答。"
    "未另行说明时没有其他实体的额外效果，目标有足够生命承受伤害。"
)
PLAYER_QUESTION_POLICY = (
    "训练问句必须是玩家自然会问的完整问题，混合反向、对比、是非和具体情境；"
    "不能在内部小标题前拼‘谈到某牌我有个问题’‘我想弄清规则’‘请围绕某牌回答’等套话。"
    "不以笔记栏目、资料字段或机制标题替代问题内容。"
    "带输出格式指令的训练题只考数字、短名称、是否或选项字母；"
    "不得要求JSON值容纳长段中文介绍，长解释保持自然语言。"
)
WRITER_SYSTEM = (
    "你是v0.111.0机制教材撰写者。只根据给定材料，一次输出JSON，不用工具、不检索、不反问。"
    "每实体写1—2条有价值的原子规则，优先牌面未说清的触发、顺序、边界。"
    "数值只能来自facts或生产代码的引擎变量；预览和执行不同时用执行值。"
    "不能把单次观察泛化为不受条件限制的保证；资料不足可不写。"
    "正文及题目不含内部ID、字段名、源码说明、免责声明。证据只放metadata引用。"
    "DOWSING为不可打出的任务牌，只写任务类型/任务机制，不写打出效果、费用、伤害题。"
    "每条规则附1组训练问答和1道四选一闭卷题，干扰项为常见误解且恰好一项正确。"
    "题目默认系统约定：" + QA_SYSTEM + ""
)
REVIEW_SYSTEM = (
    "你是独立机制审稿者。只收到固定材料与待审文本，未收到撰写会话。"
    "不用工具、不检索、不反问，一次输出JSON。逐条以材料中的生产源码判断："
    "成立/不成立/无法判断；概括句、规则、QA答案及选择题唯一性分别判断。"
    "只有完整条件与结论受证据支持才成立，不接受从一次观察推广到所有状态。"
    "check_ids引用的参数化观测必须真正覆盖这条规则；部分覆盖、只测到了无关数值要标仅复核。"
    "执行失败不能降级为仅复核绕过。DOWSING不允许打出效果/费用/伤害题。"
    "正文不许内部ID、字段名、源码说明或免责声明。题目默认系统约定：" + QA_SYSTEM
)
WRITER_SCHEMA = {
    "documents": [
        {
            "entity_id": "材料中的ID",
            "summary": "一句概括，不增加新事实",
            "claims": [
                {
                    "id": "该实体内唯一短编号",
                    "text": "一条独立中文规则",
                    "evidence_ids": ["材料证据id"],
                    "check_ids": ["材料检查id，若没有完全对应的可为空"],
                    "qa": {"question": "自然问题", "answer": "简短答案"},
                    "exam": {
                        "question": "自然问题",
                        "options": {"A": "选项", "B": "选项", "C": "选项", "D": "选项"},
                        "answer": "A",
                    },
                }
            ],
        }
    ]
}
REVIEW_SCHEMA = {
    "documents": [
        {
            "entity_id": "材料中的ID",
            "summary_verdict": "成立/不成立/无法判断",
            "claims": [
                {
                    "id": "待审编号",
                    "verdict": "成立/不成立/无法判断",
                    "reason": "具体理由",
                    "qa_verdict": "成立/不成立/无法判断",
                    "exam_verdict": "成立/不成立/无法判断",
                    "check_verdict": "实证匹配/仅复核",
                    "check_reason": "实际覆盖哪些内容，未覆盖什么",
                }
            ],
        }
    ]
}


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def output_path(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(ROOT / "data/knowledge/v0"):
        raise ValueError("生成物必须位于data/knowledge/v0")
    return path


def prompt(
    packet: dict[str, Any], stage: str, draft: Any = None
) -> list[dict[str, str]]:
    materials = []
    # 检查的完整执行配置只在本地保存；模型读目标与真实结果，不读冗长场景JSON。
    for entity in packet["materials"]:
        item = {k: v for k, v in entity.items() if k != "check_catalog"}
        item["check_catalog"] = [
            {
                "id": c["id"],
                "description": c["description"],
                "template": c["spec"]["template"],
                "observations": c.get("observations"),
                "status": c.get("status"),
            }
            for c in entity["check_catalog"]
        ]
        materials.append(item)
    schema = WRITER_SCHEMA if stage == "draft" else REVIEW_SCHEMA
    body: dict[str, Any] = {"输出结构": schema, "材料": materials}
    if packet.get("auto_checks"):
        from datagen.knowledge.auto_checks import INSTRUCTIONS, SCHEMA

        if stage == "draft":
            body["参数化检查说明"] = INSTRUCTIONS
            body["输出结构"] = json.loads(compact(WRITER_SCHEMA))
            claim_schema = body["输出结构"]["documents"][0]["claims"][0]
            claim_schema["check_ids"] = []
            claim_schema["check_specs"] = SCHEMA
        else:
            body["实际执行结果"] = [
                {
                    k: c.get(k)
                    for k in (
                        "entity_id",
                        "id",
                        "description",
                        "status",
                        "observations",
                        "reason",
                    )
                }
                for c in packet.get("generated_checks", [])
            ]
    if stage == "review":
        body["待审"] = draft
    system = WRITER_SYSTEM if stage == "draft" else REVIEW_SYSTEM
    if packet.get("question_policy") == "player_v2":
        system += PLAYER_QUESTION_POLICY
    return [
        {
            "role": "system",
            "content": system,
        },
        {"role": "user", "content": compact(body)},
    ]


def check_input(messages: list[dict[str, str]]) -> int:
    # 对字节级BPE，UTF-8字节数加1024作为输入token保守预留；不把缓存当免费。
    bound = len(compact(messages).encode()) + 1024
    if bound > INPUT_BYTES:
        raise ValueError(
            f"请求超过{INPUT_BYTES}字节输入预留；须缩小批次或补做紧凑抽取，禁止截断证据"
        )
    return bound


def prepare(
    materials: list[dict[str, Any]], directory: Path, batch_size: int = 5
) -> list[Path]:
    if not 1 <= batch_size <= 10:
        raise ValueError("批次必须为1—10实体")
    if not materials:
        raise ValueError("材料清单为空，未生成请求")
    if (directory.parent / "usage.json").exists() or (
        directory.parent / "execution_started.json"
    ).exists():
        raise ValueError("目标已有模型调用记录，禁止覆盖冻结请求；请使用新的输出目录")
    identities = [m["entity_id"] for m in materials]
    if len(identities) != len(set(identities)):
        raise ValueError("材料实体重复")
    paths = []
    for n in range(0, len(materials), batch_size):
        selected = json.loads(compact(materials[n : n + batch_size]))
        for entity in selected:
            validate_target(entity["category"], entity["entity_id"])
            if not entity["evidence"]:
                raise ValueError("实体缺少生产源码证据")
            for evidence in entity["evidence"]:
                source = (ROOT / evidence["path"]).resolve()
                if (
                    not source.is_relative_to(
                        ROOT / "third_party/spire-mentor/sts2-rs/crates"
                    )
                    or source.suffix != ".rs"
                ):
                    raise ValueError("证据必须为模拟器生产Rust")
                evidence["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            for c in entity["check_catalog"]:
                c["spec"]["scenario"]["game_version"] = GAME_VERSION
                result = run_check(c["spec"])
                c["status"] = result["status"]
                c["observations"] = result.get("observed", result.get("observations"))
                c["execution"] = result
        packet = {
            "batch_id": f"batch_{len(paths):03d}",
            "question_policy": "player_v2",
            "game_version": GAME_VERSION,
            "materials": selected,
        }
        messages = prompt(packet, "draft")
        check_input(messages)
        path = directory / f"{packet['batch_id']}.json"
        dump(path, packet)
        dump(path.with_suffix(".draft_request.json"), messages)
        paths.append(path)
    dump(
        directory / "plan.json",
        {
            "entities": len(materials),
            "batches": len(paths),
            "calls": 2 * len(paths),
            "max_total_tokens_bound": 2 * len(paths) * (INPUT_BYTES + OUTPUT_TOKENS),
            "batch_size": batch_size,
            "input_token_reserve_per_call": INPUT_BYTES,
            "max_output_tokens": OUTPUT_TOKENS,
            "no_tools": True,
            "retries": 0,
        },
    )
    return paths


def play_question(claim: dict[str, Any]) -> bool:
    return any(
        any(word in q for word in ("打出", "造成伤害", "消耗能量", "能量费用"))
        for q in (claim["qa"]["question"], claim["exam"]["question"])
    )


def filter_constraints(
    draft: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """硬约束不耗额外模型调用；整条候选淘汰，原文另存，不自行改答案。"""
    clean = json.loads(compact(draft))
    rejected = []
    for doc in clean["documents"]:
        retained = []
        for claim in doc["claims"]:
            try:
                validate_target(
                    "cards", doc["entity_id"], play_question=play_question(claim)
                )
            except ValueError as exc:
                rejected.append(
                    {"entity_id": doc["entity_id"], "claim": claim, "reason": str(exc)}
                )
            else:
                retained.append(claim)
        doc["claims"] = retained
    return clean, rejected


def validate_draft(packet: dict[str, Any], draft: dict[str, Any]) -> None:
    material = {m["entity_id"]: m for m in packet["materials"]}
    docs = draft["documents"]
    if len(docs) != len(material) or {d["entity_id"] for d in docs} != set(material):
        raise ValueError("撰写输出实体不对应本批材料")
    for doc in docs:
        m = material[doc["entity_id"]]
        for source in m["evidence"]:
            if (
                hashlib.sha256((ROOT / source["path"]).read_bytes()).hexdigest()
                != source["sha256"]
            ):
                raise ValueError("生产源码已变更，必须重新抽取与复核")
        evidence = {e["id"] for e in m["evidence"]}
        checks = {c["id"] for c in m["check_catalog"]} | {
            c["id"]
            for c in packet.get("generated_checks", [])
            if c["entity_id"] == doc["entity_id"]
        }
        seen = set()
        for claim in doc["claims"]:
            if claim["id"] in seen:
                raise ValueError("断言编号重复")
            seen.add(claim["id"])
            if not claim["evidence_ids"] or not set(claim["evidence_ids"]) <= evidence:
                raise ValueError("断言引用未提供的证据")
            if not set(claim["check_ids"]) <= checks:
                raise ValueError("断言引用未提供的检查")
            exam = claim["exam"]
            validate_target(
                m["category"], m["entity_id"], play_question=play_question(claim)
            )
            if set(exam["options"]) != set("ABCD") or exam["answer"] not in "ABCD":
                raise ValueError("选择题结构错误")


def assemble(
    packet: dict[str, Any], draft: dict[str, Any], review: dict[str, Any]
) -> dict[str, Any]:
    validate_draft(packet, draft)
    reviewed = {d["entity_id"]: d for d in review["documents"]}
    if len(reviewed) != len(review["documents"]):
        raise ValueError("复核实体重复")
    if set(reviewed) != {d["entity_id"] for d in draft["documents"]}:
        raise ValueError("独立复核实体不对应")
    materials = {m["entity_id"]: m for m in packet["materials"]}
    kept, rejected, stats = [], [], []
    for doc in draft["documents"]:
        entity_id = doc["entity_id"]
        m = materials[entity_id]
        rdoc = reviewed[entity_id]
        decisions = {r["id"]: r for r in rdoc["claims"]}
        if len(decisions) != len(rdoc["claims"]) or set(decisions) != {
            c["id"] for c in doc["claims"]
        }:
            raise ValueError("复核断言缺失或重复")
        evidence = {e["id"]: e for e in m["evidence"]}
        catalog = {c["id"]: c for c in m["check_catalog"]}
        catalog.update(
            {
                c["id"]: c
                for c in packet.get("generated_checks", [])
                if c["entity_id"] == entity_id
            }
        )
        claims = []
        for claim in doc["claims"]:
            verdict = decisions[claim["id"]]
            results = [catalog[k]["execution"] for k in claim["check_ids"]]
            if any(
                verdict[k] != "成立" for k in ("verdict", "qa_verdict", "exam_verdict")
            ) or any(r["status"] in {"failed", "rejected"} for r in results):
                rejected.append(
                    {"entity_id": entity_id, "claim": claim, "review": verdict}
                )
                continue
            verified = (
                bool(results)
                and all(r["status"] == "passed" for r in results)
                and verdict["check_verdict"] == "实证匹配"
            )
            claims.append(
                {
                    **claim,
                    "evidence": [evidence[k] for k in claim["evidence_ids"]],
                    "review": verdict,
                    "verification": "引擎实证" if verified else "仅复核",
                    "engine_results": results,
                }
            )
        if claims:
            kept.append(
                {
                    "entity_id": entity_id,
                    "category": m["category"],
                    "title": f"{m['name_zh']}：机制讲解",
                    "summary": doc["summary"]
                    if rdoc["summary_verdict"] == "成立"
                    else "",
                    "claims": claims,
                    "game_version": GAME_VERSION,
                }
            )
        stats.append(
            {
                "entity_id": entity_id,
                "category": m["category"],
                "name": m["name_zh"],
                "submitted": len(doc["claims"]),
                "kept": len(claims),
                "verified": sum(c["verification"] == "引擎实证" for c in claims),
                "review_rejected": sum(
                    decisions[c["id"]]["verdict"] != "成立" for c in doc["claims"]
                ),
            }
        )
    return {"documents": kept, "rejected": rejected, "per_entity": stats}


def api_usage(raw: dict[str, Any] | None) -> dict[str, Any]:
    if (
        not raw
        or not isinstance(raw.get("total_tokens"), int)
        or raw["total_tokens"] <= 0
    ):
        raise ValueError("模型未返回真实usage，停止执行，不填0")
    total_input = raw["prompt_tokens"]
    cached = (raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    output = raw["completion_tokens"]
    if total_input + output != raw["total_tokens"] or not 0 <= cached <= total_input:
        raise ValueError("模型usage计数不一致")
    # OpenAI prompt_tokens已含缓存；与Pi input不含cacheRead的口径区别处理。
    return {
        "usage": {
            "input": total_input - cached,
            "output": output,
            "cacheRead": cached,
            "cacheWrite": 0,
            "totalTokens": raw["total_tokens"],
        },
        "model_calls": 1,
    }


def measured_report(
    results: list[dict[str, Any]], ledger: list[dict[str, Any]]
) -> dict[str, Any]:
    rows = [dict(row) for result in results for row in result["per_entity"]]
    index = {r["entity_id"]: r for r in rows}
    for row in rows:
        row.update(draft_tokens=0.0, review_tokens=0.0, cached_tokens=0.0)
    stages: dict[str, set[str]] = {"draft": set(), "review": set()}
    seen = set()
    for entry in ledger:
        stage, ids = entry["stage"], entry["entity_ids"]
        if entry["model_calls"] != 1 or not ids:
            raise ValueError("精简流程每批每阶段必须恰好一次模型调用")
        session = entry.get("session_id", entry.get("request_id"))
        if not session or session in stages["review" if stage == "draft" else "draft"]:
            raise ValueError("撰写与复核必须使用独立请求/会话")
        stages[stage].add(session)
        usage = entry["usage"]
        for entity_id in ids:
            key = (stage, entity_id)
            if key in seen and not entry.get("repeat_reason"):
                raise ValueError("同一实体同一阶段重复计费；须单列重试而非隐藏")
            seen.add(key)
            index[entity_id][f"{stage}_tokens"] += usage["totalTokens"] / len(ids)
            index[entity_id]["cached_tokens"] += usage.get("cacheRead", 0) / len(ids)
    for row in rows:
        if not row["draft_tokens"] or not row["review_tokens"]:
            raise ValueError("缺少实际撰写或复核usage")
        row["total_tokens"] = row["draft_tokens"] + row["review_tokens"]
    projection = {}
    for category, population in COUNTS.items():
        sample = [r["total_tokens"] for r in rows if r["category"] == category]
        if not sample:
            raise ValueError("缺少类别的实测数据")
        projection[category] = {
            "sample": len(sample),
            "population": population,
            "mean_tokens": sum(sample) / len(sample),
            "projected_tokens": math.ceil(sum(sample) / len(sample) * population),
        }
    retained = sum(r["kept"] for r in rows)
    submitted = sum(r["submitted"] for r in rows)
    projected = sum(p["projected_tokens"] for p in projection.values())
    return {
        "scope": "另20实体，固定材料一次撰写+一次独立复核，含QA与四选一，不全量",
        "allocation": "每批5实体均摊真实usage；total包含缓存读取，reasoning已包含在output中",
        "per_entity": rows,
        "submitted": submitted,
        "retained": retained,
        "verified": sum(r["verified"] for r in rows),
        "review_only": retained - sum(r["verified"] for r in rows),
        "review_rejected": sum(r["review_rejected"] for r in rows),
        "total_tokens": sum(e["usage"]["totalTokens"] for e in ledger),
        "cached_tokens": sum(e["usage"].get("cacheRead", 0) for e in ledger),
        "model_calls": len(ledger),
        "by_category": projection,
        "projected_tokens": projected,
        "projected_with_20pct_reserve": math.ceil(projected * 1.2),
        "full_hard_bound": 2
        * math.ceil(sum(COUNTS.values()) / 5)
        * (INPUT_BYTES + OUTPUT_TOKENS),
        "budget": BUDGET,
    }


def apply_manual_exclusions(
    results: list[dict[str, Any]], exclusions: list[dict[str, Any]]
) -> None:
    """逐条审读只能进一步删除，不得把复核未通过项强行纳入。"""
    for exclusion in exclusions:
        matches = []
        for result in results:
            for doc in result["documents"]:
                for claim in doc["claims"]:
                    if (doc["entity_id"], claim["id"]) == (
                        exclusion["entity_id"],
                        exclusion["claim_id"],
                    ):
                        matches.append((result, doc, claim))
        if len(matches) != 1:
            raise ValueError("逐条审读排除记录未唯一匹配当前候选")
        result, doc, claim = matches[0]
        if claim["text"] != exclusion["text"]:
            raise ValueError("逐条审读原文已改动，须重新审读")
        doc["claims"].remove(claim)
        result["rejected"].append(
            {"entity_id": doc["entity_id"], "claim": claim, "manual_review": exclusion}
        )
        if not doc["claims"]:
            result["documents"].remove(doc)
        row = next(
            row for row in result["per_entity"] if row["entity_id"] == doc["entity_id"]
        )
        row["kept"] -= 1
        row["verified"] -= int(claim["verification"] == "引擎实证")
        row["manual_excluded"] = row.get("manual_excluded", 0) + 1


def export(directory: Path) -> dict[str, Any]:
    results = []
    for path in sorted((directory / "batches").glob("batch_[0-9][0-9][0-9].json")):
        packet, draft = load(path), load(path.with_suffix(".draft.json"))
        for stage in ("draft", "review"):
            if load(path.with_suffix(f".{stage}_request.json")) != prompt(
                packet, stage, draft
            ):
                raise ValueError("待审文本或材料已改动，必须重新调用独立复核")
        result = assemble(packet, draft, load(path.with_suffix(".review.json")))
        results.append(result)
    exclusions = (
        load(directory / "manual_exclusions.json")
        if (directory / "manual_exclusions.json").exists()
        else []
    )
    apply_manual_exclusions(results, exclusions)
    report = measured_report(results, load(directory / "usage.json"))
    report["manual_excluded"] = len(exclusions)
    report["retained_entities"] = sum(len(result["documents"]) for result in results)
    observed = sum(
        bool(c["engine_results"])
        and all(r["status"] == "passed" for r in c["engine_results"])
        for result in results
        for d in result["documents"]
        for c in d["claims"]
    )
    report["assertions_with_runtime_cases"] = observed
    report["partial_verification"] = observed - report["verified"]
    report["no_runtime_evidence"] = report["retained"] - observed
    report["constraint_rejected"] = sum(
        len(load(path))
        for path in (directory / "batches").glob("*.constraint_rejections.json")
    )
    report["raw_candidates"] = report["submitted"] + report["constraint_rejected"]
    dump(directory / "report.json", report)
    dump(directory / "decisions.json", results)
    documents, qa, exam = [], [], []
    for result in results:
        for doc in result["documents"]:
            text = "\n\n".join(
                [
                    doc["title"],
                    *([doc["summary"]] if doc["summary"] else []),
                    *[c["text"] for c in doc["claims"]],
                ]
            )
            documents.append({"text": text, "metadata": doc})
            for claim in doc["claims"]:
                metadata = {
                    "entity_id": doc["entity_id"],
                    "game_version": GAME_VERSION,
                    "claim": claim["id"],
                    "verification": claim["verification"],
                    "evidence": claim["evidence"],
                }
                qa.append(
                    {
                        "messages": [
                            {"role": "system", "content": QA_SYSTEM},
                            {"role": "user", "content": claim["qa"]["question"]},
                            {"role": "assistant", "content": claim["qa"]["answer"]},
                        ],
                        "metadata": metadata,
                    }
                )
                exam.append(
                    {
                        "id": f"lean/{doc['entity_id']}/{claim['id']}",
                        "question": claim["exam"]["question"],
                        "choices": claim["exam"]["options"],
                        "answer": claim["exam"]["answer"],
                        "category": doc["category"],
                        "character": None,
                        "system_prompt": QA_SYSTEM
                        + '只输出完整JSON：{"答案":...}；选择题答选项字母。',
                        "question_type": "mechanism_explanation",
                        "metadata": metadata,
                    }
                )
    for name, data in (("explanations", documents), ("qa", qa), ("exam", exam)):
        (directory / f"{name}.jsonl").write_text(
            "".join(compact(row) + "\n" for row in data)
        )
    return report


def execute(
    directory: Path, base_url: str, model: str, api_key: str, budget: int
) -> None:
    from eval.llm_client import OpenAIClient

    if (directory / "usage.json").exists() or (
        directory / "execution_started.json"
    ).exists():
        raise ValueError("已有调用记录，禁止重复发送；不自动重试")
    plan = load(directory / "batches/plan.json")
    if plan["max_total_tokens_bound"] > budget:
        raise ValueError("保守请求总预留超过预算，未发起任何模型调用")
    dump(
        directory / "execution_started.json",
        {"budget": budget, "no_tools": True, "retries": 0},
    )
    client = OpenAIClient(
        base_url=base_url, model=model, api_key=api_key, max_tokens=OUTPUT_TOKENS
    )
    ledger: list[dict[str, Any]] = []
    try:
        for path in sorted((directory / "batches").glob("batch_[0-9][0-9][0-9].json")):
            packet = load(path)
            draft = None
            for stage in ("draft", "review"):
                messages = prompt(packet, stage, draft)
                reserved = check_input(messages) + OUTPUT_TOKENS
                if sum(e["usage"]["totalTokens"] for e in ledger) + reserved > budget:
                    raise ValueError("剩余预算不足下一请求的保守预留，停止")
                dump(path.with_suffix(f".{stage}_request.json"), messages)
                reply = client(
                    messages
                )  # SDK不传tools，每个请求只有system+user，不继承撰写历史。
                path.with_suffix(f".{stage}.raw.txt").write_text(reply.content)
                dump(
                    path.with_suffix(f".{stage}.receipt.json"),
                    {"usage": reply.usage, "finish_reason": reply.finish_reason},
                )
                entry = {
                    **api_usage(reply.usage),
                    "stage": stage,
                    "entity_ids": [m["entity_id"] for m in packet["materials"]],
                    "request_id": f"{packet['batch_id']}.{stage}",
                }
                ledger.append(entry)
                dump(directory / "usage.json", ledger)
                path.with_suffix(f".{stage}.raw.txt").write_text(reply.content)
                if reply.finish_reason != "stop":
                    raise ValueError("模型输出未正常结束，已记录usage；不自动重试")
                value = json.loads(reply.content)
                if stage == "draft":
                    value, rejected = filter_constraints(value)
                    dump(path.with_suffix(".constraint_rejections.json"), rejected)
                    if packet.get("auto_checks"):
                        from datagen.knowledge.auto_checks import bind_checks

                        bind_checks(packet, value)
                        dump(path, packet)
                dump(path.with_suffix(f".{stage}.json"), value)
                if stage == "draft":
                    validate_draft(packet, value)
                    draft = value
    finally:
        client.close()
    export(directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "review-requests", "export", "run")
    )
    parser.add_argument("--materials", type=Path, default=DEFAULT / "materials.json")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument(
        "--auto-checks",
        action="store_true",
        help="同一次撰写调用输出检查参数，不使用逐实体预置检查目录",
    )
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--budget-tokens", type=int, default=BUDGET)
    parser.add_argument(
        "--execute", action="store_true", help="允许真实请求；默认不请求任何服务"
    )
    parser.add_argument(
        "--confirm-full", action="store_true", help="用户确认后才可运行超过20实体"
    )
    args = parser.parse_args()
    directory = output_path(args.output)
    if args.command == "prepare":
        materials = load(args.materials)
        if len(materials) > 20 and not args.confirm_full:
            parser.error("超过20实体须明确确认全量；当前用户尚未确认")
        if args.auto_checks:
            from datagen.knowledge.auto_checks import autonomous_materials

            materials = autonomous_materials(materials)
        paths = prepare(materials, directory / "batches", args.batch_size)
        if args.auto_checks:
            for path in paths:
                packet = load(path)
                packet["auto_checks"] = True
                dump(path, packet)
                dump(path.with_suffix(".draft_request.json"), prompt(packet, "draft"))
        print(compact(load(directory / "batches/plan.json")))
    elif args.command == "review-requests":
        for path in sorted((directory / "batches").glob("batch_[0-9][0-9][0-9].json")):
            packet, draft = load(path), load(path.with_suffix(".draft.json"))
            validate_draft(packet, draft)
            messages = prompt(packet, "review", draft)
            check_input(messages)
            dump(path.with_suffix(".review_request.json"), messages)
    elif args.command == "export":
        print(compact(export(directory)))
    else:
        plan = load(directory / "batches/plan.json")
        if plan["entities"] > 20 and not args.confirm_full:
            parser.error("用户确认前禁止全量执行")
        if not args.execute:
            print(compact({"dry_run": True, **plan}))
            return
        if not args.base_url or not args.model or not args.api_key_file:
            parser.error(
                "真实请求需明确提供base-url、model和api-key-file；本轮禁止请求模型服务"
            )
        execute(
            directory,
            args.base_url,
            args.model,
            args.api_key_file.read_text().strip(),
            args.budget_tokens,
        )


if __name__ == "__main__":
    main()
