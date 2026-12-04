"""三作者组的离线审计胶水；不调用作者或审稿模型，不更改已计费资料。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from datagen.knowledge import auto_checks
from datagen.knowledge import lean_pipeline as p
from datagen.knowledge.writer_compare import EXAM_RULE

SOURCE = p.DEFAULT / "writer_comparison/modes_v1"
OUTPUT = SOURCE / "review_v1"
ARMS = ("gpt", "off", "medium")
ERROR_KINDS = {
    "factual_error",
    "missing_condition",
    "unsupported",
    "wording",
    "qa_error",
    "exam_error",
    "check_error",
}
FACTUAL_RULE = (
    "每条claim还必须给factual_verdict与error_kinds。factual_verdict单独判断正文知识真假，"
    "不把措辞、格式、QA或选择题问题当作正文知识错误；取成立/不成立/无法判断。"
    "error_kinds为数组，仅可用factual_error、missing_condition、unsupported、wording、"
    "qa_error、exam_error、check_error，可为空。正文不成立必须有factual_error或missing_condition；"
    "证据不足记无法判断及unsupported，不硬算知识错误。原verdict是完整候选是否合格，"
    "qa_verdict、exam_verdict、check_verdict、reason及check_reason仍必须逐项填写。"
    "factual_verdict非成立时verdict不能为成立；不得改写正文、答案或引擎执行结果。"
    "QA_SYSTEM已有无其他实体额外效果、目标生命足够的默认条件；正文没重复这些默认前提不算missing_condition。"
    "只有源码能指出具体缺失条件导致结论不成立，才标missing_condition及factual_verdict不成立；材料不足则无法判断及unsupported。"
    "正文事实对但有内部ID、术语或复合不原子问题属于wording；QA或试题错不自动计正文事实错。"
    "快照越界、类型、非法步骤等检查配置错误单列check_error，不能用作正文事实反证；完整交付仍按原verdict判断。"
)


def _load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _directory(directory: Path) -> Path:
    directory = directory.resolve()
    if not directory.is_relative_to(OUTPUT.resolve()):
        raise ValueError("只能写入新的review_v1目录，禁止改旧产物")
    return directory


def _arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError("未知arm")


def _source_materials() -> list[dict[str, Any]]:
    manifest = _load(SOURCE / "manifest.json")
    for name, expected in manifest["files"].items():
        if _sha(SOURCE / "frozen" / name) != expected:
            raise ValueError("冻结材料或GPT参考SHA改变")
    return _load(SOURCE / "frozen/materials.json")


def _verify(directory: Path) -> dict[str, Any]:
    manifest = _load(directory / "manifest.json")
    _source_materials()
    if manifest["source"] != str(SOURCE.resolve()):
        raise ValueError("审计来源改变")
    for path, expected in manifest["source_files"].items():
        if _sha(SOURCE / path) != expected:
            raise ValueError("原始资料SHA改变")
    for path, expected in manifest["files"].items():
        if _sha(directory / path) != expected:
            raise ValueError("审计raw或去重输入SHA改变")
    return manifest


def prepare(directory: Path = OUTPUT) -> dict[str, Any]:
    """冻结三arm原始候选与仅含id/text的语义去重输入；不运行检查或模型。"""
    directory = _directory(directory)
    if directory.exists():
        raise ValueError("审计目录已存在，禁止覆盖")
    materials = _source_materials()
    expected = [m["entity_id"] for m in materials]
    source_files = ["manifest.json", "frozen/materials.json", "frozen/gpt_ledger.json"]
    raw = {}
    gpt_docs = []
    for index in range(4):
        name = f"frozen/gpt/drafts/batch_{index:03d}.json"
        source_files.extend([name, name.replace(".json", ".raw.txt")])
        gpt_docs.extend(_load(SOURCE / name)["documents"])
    raw["gpt"] = {"documents": gpt_docs}
    for arm in ("off", "medium"):
        source_files.extend(
            [
                f"{arm}/merged.json",
                f"{arm}/normalized_results.json",
                f"{arm}/rpc/results.json",
            ]
        )
        raw[arm] = _load(SOURCE / arm / "merged.json")
    documents = []
    for arm in ARMS:
        docs = raw[arm]["documents"]
        if [d["entity_id"] for d in docs] != expected:
            raise ValueError("三arm必须覆盖同一冻结实体及顺序")
        for doc in docs:
            ids = [c["id"] for c in doc["claims"]]
            if len(ids) != len(set(ids)):
                raise ValueError("原始claim id重复")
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
                    "arm": "gpt/off/medium",
                    "entity_id": "原实体ID",
                    "claim_ids": ["同arm同entity的全部完全等价候选ID；单条也成一组"],
                    "relation": "equivalent",
                }
            ]
        },
        "policy": (
            "每个原候选恰好覆盖一次；只在相同arm与entity内合并整条完全等价的规则。"
            "前提、对象、条件、数值、时序、结论必须完整相同，部分包含不得合并，无法确定就分开。"
            "relation必须为equivalent；不跨arm合并，不判断真假，不择优，不改原文。"
            "程序按原采样顺序选最早的完整候选，不能由分组顺序或答案质量选择代表。"
        ),
    }
    source_hashes = {name: _sha(SOURCE / name) for name in source_files}
    directory.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        _save(directory / arm / "raw.json", raw[arm])
        failures = (
            []
            if arm == "gpt"
            else [
                {**r, "source": str(SOURCE / arm / "normalized_results.json")}
                for r in _load(SOURCE / arm / "normalized_results.json")
                if r["normalized_status"] != "success"
            ]
        )
        _save(directory / arm / "author_failures.json", failures)
    _save(directory / "semantic_dedup_input.json", value)
    paths = ["semantic_dedup_input.json"] + [
        f"{arm}/{name}.json" for arm in ARMS for name in ("raw", "author_failures")
    ]
    manifest = {
        "source": str(SOURCE.resolve()),
        "source_files": source_hashes,
        "files": {name: _sha(directory / name) for name in paths},
        "entities": expected,
        "arms": list(ARMS),
        "gpt_reference": _load(SOURCE / "manifest.json")["gpt_reference"],
    }
    _save(directory / "manifest.json", manifest)
    return {
        "directory": str(directory),
        "semantic_dedup_input": str(directory / "semantic_dedup_input.json"),
        "raw": {arm: str(directory / arm / "raw.json") for arm in ARMS},
    }


def apply_semantic_groups(
    response: dict[str, Any] | Path, directory: Path = OUTPUT
) -> dict[str, Any]:
    """消费外部语义裁定；仅校验分组完整性，不自行推断完全等价。"""
    directory = _directory(directory)
    _verify(directory)
    if (directory / "semantic_binding.json").exists() or any(
        (directory / arm / "deduped.json").exists() for arm in ARMS
    ):
        raise ValueError("语义分组已应用或中断，禁止覆盖")
    value = _load(response) if isinstance(response, Path) else copy.deepcopy(response)
    raw = {arm: _load(directory / arm / "raw.json") for arm in ARMS}
    available = {
        (arm, d["entity_id"]): {c["id"] for c in d["claims"]}
        for arm in ARMS
        for d in raw[arm]["documents"]
    }
    used: set[tuple[str, str, str]] = set()
    groups: dict[tuple[str, str], list[set[str]]] = {}
    for group in value["groups"]:
        key = group["arm"], group["entity_id"]
        ids = group["claim_ids"]
        if key not in available:
            raise ValueError("未知arm或entity，禁止跨组")
        if group.get("relation") != "equivalent":
            raise ValueError("只允许整条完全等价分组")
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(x, str) for x in ids)
            or len(ids) != len(set(ids))
            or not set(ids) <= available[key]
        ):
            raise ValueError("语义分组ID无效")
        for identity in ids:
            identity_key = (*key, identity)
            if identity_key in used:
                raise ValueError("语义候选重复覆盖")
            used.add(identity_key)
        groups.setdefault(key, []).append(set(ids))
    expected = {(*key, identity) for key, ids in available.items() for identity in ids}
    if used != expected:
        raise ValueError("语义分组遗漏候选")
    outputs = {}
    for arm in ARMS:
        result = copy.deepcopy(raw[arm])
        provenance = []
        for doc in result["documents"]:
            candidates = doc["claims"]
            retained = []
            for group in groups.get((arm, doc["entity_id"]), []):
                first = next(c for c in candidates if c["id"] in group)
                retained.append(first)
                provenance.append(
                    {
                        "entity_id": doc["entity_id"],
                        "representative": first["id"],
                        "claim_ids": [c["id"] for c in candidates if c["id"] in group],
                    }
                )
            selected = {c["id"] for c in retained}
            doc["claims"] = [c for c in candidates if c["id"] in selected]
        outputs[arm] = result, provenance
    _save(directory / "semantic_dedup_response.json", value)
    for arm, (result, provenance) in outputs.items():
        _save(directory / arm / "deduped.json", result)
        _save(directory / arm / "semantic_provenance.json", provenance)
    binding = {
        name: _sha(directory / name)
        for name in ["semantic_dedup_response.json"]
        + [
            f"{arm}/{stem}.json"
            for arm in ARMS
            for stem in ("deduped", "semantic_provenance")
        ]
    }
    _save(directory / "semantic_binding.json", binding)
    return {arm: str(directory / arm / "deduped.json") for arm in ARMS}


class InputTooLarge(ValueError):
    """完整证据与候选超过输入预算；只能拆块，不能截断。"""


def _public_draft(draft: dict[str, Any]) -> dict[str, Any]:
    fields = ("id", "text", "evidence_ids", "check_ids", "check_specs", "qa", "exam")
    return {
        "documents": [
            {
                "entity_id": d["entity_id"],
                "summary": d["summary"],
                "claims": [
                    {k: copy.deepcopy(c[k]) for k in fields if k in c}
                    for c in d["claims"]
                ],
            }
            for d in draft["documents"]
        ]
    }


def review_messages(
    packet: dict[str, Any], draft: dict[str, Any]
) -> list[dict[str, str]]:
    """三arm统一盲审提示；不暴露arm、采样来源或作者metadata。"""
    result = p.prompt(packet, "review", _public_draft(draft))
    result[0]["content"] += EXAM_RULE + FACTUAL_RULE
    body = json.loads(result[1]["content"])
    schema = body["输出结构"]["documents"][0]["claims"][0]
    schema["factual_verdict"] = "成立/不成立/无法判断"
    schema["error_kinds"] = ["允许的error_kinds类别，可为空数组"]
    if packet.get("diagnostic_only"):
        body["诊断范围"] = (
            "这些候选已因结构引用错误永久排除，本请求只补充正文事实、QA和试题的独立裁定。"
            "实际执行结果中的绑定报错为原始错误记录，未知check_ids原样保留，未执行或修复这些引用。"
            "请按同一taxonomy逐项给factual_verdict/error_kinds及原有审稿字段；"
            "结构引用错误不能自动算正文事实错误，证据不足仍用无法判断及unsupported。"
            "任何裁定均不改变结构拒绝状态，不参与p.assemble或净存活断言选择。"
        )
    result[1]["content"] = p.compact(body)
    try:
        p.check_input(result)
    except ValueError as exc:
        raise InputTooLarge(str(exc)) from exc
    return result


def _verify_semantic(directory: Path) -> None:
    _verify(directory)
    binding = _load(directory / "semantic_binding.json")
    for name, expected in binding.items():
        if _sha(directory / name) != expected:
            raise ValueError("语义裁定或候选SHA改变")


def _reference_errors(
    material: dict[str, Any], claim: dict[str, Any]
) -> list[dict[str, Any]]:
    # inline check_ids由既有bind_checks按preset过滤并绑定spec新ID，不能抢先拒绝。
    errors = []
    for key, catalog in (("evidence_ids", "evidence"),):
        ids = claim.get(key)
        allowed = {item["id"] for item in material[catalog]}
        if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
            errors.append({"field": key, "kind": "invalid_reference_type"})
            continue
        unknown = [x for x in ids if x not in allowed]
        if unknown:
            errors.append({"field": key, "kind": "unknown_reference", "ids": unknown})
        if key == "evidence_ids" and not ids:
            errors.append({"field": key, "kind": "empty_evidence_reference"})
    return errors


def _check_spec_shape(claim: dict[str, Any]) -> None:
    specs = claim.get("check_specs", [])
    if not isinstance(specs, list) or len(specs) > 2:
        raise ValueError("每条断言最多2个参数化检查")
    for spec in specs:
        if (
            not isinstance(spec, dict)
            or not isinstance(spec.get("steps", []), list)
            or len(spec.get("steps", [])) > 16
        ):
            raise ValueError("参数化检查须为对象，steps须为最多16步的数组")


def _part(
    packet: dict[str, Any], docs: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]:
    by_id = {m["entity_id"]: m for m in packet["materials"]}
    ids = [d["entity_id"] for d in docs]
    if len(ids) > 5 or len(ids) != len(set(ids)):
        raise ValueError("每个审稿请求最多5个不同实体")
    part = {
        "auto_checks": True,
        "materials": [copy.deepcopy(by_id[i]) for i in ids],
        "generated_checks": [
            copy.deepcopy(c)
            for c in packet["generated_checks"]
            if c["entity_id"] in ids
            and any(
                c["id"] in claim["check_ids"] for doc in docs for claim in doc["claims"]
            )
        ],
    }
    draft = _public_draft({"documents": docs})
    return part, draft, review_messages(part, draft)


def _diagnostic_part(
    packet: dict[str, Any], docs: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]:
    by_id = {m["entity_id"]: m for m in packet["materials"]}
    ids = [d["entity_id"] for d in docs]
    if len(ids) > 5 or len(ids) != len(set(ids)):
        raise ValueError("每个诊断请求最多5个不同实体")
    candidates = {(d["entity_id"], c["id"]) for d in docs for c in d["claims"]}
    part = {
        "diagnostic_only": True,
        "auto_checks": True,
        "materials": [copy.deepcopy(by_id[i]) for i in ids],
        "generated_checks": [
            copy.deepcopy(c)
            for c in packet["generated_checks"]
            if (c["entity_id"], c["candidate_id"]) in candidates
        ],
    }
    draft = _public_draft({"documents": docs})
    _validate_diagnostic_source(part, draft)
    return part, draft, review_messages(part, draft)


def _review_chunks(
    packet: dict[str, Any], draft: dict[str, Any], *, diagnostic: bool = False
) -> list[tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]]:
    pieces = []
    make = _diagnostic_part if diagnostic else _part

    def split(doc: dict[str, Any]) -> None:
        try:
            make(packet, [doc])
        except InputTooLarge:
            if len(doc["claims"]) <= 1:
                raise
            middle = len(doc["claims"]) // 2
            split({**doc, "claims": doc["claims"][:middle]})
            split({**doc, "claims": doc["claims"][middle:]})
        else:
            pieces.append(doc)

    for doc in draft["documents"]:
        if doc["claims"]:
            split(doc)
    result = []
    chunk: list[dict[str, Any]] = []
    for doc in pieces:
        if chunk and (
            len(chunk) == 5 or doc["entity_id"] in {d["entity_id"] for d in chunk}
        ):
            result.append(make(packet, chunk))
            chunk = []
        try:
            make(packet, chunk + [doc])
        except InputTooLarge:
            if not chunk:
                raise
            result.append(make(packet, chunk))
            chunk = []
        chunk.append(doc)
    if chunk:
        result.append(make(packet, chunk))
    return result


def _all_candidates(
    arm: str, directory: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """恢复旧text精确合并中的完整版本；只合并除技术ID外完全相同的候选。"""
    raw = _load(directory / arm / "raw.json")
    result = copy.deepcopy(raw)
    metadata = raw.get("metadata", {})
    origins = {
        (r["entity_id"], r["merged_id"]): r for r in metadata.get("provenance", [])
    }
    rows = []
    for doc_index, doc in enumerate(result["documents"]):
        entity = doc["entity_id"]
        existing = {}
        for index, claim in enumerate(doc["claims"]):
            origin = copy.deepcopy(origins.get((entity, claim["id"]), {}))
            row = {
                "entity_id": entity,
                "candidate_id": claim["id"],
                "semantic_claim_id": claim["id"],
                "sampling_order": [origin.get("result_index", doc_index), index],
                "origins": [origin],
            }
            rows.append(row)
            existing[p.compact({k: v for k, v in claim.items() if k != "id"})] = row
        for duplicate_index, duplicate in enumerate(metadata.get("duplicates", [])):
            if duplicate["entity_id"] != entity:
                continue
            claim = copy.deepcopy(duplicate["claim"])
            key = p.compact({k: v for k, v in claim.items() if k != "id"})
            if key in existing:
                existing[key]["origins"].append(copy.deepcopy(duplicate))
                continue
            identity = f"{duplicate['merged_id']}__dup{duplicate_index + 1:03d}"
            if any(c["id"] == identity for c in doc["claims"]):
                raise ValueError("恢复候选技术ID冲突")
            claim["id"] = identity
            doc["claims"].append(claim)
            row = {
                "entity_id": entity,
                "candidate_id": identity,
                "semantic_claim_id": duplicate["merged_id"],
                "sampling_order": [duplicate["result_index"], len(doc["claims"]) - 1],
                "origins": [copy.deepcopy(duplicate)],
            }
            rows.append(row)
            existing[key] = row
        order = {
            r["candidate_id"]: r["sampling_order"]
            for r in rows
            if r["entity_id"] == entity
        }
        doc["claims"].sort(key=lambda c: order[c["id"]])
    return result, rows


def prepare_reviews(arm: str, directory: Path = OUTPUT) -> list[dict[str, Any]]:
    """evidence先验；按既有contract绑定inline检查，再validate；不修正文。"""
    _arm(arm)
    directory = _directory(directory)
    _verify(directory)
    target = directory / arm
    marker = target / "review_preparation_started.json"
    if marker.exists():
        raise ValueError("已有审稿准备记录，禁止覆盖或自动恢复")
    _save(marker, {"arm": arm})
    raw, provenance = _all_candidates(arm, directory)
    _save(target / "all_candidates_raw.json", raw)
    _save(target / "candidate_provenance.json", provenance)
    _save(
        target / "review_policy.json",
        {
            "review_all_candidates": True,
            "deduped_is_preview_only": True,
            "selection_after_assembly": "完整引擎 > 部分引擎 > 仅源码；同等级按原采样顺序最早；冲突组暂停自动纳入",
        },
    )
    _save(target / "review_raw.json", raw)
    materials = _source_materials()
    packet: dict[str, Any] = {
        "auto_checks": True,
        "materials": copy.deepcopy(materials),
        "generated_checks": [],
    }
    try:
        # 先核源码指纹；空claims仅用于此项检查，不是审稿或失败后的降级输入。
        p.validate_draft(
            packet, {"documents": [{**d, "claims": []} for d in raw["documents"]]}
        )
        clean, constraints = p.filter_constraints(raw)
        _save(target / "constraint_draft.json", clean)
        _save(target / "constraint_rejected.json", constraints)
        reference_errors = []
        prevalidation_errors = []
        binding_errors = []
        execution_failures = []
        normalizations = []
        by_id = {m["entity_id"]: m for m in materials}
        for doc in clean["documents"]:
            retained = []
            for original in doc["claims"]:
                candidate = copy.deepcopy(original)
                origin = {
                    "entity_id": doc["entity_id"],
                    "claim": copy.deepcopy(original),
                }
                errors = _reference_errors(by_id[doc["entity_id"]], original)
                if errors:
                    reference_errors.append(
                        {
                            **origin,
                            "kind": "structural_reference_error",
                            "errors": errors,
                            "reason": "原始引用不在冻结材料中；整条排除，不改写或替换ID",
                        }
                    )
                    continue
                single = {"documents": [{**doc, "claims": [candidate]}]}
                part: dict[str, Any] = {
                    "auto_checks": True,
                    "materials": [copy.deepcopy(by_id[doc["entity_id"]])],
                    "generated_checks": [],
                }
                try:
                    _check_spec_shape(candidate)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    prevalidation_errors.append(
                        {**origin, "reason": str(exc), "error_type": type(exc).__name__}
                    )
                    continue
                normalization = {
                    "entity_id": doc["entity_id"],
                    "candidate_id": candidate["id"],
                    "original_check_ids": copy.deepcopy(candidate.get("check_ids", [])),
                    "normalized_check_ids": None,
                    "policy": "auto_checks.bind_checks先保留合法preset引用，再为inline check_specs生成ID；不推断原临时ID与spec的一一对应，不改正文/QA/试题。",
                }
                normalizations.append(normalization)
                try:
                    auto_checks.bind_checks(part, single)
                    normalization["normalized_check_ids"] = copy.deepcopy(
                        candidate["check_ids"]
                    )
                    normalization["generated_check_ids"] = [
                        c["id"] for c in part["generated_checks"]
                    ]
                    p.validate_draft(part, single)
                except Exception as exc:  # noqa: BLE001 -- 执行异常原样留reason，不改正文或降级。
                    binding_errors.append(
                        {
                            **origin,
                            "reason": str(exc),
                            "error_type": type(exc).__name__,
                            "partial_packet": part,
                            "partial_draft": single,
                        }
                    )
                    continue
                packet["generated_checks"].extend(part["generated_checks"])
                for check in part["generated_checks"]:
                    if check["status"] != "passed":
                        execution_failures.append(
                            {
                                **origin,
                                "check": copy.deepcopy(check),
                                "error_kinds": ["check_error"],
                                "reason": check.get("reason")
                                or "检查未通过，原始执行状态及观测完整保留；不据此判正文事实错误",
                            }
                        )
                retained.append(candidate)
            doc["claims"] = retained
        _save(target / "structural_reference_errors.json", reference_errors)
        _save(target / "prevalidation_rejected.json", prevalidation_errors)
        _save(target / "binding_failures.json", binding_errors)
        _save(target / "check_id_normalizations.json", normalizations)
        _save(target / "check_execution_failures.json", execution_failures)
        _save(target / "checked_packet.json", packet)
        _save(target / "checked_draft.json", clean)
        p.validate_draft(packet, clean)
        if packet["materials"] != materials:
            raise ValueError("检查绑定改变冻结材料")
        chunks = _review_chunks(packet, clean)
        requests = []
        names = [
            "all_candidates_raw.json",
            "candidate_provenance.json",
            "review_policy.json",
            "review_raw.json",
            "constraint_draft.json",
            "constraint_rejected.json",
            "structural_reference_errors.json",
            "prevalidation_rejected.json",
            "binding_failures.json",
            "check_id_normalizations.json",
            "check_execution_failures.json",
            "checked_packet.json",
            "checked_draft.json",
        ]
        for index, (part, draft, messages) in enumerate(chunks):
            ident = f"review_{index:03d}"
            for suffix, value in (
                ("packet", part),
                ("draft", draft),
                ("messages", messages),
            ):
                name = f"reviews/{ident}.{suffix}.json"
                _save(target / name, value)
                names.append(name)
            requests.append(
                {
                    "id": ident,
                    "entity_ids": [d["entity_id"] for d in draft["documents"]],
                    "messages": messages,
                    "input_byte_bound": p.check_input(messages),
                    "response_path": str(target / "reviews" / f"{ident}.response.json"),
                }
            )
        _save(target / "review_requests.json", requests)
        names.append("review_requests.json")
        _save(
            target / "review_manifest.json",
            {name: _sha(target / name) for name in names},
        )
    except Exception as exc:  # 阶段失败须留证据后抛出，禁止降级。
        _save(
            target / "preparation_failure.json",
            {"error_type": type(exc).__name__, "reason": str(exc)},
        )
        raise
    return requests


def _messages_sha(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(
        json.dumps(
            messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def prepare_rebound(
    directory: Path = OUTPUT / "rebound_v2", previous: Path = OUTPUT
) -> dict[str, Any]:
    """三arm按旧bind→validate契约重建；仅SHA完全相同的原付费响应可复用。"""
    previous = _directory(previous)
    _verify(previous)
    prepare(directory)
    if _load(directory / "semantic_dedup_input.json") != _load(
        previous / "semantic_dedup_input.json"
    ):
        raise ValueError("重绑定改变了语义输入，不能复用旧语义裁定")
    apply_semantic_groups(_load(previous / "semantic_dedup_response.json"), directory)
    ledger = _load(previous / "gpt_ledger.json")
    comparisons = []
    reused = []
    dispatch = []
    for arm in ARMS:
        requests = prepare_reviews(arm, directory)
        old_requests = _load(previous / arm / "review_requests.json")
        old_by_sha = {_messages_sha(r["messages"]): r for r in old_requests}
        for request in requests:
            sha = _messages_sha(request["messages"])
            same_id = next((r for r in old_requests if r["id"] == request["id"]), None)
            old = old_by_sha.get(sha)
            row = {
                "arm": arm,
                "new_request_id": request["id"],
                "new_messages_sha256": sha,
                "old_same_id_messages_sha256": _messages_sha(same_id["messages"])
                if same_id
                else None,
                "same_messages_as_same_id": same_id is not None
                and same_id["messages"] == request["messages"],
                "response_reused": False,
            }
            if old is not None and old["messages"] == request["messages"]:
                old_stem = previous / arm / "reviews" / old["id"]
                if _load(old_stem.with_suffix(".messages.json")) != request["messages"]:
                    raise ValueError("旧冻结messages与清单不一致，禁止复用")
                old_response = old_stem.with_suffix(".response.json")
                request_id = str(old_response.relative_to(previous))
                entries = [e for e in ledger if e["request_id"] == request_id]
                if len(entries) != 1:
                    raise ValueError("复用响应必须恰好绑定原真实账单一次")
                new_response = Path(request["response_path"])
                with new_response.open("xb") as stream:
                    stream.write(old_response.read_bytes())
                raw = old_response.with_suffix(".raw.txt")
                if raw.exists():
                    with new_response.with_suffix(".raw.txt").open("xb") as stream:
                        stream.write(raw.read_bytes())
                row.update(
                    old_request_id=old["id"],
                    original_messages_sha256=sha,
                    response_reused=True,
                )
                reused.append(
                    {
                        **row,
                        "new_response_path": str(new_response),
                        "original_response_path": str(old_response),
                        "original_response_sha256": _sha(old_response),
                        "new_response_sha256": _sha(new_response),
                        "original_ledger_path": str(previous / "gpt_ledger.json"),
                        "original_ledger_entry": copy.deepcopy(entries[0]),
                        "new_charge": False,
                        "reason": "原样messages内容SHA一致，复用原付费裁定；不新增账单",
                    }
                )
            else:
                dispatch.append(
                    {
                        "arm": arm,
                        **copy.deepcopy(request),
                        "messages_sha256": sha,
                        "response_reused": False,
                    }
                )
            comparisons.append(row)
    _save(directory / "message_comparison.json", comparisons)
    _save(directory / "reuse_provenance.json", reused)
    _save(directory / "review_dispatch.json", dispatch)
    _save(
        directory / "pipeline_policy.json",
        {
            "contract": "evidence预校验；auto_checks.bind_checks；p.validate_draft后验",
            "previous": str(previous),
            "old_diagnostics_formal_fact_rate_eligible": False,
            "old_diagnostics_note": "39诊断为已付费旧胶水诊断，只保留费用及原裁定，不计正式新事实错误率，不复用于重绑定独审。",
            "new_author_calls": 0,
            "new_review_calls": 0,
            "new_ledger_entries": 0,
        },
    )
    return {
        "directory": str(directory),
        "same_message_reused_responses": {
            arm: sum(r["arm"] == arm for r in reused) for arm in ARMS
        },
        "new_review_requests_needed": {
            arm: sum(r["arm"] == arm for r in dispatch) for arm in ARMS
        },
        "dispatch_path": str(directory / "review_dispatch.json"),
        "message_comparison": str(directory / "message_comparison.json"),
        "reuse_provenance": str(directory / "reuse_provenance.json"),
    }


def _validate_diagnostic_source(packet: dict[str, Any], draft: dict[str, Any]) -> None:
    """诊断单独校验entity/evidence/source；原unknown check_ids不删除或替换。"""
    materials = {m["entity_id"]: m for m in packet["materials"]}
    docs = draft["documents"]
    if (
        len(materials) != len(packet["materials"])
        or len(docs) != len(materials)
        or {d["entity_id"] for d in docs} != set(materials)
    ):
        raise ValueError("诊断实体与冻结材料不一致")
    for doc in docs:
        material = materials[doc["entity_id"]]
        evidence_ids = {e["id"] for e in material["evidence"]}
        for evidence in material["evidence"]:
            if _sha(p.ROOT / evidence["path"]) != evidence["sha256"]:
                raise ValueError("诊断生产源码指纹已变更，不可绕过")
        ids = [c["id"] for c in doc["claims"]]
        if len(ids) != len(set(ids)):
            raise ValueError("诊断claim ID重复")
        for claim in doc["claims"]:
            if (
                not isinstance(claim.get("evidence_ids"), list)
                or not claim["evidence_ids"]
                or not set(claim["evidence_ids"]) <= evidence_ids
            ):
                raise ValueError("诊断仍要求引用合法冻结evidence，不能替换未知证据")


def prepare_diagnostic_reviews(
    arm: str, directory: Path = OUTPUT
) -> list[dict[str, Any]]:
    """只诊断结构拒绝候选；不执行检查、不进assemble，不改变原13个请求。"""
    _arm(arm)
    directory = _directory(directory)
    _verify(directory)
    normal = directory / arm
    target = normal / "diagnostic_reviews"
    if target.exists():
        raise ValueError("诊断目录已存在，禁止覆盖")
    frozen = _load(normal / "review_manifest.json")
    for name, expected in frozen.items():
        if _sha(normal / name) != expected:
            raise ValueError("原独审快照已改变，禁止准备诊断")
    target.mkdir(exist_ok=False)
    try:
        errors = _load(normal / "structural_reference_errors.json")
        raw = _load(normal / "all_candidates_raw.json")
        by_key = {
            (d["entity_id"], c["id"]): c for d in raw["documents"] for c in d["claims"]
        }
        selected = set()
        checks = []
        for index, error in enumerate(errors):
            key = error["entity_id"], error["claim"]["id"]
            if key in selected or key not in by_key or by_key[key] != error["claim"]:
                raise ValueError("结构拒绝记录与原始完整候选不一致")
            selected.add(key)
            checks.append(
                {
                    "entity_id": key[0],
                    "candidate_id": key[1],
                    "id": f"binding_error_{index:03d}",
                    "description": "原始结构引用绑定报错（未执行检查）",
                    "status": "structural_reference_error",
                    "observations": copy.deepcopy(error),
                    "reason": error["reason"],
                }
            )
        docs = []
        for doc in raw["documents"]:
            claims = [
                copy.deepcopy(c)
                for c in doc["claims"]
                if (doc["entity_id"], c["id"]) in selected
            ]
            if claims:
                docs.append({**copy.deepcopy(doc), "claims": claims})
        draft = _public_draft({"documents": docs})
        materials = {m["entity_id"]: m for m in _source_materials()}
        packet = {
            "diagnostic_only": True,
            "auto_checks": True,
            "materials": [copy.deepcopy(materials[d["entity_id"]]) for d in docs],
            "generated_checks": checks,
        }
        _save(target / "raw.json", draft)
        _save(target / "binding_errors.json", errors)
        _validate_diagnostic_source(packet, draft)
        _save(target / "packet.json", packet)
        names = ["raw.json", "binding_errors.json", "packet.json"]
        requests = []
        for index, (part, part_draft, messages) in enumerate(
            _review_chunks(packet, draft, diagnostic=True)
        ):
            ident = f"diagnostic_{index:03d}"
            for suffix, value in (
                ("packet", part),
                ("draft", part_draft),
                ("messages", messages),
            ):
                name = f"reviews/{ident}.{suffix}.json"
                _save(target / name, value)
                names.append(name)
            requests.append(
                {
                    "id": ident,
                    "entity_ids": [d["entity_id"] for d in part_draft["documents"]],
                    "messages": messages,
                    "input_byte_bound": p.check_input(messages),
                    "response_path": str(target / "reviews" / f"{ident}.response.json"),
                    "diagnostic_only": True,
                    "assembly_eligible": False,
                }
            )
        _save(target / "review_requests.json", requests)
        names.append("review_requests.json")
        for name, expected in frozen.items():
            if _sha(normal / name) != expected:
                raise ValueError("原独审快照发生变化，诊断准备中止")
        _save(
            target / "manifest.json",
            {
                "diagnostic_only": True,
                "assembly_eligible": False,
                "candidate_count": len(selected),
                "normal_review_manifest_sha256": _sha(normal / "review_manifest.json"),
                "files": {name: _sha(target / name) for name in names},
            },
        )
    except Exception as exc:
        _save(
            target / "preparation_failure.json",
            {"reason": str(exc), "error_type": type(exc).__name__},
        )
        raise
    return requests


def _validate_review(review: dict[str, Any], draft: dict[str, Any]) -> None:
    verdicts = {"成立", "不成立", "无法判断"}
    expected = {
        d["entity_id"]: {c["id"] for c in d["claims"]} for d in draft["documents"]
    }
    docs = review["documents"]
    if len(docs) != len(expected) or {d["entity_id"] for d in docs} != set(expected):
        raise ValueError("审稿实体缺失、重复或多余")
    for doc in docs:
        if doc["summary_verdict"] not in verdicts:
            raise ValueError("summary_verdict无效")
        claims = doc["claims"]
        if (
            len(claims) != len(expected[doc["entity_id"]])
            or {c["id"] for c in claims} != expected[doc["entity_id"]]
        ):
            raise ValueError("审稿claim缺失、重复或多余")
        for claim in claims:
            for key in ("verdict", "qa_verdict", "exam_verdict", "factual_verdict"):
                if claim[key] not in verdicts:
                    raise ValueError(f"{key}无效")
            if claim["check_verdict"] not in {"实证匹配", "仅复核"}:
                raise ValueError("check_verdict无效")
            for key in ("reason", "check_reason"):
                if not isinstance(claim[key], str) or not claim[key].strip():
                    raise ValueError(f"{key}必需且非空")
            errors = claim["error_kinds"]
            if (
                not isinstance(errors, list)
                or any(not isinstance(x, str) or x not in ERROR_KINDS for x in errors)
                or len(errors) != len(set(errors))
            ):
                raise ValueError("error_kinds必须为允许类别的无重复数组")
            factual = claim["factual_verdict"]
            if factual == "不成立" and not {
                "factual_error",
                "missing_condition",
            }.intersection(errors):
                raise ValueError("正文不成立必须单列factual_error或missing_condition")
            if factual == "无法判断" and (
                "unsupported" not in errors
                or {"factual_error", "missing_condition"}.intersection(errors)
            ):
                raise ValueError("证据不足须单列unsupported，不硬算正文事实错误")
            if factual == "成立" and {
                "factual_error",
                "missing_condition",
            }.intersection(errors):
                raise ValueError("正文事实成立与事实错误类别矛盾，须保留原裁定并澄清")
            if factual != "成立" and claim["verdict"] == "成立":
                raise ValueError("正文知识未成立却将完整候选判成立，须保留原裁定并澄清")


def _guard_execution(result: dict[str, Any], packet: dict[str, Any]) -> None:
    # run_check把不支持/配置异常记review_only；保留原状态，禁止作为成功交付。
    # 无check_specs的纯知识候选仍可仅复核；有执行失败的候选不能走此通道。
    catalog = {
        m["entity_id"]: {c["id"]: c for c in m["check_catalog"]}
        for m in packet["materials"]
    }
    for check in packet.get("generated_checks", []):
        catalog[check["entity_id"]][check["id"]] = check
    kept_docs = []
    for doc in result["documents"]:
        kept = []
        for claim in doc["claims"]:
            failures = [
                catalog[doc["entity_id"]][i]
                for i in claim["check_ids"]
                if catalog[doc["entity_id"]][i]["execution"]["status"] != "passed"
            ]
            if failures:
                result["rejected"].append(
                    {
                        "entity_id": doc["entity_id"],
                        "claim": copy.deepcopy(claim),
                        "review": copy.deepcopy(claim["review"]),
                        "error_kinds": ["check_error"],
                        "reason": "参数化检查未通过，禁止降级为仅复核；正文事实裁定保持审稿原值",
                        "failed_checks": copy.deepcopy(failures),
                    }
                )
            else:
                kept.append(claim)
        doc["claims"] = kept
        if kept:
            kept_docs.append(doc)
    result["documents"] = kept_docs
    for row in result["per_entity"]:
        claims = [
            c
            for doc in kept_docs
            if doc["entity_id"] == row["entity_id"]
            for c in doc["claims"]
        ]
        row["kept"] = len(claims)
        row["verified"] = sum(c["verification"] == "引擎实证" for c in claims)


def _evidence_level(claim: dict[str, Any]) -> tuple[int, str]:
    if claim["verification"] == "引擎实证":
        return 3, "完整引擎"
    if any(r["status"] == "passed" for r in claim["engine_results"]):
        return 2, "部分引擎"
    return 1, "仅源码"


def select_semantic_groups(
    arm: str,
    directory: Path,
    candidates: list[dict[str, Any]],
    verdicts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """只在完整通过的候选中择证据等级；知识裁定冲突则保留全部证据并暂缓该组。"""
    _verify_semantic(directory)
    provenance = _load(directory / arm / "candidate_provenance.json")
    by_candidate = {(r["entity_id"], r["candidate_id"]): r for r in provenance}
    group_by_claim = {}
    groups = []
    for index, group in enumerate(
        _load(directory / "semantic_dedup_response.json")["groups"]
    ):
        if group["arm"] != arm:
            continue
        identity = f"group_{index:04d}"
        groups.append((identity, group))
        for claim_id in group["claim_ids"]:
            group_by_claim[group["entity_id"], claim_id] = identity
    grouped_candidates: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    grouped_verdicts: dict[str, list[dict[str, Any]]] = {}
    for result in candidates:
        for doc in result["documents"]:
            for claim in doc["claims"]:
                origin = by_candidate[doc["entity_id"], claim["id"]]
                group_id = group_by_claim[doc["entity_id"], origin["semantic_claim_id"]]
                grouped_candidates.setdefault(group_id, []).append(
                    (doc["entity_id"], claim)
                )
    for verdict in verdicts:
        origin = by_candidate[verdict["entity_id"], verdict["candidate_id"]]
        group_id = group_by_claim[verdict["entity_id"], origin["semantic_claim_id"]]
        grouped_verdicts.setdefault(group_id, []).append(verdict)
    selected = set()
    decisions = []
    conflicts = []
    for group_id, group in groups:
        reviews = grouped_verdicts.get(group_id, [])
        factual = {r["review"]["factual_verdict"] for r in reviews}
        conflict = {"成立", "不成立"} <= factual
        available = grouped_candidates.get(group_id, [])
        decision = {
            "group_id": group_id,
            "entity_id": group["entity_id"],
            "semantic_claim_ids": group["claim_ids"],
            "passing_candidates": [c["id"] for _, c in available],
            "selected_candidate_id": None,
            "status": "conflicting" if conflict else "no_passing_candidate",
        }
        if conflict:
            conflicts.append({**decision, "candidate_verdicts": copy.deepcopy(reviews)})
        elif available:
            entity, first = min(
                available,
                key=lambda pair: (
                    -_evidence_level(pair[1])[0],
                    by_candidate[pair[0], pair[1]["id"]]["sampling_order"],
                ),
            )
            selected.add((entity, first["id"]))
            decision.update(
                selected_candidate_id=first["id"],
                evidence_level=_evidence_level(first)[1],
                status="selected",
            )
        decisions.append(decision)
    final = copy.deepcopy(candidates)
    for result in final:
        docs = []
        for doc in result["documents"]:
            doc["claims"] = [
                c for c in doc["claims"] if (doc["entity_id"], c["id"]) in selected
            ]
            if doc["claims"]:
                docs.append(doc)
        result["documents"] = docs
        for row in result["per_entity"]:
            claims = [
                c
                for d in docs
                if d["entity_id"] == row["entity_id"]
                for c in d["claims"]
            ]
            row["kept"] = len(claims)
            row["verified"] = sum(c["verification"] == "引擎实证" for c in claims)
    return final, decisions, conflicts


def _candidate_audit(
    target: Path, verdicts: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reviews = {(r["entity_id"], r["candidate_id"]): r["review"] for r in verdicts}
    stages = {
        "constraint": _load(target / "constraint_rejected.json"),
        "structural_reference": _load(target / "structural_reference_errors.json"),
        "prevalidation": _load(target / "prevalidation_rejected.json"),
        "binding": _load(target / "binding_failures.json"),
        "check_execution": _load(target / "check_execution_failures.json"),
    }
    rows = []
    for origin in _load(target / "candidate_provenance.json"):
        key = origin["entity_id"], origin["candidate_id"]
        rows.append(
            {
                **origin,
                "review": copy.deepcopy(reviews.get(key)),
                "pre_review_or_execution_errors": {
                    stage: [
                        copy.deepcopy(item)
                        for item in items
                        if (item["entity_id"], item["claim"]["id"]) == key
                    ]
                    for stage, items in stages.items()
                },
            }
        )
    counts = {
        "raw_candidates_denominator": len(rows),
        "reviewed_candidates_denominator": len(verdicts),
        "review_error_counts": dict(
            Counter(error for row in verdicts for error in row["review"]["error_kinds"])
        ),
        "pre_review_or_execution_error_candidate_counts": {
            stage: len({(r["entity_id"], r["claim"]["id"]) for r in items})
            for stage, items in stages.items()
        },
        "note": "检查配置错误与结构引用错误单列，不自动计正文事实错误；review计数保持原裁定。",
    }
    return rows, counts


def assemble_arm(arm: str, directory: Path = OUTPUT) -> list[dict[str, Any]]:
    """只用冻结材料/请求组装；保留审稿原裁定，不自行改判或修答案。"""
    _arm(arm)
    directory = _directory(directory)
    _verify_semantic(directory)
    target = directory / arm
    if (target / "assembly_started.json").exists() or (
        target / "results.json"
    ).exists():
        raise ValueError("已有组装记录，禁止覆盖")
    materials = {m["entity_id"]: m for m in _source_materials()}
    requests = _load(target / "review_requests.json")
    frozen = _load(target / "review_manifest.json")
    for name, expected in frozen.items():
        if _sha(target / name) != expected:
            reason = "冻结审稿packet/draft/messages或检查证据SHA改变"
            failure = target / "assembly_prevalidation_failure.json"
            if not failure.exists():
                _save(failure, {"reason": reason, "file": name})
            raise ValueError(reason)
    inputs = []
    response_hashes = {}
    for request in requests:
        ident = request["id"]
        stem = target / "reviews" / ident
        packet = _load(stem.with_suffix(".packet.json"))
        draft = _load(stem.with_suffix(".draft.json"))
        messages = _load(stem.with_suffix(".messages.json"))
        if packet["materials"] != [
            materials[d["entity_id"]] for d in draft["documents"]
        ]:
            raise ValueError("审稿材料与冻结材料不一致")
        if messages != request["messages"] or messages != review_messages(
            packet, draft
        ):
            raise ValueError("冻结审稿messages不一致")
        response = stem.with_suffix(".response.json")
        inputs.append((packet, draft, _load(response)))
        response_hashes[str(response)] = _sha(response)
    _save(target / "assembly_started.json", {"responses": response_hashes})
    try:
        candidates = []
        verdicts = []
        for request, (packet, draft, review) in zip(requests, inputs, strict=True):
            _validate_review(review, draft)
            result = p.assemble(packet, draft, review)
            _guard_execution(result, packet)
            candidates.append(result)
            for doc in review["documents"]:
                for claim in doc["claims"]:
                    verdicts.append(
                        {
                            "request_id": request["id"],
                            "entity_id": doc["entity_id"],
                            "candidate_id": claim["id"],
                            "review": copy.deepcopy(claim),
                        }
                    )
        _save(target / "candidate_results.json", candidates)
        _save(target / "candidate_verdicts.json", verdicts)
        audit, errors = _candidate_audit(target, verdicts)
        _save(target / "candidate_audit.json", audit)
        results, selections, conflicts = select_semantic_groups(
            arm, directory, candidates, verdicts
        )
        errors.update(
            complete_passing_candidates=sum(
                len(d["claims"]) for r in candidates for d in r["documents"]
            ),
            semantic_groups_denominator=len(selections),
            net_surviving_semantic_groups=sum(
                g["status"] == "selected" for g in selections
            ),
            conflicting_groups=len(conflicts),
        )
        _save(target / "candidate_errors.json", errors)
        _save(target / "group_selection.json", selections)
        _save(target / "conflicting_groups.json", conflicts)
        _save(target / "results.json", results)
    except Exception as exc:  # 保留付费审稿原裁定与失败reason，不自动重跑。
        _save(
            target / "assembly_failure.json",
            {
                "error_type": type(exc).__name__,
                "reason": str(exc),
                "responses": response_hashes,
            },
        )
        raise
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "prepare",
            "apply-semantic",
            "prepare-reviews",
            "prepare-diagnostic-reviews",
            "prepare-rebound",
            "assemble",
        ),
    )
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--response", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.directory)
    elif args.command == "prepare-rebound":
        result = prepare_rebound(args.directory / "rebound_v2", args.directory)
    elif args.command == "apply-semantic":
        if args.response is None:
            parser.error("apply-semantic需要--response")
        result = apply_semantic_groups(args.response, args.directory)
    else:
        if args.arm is None:
            parser.error(
                "prepare-reviews、prepare-diagnostic-reviews与assemble需要--arm"
            )
        if args.command == "prepare-diagnostic-reviews":
            requests = prepare_diagnostic_reviews(args.arm, args.directory)
            result = {
                "arm": args.arm,
                "requests": len(requests),
                "path": str(
                    args.directory
                    / args.arm
                    / "diagnostic_reviews/review_requests.json"
                ),
                "assembly_eligible": False,
            }
        elif args.command == "prepare-reviews":
            requests = prepare_reviews(args.arm, args.directory)
            result = {
                "arm": args.arm,
                "requests": len(requests),
                "path": str(args.directory / args.arm / "review_requests.json"),
            }
        else:
            result = {
                "arm": args.arm,
                "batches": len(assemble_arm(args.arm, args.directory)),
            }
    print(p.compact(result))


if __name__ == "__main__":
    main()
