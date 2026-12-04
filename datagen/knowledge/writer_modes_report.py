"""三arm作者对照的只读汇总：诊断及账单完整才出报告，事实冲突先单列。"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "data/knowledge/v0/preview/lean/writer_comparison/modes_v1"
)
ARMS = ("gpt", "off", "medium")
VERDICTS = {"成立", "不成立", "无法判断"}
ERROR_KINDS = {
    "factual_error",
    "missing_condition",
    "unsupported",
    "wording",
    "qa_error",
    "exam_error",
    "check_error",
}
TOKEN_KEYS = ("input", "cacheRead", "cacheWrite", "output", "totalTokens")
SCOPE = (
    "包括同20实体三arm的可解析完整候选、主审及39条结构拒绝候选的诊断、语义组、作者耗时与已记录usage；"
    "不包含无法解析响应中的未知候选数，不声称覆盖整个调度会话成本。诊断不恢复结构拒绝候选的存活资格。"
)
TIMING_NOTE = (
    "wall/20为整组作者吞吐摊销；每批单样本API时长均值/5为请求时间分摊，均非单实体独立延迟。"
    "GPT来自原子Pi无工具子任务的durationMs模型响应记录；本地来自HTTP非流式响应计时，封装不同。"
    "失败调用的时间及已知usage全部计入；此处不含新独审/语义/诊断的wall，也不代表整个会话耗时。"
)


def _load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _root(directory: Path) -> Path:
    directory = directory.resolve()
    if directory != SOURCE.resolve():
        raise ValueError("只允许新modes_v1根目录，不写旧作者报告")
    return directory


def _response_path(review: Path, request: dict[str, Any]) -> Path:
    path = Path(request["response_path"])
    path = path.resolve() if path.is_absolute() else (review / path).resolve()
    if not path.is_relative_to(review.resolve()):
        raise ValueError("响应路径必须在review_v1内")
    return path


def readiness(directory: Path = SOURCE) -> dict[str, Any]:
    """只查诊断文件是否齐全；五响应齐前不读取任何诊断响应正文。"""
    directory = _root(directory)
    review = directory / "review_v1"
    if (review / "rebound_v2").exists():
        return _rebound_readiness(directory)
    requests_path = review / "medium/diagnostic_reviews/review_requests.json"
    if not requests_path.exists():
        return {
            "ready": False,
            "status": "diagnostics_pending",
            "missing": [str(requests_path)],
        }
    requests = _load(requests_path)
    if len(requests) != 5:
        raise ValueError("本轮必须有5个诊断请求")
    responses = [_response_path(review, r) for r in requests]
    missing = [str(p) for p in responses if not p.exists()]
    if missing:
        return {
            "ready": False,
            "status": "diagnostics_pending",
            "diagnostic_requests": 5,
            "missing": missing,
        }
    ledger_path = review / "gpt_ledger.json"
    if not ledger_path.exists():
        return {
            "ready": False,
            "status": "ledger_pending",
            "missing": [str(ledger_path)],
        }
    ledger = _load(ledger_path)
    actual = {e["request_id"] for e in ledger}
    expected = {str(p.relative_to(review)) for p in responses}
    for arm in ARMS:
        for request in _load(review / arm / "review_requests.json"):
            expected.add(str(_response_path(review, request).relative_to(review)))
    expected.add("semantic_model_response.json")
    missing_ledger = sorted(expected - actual)
    if missing_ledger:
        return {
            "ready": False,
            "status": "ledger_pending",
            "missing_ledger_requests": missing_ledger,
        }
    return {"ready": True, "status": "inputs_complete", "diagnostic_requests": 5}


def load_inputs(directory: Path = SOURCE) -> dict[str, Any]:
    directory = _root(directory)
    status = readiness(directory)
    if not status["ready"]:
        return status
    if status.get("pipeline") == "rebound_v2":
        return _load_rebound_inputs(directory)
    hashes: dict[str, str] = {}

    def read(name: str) -> Any:
        raw = (directory / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    data: dict[str, Any] = {
        "ready": True,
        "source_root": str(directory),
        "input_sha256": hashes,
        "materials": read("frozen/materials.json"),
        "batches": read("manifest.json")["batches"],
        "gpt_reference": read("manifest.json")["gpt_reference"],
        "gpt_timing": read("gpt_timing_reference.json"),
        "ledger": read("review_v1/gpt_ledger.json"),
        "arms": {},
        "diagnostics": [],
    }
    data["paid_model_timings"] = []
    for entry in data["ledger"]:
        path = Path(entry["session_id"])
        try:
            raw = path.read_bytes()
        except OSError as exc:
            timing = {"duration_seconds": None, "source_error": type(exc).__name__}
        else:
            hashes[str(path)] = hashlib.sha256(raw).hexdigest()
            timing = session_response_timing(raw.decode("utf-8"))
        data["paid_model_timings"].append(
            {
                "request_id": entry["request_id"],
                "session_id": entry["session_id"],
                "stage": entry["stage"],
                "arm": entry["arm"],
                "entity_ids": copy.deepcopy(entry["entity_ids"]),
                **timing,
            }
        )
    for arm in ARMS:
        prefix = f"review_v1/{arm}/"
        item = {
            stem: read(prefix + stem + ".json")
            for stem in (
                "candidate_audit",
                "candidate_errors",
                "candidate_verdicts",
                "group_selection",
                "results",
                "all_candidates_raw",
            )
        }
        if arm != "gpt":
            item["statistics"] = read(f"{arm}/statistics.json")
            item["rpc"] = read(f"{arm}/rpc/results.json")["results"]
            item["normalized"] = read(f"{arm}/normalized_results.json")
            item["entity_statistics"] = read(f"{arm}/entity_statistics.json")
        data["arms"][arm] = item
    review = directory / "review_v1"
    requests = read("review_v1/medium/diagnostic_reviews/review_requests.json")
    for request in requests:
        if (
            request.get("diagnostic_only") is not True
            or request.get("assembly_eligible") is not False
        ):
            raise ValueError("诊断必须明确不能组装")
        response_path = _response_path(review, request)
        relative = str(response_path.relative_to(directory))
        draft_path = response_path.with_name(
            response_path.name.replace(".response.json", ".draft.json")
        )
        draft = read(str(draft_path.relative_to(directory)))
        response = read(relative)
        expected = {
            d["entity_id"]: {c["id"] for c in d["claims"]} for d in draft["documents"]
        }
        docs = response["documents"]
        if len(docs) != len(expected) or {d["entity_id"] for d in docs} != set(
            expected
        ):
            raise ValueError("诊断响应实体缺失、重复或多余")
        for doc in docs:
            claims = doc["claims"]
            if (
                len(claims) != len(expected[doc["entity_id"]])
                or {c["id"] for c in claims} != expected[doc["entity_id"]]
            ):
                raise ValueError("诊断响应候选缺失、重复或多余")
            for claim in claims:
                data["diagnostics"].append(
                    {
                        "arm": "medium",
                        "entity_id": doc["entity_id"],
                        "candidate_id": claim["id"],
                        "review": copy.deepcopy(claim),
                        "source": relative,
                    }
                )
    _check_hashes(directory, hashes)
    return data


def _rebound_readiness(directory: Path) -> dict[str, Any]:
    base = directory / "review_v1/rebound_v2"
    required = [
        base / "gpt_ledger.json",
        base / "reuse_provenance.json",
        directory / "review_v1/gpt_ledger.json",
        directory / "review_v1/manual_adjudications.json",
        base / "main_integration_checks.json",
    ]
    required += [
        base / arm / f"{stem}.json"
        for arm in ARMS
        for stem in (
            "review_requests",
            "candidate_audit",
            "candidate_errors",
            "candidate_verdicts",
            "candidate_results",
            "candidate_provenance",
            "group_selection",
            "results",
            "all_candidates_raw",
        )
    ]
    missing = [str(p) for p in required if not p.exists()]
    if not missing:
        for arm in ARMS:
            missing += [
                str(p)
                for r in _load(base / arm / "review_requests.json")
                if not (p := _response_path(base, r)).exists()
            ]
    if missing:
        return {
            "ready": False,
            "status": "rebound_v2_report_pending",
            "missing": missing,
        }
    reused = {r["new_response_path"] for r in _load(base / "reuse_provenance.json")}
    new_ledger = {e["request_id"] for e in _load(base / "gpt_ledger.json")}
    for arm in ARMS:
        for request in _load(base / arm / "review_requests.json"):
            response = _response_path(base, request)
            if (
                str(response) not in reused
                and str(response.relative_to(base)) not in new_ledger
            ):
                missing.append(str(response) + ": ledger")
    if missing:
        return {"ready": False, "status": "ledger_pending", "missing": missing}
    return {"ready": True, "status": "inputs_complete", "pipeline": "rebound_v2"}


def _load_rebound_inputs(directory: Path) -> dict[str, Any]:
    hashes: dict[str, str] = {}

    def read(name: str) -> Any:
        raw = (directory / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    manifest = read("manifest.json")
    old_prefix, prefix = "review_v1/", "review_v1/rebound_v2/"
    data: dict[str, Any] = {
        "ready": True,
        "pipeline": "rebound_v2",
        "input_sha256": hashes,
        "materials": read("frozen/materials.json"),
        "batches": manifest["batches"],
        "gpt_reference": manifest["gpt_reference"],
        "gpt_timing": read("gpt_timing_reference.json"),
        "arms": {},
        "diagnostics": [],
        "legacy_diagnostics": [],
        "legacy_arms": {},
        "ledger": [],
        "paid_model_timings": [],
        "manual_adjudications": read(old_prefix + "manual_adjudications.json"),
        "main_integration_checks": read(prefix + "main_integration_checks.json"),
        "manual_counterexample_reference": read(
            old_prefix + "squeeze_presence_counterexample.json"
        ),
    }
    for ledger_prefix in (old_prefix, prefix):
        for original in read(ledger_prefix + "gpt_ledger.json"):
            entry = copy.deepcopy(original)
            entry["original_request_id"] = original["request_id"]
            entry["request_id"] = ledger_prefix + original["request_id"]
            entry["source_ledger"] = ledger_prefix + "gpt_ledger.json"
            role = "primary_review"
            if "diagnostic_reviews/" in original["request_id"]:
                role = "invalidated_diagnostic"
            elif original["stage"] == "semantic_dedup":
                role = "shared_semantic"
            elif ledger_prefix == old_prefix and original["arm"] == "medium":
                role = "invalidated_primary_review"
            entry["experiment_role"] = role
            data["ledger"].append(entry)
            path = Path(entry["session_id"])
            try:
                raw = path.read_bytes()
            except OSError as exc:
                timing = {"duration_seconds": None, "source_error": type(exc).__name__}
            else:
                hashes[str(path)] = hashlib.sha256(raw).hexdigest()
                timing = session_response_timing(raw.decode())
            data["paid_model_timings"].append(
                {k: copy.deepcopy(v) for k, v in entry.items() if k != "usage"} | timing
            )
    for arm in ARMS:
        names = (
            "candidate_audit",
            "candidate_errors",
            "candidate_verdicts",
            "group_selection",
            "results",
            "all_candidates_raw",
        )
        item = {
            name: read(prefix + arm + "/" + name + ".json")
            for name in (*names, "candidate_results", "candidate_provenance")
        }
        data["legacy_arms"][arm] = {
            name: read(old_prefix + arm + "/" + name + ".json") for name in names
        }
        for request in read(prefix + arm + "/review_requests.json"):
            read(
                str(_response_path(directory / prefix, request).relative_to(directory))
            )
        if arm != "gpt":
            item["statistics"] = read(f"{arm}/statistics.json")
            item["rpc"] = read(f"{arm}/rpc/results.json")["results"]
            item["normalized"] = read(f"{arm}/normalized_results.json")
            item["entity_statistics"] = read(f"{arm}/entity_statistics.json")
        data["arms"][arm] = item
    data["reuse_provenance"] = read(prefix + "reuse_provenance.json")
    for reused in data["reuse_provenance"]:
        if reused["original_messages_sha256"] != reused["new_messages_sha256"]:
            raise ValueError("复用请求messages SHA不一致")
        for name in ("original_response_path", "new_response_path"):
            path = Path(reused[name])
            read(str(path.relative_to(directory)))
            if _sha(path) != reused["original_response_sha256"]:
                raise ValueError("复用响应原文SHA改变")
    for request in read(old_prefix + "medium/diagnostic_reviews/review_requests.json"):
        response_path = _response_path(directory / old_prefix, request)
        response = read(str(response_path.relative_to(directory)))
        for doc in response["documents"]:
            for claim in doc["claims"]:
                data["legacy_diagnostics"].append(
                    {
                        "arm": "medium",
                        "entity_id": doc["entity_id"],
                        "candidate_id": claim["id"],
                        "review": copy.deepcopy(claim),
                        "source": str(response_path),
                    }
                )
    _check_hashes(directory, hashes)
    return data


def _check_hashes(directory: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        if _sha(directory / name) != expected:
            raise ValueError("报告输入在读取后改变，禁止生成不一致报告")


def _usage(entry: dict[str, Any]) -> dict[str, int]:
    usage = entry["usage"]
    if not isinstance(usage, dict) or any(
        type(usage.get(k)) is not int or usage[k] < 0 for k in TOKEN_KEYS
    ):
        raise ValueError("账单真实usage分项缺失或无效，不补0")
    if (
        not usage["totalTokens"]
        or sum(usage[k] for k in TOKEN_KEYS[:-1]) != usage["totalTokens"]
    ):
        raise ValueError("账单usage四分项与总数不一致")
    return {k: usage[k] for k in TOKEN_KEYS}


def _sum_usage(entries: list[dict[str, Any]]) -> dict[str, int]:
    rows = [_usage(e) for e in entries]
    return {key: sum(r[key] for r in rows) for key in TOKEN_KEYS}


def _stage(entry: dict[str, Any]) -> str:
    if entry.get("experiment_role"):
        return entry["experiment_role"]
    if "diagnostic_reviews/" in entry["request_id"]:
        return "diagnostic"
    if entry["stage"] in {"review", "review_rebound"}:
        return "primary_review"
    if entry["stage"] == "semantic_dedup":
        return "shared_semantic"
    return "other"


def session_response_timing(text: str) -> dict[str, Any]:
    """仅累加原子子会话assistant.durationMs，不把会话时间戳差冒充模型响应时间。"""
    assistants = []
    for line in text.splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        message = entry.get("message", {})
        if entry.get("type") == "message" and message.get("role") == "assistant":
            assistants.append(message)
    durations = [m.get("durationMs") for m in assistants]
    valid = [
        v for v in durations if type(v) in (int, float) and math.isfinite(v) and v >= 0
    ]
    complete = bool(assistants) and len(valid) == len(assistants)
    return {
        "duration_seconds": sum(valid) / 1000 if complete else None,
        "observed_duration_seconds": sum(valid) / 1000 if valid else None,
        "assistant_messages": len(assistants),
        "missing_duration_messages": len(durations) - len(valid),
        "timing_source": "原子子会话assistant.durationMs",
    }


def _paid_review_timing(
    data: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    stages = (
        "primary_review",
        "diagnostic",
        "invalidated_primary_review",
        "invalidated_diagnostic",
    )
    entities = {
        m["entity_id"]: {f"{arm}_{stage}": [] for arm in ARMS for stage in stages}
        for m in data["materials"]
    }
    grouped: dict[str, list[float | None]] = {}
    calls = data["paid_model_timings"]
    if {r["request_id"] for r in calls} != {r["request_id"] for r in data["ledger"]}:
        raise ValueError("付费响应计时未与本轮账单逐请求绑定")
    for call in calls:
        stage = _stage(call)
        key = f"{stage}/{call['arm']}"
        grouped.setdefault(key, []).append(call["duration_seconds"])
        if stage not in stages:
            continue
        ids = call["entity_ids"]
        if not ids or len(ids) != len(set(ids)) or any(i not in entities for i in ids):
            raise ValueError("复核累计响应分摊需要真实且唯一的请求实体列表")
        if call["arm"] not in ARMS:
            raise ValueError("复核计时arm无效")
        for identity in ids:
            duration = call["duration_seconds"]
            entities[identity][f"{call['arm']}_{stage}"].append(
                duration / len(ids) if duration is not None else None
            )
    output = {}
    for identity, values in entities.items():
        row = {}
        for arm in ARMS:
            total = []
            for stage in stages:
                items = values[f"{arm}_{stage}"]
                total.extend(items)
                row[f"{arm}_{stage}_model_response_seconds_amortized"] = (
                    sum(items) if all(x is not None for x in items) else None
                )
                row[f"{arm}_{stage}_requests"] = len(items)
            row[f"{arm}_cumulative_review_model_response_seconds_amortized"] = (
                sum(total) if all(x is not None for x in total) else None
            )
            row[f"{arm}_native_binding_check_seconds"] = None
        output[identity] = row
    summary = {
        "by_stage_arm": {
            key: {
                "requests": len(values),
                "cumulative_model_response_seconds": sum(
                    v for v in values if v is not None
                )
                if all(v is not None for v in values)
                else None,
                "missing_duration_requests": sum(v is None for v in values),
            }
            for key, values in grouped.items()
        },
        "calls": copy.deepcopy(calls),
        "native_binding_check_seconds": None,
        "note": "累计复核模型响应秒/实体=各相关review或diagnostic的assistant.durationMs按本次请求实体数分摊再累加；含失效胶水阶段并按阶段分列，可重叠，不是wall/20或独立延迟。共享语义不摊到三arm。无相关请求的累计值为0；有请求但缺durationMs则记null。原生绑定检查未单独计时，记缺失，不称全流程wall。",
    }
    return summary, output


def _costs(data: dict[str, Any]) -> dict[str, Any]:
    ledger = data["ledger"]
    seen_requests: set[str] = set()
    seen_sessions: set[str] = set()
    groups: dict[str, list[dict[str, Any]]] = {}
    experimental = []
    other = []
    for entry in ledger:
        identity, session = entry["request_id"], entry["session_id"]
        if (
            not identity
            or not session
            or identity in seen_requests
            or session in seen_sessions
        ):
            raise ValueError("新账单请求或会话重复，禁止重复计费")
        seen_requests.add(identity)
        seen_sessions.add(session)
        if entry["stage"] == "write":
            raise ValueError("本轮新增账单不得混入复用的旧GPT写作")
        stage = _stage(entry)
        if stage == "other":
            other.append(entry)
            continue
        experimental.append(entry)
        groups.setdefault(f"{stage}/{entry['arm']}", []).append(entry)
    reference = _sum_usage(data["gpt_reference"])
    if reference["totalTokens"] != data["gpt_timing"]["writer_tokens_reference"]:
        raise ValueError("GPT复用参考账单与计时参考不一致")
    return {
        "new_paid_gpt_calls": len(experimental),
        "new_paid_gpt_usage": _sum_usage(experimental),
        "other_recorded_calls_excluded_from_experiment": {
            "calls": len(other),
            "usage": _sum_usage(other),
            "entries": copy.deepcopy(other),
        },
        "gpt_production_reference_writer_plus_primary_review_tokens": reference[
            "totalTokens"
        ]
        + _sum_usage(groups.get("primary_review/gpt", []))["totalTokens"],
        "new_paid_gpt_by_stage_arm": {
            key: {"calls": len(entries), "usage": _sum_usage(entries)}
            for key, entries in groups.items()
        },
        "invalidated_binding_order_extra": {
            "calls": sum(
                len(v) for k, v in groups.items() if k.startswith("invalidated_")
            ),
            "usage": _sum_usage(
                [
                    e
                    for k, entries in groups.items()
                    if k.startswith("invalidated_")
                    for e in entries
                ]
            ),
            "formal_fact_rate_eligible": False,
        },
        "valid_review_and_shared_semantic_usage": _sum_usage(
            [
                e
                for k, entries in groups.items()
                if not k.startswith("invalidated_")
                for e in entries
            ]
        ),
        "reused_gpt_writer_reference": {
            "calls": 4,
            "usage": reference,
            "included_in_new_budget": False,
        },
        "ledger_entries": copy.deepcopy(ledger),
        "note": "本轮真实新增含有效主审核、共享语义，以及binding-order失效的旧medium主审和旧5诊断；失效成本单列但全计额度，其裁定不计正式新事实率。GPT/off仅复用9响应不重复落账；缓存与输出分列。旧GPT作者68521 tokens不计本轮新增；工程调用和主调度未声称已计入，不推算美元或整个父会话成本。",
    }


def _validate_review(review: dict[str, Any]) -> None:
    if review.get("factual_verdict") not in VERDICTS:
        raise ValueError("原审稿缺少有效factual_verdict，禁止由其他错误类别猜测")
    errors = review.get("error_kinds")
    if (
        not isinstance(errors, list)
        or any(not isinstance(e, str) or e not in ERROR_KINDS for e in errors)
        or len(errors) != len(set(errors))
    ):
        raise ValueError("error_kinds必须为原始无重复允许类别数组")


def _candidate_rows(data: dict[str, Any], arm: str) -> list[dict[str, Any]]:
    source = data["arms"][arm]
    rows = copy.deepcopy(source["candidate_audit"])
    indexed = {(r["entity_id"], r["candidate_id"]): r for r in rows}
    if (
        len(indexed) != len(rows)
        or len(rows) != source["candidate_errors"]["raw_candidates_denominator"]
    ):
        raise ValueError("候选审计数重复或与原始分母不一致")
    primary = {
        (r["entity_id"], r["candidate_id"]): r for r in source["candidate_verdicts"]
    }
    if len(primary) != len(source["candidate_verdicts"]):
        raise ValueError("主审候选重复")
    for key, row in indexed.items():
        if row["review"] is not None:
            if key not in primary or primary[key]["review"] != row["review"]:
                raise ValueError("主审原裁定与candidate_audit不一致")
            row["review_source"] = "primary"
        else:
            if key in primary:
                raise ValueError("主审裁定未进入原候选审计")
            row["review_source"] = None
    if not set(primary) <= set(indexed):
        raise ValueError("主审包含未知候选")
    seen = set()
    for diagnostic in data["diagnostics"]:
        if diagnostic["arm"] != arm:
            continue
        key = diagnostic["entity_id"], diagnostic["candidate_id"]
        if key not in indexed or key in seen:
            raise ValueError("诊断候选未知或重复")
        row = indexed[key]
        if (
            row["review"] is not None
            or not row["pre_review_or_execution_errors"]["structural_reference"]
        ):
            raise ValueError("诊断只能补结构拒绝候选的事实裁定，不能覆盖主审")
        row["review"] = copy.deepcopy(diagnostic["review"])
        row["review_source"] = "diagnostic"
        row["diagnostic_response"] = diagnostic["source"]
        seen.add(key)
    structural = {
        key
        for key, r in indexed.items()
        if r["pre_review_or_execution_errors"]["structural_reference"]
    }
    if arm == "medium" and seen != structural:
        raise ValueError("诊断必须完整覆盖所有结构拒绝候选")
    for row in rows:
        if row["review"] is not None:
            _validate_review(row["review"])
    return rows


def _group_rows(
    source: dict[str, Any], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    mapping = {}
    groups = []
    for selection in source["group_selection"]:
        group = {**copy.deepcopy(selection), "candidates": []}
        groups.append(group)
        for identity in selection["semantic_claim_ids"]:
            key = selection["entity_id"], identity
            if key in mapping:
                raise ValueError("同一原候选进入多个语义组")
            mapping[key] = group
    for row in rows:
        key = row["entity_id"], row["semantic_claim_id"]
        if key not in mapping:
            raise ValueError("候选缺少语义分组")
        mapping[key]["candidates"].append(row)
    return groups


def _engine_level(claim: dict[str, Any]) -> str:
    results = claim.get("engine_results", [])
    if any(r["status"] != "passed" for r in results):
        raise ValueError("已保留候选含失败检查，报告不得降级接受")
    if claim["verification"] == "引擎实证":
        if not results or claim["review"]["check_verdict"] != "实证匹配":
            raise ValueError("完整引擎证据标记缺少执行结果或匹配裁定")
        return "full_engine"
    return "partial_engine" if results else "source_only"


def _peak(calls: list[dict[str, Any]]) -> int | None:
    if any(r.get("started_at") is None or r.get("ended_at") is None for r in calls):
        return None
    events = [(r["started_at"], 1) for r in calls] + [
        (r["ended_at"], -1) for r in calls
    ]
    current = peak = 0
    for _, delta in sorted(events):
        current += delta
        peak = max(current, peak)
    return peak


def _timing(
    data: dict[str, Any], arm: str
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    by_entity = {}
    if arm == "gpt":
        timing = data["gpt_timing"]
        wall = timing["model_response_wall_seconds"]
        batches = timing["batches"]
        for batch in batches:
            if len(batch["entity_ids"]) != 5:
                raise ValueError("GPT计时每批须原5实体")
            for entity in batch["entity_ids"]:
                by_entity[entity] = {
                    "wall_per_entity_amortized_seconds": wall / 20,
                    "batch_single_sample_latency_per_entity_amortized_seconds": batch[
                        "duration_seconds"
                    ]
                    / 5,
                }
        return {
            "wall_seconds": wall,
            "wall_per_entity_amortized_seconds": wall / 20,
            "mean_batch_single_sample_latency_per_entity_amortized_seconds": sum(
                b["duration_seconds"] / 5 for b in batches
            )
            / len(batches),
            "timing_source": "原子Pi无工具子任务模型响应durationMs",
            "calls": 4,
            "samples_per_batch": 1,
            "configured_concurrency_cap": None,
            "usage_reference": _sum_usage(data["gpt_reference"]),
            "note": TIMING_NOTE,
        }, by_entity
    source = data["arms"][arm]
    raw, normalized, stats = source["rpc"], source["normalized"], source["statistics"]
    if len(raw) != 12 or len(normalized) != 12:
        raise ValueError("本地每档必须保留全部12个RPC及规范化记录，失败也计入")
    wall = stats["wall_seconds"]
    for batch in data["batches"]:
        calls = [r for r in raw if r["request_id"] == batch["id"]]
        if len(calls) != 3 or {r["sample"] for r in calls} != {0, 1, 2}:
            raise ValueError("本地每批必须保留原3采样")
        latency = [r.get("latency_seconds") for r in calls]
        complete = all(
            type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in latency
        )
        value = sum(latency) / 3 / 5 if complete else None
        for entity in batch["entity_ids"]:
            by_entity[entity] = {
                "wall_per_entity_amortized_seconds": wall / 20,
                "batch_single_sample_latency_per_entity_amortized_seconds": value,
            }
    values = [
        v["batch_single_sample_latency_per_entity_amortized_seconds"]
        for v in by_entity.values()
    ]
    return {
        "wall_seconds": wall,
        "wall_per_entity_amortized_seconds": wall / 20,
        "mean_batch_single_sample_latency_per_entity_amortized_seconds": sum(values)
        / len(values)
        if all(v is not None for v in values)
        else None,
        "timing_source": "本地非流式HTTP，失败latency也计入",
        "calls": 12,
        "samples_per_batch": 3,
        "configured_concurrency_cap": 32,
        "observed_peak_in_flight": _peak(raw),
        "timeout_seconds": 900,
        "retries": 0,
        "settings": copy.deepcopy(stats["settings"]),
        "usage": copy.deepcopy(stats["usage"]),
        "parse_failed_calls": sum(
            r["normalized_status"] != "success" for r in normalized
        ),
        "parse_failed_calls_denominator": 12,
        "raw_status_counts": dict(Counter(r["status"] for r in raw)),
        "reasoning_present_calls": sum(r.get("reasoning_present") is True for r in raw),
        "reasoning_missing_calls": sum(r.get("reasoning_present") is None for r in raw),
        "independent_reasoning_tokens": stats["usage"]["reasoning_tokens"],
        "note": TIMING_NOTE
        + " completion_tokens包含思考，独立reasoning_tokens缺失不估算。",
    }, by_entity


def _flags(row: dict[str, Any]) -> dict[str, bool]:
    review = row["review"]
    errors = set(review["error_kinds"]) if review is not None else set()
    stages = row["pre_review_or_execution_errors"]
    return {
        "factual_false": review is not None and review["factual_verdict"] == "不成立",
        "unsupported": review is not None and review["factual_verdict"] == "无法判断",
        "structural_reference_error": bool(stages["structural_reference"]),
        "check_error": "check_error" in errors
        or bool(stages["binding"])
        or bool(stages["check_execution"]),
    }


def _overlay_review(review: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    final = copy.deepcopy(review)
    for field in ("factual_verdict", "exam_verdict", "qa_verdict", "check_verdict"):
        if f"final_{field}" in decision:
            final[field] = decision[f"final_{field}"]
    final["error_kinds"] = list(
        dict.fromkeys(final["error_kinds"] + decision.get("error_kinds_add", []))
    )
    if decision.get("final_candidate_eligible") is False:
        final["verdict"] = "不成立"
    final["manual_adjudication_reason"] = decision["reason"]
    return final


def _conflict_list(
    data: dict[str, Any], decisions: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    mapping = {
        (d["arm"], d["entity_id"], d["candidate_id"]): d for d in decisions or []
    }
    conflicts = []
    for arm in ARMS:
        source = data["arms"][arm]
        rows = _candidate_rows(data, arm)
        raw = {
            (d["entity_id"], c["id"]): c
            for d in source["all_candidates_raw"]["documents"]
            for c in d["claims"]
        }
        for row in rows:
            decision = mapping.get((arm, row["entity_id"], row["candidate_id"]))
            if decision and row["review"] is not None:
                row["original_review"] = copy.deepcopy(row["review"])
                row["review"] = _overlay_review(row["review"], decision)
        for group in _group_rows(source, rows):
            reviewed = [r for r in group["candidates"] if r["review"] is not None]
            if {"成立", "不成立"} <= {r["review"]["factual_verdict"] for r in reviewed}:
                conflicts.append(
                    {
                        "arm": arm,
                        "group_id": group["group_id"],
                        "entity_id": group["entity_id"],
                        "candidates": [
                            {
                                **r,
                                "claim": copy.deepcopy(
                                    raw[r["entity_id"], r["candidate_id"]]
                                ),
                            }
                            for r in reviewed
                        ],
                    }
                )
    return conflicts


def adjudicate(data: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """派生最终视图：保留原裁定，整条过滤后按原证据等级/采样顺序重新选择。"""
    final = copy.deepcopy(data)
    decisions = data["manual_adjudications"]["decisions"]
    keys = [(d["arm"], d["entity_id"], d["candidate_id"]) for d in decisions]
    if len(keys) != len(set(keys)):
        raise ValueError("人工校核重复候选")
    applied = []
    for arm in ARMS:
        source = final["arms"][arm]
        rows = {
            (r["entity_id"], r["candidate_id"]): r for r in source["candidate_audit"]
        }
        passing = {
            (d["entity_id"], c["id"]): c
            for result in source["candidate_results"]
            for d in result["documents"]
            for c in d["claims"]
        }
        blocked = set()
        for decision in decisions:
            if decision["arm"] != arm:
                continue
            key = decision["entity_id"], decision["candidate_id"]
            if key not in rows or rows[key]["review"] is None:
                raise ValueError("人工校核对象未获正式主审")
            before = copy.deepcopy(rows[key]["review"])
            after = _overlay_review(before, decision)
            eligible_before = key in passing
            changes = {
                k: {"before": before[k], "after": after[k]}
                for k in before
                if k in after and before[k] != after[k]
            }
            if decision.get("final_candidate_eligible") is False:
                blocked.add(key)
            eligibility_changed = eligible_before and key in blocked
            status = (
                "already_matches"
                if not changes and not eligibility_changed
                else "applied"
            )
            applied.append(
                {
                    "arm": arm,
                    "entity_id": key[0],
                    "candidate_id": key[1],
                    "status": status,
                    "original_review": before,
                    "final_review": after,
                    "field_changes": changes,
                    "original_complete_candidate_eligible": eligible_before,
                    "final_candidate_eligible": eligible_before and key not in blocked,
                    "sidecar": copy.deepcopy(decision),
                }
            )
            rows[key]["original_review"] = before
            rows[key]["review"] = after
            rows[key]["manual_adjudication"] = copy.deepcopy(decision)
        for row in source["candidate_verdicts"]:
            row["review"] = copy.deepcopy(
                rows[row["entity_id"], row["candidate_id"]]["review"]
            )
        groups = _group_rows(source, list(rows.values()))
        selected = set()
        selection = []
        grade = {"full_engine": 3, "partial_engine": 2, "source_only": 1}
        for group in groups:
            available = []
            for row in group["candidates"]:
                key = row["entity_id"], row["candidate_id"]
                review = row["review"]
                if (
                    key in passing
                    and key not in blocked
                    and review is not None
                    and all(
                        review[k] == "成立"
                        for k in (
                            "factual_verdict",
                            "verdict",
                            "qa_verdict",
                            "exam_verdict",
                        )
                    )
                ):
                    available.append(key)
            original_id = group["selected_candidate_id"]
            output = {
                k: copy.deepcopy(v) for k, v in group.items() if k != "candidates"
            }
            output.update(
                original_selected_candidate_id=original_id,
                selected_candidate_id=None,
                passing_candidates=[k[1] for k in available],
                status="no_passing_candidate",
            )
            if available:
                chosen = min(
                    available,
                    key=lambda key: (
                        -grade[_engine_level(passing[key])],
                        rows[key]["sampling_order"],
                    ),
                )
                selected.add(chosen)
                output.update(
                    selected_candidate_id=chosen[1],
                    status="selected",
                    evidence_level={
                        "full_engine": "完整引擎",
                        "partial_engine": "部分引擎",
                        "source_only": "仅源码",
                    }[_engine_level(passing[chosen])],
                )
            selection.append(output)
        results = copy.deepcopy(source["candidate_results"])
        for result in results:
            docs = []
            for doc in result["documents"]:
                doc["claims"] = [
                    c for c in doc["claims"] if (doc["entity_id"], c["id"]) in selected
                ]
                if doc["claims"]:
                    docs.append(doc)
            result["documents"] = docs
            for row in result.get("per_entity", []):
                claims = [
                    c
                    for doc in docs
                    if doc["entity_id"] == row["entity_id"]
                    for c in doc["claims"]
                ]
                row["kept"] = len(claims)
                row["verified"] = sum(c["verification"] == "引擎实证" for c in claims)
        source["results"], source["group_selection"] = results, selection
    if len(applied) != len(decisions):
        raise ValueError("人工校核含未知arm")
    return final, applied


def build_report(data: dict[str, Any]) -> dict[str, Any]:
    if not data.get("ready") or not data.get("manual_adjudications"):
        return _build_report_core(data)
    original = _build_report_core(data)
    final_data, decisions = adjudicate(data)
    report = _build_report_core(final_data)
    report["original_conflicting_groups"] = _conflict_list(data)
    report["final_conflicting_groups"] = _conflict_list(final_data)
    report["manual_adjudications"] = decisions
    if not report.get("ready"):
        return report
    report["pipeline"] = data.get("pipeline")
    report["scope"] = (
        "包含同20实体三arm正式bind后验主审、人工校核最终视图、全部真实已付费调用及作者计时；旧胶水39诊断和旧medium主审仅计失效额外成本，不计正式候选错误率；不包含整个父会话/工程成本。"
    )
    report["definitions"]["candidate_and_group_counts"] = (
        "候选逐个计数；语义组错误按至少一候选有该类别计一次，各类别可重叠。原审和人工最终均保留；旧胶水诊断不得恢复存活、不进入正式事实率。"
    )
    report["manual_counterexample_note"] = (
        "追加的seed20反例仅为人工校核证据，不替换作者检查、不增加引擎覆盖等级。"
    )
    report["original_review_summary"] = (
        {
            arm: {
                k: copy.deepcopy(original["arms"][arm][k])
                for k in (
                    "candidate_counts",
                    "group_counts",
                    "review_error_kind_candidate_counts",
                    "review_error_kind_group_counts",
                )
            }
            for arm in ARMS
        }
        if original.get("ready")
        else {
            "status": "original_conflict",
            "conflicts": original.get("conflicting_groups", []),
        }
    )
    if data.get("legacy_arms"):
        legacy = {
            **data,
            "arms": data["legacy_arms"],
            "diagnostics": data["legacy_diagnostics"],
        }
        report["legacy_glue_original_conflicting_groups"] = _conflict_list(legacy)
        report["legacy_glue_adjudicated_conflicting_groups"] = _conflict_list(
            legacy, data["manual_adjudications"]["decisions"]
        )
    report["adjudicated_results"] = {
        "policy": data["manual_adjudications"]["policy"],
        "manual_decisions": decisions,
        "arms": {
            arm: {
                "results": final_data["arms"][arm]["results"],
                "group_selection": final_data["arms"][arm]["group_selection"],
            }
            for arm in ARMS
        },
        "note": "完全派生，不回写任何原始candidate_results/results，不拼接答案，不提高证据等级。",
    }
    if original.get("ready"):
        originals = {r["entity_id"]: r for r in original["entities"]}
        for row in report["entities"]:
            for arm in ARMS:
                for name in (
                    "net_retained_groups",
                    "factual_false_candidates",
                    "unsupported_candidates",
                    "factual_false_groups",
                    "unsupported_groups",
                ):
                    row[f"{arm}_original_{name}"] = originals[row["entity_id"]][
                        f"{arm}_{name}"
                    ]
    expected = data.get("main_integration_checks")
    if expected:
        checks = {}
        labels = {
            "full_engine": "完整引擎",
            "partial_engine": "部分引擎",
            "source_only": "仅源码",
        }
        for arm in ARMS:
            value = report["arms"][arm]
            c, g = value["candidate_counts"], value["group_counts"]
            measured = {
                "reviewed_candidates": c["fact_reviewed_denominator"],
                "final_factual": {
                    "不成立": c["factual_false"],
                    "无法判断": c["unsupported"],
                    "成立": c["fact_reviewed_denominator"]
                    - c["factual_false"]
                    - c["unsupported"],
                },
                "net_surviving": g["net_retained"],
                "evidence_levels": {
                    labels[k]: v for k, v in g["verification"].items() if v
                },
            }
            if measured != expected[arm]:
                raise ValueError(
                    f"{arm}独立核算与main_integration_checks不一致：{measured}"
                )
            checks[arm] = measured
        report["independent_crosscheck"] = {
            "matched": True,
            "source": "review_v1/rebound_v2/main_integration_checks.json",
            "recomputed": checks,
        }
    return report


def _build_report_core(data: dict[str, Any]) -> dict[str, Any]:
    """纯函数；仅按factual_verdict计事实错误，合并诊断发现冲突则不报净组。"""
    if not data.get("ready"):
        return copy.deepcopy(data)
    material = {m["entity_id"]: m for m in data["materials"]}
    if len(material) != 20 or len(data["materials"]) != 20:
        raise ValueError("报告必须覆盖原20实体")
    prepared = {}
    conflicts = []
    for arm in ARMS:
        source = data["arms"][arm]
        rows = _candidate_rows(data, arm)
        if any(r["entity_id"] not in material for r in rows):
            raise ValueError("报告包含未知实体")
        groups = _group_rows(source, rows)
        prepared[arm] = rows, groups
        raw_claims = {
            (d["entity_id"], c["id"]): c
            for d in source["all_candidates_raw"]["documents"]
            for c in d["claims"]
        }
        for group in groups:
            judged = [r for r in group["candidates"] if r["review"] is not None]
            factual = {r["review"]["factual_verdict"] for r in judged}
            if {"成立", "不成立"} <= factual:
                conflicts.append(
                    {
                        "arm": arm,
                        "group_id": group["group_id"],
                        "entity_id": group["entity_id"],
                        "semantic_claim_ids": group["semantic_claim_ids"],
                        "candidates": [
                            {
                                **copy.deepcopy(r),
                                "claim": copy.deepcopy(
                                    raw_claims[r["entity_id"], r["candidate_id"]]
                                ),
                            }
                            for r in judged
                        ],
                        "source_evidence": copy.deepcopy(
                            material[group["entity_id"]]["evidence"]
                        ),
                    }
                )
    if conflicts:
        return {
            "ready": False,
            "status": "factual_conflicts",
            "diagnostics_complete": True,
            "conflicting_groups": conflicts,
            "input_sha256": copy.deepcopy(data.get("input_sha256", {})),
            "note": "主审与诊断原裁定合并后存在成立/不成立冲突，先核源码；不自动挑成立，不覆盖已组装结果，暂不发布净组报告。",
        }
    report: dict[str, Any] = {
        "ready": True,
        "status": "ready",
        "scope": SCOPE,
        "input_sha256": copy.deepcopy(data.get("input_sha256", {})),
        "definitions": {
            "factual_false": "仅factual_verdict=不成立；wording/QA/exam/check/结构错误不自动计事实错，无法判断单列。QA_SYSTEM默认条件无需正文重复。",
            "candidate_and_group_counts": "候选逐个计数；语义组错误按该组至少一个已审候选具该类别计一次，各组错误类别可重叠。诊断仅补知识裁定及错误计数，不改变原结构拒绝或净存活。",
            "unreviewed": "未独审的硬约束拒绝候选，事实真假未知；不并入已审事实错误或证据不足。",
            "sampling": "GPT作者每批1采样；off与medium各每批3采样。off/medium的temperature/top_p/presence_penalty/max_tokens也不同，不能只归因于思考开关。",
            "timing": TIMING_NOTE,
        },
        "arms": {},
        "entities": [],
        "costs": _costs(data),
    }
    paid_timing, paid_by_entity = _paid_review_timing(data)
    report["paid_review_model_response_timing"] = paid_timing
    entity_rows = {
        identity: {
            "entity_id": identity,
            "name_zh": m.get("name_zh", identity),
            "category": m.get("category", ""),
            **paid_by_entity[identity],
        }
        for identity, m in material.items()
    }
    for arm in ARMS:
        source = data["arms"][arm]
        rows, groups = prepared[arm]
        flags = {(r["entity_id"], r["candidate_id"]): _flags(r) for r in rows}
        retained = {
            (d["entity_id"], c["id"]): c
            for result in source["results"]
            for d in result["documents"]
            for c in d["claims"]
        }
        selected = {
            (g["entity_id"], g["selected_candidate_id"])
            for g in groups
            if g["status"] == "selected"
        }
        if set(retained) != selected:
            raise ValueError("已组装结果与原group_selection不一致，不能自动改写")
        indexed = {(r["entity_id"], r["candidate_id"]): r for r in rows}
        if any(
            indexed[key]["review_source"] == "diagnostic"
            or flags[key]["structural_reference_error"]
            for key in retained
        ):
            raise ValueError("诊断或结构拒绝候选不得存活")
        timing, entity_timing = _timing(data, arm)
        if set(entity_timing) != set(material):
            raise ValueError("作者计时未覆盖恰好20实体")
        levels = Counter(_engine_level(c) for c in retained.values())
        judged = [r for r in rows if r["review"] is not None]
        candidate_counts = {
            "raw_candidates": len(rows),
            "primary_reviewed": sum(r["review_source"] == "primary" for r in rows),
            "diagnostic_reviewed": sum(
                r["review_source"] == "diagnostic" for r in rows
            ),
            "fact_reviewed_denominator": len(judged),
            "unreviewed_fact_unknown": len(rows) - len(judged),
        }
        candidate_counts.update(
            {
                name: sum(value[name] for value in flags.values())
                for name in (
                    "factual_false",
                    "unsupported",
                    "structural_reference_error",
                    "check_error",
                )
            }
        )
        group_counts = {
            "semantic_groups_denominator": len(groups),
            "net_retained": len(retained),
            "verification": {
                k: levels[k] for k in ("full_engine", "partial_engine", "source_only")
            },
        }
        group_counts.update(
            {
                name: sum(
                    any(
                        flags[r["entity_id"], r["candidate_id"]][name]
                        for r in group["candidates"]
                    )
                    for group in groups
                )
                for name in (
                    "factual_false",
                    "unsupported",
                    "structural_reference_error",
                    "check_error",
                )
            }
        )
        report["arms"][arm] = {
            "candidate_counts": candidate_counts,
            "group_counts": group_counts,
            "review_error_kind_candidate_counts": dict(
                Counter(e for r in judged for e in r["review"]["error_kinds"])
            ),
            "review_error_kind_group_counts": {
                error: sum(
                    any(
                        r["review"] is not None and error in r["review"]["error_kinds"]
                        for r in group["candidates"]
                    )
                    for group in groups
                )
                for error in sorted(ERROR_KINDS)
            },
            "author_timing": timing,
            "original_primary_candidate_errors": copy.deepcopy(
                source["candidate_errors"]
            ),
            "combined_candidate_audit": rows,
        }
        for identity, output in entity_rows.items():
            candidates = [r for r in rows if r["entity_id"] == identity]
            entity_groups = [g for g in groups if g["entity_id"] == identity]
            output[f"{arm}_raw_candidates"] = len(candidates)
            output[f"{arm}_fact_reviewed_candidates"] = sum(
                r["review"] is not None for r in candidates
            )
            output[f"{arm}_net_retained_groups"] = sum(
                key[0] == identity for key in retained
            )
            for name in (
                "factual_false",
                "unsupported",
                "structural_reference_error",
                "check_error",
            ):
                output[f"{arm}_{name}_candidates"] = sum(
                    flags[r["entity_id"], r["candidate_id"]][name] for r in candidates
                )
                output[f"{arm}_{name}_groups"] = sum(
                    any(
                        flags[r["entity_id"], r["candidate_id"]][name]
                        for r in group["candidates"]
                    )
                    for group in entity_groups
                )
            for name, value in entity_timing[identity].items():
                output[f"{arm}_{name}"] = value
    report["entities"] = list(entity_rows.values())
    return report


def _number(value: float | None) -> str:
    return "缺失" if value is None else f"{value:.3f}"


def render_markdown(report: dict[str, Any]) -> str:
    if not report.get("ready"):
        raise ValueError("未ready不生成最终Markdown")
    lines = [
        "# 同20实体三arm作者对照",
        "",
        report["scope"],
        "",
        "## 候选与净语义组",
        "",
        "| arm | 完整候选 | 已审事实候选 | 事实错候选/已审候选 | 证据不足候选 | 结构引用错候选 | 检查错候选 | 净组 | 完整/部分/源码 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm, value in report["arms"].items():
        c, g = value["candidate_counts"], value["group_counts"]
        v = g["verification"]
        lines.append(
            f"| {arm} | {c['raw_candidates']} | {c['fact_reviewed_denominator']} | {c['factual_false']}/{c['fact_reviewed_denominator']} | {c['unsupported']} | {c['structural_reference_error']} | {c['check_error']} | {g['net_retained']} | {v['full_engine']}/{v['partial_engine']}/{v['source_only']} |"
        )
    if report.get("manual_adjudications"):
        lines += [
            "",
            "## 原审与人工最终分开保存",
            "",
            "| arm | 原净组 | 最终净组 | 原事实错/已审候选 | 最终事实错/已审候选 |",
            "|---|---:|---:|---:|---:|",
        ]
        for arm in ARMS:
            old = report["original_review_summary"][arm]
            current = report["arms"][arm]
            oc, fc = old["candidate_counts"], current["candidate_counts"]
            lines.append(
                f"| {arm} | {old['group_counts']['net_retained']} | {current['group_counts']['net_retained']} | {oc['factual_false']}/{oc['fact_reviewed_denominator']} | {fc['factual_false']}/{fc['fact_reviewed_denominator']} |"
            )
        for decision in report["manual_adjudications"]:
            lines.append(
                f"- {decision['arm']} {decision['entity_id']} {decision['candidate_id']}：{decision['status']}；{decision['sidecar']['reason']}"
            )
        lines += [
            report["manual_counterexample_note"],
            "原candidate_results/results不回写；完整派生选择另见`adjudicated_results.json`。",
            f"正式原冲突{len(report['original_conflicting_groups'])}组、最终冲突{len(report['final_conflicting_groups'])}组；旧胶水诊断原冲突{len(report.get('legacy_glue_original_conflicting_groups', []))}组另存JSON，不进入正式率。",
        ]
    lines += [
        "",
        report["definitions"]["factual_false"],
        report["definitions"]["candidate_and_group_counts"],
        report["definitions"]["unreviewed"],
        "",
        "| arm | 全部语义组 | 含事实错候选的组 | 含证据不足候选的组 | 结构引用错组 | 检查错组 | 未审事实候选 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, value in report["arms"].items():
        c, g = value["candidate_counts"], value["group_counts"]
        lines.append(
            f"| {arm} | {g['semantic_groups_denominator']} | {g['factual_false']} | {g['unsupported']} | {g['structural_reference_error']} | {g['check_error']} | {c['unreviewed_fact_unknown']} |"
        )
    lines += [
        "",
        "## 作者耗时与协议",
        "",
        "| arm | 作者调用数 | 每批采样 | 作者wall秒 | wall/20秒 | 单样本batch时长均值/5秒 | 规范化解析失败 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for arm, value in report["arms"].items():
        t = value["author_timing"]
        failed = "原4批已完成" if arm == "gpt" else f"{t['parse_failed_calls']}/12"
        lines.append(
            f"| {arm} | {t['calls']} | {t['samples_per_batch']} | {_number(t['wall_seconds'])} | {_number(t['wall_per_entity_amortized_seconds'])} | {_number(t['mean_batch_single_sample_latency_per_entity_amortized_seconds'])} | {failed} |"
        )
    lines += [
        "",
        TIMING_NOTE,
        "本地每档12个请求，配置并发上限32，实际最高在途数见JSON；两档顺序运行，timeout900、0重试。GPT为原Pi无工具独立子任务；本地为HTTP。",
        report["definitions"]["sampling"],
        "",
        "| 本地档位 | temperature | top_p | top_k | presence_penalty | max_tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("off", "medium"):
        s = report["arms"][arm]["author_timing"]["settings"]
        lines.append(
            f"| {arm} | {s['temperature']} | {s['top_p']} | {s['top_k']} | {s['presence_penalty']} | {s['max_tokens']} |"
        )
    lines += [
        "",
        "独立思考tokens未提供则记缺失；本地completion_tokens包含思考，不能减去字符估算。",
        "",
        "## 本轮新增GPT账单",
        "",
        "旧GPT作者4批68,521 tokens仅复用参考，不计本轮新增额度。",
        "",
        "| 阶段/arm | 调用数 | 非缓存输入 | cacheRead | cacheWrite | 输出 | 总tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    costs = report["costs"]
    for stage, group in costs["new_paid_gpt_by_stage_arm"].items():
        u = group["usage"]
        lines.append(
            f"| {stage} | {group['calls']} | {u['input']} | {u['cacheRead']} | {u['cacheWrite']} | {u['output']} | {u['totalTokens']} |"
        )
    u = costs["new_paid_gpt_usage"]
    invalid = costs["invalidated_binding_order_extra"]
    lines += [
        f"| 新增合计 | {costs['new_paid_gpt_calls']} | {u['input']} | {u['cacheRead']} | {u['cacheWrite']} | {u['output']} | {u['totalTokens']} |",
        "",
        costs["note"],
        f"失效binding-order附加：{invalid['calls']}次调用、{invalid['usage']['totalTokens']} tokens，已计真实额度但排除正式事实率。有效复核及共享语义：{costs['valid_review_and_shared_semantic_usage']['totalTokens']} tokens。",
        "",
        "## 本地作者usage（全部12次调用，含失败）",
        "",
        "| arm | 输入tokens | 输出tokens（含思考） | 总tokens |",
        "|---|---:|---:|---:|",
    ]
    for arm in ("off", "medium"):
        usage = report["arms"][arm]["author_timing"]["usage"]
        lines.append(
            f"| {arm} | {usage['prompt_tokens']['observed_sum']} | {usage['completion_tokens']['observed_sum']} | {usage['total_tokens']['observed_sum']} |"
        )
    lines += [
        "",
        "## 累计复核模型响应计时",
        "",
        report["paid_review_model_response_timing"]["note"],
        "",
        "| 阶段/arm | 请求数 | 累计模型响应秒 | 缺durationMs请求 |",
        "|---|---:|---:|---:|",
    ]
    for stage, timing in report["paid_review_model_response_timing"][
        "by_stage_arm"
    ].items():
        lines.append(
            f"| {stage} | {timing['requests']} | {_number(timing['cumulative_model_response_seconds'])} | {timing['missing_duration_requests']} |"
        )
    lines += [
        "",
        "原生绑定检查时间：缺失。CSV逐实体另列主审核、结构诊断及累计复核分摊秒；时间缺失写“缺失”，不填0。",
        "",
        "## 20实体净保留",
        "",
        "逐实体CSV为`per_entity.csv`：20行同时包含三arm净组、候选/语义组事实错与证据不足、结构/检查错及两种时间摊销。",
        "",
        "| 实体 | GPT净组 | off净组 | medium净组 |",
        "|---|---:|---:|---:|",
    ]
    for row in report["entities"]:
        lines.append(
            f"| {row['name_zh']}（{row['entity_id']}） | {row['gpt_net_retained_groups']} | {row['off_net_retained_groups']} | {row['medium_net_retained_groups']} |"
        )
    return "\n".join(lines) + "\n"


def render_csv(report: dict[str, Any]) -> str:
    if not report.get("ready") or len(report["entities"]) != 20:
        raise ValueError("只有ready的20实体报告可以导出CSV")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(report["entities"][0]))
    writer.writeheader()
    writer.writerows(
        {k: "缺失" if v is None else v for k, v in row.items()}
        for row in report["entities"]
    )
    return stream.getvalue()


def write_report(report: dict[str, Any], directory: Path = SOURCE) -> dict[str, Any]:
    directory = _root(directory)
    _check_hashes(directory, report.get("input_sha256", {}))
    if not report.get("ready"):
        if report.get("status") != "factual_conflicts":
            return report
        path = directory / "report_conflicts.json"
        with path.open("x") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        return {
            "ready": False,
            "status": "factual_conflicts",
            "conflicting_groups": len(report["conflicting_groups"]),
            "path": str(path),
        }
    paths = [
        directory / name
        for name in (
            "report.json",
            "report.md",
            "per_entity.csv",
            *(
                ("adjudicated_results.json",)
                if report.get("adjudicated_results")
                else ()
            ),
            "report_manifest.json",
        )
    ]
    if any(p.exists() for p in paths):
        raise ValueError("新报告文件已存在，禁止覆盖")
    values = [
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        render_markdown(report),
        render_csv(report),
    ]
    if report.get("adjudicated_results"):
        values.append(
            json.dumps(
                {
                    **report["adjudicated_results"],
                    "input_sha256": report["input_sha256"],
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    for path, value in zip(paths[:-1], values, strict=True):
        with path.open("x", newline="") as stream:
            stream.write(value)
    _check_hashes(directory, report["input_sha256"])
    with paths[-1].open("x") as stream:
        json.dump(
            {
                "input_sha256": report["input_sha256"],
                "outputs_sha256": {p.name: _sha(p) for p in paths[:-1]},
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
        stream.write("\n")
    return {"ready": True, "paths": [str(p) for p in paths]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=SOURCE)
    parser.add_argument(
        "--check", action="store_true", help="只查五诊断与账单齐备状态，不写报告"
    )
    args = parser.parse_args(argv)
    result = (
        readiness(args.directory)
        if args.check
        else write_report(build_report(load_inputs(args.directory)), args.directory)
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
