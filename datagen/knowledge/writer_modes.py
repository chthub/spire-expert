"""冻结旧20实体作者请求；默认仅dry-run，显式--execute才顺序调用本地两档。

不生成材料、不调用GPT、不管理服务、不判断claim事实。精确合并后的success
仅表示结构完整；语义去重、独立复核和引擎组装由后续步骤完成。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from datagen.knowledge import writer_local as local

SOURCE = local.OUTPUT_ROOT
OUTPUT = SOURCE / "modes_v1"
ENDPOINT = local.ROOT / "runtime/qwen27b/ENDPOINT.md"
SAMPLES = 3
CONCURRENCY = 32
MODES: dict[str, dict[str, Any]] = {
    "off": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 1.5,
        "max_tokens": 8192,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "medium": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0,
        "max_tokens": 16384,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "medium",
        },
    },
}
NOTE = (
    "两档同时改变推荐采样参数与输出上限，不能将差异只归因于思考开关。"
    "所有实体时间均为分摊，非单实体独立延迟；失败调用也计入时间和已知usage。"
    "completion_tokens含思考；独立reasoning_tokens仅取服务返回值，缺失不估算。"
    "结构检查和精确合并不代表claims通过事实复核。"
)


def _load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_sha(value: Any) -> str:
    return _sha(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )


def _directory(directory: Path) -> Path:
    directory = directory.resolve()
    if not directory.is_relative_to(OUTPUT.resolve()):
        raise ValueError("输出仅允许新modes_v1目录及其子目录，禁止使用旧作者目录")
    if directory == SOURCE.resolve() or SOURCE.resolve().is_relative_to(directory):
        raise ValueError("输出不能覆盖冻结来源")
    return directory


def _inputs(root: Path) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    plan = _load(root / "plan.json")
    requests = _load(root / "writer_requests.json")
    materials = _load(root / "materials.json")
    ids = plan["entities"]
    if (
        len(ids) != 20
        or len(set(ids)) != 20
        or plan["writer_batches"] != 4
        or len(requests) != 4
        or [m["entity_id"] for m in materials] != ids
    ):
        raise ValueError("必须复用冻结的20实体、4批各5实体")
    batches = []
    frozen = []
    for index, request in enumerate(requests):
        ident = f"batch_{index:03d}"
        if request["id"] != ident:
            raise ValueError("冻结批次顺序或id不一致")
        packet = _load(root / "shared" / f"{ident}.json")
        subset = packet["materials"]
        entity_ids = [m["entity_id"] for m in subset]
        if packet["batch_id"] != ident or entity_ids != ids[index * 5 : index * 5 + 5]:
            raise ValueError("每批必须使用原5实体及顺序")
        # 只核对已有messages包含的材料投影；不调用prompt或重新生成请求。
        visible = []
        for material in subset:
            item = {k: v for k, v in material.items() if k != "check_catalog"}
            item["check_catalog"] = [
                {
                    "id": c["id"],
                    "description": c["description"],
                    "template": c["spec"]["template"],
                    "observations": c.get("observations"),
                    "status": c.get("status"),
                }
                for c in material["check_catalog"]
            ]
            visible.append(item)
        prompt_materials = json.loads(request["messages"][-1]["content"])["材料"]
        if prompt_materials != visible:
            raise ValueError("冻结messages与材料不一致")
        frozen.extend(subset)
        batches.append(
            {
                "id": ident,
                "entity_ids": entity_ids,
                "messages_sha256": _json_sha(request["messages"]),
                "materials_sha256": _json_sha(prompt_materials),
            }
        )
    if frozen != materials:
        raise ValueError("冻结材料与shared批次不一致")
    return requests, ids, batches


def prepare(directory: Path = OUTPUT) -> dict[str, Any]:
    """只复制旧文件字节并绑定SHA；任何已有目录（包括空目录）均拒绝。"""
    directory = _directory(directory)
    if directory.exists():
        raise ValueError("新目录已存在，禁止覆盖或重新准备")
    requests, ids, batches = _inputs(SOURCE)
    ledger = _load(SOURCE / "gpt_ledger.json")
    writers = [e for e in ledger if e["stage"] == "write" and e["arm"] == "gpt"]
    if len(writers) != 4:
        raise ValueError("GPT旧作者必须恰好完成4批")
    by_request = {e["request_id"]: e for e in writers}
    names = ["plan.json", "materials.json", "writer_requests.json", "gpt_ledger.json"]
    references = []
    for batch in batches:
        ident = batch["id"]
        target = f"gpt/drafts/{ident}.json"
        entry = by_request.get(target)
        if entry is None or entry["entity_ids"] != batch["entity_ids"]:
            raise ValueError("GPT账单与冻结批次不一致")
        if [d["entity_id"] for d in _load(SOURCE / target)["documents"]] != batch[
            "entity_ids"
        ]:
            raise ValueError("GPT旧结果与批次实体不一致")
        names.extend([f"shared/{ident}.json", target, f"gpt/drafts/{ident}.raw.txt"])
        references.append({**entry, "messages_sha256": batch["messages_sha256"]})
    # 先读取所有文件再创建目录；后续写入用x，异常或中断也不重用该目录。
    blobs = {name: (SOURCE / name).read_bytes() for name in names}
    manifest = {
        "source": str(SOURCE.resolve()),
        "entities": ids,
        "batches": batches,
        "messages_sha256": _json_sha([r["messages"] for r in requests]),
        "files": {name: _sha(data) for name, data in blobs.items()},
        "gpt_reference": references,
        "gpt_new_calls": 0,
        "note": NOTE,
    }
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in blobs.items():
        path = directory / "frozen" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    _save(directory / "manifest.json", manifest)
    return manifest


def _verify(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = _load(directory / "manifest.json")
    if manifest["source"] != str(SOURCE.resolve()):
        raise ValueError("冻结来源路径改变")
    for name, expected in manifest["files"].items():
        if (
            _sha((SOURCE / name).read_bytes()) != expected
            or _sha((directory / "frozen" / name).read_bytes()) != expected
        ):
            raise ValueError("来源或冻结副本SHA改变，禁止调用")
    requests, ids, batches = _inputs(directory / "frozen")
    if (
        ids != manifest["entities"]
        or batches != manifest["batches"]
        or _json_sha([r["messages"] for r in requests]) != manifest["messages_sha256"]
    ):
        raise ValueError("冻结请求或材料绑定改变")
    return manifest, requests


def dry_run(directory: Path = OUTPUT, mode: str = "both") -> dict[str, Any]:
    """只读，无密钥读取、健康检查或HTTP；prepare后可反复核对。"""
    directory = _directory(directory)
    manifest, _ = _verify(directory)
    modes = list(MODES) if mode == "both" else [mode]
    groups = []
    for name in modes:
        if name not in MODES:
            raise ValueError("未知思考档位")
        groups.append(
            {
                "mode": name,
                "entities": 20,
                "batches": 4,
                "samples_per_batch": SAMPLES,
                "http_calls": 4 * SAMPLES,
                "concurrency": CONCURRENCY,
                "timeout_seconds": local.TIMEOUT,
                "retries": 0,
                "settings": MODES[name],
                "output": str(directory / name),
                "output_available": not (directory / name).exists(),
                "messages_sha256": manifest["messages_sha256"],
            }
        )
    return {
        "dry_run": True,
        "groups": groups,
        "same_materials": True,
        "same_messages": True,
        "file_sha256": manifest["files"],
        "batches": manifest["batches"],
        "gpt_reference_batches": len(manifest["gpt_reference"]),
        "gpt_new_calls": 0,
        "sequential": True,
        "overwrite_protection": "prepare拒绝已有根目录；run拒绝已有档位目录，失败也不重发",
        "note": NOTE,
    }


def _reasoning_tokens(receipt: dict[str, Any]) -> int | None:
    usage = receipt.get("usage")
    if not isinstance(usage, dict):
        return None
    details = usage.get("completion_tokens_details")
    return details.get("reasoning_tokens") if isinstance(details, dict) else None


def _usage_totals(results: list[dict[str, Any]]) -> dict[str, Any]:
    totals = {}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "reasoning_tokens",
    ):
        values = [
            _reasoning_tokens(r)
            if key == "reasoning_tokens"
            else (r.get("usage") or {}).get(key)
            for r in results
        ]
        known = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
        totals[key] = {
            "observed_sum": sum(known) if known else None,
            "known_calls": len(known),
            "missing_calls": len(results) - len(known),
        }
    return totals


def statistics(
    mode: str,
    manifest: dict[str, Any],
    raw: list[dict[str, Any]],
    normalized: list[dict[str, Any]],
    wall_seconds: float,
) -> dict[str, Any]:
    """失败也进入时间和usage汇总；逐实体仅提供明示分母的摊销。"""
    rows = []
    for batch in manifest["batches"]:
        calls = [r for r in raw if r["request_id"] == batch["id"]]
        latencies = [r.get("latency_seconds") for r in calls]
        complete = len(calls) == SAMPLES and all(
            isinstance(x, (int, float)) for x in latencies
        )
        total = (
            sum(x for x in latencies if isinstance(x, (int, float)))
            if complete
            else None
        )
        for identity in batch["entity_ids"]:
            rows.append(
                {
                    "entity_id": identity,
                    "batch_id": batch["id"],
                    "batch_entities_denominator": 5,
                    "samples_denominator": SAMPLES,
                    "recorded_calls": len(calls),
                    "group_wall_per_entity_amortized_seconds": wall_seconds / 20,
                    "batch_three_calls_latency_sum_per_entity_amortized_seconds": total
                    / 5
                    if total is not None
                    else None,
                    "batch_single_sample_mean_latency_per_entity_amortized_seconds": total
                    / SAMPLES
                    / 5
                    if total is not None
                    else None,
                }
            )
    return {
        "mode": mode,
        "settings": MODES[mode],
        "note": NOTE,
        "wall_seconds": wall_seconds,
        "entities_denominator": 20,
        "group_wall_per_entity_amortized_seconds": wall_seconds / 20,
        "planned_http_calls": 12,
        "recorded_calls": len(raw),
        "raw_status_counts": dict(Counter(r["status"] for r in raw)),
        "normalized_status_counts": dict(
            Counter(r["normalized_status"] for r in normalized)
        ),
        "usage": _usage_totals(raw),
        "calls": [
            {
                k: r.get(k)
                for k in (
                    "request_id",
                    "sample",
                    "status",
                    "latency_seconds",
                    "wall_seconds",
                    "usage",
                    "reasoning_present",
                    "reasoning_chars",
                    "finish_reason",
                    "error",
                )
            }
            | {"reasoning_tokens": _reasoning_tokens(r)}
            for r in raw
        ],
        "entities": rows,
    }


def run_local(
    mode: str, directory: Path = OUTPUT, endpoint_path: Path = ENDPOINT
) -> dict[str, Any]:
    """显式执行单档；不重试、不恢复、不读旧medium结果；两档互斥顺序执行。"""
    directory = _directory(directory)
    if mode not in MODES:
        raise ValueError("未知思考档位")
    manifest, requests = _verify(directory)
    target = directory / mode
    if target.exists():
        raise ValueError("档位目录已存在，禁止覆盖或重发（失败也保留）")
    for name in MODES:
        other = directory / name
        if other.exists() and not (other / "run_finished.json").exists():
            raise ValueError("另一档未结束或中断，禁止并行或自动恢复")
    endpoint = local.load_endpoint(endpoint_path)  # 只读说明，不检查服务或读取密钥。
    target.mkdir(exist_ok=False)
    _save(
        target / "run_started.json",
        {"mode": mode, "messages_sha256": manifest["messages_sha256"]},
    )
    raw: list[dict[str, Any]] = []
    error = None
    started = time.monotonic()
    try:
        raw = asyncio.run(
            local.run_writers(
                requests,
                target / "rpc",
                endpoint,
                samples=SAMPLES,
                concurrency=CONCURRENCY,
                thinking=mode == "medium",
                temperature=MODES[mode]["temperature"],
                max_tokens=MODES[mode]["max_tokens"],
            )
        )
    except Exception as exc:  # noqa: BLE001 -- 未预期的失败也必须落盘计时。
        # 不记录异常消息、request或header。保留已落盘receipt，绝不补发。
        error = {"kind": type(exc).__name__}
        raw = [_load(p) for p in sorted((target / "rpc/receipts").glob("*.json"))]
    finally:
        elapsed = time.monotonic() - started
    if error is not None and not (target / "rpc/results.json").exists():
        _save(
            target / "rpc/results.json",
            {"wall_seconds": elapsed, "results": raw, "execution_error": error},
        )
    normalized = local.normalize_results(raw)
    merged = local.merge_samples(normalized, manifest["entities"])
    _save(target / "normalized_results.json", normalized)
    _save(target / "merged.json", merged)
    stats = statistics(mode, manifest, raw, normalized, elapsed)
    stats["execution_error"] = error
    _save(target / "statistics.json", stats)
    _save(target / "entity_statistics.json", stats["entities"])
    _save(
        target / "run_finished.json",
        {"execution_error": error, "wall_seconds": elapsed},
    )
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "dry-run"))
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--mode", choices=("off", "medium", "both"), default="both")
    parser.add_argument("--endpoint", type=Path, default=ENDPOINT)
    parser.add_argument(
        "--execute", action="store_true", help="显式允许本地HTTP作者调用；默认dry-run"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            if args.execute:
                raise ValueError("prepare禁止--execute")
            prepare(args.directory)
        summary = dry_run(args.directory, args.mode)
        if args.command == "run" and args.execute:
            if not all(g["output_available"] for g in summary["groups"]):
                raise ValueError("档位目录已存在，整次执行拒绝，禁止覆盖或重发")
            results = []
            for group in summary["groups"]:
                result = run_local(group["mode"], args.directory, args.endpoint)
                results.append(
                    {
                        "mode": group["mode"],
                        "recorded_calls": result["recorded_calls"],
                        "wall_seconds": result["wall_seconds"],
                        "execution_error": result["execution_error"],
                    }
                )
            summary = {"dry_run": False, "groups": results, "gpt_new_calls": 0}
        elif args.execute:
            raise ValueError("只有run允许--execute")
    except (OSError, ValueError, KeyError, TypeError):
        parser.error("冻结文件、SHA或输出保护检查失败；未覆盖旧数据，请检查目录和输入")
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
