"""第一轮知识训练的独立CPU聚合；只读冻结输入、已完成评分和训练记录。

uv run python -m train.sft.knowledge.full_round1_analysis [--root ROOT]
生成analysis/RESULTS.json、full-results.csv、breakdowns.csv、curves.csv、curves.svg、RESULTS.md。
不导入评分器、模型、训练器或服务；不重判答案，不等待后续任务。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_ROOT = (
    Path(__file__).resolve().parents[3] / "outputs/sft/knowledge-full-r1-20261116"
)
RUNS = ("lora_qa_3e", "lora_entity_3e", "lora_engine_3e", "full_qa_3e", "lora_qa_1e")
GROUPS = ("baseline", *RUNS)
FAMILIES = {
    "介绍": {"attribute", "effect", "identity", "keywords", "upgrade_effect"},
    "单点数值": {"number", "hp_min", "hp_max", "hp_values"},
    "反查": {"reverse"},
    "计算应用": {"upgrade", "hp_change"},
    "判断/规则": {"rule", "unplayable", "hp_boundary"},
}
NOTES = (
    "严格为主指标；宽松correct仅表示冻结自动提取与参考值匹配，不是完整语义正确或人审结论。",
    "五种内容类型互斥；choice为作答方式，可与内容类型重叠。计算零/非零仅限upgrade与hp_change。",
    "全库投影与独立mid为相同题ID对照；部署形式、提交批次及其他记录条件可能不同，仅报告差异，不宣称位一致或单因果合并误差。",
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _invalid(value: str) -> Any:
    raise ValueError(f"非有限JSON常量：{value}")


def loads(text: str | bytes) -> Any:
    return json.loads(text, parse_constant=_invalid)


def read(path: Path) -> Any:
    return loads(path.read_bytes())


def family(item: dict[str, Any]) -> str:
    return next(
        (name for name, types in FAMILIES.items() if item["question_type"] in types),
        "其他",
    )


def metric(correct: int, total: int) -> dict[str, Any]:
    return {
        "correct": correct,
        "total": total,
        "accuracy_denominator": total,
        "accuracy": correct / total if total else None,
    }


def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        mode: metric(sum(row[mode] for row in rows), len(rows))
        for mode in ("strict", "loose")
    }


def local(root: Path, value: str) -> Path:
    path = Path(value)
    path = path if path.is_absolute() else root / path
    path = path.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"引用不在本轮ROOT内：{value}")
    return path


def source_ref(root: Path, path: Path) -> dict[str, str]:
    return {"path": str(path.relative_to(root)), "sha256": digest(path)}


def frozen_input(root: Path) -> dict[str, Any]:
    data_dir = root / "input"
    manifest = read(data_dir / "freeze_manifest.json")
    for name, info in manifest["files"].items():
        if digest(local(data_dir, name)) != info["sha256"]:
            raise ValueError(f"冻结输入SHA不符：{name}")
    exam = [
        loads(line)
        for line in (data_dir / "exam.jsonl").read_bytes().splitlines()
        if line.strip()
    ]
    mid = [
        loads(line)
        for line in (data_dir / "mid_exam.jsonl").read_bytes().splitlines()
        if line.strip()
    ]
    mid_manifest = read(data_dir / "mid_exam_manifest.json")
    full_sha, mid_sha = (
        digest(data_dir / "exam.jsonl"),
        digest(data_dir / "mid_exam.jsonl"),
    )
    if (
        mid_manifest["source_sha256"] != full_sha
        or mid_manifest["mid_sha256"] != mid_sha
    ):
        raise ValueError("mid冻结SHA不符")
    full_by_id = {row["id"]: row for row in exam}
    mid_ids = [row["id"] for row in mid]
    if (
        not exam
        or not mid
        or len(full_by_id) != len(exam)
        or len(set(mid_ids)) != len(mid)
    ):
        raise ValueError("空输入或重复题ID")
    if len(mid) != mid_manifest["size"] or any(
        full_by_id.get(row["id"]) != row for row in mid
    ):
        raise ValueError("mid不是冻结全库的完整记录子集")
    if "selected_ids" in mid_manifest and mid_manifest["selected_ids"] != mid_ids:
        raise ValueError("mid抽中ID不符")
    for row in exam:
        if family(row) == "其他":
            raise ValueError(f"未登记原生题型：{row['question_type']}")
    calculation = [row for row in exam if family(row) == "计算应用"]
    if any(type(row["answer"]) not in (int, float) for row in calculation):
        raise ValueError("计算应用参考值不是原生数字")
    counts = {
        "zero": sum(row["answer"] == 0 for row in calculation),
        "nonzero": sum(row["answer"] != 0 for row in calculation),
    }
    if len(exam) == 23668 and counts != {"zero": 1079, "nonzero": 387}:
        raise ValueError(f"计算零/非零范围与本轮不符：{counts}")
    return {
        "items": full_by_id,
        "mid_ids": mid_ids,
        "full_sha256": full_sha,
        "mid_sha256": mid_sha,
        "calculation_counts": counts,
        "scoring_sha256": manifest["files"]["scoring/knowledge_exam.py"]["sha256"],
    }


def completed_summary(
    root: Path, directory: Path, phase: str, inputs: dict[str, Any]
) -> dict[str, Any]:
    done = read(directory / "DONE.json")
    summary_path = directory / "summary.json"
    data = read(summary_path)
    count = len(inputs["items"]) if phase == "full-eval" else len(inputs["mid_ids"])
    expected_sha = (
        inputs["full_sha256"] if phase == "full-eval" else inputs["mid_sha256"]
    )
    if (
        done.get("status") != "completed"
        or local(root, done["summary"]) != summary_path.resolve()
    ):
        raise ValueError("DONE状态或summary引用不符")
    if (
        data.get("complete") is not True
        or data["phase"] != phase
        or data["expected"] != count
        or data["observed"] != count
    ):
        raise ValueError("评分尚未完整或协议/题数不符")
    if (
        data["input_sha256"] != expected_sha
        or done["input_sha256"] != expected_sha
        or data["scoring_sha256"] != inputs["scoring_sha256"]
    ):
        raise ValueError("评分输入或冻结grader SHA不符")
    if (
        data.get("base_loose_version") != "retention-extract-v2"
        or data.get("typed_wrapper_version") != "full-r1-typed-wrapper-v1"
    ):
        raise ValueError("自动宽松评分版本不符")
    for mode in ("strict", "loose"):
        value = data[mode]
        if (
            type(value["correct"]) is not int
            or not 0 <= value["correct"] <= count
            or value["total"] != count
            or value.get("accuracy_denominator", count) != count
        ):
            raise ValueError("评分计数或分母不符")
        if not math.isclose(value["accuracy"], value["correct"] / count, abs_tol=1e-12):
            raise ValueError("评分比例与计数不符")
    data = dict(data)
    data["source"] = source_ref(root, summary_path)
    data["done_source"] = source_ref(root, directory / "DONE.json")
    data["directory"] = str(directory.relative_to(root))
    return data


def graded_records(
    root: Path, summary: dict[str, Any], inputs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    directory = root / summary["directory"]
    expected_ids = (
        set(inputs["items"])
        if summary["phase"] == "full-eval"
        else set(inputs["mid_ids"])
    )
    raw_path, graded_path = (
        directory / "predictions.jsonl",
        directory / "summary.graded.jsonl",
    )
    records = {}
    raw_digest, graded_digest = hashlib.sha256(), hashlib.sha256()
    before = [
        (path.stat().st_size, path.stat().st_mtime_ns)
        for path in (raw_path, graded_path)
    ]
    from itertools import zip_longest

    with raw_path.open("rb") as raw_stream, graded_path.open("rb") as graded_stream:
        for line_number, (raw_line, graded_line) in enumerate(
            zip_longest(raw_stream, graded_stream), 1
        ):
            if raw_line is None or graded_line is None:
                raise ValueError("raw与graded行数不符")
            raw_digest.update(raw_line)
            graded_digest.update(graded_line)
            raw, graded = loads(raw_line), loads(graded_line)
            identifier = raw["id"]
            if (
                identifier not in expected_ids
                or identifier in records
                or graded["id"] != identifier
            ):
                raise ValueError("raw/graded题ID未知、重复或错位")
            item = inputs["items"][identifier]
            for field in (
                "checkpoint",
                "source_adapter",
                "kind",
                "snapshot",
                "generation",
            ):
                if field in raw and raw[field] != summary.get(field):
                    raise ValueError(f"raw与summary的{field}不一致")
            if graded["item"] != item or any(
                raw.get(key) != graded.get(key)
                for key in ("content", "messages", "finish_reason")
            ):
                raise ValueError("graded问题或回复与冻结输入/raw不同")
            users = [
                message for message in raw["messages"] if message.get("role") == "user"
            ]
            visible = {"question": item["question"]}
            if "choices" in item:
                visible["choices"] = item["choices"]
            if len(users) != 1 or loads(users[0]["content"]) != visible:
                raise ValueError("实际user问题/选项与冻结题目不同")
            if not isinstance(raw["content"], str) or any(
                type(graded[mode]["correct"]) is not bool
                for mode in ("strict", "loose")
            ):
                raise ValueError("回复或评分类型不符")
            records[identifier] = {
                "id": identifier,
                "strict": graded["strict"]["correct"],
                "loose": graded["loose"]["correct"],
                "content_sha256": hashlib.sha256(raw["content"].encode()).hexdigest(),
                "messages_sha256": hashlib.sha256(
                    json.dumps(
                        raw["messages"], ensure_ascii=False, sort_keys=True
                    ).encode()
                ).hexdigest(),
                "finish_reason": raw.get("finish_reason"),
                "actual_batch_size": raw.get("actual_batch_size"),
                "raw_line": line_number,
            }
    if before != [
        (path.stat().st_size, path.stat().st_mtime_ns)
        for path in (raw_path, graded_path)
    ]:
        raise ValueError("读取期间已发布评分原文发生变化")
    if set(records) != expected_ids:
        raise ValueError("评分原文题集不完整")
    measured = metrics(list(records.values()))
    if any(measured[mode]["correct"] != summary[mode]["correct"] for mode in measured):
        raise ValueError("summary计数与逐题graded不同")
    return records, {
        "raw": {
            "path": str(raw_path.relative_to(root)),
            "sha256": raw_digest.hexdigest(),
        },
        "graded": {
            "path": str(graded_path.relative_to(root)),
            "sha256": graded_digest.hexdigest(),
        },
    }


def breakdowns(records: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    bins: dict[str, dict[tuple[Any, ...], list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    dimensions = {
        "category": ("category",),
        "question_type": ("question_type",),
        "content_type": ("content_type",),
        "choice": ("choice",),
        "calculation_answer": ("calculation_answer",),
        "category_x_choice": ("category", "choice"),
        "question_type_x_choice": ("question_type", "choice"),
        "content_type_x_choice": ("content_type", "choice"),
        "category_x_question_type_x_content_type_x_choice": (
            "category",
            "question_type",
            "content_type",
            "choice",
        ),
    }
    for identifier, record in records.items():
        item = inputs["items"][identifier]
        fields = {
            "category": item["category"],
            "question_type": item["question_type"],
            "content_type": family(item),
            "choice": bool(item.get("choices")),
        }
        if fields["content_type"] == "计算应用":
            fields["calculation_answer"] = "zero" if item["answer"] == 0 else "nonzero"
        for dimension, names in dimensions.items():
            if all(name in fields for name in names):
                bins[dimension][tuple(fields[name] for name in names)].append(record)
    return {
        dimension: [
            {**dict(zip(dimensions[dimension], key, strict=True)), **metrics(rows)}
            for key, rows in sorted(values.items())
        ]
        for dimension, values in bins.items()
    }


def training_info(root: Path, run: str) -> dict[str, Any] | None:
    path = root / run / "training-report.json"
    if not path.is_file():
        return None
    report = read(path)
    if report.get("status") != "completed":
        return None
    result = {
        "status": "completed",
        "source": source_ref(root, path),
        "optimizer_steps": report["optimizer_steps"],
    }
    for label in ("training", "total", "save", "periodic_evaluation"):
        seconds = report.get("runtime_seconds", {}).get(label)
        if seconds is not None and (
            not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            raise ValueError("训练耗时不是非负有限值")
        result[label + "_seconds"] = seconds
        result[label + "_minutes"] = seconds / 60 if seconds is not None else None
    result["checkpoint_every_steps"] = report.get("checkpointing", {}).get(
        "every_optimizer_steps", 500
    )
    return result


def projection(
    full: dict[str, Any],
    mid: dict[str, Any],
    full_records: dict[str, Any],
    mid_records: dict[str, Any],
    inputs: dict[str, Any],
) -> dict[str, Any]:
    identifiers = inputs["mid_ids"]
    result: dict[str, Any] = {
        "status": "completed",
        "total": len(identifiers),
        "full_summary": full["source"],
        "independent_mid_summary": mid["source"],
        "full_generation": full.get("generation"),
        "independent_mid_generation": mid.get("generation"),
        "full_weight": {
            key: full.get(key) for key in ("kind", "checkpoint", "source_adapter")
        },
        "mid_weight": {
            key: mid.get(key) for key in ("kind", "checkpoint", "source_adapter")
        },
        "note": NOTES[2],
    }
    for mode in ("strict", "loose"):
        full_correct = sum(full_records[key][mode] for key in identifiers)
        mid_correct = sum(mid_records[key][mode] for key in identifiers)
        result[mode] = {
            "full_projection": metric(full_correct, len(identifiers)),
            "independent_mid": metric(mid_correct, len(identifiers)),
            "delta_correct": full_correct - mid_correct,
            "mid_correct_full_wrong": sum(
                mid_records[key][mode] and not full_records[key][mode]
                for key in identifiers
            ),
            "mid_wrong_full_correct": sum(
                not mid_records[key][mode] and full_records[key][mode]
                for key in identifiers
            ),
        }
    evidence = []
    for key in identifiers:
        left, right = full_records[key], mid_records[key]
        flags = {
            "response_text_changed": left["content_sha256"] != right["content_sha256"],
            "messages_changed": left["messages_sha256"] != right["messages_sha256"],
            "finish_reason_changed": left["finish_reason"] != right["finish_reason"],
            "strict_changed": left["strict"] != right["strict"],
            "loose_changed": left["loose"] != right["loose"],
        }
        if any(flags.values()):
            evidence.append(
                {
                    "id": key,
                    "full_raw_line": left["raw_line"],
                    "independent_mid_raw_line": right["raw_line"],
                    **flags,
                }
            )
    for flag in (
        "response_text_changed",
        "messages_changed",
        "finish_reason_changed",
        "strict_changed",
        "loose_changed",
    ):
        result[flag] = {
            "count": sum(row[flag] for row in evidence),
            "denominator": len(identifiers),
        }
    result["actual_submission_batch_sizes"] = {
        "full_projection": dict(
            Counter(str(full_records[key]["actual_batch_size"]) for key in identifiers)
        ),
        "independent_mid": dict(
            Counter(str(mid_records[key]["actual_batch_size"]) for key in identifiers)
        ),
    }
    result["difference_evidence"] = evidence
    return result


def collect(root: Path) -> dict[str, Any]:
    root = root.resolve()
    inputs = frozen_input(root)
    issues: list[dict[str, str]] = []
    mid_by_run: dict[str, dict[int, Any]] = {run: {} for run in RUNS}
    baseline_mid = None
    full_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def issue(path: Path, error: Exception) -> None:
        issues.append({"source": str(path.relative_to(root)), "error": str(error)})

    for phase, folder in (("mid-select", "mid"), ("full-eval", "full")):
        for done in sorted((root / "evaluations" / folder).glob("*/DONE.json")):
            try:
                data = completed_summary(root, done.parent, phase, inputs)
                if phase == "full-eval":
                    if data["kind"] == "baseline":
                        run = "baseline"
                    elif done.parent.name in RUNS:
                        run = done.parent.name
                    elif data.get("source_adapter"):
                        run = Path(data["source_adapter"]).parent.name
                    else:
                        run = Path(data["snapshot"]["run_dir"]).name
                    if run not in GROUPS:
                        raise ValueError(f"未知全库组：{run}")
                    full_by_run[run].append(data)
                elif data["kind"] == "baseline":
                    if baseline_mid is not None:
                        raise ValueError("独立baseline mid重复")
                    baseline_mid = data
                else:
                    marker = data["snapshot"]
                    run, step = Path(marker["run_dir"]).name, marker["global_step"]
                    if run not in RUNS or type(step) is not int or step <= 0:
                        raise ValueError("未知训练组或非法步数")
                    point: dict[str, Any] = {
                        "step": step,
                        "epoch": marker["epoch"],
                        "checkpoint": data["checkpoint"],
                        "strict": data["strict"],
                        "loose": data["loose"],
                        "summary": data["source"],
                        "generation_seconds": data.get("generation_seconds"),
                        "duplicates": [],
                    }
                    old = mid_by_run[run].get(step)
                    if old:
                        if any(
                            old[mode]["correct"] != point[mode]["correct"]
                            for mode in ("strict", "loose")
                        ):
                            raise ValueError("同一步重复评分的正确数冲突，拒绝挑高分")
                        old["duplicates"].append(point["summary"])
                    else:
                        mid_by_run[run][step] = point
            except (ValueError, KeyError, TypeError, OSError) as exc:
                issue(done, exc)

    curves = {}
    for run in RUNS:
        try:
            training = training_info(root, run)
            markers = {}
            for path in sorted((root / run).glob("*/snapshot-ready.json")):
                marker = read(path)
                markers[marker["global_step"]] = source_ref(root, path)
            expected = set(markers)
            if training:
                last, interval = (
                    training["optimizer_steps"],
                    training["checkpoint_every_steps"],
                )
                scheduled = set(range(interval, last + 1, interval)) | {last}
                if expected != scheduled:
                    raise ValueError("ready marker步数与训练报告保存计划不符")
            points = sorted(mid_by_run[run].values(), key=lambda row: row["step"])
            complete = bool(training and expected and set(mid_by_run[run]) == expected)
            best = (
                min(points, key=lambda row: (-row["strict"]["correct"], row["step"]))
                if points
                else None
            )
            final = (
                mid_by_run[run].get(training["optimizer_steps"]) if training else None
            )
            selection_path = root / "selections" / f"{run}.json"
            selection = read(selection_path) if selection_path.is_file() else None
            if selection and (
                not complete
                or best is None
                or selection.get("complete_curve") is not True
                or selection["step"] != best["step"]
                or selection.get("run") != run
                or local(root, selection["checkpoint"])
                != local(root, best["checkpoint"])
                or local(root, selection["summary"])
                != local(root, best["summary"]["path"])
                or any(
                    selection[mode]["correct"] != best[mode]["correct"]
                    for mode in ("strict", "loose")
                )
            ):
                raise ValueError("封存selection与完整曲线最佳点不符")
            curves[run] = {
                "status": "complete" if complete else "partial",
                "complete_curve": complete,
                "observed_points": len(points),
                "expected_ready_points": len(expected),
                "expected_steps": sorted(expected),
                "training": training,
                "best": best,
                "final": final,
                "best_is_provisional": not complete,
                "selection": {
                    "source": source_ref(root, selection_path),
                    "data": selection,
                }
                if selection
                else None,
                "curve": points,
                "ready_markers": markers,
            }
        except (ValueError, KeyError, TypeError, OSError) as exc:
            issue(root / run, exc)
            curves[run] = {
                "status": "invalid",
                "complete_curve": False,
                "curve": [],
                "best": None,
                "final": None,
                "training": None,
            }

    results: dict[str, Any] = {}
    for run in GROUPS:
        candidates = full_by_run[run]
        row: dict[str, Any] = {
            "status": "missing",
            "full": None,
            "mid_projection": None,
        }
        if len(candidates) > 1:
            issue(
                root / "evaluations/full",
                ValueError(f"{run}有多个完整全库候选，需主指定/核对，未自动择优"),
            )
            row["status"] = "ambiguous"
        elif candidates:
            data = candidates[0]
            try:
                if run != "baseline" and data["kind"] != "full":
                    raise ValueError("最终全库使用了unmerged adapter")
                records, sources = graded_records(root, data, inputs)
                row.update(
                    status="complete",
                    full={
                        "strict": data["strict"],
                        "loose": data["loose"],
                        "breakdowns": breakdowns(records, inputs),
                        "summary": data["source"],
                        "done": data["done_source"],
                        "records": sources,
                        "checkpoint": data.get("checkpoint"),
                        "source_adapter": data.get("source_adapter"),
                        "generation": data.get("generation"),
                        "scoring_sha256": data["scoring_sha256"],
                        "typed_wrapper_version": data.get("typed_wrapper_version"),
                        "typed_wrapper_source_sha256": data.get(
                            "typed_wrapper_source_sha256"
                        ),
                    },
                )
                counterpart = baseline_mid if run == "baseline" else None
                if run != "baseline" and curves[run]["best"]:
                    best = curves[run]["best"]
                    reference = data.get("source_adapter") or data.get("checkpoint")
                    if reference is None or local(root, reference) != local(
                        root, best["checkpoint"]
                    ):
                        raise ValueError("全库权重来源与该组mid最佳点不符")
                    counterpart = completed_summary(
                        root,
                        local(root, best["summary"]["path"]).parent,
                        "mid-select",
                        inputs,
                    )
                if counterpart:
                    mid_records, mid_sources = graded_records(root, counterpart, inputs)
                    row["mid_projection"] = {
                        **projection(data, counterpart, records, mid_records, inputs),
                        "independent_mid_records": mid_sources,
                    }
            except (ValueError, KeyError, TypeError, OSError) as exc:
                row["status"] = "invalid"
                issue(root / data["directory"], exc)
        results[run] = row
    full_count = sum(row["status"] == "complete" for row in results.values())
    curve_count = sum(row["complete_curve"] for row in curves.values())
    return {
        "schema_version": 1,
        "status": "complete"
        if full_count == 6 and curve_count == 5 and not issues
        else "partial",
        "root": str(root),
        "full_groups_completed": full_count,
        "full_groups_expected": 6,
        "curves_completed": curve_count,
        "curves_expected": 5,
        "input": {
            "full_total": len(inputs["items"]),
            "mid_total": len(inputs["mid_ids"]),
            "full_sha256": inputs["full_sha256"],
            "mid_sha256": inputs["mid_sha256"],
            "scoring_sha256": inputs["scoring_sha256"],
            "calculation_counts": inputs["calculation_counts"],
        },
        "time_definitions": {
            "training_minutes": "runtime_seconds.training / 60；训练循环耗时，含保存。",
            "total_minutes": "runtime_seconds.total / 60；总耗时，含预处理、模型载入、训练循环及最终保存。",
        },
        "groups": results,
        "curves": curves,
        "issues": issues,
        "notes": NOTES,
    }


def _csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _ratio(value: dict[str, Any] | None) -> str:
    if value is None:
        return "待完成"
    return (
        f"{value['correct']}/{value['total']}（{100 * value['accuracy']:.2f}%）"
        if value["total"]
        else "无题目（分母0）"
    )


def _svg(result: dict[str, Any]) -> str:
    total = result["input"]["mid_total"]
    max_step = max(
        (p["step"] for c in result["curves"].values() for p in c["curve"]), default=1
    )
    colors = ("#1769aa", "#e67e22", "#218c55", "#a83da8", "#d33d4b")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="610" viewBox="0 0 1200 610">',
        '<rect width="1200" height="610" fill="white"/>',
        '<g font-family="sans-serif" font-size="12">',
        f'<text x="30" y="25">固定mid曲线；正确题数 / {total}；状态 {result["status"]}</text>',
    ]
    for panel, mode in enumerate(("strict", "loose")):
        left, top, width, height = 70 + panel * 590, 65, 490, 420
        parts.append(f'<text x="{left}" y="50">{mode}（分母{total}）</text>')
        for tick in range(5):
            count = tick * total / 4
            y = top + height - height * tick / 4
            parts.append(
                f'<path d="M {left} {y} h {width}" stroke="#ddd"/><text x="{left - 45}" y="{y + 4}">{count:g}</text>'
            )
        for tick in range(5):
            step = max_step * tick / 4
            x = left + width * tick / 4
            parts.append(f'<text x="{x - 10}" y="510">{step:g}</text>')
        for run, color in zip(RUNS, colors, strict=True):
            curve = result["curves"][run]
            coordinates = [
                (
                    left + p["step"] / max_step * width,
                    top + height - p[mode]["correct"] / total * height,
                )
                for p in curve["curve"]
            ]
            if coordinates:
                points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coordinates)
                parts.append(
                    f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
                )
                for point, (x, y) in zip(curve["curve"], coordinates, strict=True):
                    radius = (
                        5
                        if curve["best"] and point["step"] == curve["best"]["step"]
                        else 2
                    )
                    parts.append(
                        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"><title>{html.escape(run)} step {point["step"]}: {point[mode]["correct"]}/{total}</title></circle>'
                    )
        parts.append(f'<text x="{left + 180}" y="535">optimizer step</text>')
    for index, (run, color) in enumerate(zip(RUNS, colors, strict=True)):
        x, y = 35 + (index % 3) * 380, 565 + (index // 3) * 25
        status = result["curves"][run]["status"]
        parts.append(
            f'<text x="{x}" y="{y}" fill="{color}">{html.escape(run)} [{status}]</text>'
        )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


def emit(result: dict[str, Any], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    (target / "RESULTS.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    flat, detailed, curves = [], [], []
    markdown = [
        f"# 第一轮闭卷聚合：{result['status']}",
        "",
        f"全库已完成 {result['full_groups_completed']}/6 组；完整中途曲线 {result['curves_completed']}/5 组。缺组不记零分。",
        "",
        "总耗时分钟采用runtime_seconds.total / 60，含预处理、模型载入、训练循环及最终保存；JSON/CSV另保留runtime_seconds.training / 60（训练循环，含保存），两者不相加。",
        "",
        "| 组 | 状态 | 全库严格 | 全库宽松 | 计算零严格 | 计算非零严格 | 总耗时分钟 | best/final step |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in GROUPS:
        group = result["groups"][run]
        full = group["full"]
        curve = result["curves"].get(run, {})
        training = curve.get("training")
        training_minutes = training.get("training_minutes") if training else None
        total_minutes = training.get("total_minutes") if training else None
        best, final = curve.get("best"), curve.get("final")
        flat.append(
            {
                "run": run,
                "status": group["status"],
                "strict_correct": full["strict"]["correct"] if full else None,
                "loose_correct": full["loose"]["correct"] if full else None,
                "total": full["strict"]["total"] if full else None,
                "strict_accuracy": full["strict"]["accuracy"] if full else None,
                "loose_accuracy": full["loose"]["accuracy"] if full else None,
                "training_minutes": training_minutes,
                "total_minutes": total_minutes,
                "best_step": best["step"] if best else None,
                "final_step": final["step"] if final else None,
            }
        )
        calculation = (
            {
                row["calculation_answer"]: row
                for row in full["breakdowns"].get("calculation_answer", [])
            }
            if full
            else {}
        )
        zeros = calculation.get("zero", {}).get("strict")
        nonzeros = calculation.get("nonzero", {}).get("strict")
        step_text = (
            f"{best['step'] if best else '待完成'}/{final['step'] if final else '待完成'}"
            if run != "baseline"
            else "—"
        )
        if best and curve.get("best_is_provisional"):
            step_text += "（best暂定）"
        markdown.append(
            f"| {run} | {group['status']} | {_ratio(full['strict'] if full else None)} | {_ratio(full['loose'] if full else None)} | {_ratio(zeros)} | {_ratio(nonzeros)} | {f'{total_minutes:.2f}' if total_minutes is not None else '—'} | {step_text} |"
        )
        if full:
            for dimension, rows in full["breakdowns"].items():
                for row in rows:
                    detailed.append(
                        {
                            "run": run,
                            "dimension": dimension,
                            **{
                                name: row.get(name)
                                for name in (
                                    "category",
                                    "question_type",
                                    "content_type",
                                    "choice",
                                    "calculation_answer",
                                )
                            },
                            "strict_correct": row["strict"]["correct"],
                            "loose_correct": row["loose"]["correct"],
                            "total": row["strict"]["total"],
                            "strict_accuracy": row["strict"]["accuracy"],
                            "loose_accuracy": row["loose"]["accuracy"],
                        }
                    )
    markdown += [
        "",
        "## 最佳点与最终步（固定mid）",
        "",
        "| 组 | 曲线 | best严格/宽松 | final严格/宽松 |",
        "| --- | --- | --- | --- |",
    ]
    for run in RUNS:
        curve = result["curves"][run]
        best, final = curve.get("best"), curve.get("final")
        markdown.append(
            f"| {run} | {curve['status']} | {_ratio(best['strict'] if best else None)} / {_ratio(best['loose'] if best else None)} | {_ratio(final['strict'] if final else None)} / {_ratio(final['loose'] if final else None)} |"
        )
        for point in curve["curve"]:
            curves.append(
                {
                    "run": run,
                    "curve_status": curve["status"],
                    "step": point["step"],
                    "epoch": point["epoch"],
                    "strict_correct": point["strict"]["correct"],
                    "loose_correct": point["loose"]["correct"],
                    "total": point["strict"]["total"],
                    "strict_accuracy": point["strict"]["accuracy"],
                    "loose_accuracy": point["loose"]["accuracy"],
                    "is_best": bool(best and best["step"] == point["step"]),
                    "is_final": bool(final and final["step"] == point["step"]),
                    "summary": point["summary"]["path"],
                }
            )
    markdown += [
        "",
        "## 全库原文投影与独立mid的同题对照",
        "",
        "| 组 | 投影严格/宽松 | 独立mid严格/宽松 | 回复文本不同 |",
        "| --- | --- | --- | --- |",
    ]
    for run, group in result["groups"].items():
        projected = group["mid_projection"]
        if projected:
            changed = projected["response_text_changed"]
            markdown.append(
                f"| {run} | {_ratio(projected['strict']['full_projection'])} / {_ratio(projected['loose']['full_projection'])} | {_ratio(projected['strict']['independent_mid'])} / {_ratio(projected['loose']['independent_mid'])} | {changed['count']}/{changed['denominator']} |"
            )
    if not any(group["mid_projection"] for group in result["groups"].values()):
        markdown.append("尚无完整的全库与独立mid配对，暂不生成对照行。")
    markdown += [
        "",
        *[f"- {note}" for note in result["notes"]],
        f"- 审计问题 {len(result['issues'])} 条；详情及原文路径/SHA/行号见RESULTS.json；逐维及交叉计数见breakdowns.csv。",
    ]
    (target / "RESULTS.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    _csv(
        target / "full-results.csv",
        flat,
        [
            "run",
            "status",
            "strict_correct",
            "loose_correct",
            "total",
            "strict_accuracy",
            "loose_accuracy",
            "training_minutes",
            "total_minutes",
            "best_step",
            "final_step",
        ],
    )
    _csv(
        target / "breakdowns.csv",
        detailed,
        [
            "run",
            "dimension",
            "category",
            "question_type",
            "content_type",
            "choice",
            "calculation_answer",
            "strict_correct",
            "loose_correct",
            "total",
            "strict_accuracy",
            "loose_accuracy",
        ],
    )
    _csv(
        target / "curves.csv",
        curves,
        [
            "run",
            "curve_status",
            "step",
            "epoch",
            "strict_correct",
            "loose_correct",
            "total",
            "strict_accuracy",
            "loose_accuracy",
            "is_best",
            "is_final",
            "summary",
        ],
    )
    (target / "curves.svg").write_text(_svg(result), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args(argv)
    try:
        result = collect(args.root)
        emit(result, args.root / "analysis")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "full_groups_completed",
                    "curves_completed",
                    "issues",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
