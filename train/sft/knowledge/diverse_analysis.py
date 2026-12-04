"""收集520QA短训的已完成周期，旧99主指标与paired/transfer分开。

uv run python -m train.sft.knowledge.diverse_analysis
可重复运行；--watch 每隔 --interval 秒更新，三份训练报告与epoch10齐全后退出。
只读原始生成、周期summary及指定历史统一summary；不启动训练、不读取开发缓存。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from eval import knowledge_exam as exam
from train.sft.knowledge.retention import load_data, read_jsonl

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = ROOT / "outputs/sft/knowledge-diverse-validation"
DEFAULT_OLD = ROOT / "outputs/sft/knowledge-retention/analysis/summary.json"
RUNS = {
    "lora_qa": "lora_qa_lr2e-4",
    "lora_code": "lora_entity_lr2e-4",
    "full_qa": "full_qa_lr1e-5",
}
PHASE_PRIORITY = {"baseline": 0, "periodic": 1, "final": 2}
EXPECTED_EPOCHS = tuple(range(11))
SET_COUNTS = {"exam": 107, "paired": 107, "transfer": 10}
METRICS = {
    "old99": ("exam", "entity", 99),
    "paired107": ("paired", "all", 107),
    "transfer10": ("transfer", "all", 10),
    "engine8": ("exam", "public_engine", 8),
}
COLORS = {"lora_qa": "#0072B2", "lora_code": "#009E73", "full_qa": "#D55E00"}


def load_json(path: Path) -> dict[str, Any]:
    item = exam.strict_json(path.read_text(encoding="utf-8"))
    if not isinstance(item, dict):
        raise TypeError(f"{path} 必须为 JSON 对象")
    return item


def verify_historical_inputs(root: Path) -> dict[str, str]:
    manifest = load_json(root / "input/evaluation_manifest.json")
    hashes = {}
    for name in ("exam.jsonl", "explanation_exam.jsonl"):
        expected = manifest["source_files"][name]["sha256"]
        actual = hashlib.sha256((root / "input" / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"主指标输入 {name} 已偏离旧冻结文件")
        hashes[name] = actual
    return hashes


def select_snapshot(summary: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    if summary.get("loose_grader_version") != exam.LOOSE_GRADER_VERSION:
        raise ValueError("周期评分器版本与固定 retention-extract-v2 不一致")
    selected = [
        s
        for s in summary["snapshots"]
        if s["global_step"] == event["global_step"]
        and s["epoch"] == event["epoch"]
        and s.get("phase") == event["phase"]
    ]
    if len(selected) != 1:
        raise ValueError("event 必须唯一对应 summary 中的快照")
    return selected[0]


PROTOCOL_COUNTERS = (
    "parse_errors",
    "typed_schema_errors",
    "protocol_errors",
    "object_shape_errors",
    "numeric_wrong_type",
    "expected_number_actual_string",
    "numeric_as_string",
    "numeric_as_string_value_matches_expected",
    "numeric_as_string_value_differs",
    "numeric_as_letter",
    "choice_invalid_enum",
    "choice_wrong_type",
    "choice_as_number",
)


def protocol_diagnostic(content: str, item: dict[str, Any]) -> dict[str, Any]:
    """只读JSON协议诊断；数值匹配仅比较字面值，不给出全文语义D标签。"""
    flags = dict.fromkeys(PROTOCOL_COUNTERS, False)
    expected = item["answer"]
    choice = bool(item.get("choices")) or (
        isinstance(expected, str) and expected in ("A", "B", "C", "D")
    )
    number = type(expected) in (int, float) and not choice
    result: dict[str, Any] = {
        "flags": flags,
        "expected_kind": "choice"
        if choice
        else ("number" if number else type(expected).__name__),
    }
    try:
        parsed = exam.strict_json(content)
    except (ValueError, TypeError, RecursionError):
        flags["parse_errors"] = flags["protocol_errors"] = True
        return result
    has_answer = isinstance(parsed, dict) and "答案" in parsed
    flags["object_shape_errors"] = not isinstance(parsed, dict) or set(parsed) != {
        "答案"
    }
    if has_answer:
        actual = parsed["答案"]
        result.update(parsed_answer_type=type(actual).__name__, parsed_answer=actual)
        if number:
            flags["numeric_wrong_type"] = type(actual) not in (int, float)
            flags["expected_number_actual_string"] = isinstance(actual, str)
            if isinstance(actual, str):
                flags["numeric_as_letter"] = (
                    re.fullmatch(r"[A-Za-z]", actual.strip()) is not None
                )
                try:
                    numeric = exam.strict_json(actual.strip())
                except (ValueError, TypeError, RecursionError):
                    numeric = None
                if type(numeric) in (int, float):
                    flags["numeric_as_string"] = True
                    matches = exam.answers_equal(numeric, expected)
                    flags["numeric_as_string_value_matches_expected"] = matches
                    flags["numeric_as_string_value_differs"] = not matches
        elif choice:
            allowed = set(item.get("choices") or ("A", "B", "C", "D"))
            flags["choice_wrong_type"] = not isinstance(actual, str)
            flags["choice_invalid_enum"] = (
                not isinstance(actual, str) or actual not in allowed
            )
            flags["choice_as_number"] = type(actual) in (int, float)
    flags["typed_schema_errors"] = (
        flags["object_shape_errors"]
        or flags["numeric_wrong_type"]
        or flags["choice_invalid_enum"]
    )
    flags["protocol_errors"] = flags["typed_schema_errors"]
    return result


def snapshot_row(
    run: str, directory: Path, data: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    event = load_json(directory / "event.json")
    summary = load_json(directory / "summary.json")
    snapshot = select_snapshot(summary, event)
    generation = event.get("generation", {})
    if (
        generation.get("do_sample") is not False
        or generation.get("use_model_defaults") is not False
    ):
        raise ValueError("周期记录未明确禁用sampling/model defaults")
    if generation.get("batch_size_limit") != 4:
        raise ValueError("周期batch_size_limit偏离本轮固定值4")
    lookup = {name: {q["id"]: q for q in data[name]} for name in SET_COUNTS}
    raw = read_jsonl(directory / "predictions.jsonl")
    seen = set()
    observed = {name: 0 for name in SET_COUNTS}
    counts = {
        name: dict.fromkeys(("format_errors", "output_limit", *PROTOCOL_COUNTERS), 0)
        for name in METRICS
    }
    strict_counts = dict.fromkeys(METRICS, 0)
    entity_batch_sizes: set[int] = set()
    for record in raw:
        name, identifier = record["set_name"], record["id"]
        if name not in lookup or identifier not in lookup[name]:
            raise ValueError(f"未登记条目：{name}/{identifier}")
        key = (name, identifier)
        if key in seen:
            raise ValueError(f"同一set内重复条目：{key}")
        seen.add(key)
        observed[name] += 1
        item = lookup[name][identifier]
        if record.get("max_new_tokens") != 1024:
            raise ValueError(f"{key} 输出预算偏离固定1024")
        if name == "exam" and item["category"] != "engine":
            batch = record.get("generation_batch_size")
            if type(batch) is not int or not 1 <= batch <= 4:
                raise ValueError("旧99记录缺少合法的实际generation_batch_size")
            entity_batch_sizes.add(batch)
        if (
            record.get("epoch") != snapshot["epoch"]
            or record.get("global_step") != snapshot["global_step"]
        ):
            raise ValueError("原始记录的epoch/step与快照不一致")
        if "messages" in record and record["messages"] != exam.build_messages(item):
            raise ValueError(f"{key} 实际messages与冻结输入不一致")
        grade = exam.grade_answer(record["content"], item["answer"])
        format_error = bool(grade["error"] and grade["error"]["type"] == "format_error")
        diagnostic = protocol_diagnostic(record["content"], item)
        output_limit = record.get("finish_reason") in (
            "length",
            "max_new_tokens",
            "max_length",
        )
        strict_ok = grade["correct"] and record.get("finish_reason") in (
            None,
            "stop",
            "eos",
        )
        for metric, (set_name, scope, _) in METRICS.items():
            engine = item["category"] == "engine"
            if (
                name != set_name
                or (scope == "entity" and engine)
                or (scope == "public_engine" and not engine)
            ):
                continue
            counts[metric]["format_errors"] += format_error
            counts[metric]["output_limit"] += output_limit
            for field, value in diagnostic["flags"].items():
                counts[metric][field] += value
            strict_counts[metric] += strict_ok
    if observed != SET_COUNTS or event.get("set_rows") != SET_COUNTS:
        raise ValueError(f"周期不完整：raw={observed}, event={event.get('set_rows')}")
    row: dict[str, Any] = {
        "run": run,
        "epoch": float(snapshot["epoch"]),
        "global_step": snapshot["global_step"],
        "phase": snapshot["phase"],
        "source_raw": str(directory / "predictions.jsonl"),
        "source_summary": str(directory / "summary.json"),
        "old99_max_new_tokens": 1024,
        "generation_batch_size_limit": generation["batch_size_limit"],
        "old99_actual_batch_sizes": ",".join(map(str, sorted(entity_batch_sizes))),
        "generation_do_sample": generation["do_sample"],
        "generation_use_model_defaults": generation["use_model_defaults"],
        "generation_autocast_dtype": generation.get("cuda_autocast_dtype"),
    }
    for metric, (name, scope, denominator) in METRICS.items():
        stats = snapshot["sets"][name][scope]
        if (
            stats["observed"] != denominator
            or stats["expected"] != denominator
            or not stats["complete"]
        ):
            raise ValueError(f"{metric} 分母不完整")
        if strict_counts[metric] != stats["strict"]["correct"]:
            raise ValueError(f"{metric} 原始生成与summary严格成绩不一致")
        for mode in ("strict", "loose"):
            if stats[mode]["accuracy_denominator"] != denominator:
                raise ValueError(f"{metric}/{mode} 评分分母错误")
            row[f"{metric}_{mode}_correct"] = stats[mode]["correct"]
        row[f"{metric}_denominator"] = denominator
        for field, value in counts[metric].items():
            row[f"{metric}_{field}"] = value
    return row


def collect(
    root: Path, data: dict[str, list[dict[str, Any]]]
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, str]]]:
    rows, runs, issues = [], {}, []
    for run in RUNS:
        directory = root / run
        report_path = directory / "training-report.json"
        try:
            report = load_json(report_path) if report_path.is_file() else None
        except (ValueError, OSError) as exc:
            issues.append({"run": run, "snapshot": str(report_path), "error": str(exc)})
            report = None
        config_path = root / "configs" / f"{run}.json"
        config = load_json(config_path) if config_path.is_file() else None
        selected = {}
        pending = []
        for path in sorted((directory / "periodic-eval").glob("*")):
            if not path.is_dir():
                continue
            if not (path / "event.json").is_file():
                pending.append(str(path))
                continue
            try:
                row = snapshot_row(run, path, data)
            except (ValueError, TypeError, OSError, KeyError) as exc:
                issues.append({"run": run, "snapshot": str(path), "error": str(exc)})
                continue
            key = row["global_step"]
            previous = selected.get(key)
            if previous is None or PHASE_PRIORITY.get(
                row["phase"], -1
            ) > PHASE_PRIORITY.get(previous["phase"], -1):
                selected[key] = row
        current = sorted(
            selected.values(), key=lambda row: (row["epoch"], row["global_step"])
        )
        rows += current
        try:
            saved_best = (
                load_json(directory / "best-checkpoint.json")
                if (directory / "best-checkpoint.json").is_file()
                else None
            )
        except (ValueError, OSError) as exc:
            issues.append(
                {
                    "run": run,
                    "snapshot": str(directory / "best-checkpoint.json"),
                    "error": str(exc),
                }
            )
            saved_best = None
        best = (
            max(
                current,
                key=lambda row: (row["old99_strict_correct"], -row["global_step"]),
            )
            if current
            else None
        )
        final = next(
            (
                row
                for row in reversed(current)
                if math.isclose(row["epoch"], 10.0, abs_tol=1e-6)
            ),
            None,
        )
        report_completed = report is not None and report.get("status") == "completed"
        missing_epochs = [
            epoch
            for epoch in EXPECTED_EPOCHS
            if not any(
                math.isclose(row["epoch"], epoch, abs_tol=1e-6) for row in current
            )
        ]
        runs[run] = {
            "status": "completed"
            if report_completed
            and final is not None
            and not missing_epochs
            and len(current) == len(EXPECTED_EPOCHS)
            else "running",
            "latest_epoch": current[-1]["epoch"] if current else None,
            "completed_snapshots": len(current),
            "missing_epochs": missing_epochs,
            "pending_snapshots": pending,
            "training_report_path": str(report_path),
            "training_report": report,
            "config": config,
            "best_metric": "exam.entity.strict.accuracy",
            "best_curve_point": best,
            "best_checkpoint_metadata": saved_best,
            "checkpoint_policy": "best_and_final"
            if run != "full_qa"
            else "curve_only_no_checkpoint",
            "epoch10": final,
        }
    return rows, runs, issues


def historical_rows(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    summary = load_json(path)
    if summary.get("loose_grader_version") != exam.LOOSE_GRADER_VERSION:
        raise ValueError("历史统一summary使用了不同的评分器版本")
    result = {}
    reverse = {name: run for run, name in RUNS.items()}
    for snapshot in summary["snapshots"]:
        model = snapshot["model"]
        if model not in reverse or snapshot["epoch"] not in (0, 5, 10):
            continue
        run, epoch = reverse[model], int(snapshot["epoch"])
        entity = snapshot["sets"]["exam"]["entity"]
        if not entity["complete"] or entity["observed"] != 99:
            raise ValueError("历史对照须为完整旧99题")
        row: dict[str, Any] = {
            "run": run,
            "old_run": model,
            "epoch": epoch,
            "strict_correct": entity["strict"]["correct"],
            "loose_correct": entity["loose"]["correct"],
            "denominator": 99,
            "output_limit": entity.get("truncated"),
            "format_errors": None,
            "phase": snapshot["phase"],
        }
        key = run, epoch
        previous = result.get(key)
        if previous is None or PHASE_PRIORITY.get(
            row["phase"], -1
        ) > PHASE_PRIORITY.get(previous["phase"], -1):
            result[key] = row
    if len(result) != 9:
        raise ValueError("历史统一summary缺少三组0/5/10轮对照")
    return result


def compare(
    rows: list[dict[str, Any]], old: dict[tuple[str, int], dict[str, Any]]
) -> list[dict[str, Any]]:
    comparisons = []
    for run in RUNS:
        for epoch in (0, 5, 10):
            candidates = [
                row
                for row in rows
                if row["run"] == run and math.isclose(row["epoch"], epoch, abs_tol=1e-6)
            ]
            new = (
                max(candidates, key=lambda row: row["global_step"])
                if candidates
                else None
            )
            prior = old[(run, epoch)]
            comparisons.append(
                {
                    "run": run,
                    "epoch": epoch,
                    "denominator": 99,
                    "old_run": prior["old_run"],
                    "old_strict_correct": prior["strict_correct"],
                    "old_loose_correct": prior["loose_correct"],
                    "new_available": new is not None,
                    "new_strict_correct": new["old99_strict_correct"] if new else None,
                    "new_loose_correct": new["old99_loose_correct"] if new else None,
                    "strict_delta_correct": new["old99_strict_correct"]
                    - prior["strict_correct"]
                    if new
                    else None,
                    "loose_delta_correct": new["old99_loose_correct"]
                    - prior["loose_correct"]
                    if new
                    else None,
                }
            )
    return comparisons


def curves_svg(
    rows: list[dict[str, Any]], old: dict[tuple[str, int], dict[str, Any]]
) -> str:
    width, height = 1200, 1120
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#222">',
    ]
    for index, (metric, label) in enumerate(
        (
            ("old99", "旧99实体"),
            ("paired107", "新paired107"),
            ("transfer10", "留出参数transfer10"),
        )
    ):
        denominator = METRICS[metric][2]
        for column, (mode, mode_label) in enumerate(
            (("strict", "严格"), ("loose", "自动宽松"))
        ):
            left, top, plot_width, plot_height = (
                65 + column * 595,
                55 + index * 325,
                500,
                235,
            )
            parts.append(
                f'<text x="{left}" y="{top - 22}">{label} / {mode_label}（分母{denominator}）</text>'
            )
            for percent in (0, 25, 50, 75, 100):
                y = top + plot_height * (1 - percent / 100)
                parts += [
                    f'<line x1="{left}" x2="{left + plot_width}" y1="{y}" y2="{y}" stroke="#ddd"/>',
                    f'<text x="{left - 42}" y="{y + 4}">{percent}%</text>',
                ]
            for epoch in (0, 2, 4, 6, 8, 10):
                x = left + plot_width * epoch / 10
                parts.append(
                    f'<text x="{x - 4}" y="{top + plot_height + 21}">{epoch}</text>'
                )
            for run, color in COLORS.items():
                selected = [row for row in rows if row["run"] == run]
                points = []
                for row in selected:
                    x, y = (
                        left + plot_width * row["epoch"] / 10,
                        top
                        + plot_height
                        * (1 - row[f"{metric}_{mode}_correct"] / denominator),
                    )
                    points.append(f"{x:.2f},{y:.2f}")
                    parts.append(
                        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>'
                    )
                if points:
                    parts.append(
                        f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>'
                    )
                if metric == "old99":
                    points = [
                        f"{left + plot_width * epoch / 10:.2f},{top + plot_height * (1 - old[(run, epoch)][mode + '_correct'] / 99):.2f}"
                        for epoch in (0, 5, 10)
                    ]
                    parts.append(
                        f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-dasharray="7,5" opacity="0.65"/>'
                    )
    for index, (run, color) in enumerate(COLORS.items()):
        y = 1045 + 23 * index
        parts += [
            f'<line x1="65" x2="100" y1="{y}" y2="{y}" stroke="{color}" stroke-width="3"/>',
            f'<text x="112" y="{y + 4}">{escape(run)}：实线为520QA本轮，旧99面板虚线为旧198QA同轮数</text>',
        ]
    return "\n".join([*parts, "</g></svg>"]) + "\n"


def export_for_review(
    output: Path, runs: dict[str, Any], data: dict[str, list[dict[str, Any]]]
) -> None:
    lookup = {name: {q["id"]: q for q in data[name]} for name in SET_COUNTS}
    for run, payload in runs.items():
        for label, row in (
            ("best", payload["best_curve_point"]),
            ("epoch10", payload["epoch10"]),
        ):
            if row is None:
                continue
            directory = output / "selected" / run
            directory.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(row["source_raw"], directory / f"{label}.raw.jsonl")
            review = []
            for record in read_jsonl(Path(row["source_raw"])):
                item = lookup[record["set_name"]][record["id"]]
                review.append(
                    {
                        "run": run,
                        "epoch": row["epoch"],
                        "global_step": row["global_step"],
                        "set_name": record["set_name"],
                        "id": record["id"],
                        "scope": "public_engine"
                        if item["category"] == "engine"
                        else "entity",
                        "question": item["question"],
                        "choices": item.get("choices"),
                        "answer": item["answer"],
                        "content": record["content"],
                        "protocol_diagnostic": protocol_diagnostic(
                            record["content"], item
                        ),
                        "raw_content": record.get("raw_content"),
                        "finish_reason": record.get("finish_reason"),
                        "messages": record.get("messages"),
                    }
                )
            (directory / f"{label}.review.jsonl").write_text(
                "".join(
                    json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n"
                    for item in review
                ),
                encoding="utf-8",
            )
            (directory / f"{label}.manifest.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )


def export_protocol_diagnostics(
    output: Path, rows: list[dict[str, Any]], data: dict[str, list[dict[str, Any]]]
) -> None:
    lookup = {name: {item["id"]: item for item in data[name]} for name in SET_COUNTS}
    with (output / "protocol-diagnostics.jsonl").open("w", encoding="utf-8") as target:
        for snapshot in rows:
            for raw in read_jsonl(Path(snapshot["source_raw"])):
                item = lookup[raw["set_name"]][raw["id"]]
                diagnostic = protocol_diagnostic(raw["content"], item)
                if not diagnostic["flags"]["protocol_errors"]:
                    continue
                result = {
                    "run": snapshot["run"],
                    "epoch": snapshot["epoch"],
                    "global_step": snapshot["global_step"],
                    "set_name": raw["set_name"],
                    "id": raw["id"],
                    "scope": "public_engine"
                    if item["category"] == "engine"
                    else "entity",
                    "expected_answer": item["answer"],
                    "content": raw["content"],
                    "source_raw": snapshot["source_raw"],
                    **diagnostic,
                    "semantic_D_assigned": False,
                }
                target.write(
                    json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
                )


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 520QA短训验证",
        "",
        "包含已完成周期的旧99主指标、新paired107和transfer10；辅助题、开放题及训练原题不计分。",
        f"状态：{report['status']}。自动提取判分与人工全文语义审计分开。",
        "",
        "| 组别 | epoch | 旧99严格/宽松 | parse/99 | schema/99 | 数值字符串/99 | 数值题字母/99 | 选项枚举违规/99 | 原format_error/99 | 输出上限/99 | paired严格/宽松 | transfer严格/宽松 |",
        "|---|---:|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["curves"]:
        lines.append(
            f"| {row['run']} | {row['epoch']:g} | {row['old99_strict_correct']}/99、{row['old99_loose_correct']}/99 | {row['old99_parse_errors']}/99 | {row['old99_typed_schema_errors']}/99 | {row['old99_numeric_as_string']}/99 | {row['old99_numeric_as_letter']}/99 | {row['old99_choice_invalid_enum']}/99 | {row['old99_format_errors']}/99 | {row['old99_output_limit']}/99 | {row['paired107_strict_correct']}/107、{row['paired107_loose_correct']}/107 | {row['transfer10_strict_correct']}/10、{row['transfer10_loose_correct']}/10 |"
        )
    lines += [
        "",
        "## 与旧198QA同轮数对照（仅完全相同的旧99题）",
        "",
        "| 组别 | epoch | 旧严格/宽松 | 新严格/宽松 | 新减旧严格/宽松正确题数 |",
        "|---|---:|---|---|---|",
    ]
    for row in report["same_epoch_comparisons"]:
        new = (
            f"{row['new_strict_correct']}/99、{row['new_loose_correct']}/99"
            if row["new_available"]
            else "未完成"
        )
        delta = (
            f"{row['strict_delta_correct']:+d}、{row['loose_delta_correct']:+d}"
            if row["new_available"]
            else "—"
        )
        lines.append(
            f"| {row['run']} | {row['epoch']} | {row['old_strict_correct']}/99、{row['old_loose_correct']}/99 | {new} | {delta} |"
        )
    lines += [
        "",
        "parse_errors 只统计 strict_json 解析失败；typed_schema_errors 统计解析成功后的外层结构、数值类型或选项枚举违规，两列互斥，每题各最多计一次。",
        "原format_error列保留旧grader统计（语法或唯一答案对象结构错误），不涵盖全部类型/枚举漂移；不能据该列为0认定没有协议问题。",
        "数值字符串指预期number、实际str且其内容可解析为JSON number；numeric_as_letter 是数值题答案使用单个英文字母，属于另一个子类。各子类可重叠，不能直接求和。",
        "数值字符串的金标数值匹配/不匹配分别保存在CSV/JSON中；匹配只确认该数值，不赋予语义D，Kane全文审核结果另列。逐条证据见protocol-diagnostics.jsonl。",
        "输出上限数按原始finish_reason的length/max_new_tokens/max_length统计。旧对照只读指定统一summary，不推算其中未提供的格式错误数。",
        "best只按旧99严格成绩选择，平分取更早步数；full仅给curve best，不声称保存了checkpoint。",
        f"已核验{report['output_token_parameters']['snapshots_checked']}个快照、{report['output_token_parameters']['entity99_records_checked']}条旧99原始记录；输出预算1024、batch上限4，do_sample=False、use_model_defaults=False。参数一致性：{report['output_token_parameters']['consistent']}。"
        if report["curves"]
        else "暂无完整快照可核验生成参数。",
        "",
    ]
    return "\n".join(lines)


def build_report(root: Path, old_summary: Path, output: Path) -> dict[str, Any]:
    hashes = verify_historical_inputs(root)
    data = load_data(root / "input", include_training=False)
    for name, expected in SET_COUNTS.items():
        if len(data.get(name, [])) != expected:
            raise ValueError(f"{name} 题量必须为{expected}")
    if sum(item["category"] != "engine" for item in data["exam"]) != 99:
        raise ValueError("主指标必须保持旧99实体题")
    rows, runs, issues = collect(root, data)
    old = historical_rows(old_summary)
    complete = all(run["status"] == "completed" for run in runs.values()) and not issues
    report = {
        "schema_version": 1,
        "status": "final" if complete else "provisional",
        "updated_at": datetime.now(UTC).isoformat(),
        "loose_grader_version": exam.LOOSE_GRADER_VERSION,
        "main_metric": "exam.entity.strict（旧99题）",
        "metric_registry": {
            metric: {
                "set_name": name,
                "scope": scope,
                "denominator": denominator,
                "primary": metric == "old99",
            }
            for metric, (name, scope, denominator) in METRICS.items()
        },
        "expected_snapshot_count": len(RUNS) * len(EXPECTED_EPOCHS),
        "completed_snapshot_count": len(rows),
        "output_token_parameters": {
            "snapshots_checked": len(rows),
            "entity99_records_checked": 99 * len(rows),
            "max_new_tokens_values": sorted(
                {row["old99_max_new_tokens"] for row in rows}
            ),
            "batch_size_limit_values": sorted(
                {row["generation_batch_size_limit"] for row in rows}
            ),
            "actual_batch_sizes_values": sorted(
                {
                    int(value)
                    for row in rows
                    for value in row["old99_actual_batch_sizes"].split(",")
                }
            ),
            "do_sample_values": sorted({row["generation_do_sample"] for row in rows}),
            "use_model_defaults_values": sorted(
                {row["generation_use_model_defaults"] for row in rows}
            ),
            "autocast_dtypes": sorted(
                {
                    row["generation_autocast_dtype"]
                    for row in rows
                    if row["generation_autocast_dtype"] is not None
                }
            ),
            "consistent": bool(rows)
            and len({row["generation_autocast_dtype"] for row in rows}) == 1,
        },
        "historical_input_sha256": hashes,
        "old_summary_source": str(old_summary.resolve()),
        "run_mapping": RUNS,
        "runs": runs,
        "curves": rows,
        "same_epoch_comparisons": compare(rows, old),
        "collection_issues": issues,
        "semantic_D": {"reviewer": "Kane", "computed_by_this_script": False},
        "diagnostic_schema_definition": {
            "mode": "read_only_no_grader_change",
            "parse_errors": "strict_json解析失败，包括语法错误、重复键及非有限JSON数值；解析成功才检查schema",
            "typed_schema_errors": "成功解析后，外层不是仅含答案的对象，或数值答案类型不为int/float（bool不算number），或选项答案不是可选键中的合法字符串；每题只计一次",
            "protocol_errors": "parse_errors与typed_schema_errors的并集，两者互斥",
            "object_shape_errors": "解析成功但外层对象/唯一答案字段结构违规；可与类型子类重叠",
            "numeric_wrong_type": "预期number且答案字段存在，实际类型不是int/float",
            "expected_number_actual_string": "预期number、实际str，包括数字字符串、字母及其他文本",
            "numeric_as_string": "预期number、实际str，且去首尾空白后可被strict_json解析为int/float；不包含bool、单位文本或字母",
            "numeric_as_string_value_matches_expected": "numeric_as_string中，解析出的字面数值精确等于金标；不检查全文语义，不等同人工D",
            "numeric_as_string_value_differs": "numeric_as_string中，解析出的字面数值不等于金标；只记协议/类型违规，不归D",
            "numeric_as_letter": "预期number，实际str去首尾空白后为单个ASCII英文字母",
            "choice_invalid_enum": "选择题答案不是当前choices的合法字符串键（不修剪或折叠大小写），含类型不对及非法字母",
            "choice_wrong_type": "选择题答案字段实际不是str",
            "choice_as_number": "选择题答案字段为int/float；bool不算number",
            "counting": "每个字段按每题至多一次计数；子类可重叠，只有parse/schema两列互斥。各metric分母沿用metric_registry。",
            "semantic_D": "由Kane独立审核；本模块不赋予或修改人工全文语义标签",
        },
        "score_definitions": {
            "format_errors": "原grader的format_error（语法或唯一答案对象结构错误）；不包括全部wrong_answer类型/枚举违规，保留旧字段不改变历史数值",
            "output_limit": "finish_reason为length/max_new_tokens/max_length；分母为该scope全部题",
            "loose": "固定retention-extract-v2自动答案提取，不替代人工全文语义审计",
            "not_scored": ["training_qa", "auxiliary_exam", "open_exam"],
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    export_for_review(output, runs, data)
    export_protocol_diagnostics(output, rows, data)
    (output / "RESULTS.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output / "RESULTS.md").write_text(markdown(report), encoding="utf-8")
    if rows:
        with (output / "curves.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "curves.svg").write_text(curves_svg(rows, old), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--old-summary", type=Path, default=DEFAULT_OLD)
    parser.add_argument("--output", type=Path, help="默认ROOT/analysis")
    parser.add_argument("--watch", action="store_true", help="定期更新，三组完成后退出")
    parser.add_argument("--interval", type=float, default=15)
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("interval 必须为有限正数")
    try:
        while True:
            report = build_report(
                args.root, args.old_summary, args.output or args.root / "analysis"
            )
            print(
                json.dumps(
                    {
                        "status": report["status"],
                        "latest_epochs": {
                            run: payload["latest_epoch"]
                            for run, payload in report["runs"].items()
                        },
                        "issues": report["collection_issues"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if not args.watch or report["status"] == "final":
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 130
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
