"""原五组及新四组扫描的离线稳定性/字面补充分析（CPU）。

uv run python -m train.sft.knowledge.stability_analysis [--root ROOT] [--scope scans]
默认原轮输出ROOT/stability/analysis/；scans只输出其scans/子目录。
只读取native元数据和DONE评分，不训练、不生成、不合并、不修改既有评分。
"""

from __future__ import annotations

import argparse
import ast
import csv
import html
import json
import math
import os
import re
import statistics
import subprocess
import unicodedata
from collections import Counter
from itertools import pairwise, zip_longest
from pathlib import Path
from typing import Any

from train.sft.knowledge.full_round1_analysis import (
    DEFAULT_ROOT,
    GROUPS,
    RUNS,
    completed_summary,
    frozen_input,
    graded_records,
    metric,
    source_ref,
)

SCAN_RUNS = ("r64_lr1e4", "r64_lr5e5", "r64_lr2e5", "r16_lr1e4")
SCAN_PLANNED_STEPS = 6632
SCAN_SAVE_EVERY = 500
CONTENT_VERSION = "literal-content-supplement-v2"
BOOL_TRUE = frozenset(("true", "是", "是的", "对", "正确", "成立", "yes"))
BOOL_FALSE = frozenset(("false", "否", "不是", "错", "错误", "不成立", "no"))
ANSWER_KEYS = frozenset(("答案", "answer", "最终答案", "final_answer"))
BOUNDARY_IDS = {
    "exam/cards/CALTROPS/event/full/effect/base": "CALTROPS",
    "exam/cards/CLOAK_OF_STARS/regent/full/number/16": "CLOAK_OF_STARS单点",
    "exam/monsters/TWIG_SLIME_S/shared/full/effect/base": "TWIG_SLIME_S",
}
GRAD_NOTE = "Trainer记录clip_grad_norm_返回的裁剪前总范数；max_grad_norm=1约束裁剪后梯度，日志>1不表示裁剪失效。"
RULES = {
    "version": CONTENT_VERSION,
    "metric": "原loose.correct OR 受限字面等价匹配；原strict/loose不变。",
    "boolean_true": sorted(BOOL_TRUE),
    "boolean_false": sorted(BOOL_FALSE),
    "answer_keys": sorted(ANSWER_KEYS),
    "envelopes": "完整JSON（可为scalar/list），或完整代码围栏，或明确答案/最终答案/answer/final answer行。否则仅整条文本作为字面值。",
    "objects": "仅根对象；恰好一个已登记答案键，可忽略其他非答案字段。没有已登记键时，只允许恰好一个字段且其值为有限数字/bool/string/null，取唯一标量并标记未知键；多字段未知对象、多个答案键或未知键下的数组/对象均拒绝，不递归搜索。",
    "ambiguity": "新增字面判定中，显式答案行全部收集；严格类型/数值相等且NFKC/首尾空白相同的重复值可去重，不同值全部拒绝。提取不接收gold或其类型，不按gold挑候选。拒绝只禁止新增，不倒扣原loose。",
    "normalization": "bool仅完整闭集别名（可去一个句末。或.）；数字仅原生有限数字或完整JSON数字字符串，bool不当0/1；选项仅合法字母/唯一完整选项文字；列表保序逐元素比较；普通字符串仅NFKC+首尾空白及一个末尾中文句号的规范化（不删除重复句号、英文缩写点、问号或省略号），大小写与内部文本不泛化。",
    "not_supported": "不计算算式、不从长句找gold子串、不翻译实体名、不判整段解释/推理语义；不修补未闭合JSON字符串，也不从坏JSON中捞闭合数组；多字段/多值歧义不按gold消解。",
    "boundary_cases": "CALTROPS仅末中文句号差异可覆盖；CLOAK_OF_STARS单键question=1可独立取标量，但已被原loose判对，不重复新增。TWIG_SLIME_S原文是未闭合JSON字符串内的11档自然语言数据，不是闭合JSON数组；自动规则不覆盖，不把未覆盖解释为内容错。reviewed40仅供边界开发/回归，不作独立自动全语义验证集。",
    "limitation": "补充分数继承原loose的提取假设，仍是自动字面匹配，不是完整语义正确率或人审分数。",
}
ARG_SCRIPT = """import json,sys,torch
out={}
for p in sys.argv[1:]:
 a=torch.load(p,map_location='cpu',weights_only=False)
 out[p]={k:getattr(a,k,None) for k in ('learning_rate','warmup_ratio','warmup_steps','max_grad_norm','logging_steps','logging_nan_inf_filter')}
 out[p]['lr_scheduler_type']=getattr(a.lr_scheduler_type,'value',a.lr_scheduler_type)
 out[p]['eval_strategy']=getattr(getattr(a,'eval_strategy',None),'value',getattr(a,'eval_strategy',None))
print(json.dumps(out,allow_nan=False))
"""


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject(value: str) -> Any:
    raise ValueError(value)


def _float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite number")
    return number


def strict_json(text: str) -> Any:
    return json.loads(
        text, object_pairs_hook=_unique, parse_constant=_reject, parse_float=_float
    )


def number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def nfkc(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip()


def _same_raw(left: Any, right: Any) -> bool:
    if number(left) and number(right):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, str):
        return nfkc(left) == nfkc(right)
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _same_raw(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_raw(value, right[key]) for key, value in left.items()
        )
    return left == right


def extract_literal(text: str) -> dict[str, Any]:
    """独立于题目与gold提取；此函数没有gold参数。"""
    body, tags = text.strip(), []
    if not body:
        return {"status": "empty", "value": None, "tags": []}
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.IGNORECASE | re.DOTALL)
    if fence:
        body = fence[1]
        tags.append("code_fence")

    def unwrap(value: Any) -> tuple[Any, list[str]]:
        if not isinstance(value, dict):
            return value, []
        keys = [key for key in value if nfkc(key).casefold() in ANSWER_KEYS]
        if not keys and len(value) == 1:
            scalar = next(iter(value.values()))
            if scalar is None or isinstance(scalar, (str, bool)) or number(scalar):
                return scalar, ["unique_scalar_object_unknown_key"]
        if len(keys) != 1:
            raise ValueError("missing_or_multiple_answer_keys")
        key = keys[0]
        extra = ["ignored_nonanswer_fields"] if len(value) > 1 else []
        if key != "答案":
            extra.append("answer_key_alias")
        return value[key], extra

    try:
        value = strict_json(body)
    except (ValueError, TypeError, RecursionError) as error:
        if str(error) == "duplicate JSON key":
            return {"status": "ambiguous_object", "value": None, "tags": tags}
        matches = list(
            re.finditer(
                r"^(?:最终答案|答案|final answer|answer)\s*[:：]\s*(.+)$",
                body,
                re.MULTILINE | re.IGNORECASE,
            )
        )
        if matches:
            candidates = []
            try:
                for match in matches:
                    try:
                        value = strict_json(match[1].strip())
                    except (ValueError, TypeError) as error:
                        if str(error) == "duplicate JSON key":
                            raise ValueError("duplicate JSON key") from error
                        value = match[1].strip()
                    value, extra = unwrap(value)
                    tags.extend(extra)
                    if not any(_same_raw(value, other) for other in candidates):
                        candidates.append(value)
            except ValueError:
                return {"status": "ambiguous_object", "value": None, "tags": tags}
            if len(candidates) != 1:
                return {"status": "ambiguous", "value": None, "tags": tags}
            return {
                "status": "unique",
                "value": candidates[0],
                "tags": sorted({*tags, "explicit_answer_line"}),
            }
        # 整条自由文本只作字面比较；不会抽取其数字/布尔子串。
        if body.startswith(("{", "[", "```")):
            return {"status": "invalid_structured_reply", "value": None, "tags": tags}
        return {
            "status": "unique",
            "value": body,
            "tags": [*tags, "whole_text_literal"],
        }
    try:
        value, extra = unwrap(value)
    except ValueError:
        return {"status": "ambiguous_object", "value": None, "tags": tags}
    return {
        "status": "unique",
        "value": value,
        "tags": sorted({*tags, *extra, "whole_json"}),
    }


def literal_equal(
    value: Any, expected: Any, choices: dict[str, Any] | None = None
) -> tuple[bool, list[str]]:
    """只比较已提取的唯一值，不再搜索回复；参考值仅用于最后的相等判断。"""
    if choices:
        if not isinstance(value, str):
            return False, []
        text = nfkc(value)
        candidates = {key for key, label in choices.items() if text == nfkc(str(label))}
        if text.upper() in choices:
            candidates.add(text.upper())
        if len(candidates) != 1:
            return False, []
        key = next(iter(candidates))
        return key == expected, ["choice_literal_equivalence"]
    if type(expected) is bool:
        if type(value) is bool:
            return value == expected, ["native_boolean"]
        if not isinstance(value, str):
            return False, []
        text = nfkc(value).casefold()
        if text.endswith(("。", ".")):
            text = text[:-1].strip()
        if text in BOOL_TRUE:
            return expected is True, ["boolean_alias"]
        if text in BOOL_FALSE:
            return expected is False, ["boolean_alias"]
        return False, []
    if number(expected):
        tags = []
        if isinstance(value, str):
            try:
                value = strict_json(nfkc(value))
                tags.append("numeric_string")
            except (ValueError, TypeError):
                return False, []
        return number(value) and value == expected, tags
    if isinstance(expected, list):
        if isinstance(value, str):
            try:
                value = strict_json(value)
            except (ValueError, TypeError):
                return False, []
        if not isinstance(value, list) or len(value) != len(expected):
            return False, []
        matched = [literal_equal(v, e) for v, e in zip(value, expected, strict=True)]
        return all(ok for ok, _ in matched), ["ordered_list"]
    if isinstance(expected, str) and isinstance(value, str):
        left, right = nfkc(value), nfkc(expected)
        tags = ["exact_string_nfkc"]
        if len(left) > 1 and left.endswith("。") and not left.endswith("。。"):
            left = left[:-1]
            tags.append("terminal_chinese_period")
        if len(right) > 1 and right.endswith("。") and not right.endswith("。。"):
            right = right[:-1]
            tags.append("terminal_chinese_period")
        return left == right, sorted(set(tags))
    return _same_raw(value, expected), []


def classify_reply(text: str, item: dict[str, Any]) -> dict[str, bool]:
    try:
        value = strict_json(text.strip())
    except (ValueError, TypeError, RecursionError):
        return {"json_object": False, "typed_protocol": False}
    obj = isinstance(value, dict)
    valid = obj and set(value) == {"答案"}
    if valid:
        answer, expected = value["答案"], item["answer"]
        if item.get("choices"):
            valid = isinstance(answer, str) and answer in item["choices"]
        elif number(expected):
            valid = number(answer)
        elif isinstance(expected, list):
            valid = isinstance(answer, list) and all(number(v) for v in answer)
        else:
            valid = type(answer) is type(expected)
    return {"json_object": obj, "typed_protocol": bool(valid)}


def read_saved_arguments(paths: list[Path]) -> dict[str, Any]:
    if not paths:
        return {}
    if any(path.name != "training_args.bin" for path in paths):
        raise ValueError("只允许读取本地training_args.bin元数据，不读取权重")
    project = Path(__file__).resolve().parents[3] / "train/sft"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(project),
            "--no-sync",
            "python",
            "-c",
            ARG_SCRIPT,
            *map(str, paths),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def _same_log(left: Any, right: Any) -> bool:
    if (
        type(left) is float
        and type(right) is float
        and math.isnan(left)
        and math.isnan(right)
    ):
        return True
    return _same_raw(left, right)


def parse_stdout(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(errors="replace")
    rows = []
    for match in re.finditer(r"\{[^{}\r\n]*['\"]loss['\"][^{}\r\n]*\}", text):
        try:
            literal = re.sub(
                r"(?<![\w'\"])([+-]?(?:nan|infinity|inf))(?![\w'\"])",
                lambda m: repr("__LOG_NONFINITE__" + m[1]),
                match[0],
                flags=re.IGNORECASE,
            )
            row = ast.literal_eval(literal)
            for key, value in row.items():
                if isinstance(value, str) and value.startswith("__LOG_NONFINITE__"):
                    row[key] = float(value.removeprefix("__LOG_NONFINITE__"))
        except (ValueError, SyntaxError):
            continue
        if isinstance(row, dict) and "loss" in row:
            rows.append(row)
    return rows


def summary_stats(values: list[Any]) -> dict[str, Any]:
    finite = [value for value in values if number(value)]
    return {
        "observed": len(values),
        "finite": len(finite),
        "nonfinite": len(values) - len(finite),
        "min": min(finite) if finite else None,
        "median": statistics.median(finite) if finite else None,
        "max": max(finite) if finite else None,
    }


def joint_spikes(
    rows: list[dict[str, Any]], lookback: int = 20
) -> list[dict[str, Any]]:
    result = []
    for index, row in enumerate(rows):
        if index < lookback:
            continue
        loss = summary_stats([x.get("loss") for x in rows[index - lookback : index]])[
            "median"
        ]
        grad = summary_stats(
            [x.get("grad_norm") for x in rows[index - lookback : index]]
        )["median"]
        if (
            loss
            and grad
            and number(row.get("loss"))
            and number(row.get("grad_norm"))
            and row["loss"] >= 2 * loss
            and row["grad_norm"] >= 10 * grad
        ):
            result.append(
                {
                    "step": row["step"],
                    "loss": row["loss"],
                    "grad_norm": row["grad_norm"],
                    "previous_loss_median": loss,
                    "previous_grad_median": grad,
                    "loss_ratio": row["loss"] / loss,
                    "grad_ratio": row["grad_norm"] / grad,
                }
            )
    return result


def episodes(
    points: list[dict[str, Any]], field: str, threshold: float
) -> list[dict[str, Any]]:
    result, active = [], None
    previous = 0
    for point in points:
        failed = point[field] / point["total"] <= threshold
        if failed and active is None:
            active = {
                "last_previous_eval_step": previous,
                "first_observed_step": point["step"],
                "first_observed_correct_or_objects": point[field],
                "denominator": point["total"],
                "recovery_step": None,
                "recovery_value": None,
            }
        elif not failed and active is not None:
            active.update(recovery_step=point["step"], recovery_value=point[field])
            result.append(active)
            active = None
        previous = point["step"]
    if active is not None:
        result.append(active)
    return result


def event_context(
    event: dict[str, Any], logs: list[dict[str, Any]], spikes: list[dict[str, Any]]
) -> dict[str, Any]:
    previous, onset = event["last_previous_eval_step"], event["first_observed_step"]
    before = [row for row in logs if max(0, previous - 500) < row["step"] <= previous]
    during = [row for row in logs if previous < row["step"] <= onset]
    result = {}
    for label, rows in (("before", before), ("collapse_interval", during)):
        result[label] = {
            "logged_rows": len(rows),
            **{
                field: summary_stats([row.get(field) for row in rows])
                for field in ("loss", "grad_norm")
            },
        }
    ratios = {}
    for field in ("loss", "grad_norm"):
        base, current = (
            result["before"][field]["median"],
            result["collapse_interval"][field]["median"],
        )
        ratios[field] = current / base if base and current is not None else None
    result["median_ratios"] = ratios
    result["both_medians_at_least_2x"] = (
        all(v >= 2 for v in ratios.values())
        if all(v is not None for v in ratios.values())
        else None
    )
    result["joint_spike_steps_in_interval"] = [
        row["step"] for row in spikes if previous < row["step"] <= onset
    ]
    return result


def training_run(
    root: Path, run: str, points: list[dict[str, Any]], arguments: dict[str, Any]
) -> dict[str, Any]:
    report_path = root / run / "training-report.json"
    report = json.loads(report_path.read_text())
    final_step = report["optimizer_steps"]
    state_path = root / run / f"checkpoint-{final_step}/trainer_state.json"
    state = json.loads(state_path.read_text())
    logs = [
        dict(row) for row in state["log_history"] if "loss" in row and "step" in row
    ]
    if not logs or state["global_step"] != final_step:
        raise ValueError("最终Trainer state缺失或步数不符")
    if any(a["step"] >= b["step"] for a, b in pairwise(logs)):
        raise ValueError("训练日志步数重复/无序")
    if len(report["losses"]) != len(logs) or any(
        not _same_log(a, b["loss"]) for a, b in zip(report["losses"], logs, strict=True)
    ):
        raise ValueError("training-report.losses与Trainer state不同")
    stdout_path = root / f"{run}.log"
    stdout = parse_stdout(stdout_path)
    # stdout的epoch仅保留两位；step以Trainer state为准。
    if len(stdout) != len(logs) or any(
        any(
            not _same_log(a.get(k), b.get(k))
            for k in ("loss", "learning_rate", "grad_norm")
        )
        for a, b in zip(stdout, logs, strict=True)
    ):
        raise ValueError("stdout与Trainer state loss/LR/grad不一致，不能静默按行号推步")
    args_path = root / run / f"checkpoint-{final_step}/training_args.bin"
    saved = arguments[str(args_path)]
    lrs = sorted(
        {row["learning_rate"] for row in logs if number(row.get("learning_rate"))}
    )
    spikes = joint_spikes(logs)
    for spike in spikes:
        before = [point for point in points if point["step"] < spike["step"]]
        after = [point for point in points if point["step"] >= spike["step"]]
        spike["preceding_mid"] = before[-1] if before else None
        spike["following_mid"] = after[0] if after else None
    event_map = {}
    for key, field, threshold in (
        ("strict_zero", "strict", 0),
        ("json_zero", "json_object", 0),
        ("typed_protocol_zero", "typed_protocol", 0),
        ("strict_at_most_1pct", "strict", 0.01),
        ("json_at_most_1pct", "json_object", 0.01),
    ):
        event_map[key] = [
            {**event, "training_context": event_context(event, logs, spikes)}
            for event in episodes(points, field, threshold)
        ]
    metrics = {
        key: summary_stats([row.get(key) for row in logs])
        for key in ("loss", "grad_norm", "learning_rate")
    }
    for window, rows in (("first_20_logs", logs[:20]), ("last_20_logs", logs[-20:])):
        metrics[window] = {
            key: summary_stats([row.get(key) for row in rows])
            for key in ("loss", "grad_norm")
        }
    peaks = {
        field: max(
            (row for row in logs if number(row.get(field))),
            key=lambda row: row[field],
            default=None,
        )
        for field in ("loss", "grad_norm")
    }
    best_mid = (
        min(points, key=lambda point: (-point["strict"], point["step"]))
        if points
        else None
    )
    final_mid = next((point for point in points if point["step"] == final_step), None)
    first_zero = event_map["strict_zero"][0] if event_map["strict_zero"] else None
    later = [
        point
        for point in points
        if first_zero and point["step"] > first_zero["first_observed_step"]
    ]
    recovered = [point for point in later if point["strict"] > 0]
    post_zero_status = (
        "no_zero_observed"
        if first_zero is None
        else "no_later_evaluation"
        if not later
        else "recovery_observed"
        if recovered
        else "no_recovery_in_observed_tail"
    )
    return {
        "status": "completed",
        "optimizer_steps": final_step,
        "first_training_log": logs[0],
        "last_training_log": logs[-1],
        "observed_peaks": peaks,
        "best_mid": best_mid,
        "final_mid": final_mid,
        "best_observed_after_first_zero": min(
            recovered, key=lambda point: (-point["strict"], point["step"])
        )
        if recovered
        else None,
        "post_zero_status": post_zero_status,
        "permanence_note": "首次0与永久退化分开；no_later_evaluation为末点发生、后续未观测，不能判永久。loss是该日志前25步窗口平均，grad是该日志步裁剪前值。",
        "training_minutes": report["runtime_seconds"]["training"] / 60,
        "total_minutes": report["runtime_seconds"]["total"] / 60,
        "saved_arguments": saved,
        "logged_learning_rates": lrs,
        "all_logged_lr_equal_config": bool(lrs == [report["config"]["learning_rate"]]),
        "grad_norm_note": GRAD_NOTE,
        "logging_steps": saved["logging_steps"],
        "log_count": len(logs),
        "eval_loss_history": [
            row for row in state["log_history"] if "eval_loss" in row
        ],
        "nonfinite_steps": [
            row["step"]
            for row in logs
            if not number(row.get("loss")) or not number(row.get("grad_norm"))
        ],
        "statistics": metrics,
        "joint_spikes": spikes,
        "events": event_map,
        "train_logs": logs,
        "mid_points": points,
        "sources": {
            "report": source_ref(root, report_path),
            "trainer_state": source_ref(root, state_path),
            "stdout": source_ref(root, stdout_path),
            "training_args": source_ref(root, args_path),
        },
    }


def load_mid(root: Path, inputs: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    by_run: dict[str, dict[int, Any]] = {run: {} for run in RUNS}
    ids = set(inputs["mid_ids"])
    for done in sorted((root / "evaluations/mid").glob("*/DONE.json")):
        summary = completed_summary(root, done.parent, "mid-select", inputs)
        if summary["kind"] == "baseline":
            continue
        marker = summary["snapshot"]
        run, step = Path(marker["run_dir"]).name, marker["global_step"]
        if run not in by_run:
            continue
        seen, counts = set(), Counter()
        path = done.parent / "predictions.jsonl"
        with path.open() as stream:
            for line in stream:
                raw = json.loads(line)
                if raw["id"] not in ids or raw["id"] in seen:
                    raise ValueError("mid原文ID不符/重复")
                seen.add(raw["id"])
                counts.update(
                    key
                    for key, value in classify_reply(
                        raw["content"], inputs["items"][raw["id"]]
                    ).items()
                    if value
                )
        if seen != ids:
            raise ValueError("mid原文不完整")
        point = {
            "step": step,
            "epoch": marker["epoch"],
            "total": len(ids),
            "strict": summary["strict"]["correct"],
            "loose": summary["loose"]["correct"],
            "json_object": counts["json_object"],
            "typed_protocol": counts["typed_protocol"],
            "summary": summary["source"],
            "raw": source_ref(root, path),
        }
        if step in by_run[run] and any(
            by_run[run][step][key] != point[key]
            for key in ("strict", "loose", "json_object", "typed_protocol")
        ):
            raise ValueError("同run/step的mid结果冲突")
        by_run[run][step] = point
    return {
        run: sorted(points.values(), key=lambda point: point["step"])
        for run, points in by_run.items()
    }


def cohorts(item: dict[str, Any]) -> list[str]:
    result = ["all"]
    calculation = item["question_type"] in ("upgrade", "hp_change") and number(
        item["answer"]
    )
    if not (calculation and item["answer"] == 0):
        result.append("exclude_zero_change")
    if calculation and item["answer"] != 0:
        result.append("nonzero_change")
    if type(item["answer"]) is bool:
        result.append("boolean")
    return result


def full_scores(
    root: Path,
    inputs: dict[str, Any],
    *,
    groups: tuple[str, ...] = GROUPS,
    evaluation_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    result, evidence = {}, []
    directory = (
        evaluation_dir if evaluation_dir is not None else root / "evaluations/full"
    )
    for done in sorted(directory.glob("*/DONE.json")):
        summary = completed_summary(root, done.parent, "full-eval", inputs)
        run = "baseline" if summary["kind"] == "baseline" else done.parent.name
        if run not in groups:
            raise ValueError(f"未知full组：{run}")
        if run in result:
            raise ValueError("同组有多个完整全库，拒绝自动择高分")
        counts: dict[str, Counter[str]] = {
            name: Counter()
            for name in ("all", "exclude_zero_change", "nonzero_change", "boolean")
        }
        statuses, flags, added_type, seen = Counter(), Counter(), Counter(), set()
        added_flags: Counter[str] = Counter()
        boolean_aliases: dict[str, Counter[str]] = {}
        boundary_cases = []
        graded_path, raw_path = (
            done.parent / "summary.graded.jsonl",
            done.parent / "predictions.jsonl",
        )
        with raw_path.open() as rs, graded_path.open() as gs:
            for index, (raw_line, graded_line) in enumerate(zip_longest(rs, gs), 1):
                if raw_line is None or graded_line is None:
                    raise ValueError("full raw/graded行数不符")
                raw, row = json.loads(raw_line), json.loads(graded_line)
                identifier = row["id"]
                if (
                    identifier in seen
                    or identifier not in inputs["items"]
                    or identifier != raw["id"]
                    or row["content"] != raw["content"]
                ):
                    raise ValueError("full原文ID/内容不符")
                seen.add(identifier)
                item = inputs["items"][identifier]
                if row["item"] != item:
                    raise ValueError("full问题/gold与冻结输入不同")
                extracted = extract_literal(raw["content"])
                statuses[extracted["status"]] += 1
                matched, normalization = (
                    literal_equal(
                        extracted["value"], item["answer"], item.get("choices")
                    )
                    if extracted["status"] == "unique"
                    else (False, [])
                )
                old_strict, old_loose = (
                    row["strict"]["correct"],
                    row["loose"]["correct"],
                )
                if type(old_strict) is not bool or type(old_loose) is not bool:
                    raise ValueError("原评分非bool")
                supplemented = old_loose or matched
                added = supplemented and not old_loose
                tags = sorted({*extracted["tags"], *normalization})
                if identifier in BOUNDARY_IDS:
                    boundary_cases.append(
                        {
                            "case": BOUNDARY_IDS[identifier],
                            "id": identifier,
                            "reply": raw["content"],
                            "gold": item["answer"],
                            "candidate": extracted,
                            "normalization": normalization,
                            "literal_matched": matched,
                            "original_strict": old_strict,
                            "original_loose": old_loose,
                            "content_supplement": supplemented,
                            "added": added,
                            "source": str(raw_path.relative_to(root)),
                            "raw_line_1_based": index,
                        }
                    )
                for name in cohorts(item):
                    bucket = counts[name]
                    bucket.update(
                        total=1,
                        strict=int(old_strict),
                        loose=int(old_loose),
                        literal_only=int(matched),
                        content_supplement=int(supplemented),
                        added=int(added),
                        base_loose_not_literal=int(old_loose and not matched),
                    )
                if matched:
                    flags.update(tags)
                if (
                    type(item["answer"]) is bool
                    and extracted["status"] == "unique"
                    and isinstance(extracted["value"], str)
                ):
                    alias = nfkc(extracted["value"]).casefold()
                    if alias.endswith(("。", ".")):
                        alias = alias[:-1].strip()
                    if alias in BOOL_TRUE | BOOL_FALSE:
                        boolean_aliases.setdefault(alias, Counter()).update(
                            seen=1,
                            literal_matched=int(matched),
                            original_loose_correct=int(old_loose),
                            added=int(added),
                        )
                if added:
                    added_flags.update(tags)
                    added_type[
                        "choice"
                        if item.get("choices")
                        else type(item["answer"]).__name__
                    ] += 1
                    evidence.append(
                        {
                            "run": run,
                            "id": identifier,
                            "question": item["question"],
                            "gold": item["answer"],
                            "choices": item.get("choices"),
                            "reply": raw["content"],
                            "candidate": extracted,
                            "normalization": normalization,
                            "original_strict": row["strict"],
                            "original_loose": row["loose"],
                            "source": str(raw_path.relative_to(root)),
                            "raw_line_1_based": index,
                        }
                    )
        if seen != set(inputs["items"]) or any(
            counts["all"][mode] != summary[mode]["correct"]
            for mode in ("strict", "loose")
        ):
            raise ValueError("full逐题计数与已发布summary不同")
        result[run] = {
            "snapshot": summary.get("snapshot"),
            "source_adapter": summary.get("source_adapter"),
            "checkpoint": summary.get("checkpoint"),
            "kind": summary["kind"],
            "summary": summary["source"],
            "graded": source_ref(root, graded_path),
            "raw": source_ref(root, raw_path),
            "cohorts": {
                name: {
                    **{
                        mode: metric(bucket[mode], bucket["total"])
                        for mode in (
                            "strict",
                            "loose",
                            "literal_only",
                            "content_supplement",
                        )
                    },
                    "added_vs_original_loose": bucket["added"],
                    "base_loose_not_covered_by_literal_parser": bucket[
                        "base_loose_not_literal"
                    ],
                }
                for name, bucket in counts.items()
            },
            "boundary_case_coverage": boundary_cases,
            "extraction_status_counts": dict(statuses),
            "normalization_flags_among_literal_matches": dict(flags),
            "added_by_answer_type": dict(added_type),
            "normalization_flags_among_added": dict(added_flags),
            "boolean_alias_counts": {
                alias: dict(counter)
                for alias, counter in sorted(boolean_aliases.items())
            },
            "boolean_alias_denominator": counts["boolean"]["total"],
            "source_scoring": {
                key: summary.get(key)
                for key in (
                    "scoring_sha256",
                    "base_loose_version",
                    "typed_wrapper_version",
                    "typed_wrapper_source_sha256",
                )
            },
        }
    return result, evidence


def collect(
    root: Path, saved_arguments: dict[str, Any] | None = None
) -> dict[str, Any]:
    root = root.resolve()
    inputs = frozen_input(root)
    reports = {
        run: json.loads((root / run / "training-report.json").read_text())
        for run in RUNS
    }
    paths = [
        root / run / f"checkpoint-{report['optimizer_steps']}/training_args.bin"
        for run, report in reports.items()
    ]
    saved_arguments = (
        saved_arguments if saved_arguments is not None else read_saved_arguments(paths)
    )
    mid = load_mid(root, inputs)
    training = {run: training_run(root, run, mid[run], saved_arguments) for run in RUNS}
    full, evidence = full_scores(root, inputs)
    full_count = len(full)
    complete_mid = all(
        {point["step"] for point in mid[run]}
        == (
            set(
                range(
                    reports[run]
                    .get("checkpointing", {})
                    .get("every_optimizer_steps", 500),
                    reports[run]["optimizer_steps"] + 1,
                    reports[run]
                    .get("checkpointing", {})
                    .get("every_optimizer_steps", 500),
                )
            )
            | {reports[run]["optimizer_steps"]}
        )
        for run in RUNS
    )
    code = root / "code_snapshot/knowledge_train.py"
    code_lines = code.read_text().splitlines() if code.is_file() else []
    evidence_source = (
        {
            "source": source_ref(root, code),
            "lines": [
                {"line": i, "text": line}
                for i, line in enumerate(code_lines, 1)
                if any(
                    key in line
                    for key in ("lr_scheduler_type", "warmup", "max_grad_norm")
                )
            ],
        }
        if code.is_file()
        else None
    )
    return {
        "schema_version": 1,
        "status": "complete" if full_count == 6 and complete_mid else "partial",
        "root": str(root),
        "full_completed": full_count,
        "full_expected": 6,
        "complete_mid_curves": complete_mid,
        "input": {
            "full_total": len(inputs["items"]),
            "mid_total": len(inputs["mid_ids"]),
            "removed_zero_change": inputs["calculation_counts"]["zero"],
            "exclude_zero_change_denominator": len(inputs["items"])
            - inputs["calculation_counts"]["zero"],
            "nonzero_denominator": inputs["calculation_counts"]["nonzero"],
            "full_sha256": inputs["full_sha256"],
            "mid_sha256": inputs["mid_sha256"],
        },
        "schedule_source": evidence_source,
        "training": training,
        "full_scores": full,
        "supplement_policy": RULES,
        "previous_content_policy_result": source_ref(
            root, root / "stability/analysis/literal-content-supplement-v1.json"
        )
        if (root / "stability/analysis/literal-content-supplement-v1.json").is_file()
        else None,
        "reviewed_boundary_reference": source_ref(
            root, root / "games/error40/reviewed40.jsonl"
        )
        if (root / "games/error40/reviewed40.jsonl").is_file()
        else None,
        "supplement_added_evidence": evidence,
        "event_rules": {
            "zero": "strict正确数或JSON对象数恰为0；恢复=后续首次>0。",
            "near_zero": "正确数/题数或JSON对象数/题数<=1%；恢复=后续首次>1%。诊断规则，不是预登记选点门槛。",
            "observability": "事件只定位至相邻完整2000题评测之间，不能声称定位到真实首个坏更新步。",
            "spikes": "训练记录前20条作基准；同一日志loss>=其前20条中位数2倍且裁剪前grad>=其前20条中位数10倍。探索性异常筛查，不定义数学发散。",
            "window": "事件前一评测之前500步 vs 前一评测到首次异常评测的区间；分别列中位数、最大值、非有限数及同日志尖峰。无观测时为null，绝不补0。",
            "grad_norm": GRAD_NOTE,
        },
        "scope_note": "只含原五训练组与冻结full v0。四组新扫描尚未纳入；不读full_v1，不训练、不改原评分。",
    }


def _safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "+Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: _safe(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], keys: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(_safe(rows))


def run_svg(run: str, data: dict[str, Any]) -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="720" viewBox="0 0 1150 720">',
        '<rect width="1150" height="720" fill="white"/><g font-family="sans-serif" font-size="12">',
        f'<text x="25" y="25">{html.escape(run)}；实际日志与固定mid评测；红线strict=0首次观测，橙线JSON对象≤1%；点线恢复，黑点strict best，方框末步</text>',
    ]
    total_step = data["optimizer_steps"]
    denominator = data["mid_points"][0]["total"] if data["mid_points"] else "未评"
    for panel, (title, field, is_eval) in enumerate(
        (
            ("训练loss（日志窗口平均）", "loss", False),
            ("裁剪前grad_norm；log10(1+x)", "grad_norm", False),
            ("实际learning_rate", "learning_rate", False),
            (f"mid/{denominator}: strict蓝 loose绿 JSON橙 typed紫", "strict", True),
        )
    ):
        left, top, width, height = 70 + panel % 2 * 570, 70 + panel // 2 * 330, 450, 230
        logs = data["mid_points"] if is_eval else data["train_logs"]
        maximum = (
            max(
                (
                    row["total"]
                    if is_eval
                    else math.log10(1 + row[field])
                    if field == "grad_norm" and number(row.get(field))
                    else row.get(field, 0)
                    for row in logs
                    if is_eval or number(row.get(field))
                ),
                default=1,
            )
            or 1
        )
        parts.append(f'<text x="{left}" y="{top - 15}">{html.escape(title)}</text>')
        for tick in range(5):
            fraction = tick / 4
            y = top + height * (1 - fraction)
            label = (
                10 ** (maximum * fraction) - 1
                if field == "grad_norm"
                else maximum * fraction
            )
            parts.append(
                f'<path d="M {left} {y} h {width}" stroke="#ddd"/><text x="{left - 60}" y="{y + 4}">{label:.3g}</text>'
            )
        for value_field, color in (
            (
                (field, "#1769aa"),
                ("loose", "#218c55"),
                ("json_object", "#e67e22"),
                ("typed_protocol", "#863fa0"),
            )
            if is_eval
            else ((field, "#1769aa"),)
        ):
            segments, current = [], []
            for row in logs:
                value = row.get(value_field)
                if not number(value):
                    if current:
                        segments.append(current)
                    current = []
                    continue
                value = math.log10(1 + value) if field == "grad_norm" else value
                current.append(
                    (
                        left + row["step"] / total_step * width,
                        top + height * (1 - value / maximum),
                    )
                )
            if current:
                segments.append(current)
            for segment in segments:
                pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in segment)
                parts.append(
                    f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.5"/>'
                )
        if field in ("loss", "grad_norm") and not is_eval:
            peak = data["observed_peaks"][field]
            if peak:
                x = left + peak["step"] / total_step * width
                height_value = (
                    math.log10(1 + peak[field]) if field == "grad_norm" else peak[field]
                )
                y = top + height * (1 - height_value / maximum)
                label_x = min(x + 7, left + width - 170)
                parts.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#c62828"><title>{field} peak step {peak["step"]}: {peak[field]}</title></circle>'
                )
                parts.append(
                    f'<text x="{label_x:.2f}" y="{max(y - 8, top + 14):.2f}" fill="#c62828">peak {peak["step"]}: {peak[field]:.6g}</text>'
                )
            for spike in data["joint_spikes"]:
                x = left + spike["step"] / total_step * width
                height_value = (
                    math.log10(1 + spike[field])
                    if field == "grad_norm"
                    else spike[field]
                )
                y = top + height * (1 - height_value / maximum)
                parts.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="none" stroke="#8b4513"><title>joint-log spike {spike["step"]}: loss {spike["loss"]}, preclip grad {spike["grad_norm"]}</title></circle>'
                )
        if is_eval:
            for label, point in (
                ("best", data["best_mid"]),
                ("final", data["final_mid"]),
            ):
                if point:
                    x = left + point["step"] / total_step * width
                    y = top + height * (1 - point["strict"] / maximum)
                    marker = (
                        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="black"/>'
                        if label == "best"
                        else f'<rect x="{x - 5:.2f}" y="{y - 5:.2f}" width="10" height="10" fill="none" stroke="black"/>'
                    )
                    parts.append(
                        f"<g><title>{label} step {point['step']}: {point['strict']}/{point['total']}</title>{marker}</g>"
                    )
        for event_key, color in (
            ("strict_zero", "#c62828"),
            ("json_at_most_1pct", "#e67e22"),
        ):
            for event in data["events"][event_key][:1]:
                x = left + event["first_observed_step"] / total_step * width
                parts.append(
                    f'<path d="M {x:.2f} {top} v {height}" stroke="{color}" stroke-dasharray="3 3"><title>{event_key} {event["first_observed_step"]}</title></path>'
                )
                if event["recovery_step"] is not None:
                    x = left + event["recovery_step"] / total_step * width
                    parts.append(
                        f'<path d="M {x:.2f} {top} v {height}" stroke="{color}" stroke-dasharray="1 5"><title>{event_key} recovery {event["recovery_step"]}</title></path>'
                    )
        for tick in range(5):
            x = left + width * tick / 4
            parts.append(
                f'<text x="{x - 12}" y="{top + height + 20}">{total_step * tick / 4:g}</text>'
            )
        parts.append(
            f'<text x="{left + 170}" y="{top + height + 40}">optimizer step</text>'
        )
    parts.append("</g></svg>")
    return "\n".join(parts)


def emit(result: dict[str, Any], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    (target / "RESULTS.json").write_text(
        json.dumps(_safe(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    timelines, event_rows, scores, svg_panels = [], [], [], []
    lines = [
        f"# 原五组稳定性与字面等价补充：{result['status']}",
        "",
        result["scope_note"],
        "",
        "## 实际训练设置与日志",
        "",
        "保存的training_args.bin在CUDA_VISIBLE_DEVICES为空的独立CPU进程读取；以Trainer state精确step为准，并逐条核对stdout和training-report.losses。未在两种记录之间推测步数。",
        "",
        f"**{GRAD_NOTE}**",
        "",
        "| 组 | scheduler / warmup | 实际LR集合 | 首/末20日志loss中位数 | grad峰值 | 同日志联合尖峰step |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for run, data in result["training"].items():
        s, args = data["statistics"], data["saved_arguments"]
        first, last = (
            s["first_20_logs"]["loss"]["median"],
            s["last_20_logs"]["loss"]["median"],
        )
        lines.append(
            f"| {run} | {args['lr_scheduler_type']} / steps={args['warmup_steps']}, ratio={args['warmup_ratio']} | {data['logged_learning_rates']} | {first} → {last} | {s['grad_norm']['max']} | {[p['step'] for p in data['joint_spikes']]} |"
        )
        log_by_step = {row["step"]: row for row in data["train_logs"]}
        mid_by_step = {row["step"]: row for row in data["mid_points"]}
        for step in sorted(set(log_by_step) | set(mid_by_step)):
            row, point = log_by_step.get(step, {}), mid_by_step.get(step, {})
            timelines.append(
                {
                    "run": run,
                    "step": step,
                    "epoch": row.get("epoch", point.get("epoch")),
                    "train_loss": row.get("loss"),
                    "actual_learning_rate": row.get("learning_rate"),
                    "grad_norm_pre_clip": row.get("grad_norm"),
                    "mid_strict_correct": point.get("strict"),
                    "mid_loose_correct": point.get("loose"),
                    "mid_json_objects": point.get("json_object"),
                    "mid_typed_protocol": point.get("typed_protocol"),
                    "mid_total": point.get("total"),
                }
            )
        for kind, events in data["events"].items():
            for event in events:
                context = event["training_context"]
                event_rows.append(
                    {
                        "run": run,
                        "event": kind,
                        "previous_eval_step": event["last_previous_eval_step"],
                        "first_observed_step": event["first_observed_step"],
                        "value": event["first_observed_correct_or_objects"],
                        "denominator": event["denominator"],
                        "recovery_step": event["recovery_step"],
                        "recovery_value": event["recovery_value"],
                        "loss_median_ratio": context["median_ratios"]["loss"],
                        "grad_median_ratio": context["median_ratios"]["grad_norm"],
                        "both_medians_at_least_2x": context["both_medians_at_least_2x"],
                        "joint_spike_steps": json.dumps(
                            context["joint_spike_steps_in_interval"]
                        ),
                    }
                )
        svg = run_svg(run, data)
        svg_panels.append(
            svg.replace("<svg ", f'<svg x="0" y="{(len(svg_panels)) * 720}" ', 1)
        )
        (target / f"{run}.svg").write_text(svg)
    finite_logs = sum(
        data["log_count"] - len(data["nonfinite_steps"])
        for data in result["training"].values()
    )
    all_logs = sum(data["log_count"] for data in result["training"].values())
    lines += [
        "",
        f"loss与grad均有限的记录为{finite_logs}/{all_logs}；各组state中的eval_loss记录数分别为{ {run: len(data['eval_loss_history']) for run, data in result['training'].items()} }。原轮没有独立holdout eval_loss，不能用train_loss替代泛化判断。",
        "",
        "训练loss/范数中的非有限值（若有）在JSON标明具体step；SVG不把缺失或非有限值画成0。grad面板用log10(1+grad)显示峰值；仅有每25步观测，不能据此证明所有参数或生成过程稳定。",
        "",
        "## 首次观测到0及恢复",
        "",
        "| 组 | strict=0首次→恢复 | JSON对象<=1%首次→恢复 | strict<=1%首次→恢复 |",
        "| --- | --- | --- | --- |",
    ]
    for run, data in result["training"].items():
        cells = []
        for key in ("strict_zero", "json_at_most_1pct", "strict_at_most_1pct"):
            events = data["events"][key]
            cells.append(
                f"{events[0]['first_observed_step']} → {events[0]['recovery_step'] if events[0]['recovery_step'] is not None else '末次观测前未见恢复（右删失）'}"
                if events
                else "未观测到"
            )
        lines.append(f"| {run} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "0恢复仅指重新>0；<=1%恢复指重新>1%。真实起始只落在相邻评测之间。所有多次崩溃/恢复、前后500步窗口和联合尖峰在events.csv/JSON中列出；不把一次尖峰或固定高LR当作因果证明。",
        "",
        "### 原始日志首末、局部峰值与后续观测",
        "",
        "| 组 | 首条loss@step → 末条loss@step | 最大loss@step | 最大裁剪前grad@step | strict最佳点 | 末步strict/loose | 首0后状态 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run, data in result["training"].items():
        first, last = data["first_training_log"], data["last_training_log"]
        lp, gp = data["observed_peaks"]["loss"], data["observed_peaks"]["grad_norm"]
        peak_loss = f"{lp['loss']:.6g}@{lp['step']}" if lp else "无有限记录"
        peak_grad = f"{gp['grad_norm']:.6g}@{gp['step']}" if gp else "无有限记录"
        best, final = data["best_mid"], data["final_mid"]
        best_text = (
            f"{best['step']}: {best['strict']}/{best['total']}" if best else "未评"
        )
        final_text = (
            f"{final['step']}: {final['strict']}/{final['total']}, {final['loose']}/{final['total']}"
            if final
            else "未评"
        )
        lines.append(
            f"| {run} | {first['loss']}@{first['step']} → {last['loss']}@{last['step']} | {peak_loss} | {peak_grad} | {best_text} | {final_text} | {data['post_zero_status']} |"
        )
    lines += [
        "",
        "recovery_observed只表示首0后至少一个已评点重新>0；no_later_evaluation表示0出现在末次观测，后续未测。它们都不作永久退化判断。最大loss与最大grad可在不同日志步；loss为窗口平均，非单个microbatch瞬时loss。",
        "",
        "### 首次strict=0的训练窗口",
        "",
        "| 组 | 前一评测→首次0 | loss中位数前→区间内 | 裁剪前grad中位数前→区间内 | 两个中位数均≥2倍 | 区间内联合尖峰 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for run, data in result["training"].items():
        if not data["events"]["strict_zero"]:
            continue
        event = data["events"]["strict_zero"][0]
        c = event["training_context"]
        loss_pair = [
            c[period]["loss"]["median"] for period in ("before", "collapse_interval")
        ]
        grad_pair = [
            c[period]["grad_norm"]["median"]
            for period in ("before", "collapse_interval")
        ]
        lines.append(
            f"| {run} | {event['last_previous_eval_step']} → {event['first_observed_step']} | {loss_pair} | {grad_pair} | {c['both_medians_at_least_2x']} | {c['joint_spike_steps_in_interval']} |"
        )
    lines += [
        "",
        "### 实际联合峰值及相邻中途结果",
        "",
        "| 组/训练step | loss | 裁剪前grad | 前一mid严格 | 后一mid严格 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run, data in result["training"].items():
        for spike in data["joint_spikes"]:
            fmt = lambda point: (
                f"step{point['step']}: {point['strict']}/{point['total']}"
                if point
                else "无观察"
            )
            lines.append(
                f"| {run}/{spike['step']} | {spike['loss']} | {spike['grad_norm']} | {fmt(spike['preceding_mid'])} | {fmt(spike['following_mid'])} |"
            )
    if not any(data["joint_spikes"] for data in result["training"].values()):
        lines.append(
            "未发现同时满足本探索性峰值规则的训练日志；不表示已证明优化或生成稳定。"
        )
    lines += [
        "",
        "## 全库去掉1079个零差值题：原主分与补充口径",
        "",
        f"完整全库 {result['full_completed']}/6组；去零分母{result['input']['exclude_zero_change_denominator']}，只移除upgrade/hp_change且参考数值为0的题，保留其他数值0与bool=false。非零差值另列{result['input']['nonzero_denominator']}题。",
        "",
        "| 组 | 子集 | 原严格 | 原宽松 | 字面等价补充 | 相对原宽松新增 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for run in GROUPS:
        if run not in result["full_scores"]:
            lines.append(f"| {run} | 待完成 | — | — | — | — |")
            continue
        for cohort, values in result["full_scores"][run]["cohorts"].items():
            total = values["strict"]["total"]
            scores.append(
                {
                    "run": run,
                    "cohort": cohort,
                    "content_policy_version": CONTENT_VERSION,
                    "total": total,
                    **{
                        mode + "_correct": values[mode]["correct"]
                        for mode in (
                            "strict",
                            "loose",
                            "literal_only",
                            "content_supplement",
                        )
                    },
                    "added_vs_original_loose": values["added_vs_original_loose"],
                    "base_loose_not_covered_by_literal_parser": values[
                        "base_loose_not_covered_by_literal_parser"
                    ],
                }
            )
            if cohort in ("exclude_zero_change", "nonzero_change"):
                cells = [
                    f"{values[mode]['correct']}/{total}"
                    for mode in ("strict", "loose", "content_supplement")
                ]
                lines.append(
                    f"| {run} | {cohort} | "
                    + " | ".join(cells)
                    + f" | {values['added_vs_original_loose']}/{total} |"
                )
    lines += [
        "",
        "## 新增规则边界（已审阅案例仅作回归）",
        "",
        "单键唯一标量和单个末中文句号在v2新增，规则与gold无关地作用于六组所有题；v1结果另存literal-content-supplement-v1.json。以下案例不当作独立自动全语义验证集。",
        "",
        "| Full best案例 | 新字面匹配 | 原loose | 内容补充是否新增 | 解析状态 |",
        "| --- | --- | --- | --- | --- |",
    ]
    boundaries = (
        result["full_scores"].get("full_qa_3e", {}).get("boundary_case_coverage", [])
    )
    for case in boundaries:
        lines.append(
            f"| {case['case']} | {case['literal_matched']} | {case['original_loose']} | {case['added']} | {case['candidate']['status']} |"
        )
    if not boundaries:
        lines.append("当前数据中无这三个Full best回归实例；只列规则，不伪造覆盖结果。")
    lines += [
        "",
        "TWIG_SLIME_S原文的11档数据是未闭合JSON字符串中的自然语言，自动规则不修补引号/括号，也不按gold截取整段正文；未覆盖不等于内容错。CLOAK_OF_STARS单点在原reviewed40所存loose已为true，不重复加分；其变化量题gold=0、回复1仍错。",
        "",
        "## 布尔别名与提取拒绝计数",
        "",
        "| 组 | bool别名候选出现 | bool别名字面匹配 | bool别名新增 | 不同明确答案拒绝 | 对象字段拒绝 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for run, full in result["full_scores"].items():
        aliases = full["boolean_alias_counts"]
        n = full["boolean_alias_denominator"]
        total = full["cohorts"]["all"]["strict"]["total"]
        seen = sum(v.get("seen", 0) for v in aliases.values())
        matched = sum(v.get("literal_matched", 0) for v in aliases.values())
        added = sum(v.get("added", 0) for v in aliases.values())
        statuses = full["extraction_status_counts"]
        lines.append(
            f"| {run} | {seen}/{n} | {matched}/{n} | {added}/{n} | {statuses.get('ambiguous', 0)}/{total} | {statuses.get('ambiguous_object', 0)}/{total} |"
        )
    if result["full_scores"] and all(
        full["cohorts"]["all"]["added_vs_original_loose"] == 0
        for full in result["full_scores"].values()
    ):
        lines.append(
            f"本次{len(result['full_scores'])}/{len(result['full_scores'])}个完整组的补充分数均与原自动loose相同：各组新增0/{result['input']['full_total']}。新增证据列表为空符合该结果，不代表未执行。"
        )
    lines += [
        "",
        "是/否→bool等常见情况已被原typed-wrapper-v1覆盖；不为抬分追加别名。literal_only更窄，与原loose不完全重合；未被它覆盖的原loose条目不自动判为错。别名逐项计数见JSON，标记可重叠。以下解析约束只用于新增字面判定，不倒扣已有loose。",
        "",
        "## 补充解析边界",
        "",
        *[f"- {key}: {value}" for key, value in RULES.items()],
        "",
        "JSON保存新增逐题证据（原题/gold/完整回复/候选/规范化原因/原分/原文行号）；主strict/loose完全保留。四组新扫描尚未纳入，后续单独接入。",
    ]
    (target / "RESULTS.md").write_text("\n".join(lines) + "\n")
    (target / "overview.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="{len(svg_panels) * 720}" viewBox="0 0 1150 {len(svg_panels) * 720}">'
        + "".join(svg_panels)
        + "</svg>"
    )
    write_csv(
        target / "timeline.csv",
        timelines,
        [
            "run",
            "step",
            "epoch",
            "train_loss",
            "actual_learning_rate",
            "grad_norm_pre_clip",
            "mid_strict_correct",
            "mid_loose_correct",
            "mid_json_objects",
            "mid_typed_protocol",
            "mid_total",
        ],
    )
    write_csv(
        target / "events.csv",
        event_rows,
        [
            "run",
            "event",
            "previous_eval_step",
            "first_observed_step",
            "value",
            "denominator",
            "recovery_step",
            "recovery_value",
            "loss_median_ratio",
            "grad_median_ratio",
            "both_medians_at_least_2x",
            "joint_spike_steps",
        ],
    )
    write_csv(
        target / "scores.csv",
        scores,
        [
            "run",
            "cohort",
            "content_policy_version",
            "total",
            "strict_correct",
            "loose_correct",
            "literal_only_correct",
            "content_supplement_correct",
            "added_vs_original_loose",
            "base_loose_not_covered_by_literal_parser",
        ],
    )


def scan_reply_flags(text: str, item: dict[str, Any], finish: Any) -> dict[str, bool]:
    """协议与机械重复信号，不参与评分或停机/选点。"""
    flags = classify_reply(text, item)
    try:
        value = strict_json(text.strip())
        parsed = True
    except (ValueError, TypeError, RecursionError):
        value, parsed = None, False
    schema = isinstance(value, dict) and set(value) == {"答案"}
    answer = value.get("答案") if isinstance(value, dict) else None
    choice_error = bool(
        schema
        and item.get("choices")
        and isinstance(answer, str)
        and answer not in item["choices"]
    )
    body = text.lstrip()
    prefix_repeat = False
    for width in range(1, min(64, len(body) // 3) + 1):
        unit = body[:width]
        if unit.strip() and body.startswith(unit * 3):
            prefix_repeat = True
            break
    lines = Counter(
        line.strip() for line in text.splitlines() if len(line.strip()) >= 4
    )
    line_repeat = any(count >= 3 for count in lines.values())
    flags.update(
        json_parse_error=not parsed,
        non_object_json=parsed and not isinstance(value, dict),
        schema_error=isinstance(value, dict) and not schema,
        answer_type_error=schema and not flags["typed_protocol"] and not choice_error,
        invalid_choice=choice_error,
        numeric_string=schema and number(item["answer"]) and isinstance(answer, str),
        boolean_string=schema
        and type(item["answer"]) is bool
        and isinstance(answer, str),
        empty=not bool(text.strip()),
        length=finish == "length",
        repeated_prefix_3plus=prefix_repeat,
        repeated_line_3plus=line_repeat,
        repetition_signal=prefix_repeat or line_repeat,
    )
    return flags


def scan_mid(root: Path, inputs: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, dict[int, Any]] = {run: {} for run in SCAN_RUNS}
    for done in sorted((root / "stability/evaluations/mid").glob("*/DONE.json")):
        summary = completed_summary(root, done.parent, "mid-select", inputs)
        marker = summary.get("snapshot")
        if not isinstance(marker, dict) or summary["kind"] != "adapter":
            raise ValueError(f"扫描mid必须包含adapter原生快照：{done}")
        run, step = Path(marker["run_dir"]).name, marker["global_step"]
        if (
            run not in found
            or Path(marker["run_dir"]).resolve() != root / "stability" / run
        ):
            raise ValueError(f"扫描mid来源不属于四个run：{done}")
        records, refs = graded_records(root, summary, inputs)
        counts: Counter[str] = Counter()
        finishes: Counter[str] = Counter()
        examples: dict[str, list[dict[str, Any]]] = {}
        with (done.parent / "predictions.jsonl").open() as stream:
            for index, line in enumerate(stream, 1):
                row = json.loads(line)
                flags = scan_reply_flags(
                    row["content"], inputs["items"][row["id"]], row.get("finish_reason")
                )
                counts.update(key for key, value in flags.items() if value)
                finishes[str(row.get("finish_reason", "missing"))] += 1
                for flag, present in flags.items():
                    if (
                        present
                        and flag not in ("json_object", "typed_protocol")
                        and len(examples.setdefault(flag, [])) < 2
                    ):
                        examples[flag].append(
                            {
                                "id": row["id"],
                                "raw_line_1_based": index,
                                "reply": row["content"],
                            }
                        )
        keys = scan_reply_flags("", next(iter(inputs["items"].values())), None)
        point: dict[str, Any] = {
            "step": step,
            "epoch": marker["epoch"],
            "total": len(records),
            "strict": summary["strict"]["correct"],
            "loose": summary["loose"]["correct"],
            "protocol": {
                "total": len(records),
                "counts": {key: counts[key] for key in keys},
                "finish_reasons": dict(finishes),
                "examples": examples,
            },
            "summary": summary["source"],
            "done": summary["done_source"],
            **refs,
        }
        if step in found[run]:
            previous = found[run][step]
            if (
                any(
                    previous[key] != point[key]
                    for key in ("strict", "loose", "protocol")
                )
                or previous["raw"]["sha256"] != point["raw"]["sha256"]
            ):
                raise ValueError(f"同扫描run/step的原文或评分冲突：{run}/{step}")
            continue
        found[run][step] = point
    return {
        run: sorted(points.values(), key=lambda row: row["step"])
        for run, points in found.items()
    }


def scan_score_summary(
    points: list[dict[str, Any]], final_step: int, total: int
) -> dict[str, Any]:
    scheduled = sorted(
        {*range(SCAN_SAVE_EVERY, final_step + 1, SCAN_SAVE_EVERY), final_step}
    )
    adjacent = [
        {
            "skipped_scheduled_points": sum(
                a["step"] < step < b["step"] for step in scheduled
            ),
            "from_step": a["step"],
            "to_step": b["step"],
            "strict_delta": b["strict"] - a["strict"],
            "loose_delta": b["loose"] - a["loose"],
            "total": total,
        }
        for a, b in pairwise(points)
    ]
    trends = {}
    for mode in ("strict", "loose"):
        deltas = [row[mode + "_delta"] for row in adjacent]
        trends[mode] = {
            "observed_pairs": len(deltas),
            "increases": sum(value > 0 for value in deltas),
            "decreases": sum(value < 0 for value in deltas),
            "equal": sum(value == 0 for value in deltas),
            "strictly_increasing": all(value > 0 for value in deltas)
            if deltas
            else None,
            "strictly_decreasing": all(value < 0 for value in deltas)
            if deltas
            else None,
            "strictly_monotone": (
                all(value > 0 for value in deltas) or all(value < 0 for value in deltas)
            )
            if deltas
            else None,
            "nondecreasing": all(value >= 0 for value in deltas) if deltas else None,
            "nonincreasing": all(value <= 0 for value in deltas) if deltas else None,
        }
    latest = points[-1] if points else None
    final = next((row for row in points if row["step"] == final_step), None)
    peak = min(points, key=lambda row: (-row["loose"], row["step"])) if points else None
    max_drawdown = None
    if len(points) >= 2:
        running_peak = points[0]
        maximum, peak_step, trough_step = 0, running_peak["step"], running_peak["step"]
        for row in points[1:]:
            if row["loose"] > running_peak["loose"]:
                running_peak = row
            drawdown = running_peak["loose"] - row["loose"]
            if drawdown > maximum:
                maximum, peak_step, trough_step = (
                    drawdown,
                    running_peak["step"],
                    row["step"],
                )
        max_drawdown = {
            **metric(maximum, total),
            "peak_step": peak_step,
            "trough_step": trough_step,
        }
    first_zero = next((row for row in points if row["strict"] == 0), None)
    recovery = next(
        (
            row
            for row in points
            if first_zero and row["step"] > first_zero["step"] and row["strict"] > 0
        ),
        None,
    )
    return {
        "total": total,
        "latest_evaluated": latest,
        "final_checkpoint": final,
        "loose_peak": {"step": peak["step"], **metric(peak["loose"], total)}
        if peak
        else None,
        "drawdown_peak_to_latest": metric(peak["loose"] - latest["loose"], total)
        if peak and latest
        else None,
        "drawdown_peak_to_final": metric(peak["loose"] - final["loose"], total)
        if peak and final
        else None,
        "max_peak_to_trough_drawdown": max_drawdown,
        "adjacent_observed": adjacent,
        "raw_point_trends": trends,
        "first_strict_zero_step": first_zero["step"] if first_zero else None,
        "first_positive_after_zero_step": recovery["step"] if recovery else None,
        "first_strict_zero_at_terminal_observation_with_no_followup": bool(
            first_zero and latest and first_zero["step"] == latest["step"]
        ),
        "latest_evaluated_is_strict_zero": latest["strict"] == 0 if latest else None,
        "final_checkpoint_is_strict_zero": final["strict"] == 0 if final else None,
        "strict_zero_episodes": [
            {
                **event,
                "last_previous_eval_step": event["last_previous_eval_step"] or None,
            }
            for event in episodes(points, "strict", 0)
        ],
        "final_protocol": final["protocol"] if final else None,
        "latest_observed_protocol": latest["protocol"] if latest else None,
    }


def scan_native(root: Path, run: str) -> dict[int, dict[str, Any]]:
    """权重优先final；训练日志只取同step且实际含state的已发布快照。"""
    by_step: dict[int, list[dict[str, Any]]] = {}
    directory = root / "stability" / run
    for path in sorted(directory.glob("*/snapshot-ready.json")):
        marker = json.loads(path.read_text())
        step = marker["global_step"]
        if (
            type(step) is not int
            or step <= 0
            or marker["kind"] != "adapter"
            or Path(marker["run_dir"]).resolve() != directory
        ):
            raise ValueError(f"原生快照step/类型/run不一致：{path}")
        state_path = path.parent / "trainer_state.json"
        state = json.loads(state_path.read_text()) if state_path.is_file() else None
        if state is not None and state["global_step"] != step:
            raise ValueError(f"原生快照与trainer_state的step不一致：{path}")
        by_step.setdefault(step, []).append(
            {
                "directory": path.parent,
                "state": state,
                "marker": marker,
                "marker_source": source_ref(root, path),
            }
        )
    found = {}
    for step, candidates in by_step.items():
        weights = next(
            (entry for entry in candidates if entry["directory"].name == "final"),
            candidates[0],
        )
        with_state = [entry for entry in candidates if entry["state"] is not None]
        if not with_state:
            raise ValueError(
                f"同step已发布快照均缺少trainer_state.json：{run}/{step}；不能借用较早step的日志"
            )
        logs = next(
            (
                entry
                for entry in with_state
                if entry["directory"].name == f"checkpoint-{step}"
            ),
            with_state[0],
        )
        fields = lambda data: [
            row
            for row in data["state"]["log_history"]
            if "loss" in row or "eval_loss" in row
        ]
        if any(_safe(fields(entry)) != _safe(fields(logs)) for entry in with_state):
            raise ValueError(f"同step的checkpoint/final训练日志冲突：{run}/{step}")
        arguments_path = logs["directory"] / "training_args.bin"
        if not arguments_path.is_file():
            arguments_path = weights["directory"] / "training_args.bin"
        found[step] = {
            **weights,
            "state": logs["state"],
            "state_directory": logs["directory"],
            "state_source": source_ref(root, logs["directory"] / "trainer_state.json"),
            "state_marker_source": logs["marker_source"],
            "arguments_path": arguments_path,
        }
    return found


def collect_scans(
    root: Path, saved_arguments: dict[str, Any] | None = None
) -> dict[str, Any]:
    root = root.resolve()
    inputs = frozen_input(root)
    manifest_path = root / "stability/input/split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, info in manifest["files"].items():
        path = (manifest_path.parent / name).resolve()
        if (
            not path.is_relative_to(manifest_path.parent)
            or source_ref(root, path)["sha256"] != info["sha256"]
        ):
            raise ValueError(f"扫描split文件SHA不符：{name}")
    if manifest["train_validation_id_intersection"] != 0:
        raise ValueError("扫描split登记的训练/验证ID有交集")
    native = {run: scan_native(root, run) for run in SCAN_RUNS}
    argument_paths = [
        entries[max(entries)]["arguments_path"]
        for entries in native.values()
        if entries
    ]
    arguments = (
        saved_arguments
        if saved_arguments is not None
        else read_saved_arguments(argument_paths)
    )
    mid = scan_mid(root, inputs)
    runs = {}
    for run in SCAN_RUNS:
        config_path = root / "stability/configs" / f"{run}.json"
        config = json.loads(config_path.read_text())
        entries = native[run]
        latest = entries[max(entries)] if entries else None
        state = latest["state"] if latest else None
        expected = state["max_steps"] if state else SCAN_PLANNED_STEPS
        expected_points = sorted(
            {*range(SCAN_SAVE_EVERY, expected + 1, SCAN_SAVE_EVERY), expected}
        )
        logs, evals = [], []
        if state:
            logs = [row for row in state["log_history"] if "loss" in row]
            evals = [row for row in state["log_history"] if "eval_loss" in row]
            for rows in (logs, evals):
                steps = [row["step"] for row in rows]
                if steps != sorted(set(steps)) or any(
                    step > state["global_step"] for step in steps
                ):
                    raise ValueError(f"native日志step重复/非有序/超过当前快照：{run}")
        points = mid[run]
        if any(
            point["step"] not in expected_points or point["step"] not in entries
            for point in points
        ):
            raise ValueError(f"扫描mid不在已发布native训练点内：{run}")
        report_path = root / "stability" / run / "training-report.json"
        report = json.loads(report_path.read_text()) if report_path.is_file() else None
        complete = bool(
            report
            and report.get("status") == "completed"
            and state
            and state["global_step"] == expected
            and report["optimizer_steps"] == expected
        )
        args = arguments[str(latest["arguments_path"])] if latest else None
        source_args = args if args is not None else config
        warmup = source_args.get("warmup_steps", 0) or math.ceil(
            expected * source_args.get("warmup_ratio", 0)
        )
        peaks = {
            field: max(
                (row for row in logs if number(row.get(field))),
                key=lambda row: row[field],
                default=None,
            )
            for field in ("loss", "grad_norm")
        }
        runs[run] = {
            "status": "completed"
            if complete
            else "training_or_finalization_pending"
            if latest
            else "no_published_checkpoint",
            "training_complete": complete,
            "config": config,
            "saved_arguments": args,
            "planned_optimizer_steps": SCAN_PLANNED_STEPS,
            "expected_optimizer_steps": expected,
            "observed_optimizer_steps": state["global_step"] if state else None,
            "warmup_steps": warmup,
            "warmup_source": "saved_arguments"
            if args is not None
            else "config; no_native_args_yet",
            "expected_native_points": expected_points,
            "observed_native_steps": sorted(entries),
            "missing_native_steps": sorted(set(expected_points) - entries.keys()),
            "evaluated_steps": [point["step"] for point in points],
            "awaiting_mid_steps": sorted(
                entries.keys() - {point["step"] for point in points}
            ),
            "complete_mid_curve": {point["step"] for point in points}
            == set(expected_points),
            "train_logs": logs,
            "qa_eval_loss_history": evals,
            "observed_peaks": peaks,
            "first_training_log": logs[0] if logs else None,
            "last_training_log": logs[-1] if logs else None,
            "nonfinite_training_steps": [
                row["step"]
                for row in logs
                if not all(
                    number(row.get(key))
                    for key in ("loss", "grad_norm", "learning_rate")
                )
            ],
            "nonfinite_qa_eval_steps": [
                row["step"] for row in evals if not number(row.get("eval_loss"))
            ],
            "mid_points": points,
            "mid_summary": scan_score_summary(points, expected, len(inputs["mid_ids"])),
            "sources": {
                "config": source_ref(root, config_path),
                "trainer_state": latest["state_source"] if latest else None,
                "training_args": source_ref(root, latest["arguments_path"])
                if latest
                else None,
                "training_report": source_ref(root, report_path) if report else None,
                "native_points": {
                    str(step): {
                        "marker": entry["marker_source"],
                        "trainer_state": entry["state_source"],
                        "trainer_state_marker": entry["state_marker_source"],
                    }
                    for step, entry in entries.items()
                },
            },
        }
    full, evidence = full_scores(
        root,
        inputs,
        groups=SCAN_RUNS,
        evaluation_dir=root / "stability/evaluations/full",
    )
    for run, data in full.items():
        adapter = (
            Path(data["source_adapter"]).resolve() if data["source_adapter"] else None
        )
        final_step = runs[run]["expected_optimizer_steps"]
        if (
            adapter is None
            or adapter.parent != root / "stability" / run
            or adapter.name not in ("final", f"checkpoint-{final_step}")
        ):
            raise ValueError(f"扫描full必须记录本run末步source_adapter：{run}")
        marker = json.loads((adapter / "snapshot-ready.json").read_text())
        if (
            marker["global_step"] != final_step
            or marker["kind"] != "adapter"
            or Path(marker["run_dir"]).resolve() != root / "stability" / run
        ):
            raise ValueError(f"扫描full source_adapter并非末步：{run}")
        data["final_source_verified"] = True
        data["source_adapter_marker"] = source_ref(
            root, adapter / "snapshot-ready.json"
        )
    all_training = all(data["training_complete"] for data in runs.values())
    all_final_mid = all(
        data["mid_summary"]["final_checkpoint"] is not None for data in runs.values()
    )
    ranked = sorted(
        (
            {
                "run": run,
                "step": data["expected_optimizer_steps"],
                "loose": point["loose"],
                "strict": point["strict"],
                "total": point["total"],
            }
            for run, data in runs.items()
            if (point := data["mid_summary"]["final_checkpoint"]) is not None
        ),
        key=lambda row: (-row["loose"], row["run"]),
    )
    return {
        "schema_version": 2,
        "scope": "scans",
        "status": "complete"
        if all_training
        and all(data["complete_mid_curve"] for data in runs.values())
        and len(full) == 4
        else "partial",
        "root": str(root),
        "full_completed": len(full),
        "full_expected": 4,
        "training": runs,
        "input": {
            "mid_total": len(inputs["mid_ids"]),
            "full_total": len(inputs["items"]),
            "mid_sha256": inputs["mid_sha256"],
            "full_sha256": inputs["full_sha256"],
            "removed_zero_change": inputs["calculation_counts"]["zero"],
            "exclude_zero_change_denominator": len(inputs["items"])
            - inputs["calculation_counts"]["zero"],
            "nonzero_denominator": inputs["calculation_counts"]["nonzero"],
        },
        "split_manifest": {
            "source": source_ref(root, manifest_path),
            "qa_validation_rows": manifest["qa_validation_rows"],
            "qa_train_rows": manifest["qa_train_rows"],
            "declared_train_validation_intersection": 0,
        },
        "full_scores": full,
        "supplement_policy": RULES,
        "supplement_added_evidence": evidence,
        "selection": {
            "status": "ready_for_human_collapse_review"
            if all_training and all_final_mid
            else "awaiting_four_completed_runs_and_final_mid",
            "selected_run": None,
            "ranked_by_observed_final_loose": ranked,
            "early_stop_rule": None,
            "policy": "四组均完整训完；候选只用末步。末步无明显崩溃需主审查协议/类型/length/重复与原始回撤，再按末步宽松最高选择；无自设停机或崩溃阈值，不用中途best替代末步。",
        },
        "object_identity": {
            "reviewed40": {
                "run": "full_qa_3e",
                "step": 8000,
                "scope": "原六组错误归因/字面规则开发，不是新四组或未来对局的验收集",
            },
            "future_game_model": None,
            "future_game_model_status": "待末步选择，和旧40对象分开",
        },
        "notes": [
            "数据只含已发布native快照与DONE评分；无闭卷数据为null/CSV空白/图待评，真实0分仅在DONE完整时记录。",
            "train loss为Trainer每25步日志窗口均值，grad_norm为日志步裁剪前值；有限与局部尖峰分别报告，不证明全程平稳。",
            "曲线不额外平滑；单调flag仅比较原始相邻已评点，不推断未评点或点间连续过程。",
            "重复信号为原文开头1—64字符单元连续至少3次，或长度至少4的相同非空行至少3次；计数可重叠，不直接等同明显崩溃或停机判据。",
            GRAD_NOTE,
        ],
    }


def scan_svg(run: str, data: dict[str, Any], total: int, validation_total: int) -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="1050" viewBox="0 0 1150 1050">',
        '<rect width="1150" height="1050" fill="white"/><g font-family="sans-serif" font-size="12">',
        f'<text x="25" y="25">{html.escape(run)}：原始观测折线；未评不补0；grad为裁剪前；warmup={data["warmup_steps"]}</text>',
    ]
    logs, evals, mid = (
        data["train_logs"],
        data["qa_eval_loss_history"],
        data["mid_points"],
    )
    colors = ("#1769aa", "#218c55", "#e67e22", "#863fa0", "#c62828")
    panels = [
        (
            "训练loss（每25步日志窗口均值）",
            [("loss", [(r["step"], r["loss"]) for r in logs])],
            False,
            None,
        ),
        (
            "裁剪前grad_norm：log10(1+x)",
            [("grad_norm", [(r["step"], r["grad_norm"]) for r in logs])],
            True,
            None,
        ),
        (
            "实际learning_rate",
            [("learning_rate", [(r["step"], r["learning_rate"]) for r in logs])],
            False,
            None,
        ),
        (
            f"QA holdout eval_loss（{validation_total}题）",
            [("eval_loss", [(r["step"], r["eval_loss"]) for r in evals])],
            False,
            None,
        ),
        (
            f"闭卷/{total}：strict蓝 loose绿",
            [
                (mode, [(r["step"], r[mode]) for r in mid])
                for mode in ("strict", "loose")
            ],
            False,
            total,
        ),
        (
            f"协议/{total}：JSON蓝 typed绿 length橙 重复紫",
            [
                (mode, [(r["step"], r["protocol"]["counts"][mode]) for r in mid])
                for mode in (
                    "json_object",
                    "typed_protocol",
                    "length",
                    "repetition_signal",
                )
            ],
            False,
            total,
        ),
    ]
    maximum_step = data["expected_optimizer_steps"]
    for panel, (title, series, log_scale, fixed_maximum) in enumerate(panels):
        left, top, width, height = 70 + panel % 2 * 570, 70 + panel // 2 * 330, 450, 215
        finite = [value for _, points in series for _, value in points if number(value)]
        transform = lambda value, log_scale=log_scale: (
            math.log10(1 + value) if log_scale else value
        )
        maximum = fixed_maximum or (
            max((transform(value) for value in finite), default=1) * 1.08 or 1
        )
        parts.append(f'<text x="{left}" y="{top - 17}">{html.escape(title)}</text>')
        for tick in range(5):
            fraction = tick / 4
            y = top + height * (1 - fraction)
            label = 10 ** (maximum * fraction) - 1 if log_scale else maximum * fraction
            parts.append(
                f'<path d="M {left} {y} h {width}" stroke="#ddd"/><text x="{left - 60}" y="{y + 4}">{label:.3g}</text>'
            )
            x = left + width * fraction
            parts.append(
                f'<text x="{x - 10}" y="{top + height + 20}">{maximum_step * fraction:g}</text>'
            )
        warmup_x = left + data["warmup_steps"] / maximum_step * width
        parts.append(
            f'<path d="M {warmup_x:.2f} {top} v {height}" stroke="#999" stroke-dasharray="2 5"><title>warmup {data["warmup_steps"]}（配置推导，不是补入日志点）</title></path>'
        )
        if not finite:
            parts.append(
                f'<text x="{left + 140}" y="{top + 100}">{"待评" if panel >= 4 else "无已发布native观测"}</text>'
            )
        for (name, points), color in zip(series, colors):
            previous = None
            valid = [(step, value) for step, value in points if number(value)]
            peak = max(valid, key=lambda row: row[1], default=None)
            for step, value in points:
                if not number(value):
                    previous = None
                    continue
                x, y = (
                    left + step / maximum_step * width,
                    top + height * (1 - transform(value) / maximum),
                )
                if previous:
                    px, py, old_step = previous
                    scheduled = data["expected_native_points"]
                    gap = (
                        panel >= 4
                        and scheduled.index(step) - scheduled.index(old_step) > 1
                    )
                    dash = ' stroke-dasharray="3 4"' if gap else ""
                    parts.append(
                        f'<path d="M {px:.2f} {py:.2f} L {x:.2f} {y:.2f}" stroke="{color}" fill="none"{dash}/>'
                    )
                parts.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{color}"><title>{name} step {step}: {value}</title></circle>'
                )
                if panel < 2 and peak == (step, value):
                    parts.append(
                        f'<text x="{min(x + 6, left + width - 160):.2f}" y="{max(y - 7, top + 13):.2f}" fill="#c62828">peak {step}: {value:.6g}</text>'
                    )
                previous = (x, y, step)
        parts.append(
            f'<text x="{left + 170}" y="{top + height + 40}">optimizer step</text>'
        )
    parts.append("</g></svg>")
    return "\n".join(parts)


def emit_scans(result: dict[str, Any], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    (target / "RESULTS.json").write_text(
        json.dumps(_safe(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    timeline, mid_rows, summaries, adjacent, full_rows = [], [], [], [], []
    lines = [
        "# 新四组稳定性扫描（独立partial接口）",
        "",
        "包含stability/四新run的已发布native日志、QA验证与已DONE闭卷；不覆盖旧六组，不含旧40人工分数。",
        "",
        f"状态：{result['status']}；完整全库{result['full_completed']}/4。",
        "",
        "| run | native进度 | QA eval_loss末观测 | 已评mid | 最新strict/loose | 末步strict/loose | 宽松峰值 | 峰→最新回撤 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run, data in result["training"].items():
        total = result["input"]["mid_total"]
        score = data["mid_summary"]
        latest, final, peak, drawdown = (
            score[key]
            for key in (
                "latest_evaluated",
                "final_checkpoint",
                "loose_peak",
                "drawdown_peak_to_latest",
            )
        )
        fmt = lambda point: (
            f"{point['step']}: {point['strict']}/{point['total']}, {point['loose']}/{point['total']}"
            if point
            else "待评"
        )
        qa = data["qa_eval_loss_history"]
        lines.append(
            f"| {run} | {data['observed_optimizer_steps'] if data['observed_optimizer_steps'] is not None else '无已发布点'}/{data['expected_optimizer_steps']} | {str(qa[-1]['eval_loss']) + '@' + str(qa[-1]['step']) if qa else '待评'} | {len(data['mid_points'])}/{len(data['expected_native_points'])} | {fmt(latest)} | {fmt(final)} | {str(peak['correct']) + '/' + str(total) if peak else '待评'} | {str(drawdown['correct']) + '/' + str(total) if drawdown else '待评'} |"
        )
        log_by_step = {row["step"]: row for row in data["train_logs"]}
        eval_by_step = {row["step"]: row for row in qa}
        mid_by_step = {row["step"]: row for row in data["mid_points"]}
        for step in sorted(
            log_by_step.keys()
            | eval_by_step.keys()
            | mid_by_step.keys()
            | set(data["observed_native_steps"])
        ):
            log, ev, point = (
                log_by_step.get(step, {}),
                eval_by_step.get(step, {}),
                mid_by_step.get(step, {}),
            )
            timeline.append(
                {
                    "run": run,
                    "step": step,
                    "loss": log.get("loss"),
                    "learning_rate": log.get("learning_rate"),
                    "grad_norm": log.get("grad_norm"),
                    "qa_eval_loss": ev.get("eval_loss"),
                    "strict": point.get("strict"),
                    "loose": point.get("loose"),
                    "total": total,
                    "native_checkpoint_published": step
                    in data["observed_native_steps"],
                }
            )
        for step in data["expected_native_points"]:
            point = mid_by_step.get(step)
            row = {
                "run": run,
                "step": step,
                "status": "evaluated"
                if point
                else "awaiting_evaluation"
                if step in data["observed_native_steps"]
                else "not_yet_saved",
                "total": total,
                "strict": point["strict"] if point else None,
                "loose": point["loose"] if point else None,
            }
            for key in scan_reply_flags("", {"answer": 0}, None):
                row[key] = point["protocol"]["counts"][key] if point else None
            mid_rows.append(row)
        row = {
            "run": run,
            "status": data["status"],
            "observed_optimizer_steps": data["observed_optimizer_steps"],
            "expected_optimizer_steps": data["expected_optimizer_steps"],
            "warmup_steps": data["warmup_steps"],
            "mid_evaluated": len(data["mid_points"]),
            "mid_expected": len(data["expected_native_points"]),
            "total": total,
            "latest_step": latest["step"] if latest else None,
            "latest_strict": latest["strict"] if latest else None,
            "latest_loose": latest["loose"] if latest else None,
            "final_strict": final["strict"] if final else None,
            "final_loose": final["loose"] if final else None,
            "loose_peak": peak["correct"] if peak else None,
            "loose_peak_step": peak["step"] if peak else None,
            "peak_to_latest_drawdown": drawdown["correct"] if drawdown else None,
            "peak_to_final_drawdown": score["drawdown_peak_to_final"]["correct"]
            if score["drawdown_peak_to_final"]
            else None,
            "max_peak_to_trough_drawdown": score["max_peak_to_trough_drawdown"][
                "correct"
            ]
            if score["max_peak_to_trough_drawdown"]
            else None,
        }
        for label, point in (("latest", latest), ("final", final)):
            row.update(
                {
                    label + "_" + key: point["protocol"]["counts"][key]
                    if point
                    else None
                    for key in (
                        "json_object",
                        "typed_protocol",
                        "answer_type_error",
                        "invalid_choice",
                        "numeric_string",
                        "boolean_string",
                        "length",
                        "repetition_signal",
                    )
                }
            )
        for mode, flags in score["raw_point_trends"].items():
            row.update({mode + "_" + key: value for key, value in flags.items()})
        summaries.append(row)
        adjacent += [{"run": run, **pair} for pair in score["adjacent_observed"]]
        (target / f"{run}.svg").write_text(
            scan_svg(run, data, total, result["split_manifest"]["qa_validation_rows"])
        )
    for run in SCAN_RUNS:
        full = result["full_scores"].get(run)
        for cohort in ("all", "exclude_zero_change", "nonzero_change", "boolean"):
            bucket = full["cohorts"][cohort] if full else None
            full_rows.append(
                {
                    "run": run,
                    "cohort": cohort,
                    "status": "completed" if full else "awaiting_evaluation",
                    "content_policy_version": CONTENT_VERSION,
                    "total": bucket["strict"]["total"] if bucket else None,
                    **{
                        mode: bucket[mode]["correct"] if bucket else None
                        for mode in (
                            "strict",
                            "loose",
                            "literal_only",
                            "content_supplement",
                        )
                    },
                    "added_vs_original_loose": bucket["added_vs_original_loose"]
                    if bucket
                    else None,
                }
            )
    tables = [
        (
            "timeline.csv",
            timeline,
            [
                "run",
                "step",
                "loss",
                "learning_rate",
                "grad_norm",
                "qa_eval_loss",
                "strict",
                "loose",
                "total",
                "native_checkpoint_published",
            ],
        ),
        ("mid.csv", mid_rows, list(mid_rows[0])),
        ("summary.csv", summaries, list(summaries[0])),
        (
            "adjacent.csv",
            adjacent,
            [
                "run",
                "from_step",
                "to_step",
                "strict_delta",
                "loose_delta",
                "total",
                "skipped_scheduled_points",
            ],
        ),
        ("full-scores.csv", full_rows, list(full_rows[0])),
    ]
    for filename, rows, fields in tables:
        with (target / filename).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(_safe(rows))
    lines += [
        "",
        "## 规则与对象",
        "",
        *["- " + note for note in result["notes"]],
        "",
        "- 末步选型：" + result["selection"]["policy"],
        "- 当前选择状态："
        + result["selection"]["status"]
        + "；分析器不自动选模型、不停训。",
        "- 旧40复核对象固定原full_qa_3e step8000；未来游戏对象另待主选择。",
        "",
        "## 新四组末步全库",
        "",
        "原strict/loose与内容补充/去零同口径，见full-scores.csv；未完成全库保持待评。v2字面分为独立补充，不作自动全语义正确率。",
        "",
        "## 刷新接口",
        "",
        "`uv run python -m train.sft.knowledge.stability_analysis --scope scans`",
        "",
        "默认ROOT保持原轮；只刷新stability/analysis/scans/。不调用GPU、生成器、合并器或服务。",
    ]
    for run, data in result["training"].items():
        if data["nonfinite_training_steps"] or data["nonfinite_qa_eval_steps"]:
            lines.append(
                f"- {run}非有限记录：train steps={data['nonfinite_training_steps']}，QA eval steps={data['nonfinite_qa_eval_steps']}；来自native日志，JSON保留标记、SVG跳过，不按0绘制。"
            )
    (target / "RESULTS.md").write_text("\n".join(lines) + "\n")
    overview = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="4200" viewBox="0 0 1150 4200">'
    ]
    for index, run in enumerate(SCAN_RUNS):
        svg = (
            (target / f"{run}.svg")
            .read_text()
            .replace(
                'viewBox="0 0 1150 1050"',
                f'y="{index * 1050}" viewBox="0 0 1150 1050"',
                1,
            )
        )
        overview.append(svg)
    overview.append("</svg>")
    (target / "overview.svg").write_text("\n".join(overview))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--scope", choices=("originals", "scans"), default="originals")
    args = parser.parse_args(argv)
    try:
        if args.scope == "scans":
            result = collect_scans(args.root)
            emit_scans(result, args.root / "stability/analysis/scans")
        else:
            result = collect(args.root)
            emit(result, args.root / "stability/analysis")
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "scope": args.scope,
                "status": result["status"],
                "full_completed": result["full_completed"],
                "training_runs": len(result["training"]),
                "content_version": CONTENT_VERSION,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
