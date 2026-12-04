"""只读汇总v7 full配对基线；不导入模拟器、模型客户端或推理框架。

逐seed、逐role选择最新未作废summary，保留历史失败与精确作废清单。
缺失结果/usage/时序保持pending；并发吞吐仅采用实际wall或UTC观测窗口。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "log/baseline_v7_full_20261116"
CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")
ASCENSIONS = (0, 5, 10)
SEEDS = tuple(range(20))
ROLES = ("model", "teacher")


def _load(path: Path, issues: list[str]) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        issues.append(f"{path}: {type(exc).__name__}，未将不完整文件计为结果")
        return None


def _number(value: Any) -> int | float | None:
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def valid(run: dict[str, Any]) -> bool:
    """与run_baseline的正常胜亡口径相同；已修复非法输出本身不判整局失败。"""
    return run.get("status") in {"victory", "death"} and run.get("over") is True and run.get("transport_errors", 0) == 0


def exact_mcnemar(model_only: int, teacher_only: int) -> float:
    """双侧精确二项McNemar；没有discordance时p=1，不作连续性近似。"""
    if min(model_only, teacher_only) < 0:
        raise ValueError("discordance计数不能为负")
    n = model_only + teacher_only
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(model_only, teacher_only) + 1)) / 2**n)


def _metric(runs: list[dict[str, Any]], key: str) -> dict[str, Any]:
    values = [value for run in runs if (value := _number(run.get(key))) is not None]
    return {"recorded_games": len(values), "denominator_games": len(runs),
            "total": sum(values) if values else None,
            "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None}


def _usage(runs: list[dict[str, Any]], key: str) -> dict[str, Any]:
    reported, complete = [], []
    for run in runs:
        value = _number(run.get(key))
        if value is None:
            continue
        reported.append(value)
        requests = _number(run.get("requests"))
        paired = _number(run.get("usage_reported_calls"))
        missing = _number(run.get("usage_missing_calls"))
        if missing == 0 or (requests is not None and paired == requests) or run.get("token_totals_complete") is True:
            complete.append(value)
    return {"denominator_games": len(runs), "reported_games": len(reported),
            "complete_games": len(complete), "partial_or_unknown_coverage_games": len(reported) - len(complete),
            "missing_games": len(runs) - len(reported), "reported_total": sum(reported) if reported else None,
            "mean_complete_per_game": statistics.mean(complete) if complete else None,
            "reported_calls": _metric(runs, "usage_reported_calls")["total"],
            "missing_calls": _metric(runs, "usage_missing_calls")["total"]}


def _epoch(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.timestamp() if parsed.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _interval(record: dict[str, Any]) -> tuple[float, float] | None:
    start, end = _epoch(record.get("started_at")), _epoch(record.get("ended_at"))
    return (start, end) if start is not None and end is not None and end > start else None


def _union_seconds(intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    ordered = sorted(intervals)
    start, end = ordered[0]
    for next_start, next_end in ordered[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def _wall(cell_summary: dict[str, Any], attempts: list[dict[str, Any]]) -> tuple[int | float | None, str]:
    direct = _number(cell_summary.get("wall_seconds"))
    if direct:
        return direct, "cell summary.wall_seconds（活跃sessions累计，停机空档不计）"
    if len(attempts) == 1 and (seconds := _number(attempts[0].get("wall_seconds"))):
        return seconds, "单attempt summary.wall_seconds（本次并发wall）"
    intervals = []
    for attempt in attempts:
        segments = attempt.get("sessions") or [attempt]
        for segment in segments:
            interval = _interval(segment)
            if interval is None:
                return None, "pending：缺少完整cell wall或各session起止时间"
            intervals.append(interval)
    return (_union_seconds(intervals), "各attempt活跃session UTC区间并集") if intervals else (None, "pending：缺少并发wall")


def _invalidations(fixes: list[Any], root: Path, issues: list[str]) -> set[tuple[str, str]]:
    result = set()
    for fix in fixes:
        if not isinstance(fix, dict):
            continue
        for item in fix.get("invalidated_attempts", []):
            if not isinstance(item, (str, dict)):
                issues.append("fixes.json包含非string/dict的作废项，未应用该项")
                continue
            path = item if isinstance(item, str) else next((item.get(key) for key in ("relativepath", "relative_path", "path") if item.get(key)), None)
            role = item.get("role") if isinstance(item, dict) else None
            if not isinstance(path, str) or role not in (None, *ROLES):
                issues.append("fixes.json包含无效作废路径或role，未按affected_cells整格丢弃数据")
                continue
            location = Path(path)
            if location.is_absolute():
                try:
                    location = location.relative_to(root)
                except ValueError:
                    issues.append(f"作废路径不在数据root中：{location}")
                    continue
            if location.name == "summary.json":
                location = location.parent
            for target_role in ROLES if role is None else (role,):
                result.add((location.as_posix().rstrip("/"), target_role))
    return result


def _role_stats(history: list[dict[str, Any]], final: list[dict[str, Any]], invalidated: set[tuple[str, str]], role: str) -> dict[str, Any]:
    observed = [item for item in history if isinstance(item["pair"].get(role), dict)]
    runs = [item["pair"][role] for item in final]
    normal = [run for run in runs if valid(run)]
    selected = {(item["location"], role) for item in final}
    failed = [item for item in observed if not valid(item["pair"][role])]
    floor_histograms: dict[str, dict[str, int]] = {}
    for name, selected_runs in (("terminal", normal), ("death", [run for run in normal if run["status"] == "death"]),
                                ("victory", [run for run in normal if run["status"] == "victory"])):
        counts: dict[str, int] = {}
        for run in selected_runs:
            floor = _number(run.get("floor"))
            if floor is not None:
                label = str(int(floor)) if floor == int(floor) else str(floor)
                counts[label] = counts.get(label, 0) + 1
        floor_histograms[name] = dict(sorted(counts.items(), key=lambda item: float(item[0])))
    at_second_boss = [run for run in normal if _number(run.get("floor")) == 46]
    return {"observed_attempt_runs": len(observed), "rerun_attempt_runs": sum(item["attempt"] > 1 for item in observed),
            "final_observed_runs": len(runs),
            "pending_runs": len(SEEDS) - len(runs), "valid_runs": len(normal),
            "wins": sum(run["status"] == "victory" for run in normal) if normal else None,
            "raw_failed_attempts": len(failed) if observed else None,
            "first_attempt_failed_runs": sum(item["attempt"] == 1 for item in failed) if observed else None,
            "superseded_failed_attempts": sum((item["location"], role) not in selected for item in failed) if observed else None,
            "final_failed_runs": sum(not valid(run) for run in runs) if runs else None,
            "rerun_final_failed_runs": sum(item["attempt"] > 1 and not valid(item["pair"][role]) for item in final) if runs else None,
            "invalidated_attempt_runs": sum((item["location"], role) in invalidated for item in observed),
            "exception_attempt_runs": sum(bool(item["pair"][role].get("error_type") or item["pair"][role].get("error_trace"))
                                          or item["pair"][role].get("status") == "error" for item in observed) if observed else None,
            "floor_histograms": floor_histograms,
            "second_boss": {"reached": len(at_second_boss), "denominator": len(normal),
                            "wins": sum(run["status"] == "victory" for run in at_second_boss),
                            "deaths": sum(run["status"] == "death" for run in at_second_boss),
                            "known_floor_games": sum(_number(run.get("floor")) is not None for run in normal)},
            "floors": _metric(normal, "floor"), "requests": _metric(normal, "requests"),
            "input_tokens": _usage(normal, "input_tokens"), "output_tokens": _usage(normal, "output_tokens"),
            "diagnostics": {key: _metric(runs, key) for key in ("requests", "invalid_outputs", "repair_attempts", "repaired_decisions", "fallbacks", "transport_errors")}}


def _cell(root: Path, character: str, ascension: int, invalidated: set[tuple[str, str]], issues: list[str]) -> dict[str, Any]:
    name = f"{character}_A{ascension}"
    directory = root / name
    cell_summary = _load(directory / "summary.json", issues) or {}
    history, attempt_summaries, protocols = [], [], []
    root_protocol = _load(directory / "protocol.json", issues)
    if isinstance(root_protocol, dict):
        protocols.append({"path": str(directory / "protocol.json"), "data": root_protocol})
    attempts = sorted((path for path in directory.glob("attempt-*") if path.is_dir() and path.name[8:].isdigit()),
                      key=lambda path: int(path.name[8:]))
    for attempt in attempts:
        summary = _load(attempt / "summary.json", issues)
        if isinstance(summary, dict):
            attempt_summaries.append(summary)
        protocol = _load(attempt / "protocol.json", issues)
        if isinstance(protocol, dict):
            protocols.append({"path": str(attempt / "protocol.json"), "data": protocol})
        for seed in SEEDS:
            path = attempt / f"seed-{seed:02d}" / "summary.json"
            pair = _load(path, issues)
            if not isinstance(pair, dict):
                continue
            if pair.get("seed") != seed:
                issues.append(f"{path}: seed与目录不符，未计入")
                continue
            history.append({"attempt": int(attempt.name[8:]), "seed": seed,
                            "location": path.parent.relative_to(root).as_posix(), "pair": pair})
    latest: dict[str, dict[int, dict[str, Any]]] = {role: {} for role in ROLES}
    for item in history:
        for role in ROLES:
            if isinstance(item["pair"].get(role), dict) and (item["location"], role) not in invalidated:
                latest[role][item["seed"]] = item
    stats = {role: _role_stats(history, list(latest[role].values()), invalidated, role) for role in ROLES}
    complete = sorted(set(latest["model"]) & set(latest["teacher"]))
    matched = [seed for seed in complete if all(valid(latest[role][seed]["pair"][role]) for role in ROLES)]
    b = sum(latest["model"][seed]["pair"]["model"]["status"] == "victory" and latest["teacher"][seed]["pair"]["teacher"]["status"] != "victory" for seed in matched)
    c = sum(latest["teacher"][seed]["pair"]["teacher"]["status"] == "victory" and latest["model"][seed]["pair"]["model"]["status"] != "victory" for seed in matched)
    wall, wall_basis = _wall(cell_summary, attempt_summaries)
    model_attempts = [item["pair"]["model"] for item in history if isinstance(item["pair"].get("model"), dict)]
    intervals = [interval for run in model_attempts if (interval := _interval(run)) is not None]
    window = max(end for _, end in intervals) - min(start for start, _ in intervals) if intervals else None
    model_timing_complete = bool(model_attempts) and len(intervals) == len(model_attempts)
    return {"cell": name, "character": character, "ascension": ascension, "planned_pairs": len(SEEDS),
            "state": "records_complete" if len(complete) == len(SEEDS) else "partial" if history else "pending",
            "completed_pairs": len(complete), "paired_valid": len(matched), **stats,
            "observed_pair_attempts": len(history), "rerun_pair_attempts": sum(item["attempt"] > 1 for item in history),
            "paired": {"denominator": len(matched), "model_only_wins": b if matched else None,
                       "teacher_only_wins": c if matched else None, "exact_mcnemar_p": exact_mcnemar(b, c) if matched else None},
            "timing": {"active_wall_seconds": wall, "active_wall_basis": wall_basis,
                       "paired_per_hour": len(complete) * 3600 / wall if wall and complete else None,
                       "completed_pairs_denominator": len(complete), "model_observed_attempts": len(model_attempts),
                       "model_timed_attempts": len(intervals), "model_observed_window_seconds": window,
                       "model_observed_attempts_per_hour": len(model_attempts) * 3600 / window if model_timing_complete and window else None},
            "selected": {role: [{"seed": seed, "attempt": item["attempt"], "location": item["location"]} for seed, item in sorted(latest[role].items())] for role in ROLES},
            "observed_model_endpoints": sorted({str(endpoint) for item in history if isinstance(item["pair"].get("model"), dict)
                                                and (endpoint := item["pair"]["model"].get("endpoint") or item["pair"].get("endpoint"))}),
            "protocols": protocols}


def _combine_metric(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    totals = [metric["total"] for metric in metrics if metric["total"] is not None]
    recorded = sum(metric["recorded_games"] for metric in metrics)
    total = sum(totals) if totals else None
    return {"recorded_games": recorded, "denominator_games": sum(metric["denominator_games"] for metric in metrics),
            "total": total, "mean": total / recorded if total is not None and recorded else None}


def _combine_usage(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {key: sum(metric[key] for metric in metrics) for key in
              ("denominator_games", "reported_games", "complete_games", "partial_or_unknown_coverage_games", "missing_games")}
    for key in ("reported_total", "reported_calls", "missing_calls"):
        values = [metric[key] for metric in metrics if metric[key] is not None]
        result[key] = sum(values) if values else None
    result["mean_complete_per_game"] = (sum(metric["mean_complete_per_game"] * metric["complete_games"]
                                              for metric in metrics if metric["complete_games"]) / result["complete_games"]
                                           if result["complete_games"] else None)
    return result


def aggregate_cells(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """逐局计数加权，不平均各格胜率或把缺失usage当0。"""
    result: dict[str, Any] = {}
    for role in ROLES:
        stats = [cell[role] for cell in cells]
        result[role] = {}
        for key in ("wins", "valid_runs", "final_observed_runs", "observed_attempt_runs", "rerun_attempt_runs", "raw_failed_attempts", "first_attempt_failed_runs",
                    "final_failed_runs", "rerun_final_failed_runs", "invalidated_attempt_runs", "exception_attempt_runs"):
            values = [item[key] for item in stats if item[key] is not None]
            result[role][key] = sum(values) if values else None
        result[role]["requests"] = _combine_metric([item["requests"] for item in stats])
        for key in ("input_tokens", "output_tokens"):
            result[role][key] = _combine_usage([item[key] for item in stats])
        result[role]["diagnostics"] = {key: _combine_metric([item["diagnostics"][key] for item in stats])
                                       for key in stats[0]["diagnostics"]} if stats else {}
    result["observed_pair_attempts"] = sum(cell["observed_pair_attempts"] for cell in cells)
    result["rerun_pair_attempts"] = sum(cell["rerun_pair_attempts"] for cell in cells)
    walls = [cell["timing"]["active_wall_seconds"] for cell in cells]
    result["active_wall_seconds"] = sum(walls) if walls and all(value is not None for value in walls) else None
    completed = sum(cell["completed_pairs"] for cell in cells)
    result["paired_per_hour"] = completed * 3600 / result["active_wall_seconds"] if result["active_wall_seconds"] and completed else None
    return result


def build_report(root: str | Path = DEFAULT_ROOT) -> dict[str, Any]:
    """仅查询已保存数据，固定15格/300对；未受影响seed与role不因同格修复被丢弃。"""
    root = Path(root).resolve()
    issues: list[str] = []
    fixes = _load(root / "fixes.json", issues) or []
    if not isinstance(fixes, list):
        issues.append("fixes.json应为list，未使用其作废声明")
        fixes = []
    metadata = _load(root / "metadata.json", issues) or {}
    preflight = _load(root / "preflight.json", issues) or {}
    completion = _load(root / "completion.json", issues) or {}
    invalidated = _invalidations(fixes, root, issues)
    cells = [_cell(root, character, ascension, invalidated, issues) for character in CHARACTERS for ascension in ASCENSIONS]
    if isinstance(metadata, dict) and isinstance(metadata.get("protocols"), dict):
        for cell in cells:
            saved_protocol = metadata["protocols"].get(cell["cell"])
            if isinstance(saved_protocol, dict):
                cell["protocols"].append({"path": str(root / "metadata.json") + "#protocols/" + cell["cell"],
                                          "data": {"protocol": saved_protocol}})
    aggregate = aggregate_cells(cells)
    completed_pairs = sum(cell["completed_pairs"] for cell in cells)
    checks = {}
    if isinstance(completion, dict) and completion:
        expected = {"completed_pairs": completed_pairs, "normal_terminal_games": sum(aggregate[role]["valid_runs"] for role in ROLES),
                    "model_wins": aggregate["model"]["wins"], "model_win_denominator": aggregate["model"]["valid_runs"],
                    "teacher_wins": aggregate["teacher"]["wins"], "teacher_win_denominator": aggregate["teacher"]["valid_runs"],
                    "model_engineering_failures": aggregate["model"]["final_failed_runs"],
                    "teacher_engineering_failures": aggregate["teacher"]["final_failed_runs"],
                    "rerun_games": sum(aggregate[role]["rerun_attempt_runs"] for role in ROLES),
                    "model_requests": aggregate["model"]["requests"]["total"],
                    "model_input_tokens": aggregate["model"]["input_tokens"]["reported_total"],
                    "model_output_tokens": aggregate["model"]["output_tokens"]["reported_total"],
                    "active_pair_wall_seconds": aggregate["active_wall_seconds"]}
        for key, actual in expected.items():
            if key not in completion:
                continue
            saved = completion[key]
            agrees = (math.isclose(actual, saved, abs_tol=1e-6) if key == "active_pair_wall_seconds"
                      and _number(actual) is not None and _number(saved) is not None else actual == saved)
            checks[key] = agrees
            if not agrees:
                issues.append(f"completion.json与逐seed汇总不一致：{key}，保留逐seed计算值")
    return {"root": str(root), "planned_pairs": len(CHARACTERS) * len(ASCENSIONS) * len(SEEDS),
            "completed_pairs": completed_pairs,
            "paired_valid": sum(cell["paired_valid"] for cell in cells), "cells": cells, "aggregate": aggregate,
            "metadata": metadata, "preflight": preflight, "completion": completion, "completion_checks": checks,
            "fixes": fixes, "issues": issues}


def _fmt(value: Any, digits: int = 2) -> str:
    return "pending/缺失" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", "；")


def _win(stats: dict[str, Any]) -> str:
    return f"{stats['wins']}/{stats['valid_runs']}" if stats["valid_runs"] else "pending（无正常有效局）"


def _floor(stats: dict[str, Any]) -> str:
    floors = stats["floors"]
    return f"{_fmt(floors['mean'])}/{_fmt(floors['median'])}（{floors['recorded_games']}/{stats['valid_runs']}局有层数）" if floors["recorded_games"] else "pending/缺失"


def _mean(metric: dict[str, Any]) -> str:
    return f"{_fmt(metric['mean'])}（{metric['recorded_games']}/{metric['denominator_games']}局）" if metric["recorded_games"] else "pending/缺失"


def _tokens(metric: dict[str, Any]) -> str:
    if not metric["denominator_games"]:
        return "pending/缺失"
    mean = f"{_fmt(metric['mean_complete_per_game'])}（{metric['complete_games']}/{metric['denominator_games']}局usage完整）"
    return mean + f"；已报告总数{_fmt(metric['reported_total'], 0)}，{metric['reported_games']}局有记录"


def _champions(report: dict[str, Any]) -> list[tuple[str, Any, str]]:
    result = []
    for metadata, origin in ((report["metadata"], "root/metadata.json"), (report["preflight"], "root/preflight.json")):
        if isinstance(metadata, dict):
            saved = metadata.get("teacher_metadata", metadata.get("teacher_champions", metadata.get("teacher_champion", {})))
            if isinstance(saved, dict):
                for label, champion in saved.items():
                    character = next((name for name in CHARACTERS if label == name or label in {f"{name}_A{asc}" for asc in ASCENSIONS}), None)
                    if character is not None:
                        result.append((character, champion, origin + "#teacher_metadata/" + label))
    for cell in report["cells"]:
        for record in cell["protocols"]:
            data = record["data"]
            nested = data.get("protocol", {})
            teacher = data.get("teacher_metadata", data.get("teacher_champion", nested.get("teacher_metadata", nested.get("teacher_champion"))))
            if teacher:
                result.append((cell["character"], teacher, record["path"]))
    return result


def render_markdown(report: dict[str, Any]) -> str:
    overall = report["aggregate"]
    finished = report["completed_pairs"] == report["planned_pairs"]
    progress = "本轮15格300对已完成" if finished else "本轮分格结果尚未齐全"
    engineering = "；".join(f"{label}工程失败{_fmt(overall[role]['final_failed_runs'])}/{overall[role]['final_observed_runs']}局"
                             for role, label in (("model", "模型"), ("teacher", "老师")) if overall[role]["final_observed_runs"])
    lines = ["# 未训练4B v7 full：全角色分进阶配对基线", "",
             (f"{progress}：模型{_win(overall['model'])}胜，老师{_win(overall['teacher'])}胜（分母各为正常有效局）。"
              "覆盖5角色×A0/A5/A10×评测种子0—19，不含brief比较或训练效果评估。"),
             "首批Ironclad_A0计在这300对中，不重复追加。"
             f"已落盘最终配对结果{report['completed_pairs']}/{report['planned_pairs']}对；双方正常有效配对{report['paired_valid']}/{report['planned_pairs']}对。"
             + engineering + f"；实际重跑{overall['rerun_pair_attempts']}个配对attempt。", "", 
             "## 固定范围与口径", "",
             "- 预登记：未训练Qwen3-4B-Instruct-2507，v7 full，Ironclad/Silent/Defect/Regent/Necrobinder，A0/A5/A10；评测种子0—19禁止入训。",
             "- 正常Neow开局，双方agent；NOSL/beliefdraw，共用同配置CombatTeacher；默认标准9事件排除。实际预算与冠军weights/features以保存protocol/metadata为证，缺少记录标pending。",
             "- 部署方案为4 endpoints：GPU5→18101、GPU0→18110、GPU1→18111、GPU2→18112；不从方案推断这些服务当前均已运行。",
             "- 胜局分母：status为victory/death、over=true且transport_errors=0的最终有效局；正常死亡计有效局。已修复非法输出/fallback单列，本身不使终局失效。",
             "- 层数平均/中位仅纳入正常有效局中有floor的局；请求均值仅纳入正常有效模型局中有requests的局。每项括号注明有记录局数/对应有效局数。",
             "- v0.111.0引擎在asc>=10启用终幕双Boss：A10正常终点可到46层，A0/A5通关为45层。保留真实floor，不将46改为45；46层表示已走到第二Boss，跨进阶不能用中位层数高低直接判断强弱。" ,
             "- 每局token均值只用usage完整的正常有效模型局；已报告总数仅累加已知值，缺失不补0。reasoning属于output，不再次相加；本地token估计不替代真实服务usage。",
             "- 配对/小时=最终已落盘配对结果数/cell活跃执行wall，包含工程失败结果及重跑耗时；wall从保存时序取得，停机空档不计。绝不用sum单局elapsed代替并发wall。",
             "- 模型观测attempt/小时=有完整起止时间的全部模型执行attempt数/(max ended_at-min started_at)。窗口包含排队、战斗、teacher间隙以及跨session停机空档，含工程失败/作废attempt；这是模型端观测吞吐，非纯推理服务产能。时间未全记录时不推算。", "",
             "## 15格最终结果（层数：平均/中位）", "",
             "| 角色/进阶 | 配对落盘/20 | 模型胜/有效局 | 老师胜/有效局 | 模型层数 | 老师层数 | 模型最终工程失败/已观察局 | 老师最终工程失败/已观察局 | 配对/小时 |",
             "| --- | ---: | --- | --- | --- | --- | --- | --- | --- |"]
    for cell in report["cells"]:
        model, teacher = cell["model"], cell["teacher"]
        failures = [f"{_fmt(stats['final_failed_runs'])}/{stats['final_observed_runs']}" if stats["final_observed_runs"] else "pending" for stats in (model, teacher)]
        lines.append(f"| {cell['cell']} | {cell['completed_pairs']}/20 | {_win(model)} | {_win(teacher)} | {_floor(model)} | {_floor(teacher)} | {failures[0]} | {failures[1]} | {_fmt(cell['timing']['paired_per_hour'])} |")
    lines += ["", "## 模型成本与时序", "",
              "| 角色/进阶 | 请求/有效模型局 | 服务输入token/完整usage局 | 服务输出token/完整usage局 | cell活跃wall秒（完成对数） | 模型观测窗口秒（完整时间attempt/全部attempt） | 模型观测attempt/小时 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for cell in report["cells"]:
        stats, timing = cell["model"], cell["timing"]
        lines.append(f"| {cell['cell']} | {_mean(stats['requests'])} | {_tokens(stats['input_tokens'])} | {_tokens(stats['output_tokens'])} | {_fmt(timing['active_wall_seconds'], 6)}（{cell['completed_pairs']}对） | {_fmt(timing['model_observed_window_seconds'])}（{timing['model_timed_attempts']}/{timing['model_observed_attempts']}） | {_fmt(timing['model_observed_attempts_per_hour'])} |")
    lines += ["", "### 全部模型局的真实服务成本", "",
              f"请求合计{_fmt(overall['model']['requests']['total'])}次；每局{_mean(overall['model']['requests'])}次。",
              f"输入token：{_tokens(overall['model']['input_tokens'])}；输出token：{_tokens(overall['model']['output_tokens'])}。",
              (f"15格累计活跃wall {_fmt(overall['active_wall_seconds'], 6)}秒，配对吞吐{_fmt(overall['paired_per_hour'])}对/小时；"
               "按上述各cell实测并发wall累计，不是单局elapsed之和，也不包含cell之间停机空档。") ]
    lines += ["", "## 历史失败与重跑", "",
              "每行分母是该role已保存的原始attempt数；最终失败分母是该role最终已观察局数。作废结果不参与最终成绩，未受影响seed/role仍保留。", "",
              "| 角色/进阶·role | 历史全部工程失败/attempt | attempt01工程失败 | 被后续替代的工程失败 | 最终失败/最终已观察局 | 重跑后最终失败 | 作废attempt数 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for cell in report["cells"]:
        for role in ROLES:
            stats = cell[role]
            if not stats["observed_attempt_runs"]:
                continue
            lines.append(f"| {cell['cell']}·{role} | {_fmt(stats['raw_failed_attempts'])}/{stats['observed_attempt_runs']} | {_fmt(stats['first_attempt_failed_runs'])} | {_fmt(stats['superseded_failed_attempts'])} | {_fmt(stats['final_failed_runs'])}/{stats['final_observed_runs']} | {_fmt(stats['rerun_final_failed_runs'])} | {stats['invalidated_attempt_runs']} |")
    lines += ["", "## 非法输出、修复与fallback", "", "分母为最终已观察模型局；计数含最终工程失败局，不与正常死亡混同。此处fallback是模型解析失败后的战略动作兜底，不是战斗HeuristicPolicy fallback；字段缺失保持pending。", "",
              "| 角色/进阶 | 已观察模型局 | 请求 | 非法输出 | 修复请求 | 成功修复决策 | 模型解析fallback | 传输错误 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell in report["cells"]:
        stats = cell["model"]
        if stats["final_observed_runs"]:
            counts = [f"{_fmt(value['total'])}（{value['recorded_games']}/{value['denominator_games']}局有记录）" for value in stats["diagnostics"].values()]
            lines.append(f"| {cell['cell']} | {stats['final_observed_runs']} | " + " | ".join(counts) + " |")
    diagnostic_totals = overall["model"]["diagnostics"]
    lines.append("\n合计：" + "；".join(f"{key}={_fmt(metric['total'])}（{metric['recorded_games']}/{metric['denominator_games']}局有记录）"
                                     for key, metric in diagnostic_totals.items()) + "。")
    lines += ["", "## 配对discordance与exact McNemar", "", "仅纳入双方均正常有效的相同seed；双侧精确检验，不在15格之间挑选显著结果作总体结论。", "",
              "| 角色/进阶 | 有效配对数 | 仅模型胜 | 仅老师胜 | 双侧exact p |", "| --- | --- | --- | --- | --- |"]
    for cell in report["cells"]:
        paired = cell["paired"]
        lines.append(f"| {cell['cell']} | {paired['denominator']} | {_fmt(paired['model_only_wins'])} | {_fmt(paired['teacher_only_wins'])} | {_fmt(paired['exact_mcnemar_p'], 6)} |")
    lines += ["", "## 老师分层观察（描述性）", "", "每格最多20局。以下仅描述各角色同进阶的当前胜局与中位层数；未完成格不参与排序，不将本轮样本排序解释为总体强弱。"]
    for ascension in ASCENSIONS:
        candidates = [cell for cell in report["cells"] if cell["ascension"] == ascension
                      and cell["teacher"]["final_observed_runs"] == len(SEEDS) and cell["teacher"]["valid_runs"]]
        candidates.sort(key=lambda cell: cell["teacher"]["wins"] / cell["teacher"]["valid_runs"])
        descriptions = [f"{cell['character']} {_win(cell['teacher'])}胜，中位{_fmt(cell['teacher']['floors']['median'])}层（{cell['teacher']['floors']['recorded_games']}局有层数）" for cell in candidates]
        lines.append(f"- A{ascension}：" + ("；".join(descriptions) if descriptions else "pending：尚无20局最终记录齐全的老师格，不比较部分结果") + "。")
    lines += ["", "## A10低胜格：死亡层数与第二Boss到达", "",
              ("五个A10格全部列出，未按事后阈值筛选。这些是PPO战略＋共享MCTS战斗的整局成绩，低整局胜率不能单独归因于PPO战略。"
               "到达第二Boss仅按老师正常终局floor=46计数；分母为该格正常有效老师局，另列到达后的胜亡。"), "",
              "| A10格 | 老师胜/有效局 | 死亡楼层分布（层:局数） | 到第二Boss/有效局 | 到达后胜/到达局 | 到达后死/到达局 |", "| --- | --- | --- | --- | --- | --- |"]
    for cell in report["cells"]:
        if cell["ascension"] != 10:
            continue
        stats = cell["teacher"]
        boss = stats["second_boss"]
        histogram = "、".join(f"{floor}:{count}" for floor, count in stats["floor_histograms"]["death"].items())
        if not stats["valid_runs"]:
            histogram = "pending：无正常有效局"
        elif not histogram:
            histogram = "无已记录死亡层数"
        reached = f"{boss['reached']}/{boss['denominator']}（{boss['known_floor_games']}局有层数）" if boss["denominator"] else "pending"
        wins = f"{boss['wins']}/{boss['reached']}" if boss["reached"] else "无到达记录"
        deaths = f"{boss['deaths']}/{boss['reached']}" if boss["reached"] else "无到达记录"
        lines.append(f"| {cell['cell']} | {_win(stats)} | {histogram} | {reached} | {wins} | {deaths} |")
    lines += ["", "## 冠军weights/features与实际协议", "", "| 角色 | weights/model_path | features | sha256 | 来源 |", "| --- | --- | --- | --- | --- |"]
    champions = _champions(report)
    seen = set()
    for character, data, source in champions:
        if not isinstance(data, dict):
            continue
        fingerprint = (character, json.dumps(data, sort_keys=True))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        lines.append(f"| {character} | {_escape(data.get('model_path', data.get('weights', 'pending')))} | {_escape(repr(data.get('features', 'pending')))} | {_escape(data.get('sha256', 'pending'))} | {_escape(source)} |")
    for character in CHARACTERS:
        if not any(item[0] == character for item in seen):
            lines.append(f"| {character} | pending | pending | pending | 尚无已保存冠军metadata |")
    lines += ["", "保存协议摘录只读原值；未保存字段为pending。首批旧协议字段不回写覆盖，实际服务/冠军证据结合root metadata、preflight及逐局记录核对。"]
    observed_endpoints = sorted({endpoint for cell in report["cells"] for endpoint in cell["observed_model_endpoints"]})
    lines.append("逐局摘要实际记录的模型endpoint：" + ("、".join(observed_endpoints) if observed_endpoints else "pending") + "。")
    if isinstance(report["metadata"], dict):
        metadata_fields = ("model", "client", "game", "game_version", "search", "neow_start", "decision_mode", "teacher_decision_mode",
                           "excluded_events", "event_exclusions", "base_urls", "endpoints", "gpu_mapping", "workers", "sampling", "sampling_evidence")
        saved_metadata = {key: report["metadata"][key] for key in metadata_fields if key in report["metadata"]}
        if saved_metadata:
            lines += ["\n来源：root/metadata.json\n", "```json", json.dumps(saved_metadata, ensure_ascii=False, indent=2), "```"]
    seen_protocols = set()
    for cell in report["cells"]:
        for record in cell["protocols"]:
            protocol = record["data"].get("protocol", record["data"])
            excerpt = {key: protocol.get(key, "pending") for key in ("game_version", "model", "client", "game", "search", "reference", "neow_start", "decision_mode", "teacher_decision_mode", "excluded_events", "base_urls", "workers", "sampling")}
            encoded = json.dumps(excerpt, ensure_ascii=False, sort_keys=True)
            if encoded not in seen_protocols:
                seen_protocols.add(encoded)
                lines += [f"\n来源：`{record['path']}`\n", "```json", json.dumps(excerpt, ensure_ascii=False, indent=2), "```"]
    if not seen_protocols:
        lines.append("pending：尚无cell/attempt protocol.json。")
    lines += ["", "## 预检与采样证据", ""]
    evidence = {key: report["preflight"][key] for key in ("status", "checked_at", "sampling", "sampling_evidence", "endpoints", "base_urls", "server_model")
                if isinstance(report["preflight"], dict) and key in report["preflight"]}
    if evidence:
        lines += ["来源：root/preflight.json；只引用已保存预检，不重新请求服务。", "```json", json.dumps(evidence, ensure_ascii=False, indent=2), "```"]
    else:
        lines.append("pending：尚无已保存预检/采样证据。")
    lines += ["", "## 本轮工程补齐与诊断", "",
              "- reference原缺少floor，现直接记录真实env.floor；报告不以steps推估楼层，也不把A10的46层改成45层。",
              "- 各role保存UTC started_at/ended_at与elapsed_seconds；cell/session记录UTC起止与实际并发wall，resume累加活跃session，停机空档不计。",
              "- eval.error_trace仅保存filename/lineno/function，不落异常正文；run_game与配对执行边界保存脱敏trace，供运行异常归因。"]
    exceptions = [overall[role]["exception_attempt_runs"] for role in ROLES]
    if finished and all(value == 0 for value in exceptions) and all(overall[role]["raw_failed_attempts"] == 0 for role in ROLES):
        lines.append(f"- 本轮全部{sum(overall[role]['observed_attempt_runs'] for role in ROLES)}局运行摘要未记录引擎崩溃、非法状态或其它运行异常；双方工程失败均为0。模型输出repair/fallback另表计数，不归作引擎失败。")
    lines.append(f"- 实际重跑{overall['rerun_pair_attempts']}个配对attempt；作废模型/老师attempt分别为{overall['model']['invalidated_attempt_runs']}/{overall['teacher']['invalidated_attempt_runs']}个（此处为计数，非比例）。")
    lines += ["", "## 修复与受影响attempt", ""]
    if report["fixes"]:
        for fix in report["fixes"]:
            if isinstance(fix, dict):
                lines.append(f"- {_escape(fix.get('id', '未命名'))}：{_escape(fix.get('description', 'pending'))}；affected_cells={_escape(fix.get('affected_cells', []))}；affected_seeds={_escape(fix.get('affected_seeds', []))}；invalidated_attempts={_escape(fix.get('invalidated_attempts', []))}。")
    else:
        lines.append("本轮没有root/fixes.json中的受影响结果作废声明；重跑数量以上述实际attempt记录为准。")
    lines += ["", "## 运行收尾记录", ""]
    completion = report["completion"]
    if isinstance(completion, dict) and completion:
        lines.append("来源：root/completion.json；只读收尾记录，不重新检测或操作服务/GPU。")
        if report["completion_checks"]:
            lines.append(f"已核对{sum(report['completion_checks'].values())}/{len(report['completion_checks'])}项收尾计数与逐seed汇总一致。")
        lifecycle = {key: completion[key] for key in ("stopped_profiles", "retained_profile", "retained_profile_health", "post_stop_gpu_memory_mib") if key in completion}
        lines += ["```json", json.dumps(lifecycle, ensure_ascii=False, indent=2), "```"]
    else:
        lines.append("pending：尚无已保存completion.json收尾记录。")
    lines += ["", "## 读取状态", "", f"数据root：`{report['root']}`。只按逐seed summary.json与精确作废清单汇总，不以cell aggregate替代缺失原局。"]
    lines.extend(f"- {_escape(issue)}" for issue in report["issues"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, help="仅在需要时写入Markdown；默认输出stdout，不改数据文件")
    args = parser.parse_args(argv)
    text = render_markdown(build_report(args.root))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
