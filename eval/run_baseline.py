"""固定协议的小批量配对基线；每个环境由一个顺序执行者独占。"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.error_trace import error_trace
from eval.llm_client import OpenAIClient, mock_reply, parse_base_urls
from eval.run_game import run_game
from eval.usage import request_usage, summarize_usage
from sim.env import CombatTeacher, SpireEnv, Teacher
from sim.observation import MAP_LAYOUTS

PROTOCOL = Path(__file__).parent / "protocols/qwen3_4b_a0_v7_full.json"
TERMINAL = {"victory", "death"}


def effective_client(protocol: dict[str, Any]) -> dict[str, Any]:
    """旧协议未写timeout时沿用60秒，显式值（含v6的300秒）保持原样。"""
    return {"timeout": 60, **protocol["client"]}


def effective_game(protocol: dict[str, Any]) -> dict[str, Any]:
    """旧协议缺字段时保持独立请求和旧地图／字段布局。"""
    return {
        "input_mode": "independent", "map_layout": "full", "stable_order": False, "stable_map": False,
        "context_budget_tokens": 16384, "server_max_model_len": 16384,
        "max_output_tokens": protocol["client"]["max_tokens"],
        "tokenizer_path": "models/Qwen3-4B-Instruct-2507",
        "auto_single_action": False,
        **protocol["game"],
    }


def reset_protocol_env(seed: int, protocol: dict[str, Any], *, decision_mode: str, model_side: bool) -> SpireEnv:
    """复用配对评测与日志重放开局；只有模型侧可启用新增的玩家选择。"""
    return SpireEnv().reset(
        seed, protocol["character"], protocol["ascension"], protocol["game_version"],
        neow_start=protocol["neow_start"], mode=decision_mode, interactive_stolen_card_reward=model_side,
        player_choices=model_side and protocol.get("player_choices", False),
    )


def save(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def log_metrics(path: Path) -> dict[str, Any]:
    """直接读真实外部响应计数；reasoning等子项已包含在completion_tokens，不再相加。"""
    metrics: dict[str, Any] = {"auto_steps": 0, "requests": 0, "invalid_outputs": 0, "repair_attempts": 0, "repaired_decisions": 0,
                                   "fallbacks": 0, "transport_errors": 0, "usage_missing_calls": 0}
    inputs, outputs, latencies = [], [], []
    usage_records = []
    paired_usage_calls = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            kind = row.get("类型")
            if kind in ("模型输出", "请求失败"):
                metrics["requests"] += 1
                metrics["repair_attempts"] += int(row.get("尝试") == 2)
                response = row.get("外部响应", {})
                usage_records.append({"step": row.get("步"), "attempt": row.get("尝试"), **request_usage(row)})
                latencies.append(response.get("latency_seconds", row.get("耗时秒", 0)))
                if kind == "模型输出":
                    usage = response.get("usage") or {}
                    inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
                    if type(inp) is int:
                        inputs.append(inp)
                    if type(out) is int:
                        outputs.append(out)
                    if type(inp) is int and type(out) is int:
                        paired_usage_calls += 1
                    else:
                        metrics["usage_missing_calls"] += 1
                else:
                    metrics["transport_errors"] += 1
                    metrics["usage_missing_calls"] += 1
            metrics["auto_steps"] += int(kind == "自动执行")
            metrics["invalid_outputs"] += int(kind == "非法输出")
            if kind == "战略执行":
                metrics["fallbacks"] += int(row["来源"].endswith("fallback"))
                metrics["repaired_decisions"] += int(row["来源"] == "repaired_model")
    return {**metrics, **summarize_usage(usage_records), "input_tokens": sum(inputs) if inputs else None,
            "output_tokens": sum(outputs) if outputs else None, "usage_reported_calls": paired_usage_calls,
            "request_latency_seconds": sum(latencies) if latencies else None,
            "mean_request_latency_seconds": sum(latencies) / len(latencies) if latencies else None}


def reference(env: SpireEnv, protocol: dict[str, Any], path: Path, *,
              diagnostic_clairvoyant: bool = False, diagnostic_solver: Any = None,
              on_step: Any = None) -> dict[str, Any]:
    """可独立重跑老师：PPO只做战略，战斗与模型共用同类CombatTeacher；日志拒绝覆盖。

    diagnostic_clairvoyant仅供战斗上限诊断实验：要求进程已设STS2_RUNAI_HONEST=0，
    结果不得进入模型输入、训练标签或正式评测。diagnostic_solver同为诊断开关：传入
    sim.combat_solver.SolverCombatAgent时战斗改由上帝视角整场求解器执行，PPO战略不变。
    on_step(env, phase, actor)在每步执行后调用，只读记录。
    """
    honest = os.getenv("STS2_RUNAI_HONEST")
    if diagnostic_clairvoyant and diagnostic_solver is not None:
        raise ValueError("两个诊断开关不能同时启用")
    if diagnostic_clairvoyant:
        if honest != "0":
            raise ValueError("上帝视角诊断须在进程内设STS2_RUNAI_HONEST=0")
    elif honest not in (None, "belief"):
        raise ValueError("仅允许诚实beliefdraw搜索")
    combat_label = "上帝视角CombatTeacher（诊断）" if diagnostic_clairvoyant else "诚实CombatTeacher"
    budget = protocol["game"]
    teacher = Teacher(seed=protocol["combat_teacher_seed"], sims=budget["sims"], boss_sims=budget["boss_sims"])
    combat: Any
    if diagnostic_solver is not None:
        combat, combat_label = diagnostic_solver, "上帝视角整场求解器（诊断）"
    else:
        combat = CombatTeacher(seed=0, sims=budget["sims"], boss_sims=budget["boss_sims"])
    started, steps, status = time.monotonic(), 0, "max_steps"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"类型": "开始", "decision_mode": env.mode}, ensure_ascii=False) + "\n")
        while steps < budget["max_steps"] and not env.is_over:
            phase = env.phase
            agent = combat if env.in_combat else teacher
            if agent.step(env) is None:
                raise RuntimeError("老师没有执行合法动作")
            steps += 1
            actor = combat_label if agent is combat else "PPO战略"
            stream.write(json.dumps({"类型": "老师执行", "decision_mode": env.mode, "步": steps, "阶段": phase, "层数": env.floor,
                                     "执行者": actor}, ensure_ascii=False) + "\n")
            if on_step is not None:
                on_step(env, phase, actor)
        if env.is_over:
            status = "victory" if env.won else "death"
        result = {"status": status, "decision_mode": env.mode, "over": env.is_over,
                  "won": env.won, "floor": env.floor, "steps": steps,
                  "elapsed_seconds": time.monotonic() - started, "transport_errors": 0}
        stream.write(json.dumps({"类型": "结束", **result}, ensure_ascii=False) + "\n")
    return result


def run_pair(task: tuple[int, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    seed, protocol, config = task
    directory = Path(config["output"]) / f"seed-{seed:02d}"
    directory.mkdir()
    endpoint = config.get("endpoint", config.get("base_url"))
    modes = {"decision_mode": protocol.get("decision_mode", "parity"),
             "teacher_decision_mode": protocol.get("teacher_decision_mode", "parity")}
    pair: dict[str, Any] = {"seed": seed, "endpoint": endpoint, **modes}
    for role in ("model", "teacher"):
        decision_mode = modes["decision_mode" if role == "model" else "teacher_decision_mode"]
        client = None
        env = None
        started = time.monotonic()
        started_at = datetime.now(UTC).isoformat()
        try:
            env = reset_protocol_env(seed, protocol, decision_mode=decision_mode, model_side=role == "model")
            decision_mode = env.mode
            pair["decision_mode" if role == "model" else "teacher_decision_mode"] = decision_mode
            if role == "teacher":
                pair[role] = reference(env, protocol, directory / "teacher.jsonl")
            else:
                if config["mode"] == "api":
                    if endpoint is None:
                        raise ValueError("api模式需要选定endpoint")
                    client = OpenAIClient(base_url=endpoint, model=config["model"],
                                          api_key=config["key"], **effective_client(protocol))
                with (directory / "model.jsonl").open("x", encoding="utf-8") as stream:
                    game = effective_game(protocol)
                    pair[role] = run_game(env, client or mock_reply, stream, endpoint=endpoint, **game)
        except Exception as exc:  # noqa: BLE001 — 每局异常与胜亡区分，异常正文可能含密钥。
            pair[role] = {"status": "error", "over": False, "won": False,
                          "floor": env.floor if env is not None else None,
                          "error_type": type(exc).__name__, "error_trace": error_trace(exc)}
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception as exc:  # noqa: BLE001 — 不落包含凭据的异常正文。
                    pair[role].update(status="error", error_type=type(exc).__name__)
        pair[role].update(started_at=started_at, ended_at=datetime.now(UTC).isoformat())
        pair[role].setdefault("elapsed_seconds", time.monotonic() - started)
        pair[role]["decision_mode"] = decision_mode
        pair[role]["endpoint"] = endpoint if role == "model" else None
        if role == "model" and (directory / "model.jsonl").exists():
            pair[role].update(log_metrics(directory / "model.jsonl"))
    save(directory / "summary.json", pair)
    return pair


def parallel_pairs(
    tasks: list[tuple[int, dict[str, Any], dict[str, Any]]], workers: int
) -> list[dict[str, Any]]:
    """每局独占环境和客户端；按地址限制活跃局数，不在请求之间切换地址。"""
    if workers == 1:
        return list(map(run_pair, tasks))
    queues: dict[str | None, deque[tuple[int, dict[str, Any], dict[str, Any]]]] = {}
    for task in tasks:
        queues.setdefault(task[2]["endpoint"], deque()).append(task)
    if not queues:
        return []
    # 最多ceil(workers/地址数)个活跃局/地址；主进程调度，无跨进程锁。
    quota = (workers + len(queues) - 1) // len(queues)
    active = dict.fromkeys(queues, 0)
    pairs = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {}
        while any(queues.values()) or jobs:
            while len(jobs) < workers:
                available = [url for url, queue in queues.items() if queue and active[url] < quota]
                if not available:
                    break
                endpoint = min(available, key=lambda url: active[url])
                task = queues[endpoint].popleft()
                jobs[pool.submit(run_pair, task)] = task
                active[endpoint] += 1
            done, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for future in done:
                seed, _protocol, config = jobs.pop(future)
                active[config["endpoint"]] -= 1
                try:
                    pairs.append(future.result())
                except Exception as exc:  # noqa: BLE001 — 进程异常不算正常胜亡。
                    failure = {"status": "error", "over": False, "won": False, "error_type": type(exc).__name__}
                    decision_mode = _protocol.get("decision_mode", "parity")
                    teacher_mode = _protocol.get("teacher_decision_mode", "parity")
                    pairs.append({"seed": seed, "endpoint": config["endpoint"],
                                  "decision_mode": decision_mode, "teacher_decision_mode": teacher_mode,
                                  "model": {**failure, "endpoint": config["endpoint"], "decision_mode": decision_mode},
                                  "teacher": {**failure, "endpoint": None, "decision_mode": teacher_mode}})
    return pairs


def valid(run: dict[str, Any]) -> bool:
    return run.get("status") in TERMINAL and run.get("over") is True and run.get("transport_errors", 0) == 0


def aggregate(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for role in ("model", "teacher"):
        runs = [pair[role] for pair in pairs]
        complete = [run for run in runs if valid(run)]
        wins = sum(run["status"] == "victory" for run in complete)
        result[role] = {"attempted_runs": len(runs), "terminal_runs": sum(r.get("status") in TERMINAL and r.get("over") is True for r in runs),
                        "valid_terminal_runs": len(complete), "failed_runs": len(runs) - len(complete),
                        "wins": wins, "win_rate_denominator": len(complete), "win_rate": wins / len(complete) if complete else None}
        if role == "model":
            for key in ("context_resets", "auto_steps", "requests", "invalid_outputs", "repair_attempts", "repaired_decisions", "fallbacks", "transport_errors", "usage_missing_calls", "usage_reported_calls", "input_tokens", "output_tokens", "request_latency_seconds",
                        "server_cached_tokens", "server_output_tokens", "server_reasoning_tokens",
                        "cached_tokens_reported_calls", "cached_tokens_missing_calls",
                        "output_tokens_reported_calls", "output_tokens_missing_calls",
                        "reasoning_tokens_reported_calls", "reasoning_tokens_missing_calls"):
                values = [r[key] for r in runs if r.get(key) is not None]
                result[role][key] = sum(values) if values else None
            count = result[role]["requests"]
            latency = result[role]["request_latency_seconds"]
            result[role]["mean_request_latency_seconds"] = latency / count if count and latency is not None else None
            result[role]["token_totals_complete"] = bool(count and result[role]["usage_reported_calls"] == count)
    matched = [p for p in pairs if valid(p["model"]) and valid(p["teacher"])]
    result["paired"] = {"denominator": len(matched), "model_only_wins": sum(p["model"]["won"] and not p["teacher"]["won"] for p in matched),
                        "teacher_only_wins": sum(p["teacher"]["won"] and not p["model"]["won"] for p in matched)}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "api"), default="api")
    parser.add_argument("--decision-mode", choices=("agent", "parity"))
    parser.add_argument("--teacher-decision-mode", choices=("agent", "parity"))
    parser.add_argument("--workers", type=int, choices=range(1, 129))
    parser.add_argument("--seeds", default="0-19", help="协议种子的子集，例如0或0,1或0-3")
    parser.add_argument("--output", type=Path, required=True, help="新建结果目录，不覆盖旧结果")
    parser.add_argument("--base-url", action="append", help="兼容API地址，可重复或逗号分隔")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--key-file", type=Path, help="密钥文件内容；或使用OPENAI_API_KEY环境变量")
    parser.add_argument("--protocol", type=Path, help="协议JSON；默认使用v7_full，双方agent")
    parser.add_argument("--auto-single-action", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--input-mode", choices=("independent", "conversation"))
    parser.add_argument("--map-layout", choices=MAP_LAYOUTS)
    parser.add_argument("--stable-order", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--stable-map", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--context-budget-tokens", type=int)
    parser.add_argument("--server-max-model-len", type=int)
    parser.add_argument("--max-output-tokens", "--max-tokens", type=int)
    parser.add_argument("--tokenizer-path")
    args = parser.parse_args(argv)
    protocol = json.loads((args.protocol or PROTOCOL).read_text(encoding="utf-8"))
    for field in ("decision_mode", "teacher_decision_mode"):
        override = getattr(args, field)
        protocol[field] = override if override is not None else protocol.get(field, "parity")
        if protocol[field] not in {"agent", "parity"}:
            parser.error(f"{field}必须是agent或parity")
    modes = {field: protocol[field] for field in ("decision_mode", "teacher_decision_mode")}
    args.workers = args.workers if args.workers is not None else protocol.get("workers", 2)
    if type(args.workers) is not int or not 1 <= args.workers <= 128:
        parser.error("workers必须是1—128的整数")
    base_urls = parse_base_urls(
        args.base_url if args.base_url is not None else protocol.get("base_urls", os.getenv("OPENAI_BASE_URL"))
    )
    protocol["base_urls"] = base_urls
    protocol["workers"] = args.workers
    protocol["client"] = effective_client(protocol)
    protocol["game"] = effective_game(protocol)
    for key in ("auto_single_action", "input_mode", "map_layout", "stable_order", "stable_map", "context_budget_tokens", "server_max_model_len", "max_output_tokens", "tokenizer_path"):
        value = getattr(args, key)
        if value is not None:
            protocol["game"][key] = value
    if protocol["game"]["map_layout"] not in MAP_LAYOUTS:
        parser.error("map_layout必须是full、brief或compact")
    if args.max_output_tokens is not None:
        protocol["client"]["max_tokens"] = args.max_output_tokens
    if min(protocol["game"]["context_budget_tokens"], protocol["game"]["server_max_model_len"], protocol["game"]["max_output_tokens"]) <= 0:
        parser.error("上下文和输出预算必须为正整数")
    if protocol["game"]["max_output_tokens"] != protocol["client"]["max_tokens"]:
        parser.error("game.max_output_tokens必须与client.max_tokens一致")
    try:
        if "-" in args.seeds:
            first, last = map(int, args.seeds.split("-"))
            seeds = list(range(first, last + 1))
        else:
            seeds = [int(s) for s in args.seeds.split(",")]
        if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(protocol["seeds"]):
            raise ValueError
    except ValueError:
        parser.error("seeds必须是0—19内不重复的非空子集")
    key = args.key_file.read_text().strip() if args.key_file else os.getenv("OPENAI_API_KEY")
    if args.mode == "api" and not all((base_urls, args.model, key)):
        parser.error("api模式须配置base_url、model和key-file或OPENAI_API_KEY")
    if os.getenv("STS2_RUNAI_HONEST") not in (None, "belief"):
        parser.error("仅允许诚实搜索，STS2_RUNAI_HONEST须未设置或为belief")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {"output": str(args.output), "mode": args.mode, "model": args.model, "key": key}
    # 在preflight前按请求列表位置分配，后续并发阶段继续原轮询序列。
    tasks = [(seed, protocol, {**config, "endpoint": base_urls[index % len(base_urls)] if base_urls else None})
             for index, seed in enumerate(seeds)]
    save(args.output / "protocol.json", {"protocol": protocol, "requested_seeds": seeds,
                                       "workers": args.workers, "mode": args.mode, "server_model": args.model, **modes})
    # 首种子必须先顺序验证；其余任务不共享环境或客户端。
    started = time.monotonic()
    started_at = datetime.now(UTC).isoformat()
    pairs = [run_pair(tasks[0])]
    preflight_ok = all(valid(pairs[0][role]) for role in ("model", "teacher"))
    if preflight_ok and len(seeds) > 1:
        pairs.extend(parallel_pairs(tasks[1:], args.workers))
    pairs.sort(key=lambda pair: seeds.index(pair["seed"]))
    summary: dict[str, Any] = {"protocol": protocol, "mode": args.mode, "server_model": args.model, **modes,
               "requested_seeds": seeds, "workers": args.workers, "preflight_ok": preflight_ok,
               "skipped_seeds": seeds[len(pairs):], "runs": pairs, "aggregate": aggregate(pairs),
               "started_at": started_at, "ended_at": datetime.now(UTC).isoformat(),
               "wall_seconds": time.monotonic() - started}
    save(args.output / "summary.json", summary)
    lines = [protocol["interpretation"],
             f"游戏decision mode：模型={modes['decision_mode']}，老师={modes['teacher_decision_mode']}。",
             "胜率分母为无传输故障的正常胜亡局；异常／预算耗尽单列。"]
    for role, label in (("model", "模型"), ("teacher", "老师")):
        stats = summary["aggregate"][role]
        lines.append(f"{label}：胜利{stats['wins']}/{stats['win_rate_denominator']}局，工程失败{stats['failed_runs']}/{stats['attempted_runs']}局。")
    model_stats = summary["aggregate"]["model"]
    lines.append(f"模型usage已报告{model_stats['usage_reported_calls']}/{model_stats['requests']}次请求；输入token={model_stats['input_tokens']}，输出token={model_stats['output_tokens']}（仅累加已报告usage，reasoning子项不重复相加）。")
    lines.append(f"地图布局={protocol['game']['map_layout']}；服务器缓存token={model_stats['server_cached_tokens']}（已报告{model_stats['cached_tokens_reported_calls']}/{model_stats['requests']}次）；服务器输出token={model_stats['server_output_tokens']}（已报告{model_stats['output_tokens_reported_calls']}/{model_stats['requests']}次）。")
    report = "\n".join(lines) + "\n"
    (args.output / "report.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    return int(not preflight_ok or any(not valid(p[role]) for p in pairs for role in ("model", "teacher")))


if __name__ == "__main__":
    raise SystemExit(main())
