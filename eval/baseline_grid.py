"""未训练4B v7 full的15单元顺序配对基线；仅单元内部使用20 workers。

例：uv run python -m eval.baseline_grid --skip-completed --resume --key-file <密钥文件>
重跑：--cells Silent_A5 --attempt 2 --seeds 3,7；不会覆盖attempt-01。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval import run_baseline as baseline
from sim.env import EXCLUDED_EVENT_IDS, SpireEnv, Teacher, teacher_champion_config

ROOT = Path("log/baseline_v7_full_20261116")
PROTOCOL_DIR = Path(__file__).parent / "protocols/qwen3_4b_v7_full_grid"
CHARACTERS = ("Ironclad", "Silent", "Regent", "Necrobinder", "Defect")
ASCENSIONS = (0, 5, 10)
CELLS = tuple(f"{character}_A{asc}" for character in CHARACTERS for asc in ASCENSIONS)
ENDPOINTS = tuple(f"http://127.0.0.1:{port}/v1" for port in (18101, 18110, 18111, 18112))
WORKERS = 20
MODEL = "qwen3-4b-instruct-2507"
REPO = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_summary(path: Path, value: Any) -> None:
    """仅更新可重建汇总；单局summary、原始日志和protocol不覆盖。"""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def append_event(root: Path, event: str, **fields: Any) -> None:
    with (root / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": event, "at": utc_now(), **fields}, ensure_ascii=False, allow_nan=False) + "\n")


def champion_metadata(character: str) -> dict[str, str]:
    config = teacher_champion_config(character)
    with Path(config["model_path"]).open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != config["sha256"]:
        raise ValueError(f"{character}冠军权重SHA不匹配")
    result = {**config, "verified_sha256": actual}
    for field in ("manifest", "model_path"):
        result[field] = str(Path(result[field]).resolve().relative_to(REPO))
    return result


def registered_teacher(protocol: dict[str, Any]) -> dict[str, str]:
    # Ironclad_A0在首次启动后冻结，兼容首份注册时的嵌套metadata。
    return protocol.get("teacher_metadata", protocol.get("metadata", {}).get("teacher_champion", {}))


def make_protocol(character: str, ascension: int, teacher: dict[str, str]) -> dict[str, Any]:
    protocol = copy.deepcopy(read_json(PROTOCOL_DIR / "Ironclad_A0.json"))
    cell = f"{character}_A{ascension}"
    protocol.update(name=f"qwen3_4b_v7_full_{cell}", character=character, ascension=ascension,
                    teacher_metadata=teacher)
    protocol["metadata"].pop("teacher_champion", None)
    protocol["metadata"]["grid_cell"] = cell
    protocol["metadata"]["event_exclusions"] = {"source": "sim.env.EXCLUDED_EVENT_IDS", "ids": list(EXCLUDED_EVENT_IDS)}
    return protocol


def validate_protocol(protocol: dict[str, Any], cell: str, *, verify_weights: bool = True) -> None:
    character, asc = cell.rsplit("_A", 1)
    checks = (
        protocol["character"] == character, protocol["ascension"] == int(asc),
        protocol["game_version"] == "v0.111.0", protocol["neow_start"] is True,
        protocol["decision_mode"] == protocol["teacher_decision_mode"] == "agent",
        protocol["model"]["trained"] is False,
        protocol["model"]["repository"] == "Qwen/Qwen3-4B-Instruct-2507",
        protocol["game"]["input_mode"] == "independent", protocol["game"]["map_layout"] == "full",
        protocol["game"]["sims"] == 1000, protocol["game"]["boss_sims"] == 4000,
        protocol["search"] == "beliefdraw", protocol["combat_teacher_seed"] == 0,
        protocol["seeds"] == list(range(20)), protocol["workers"] == WORKERS,
        tuple(protocol["base_urls"]) == ENDPOINTS,
        protocol["metadata"]["event_exclusions"] == {"source": "sim.env.EXCLUDED_EVENT_IDS", "ids": list(EXCLUDED_EVENT_IDS)},
    )
    if not all(checks):
        raise ValueError(f"{cell}协议偏离固定注册配置")
    if verify_weights and registered_teacher(protocol) != champion_metadata(character):
        raise ValueError(f"{cell}冠军metadata与当前权重/schema不一致")


def check_fixture(protocol: dict[str, Any]) -> dict[str, Any]:
    """只检查正常涅奥初屏及冠军前向，不执行一步游戏或请求API。"""
    env = SpireEnv().reset(0, protocol["character"], protocol["ascension"], protocol["game_version"],
                           neow_start=True, mode="agent")
    if env.rm is None or env.character != protocol["character"] or env.ascension != protocol["ascension"]:
        raise ValueError("初始角色/进阶夹具不一致")
    if env.mode != "agent" or not env.legal_actions() or env.in_combat:
        raise ValueError("正常涅奥agent初始夹具异常")
    before = env.phase, env.floor, env.rm.rng_counters()
    actions, probabilities, _value, argmax = Teacher(seed=0).agent.evaluate_with_actions(env.rm)
    if not actions or len(actions) != len(probabilities) or not 0 <= argmax < len(actions):
        raise ValueError("冠军初屏前向没有合法输出")
    if before != (env.phase, env.floor, env.rm.rng_counters()):
        raise ValueError("冠军夹具前向推进了游戏/RNG")
    return {"character": env.character, "ascension": env.ascension, "phase": env.phase,
            "legal_actions": len(actions), "advanced_game": False}


def write_registry_metadata(root: Path) -> None:
    value = {"workers": WORKERS, "base_urls": list(ENDPOINTS), "expected_pairs": 300,
             "protocols": {cell: os.path.relpath(PROTOCOL_DIR / f"{cell}.json", REPO) for cell in CELLS},
             "teacher_metadata": {cell: registered_teacher(read_json(PROTOCOL_DIR / f"{cell}.json")) for cell in CELLS},
             "event_exclusions": {"source": "sim.env.EXCLUDED_EVENT_IDS", "ids": list(EXCLUDED_EVENT_IDS)}}
    path = root / "metadata.json"
    if path.exists():
        if read_json(path) != value:
            raise ValueError("grid metadata已存在且与注册配置不同")
        return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def pair_valid(pair: dict[str, Any]) -> bool:
    return all(baseline.valid(pair.get(role, {})) for role in ("model", "teacher"))


def safe_error(exc: BaseException, key: str | None = None) -> dict[str, Any]:
    trace = "".join(traceback.format_exception(exc))
    if key:
        trace = trace.replace(key, "[REDACTED]")
    return {"status": "error", "over": False, "won": False,
            "error_type": type(exc).__name__, "error_trace": trace}


def load_fixes(root: Path) -> list[dict[str, Any]]:
    path = root / "fixes.json"
    fixes = read_json(path) if path.exists() else []
    if not isinstance(fixes, list):
        raise TypeError("fixes.json必须是list")
    for fix in fixes:
        if not all(field in fix for field in ("id", "description", "affected_cells", "affected_seeds", "invalidated_attempts")):
            raise ValueError("fix条目必须显式列出affected_cells/affected_seeds/invalidated_attempts")
    return fixes


def invalidated(cell: str, attempt: str, seed: int, fixes: list[dict[str, Any]]) -> list[str]:
    return [fix["id"] for fix in fixes
            if (cell in fix["affected_cells"] or "*" in fix["affected_cells"])
            and (seed in fix["affected_seeds"] or "*" in fix["affected_seeds"])
            and any(value in {attempt, f"{cell}/{attempt}"} for value in fix["invalidated_attempts"])]


def sessions_from(summary: dict[str, Any]) -> list[dict[str, Any]]:
    if "sessions" in summary:
        return copy.deepcopy(summary["sessions"])
    if summary.get("wall_seconds") is not None:
        return [{"started_at": summary.get("started_at"), "ended_at": summary.get("ended_at"),
                 "wall_seconds": summary["wall_seconds"], "seeds": summary.get("requested_seeds", []),
                 "source": "run_baseline"}]
    return []


def scan_cell(root: Path, cell: str, protocol: dict[str, Any], fixes: list[dict[str, Any]]) -> dict[str, Any]:
    history, sessions, runner_errors = [], [], []
    for directory in sorted((root / cell).glob("attempt-[0-9][0-9]")):
        rollup = read_json(directory / "summary.json") if (directory / "summary.json").exists() else {}
        sessions.extend({**session, "attempt": directory.name} for session in sessions_from(rollup))
        if rollup.get("runner_error"):
            runner_errors.append({"attempt": directory.name, **rollup["runner_error"]})
        rows = {pair["seed"]: (pair, directory / "summary.json") for pair in rollup.get("runs", [])}
        for path in sorted(directory.glob("seed-*/summary.json")):
            seed = int(path.parent.name.removeprefix("seed-"))
            try:
                pair = read_json(path)
                if pair.get("seed") != seed:
                    raise ValueError("单局summary的seed与目录不一致")
            except Exception as exc:  # noqa: BLE001 — 保留损坏文件及其异常，不覆盖它。
                error = safe_error(exc)
                pair = {"seed": seed, "model": error, "teacher": dict(error)}
            rows[seed] = pair, path
        for pair, path in rows.values():
            seed = pair["seed"]
            history.append({"attempt": directory.name, "seed": seed, "summary_path": str(path.relative_to(root)),
                            "valid": pair_valid(pair), "invalidated_by": invalidated(cell, directory.name, seed, fixes), "pair": pair})
    selected = []
    missing, failed, invalid = [], [], []
    for seed in protocol["seeds"]:
        all_rows = [row for row in history if row["seed"] == seed]
        eligible = [row for row in all_rows if not row["invalidated_by"]]
        valid_rows = [row for row in eligible if row["valid"]]
        if eligible:
            row = (valid_rows or eligible)[-1]
            selected.append(row)
            if not valid_rows:
                failed.append(seed)
        elif all_rows:
            invalid.append(seed)
        else:
            missing.append(seed)
    known_sessions = [session for session in sessions if session.get("wall_seconds") is not None]
    starts = [s["started_at"] for s in sessions if s.get("started_at")]
    ends = [s["ended_at"] for s in sessions if s.get("ended_at")]
    runs = [row["pair"] for row in selected]
    return {"cell": cell, "protocol": protocol, "teacher_metadata": registered_teacher(protocol),
            "started_at": min(starts) if starts else None, "ended_at": max(ends) if ends else None,
            "wall_seconds": sum(s["wall_seconds"] for s in known_sessions), "sessions": sessions,
            "timing_complete": len(known_sessions) == len(sessions) and bool(sessions) and not any(s.get("interrupted") for s in sessions),
            "runner_errors": runner_errors,
            "runs": runs, "aggregate": baseline.aggregate(runs), "attempt_results": history,
            "selected_results": [{key: value for key, value in row.items() if key != "pair"} for row in selected],
            "missing_seeds": missing, "failed_seeds": failed, "invalidated_seeds": invalid,
            "complete": len(runs) == len(protocol["seeds"]) and all(pair_valid(pair) for pair in runs)}


def parse_seeds(value: str | None, allowed: list[int]) -> list[int]:
    if value is None:
        return list(allowed)
    result = []
    for item in value.split(","):
        if "-" in item:
            start, end = map(int, item.split("-"))
            result.extend(range(start, end + 1))
        else:
            result.append(int(item))
    if not result or len(set(result)) != len(result) or not set(result) <= set(allowed):
        raise ValueError("seeds必须是0—19内不重复的非空子集")
    return result


def run_cell(
    root: Path, cell: str, protocol: dict[str, Any], config: dict[str, Any], *,
    attempt: int = 1, seeds: list[int] | None = None, resume: bool = False,
) -> dict[str, Any]:
    cell_dir = root / cell
    cell_dir.mkdir(parents=True, exist_ok=True)
    directory = cell_dir / f"attempt-{attempt:02d}"
    existed = directory.exists()
    if existed and not resume:
        raise FileExistsError(f"{directory}已存在；请--resume或使用新attempt")
    directory.mkdir(exist_ok=resume)
    manifest = directory / "protocol.json"
    saved = read_json(manifest) if manifest.exists() else None
    if saved is not None and saved["protocol"] != protocol:
        raise ValueError(f"{directory}协议已变更，必须使用新attempt")
    requested = seeds if seeds is not None else (saved["requested_seeds"] if saved else protocol["seeds"])
    if saved and not set(requested) <= set(saved["requested_seeds"]):
        raise ValueError("resume不能向原attempt加入未登记种子")
    if not requested or not set(requested) <= set(protocol["seeds"]):
        raise ValueError("请求种子不属于协议")
    if saved is None:
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump({"protocol": protocol, "requested_seeds": requested, "workers": WORKERS,
                       "mode": "api", "server_model": config["model"]}, stream, ensure_ascii=False, indent=2)
    previous = read_json(directory / "summary.json") if (directory / "summary.json").exists() else {}
    sessions = sessions_from(previous)
    for session in sessions:
        if session.get("ended_at") is None:
            session.update(ended_at=session.get("updated_at"), interrupted=True)
    pairs = {pair["seed"]: pair for pair in previous.get("runs", [])}
    blocked = []
    for seed in requested:
        path = directory / f"seed-{seed:02d}"
        if (path / "summary.json").exists():
            pairs[seed] = read_json(path / "summary.json")
        elif path.exists() and seed not in pairs:
            error = safe_error(RuntimeError("种子目录已有原始产物但缺少summary；须在新attempt显式重跑"))
            pairs[seed] = {"seed": seed, "model": error, "teacher": dict(error)}
            blocked.append(seed)
    pending = [seed for seed in requested if seed not in pairs]
    started = time.monotonic()
    session: dict[str, Any] = {"session_id": uuid.uuid4().hex, "started_at": utc_now(), "ended_at": None,
               "wall_seconds": 0.0, "seeds": pending, "completed_seeds": []}
    sessions.append(session)
    preflight_seed = (saved["requested_seeds"] if saved else requested)[0]
    preflight_ok = pair_valid(pairs[preflight_seed]) if preflight_seed in pairs else False
    append_event(root, "cell_start", cell=cell, attempt=directory.name, session_id=session["session_id"], seeds=pending)

    def checkpoint(*, ended: bool = False, error: dict[str, Any] | None = None) -> None:
        now = utc_now()
        session.update(wall_seconds=time.monotonic() - started, updated_at=now)
        if ended:
            session["ended_at"] = now
        runs = [pairs[seed] for seed in sorted(pairs)]
        payload = {"protocol": protocol, "requested_seeds": saved["requested_seeds"] if saved else requested,
                   "workers": WORKERS, "mode": "api", "server_model": config["model"],
                   "started_at": sessions[0].get("started_at"), "ended_at": now if ended else None,
                   "wall_seconds": sum(s.get("wall_seconds", 0) for s in sessions), "sessions": sessions,
                   "preflight_seed": preflight_seed, "preflight_ok": preflight_ok, "blocked_seeds": blocked,
                   "skipped_seeds": [seed for seed in requested if seed not in pairs], "runs": runs,
                   "aggregate": baseline.aggregate(runs)}
        if error:
            payload["runner_error"] = error
        save_summary(directory / "summary.json", payload)
        save_summary(cell_dir / "summary.json", scan_cell(root, cell, protocol, load_fixes(root)))

    def completed(pair: dict[str, Any]) -> None:
        seed = pair["seed"]
        pairs[seed] = pair
        # parallel_pairs的进程级失败可能没有单局summary；只新建、不覆盖已有文件。
        seed_dir = directory / f"seed-{seed:02d}"
        seed_dir.mkdir(exist_ok=True)
        path = seed_dir / "summary.json"
        if not path.exists():
            with path.open("x", encoding="utf-8") as stream:
                json.dump(pair, stream, ensure_ascii=False, indent=2, allow_nan=False)
        if seed not in session["completed_seeds"]:
            session["completed_seeds"].append(seed)
            append_event(root, "seed_complete", cell=cell, attempt=directory.name, seed=seed,
                         valid=pair_valid(pair), summary_path=str(path.relative_to(root)))
            checkpoint()

    error: dict[str, Any] | None = None
    try:
        fixture = check_fixture(protocol)
        append_event(root, "fixture_checked", cell=cell, attempt=directory.name, **fixture)
        checkpoint()
        tasks = [(seed, protocol, {**config, "output": str(directory),
                                  "endpoint": ENDPOINTS[protocol["seeds"].index(seed) % len(ENDPOINTS)]})
                 for seed in pending]
        if preflight_seed not in pairs:
            task = next((task for task in tasks if task[0] == preflight_seed), None)
            if task is None:
                raise ValueError("未完成preflight种子不在本次请求内")
            completed(baseline.run_pair(task))
            preflight_ok = pair_valid(pairs[preflight_seed])
            checkpoint()
            tasks = [task for task in tasks if task[0] != preflight_seed]
        if preflight_ok and tasks:
            for pair in baseline.parallel_pairs(tasks, WORKERS):
                completed(pair)
    except BaseException as exc:
        error = safe_error(exc, config.get("key"))
        append_event(root, "cell_error", cell=cell, attempt=directory.name, **error)
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
    finally:
        # 包括中断都落当前活跃区间，断续运行不把下一次启动前的空档计入。
        for seed in pending:
            path = directory / f"seed-{seed:02d}" / "summary.json"
            if seed not in pairs and path.exists():
                pairs[seed] = read_json(path)
        checkpoint(ended=True, error=error)
        append_event(root, "cell_end", cell=cell, attempt=directory.name, preflight_ok=preflight_ok,
                     wall_seconds=session["wall_seconds"], completed_seeds=session["completed_seeds"])
    return scan_cell(root, cell, protocol, load_fixes(root))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", default=",".join(CELLS))
    parser.add_argument("--skip-cells", default="")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--seeds", help="种子子集；新attempt可仅指定失败种子，例如3,7")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--check-only", action="store_true", help="只校验注册配置与初屏夹具，不请求API/推进游戏")
    parser.add_argument("--summarize-only", action="store_true", help="仅读已有summary与fixes，不启动环境或API")
    args = parser.parse_args(argv)
    cells = args.cells.split(",")
    skipped = set(filter(None, args.skip_cells.split(",")))
    if len(set(cells)) != len(cells) or not set(cells) <= set(CELLS) or not skipped <= set(CELLS):
        parser.error("cells/skip-cells必须使用已注册Character_A进阶名称")
    if not 1 <= args.attempt <= 99:
        parser.error("attempt必须在1—99内")
    if os.getenv("STS2_RUNAI_HONEST") not in (None, "belief"):
        parser.error("仅允许诚实beliefdraw搜索")
    key = args.key_file.read_text().strip() if args.key_file else os.getenv("OPENAI_API_KEY")
    if not args.check_only and not args.summarize_only and not key:
        parser.error("运行需要--key-file或OPENAI_API_KEY")
    root = args.output_root
    root.mkdir(parents=True, exist_ok=True)
    write_registry_metadata(root)
    results = []
    for cell in cells:
        protocol = read_json(PROTOCOL_DIR / f"{cell}.json")
        validate_protocol(protocol, cell, verify_weights=not args.summarize_only)
        summary = scan_cell(root, cell, protocol, load_fixes(root))
        if args.summarize_only or cell in skipped or args.skip_completed and summary["complete"]:
            append_event(root, "cell_skipped", cell=cell, complete=summary["complete"])
        elif args.check_only:
            append_event(root, "fixture_checked", cell=cell, **check_fixture(protocol))
        else:
            seeds = parse_seeds(args.seeds, protocol["seeds"]) if args.seeds else None
            summary = run_cell(root, cell, protocol, {"mode": "api", "model": MODEL, "key": key},
                               attempt=args.attempt, seeds=seeds, resume=args.resume)
        results.append(summary)
        if (root / cell).exists():
            save_summary(root / cell / "summary.json", summary)
        save_summary(root / "summary.json", {"cells": results, "requested_cells": cells,
                                            "workers": WORKERS, "base_urls": list(ENDPOINTS),
                                            "wall_seconds": sum(row["wall_seconds"] for row in results)})
    if args.check_only or args.summarize_only:
        return 0
    return int(any(not row["complete"] for row in results if row["cell"] not in skipped))


if __name__ == "__main__":
    raise SystemExit(main())
