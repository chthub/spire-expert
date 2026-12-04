"""战斗评估入口：给定一批入场状态与用途（档位），用真 CombatSolver 常驻进程池求解，返回每场战损／是否阵亡／用时。

入场状态（每项一个 dict）：
- ``spec``：``scripts.combatsolver_bridge.spec.make_spec`` 的建局规格（入场前生命、``turn1_choices`` 等由调用方给定）；
- ``room_type``：``boss`` / ``elite`` / ``monster``（``event`` 按普通战）；
- ``sim_turn1``（可选）：模拟器第一回合摘要（``spec.sim_turn1``）。给了就先核对建局并校正遗物计数（见
  ``scripts.combatsolver_duel.align_spec``），并把开局后的随机流游标写回；不给则直接按规格求解；
- ``key``（可选）：调用方的标识，原样带回。

用途 ``PURPOSES`` 决定每种房型用哪一档 ``TIERS``；所有档都把软时限设成 1 小时，只靠节点上限收手，
同档同并行度重跑结果相同（可复现、可缓存）。批量时每核一个进程、并行度 1 吞吐最高；评估少量战斗又要低延迟时
用并行度 4。

上帝视角诊断（NOSL）：求解器读真实抽牌顺序与随机数，结果只用于战斗上限诊断与局外选项的战损估计实验，
不进入模型输入、训练标签或正式评测。

命令行（读 combatsolver_export 的入场行）::

    PYTHONPATH=. uv run python -m scripts.combatsolver_eval --entries log/combatsolver_duel_20261117/entries \\
        --purpose compare --workers 96 --output runtime/combatsolver/eval.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scripts.combatsolver_bridge.pool import HarnessPool
from scripts.combatsolver_bridge.spec import COMMON_ARGS

# 软时限 1 小时：只靠节点上限收手，结果不随机器负载变化。
REPRODUCIBLE_BUDGET_MS = 3_600_000
TIERS: dict[str, list[str]] = {
    # 极高预设：Beam 135、节点 50 万、分支 72/42/54
    "veryhigh": ["--profile", "VeryHigh"],
    # 中档预设：Beam 60、节点 12 万、分支 32/18/24
    "medium": ["--profile", "Medium"],
    # 快档：Beam 20、节点 2 万、分支 16/8/12
    "fast": ["--profile", "Custom", "--beam", "20", "--nodes", "20000", "--card-branches", "16",
             "--pile-branches", "8", "--hand-branches", "12"],
}
PURPOSES: dict[str, dict[str, str]] = {
    # 批量粗评／RL：首领快档
    "rough": {"boss": "fast", "elite": "medium", "monster": "fast"},
    # 局外选项比较：首领中档
    "compare": {"boss": "medium", "elite": "medium", "monster": "fast"},
    # 战斗上限（正式口径）：首领极高
    "ceiling": {"boss": "veryhigh", "elite": "medium", "monster": "fast"},
    # 全部极高（对照）
    "veryhigh": {"boss": "veryhigh", "elite": "veryhigh", "monster": "veryhigh"},
}
ROOMS = {"boss": "boss", "elite": "elite", "monster": "monster", "event": "monster"}


def tier_args(tier: str, potions: bool = False, budget_ms: int = REPRODUCIBLE_BUDGET_MS) -> list[str]:
    """budget_ms 是整场求解的软时限；缺省 1 小时即只靠节点上限（可复现）。给小值可封顶延迟，但结果随负载变。"""
    return [*TIERS[tier], "--budget-ms", str(budget_ms), *COMMON_ARGS,
            "--potion-policy", "Smart" if potions else "Disabled"]


def cache_key(spec: dict[str, Any], args: list[str], dop: int, rev: str | None) -> str:
    blob = json.dumps({"spec": spec, "args": args, "dop": dop, "rev": rev or "v0.50.1"}, sort_keys=True,
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResultCache:
    """JSONL 结果缓存：键＝规格＋档位参数＋并行度＋CombatSolver 版本。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.data[row["cache_key"]] = row
        path.parent.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> dict[str, Any] | None:
        return self.data.get(key)

    def put(self, key: str, row: dict[str, Any]) -> None:
        with self.lock:
            self.data[key] = row
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(row, cache_key=key), ensure_ascii=False) + "\n")


def summarize(res: dict[str, Any], entry_hp: int) -> dict[str, Any]:
    """宿主结果 → 战损／阵亡／用时。阵亡（找不到胜利路线）按入场生命计战损。"""
    metrics = res.get("metrics") or {}
    out: dict[str, Any] = {"exit": res.get("exit"), "wall": round(res.get("wall") or 0.0, 3),
                           "seconds": res.get("solver_metrics_wall"), "peak_mb": res.get("peak_ws_mb")}
    if not metrics:
        error = res.get("error")
        out.update(status="error", error=(error.get("message") if isinstance(error, dict) else None)
                   or (res.get("tail") or "")[-800:])
        return out
    won = (not metrics.get("onlyDeathRoutes")) and metrics.get("combatEndedTurn") is not None \
        and (metrics.get("finalHp") or 0) > 0
    out.update(status="ok", won=bool(won), dead=not won,
               loss=metrics.get("projectedBattleHpLost") if won else entry_hp,
               projected_loss=metrics.get("projectedBattleHpLost"), expanded=metrics.get("totalExpanded"),
               ended_turn=metrics.get("combatEndedTurn"), build_ms=(res.get("steps") or {}).get("M1.1"))
    return out


def evaluate(entries: Iterable[dict[str, Any]], purpose: str = "compare", *, tiers: dict[str, list[str]] | None = None,
             pool: HarnessPool | None = None, workers: int = 48, dop: int = 1, rev: str | None = None,
             cache: ResultCache | Path | None = None, potions: bool = False, timeout: float = 3600,
             on_result: Any = None, on_align: Any = None,
             budget_ms: int = REPRODUCIBLE_BUDGET_MS, fallback_budget_ms: int | None = None) -> list[dict[str, Any]]:
    """逐场求解。tiers 可覆盖用途：{房型: [档位, …]}（同一场可跑多档）；返回每场每档一行，顺序同输入。

    每行：key、room_type、tier、status（ok／error／align_error）、won、dead、loss（阵亡记入场生命）、
    seconds（搜索秒数）、wall（含建局）、expanded、align（核对信息，给了 sim_turn1 时）。
    budget_ms 小于缺省值时按墙钟软时限收手，可封顶单场延迟，但同一场的结果随机器负载变化、不再可复现。
    fallback_budget_ms：单场跑满 timeout 秒仍未收手（例如储君高格挡牌组对组装师、残杀千足虫的僵持路线）时，
    改用该软时限重跑一次，结果标 ``fallback="soft_time_limit"``（不可复现）；缺省不重跑、记为超时。
    """
    from scripts.combatsolver_duel import align_spec

    items = list(entries)
    plan = tiers or {room: [tier] for room, tier in PURPOSES[purpose].items()}
    if isinstance(cache, Path):
        cache = ResultCache(cache)
    own = pool is None
    pool = pool or HarnessPool(workers, dop=dop, rev=rev)
    threads = max(1, pool.size)
    try:
        def align(item: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
            spec = dict(item["spec"])
            turn1 = item.get("sim_turn1")
            if turn1 is None:
                return spec, None
            spec.setdefault("rng_post", turn1["rng"])
            try:
                fixed, info = align_spec(spec, turn1, Path("."), lambda candidate: pool.run(
                    candidate, [], milestone="M1", timeout=300))
            except Exception as error:  # noqa: BLE001
                return None, {"status": "harness_error", "error": f"{type(error).__name__}: {error}"}
            return (fixed if info.get("status") == "ok" else None), info

        with ThreadPoolExecutor(threads) as executor:
            aligned = list(executor.map(align, items))
            if on_align is not None:
                for item, (spec, info) in zip(items, aligned):
                    on_align(item, spec, info)
            jobs = []
            for index, (item, (spec, info)) in enumerate(zip(items, aligned)):
                room = ROOMS.get(item["room_type"], "monster")
                for tier in plan.get(room, []):
                    jobs.append((index, tier, spec, info))
            # 贵的先跑（首领极高最贵），减少尾部空转
            cost = {"veryhigh": 3, "medium": 2, "fast": 1}
            room_cost = {"boss": 3, "elite": 2, "monster": 1}
            order = sorted(range(len(jobs)), key=lambda j: -cost.get(jobs[j][1], 0)
                           * room_cost[ROOMS.get(items[jobs[j][0]]["room_type"], "monster")])

            def solve(j: int) -> dict[str, Any]:
                index, tier, spec, info = jobs[j]
                item = items[index]
                entry_hp = int((item.get("sim_turn1") or {}).get("hp") or item.get("entry_hp") or item["spec"]["hp"])
                row: dict[str, Any] = {"key": item.get("key"), "room_type": item["room_type"], "tier": tier,
                                       "entry_hp": entry_hp, "dop": pool.dop}
                if info is not None:
                    row["align"] = {k: info.get(k) for k in ("status", "probes", "diffs", "relic_counter_diffs", "error")}
                if spec is None:
                    row["status"] = "align_error"
                    if on_result is not None:
                        on_result(row)
                    return row
                args = tier_args(tier, potions, budget_ms)
                key = cache_key(spec, args, pool.dop, pool.rev)
                hit = cache.get(key) if cache is not None else None
                if hit is not None:
                    row.update({k: v for k, v in hit.items() if k not in row and k != "cache_key"}, cached=True)
                    if on_result is not None:
                        on_result(row)
                    return row
                started = time.monotonic()
                result = summarize(pool.run(spec, args, timeout=timeout), entry_hp)
                if result.get("exit") == -9 and fallback_budget_ms is not None:
                    capped = tier_args(tier, potions, fallback_budget_ms)
                    result = summarize(pool.run(spec, capped, timeout=fallback_budget_ms / 1000 * 3 + 120), entry_hp)
                    result.update(fallback="soft_time_limit", first_timeout_s=timeout)
                result["queue_wall"] = round(time.monotonic() - started, 3)
                row.update(result)
                if cache is not None and row.get("status") == "ok" and "fallback" not in row:
                    cache.put(key, {k: v for k, v in row.items() if k not in ("key", "align")})
                if on_result is not None:
                    on_result(row)
                return row

            results: list[dict[str, Any] | None] = [None] * len(jobs)
            for j, row in zip(order, executor.map(solve, order)):
                results[j] = row
        return [row for row in results if row is not None]
    finally:
        if own:
            pool.close()


def load_entries(directory: Path, rooms: set[str], drivers: set[str]) -> list[dict[str, Any]]:
    """读 combatsolver_export 的入场行，补上对拍用的入场前生命与开局选牌（同 combatsolver_duel.probe）。"""
    from scripts.combatsolver_duel import fight_id, pre_combat_hp, turn_one_choices

    out = []
    for path in sorted(p for p in directory.glob("*/*/seed-*.jsonl") if "teacher" not in p.name):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            room = ROOMS.get(row["room_type"], "monster")
            if room not in rooms or row["driver"] not in drivers or not row.get("ours"):
                continue
            spec = dict(row["spec"], rng_post=row["sim_turn1"]["rng"], hp=pre_combat_hp(row),
                        turn1_choices=turn_one_choices(row))
            out.append({"key": fight_id(row), "room_type": row["room_type"], "encounter": row["encounter"],
                        "spec": spec, "sim_turn1": row["sim_turn1"]})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", type=Path, default=Path("log/combatsolver_duel_20261117/entries"))
    parser.add_argument("--purpose", default="compare", choices=sorted(PURPOSES))
    parser.add_argument("--tiers", default="", help="覆盖用途，如 boss=veryhigh+medium+fast,elite=medium+veryhigh")
    parser.add_argument("--rooms", default="boss,elite,monster")
    parser.add_argument("--drivers", default="A,Bd")
    parser.add_argument("--keys", type=Path, default=None, help="只跑文件里列出的战斗编号（每行一个）")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--dop", type=int, default=1)
    parser.add_argument("--rev", default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=3600, help="单场硬时限（秒）")
    parser.add_argument("--fallback-budget-ms", type=int, default=None, help="超时后按此软时限重跑并标注")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    tiers = None
    if args.tiers:
        tiers = {room: spec.split("+") for room, spec in (part.split("=") for part in args.tiers.split(","))}
    entries = load_entries(args.entries, set(args.rooms.split(",")), set(args.drivers.split(",")))
    if args.keys is not None:
        wanted = set(args.keys.read_text().split())
        entries = [e for e in entries if e["key"] in wanted]
    print(f"{len(entries)} 场", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    started = time.monotonic()
    with args.output.open("a", encoding="utf-8") as stream:
        def write(row: dict[str, Any]) -> None:
            with lock:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()

        specs_path = args.output.with_suffix(".specs.jsonl")

        def keep(item: dict[str, Any], spec: dict[str, Any] | None, info: dict[str, Any] | None) -> None:
            with specs_path.open("a", encoding="utf-8") as specs:
                specs.write(json.dumps({"key": item.get("key"), "room_type": item["room_type"],
                                        "encounter": item.get("encounter"), "entry_hp": item["sim_turn1"]["hp"],
                                        "spec": spec, "align": info}, ensure_ascii=False) + "\n")

        rows = evaluate(entries, args.purpose, tiers=tiers, workers=args.workers, dop=args.dop, rev=args.rev,
                        cache=args.cache, on_result=write, on_align=keep, timeout=args.timeout,
                        fallback_budget_ms=args.fallback_budget_ms)
    print(f"完成 {len(rows)} 行，用时 {time.monotonic() - started:.0f} 秒", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
