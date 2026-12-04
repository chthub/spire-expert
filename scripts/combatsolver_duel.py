"""真 CombatSolver（游戏核心离线宿主）在导出的入场状态上求解，并按固定前缀复算本仓库求解器的路线。

输入：scripts/combatsolver_export.py 的入场行。每场战斗：
- 入场对齐：真游戏核心建局后的第一回合与模拟器逐项比较（随每个作业的 turn1 dump 一起做）。
- 求解：用户配置（Beam 135、节点 5 万、出牌分支 72、300 秒、并行 4）与中档预设，各跑禁药与默认智能用药。
- 对拍：把本仓库“中档”路线按回合截断，在真游戏核心里按固定前缀执行，记录每回合末生命与敌方生命。
上帝视角诊断（NOSL）：不进入模型输入、训练标签或正式评测。
"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import collections
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scripts.combatsolver_align import compare
from scripts.combatsolver_bridge.spec import (
    COMMON_ARGS,
    MEDIUM_ARGS,
    USER_ARGS,
    VERYHIGH_ARGS,
    run_harness,
)

CONFIGS = {
    "cs_user": USER_ARGS + COMMON_ARGS + ["--potion-policy", "Disabled"],
    "cs_medium": MEDIUM_ARGS + COMMON_ARGS + ["--potion-policy", "Disabled"],
    "cs_user_smart": USER_ARGS + COMMON_ARGS + ["--potion-policy", "Smart"],
    "cs_medium_smart": MEDIUM_ARGS + COMMON_ARGS + ["--potion-policy", "Smart"],
    "cs_veryhigh": VERYHIGH_ARGS + COMMON_ARGS + ["--potion-policy", "Disabled"],
    "cs_veryhigh_smart": VERYHIGH_ARGS + COMMON_ARGS + ["--potion-policy", "Smart"],
    "cs_veryhigh_tempo": VERYHIGH_ARGS + COMMON_ARGS + ["--potion-policy", "Disabled"],
    # 0.50.1 之后、0.113 适配之前的未发布提交（含首领追加成员/首回合侦察），同用户配置
    "cs_user_tempo": USER_ARGS + COMMON_ARGS + ["--potion-policy", "Disabled"],
}
REVS = {"cs_user_tempo": "44ce10c4", "cs_veryhigh_tempo": "44ce10c4"}


def fight_id(row: dict[str, Any]) -> str:
    return f"{row['driver']}_{row['character']}_{row['seed']:02d}_{row['index']:02d}"


def summarize(res: dict[str, Any], entry_hp: int) -> dict[str, Any]:
    m = res.get("metrics") or {}
    out: dict[str, Any] = {"exit": res["exit"], "wall": round(res["wall"], 2),
                           "solve_seconds": res.get("solver_metrics_wall"), "time_boundary": res.get("time_boundary"),
                           "peak_ws_mb": res.get("peak_ws_mb")}
    if not m:
        out["status"] = "error"
        out["error"] = (res.get("error") or {}).get("message") if isinstance(res.get("error"), dict) else res.get("tail", "")[-800:]
        return out
    # 胜利以求解器终局胜利戳为准（combatEndedTurn 只在胜利终局时有值）；敌方残余生命可能来自逃跑或未计入的召唤物。
    won = (not m.get("onlyDeathRoutes")) and m.get("combatEndedTurn") is not None and (m.get("finalHp") or 0) > 0
    out.update(status="ok", won=bool(won), projected_loss=m.get("projectedBattleHpLost"), final_hp=m.get("finalHp"),
               final_enemy_hp=m.get("finalEnemyHp"), boundary=m.get("boundary"), expanded=m.get("totalExpanded"),
               transitions=m.get("totalTransitions"), ended_turn=m.get("combatEndedTurn"),
               potions=m.get("potionCount"), loss=m.get("projectedBattleHpLost") if won else entry_hp,
               turn1=[p for p in (res.get("plan") or []) if p.startswith("1:")])
    return out


CEILING = Path("log/a10_combat_ceiling_20261116")
_HP_CACHE: dict[tuple[str, str, int], list[dict[str, Any]]] = {}


def pre_combat_hp(row: dict[str, Any]) -> int:
    """入场前（战斗开始效果之前）的生命：原对局日志的 rm_hp_before；第一回合生命已含血瓶等开局回复。"""
    key = (row["driver"], row["character"], row["seed"])
    if key not in _HP_CACHE:
        game = CEILING / row["driver"] / f"{row['character']}_A10" / f"seed-{row['seed']:02d}" / "game.json"
        _HP_CACHE[key] = json.loads(game.read_text(encoding="utf-8"))["combats"] if game.exists() else []
    combats = _HP_CACHE[key]
    if row["index"] < len(combats) and combats[row["index"]]["entry_hp"] == row["sim_turn1"]["hp"]:
        return int(combats[row["index"]]["rm_hp_before"])
    return int(row["spec"]["hp"])


def run_job(row: dict[str, Any], config: str, work: Path, keep: bool) -> dict[str, Any]:
    directory = work / fight_id(row) / config
    entry_hp = int(row["sim_turn1"]["hp"])
    if config == "prefix":
        route = (row["ours"].get("medium") or {}).get("route") or []
        directory.mkdir(parents=True, exist_ok=True)
        prefix_path = directory / "prefix.json"
        prefix_path.write_text(json.dumps({"actions": route}, ensure_ascii=False), encoding="utf-8")
        res = run_harness(row["spec"], directory, ["--potion-policy", "Disabled"], milestone="M1",
                          extra_env={"SPIRE_BRIDGE_PREFIX": str(prefix_path)})
        out_path = Path(str(prefix_path) + ".out.json")
        result = {"exit": res["exit"], "wall": round(res["wall"], 2)}
        if out_path.exists():
            result["prefix"] = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            result["error"] = res.get("tail", "")[-800:]
    else:
        res = run_harness(row["spec"], directory, CONFIGS[config] + ["--dop", str(row.get("_dop", 4))],
                          rev=REVS.get(config))
        result = summarize(res, entry_hp)
    if "turn1" in res:
        result["align_diffs"] = compare(row["sim_turn1"], res["turn1"])
        result["notes"] = res["turn1"].get("notes")
    if not keep:
        shutil.rmtree(directory, ignore_errors=True)
    return result


def turn_one_choices(row: dict[str, Any]) -> list[list[str]]:
    """模拟器第一回合开始就待回答的选牌（暖手套等）：取本仓库中档路线开头连续的选择步骤，换成牌 id。"""
    out: list[list[str]] = []
    for step in (row["ours"].get("medium") or {}).get("route") or []:
        if step["kind"] != "choose" or step["turn"] != 1:
            break
        cards = (step.get("choice") or {}).get("cards") or []
        out.append([cards[i]["id"] for i in step.get("selection") or [] if i is not None and i < len(cards)])
    return out


BOOL_RELIC_MEMBERS = {"VENERABLE_TEA_SET": "GainEnergyInNextCombat"}


def hard(diffs: list[str]) -> list[str]:
    return [d for d in diffs if ".move:" not in d]


def probe(row: dict[str, Any], work: Path, runner: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """建局到第一回合并核对。遗物计数：模拟器只给第一回合的值（0 不输出），按游戏第一回合实际值反推入场前取值；
    仍不一致时对计数遗物逐个试 0—6、对布尔状态遗物（茶具）试真／假，取与模拟器第一回合差异最少的一组。
    runner(spec) 返回只建局到 M1 的宿主结果；缺省每次起一个新进程，常驻进程池见 scripts/combatsolver_bridge/pool.py。"""
    spec = dict(row["spec"], rng_post=row["sim_turn1"]["rng"], hp=pre_combat_hp(row),
                turn1_choices=turn_one_choices(row))
    return align_spec(spec, row["sim_turn1"], work / fight_id(row), runner)


def align_spec(spec: dict[str, Any], sim_turn1: dict[str, Any], work: Path,
               runner: Any = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """按模拟器第一回合核对建局规格并校正遗物计数（见 probe）。返回 (校正后规格, 核对信息)。"""
    target = {r["id"]: int(r.get("counter", 0)) for r in spec["relics"]}
    spec["relics"] = [dict(r, counter=int(r.get("counter", 0))) for r in spec["relics"]]
    tries = 0

    def run(candidate: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal tries
        tries += 1
        if runner is not None:
            return runner(candidate)
        directory = work / f"probe{tries - 1}"
        res = run_harness(candidate, directory, [], milestone="M1", timeout=300)
        shutil.rmtree(directory, ignore_errors=True)
        return res

    res = run(spec)
    if res is None or "turn1" not in res:
        return spec, {"status": "harness_error", "exit": res["exit"] if res else None,
                      "tail": (res or {}).get("tail", "")[-600:]}
    # 模拟器计数是累计值；游戏按周期计数（宿主设置时已取模），比较前按同一周期取模
    for key, period in (res["turn1"].get("relic_periods") or {}).items():
        if key in target and period:
            target[key] %= int(period)

    def counter_misses(result: dict[str, Any]) -> dict[str, tuple[int, int]]:
        game = result["turn1"].get("relic_counters") or {}
        return {k: (target[k], game[ident_relic(k, game)]) for k in target
                if ident_relic(k, game) in game and game[ident_relic(k, game)] != target[k]}

    def score(result: dict[str, Any]) -> tuple[int, int]:
        # 先比第一回合可见状态，再比遗物计数（花粉核心等的计数在第一回合看不出差别，却决定之后的触发）
        return len(hard(compare(sim_turn1, result["turn1"]))), len(counter_misses(result))

    best = (score(res), spec, res)
    wrong = counter_misses(res)
    if wrong:
        fixed = dict(spec, relics=[dict(r, counter=r["counter"] - (wrong[r["id"]][1] - wrong[r["id"]][0]))
                                   if r["id"] in wrong else r for r in spec["relics"]])
        res2 = run(fixed)
        if res2 and "turn1" in res2 and score(res2) < best[0]:
            best = (score(res2), fixed, res2)
    if best[0] != (0, 0):
        game = res["turn1"].get("relic_counters") or {}
        counted = [k for k in target if ident_relic(k, game) in game]
        for relic_id in counted + [r["id"] for r in spec["relics"] if r["id"] in BOOL_RELIC_MEMBERS]:
            if best[0] == (0, 0):
                break
            if relic_id in BOOL_RELIC_MEMBERS:
                options = [{"members": {BOOL_RELIC_MEMBERS[relic_id]: True}}]
            else:
                options = [{"counter": value} for value in range(7)]
            for option in options:
                candidate = dict(best[1], relics=[dict(r, **option) if r["id"] == relic_id else r
                                                  for r in best[1]["relics"]])
                res3 = run(candidate)
                if res3 and "turn1" in res3 and score(res3) < best[0]:
                    best = (score(res3), candidate, res3)
                if best[0] == (0, 0):
                    break
    _, spec, res = best
    info = {"status": "ok", "diffs": compare(sim_turn1, res["turn1"]), "probes": tries,
            "relic_counter_diffs": counter_misses(res), "notes": res["turn1"].get("notes")}
    return spec, info


def ident_relic(key: str, game: dict[str, Any]) -> str:
    if key in game:
        return key
    for suffix in ("_RELIC",):
        if key.removesuffix(suffix) in game:
            return key.removesuffix(suffix)
    return key


def fight_task(row: dict[str, Any], configs: list[str], work: Path, keep: bool,
               only_with_potions: bool) -> list[dict[str, Any]]:
    spec, info = probe(row, work)
    base = {"fight": fight_id(row), "room_type": row["room_type"], "encounter": row["encounter"],
            "driver": row["driver"], "character": row["character"], "seed": row["seed"], "index": row["index"],
            "entry_hp": row["sim_turn1"]["hp"]}
    records = [{**base, "config": "align", **info}]
    if info.get("status") != "ok":
        return records
    fixed = dict(row, spec=spec)
    for config in configs:
        if config.endswith("_smart") and only_with_potions and not spec["potions"]:
            continue
        records.append({**base, "config": config, **run_job(fixed, config, work, keep)})
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entries", type=Path, default=Path("log/combatsolver_duel_20261117/entries"))
    parser.add_argument("--output", type=Path, default=Path("log/combatsolver_duel_20261117/real.jsonl"))
    parser.add_argument("--work", type=Path, default=release_path('COMBATSOLVER_DUEL_RUNTIME_COMBATSOLVER_DUEL', 'runtime/combatsolver/duel'))
    parser.add_argument("--configs", default="cs_user,cs_medium,prefix")
    parser.add_argument("--rooms", default="boss,elite,monster")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--dop", type=int, default=4)
    parser.add_argument("--only-with-potions", action="store_true", help="智能用药组只跑带药入场的战斗")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--drivers", default="A,Bd")
    parser.add_argument("--fights", type=Path, default=None, help="只跑文件里列出的战斗编号（每行一个）")
    parser.add_argument("--limit", type=int, default=0, help="只跑排序后的前 N 场（0＝全部）")
    parser.add_argument("--shuffle-seed", type=int, default=None, help="给定时先按此种子打乱再取前 N 场")
    args = parser.parse_args(argv)
    done: dict[str, set[str]] = collections.defaultdict(set)
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["fight"]].add(r["config"])
            if r["config"] == "align" and r.get("status") != "ok":
                done[r["fight"]].add("harness_error")
    configs = args.configs.split(",")
    wanted = set(args.fights.read_text().split()) if args.fights is not None else set()
    rows = []
    for path in sorted(p for p in args.entries.glob("*/*/seed-*.jsonl") if "teacher" not in p.name):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row["ours"] or row["room_type"].replace("event", "monster") not in args.rooms.split(",") \
                    or row["driver"] not in args.drivers.split(","):
                continue
            if args.fights is not None and fight_id(row) not in wanted:
                continue
            seen = done.get(fight_id(row), set())
            if "align" in seen and (all(c in seen for c in configs) or "harness_error" in seen):
                continue
            row["_dop"] = args.dop
            rows.append(row)
    order = {"boss": 0, "elite": 1, "monster": 2}
    rows.sort(key=lambda r: (order.get(r["room_type"], 2), r["driver"], r["character"], r["seed"], r["index"]))
    if args.shuffle_seed is not None:
        import random

        random.Random(args.shuffle_seed).shuffle(rows)
    print(f"{len(rows)} 场待跑", flush=True)
    started = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool, args.output.open("a", encoding="utf-8") as out:
        from concurrent.futures import as_completed

        futures = [pool.submit(fight_task, row, [c for c in configs if c not in done.get(fight_id(row), set())],
                               args.work, args.keep, args.only_with_potions) for row in rows[: args.limit or None]]
        for count, future in enumerate(as_completed(futures), 1):
            for record in future.result():
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if count % 20 == 0:
                print(f"{count}/{len(rows)} {time.monotonic() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
