"""入场对齐核对：按导出规格在真游戏核心建局到玩家第一回合，与模拟器第一回合逐项比较。

比较项：手牌（顺序）、抽牌堆顺序、弃牌／消耗堆、玩家生命／格挡／能量／能力、每个敌人的生命、最大生命、
格挡、下一招与能力、全部战斗随机流游标。上帝视角诊断（NOSL）。
"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scripts.combatsolver_bridge.spec import run_harness

COMPARED_STREAMS = ("shuffle", "monster_ai", "niche", "combat_card_generation", "combat_card_selection",
                    "combat_energy_costs", "combat_orbs", "combat_potion_generation", "combat_targets")


def norm_kind(kind: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", kind).upper()


def ident(value: str) -> str:
    value = str(value).upper()
    for suffix in ("_CARD", "_RELIC", "_POTION", "_POWER"):
        value = value.removesuffix(suffix)
    return value.replace("_", "")


def compare(sim: dict[str, Any], game: dict[str, Any]) -> list[str]:
    diffs: list[str] = []

    def cards(pile: list[dict[str, Any]]) -> list[tuple[str, int]]:
        return [(ident(c["id"]), int(c["upgrades"])) for c in pile]

    for name in ("hand", "draw", "discard", "exhaust"):
        s = [(ident(x[0]), int(x[1])) for x in sim[name]]
        g = cards(game[name])
        if s != g:
            diffs.append(f"{name}: sim={s} game={g}" if sorted(s) != sorted(g) else f"{name}_order")
    for name in ("hp", "max_hp", "energy", "block"):
        if sim.get(name) is not None and sim[name] != game[name]:
            diffs.append(f"player.{name}: sim={sim[name]} game={game[name]}")
    sp = sorted(int(b) for _, b in sim["player_powers"])
    gp = sorted(int(p["amount"]) for p in game["player_powers"])
    if sp != gp:
        diffs.append(f"player.powers: sim={sim['player_powers']} game={[(p['id'], p['amount']) for p in game['player_powers']]}")
    se, ge = sim["enemies"], [e for e in game["enemies"]]
    if len(se) != len(ge):
        diffs.append(f"enemy_count: sim={len(se)} game={len(ge)}")
    for i, (a, b) in enumerate(zip(se, ge)):
        if ident(a["kind"]) != ident(b["id"]):
            diffs.append(f"enemy{i}.id: sim={a['kind']} game={b['id']}")
        for f in ("hp", "max_hp", "block", "move"):
            if a[f] != b[f]:
                diffs.append(f"enemy{i}.{f}: sim={a[f]} game={b[f]}")
        ap = sorted(x[1] for x in a["powers"])
        bp = sorted(p["amount"] for p in b["powers"])
        if ap != bp:
            diffs.append(f"enemy{i}.powers: sim={a['powers']} game={[(p['id'], p['amount']) for p in b['powers']]}")
    for k in COMPARED_STREAMS:
        if sim["rng"].get(k, 0) != game["rng_counters"].get(k, 0):
            diffs.append(f"rng.{k}: sim={sim['rng'].get(k, 0)} game={game['rng_counters'].get(k, 0)}")
    return diffs


def check(row: dict[str, Any], work: Path, offset: int) -> dict[str, Any]:
    spec = dict(row["spec"])
    spec["floor_before_enter"] = spec["floor_before_enter"] + 1 + offset  # 导出时已含 -1
    label = f"{row['driver']}_{row['character']}_{row['seed']:02d}_{row['index']:02d}_o{offset}"
    res = run_harness(spec, work / label, [], milestone="M1")
    out = {k: row[k] for k in ("driver", "character", "seed", "index", "floor", "act", "room_type", "encounter")}
    out["offset"] = offset
    if "turn1" not in res:
        out.update(status="harness_error", tail=res.get("tail", "")[-1500:])
        return out
    diffs = compare(row["sim_turn1"], res["turn1"])
    out.update(status="match" if not diffs else "diff", diffs=diffs, notes=res["turn1"].get("notes"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entries", nargs="+", type=Path)
    parser.add_argument("--work", type=Path, default=release_path('COMBATSOLVER_ALIGN_RUNTIME_COMBATSOLVER_ALIGN', 'runtime/combatsolver/align'))
    parser.add_argument("--offsets", default="-1")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for path in args.entries for line in path.read_text(encoding="utf-8").splitlines()]
    jobs = [(row, int(o)) for row in rows for o in args.offsets.split(",")]
    with ThreadPoolExecutor(args.workers) as pool, args.output.open("w", encoding="utf-8") as out:
        for result in pool.map(lambda job: check(job[0], args.work, job[1]), jobs):
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
