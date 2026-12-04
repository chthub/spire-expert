"""小局面穷举对照：整场求解器（Beam）与穷举最优在同一原生战斗状态上比较。

判据：穷举在回合上限内枚举全部合法动作（不用药水）。Beam 路线若在上限内结束，其战略战损必须等于穷举最优；
若 Beam 用更多回合取得胜利，其战损必须不差于上限内的穷举最优。上帝视角，仅用于验证。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path
from typing import Any

SCENARIOS: list[tuple[str, list[str], str]] = [
    ("Ironclad", ["STRIKE_IRONCLAD"] * 3 + ["DEFEND_IRONCLAD"] * 2, "NIBBITS_WEAK"),
    ("Silent", ["STRIKE_SILENT"] * 2 + ["DEFEND_SILENT"] * 2 + ["NEUTRALIZE"], "SHRINKER_BEETLE_WEAK"),
    ("Defect", ["STRIKE_DEFECT"] * 2 + ["DEFEND_DEFECT"] * 2 + ["ZAP"], "FUZZY_WURM_CRAWLER_WEAK"),
    ("Regent", ["STRIKE_REGENT"] * 3 + ["DEFEND_REGENT"] * 2, "SEAPUNK_WEAK"),
    ("Necrobinder", ["STRIKE_NECROBINDER"] * 3 + ["DEFEND_NECROBINDER"] * 2, "TOADPOLES_WEAK"),
    ("Ironclad", ["STRIKE_IRONCLAD", "BASH", "DEFEND_IRONCLAD", "SHRUG_IT_OFF"], "SLIMES_WEAK"),
    ("Silent", ["STRIKE_SILENT", "DEFEND_SILENT", "DEADLY_POISON", "SURVIVOR"], "NIBBITS_WEAK"),
    # 牌数多于手牌上限，种子决定抽牌顺序与洗牌
    ("Ironclad", ["STRIKE_IRONCLAD"] * 4 + ["DEFEND_IRONCLAD"] * 2 + ["BASH"], "SHRINKER_BEETLE_WEAK"),
    ("Defect", ["STRIKE_DEFECT"] * 3 + ["DEFEND_DEFECT"] * 3 + ["ZAP"], "NIBBITS_WEAK"),
    ("Necrobinder", ["STRIKE_NECROBINDER"] * 3 + ["DEFEND_NECROBINDER"] * 2 + ["BODYGUARD", "UNLEASH"],
     "FUZZY_WURM_CRAWLER_WEAK"),
]


def build(scenario: int, seed: int, ascension: int) -> Any:
    import sts2_rs

    rs: Any = sts2_rs
    character, deck, encounter = SCENARIOS[scenario]
    return rs.build_scenario_state(seed=seed, character=character, deck=deck, encounter=encounter, hp=40,
                                        max_hp=60, relics=[], potions=[], ascension=ascension,
                                        game_version="v0.111.0")


def judge(exhaustive: dict[str, Any], beam: dict[str, Any], cap_turns: int) -> str:
    if not exhaustive["won"]:
        return "beam_better" if beam["won"] else "both_lose"
    if not beam["won"]:
        return "beam_missed"
    if beam["ended_turn"] <= cap_turns:
        return "equal" if beam["deficit"] == exhaustive["deficit"] else (
            "beam_missed" if beam["deficit"] > exhaustive["deficit"] else "invalid")
    return "beam_better_longer" if beam["deficit"] < exhaustive["deficit"] else (
        "equal" if beam["deficit"] == exhaustive["deficit"] else "beam_missed")


def run(task: tuple[int, int, int, int, str]) -> dict[str, Any]:
    from sim import combat_solver as solver

    scenario, seed, ascension, max_turns, budget = task
    cs = build(scenario, seed, ascension)
    root_round = solver._observe(cs).round
    row: dict[str, Any] = {"scenario": scenario, "character": SCENARIOS[scenario][0],
                           "encounter": SCENARIOS[scenario][2], "seed": seed, "ascension": ascension,
                           "max_turns": max_turns, "budget": budget, "root_hash": cs.ordered_hash()}
    started = time.monotonic()
    try:
        exhaustive = solver.exhaustive_best(cs, max_round=root_round + max_turns - 1, node_limit=300_000)
    except RuntimeError:
        row["status"] = "exhaustive_too_big"
        return row
    row["exhaustive"] = exhaustive
    row["exhaustive_seconds"] = round(time.monotonic() - started, 2)
    started = time.monotonic()
    preset, *flags = budget.split(":")
    changes: dict[str, Any] = {"widen": True} if "widen" in flags else {}
    if "v1" in flags:
        changes["ordered_variants"] = 1
    result = solver.solve(cs, budget=solver.replace_budget(preset, **changes))
    row["beam"] = {"won": result.won, "deficit": result.strategic_deficit, "ended_turn": result.ended_turn,
                   "expanded": result.stats["expanded"]}
    row["beam_seconds"] = round(time.monotonic() - started, 2)
    row["status"] = judge(exhaustive, row["beam"], max_turns)
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--ascensions", default="0,10")
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--budget", default="low")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path("log/combat_solver_20261117/exhaustive.jsonl"))
    args = parser.parse_args(argv)
    tasks = [(scenario, seed, int(asc), args.max_turns, args.budget) for scenario in range(len(SCENARIOS))
             for seed in range(args.seeds) for asc in args.ascensions.split(",")]
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=4) as pool, \
            args.output.open("w", encoding="utf-8") as out:
        for row in pool.imap_unordered(run, tasks):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
