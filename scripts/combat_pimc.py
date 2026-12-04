"""诚实 PIMC 小试验：每个决策点在 K 个“按可见信息重抽的世界”里用本仓库整场求解器各解一遍，按首动作投票。

真实战斗状态只用来推进（施加选中的动作、结算敌方回合），决策只看 ``CombatState.sample_world(seed)``
重抽出的世界：抽牌堆未知部分重新发牌、全部战斗随机流重设种子，手牌、弃牌、消耗与已知位置的牌保持，
因此与真实抽牌顺序无关（同 beliefdraw 的信息口径）。求解器（``sim/combat_solver.py``）在每个世界里
解完整场，取路线第一步；票数最多者胜，平票取这些世界里预计战损的平均最小者。

入场行来自 ``scripts/combat_prior_collect.py``，口径与 ``scripts/combat_prior_mcts.py`` 相同：去药水、
累计战损（不扣回复）、阵亡记入场生命。输出行与之同格式（``sims`` 字段记 K），可直接用
``scripts/combat_prior_report.py`` 汇总。仅诊断用的小试验，见 log/战斗MCTS打分尺度试验.md。
"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import multiprocessing
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")


def canon(action: dict[str, Any]) -> str:
    return json.dumps(action, sort_keys=True)


def choose(cs: Any, k: int, seed: int, budget: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """在 K 个重抽世界里求解并投票，返回（动作，统计）。"""
    from sim import combat_solver as solver

    legal = cs.legal_actions()
    if len(legal) == 1:
        return legal[0], {"worlds": 0}
    votes: Counter[str] = Counter()
    losses: dict[str, list[int]] = defaultdict(list)
    actions: dict[str, dict[str, Any]] = {}
    legal_keys = {canon(a): a for a in legal}
    for w in range(k):
        world = cs.sample_world(seed * 1000 + w)
        result = solver.solve(world, budget=budget)
        if not result.route:
            continue
        first = canon(result.route[0].action)
        if first not in legal_keys:
            continue
        votes[first] += 1
        losses[first].append(result.battle_hp_lost if result.won else 999)
        actions[first] = legal_keys[first]
    if not votes:
        return legal[-1], {"worlds": k, "fallback": True}
    top = max(votes.values())
    best = min((key for key, v in votes.items() if v == top), key=lambda key: sum(losses[key]) / len(losses[key]))
    return actions[best], {"worlds": k, "agree": top}


def play(row: dict[str, Any], k: int, seed: int, budget: Any) -> dict[str, Any]:
    import sts2_rs

    from scripts.combat_prior_mcts import strip_potions

    cs = sts2_rs.state_from_dict(strip_potions(row["state"]))
    entry = hp = int(sts2_rs.state_to_dict(cs)["player"]["hp"])
    lost = steps = searched = agree = 0
    started = time.monotonic()
    while not cs.terminal_value()[0] and steps < 600:
        action, stats = choose(cs, k, seed * 100_003 + steps, budget)
        if stats.get("worlds"):
            searched += 1
            agree += stats.get("agree", 0)
        cs.apply_step(action)
        steps += 1
        now = int(sts2_rs.state_to_dict(cs)["player"]["hp"])
        lost += max(0, hp - now)
        hp = now
    dead = hp <= 0 or not cs.terminal_value()[0]
    seconds = time.monotonic() - started
    return {"loss": entry if dead else lost, "lost": lost, "dead": bool(dead), "entry_hp": entry, "steps": steps,
            "searched_steps": searched, "mean_agree": round(agree / max(1, searched), 2),
            "seconds": round(seconds, 2)}


def run_chunk(task: dict[str, Any]) -> list[dict[str, Any]]:
    from sim import combat_solver as solver

    budget = solver.Budget(*task["budget"])
    out = []
    for row in task["rows"]:
        for seed in task["seeds"]:
            try:
                result = play(row, task["k"], seed, budget)
            except Exception as exc:  # noqa: BLE001
                result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            out.append({"key": row["key"], "character": row["character"], "room_type": row["room_type"],
                        "encounter": row["encounter"], "seed": row["seed"], "arm": task["label"], "sims": task["k"],
                        "search_seed": seed, **result})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", type=Path, default=release_path('COMBAT_PIMC_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'))
    parser.add_argument("--keys", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4, help="每个决策点重抽的世界数")
    parser.add_argument("--beam", type=int, default=20)
    parser.add_argument("--nodes", type=int, default=20_000)
    parser.add_argument("--time", type=float, default=20.0, help="单次求解时限（秒）")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--label", default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    from scripts.combat_prior_mcts import load_rows

    keys = set(args.keys.read_text().split())
    rows = load_rows(args.entries, keys, None)
    label = args.label or f"pimc_k{args.k}"
    done = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["arm"] == label and r.get("status") != "error":
                done.add((r["key"], r["search_seed"]))
    seeds = [int(s) for s in args.seeds.split(",")]
    order = {"boss": 0, "elite": 1}
    rows = sorted((r for r in rows if any((r["key"], s) not in done for s in seeds)),
                  key=lambda r: (order.get(r["room_type"], 2), r["key"]))
    # 求解器预算：Beam、节点、出牌／堆选择／手牌选择分支、时限、宽度组合、无胜升级、有序变体（v1＝1）
    budget = (args.beam, args.nodes, 16, 8, 12, args.time, True, False, 1)
    tasks = [{"rows": [r], "seeds": seeds, "k": args.k, "budget": budget, "label": label} for r in rows]
    print(f"{len(rows)} 场，臂 {label}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = iter(tasks)
    with args.output.open("a", encoding="utf-8") as stream, ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=4
    ) as pool:
        active: dict[Any, dict[str, Any]] = {}
        while True:
            while len(active) < args.workers:
                task = next(pending, None)
                if task is None:
                    break
                active[pool.submit(run_chunk, task)] = task
            if not active:
                break
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                active.pop(future)
                for result in future.result():
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
