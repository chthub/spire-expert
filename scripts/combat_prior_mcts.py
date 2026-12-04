"""从保存的入场状态重打战斗：诚实 beliefdraw MCTS（``sts2_rs.MctsCombatAgent``），可换出牌先验与推演网络。

入场行来自 ``scripts/combat_prior_collect.py``。每场用 ``sts2_rs.state_from_dict`` 重建战斗、放进新的
RunManager（``debug_enter_combat``，房型同原对局），去掉药水（与 CombatSolver 禁药口径一致），
各房型统一每步 ``--sims`` 次模拟，按回合累计战损（不扣回复；阵亡记入场生命）。

搜索配置（“臂”）只通过上游环境变量切换，进程内首次搜索时读一次，所以每个任务一个新进程：
- ``uniform``：``STS2_RUNAI_PRIOR_NET=off``（均匀先验，UCT；铁甲仍有上游角色搜索参数层）；
- ``clairvoyant``：诊断对照，上游上帝视角 MCTS（``STS2_RUNAI_HONEST=0``），只用来拆分信息差与搜索差；
- ``builtin``：不设变量（铁甲精英／首领用上游真人先验，其余角色等同 uniform）；
- ``prior:<模板>``：``STS2_RUNAI_PRIOR_NET=<模板按角色展开的 JSON>``，全部房型，``--mix``／``--temp``；
- 加 ``--playout <模板>``：``STS2_ROLLOUT_NET`` 同时替换推演网络；
- ``--env K=V``：其余上游开关（``STS2_RUNAI_MCTS_OVERRIDES``、``STS2_RUNAI_BOSS_CARRY`` 等）。

战斗 MCTS 先验试验用（见 log/战斗MCTS先验试验.md）。
"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

ROOM = {"monster": "monster", "elite": "elite", "boss": "boss", "event": "monster"}


def arm_env(arm: str, character: str, mix: float, temp: float, playout: str | None) -> dict[str, str]:
    env: dict[str, str] = {"STS2_RUNAI_HONEST": "belief"}
    if arm == "uniform":
        env["STS2_RUNAI_PRIOR_NET"] = "off"
    elif arm == "clairvoyant":
        # 诊断对照：上游上帝视角 MCTS（读真实抽牌顺序），只用来拆分“信息差”与“搜索差”，不作为任何标签
        env.update(STS2_RUNAI_HONEST="0", STS2_RUNAI_PRIOR_NET="off")
    elif arm.startswith("prior:"):
        env["STS2_RUNAI_PRIOR_NET"] = str(Path(arm.split(":", 1)[1].format(character=character.lower())).resolve())
        env["STS2_RUNAI_PRIOR_ROOMS"] = "common,elite,boss"
        env["STS2_RUNAI_PRIOR_MIX"] = str(mix)
        env["STS2_RUNAI_PRIOR_TEMP"] = str(temp)
    elif arm != "builtin":
        raise ValueError(f"未知臂 {arm}")
    if playout:
        env["STS2_ROLLOUT_NET"] = str(Path(playout.format(character=character.lower())).resolve())
    return env


def strip_potions(state: dict[str, Any]) -> dict[str, Any]:
    state = json.loads(json.dumps(state))
    state["player"]["potions"] = []
    return state


def play(row: dict[str, Any], sims: int, seed: int, potions: bool = False) -> dict[str, Any]:
    """在已设好环境变量的进程里打完一场，返回战损等。"""
    import sts2_rs

    state = row["state"] if potions else strip_potions(row["state"])
    rm = sts2_rs.RunManager(seed=int(row["rm"]["seed"]), character=row["character"],
                            ascension_level=int(row["rm"]["ascension"]), game_version=row["rm"]["game_version"])
    rm.debug_enter_combat(sts2_rs.state_from_dict(state), ROOM.get(row["room_type"], "monster"))
    agent = sts2_rs.MctsCombatAgent(seed=seed, sims=sims, boss_sims=sims)
    entry = hp = int(sts2_rs.state_to_dict(rm.combat_state())["player"]["hp"])
    lost = steps = 0
    started = time.monotonic()
    actions: list[str] = []
    while rm.phase() == "combat" and not rm.is_over() and steps < 3000:
        record = agent.step(rm)
        if record is None:
            break
        steps += 1
        actions.append(json.dumps(record.get("action"), sort_keys=True))
        cs = rm.combat_state()
        if cs is not None:
            now = int(sts2_rs.state_to_dict(cs)["player"]["hp"])
            lost += max(0, hp - now)
            hp = now
    dead = bool((rm.is_over() and not rm.player_won) or hp <= 0)
    return {"loss": entry if dead else lost, "lost": lost, "dead": dead, "entry_hp": entry, "steps": steps,
            "seconds": round(time.monotonic() - started, 3), "actions": actions}


def run_chunk(task: dict[str, Any]) -> list[dict[str, Any]]:
    os.environ.update(task["env"])
    out = []
    for row in task["rows"]:
        for seed in task["seeds"]:
            try:
                result = play(row, task["sims"], seed)
            except Exception as exc:  # noqa: BLE001
                result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            if not task.get("keep_actions"):
                result.pop("actions", None)
            out.append({"key": row["key"], "character": row["character"], "room_type": row["room_type"],
                        "encounter": row["encounter"], "seed": row["seed"], "arm": task["label"],
                        "sims": task["sims"], "search_seed": seed, **result})
    return out


def load_rows(entries: Path, keys: set[str] | None, characters: set[str] | None) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(entries.glob("*/*/seed-*.jsonl")):
        if "teacher" in path.name:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if keys is not None and row["key"] not in keys:
                continue
            if characters is not None and row["character"] not in characters:
                continue
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", type=Path, default=release_path('COMBAT_PRIOR_MCTS_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'))
    parser.add_argument("--keys", type=Path, default=None, help="只跑文件里列出的战斗编号（每行一个）")
    parser.add_argument("--characters", default=None)
    parser.add_argument("--arm", default="uniform")
    parser.add_argument("--label", default=None, help="结果里的臂名（默认同 --arm）")
    parser.add_argument("--mix", type=float, default=0.5)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--playout", default=None, help="推演网络 JSON 模板，{character} 换成小写角色名")
    parser.add_argument("--env", action="append", default=[], metavar="K=V",
                        help="额外的上游环境变量（可多次），如 STS2_RUNAI_MCTS_OVERRIDES=tie_eps=0,c_puct=0.5")
    parser.add_argument("--sims", type=int, default=1000)
    parser.add_argument("--seeds", default="0", help="搜索种子，逗号分隔")
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--keep-actions", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    keys = set(args.keys.read_text().split()) if args.keys else None
    characters = set(args.characters.split(",")) if args.characters else None
    rows = load_rows(args.entries, keys, characters)
    done: set[tuple[str, int]] = set()
    label = args.label or args.arm
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["arm"] == label and r["sims"] == args.sims and r.get("status") != "error":
                done.add((r["key"], r["search_seed"]))
    seeds = [int(s) for s in args.seeds.split(",")]
    # 贵的（首领）先跑
    order = {"boss": 0, "elite": 1}
    rows = [r for r in rows if any((r["key"], s) not in done for s in seeds)]
    rows.sort(key=lambda r: (order.get(r["room_type"], 2), r["key"]))
    tasks = []
    for character in sorted({r["character"] for r in rows}):
        mine = [r for r in rows if r["character"] == character]
        env = arm_env(args.arm, character, args.mix, args.temp, args.playout)
        env.update(dict(item.split("=", 1) for item in args.env))
        for i in range(0, len(mine), args.chunk):
            tasks.append({"env": env, "rows": mine[i:i + args.chunk], "sims": args.sims, "seeds": seeds,
                          "label": label, "keep_actions": args.keep_actions})
    tasks.sort(key=lambda t: order.get(t["rows"][0]["room_type"], 2))
    print(f"{len(rows)} 场，{len(tasks)} 个任务，臂 {label}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = iter(tasks)
    with args.output.open("a", encoding="utf-8") as stream, ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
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
