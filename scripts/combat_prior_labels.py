"""用真 CombatSolver 求解保存的入场状态，留下整场路线，并在模拟器里回放核对，作为战斗 MCTS 出牌先验的标签。

入场行来自 ``scripts/combat_prior_collect.py``。每场：按模拟器第一回合核对建局（``combatsolver_duel.align_spec``，
校正遗物计数）→ 真 CombatSolver 求解（禁药；档位按房型，默认首领／精英中档、普通快档）→ 读宿主的
``route.json`` → 在模拟器里从同一入场状态（去药水）逐步执行路线（``replay_route``），记录每个出牌／结束回合
决策点的 CS 动作。回放与 CS 预测不一致或中途找不到牌时，只保留分歧前的决策点。

**评测保留种子 0—19 的战斗默认拒绝**（它们只作留出评测，``--allow-eval-seeds`` 仅供诊断）。
上帝视角：CombatSolver 读真实抽牌顺序；负责人批准的 NOSL 例外，范围仅限战斗 MCTS 先验的训练标签，
不进入 LLM 的训练数据、模型输入或正式评测。

宿主用常驻进程（``scripts.combatsolver_bridge.pool.ResidentWorker``，只调用不改），每个线程独占一个进程，
求解后立刻读该进程输出目录里的路线。
"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import queue
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

EVAL_SEEDS = range(20)
DEFAULT_TIERS = {"boss": "medium", "elite": "medium", "monster": "fast", "event": "fast"}


def same_card(a: str, b: str) -> bool:
    from scripts.combatsolver_align import ident

    return ident(a) == ident(b)


def answer_choice(cs: Any, wanted: list[str]) -> bool:
    """按牌 id 回答当前待选（同 combatsolver_cs_route._answer）。"""
    choice = cs.pending_choice()
    if choice is None:
        return False
    cards = [dict(option, index=option.get("index", i)) for i, option in enumerate(choice.get("cards") or [])]
    picked: list[int] = []
    for card_id in wanted:
        for option in cards:
            if option["index"] not in picked and same_card(option["id"], card_id):
                picked.append(option["index"])
                break
    if not picked and int(choice.get("min_select") or 0) == 0:
        cs.apply_step({"action": "choose", "selection": [], "index": None})
        return True
    if not picked:
        picked = [cards[0]["index"]]
    cs.apply_step({"action": "choose", "index": picked[0], "selection": picked})
    return True


def sim_action(cs: Any, action: dict[str, Any]) -> dict[str, Any] | None:
    """CS 路线动作 → 模拟器动作（出牌按牌 id 的第几张、目标按序号）；找不到返回 None。"""
    import sts2_rs

    if action["kind"] == "EndTurn":
        return {"action": "end_turn"}
    if action["kind"] != "PlayCard":
        return None
    hand = sts2_rs.state_to_dict(cs)["deck"]["hand"]
    same = [i for i, c in enumerate(hand) if same_card(c["id"], action["cardId"])]
    if len(same) <= int(action.get("cardOccurrence") or 0):
        return None
    target = action.get("targetIndex")
    return {"action": "play", "card_index": same[int(action.get("cardOccurrence") or 0)],
            "target_index": target if target is not None and target >= 0 else None}


def replay_route(state: dict[str, Any], route: list[dict[str, Any]], on_decision: Any = None) -> dict[str, Any]:
    """在模拟器里从入场状态执行 CS 路线。on_decision(cs, sim_action, step) 在每个出牌／结束回合前调用。

    返回 status（done／card_missing／rejected／unsupported）、执行到的步数、累计战损、是否胜利。
    """
    import sts2_rs

    cs = sts2_rs.state_from_dict(state)
    hp = start = int(sts2_rs.state_to_dict(cs)["player"]["hp"])
    lost = 0
    pending: list[list[str]] = []
    for number, action in enumerate(route):
        if cs.terminal_value()[0]:
            break
        # 回合开始的选择（知识恶魔的诅咒等）挂在触发它的动作上（多为结束回合）：有待选就先答掉积压的
        while pending and cs.pending_choice() is not None:
            answer_choice(cs, pending.pop(0))
        step = sim_action(cs, action)
        if step is None:
            return {"status": "card_missing" if action["kind"] == "PlayCard" else f"unsupported_{action['kind']}",
                    "steps": number, "lost": lost, "won": False, "entry_hp": start}
        if on_decision is not None:
            on_decision(cs, step, number)
        try:
            cs.apply_step(step)
            choices = list(action.get("nestedChoices") or [])
            if action.get("choice"):
                choices.insert(int(action.get("nestedChoicesBeforePrimary") or 0), action["choice"])
            for group in choices:
                if not answer_choice(cs, [c["cardId"] for c in group["cards"]]):
                    break
            pending.extend([c["cardId"] for c in group["cards"]] for group in action.get("turnStartChoices") or [])
            while pending and cs.pending_choice() is not None:
                answer_choice(cs, pending.pop(0))
        except Exception as exc:  # noqa: BLE001
            return {"status": "rejected", "steps": number, "lost": lost, "won": False, "entry_hp": start,
                    "error": str(exc)[:200]}
        now = int(sts2_rs.state_to_dict(cs)["player"]["hp"])
        lost += max(0, hp - now)
        hp = now
    over = bool(cs.terminal_value()[0])
    return {"status": "done", "steps": len(route), "lost": lost, "won": over and hp > 0, "over": over,
            "entry_hp": start}


def strip_potions(state: dict[str, Any]) -> dict[str, Any]:
    state = json.loads(json.dumps(state))
    state["player"]["potions"] = []
    return state


def solve_one(row: dict[str, Any], worker: Any, tier: str) -> dict[str, Any]:
    from scripts.combatsolver_duel import align_spec
    from scripts.combatsolver_eval import summarize, tier_args

    out: dict[str, Any] = {"key": row["key"], "character": row["character"], "seed": row["seed"],
                           "room_type": row["room_type"], "encounter": row["encounter"], "tier": tier,
                           "entry_hp": row["sim_turn1"]["hp"]}
    spec = dict(row["spec"], rng_post=row["sim_turn1"]["rng"], turn1_choices=[])
    fixed, info = align_spec(spec, row["sim_turn1"], Path("."),
                             lambda candidate: worker.run(candidate, [], milestone="M1", timeout=300))
    out["align"] = {k: info.get(k) for k in ("status", "probes", "diffs", "relic_counter_diffs")}
    if info.get("status") != "ok":
        out["status"] = "align_error"
        return out
    started = time.monotonic()
    res = worker.run(fixed, [*tier_args(tier), "--dop", "1"], timeout=1800)
    out["solve_wall"] = round(time.monotonic() - started, 2)
    out["cs"] = summarize(res, int(row["sim_turn1"]["hp"]))
    route_path = worker.workdir / "job" / "route.json"
    if out["cs"].get("status") != "ok" or not route_path.exists():
        out["status"] = "solve_error"
        return out
    route = json.loads(route_path.read_text(encoding="utf-8"))
    out["route"] = route
    replay = replay_route(strip_potions(row["state"]), route)
    out["replay"] = replay
    cs_loss = out["cs"].get("projected_loss")
    out["status"] = "ok"
    out["replay_matches"] = replay["status"] == "done" and replay.get("won") == out["cs"].get("won") \
        and (not replay.get("won") or replay["lost"] == cs_loss)
    return out


def load_rows(entries: Path, allow_eval: bool) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(entries.glob("*/*/seed-*.jsonl")):
        if "teacher" in path.name:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["seed"] in EVAL_SEEDS and not allow_eval:
                continue
            if row.get("pending_choice_turn1"):
                continue
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", type=Path, default=release_path('COMBAT_PRIOR_LABELS_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'))
    parser.add_argument("--output", type=Path, default=release_path('COMBAT_PRIOR_LABELS_DATA_COMBAT_PRIOR_LABELS_JSONL', 'data/combat_prior/labels.jsonl'))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--tiers", default="", help="覆盖档位，如 boss=veryhigh,elite=medium")
    parser.add_argument("--rooms", default="boss,elite,monster,event")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--allow-eval-seeds", action="store_true", help="仅诊断：允许求解种子 0—19")
    args = parser.parse_args(argv)
    from scripts.combatsolver_bridge.pool import ResidentWorker

    tiers = dict(DEFAULT_TIERS)
    if args.tiers:
        tiers.update(dict(part.split("=") for part in args.tiers.split(",")))
    rooms = set(args.rooms.split(","))
    rows = [r for r in load_rows(args.entries, args.allow_eval_seeds) if r["room_type"] in rooms]
    done: set[str] = set()
    if args.output.exists():
        done = {json.loads(line)["key"] for line in args.output.read_text(encoding="utf-8").splitlines() if line}
    rows = [r for r in rows if r["key"] not in done]
    order = {"boss": 0, "elite": 1}
    rows.sort(key=lambda r: (order.get(r["room_type"], 2), r["key"]))
    if args.limit:
        rows = rows[:args.limit]
    print(f"{len(rows)} 场待求解", flush=True)
    base = release_path('COMBAT_PRIOR_LABELS_RUNTIME_COMBAT_PRIOR_POOL', 'runtime/combat_prior_pool').resolve() / time.strftime("%H%M%S")
    workers: queue.Queue[Any] = queue.Queue()
    pool = [ResidentWorker(base / f"w{i:03d}", dop=1, gc_server=True) for i in range(args.workers)]
    for worker in pool:
        workers.put(worker)
    lock = threading.Lock()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stream = args.output.open("a", encoding="utf-8")

    def task(row: dict[str, Any]) -> None:
        worker = workers.get()
        try:
            result = solve_one(row, worker, tiers.get(row["room_type"], "fast"))
        except Exception as exc:  # noqa: BLE001
            result = {"key": row["key"], "status": "error",
                      "error": "".join(traceback.format_exception(exc))[-1500:]}
        finally:
            workers.put(worker)
        with lock:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()

    try:
        with ThreadPoolExecutor(args.workers) as executor:
            list(executor.map(task, rows))
    finally:
        stream.close()
        for worker in pool:
            worker.close()
        shutil.rmtree(base, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
