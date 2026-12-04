"""仅诊断：从无药入场战斗采集真实决策屏，配对比较诚实续打、推演与根搜索。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any

from scripts.combat_decision_trace import (
    OVERRIDES,
    ActionKey,
    JsonObject,
    PublicView,
    action_key,
    hp_loss,
    label,
    run_action,
)
from sim.env import CombatTeacher

s: Any = import_module("sts2_rs")
OUT = release_path('COMBAT_CANDIDATE_RESOLUTION_DATA_COMBAT_PRIOR_CANDIDATE_RESOLUTION', 'data/combat_prior/candidate_resolution')
NETS = release_path('COMBAT_CANDIDATE_RESOLUTION_THIRD_PARTY_SPIRE_MENTOR_STS2_RS_DATA_ROLLOUT_NETS', 'third_party/spire-mentor/sts2-rs/data/rollout_nets')
SOURCES = release_path('COMBAT_CANDIDATE_RESOLUTION_DATA_COMBAT_PRIOR', 'data/combat_prior')
BUDGETS = (1000, 4000, 16000, 64000)
REPLAY_LIMIT = 600
# 只用于提高采样时遇到自然选牌画面的概率；不改变战斗中任何出招。
CHOICE_DECK = {
    "DISCOVERY", "SPLASH", "ABUNDANCE", "QUASAR", "HEADBUTT", "TRUE_GRIT", "BURNING_PACT", "ARMAMENTS", "ENTROPY",
    "ACROBATICS", "SURVIVOR", "PREPARED", "CALCULATED_GAMBLE", "GAMBLE", "REFLEX", "TOOLS_OF_THE_TRADE",
    "HOLOGRAM", "SEEK", "RECYCLE", "REBOOT", "OPTIMIZE", "GRAVE_WARDEN", "PULL_FROM_BELOW", "RATTLE",
    "FALLING_STAR", "MONARCHS_GAZE", "ROYAL_GAMBLE",
}


def configure(arm: str) -> None:
    for k in tuple(os.environ):
        if k.startswith(("STS2_RUNAI_", "STS2_ROLLOUT_", "STS2_MCTS_")):
            os.environ.pop(k)
    os.environ.update(STS2_RUNAI_HONEST="belief", RAYON_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    if arm == "combo":
        os.environ["STS2_RUNAI_MCTS_OVERRIDES"] = OVERRIDES
    elif arm != "default":
        raise ValueError(arm)


def dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


def load(path: Path) -> Any:
    return json.loads(path.read_text())


@lru_cache(maxsize=32)
def entry(ref: tuple[str, int]) -> JsonObject:
    path, line = ref
    with Path(path).open() as f:
        for i, text in enumerate(f, 1):
            if i == line:
                return json.loads(text)
    raise ValueError(ref)


def manager(row: JsonObject, state: Any) -> Any:
    info = row["rm"]
    rm = s.RunManager(seed=int(info["seed"]), character=row["character"],
                      ascension_level=info["ascension"], game_version=info["game_version"])
    rm.debug_enter_combat(state, row["room_type"])
    return rm


def empty_belt(state: Any) -> None:
    if any(s.state_to_dict(state)["player"]["potions"]):
        raise ValueError("该分支药栏非空")


def make_entry(row: JsonObject) -> Any:
    if row.get("pending_choice_turn1") or row["room_type"] not in {"monster", "elite", "boss"}:
        raise ValueError("入场状态不在支持的范围内")
    raw = row["state"]
    state = s.state_from_dict({**raw, "player": {**raw["player"], "potions": []}})
    empty_belt(state)
    return manager(row, state)


def apply(rm: Any, action: JsonObject) -> None:
    result = rm.take_action(action)
    if result not in {"advanced", "run_over"}:
        raise ValueError(f"动作未成功：{result} {action}")


def structure(rm: Any) -> tuple[int, int, JsonObject, JsonObject]:
    cs = rm.combat_state()
    raw = s.state_to_dict(cs)
    return cs.ordered_hash(), cs.search_hash(), raw["rng"], raw["rng_counters"]


def restore(point: JsonObject, check: bool = True) -> tuple[JsonObject, Any]:
    row = entry(tuple(point["source"]))
    if row["key"] != point["entry"]:
        raise ValueError("入场记录与检查点不符")
    rm = make_entry(row)
    for action in point["prefix"]:
        apply(rm, action)
    if check:
        cs = rm.combat_state()
        empty_belt(cs)
        if (cs.ordered_hash() != point["ordered_hash"] or cs.search_hash() != point["search_hash"]
                or rm.available_actions() != point["legal_run"] or cs.pending_choice() != point["pending"]):
            raise ValueError(f"检查点复原不一致：{point['id']}")
    return row, rm


def identity(action: JsonObject, raw: JsonObject) -> ActionKey:
    key = action_key(action)
    if key[0] != "play":
        return key
    card = raw["deck"]["hand"][key[1]]
    content = json.dumps({k: v for k, v in card.items() if k not in {"uid", "index"}}, sort_keys=True)
    return "play", content, key[2]


def baseline_candidates(legal: list[JsonObject], record: JsonObject, raw: JsonObject,
                        view: JsonObject) -> list[JsonObject]:
    """根上实际独立搜索的动作逐项存；仅将不独立统计的完全同牌同目标合并。"""
    search = (record.get("combat_search") or {})["actions"]
    by_key = {action_key(r["action"]): r for r in search}
    if len(by_key) != len(search):
        raise ValueError("根边重复")
    rows = []
    for action in legal:
        wire = run_action(action)
        key = action_key(wire)
        if key not in by_key:
            matches = [i for i, root in by_key.items() if identity(root["action"], raw) == identity(wire, raw)]
            key = matches[0] if len(matches) == 1 else key
        rows.append((action, wire, key))
    result = []
    for idx, (run, wire, key) in enumerate(rows):
        if key != action_key(wire):
            continue
        aliases = [other for j, (_, other, k) in enumerate(rows) if j != idx and k == key]
        result.append({"run": run, "action": wire, "aliases": aliases,
                       "label": label(wire, view, [a["card_index"] for a in aliases])})
    if not set(by_key) <= {action_key(r["action"]) for r in result}:
        raise ValueError("根边不属于合法动作")
    return result


def root_stats(record: JsonObject, candidates: list[JsonObject]) -> JsonObject:
    by_key = {action_key(r["action"]): r for r in (record.get("combat_search") or {}).get("actions", [])}
    chosen = action_key(run_action(record["action"]))
    out, hit, used = [], [], set()
    for i, row in enumerate(candidates):
        keys = [action_key(a) for a in [row["action"], *row["aliases"]]]
        matched = [by_key[k] for k in keys if k in by_key]
        if len(matched) > 1:
            raise ValueError("另一轮搜索拆开了同牌候选")
        used.update(action_key(r["action"]) for r in matched)
        r = matched[0] if matched else {}
        visits = r.get("visits", 0)
        out.append({"q": r["q"] if visits else None, "visits": visits,
                    "q_var": r.get("value_var") if visits else None,
                    "p_loss": r.get("p_loss") if visits else None})
        if chosen in keys:
            hit.append(i)
    if len(hit) != 1 or used != by_key.keys():
        raise ValueError("根动作与候选表不一致")
    return {"chosen": hit[0], "actions": out}


@lru_cache(maxsize=1)
def public_view() -> PublicView:
    return PublicView()


def collect_one(out: Path, ref: tuple[str, int], max_steps: int) -> tuple[str, int, int]:
    row = entry(ref)
    path = out / "fights" / f"{row['key']}.json"
    if path.exists():
        old = load(path)
        return row["key"], len(old), sum(p["kind"] == "choice" for p in old)
    rm = make_entry(row)
    rm_copy = make_entry(row)
    agent = CombatTeacher(seed=8291, sims=1000, boss_sims=1000).agent
    prefix, points = [], []
    start = time.monotonic()
    for step in range(max_steps):
        if rm.phase() != "combat" or rm.is_over():
            break
        cs = rm.combat_state()
        legal = rm.available_actions()
        pending = cs.pending_choice()
        record = agent.step(rm)
        if not record or record["action"] not in legal:
            raise ValueError(f"老师未执行合法动作：{row['key']}/{step}")
        # 重放使用运行器而非有损的战斗字典反序列化；核对每一步（含随机游标，不导出游标）。
        apply(rm_copy, record["action"])
        if structure(rm) != structure(rm_copy):
            raise ValueError(f"重放不一致：{row['key']}/{step}")
        if len(legal) >= (2 if pending else 3) and (record.get("combat_search") or {}).get("actions"):
            raw = s.state_to_dict(cs)
            empty_belt(cs)
            if not pending or pending["kind"] not in {"orb_slot", "enemy_target"}:
                view = public_view().snapshot(cs, raw)
                candidates = baseline_candidates(legal, record, raw, view)
                stats = root_stats(record, candidates)
                if len(candidates) >= (2 if pending else 3) and (pending or
                        candidates[stats["chosen"]]["action"]["action"] == "play"):
                    point = {"id": f"{row['key']}__{step:03}", "entry": row["key"], "source": ref,
                             "step": step, "kind": "choice" if pending else "play", "room": row["room_type"],
                             "act": row["act"], "floor": row["floor"], "character": row["character"],
                             "ascension": row["rm"]["ascension"], "prefix": prefix.copy(),
                             "ordered_hash": cs.ordered_hash(), "search_hash": cs.search_hash(),
                             "legal_run": legal, "pending": pending, "view": view,
                             "candidates": candidates, "trace_root": stats, "trace_seconds": time.monotonic()-start}
                    points.append(point)
        prefix.append(record["action"])
    for point in points:
        point["trace_remaining"] = len(prefix) - point["step"] if rm.phase() != "combat" or rm.is_over() else None
    dump(path, points)
    return row["key"], len(points), sum(p["kind"] == "choice" for p in points)


def refs(limit: int) -> list[tuple[str, int]]:
    groups = defaultdict(list)
    seen = set()
    for folder in ("entries_fix", "entries"):
        for path in sorted((SOURCES / folder).glob("A/*/seed-*.jsonl")):
            seed_match = re.fullmatch(r"seed-(\d+)", path.stem)
            if not seed_match or int(seed_match[1]) >= 20:
                continue
            with path.open() as f:
                for i, line in enumerate(f, 1):
                    row = json.loads(line)
                    if (row["key"] in seen or row.get("pending_choice_turn1") or row["rm"]["ascension"] != 10
                            or row["room_type"] not in {"monster", "elite", "boss"}):
                        continue
                    seen.add(row["key"])
                    group = row["character"], row["room_type"]
                    deck = {c["id"].removesuffix("+1").rsplit(".", 1)[-1] for c in row["spec"]["deck"]}
                    # 对同一角色和敌人分散路线，减少同构局面；仅用入场信息排序。
                    rank = (-len(deck & CHOICE_DECK), -row["act"], row["key"])
                    groups[group].append((rank, (str(path), i), row["seed"], row["encounter"]))
    picks = {}
    for key, rows in groups.items():
        used = set()
        first, rest = [], []
        for _, ref, seed, enemy in sorted(rows):
            tag = seed, enemy
            (first if tag not in used else rest).append(ref)
            used.add(tag)
        picks[key] = first + rest
    return [rows[i] for i in range(limit) for _, rows in sorted(picks.items()) if i < len(rows)]


def select(out: Path, count: int, choices: int, ordinary: int, hard: int,
           include: Path | None = None) -> list[JsonObject]:
    points = [p for path in sorted((out / "fights").glob("*.json")) for p in load(path)]
    # 先满足类别门槛；每个格子按角色轮询，抑制同场聚集。只用战况和采集回放长度，
    # 不看任何候选续打结果或根分。短尾优先的样本是条件样本，不估计实战出现频率。
    picked = load(include) if include else []
    counts = Counter(p["character"] for p in picked)
    fights = Counter(p["entry"] for p in picked)
    used = {p["id"] for p in picked}
    # 留出一批仍有多步走的出牌点，避免单靠最后一击量出区分度。
    for goal, predicate in ((choices, lambda p: p["kind"] == "choice"),
                            (ordinary // 2, lambda p: p["kind"] == "play" and
                             6 <= (p["trace_remaining"] or 0) <= 18),
                            (ordinary, lambda p: p["kind"] == "play"),
                            (hard, lambda p: p["room"] != "monster"), (count, lambda _: True)):
        remaining = [p for p in points if predicate(p) and p["id"] not in used]
        while sum(predicate(p) for p in picked) < goal and remaining and len(picked) < count:
            p = min(remaining, key=lambda p: (counts[p["character"]], fights[p["entry"]],
                                               p["trace_remaining"] is None, p["trace_remaining"] or 1000,
                                               len(p["candidates"]), p["id"]))
            picked.append(p)
            used.add(p["id"])
            counts[p["character"]] += 1
            fights[p["entry"]] += 1
            remaining.remove(p)
    # 把最短尾部先交给工作进程，便于得到完整的单点证据。
    picked.sort(key=lambda p: (p["trace_remaining"] or 1000, p["id"]))
    dump(out / "panel.json", picked)
    return picked


def seeds(point: JsonObject, salt: int, n: int, bits: int = 31) -> list[int]:
    rng = random.Random(f"候选区分度/{point['id']}/{salt}")
    return [rng.getrandbits(bits) for _ in range(n)]


def searches(row: JsonObject, cs: Any, point: JsonObject, runs: list[tuple[int, int]]) -> list[JsonObject]:
    out = []
    for budget, seed in runs:
        start = time.monotonic()
        rm = manager(row, cs)
        record = CombatTeacher(seed=seed, sims=budget, boss_sims=budget).agent.step(rm)
        stats = root_stats(record, point["candidates"])
        out.append({"budget": budget, "seed": seed, "seconds": time.monotonic()-start, **stats})
    return out


def finish(row: JsonObject, cs: Any, action: JsonObject, world: int, policy: int, budget: int) -> JsonObject:
    # 实战世界先条件抽样；后续老师每步仍按 beliefdraw 搜索，看不到实战抽样顺序。
    rm = manager(row, cs.sample_world(world))
    rm.set_record_combat_log(True)
    apply(rm, action)
    agent = CombatTeacher(seed=policy, sims=budget, boss_sims=budget).agent
    steps = 1
    while rm.phase() == "combat" and not rm.is_over() and steps < REPLAY_LIMIT:
        if not agent.step(rm):
            raise ValueError("续打没有合法动作")
        steps += 1
    state = rm.combat_state()
    raw = s.state_to_dict(state)
    if raw["phase"] not in {"Victory", "Defeat"} or rm.combat_log_dropped():
        raise ValueError("续打未得到完整终局")
    empty_belt(state)
    return {"hp": raw["player"]["hp"], "gross": hp_loss(rm.combat_log()),
            "dead": raw["phase"] == "Defeat", "steps": steps}


def rollout(cs: Any, action: JsonObject, worlds: list[int], policies: list[int]) -> list[JsonObject]:
    out = []
    for start in range(0, len(worlds), 100):
        branches = []
        batch = policies[start:start+100]
        for world in worlds[start:start+100]:
            branch = cs.sample_world(world)
            branch.apply(action)
            branches.append(branch)
        # 保留原深度的估值；截断支路另以更深的同 seed 推演求终局。
        core = s.values_many(branches, batch)
        for i, r in enumerate(core):
            end = r if r["terminal"] else s.values_many([branches[i]], [batch[i]], depth=REPLAY_LIMIT)[0]
            out.append({"q": r["search_value"], "q_terminal": r["terminal"], "hp": end["hp"] if end["terminal"] else None,
                        "dead": not end["won"] if end["terminal"] else None})
    return out


@lru_cache(maxsize=5)
def rollout_net(character: str) -> Any:
    return s.LearnedPlayout((NETS / f"{character.lower()}.json").read_text())


def validate_forced(out: Path) -> None:
    checked = []
    for point in load(out / "panel.json"):
        row, rm = restore(point)
        cs = rm.combat_state()
        world = cs.sample_world(seeds(point, 101, 1, 64)[0])
        if world.observation_hash() != cs.observation_hash():
            raise ValueError(f"抽样改变可见状态：{point['id']}")
        legal = {action_key(a) for a in world.legal_actions()}
        for c in point["candidates"]:
            if action_key(c["action"]) not in legal:
                raise ValueError(f"推演候选非法：{point['id']} {c['label']}")
            direct = world.clone()
            direct.apply(c["action"])
            grafted = manager(row, world)
            apply(grafted, c["run"])
            actual = grafted.combat_state()
            if (direct.ordered_hash(), direct.search_hash()) != (actual.ordered_hash(), actual.search_hash()):
                raise ValueError(f"首动作两接口后继不同：{point['id']} {c['label']}")
        checked.append({"id": point["id"], "candidates": len(point["candidates"])})
    dump(out / "forced_action_validation.json", checked)
    print(f"{len(checked)} 点、{sum(c['candidates'] for c in checked)} 个候选的重放及首动作一致")


def measure_structure(cs: Any, point: JsonObject) -> JsonObject:
    result: JsonObject = {"n_legal": len(point["candidates"]),
              "n_visited": sum(r["visits"] > 0 for r in point["trace_root"]["actions"])}
    if point["kind"] == "choice":
        expl = rollout_net(point["character"]).explain(cs)
        if {action_key(a) for a in expl["actions"]} != {action_key(c["action"]) for c in point["candidates"]}:
            raise ValueError("推演候选与树根候选不一致")
        result["logits"] = expl["logits"]
    return result


def measure_job(out: Path, point: JsonObject, stage: str, repetitions: int, budget: int) -> tuple[str, str, float]:
    path = out / stage / f"{point['id']}.json"
    if path.exists():
        old = load(path)
        if old["repetitions"] < repetitions or old["budget"] != budget:
            raise ValueError(f"参数与已有文件不符：{path}")
        return point["id"], stage, old["seconds"]
    start = time.monotonic()
    row, rm = restore(point)
    cs = rm.combat_state()
    worlds = seeds(point, 101, repetitions, 64)
    policies = seeds(point, 102, repetitions)
    if stage.startswith("truth"):
        data = [[finish(row, cs, c["run"], w, p, budget) for w, p in zip(worlds, policies, strict=True)]
                for c in point["candidates"]]
    elif stage == "rollout":
        data = [rollout(cs, c["action"], worlds, policies) for c in point["candidates"]]
    elif stage == "noise":
        data = searches(row, cs, point, [(budget, sp) for sp in seeds(point, 201, repetitions)])
    elif stage == "budget":
        data = searches(row, cs, point, [(b, sp) for b in BUDGETS for sp in seeds(point, 201, repetitions)])
    elif stage == "root_default":
        data = searches(row, cs, point, [(budget, seeds(point, 201, 1)[0])])
    elif stage == "structure":
        data = measure_structure(cs, point)
    else:
        raise ValueError(stage)
    wall = time.monotonic() - start
    dump(path, {"id": point["id"], "stage": stage, "seconds": wall, "repetitions": repetitions, "budget": budget,
                "world_seeds": worlds if stage.startswith("truth") or stage == "rollout" else [],
                "policy_seeds": policies if stage.startswith("truth") or stage == "rollout" else [], "data": data})
    return point["id"], stage, wall


def finish_candidate(out: Path, point: JsonObject, stage: str, n: int, budget: int, i: int) -> tuple[str, int]:
    # 大候选屏可逐候选并行；中断时已完成的候选无需重算。
    path = out / "parts" / stage / point["id"] / f"{i:03}_{n}_{budget}.json"
    if not path.exists():
        row, rm = restore(point)
        cs = rm.combat_state()
        worlds, policies = seeds(point, 101, n, 64), seeds(point, 102, n)
        values = [finish(row, cs, point["candidates"][i]["run"], world, policy, budget)
                  for world, policy in zip(worlds, policies, strict=True)]
        dump(path, values)
    return point["id"], i


def split_truth(out: Path, point: JsonObject, stage: str, n: int, budget: int, arm: str, workers: int) -> None:
    path = out / stage / f"{point['id']}.json"
    if path.exists():
        return
    start = time.monotonic()
    k = len(point["candidates"])
    run_batch(out, [(point, stage, n, budget, i) for i in range(k)], finish_candidate, arm, workers)
    data = [load(out / "parts" / stage / point["id"] / f"{i:03}_{n}_{budget}.json") for i in range(k)]
    if not path.exists():
        dump(path, {"id": point["id"], "stage": stage, "seconds": time.monotonic() - start,
                    "repetitions": n, "budget": budget, "world_seeds": seeds(point, 101, n, 64),
                    "policy_seeds": seeds(point, 102, n), "data": data})


def run_batch(out: Path, jobs: list[tuple[Any, ...]], fn: Any, arm: str, workers: int) -> None:
    print(f"PID {os.getpid()}；{len(jobs)} 个工作项；{workers} 个 CPU 工作进程；{s.build_info()}", flush=True)
    errors = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=configure, initargs=(arm,)) as ex:
        work = {ex.submit(fn, out, *args): args for args in jobs}
        for future in as_completed(work):
            try:
                print(*future.result(), flush=True)
            except Exception as exc:  # noqa: BLE001 — 隔离失败工作项，保留其他实测
                args = work[future]
                print("失败", args[0].get("id") if isinstance(args[0], dict) else args[0], repr(exc), flush=True)
                errors += 1
    if errors:
        raise SystemExit(f"{errors} 项失败")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-cell", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=160)
    p.add_argument("--entry", action="append", default=[])
    p = sub.add_parser("select")
    for opt, default in (("count", 150), ("choices", 55), ("ordinary", 55), ("hard", 35)):
        p.add_argument(f"--{opt}", type=int, default=default)
    p.add_argument("--include", type=Path)
    sub.add_parser("validate")
    p = sub.add_parser("measure")
    p.add_argument("stage", choices=("truth", "truth_default", "rollout", "noise", "budget", "root_default", "structure"))
    p.add_argument("--panel", type=Path)
    p.add_argument("--exclude-panel", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--repetitions", type=int)
    p.add_argument("--sims", type=int, default=1000)
    p.add_argument("--limit", type=int)
    p.add_argument("--point", action="append", default=[])
    p.add_argument("--split-candidates", action="store_true", help="仅限一个点的诚实续打，逐候选分配 CPU 工作项")
    args = parser.parse_args()
    if args.cmd == "collect":
        references = [r for r in refs(args.per_cell) if not args.entry or entry(r)["key"] in args.entry]
        run_batch(args.out, [(r, args.max_steps) for r in references], collect_one, "combo", args.workers)
    elif args.cmd == "select":
        picked = select(args.out, args.count, args.choices, args.ordinary, args.hard, args.include)
        print(len(picked), Counter(p["kind"] for p in picked), Counter(p["room"] for p in picked),
              Counter(p["character"] for p in picked))
    elif args.cmd == "validate":
        configure("combo")
        validate_forced(args.out)
    else:
        stage = args.stage
        n = args.repetitions if args.repetitions is not None else {
            "truth": 32, "truth_default": 32, "rollout": 2000, "noise": 20, "budget": 1,
            "root_default": 1, "structure": 1}[stage]
        excluded = {p["id"] for p in load(args.exclude_panel)} if args.exclude_panel else set()
        points = [p for p in load(args.panel or args.out / "panel.json")
                  if p["id"] not in excluded and (not args.point or p["id"] in args.point)]
        arm = "default" if stage.endswith("default") else "combo"
        if args.split_candidates:
            if stage not in {"truth", "truth_default"} or len(points) != 1:
                parser.error("--split-candidates 需指定一个续打点")
            split_truth(args.out, points[0], stage, n, args.sims, arm, args.workers)
        else:
            run_batch(args.out, [(p, stage, n, args.sims) for p in points[:args.limit]], measure_job, arm, args.workers)


if __name__ == "__main__":
    main()
