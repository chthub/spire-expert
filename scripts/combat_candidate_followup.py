"""补采生成牌局面；不更改既有采集或老师行为。"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts import combat_candidate_resolution as cr
from scripts.combat_decision_trace import JsonObject

OUT = cr.OUT / "followup"
GENERATED = ("DISCOVERY", "SPLASH", "ABUNDANCE", "QUASAR")
GEN_CHOICE = {"add_generated_free_to_hand", "add_generated_to_hand"}
TARGETS = {"generated": 50, "entropy": 50, "cast": 30}


def sources(limit: int) -> list[tuple[str, int]]:
    by: dict[str, list[tuple[tuple[bool, int, int, int], tuple[str, int]]]] = defaultdict(list)
    for path in sorted((cr.SOURCES / "entries" / "A").glob("*/*.jsonl")):
        seed = int(path.stem.split("-")[-1])
        if seed >= 20:
            continue
        with path.open() as fh:
            for i, line in enumerate(fh, 1):
                r = json.loads(line)
                if (r["room_type"] == "monster" and r["act"] == 1 and r["rm"]["ascension"] == 10
                        and not r.get("pending_choice_turn1") and len(r["state"]["deck"]["hand"]) >= 4):
                    hp = sum(e["hp"] for e in r["state"]["encounter"])
                    # 优先较短的入场战斗；同一角色尽量分散种子及敌人。
                    by[r["character"]].append(((r["floor"] >= 6, hp, seed, i), (str(path), i)))
    sorted_by_role = []
    for _, refs in sorted(by.items()):
        unique, remainder, seen = [], [], set()
        for _, ref in sorted(refs):
            seed = ref[0]
            (remainder if seed in seen else unique).append(ref)
            seen.add(seed)
        sorted_by_role.append(unique + remainder)
    return [rr[i] for i in range(limit) for rr in sorted_by_role if i < len(rr)]


def probe_card(character: str, card: str) -> JsonObject:
    st = cr.s.build_scenario_state(0, character, [card]*5, 70, 80, [], "SLIMES_WEAK",
                                  game_version="v0.111.0", ascension=10)
    return cr.s.state_to_dict(st)["deck"]["hand"][0]


def constructed_row(ref: tuple[str, int], card: str) -> JsonObject:
    original = cr.entry(ref)
    row: JsonObject = {**original, "key": f"G_{original['key']}_{card}", "origin": ref}
    raw = original["state"]
    d = raw["deck"]
    hand = d["hand"].copy()
    # 直接替换首手末位一张牌，等牌数；其余战斗状态原样保留，药栏清空。
    old = hand[-1]
    hand[-1] = {**probe_card(row["character"], card), "stable_idx": old["stable_idx"]}
    row["state"] = {**raw, "player": {**raw["player"], "potions": []}, "deck": {**d, "hand": hand}}
    return row


def restore(point: JsonObject) -> tuple[JsonObject, Any]:
    ref = tuple(point["source"])
    if Path(ref[0]).parent.name == "entries" and Path(ref[0]).stem.startswith("G_"):
        # 旧批次的派生行只用来读取来源位置；不读取其中的战斗副本。
        ref = tuple(cr.entry(ref)["origin"])
    if point["probe"] == "TOOLBOX":
        row, rm = toolbox_entry(ref)
    else:
        row = constructed_row(ref, point["probe"])
        rm = cr.make_entry(row)
    for a in point["prefix"]:
        cr.apply(rm, a)
    cs = rm.combat_state()
    if (row["key"] != point["entry"] or cs.ordered_hash() != point["ordered_hash"]
            or cs.search_hash() != point["search_hash"] or cs.pending_choice() != point["pending"]
            or rm.available_actions() != point["legal_run"]):
        raise ValueError(f"派生局面复原不同：{point['id']}")
    cr.empty_belt(cs)
    return row, rm


def snapshot(row: JsonObject, rm: Any, prefix: list[JsonObject], group: str,
             probe: str, seed: int) -> JsonObject:
    cs = rm.combat_state()
    raw = cr.s.state_to_dict(cs)
    cr.empty_belt(cs)
    view = cr.public_view().snapshot(cs, raw)
    legal = rm.available_actions()
    record = cr.CombatTeacher(seed=seed, sims=1000, boss_sims=1000).agent.step(rm.clone())
    cs_candidates = cr.baseline_candidates(legal, record, raw, view)
    pending = cs.pending_choice()
    return {"id": f"{row['key']}__{len(prefix):03}", "source": row["origin"], "entry": row["key"],
            "step": len(prefix), "kind": "choice" if pending else "play", "group": group, "probe": probe,
            "room": row["room_type"], "act": row["act"], "floor": row["floor"], "ascension": 10,
            "character": row["character"], "prefix": prefix.copy(), "pending": pending, "legal_run": legal,
            "ordered_hash": cs.ordered_hash(), "search_hash": cs.search_hash(), "view": view,
            "candidates": cs_candidates, "trace_root": cr.root_stats(record, cs_candidates)}


def collect(out: Path, ref: tuple[str, int], card: str, before: bool, seed: int) -> tuple[str, list[str]]:
    original = cr.entry(ref)
    name = f"G_{original['key']}_{card}"
    save = out / "fights" / f"{name}.json"
    if save.exists():
        previous = cr.load(save)
        if card != "QUASAR" or any(p["group"] == "generated" for p in previous):
            return name, [p["group"] for p in previous]
    row = constructed_row(ref, card)
    rm = cr.make_entry(row)
    pos = len(row["state"]["deck"]["hand"]) - 1
    a = next((a for a in rm.available_actions() if a["action"] == "play_card" and a["hand_idx"] == pos), None)
    ret = []
    if a is not None:
        if before:
            initial = snapshot(row, rm, [], "cast", card, seed)
            if len(initial["candidates"]) >= 3:
                ret.append(initial)
        cr.apply(rm, a)
        prefix = [a]
        group = "entropy" if card == "ENTROPY" else "generated"
        expected = {"entropy_transform"} if group == "entropy" else GEN_CHOICE
        agent = cr.CombatTeacher(seed=seed, sims=1000, boss_sims=1000).agent
        for _ in range(16 if group == "entropy" else 1):
            if rm.phase() != "combat" or rm.is_over():
                break
            cs = rm.combat_state()
            pending = cs.pending_choice()
            if pending and pending["kind"] in expected and len(rm.available_actions()) >= 2:
                ret.append(snapshot(row, rm, prefix, group, card, seed))
                break
            if group == "generated":
                break
            rec = agent.step(rm)
            if not rec:
                break
            prefix.append(rec["action"])
    cr.dump(save, ret)
    return name, [p["group"] for p in ret]


def toolbox_entry(ref: tuple[str, int]) -> tuple[JsonObject, Any]:
    original = cr.entry(ref)
    spec = original["spec"]
    role = original["character"]
    role_no = ("Defect", "Ironclad", "Necrobinder", "Regent", "Silent").index(role)
    seed = 6500 + 100 * role_no + int(original["seed"])
    deck = [c["id"] + (f"+{c['upgrades']}" if c.get("upgrades") else "") for c in spec["deck"]]
    relics = sorted({r["id"] for r in spec["relics"]} | {"TOOLBOX"})
    cs = cr.s.build_scenario_state(seed, role, deck, spec["hp"], spec["max_hp"], relics,
                                   original["encounter"], potions=[], ascension=10, game_version="v0.111.0")
    row: JsonObject = {**original, "key": f"G_{original['key']}_TOOLBOX", "origin": ref}
    return row, cr.manager(row, cs)


def toolbox_panel(out: Path) -> None:
    points = []
    path = out / "toolbox_panel.json"
    for ref in sources(1):
        row, rm = toolbox_entry(ref)
        if rm.combat_state().pending_choice()["kind"] not in GEN_CHOICE:
            raise ValueError("工具箱未打开原生选择画面")
        points.append(snapshot(row, rm, [], "generated", "TOOLBOX", 9581))
    cr.dump(path, points)


def extra_cast_panel(out: Path) -> None:
    main = cr.load(out / "panel.json")
    used = {p["id"] for p in main}
    n = sum(p["group"] == "cast" and p["probe"] != "ENTROPY" for p in main)
    pool = [p for path in sorted((out / "fights").glob("*.json")) for p in cr.load(path)
            if p["id"] not in used and p["group"] == "cast" and p["probe"] != "ENTROPY"]
    keep = []
    while n < TARGETS["cast"] and pool:
        counts = Counter((p["probe"], p["character"]) for p in main + keep if p["group"] == "cast")
        p = min(pool, key=lambda p: (counts[p["probe"], p["character"]], p["floor"], p["id"]))
        keep.append(p)
        pool.remove(p)
        n += 1
    if n < TARGETS["cast"]:
        raise ValueError(f"非熵的生成牌出牌点不足：{n}")
    cr.dump(out / "cast_panel.json", keep)


def read_panel(out: Path) -> list[JsonObject]:
    points: list[JsonObject] = cr.load(out / "panel.json")
    for name in ("toolbox_panel.json", "cast_panel.json"):
        path = out / name
        if path.exists():
            points.extend(cr.load(path))
    if len({p["id"] for p in points}) != len(points):
        raise ValueError("补采面板有重复点")
    return points


def lock(out: Path, limit: int) -> None:
    all_points = [p for f in sorted((out / "fights").glob("*.json")) for p in cr.load(f)]
    counts: Counter[str] = Counter()
    selected = []
    for group, n in TARGETS.items():
        remaining = [p for p in all_points if p["group"] == group]
        while remaining and counts[group] < n:
            by = Counter((p["probe"], p["character"]) for p in selected if p["group"] == group)
            p = min(remaining, key=lambda p: (by[p["probe"], p["character"]], p["floor"], p["id"]))
            remaining.remove(p)
            selected.append(p)
            counts[group] += 1
    if dict(counts) != TARGETS:
        raise ValueError(f"补采面板样本不足：{counts}；来源档 {limit}")
    cr.dump(out / "panel.json", selected)
    print(counts, flush=True)


def shard(out: Path, point: JsonObject, i: int, j: int) -> tuple[str, int, int, float]:
    f = out / "shards" / point["id"] / f"{i:03}_{j:02}.json"
    start = time.monotonic()
    if not f.exists():
        row, rm = restore(point)
        cs = rm.combat_state()
        worlds, policies = cr.seeds(point, 101, 32, 64), cr.seeds(point, 102, 32)
        a = point["candidates"][i]["run"]
        cr.dump(f, [cr.finish(row, cs, a, worlds[k], policies[k], 1000) for k in range(j, j + 8)])
    return point["id"], i, j, time.monotonic() - start


def assemble(out: Path) -> None:
    complete: Counter[str] = Counter()
    for p in read_panel(out):
        path = out / "truth" / f"{p['id']}.json"
        if not path.exists():
            k = len(p["candidates"])
            files = [[out / "shards" / p["id"] / f"{i:03}_{j:02}.json" for j in range(0, 32, 8)] for i in range(k)]
            if not all(f.exists() for row in files for f in row):
                continue
            cr.dump(path, {"id": p["id"], "stage": "truth", "budget": 1000, "repetitions": 32,
                           "world_seeds": cr.seeds(p, 101, 32, 64), "policy_seeds": cr.seeds(p, 102, 32),
                           "data": [[r for f in row for r in cr.load(f)] for row in files]})
        complete[p["group"]] += 1
    print("已完成：", complete, flush=True)


def validate(out: Path) -> None:
    counts: Counter[str] = Counter()
    candidates = 0
    for point in read_panel(out):
        row, rm = restore(point)
        cs = rm.combat_state()
        world = cs.sample_world(cr.seeds(point, 101, 1, 64)[0])
        if world.observation_hash() != cs.observation_hash():
            raise ValueError(f"抽样更改了可见信息：{point['id']}")
        for c in point["candidates"]:
            branch = cr.manager(row, world)
            if c["run"] not in branch.available_actions():
                raise ValueError(f"抽样使首动作不合法：{point['id']} {c['label']}")
            cr.apply(branch, c["run"])
            candidates += 1
        counts[point["group"]] += 1
    print(f"已核对复原、无药与首动作：{dict(counts)}，{candidates} 候选", flush=True)


def normalize_references(out: Path) -> None:
    paths = [out / "panel.json", out / "cast_panel.json", *sorted((out / "fights").glob("*.json"))]
    for f in paths:
        if not f.exists():
            continue
        points = cr.load(f)
        changed = False
        for p in points:
            path = Path(p["source"][0])
            if path.parent == out / "entries" and path.stem.startswith("G_"):
                p["source"] = cr.entry(tuple(p["source"]))["origin"]
                restore(p)
                changed = True
        if changed:
            cr.dump(f, points)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["collect", "toolbox", "extra-cast", "truth", "assemble", "normalize-references", "validate"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--per-role", type=int, default=14)
    part = ap.add_mutually_exclusive_group()
    part.add_argument("--tail", type=int, metavar="N", help="从排在末尾的 N 个点倒序补跑（仅 truth）")
    part.add_argument("--slice", nargs=2, type=int, metavar=("START", "STOP"), help="按楼层及编号排序后仅跑这个下标范围")
    args = ap.parse_args()
    if args.cmd == "collect":
        refs = sources(args.per_role)
        if len(refs) < 50:
            raise ValueError("入场来源不足")
        print(f"PID {os.getpid()}，{len(refs)} 个原始入场", flush=True)
        jobs = [(ref, card, i < 40, 5933+i) for i, ref in enumerate(refs)
                for card in (GENERATED[(i // 5 + i % 5) % 4], "ENTROPY") if card != "ENTROPY" or i < 60]
        cr.run_batch(args.out, jobs, collect, "combo", args.workers)
        lock(args.out, args.per_role)
    elif args.cmd in {"truth", "toolbox", "extra-cast"}:
        if args.cmd == "toolbox":
            cr.configure("combo")
            toolbox_panel(args.out)
            points = cr.load(args.out / "toolbox_panel.json")
        elif args.cmd == "extra-cast":
            extra_cast_panel(args.out)
            points = cr.load(args.out / "cast_panel.json")
        else:
            points = read_panel(args.out)
        # 以样本块并行，短活先完成；大局面能跨 CPU，不让最后一项卡在单核。
        points.sort(key=lambda p: (p["floor"], p["id"]))
        if args.tail is not None:
            if args.cmd != "truth" or args.tail < 1:
                ap.error("--tail 仅接受 truth 的正整数")
            points = points[-args.tail:][::-1]
        if args.slice:
            lo, hi = args.slice
            if args.cmd != "truth" or not 0 <= lo < hi <= len(points):
                ap.error("--slice 需要 truth 的有效起止下标")
            points = points[lo:hi]
        jobs = [(p, i, j) for p in points for i in range(len(p["candidates"])) for j in range(0, 32, 8)
                if not (args.out / "shards" / p["id"] / f"{i:03}_{j:02}.json").exists()]
        try:
            cr.run_batch(args.out, jobs, shard, "combo", args.workers)
        finally:
            assemble(args.out)
    elif args.cmd == "normalize-references":
        cr.configure("combo")
        normalize_references(args.out)
    elif args.cmd == "validate":
        cr.configure("combo")
        validate(args.out)
    else:
        assemble(args.out)


if __name__ == "__main__":
    main()
