"""战斗 MCTS 先验试验的汇总表：诚实 MCTS 各臂对真 CombatSolver 极高的差距、预算扫描与配对检验。

读 ``scripts/combat_prior_mcts.py`` 的结果文件（可多个）、``scripts/combat_prior_collect.py`` 的入场行与
对拍全量的真 CombatSolver 极高结果（``log/combatsolver_duel_20261117/real*.jsonl``），输出 Markdown 表格。
损失口径与对拍相同：累计战损（不扣回复），阵亡按入场生命计。同一场多个搜索种子时取平均，阵亡记比例。
配对检验：战损差按战斗求均值后做配对 t（大样本正态近似）；阵亡按（战斗，搜索种子）配对做精确 McNemar。
"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import itertools
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

DUEL = Path("log/combatsolver_duel_20261117")
ROOM_ZH = {"boss": "首领", "elite": "精英", "monster": "普通", "event": "普通"}
CHAR_ZH = {"Ironclad": "铁甲战士", "Silent": "静默猎手", "Defect": "故障机器人", "Regent": "储君",
           "Necrobinder": "亡灵契约师"}


def load_cs(config: str = "cs_veryhigh") -> dict[str, dict[str, Any]]:
    out = {}
    for name in ("real.jsonl", "real_monster.jsonl"):
        for line in (DUEL / name).read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if d["config"] == config and d.get("status") == "ok":
                out[d["fight"]] = {"loss": float(d["loss"]), "dead": not d["won"]}
    return out


def load_entries(entries: Path, keys: set[str] | None = None) -> dict[str, dict[str, Any]]:
    out = {}
    for path in sorted(entries.glob("*/*/seed-*.jsonl")):
        if "teacher" in path.name:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if keys is None or d["key"] in keys:
                d.pop("state", None)
                d.pop("spec", None)
                out[d["key"]] = d
    return out


def load_runs(paths: Iterable[Path]) -> dict[tuple[str, int], dict[str, dict[int, dict[str, Any]]]]:
    """(臂, 模拟次数) → 战斗 → 搜索种子 → 结果。"""
    runs: dict[tuple[str, int], dict[str, dict[int, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if d.get("status") == "error":
                continue
            runs[(d["arm"], int(d["sims"]))][d["key"]][int(d["search_seed"])] = d
    return runs


def fight_mean(results: dict[int, dict[str, Any]]) -> tuple[float, float, float]:
    """一场战斗多个搜索种子的平均战损、阵亡比例、平均每步秒数。"""
    vals = list(results.values())
    steps = sum(v["steps"] for v in vals) or 1
    return (sum(v["loss"] for v in vals) / len(vals), sum(v["dead"] for v in vals) / len(vals),
            sum(v["seconds"] for v in vals) / steps)


def name_of(entry: dict[str, Any]) -> str:
    from datagen.knowledge.terminology import official_name

    return official_name(entry["encounter"]) or entry["encounter"]


def fmt(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}"


def gap_table(entries: dict[str, dict[str, Any]], cs: dict[str, dict[str, Any]], arm: dict[str, dict[int, Any]],
              keys: list[str], group: Callable[[dict[str, Any]], str], label: str) -> str:
    rows: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for k in keys:
        if k not in arm or k not in cs:
            continue
        loss, dead, _ = fight_mean(arm[k])
        rows[group(entries[k])].append((cs[k]["loss"], float(cs[k]["dead"]), loss, dead))
        rows["合计"].append((cs[k]["loss"], float(cs[k]["dead"]), loss, dead))
    out = [f"| {label} | 场数 | 真CS·极高 战损／阵亡 | 诚实MCTS 战损／阵亡 | 差（MCTS−CS） | MCTS更差场数 |",
           "|---|---:|---|---|---:|---:|"]
    order = sorted((g for g in rows if g != "合计"), key=lambda g: -len(rows[g])) + ["合计"]
    for g in order:
        r = rows[g]
        n = len(r)
        cl, cd = sum(x[0] for x in r) / n, sum(x[1] for x in r)
        ml, md = sum(x[2] for x in r) / n, sum(x[3] for x in r)
        worse = sum(1 for x in r if x[2] > x[0] + 0.5)
        out.append(f"| {g} | {n} | {fmt(cl)}／{fmt(cd, 0)} | {fmt(ml)}／{fmt(md, 1)} | {fmt(ml - cl)} | {worse} |")
    return "\n".join(out)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def normal_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def paired(a: dict[str, dict[int, Any]], b: dict[str, dict[int, Any]], keys: list[str]) -> dict[str, Any]:
    """b 相对 a：战损差（b−a，按战斗平均后配对 t）、阵亡 McNemar（按战斗×种子配对）。"""
    diffs, only_a, only_b, pairs = [], 0, 0, 0
    better = worse = 0
    for k in keys:
        if k not in a or k not in b:
            continue
        seeds = sorted(set(a[k]) & set(b[k]))
        if not seeds:
            continue
        d = sum(b[k][s]["loss"] - a[k][s]["loss"] for s in seeds) / len(seeds)
        diffs.append(d)
        better += d < -0.5
        worse += d > 0.5
        for s in seeds:
            pairs += 1
            only_a += a[k][s]["dead"] and not b[k][s]["dead"]
            only_b += b[k][s]["dead"] and not a[k][s]["dead"]
    n = len(diffs)
    if n < 2:
        return {"n": n}
    mean = sum(diffs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / (n - 1))
    se = sd / math.sqrt(n) if sd > 0 else 0.0
    return {"n": n, "pairs": pairs, "diff": mean, "se": se, "p": normal_p(mean / se) if se else 1.0,
            "better": better, "worse": worse, "deaths_only_a": only_a, "deaths_only_b": only_b,
            "p_deaths": mcnemar_exact(only_a, only_b)}


def compare_table(entries: dict[str, dict[str, Any]], base: dict[str, Any], arms: list[tuple[str, dict[str, Any]]],
                  keys: list[str], group: Callable[[dict[str, Any]], str], label: str) -> str:
    out = [(f"| {label} | 对照臂 | 场数 | 对照 战损／阵亡 | 试验 战损／阵亡 | 战损差±标准误 | p | 更好／更差场数 | "
           "阵亡 仅对照／仅试验 | McNemar p |"), "|---|---|---:|---|---|---|---:|---|---|---:|"]
    groups: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        if k in entries:
            groups[group(entries[k])].append(k)
            groups["合计"].append(k)
    order = sorted((g for g in groups if g != "合计"), key=lambda g: -len(groups[g])) + ["合计"]
    for name, arm in arms:
        for g in order:
            ks = [k for k in groups[g] if k in base and k in arm]
            r = paired(base, arm, ks)
            if r.get("n", 0) < 2:
                continue
            bl = sum(fight_mean(base[k])[0] for k in ks) / len(ks)
            bd = sum(fight_mean(base[k])[1] for k in ks)
            al = sum(fight_mean(arm[k])[0] for k in ks) / len(ks)
            ad = sum(fight_mean(arm[k])[1] for k in ks)
            out.append(f"| {g} | {name} | {r['n']} | {fmt(bl)}／{fmt(bd, 1)} | {fmt(al)}／{fmt(ad, 1)} | "
                       f"{r['diff']:+.2f}±{r['se']:.2f} | {r['p']:.2g} | {r['better']}／{r['worse']} | "
                       f"{r['deaths_only_a']}／{r['deaths_only_b']} | {r['p_deaths']:.2g} |")
    return "\n".join(out)


def scan_table(entries: dict[str, dict[str, Any]], cs: dict[str, dict[str, Any]], base: dict[str, Any],
               arms: list[tuple[str, dict[str, Any]]], keys: list[str]) -> str:
    """多个臂对同一对照臂的紧凑表：每房型“战损／阵亡（差±标准误，p）”，另列每步秒数。"""
    rooms = ("boss", "elite", "monster")
    head = "| 臂 | " + " | ".join(f"{ROOM_ZH[r]} 战损／阵亡（差±标准误，p；阵亡 仅对照／仅试验）" for r in rooms) + " | 每步秒 |"
    out = [head, "|---|" + "---|" * (len(rooms) + 1)]
    for name, a in [("对照", base), *arms]:
        cells = []
        for r in rooms:
            ks = [k for k in keys if entries[k]["room_type"] == r and k in a and k in base]
            if not ks:
                cells.append("—")
                continue
            loss = sum(fight_mean(a[k])[0] for k in ks) / len(ks)
            dead = sum(fight_mean(a[k])[1] for k in ks)
            cell = f"{fmt(loss)}／{fmt(dead, 1)}"
            if a is not base:
                p = paired(base, a, ks)
                if p.get("n", 0) >= 2:
                    cell += f"（{p['diff']:+.2f}±{p['se']:.2f}，{p['p']:.2g}；{p['deaths_only_a']}／{p['deaths_only_b']}）"
            cells.append(cell)
        ks = [k for k in keys if k in a]
        steps = sum(sum(v["steps"] for v in a[k].values()) for k in ks) or 1
        secs = sum(sum(v["seconds"] for v in a[k].values()) for k in ks)
        out.append(f"| {name} | " + " | ".join(cells) + f" | {secs / steps:.3f} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entries", type=Path, default=release_path('COMBAT_PRIOR_REPORT_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'))
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--keys", type=Path, default=release_path('COMBAT_PRIOR_REPORT_DATA_COMBAT_PRIOR_EVAL_KEYS_TXT', 'data/combat_prior/eval_keys.txt'))
    parser.add_argument("--section", choices=("gap", "sweep", "compare", "encounters", "scan"), default="gap")
    parser.add_argument("--base", default="uniform@1000")
    parser.add_argument("--arms", default="")
    args = parser.parse_args(argv)
    keys = sorted(set(args.keys.read_text().split()))
    entries = load_entries(args.entries, set(keys))
    cs = load_cs()
    runs = load_runs(args.runs)

    def arm(spec: str) -> dict[str, Any]:
        name, _, sims = spec.partition("@")
        return runs[(name, int(sims or 1000))]

    keys = [k for k in keys if k in entries]
    room = lambda e: ROOM_ZH[e["room_type"]]
    char = lambda e: CHAR_ZH[e["character"]]
    if args.section == "gap":
        base = arm(args.base)
        print("### 按房型\n\n" + gap_table(entries, cs, base, keys, room, "房型"))
        for r in ("boss", "elite", "monster"):
            ks = [k for k in keys if entries[k]["room_type"] == r]
            print(f"\n### {ROOM_ZH[r]}·按角色\n\n" + gap_table(entries, cs, base, ks, char, "角色"))
    elif args.section == "encounters":
        base = arm(args.base)
        rows = []
        for r in ("boss", "elite", "monster"):
            groups: dict[str, list[str]] = defaultdict(list)
            for k in keys:
                if entries[k]["room_type"] == r and k in base and k in cs:
                    groups[name_of(entries[k])].append(k)
            for g, ks in groups.items():
                ml = sum(fight_mean(base[k])[0] for k in ks) / len(ks)
                md = sum(fight_mean(base[k])[1] for k in ks)
                cl = sum(cs[k]["loss"] for k in ks) / len(ks)
                cd = sum(cs[k]["dead"] for k in ks)
                rows.append((ml - cl, ROOM_ZH[r], g, len(ks), cl, cd, ml, md))
        rows.sort(reverse=True)
        print("| 房型 | 遭遇 | 场数 | 真CS·极高 战损／阵亡 | 诚实MCTS 战损／阵亡 | 差 | 差×场数 |\n|---|---|---:|---|---|---:|---:|")
        for gap, r, g, n, cl, cd, ml, md in rows[:20]:
            print(f"| {r} | {g} | {n} | {fmt(cl)}／{cd} | {fmt(ml)}／{fmt(md, 1)} | {fmt(gap)} | {fmt(gap * n, 0)} |")
    elif args.section == "sweep":
        sims = sorted({s for (_, s) in runs})
        name = args.base.partition("@")[0]
        ks = [k for k in keys if all(k in runs[(name, s)] for s in sims)]
        print("| 房型 | 场数 | 真CS·极高 | " + " | ".join(f"{s} 次 战损／阵亡／每步秒" for s in sims) + " |")
        print("|---|---:|---|" + "---|" * len(sims))
        for r in ("boss", "elite", "monster", None):
            sub = [k for k in ks if r is None or entries[k]["room_type"] == r]
            if not sub:
                continue
            cells = []
            for s in sims:
                vals = [fight_mean(runs[(name, s)][k]) for k in sub]
                cells.append(f"{fmt(sum(v[0] for v in vals) / len(vals))}／{fmt(sum(v[1] for v in vals), 1)}／"
                             f"{sum(v[2] for v in vals) / len(vals):.3f}")
            cl = sum(cs[k]["loss"] for k in sub if k in cs) / max(1, sum(1 for k in sub if k in cs))
            cd = sum(cs[k]["dead"] for k in sub if k in cs)
            print(f"| {ROOM_ZH[r] if r else '合计'} | {len(sub)} | {fmt(cl)}／{cd} | " + " | ".join(cells) + " |")
        for a, b in itertools.pairwise(sims):
            r = paired(runs[(name, a)], runs[(name, b)], ks)
            if r.get("n", 0) >= 2:
                print(f"\n{b} 对 {a}：战损差 {r['diff']:+.2f}±{r['se']:.2f}（p={r['p']:.2g}），阵亡 仅{a} {r['deaths_only_a']}／仅{b} "
                      f"{r['deaths_only_b']}（McNemar p={r['p_deaths']:.2g}）")
    elif args.section == "scan":
        base = arm(args.base)
        specs = [a for a in args.arms.split(",") if a] or sorted(f"{n}@{s}" for n, s in runs if f"{n}@{s}" != args.base)
        print(scan_table(entries, cs, base, [(spec, arm(spec)) for spec in specs], keys))
    else:
        base = arm(args.base)
        arms = [(spec, arm(spec)) for spec in args.arms.split(",") if spec]
        print("### 按房型\n\n" + compare_table(entries, base, arms, keys, room, "房型"))
        for r in ("boss", "elite"):
            ks = [k for k in keys if entries[k]["room_type"] == r]
            print(f"\n### {ROOM_ZH[r]}·按角色\n\n" + compare_table(entries, base, arms, ks, char, "角色"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
