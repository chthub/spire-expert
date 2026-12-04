"""复算本机贪心评测、同种子一致性与最后可见牌组分层。"""

import collections
import csv
import gzip
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream"


def quantile(values, p):
    values = sorted(values)
    x = (len(values) - 1) * p
    lo = int(x)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def stats(values):
    return {
        "min": min(values), "p25": quantile(values, .25),
        "median": statistics.median(values), "p75": quantile(values, .75),
        "max": max(values), "mean": statistics.mean(values),
    }


def main():
    vocab = (UP / "game-v0.111.0/engine/catalog/vocab.txt").read_text().splitlines()
    entities = json.loads((UP / "game-v0.111.0/engine/catalog/v0.111.0/catalog.json").read_text())["entities"]
    pools = {e["key"]: e.get("pool", "") for e in entities if e["category"] == "CARD"}
    refs = {
        "DEFECT": "table3_defect_w1-6901-8400_greedy-ability.csv",
        "REGENT": "table3_regent_w1_greedy-rerun-20261122.csv",
        "SILENT": "table3_silent_w1_greedy-rerun-20261122.csv",
    }
    all_roles, pairs, groups = {}, [], []
    for role, reference in refs.items():
        folder = ROOT / ("out/eval" if role == "DEFECT" else "out/eval-paper") / role
        with (UP / "results/table3" / reference).open() as f:
            expected = {r["seed"]: r for r in csv.DictReader(f)}
        rows = [json.loads(line) for line in (folder / "runs_s0.jsonl").read_text().splitlines()]
        step_counts = []
        role_groups = collections.defaultdict(list)
        for row in rows:
            seed = row["seed"]
            ref = expected[seed]
            pairs.append({"role": role, "seed": seed, "win": int(row["win"]), "floor": row["floor"], "ref_win": int(ref["win"]), "ref_floor": int(ref["floor"])})
            path = folder / f"A10/replays/v{row['version']}_{seed}.jsonl.gz"
            deck, relics, steps = [], [], 0
            with gzip.open(path, "rt") as f:
                next(f)
                for line in f:
                    point = json.loads(line)
                    steps += 1
                    deck = point.get("deck", deck)
                    relics = point.get("rel", relics)
            step_counts.append(steps)
            foreign = any(pools.get(vocab[c[0]], "") in {f"{r}_CARD_POOL" for r in refs.keys() | {"IRONCLAD", "NECROBINDER"} if r != role} for c in deck)
            held = {vocab[r[0]] for r in relics}
            flags = {"cross_cards": foreign}
            for relic in ("PRISMATIC_GEM", "KALEIDOSCOPE", "SEA_GLASS"):
                flags[relic] = "RELIC." + relic in held
            flags["any_three_relics"] = any(flags[r] for r in ("PRISMATIC_GEM", "KALEIDOSCOPE", "SEA_GLASS"))
            for condition, yes in flags.items():
                role_groups[(condition, yes)].append(row["win"])
        selected = [r for r in pairs if r["role"] == role]
        logname = f"eval-{role}.log" if role == "DEFECT" else f"paper-eval-{role}.log"
        seconds = re.findall(r"用时 (\d+) 秒", (ROOT / "out" / logname).read_text())
        elapsed = int(seconds[-1]) if seconds else None
        if role == "DEFECT" and elapsed is not None:
            elapsed += json.loads((ROOT / "out/defect-initial-timing.json").read_text())["seconds"]
        all_roles[role] = {
            "runs": len(rows), "wins": sum(r["win"] for r in rows),
            "stuck": sum(r["stuck"] for r in rows),
            "win_matches": sum(r["win"] == r["ref_win"] for r in selected),
            "floor_matches": sum(r["floor"] == r["ref_floor"] for r in selected),
            "both_matches": sum(r["win"] == r["ref_win"] and r["floor"] == r["ref_floor"] for r in selected),
            "floor": stats([r["floor"] for r in rows]), "steps": stats(step_counts),
            "total_steps": sum(step_counts), "seconds": elapsed,
            "decisions_per_second": sum(step_counts) / elapsed if elapsed else None,
        }
        for (condition, yes), wins in role_groups.items():
            groups.append({"role": role, "condition": condition, "present": yes, "runs": len(wins), "wins": sum(wins)})
    (ROOT / "out/eval-summary.json").write_text(json.dumps(all_roles, ensure_ascii=False, indent=2))
    for name, rows in (("paired", pairs), ("groups", groups)):
        with (ROOT / f"out/{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(all_roles, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
