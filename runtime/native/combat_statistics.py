"""Entry-equal averages and original-seed cluster-bootstrap summaries."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from combat_common import ROOT, store

METRICS = ("hp_change", "dead", "active_potions", "rounds")
ROLES = {"DEFECT": "故障机器人", "REGENT": "储君", "SILENT": "静默猎手"}
ROOMS = {"monster": "普通战", "elite": "精英战", "boss": "首领战", "event": "事件战"}


def load_json(path):
    return json.loads(path.read_text())


def read_metrics(directory):
    paths = list(directory.glob("*.json"))
    with ThreadPoolExecutor(24) as pool:
        return {(r["entry"], r["world"]): r for r in pool.map(load_json, paths)}


def paired_entries(alpha, mcts, repair):
    rows = [
        json.loads(line)
        for line in (ROOT / "selected-entries.jsonl").read_text().splitlines()
    ]
    decisions = {p.stem: load_json(p) for p in (mcts / "entries").glob("*.json")}
    assert len(decisions) == len(rows), (len(decisions), len(rows))
    a = read_metrics(alpha / "metrics")
    assert len(a) == len(rows) * 8
    direct = read_metrics(mcts / "rust/metrics")
    native = read_metrics(mcts / "native/metrics")
    repair_decisions = (
        {p.stem: load_json(p) for p in (repair / "entries").glob("*.json")}
        if repair
        else {}
    )
    repaired = read_metrics(repair / "metrics") if repair_decisions else {}
    accepted, rejected = [], []
    for row in rows:
        decision = repair_decisions.get(row["key"], decisions[row["key"]])
        backend = decision["backend"]
        native_records = repaired if row["key"] in repair_decisions else native
        metric_root = (
            repair
            if row["key"] in repair_decisions
            else mcts / ("rust" if backend == "rust_direct" else "native")
        )
        if backend == "unavailable":
            errors = {}
            for label, records in (
                ("rust_direct", direct),
                ("native", native_records),
                ("alpha", a),
            ):
                errors[label] = [
                    {"world": world, "error": records[row["key"], world].get("error")}
                    for world in range(8)
                    if (row["key"], world) in records
                    and records[row["key"], world]["status"] != "complete"
                ]
            rejected.append({**row, "backend": backend, "errors": errors})
            continue
        records = direct if backend == "rust_direct" else native_records
        left = [a[row["key"], world] for world in range(8)]
        right = [records[row["key"], world] for world in range(8)]
        if any(r["status"] != "complete" for r in left + right):
            rejected.append(
                {
                    **row,
                    "backend": "unavailable",
                    "errors": {
                        "incomplete": [
                            r.get("error")
                            for r in left + right
                            if r["status"] != "complete"
                        ]
                    },
                }
            )
            continue
        assert [r["opening_sha256"] for r in left] == [
            r["opening_sha256"] for r in right
        ], row["key"]
        values = {
            label: {
                metric: float(np.mean([r[metric] for r in side])) for metric in METRICS
            }
            for label, side in (("alpha", left), ("mcts", right))
        }
        for label, side in (("alpha", left), ("mcts", right)):
            values[label]["wins"] = sum(r["won"] for r in side)
            values[label]["deaths"] = sum(r["dead"] for r in side)
        item = {
            **row,
            "backend": backend,
            "mcts_run": str(metric_root),
            **values,
            "delta": {
                metric: values["alpha"][metric] - values["mcts"][metric]
                for metric in METRICS
            },
            "worlds": [
                {
                    "world": world,
                    "alpha": {k: left[world][k] for k in (*METRICS, "won", "seconds")},
                    "mcts": {k: right[world][k] for k in (*METRICS, "won", "seconds")},
                }
                for world in range(8)
            ],
        }
        assert np.isfinite(
            [
                item[label][metric]
                for label in ("alpha", "mcts", "delta")
                for metric in METRICS
            ]
        ).all()
        accepted.append(item)
    return rows, accepted, rejected, a, direct, native, repaired


def summarize(rows, bootstrap=10000) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "clusters": 0}
    seeds = sorted({r["source_seed"] for r in rows})
    samples = np.array(
        [[r["delta"][metric] for metric in METRICS] for r in rows], dtype=float
    )
    sums = np.array(
        [
            samples[[i for i, r in enumerate(rows) if r["source_seed"] == seed]].sum(
                axis=0
            )
            for seed in seeds
        ]
    )
    counts = np.array([sum(r["source_seed"] == seed for r in rows) for seed in seeds])
    ci = [None] * len(METRICS)
    if len(seeds) >= 2:
        rng = np.random.default_rng(20261124)
        indices = rng.integers(len(seeds), size=(bootstrap, len(seeds)))
        draws = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)[:, None]
        ci = np.quantile(draws, [0.025, 0.975], axis=0).T.tolist()
    result = {
        "n": len(rows),
        "clusters": len(seeds),
        "worlds_per_side": len(rows) * 8,
        "delta": {
            metric: {"mean": float(samples[:, j].mean()), "ci95": ci[j]}
            for j, metric in enumerate(METRICS)
        },
    }
    for side in ("alpha", "mcts"):
        result[side] = {
            metric: float(np.mean([r[side][metric] for r in rows]))
            for metric in METRICS
        }
        result[side]["hp_five"] = np.quantile(
            [r[side]["hp_change"] for r in rows], [0, 0.25, 0.5, 0.75, 1]
        ).tolist()
        result[side]["death_count"] = sum(r[side]["deaths"] for r in rows)
        result[side]["win_count_distribution"] = [
            sum(r[side]["wins"] == k for r in rows) for k in range(9)
        ]
    result["alpha_all8_mcts_notall8"] = sum(
        r["alpha"]["wins"] == 8 and r["mcts"]["wins"] < 8 for r in rows
    )
    result["mcts_all8_alpha_notall8"] = sum(
        r["mcts"]["wins"] == 8 and r["alpha"]["wins"] < 8 for r in rows
    )
    return result


def csv_entries(path, accepted):
    columns = [
        "key",
        "character",
        "source_seed",
        "act",
        "floor",
        "room",
        "encounter",
        "backend",
        "pre_room_hp",
    ]
    columns += [
        f"{side}_{metric}" for side in ("alpha", "mcts", "delta") for metric in METRICS
    ]
    columns += ["alpha_wins", "mcts_wins"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in accepted:
            writer.writerow(
                {
                    **{k: row[k] for k in columns[:9]},
                    **{
                        f"{side}_{metric}": row[side][metric]
                        for side in ("alpha", "mcts", "delta")
                        for metric in METRICS
                    },
                    "alpha_wins": row["alpha"]["wins"],
                    "mcts_wins": row["mcts"]["wins"],
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=Path, default=ROOT / "formal-alpha-v1")
    parser.add_argument("--mcts", type=Path, default=ROOT / "formal-compare-v1")
    parser.add_argument("--repair", type=Path, default=ROOT / "formal-native-repair-v2")
    args = parser.parse_args()
    all_rows, accepted, rejected, a, direct, native, repaired = paired_entries(
        args.alpha, args.mcts, args.repair
    )
    output = ROOT / "analysis-v1"
    output.mkdir(exist_ok=True)
    groups = {
        "overall": summarize(accepted),
        "act3_boss": summarize(
            [r for r in accepted if r["act"] == 3 and r["room"] == "boss"]
        ),
        "backends": {
            backend: summarize([r for r in accepted if r["backend"] == backend])
            for backend in ("rust_direct", "native")
        },
        "roles": {
            role: summarize([r for r in accepted if r["character"] == role])
            for role in ROLES
        },
        "act_room": {
            f"{act}:{room}": summarize(
                [r for r in accepted if r["act"] == act and r["room"] == room]
            )
            for act in (1, 2, 3)
            for room in ROOMS
        },
    }
    encounter_counts = Counter(r["encounter"] for r in accepted)
    groups["encounters"] = {
        encounter: summarize([r for r in accepted if r["encounter"] == encounter])
        for encounter, n in sorted(encounter_counts.items())
        if n >= 5
    }
    groups["scope"] = {
        "selected": len(all_rows),
        "accepted": len(accepted),
        "unavailable": len(rejected),
        "accepted_backend_counts": Counter(r["backend"] for r in accepted),
        "alpha_attempts": len(a),
        "rust_attempts": len(direct),
        "native_attempts": len(native),
        "native_repair_attempts": len(repaired),
        "alpha_errors": sum(r["status"] != "complete" for r in a.values()),
        "rust_errors": sum(r["status"] != "complete" for r in direct.values()),
        "native_errors": sum(r["status"] != "complete" for r in native.values()),
        "native_repair_errors": sum(
            r["status"] != "complete" for r in repaired.values()
        ),
    }
    ranked = sorted(
        groups["encounters"],
        key=lambda e: groups["encounters"][e]["delta"]["hp_change"]["mean"],
    )
    groups["weakest_encounters"] = ranked[:5]
    groups["strongest_encounters"] = ranked[-5:][::-1]
    bosses = sorted(
        [r for r in accepted if r["room"] == "boss"],
        key=lambda r: abs(r["delta"]["hp_change"]),
        reverse=True,
    )[:5]
    groups["boss_examples"] = []
    for row in bosses:
        world = min(
            range(8),
            key=lambda i: abs(
                (
                    row["worlds"][i]["alpha"]["hp_change"]
                    - row["worlds"][i]["mcts"]["hp_change"]
                )
                - row["delta"]["hp_change"]
            ),
        )
        groups["boss_examples"].append(
            {"entry": row["key"], "world": world, "backend": row["backend"]}
        )
    store(output / "summary.json", groups)
    csv_entries(output / "entry-results.csv", accepted)
    for name, rows in (("accepted.jsonl", accepted), ("unavailable.jsonl", rejected)):
        (output / name).write_text(
            "".join(
                json.dumps(
                    r, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
                + "\n"
                for r in rows
            )
        )
    print(json.dumps(groups["scope"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
