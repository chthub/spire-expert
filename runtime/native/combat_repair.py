"""Versioned re-evaluation of native choice-phase serialization false mismatches.

The headless adapter always labels a reconstructed native board PlayerPlayPhase.
A real paused draw/turn-start choice can correctly be PlayerDraw in the Rust
continuation. On declared selection screens only, ignore that synthetic phase
label while requiring every other comparison to pass. No engine or policy change.
"""

from __future__ import annotations

import argparse
import ast
import atexit
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import combat_mcts as native
from combat_common import ROOT, battle, sha, store
from combat_host import Host, W

HOST = None


class PhaseRepairedMcts(native.Mcts):
    def choice_plan(self, raw, obs):
        original = native.compare_board

        def compare(left, right):
            diff = original(left, right)
            if raw.get("native_choice") and diff.get("$.phase") == [
                "PlayerDraw",
                "PlayerPlayPhase",
            ]:
                diff.pop("$.phase")
            return diff

        native.compare_board = compare
        try:
            return super().choice_plan(raw, obs)
        finally:
            native.compare_board = original


def repairable(error):
    prefix = "native_choice_continuation_mismatch: "
    if not error.startswith(prefix):
        return False
    try:
        diff = ast.literal_eval(error.removeprefix(prefix))
    except (SyntaxError, ValueError):
        return False
    return diff == {"$.phase": ["PlayerDraw", "PlayerPlayPhase"]}


def close_host(force=False):
    global HOST
    if HOST is not None:
        HOST.close(force=force)
        HOST = None


def init_worker():
    atexit.register(close_host)


def entry(args):
    global HOST
    row, output, config = args
    decision = output / "entries" / f"{row['key']}.json"
    if decision.exists():
        previous = json.loads(decision.read_text())
        assert previous["config"] == config
        return previous["backend"]
    counts = Counter()
    for world in range(8):
        if HOST is None:
            HOST = Host(f"native-phase-repair-{os.getpid()}", timeout=240)
        status = battle(HOST, row, world, PhaseRepairedMcts(), output, config)
        counts[status] += 1
        if status == "error":
            close_host(force=True)
    backend = "native" if not counts["error"] else "unavailable"
    store(
        decision,
        {"entry": row["key"], "backend": backend, "config": config, "counts": counts},
    )
    return backend


def main():
    from combat_io_resume import install

    install()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "formal-compare-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "formal-native-repair-v2")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    selected = [
        json.loads(line)
        for line in (ROOT / "selected-entries.jsonl").read_text().splitlines()
    ]
    decisions = {
        p.stem: json.loads(p.read_text())
        for p in (args.base / "entries").glob("*.json")
    }
    assert len(decisions) == len(selected), "The base evaluation must finish first"
    rows = []
    for row in selected:
        if decisions[row["key"]]["backend"] != "unavailable":
            continue
        errors = []
        for world in range(8):
            record = json.loads(
                (
                    args.base / "native/metrics" / f"{row['key']}-w{world}.json"
                ).read_text()
            )
            if record["status"] != "complete":
                errors.append(record["error"])
        if errors and all(repairable(error) for error in errors):
            rows.append(row)
    for path in (
        args.output,
        args.output / "entries",
        args.output / "metrics",
        args.output / "traces",
        args.output / "code",
    ):
        path.mkdir(parents=True, exist_ok=True)
    base_config = json.loads((args.base / "config.json").read_text())
    config = {
        **base_config,
        "routing": "native-choice-phase-serialization-repair-v2",
        "source_config_id": base_config["id"],
        "code_sha256": {
            name: hashlib.sha256((W / "ours" / name).read_bytes()).hexdigest()
            for name in (
                "combat_repair.py",
                "combat_io_resume.py",
                "combat_mcts.py",
                "combat_common.py",
                "combat_compare.py",
                "combat_host.py",
            )
        },
    }
    config.pop("id")
    config["id"] = sha(config)
    config_path = args.output / "config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config
    else:
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    for name in config["code_sha256"]:
        target = args.output / "code" / name
        data = (W / "ours" / name).read_bytes()
        if target.exists():
            assert target.read_bytes() == data
        else:
            target.write_bytes(data)
    store(
        args.output / "panel.json",
        {"entries": [r["key"] for r in rows], "n": len(rows)},
    )
    print(
        f"Repair panel: {len(rows)} entries, 8 worlds each; base data left immutable",
        flush=True,
    )
    totals, started = Counter(), time.monotonic()
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("fork"), initializer=init_worker
    ) as pool:
        futures = [pool.submit(entry, (row, args.output, config)) for row in rows]
        for index, future in enumerate(as_completed(futures), 1):
            totals[future.result()] += 1
            print(
                json.dumps(
                    {
                        "entries_done": index,
                        "entries_planned": len(rows),
                        "totals": totals,
                        "seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
