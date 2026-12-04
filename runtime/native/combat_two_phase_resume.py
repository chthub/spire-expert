"""Scheduling-only continuation: 64 Rust-only workers, then 32 native pairs.

Calls the frozen evaluator's original functions and uses its exact config.
Existing complete worlds/entries remain immutable. Separating phases uses the
64-process CPU allowance without 64 extra native sidecars.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from combat_io_resume import install

install()
import combat_compare_run as frozen
from combat_common import ROOT, store
from combat_host import W


def direct_entry(args):
    row, alpha, root, config = args
    key = row["key"]
    path = root / "entries" / f"{key}.json"
    if path.exists():
        prior = json.loads(path.read_text())
        assert prior["config"] == config and prior["worlds"] == list(range(8))
        return key, prior["backend"]
    for world in range(8):
        result = frozen.direct_battle(row, world, alpha, root / "rust", config)
        if result == "error":
            return key, "needs_native"
    store(
        path,
        {
            "entry": key,
            "backend": "rust_direct",
            "config": config,
            "worlds": list(range(8)),
        },
    )
    return key, "rust_direct"


def main():
    root, alpha = ROOT / "formal-compare-v1", ROOT / "formal-alpha-v1"
    config = json.loads((root / "config.json").read_text())
    for name, expected in config["code_sha256"].items():
        assert (
            hashlib.sha256((W / "ours" / name).read_bytes()).hexdigest() == expected
        ), name
    rows = [
        json.loads(line)
        for line in (ROOT / "selected-entries.jsonl").read_text().splitlines()
    ]
    revision = {
        "revision": "two-phase-scheduling",
        "rust_only_workers": 64,
        "native_workers": 32,
        "native_hosts_max": 32,
        "policy_engine_rng_budget_changes": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    store(root / "scheduling-execution-revision.json", revision)
    target = root / "code/combat_two_phase_resume.py"
    if target.exists():
        assert target.read_bytes() == Path(__file__).read_bytes()
    else:
        target.write_bytes(Path(__file__).read_bytes())
    print(json.dumps(revision), flush=True)
    pending, counts, started = [], Counter(), time.monotonic()
    with ProcessPoolExecutor(64, mp_context=get_context("fork")) as workers:
        futures = {
            workers.submit(direct_entry, (row, alpha, root, config)): row
            for row in rows
        }
        for index, future in enumerate(as_completed(futures), 1):
            key, backend = future.result()
            counts[backend] += 1
            if backend == "needs_native":
                pending.append(futures[future])
            if index % 10 == 0 or index == len(rows):
                print(
                    json.dumps(
                        {
                            "phase": "rust-only",
                            "entries_checked": index,
                            "total": len(rows),
                            "counts": counts,
                            "seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
    store(
        root / "native-pending-panel.json",
        {"entries": [r["key"] for r in pending], "n": len(pending)},
    )
    with ProcessPoolExecutor(
        32, mp_context=get_context("fork"), initializer=frozen.init_worker
    ) as workers:
        futures = [
            workers.submit(frozen.entry, (row, range(8), alpha, root, config))
            for row in pending
        ]
        for index, future in enumerate(as_completed(futures), 1):
            key, backend = future.result()
            counts[backend] += 1
            print(
                json.dumps(
                    {
                        "phase": "native-fallback",
                        "native_done": index,
                        "native_total": len(pending),
                        "last": key,
                        "backend": backend,
                        "seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    assert len(list((root / "entries").glob("*.json"))) == len(rows)
    print("BASE-ALL-ENTRIES-COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
