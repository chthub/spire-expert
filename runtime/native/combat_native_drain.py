"""Drain native fallback while retained Rust tail jobs finish, <=64 executors."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from combat_io_resume import install

install()
import combat_compare_run as frozen
from combat_common import ROOT, store
from combat_host import W


def main():
    root = ROOT / "formal-compare-v1"
    tail = json.loads((root / "retained-rust-tail.json").read_text())
    excluded = set(tail["entries"])
    config = json.loads((root / "config.json").read_text())
    for name, expected in config["code_sha256"].items():
        assert hashlib.sha256((W / "ours" / name).read_bytes()).hexdigest() == expected
    rows = [
        json.loads(line)
        for line in (ROOT / "selected-entries.jsonl").read_text().splitlines()
    ]
    pending = [
        r
        for r in rows
        if r["key"] not in excluded
        and not (root / "entries" / (r["key"] + ".json")).exists()
    ]
    revision = {
        "revision": "native-drain-with-retained-rust-tail",
        "native_workers": 29,
        "native_hosts_max": 29,
        "retained_rust_workers": len(tail["workers"]),
        "max_executors": 58 + len(tail["workers"]),
        "policy_or_budget_changes": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    assert revision["max_executors"] <= 64
    store(root / "native-drain-execution-revision.json", revision)
    target = root / "code/combat_native_drain.py"
    target.write_bytes(Path(__file__).read_bytes())
    print(json.dumps(revision), flush=True)
    with ProcessPoolExecutor(
        29, mp_context=get_context("fork"), initializer=frozen.init_worker
    ) as pool:
        futures = [
            pool.submit(
                frozen.entry, (r, range(8), ROOT / "formal-alpha-v1", root, config)
            )
            for r in pending
        ]
        for i, future in enumerate(as_completed(futures), 1):
            key, backend = future.result()
            print(
                json.dumps(
                    {
                        "phase": "native-drain",
                        "done": i,
                        "total": len(pending),
                        "last": key,
                        "backend": backend,
                    }
                ),
                flush=True,
            )
    while len(list((root / "entries").glob("*.json"))) < len(rows):
        print(
            "Waiting for original Rust tail jobs; no duplicate world execution",
            flush=True,
        )
        time.sleep(30)
    for pid in tail["workers"] + [tail["coordinator"], tail["outer"]]:
        try:
            status = Path(f"/proc/{pid}/cmdline").read_bytes()
            assert b"combat_two_phase_resume.py" in status
            os.kill(pid, signal.SIGKILL)
        except FileNotFoundError:
            pass
    print("BASE-ALL-ENTRIES-COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
