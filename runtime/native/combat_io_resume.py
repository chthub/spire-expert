"""Resume the frozen evaluator with bounded trace-flush frequency on shared NFS.

Only gzip Z_SYNC_FLUSH frequency changes. JSON records, policy calls, RNGs,
budgets, completed metrics and frozen source files remain unchanged. A separate
execution-revision record documents this IO-only continuation.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

INTERVAL = 20.0
_ORIGINAL_FLUSH = gzip.GzipFile.flush


def bounded_flush(self, *args, **kwargs):
    now = time.monotonic()
    previous = getattr(self, "_combat_last_sync_flush", -float("inf"))
    if now - previous >= INTERVAL:
        result = _ORIGINAL_FLUSH(self, *args, **kwargs)
        self._combat_last_sync_flush = now
        return result
    return None


def install():
    gzip.GzipFile.flush = bounded_flush


def main():
    install()
    import hashlib

    import combat_compare_run as frozen
    from combat_common import ROOT, store
    from combat_host import W

    record = {
        "revision": "gzip-sync-flush-20s",
        "max_sync_flush_interval_seconds": INTERVAL,
        "policy_or_engine_changes": False,
        "unchanged_complete_worlds_skipped": True,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reason": "Shared NFS writeback backlog; per-action synchronous gzip flush throttled writers.",
    }
    store(ROOT / "formal-compare-v1/io-execution-revision.json", record)
    target = ROOT / "formal-compare-v1/code/combat_io_resume.py"
    if target.exists():
        assert target.read_bytes() == Path(__file__).read_bytes()
    else:
        target.write_bytes(Path(__file__).read_bytes())
    print(json.dumps(record), flush=True)
    if len(sys.argv) == 1:
        sys.argv += [
            str(ROOT / "formal-compare-v1"),
            "--alpha",
            str(ROOT / "formal-alpha-v1"),
            "--worlds",
            "8",
            "--workers",
            "32",
        ]
    assert W in target.parents
    return frozen.main()


if __name__ == "__main__":
    raise SystemExit(main())
