"""Replay the 150 formal greedy games, capturing player saves before room hooks."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from combat_host import DLL, Host, W
from sts2env.protocol import ActionKind
from sts2rl.replay import describe

ROOT = W / "out/combat-vs-mcts"
HOST_SHA = hashlib.sha256(DLL.read_bytes()).hexdigest()
SOURCES = {
    "DEFECT": W / "out/eval/DEFECT",
    "REGENT": W / "out/eval-paper/REGENT",
    "SILENT": W / "out/eval-paper/SILENT",
}


def store(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def jobs():
    result = []
    for character, source in SOURCES.items():
        for line in (source / "runs_s0.jsonl").read_text().splitlines():
            row = json.loads(line)
            assert row["asc"] == 10 and row["character"] == character
            path = source / "A10/replays" / f"v{row['version']}_{row['seed']}.jsonl.gz"
            assert path.is_file(), path
            result.append(
                {
                    "key": f"{character}-{row['seed']}",
                    "source": str(path),
                    "summary": row,
                }
            )
    assert Counter(x["summary"]["character"] for x in result) == {
        "DEFECT": 50,
        "REGENT": 50,
        "SILENT": 50,
    }
    return result


def replay(job):
    key, summary = job["key"], job["summary"]
    dst = ROOT / "source" / key
    dst.mkdir(parents=True, exist_ok=True)
    report = dst / "replay.json"
    digest = hashlib.sha256(Path(job["source"]).read_bytes()).hexdigest()
    if report.exists():
        previous = json.loads(report.read_text())
        assert previous["source_sha256"] == digest
        if previous.get("ok") and previous.get("host_sha256") == HOST_SHA:
            return previous
    capture = dst / "capture.partial.jsonl"
    capture.write_text("")
    started = time.monotonic()
    stats = Counter()
    actions = []
    try:
        with gzip.open(job["source"], "rt") as stream:
            header = json.loads(next(stream))
            assert header["seed"] == summary["seed"]
            with Host("source-" + key, capture) as host:
                obs = host.obs(
                    {
                        "op": "reset",
                        "mode": "run",
                        "character": summary["character"],
                        "ascension": 10,
                        "seed": summary["seed"],
                        "snapshots": True,
                        "loop_cut": False,
                        "stall_turns": 0,
                        "route_summary": True,
                    }
                )
                for index, line in enumerate(stream):
                    expected = json.loads(line)
                    action = expected["a"]
                    assert not obs.done and 0 <= action < obs.num_actions, (
                        index,
                        obs.header.tolist(),
                    )
                    actual = describe(obs, action, np.zeros(obs.num_actions))
                    for field in expected:
                        if field != "pr":
                            assert actual.get(field) == expected[field], (
                                index,
                                field,
                                actual.get(field),
                                expected[field],
                            )
                    poll = host.json("capture_poll")
                    if obs.in_combat:
                        assert poll["active_id"] is not None, (
                            index,
                            "in-combat decision without entry",
                        )
                    actions.append(
                        {
                            "step": index,
                            "entry": poll["active_id"],
                            "action": expected["c"][action],
                            "round": expected.get("g", [None] * 8)[7],
                        }
                    )
                    if (
                        int(obs.cand_ints[action, 0]) == ActionKind.USE_POTION
                        and obs.in_combat
                    ):
                        stats[f"potions-{poll['active_id']}"] += 1
                    obs = host.obs({"op": "step", "action": action})
                host.json("capture_poll")
                assert obs.done and not obs.stuck
                assert (bool(obs.victory), obs.floor, obs.act) == (
                    bool(summary["win"]),
                    summary["floor"],
                    summary["act"],
                )
        records = [json.loads(line) for line in capture.read_text().splitlines()]
        entries = [x for x in records if x["kind"] == "entry"]
        outcomes = {x["index"]: x for x in records if x["kind"] == "outcome"}
        assert len(entries) == len(outcomes), (len(entries), len(outcomes))
        expected_combats = summary["combats"]
        assert [(x["encounter"], x["act"], x["floor"]) for x in entries] == [
            (x["encounter"], x["act"], x["floor"]) for x in expected_combats
        ]
        for row in entries:
            outcome = outcomes[row["index"]]
            outcome["active_potions"] = stats[f"potions-{row['index']}"]
            outcome["hp_change"] = outcome["hp"] - row["hp"]
        store(dst / "original-results.json", list(outcomes.values()))
        with gzip.open(dst / "actions.jsonl.gz", "wt") as stream:
            for action in actions:
                stream.write(json.dumps(action, ensure_ascii=False) + "\n")
        capture.replace(dst / "capture.jsonl")
        result = {
            "ok": True,
            "key": key,
            "source_sha256": digest,
            "host_sha256": HOST_SHA,
            "combats": len(entries),
            "steps": len(actions),
            "win": bool(obs.victory),
            "floor": obs.floor,
            "seconds": time.monotonic() - started,
        }
    except Exception:
        result = {
            "ok": False,
            "key": key,
            "source_sha256": digest,
            "host_sha256": HOST_SHA,
            "error": traceback.format_exc(),
            "seconds": time.monotonic() - started,
        }
    store(report, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    panel = jobs()
    if args.pilot:
        panel = [
            next(x for x in panel if x["summary"]["character"] == character)
            for character in SOURCES
        ]
    totals = Counter()
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, future in enumerate(
            as_completed([pool.submit(replay, job) for job in panel]), 1
        ):
            row = future.result()
            totals["ok" if row["ok"] else "failed"] += 1
            print(
                json.dumps(
                    {
                        "completed": i,
                        "planned": len(panel),
                        "totals": totals,
                        "seconds": time.monotonic() - started,
                        "last": row,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    return int(bool(totals["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
