"""Rust-first paired combat evaluation; real-host MCTS fallback without engine changes."""

from __future__ import annotations

import argparse
import atexit
import gzip
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from combat_common import MAX_ACTIONS, MAX_ROUNDS, ROOT, battle, sha, store
from combat_common import wire as encode
from combat_compare import compare_board
from combat_host import DLL, Host, W
from combat_mcts import Mcts, clean_numbers, engine, indexed_native
from native_wire import wire

HOST = None


def opening_of(alpha, row, world):
    name = f"{row['key']}-w{world}"
    metric = json.loads((alpha / "metrics" / f"{name}.json").read_text())
    if metric["status"] != "complete":
        raise ValueError(f"AlphaDefect world incomplete: {name}")
    with gzip.open(alpha / "traces" / f"{name}.jsonl.gz", "rt") as stream:
        for line in stream:
            record = json.loads(line)
            if record["type"] == "opening":
                return record["board"]
    raise ValueError("automatic_native_opening: no player decision to transplant")


def public_rust(raw):
    out = {
        k: v
        for k, v in raw.items()
        if k not in {"rng", "rng_seed", "rng_counters", "shuffle_seed", "legacy_rng"}
    }
    out["deck"] = dict(raw["deck"])
    out["deck"]["draw_pile"] = sorted(raw["deck"].get("draw_pile") or [], key=encode)
    out["encounter"] = [
        {
            k: v
            for k, v in e.items()
            if k not in {"ai", "move_history", "intent_history"}
        }
        for e in raw["encounter"]
    ]
    return out


def opening_check(actual, expected):
    diff = compare_board(actual, expected)
    # Preserve every source instance attribute that the wire explicitly gave.
    a, b = actual["player"], expected["player"]
    for key in ("max_hp", "max_energy", "gold", "stars", "orb_slots", "potion_slots"):
        if key in b and a.get(key, 0) != b[key]:
            diff[f"$.player.{key}"] = [a.get(key), b[key]]
    # Undisplayed per-combat latches have no native number; displayed counters
    # and all wax/disabled state supplied by the adapter must agree.
    got = {r["id"]: r for r in a["relics"]}
    if set(got) != {r["id"] for r in b["relics"]}:
        diff["$.player.relic_ids"] = [sorted(got), sorted(r["id"] for r in b["relics"])]
    for relic in b["relics"]:
        item = got.get(relic["id"], {})
        for key, value in relic.items():
            if (
                key != "id"
                and value is not None
                and item.get(key, False if isinstance(value, bool) else 0) != value
            ):
                diff[f"$.player.relics.{relic['id']}.{key}"] = [item.get(key), value]
    for key in ("is_elite", "is_boss", "act_index"):
        if (
            key in expected
            and actual.get(key, False if key.startswith("is_") else 1) != expected[key]
        ):
            diff[f"$.{key}"] = [actual.get(key), expected[key]]
    return clean_numbers(diff)


def direct_battle(row, world, alpha, root, config):
    name = f"{row['key']}-w{world}"
    metric = root / "metrics" / f"{name}.json"
    trace = root / "traces" / f"{name}.jsonl.gz"
    if metric.exists():
        prior = json.loads(metric.read_text())
        assert prior["config"] == config
        if prior["status"] == "complete":
            assert trace.exists()
            return "cached"
    started = time.monotonic()
    part = trace.with_suffix(".partial.gz")
    steps, active_potions, search_ns = 0, 0, 0
    opening = None
    with gzip.GzipFile(filename=part, mode="wb") as stream:

        def emit(record):
            stream.write(encode(record) + b"\n")
            stream.flush()

        emit(
            {
                "type": "header",
                "entry": row["key"],
                "world": world,
                "config": config,
                "backend": "rust_direct",
            }
        )
        try:
            opening = opening_of(alpha, row, world)
            if opening.get("native_choice"):
                raise ValueError("native_opening_choice_requires_host_continuation")
            payload, drops = wire(
                indexed_native(opening),
                {"role": row["character"].capitalize(), "ascension": 10},
            )
            if drops:
                raise ValueError(f"unrepresentable_opening: dropped={drops}")
            cs = engine.state_from_dict(payload)
            diff = opening_check(engine.state_to_dict(cs), payload)
            if diff:
                raise ValueError(f"opening_mismatch: {diff}")
            # The environment and the SEARCH get distinct RNGs. Environment
            # worlds are new deterministic random samples; the policy seed is 0.
            env_seed = int.from_bytes(
                hashlib.sha256(row["world_seeds"][world].encode()).digest()[:8],
                "little",
            )
            rm = engine.RunManager(
                seed=0,
                character=row["character"].capitalize(),
                ascension_level=10,
                game_version="v0.111.0",
                player_choices=True,
            )
            rm.debug_enter_combat(
                cs.belief_view(env_seed),
                "monster" if row["room"] == "event" else row["room"],
            )
            agent = engine.MctsCombatAgent(seed=0, sims=1000, boss_sims=4000)
            emit(
                {
                    "type": "opening",
                    "sha256": sha(opening),
                    "board": opening,
                    "root_input_diff": diff,
                }
            )
            while rm.phase() == "combat" and not rm.is_over():
                state = rm.combat_state()
                if state is None:
                    raise ValueError("Rust combat disappeared before settlement")
                before = engine.state_to_dict(state)
                if steps >= MAX_ACTIONS or before["round"] > MAX_ROUNDS:
                    raise ValueError(
                        f"run_limit: {steps} actions, {before['round']} rounds; not scored as death"
                    )
                t = time.perf_counter_ns()
                try:
                    record = agent.step(rm)
                except BaseException as exc:
                    if type(exc).__name__ != "PanicException":
                        raise
                    raise RuntimeError(f"frozen_rust_search_panic: {exc}") from exc
                search_ns += time.perf_counter_ns() - t
                if record is None:
                    raise ValueError("Frozen MCTS did not return a Rust action")
                active_potions += int(record["action"]["action"] == "drink_potion")
                emit(
                    {
                        "type": "step",
                        "index": steps,
                        "round": before["round"],
                        "state": public_rust(before),
                        "choice": state.pending_choice(),
                        "action": clean_numbers(record["action"]),
                        "policy": clean_numbers(record),
                    }
                )
                steps += 1
            state = rm.combat_state()
            if state is None:
                raise ValueError("Rust discarded terminal combat state")
            final = engine.state_to_dict(state)
            if final["phase"] not in {"Victory", "Defeat"}:
                raise ValueError(f"Rust combat did not settle: {final['phase']}")
            dead = final["player"]["hp"] <= 0 or final["phase"] == "Defeat"
            hp = 0 if dead else final["player"]["hp"]
            timed_out = "BATTLEWORN_DUMMY" in row["encounter"] and any(
                e.get("is_escaped") for e in final["encounter"]
            )
            result = {
                "status": "complete",
                "entry": row["key"],
                "world": world,
                "config": config,
                "world_seed": row["world_seeds"][world],
                "backend": "rust_direct",
                "opening_sha256": sha(opening),
                "hp": hp,
                "hp_change": hp - row["pre_room_hp"],
                "dead": dead,
                "won": final["phase"] == "Victory" and not dead and not timed_out,
                "timed_out": timed_out,
                "active_potions": active_potions,
                "rounds": final["round"],
                "steps": steps,
                "native_io_ns": 0,
                "policy_ns": search_ns,
                "seconds": time.monotonic() - started,
                "final": public_rust(final),
                "actor": {
                    "calls": steps,
                    "search_ns": search_ns,
                    "engine_hash": engine.src_hash(),
                },
            }
        except Exception as exc:  # noqa: BLE001  Both routes retain explicit errors; never score exceptions as deaths.
            result = {
                "status": "error",
                "entry": row["key"],
                "world": world,
                "config": config,
                "backend": "rust_direct",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "steps": steps,
                "seconds": time.monotonic() - started,
            }
        emit({"type": "result", **result})
    part.replace(trace)
    store(metric, result)
    return result["status"]


def close_host(force=False):
    global HOST
    if HOST is not None:
        HOST.close(force=force)
        HOST = None


def init_worker():
    atexit.register(close_host)


def entry(args):
    global HOST
    row, worlds, alpha, root, config = args
    decision_path = root / "entries" / f"{row['key']}.json"
    if decision_path.exists():
        old = json.loads(decision_path.read_text())
        assert old["config"] == config and old["worlds"] == list(worlds)
        return row["key"], old["backend"]
    direct_status = []
    for world in worlds:
        status = direct_battle(row, world, alpha, root / "rust", config)
        direct_status.append(status)
        if status == "error":
            break
    if "error" not in direct_status:
        backend = "rust_direct"
    else:
        native_status = []
        for world in worlds:
            if HOST is None:
                HOST = Host(f"mcts-fallback-{os.getpid()}", timeout=240)
            status = battle(HOST, row, world, Mcts(), root / "native", config)
            native_status.append(status)
            if status == "error":
                close_host(force=True)
        backend = "native" if "error" not in native_status else "unavailable"
    store(
        decision_path,
        {
            "entry": row["key"],
            "backend": backend,
            "config": config,
            "worlds": list(worlds),
        },
    )
    return row["key"], backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha", type=Path, default=ROOT / "formal-alpha-v1")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=8)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (ROOT / "selected-entries.jsonl").read_text().splitlines()
    ]
    if args.pilot:
        rows = [
            row
            for role in ("DEFECT", "REGENT", "SILENT")
            for room in ("monster", "elite", "boss", "event")
            for row in [
                r for r in rows if r["character"] == role and r["room"] == room
            ][: args.pilot]
        ]
    for p in (
        args.output,
        args.output / "entries",
        args.output / "rust/metrics",
        args.output / "rust/traces",
        args.output / "native/metrics",
        args.output / "native/traces",
    ):
        p.mkdir(parents=True, exist_ok=True)
    config = {
        "schema": 1,
        "actor": "MCTS",
        "routing": "rust-first-native-fallback-per-entry",
        "search": "beliefdraw",
        "search_seed": 0,
        "sims": 1000,
        "boss_sims": 4000,
        "overrides": "c_puct=1.0,leaf_playouts=4",
        "engine_hash": engine.src_hash(),
        "host_sha256": hashlib.sha256(DLL.read_bytes()).hexdigest(),
        "alpha_config": json.loads((args.alpha / "config.json").read_text())["id"],
        "worlds_per_entry": args.worlds,
        "max_actions": MAX_ACTIONS,
        "max_rounds": MAX_ROUNDS,
        "code_sha256": {
            name: hashlib.sha256((W / "ours" / name).read_bytes()).hexdigest()
            for name in (
                "combat_compare_run.py",
                "combat_mcts.py",
                "combat_common.py",
                "combat_compare.py",
                "combat_host.py",
            )
        },
    }
    config["id"] = sha(config)
    path = args.output / "config.json"
    if path.exists():
        assert json.loads(path.read_text()) == config
    else:
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    started, totals = time.monotonic(), Counter()
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("fork"), initializer=init_worker
    ) as pool:
        futures = [
            pool.submit(entry, (r, range(args.worlds), args.alpha, args.output, config))
            for r in rows
        ]
        for index, future in enumerate(as_completed(futures), 1):
            key, backend = future.result()
            totals[backend] += 1
            print(
                json.dumps(
                    {
                        "entries_done": index,
                        "entries_planned": len(rows),
                        "totals": totals,
                        "last": key,
                        "seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
