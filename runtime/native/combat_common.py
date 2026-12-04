"""Shared evaluation records and visible-state projection; no policy or game rules."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from combat_host import W
from sts2env.protocol import ActionKind
from sts2rl.replay import describe

ROOT = W / "out/combat-vs-mcts"
MAX_ACTIONS = 3000
MAX_ROUNDS = 300


def wire(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def sha(value):
    return hashlib.sha256(wire(value)).hexdigest()


def store(path: Path, value):
    part = path.with_suffix(path.suffix + ".partial")
    part.write_bytes(wire(value) + b"\n")
    part.replace(path)


def honest_native(board: dict, row: dict) -> dict:
    """Discard the real RNG and unknown draw order BEFORE Rust sees the snapshot."""
    safe = copy.deepcopy(board)
    safe.pop("rng", None)
    for card in safe.get("draw_pile") or []:
        card.pop("index", None)
    safe["draw_pile"] = sorted(safe.get("draw_pile") or [], key=wire)
    safe["context"]["total_floor"] = row["floor"]
    safe["act"] = row["act"]
    for enemy in (safe.get("enemies") or []) + (safe.get("dead_enemies") or []):
        enemy.pop("ai", None)
    return safe


def public_compact(obs, action):
    compact = describe(obs, action, np.zeros(obs.num_actions))
    compact.pop("pr", None)
    if "drawl" in compact:
        compact["drawl"].sort(key=wire)
    return compact


def battle(host, row, world, actor, run_root: Path, config):
    name = f"{row['key']}-w{world}"
    metric = run_root / "metrics" / f"{name}.json"
    trace = run_root / "traces" / f"{name}.jsonl.gz"
    if metric.exists():
        previous = json.loads(metric.read_text())
        assert (
            previous["config"] == config
            and previous["entry"] == row["key"]
            and previous["world"] == world
        )
        if previous["status"] == "complete":
            assert trace.exists()
            return "cached"
    started = time.monotonic()
    part = trace.with_suffix(".partial.gz")
    io_ns, policy_ns = 0, 0
    active_potions = 0
    steps, rounds = 0, 0
    opening = None
    actor.begin(row, world)
    with gzip.open(part, "wb") as stream:

        def emit(record):
            stream.write(wire(record) + b"\n")
            stream.flush()

        emit(
            {
                "type": "header",
                "entry": row["key"],
                "world": world,
                "world_seed": row["world_seeds"][world],
                "pre_room_hp": row["pre_room_hp"],
                "config": config,
            }
        )
        try:
            t = time.perf_counter_ns()
            obs = host.obs(
                {
                    "op": "reset",
                    "mode": "combat",
                    "spec": row["spec"] | {"seed": row["world_seeds"][world]},
                    "loop_cut": False,
                    "stall_turns": 0,
                    "privileged": False,
                }
            )
            io_ns += time.perf_counter_ns() - t
            if not obs.done and not obs.stuck:
                t = time.perf_counter_ns()
                opening = honest_native(host.json("native_board"), row)
                io_ns += time.perf_counter_ns() - t
                emit({"type": "opening", "sha256": sha(opening), "board": opening})
                actor.opening(opening)
            while not obs.done and not obs.stuck:
                if steps >= MAX_ACTIONS or rounds > MAX_ROUNDS:
                    raise RuntimeError(
                        f"run_limit: {steps} actions, {rounds} rounds; not scored as death"
                    )
                t = time.perf_counter_ns()
                action, policy_info = actor.choose(host, obs, row)
                policy_ns += time.perf_counter_ns() - t
                assert 0 <= action < obs.num_actions
                compact = public_compact(obs, action)
                current_round = compact["g"][7]
                rounds = max(rounds, current_round)
                active_potions += int(
                    obs.in_combat
                    and int(obs.cand_ints[action, 0]) == ActionKind.USE_POTION
                )
                emit(
                    {
                        "type": "step",
                        "index": steps,
                        "round": current_round,
                        "obs": compact,
                        "action": action,
                        "policy": policy_info,
                    }
                )
                t = time.perf_counter_ns()
                obs = host.obs({"op": "step", "action": action})
                io_ns += time.perf_counter_ns() - t
                steps += 1
            if obs.stuck:
                raise RuntimeError(f"host_stuck: {obs.header.tolist()}")
            final = host.json("native_status")
            if not final["dead"] and not final["won_event_fired"]:
                raise RuntimeError(f"host_settlement_not_complete: {final}")
            assert not final["in_progress"]
            hp = 0 if final["dead"] else final["hp"]
            result = {
                "status": "complete",
                "entry": row["key"],
                "world": world,
                "world_seed": row["world_seeds"][world],
                "config": config,
                "opening_sha256": sha(opening) if opening is not None else None,
                "hp": hp,
                "hp_change": hp - row["pre_room_hp"],
                "dead": final["dead"],
                "won": bool(final["won"] and not final["dead"]),
                "timed_out": final["timed_out"],
                "active_potions": active_potions,
                "rounds": final["rounds"],
                "steps": steps,
                "native_io_ns": io_ns,
                "policy_ns": policy_ns,
                "seconds": time.monotonic() - started,
                "final": final,
                "actor": actor.stats(),
            }
        except Exception as exc:  # noqa: BLE001  Keep failed worlds explicit and resumable; never turn them into losses.
            result = {
                "status": "error",
                "entry": row["key"],
                "world": world,
                "config": config,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "steps": steps,
                "seconds": time.monotonic() - started,
            }
        emit({"type": "result", **result})
    part.replace(trace)
    store(metric, result)
    return result["status"]
