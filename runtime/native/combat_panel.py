"""Freeze combat entries: all bosses/elites/events, half of normal fights per source game."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

from combat_host import W

ROOT = W / "out/combat-vs-mcts"


def stable_seed(*parts):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little"
    )


def build():
    rows, source_counts, selected_counts = [], Counter(), Counter()
    games = sorted((ROOT / "source").iterdir())
    assert len(games) == 150
    for directory in games:
        report = json.loads((directory / "replay.json").read_text())
        assert report["ok"], report
        role, seed = directory.name.split("-", 1)
        records = [
            json.loads(line)
            for line in (directory / "capture.jsonl").read_text().splitlines()
        ]
        entries = [row for row in records if row["kind"] == "entry"]
        outcomes = {
            row["index"]: row
            for row in json.loads((directory / "original-results.json").read_text())
        }
        normals = [
            row["index"]
            for row in entries
            if row["room"] == "Monster"
            and not row.get("parent_event")
            and row.get("room_stack_depth", 1) == 1
        ]
        rng = random.Random(stable_seed("normal-half-v1", role, seed))
        normal_sample = set(rng.sample(normals, len(normals) // 2))
        for row in entries:
            room = (
                "event"
                if row.get("parent_event") or row.get("room_stack_depth", 1) > 1
                else row["room"].lower()
            )
            if room not in {"event", "boss", "elite", "monster"}:
                raise ValueError(f"Unknown source room: {room}")
            source_counts[room] += 1
            selected = room != "monster" or row["index"] in normal_sample
            selected_counts[room] += int(selected)
            key = f"{role}-{seed}-b{row['index']:02d}"
            world_seeds = [
                hashlib.sha256(f"AD-vs-MCTS-v1|{key}|{world}".encode())
                .hexdigest()[:10]
                .upper()
                for world in range(8)
            ]
            assert len(set(world_seeds)) == 8 and seed not in world_seeds
            spec = {
                field: row[field]
                for field in (
                    "character",
                    "act",
                    "encounter",
                    "player_snapshot",
                    "history",
                    "floor",
                    "room_id",
                    "next_room_id",
                    "parent_event",
                    "encounter_state",
                )
            }
            spec["ascension"] = 10
            previous = [
                x
                for x in entries
                if x["index"] < row["index"]
                and x["act"] == row["act"]
                and x["room"] == "Boss"
            ]
            if previous:
                spec["prev_encounter"] = previous[-1]["encounter"]
            outcome = outcomes[row["index"]]
            original = {
                field: outcome[field]
                for field in (
                    "won",
                    "hp",
                    "hp_change",
                    "max_hp",
                    "rounds",
                    "active_potions",
                )
            }
            original["dead"] = outcome["hp"] <= 0
            rows.append(
                {
                    "schema": "alphadefect-combat-vs-mcts-1",
                    "key": key,
                    "character": role,
                    "source_seed": seed,
                    "source_game": directory.name,
                    "source_battle": row["index"],
                    "act": row["act"] + 1,
                    "floor": row["floor"],
                    "room": room,
                    "encounter": row["encounter"],
                    "pre_room_hp": row["hp"],
                    "pre_room_max_hp": row["max_hp"],
                    "selected": selected,
                    "selection": "normal_half_floor" if room == "monster" else "all",
                    "original": original,
                    "world_seeds": world_seeds,
                    "spec": spec,
                    "pre_finished": row["pre_finished"],
                    "source_replay": str(directory / "replay.json"),
                }
            )
    for name, panel in (
        ("all-entries.jsonl", rows),
        ("selected-entries.jsonl", [r for r in rows if r["selected"]]),
    ):
        target = ROOT / name
        data = "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in panel
        )
        if target.exists():
            assert target.read_text() == data, f"Frozen panel changed: {target}"
        else:
            target.write_text(data)
    summary = {
        "source_games": len(games),
        "source_battles": len(rows),
        "selected_battles": sum(r["selected"] for r in rows),
        "source_room_counts": source_counts,
        "selected_room_counts": selected_counts,
        "selection_seed_rule": "sha256(normal-half-v1|character|source_seed), floor(n_normal/2)",
        "scope": "All bosses/elites/events; per-game simple random sample of floor(n_normal/2) normal fights.",
        "source_wins": sum(
            json.loads((g / "replay.json").read_text())["win"] for g in games
        ),
        "source_frames_verified": sum(
            json.loads((g / "replay.json").read_text())["steps"] for g in games
        ),
    }
    (ROOT / "panel-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    build()
