"""Final completion checks; assertions fail instead of declaring a partial delivery complete."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from combat_common import ROOT, store
from combat_host import W


def check_code(root):
    config = json.loads((root / "config.json").read_text())
    for name, expected in config["code_sha256"].items():
        actual = hashlib.sha256((root / "code" / name).read_bytes()).hexdigest()
        assert actual == expected, (root, name, actual, expected)
    return config


def check_links(path):
    for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
        if "://" in target or target.startswith("#"):
            continue
        file = (path.parent / target.split("#", 1)[0]).resolve()
        assert file.is_file(), (path, target, file)


def main():
    analysis = ROOT / "analysis-v1"
    summary = json.loads((analysis / "summary.json").read_text())
    accepted = [
        json.loads(line)
        for line in (analysis / "accepted.jsonl").read_text().splitlines()
    ]
    rejected = [
        json.loads(line)
        for line in (analysis / "unavailable.jsonl").read_text().splitlines()
    ]
    manifest = [
        json.loads(line)
        for line in (ROOT / "entries-27b-v1.jsonl").read_text().splitlines()
    ]
    source = json.loads((ROOT / "panel-summary.json").read_text())
    assert source == {
        **source,
        "source_games": 150,
        "source_battles": 3156,
        "selected_battles": 2234,
        "source_wins": 111,
        "source_frames_verified": 133377,
    }
    assert len(manifest) == 2234 == len(accepted) + len(rejected)
    assert len({r["key"] for r in manifest}) == len(manifest)
    assert sum(r["eligible_for_primary_comparison"] for r in manifest) == len(accepted)
    assert len(accepted) >= 5 and len(summary["boss_examples"]) == 5
    for row in manifest:
        assert len(row["world_seeds"]) == len(set(row["world_seeds"])) == 8
        assert row["source_seed"] not in row["world_seeds"]
        snapshot = json.loads(row["spec"]["player_snapshot"])
        assert snapshot["current_hp"] == row["pre_room_hp"]
        assert snapshot["max_hp"] == row["pre_room_max_hp"]
        assert snapshot.get("rng") is None and snapshot.get("odds") is None
        assert snapshot.get("relic_grab_bag") is None
    configs = {
        "alpha": check_code(ROOT / "formal-alpha-v1"),
        "mcts": check_code(ROOT / "formal-compare-v1"),
    }
    repair = ROOT / "formal-native-repair-v2"
    if (repair / "config.json").exists():
        configs["native_repair"] = check_code(repair)
    assert configs["mcts"]["engine_hash"] == "f79571bdc1e03746"
    assert configs["mcts"]["sims"] == 1000 and configs["mcts"]["boss_sims"] == 4000
    counts = Counter()
    for row in accepted:
        metric_root = Path(row["mcts_run"])
        for world in range(8):
            name = f"{row['key']}-w{world}"
            pair = []
            for side, root in (
                ("alpha", ROOT / "formal-alpha-v1"),
                ("mcts", metric_root),
            ):
                record = json.loads((root / "metrics" / f"{name}.json").read_text())
                assert record["status"] == "complete"
                assert (root / "traces" / f"{name}.jsonl.gz").is_file()
                assert record["hp_change"] == record["hp"] - row["pre_room_hp"]
                assert not (record["dead"] and record["won"])
                assert record["active_potions"] >= 0 and record["rounds"] >= 0
                if record["dead"]:
                    assert (
                        record["hp"] == 0 and record["hp_change"] == -row["pre_room_hp"]
                    )
                pair.append(record["opening_sha256"])
                counts[side] += 1
            assert pair[0] == pair[1], name
    assert counts == {"alpha": len(accepted) * 8, "mcts": len(accepted) * 8}
    report = W / "COMBAT_VS_MCTS.md"
    bosses = analysis / "boss-comparisons.md"
    assert len(re.findall(r"^## \d+\.", bosses.read_text(), re.MULTILINE)) == 5
    check_links(report)
    check_links(bosses)
    result = {
        "complete": True,
        "source_games": 150,
        "source_frames_verified": 133377,
        "source_battles": 3156,
        "selected_entries": len(manifest),
        "accepted_entries": len(accepted),
        "unavailable_entries": len(rejected),
        "paired_battles_per_side": counts["alpha"],
        "backend_counts": Counter(r["backend"] for r in accepted),
        "boss_examples": 5,
        "config_ids": {key: value["id"] for key, value in configs.items()},
    }
    store(analysis / "completion-audit.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
