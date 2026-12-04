"""交付前核对覆盖、动作索引和旧报告前缀；不会自动覆盖旧报告。"""

import hashlib
import json
from pathlib import Path

from train.sft.unified_diff_extract import OUT, ROOT, lines, load


def main():
    jobs = load(ROOT / "live-jobs.json")
    assert len(jobs) == 300
    counts = {"teacher": {"wins": 0, "losses": 0}, "model": {"wins": 0, "losses": 0}}
    for j in jobs:
        pair = load(OUT / (j["key"] + ".json"))
        for side, group in pair["sides"].items():
            for r in group["decisions"]:
                assert r["action"] is not None, (j["key"], side, r["step"])
                assert r["choices"][r["native_action"]] == r["action"]
            counts[side]["wins" if group["result"]["win"] else "losses"] += 1
            audit = load(OUT / "replay-v2" / side / j["key"] / "potion-audit.json")
            assert audit["replay_equal"]
    assert counts["model"]["wins"] == 181 and counts["teacher"]["wins"] == 264
    metrics = list(lines(OUT / "live-metrics.jsonl"))
    for side in counts:
        upgrades = sum(r["kind"] == "upgrade" and r["side"] == side for r in metrics)
        smiths = sum(
            r["kind"] == "camp" and r["side"] == side and r["decision"] == "锻造"
            for r in metrics
        )
        assert 0 < upgrades <= smiths, (side, upgrades, smiths)
        assert (
            sum(r["kind"] == "death" and r["side"] == side for r in metrics)
            == counts[side]["losses"]
        )
    first = load(OUT / "first-divergence.json")
    assert len(first) == 300 and all(r["strict_same_state"] for r in first)
    hold = list(lines(OUT / "holdout.jsonl"))
    assert len(hold) == 21488 and sum(r["strict"] for r in hold) == 13439
    candidates = [r for r in hold if r.get("engine_candidate") and not r["equivalent"]]
    verified = []
    for r in candidates:
        p = (
            OUT
            / "engine-equivalence-v2"
            / (hashlib.sha256(r["id"].encode()).hexdigest() + ".json")
        )
        result = load(p)
        assert result.get("validated"), result
        assert result.get("entry_tools_mode"), result
        if int(r["id"].rsplit("/", 1)[-1]) > 1:
            assert result.get("history_replayed") == 2, result
        verified.append(result)
    prefix = load(OUT / "report-prefix.json")
    before = Path("log/27B统一训练_第一版.md").read_bytes()[: prefix["bytes"]]
    assert hashlib.sha256(before).hexdigest() == prefix["sha256"]
    result = {
        "jobs": 300,
        "replayed_games": 600,
        "native_indices_valid": True,
        "first_divergences_same_visible_state": 300,
        "holdout": 21488,
        "strict_correct": 13439,
        "engine_candidates": len(candidates),
        "engine_validated": len(verified),
        "engine_equivalent": sum(r["equivalent"] for r in verified),
        "original_report_prefix_unchanged": True,
        "outcomes": counts,
    }
    (OUT / "verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
