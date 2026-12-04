"""逐局、逐原生步核验，并发布只含三项检查通过片段的房间索引。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_checkpoint as bootstrap

RUNTIME_ROOT = bootstrap.ROOT
from collect import write
from strategic_reference_audit import audit
from strategic_revision7_audit import check_source


def read(path):
    return json.loads(Path(path).read_text())


def verify(root):
    root = Path(root)
    out = root / "verification"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    failures = []
    all_steps = 0
    all_points = 0
    self_total = 0
    self_equal = 0
    self_tool_total = 0
    self_tool_equal = 0
    self_unusable = []
    for cohort, n in [("self", 20), ("proxy", 50)]:
        paths = sorted((root / "annotated" / cohort).glob("*/result.json"))
        baseline_paths = sorted((root / "baseline" / cohort).glob("*/result.json"))
        if len(paths) != n:
            failures.append({"cohort": cohort, "expected": n, "annotated": len(paths)})
        if len(baseline_paths) != n:
            failures.append(
                {"cohort": cohort, "expected": n, "baseline": len(baseline_paths)}
            )
        for path in paths:
            result = read(path)
            key = result["job"]["key"]
            actual = path.parent
            before = root / "baseline" / cohort / key
            row = {"key": key, "cohort": cohort, "restore_equal": False}
            try:
                baseline = read(before / "result.json")
                a = read(actual / "actions.json")
                b = read(before / "actions.json")
                aa = [(x["a"], x["combat"], x["deviated"], x["automatic"]) for x in a]
                bb = [(x["a"], x["combat"], x["deviated"], x["automatic"]) for x in b]
                steps_a = read(actual / "all-states.json")
                steps_b = read(before / "all-states.json")
                points_a = read(actual / "states.json")
                points_b = read(before / "states.json")
                checks = {
                    "global_rng_paired": result.get("global_rng_paired", False),
                    "initial_global_rng": read(actual / "initial-global-rng.json")
                    == read(before / "initial-global-rng.json"),
                    "terminal_global_rng": read(actual / "terminal-global-rng.json")
                    == read(before / "terminal-global-rng.json"),
                    "actions": aa == bb,
                    "all_states": steps_a == steps_b,
                    "private_points": points_a == points_b,
                    "terminal": result["terminal_digest"]
                    == baseline["terminal_digest"],
                    "terminal_observed": result["complete"] and baseline["complete"],
                    "no_stuck": not result["stuck"] and not baseline["stuck"],
                }
                row.update(
                    checks=checks,
                    restore_equal=all(checks.values()),
                    steps=len(a),
                    points=len(points_a),
                )
                if not row["restore_equal"]:
                    differences = {k: v for k, v in checks.items() if not v}
                    if steps_a != steps_b:
                        row["first_state_difference"] = next(
                            (
                                {"actual": x, "baseline": y}
                                for x, y in zip(steps_a, steps_b, strict=False)
                                if x != y
                            ),
                            {"length": [len(steps_a), len(steps_b)]},
                        )
                    failures.append({"key": key, "differences": differences})
                all_steps += len(a)
                all_points += len(points_a)
                labels = read(actual / "labels.json")
                if any(not tag.get("original_state_unchanged") for tag in labels):
                    failures.append({"key": key, "reason": "标注后原存档变化"})
                if cohort == "self":
                    self_total += result["labels"]
                    self_equal += result["self_verified"]
                    self_tool_total += sum(tag["usable"] for tag in labels)
                    self_tool_equal += sum(
                        tag["usable"] and tag.get("self_equal", False) for tag in labels
                    )
                    self_unusable.extend(
                        {"key": key, "point": tag["point"], "error": tag.get("error")}
                        for tag in labels
                        if not tag["usable"]
                    )
                    if result["self_failures"]:
                        failures.append(
                            {"key": key, "self_failures": result["self_failures"]}
                        )
            except (OSError, ValueError, KeyError, StopIteration) as error:
                failures.append({"key": key, "error": repr(error)})
            results.append(row)
    # 牌面及目标资格采用原训练数据的逐项检查。
    source = out / "source"
    source.mkdir(exist_ok=True)
    (source / "raw").mkdir(exist_ok=True)
    jobs = []
    for path in sorted((root / "annotated/proxy").glob("*/result.json")):
        job = read(path)["job"]
        jobs.append(job)
        link = source / "raw" / job["key"]
        if not link.exists():
            link.symlink_to(path.parent, target_is_directory=True)
    write(source / "source150-panel.json", jobs)
    names = check_source(source)
    write(out / "names.json", names)
    bad_pages = {(row["game"], row["step"]) for row in names["errors"]}
    data = root / "data/strategic_dagger_cpu_v1"
    (data / "runs").mkdir(parents=True, exist_ok=True)
    reference_counts = Counter()
    unusable = Counter()
    rooms = 0
    usable = 0
    index = []
    sample_checks = []
    missing = 0
    for path in sorted((root / "annotated/proxy").glob("*/result.json")):
        result = read(path)
        game = path.parent
        labels = read(game / "labels.json")
        for tag in labels:
            sample = game / "samples" / f"{tag['point']:04d}" / "viewer.json"
            if not sample.exists():
                missing += 1
                unusable[tag.get("error") or "没有工具标签"] += 1
                continue
            doc = read(sample)
            counts, errors = audit(doc, str(sample))
            reference_counts.update(counts)
            texts = [turn["text"] for room in doc["rooms"] for turn in room["turns"]]
            from strategic_revision7_audit import MARKERS

            markers = [marker for marker in MARKERS if any(marker in t for t in texts)]
            markers.extend(
                marker
                for marker in ("rng_counters", "run_save", "next_room_id", "tok_priv")
                if any(marker in t for t in texts)
            )
            unique = (result["job"]["key"], tag["native_step"]) not in bad_pages
            checks = {
                "references": not errors,
                "card_names": unique,
                "internal_markers": not markers,
            }
            training = tag["usable"] and all(checks.values())
            reasons = [] if training else [tag.get("error") or "三项数据检查未通过"]
            key = doc["meta"]["key"]
            target = data / "runs" / key / "dialogue.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            for room_number, room in enumerate(doc["rooms"]):
                room.update(
                    training_usable=training,
                    usable=training,
                    unusable_reasons=reasons,
                    dagger_checks=checks,
                )
                for turn in room["turns"]:
                    if turn["role"] == "assistant":
                        turn["training_usable"] = training
                if training:
                    index.append(
                        {
                            "key": key,
                            "dialogue": str(target.relative_to(data)),
                            "room_index": room_number,
                            "training_usable": True,
                        }
                    )
                rooms += 1
                usable += training
            for reason in reasons:
                unusable[reason] += 1
            write(target, doc)
            sample_checks.append(
                {
                    "key": key,
                    "training_usable": training,
                    "checks": checks,
                    "errors": errors,
                    "markers": markers,
                }
            )
    (data / "training-rooms.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in index)
    )
    write(out / "sample-checks.json", sample_checks)
    ready = (
        not failures
        and self_total > 0
        and self_equal == self_total
        and len(jobs) == 50
        and usable > 0
    )
    summary = {
        "complete": ready,
        "games": len(results),
        "restore_equal_games": sum(r["restore_equal"] for r in results),
        "steps": all_steps,
        "private_points": all_points,
        "self_labels": self_total,
        "self_equal": self_equal,
        "self_tool_labels": self_tool_total,
        "self_tool_equal": self_tool_equal,
        "self_unusable": self_unusable,
        "proxy_games": len(jobs),
        "samples": rooms,
        "usable_samples": usable,
        "missing_tool_labels": missing,
        "unusable_reasons": dict(unusable),
        "references": dict(reference_counts),
        "usable_checks_passed": sum(
            s["training_usable"] and all(s["checks"].values()) for s in sample_checks
        ),
        "all_three_passed": sum(all(s["checks"].values()) for s in sample_checks),
        "failures": failures,
        "games_detail": results,
    }
    write(out / "summary.json", summary)
    write(
        data / "manifest.json",
        {k: v for k, v in summary.items() if k not in {"failures", "games_detail"}},
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "games_detail"},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    summary = verify(a.root)
    raise SystemExit(0 if summary["complete"] else 1)
