"""逐局、按角色与老师同种子配对汇总，保留失败文件。"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    v = z * z / n
    c = (k / n + v / 2) / (1 + v)
    h = z * math.sqrt(k / n * (1 - k / n) / n + v / (4 * n)) / (1 + v)
    return [c - h, c + h]


def exact(b, c):
    n = b + c
    return (
        min(1, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)
        if n
        else 1.0
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(x.read_text()) for x in sorted(a.root.glob("*/result.json"))]
    totals = Counter()
    pages = Counter()
    errors = Counter()
    characters = {}
    for r in rows:
        for key in [
            "model_requests",
            "first_legal",
            "first_pages",
            "invalid_requests",
            "tool_calls",
            "request_seconds",
            "seconds",
        ]:
            totals[key] += r.get(key, 0)
        for key, value in r.get("usage", {}).items():
            totals[key] += value
        totals["fallbacks"] += len(r.get("fallbacks", []))
        pages.update(r.get("page_requests", {}))
        errors.update(r.get("invalid_types", {}))
    for role in sorted({r["character"] for r in rows}):
        subset = [r for r in rows if r["character"] == role]
        n = len(subset)
        k = sum(r["win"] for r in subset)
        b = sum(
            r["win"] and not r["baseline"]["win"] for r in subset if r.get("baseline")
        )
        c = sum(
            not r["win"] and r["baseline"]["win"] for r in subset if r.get("baseline")
        )
        characters[role] = {
            "games": n,
            "wins": k,
            "wilson95": wilson(k, n),
            "mean_floor": sum(r["floor"] for r in subset) / n,
            "teacher_wins": sum(
                r["baseline"]["win"] for r in subset if r.get("baseline")
            ),
            "wins_only_model": b,
            "wins_only_teacher": c,
            "mcnemar_exact_p": exact(b, c),
        }
    summary = {
        "games": len(rows),
        "complete": sum(r["complete"] for r in rows),
        "replay_equal": sum(r.get("replay_equal", False) for r in rows),
        "totals": dict(totals),
        "page_requests": dict(pages),
        "invalid_types": dict(errors),
        "characters": characters,
        "failures": [
            str(p)
            for p in sorted(a.root.glob("*/failure.json"))
            if not (p.parent / "result.json").exists()
        ],
    }
    (a.root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    with (a.root / "games.csv").open("w") as f:
        fields = [
            "key",
            "character",
            "ascension",
            "seed",
            "win",
            "floor",
            "native_steps",
            "model_requests",
            "first_legal",
            "first_pages",
            "invalid_requests",
            "fallbacks",
            "prompt_tokens",
            "completion_tokens",
            "request_seconds",
            "seconds",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    **{key: row.get(key) for key in fields},
                    "fallbacks": len(row.get("fallbacks", [])),
                    **{
                        key: row.get("usage", {}).get(key, 0)
                        for key in ["prompt_tokens", "completion_tokens"]
                    },
                }
            )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
