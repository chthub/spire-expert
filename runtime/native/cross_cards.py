"""只读统计公开常规评测的跨角色奖励牌；不导入或执行上游代码。"""

import collections
import csv
import gzip
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream"


def timeline(rows):
    """与公开论文统计一致，去掉回滚作废的轮次。"""
    out = []
    for row in sorted(rows, key=lambda r: r["time"]):
        while out and out[-1]["version"] >= row["version"] > 0:
            out.pop()
        out.append(row)
    return out


def main():
    catalog = json.loads(
        (UP / "game-v0.111.0/engine/catalog/v0.111.0/catalog.json").read_text()
    )
    cards = {e["key"][5:]: e for e in catalog["entities"] if e["category"] == "CARD"}
    vocab = set((UP / "game-v0.111.0/engine/catalog/vocab.txt").read_text().splitlines())
    summary: dict[str, Any] = {
        "catalog_cards": len(cards),
        "missing_vocab": [e["key"] for e in cards.values() if e["key"] not in vocab],
        "pools": dict(collections.Counter(e.get("pool") for e in cards.values())),
        "types": dict(collections.Counter(e.get("type") for e in cards.values())),
        "characters": {},
    }
    specs = [
        ("DEFECT", "machineA_2026-10-29_to_11-03", None),
        ("REGENT", "regent", None),
        ("SILENT", "silent", 26428),
    ]
    detail = []
    all_rewards = []
    for role, source, cap in specs:
        with gzip.open(UP / f"data/evaluation/routine_eval_{source}.jsonl.gz", "rt") as f:
            rows = [json.loads(line) for line in f]
        rows = timeline([r for r in rows if r.get("cards") and r.get("runs")])
        rows = [r for r in rows if cap is None or r["version"] <= cap][-12:]
        merged = {}
        for key in ("cards", "ancient"):
            counts = collections.defaultdict(lambda: [0] * 6)
            for row in rows:
                for name, values in (row.get(key) or {}).items():
                    if isinstance(values, list) and len(values) == 6:
                        counts[name] = [a + b for a, b in zip(counts[name], values)]
            merged[key] = counts
        cross = []
        foreign_pools = {f"{r}_CARD_POOL" for r in ("DEFECT", "REGENT", "SILENT", "IRONCLAD", "NECROBINDER") if r != role}
        for name, entity in sorted(cards.items()):
            counts = merged["cards"].get(name, [0] * 6)
            all_rewards.append({
                "role": role, "card": name, "pool": entity.get("pool", ""),
                "foreign": entity.get("pool", "") in foreign_pools,
                "offered": sum(counts[:3]), "picked": sum(counts[3:]),
                "reward_screens": sum(merged["cards"]["_SCREEN"][:3]),
            })
        for name, counts in merged["cards"].items():
            entity = cards.get(name, {})
            pool = entity.get("pool", "")
            if pool in foreign_pools:
                offered, picked = sum(counts[:3]), sum(counts[3:])
                cross.append({"role": role, "card": name, "pool": pool, "offered": offered, "picked": picked})
        detail.extend(cross)
        summary["characters"][role] = {
            "versions": [r["version"] for r in rows],
            "runs": sum(r["runs"] for r in rows),
            "screens": sum(merged["cards"]["_SCREEN"][:3]),
            "cross_distinct": len(cross),
            "cross_offered": sum(c["offered"] for c in cross),
            "cross_picked": sum(c["picked"] for c in cross),
            "ancient_offered_picked": {
                name: [sum(merged["ancient"][name][:3]), sum(merged["ancient"][name][3:])]
                for name in ("PRISMATIC_GEM", "KALEIDOSCOPE", "SEA_GLASS")
            },
        }
    (ROOT / "out/cross_cards.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    with (ROOT / "out/cross_cards.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["role", "card", "pool", "offered", "picked"])
        writer.writeheader()
        writer.writerows(detail)
    with (ROOT / "out/card_rewards_all.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rewards[0]))
        writer.writeheader()
        writer.writerows(all_rewards)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
