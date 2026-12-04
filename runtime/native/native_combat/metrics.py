"""从真实执行日志汇总；兼容结算后无损压缩的JSONL。"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def records(path):
    if not path.exists():
        path = path.with_suffix(path.suffix + ".gz")
    if not path.exists():
        return
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def wilson(wins, n):
    if not n:
        return None
    z = 1.959963984540054
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    s = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [c - s, c + s]


def paired(left, right):
    b = sum(a and not c for a, c in zip(left, right, strict=True))
    c = sum(not a and d for a, d in zip(left, right, strict=True))
    n = b + c
    probability = (
        min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)
        if n
        else 1.0
    )
    return {"left_only": b, "right_only": c, "exact_mcnemar_p": probability}


def paired_rows(rows, left_arm, right_arm):
    """按开局键配对；未齐时仅统计交集，拒绝同臂重复键。"""
    arms = {}
    for arm in (left_arm, right_arm):
        selected = [row for row in rows if row["arm"] == arm]
        indexed = {row["key"]: row for row in selected}
        if len(indexed) != len(selected):
            raise ValueError("配对臂存在重复开局：" + arm)
        arms[arm] = indexed
    keys = sorted(arms[left_arm].keys() & arms[right_arm].keys())
    return {
        "pairs": len(keys),
        **paired(
            [arms[left_arm][key]["win"] for key in keys],
            [arms[right_arm][key]["win"] for key in keys],
        ),
    }


def game(folder):
    r = json.loads((folder / "panel-result.json").read_text())
    entries = {}
    outcomes = {}
    belts = {}
    active = Counter()
    battle = None
    api = 0
    missing = 0
    usage = defaultdict(float)
    unknown = Counter()
    logical = 0

    def add_usage(value):
        for key, count in (value or {}).items():
            if isinstance(count, (int, float)):
                usage[key] += count
            elif count is None:
                unknown[key] += 1

    add_usage(r.get("usage"))
    for record in records(folder / "battles.jsonl"):
        (entries if record["kind"] == "entry" else outcomes)[record["index"]] = record
    for record in records(folder / "events.jsonl"):
        if record["kind"] == "combat_entry":
            battle = record["capture"]["active_id"]
            belts[battle] = sum(
                v is not None for v in record["state"]["player"]["potions"]
            )
        elif record["kind"] == "combat_action" and record["label"].startswith("用 "):
            active[battle] += 1
    for request in folder.glob("combat-worker/*/requests.jsonl*"):
        if request.name not in ("requests.jsonl", "requests.jsonl.gz"):
            continue
        for record in records(request):
            logical += 1
            # 新版meter在推演/绑定之前记录，旧版仅成功返回工具结果时记录。
            meter = request.parent / "model-attempts.jsonl"
            if meter.exists() or meter.with_suffix(".jsonl.gz").exists():
                continue
            attempts = record.get("wire", {}).get("proposal_usages") or [
                record.get("usage")
            ]
            for value in attempts:
                api += 1
                missing += int(not value)
                add_usage(value)
    metered = 0
    for path in folder.glob("combat-worker/*/model-attempts.jsonl*"):
        if path.name not in ("model-attempts.jsonl", "model-attempts.jsonl.gz"):
            continue
        for record in records(path):
            api += 1
            metered += 1
            missing += int(not record.get("usage"))
            add_usage(record.get("usage"))
    battles = []
    for index, entry in entries.items():
        outcome = outcomes.get(index)
        if outcome is None:
            continue
        battles.append(
            {
                "index": index,
                "act": entry["act"] + 1,
                "room": entry["room"],
                "floor": entry["floor"],
                "won": outcome["won"],
                "hp_before": entry["hp"],
                "hp_after": outcome["hp"],
                "hp_loss": entry["hp"] - outcome["hp"],
                "rounds": outcome["rounds"],
                "active_potions": active[index],
                "entry_potions": belts.get(index),
            }
        )
    combat = r.get("combat_records", [])
    fallback = [v for v in combat if v["fallback"]]
    unmetered = []
    pre_model = []
    for value in fallback:
        meter = (
            folder / "combat-worker" / f"{value['battle']:03d}" / "model-attempts.jsonl"
        )
        if not meter.exists() and not meter.with_suffix(".jsonl.gz").exists():
            # 冻结worker先构造NativeCombat，再建目录和模型客户端。
            # 目录尚不存在且未返回请求，说明初始化阶段已退出，未发生模型调用。
            if not meter.parent.exists() and value.get("requests") == 0:
                pre_model.append(value["battle"])
            else:
                unmetered.append(value["battle"])
    return {
        "key": r["job"]["key"],
        "job": r["job"],
        "arm": r["arm"],
        "complete": r["complete"],
        "win": r["win"],
        "floor": r.get("floor"),
        "failure": r.get("failure"),
        "wall_seconds": r["wall_seconds"],
        "strategic_requests": r.get("model_requests", 0),
        "combat_model_requests": api,
        "combat_metered_requests": metered,
        "combat_logical_requests": logical,
        "missing_usage": missing,
        "unmetered_fallback_battles": unmetered,
        "pre_model_fallback_battles": pre_model,
        "usage": dict(usage),
        "unknown_usage_fields": dict(unknown),
        "battles": battles,
        "combat_count": len(combat),
        "fallback_count": len(fallback),
        "fallback_reasons": [v["reason"] for v in fallback],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = [game(path.parent) for path in sorted(a.root.glob("*/*/panel-result.json"))]
    references = {r["job"]["key"]: r for r in json.loads(a.references.read_text())}
    summary = {}
    pairs = {}
    for arm in ("llm", "llm+rollout"):
        armrows = [r for r in rows if r["arm"] == arm]
        wins = sum(r["win"] for r in armrows)
        groups = {}
        for field in ("ascension", "character"):
            for value in sorted({r["job"][field] for r in armrows}):
                selected = [r for r in armrows if r["job"][field] == value]
                w = sum(r["win"] for r in selected)
                groups[f"{field}:{value}"] = {
                    "games": len(selected),
                    "wins": w,
                    "wilson95": wilson(w, len(selected)),
                }
        battle_groups = defaultdict(list)
        for row in armrows:
            for b in row["battles"]:
                battle_groups[f"{b['act']}/{b['room']}"].append(b)
        summary[arm] = {
            "games": len(armrows),
            "complete": sum(r["complete"] for r in armrows),
            "wins": wins,
            "wilson95": wilson(wins, len(armrows)),
            "groups": groups,
            "fallback": sum(r["fallback_count"] for r in armrows),
            "combat_count": sum(r["combat_count"] for r in armrows),
            "fallback_reasons": dict(
                Counter(reason for r in armrows for reason in r["fallback_reasons"])
            ),
            "battle_groups": {
                key: {
                    "n": len(v),
                    "wins": sum(b["won"] for b in v),
                    "mean_hp_loss": sum(b["hp_loss"] for b in v) / len(v),
                    "active_potions": sum(b["active_potions"] for b in v),
                    "entry_potions": [b["entry_potions"] for b in v],
                }
                for key, v in battle_groups.items()
            },
        }
        for reference in ("alphadefect", "teacher"):
            pairs[f"{arm}/{reference}"] = paired(
                [r["win"] for r in armrows],
                [references[r["key"]][reference]["win"] for r in armrows],
            )
    pairs["llm/llm+rollout"] = paired_rows(rows, "llm", "llm+rollout")
    data = {
        "rows": rows,
        "summary": summary,
        "paired": pairs,
        "complete_600": len(rows) == 600 and all(r["complete"] for r in rows),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {"summary": summary, "complete_600": data["complete_600"]},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
