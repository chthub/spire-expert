"""第二版修订：不按老师概率过滤，全部首次地图、加权分层与约320M token。"""

import argparse
import math
import pickle
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from train.sft import unified_data as base
from train.sft.combat_27b_data import digest
from train.sft.unified_protocol import held_out, reading_training_row, teacher_seed
from train.sft.unified_v2_protocol import (
    BUDGETS,
    DIFF,
    LOCAL,
    SOURCE,
    dump,
    freeze_inputs,
    load,
)


def probabilities(entries):
    values = [float(p) for d in entries for p in d["selected_probabilities"]]
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("无效的原生采样概率")
    return values


def inspect(item):
    path, allowed = item
    dialogue = load(base.TEACHER / path)
    demos = load((base.TEACHER / path).with_name("demonstrations.json"))
    by_room = defaultdict(list)
    for d in demos:
        by_room[d["room_index"]].append(d)
    first = {}
    for i, room in enumerate(dialogue["rooms"]):
        if any(t.get("page_type") == "MAP" for t in room["turns"]):
            first.setdefault(room["act"], i)
    result = []
    counts = Counter()
    for i, room in enumerate(dialogue["rooms"]):
        if i not in allowed:
            continue
        entries = by_room[i]
        assistants = [d for d in entries if d["role"] == "assistant"]
        if not assistants:
            continue
        categories = sorted({d["category"] for d in assistants})
        probs = probabilities(entries)
        # 本房间概率不作纳入条件或个体采样权重；既定界面权重另行保留。
        rejected = False
        step_would_reject = any(p < 0.2 for p in probs)
        old_rejected = any(
            math.prod(d["selected_probabilities"]) < 0.2 for d in entries
        )
        for category in ["ALL", *categories]:
            counts[category + "/eligible"] += 1
            counts[category + "/rejected"] += int(rejected)
            counts[category + "/old_rejected"] += int(old_rejected)
            counts[category + "/step_would_reject"] += int(step_would_reject)
        nonmap = [c for c in categories if c != "MAP"]
        category = "+".join(nonmap) or "MAP"
        parts = Path(path).parts
        result.append(
            {
                "path": path,
                "room_index": i,
                "category": category,
                "categories": categories,
                "long": first.get(room["act"]) == i,
                "stratum": f"{parts[1]}/{parts[2]}/{category}",
                "seed": parts[-2],
                "character": parts[1],
                "ascension": int(parts[2][1:]),
                "min_probability": min(probs) if probs else None,
                "act": room["act"],
            }
        )
    return result, counts


def category_weights(evidence):
    result = {}
    for row in evidence:
        category = row["category"]
        n = row["n"]
        net = row["net_correct"]
        high = row["high_n"]
        wrong = high - row["high_net_correct"]
        disagreement = n - row["strict_correct"]
        recovered = net - row["strict_correct"]
        mostly_equivalent = bool(disagreement and recovered / disagreement >= 0.5)
        weight = 1.0
        if net / n < 0.9 and high and wrong and not mostly_equivalent:
            weight = 1 + min(1.0, 2 * wrong / high)
        result[category] = {
            "weight": weight,
            "evidence": row,
            "mostly_equivalent": mostly_equivalent,
        }
    return result


def size(items):
    return sum(len(x[-1]["input_ids"]) for x in items)


def quotas(capacities, weights, target):
    if sum(capacities.values()) < target:
        raise ValueError(f"候选不足：{sum(capacities.values())}/{target}")
    result = {}
    active = set(capacities)
    remaining = float(target)
    while active:
        total = sum(weights[k] for k in active)
        capped = {k for k in active if capacities[k] <= remaining * weights[k] / total}
        if not capped:
            result.update({k: remaining * weights[k] / total for k in active})
            break
        for k in capped:
            result[k] = capacities[k]
            remaining -= capacities[k]
        active -= capped
    return result


def repeat_quotas(capacities, weights, target):
    available = sum(capacities.values())
    if available <= 0:
        raise ValueError("该角色进阶格没有可重复采样的非首次地图房间")
    cycles = max(1, math.ceil(target / available))
    return quotas(
        {k: v * cycles for k, v in capacities.items()}, weights, target
    ), cycles


def pick(items, budget, rng, repeat=False):
    if budget <= 0:
        return []
    if not items:
        raise ValueError("非零配额没有候选")
    selected = []
    tokens = 0
    while True:
        order = list(items)
        rng.shuffle(order)
        added = 0
        for item in order:
            n = len(item[-1]["input_ids"])
            if abs(tokens + n - budget) < abs(tokens - budget):
                selected.append(item)
                tokens += n
                added += 1
            if tokens >= budget:
                break
        if tokens >= budget or not repeat or not added:
            break
    if abs(tokens - budget) > max(16384, budget * 0.02):
        raise ValueError(f"采样未满足 token 配额：{tokens}/{budget}")
    return selected


def cached(path, producer):
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    value = producer()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        pickle.dump(value, f, protocol=5)
    tmp.replace(path)
    return value


def prepare(workers):
    if (LOCAL / "DATA-FROZEN").exists():
        raise FileExistsError("第二版数据已冻结")
    if LOCAL.name != "unified-v2-unfiltered":
        raise ValueError("取消概率过滤须使用独立unified-v2-unfiltered目录，不覆写旧版")
    freeze_inputs()
    dump(
        LOCAL / "sampling-policy.json",
        {"probability_filter": "none", "confidence_buckets_only": True},
    )
    rng = random.Random(20261129)
    forbidden = (
        set(load(base.TEACHER / "exclusions.json")["excluded_seeds"])
        | {str(i) for i in range(20)}
        | {"913", "914"}
    )
    grouped = defaultdict(set)
    for index in base.lines(base.TEACHER / "training-rooms.jsonl"):
        seed = teacher_seed(index)
        if not held_out(seed) and seed not in forbidden:
            grouped[index["dialogue"]].add(index["room_index"])

    def scan():
        metas = []
        counts = Counter()
        with ProcessPoolExecutor(workers) as pool:
            for i, (batch, count) in enumerate(
                pool.map(inspect, sorted(grouped.items()), chunksize=4)
            ):
                metas.extend(batch)
                counts.update(count)
                if i % 250 == 0:
                    print({"stage": "scan", "runs": i, "rooms": len(metas)}, flush=True)
        return metas, counts

    candidates, counts = cached(LOCAL / "candidates.pkl", scan)
    candidates.sort(key=lambda m: (m["path"], m["room_index"]))
    dump(LOCAL / "filter.json", dict(counts))
    weights = category_weights(load(DIFF / "category-evidence.json"))
    dump(LOCAL / "category-weights.json", weights)
    encoded = []
    with ProcessPoolExecutor(workers, initializer=base.init) as pool:
        for start in range(0, len(candidates), 2048):
            chunk = candidates[start : start + 2048]
            batch = cached(
                LOCAL / "encoded" / f"{start:07d}.pkl",
                lambda chunk=chunk: list(
                    pool.map(base.encode_room, chunk, chunksize=8)
                ),
            )
            if [(x[0]["path"], x[0]["room_index"]) for x in batch] != [
                (m["path"], m["room_index"]) for m in chunk
            ]:
                raise ValueError("分块缓存未对齐")
            encoded.extend(batch)
            print(
                {"stage": "encoded", "rows": len(encoded), "total": len(candidates)},
                flush=True,
            )
        cells = defaultdict(list)
        for item in encoded:
            cells[item[0]["character"], item[0]["ascension"]].append(item)
        selected = []
        cell_stats = {}
        assert len(cells) == 55
        for (role, a), items in sorted(cells.items()):
            budget = BUDGETS["局外"] / 5 / 15 * (2 if a >= 7 else 1)
            forced = [x for x in items if x[0]["long"]]
            rest = defaultdict(list)
            for x in items:
                if not x[0]["long"]:
                    rest[x[0]["category"]].append(x)
            remaining = budget - size(forced)
            if remaining < 0:
                raise ValueError(f"首次地图超出分层配额：{role}/{a}")
            w = {
                c: max(weights.get(k, {"weight": 1.0})["weight"] for k in c.split("+"))
                for c in rest
            }
            caps = {c: size(rows) for c, rows in rest.items()}
            q, cycles = repeat_quotas(caps, w, remaining)
            chosen = list(forced)
            for c, rows in sorted(rest.items()):
                chosen.extend(pick(rows, q[c], rng, repeat=q[c] > caps[c]))
            selected.extend(chosen)
            cell_stats[f"{role}/A{a:02d}"] = {
                "tokens": size(chosen),
                "rows": len(chosen),
                "first_maps": len(forced),
                "budget": budget,
                "available_tokens": size(items),
                "nonfirst_capacity_multiplier": cycles,
                "unique_rows": len(
                    {(x[0]["path"], x[0]["room_index"]) for x in chosen}
                ),
                "category_quotas": q,
            }
        vectors = {"局外": [x[-1] for x in selected]}
        raw = {"局外": [x[-2] for x in selected]}
        dump(LOCAL / "selected-metadata.json", [x[0] for x in selected])
        offline = list(base.lines(SOURCE / "eval/final/offline.jsonl"))
        map_scores = defaultdict(lambda: [0, 0])
        for row in offline:
            if row["task"] == "map":
                map_scores[row["subtype"]][0] += int(row["correct"])
                map_scores[row["subtype"]][1] += 1
        weak = {k for k, (yes, n) in map_scores.items() if yes / n < 0.8}
        dump(
            LOCAL / "reading-weights.json",
            {
                k: {"correct": v[0], "n": v[1], "weight": 2 if k in weak else 1}
                for k, v in map_scores.items()
            },
        )
        for name, filename in [
            ("读图", "map_train.jsonl"),
            ("局外读页", "page_train.jsonl"),
        ]:
            rows = [
                r
                for r in base.lines(base.READING / filename)
                if reading_training_row(r) and r["seed"] not in forbidden
            ]
            pairs = cached(
                LOCAL / f"{name}-encoded.pkl",
                lambda rows=rows: list(
                    pool.map(base.encode_reading, rows, chunksize=16)
                ),
            )
            if name == "读图":
                groups = defaultdict(list)
                for x in pairs:
                    groups[x[0]["subtype"]].append(x)
                # 原始题型 token 分布作为基准，弱项的相对采样权重加倍。
                masses = {
                    k: size(v) * (2 if k in weak else 1) for k, v in groups.items()
                }
                picked = []
                for k, group in sorted(groups.items()):
                    picked.extend(
                        pick(
                            group,
                            BUDGETS[name] * masses[k] / sum(masses.values()),
                            rng,
                            repeat=True,
                        )
                    )
            else:
                picked = pick(pairs, BUDGETS[name], rng, repeat=True)
            raw[name] = [x[0] for x in picked]
            vectors[name] = [x[-1] for x in picked]
    # 非局外回放只复用第一版已审计的池；配额增加时重复采样，不引入新知识或新局内轨迹。
    audit = load(SOURCE / "isolation.json")
    if (
        any(audit["overlap"].values())
        or digest(SOURCE / "features.pkl") != audit["features_sha256"]
    ):
        raise ValueError("第一版安全回放证明不匹配")
    with (SOURCE / "features.pkl").open("rb") as f:
        old_vectors, pad = pickle.load(f)
    with (SOURCE / "raw.pkl").open("rb") as f:
        old_raw = pickle.load(f)
    replay_names = [n for n in old_vectors if n.startswith("局内/")]
    replay_tokens = sum(size([(v,) for v in old_vectors[n]]) for n in replay_names)
    for name in ["规则知识", *replay_names]:
        budget = (
            BUDGETS["规则知识"]
            if name == "规则知识"
            else BUDGETS["局内"]
            * size([(v,) for v in old_vectors[name]])
            / replay_tokens
        )
        pairs = list(zip(old_raw[name], old_vectors[name], strict=True))
        picked = pick(pairs, budget, rng, repeat=True)
        raw[name] = [x[0] for x in picked]
        vectors[name] = [x[-1] for x in picked]
    overlap = {k: 0 for k in audit["overlap"]}
    exams = [
        r
        for file in ("page_exam.jsonl", "map_exam.jsonl")
        for r in base.lines(base.READING / file)
    ]
    exam_ids = {r["id"] for r in exams}
    exam_games = {r["seed"] for r in exams if r["origin"] == "source"}
    exam_maps = {r["map_id"] for r in exams if r["map_id"] is not None}
    reserved = {str(i) for i in range(20)} | {"913", "914"}
    from train.sft.unified_protocol import reading_split_key

    for name in ("局外", "读图", "局外读页"):
        for row in raw[name]:
            overlap["reserved_seeds"] += int(row["seed"] in reserved)
            overlap["strategic_exclusions"] += int(row["seed"] in forbidden)
            key = row["seed"] if name == "局外" else reading_split_key(row)
            overlap["sha256_holdout"] += int(held_out(key))
            overlap["reading_exam"] += int(row["split"] != "train")
            overlap["reading_exam_ids"] += int(row["id"] in exam_ids)
            overlap["reading_exam_games"] += int(
                row.get("origin") != "generated" and row["seed"] in exam_games
            )
            overlap["reading_exam_maps"] += int(
                row.get("map_id") is not None and row["map_id"] in exam_maps
            )
    if any(overlap.values()):
        raise ValueError(overlap)
    for filename, value in [("features.pkl", (vectors, pad)), ("raw.pkl", raw)]:
        tmp = LOCAL / (filename + ".partial")
        with tmp.open("wb") as f:
            pickle.dump(value, f, protocol=5)
        tmp.replace(LOCAL / filename)
    sources = {
        n: {
            "rows": len(rows),
            "unique_ids": len({r["id"] for r in raw[n]}),
            "tokens": size([(v,) for v in rows]),
            "supervised": sum(sum(v["completion_mask"][1:]) for v in rows),
        }
        for n, rows in vectors.items()
    }
    stats = {
        "probability_filter": "none",
        "overlap": overlap,
        "sources": sources,
        "cells": cell_stats,
        "first_maps_available": sum(m["long"] for m in candidates),
        "first_maps_selected": sum(x[0]["long"] for x in selected),
        "features_sha256": digest(LOCAL / "features.pkl"),
        "replay_provenance": {
            "path": str(SOURCE),
            "features_sha256": audit["features_sha256"],
            "overlap": audit["overlap"],
        },
    }
    assert stats["first_maps_available"] == stats["first_maps_selected"]
    dump(LOCAL / "isolation.json", stats)
    dump(LOCAL / "data-stats.json", stats)
    print(
        {"stage": "assembled", "sources": sources, "sha256": stats["features_sha256"]},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=15)
    args = parser.parse_args()
    prepare(args.workers)
