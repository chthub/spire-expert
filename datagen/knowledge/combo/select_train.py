"""只读候选池分层抽样；不导入游戏，不改标签，不读取闭卷作为训练候选。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .full_common import (
    DEFAULT_OUTPUT,
    PREFIXES,
    ROOT,
    Record,
    appeared_ids,
    catalog,
    digest,
    json_line,
    read_rows,
    validate_row,
)
from .full_report import _distribution, _token_lengths

SEED = 76162026
NEGATIVE_SHARE = 0.30


@dataclass(frozen=True, slots=True)
class Candidate:
    id: str
    group: str
    stratum: tuple[str, str, str, str]
    negative: bool
    entities: frozenset[str]
    factors: frozenset[str]
    configuration: str
    rank: int


def relic_catalog() -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / "gamedb/v0.111.0/relics.json").read_text())
    }


def factor_entities(row: Record) -> set[str]:
    meta = row["metadata"]
    values = {"card:" + i for i in appeared_ids(row)}
    values |= {"relic:" + i for i in meta.get("relic_ids", [])}
    spec = meta.get("full_spec", {})
    if spec.get("kind") == "card_relic":
        values.add("relic:" + spec["b"])
    elif spec.get("kind") == "relic_relic":
        values |= {"relic:" + spec["a"], "relic:" + spec["b"]}
    return values


def occurrence_entities(row: Record) -> set[str]:
    """题意／真实手牌和真实四选项计出现；库存不计，因子次数另报。"""
    values = factor_entities(row)
    meta = row["metadata"]
    if meta.get("kind") == "card_status":
        return values
    relic_choice = meta.get("kind") in {"card_relic", "relic_relic"}
    for option in meta.get("options", []):
        if option.get("verified") and option.get("entity"):
            identifier = option["entity"]
            if relic_choice:
                values.add("relic:" + identifier)
            else:
                from .pool_stats import normalize_card

                values.add("card:" + normalize_card(identifier, catalog()))
    return values


def pair_key(row: Record) -> str:
    """同两实体（不计角色、顺序、升级和数值）共享三条上限。"""
    from .pool_stats import normalize_card

    spec = row["metadata"]["full_spec"]
    kind = spec["kind"]
    a, b = spec["a"], spec["b"]
    if kind != "relic_relic":
        a = normalize_card(a, catalog())
    if kind == "card_card":
        b = normalize_card(b, catalog())
    if kind in {"card_card", "relic_relic"}:
        a, b = sorted((a, b))
    return digest((kind, a, b))[:24]


def mechanism(component: str) -> str:
    if component == "focus_playable":
        return "出牌合法性"
    if "hp_loss" in component and "enemy" in component:
        return "伤害"
    if component == "player_hp_loss" or component == "player_max_hp":
        return "生命与回复"
    if "block" in component:
        return "格挡"
    if "energy" in component or component == "hand_cost_total":
        return "能量与费用"
    if component == "stars":
        return "星星"
    if "orb" in component:
        return "充能球"
    if "power:" in component:
        return "能力与状态"
    if component == "gold":
        return "金币"
    if "exhaust" in component:
        return "消耗"
    if "discard" in component:
        return "弃牌"
    return "抽牌与牌堆"


def negative_or_waste(meta: Record) -> bool:
    """仅标明确即时收益方向；不把未知状态方向或弃牌量一律判坏。"""
    component = meta["component"]
    interaction = meta["interaction"]
    costs = {"player_hp_loss", "focus_energy_spent", "energy_used", "hand_cost_total"}
    benefits = {
        "enemy_hp_loss",
        "focus_enemy_hp_loss",
        "player_block",
        "focus_block_gain",
        "player_energy",
        "focus_playable",
        "focus_known_drawn",
        "hand_count",
        "stars",
        "gold",
        "player_max_hp",
    }
    if component in costs:
        return interaction > 0
    if component in benefits or component.startswith(("focus_new_hand:", "orb_count:")):
        return interaction < 0
    if "power:" in component:
        power = component.split(":", 1)[1]
        positive = {
            "STRENGTH",
            "DEXTERITY",
            "FOCUS",
            "VIGOR",
            "ARTIFACT",
            "METALLICIZE",
        }
        negative = {
            "WEAK",
            "VULNERABLE",
            "FRAIL",
            "POISON",
            "NO_DRAW",
            "TEMPORARY_STRENGTH_DOWN",
        }
        if power in positive | negative:
            good_direction = 1 if power in positive else -1
            if "enemy" in component:
                good_direction *= -1
            return interaction * good_direction < 0
    return False


def candidate(row: Record) -> Candidate:
    meta = row["metadata"]
    primary = meta["primary_card_id"]
    from .pool_stats import normalize_card

    rarity = catalog()[normalize_card(primary, catalog())]["rarity"]
    identity = row["id"]
    return Candidate(
        identity,
        pair_key(row),
        (mechanism(meta["component"]), meta["character"], meta["kind"], rarity),
        negative_or_waste(meta),
        frozenset(occurrence_entities(row)),
        frozenset(factor_entities(row)),
        digest((row["layer"], meta["numeric_parameters"])),
        int(hashlib.sha256(f"{SEED}:{identity}".encode()).hexdigest()[:16], 16),
    )


def allocate(total: int, capacities: dict[Any, int]) -> dict[Any, int]:
    """按不同搭配数的平方根分配；稀疏层不超过容量。"""
    result = {key: 0 for key in capacities}
    while total:
        active = {k: n - result[k] for k, n in capacities.items() if n > result[k]}
        if not active:
            raise ValueError(f"分层剩余容量不足{total}条")
        weights = {k: math.sqrt(capacities[k]) for k in active}
        weight_sum = sum(weights.values())
        exact = {k: total * w / weight_sum for k, w in weights.items()}
        additions = {k: min(active[k], int(exact[k])) for k in active}
        if not sum(additions.values()):
            key = max(active, key=lambda k: (exact[k], str(k)))
            additions[key] = 1
        for key, count in additions.items():
            result[key] += count
            total -= count
    return result


def choose(
    rows: list[Candidate],
    count: int,
    coverage: Counter[str],
    group_counts: Counter[str],
    configurations: set[tuple[str, str]],
    required: set[str],
) -> tuple[set[str], Record]:
    selected: set[str] = set()
    local_negative: Counter[bool] = Counter()
    strata: Counter[tuple[str, str, str, str]] = Counter()
    by_entity: dict[str, list[Candidate]] = defaultdict(list)
    for row in rows:
        for entity in row.entities & required:
            by_entity[entity].append(row)
    for values in by_entity.values():
        values.sort(key=lambda r: r.rank)
    negative_target = round(count * NEGATIVE_SHARE)

    def available(row: Candidate) -> bool:
        return (
            row.id not in selected
            and group_counts[row.group] < 3
            and (row.group, row.configuration) not in configurations
            and local_negative[row.negative]
            < (negative_target if row.negative else count - negative_target)
        )

    def add(row: Candidate) -> None:
        selected.add(row.id)
        group_counts[row.group] += 1
        configurations.add((row.group, row.configuration))
        coverage.update(row.entities)
        local_negative[row.negative] += 1
        strata[row.stratum] += 1

    # 先补低频实体；优先尚未出现的搭配，同频时用固定随机顺序。
    for entity in sorted(required, key=lambda e: (len(by_entity[e]), e)):
        while coverage[entity] < 3:
            possibilities = [r for r in by_entity[entity] if available(r)]
            if not possibilities:
                break
            row = min(
                possibilities,
                key=lambda r: (
                    group_counts[r.group],
                    -sum(
                        max(0, 3 - coverage[e]) / max(1, len(by_entity[e]))
                        for e in r.entities & required
                    ),
                    r.rank,
                ),
            )
            add(row)
    forced = len(selected)
    if forced > count:
        raise ValueError("实体覆盖强制样本超过目标条数")
    # 剩余首先只取新搭配。确有容量不足时才用第2/3个不同数值配置。
    for phase in range(3):
        for negative in (True, False):
            target = negative_target if negative else count - negative_target
            remaining = target - local_negative[negative]
            if not remaining:
                continue
            buckets: dict[tuple[str, str, str, str], dict[str, Candidate]] = (
                defaultdict(dict)
            )
            best_by_group: dict[str, Candidate] = {}
            for row in rows:
                if row.negative != negative or not available(row):
                    continue
                if group_counts[row.group] != phase:
                    continue
                old = best_by_group.get(row.group)
                if old is None or row.rank < old.rank:
                    best_by_group[row.group] = row
            for row in best_by_group.values():
                buckets[row.stratum][row.group] = row
            capacity = {k: len(v) for k, v in buckets.items()}
            take = min(remaining, sum(capacity.values()))
            quotas = allocate(take, capacity)
            for key in sorted(quotas):
                values = sorted(buckets[key].values(), key=lambda r: r.rank)
                taken = 0
                for row in values:
                    if taken >= quotas[key]:
                        break
                    if available(row):
                        add(row)
                        taken += 1
    if len(selected) != count:
        raise ValueError(f"仅抽到{len(selected)}/{count}，负面{local_negative[True]}")
    return selected, {
        "rows": count,
        "coverage_forced_rows": forced,
        "negative_or_waste": local_negative[True],
        "strata": [
            {
                "mechanism": k[0],
                "character": k[1],
                "kind": k[2],
                "rarity": k[3],
                "rows": v,
            }
            for k, v in sorted(strata.items())
        ],
    }


def entity_report(
    counts: Counter[str], factors: Counter[str], ids: list[str], names: Record
) -> Record:
    per_entity = [
        {
            "id": i,
            "name": names[i],
            "appearances": counts[i],
            "factor_or_hand_appearances": factors[i],
        }
        for i in ids
    ]
    return {
        "identities": len(ids),
        "at_least_three": sum(counts[i] >= 3 for i in ids),
        "appearance_distribution": _distribution([counts[i] for i in ids]),
        "appearance_histogram": dict(sorted(Counter(counts[i] for i in ids).items())),
        "factor_or_hand_distribution": _distribution([factors[i] for i in ids]),
        "per_entity": per_entity,
    }


def build(
    pool: Path = DEFAULT_OUTPUT,
    output: Path | None = None,
    first: int = 20000,
    fourth: int = 10000,
) -> Record:
    output = output or pool / "train_selected"
    output.mkdir(parents=True, exist_ok=True)
    (pool / "POOL_README.md").write_text(
        "# 候选池：不直接入训\n\n根目录*_train.jsonl为全量候选池。正式入训仅使用train_selected/*_train.jsonl；原*_exam.jsonl继续保留闭卷。筛查与物理缓存不变。\n"
    )
    cards = catalog()
    relics = relic_catalog()
    names = {"card:" + i: r["name"]["zhs"] for i, r in cards.items()}
    names.update({"relic:" + i: r["name"]["zhs"] for i, r in relics.items()})
    required = set(names)
    coverage: Counter[str] = Counter()
    factors: Counter[str] = Counter()
    indices: dict[int, list[Candidate]] = {}
    pool_counts: Counter[str] = Counter()
    layer_stats: Record = {}
    for layer in (2, 3):
        source = pool / f"{PREFIXES[layer]}_train.jsonl"
        n = 0
        for row in read_rows(source):
            coverage.update(occurrence_entities(row))
            factors.update(factor_entities(row))
            n += 1
        if n != 6000:
            raise ValueError(f"第{layer}层训练条数{n}不为6000")
        shutil.copyfile(source, output / source.name)
    base_counts = coverage.copy()
    for layer in (1, 4):
        values = [
            candidate(row) for row in read_rows(pool / f"{PREFIXES[layer]}_train.jsonl")
        ]
        indices[layer] = values
        for row in values:
            pool_counts.update(row.entities)
        strata_groups: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
        for row in values:
            strata_groups[row.stratum].add(row.group)
        layer_stats[str(layer)] = {
            "pool_rows": len(values),
            "pool_distinct_pairs": len({r.group for r in values}),
            "pool_strata": [
                dict(
                    zip(("mechanism", "character", "kind", "rarity"), k, strict=True),
                    rows=n,
                    distinct_pairs=len(strata_groups[k]),
                )
                for k, n in sorted(Counter(r.stratum for r in values).items())
            ],
        }
    groups: Counter[str] = Counter()
    configurations: set[tuple[str, str]] = set()
    selected_ids: dict[int, set[str]] = {}
    for layer, count in ((1, first), (4, fourth)):
        selected_ids[layer], selection = choose(
            indices[layer], count, coverage, groups, configurations, required
        )
        selected = [r for r in indices[layer] if r.id in selected_ids[layer]]
        pair_sets: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
        for row in selected:
            pair_sets[row.stratum].add(row.group)
        for item in selection["strata"]:
            key = tuple(item[k] for k in ("mechanism", "character", "kind", "rarity"))
            item["distinct_pairs"] = len(pair_sets[key])
        layer_stats[str(layer)].update(selection)
        layer_stats[str(layer)]["distinct_pairs"] = len({r.group for r in selected})
        layer_stats[str(layer)]["pair_coverage_denominator"] = layer_stats[str(layer)][
            "pool_distinct_pairs"
        ]
        for row in selected:
            factors.update(row.factors)
        target = output / f"{PREFIXES[layer]}_train.jsonl"
        with target.open("w", encoding="utf-8") as sink:
            for row in read_rows(pool / target.name):
                if row["id"] in selected_ids[layer]:
                    sink.write(json_line(row))
    total_tokens = 0
    for layer, prefix in PREFIXES.items():
        lengths = []
        batch = []
        counts = Counter()
        kinds = Counter()
        rarities = Counter()
        formats = Counter()
        local_entities = Counter()
        local_factors = Counter()
        for row in read_rows(output / f"{prefix}_train.jsonl"):
            meta = row["metadata"]
            counts[meta["character"]] += 1
            formats[meta["response_format"]] += 1
            kinds[meta.get("kind", meta.get("question_type", "未登记"))] += 1
            if meta.get("primary_card_id") in cards:
                rarities[cards[meta["primary_card_id"]]["rarity"]] += 1
            local_entities.update(occurrence_entities(row))
            local_factors.update(factor_entities(row))
            batch.append(row)
            if len(batch) == 128:
                lengths.extend(_token_lengths(batch))
                batch.clear()
        if batch:
            lengths.extend(_token_lengths(batch))
        info = layer_stats.setdefault(str(layer), {})
        info.update(
            rows=len(lengths),
            tokens=_distribution(lengths),
            characters=dict(counts),
            kinds=dict(kinds),
            primary_rarities=dict(rarities),
            formats=dict(formats),
            entities={
                kind: entity_report(
                    local_entities,
                    local_factors,
                    sorted(i for i in names if i.startswith(kind + ":")),
                    names,
                )
                for kind in ("card", "relic")
            },
        )
        total_tokens += sum(lengths)
    # 所有入训文件重新计数，独立于抽样器的覆盖增量。
    actual = Counter()
    actual_factors = Counter()
    for prefix in PREFIXES.values():
        for row in read_rows(output / f"{prefix}_train.jsonl"):
            actual.update(occurrence_entities(row))
            actual_factors.update(factor_entities(row))
    shortages = [
        {
            "id": i,
            "name": names[i],
            "selected_count": actual[i],
            "pool_1_4_count": pool_counts[i],
            "pool_total_count": pool_counts[i] + base_counts[i],
            "reason": f"全训练池仅有{pool_counts[i] + base_counts[i]}道题意/核验选项记录，不放回抽样无法达到3次"
            if pool_counts[i] + base_counts[i] < 3
            else "搭配上限或分层约束下尚未达到3次",
        }
        for i in sorted(required)
        if actual[i] < 3
    ]
    summary = {
        "purpose": "入训子集；上级四层全量仅为候选池，不直接入训",
        "seed": SEED,
        "layers": layer_stats,
        "total_rows": sum(x["rows"] for x in layer_stats.values()),
        "total_tokens": total_tokens,
        "selection_policy": {
            "stratum": ["机制类别", "角色", "搭配类型", "目标牌稀有度"],
            "allocation": "按层内不同搭配数平方根分配，先补低频实体，先新搭配后数值变体",
            "pair_key": "两实体身份归一升级，同类型两实体不计顺序，不计角色；层1/4合并最多3条；每层不重复同一搭配/数值配置，跨题型可沿用配置",
            "negative_definition": "按所问量的明确即时收益方向标负面/浪费；状态或牌堆方向不明不强判",
            "appearance_definition": "题意因子、真实当前手牌、逐项原生核验的四选项；零干扰仅计出现，不计因子生效覆盖；不计库存",
        },
        "selected_distinct_pairs": len(groups),
        "pair_count_histogram": dict(sorted(Counter(groups.values()).items())),
        "pool_distinct_pairs": len(
            {r.group for values in indices.values() for r in values}
        ),
        "entities": {
            kind: entity_report(
                actual,
                actual_factors,
                sorted(i for i in names if i.startswith(kind + ":")),
                names,
            )
            for kind in ("card", "relic")
        },
        "coverage_shortfalls": shortages,
        "maximum_rows_per_pair": max(groups.values(), default=0),
    }
    add_pool_reference(summary, pool)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    (output / "selected_ids.json").write_text(
        json.dumps(
            {str(k): sorted(v) for k, v in selected_ids.items()},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    manifest = {
        "purpose": "候选池，不直接入训",
        "training_directory": "train_selected/",
        "pool_files": [f"{p}_train.jsonl" for p in PREFIXES.values()],
        "exam_policy": "原exam保留闭卷，不抽作训练",
        "selection_summary": "train_selected/summary.json",
    }
    (pool / "POOL_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (pool / "POOL_README.md").write_text(
        "# 候选池：不直接入训\n\n根目录*_train.jsonl为全量候选池。正式入训仅使用train_selected/*_train.jsonl；原*_exam.jsonl继续保留闭卷。筛查与物理缓存不变。\n"
    )
    write_detail_tables(output, summary)
    (output / "DATA_CARD.md").write_text(render_card(summary))
    pool_card = pool / "DATA_CARD.md"
    if pool_card.exists():
        text = pool_card.read_text()
        marker = "> **候选池（pool），不直接入训。正式入训见 `train_selected/DATA_CARD.md` 与其中四个训练文件。**\n\n"
        if not text.startswith(marker):
            pool_card.write_text(marker + text)
    pool_summary = pool / "summary.json"
    if pool_summary.exists():
        original = json.loads(pool_summary.read_text())
        original.update(data_role="pool", training_subset="train_selected/")
        pool_summary.write_text(
            json.dumps(original, ensure_ascii=False, indent=2) + "\n"
        )
    validate_selection(pool, output)
    return summary


def add_pool_reference(summary: Record, pool: Path) -> None:
    source = pool / "summary.json"
    if source.exists():
        original = json.loads(source.read_text())
        summary["pool_training_tokens"] = sum(
            v["splits"]["train"]["tokens"]["total"] for v in original["layers"].values()
        )
        summary["pool_original_main_mechanism_groups"] = original["layers"]["1"][
            "generation"
        ]["full_grid"]["unique_pair_groups"]


def write_detail_tables(output: Path, summary: Record) -> None:
    keys = ("mechanism", "character", "kind", "rarity")
    with (output / "strata.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "layer",
                *keys,
                "pool_rows",
                "pool_distinct_pairs",
                "selected_rows",
                "selected_distinct_pairs",
            ],
        )
        writer.writeheader()
        for layer in ("1", "4"):
            info = summary["layers"][layer]
            selected = {tuple(r[k] for k in keys): r for r in info["strata"]}
            for cell in info["pool_strata"]:
                chosen = selected.get(tuple(cell[k] for k in keys), {})
                writer.writerow(
                    {
                        "layer": layer,
                        **{k: cell[k] for k in keys},
                        "pool_rows": cell["rows"],
                        "pool_distinct_pairs": cell.get("distinct_pairs", ""),
                        "selected_rows": chosen.get("rows", 0),
                        "selected_distinct_pairs": chosen.get("distinct_pairs", 0),
                    }
                )
    with (output / "coverage_shortfalls.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "id",
                "name",
                "selected_count",
                "pool_1_4_count",
                "pool_total_count",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(summary["coverage_shortfalls"])
    with (output / "entity_counts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "layer",
                "type",
                "id",
                "name",
                "appearances",
                "factor_or_hand_appearances",
            ],
        )
        writer.writeheader()
        for layer, entities in [
            ("all", summary["entities"]),
            *((l, info["entities"]) for l, info in sorted(summary["layers"].items())),
        ]:
            for kind, info in entities.items():
                for row in info["per_entity"]:
                    writer.writerow({"layer": layer, "type": kind, **row})


def render_card(summary: Record) -> str:
    lines = [
        "# 组合知识入训子集",
        "",
        "包括从候选池抽取的层1/4、原样保留的层2/3各6000题；不含闭卷、候补和原始筛查缓存。全量继续作为pool，不直接入训。",
        "",
        "| 层 | 入训条数 | 完整聊天模板token | 不同搭配／池内不同搭配 | 负面／浪费题／该层入训题 |",
        "|---|---:|---:|---|---|",
    ]
    for layer in ("1", "2", "3", "4"):
        info = summary["layers"][layer]
        pairs = (
            f"{info['distinct_pairs']}/{info['pool_distinct_pairs']}"
            if layer in ("1", "4")
            else "全部保留"
        )
        negative = (
            f"{info['negative_or_waste']}/{info['rows']}"
            if layer in ("1", "4")
            else "未重新抽样"
        )
        lines.append(
            f"| {layer} | {info['rows']:,} | {info['tokens']['total']:,} | {pairs} | {negative} |"
        )
    lines += [
        "",
        f"合计{summary['total_rows']:,}题、{summary['total_tokens']:,} token。层1/4联合覆盖{summary['selected_distinct_pairs']}/{summary['pool_distinct_pairs']}个搭配（分母为池内不同搭配），每组最多{summary['maximum_rows_per_pair']}条。",
        "",
        f"原候选池训练token为{summary.get('pool_training_tokens', '见池数据卡')}；原主网格机制分组{summary.get('pool_original_main_mechanism_groups', '见池数据卡')}。此处不同搭配数按实体对归并角色、顺序和升级后计，分层仍使用各题角色；各格的搭配数不可直接相加当全池不同搭配数。",
        "",
        "## 统计口径",
        "",
        str(summary["selection_policy"]),
        "",
        "## 分层分布",
        "",
        "联合四维分层的全部池量、入选条数及不同搭配数见[strata.csv](strata.csv)，同时保存于summary.json的pool_strata/strata；如下列各维边际。",
    ]
    for layer, info in sorted(summary["layers"].items()):
        lines += [
            "",
            f"### 第{layer}层",
            "",
            f"角色：{info['characters']}。",
            f"搭配／题型：{info['kinds']}。",
            f"目标牌稀有度：{info['primary_rarities']}。",
            f"输出格式：{info['formats']}。",
        ]
        if "strata" in info:
            marginal = Counter()
            for item in info["strata"]:
                marginal[item["mechanism"]] += item["rows"]
            lines.append(f"机制类别：{dict(marginal)}。")
    lines += [
        "",
        "## 每实体出现次数",
        "",
        "最低3次按四层合并计；分层及逐卡／逐遗物次数全部见[entity_counts.csv](entity_counts.csv)及summary.json。四选项真实核验对象计出现，因子／真实手牌次数另外统计，不把零干扰充作生效。",
        "",
        "| 实体 | 出现≥3次／全部身份 | 因子或手牌≥3次／全部身份 | 出现min／中位数／P95／max | 次数直方图 |",
        "|---|---|---|---|---|",
    ]
    for kind, title in (("card", "卡牌"), ("relic", "遗物")):
        info = summary["entities"][kind]
        d = info["appearance_distribution"]
        factor_covered = sum(
            r["factor_or_hand_appearances"] >= 3 for r in info["per_entity"]
        )
        bins: Counter[str] = Counter()
        for entry in info["per_entity"]:
            n = entry["appearances"]
            label = (
                str(n)
                if n < 3
                else "3—9"
                if n < 10
                else "10—29"
                if n < 30
                else "30—99"
                if n < 100
                else "100—299"
                if n < 300
                else "≥300"
            )
            bins[label] += 1
        lines.append(
            f"| {title} | {info['at_least_three']}/{info['identities']} | {factor_covered}/{info['identities']} | {d['min']}／{d['median']}／{d['p95']}／{d['max']} | {dict(bins)} |"
        )
    whistle = next(
        r["appearances"]
        for r in summary["entities"]["card"]["per_entity"]
        if r["id"] == "card:WHISTLE"
    )
    lines += [
        "",
        f"{sum(r.get('pool_total_count', 0) == 0 for r in summary['coverage_shortfalls'] if r['id'].startswith('relic:'))}件遗物在池内没有题意记录，故出现次数为0；它们保留在分母及缺口表中。原始精细直方图保存在summary.json。",
        "",
        f"逐条来源与约束验收见[validation.json](validation.json)：{summary['total_rows']}条与池记录一致，层2/3逐字相同；未重新筛查。",
        "",
        "## 不足与全量中的已知限制",
        "",
        f"全量第1/4层共用416组仅有1个已证相关数值配置，原命中仍有效；本次优先每搭配1条，不复制或捏造额外配置。WHISTLE仅在真实层缺少符合规模的题，本入训子集合并已出现{whistle}题，已有标签仍有效。",
        "",
        f"遗物≥3次为{summary['entities']['relic']['at_least_three']}/298（分母保留全部登记遗物，未因缺样本缩小）；完整不足清单和池内可抽条数见[coverage_shortfalls.csv](coverage_shortfalls.csv)。",
        "",
    ]
    return "\n".join(lines)


def validate_selection(pool: Path, output: Path) -> Record:
    """逐行核对源记录与硬约束，不启动游戏或重新筛查。"""
    summary = json.loads((output / "summary.json").read_text())
    expected: dict[str, str] = {}
    group_counts: Counter[str] = Counter()
    negative: Counter[int] = Counter()
    entity_counts: Counter[str] = Counter()
    rows_by_layer = {}
    strata: Counter[tuple[int, tuple[str, str, str, str]]] = Counter()
    for layer, prefix in PREFIXES.items():
        count = 0
        questions = set()
        for row in read_rows(output / f"{prefix}_train.jsonl"):
            validate_row(row)
            assert row["split"] == "train" and row["layer"] == layer
            assert row["id"] not in expected
            expected[row["id"]] = digest(row)
            from .full_common import question_key

            key = question_key(row)
            assert key not in questions
            questions.add(key)
            entity_counts.update(occurrence_entities(row))
            count += 1
            if layer in (1, 4):
                item = candidate(row)
                group_counts[item.group] += 1
                negative[layer] += item.negative
                strata[layer, item.stratum] += 1
        rows_by_layer[layer] = count
        assert count == summary["layers"][str(layer)]["rows"]
        if layer in (2, 3):
            assert (output / f"{prefix}_train.jsonl").read_bytes() == (
                pool / f"{prefix}_train.jsonl"
            ).read_bytes()
        else:
            assert negative[layer] == round(count * NEGATIVE_SHARE)
            for cell in summary["layers"][str(layer)]["strata"]:
                key = tuple(
                    cell[k] for k in ("mechanism", "character", "kind", "rarity")
                )
                assert strata[layer, key] == cell["rows"]
    assert max(group_counts.values()) <= 3
    found = set()
    for prefix in PREFIXES.values():
        for row in read_rows(pool / f"{prefix}_train.jsonl"):
            if row["id"] in expected:
                assert digest(row) == expected[row["id"]], row["id"]
                found.add(row["id"])
    assert len(found) == len(expected)
    for info in summary["entities"].values():
        for item in info["per_entity"]:
            assert entity_counts[item["id"]] == item["appearances"]
    result = {
        "structural_constraints_passed": True,
        "rows": rows_by_layer,
        "source_records_identical": len(found),
        "layer2_3_byte_identical": True,
        "maximum_rows_per_pair": max(group_counts.values()),
        "negative_or_waste": dict(negative),
        "all_cards_at_least_three": summary["entities"]["card"]["at_least_three"]
        == 595,
        "all_relics_at_least_three": summary["entities"]["relic"]["at_least_three"]
        == 298,
        "native_rescreen_calls": 0,
        "coverage_shortfall_count": len(summary["coverage_shortfalls"]),
    }
    (output / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--layer1", type=int, default=20000)
    parser.add_argument("--layer4", type=int, default=10000)
    args = parser.parse_args()
    result = build(args.pool, args.output, args.layer1, args.layer4)
    print(
        json.dumps(
            {
                "rows": result["total_rows"],
                "tokens": result["total_tokens"],
                "coverage_shortfall_count": len(result["coverage_shortfalls"]),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
