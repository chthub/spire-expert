"""全量JSONL的格式、去重、覆盖、实际聊天token和引擎抽查数据卡。"""

from __future__ import annotations

import importlib
import json
import os
import random
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from datagen.knowledge.combo.full_common import (
    PREFIXES,
    PREVIEW_OUTPUT,
    Record,
    appeared_ids,
    catalog,
    digest,
    format_row,
    hand_ids,
    hand_key,
    json_line,
    question_key,
    read_rows,
    scene_key,
    validate_row,
)
from datagen.knowledge.combo.pool_stats import RARITY_LABELS

FULL_START = "<!-- full-combo-statistics:start -->"
FULL_END = "<!-- full-combo-statistics:end -->"


def _save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _paths(output: Path):
    return [
        (layer, split, output / f"{prefix}_{split}.jsonl")
        for layer, prefix in PREFIXES.items()
        for split in ("train", "exam")
    ]


def _label_key(row: Record) -> str:
    answer = dict(row["answer"])
    # 同一最大值可以有多条等价最优路径及不同附带格挡，不当作标签冲突。
    if any("顺序" in key for key in answer) and "总伤害" in answer:
        answer = {"总伤害": answer["总伤害"]}
    return digest(answer)


def prepare_dataset(output: Path, *, layers: tuple[int, ...] | None = None) -> Record:
    """逐文件原子替换；去重后格式化，不读入整个语料或启动游戏。"""
    preview_questions = {
        question_key(row)
        for _, _, path in _paths(PREVIEW_OUTPUT)
        if path.exists()
        for row in read_rows(path)
    }
    report: Record = {
        "files": {},
        "removed_duplicates": 0,
        "removed_preview_questions": 0,
        "label_conflicts": [],
    }
    all_ids: set[str] = set()
    duplicate_root = output / "_preparation_duplicates"
    duplicate_root.mkdir(mode=0o700, exist_ok=True)
    paths = [entry for entry in _paths(output) if layers is None or entry[0] in layers]
    for layer, split, path in paths:
        if not path.exists():
            raise FileNotFoundError(f"缺少全量数据：{path}")
        temporary = path.with_suffix(".prepared.jsonl")
        duplicate_archive = duplicate_root / path.name
        seen: dict[str, tuple[str, str]] = {}
        before = kept = duplicate = preview = 0
        try:
            with (
                temporary.open("w", encoding="utf-8") as sink,
                duplicate_archive.open("a", encoding="utf-8") as archived,
            ):
                duplicate_archive.chmod(0o600)
                for row in read_rows(path):
                    before += 1
                    if row["layer"] != layer or row["split"] != split:
                        raise ValueError(f"文件与层／划分不一致：{row['id']}")
                    key = question_key(row)
                    if key in preview_questions:
                        preview += 1
                        continue
                    label = _label_key(row)
                    if key in seen:
                        if seen[key][0] != label:
                            report["label_conflicts"].append(
                                {
                                    "first_id": seen[key][1],
                                    "second_id": row["id"],
                                    "file": path.name,
                                }
                            )
                            _save(output / "deduplication.json", report)
                            raise ValueError(
                                f"重复题面的引擎标签冲突：{seen[key][1]} / {row['id']}"
                            )
                        archived.write(
                            json_line(
                                {
                                    "kept_id": seen[key][1],
                                    "source_file": path.name,
                                    "record": row,
                                }
                            )
                        )
                        duplicate += 1
                        continue
                    seen[key] = (label, row["id"])
                    if row["id"] in all_ids:
                        raise ValueError(f"全量id重复：{row['id']}")
                    all_ids.add(row["id"])
                    row = format_row(row)
                    validate_row(row)
                    sink.write(json_line(row))
                    kept += 1
                    if kept % 10000 == 0:
                        _save(
                            output / "finalize_progress.json",
                            {"stage": "format", "file": path.name, "rows": kept},
                        )
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        report["files"][path.name] = {
            "input": before,
            "output": kept,
            "exact_duplicates_removed": duplicate,
            "preview_questions_removed": preview,
            "duplicate_source_archive": str(duplicate_archive.relative_to(output))
            if duplicate
            else None,
        }
        report["removed_duplicates"] += duplicate
        report["removed_preview_questions"] += preview
    _save(output / "deduplication.json", report)
    with (output / "preparation_history.jsonl").open("a", encoding="utf-8") as history:
        history.write(json_line({"finished_at_unix": time.time(), **report}))
    return report


def leakage_report(output: Path) -> Record:
    train_hands: dict[str, tuple[int, str]] = {}
    exam_hands: dict[str, tuple[int, str]] = {}
    train_scenes: dict[str, tuple[int, str]] = {}
    exam_scenes: dict[str, tuple[int, str]] = {}
    seed_sets = {"train": set(), "exam": set()}
    forbidden_seeds = []
    preview_seeds = set()
    for split in ("train", "exam"):
        path = PREVIEW_OUTPUT / f"real_{split}.jsonl"
        if path.exists():
            for row in read_rows(path):
                meta = row["metadata"]
                seed = meta.get("source_seed", meta.get("seed"))
                if seed is not None:
                    preview_seeds.add(seed)
    for layer, split, path in _paths(output):
        hands = train_hands if split == "train" else exam_hands
        scenes = train_scenes if split == "train" else exam_scenes
        for row in read_rows(path):
            hands.setdefault(hand_key(row), (layer, row["id"]))
            scenes.setdefault(scene_key(row), (layer, row["id"]))
            if layer == 3:
                meta = row["metadata"]
                seed = meta.get("source_seed", meta.get("seed"))
                if seed is None:
                    raise ValueError(f"真实题缺少来源种子：{row['id']}")
                seed_sets[split].add(seed)
                if 0 <= int(seed) <= 19 or seed in preview_seeds:
                    forbidden_seeds.append({"id": row["id"], "seed": seed})
    hand_overlap = train_hands.keys() & exam_hands.keys()
    scene_overlap = train_scenes.keys() & exam_scenes.keys()
    report = {
        "scope": "四层合并后的全部训练与全部闭卷；手牌去升级、保留数量、不计顺序和角色",
        "train_distinct_hands": len(train_hands),
        "exam_distinct_hands": len(exam_hands),
        "hand_overlap_count": len(hand_overlap),
        "scene_overlap_count": len(scene_overlap),
        "hand_overlap_examples": [
            {"key": key, "train": train_hands[key], "exam": exam_hands[key]}
            for key in sorted(hand_overlap)[:100]
        ],
        "scene_overlap_examples": [
            {"key": key, "train": train_scenes[key], "exam": exam_scenes[key]}
            for key in sorted(scene_overlap)[:30]
        ],
        "real_seed_overlap": sorted(seed_sets["train"] & seed_sets["exam"]),
        "real_train_seeds": sorted(seed_sets["train"]),
        "real_exam_seeds": sorted(seed_sets["exam"]),
        "forbidden_real_seeds": forbidden_seeds,
    }
    _save(output / "leakage.json", report)
    return report


def _token_lengths(batch: list[Record]) -> list[int]:
    from eval.token_count import load_local_tokenizer

    previous_parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ.setdefault("RAYON_NUM_THREADS", "8")
    try:
        tokenizer = load_local_tokenizer()
        encoded = tokenizer.apply_chat_template(
            [r["messages"] for r in batch], tokenize=True, add_generation_prompt=False
        )
    finally:
        if previous_parallelism is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = previous_parallelism
    if len(encoded) != len(batch):
        raise ValueError("聊天模板token计数批次长度不符")
    return [len(ids) for ids in encoded]


def _distribution(values: list[int]) -> Record:
    if not values:
        return {
            "count": 0,
            "total": 0,
            "min": None,
            "median": None,
            "p95": None,
            "max": None,
        }
    values = sorted(values)
    return {
        "count": len(values),
        "total": sum(values),
        "min": values[0],
        "median": statistics.median(values),
        "p95": values[(len(values) * 95 + 99) // 100 - 1],
        "max": values[-1],
    }


def _rarity_balance(
    available: set[str], observed: dict[str, int], scope: str
) -> Record:
    denominator = sum(observed.get(rarity, 0) for rarity in RARITY_LABELS)
    targets = Counter(catalog()[i]["rarity"] for i in available)
    details = {}
    for rarity in RARITY_LABELS:
        expected = denominator * targets[rarity] / len(available) if available else 0
        actual = observed.get(rarity, 0)
        tolerance = max(3, expected * 0.02)
        details[rarity] = {
            "available": targets[rarity],
            "expected": expected,
            "actual": actual,
            "difference": actual - expected,
            "tolerance": tolerance,
            "within_tolerance": abs(actual - expected) <= tolerance,
        }
    return {
        "scope": scope,
        "available_denominator": len(available),
        "observed_denominator": denominator,
        "tolerance_rule": "每类误差不超过max(3个计数,目标计数的2%)",
        "details": details,
        "passed": denominator > 0
        and all(v["within_tolerance"] for v in details.values()),
    }


def _reason_map(owner_stats: Record) -> dict[str, str]:
    reasons = {}
    for field in (
        "coverage_shortfalls",
        "undercovered",
        "under_three",
        "uncovered",
        "coverage_failures",
        "usable_cards_under_three",
    ):
        values = owner_stats.get(field, {})
        if isinstance(values, list):
            for item in values:
                if isinstance(item, dict) and item.get("card_id"):
                    reasons[item["card_id"]] = str(
                        item.get("reason", "候选核验后不足3题")
                    )
        elif isinstance(values, dict):
            for identifier, value in values.items():
                reasons[identifier] = str(
                    value.get("reason", "候选核验后不足3题")
                    if isinstance(value, dict)
                    else value
                )
    return reasons


def _add_reference_coverage(
    coverage: Record, reference_ids: set[str], unavailable_reasons: Record | None = None
) -> None:
    """冻结配额基准与额外实际出现分列，覆盖检查不丢新增身份。"""
    excluded = {item["card_id"] for item in coverage["protocol_excluded"]}
    eligible = reference_ids - excluded
    counts = coverage["per_card_training_questions"]
    observed = {i for i, n in counts.items() if n} | {
        i for i, n in coverage["per_card_exam_questions"].items() if n
    }
    additional = observed - reference_ids
    coverage["reference_protocol_eligible"] = len(eligible)
    coverage["reference_eligible_at_least_three"] = sum(
        counts[i] >= 3 for i in eligible
    )
    coverage["reference_eligible_under_three"] = [
        r for r in coverage["eligible_under_three"] if r["card_id"] in eligible
    ]
    coverage["additional_observed_ids"] = sorted(additional)
    coverage["additional_at_least_three"] = sum(counts[i] >= 3 for i in additional)
    coverage["additional_under_three"] = [
        r for r in coverage["under_three"] if r["card_id"] in additional
    ]
    for row in coverage["under_three"]:
        if (
            row["card_id"] in additional
            and unavailable_reasons
            and row["card_id"] in unavailable_reasons
        ):
            why = str(unavailable_reasons[row["card_id"]])
            row["reason"] = (
                f"冻结主动准入原因：{why}；本轮作为真实手牌／题意仅出现{row['training_questions']}道合格训练题"
            )
        row["availability_scope"] = (
            "冻结准入" if row["card_id"] in reference_ids else "额外观察"
        )


def corpus_statistics(output: Path) -> Record:
    reference = json.loads((output / "availability_reference.json").read_text())
    database = catalog()
    reachability_path = output / "reachability_audit.json"
    reachability = (
        json.loads(reachability_path.read_text()) if reachability_path.exists() else {}
    )
    acquisition = {r["card_id"]: r for r in reachability.get("records", [])}
    combined: Counter[str] = Counter()
    layers: Record = {}
    for layer, prefix in PREFIXES.items():
        owner_name = "pairs" if layer == 4 else prefix
        path = output / f"{owner_name}_stats.json"
        owner = json.loads(path.read_text()) if path.exists() else {}
        reasons = _reason_map(owner)
        layer_stats: Record = {
            "splits": {},
            "owner_stats_file": path.name,
            "generation": {
                k: owner[k]
                for k in (
                    "full_grid",
                    "groups_without_train_row",
                    "groups_under_two_configurations",
                    "numeric_configurations",
                    "deduplicated_groups",
                    "question_counts",
                    "deduplication",
                )
                if k in owner
            },
        }
        counts = {"train": Counter(), "exam": Counter()}
        variation_sets: dict[str, set[str]] = {}
        missing_variation = 0
        mc_kinds: Counter[str] = Counter()
        acquisition_contradictions = []
        for split in ("train", "exam"):
            roles: Counter[str] = Counter()
            rarity_slots: Counter[str] = Counter()
            primary_rarities: Counter[str] = Counter()
            formats: Counter[str] = Counter()
            question_types: Counter[str] = Counter()
            source_counts: Counter[str] = Counter()
            explanation_modes: Counter[str] = Counter()
            measurement_modes: Counter[str] = Counter()
            ascensions: Counter[str] = Counter()
            lengths = []
            batch = []
            rows = 0
            for row in read_rows(output / f"{prefix}_{split}.jsonl"):
                rows += 1
                meta = row["metadata"]
                roles[str(meta.get("character", "未登记"))] += 1
                for identifier in hand_ids(row):
                    rarity_slots[database[identifier]["rarity"]] += 1
                    if layer == 3 and acquisition.get(identifier, {}).get("status") in {
                        "multiplayer_only",
                        "excluded_event",
                        "choice_only",
                    }:
                        acquisition_contradictions.append(
                            {
                                "id": row["id"],
                                "card_id": identifier,
                                "status": acquisition[identifier]["status"],
                            }
                        )
                primary = meta.get("primary_card_id")
                if primary:
                    from datagen.knowledge.combo.pool_stats import normalize_card

                    primary = normalize_card(primary, database)
                    primary_rarities[database[primary]["rarity"]] += 1
                else:
                    primary_rarities["无单一主牌"] += 1
                counts[split].update(appeared_ids(row))
                formats[meta["response_format"]] += 1
                question_types[
                    str(meta.get("question_type", meta.get("kind", "未登记")))
                ] += 1
                source_counts[str(meta.get("source_count", "未登记"))] += 1
                explanation_modes[str(meta.get("explanation_mode", "未登记"))] += 1
                measurement_modes[str(meta.get("measurement_mode", "未登记"))] += 1
                ascensions[
                    str(
                        meta.get(
                            "ascension",
                            meta.get("fixture", {}).get(
                                "ascension", 0 if layer in (1, 4) else "未登记"
                            ),
                        )
                    )
                ] += 1
                if split == "train":
                    group = meta.get("variation_group")
                    parameters = meta.get("numeric_parameters")
                    if group is None or parameters is None:
                        missing_variation += 1
                    else:
                        variation_sets.setdefault(str(group), set()).add(
                            digest(parameters)
                        )
                if layer == 4:
                    mc_kinds[str(meta.get("mc_kind", "未登记"))] += 1
                batch.append(row)
                if len(batch) == 128:
                    lengths.extend(_token_lengths(batch))
                    batch.clear()
                if rows % 10000 == 0:
                    _save(
                        output / "finalize_progress.json",
                        {
                            "stage": "tokens",
                            "file": f"{prefix}_{split}.jsonl",
                            "rows": rows,
                        },
                    )
            if batch:
                lengths.extend(_token_lengths(batch))
            layer_stats["splits"][split] = {
                "rows": rows,
                "tokens": _distribution(lengths),
                "characters": dict(roles),
                "hand_rarity_slots": dict(rarity_slots),
                "primary_rarity_questions": dict(primary_rarities),
                "formats": dict(formats),
                "question_types": dict(question_types),
                "source_counts": dict(source_counts),
                "explanation_modes": dict(explanation_modes),
                "measurement_modes": dict(measurement_modes),
                "ascensions": dict(ascensions),
            }
        reference_ids = set(reference["layers"][str(layer)]["usable_card_ids"])
        available = set(reference_ids)
        # 本次实际出现的额外牌也列入覆盖检查，不以旧清单排除低频项。
        available |= counts["train"].keys() | counts["exam"].keys()
        excluded = {
            i: acquisition[i]
            for i in available
            if layer == 3
            and acquisition.get(i, {}).get("status")
            in {"multiplayer_only", "excluded_event"}
        }
        eligible = available - excluded.keys()
        combined.update(counts["train"])
        low = []
        for identifier in sorted(available):
            number = counts["train"][identifier]
            if number < 3:
                fallback = (
                    "本轮真实对局尚未采得"
                    if layer == 3 and number == 0
                    else "通过核验和去重的训练题不足3道"
                )
                low.append(
                    {
                        "card_id": identifier,
                        "name": database[identifier]["name"]["zhs"],
                        "rarity": database[identifier]["rarity"],
                        "training_questions": number,
                        "protocol_eligible": identifier in eligible,
                        "reason": (
                            "当前真实单人协议不适用：" + excluded[identifier]["reason"]
                        )
                        if identifier in excluded
                        else reasons.get(identifier, fallback),
                    }
                )
        numbers = [counts["train"][identifier] for identifier in available]
        layer_stats["coverage"] = {
            "reference_available": len(
                reference["layers"][str(layer)]["usable_card_ids"]
            ),
            "checked_identities": len(available),
            "at_least_three": len(available) - len(low),
            "under_three": low,
            "protocol_eligible": len(eligible),
            "protocol_excluded": [
                {"card_id": i, "status": r["status"], "reason": r["reason"]}
                for i, r in sorted(excluded.items())
            ],
            "eligible_under_three": [r for r in low if r["protocol_eligible"]],
            "eligible_at_least_three": len(eligible)
            - sum(r["protocol_eligible"] for r in low),
            "acquisition_contradictions": acquisition_contradictions,
            "question_count_distribution": _distribution(numbers),
            "question_count_histogram": dict(sorted(Counter(numbers).items())),
            "per_card_training_questions": {
                i: counts["train"][i] for i in sorted(database)
            },
            "per_card_exam_questions": {i: counts["exam"][i] for i in sorted(database)},
        }
        _add_reference_coverage(
            layer_stats["coverage"],
            reference_ids,
            reference["layers"][str(layer)].get("unavailable_reasons"),
        )
        variation_counts = Counter(len(values) for values in variation_sets.values())
        layer_stats["numeric_groups"] = {
            "groups": len(variation_sets),
            "distinct_configurations_distribution": dict(
                sorted(variation_counts.items())
            ),
            "rows_missing_group_metadata": missing_variation,
            "groups_below_two": sum(len(v) < 2 for v in variation_sets.values()),
            "groups_above_three": sum(len(v) > 3 for v in variation_sets.values()),
        }
        layer_stats["mc_kinds"] = dict(mc_kinds)
        observed = layer_stats["splits"]["train"][
            "hand_rarity_slots" if layer == 2 else "primary_rarity_questions"
        ]
        layer_stats["rarity_balance"] = _rarity_balance(
            reference_ids - excluded.keys(),
            observed,
            "初始手牌槽" if layer == 2 else "被问主牌题数（真实手牌另报）",
        )
        layers[str(layer)] = layer_stats
        _save(output / "corpus_statistics.partial.json", {"layers": layers})
    return {
        "game_version": "v0.111.0",
        "preview_only": False,
        "token_scope": "本地Qwen3-4B完整聊天模板，含system/user/assistant和结束标记，不加下一次生成提示",
        "layers": layers,
        "reachability_summary": reachability.get("summary", {}),
        "combined_coverage": {
            "checked_identities": len(database),
            "at_least_three": sum(combined[i] >= 3 for i in database),
            "under_three": [
                {"card_id": i, "training_questions": combined[i]}
                for i in sorted(database)
                if combined[i] < 3
            ],
        },
    }


def _replay_task(row: Record) -> Record:
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = "1"
    module_name = {1: "full_pairs", 2: "full_turns", 3: "full_real", 4: "full_pairs"}[
        row["layer"]
    ]
    module = importlib.import_module(f"datagen.knowledge.combo.{module_name}")
    try:
        result = module.replay_record(row)
    except (
        ValueError,
        RuntimeError,
        AssertionError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
    ) as exc:
        return {
            "id": row["id"],
            "layer": row["layer"],
            "split": row["split"],
            "ok": False,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    return {"id": row["id"], "layer": row["layer"], "split": row["split"], **result}


def audit_sample(
    output: Path, *, count: int = 200, workers: int = 8, seed: int = 7616200
) -> Record:
    if count % 4:
        raise ValueError("分层抽查题数必须能被4整除")
    each = count // 4
    rng = random.Random(seed)
    selected = []
    for layer, prefix in PREFIXES.items():
        reservoir: list[Record] = []
        seen = 0
        for split in ("train", "exam"):
            for row in read_rows(output / f"{prefix}_{split}.jsonl"):
                seen += 1
                if len(reservoir) < each:
                    reservoir.append(row)
                else:
                    index = rng.randrange(seen)
                    if index < each:
                        reservoir[index] = row
        if seen < each:
            raise ValueError(f"第{layer}层不足{each}道抽查题")
        selected.extend(reservoir)
    started = time.monotonic()
    if workers == 1:
        results = list(map(_replay_task, selected))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as executor:
            results = list(executor.map(_replay_task, selected, chunksize=1))
    audit = {
        "method": f"固定种子分层蓄水池随机抽样，每层{each}题（该层训练与闭卷合并抽取），重新调用原生引擎",
        "seed": seed,
        "count": count,
        "matches": sum(r.get("ok") is True for r in results),
        "by_layer": {
            str(layer): {
                "count": sum(r["layer"] == layer for r in results),
                "matches": sum(
                    r["layer"] == layer and r.get("ok") is True for r in results
                ),
            }
            for layer in PREFIXES
        },
        "elapsed_seconds": time.monotonic() - started,
        "results": results,
    }
    _save(output / "audit_200.json", audit)
    return audit


def _quality_gates(summary: Record, leakage: Record, audit: Record) -> list[str]:
    failures = []
    for layer, info in summary["layers"].items():
        train, exam = info["splits"]["train"], info["splits"]["exam"]
        if exam["rows"] != 300:
            failures.append(f"第{layer}层闭卷为{exam['rows']}题，目标300")
        if layer in {"2", "3"}:
            if not 5940 <= train["rows"] <= 6060:
                failures.append(f"第{layer}层训练{train['rows']}题，偏离约6000")
            histogram = train["characters"]
            if (
                len(histogram) != 5
                or max(histogram.values()) - min(histogram.values()) > 1
            ):
                failures.append(f"第{layer}层五角色不均衡")
        if info["coverage"]["reference_eligible_under_three"]:
            failures.append(
                f"第{layer}层冻结适用清单中{len(info['coverage']['reference_eligible_under_three'])}张牌训练少于3题"
            )
        if info["coverage"]["additional_under_three"]:
            failures.append(
                f"第{layer}层额外观察身份中{len(info['coverage']['additional_under_three'])}张牌训练少于3题"
            )
        if info["coverage"]["acquisition_contradictions"]:
            failures.append(f"第{layer}层真实手牌与已核对获取链矛盾，需复核")
        if layer in {"2", "3"} and not info["rarity_balance"]["passed"]:
            failures.append(f"第{layer}层类别分布未达到可用身份比例配额")
        formats = train["formats"]
        formatted = sum(n for name, n in formats.items() if name != "natural")
        if train["rows"] and not 0.27 <= formatted / train["rows"] <= 0.33:
            failures.append(f"第{layer}层格式指令占比偏离约三成")
        if layer in {"1", "4"} and (
            info["numeric_groups"]["groups_below_two"]
            or info["numeric_groups"]["groups_above_three"]
            or info["numeric_groups"]["rows_missing_group_metadata"]
        ):
            failures.append(f"第{layer}层数值组未全部为2—3个配置")
    if (
        summary["layers"]["1"]["splits"]["train"]["rows"]
        != summary["layers"]["4"]["splits"]["train"]["rows"]
    ):
        failures.append("第1／4层训练条数不相等")
    grid = summary["layers"]["1"]["generation"].get("full_grid", {})
    if grid.get("attempted") != grid.get("expected") or grid.get("expected") != 1911809:
        failures.append("第1层完整网格遍历未完成")
    if summary["layers"]["1"]["generation"].get("groups_without_train_row", 0):
        failures.append("第1层仍有原命中组未产生训练题")
    if summary["combined_coverage"]["under_three"]:
        failures.append("四层合并仍有身份训练出现少于3题")
    if (
        leakage["hand_overlap_count"]
        or leakage["scene_overlap_count"]
        or leakage["real_seed_overlap"]
        or leakage["forbidden_real_seeds"]
    ):
        failures.append("训练／闭卷泄漏检查未通过")
    if audit["matches"] != audit["count"]:
        failures.append("原生引擎抽查未全部一致")
    return failures


def _balance_lines(summary: Record) -> list[str]:
    lines = [
        "",
        "### 类别比例配额",
        "",
        "层2按原生夹具完整初始手牌槽，层3按正常对局实际被问主牌计；后者的当前手牌槽分布另列，不改写真实手牌。目标按冻结准入中本协议适用身份的类别占比分配，逐类容差为max(3个计数,目标计数的2%)。",
        "",
        "| 层／类别 | 可用身份／该层适用身份 | 目标计数 | 实际计数 | 偏差 |",
        "|---|---|---:|---:|---:|",
    ]
    for layer in ("2", "3"):
        balance = summary["layers"][layer]["rarity_balance"]
        lines.append(
            f"| {layer}计数分母 | — | {balance['observed_denominator']} | {balance['observed_denominator']} | 口径：{balance['scope']} |"
        )
        for rarity, values in balance["details"].items():
            lines.append(
                f"| {layer}/{RARITY_LABELS[rarity]} | {values['available']}/{balance['available_denominator']}（分母为该层适用身份） | {values['expected']:.2f} | {values['actual']} | {values['difference']:+.2f} |"
            )
    return lines


def data_card(
    summary: Record, deduplication: Record, leakage: Record, audit: Record
) -> str:
    lines = [
        "# 组合机制全量数据卡",
        "",
        "包括四层训练与独立闭卷；第一／二／四层为显式原生夹具，第三层为正常对局。只使用v0.111.0原生执行，不含人工验收样例、GPU或LLM生成，候补不计正式条数；未测请求不作为零交互入训。真实层原生支持与正常单人可达范围分列，多人专用／已排除来源不伪造进入实战；4种仅选择身份计题意，不算手牌。",
        "",
        f"状态：{'本轮适用范围的质量门槛通过' if not summary['quality_failures'] else '生成／核对结果已记录，尚有未达门槛项'}。",
        "",
    ]
    if summary["quality_failures"]:
        lines += [f"- {item}" for item in summary["quality_failures"]] + [""]
    lines += [
        "## 条数、token与格式",
        "",
        "正式文件为`{pairs,turns,real,identify}_{train,exam}.jsonl`：只用train训练，exam保留闭卷；候补、来源映射、审计记录及缓存均不直接入训。",
        "",
        f"token口径：{summary['token_scope']}。answer保留引擎标签，response_answer与messages为实际格式目标；训练约三成有数字／字母／JSON指令，其余自然语言，闭卷固定JSON。",
        "",
        "| 层 | 训练题 | 闭卷题 | 训练token | 闭卷token | 格式指令训练题／该层训练题 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for layer, info in summary["layers"].items():
        train, exam = info["splits"]["train"], info["splits"]["exam"]
        formatted = sum(v for k, v in train["formats"].items() if k != "natural")
        lines.append(
            f"| {layer} | {train['rows']:,} | {exam['rows']:,} | {train['tokens']['total']:,} | {exam['tokens']['total']:,} | {formatted:,}/{train['rows']:,}（分母为本层训练题） |"
        )
    lines += [
        "",
        "## 角色、类别与数值组",
        "",
        "第一／四层同时包含机制执行量与合法性计数题；解释模式按原始answer_text统计，JSON变体不输出该段解释。类别同时报告完整初始手牌槽与问题主牌分布；真实局面的手牌保留原样，不以改牌凑比例。升级归同一身份；每张牌在一道题中无论占几槽均只计一次出现，不计整副牌组背景。",
        "",
        "| 层／划分 | 角色题数 | 数字／字母／JSON／自然题数 | 进阶题数 |",
        "|---|---|---|---|",
    ]
    for layer, info in summary["layers"].items():
        for split, data in info["splits"].items():
            lines.append(
                f"| {layer}/{split} | {data['characters']} | {data['formats']} | {data['ascensions']} |"
            )
    lines += [
        "",
        "| 类别 | 总身份 | 层1训练手牌槽 | 层2训练手牌槽 | 层3训练手牌槽 | 层4训练手牌槽 | 层1／2／3／4训练主牌题数 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for rarity, label in RARITY_LABELS.items():
        total = sum(c["rarity"] == rarity for c in catalog().values())
        slots = [
            summary["layers"][str(i)]["splits"]["train"]["hand_rarity_slots"].get(
                rarity, 0
            )
            for i in PREFIXES
        ]
        primary = [
            summary["layers"][str(i)]["splits"]["train"][
                "primary_rarity_questions"
            ].get(rarity, 0)
            for i in PREFIXES
        ]
        lines.append(
            f"| {label} | {total} | "
            + " | ".join(map(str, slots))
            + " | "
            + "／".join(map(str, primary))
            + " |"
        )
    for layer, info in summary["layers"].items():
        lines.append(
            f"\n第{layer}层数值组：{info['numeric_groups']}；选项类型：{info['mc_kinds']}。训练题型：{info['splits']['train']['question_types']}；测量模式：{info['splits']['train']['measurement_modes']}；独立来源数：{info['splits']['train']['source_counts']}；解释模式：{info['splits']['train']['explanation_modes']}。"
        )
    lines += [
        "",
        "## 每牌训练出现次数",
        "",
        "| 层 | 原生基准／全部检查身份 | 冻结适用≥3题／适用身份 | 额外观察≥3题／观察身份 | 出现次数min／中位数／P95／max |",
        "|---|---:|---:|---|---|",
    ]
    for layer, info in summary["layers"].items():
        coverage = info["coverage"]
        dist = coverage["question_count_distribution"]
        extra = (
            f"{coverage['additional_at_least_three']}/{len(coverage['additional_observed_ids'])}"
            if coverage["additional_observed_ids"]
            else "无额外观察"
        )
        lines.append(
            f"| {layer} | {coverage['reference_available']}／{coverage['checked_identities']} | {coverage['reference_eligible_at_least_three']}/{coverage['reference_protocol_eligible']} | {extra} | {dist['min']}／{dist['median']}／{dist['p95']}／{dist['max']} |"
        )
    lines += [
        "",
        "冻结适用身份作为配额分母；额外实际出现身份另列覆盖，不反向改变配额基准。",
        "",
        "### 少于3题的牌与原因",
        "",
        "| 层 | 牌名／身份 | 类别 | 训练题数 | 原因 |",
        "|---|---|---|---:|---|",
    ]
    any_low = False
    for layer, info in summary["layers"].items():
        for item in info["coverage"]["under_three"]:
            any_low = True
            lines.append(
                f"| {layer} | {item['name']} / {item['card_id']}（{item['availability_scope']}） | {RARITY_LABELS[item['rarity']]} | {item['training_questions']} | {item['reason']} |"
            )
    if not any_low:
        lines.append("| — | 无 | — | — | 全部检查身份均至少出现3题 |")
    lines += _balance_lines(summary)
    lines += [
        "",
        f"四层合并出现至少3题：{summary['combined_coverage']['at_least_three']}/{summary['combined_coverage']['checked_identities']}（分母为全595身份）。完整逐牌次数与精细直方图见summary.json。",
        "",
        f"第1层完整网格与去重记录：{summary['layers']['1']['generation']}。",
        f"第1／4层共用{summary['layers']['1']['numeric_groups']['groups_below_two']}组仅有1个已证相关数值配置；其余尝试因未知牌序、随机分支或未证明平台依赖等未纳入，原命中均保留。逐组尝试及原因见pairs_numeric_deficits.jsonl。",
    ]
    lines += [
        "",
        "## 去重与闭卷隔离",
        "",
        f"删除同层同划分重复题面{deduplication['removed_duplicates']}条，删除人工验收题面{deduplication['removed_preview_questions']}条；标签冲突{len(deduplication['label_conflicts'])}条。",
        f"四层合并训练／闭卷手牌交集{leakage['hand_overlap_count']}，局面交集{leakage['scene_overlap_count']}；手牌去升级、保留数量、不计顺序和角色。",
        f"真实层训练种子{len(leakage['real_train_seeds'])}个，闭卷种子{len(leakage['real_exam_seeds'])}个，种子交集{len(leakage['real_seed_overlap'])}个，使用0—19或人工预览种子{len(leakage['forbidden_real_seeds'])}题。",
        "",
        "## 原生引擎独立抽查",
        "",
        f"{audit['method']}，一致{audit['matches']}/{audit['count']}（分母为随机重执行的{audit['count']}题）；逐题结果见audit_200.json。",
        "",
    ]
    return "\n".join(lines)


def preview_fragment(summary: Record, audit: Record) -> str:
    lines = [
        FULL_START,
        "## 全量生成统计",
        "",
        "| 层 | 训练题 | 闭卷题 | 训练＋闭卷token | ≥3题／冻结适用身份 |",
        "|---|---:|---:|---:|---|",
    ]
    for layer, info in summary["layers"].items():
        train, exam = info["splits"]["train"], info["splits"]["exam"]
        coverage = info["coverage"]
        lines.append(
            f"| {layer} | {train['rows']:,} | {exam['rows']:,} | {train['tokens']['total'] + exam['tokens']['total']:,} | {coverage['reference_eligible_at_least_three']}/{coverage['reference_protocol_eligible']}（分母为该层冻结适用身份） |"
        )
    lines += [
        "",
        f"引擎分层随机重执行一致{audit['matches']}/{audit['count']}（分母为抽查题）；完整聊天模板token、类别／角色、数值组、去重和低频牌原因见`data/knowledge/v0/full_combo/DATA_CARD.md`。",
        f"真实层原生基准{summary['layers']['3']['coverage']['reference_available']}身份，其中{len(summary['layers']['3']['coverage']['protocol_excluded'])}身份受单人／排除来源约束不适用；选择屏身份按题意计，不算手牌。",
        f"适用范围的质量门槛：{'全部通过' if not summary['quality_failures'] else '尚有未达项，见数据卡'}。",
        FULL_END,
    ]
    return "\n".join(lines) + "\n"


def append_preview(report_path: Path, fragment: str) -> None:
    text = report_path.read_text(encoding="utf-8")
    if FULL_START in text:
        text = text.split(FULL_START, 1)[0]
    report_path.write_text(text.rstrip() + "\n\n" + fragment, encoding="utf-8")


def finalize(
    output: Path, report_path: Path, *, audit_workers: int = 8, audit_count: int = 200
) -> Record:
    started = time.monotonic()
    deduplication = prepare_dataset(output)
    leakage = leakage_report(output)
    if (
        leakage["hand_overlap_count"]
        or leakage["scene_overlap_count"]
        or leakage["real_seed_overlap"]
        or leakage["forbidden_real_seeds"]
    ):
        raise ValueError(
            "训练／闭卷隔离失败，详情见leakage.json；先替换冲突闭卷，再完成数据卡"
        )
    summary = corpus_statistics(output)
    audit = audit_sample(output, count=audit_count, workers=audit_workers)
    summary["quality_failures"] = _quality_gates(summary, leakage, audit)
    summary["deduplication"] = deduplication
    summary["leakage"] = leakage
    summary["audit"] = {k: v for k, v in audit.items() if k != "results"}
    summary["elapsed_seconds"] = time.monotonic() - started
    _save(output / "summary.json", summary)
    (output / "DATA_CARD.md").write_text(
        data_card(summary, deduplication, leakage, audit), encoding="utf-8"
    )
    fragment = preview_fragment(summary, audit)
    (output / "statistics_preview.md").write_text(fragment, encoding="utf-8")
    append_preview(report_path, fragment)
    _save(
        output / "finalize_progress.json",
        {"stage": "finished", "quality_failures": summary["quality_failures"]},
    )
    return {
        "output": str(output),
        "layers": {
            layer: {split: d["rows"] for split, d in info["splits"].items()}
            for layer, info in summary["layers"].items()
        },
        "audit_matches": audit["matches"],
        "audit_count": audit["count"],
        "quality_failures": summary["quality_failures"],
    }
