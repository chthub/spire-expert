"""离线统计及不超过200行的样例页；方法与复现命令放在同目录README。"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from datagen.knowledge.combo import SYSTEM
from datagen.knowledge.combo.pool_stats import (
    SPECIAL_PREVIEW_RARITIES,
    availability_sets,
    rarity_statistics,
    rarity_table,
    sample_card_ids,
)

ROOT = Path(__file__).resolve().parents[3]
LAYERS = {
    1: ("pairs", "两两相互作用"),
    2: ("turns", "整回合出牌"),
    3: ("real", "实战局面"),
    4: ("identify", "协同／互斥辨识"),
}
Record = dict[str, Any]
ROLE_NAMES = {
    "Ironclad": "铁甲战士",
    "Silent": "静默猎手",
    "Defect": "故障机器人",
    "Necrobinder": "亡灵契约师",
    "Regent": "储君",
}


def canonical_card_id(identifier: str) -> str:
    return identifier.split("+", 1)[0].removesuffix("_CARD")


def coverage_statistics(rows: list[Record]) -> Record:
    """统计题意实体及其生效子集；不计展示库存或MC零干扰项。"""
    result = {}
    for layer in LAYERS:
        selected = [r for r in rows if r["layer"] == layer]
        cards = {
            canonical_card_id(c)
            for r in selected
            for c in r["metadata"].get("card_ids", [])
        }
        relics = {c for r in selected for c in r["metadata"].get("relic_ids", [])}
        active = {
            c
            for r in selected
            for c in r["metadata"].get(
                "active_relic_ids",
                [
                    s["entity_id"]
                    for s in r["metadata"].get("influence_sources", [])
                    if s.get("kind") == "relic" and s.get("entity_id")
                ],
            )
        }
        result[str(layer)] = {
            "questions": len(selected),
            "characters": dict(
                Counter(r["metadata"].get("character", "未登记") for r in selected)
            ),
            "card_ids": sorted(cards),
            "distinct_cards": len(cards),
            "relic_ids": sorted(relics),
            "distinct_relics": len(relics),
            "active_relic_ids": sorted(active),
            "distinct_active_relics": len(active),
            "multiple_sources": sum(
                r["metadata"].get("source_count", 0) >= 2 for r in selected
            ),
        }
    return result


def support_statistics(
    report: Record,
    catalog: dict[str, Record] | None = None,
    availability: Record | None = None,
) -> Record:
    """以逐请求实际执行记录汇总身份覆盖；同身份两形态失败只计一次主因。"""
    variants = report["variants"]
    supported = {r["card_id"] for r in variants if r["supported"]}
    executed_rows = [
        r
        for r in variants
        if r["supported"] and r.get("role", "playable") == "playable"
    ]
    executed = {r["card_id"] for r in executed_rows}
    identities = {r["card_id"] for r in variants}
    if (
        len(identities) != report["identities"]
        or len(variants) != report["variant_requests"]
    ):
        raise ValueError("第二层准入审计的身份或请求分母不一致")
    for row in variants:
        if (
            row["supported"]
            and row["upgraded_request"]
            and not row["native_card"]["upgraded"]
        ):
            raise ValueError(f"升级请求静默退为基础牌：{row['card_id']}")
    failures: dict[str, list[str]] = {}
    for row in variants:
        if row["card_id"] not in supported:
            failures.setdefault(row["card_id"], []).append(
                str(row.get("reason") or "其他未覆盖操作")
            )
    reasons: Counter[str] = Counter()
    for values in failures.values():
        text = " ".join(values)
        if "missing_production_source" in text:
            reason = "未找到生产实现"
        elif "unknown card id" in text:
            reason = "绑定不支持"
        elif "random_production_branch" in text or "runtime_randomness" in text:
            reason = "随机效果未展开"
        elif "not_playable" in text:
            reason = "出牌前提未满足或不可打出"
        elif "牌字段" in text or "card_fields" in text:
            reason = "实例往返未等价"
        else:
            reason = "操作边界未覆盖"
        reasons[reason] += 1
    result: Record = {
        "identities": len(identities),
        "variant_requests": len(variants),
        "supported_identities": len(supported),
        "supported_variant_requests": sum(bool(r["supported"]) for r in variants),
        "executed_identities": len(executed),
        "executed_variant_requests": len(executed_rows),
        "inert_only_identities": len(supported - executed),
        "unsupported_identities": len(failures),
        "unsupported_identity_reasons": dict(reasons),
        "scope": "至少一种原生形态通过出牌或占位审计；执行与占位分别统计，组合仍逐动作复核",
    }
    if catalog is not None:
        if not identities <= catalog.keys():
            raise ValueError("准入报告存在数据库未登记身份")
        result["candidate_identities"] = len(identities)
        if availability is not None:
            usable, unavailable, inert = availability_sets(availability, catalog)
            result["initial_hand"] = {
                "identities": len(identities),
                "usable_identities": len(usable),
                "inert_identities": len(inert),
                "unavailable_identities": len(unavailable),
                "unavailable_reasons": dict(Counter(unavailable.values())),
                "scope": "全部身份均为候选，按所属角色或通用准入，包含已验证占位",
            }
    return result


def load_rows(output_dir: Path) -> list[Record]:
    rows = []
    for prefix, _ in LAYERS.values():
        for split in ("train", "exam"):
            path = output_dir / f"{prefix}_{split}.jsonl"
            rows.extend(
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            )
    return rows


def _check_recorded_hands(value: Any) -> None:
    if isinstance(value, dict):
        if {"hand", "draw_pile", "discard_pile"} <= value.keys() and len(
            value["hand"]
        ) > 10:
            raise ValueError("记录中的引擎手牌超过10张")
        for key, item in value.items():
            if (
                key in {"initial_hand_size", "hand_size_before", "hand_size_after"}
                and isinstance(item, int)
                and item > 10
            ):
                raise ValueError("记录中的引擎手牌超过10张")
            _check_recorded_hands(item)
    elif isinstance(value, list):
        for item in value:
            _check_recorded_hands(item)


def validate_rows(rows: list[Record]) -> None:
    """验证公共接口；引擎重放由三个生成模块的专属测试负责。"""
    counts = Counter((row["layer"], row["split"]) for row in rows)
    for layer in LAYERS:
        if not 10 <= counts[layer, "train"] <= 20 or counts[layer, "exam"] != 10:
            raise ValueError(
                f"层{layer}数量不符：{counts[layer, 'train']}/{counts[layer, 'exam']}"
            )
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("组合题 id 重复")
    training = {r["question"] for r in rows if r["split"] == "train"}
    if training.intersection(r["question"] for r in rows if r["split"] == "exam"):
        raise ValueError("训练与闭卷题面重复")
    for row in rows:
        if not isinstance(row["answer"], dict) or not row["answer_text"].strip():
            raise ValueError(f"缺少固定JSON或中文解答：{row['id']}")
        visible = (row["question"] + row["answer_text"]).replace("JSON", "")
        if any(
            word not in {"max", "min", "floor", "ceil"}
            for word in re.findall(r"[A-Za-z_]{3,}", visible)
        ):
            raise ValueError(
                f"题面或自然语言答案出现内部标识或未本地化文本：{row['id']}"
            )
        if any(phrase in visible for phrase in ("非最终预览", "完成一次公开选牌")):
            raise ValueError(f"题面保留了应删除的附注或无信息历史：{row['id']}")
        if re.search(r"[＋+](?:活力|敏捷|力量|集中)0(?![\d.])", row["answer_text"]):
            raise ValueError(f"算式保留零加成项：{row['id']}")
        if re.search(r"(?<!\d)1击共", row["answer_text"]):
            raise ValueError(f"单段算式冗余乘一：{row['id']}")
        if row["layer"] in {1, 4} and any(
            phrase in row["question"] for phrase in ("目标牌未升级", "升级后的")
        ):
            raise ValueError(f"两两题升级应直接写在牌名上：{row['id']}")
        messages = row["messages"]
        if [m["role"] for m in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"messages 角色错误：{row['id']}")
        if not messages[0]["content"].startswith(SYSTEM):
            raise ValueError(f"系统提示不统一：{row['id']}")
        if messages[1]["content"] != row["question"]:
            raise ValueError(f"question 与输入不同：{row['id']}")
        if row["split"] == "exam":
            if json.loads(messages[2]["content"]) != row["answer"]:
                raise ValueError(f"闭卷答案不一致：{row['id']}")
        elif messages[2]["content"] != row["answer_text"]:
            raise ValueError(f"训练回答不一致：{row['id']}")
        meta = row["metadata"]
        if (
            meta.get("game_version") != "v0.111.0"
            or meta.get("preview_only") is not True
        ):
            raise ValueError(f"版本或人工验收标记错误：{row['id']}")
    _check_recorded_hands(rows)
    json.dumps(rows, ensure_ascii=False, allow_nan=False)


def distribution(values: list[int]) -> Record:
    if not values:
        raise ValueError("token统计输入为空")
    ordered = sorted(values)
    return {
        "count": len(values),
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "max": ordered[-1],
        "total": sum(values),
    }


def token_statistics(rows: list[Record], tokenizer_path: Path) -> Record:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    result = {}
    for layer, (_, label) in LAYERS.items():
        for split in ("train", "exam"):
            selected = [r for r in rows if r["layer"] == layer and r["split"] == split]
            values = [
                sum(
                    len(tokenizer.encode(m["content"], add_special_tokens=False).ids)
                    for m in r["messages"]
                )
                for r in selected
            ]
            result[f"{layer}.{split}"] = {
                "label": label,
                "split": split,
                **distribution(values),
            }
    return result


def select_examples(
    rows: list[Record], layer: int, catalog: dict[str, Record] | None = None
) -> list[Record]:
    """每层三道训练和一道闭卷；优先显示本轮新增的机制与题型。"""
    candidates = [r for r in rows if r["layer"] == layer]
    selected: list[Record] = []

    def take(
        split: str, field: str, values: str | tuple[str, ...], character: str
    ) -> None:
        pool = [r for r in candidates if r["split"] == split and r not in selected]
        wanted = {values} if isinstance(values, str) else set(values)
        preferred = [
            r
            for r in pool
            if (
                r["metadata"].get("fixture", {}).get("kind")
                if field == "kind"
                else r["metadata"].get(field)
            )
            in wanted
        ]
        pool = preferred or pool
        role = [r for r in pool if r["metadata"].get("character") == character]
        pool = role or pool
        if not pool:
            raise ValueError(f"层{layer}不足四个独立例子")
        selected.append(
            max(
                pool,
                key=lambda r: (
                    r["metadata"].get("source_count", 0) >= 2,
                    len(r["metadata"].get("card_ids", [])),
                ),
            )
        )

    if layer == 1:
        take("train", "kind", "card_card", "Ironclad")
        take("train", "kind", "card_status", "Necrobinder")
        take("train", "kind", "relic_relic", "Silent")
        take("exam", "kind", "card_relic", "Regent")
    elif layer == 4:
        take("train", "kind", "card_card", "Silent")
        take("train", "kind", "relic_relic", "Regent")
        take("train", "kind", "card_status", "Necrobinder")
        take("exam", "kind", "card_relic", "Ironclad")
    elif layer == 2:
        take("train", "task", "maximum_damage", "Regent")
        take("train", "task", "constrained_maximum_damage", "Silent")
        take("train", "task", "maximum_damage", "Defect")
        take("exam", "task", "constrained_maximum_damage", "Necrobinder")
    else:
        turns = ("turn_maximum_damage", "turn_constrained_maximum_damage")
        take("train", "question_type", turns, "Regent")
        take(
            "train",
            "question_type",
            ("single", "sequence", "counterfactual"),
            "Necrobinder",
        )
        take("train", "question_type", ("inactive_relics", "conflict"), "Silent")
        take("exam", "question_type", turns + ("influence", "counterfactual"), "Defect")
        early = [
            r
            for r in candidates
            if r["metadata"].get("scale_exception") == "early_quest"
        ]
        if early:
            example = max(
                early,
                key=lambda r: (
                    r["split"] == "train",
                    r["metadata"].get("source_count", 0),
                ),
            )
            if example not in selected:
                index = 1 if example["split"] == "train" else 3
                selected[index] = example
    if catalog is not None:
        preview_rarities = SPECIAL_PREVIEW_RARITIES
        newer_categories = preview_rarities - {"Ancient"}
        if any(
            catalog[i]["rarity"] in newer_categories
            for row in candidates
            for i in sample_card_ids(row, catalog)
        ):
            preview_rarities = newer_categories

        def special(row: Record) -> bool:
            return any(
                catalog[i]["rarity"] in preview_rarities
                for i in sample_card_ids(row, catalog)
            )

        if not any(special(row) for row in selected):
            replacements = [
                (index, row)
                for index, previous in enumerate(selected)
                for row in candidates
                if row not in selected
                and not previous["metadata"].get("scale_exception")
                and row["split"] == previous["split"]
                and special(row)
            ]
            if not replacements:
                raise ValueError(f"第{layer}层缺少含先古／事件／诅咒／状态牌的完整例子")
            index, replacement = max(
                replacements,
                key=lambda pair: (
                    pair[1]["metadata"].get("fixture", {}).get("kind")
                    == selected[pair[0]]["metadata"].get("fixture", {}).get("kind"),
                    pair[1]["metadata"].get("source_count", 0) >= 2,
                    len(sample_card_ids(pair[1], catalog)),
                ),
            )
            selected[index] = replacement
    return selected


def render_preview(
    rows: list[Record], stats: Record, catalog: dict[str, Record] | None = None
) -> tuple[str, list[str]]:
    """汇总、类别统计与16个问答；不改写或裁切任何题面和回答。"""
    counts = Counter((r["layer"], r["split"]) for r in rows)
    coverage = coverage_statistics(rows)
    table = [
        "| 项目 | 统计 | 角色分布 | 题意卡牌／题意遗物 | ≥2来源题数（该层全部题为分母） |",
        "|---|---|---|---|---|",
    ]
    for layer, (_, label) in LAYERS.items():
        train, exam = (
            stats["tokens"][f"{layer}.train"],
            stats["tokens"][f"{layer}.exam"],
        )
        extra = ""
        if layer in {1, 4}:
            negatives = {
                split: sum(
                    bool(r["metadata"].get("negative_or_waste"))
                    for r in rows
                    if r["layer"] == layer and r["split"] == split
                )
                for split in ("train", "exam")
            }
            extra = f"；负面/浪费：训练{negatives['train']}/{counts[layer, 'train']}，闭卷{negatives['exam']}/{counts[layer, 'exam']}（分母为各划分全部题）"
        elif layer == 2:
            maxima = {
                split: sum(
                    r["metadata"].get("task")
                    in {"maximum_damage", "constrained_maximum_damage"}
                    for r in rows
                    if r["layer"] == layer and r["split"] == split
                )
                for split in ("train", "exam")
            }
            extra = f"；每题5张手牌，最大伤害类训练{maxima['train']}/{counts[layer, 'train']}、闭卷{maxima['exam']}/{counts[layer, 'exam']}（分母为各划分全部题）"
        elif layer == 3:
            early = [
                r
                for r in rows
                if r["layer"] == 3
                and r["metadata"].get("scale_exception") == "early_quest"
            ]
            if early:
                scales = "、".join(
                    f"{r['metadata']['deck_size']}张牌/{r['metadata']['relic_count']}件遗物"
                    for r in early
                )
                extra = f"；早期任务牌{len(early)}题（{scales}），其余{len([r for r in rows if r['layer'] == 3]) - len(early)}题保持原规模"
        current = coverage[str(layer)]
        characters = "、".join(
            f"{ROLE_NAMES.get(role, role)}{n}"
            for role, n in current["characters"].items()
        )
        table.append(
            f"| 第{layer}层：{label} | 训练{counts[layer, 'train']}题，闭卷{counts[layer, 'exam']}题；正文token中位数/P95：训练{train['median']:g}/{train['p95']}，闭卷{exam['median']:g}/{exam['p95']}{extra} | {characters} | 卡牌{current['distinct_cards']}，遗物{current['distinct_relics']}（其中生效{current['distinct_active_relics']}） | {current['multiple_sources']}/{current['questions']} |"
        )
    screen = stats["pairs"]
    full = screen["full_estimate"]
    table += [
        f"| 本轮抽样＋定向筛查命中率 | {screen['hits']:,}/{screen['screened']:,}（分母为成功四格夹具，{screen['hits'] / screen['screened']:.2%}）；实际尝试{screen['attempted']:,}次，耗时{screen['screening_wall_seconds']:.2f}秒 | — | — | — |",
        f"| 全量规模与估时 | 595张牌的基础/升级请求形态、A0：{full['total_attempts']:,}个四格夹具，按本轮尝试均值外推约{full['estimated_cpu_seconds'] / 60:.1f}分钟单CPU；本轮只抽样、未跑全量 | — | — | — |",
        "| 当前筛查未穷尽 | 三项以上因果组合、低血量/击杀/长期计数的全部触发条件，以及未知牌序和未展开随机分支 | — | — | — |",
        "| 样例用途 | 四层人工验收预览，未纳入正式训练；遗物只计参与题意者（含无效辨识正确项），并另列生效数；不以库存或零干扰项充数 | — | — | — |",
    ]
    if "turns_support" in stats:
        support = stats["turns_support"]
        reasons = "、".join(
            f"{name}{count}张"
            for name, count in support["unsupported_identity_reasons"].items()
        )
        table.append(
            f"| 第2层单卡审计准入 | {support['supported_identities']}/{support['identities']}张准入（分母为595身份；主动执行{support['executed_identities']}张，仅占位{support['inert_only_identities']}张）；{support['supported_variant_requests']}/{support['variant_requests']}基础/升级请求准入；未准入{support['unsupported_identities']}张：{reasons} | — | — | — |"
        )
        if initial := support.get("initial_hand"):
            reasons = "、".join(
                f"{name}{count}张"
                for name, count in initial["unavailable_reasons"].items()
            )
            table.append(
                f"| 第2层初始手牌准入 | 全部{initial['identities']}张为候选，{initial['usable_identities']}张可用（含{initial['inert_identities']}张本审计仅验证占位）；不可用{initial['unavailable_identities']}张：{reasons or '无'} | — | — | — |"
            )
    parts = ["# 机制知识组合题样例 v0", "", "\n".join(table), ""]
    if "rarities" in stats:
        parts += [
            "类别按身份去重、升级合并；可用按本层已验证的执行、合法性或占位能力计，具体组合另核；样例只计当前手牌和题意卡，不计整副牌组背景。",
            rarity_table(stats["rarities"]),
            "",
        ]
    selected_ids = []
    for layer, (_, label) in LAYERS.items():
        parts += [f"## 第{layer}层：{label}", ""]
        for i, row in enumerate(select_examples(rows, layer, catalog), 1):
            selected_ids.append(row["id"])
            split = "训练" if row["split"] == "train" else "闭卷"
            parts += [
                f"### {i}（{split}）",
                f"**问**：{row['question']}",
                f"**答**：{row['messages'][2]['content']}",
                "",
            ]
    text = "\n".join(parts)
    if len(text.splitlines()) > 200:
        raise ValueError(
            f"样例页超过200行：{len(text.splitlines())}行；请精简源题面，不裁切原文"
        )
    return text, selected_ids


def build_report(output_dir: Path, report_path: Path) -> Record:
    rows = load_rows(output_dir)
    validate_rows(rows)
    tokens = token_statistics(
        rows, ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"
    )
    stats: Record = {
        "game_version": "v0.111.0",
        "preview_only": True,
        "tokens": tokens,
        "coverage": coverage_statistics(rows),
    }
    for name in ("pairs", "turns", "real"):
        stats[name] = json.loads((output_dir / f"{name}_stats.json").read_text())
    catalog = {
        r["id"]: r
        for r in json.loads((ROOT / "gamedb/v0.111.0/cards.json").read_text())
    }
    availability = {
        "1": stats["pairs"]["availability"],
        "2": stats["turns"]["availability"],
        "3": stats["real"]["availability"],
        "4": stats["pairs"]["availability"],
    }
    stats["rarities"] = rarity_statistics(rows, catalog, availability)
    stats["turns_support"] = support_statistics(
        json.loads((output_dir / "turns_support.json").read_text()),
        catalog,
        availability["2"],
    )
    text, selected = render_preview(rows, stats, catalog)
    full_fragment = ROOT / "data/knowledge/v0/full_combo/statistics_preview.md"
    if full_fragment.exists():
        text = text.rstrip() + "\n\n" + full_fragment.read_text(encoding="utf-8")
        if len(text.splitlines()) > 200:
            raise ValueError("样例与全量统计合计超过200行；不裁切原文")
    stats["preview_ids"] = selected
    stats["preview_lines"] = len(text.splitlines())
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    (output_dir / "summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return {
        "rows": len(rows),
        "report": str(report_path),
        "lines": len(text.splitlines()),
        "tokens_total": sum(v["total"] for v in tokens.values()),
    }
