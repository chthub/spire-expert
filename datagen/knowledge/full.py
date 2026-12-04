"""第一批原生游戏基础知识全量；独立于机制讲解、结构知识与训练器。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from datagen.knowledge import GAME_VERSION
from datagen.knowledge import terminology as T
from datagen.knowledge.generate import (
    json_text,
    token_counter,
    training_text,
    write_jsonl,
)
from datagen.knowledge.prose import CHARACTERS, RARITIES, TYPES

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/knowledge/v0/full"
TOKENIZER = ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"
Record = dict[str, Any]
LABELS = {"cards": "卡牌", "relics": "遗物", "potions": "药水", "monsters": "敌人"}
CONFIGS = {
    "qa_only": ("qa",),
    "qa_entity_code": ("qa", "entity_documents"),
    "qa_entity_engine_code": ("qa", "entity_documents", "engine_documents"),
}
KEYWORDS = {k: T.official_name(k.upper(), "keyword") or k for k in ("unplayable", "ethereal", "exhaust", "retain", "innate")}


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def _facts(entity: Record, variant: str = "base") -> Record:
    return {
        f["key"]: f["value"]
        for f in entity["facts"]
        if f.get("variant") == variant and f.get("verified", True)
    }


def description(entity: Record, lang: str = "zhs", variant: str = "base") -> str:
    value = entity.get("descriptions", {}).get(lang, "")
    if isinstance(value, dict):
        value = value.get(variant, "")
    return str(value).strip() if value is not None else ""


def _label(value: Any, mapping: dict[str, str]) -> str:
    return mapping.get(str(value).lower(), "")


def _cost(entity: Record, values: Record) -> str:
    flags = {str(v).lower() for v in values.get("flags", [])}
    if (
        entity["id"] == "DOWSING"
        or "unplayable" in flags
        or values.get("unplayable")
        or values.get("is_playable") is False
    ):
        return "不能主动打出"
    if entity.get("is_x_cost") is True or values.get("is_x_cost") is True:
        return "X点能量"
    value = values.get("base_cost")
    return f"{value}点能量" if type(value) is int and value >= 0 else ""


def entity_document(entity: Record, segments: list[Record]) -> Record:
    """保持预览的双语介绍＋版本化实体源码形态，不把证据元数据拼进正文。"""
    if not segments:
        raise ValueError(f"实体没有生产源码：{entity['category']}/{entity['id']}")
    category = entity["category"]
    parts = [f"# {entity['name_zh']}（{entity['name_en']}）"]
    role = _label(entity.get("character", "shared"), CHARACTERS)
    kind = (
        entity.get("display_kind", "")
        if category == "monsters"
        else _label(entity.get("type"), {**TYPES, "quest": "任务牌"})
    )
    rarity = _label(entity.get("rarity"), RARITIES)
    heading = (
        "生物"
        if category == "monsters" and kind in {"伙伴", "生物"}
        else LABELS[category]
    )
    parts.append(
        " · ".join(
            v
            for v in [heading, role if category != "monsters" else "", kind, rarity]
            if v
        )
    )
    if category == "cards":
        base = _facts(entity)
        if cost := _cost(entity, base):
            parts.append("费用：" + cost)
        if base.get("star_cost", 0) > 0:
            parts.append(f"星星费用：{base['star_cost']}颗星星")
        effect = description(entity)
        if effect:
            parts.append("效果：" + effect)
        flags = [
            KEYWORDS[str(f).lower()]
            for f in base.get("flags", [])
            if str(f).lower() in KEYWORDS
        ]
        if flags:
            parts.append("关键词：" + "、".join(flags))
        can_upgrade = entity.get(
            "can_upgrade",
            str(entity.get("type", "")).lower() in {"attack", "skill", "power"},
        )
        if can_upgrade:
            upgraded = description(entity, variant="upgraded")
            if upgraded:
                parts.append("升级效果：" + upgraded)
            after = _facts(entity, "upgraded")
            if cost := _cost(entity, after):
                parts.append("升级费用：" + cost)
            if after.get("star_cost", 0) > 0 or base.get("star_cost", 0) > 0:
                parts.append(f"升级星星费用：{after.get('star_cost', 0)}颗星星")
        else:
            parts.append("不能升级。")
        for variant in ("base", "upgraded") if can_upgrade else ("base",):
            if text := description(entity, "eng", variant):
                parts.append(
                    ("English: " if variant == "base" else "Upgraded: ") + text
                )
    elif category == "monsters":
        grouped: dict[int, dict[str, Any]] = {}
        for fact in entity["facts"]:
            if "ascension" in fact and fact["key"] in {
                "hp_min",
                "hp_max",
                "hp_range",
                "hp_values",
                "initial_block",
            }:
                grouped.setdefault(fact["ascension"], {})[fact["key"]] = fact["value"]
        ranges = []
        for ascension, values in sorted(grouped.items()):
            lo, hi = values.get("hp_min"), values.get("hp_max")
            if "hp_range" in values:
                lo, hi = values["hp_range"]
            if lo is None or hi is None:
                raise ValueError(f"敌人生命区间不完整：{entity['id']}/A{ascension}")
            hp = (
                "、".join(map(str, values["hp_values"]))
                if "hp_values" in values
                else f"{lo}—{hi}"
            )
            block = (
                f"出生格挡{values['initial_block']}点。"
                if "initial_block" in values
                else ""
            )
            ranges.append(f"进阶{ascension}：初始生命{hp}点。" + block)
        if ranges:
            parts.extend(ranges)
        elif text := description(entity):
            parts.append(text)
        if text := description(entity, "eng"):
            parts.append("English: " + text)
    else:
        if text := description(entity):
            parts.append("效果：" + text)
        if text := description(entity, "eng"):
            parts.append("English: " + text)
    parts.append("实现（v0.111.0）：")
    for segment in segments:
        short = segment["path"].removeprefix("third_party/spire-mentor/sts2-rs/crates/")
        parts.extend([short, "```rust\n" + segment["code"] + "\n```"])
    return {
        "id": f"entity/{category}/{entity['id']}",
        "sample_type": "entity_document",
        "loss_mode": "full_text",
        "text": "\n".join(parts),
        "metadata": {
            "category": category,
            "entity_id": entity["id"],
            "character": entity.get("character", "shared"),
            "game_version": GAME_VERSION,
            "template_split": "train",
            "preview_only": False,
            "training_eligible": True,
            "sources": segments,
            "answer_sources": [f["source"] for f in entity["facts"]],
        },
    }


def deduplicate(rows: list[Record], kind: str) -> tuple[list[Record], Record]:
    retained, seen, prompts = [], {}, {}
    for row in rows:
        if kind == "qa":
            answer = row["completion"][0]["content"]
            prompt = json_text(row["prompt"])
            if prompt in prompts and prompts[prompt] != answer:
                raise ValueError(f"同题不同答案：{row['id']}")
            prompts[prompt] = answer
            payload = json_text([row["prompt"], row["completion"]])
        elif kind == "exam":
            payload = json_text(
                [row["question"], row.get("choices", {}), row["answer"]]
            )
        else:
            payload = row["text"]
        canonical = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", payload)).strip()
        if canonical not in seen:
            seen[canonical] = row["id"]
            retained.append(row)
    return retained, {
        "input_rows": len(rows),
        "output_rows": len(retained),
        "removed": len(rows) - len(retained),
        "method": "NFKC及空白规范化后的完整正文等价；不删数字、否定或条件，不作语义近似去重",
    }


def validate_schema(groups: dict[str, list[Record]]) -> None:
    ids = set()
    for kind in ("qa", "entity_documents", "engine_documents"):
        if not groups[kind]:
            raise ValueError(f"训练文件没有样本：{kind}")
        for row in groups[kind]:
            if row["id"] in ids:
                raise ValueError(f"训练样本ID重复：{row['id']}")
            ids.add(row["id"])
            if row["metadata"]["game_version"] != GAME_VERSION:
                raise ValueError("版本不一致")
            if kind == "qa":
                assert (
                    row["sample_type"] == "qa" and row["loss_mode"] == "completion_only"
                )
                assert [m["role"] for m in row["prompt"]] == ["system", "user"]
                assert (
                    len(row["completion"]) == 1
                    and row["completion"][0]["role"] == "assistant"
                )
                assert "text" not in row
            else:
                assert row["sample_type"] == (
                    "entity_document"
                    if kind == "entity_documents"
                    else "engine_document"
                )
                assert row["loss_mode"] == "full_text" and row["text"].strip()
                assert "prompt" not in row and "completion" not in row
    overlap = {row["prompt"][-1]["content"] for row in groups["qa"]} & {
        row["question"] for row in groups["exam"]
    }
    if overlap:
        raise ValueError(f"训练/闭卷题面重合：{len(overlap)}")
    for row in groups["exam"]:
        row.setdefault("metadata", {}).update(
            game_version=GAME_VERSION, template_split="exam", training_eligible=False
        )
        if "choices" in row:
            assert (
                set(row["choices"]) == set("ABCD")
                and len(set(row["choices"].values())) == 4
            )
            assert row["answer"] in row["choices"]


def validate_document_lengths(
    groups: dict[str, list[Record]], count: Callable[[str], int]
) -> None:
    for kind in ("entity_documents", "engine_documents"):
        for row in groups[kind]:
            length = count(row["text"])
            if length > 6000:
                raise ValueError(
                    f"文档超过6000token，需检查来源粒度：{row['id']}={length}"
                )


def manifests(groups: dict[str, list[Record]], count: Callable[[str], int]) -> Record:
    digest = hashlib.sha256(
        "".join(json_text(row) for row in groups["qa"]).encode()
    ).hexdigest()
    result = {}
    for name, keys in CONFIGS.items():
        rows = [row for key in keys for row in groups[key]]
        result[name] = {
            "files": [key + ".jsonl" for key in keys],
            "samples": len(rows),
            "tokens": sum(count(training_text(row)) for row in rows),
            "supervised_tokens": sum(
                count(
                    row["text"]
                    if row["loss_mode"] == "full_text"
                    else row["completion"][0]["content"]
                )
                for row in rows
            ),
            "qa_sha256": digest,
            "stage": "full",
            "trainer_ready": True,
        }
    return result


def statistics(groups: dict[str, list[Record]], count: Callable[[str], int]) -> Record:
    stats = {}
    for kind, rows in groups.items():
        lengths = [
            count(
                training_text(row)
                if kind != "exam"
                else row["question"] + json_text(row.get("choices", {}))
            )
            for row in rows
        ]
        per_category: Record = {}
        for row, tokens in zip(rows, lengths, strict=True):
            category = row.get("metadata", {}).get(
                "category", row.get("category", "engine")
            )
            values = per_category.setdefault(category, {"rows": 0, "tokens": 0})
            values["rows"] += 1
            values["tokens"] += tokens
        stats[kind] = {
            "rows": len(rows),
            "tokens": sum(lengths),
            "max_tokens": max(lengths) if lengths else 0,
            "per_category": per_category,
        }
    return stats


def data_card(report: Record) -> str:
    lines = [
        "# 第一批基础游戏知识全量 v0.111.0",
        "",
        "包括卡牌、遗物、药水及敌人／生物的原生基础知识、版本化实体源码、公共引擎生产代码、训练问答及独立闭卷。敌人／生物条目含伙伴和不在四图位置目录中的具名生产实体，五种测试怪物及旧存档占位遗物不纳入；明细见inventory.json。不包括本项目输入格式、地图语法、机制讲解实验或六类结构知识。",
        "敌人自然文本与问答覆盖初始生命、出生格挡等基础属性；行为树和逐行动讲解不在这一批，实体生产源码照常提供。",
        "",
        "## 条数与正文token",
        "",
        "|文件|条数|token|",
        "|---|---:|---:|",
    ]
    for kind, values in report["statistics"].items():
        lines.append(f"|{kind}.jsonl|{values['rows']}|{values['tokens']}|")
    lines.extend(["", "|类别|文件|条数|token|", "|---|---|---:|---:|"])
    for kind, values in report["statistics"].items():
        for category, subtotal in values["per_category"].items():
            lines.append(
                f"|{('敌人／生物' if category == 'monsters' else LABELS.get(category, '公共引擎'))}|{kind}.jsonl|{subtotal['rows']}|{subtotal['tokens']}|"
            )
    lines.extend(
        [
            "",
            "token使用本地Qwen3-4B tokenizer，不含chat template控制token；QA统计实际system/user/assistant正文，文档只计text，元数据不入训。",
            "",
            "## 范围、数值与抽查",
            "",
            "```json",
            json.dumps(
                {
                    key: {
                        name: value
                        for name, value in inventory.items()
                        if name
                        in {
                            "counts",
                            "expected_counts",
                            "actual_counts",
                            "excluded",
                            "scope",
                            "unavailable_counts",
                        }
                    }
                    for key, inventory in report["inventory"].items()
                },
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "",
            "```json",
            json.dumps(report["audit_summary"], ensure_ascii=False, indent=2),
            "```",
            "",
            "数值的原生执行、编译定义与未取得项分层记录；未取得字段不当作执行通过，不用于数值QA。完整事实和来源在facts.jsonl、source_inventory.json、audit.json。",
            "cached_numeric_checks保留原始数值审计账；本轮另外用生产定义补齐230个卡牌工厂变体字段和54个遗物字段，不回写原审计、不冒称执行通过。当前缺口看inventory.items.unavailable_counts；工厂变体中不可合法升级的记录不用于升级题。",
            "",
            "## 去重与题库隔离",
            "",
            "```json",
            json.dumps(report["deduplication"], ensure_ascii=False, indent=2),
            "```",
            "",
            "训练和闭卷模板及题面分别校验，不要求知识点互斥；闭卷题不参与三种训练配置。名称等共同短值不会作为重复整条问答删除。",
            "",
            "## 三种训练配置",
            "",
            "```json",
            json.dumps(report["configs"], ensure_ascii=False, indent=2),
            "```",
            "",
            "qa.jsonl使用prompt/completion与completion_only；实体及引擎文档使用text与full_text，与已审核preview的字段结构兼容。新增审核信息仅在metadata及旁文件。",
            "",
            "public engine源码去注释、测试及非游戏规则代码；实体文档与公共文档的来源、版本和SHA可追溯。原始版本许可证另存LICENSE-engine.txt。",
            "",
            "数据只保留原生当前可见状态或无随机轨迹依赖的机制事实；不输出未来抽牌顺序、RNG游标或未知房间队列。种子0—19不用作训练对局场景。",
            "",
            "## 生成命令",
            "",
            "```bash",
            "uv run python -m datagen.knowledge.full",
            "```",
            "全量入口与原预览入口分开；目录非空时拒绝覆盖已发布数据。生成与token计数均只用CPU，不请求模型服务、不启动训练。",
            "",
        ]
    )
    return "\n".join(lines)


def generate(output: Path = OUTPUT, tokenizer: Path = TOKENIZER) -> Record:
    from datagen.knowledge import full_items, full_monsters, full_questions, full_source
    from datagen.knowledge.full_audit import audit

    if output.exists() and {path.name for path in output.iterdir()} - {"BUILDING"}:
        raise FileExistsError(f"全量目录已非空，不覆盖已有数据：{output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "BUILDING").write_text(
        "尚未发布；请等待report.json及config_manifests.json。\n"
    )
    count = token_counter(tokenizer)
    inventories = {
        "items": full_items.inventory(),
        "monsters": full_monsters.inventory(),
    }
    entities = full_items.load_records() + full_monsters.load_records()
    expected = {
        **full_items.EXPECTED_COUNTS,
        "monsters": len(inventories["monsters"]["production_aliases"]),
    }
    if Counter(entity["category"] for entity in entities) != expected:
        raise ValueError("全量事实记录与生产目录不一致")
    train_templates = set(full_questions.TRAIN_TEMPLATES.values())
    exam_templates = set(full_questions.EXAM_TEMPLATES.values())
    if train_templates & exam_templates:
        raise ValueError("训练与闭卷模板有交集")
    documents = [
        entity_document(
            entity, full_source.entity_sources(entity["category"], entity["id"])
        )
        for entity in entities
    ]
    engine_docs, source_inventory = full_source.engine_documents(count)
    qa, exam = full_questions.make_questions(entities)
    raw = {
        "qa": qa,
        "entity_documents": documents,
        "engine_documents": engine_docs,
        "exam": exam,
    }
    groups, dedup = {}, {}
    for kind, rows in raw.items():
        groups[kind], dedup[kind] = deduplicate(
            rows, "qa" if kind == "qa" else "exam" if kind == "exam" else "document"
        )
    validate_schema(groups)
    validate_document_lengths(groups, count)
    for kind in ("qa", "exam"):
        present = {
            (
                row.get("metadata", {}).get("category", row.get("category")),
                row.get("metadata", {}).get("entity_id", row.get("entity_id")),
            )
            for row in groups[kind]
        }
        missing = [
            (entity["category"], entity["id"])
            for entity in entities
            if (entity["category"], entity["id"]) not in present
        ]
        if missing:
            raise ValueError(f"{kind}实体覆盖不完整：{missing}")
    checked = audit(entities)
    configs = manifests(groups, count)
    report = {
        "game_version": GAME_VERSION,
        "stage": "full",
        "training_started": False,
        "inventory": inventories,
        "entity_counts": dict(Counter(entity["category"] for entity in entities)),
        "statistics": statistics(groups, count),
        "deduplication": dedup,
        "qa_coverage": full_questions.coverage_report(
            entities, groups["qa"], groups["exam"]
        ),
        "audit_summary": checked["summary"],
        "configs": configs,
        "schema": "preview_compatible",
        "template_intersection_count": 0,
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
    }
    for kind, rows in groups.items():
        write_jsonl(output / (kind + ".jsonl"), rows)
    write_jsonl(output / "facts.jsonl", entities)
    _json(output / "inventory.json", inventories)
    _json(output / "source_inventory.json", source_inventory)
    _json(output / "audit.json", checked)
    _json(output / "config_manifests.json", configs)
    _json(output / "report.json", report)
    samples = random.Random(20261117).sample(groups["qa"], min(12, len(groups["qa"])))
    _json(output / "random_samples.json", samples)
    (output / "DATA_CARD.md").write_text(data_card(report))
    (output / "LICENSE-engine.txt").write_text(
        (ROOT / "third_party/spire-mentor/sts2-rs/LICENSE").read_text()
    )
    (output / "BUILDING").unlink()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    args = parser.parse_args()
    report = generate(args.output, args.tokenizer)
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("entity_counts", "statistics", "audit_summary")
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
