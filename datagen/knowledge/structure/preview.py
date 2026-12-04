"""六类知识的小规模预览：不生成全量，不调用模型或 tokenizer。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from datagen.knowledge.structure import _legacy

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "data/knowledge/v0/preview_structure"
PREVIEW = ROOT / "log/提示词预览/知识结构样例_v0.md"
SYSTEM = "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答，计算按题目条件结算。"
CATEGORIES = {
    "character_basics": "角色基础",
    "terms": "术语与关键词",
    "enemy_locations": "敌人出现位置",
    "map_contents": "每幕每图内容",
    "encounter_rules": "普通战斗强弱分配",
    "general_rules": "通用规则",
}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def _write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n" for v in values
        )
    )


def validate_seeds(value: Any) -> None:
    """所有记入样例的执行种子都避开评测保留范围。"""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"seed", "seeds"}:
                seeds = child if isinstance(child, list) else [child]
                if any(isinstance(seed, int) and 0 <= seed <= 19 for seed in seeds):
                    raise ValueError("样例执行使用了评测保留种子0—19")
            validate_seeds(child)
    elif isinstance(value, list):
        for child in value:
            validate_seeds(child)


def normalize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """禁止内部名称泄入正文；固定生产来源与选择题答案顺序。"""
    result = deepcopy(records)
    if len({r["id"] for r in result}) != len(result):
        raise ValueError("记录编号重复")
    for row in result:
        if row["category"] not in CATEGORIES or not row["qa"] or not row["exam"]:
            raise ValueError(f"类别或样本缺失：{row['id']}")
        row["text"] = row["text"].removeprefix(row["title"] + "\n")
        meta = row["metadata"]
        if meta.get("game_version", "v0.111.0") != "v0.111.0" or not meta.get(
            "sources"
        ):
            raise ValueError(f"缺少生产来源或版本不符：{row['id']}")
        validate_seeds(meta)
        meta.update(game_version="v0.111.0", preview_only=True, training_eligible=False)
        meta["sources"] = _legacy().checked_sources(meta["sources"])
        text = [row["title"], row["text"]]
        text.extend(v for qa in row["qa"] for v in (qa["question"], qa["answer"]))
        for i, exam in enumerate(row["exam"]):
            text.append(exam["question"])
            if "choices" in exam:
                choices = exam["choices"]
                if set(choices) != set("ABCD") or len(set(choices.values())) != 4:
                    raise ValueError(f"四选项不唯一：{row['id']}")
                correct = choices[exam["answer"]]
                values = sorted(choices.values())
                random.Random(f"structure-v0:{row['id']}:{i}").shuffle(values)
                exam["choices"] = dict(zip("ABCD", values, strict=True))
                exam["answer"] = "ABCD"[values.index(correct)]
                text.extend(values)
            elif not isinstance(exam["answer"], (int, float)) or isinstance(
                exam["answer"], bool
            ):
                raise ValueError(f"闭卷题须为数值或四选一：{row['id']}")
        # 中文题面只允许汉字、数字及标点；枚举和英文变量均不能进入正文。
        if any(re.search(r"[A-Za-z_]", value) for value in text):
            raise ValueError(f"正文出现英文或内部名称：{row['id']}")
        if {q["question"] for q in row["qa"]} & {q["question"] for q in row["exam"]}:
            raise ValueError(f"训练与闭卷题面重复：{row['id']}")
    return result


def export(
    records: list[dict[str, Any]], output: Path
) -> dict[str, list[dict[str, Any]]]:
    """三种物料共用第一批的行模式；格式指令占全部训练问答约三成。"""
    records = normalize(records)
    docs, qa, exams = [], [], []
    for record in records:
        meta = {
            **record["metadata"],
            "category": record["category"],
            "record_id": record["id"],
        }
        docs.append(
            {
                "id": "structure-v0/" + record["id"],
                "sample_type": "entity_document",
                "loss_mode": "full_text",
                "text": record["title"] + "\n" + record["text"],
                "metadata": meta,
            }
        )
        for i, item in enumerate(record["qa"]):
            qa.append(
                {
                    "id": f"structure-v0/{record['id']}/qa/{i}",
                    "sample_type": "qa",
                    "loss_mode": "completion_only",
                    "prompt": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": item["question"]},
                    ],
                    "completion": [{"role": "assistant", "content": item["answer"]}],
                    "metadata": {**meta, "response_format": "natural"},
                }
            )
        for i, item in enumerate(record["exam"]):
            exams.append(
                {
                    "id": f"structure-v0/{record['id']}/exam/{i}",
                    "category": record["category"],
                    "question_type": "game_structure",
                    "character": record["id"].split("/")[-1]
                    if record["category"] == "character_basics"
                    else "shared",
                    **item,
                    "system_prompt": SYSTEM
                    + '只输出完整JSON：{"答案":...}；选择题答字母，数值题答数字。',
                    "metadata": meta,
                }
            )
    selected = sorted(qa, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())[
        : round(len(qa) * 0.3)
    ]
    for row in selected:
        row["prompt"][-1]["content"] += (
            "\n请只输出JSON对象，唯一键为“答案”，值为中文回答。"
        )
        row["completion"][0]["content"] = json.dumps(
            {"答案": row["completion"][0]["content"]}, ensure_ascii=False
        )
        row["metadata"]["response_format"] = "json"
    for filename, rows in (("documents", docs), ("qa", qa), ("exam", exams)):
        _write_jsonl(output / f"{filename}.jsonl", rows)
        for category in CATEGORIES:
            _write_jsonl(
                output / f"{category}_{filename}.jsonl",
                [r for r in rows if r["metadata"]["category"] == category],
            )
    return {"documents": docs, "qa": qa, "exam": exams}


def _estimate(
    category: str, inventories: dict[str, Any], actual: dict[str, int]
) -> dict[str, Any]:
    value = inventories.get(category, {})
    total = value.get(
        "full_estimate_documents", value.get("total_entities", actual["documents"])
    )
    count = actual["documents"]
    return {
        "documents": total,
        "catalog_entities": value.get("total_entities", total),
        "qa": value.get("full_estimate_qa", round(actual["qa"] * total / count))
        if count
        else 0,
        "exam": value.get("full_estimate_exam", round(actual["exam"] * total / count))
        if count
        else 0,
        "basis": "源码清单实体数；问答及闭卷按本类样例均值外推。",
    }


def markdown(
    records: list[dict[str, Any]],
    report: dict[str, Any],
    exported: dict[str, list[dict[str, Any]]],
) -> str:
    lines = [
        "# 游戏结构知识样例 v0",
        "",
        f"包含六类紧凑文档、自然问答、四选一／数值闭卷题和生产来源目录；不生成全量数据。目标术语目录{report['term_coverage']['total']}项中，{report['term_coverage']['ready']}项有语义生成器，{report['term_coverage']['pending']}项待实现。人工验收样例禁止入训。",
        "",
        "| 类别 | 预览文档／训练问答／闭卷题 | 全量估算文档／问答／闭卷题 |",
        "|---|---:|---:|",
    ]
    for category, title in CATEGORIES.items():
        count, estimate = report["counts"][category], report["full_estimates"][category]
        lines.append(
            f"| {title} | {count['documents']}／{count['qa']}／{count['exam']} | {estimate['documents']}／{estimate['qa']}／{estimate['exam']} |"
        )
    lines.extend(
        [
            "",
            "全量文档数按目录与模块模板估算；未给精确模板计数的问答和闭卷按本类样例均值外推。通用规则预览按9组归并，全量按29个主题各一篇估算。术语待实现项逐条登记于 `inventory.json`，调用时显式报错。",
            f"带格式指令的训练问答：{report['formatted_qa']}／{report['qa']}（分母为全部训练问答）；其余直接用自然中文作答。训练与闭卷使用独立题面，计算题按组变化数值。",
            "种子0—19保留评测；本轮执行夹具使用20及以上种子。角色初始值统一取涅奥选择前。",
            "",
            "## 用户口述核对",
            "| 口述 | 结论 | 模拟器行为与证据 |",
            "|---|---|---|",
        ]
    )
    for check in report["oral_checks"]:
        refs = check.get("evidence", [])
        if isinstance(refs, str):
            evidence = refs
        else:
            evidence = "；".join(
                f"{Path(ref['path']).name}:{ref['start_line']}—{ref['end_line']}"
                if isinstance(ref, dict) and "path" in ref
                else str(ref)
                for ref in refs[:2]
            )
        cells = [
            check.get("claim", ""),
            check.get("result", ""),
            str(check.get("actual", "")).rstrip("。；")
            + ("；出处：" + evidence if evidence else ""),
        ]
        lines.append(
            "| "
            + " | ".join(
                str(cell).replace("\n", "；").replace("|", "／") for cell in cells
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "完整逐条源码区间、哈希和执行观测在 `records.json`、`inventory.json`；通用规则先列清单于 `rules_inventory.json`。",
        ]
    )
    by_id = {r["id"]: r for r in records}
    for category, title in CATEGORIES.items():
        lines.extend(["", "## " + title])
        candidates = [r for r in records if r["category"] == category]
        # 展示基础机制、特殊资源与三幕地图；完整变体保留在JSONL。
        if category == "enemy_locations":
            preferred = [
                r
                for r in candidates
                if any(s in r["title"] for s in ("小啃兽", "沙漏"))
            ]
            candidates = preferred + [r for r in candidates if r not in preferred]
        prefer_titles = {
            "terms": ("易伤", "玻璃充能球"),
            "character_basics": ("铁甲战士", "亡灵契约师"),
            "map_contents": ("密林", "巢穴", "荣耀"),
            "general_rules": ("手牌上限", "伤害的"),
        }.get(category)
        if prefer_titles:
            preferred = [
                r for r in candidates if any(s in r["title"] for s in prefer_titles)
            ]
            candidates = preferred + [r for r in candidates if r not in preferred]
        sample_count = 3 if category == "map_contents" else 2
        for record in candidates[:sample_count]:
            row = by_id[record["id"]]
            item = next(
                q for q in exported["qa"] if q["metadata"]["record_id"] == row["id"]
            )
            exam = next(
                q for q in exported["exam"] if q["metadata"]["record_id"] == row["id"]
            )
            lines.extend(
                [
                    "### " + row["title"],
                    "文档：" + row["text"].replace("\n", ""),
                    "训练问：" + item["prompt"][-1]["content"].replace("\n", " "),
                    "训练答：" + item["completion"][0]["content"].replace("\n", "；"),
                    "闭卷问：" + exam["question"].replace("\n", "；"),
                ]
            )
            for letter, choice in exam.get("choices", {}).items():
                lines.append(f"- {letter}. {choice}")
            lines.extend(
                [
                    "标准答案：`"
                    + json.dumps({"答案": exam["answer"]}, ensure_ascii=False)
                    + "`",
                    "",
                ]
            )
    lines.extend(
        [
            "## 复现",
            "```bash",
            "uv run python -m datagen.knowledge.structure.preview",
            "uv run pytest -q tests/test_knowledge_structure*.py",
            "```",
            "需要第一批主流程接入时，读取本目录的生成函数，重新生成训练产物；保持人工预览的禁止入训标记。",
        ]
    )
    if len(lines) > 200:
        raise ValueError(f"预览超过200行：{len(lines)}")
    return "\n".join(lines) + "\n"


def generate(output: Path = OUTPUT, preview: Path | None = PREVIEW) -> dict[str, Any]:
    from datagen.knowledge.structure import characters, rules, terms, world

    output.mkdir(parents=True, exist_ok=True)
    modules = (characters, terms, world, rules)
    inventories: dict[str, Any] = {}
    raw_records = []
    oral_checks = []
    for module in modules:
        inv = module.inventory()
        key = module.__name__.split(".")[-1]
        inventories[key] = inv
        oral_checks.extend(inv.get("oral_checks", []))
        # 规则清单先写盘，随后才构造问答。
        if key == "rules":
            _write_json(output / "rules_inventory.json", inv)
        raw_records.extend(module.build_records())
    records = normalize(raw_records)
    exported = export(records, output)
    counts = {}
    for category in CATEGORIES:
        counts[category] = {
            key: sum(row["metadata"]["category"] == category for row in rows)
            for key, rows in exported.items()
        }
    # 各模块的原始目录保留完整来源；类别统计单独存放，避免跨类分母混用。
    category_inventory = {}
    for module_key, inv in inventories.items():
        if module_key == "world":
            category_inventory.update(inv.get("category_estimates", {}))
        else:
            category_inventory[
                {
                    "characters": "character_basics",
                    "terms": "terms",
                    "rules": "general_rules",
                }[module_key]
            ] = inv
    report = {
        "game_version": "v0.111.0",
        "preview_only": True,
        "training_eligible": False,
        "documents": len(exported["documents"]),
        "qa": len(exported["qa"]),
        "exam": len(exported["exam"]),
        "formatted_qa": sum(
            q["metadata"]["response_format"] == "json" for q in exported["qa"]
        ),
        "counts": counts,
        "term_coverage": {
            "total": inventories["terms"]["total_entities"],
            "ready": inventories["terms"]["semantics_ready_count"],
            "pending": inventories["terms"]["pending_count"],
            "pending_by_category": dict(
                Counter(row["category"] for row in inventories["terms"]["pending"])
            ),
        },
        "oral_checks": oral_checks,
        "full_estimates": {
            c: _estimate(c, category_inventory, n) for c, n in counts.items()
        },
    }
    _write_json(output / "records.json", records)
    _write_json(output / "inventory.json", inventories)
    _write_json(output / "report.json", report)
    if preview is not None:
        preview.parent.mkdir(parents=True, exist_ok=True)
        preview.write_text(markdown(records, report, exported))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--preview", type=Path, default=PREVIEW)
    args = parser.parse_args()
    report = generate(args.output, args.preview)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
