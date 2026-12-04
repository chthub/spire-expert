"""六类结构知识全量导出：CPU 生成、正文 token 计数与分类型执行抽查。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from datagen.knowledge.generate import token_counter
from datagen.knowledge.structure import (
    characters,
    natural,
    preview,
    rules,
    selection,
    short_answers,
    terms,
    world,
)

ROOT = preview.ROOT
OUTPUT = ROOT / "data/knowledge/v0/full_structure"
TOKENIZER = ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"
VERSION = "v0.111.0"
SYSTEM = (
    preview.SYSTEM
    + "未特别说明时，默认没有其他修正；失血题未给生命值时，默认生命足够。"
)
IMPLEMENTATION_PHRASES = (
    "只清除这次跳过标记",
    "跳过标记",
    "生产实现",
    "生产来源",
    "内部标识",
    "内部字段",
    "源码",
    "钳零",
    "钳为",
    "状态工厂",
    "引擎",
    "模拟器",
    "注册",
    "游标",
    "测试夹具",
    "执行入口",
    "递归",
    "预生成队列",
    "队列长度",
    "回绕",
)


def _json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
        )
    )


def prose(record: dict[str, Any]) -> list[str]:
    values = [record["title"], record["text"]]
    values.extend(
        value for qa in record["qa"] for value in (qa["question"], qa["answer"])
    )
    values.extend(
        value
        for exam in record["exam"]
        for value in (exam["question"], *exam.get("choices", {}).values())
    )
    return values


def normalize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """复用预览的来源、中文、版本及种子校验，另标注正式训练/评测划分。"""
    originals = {record["id"]: record for record in records}
    validation_rows = deepcopy(records)
    for row in validation_rows:
        if row["metadata"].get("natural_qa_version") == natural.VERSION:
            row["qa"] = deepcopy(row["metadata"]["source_qa"])
    rows = preview.normalize(validation_rows)
    result = []
    for row in rows:
        for text in prose(row):
            phrase = next(
                (word for word in IMPLEMENTATION_PHRASES if word in text), None
            )
            if phrase:
                raise ValueError(f"玩家文本残留实现口吻：{row['id']}：{phrase}")
        original = originals[row["id"]]
        if original["metadata"].get("natural_qa_version") == natural.VERSION:
            row["qa"] = deepcopy(original["qa"])
        row = natural.rewrite_record(row)
        for text in prose(row):
            if any(word in text for word in IMPLEMENTATION_PHRASES):
                raise ValueError(f"自然问答残留实现口吻：{row['id']}")
        row["metadata"].update(
            preview_only=False,
            training_eligible=True,
            dataset="full_structure",
            template_split="train",
        )
        result.append(row)
    return result


def _metadata(record: dict[str, Any], index: int | None = None) -> dict[str, Any]:
    return {
        "record_id": record["id"],
        "category": record["category"],
        "game_version": VERSION,
        "preview_only": False,
        "training_eligible": True,
        "template_split": "train",
        "evidence_file": "records.jsonl",
        "evidence_record_id": record["id"],
        **({"item_index": index} if index is not None else {}),
    }


def _question(item: dict[str, Any]) -> str:
    choices = item.get("choices", {})
    return item["question"] + (
        "\n" + "\n".join(f"{key}. {value}" for key, value in choices.items())
        if choices
        else ""
    )


def _export(
    records: list[dict[str, Any]], output: Path
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """正文与证据分文件保存；约三成训练问答要求 JSON，闭卷从不标为可训练。"""
    records = normalize(records)
    output.mkdir(parents=True, exist_ok=True)
    documents, qa, exams = [], [], []
    sources: dict[str, Any] = {}
    evidence = []
    qa_items: dict[str, dict[str, Any]] = {}
    for record in records:
        saved = deepcopy(record)
        saved["metadata"].update(
            evidence_only=True, training_eligible=False, template_split="evidence"
        )
        source_ids = []
        for citation in saved["metadata"]["sources"]:
            item = {
                key: citation[key]
                for key in ("path", "start_line", "end_line", "quote", "source_sha256")
            }
            key = (
                "source/"
                + hashlib.sha256(
                    f"{item['path']}:{item['start_line']}:{item['end_line']}:{item['source_sha256']}".encode()
                ).hexdigest()[:24]
            )
            if key in sources and sources[key] != item:
                raise ValueError("来源标识冲突")
            sources[key] = item
            source_ids.append(key)
        saved["metadata"]["sources"] = source_ids
        saved["metadata"]["source_file"] = "sources.json"
        evidence.append(saved)
        documents.append(
            {
                "id": "structure-full-v0/" + record["id"],
                "sample_type": "entity_document",
                "loss_mode": "full_text",
                "text": record["title"] + "\n规则：\n" + record["text"],
                "metadata": _metadata(record),
            }
        )
        for i, item in enumerate(record["qa"]):
            qa.append(
                {
                    "id": f"structure-full-v0/{record['id']}/qa/{i}",
                    "sample_type": "qa",
                    "loss_mode": "completion_only",
                    "prompt": [
                        {"role": "system", "content": SYSTEM},
                        {
                            "role": "user",
                            "content": _question(item),
                        },
                    ],
                    "completion": [{"role": "assistant", "content": item["answer"]}],
                    "metadata": {
                        **_metadata(record, i),
                        "response_format": "natural",
                        "fact_id": item["fact_id"],
                        "question_kind": item["question_kind"],
                        "answer_type": item.get("answer_type", "explanation"),
                        "source_qa_indices": item["source_qa_indices"],
                    },
                }
            )
            qa_items[qa[-1]["id"]] = item
        for i, item in enumerate(record["exam"]):
            exams.append(
                {
                    "id": f"structure-full-v0/{record['id']}/exam/{i}",
                    "category": record["category"],
                    "question_type": "game_structure",
                    "character": record["id"].split("/")[-1]
                    if record["category"] == "character_basics"
                    else "shared",
                    **item,
                    "system_prompt": SYSTEM
                    + '只输出完整JSON：{"答案":...}；选择题答字母，数值题答数字。',
                    "metadata": {
                        **_metadata(record, i),
                        "training_eligible": False,
                        "template_split": "exam",
                    },
                }
            )
    qa, template_pool = selection.select(qa)
    short_answers.apply(qa, qa_items)
    chosen_indices: dict[str, list[int]] = {}
    for row in qa:
        chosen_indices.setdefault(row["metadata"]["record_id"], []).append(
            row["metadata"]["item_index"]
        )
    for saved in evidence:
        saved["metadata"]["training_qa_indices"] = chosen_indices[saved["id"]]
    _jsonl(output / "qa_template_pool.jsonl", template_pool)
    for category in preview.CATEGORIES:
        _jsonl(
            output / f"{category}_qa_template_pool.jsonl",
            [row for row in template_pool if row["metadata"]["category"] == category],
        )
    questions = {row["prompt"][-1]["content"] for row in qa}
    if questions & {row["question"] for row in exams}:
        raise ValueError("正式训练与闭卷题面重复")
    exported = {"documents": documents, "qa": qa, "exam": exams}
    for name, rows in exported.items():
        _jsonl(output / f"{name}.jsonl", rows)
        for category in preview.CATEGORIES:
            _jsonl(
                output / f"{category}_{name}.jsonl",
                [row for row in rows if row["metadata"]["category"] == category],
            )
    _jsonl(output / "entity_documents.jsonl", documents)
    _jsonl(output / "records.jsonl", evidence)
    _json(output / "sources.json", sources)
    return exported, template_pool


def export(
    records: list[dict[str, Any]], output: Path
) -> dict[str, list[dict[str, Any]]]:
    return _export(records, output)[0]


def body_text(row: dict[str, Any], kind: str) -> str:
    if kind == "documents":
        return row["text"]
    if kind == "qa":
        return "\n".join(
            message["content"] for message in row["prompt"] + row["completion"]
        )
    choices = "\n".join(
        f"{key}. {value}" for key, value in row.get("choices", {}).items()
    )
    return "\n".join(
        (
            row["system_prompt"],
            row["question"],
            choices,
            json.dumps({"答案": row["answer"]}, ensure_ascii=False),
        )
    )


def statistics(
    exported: dict[str, list[dict[str, Any]]], count: Callable[[str], int]
) -> dict[str, Any]:
    result = {
        category: {kind: {"rows": 0, "tokens": 0} for kind in exported}
        for category in preview.CATEGORIES
    }
    for kind, rows in exported.items():
        for row in rows:
            cell = result[row["metadata"]["category"]][kind]
            cell["rows"] += 1
            cell["tokens"] += count(body_text(row, kind))
    return result


def _core_term_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    supported = []
    for record in records:
        observed = record["metadata"].get("engine_checks", {})
        passed = {
            key: value
            for key, value in observed.items()
            if isinstance(value, dict) and value.get("status") == "passed"
        }
        if passed:
            supported.append(record["id"])
            for key, value in passed.items():
                if key in checks and checks[key] != value:
                    raise ValueError(f"同名术语检查结果冲突：{key}")
                checks[key] = value
    return {
        "status": "passed",
        "sampled_records": len(set(supported)),
        "passed_records": len(set(supported)),
        "checks": len(checks),
        "passed_checks": len(checks),
        "record_ids": sorted(set(supported)),
        "cases": [{"id": key, **value} for key, value in checks.items()],
        "seeds": [terms.SEED],
    }


def audits(records: list[dict[str, Any]]) -> dict[str, Any]:
    from datagen.knowledge.structure import modifiers

    world_results = world.audit_sampling()
    core_terms = _core_term_audit(
        [r for r in records if r["category"] == "terms" and r["id"].startswith("term/")]
    )
    modifier_terms = modifiers.audit_sampling()
    term_ids = sorted(set(core_terms["record_ids"]) | set(modifier_terms["record_ids"]))
    result: dict[str, Any] = {
        "character_basics": characters.audit_sampling(),
        **world_results,
        "general_rules": rules.audit_sampling(),
        "terms": {
            "status": "passed",
            "sampled_records": len(term_ids),
            "passed_records": len(term_ids),
            "checks": core_terms["checks"] + modifier_terms["checks"],
            "passed_checks": core_terms["passed_checks"]
            + modifier_terms["passed_checks"],
            "record_ids": term_ids,
            "parts": {"core": core_terms, "modifiers": modifier_terms},
        },
    }
    for category, value in result.items():
        if (
            category not in preview.CATEGORIES
            or value["status"] != "passed"
            or value["checks"] != value["passed_checks"]
        ):
            raise ValueError(f"类别执行抽查失败：{category}")
        if (
            value["sampled_records"] != len(set(value["record_ids"]))
            or value["passed_records"] != value["sampled_records"]
        ):
            raise ValueError(f"类别抽查分母不一致：{category}")
        valid_ids = {r["id"] for r in records if r["category"] == category}
        if not set(value["record_ids"]) <= valid_ids:
            raise ValueError(f"类别抽查引用了不存在的全量记录：{category}")
        value["source_checked_records"] = len(valid_ids)
        value["total_records"] = len(valid_ids)
    if set(result) != set(preview.CATEGORIES):
        raise ValueError("类别抽查缺项")
    return result


def random_samples(rows: list[dict[str, Any]], seed: int = 87321) -> dict[str, Any]:
    rng = random.Random(seed)
    selected = []
    for category in preview.CATEGORIES:
        pool = [row for row in rows if row["metadata"]["category"] == category]
        for row in rng.sample(pool, 2):
            selected.append(
                {
                    "id": row["id"],
                    "category": category,
                    "question": row["prompt"][-1]["content"],
                    "answer": row["completion"][0]["content"],
                }
            )
    return {
        "sampling_seed": seed,
        "method": "各类全部训练问答中等概率抽两条，不筛选长度或格式",
        "inspection_only": True,
        "rows": selected,
    }


def _duplicate_counts(pairs: list[tuple[str, str]]) -> dict[str, int]:
    return {
        "rows": len(pairs),
        "unique_questions": len({question for question, _ in pairs}),
        "exact_duplicate_qa": len(pairs) - len(set(pairs)),
    }


def sample_markdown(samples: dict[str, Any]) -> str:
    lines = [
        "# 结构知识自然问法：随机12条",
        "",
        f"种子{samples['sampling_seed']}；{samples['method']}。来源：`data/knowledge/v0/full_structure/random_samples.json`。",
        "",
    ]
    previous = ""
    for row in samples["rows"]:
        if previous != row["category"]:
            lines.extend([f"## {preview.CATEGORIES[row['category']]}", ""])
            previous = row["category"]
        lines.extend([f"问：{row['question']}", f"答：{row['answer']}", ""])
    return "\n".join(lines) + "\n"


def _qa_card(report: dict[str, Any]) -> list[str]:
    lines = [
        "## 问法与短答案格式",
        "",
        "| 类别 | 事实组数 | 候选每组最少问法 | 实际训练每组问法 | 反向／比较／是非／情境题数／本类训练问答数 | 备用模板条数／token |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for category, label in preview.CATEGORIES.items():
        value = report["qa_quality"][category]
        lines.append(
            f"| {label} | {value['facts']} | {report['template_qa_quality'][category]['min_questions_per_fact']} | {value['min_questions_per_fact']} | {value['non_direct_qa']}／{value['qa']} | {report['template_pool_statistics'][category]['qa']['rows']}／{report['template_pool_statistics'][category]['qa']['tokens']} |"
        )
    lines.extend(
        [
            "",
            f"完整候选有{report['selection']['candidate_qa']}条、覆盖{report['selection']['facts']}个事实组；每个事实保留至少10个自然问法。实际训练每组分层选{report['selection']['per_fact']}条，共{report['selection']['training_qa']}条，未选的{report['selection']['unused_template_qa']}条保存到`qa_template_pool.jsonl`，不并入本轮训练。",
            "问题不使用通用前后缀，也不把文档小标题拼成问题。答案先直接回答，再补必要细节。数值默认无其他修正，失血题未给生命值时默认生命足够。",
            f"按格式化前的题面与答案完全相同计数，候选重复{report['selection']['candidate_repetition']['exact_duplicate_qa']}条／{report['selection']['candidate_qa']}条，训练重复{report['selection']['training_repetition']['exact_duplicate_qa']}条／{report['selection']['training_qa']}条；这项计数不衡量同义程度。",
            "格式指令只用于数字、名称、名称列表、是／否和选项字母；需要解释的问题全部用自然语言。JSON只保存对应短值，不装入整段解释。",
            "实际输出格式计数："
            + "、".join(
                f"{key} {value}条"
                for key, value in sorted(report["response_formats"].items())
            )
            + "。",
            "按种子87321从各类全部训练问答等概率抽取的12条原文见 `random_samples.json`，未按答案长度或输出格式筛选。",
            "",
        ]
    )
    return lines


def datacard(report: dict[str, Any]) -> str:
    lines = [
        "# 游戏结构知识 v0 全量数据卡",
        "",
        f"包括五角色基础、常见核心术语、全部7种侵蚀与22种附魔、107种敌人的完整遭遇位置、四图内容、普通战斗分配与已列通用规则；其余{report['scope']['delegated_power_count']}个状态的逐项精确规则由 `datagen/knowledge/batch2/` 负责。",
        "",
        "## 条数与正文 token",
        "",
        "| 类别 | 文档条数 | 文档 token | 训练问答条数 | 问答 token | 闭卷题数 | 闭卷 token |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for category, label in preview.CATEGORIES.items():
        values = report["statistics"][category]
        numbers = [
            values[k][key]
            for k in ("documents", "qa", "exam")
            for key in ("rows", "tokens")
        ]
        lines.append("| " + " | ".join(map(str, [label, *numbers])) + " |")
    totals = report["totals"]
    native = report["audits"]["general_rules"]["runtime"]
    calculation_checks = native["training_calculation_checks"]
    lines.extend(
        [
            "| 合计 | "
            + " | ".join(
                str(totals[k][v])
                for k in ("documents", "qa", "exam")
                for v in ("rows", "tokens")
            )
            + " |",
            "",
            f"使用 `{report['tokenizer']['path']}`；SHA256：`{report['tokenizer']['sha256']}`。token为实际正文经本地Qwen3-4B tokenizer编码的结果：文档计正文，问答计system/user/assistant内容，闭卷计独立system、题面、四选项（如有）和标准答案；不含chat模板控制token、证据及其他元数据。",
            "",
            f"格式指令问答为{report['formatted_qa']}／{totals['qa']['rows']}（分母为全部训练问答），只从短答案题中选取；其余用自然中文作答。文档与问答可训练，闭卷题单独标记且不可训练。人工预览未作为生成输入。",
            "",
            "## 按类别复核",
            "",
            "| 类别 | 有生产源码定位的文档／本类全部文档 | 执行抽查通过文档／被抽查文档 | 通过比较项／全部执行比较项 |",
            "|---|---:|---:|---:|",
        ]
    )
    for category, label in preview.CATEGORIES.items():
        value = report["audits"][category]
        lines.append(
            f"| {label} | {value['source_checked_records']}／{value['total_records']} | {value['passed_records']}／{value['sampled_records']} | {value['passed_checks']}／{value['checks']} |"
        )
    lines.extend(
        [
            "",
            "文档抽查以实际执行过的实体记录计数，同一实体多次执行仍只计一篇；比较项计实际观测与预期的断言。源码定位与引擎执行分开统计，未抽到的实体仅有源码复核。完整案例、种子、实际值和预期值见 `audit.json`。",
            f"通用规则本轮原生执行覆盖{native['topic_count']}／{native['topic_denominator']}主题，完成{native['passed_scenario_count']}／{native['scenario_count']}场景。旧计算题未列入本轮逐题游戏执行（{calculation_checks['checked_qa']}／{calculation_checks['qa_denominator']}题），其答案按生产公式推导。",
            "术语细分的引擎抽查覆盖："
            + "；".join(
                f"{label}{value['engine_checked']}／{value['total']}（分母为本组全部文档）"
                for label, value in report["term_subgroups"].items()
            )
            + "。",
            "",
            *_qa_card(report),
            "## 生成与文件",
            "",
            "- 游戏版本为v0.111.0；通过SpireEnv正常建局，机制夹具显式固定版本。种子0—19保留评测。事件池直接使用sim.env的九事件排除名单。",
            "- `qa.jsonl`为每事实选5条后的训练问答；`qa_template_pool.jsonl`是未选的备用问法，标为不可直接入训，也不作为独立知识留出评测。`entity_documents.jsonl`为训练文档；`documents.jsonl`是同一文档集合的阅读别名，不能重复拼接入训。`exam.jsonl`为闭卷题。六类各自另有同名类别前缀文件，与合并文件也不能重复拼接。",
            "- `records.jsonl`保存每个实体的新问答、原事实问答和执行证据。新问答的source_qa_indices指向该记录metadata.source_qa中的原事实；原facts/fact_groups中的旧问答索引也以source_qa为索引空间。source标识指向`sources.json`的生产源码闭区间、引文及文件哈希。训练行只保存证据引用，证据文件不可直接入训。",
            "- `inventory.json`保存范围清单及移交第二批的状态；`rules_inventory.json`在规则问答生成前写出。`summary.json`保存本卡全部统计。",
            "- 同一敌人的每种遭遇分别列幕、图、分类、名称及完整编组；战斗中生成的来源单列。位置采用全部生产遭遇来源，不读取本局未知房间或未来随机队列。",
            "",
            "```bash",
            "uv run python -m datagen.knowledge.structure.full",
            "uv run pytest -q tests/test_knowledge_structure*",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def generate(output: Path = OUTPUT, tokenizer: Path = TOKENIZER) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    rule_inventory = rules.inventory()
    _json(output / "rules_inventory.json", rule_inventory)
    inventories = {
        "characters": characters.inventory(),
        "terms": terms.inventory(),
        "world": world.inventory(),
        "rules": rule_inventory,
    }
    if inventories["terms"]["pending_count"]:
        raise ValueError("本会话术语范围仍存在未实现项")
    serialized_inventory = json.dumps(inventories["terms"], ensure_ascii=False)
    if any(word in serialized_inventory for word in ("GRAVITY", "Gravity", "引力")):
        raise ValueError("目录包含用户排除的无获得途径状态")
    records = normalize(
        [
            *characters.build_full_records(),
            *terms.build_full_records(),
            *world.build_full_records(),
            *rules.build_full_records(),
        ]
    )
    if Counter(r["category"] for r in records) != {
        "character_basics": 5,
        "terms": inventories["terms"]["total_entities"],
        "enemy_locations": 107,
        "map_contents": 4,
        "encounter_rules": 2,
        "general_rules": len(rule_inventory["rules"]),
    }:
        raise ValueError("六类全量范围与目录不一致")
    audit = audits(records)
    exported, template_pool = _export(records, output)
    count = token_counter(tokenizer)
    stats = statistics(exported, count)
    pool_stats = statistics({"qa": template_pool}, count)
    totals = {
        kind: {
            key: sum(value[kind][key] for value in stats.values())
            for key in ("rows", "tokens")
        }
        for kind in exported
    }
    records_by_id = {record["id"]: record for record in records}
    selected_items = [
        records_by_id[row["metadata"]["record_id"]]["qa"][row["metadata"]["item_index"]]
        for row in exported["qa"]
    ]
    report = {
        "game_version": VERSION,
        "dataset": "full_structure",
        "preview_only": False,
        "statistics": stats,
        "totals": totals,
        "formatted_qa": sum(
            row["metadata"]["response_format"] != "natural" for row in exported["qa"]
        ),
        "qa_quality": selection.statistics(exported["qa"]),
        "template_qa_quality": natural.statistics(records),
        "template_pool_statistics": pool_stats,
        "template_pool_totals": {
            "rows": len(template_pool),
            "tokens": sum(value["qa"]["tokens"] for value in pool_stats.values()),
        },
        "selection": {
            "seed": selection.SEED,
            "candidate_repetition": _duplicate_counts(
                [
                    (_question(item), item["answer"])
                    for record in records
                    for item in record["qa"]
                ]
            ),
            "training_repetition": _duplicate_counts(
                [(_question(item), item["answer"]) for item in selected_items]
            ),
            "per_fact": selection.PER_FACT,
            "candidate_qa": len(exported["qa"]) + len(template_pool),
            "training_qa": len(exported["qa"]),
            "unused_template_qa": len(template_pool),
            "facts": sum(
                value["facts"]
                for value in selection.statistics(exported["qa"]).values()
            ),
            "method": "逐事实分层选5种问法，优先直接解释及不同问法类型，并尽量避开重复题面；其余只入备用模板池。",
        },
        "formatted_explanations": sum(
            row["metadata"]["answer_type"] == "explanation"
            and row["metadata"]["response_format"] != "natural"
            for row in exported["qa"]
        ),
        "response_formats": dict(
            Counter(row["metadata"]["response_format"] for row in exported["qa"])
        ),
        "tokenizer": {
            "path": str(tokenizer.relative_to(ROOT))
            if tokenizer.is_relative_to(ROOT)
            else str(tokenizer),
            "sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        },
        "audits": {
            key: {k: v for k, v in value.items() if k not in {"cases", "parts"}}
            for key, value in audit.items()
        },
        "term_subgroups": {
            label: {
                "total": sum(
                    r["category"] == "terms" and r["id"].startswith(prefix)
                    for r in records
                ),
                "engine_checked": sum(
                    ident.startswith(prefix) for ident in audit["terms"]["record_ids"]
                ),
            }
            for label, prefix in (
                ("常见核心术语", "term/"),
                ("侵蚀", "afflictions/"),
                ("附魔", "enchantments/"),
            )
        },
        "scope": {
            "delegated_to": "datagen/knowledge/batch2/",
            "delegated_power_count": inventories["terms"]["delegated_count"],
            "afflictions": 7,
            "enchantments": 22,
        },
    }
    _json(output / "inventory.json", inventories)
    _json(output / "audit.json", audit)
    _json(output / "summary.json", report)
    samples = random_samples(exported["qa"])
    _json(output / "random_samples.json", samples)
    if output.resolve() == OUTPUT.resolve():
        (ROOT / "log/提示词预览/结构知识自然问法_随机12条.md").write_text(
            sample_markdown(samples)
        )
    (output / "DATA_CARD.md").write_text(datacard(report))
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
                "totals": report["totals"],
                "formatted_qa": report["formatted_qa"],
                "audits": report["audits"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
