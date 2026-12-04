"""三类问法的薄整合：每事实六个候选，实际训练保留四至六个。"""

from __future__ import annotations

import importlib
from collections import Counter
from copy import deepcopy
from typing import Any

from datagen.knowledge.batch2.source_layout import clean_document

VERSION = "natural-6-v1"
MODULES = {
    "monsters": "monster_natural",
    "events": "event_natural",
    "powers": "power_natural",
}
BAD_QUESTIONS = (
    "谈到",
    "我有个问题",
    "我想弄清",
    "请围绕",
    "帮我核对",
    "的完整信息",
    "具体规则是什么",
    "出现位置与分类",
    "附魔目标与叠加",
    "换个说法问",
    "请说明：",
    "请根据本次结算帮我算一下：",
    "帮我核算这个事件结果：",
)
STYLES = {"direct", "reverse", "comparison", "yes_no", "scenario"}
Record = dict[str, Any]


def rewrite_domain(category: str, domain: Record) -> Record:
    module = importlib.import_module("datagen.knowledge.batch2." + MODULES[category])
    result = {k: deepcopy(v) for k, v in domain.items() if k != "entities"}
    result["entities"] = []
    for original in domain["entities"]:
        entity = deepcopy(original)
        if category == "monsters" and entity["entity_id"] == "WATERFALL_GIANT":
            entity = module.fix_waterfall_display(entity)
        entity["document"] = clean_document(entity["document"])
        if category == "monsters":
            flow = importlib.import_module("datagen.knowledge.batch2.monster_flow")
            entity["document"] = flow.rewrite_document(entity)
        basis = deepcopy(entity)
        original_qa = deepcopy(entity.get("qa_basis", entity["qa"]))
        basis["qa"] = original_qa
        revised = module.rewrite_entity(basis)
        for key in ("document", "exams", "evidence"):
            if revised[key] != entity[key]:
                raise ValueError(f"问法改写改变了已核对的{key}：{entity['entity_id']}")
        if revised["audit"].get("check_summary") != entity["audit"].get(
            "check_summary"
        ):
            raise ValueError(f"问法改写改变了原核对统计：{entity['entity_id']}")
        counts: Counter[str] = Counter()
        seen: set[str] = set()
        exam_questions = {q["question"] for q in entity["exams"]}
        for row in revised["qa"]:
            question = row["question"]
            if question in seen:
                raise ValueError(f"重复问句：{entity['entity_id']}：{question}")
            if question in exam_questions:
                raise ValueError(
                    f"训练与闭卷题面重复：{entity['entity_id']}：{question}"
                )
            if any(word in question for word in BAD_QUESTIONS):
                raise ValueError(
                    f"问句含通用套话或内部标题：{entity['entity_id']}：{question}"
                )
            if not row.get("fact_id") or row.get("question_style") not in STYLES:
                raise ValueError(f"缺少事实或问法分组：{entity['entity_id']}")
            if not row["answer"].strip():
                raise ValueError(f"答案为空：{entity['entity_id']}")
            counts[row["fact_id"]] += 1
            seen.add(question)
        if not counts or set(counts.values()) != {6}:
            raise ValueError(
                f"每事实需要六个不同候选：{entity['entity_id']}：{dict(counts)}"
            )
        revised["qa_basis"] = original_qa
        revised["audit"]["question_revision"] = VERSION
        revised["audit"]["qa_facts"] = len(counts)
        result["entities"].append(revised)
    result["question_revision"] = VERSION
    return result


def training_variant_audit(rows: list[Record], *, require: bool = False) -> Record:
    all_counts: Counter[tuple[str, str]] = Counter()
    train_counts: Counter[tuple[str, str]] = Counter()
    questions: dict[tuple[str, str], set[str]] = {}
    for row in rows:
        meta = row["metadata"]
        fact = meta.get("fact_id")
        if fact is None:
            if require:
                raise ValueError(f"训练记录缺少事实编号：{row['id']}")
            continue
        key = meta["entity_id"], str(fact)
        all_counts[key] += 1
        if meta["training_eligible"]:
            train_counts[key] += 1
            questions.setdefault(key, set()).add(
                meta.get("base_question", row["prompt"][-1]["content"])
            )
    if require:
        for key, count in all_counts.items():
            used = train_counts[key]
            if (
                count != 6
                or not 4 <= used <= 6
                or len(questions.get(key, set())) != used
            ):
                raise ValueError(
                    f"事实实际入训不在4—6个独特问法范围：{key}：{used}／{count}"
                )
    values = list(train_counts.values())
    return {
        "facts": len(all_counts),
        "training_facts": len(train_counts),
        "min_training_variants": min(values) if values else None,
        "max_training_variants": max(values) if values else None,
        "question_styles": dict(
            Counter(
                r["metadata"].get("question_style", "direct")
                for r in rows
                if r["metadata"]["training_eligible"]
            )
        ),
    }
