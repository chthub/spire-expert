"""按事实组织自然问答，并校验覆盖、问法数量与短答案类型。"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from copy import deepcopy
from typing import Any

VERSION = 2
MIN_QUESTIONS = 10
KINDS = {"direct", "boolean", "comparison", "scenario", "reverse"}
SHORT_TYPES = {"number", "name", "names", "boolean", "choice"}
FORBIDDEN = (
    "我想弄清",
    "请围绕",
    "我有个问题",
    "谈到",
    "帮我核对",
    "具体规则是什么",
    "的完整信息",
    "出现位置与分类",
    "附魔目标与叠加",
    "在涅奥选择前",
    "涅奥尚未给予奖励",
)


def validate_short(item: dict[str, Any]) -> bool:
    kind = item.get("answer_type", "explanation")
    if kind == "explanation":
        if "format_answer" in item:
            raise ValueError("解释题不能提供长句格式答案")
        return False
    if kind not in SHORT_TYPES or "format_answer" not in item:
        raise ValueError(f"未知或不完整的短答案类型：{kind}")
    value = item["format_answer"]
    if item["question"].count("？") + item["question"].count("?") > 1:
        raise ValueError(f"多问句不能仅取一个短答案：{item['question']}")
    if kind == "number":
        good = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    elif kind == "boolean":
        good = isinstance(value, str) and value in {"是", "否"}
    elif kind == "choice":
        good = (
            isinstance(value, str)
            and value in set("ABCD")
            and set(item.get("choices", {})) == set("ABCD")
        )
    else:
        names = value if kind == "names" else [value]
        good = (
            isinstance(names, list)
            and 0 < len(names) <= 40
            and all(
                isinstance(name, str)
                and 0 < len(name) <= 32
                and not re.search(r"[。；\n]", name)
                for name in names
            )
        )
    if not good:
        raise ValueError(f"格式答案不是合法短值：{kind} {value!r}")
    return True


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    original = record["metadata"]["source_qa"]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    covered: set[int] = set()
    for item in record["qa"]:
        question, answer = item["question"], item["answer"]
        if not question.strip() or not answer.strip() or question in seen:
            raise ValueError(f"自然问答缺失或题面重复：{record['id']} {question}")
        seen.add(question)
        if any(word in question or word in answer for word in FORBIDDEN):
            raise ValueError(f"自然问答含套话或文档标题：{record['id']} {question}")
        if item["question_kind"] not in KINDS:
            raise ValueError("未知问法类别")
        refs = item.get("source_qa_indices", [])
        if not refs or any(
            type(index) is not int or not 0 <= index < len(original) for index in refs
        ):
            raise ValueError(f"缺少有效的原事实引用：{record['id']} {question}")
        covered.update(refs)
        groups[item["fact_id"]].append(item)
        validate_short(item)
    if covered != set(range(len(original))):
        raise ValueError(
            f"原事实未覆盖：{record['id']} {sorted(set(range(len(original))) - covered)}"
        )
    for fact, items in groups.items():
        diverse = sum(item["question_kind"] != "direct" for item in items)
        if len(items) < MIN_QUESTIONS or diverse * 10 < len(items) * 4:
            raise ValueError(
                f"事实问法不足或反向/比较/情境占比不足：{fact} {len(items)} {diverse}"
            )
    if seen & {item["question"] for item in record["exam"]}:
        raise ValueError(f"自然训练问法与闭卷题面相同：{record['id']}")
    return {
        "facts": len(groups),
        "qa": len(record["qa"]),
        "min_questions_per_fact": min(map(len, groups.values())),
        "question_kinds": dict(Counter(item["question_kind"] for item in record["qa"])),
        "short_answer_candidates": sum(validate_short(item) for item in record["qa"]),
    }


def rewrite_record(record: dict[str, Any]) -> dict[str, Any]:
    row = deepcopy(record)
    if row["metadata"].get("natural_qa_version") == VERSION:
        validate_record(row)
        return row
    category = row["category"]
    if category == "character_basics":
        from datagen.knowledge.structure.natural_characters import rewrite
    elif category in {"enemy_locations", "map_contents"}:
        from datagen.knowledge.structure.natural_world import rewrite
    elif category in {"encounter_rules", "general_rules"}:
        from datagen.knowledge.structure.natural_rules import rewrite
    elif row["id"].startswith("term/"):
        from datagen.knowledge.structure.natural_terms import rewrite
    else:
        from datagen.knowledge.structure.natural_modifiers import rewrite
    original = deepcopy(row["qa"])
    items = rewrite(row)
    indices_by_answer: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(original):
        indices_by_answer[item["answer"]].append(index)
    for item in items:
        if not item["fact_id"].startswith(row["id"] + "/"):
            item["fact_id"] = row["id"] + "/" + item["fact_id"]
        refs = item.get("source_qa_indices", [])
        expanded = set(refs)
        for index in refs:
            if type(index) is not int or not 0 <= index < len(original):
                raise ValueError(f"原事实索引超界：{row['id']}: {index}")
            expanded.update(indices_by_answer[original[index]["answer"]])
        item["source_qa_indices"] = sorted(expanded)
    row["metadata"].update(
        source_qa=original,
        natural_qa_version=VERSION,
        source_fact_index_space="source_qa",
    )
    row["qa"] = items
    row["metadata"]["qa_quality"] = validate_record(row)
    return row


def statistics(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for record in records:
        quality = validate_record(record)
        item = result.setdefault(
            record["category"],
            {
                "facts": 0,
                "qa": 0,
                "min_questions_per_fact": MIN_QUESTIONS,
                "short_answer_candidates": 0,
                "question_kinds": Counter(),
            },
        )
        for key in ("facts", "qa", "short_answer_candidates"):
            item[key] += quality[key]
        item["min_questions_per_fact"] = min(
            item["min_questions_per_fact"], quality["min_questions_per_fact"]
        )
        item["question_kinds"].update(quality["question_kinds"])
    for item in result.values():
        item["question_kinds"] = dict(item["question_kinds"])
        item["non_direct_qa"] = sum(
            value for key, value in item["question_kinds"].items() if key != "direct"
        )
    return result
