"""从完整问法候选中按事实、问法类型选择少量训练行。"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

SEED = 62417
PER_FACT = 5


def select(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["metadata"]["fact_id"]].append(row)
    chosen_ids: set[str] = set()
    used_questions: set[str] = set()
    for fact_id, candidates in groups.items():
        if len(candidates) < PER_FACT:
            raise ValueError(f"事实候选不足：{fact_id}")
        shuffled = candidates.copy()
        random.Random(f"structure-train:{SEED}:{fact_id}").shuffle(shuffled)
        chosen: list[dict[str, Any]] = []

        def take(
            pool: list[dict[str, Any]],
            only_fresh: bool = False,
            *,
            chosen: list[dict[str, Any]] = chosen,
        ) -> None:
            remaining = [row for row in pool if row["id"] not in chosen_ids]
            if not remaining or len(chosen) == PER_FACT:
                return
            fresh = [
                row
                for row in remaining
                if row["prompt"][-1]["content"] not in used_questions
            ]
            if only_fresh and not fresh:
                return
            row = (fresh or remaining)[0]
            chosen.append(row)
            chosen_ids.add(row["id"])
            used_questions.add(row["prompt"][-1]["content"])

        # 有直接解释时先保留一条，再尽量保留不同问法；不以通用前缀增加行数。
        direct = [
            row for row in shuffled if row["metadata"]["question_kind"] == "direct"
        ]
        take(
            [row for row in direct if row["metadata"]["answer_type"] == "explanation"]
            or direct,
            only_fresh=True,
        )
        for kind in ("boolean", "scenario", "comparison", "reverse"):
            take(
                [row for row in shuffled if row["metadata"]["question_kind"] == kind],
                only_fresh=True,
            )
        while len(chosen) < PER_FACT:
            non_direct = sum(
                row["metadata"]["question_kind"] != "direct" for row in chosen
            )
            pool = (
                [
                    row
                    for row in shuffled
                    if row["metadata"]["question_kind"] != "direct"
                ]
                if non_direct < 2
                else shuffled
            )
            before = len(chosen)
            take(pool)
            if len(chosen) == before:
                raise ValueError(f"不能为事实选择足够的不同问法：{fact_id}")
        if sum(row["metadata"]["question_kind"] != "direct" for row in chosen) < 2:
            raise ValueError(f"事实缺少反向、比较或情境训练问法：{fact_id}")
    training = [row for row in rows if row["id"] in chosen_ids]
    unused = [row for row in rows if row["id"] not in chosen_ids]
    for row in training:
        row["metadata"].update(
            training_eligible=True, template_split="train", selected_for_training=True
        )
    for row in unused:
        row["metadata"].update(
            training_eligible=False,
            template_split="template_pool",
            selected_for_training=False,
        )
    return training, unused


def statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for row in rows:
        category = row["metadata"]["category"]
        item = result.setdefault(
            category,
            {
                "qa": 0,
                "facts": Counter(),
                "short_answer_candidates": 0,
                "question_kinds": Counter(),
            },
        )
        item["qa"] += 1
        item["facts"][row["metadata"]["fact_id"]] += 1
        item["question_kinds"][row["metadata"]["question_kind"]] += 1
        item["short_answer_candidates"] += (
            row["metadata"]["answer_type"] != "explanation"
        )
    for item in result.values():
        counts = item["facts"]
        item["min_questions_per_fact"] = min(counts.values())
        item["max_questions_per_fact"] = max(counts.values())
        item["facts"] = len(counts)
        item["question_kinds"] = dict(item["question_kinds"])
        item["non_direct_qa"] = sum(
            n for kind, n in item["question_kinds"].items() if kind != "direct"
        )
    return result
