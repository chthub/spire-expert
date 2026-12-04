"""六候选与四至六个实际训练变体、短格式以及来源冻结。"""

import copy
import json
import random
from types import SimpleNamespace
from typing import Any

import pytest

from datagen.knowledge.batch2 import qa_natural
from datagen.knowledge.batch2.answer_format import format_short, short_answer


def base() -> dict[str, Any]:
    return {
        "entities": [
            {
                "entity_id": "TEST",
                "name": "示例状态",
                "category": "powers",
                "document": "原文",
                "qa": [{"question": "原题？", "answer": "原答案。"}],
                "exams": [{"question": "闭卷另题？", "answer": 1}],
                "evidence": [{"source": 1}],
                "audit": {"check_summary": {"source_checks": 1}},
            }
        ],
        "inventory": ["TEST"],
        "pending": [],
    }


def revised(entity, *, n=6):
    result = copy.deepcopy(entity)
    result["qa"] = [
        {
            "question": f"情境{i}下示例状态还有几层？",
            "answer": "两层。",
            "fact_id": "sum",
            "question_style": "scenario",
            "short_answer": 2,
            "answer_kind": "number",
        }
        for i in range(n)
    ]
    return result


def test_rewrite_keeps_original_qa_for_idempotent_regeneration(monkeypatch):
    monkeypatch.setattr(
        qa_natural.importlib,
        "import_module",
        lambda _: SimpleNamespace(rewrite_entity=revised),
    )
    original = base()
    result = qa_natural.rewrite_domain("powers", original)
    assert result["entities"][0]["qa_basis"] == original["entities"][0]["qa"]
    assert qa_natural.rewrite_domain("powers", result) == result
    assert original["entities"][0]["qa"][0]["question"] == "原题？"


@pytest.mark.parametrize(
    "defect", ["count", "duplicate", "boilerplate", "exam", "frozen"]
)
def test_bad_naturalization_is_rejected(monkeypatch, defect):
    def bad(entity):
        result = revised(entity, n=5 if defect == "count" else 6)
        if defect == "duplicate":
            result["qa"][1]["question"] = result["qa"][0]["question"]
        elif defect == "boilerplate":
            result["qa"][0]["question"] = "谈到示例状态，我有个问题：具体规则是什么？"
        elif defect == "exam":
            result["qa"][0]["question"] = "闭卷另题？"
        elif defect == "frozen":
            result["evidence"] = []
        return result

    monkeypatch.setattr(
        qa_natural.importlib,
        "import_module",
        lambda _: SimpleNamespace(rewrite_entity=bad),
    )
    with pytest.raises(ValueError):
        qa_natural.rewrite_domain("powers", base())


def rows(train_count: int) -> list[dict[str, Any]]:
    return [
        {
            "id": str(i),
            "metadata": {
                "entity_id": "TEST",
                "fact_id": "sum",
                "training_eligible": i < train_count,
            },
            "prompt": [{"role": "user", "content": f"不同问法{i}？"}],
        }
        for i in range(6)
    ]


@pytest.mark.parametrize("count", [4, 5, 6])
def test_actual_training_counts_accept_four_to_six(count):
    stats = qa_natural.training_variant_audit(rows(count), require=True)
    assert stats["min_training_variants"] == count
    assert stats["max_training_variants"] == count


def test_random_examples_are_physically_excluded_without_erasing_facts():
    from datagen.knowledge.batch2.generate import random_samples

    records = []
    for fact in range(10):
        for row in rows(4 if fact == 0 else 6):
            row["id"] = f"{fact}.{row['id']}"
            row["metadata"].update(category="powers", fact_id=str(fact))
            records.append(row)
    duplicate = copy.deepcopy(records)
    sample = random_samples(records, holdout=True)
    assert len(sample["rows"]) == 4
    assert [r["id"] for r in sample["rows"]] == [
        r["id"] for r in random_samples(duplicate, holdout=True)["rows"]
    ]
    assert all(
        not r["metadata"]["training_eligible"] and r["metadata"]["human_review_example"]
        for r in sample["rows"]
    )
    train = [r for r in records if r["metadata"]["training_eligible"]]
    assert len(train) == 54
    assert not ({r["id"] for r in train} & {r["id"] for r in sample["rows"]})
    qa_natural.training_variant_audit(records, require=True)


def test_shared_review_question_cannot_reenter_training_in_other_format():
    from datagen.knowledge.batch2.generate import reserve_review_duplicates

    first, second = rows(6), rows(6)
    for group, name in ((first, "FIRST"), (second, "SECOND")):
        for i, row in enumerate(group):
            row["metadata"].update(
                entity_id=name, base_question=f"原题{i}？", human_review_example=False
            )
    first[0]["metadata"].update(training_eligible=False, human_review_example=True)
    second[0]["prompt"][0]["content"] += "只输出JSON。"
    assert reserve_review_duplicates({"powers": {"qa": first + second}}) == 1
    assert not second[0]["metadata"]["training_eligible"]
    qa_natural.training_variant_audit(first + second, require=True)


def test_different_format_instructions_do_not_count_as_different_questions():
    candidates = rows(6)
    for row in candidates:
        row["metadata"]["base_question"] = "同一道原题？"
    with pytest.raises(ValueError, match="独特问法"):
        qa_natural.training_variant_audit(candidates, require=True)


def test_candidates_are_not_mistaken_for_actual_training():
    with pytest.raises(ValueError, match="实际入训"):
        qa_natural.training_variant_audit(rows(3), require=True)


@pytest.mark.parametrize(
    "kind,value",
    [
        ("number", 11),
        ("name", "燃烧之血"),
        ("names", ["力量", "敏捷"]),
        ("boolean", "否"),
        ("choice", "B"),
    ],
)
def test_short_answer_formats_are_varied_and_typed(kind, value):
    item = {
        "short_answer": value,
        "answer_kind": kind,
        **({"options": ["一", "二", "三", "四"]} if kind == "choice" else {}),
    }
    rng = random.Random(20261116)
    formatted = [format_short("问题？", item, rng) for _ in range(40)]
    assert {mode.split("_")[0] for _, _, mode in formatted} == {"direct", "json"}
    for _, answer, mode in formatted:
        if mode.startswith("json_"):
            assert list(json.loads(answer).values()) == [value]
        elif isinstance(value, list):
            assert answer == "、".join(value)
        else:
            assert answer == str(value)


@pytest.mark.parametrize(
    "item",
    [
        {"answer": "这里有一段需要解释的长回答。"},
        {"short_answer": "不能叠加，只会覆盖。", "answer_kind": "name"},
        {"short_answer": ["名称"] * 9, "answer_kind": "names"},
        {"short_answer": True, "answer_kind": "number"},
    ],
)
def test_long_or_explanatory_answers_never_get_format_instructions(item):
    assert short_answer(item) is None
    with pytest.raises(ValueError):
        format_short("问题？", item, random.Random(25))
