"""自然问答配比、模板隔离、紧凑预览和元数据边界。"""

import copy
import json
import re
from collections import Counter
from typing import Any

import pytest

from datagen.knowledge.generate import (
    HERE,
    ROOT,
    SHOW_IDS,
    SYSTEM,
    _choice_row,
    _distribution,
    length_stats,
    make_questions,
    open_questions,
    qa_row,
    templates,
    training_text,
    validate_fact_coverage,
)


@pytest.fixture(scope="module")
def entities():
    from datagen.knowledge.facts import sample_facts

    return sample_facts()


@pytest.fixture(scope="module")
def generated(entities):
    return make_questions(entities)


def miniature_entities() -> list[dict[str, Any]]:
    return [
        {
            "id": "TEST_CARD",
            "category": "cards",
            "facts": [
                {"key": "damage", "value": 9, "variant": "base"},
                {"key": "damage", "value": 11, "variant": "upgraded"},
            ],
        }
    ]


def miniature_monster() -> dict[str, Any]:
    return {
        "id": "TEST_MONSTER",
        "category": "monsters",
        "facts": [
            {"key": key, "value": value, "ascension": a}
            for a in range(11)
            for key, value in (("hp", 20 + a), ("damage", 6 + a))
        ],
    }


@pytest.mark.parametrize("variant", ["base", "upgraded"])
def test_missing_card_variant_is_rejected(variant):
    entity = miniature_entities()[0]
    entity["facts"] = [f for f in entity["facts"] if f["variant"] != variant]
    with pytest.raises(ValueError, match="缺少基础或升级"):
        validate_fact_coverage(entity)


@pytest.mark.parametrize("ascension", range(11))
def test_missing_monster_ascension_is_rejected(ascension):
    entity = miniature_monster()
    entity["facts"] = [f for f in entity["facts"] if f["ascension"] != ascension]
    with pytest.raises(ValueError, match="必须覆盖进阶0—10"):
        validate_fact_coverage(entity)


@pytest.mark.parametrize("variant", ["base", "upgraded"])
def test_card_variant_field_mismatch_is_rejected(variant):
    entity = miniature_entities()[0]
    entity["facts"].append({"key": "block", "value": 3, "variant": variant})
    with pytest.raises(ValueError, match="事实字段不一致"):
        validate_fact_coverage(entity)


@pytest.mark.parametrize("ascension", range(11))
def test_monster_ascension_field_mismatch_is_rejected(ascension):
    entity = miniature_monster()
    entity["facts"] = [
        f
        for f in entity["facts"]
        if not (f["ascension"] == ascension and f["key"] == "damage")
    ]
    with pytest.raises(ValueError, match="事实字段不一致"):
        validate_fact_coverage(entity)


def test_template_sets_do_not_overlap():
    train = {v for values in templates("train").values() for v in values}
    exam = {v for values in templates("exam").values() for v in values}
    assert train.isdisjoint(exam)
    assert len(templates("train")["introduction"]) >= 3


def test_training_answers_are_natural_language_and_sources_stay_metadata(generated):
    qa, exam = generated
    forbidden = re.compile(
        r"\b(?:[A-Z][A-Z0-9]*_\w+|base_damage|executed_damage|AnyEnemy|Attack|Power|Skill)\b"
    )
    boilerplate = (
        "已核验",
        "独立战斗",
        "无遗物",
        "本片段",
        "应填什么",
        "牌面值",
        "v0.111.0",
    )
    for row in qa:
        question = row["prompt"][1]["content"]
        answer = row["completion"][0]["content"]
        assert row["prompt"][0]["content"] == SYSTEM
        assert not answer.startswith(("{", "["))
        assert re.search(r"[\u4e00-\u9fff]", answer)
        assert row["metadata"]["answer_sources"]
        assert not forbidden.search(question + answer), row["id"]
        assert not any(s in question + answer for s in boilerplate), row["id"]
        assert "engine_execution" not in training_text(row)
        assert "answer_sources" not in training_text(row)
    assert {r["prompt"][1]["content"] for r in qa}.isdisjoint(
        {r["question"] for r in exam}
    )
    for row in exam:
        assert not forbidden.search(row["question"]), row["id"]
        assert not any(s in row["question"] for s in boilerplate), row["id"]


def test_balanced_per_entity_question_counts_and_nonzero_points(generated):
    qa, exam = generated
    counts = Counter(r["metadata"]["entity_id"] for r in qa)
    assert len(counts) == 20
    assert all(8 <= n <= 15 for n in counts.values()), counts
    types = Counter(
        (r["metadata"]["entity_id"], r["metadata"]["question_type"]) for r in qa
    )
    assert all(types[(key, "introduction")] >= 3 for key in counts)
    assert all(types[(key, "reverse")] >= 1 for key in counts)
    cards = {
        r["metadata"]["entity_id"] for r in qa if r["metadata"]["category"] == "cards"
    }
    assert all(types[(key, "application")] >= 1 for key in cards)
    categories = Counter(r["metadata"]["category"] for r in qa)
    assert categories["cards"] == max(categories.values())
    assert max(categories.values()) <= 1.6 * min(categories.values())
    assert all(
        not (
            type(r["metadata"].get("answer_value")) in (int, float)
            and r["metadata"]["answer_value"] == 0
        )
        for r in qa
        if r["metadata"]["question_type"] == "single_point"
    )
    exam_counts = Counter(r["entity_id"] for r in exam)
    assert set(exam_counts) == set(counts)
    assert all(2 <= n <= 4 for n in exam_counts.values()), exam_counts
    assert _distribution(qa, training=True)["zero_answers"]["fraction"] < 0.05


def test_exam_four_real_distinct_options_and_numeric_answers(generated):
    _, exam = generated
    for row in exam:
        if "choices" in row:
            assert set(row["choices"]) == set("ABCD")
            assert len(set(row["choices"].values())) == 4
            assert row["answer"] in row["choices"]
        else:
            assert type(row["answer"]) in (int, float)
        assert row["metadata"]["answer_sources"]


def test_manual_open_questions_have_natural_prompt_and_no_auto_grade(entities):
    rows = open_questions(entities)
    assert len(rows) == 8
    assert Counter(r["category"] for r in rows) == dict.fromkeys(
        ("cards", "relics", "potions", "monsters"), 2
    )
    for row in rows:
        assert row["auto_grade"] is False
        assert "answer" not in row
        assert row["reference_answer"]
        assert "JSON" not in row["messages"][0]["content"]


def test_choice_rejects_less_than_three_distinct_real_distractors(entities):
    with pytest.raises(ValueError, match="干扰项"):
        _choice_row(
            entities[0], "fixture", "问题？", "对", ["错", "错"], "introduction", []
        )


def test_choice_seed_varies_by_entity_and_is_reproducible(entities):
    answers = []
    for entity in entities:
        row = _choice_row(
            entity,
            "introduction",
            "问题？",
            "正确",
            ["真实值甲", "真实值乙", "真实值丙"],
            "introduction",
            [],
        )
        assert row == _choice_row(
            entity,
            "introduction",
            "问题？",
            "正确",
            ["真实值甲", "真实值乙", "真实值丙"],
            "introduction",
            [],
        )
        answers.append(row["answer"])
    assert len(set(answers)) == 4
    assert max(Counter(answers).values()) <= 10


def test_reverse_upgraded_echo_has_distinct_effect_and_no_name_leak(generated):
    rows = [
        r
        for r in generated[0]
        if r["metadata"]["entity_id"] == "ECHO_FORM"
        and r["metadata"]["question_type"] == "reverse"
    ]
    assert len(rows) == 2
    assert rows[0]["prompt"][1]["content"] != rows[1]["prompt"][1]["content"]
    assert "虚无" in rows[0]["prompt"][1]["content"]
    assert all("回响形态" not in r["prompt"][1]["content"] for r in rows)


def test_zero_ratio_uses_actual_numeric_answer_not_zero_mentions(entities):
    row = qa_row(
        "fixture",
        entities[0],
        "费用？",
        "这是一张0费牌。",
        [{"kind": "fixture"}],
        "single_point",
        0,
    )
    other = copy.deepcopy(row)
    other["metadata"]["answer_value"] = None
    assert _distribution([row, other], training=True)["zero_answers"] == {
        "numerator": 1,
        "denominator": 2,
        "fraction": 0.5,
    }


def test_hidden_seed_evidence_matches_production_source():
    for seed in json.loads((HERE / "hidden_seeds.json").read_text()):
        source = seed["source"]
        excerpt = "\n".join(
            (ROOT / source["path"])
            .read_text()
            .splitlines()[source["start_line"] - 1 : source["end_line"]]
        )
        assert source["evidence"] in excerpt
        assert seed["choices"][seed["answer"]] == seed["answer_text"]


def test_length_statistics():
    assert length_stats([4, 1, 3, 2]) == {
        "n": 4,
        "min": 1,
        "median": 3,
        "p95": 4,
        "max": 4,
        "total": 10,
    }


def test_preview_artifacts_if_generated():
    directory = ROOT / "data/knowledge/v0/preview"
    if not directory.exists():
        return
    report = json.loads((directory / "report.json").read_text())
    assert report["length_tokens"]["entity_documents"]["n"] == 20
    assert report["length_tokens"]["entity_documents"]["p95"] < 10000
    assert report["length_tokens"]["engine_documents"]["max"] <= 6000
    manifests = json.loads((directory / "config_manifests.json").read_text())
    assert len({m["qa_sha256"] for m in manifests.values()}) == 1
    preview = (ROOT / "log/提示词预览/知识数据样例_v0.md").read_text()
    assert preview.count("### 训练问答") == 8
    assert preview.count("### 闭卷题") == 8
    assert "### 开放题（人工阅读）" in preview
    assert len(preview.encode()) < 220000
    docs = [
        json.loads(line)
        for line in (directory / "entity_documents.jsonl").read_text().splitlines()
    ]
    shown = {key for ids in SHOW_IDS.values() for key in ids}
    assert len(shown) == 8
    for doc in docs:
        if doc["metadata"]["entity_id"] in shown:
            assert doc["text"] in preview
