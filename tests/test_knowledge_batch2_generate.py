"""第二批标量格式、完整清单、原源码排版和数据卡。"""

import copy
import json
from typing import Any

import pytest

from datagen.knowledge.batch2.generate import (
    _compact_document,
    pack_domain,
    summarize,
    validate_domain,
)
from datagen.knowledge.batch2.reporting import render_data_card, render_preview


def miniature(category: str = "powers", count: int = 15) -> dict[str, Any]:
    entities = []
    for i in range(count):
        qa = [
            {
                "question": f"这个机制的触发过程怎样，情境{j}？",
                "answer": "数值按数量相加。",
            }
            for j in range(4)
        ]
        qa += [
            {
                "question": f"从{j}层再增加2层，有多少层？",
                "answer": f"共{j + 2}层。",
                "answer_value": j + 2,
            }
            for j in range(4)
        ]
        qa += [
            {
                "question": f"对第{j}种情形，应选择哪条叠加规则？",
                "answer": "相加。",
                "options": ["覆盖", "相加", "取小", "翻倍"],
                "answer_value": "B",
            }
            for j in range(2)
        ]
        entities.append(
            {
                "category": category,
                "entity_id": f"TEST_{i}",
                "name": f"测试状态{i}",
                "document": "# 测试状态\n层数按数量相加。\n来源.rs\n```rust\nfn f() {\n    let x = 2;\n}\n```",
                "qa": qa,
                "exams": [
                    {"question": "从三层增加四层，应填多少？", "answer": 7},
                    {
                        "question": "哪条记录符合叠加规则？",
                        "options": ["相加", "覆盖", "取小", "翻倍"],
                        "answer": "A",
                    },
                ],
                "evidence": [{"path": "生产源码.rs", "line": 1}],
                "audit": {
                    "support_level": "engine",
                    "check_summary": {
                        "engine_checks": 2,
                        "engine_passed": 2,
                        "source_checks": 4,
                        "source_passed": 4,
                    },
                },
            }
        )
    return {
        "entities": entities,
        "inventory": [e["entity_id"] for e in entities],
        "pending": [],
    }


def test_format_only_scalar_answers_and_keep_explanations_natural():
    domain = miniature()
    validate_domain("powers", domain)
    packed = pack_domain(domain)
    formatted = [r for r in packed["qa"] if r["metadata"]["format_instruction"]]
    assert len(formatted) == 45
    assert any(r["metadata"]["answer_value"] in tuple("ABCD") for r in formatted)
    for row in formatted:
        text = row["completion"][0]["content"]
        value = (
            next(iter(json.loads(text).values()))
            if row["metadata"]["response_format"].startswith("json_")
            else text
        )
        expected = row["metadata"]["answer_value"]
        assert value == expected or value == str(expected)
        assert "中文回答" not in row["prompt"][1]["content"]
    for row in packed["qa"]:
        if row["metadata"]["question_evidence"].get("answer_value") is None:
            assert not row["metadata"]["format_instruction"]
            assert not row["completion"][0]["content"].startswith("{")
    assert any("A. 覆盖\nB. 相加" in r["prompt"][1]["content"] for r in packed["qa"])


def test_numeric_format_training_uses_json_number():
    row = next(
        r for r in pack_domain(miniature())["qa"] if r["metadata"]["format_instruction"]
    )
    content = row["completion"][0]["content"]
    if row["metadata"]["response_format"].startswith("json_"):
        assert type(next(iter(json.loads(content).values()))) is int
    else:
        assert content.isdecimal()


def test_explanation_only_questions_are_never_wrapped_to_hit_ratio():
    domain = miniature()
    for entity in domain["entities"]:
        entity["qa"] = entity["qa"][:4]
    assert not any(
        r["metadata"]["format_instruction"] for r in pack_domain(domain)["qa"]
    )


@pytest.mark.parametrize(
    "defect", ["identifier", "overlap", "options", "evidence", "missing_entity"]
)
def test_invalid_material_is_rejected(defect):
    domain = miniature()
    entity = domain["entities"][0]
    if defect == "identifier":
        entity["qa"][0]["answer"] = "STRENGTH_POWER"
    elif defect == "overlap":
        entity["exams"][0]["question"] = entity["qa"][0]["question"]
    elif defect == "options":
        entity["exams"][1]["options"][3] = "相加"
    elif defect == "evidence":
        entity["evidence"] = []
    else:
        domain["inventory"] = []
    with pytest.raises(ValueError):
        validate_domain("powers", domain)


@pytest.mark.parametrize("answer", [float("nan"), float("inf"), float("-inf"), True])
def test_nonfinite_or_boolean_numeric_labels_are_rejected(answer):
    domain = miniature()
    domain["entities"][0]["exams"][0]["answer"] = answer
    with pytest.raises(ValueError, match="有限数值"):
        validate_domain("powers", domain)


def test_event_and_gravity_exclusions():
    from sim.env import EXCLUDED_EVENT_IDS

    events = miniature("events")
    events["entities"][0]["entity_id"] = EXCLUDED_EVENT_IDS[0]
    events["inventory"][0] = EXCLUDED_EVENT_IDS[0]
    with pytest.raises(ValueError, match="排除事件"):
        validate_domain("events", events)
    powers = miniature()
    powers["entities"][0]["entity_id"] = "GRAVITY"
    powers["inventory"][0] = "GRAVITY"
    with pytest.raises(ValueError, match="引力"):
        validate_domain("powers", powers)


def test_full_scope_accepts_source_only_entities_without_calculations():
    domain = miniature(count=264)
    for entity in domain["entities"]:
        entity["qa"] = entity["qa"][:4]
        entity["exams"] = []
    validate_domain("powers", domain, full=True)
    domain["entities"].pop()
    with pytest.raises(ValueError, match="不完整"):
        validate_domain("powers", domain, full=True)


def test_source_layout_and_file_boundaries_are_preserved_exactly():
    doc = '# 状态\n来源甲.rs\n```rust\nfn a() {\n    let x = "空格  保留";\n}\n```\n来源乙.rs\n```rust\nfn b() {\n    let y = 2;\n}\n```'
    assert _compact_document(doc) == doc


def test_evidence_references_resolve_to_full_entity_record():
    domain = miniature()
    domain["entities"][0]["evidence"][0]["code"] = "完整源码只保存一次"
    ref = pack_domain(domain)["qa"][0]["metadata"]["answer_sources"][0]
    assert ref["evidence_file"] == "powers/entities.jsonl"
    assert ref["entity_id"] == domain["entities"][0]["entity_id"]
    assert (
        domain["entities"][0]["evidence"][ref["evidence_index"]]["code"]
        == "完整源码只保存一次"
    )
    assert "code" not in ref


def test_full_records_keep_manual_examples_out_of_training():
    domain = miniature()
    domain["entities"][0]["entity_id"] = "BARRICADE"
    packed = pack_domain(domain, full=True)
    assert not packed["entity_documents"][0]["metadata"]["training_eligible"]
    assert packed["entity_documents"][1]["metadata"]["training_eligible"]
    assert all(not r["metadata"]["training_eligible"] for r in packed["exam"])


def test_each_fact_actually_trains_four_to_six_variants_after_holdout():
    from datagen.knowledge.batch2.generate import NATURAL_VERSION
    from datagen.knowledge.batch2.qa_natural import training_variant_audit

    domain = miniature()
    domain["question_revision"] = NATURAL_VERSION
    domain["entities"][0]["entity_id"] = "BARRICADE"
    for entity in domain["entities"]:
        entity["qa"] = [
            {
                "question": f"条件{i}下还剩几层？",
                "answer": "两层。",
                "answer_value": 2,
                "fact_id": "sum",
                "question_style": "scenario",
            }
            for i in range(6)
        ]
    packed = pack_domain(domain, full=True)
    stats = training_variant_audit(packed["qa"], require=True)
    assert stats["min_training_variants"] == 4
    assert stats["max_training_variants"] == 6
    held = [r for r in packed["qa"] if not r["metadata"]["training_eligible"]]
    assert len(held) == 2
    assert all(r["metadata"]["human_review_example"] for r in held)


def test_summary_report_and_data_card(tmp_path):
    domain = miniature()
    packed = pack_domain(domain)
    stats = summarize("powers", domain, packed, len)
    summary = {
        "artifact_scope": "human_preview",
        "categories": {"powers": stats},
        "qa": 150,
        "format_qa": 45,
        "excluded": [
            {
                "entity_id": "GRAVITY",
                "name": "引力",
                "reason": "没有获得途径和生产机制引用。",
            }
        ],
    }
    report = render_preview({"powers": domain}, {"powers": packed}, summary)
    assert report.count("### 闭卷题") == 2
    assert "fn f() {\n    let x = 2;\n}" in report
    assert "TEST_" not in report
    assert "仅合并行间空白" not in report
    card = render_data_card({"powers": domain}, summary, output=tmp_path)
    assert "30／30" in card and "60／60" in card
    assert "引力" in card


def test_packing_does_not_mutate_domain():
    domain = miniature()
    before = copy.deepcopy(domain)
    pack_domain(domain)
    assert domain == before
