"""多样生成的字段语义、真实completion算式和额外应用配额；旧520只读。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter, defaultdict
from typing import Any

import pytest

from datagen.knowledge import diversity as d
from datagen.knowledge.prose import single_points
from eval.knowledge_exam import grade_question

Record = dict[str, Any]


@pytest.fixture(scope="module")
def entities() -> list[Record]:
    return d._read_jsonl(d.ROOT / "data/knowledge/v0/preview/facts.jsonl")


@pytest.fixture(scope="module")
def native() -> tuple[list[Record], list[Record]]:
    # 显式调用新接口，绝不读旧application_cases缓存或写入数据目录。
    from datagen.knowledge.diverse_applications import (
        application_cases,
        block_absorption_cases,
        common_rule_rows,
    )

    return application_cases() + block_absorption_cases(), common_rule_rows()


@pytest.fixture(scope="module")
def generated(
    entities: list[Record], native: tuple[list[Record], list[Record]]
) -> tuple[list[Record], list[Record]]:
    cases, rules = native
    return d.make_questions(entities, cases=cases, rule_rows=rules)


def test_old_520_attribute_errors_reproduced(entities: list[Record]) -> None:
    old = d._read_jsonl(d.ROOT / "data/knowledge/v0/diverse/preview/qa.jsonl")
    assert len(old) == 520
    audit = d.audit_field_semantics(entities, old)
    assert not audit["unsupported"]
    assert len(audit["errors"]) == audit["qa_error_count"] == 2
    assert audit["qa_rows"] == 520 and audit["qa_rows_checked"] == 392
    assert {row["id"] for row in audit["errors"]} == {
        "diverse/AEONGLASS/point/move.EBB_MOVE.block_gain/0",
        "diverse/AEONGLASS/point/move.EBB_MOVE.block_gain/5",
    }
    assert all(row["missing"] == ["格挡"] for row in audit["errors"])
    assert all(row["wrong"] == ["力量"] for row in audit["errors"])
    applications = [
        row for row in old if row["metadata"]["question_type"] == "application"
    ]
    assert len(applications) == 30
    assert (
        sum(
            bool(re.search("[＝=]", row["completion"][0]["content"]))
            for row in applications
        )
        == 4
    )


def test_all_source_fields_and_real_qa_pass(
    entities: list[Record], generated: tuple[list[Record], list[Record]]
) -> None:
    qa, _ = generated
    audit = d.audit_field_semantics(entities, qa)
    assert audit["passed"], audit["errors"]
    assert audit["point_count"] == 104
    assert audit["field_count"] == 57
    assert audit["question_checks"] == 1462
    assert audit["qa_rows"] == 568
    assert audit["qa_rows_checked"] == 422
    assert audit["qa_error_count"] == 0
    repaired = {row["id"]: row for row in qa}
    for variant in (0, 5):
        row = repaired[f"diverse/AEONGLASS/point/move.EBB_MOVE.block_gain/{variant}"]
        assert "格挡" in row["prompt"][1]["content"]
        assert "力量" not in row["prompt"][1]["content"]
        assert row["metadata"]["answer_value"] == 33
    assert all(len(row["questions"]) == 10 for row in audit["fields"])
    assert {row["category"] for row in audit["fields"]} == {
        "cards",
        "relics",
        "potions",
        "monsters",
    }
    for row in audit["fields"]:
        if row["field"].endswith(".block_gain"):
            assert row["meaning"] == "格挡增量"
            assert all(
                "格挡" in question and "力量" not in question
                for question in row["questions"]
            )


def test_constant_monster_fields_do_not_share_strength_ask(
    entities: list[Record],
) -> None:
    for entity in entities:
        if entity["category"] != "monsters":
            continue
        for point in single_points(entity):
            # 强制走原有缺陷的constant numeric分支，覆盖原本为进阶分段的字段。
            if not point["key"].endswith(
                (".damage_per_hit", ".block_gain", ".generated_wither", ".STRENGTH")
            ):
                continue
            numeric = {**point, "answer": 33}
            meaning = d.field_question_meaning("monsters", point["key"])
            questions = d.question_variants(entity, numeric)
            for question in questions:
                assert all(token in question for token in meaning["required"])
                assert all(token not in question for token in meaning["forbidden"])
                assert "时时" not in question


def test_unknown_fields_fail_closed_and_explicit_points_supported(
    entities: list[Record],
) -> None:
    entity = entities[0]
    point = single_points(entity)[0]
    audit = d.audit_field_semantics([entity], points_by_entity={entity["id"]: [point]})
    assert audit["passed"] and audit["point_count"] == 1
    unknown = {**point, "key": "unregistered_field"}
    audit = d.audit_field_semantics(
        [entity], points_by_entity={entity["id"]: [unknown]}
    )
    assert not audit["passed"]
    assert len(audit["unsupported"]) == 1
    with pytest.raises(ValueError, match="尚未登记"):
        d.field_question_meaning(entity["category"], unknown["key"])


def test_every_train_case_enters_natural_qa_outside_base_quota(
    native: tuple[list[Record], list[Record]],
    generated: tuple[list[Record], list[Record]],
) -> None:
    cases, _ = native
    qa, exam = generated
    applications = [
        row for row in qa if row["metadata"]["question_type"] == "application"
    ]
    expected = [case for case in cases if case["split"] == "train"]
    assert len(applications) == len(expected) == 48
    assert len(qa) == 520 + len(expected)
    assert {row["metadata"]["case_id"] for row in applications} == {
        case["id"] for case in expected
    }
    assert {row["metadata"]["category"] for row in applications} == {
        "cards",
        "potions",
        "monsters",
    }
    for row in applications:
        metadata = row["metadata"]
        assert metadata["format"] == "natural"
        assert metadata["answer_policy"] == "calculation_last_line"
        assert metadata["short_answer_eligible"] is False
        assert not d.short_answer_eligible(row)
        assert d.CALCULATION_INSTRUCTION in row["prompt"][0]["content"]
        completion = row["completion"][0]["content"]
        derivation, result, number = completion.rsplit("\n", 2)
        assert number == str(metadata["answer_value"])
        assert re.search("[＝=]", derivation)
        assert re.search("[＋+－−×*/]", derivation)
        assert re.search("[\u4e00-\u9fff]", derivation)
        assert str(metadata["answer_value"]) in result
        assert result.startswith("所以，") and result.endswith("。")
        assert "semantic_answer_text" not in metadata
    calc_exam = [row for row in exam if row["question_type"] == "application"]
    assert len(calc_exam) == sum(case["split"] == "exam" for case in cases) == 24
    for row in calc_exam:
        assert row["metadata"]["answer_policy"] == "calculation_last_line"
        assert row["answer_type"] == "number"
        assert type(row["answer"]) in (int, float)
        assert d.CALCULATION_INSTRUCTION in row["question"]
    # 纯记忆/选择题不增加计算评分policy。
    assert all(
        "answer_policy" not in row["metadata"]
        for row in exam
        if row["question_type"] != "application"
    )


def test_upgrade_pairs_survive_quota_and_echo_has_same_energy_pairs(
    generated: tuple[list[Record], list[Record]],
) -> None:
    qa, _ = generated
    pairs: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for row in qa:
        metadata = row["metadata"]
        if (
            metadata["question_type"] != "application"
            or "block_absorption" in metadata["case_id"]
        ):
            continue
        parameters = {
            key: value
            for key, value in metadata["parameters"].items()
            if key not in {"upgraded", "base_damage", "signed_base"}
        }
        pairs[(metadata["entity_id"], json.dumps(parameters, sort_keys=True))].append(
            row
        )
    assert len(pairs) == 18
    assert Counter(identity for identity, _ in pairs) == {
        "MEMENTO_MORI": 3,
        "PRECISE_CUT": 3,
        "REAVE": 3,
        "ANGER": 3,
        "ECHO_FORM": 6,
    }
    for rows in pairs.values():
        assert len(rows) == 2
        assert {row["metadata"]["upgraded"] for row in rows} == {False, True}
    echo = [rows for (identity, _), rows in pairs.items() if identity == "ECHO_FORM"]
    assert {
        rows[0]["metadata"]["parameters"]["initial_energy"] for rows in echo
    } == set(range(3, 9))
    for rows in echo:
        assert len({row["metadata"]["answer_value"] for row in rows}) == 1


def test_missing_formula_and_unmapped_entities_are_rejected(
    entities: list[Record], native: tuple[list[Record], list[Record]]
) -> None:
    cases, _ = native
    changed = copy.deepcopy(cases[:1])
    changed[0]["source"]["fixture"].pop("formula_check")
    changed[0]["answer_text"] = "只有结论，没有算式。"
    with pytest.raises(ValueError, match="缺少算式"):
        d.make_questions(entities, cases=changed)
    changed = copy.deepcopy(cases[:1])
    changed[0]["entity_id"] = "UNMAPPED"
    with pytest.raises(ValueError, match="应用实体未纳入"):
        d.make_questions(entities, cases=changed)


def test_numeric_rule_examples_also_keep_calculations(
    generated: tuple[list[Record], list[Record]],
) -> None:
    qa, _ = generated
    rules = [row for row in qa if row["metadata"]["question_type"] == "common_rule"]
    assert len(rules) == 18
    for row in rules:
        assert row["metadata"]["format"] == "natural"
        assert "＝" in row["completion"][0]["content"]
        lines = row["completion"][0]["content"].splitlines()
        assert lines[-2].startswith("所以，")
        assert lines[-1] == str(row["metadata"]["answer_value"])
        assert row["metadata"]["answer_policy"] == "calculation_last_line"


@pytest.mark.parametrize(
    ("question_type", "expected_count"), [("application", 48), ("common_rule", 18)]
)
def test_real_completions_pass_their_declared_grading_policy(
    generated: tuple[list[Record], list[Record]],
    question_type: str,
    expected_count: int,
) -> None:
    qa, _ = generated
    rows = [row for row in qa if row["metadata"]["question_type"] == question_type]
    assert len(rows) == expected_count
    for row in rows:
        metadata = row["metadata"]
        assert metadata["answer_policy"] == "calculation_last_line"
        item = {
            "answer": metadata["answer_value"],
            "answer_type": "number",
            "metadata": {"answer_policy": metadata["answer_policy"]},
        }
        content = row["completion"][0]["content"]
        grade = grade_question(content, item)
        assert grade == {
            "correct": True,
            "parsed_answer": metadata["answer_value"],
            "error": None,
        }, (row["id"], content, grade)
        # 删去裸数字即回到旧中文结论末行，确认本回归确实覆盖了原格式冲突。
        previous_content = content.rsplit("\n", 1)[0]
        previous_grade = grade_question(previous_content, item)
        assert previous_grade["correct"] is False
        assert previous_grade["error"]["type"] == "format_error"


def test_answer_text_fallback_strips_result_prefix() -> None:
    case = {
        "id": "schema_fixture",
        "answer": 9,
        "answer_text": "9点。5＋4＝9。",
        "source": {},
    }
    assert (
        d._calculation_answer(case)
        == "计算：按题目条件计算：5＋4＝9。\n所以，本题的结果为9。\n9"
    )


def test_default_application_loader_calls_native_not_stale_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import datagen.knowledge.diverse_applications as module

    marker = [{"new_interface": True}]
    monkeypatch.setattr(module, "application_cases", lambda: marker)
    assert d._application_data("application_cases") is marker
