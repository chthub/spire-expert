"""新520QA静态审计：证据正文、条件留出、配对与格式结构。"""

import json

import pytest

from train.sft.knowledge.diverse_coverage import (
    DATA,
    FROZEN,
    Corpus,
    app_answer,
    audit_model_errors,
    match_parameters,
    read_rows,
    rendered_application_correct,
    run,
    singleton_answer_semantics,
    structure,
    text_of,
)


@pytest.fixture(scope="module")
def corpus():
    return Corpus(
        read_rows(DATA / "qa.jsonl"), read_rows(DATA / "entity_documents.jsonl")
    )


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    output = tmp_path_factory.mktemp("diverse-coverage")
    result = run(DATA, output)
    return result, json.loads((output / "coverage.json").read_text()), output


def test_all_224_rows_use_set_plus_id_without_overwrite(report):
    _, data, _ = report
    rows = data["questions"]
    assert len(rows) == 224
    assert len({(row["set_name"], row["id"]) for row in rows}) == 224
    assert sum(row["set_name"] == "old107" for row in rows) == 107
    assert sum(row["set_name"] == "paired107" for row in rows) == 107
    assert sum(row["set_name"] == "transfer10" for row in rows) == 10
    assert (
        sum(
            row["set_name"] == "old107" and row["scope"] == "trained_entity"
            for row in rows
        )
        == 99
    )


def test_four_original_a_gaps_really_filled_by_actual_qa(report):
    _, data, _ = report
    gaps = data["summary"]["old_a_gaps_filled"]
    assert len(gaps) == 4
    for row in data["questions"]:
        if row["set_name"] == "old107" and row["id"] in gaps:
            assert row["coverage"] == "c"
            assert any(
                identifier.startswith("diverse/rule/common_rules.")
                for identifier in row["evidence_qa_ids"]
            )
            assert row["missing_fact"] is None


def test_removed_block_absorption_evidence_is_not_silently_reused(report):
    _, data, _ = report
    old = {row["id"]: row for row in data["questions"] if row["set_name"] == "old107"}
    for identifier in (
        "exam/FIRE_POTION/application",
        "exam/REAVE/application",
        "explanation/fire_respects_block/exam",
    ):
        row = old[identifier]
        assert row["previous_coverage"] == "c"
        assert row["coverage"] == "a"
        assert "1比1" in row["missing_fact"]
        assert row["previous_training_evidence_not_current_training"]
    assert data["summary"]["old99"]["coverage_counts"] == {"a": 9, "b": 7, "c": 83}


def test_revised_exhaust_question_has_new_fact_dependency(report):
    _, data, _ = report
    rows = {
        row["set_name"]: row
        for row in data["questions"]
        if row["id"] == "explanation/memento_discard_events/exam"
    }
    assert rows["old107"]["coverage"] == "c"
    assert rows["paired107"]["coverage"] == "a"
    assert "事件边界" in rows["paired107"]["missing_fact"]


def test_parameter_seen_is_separate_from_fact_covered(report):
    _, data, _ = report
    old = {row["id"]: row for row in data["questions"] if row["set_name"] == "old107"}
    assert old["explanation/block_ignores_dexterity_frail/exam"]["coverage"] == "c"
    assert (
        old["explanation/block_ignores_dexterity_frail/exam"]["seen_parameters"]
        is False
    )
    assert (
        old["explanation/precise_signed_before_strength/exam"]["seen_parameters"]
        is True
    )
    assert data["summary"]["old99"]["calculation_or_counting_cases"] == 37
    assert data["summary"]["old99"]["seen_full_parameters"] == 3
    assert data["summary"]["old20_application_conditions"]["seen_full_parameters"] == 2


def test_transfer10_all_parameters_held_out_and_not_training_evidence(report):
    _, data, _ = report
    rows = [row for row in data["questions"] if row["set_name"] == "transfer10"]
    assert all(row["coverage"] == "c" for row in rows)
    assert all(row["seen_parameters"] is False for row in rows)
    for row in rows:
        assert row["id"] not in row["evidence_qa_ids"]
        assert all(
            identifier.startswith("diverse/") and "/transfer/" not in identifier
            for identifier in row["evidence_qa_ids"]
        )


def test_all_evidence_quotes_are_in_actual_messages_or_doc_text(report, corpus):
    _, data, _ = report
    rows_by_id = {row["id"]: row for row in corpus.qa + corpus.docs}
    for row in data["questions"]:
        for ref in row["evidence_qa"] + row["evidence_docs"]:
            assert ref["file"] in {"qa.jsonl", "entity_documents.jsonl"}
            assert ref["quote"] in text_of(rows_by_id[ref["id"]])
        assert row["why"] and row["neededfact"]
        assert row["model_error_attribution"] == "pending_model_reply"


def test_format156_and_instruction_diversity(corpus):
    stats = structure(corpus)
    assert stats["qa_count"] == 520
    assert stats["entity_document_count"] == 20
    assert stats["unique_ids"] == 520
    assert all(row["n"] == 26 for row in stats["per_entity"])
    assert stats["format_counts"] == {
        "natural": 364,
        "boolean": 39,
        "choice": 39,
        "json": 39,
        "number": 39,
    }
    assert stats["short_format_fraction"]["numerator"] == 156
    assert stats["short_format_fraction"]["denominator"] == 520
    assert stats["format_errors"] == []
    assert stats["instruction_locations"] == {"system": 77, "user": 79}
    assert all(
        len(variants) == 4 for variants in stats["instruction_variants"].values()
    )


def test_echo_is_not_same_energy_paired_and_precise_derived_base_ignored(corpus):
    stats = structure(corpus)
    assert stats["pairing_totals"] == {
        "matched_planned_groups": 12,
        "planned_groups": 15,
        "satisfied_cards": 4,
        "cards": 5,
    }
    pairing = {row["entity_id"]: row for row in stats["five_card_upgrade_pairing"]}
    assert pairing["ECHO_FORM"]["matched_upgrade_groups"] == 0
    assert pairing["PRECISE_CUT"]["matched_upgrade_groups"] == 3
    assert all(row["base"] == 3 and row["upgraded"] == 3 for row in pairing.values())


def test_echo_transfer_new_energies_but_upgrade_confounded(report):
    _, data, _ = report
    info = data["summary"]["echo_transfer_condition_audit"]
    assert info["training_base_energy"] == [3, 5, 7]
    assert info["training_upgraded_energy"] == [4, 6, 8]
    assert info["transfer_base_energy"] == [9]
    assert info["transfer_upgraded_energy"] == [10]
    assert info["transfer_held_out"]
    assert info["transfer_same_energy_upgrade_pairs"] == 0
    assert info["energy_upgrade_parity_correlation_retained"]


def test_actual_30_application_answers_independently_recomputed(corpus):
    applications = [
        row for row in corpus.qa if row["metadata"]["question_type"] == "application"
    ]
    assert len(applications) == 30
    assert (
        sum(row["metadata"]["question_type"] == "common_rule" for row in corpus.qa)
        == 18
    )
    for row in applications:
        expected = app_answer(row)
        assert row["metadata"]["answer_value"] == expected
        assert rendered_application_correct(row, expected)


def test_question_attribute_errors_and_mechanical_phrasing_not_conflated(corpus):
    stats = structure(corpus)
    assert {row["id"] for row in stats["attribute_question_errors"]} == {
        "diverse/AEONGLASS/point/move.EBB_MOVE.block_gain/0",
        "diverse/AEONGLASS/point/move.EBB_MOVE.block_gain/5",
    }
    assert len(stats["wording_errors"]) == 2
    assert stats["mechanical_style_examples_not_fact_errors"]
    assert not stats["user_random30_review_performed_by_this_audit"]


def test_answer_number_coincidence_cannot_match_parameter_scenario(corpus):
    result = match_parameters(
        {"family": "potion_damage", "parameters": {"damage": 20, "block": 13}}, corpus
    )
    assert result["seen_parameters"] is False
    assert result["parameter_match_qa_ids"] == []


def test_hash_change_requires_new_semantic_review(tmp_path):
    for name in FROZEN:
        (tmp_path / name).write_bytes((DATA / name).read_bytes())
    path = tmp_path / "qa.jsonl"
    path.write_text(
        path.read_text().replace("铭记死亡是什么牌？", "新实体是什么？", 1) + "\n"
    )
    with pytest.raises(ValueError, match="冻结数据已改变"):
        run(tmp_path, tmp_path / "audit")


@pytest.fixture(scope="module")
def error_report(report):
    return audit_model_errors(output=report[2]), report[2]


def test_six_original99_counts_and_strict_fail_denominators(error_report):
    data, _ = error_report
    expected = {
        ("lora_qa", "best"): (51, 8, 2, 38, 0),
        ("lora_code", "best"): (49, 8, 1, 41, 0),
        ("full_qa", "best"): (47, 9, 3, 40, 0),
        ("lora_qa", "epoch10"): (46, 8, 3, 40, 2),
        ("lora_code", "epoch10"): (47, 8, 3, 41, 0),
        ("full_qa", "epoch10"): (32, 9, 3, 40, 15),
    }
    assert len(data["rows"]) == 6
    for row in data["rows"]:
        summary = row["old99"]
        assert (
            summary["strict_correct"],
            summary["a"],
            summary["b"],
            summary["c"],
            summary["d"],
        ) == expected[row["run"], row["checkpoint"]]
        assert summary["total"] == 99
        assert sum(summary[label] for label in "abcd") == 99 - summary["strict_correct"]
        assert row["public_engine8"]["total"] == 8
        assert row["paired107"]["total"] == 107
        assert row["transfer10"]["total"] == 10
    assert data["strict_pass_semantic_conflicts_total"] == 0


def test_complete_json_semantics_rejects_partial_match_or_extra_derivation():
    assert not singleton_answer_semantics('{"答案": "C"}', "B")["semantic_correct"]
    assert not singleton_answer_semantics('{"答案": 111}', 11)["semantic_correct"]
    assert singleton_answer_semantics('{"answer": "A"}', "A")["semantic_correct"]
    assert singleton_answer_semantics('{"答案": "1"}', 1)["semantic_correct"]
    with pytest.raises(ValueError, match="额外"):
        singleton_answer_semantics('{"答案":"B","推导":"应当选A"}', "B")
    with pytest.raises(ValueError, match="单一选项"):
        singleton_answer_semantics('{"答案":"B，但我认为A"}', "B")
    with pytest.raises(ValueError, match="完整单键"):
        singleton_answer_semantics("我认为B，另一个答案是A", "B")


def test_eight_examples_are_real_strict_failures(error_report):
    data, _ = error_report
    assert (
        sum(len(group["examples"]) for group in data["examples_by_class"].values()) == 8
    )
    for label, group in data["examples_by_class"].items():
        assert len(group["examples"]) == 2
        for row in group["examples"]:
            assert not row["strict_correct"]
            assert row["attribution"] == label
            assert row["question"] and row["response"]
            assert row["semantic_correct"] == (label == "d")
            assert row["static_fact_evidence"]["set_name"] == "old107"


def test_full_epoch10_d_is_whole_correct_json_with_wrong_key(error_report):
    _, output = error_report
    report = json.loads((output / "errors_full_qa_epoch10.json").read_text())
    d = [row for row in report["old99"]["questions"] if row["attribution"] == "d"]
    assert len(d) == 15
    assert all(set(json.loads(row["response"])) == {"answer"} for row in d)
    assert report["old99"]["summary"]["semantic_correct"] == 47
    assert report["old99"]["summary"]["strict_correct"] == 32


def test_actual_removed_noncard_ids_and_explicit_block_examples(error_report):
    _, output = error_report
    proof = json.loads(
        (output / "removed_noncard_application_evidence.json").read_text()
    )
    assert proof["old_noncard_application_rows"] == 30
    assert proof["old_explicit_absorption_rows"] == 12
    rows = {row["old_qa_id"]: row for row in proof["removed_noncard_application_rows"]}
    assert "20－6＝14" in rows["train/FIRE_POTION/application/0"]["reference_answer"]
    assert (
        rows["train/SHRINKER_BEETLE/application/0"]["visible_case_parameters"][
            "player_block"
        ]
        == 3
    )
    assert len(proof["new_damage_calculation_cases"]) == 34
    assert all(
        row["target_block_explicitly_zero"]
        for row in proof["new_damage_calculation_cases"]
    )
    assert len(proof["new_block_gain_common_rules_not_absorption"]) == 8
    assert proof["one_rule_affects_old99_questions"] == 9


def test_aeonglass_complete_original_and_both_gold_interpretations(error_report):
    _, output = error_report
    data = json.loads(
        (output / "aeonglass_attribute_errors_full_gold.json").read_text()
    )
    assert len(data["rows"]) == 2
    for row in data["rows"]:
        assert row["full_original_row"]["prompt"]
        assert row["full_original_row"]["completion"]
        assert row["literal_question_gold"] == 0
        assert row["intended_fact_gold"] == 33
        assert "GainBlockCreature" in row["gold_evidence"]["quote"]


def test_historical_best_and_current_epoch0_are_distinct(error_report):
    data, _ = error_report
    assert data["baseline_context"]["current_epoch0_original99"] == 38
    assert data["baseline_context"]["historical_198qa_lora_epoch5_original99"] == 56
