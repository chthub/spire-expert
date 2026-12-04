"""六类全量生成、正文统计、来源分离与训练/闭卷划分回归。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.structure import characters, full, natural, preview, rules, terms


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    output = tmp_path_factory.mktemp("full-structure")
    return output, full.generate(output)


def test_general_rules_normalize_all_29_topics_without_exporting() -> None:
    records = rules.build_full_records()
    frozen = json.dumps(records, ensure_ascii=False)
    normalized = full.normalize(records)
    assert json.dumps(records, ensure_ascii=False) == frozen
    assert len(normalized) == 29
    assert sum(len(row["metadata"]["source_qa"]) for row in normalized) == 105
    assert sum(len(row["exam"]) for row in normalized) == 29
    for row in normalized:
        assert natural.validate_record(row)["min_questions_per_fact"] >= 10
        assert row["metadata"]["sources"]


def test_character_execution_audit_uses_independent_seed() -> None:
    result = characters.audit_sampling()
    assert result["status"] == "passed"
    assert result["record_ids"] == [
        f"character/{name.lower()}" for name in characters.original.CHARACTERS
    ]
    assert result["passed_records"] == result["sampled_records"] == 5
    assert result["initial_states"] == 15
    assert result["passed_checks"] == result["checks"] == 138
    assert all(seed >= 20 for seed in result["seeds"])


def test_direct_full_export_and_source_registry(tmp_path: Path) -> None:
    raw = characters.build_full_records()
    frozen = json.dumps(raw, ensure_ascii=False)
    exported = full.export(raw, tmp_path)
    assert frozen == json.dumps(raw, ensure_ascii=False)
    assert len(exported["documents"]) == 5
    assert len(exported["qa"]) == 320
    assert len(exported["exam"]) == 30
    assert all(
        row["metadata"]["training_eligible"] is True
        for kind in ("documents", "qa")
        for row in exported[kind]
    )
    assert all(
        not row["metadata"]["training_eligible"]
        and row["metadata"]["template_split"] == "exam"
        for row in exported["exam"]
    )
    evidence = {row["id"]: row for row in _rows(tmp_path / "records.jsonl")}
    sources = json.loads((tmp_path / "sources.json").read_text())
    for kind, rows in exported.items():
        for row in rows:
            assert row["metadata"]["evidence_file"] == "records.jsonl"
            record = evidence[row["metadata"]["evidence_record_id"]]
            assert record["metadata"]["source_file"] == "sources.json"
            assert all(key in sources for key in record["metadata"]["sources"])
            assert "sources" not in row["metadata"]
            assert "engine_checks" not in row["metadata"]
            assert row["id"].startswith("structure-full-v0/")
            assert full.body_text(row, kind)
    for source in sources.values():
        assert (
            source["source_sha256"]
            == hashlib.sha256((full.ROOT / source["path"]).read_bytes()).hexdigest()
        )
        assert source["quote"].strip()


def test_full_train_questions_are_natural_and_format_only_short_answers(
    tmp_path: Path,
) -> None:
    records = characters.build_full_records()
    exported = full.export(records, tmp_path)
    assert all(
        not any(word in row["prompt"][-1]["content"] for word in natural.FORBIDDEN)
        for row in exported["qa"]
    )
    assert len({row["id"] for rows in exported.values() for row in rows}) == sum(
        len(rows) for rows in exported.values()
    )
    formatted = [
        row for row in exported["qa"] if row["metadata"]["response_format"] != "natural"
    ]
    assert len(formatted) == round(len(exported["qa"]) * 0.3)
    assert all(row["metadata"]["answer_type"] != "explanation" for row in formatted)
    for row in formatted:
        if row["metadata"]["response_format"].startswith("json_"):
            assert set(json.loads(row["completion"][0]["content"])) == {
                row["metadata"]["json_key"]
            }


def test_player_language_guard() -> None:
    rows = characters.build_full_records()
    rows[0]["qa"][0]["answer"] = "生产实现按该容量判断。"
    with pytest.raises(ValueError, match="实现口吻"):
        full.normalize(rows)


def test_statistics_count_only_actual_model_text(tmp_path: Path) -> None:
    exported = full.export(characters.build_full_records(), tmp_path)
    result = full.statistics(exported, len)
    for kind, rows in exported.items():
        expected = sum(len(full.body_text(row, kind)) for row in rows)
        assert result["character_basics"][kind] == {
            "rows": len(rows),
            "tokens": expected,
        }
        for row in rows:
            row["metadata"]["unused_evidence"] = "很长的证据" * 100
    assert full.statistics(exported, len) == result


def test_full_scope_source_pins_and_split(
    generated: tuple[Path, dict[str, Any]],
) -> None:
    output, report = generated
    inv = terms.inventory()
    assert inv["pending_count"] == 0
    expected = {
        "character_basics": 5,
        "terms": inv["total_entities"],
        "enemy_locations": 107,
        "map_contents": 4,
        "encounter_rules": 2,
        "general_rules": 29,
    }
    assert {
        key: value["documents"]["rows"] for key, value in report["statistics"].items()
    } == expected
    for category in preview.CATEGORIES:
        for kind in ("documents", "qa", "exam"):
            rows = _rows(output / f"{category}_{kind}.jsonl")
            assert len(rows) == report["statistics"][category][kind]["rows"]
            assert report["statistics"][category][kind]["tokens"] > 0
    assert (output / "entity_documents.jsonl").read_bytes() == (
        output / "documents.jsonl"
    ).read_bytes()
    eligible = sum(
        value["short_answer_candidates"] for value in report["qa_quality"].values()
    )
    assert report["formatted_qa"] == min(
        eligible, round(report["totals"]["qa"]["rows"] * 0.3)
    )
    assert report["formatted_explanations"] == 0
    assert len(json.loads((output / "random_samples.json").read_text())["rows"]) == 12
    assert len(_rows(output / "records.jsonl")) == sum(expected.values())
    assert report["scope"]["delegated_power_count"] == inv["delegated_count"] == 245
    assert "245个状态" in (output / "DATA_CARD.md").read_text()
    for path in output.glob("*.json*"):
        assert not any(
            word in path.read_text() for word in ("GRAVITY", "Gravity", "引力")
        ), path


def test_training_selection_and_template_pool_preserve_complete_candidates(
    generated: tuple[Path, dict[str, Any]],
) -> None:
    output, report = generated
    rows = _rows(output / "qa.jsonl")
    unused = _rows(output / "qa_template_pool.jsonl")
    records = {row["id"]: row for row in _rows(output / "records.jsonl")}
    chosen_counts = Counter(row["metadata"]["fact_id"] for row in rows)
    assert set(chosen_counts.values()) == {5}
    assert len(chosen_counts) == report["selection"]["facts"]
    assert (
        len(rows) + len(unused)
        == report["selection"]["candidate_qa"]
        == sum(len(record["qa"]) for record in records.values())
    )
    assert len(unused) == report["template_pool_totals"]["rows"]
    assert {row["id"] for row in rows}.isdisjoint(row["id"] for row in unused)
    assert all(
        not row["metadata"]["training_eligible"]
        and row["metadata"]["template_split"] == "template_pool"
        for row in unused
    )
    assert all(
        natural.validate_record(record)["min_questions_per_fact"] >= 10
        for record in records.values()
    )
    assert report["selection"]["training_repetition"]["exact_duplicate_qa"] == 0
    samples = json.loads((output / "random_samples.json").read_text())
    assert samples == full.random_samples(rows)
    markdown = full.sample_markdown(samples)
    for sample in samples["rows"]:
        assert f"问：{sample['question']}\n答：{sample['answer']}" in markdown


def test_all_categories_have_real_execution_audit(
    generated: tuple[Path, dict[str, Any]],
) -> None:
    output, report = generated
    assert set(report["audits"]) == set(preview.CATEGORIES)
    audit = json.loads((output / "audit.json").read_text())
    for category, values in audit.items():
        assert values["status"] == "passed"
        assert (
            0
            < values["sampled_records"]
            <= report["statistics"][category]["documents"]["rows"]
        )
        assert (
            values["passed_records"]
            == values["sampled_records"]
            == len(set(values["record_ids"]))
        )
        assert values["passed_checks"] == values["checks"] > 0
        assert values["source_checked_records"] == values["total_records"]
        preview.validate_seeds(values)


def test_all_full_records_have_player_language_and_traceable_sources(
    generated: tuple[Path, dict[str, Any]],
) -> None:
    output, _ = generated
    records = _rows(output / "records.jsonl")
    sources = json.loads((output / "sources.json").read_text())
    for record in records:
        assert record["metadata"]["preview_only"] is False
        assert record["metadata"]["training_eligible"] is False
        assert record["metadata"]["evidence_only"] is True
        assert record["metadata"]["sources"]
        assert all(key in sources for key in record["metadata"]["sources"])
        assert all(
            not any(phrase in text for phrase in full.IMPLEMENTATION_PHRASES)
            for text in full.prose(record)
        )
        assert not {q["question"] for q in record["qa"]} & {
            q["question"] for q in record["exam"]
        }
