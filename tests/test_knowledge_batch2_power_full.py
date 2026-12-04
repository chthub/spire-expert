"""能力全量教材：资料缺失失败、只读getter、逐事实引用与计算标签隔离。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import source
from datagen.knowledge.batch2 import power_catalog, power_full, power_sources, powers


@pytest.fixture(scope="module")
def full() -> dict[str, Any]:
    return powers.generate(full=True)


def test_full_mode_missing_catalog_fails_before_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        power_catalog, "CATALOG_FILES", tuple(tmp_path / f"{g}.json" for g in "abc")
    )

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("资料缺失时不得先运行游戏或用DB描述填答案")

    monkeypatch.setattr(powers, "_generate_samples", forbidden)
    with pytest.raises(FileNotFoundError, match="源码教材尚未到齐"):
        powers.generate(full=True)
    assert powers.verified_rules("ACCURACY") == []
    assert powers.verified_rule_sources("ACCURACY") == []


def test_verified_getter_is_read_only_and_has_no_db_description_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("只读规则getter不得建局或调用generate")

    monkeypatch.setattr(powers, "generate", forbidden)
    monkeypatch.setattr(powers, "_enter_combat", forbidden)
    assert powers.verified_rules("AFTERIMAGE") == list(powers.RULES["AFTERIMAGE"])
    assert powers.verified_rule_sources("AFTERIMAGE")
    assert powers.verified_rules("NOT_A_REAL_POWER") == []
    assert powers.verified_rule_sources("NOT_A_REAL_POWER") == []
    assert powers.verified_rules("GRAVITY") == []


def test_full_inventory_and_source_only_coverage(full: dict[str, Any]) -> None:
    assert len(full["inventory"]) == len(full["entities"]) == 264
    assert {e["entity_id"] for e in full["entities"]} == set(full["inventory"])
    # 游戏里王之凝视的施加能力与临时力量下降能力同名（都显示“王之凝视”），名称按游戏只有263个。
    assert len({e["name"] for e in full["entities"]}) == 263
    assert (
        sum(q["kind"] == "效果反查" for e in full["entities"] for q in e["qa"]) == 243
    )
    assert "GRAVITY" not in full["inventory"]
    assert [e["entity_id"] for e in full["excluded"]] == ["GRAVITY"]
    assert len(full["pending"]) == 246
    assert all(
        p["status"] != "not_sampled" and "未选样例" not in p["reason"]
        for p in full["pending"]
    )
    assert all(e["qa"] and e["document"] for e in full["entities"])
    assert full["audit"]["engine_entities"] == 18
    assert full["audit"]["source_only_entities"] == 246


def test_full_audit_counts_source_review_separately_from_execution(
    full: dict[str, Any],
) -> None:
    for entity in full["entities"]:
        counts = entity["audit"]["check_summary"]
        assert set(counts) == {
            "engine_checks",
            "engine_passed",
            "source_checks",
            "source_passed",
        }
        assert counts["source_passed"] == counts["source_checks"] > 0
        if entity["entity_id"] in powers.IDS:
            assert counts["engine_checks"] == counts["engine_passed"] >= 5
        else:
            assert counts["engine_checks"] == counts["engine_passed"] == 0
            assert counts["source_checks"] == len(entity["audit"]["source_facts"])
            for fact in entity["audit"]["source_facts"]:
                assert fact["evidence_indices"]
                assert all(
                    entity["evidence"][i]["code"].strip()
                    for i in fact["evidence_indices"]
                )
    counts = full["audit"]["check_summary"]
    assert counts["engine_checks"] == counts["engine_passed"] == 125
    assert counts["source_checks"] == sum(
        e["audit"]["check_summary"]["source_checks"] for e in full["entities"]
    )


def test_unexecuted_states_have_no_calculation_or_numeric_labels(
    full: dict[str, Any],
) -> None:
    for entity in full["entities"]:
        for qa in entity["qa"]:
            assert "JSON" not in qa["question"]
            assert qa["answer"].strip() not in {"0", "无", "暂无", "未实现", "待核验"}
            if qa.get("question_type") == "calculation":
                assert entity["entity_id"] in powers.IDS
                assert type(qa["answer_value"]) is int and qa["answer_value"] > 0
            elif "answer_value" in qa:
                assert qa["answer_value"] in "ABCD" and len(qa["options"]) == 4
            if entity["entity_id"] not in powers.IDS:
                assert qa.get("question_type") != "calculation"
                assert type(qa.get("answer_value")) is not int
        for exam in entity["exams"]:
            if type(exam["answer"]) is int:
                assert entity["entity_id"] in powers.IDS


def test_full_documents_keep_native_indentation_and_short_source_labels(
    full: dict[str, Any],
) -> None:
    for entity in full["entities"]:
        prose = "\n".join(entity["document"].split("```")[::2])
        assert "third_party/" not in prose
        assert not re.search(r"\.rs:\d+", prose)
        assert "```rust\n" in entity["document"]
        for row in entity["evidence"]:
            if row["kind"] != "source":
                continue
            path = row["path"]
            production = power_sources.production_file(path)[0]
            original = "\n".join(
                production.splitlines()[row["start_line"] - 1 : row["end_line"]]
            )
            original, _ = source.specialize_v0111(original)
            assert row["code"] == power_sources._fixed_version(original).strip("\n")
            assert (
                row["file_sha256"]
                == hashlib.sha256((source.ROOT / path).read_bytes()).hexdigest()
            )
            assert "#[test]" not in row["code"] and "#[cfg(test)]" not in row["code"]


def test_full_choices_are_chinese_independent_and_trace_real_other_rules(
    full: dict[str, Any],
) -> None:
    questions: set[str] = set()
    exams: set[str] = set()
    for entity in full["entities"]:
        for row in entity["qa"]:
            questions.add(row["question"])
        for row in entity["exams"]:
            exams.add(row["question"])
        for row in entity["qa"] + entity["exams"]:
            if "options" not in row:
                continue
            assert len(row["options"]) == len(set(row["options"])) == 4
            assert all(re.search("[\u4e00-\u9fff]", text) for text in row["options"])
            assert not any(
                re.search(r"\b[A-Z]+_[A-Z_]+\b|state\.|power\.amount", text)
                for text in row["options"]
            )
            if entity["entity_id"] not in powers.IDS:
                assert len(row["distractor_provenance"]) == 3
                assert all(
                    p["entity_id"] != entity["entity_id"] and p["sources"]
                    for p in row["distractor_provenance"]
                )
    assert not questions & exams


def test_classification_only_candidates_are_kept_for_dispatcher_review(
    full: dict[str, Any],
) -> None:
    candidates = {e["entity_id"] for e in full["exclusion_candidates"]}
    assert {"LEADERSHIP", "MAGIC_BOMB", "MANGLE"} <= candidates
    assert candidates <= set(full["inventory"])
    for ident in ("LEADERSHIP", "MAGIC_BOMB", "MANGLE"):
        entity = next(e for e in full["entities"] if e["entity_id"] == ident)
        assert entity["audit"]["check_summary"]["engine_checks"] == 0


def test_choice_builder_uses_actual_alternative_facts() -> None:
    candidates = [
        {
            "entity_id": str(i),
            "name": "候选",
            "text": f"回合开始增加{i}点力量。",
            "sources": [
                {"path": "core/hooks.rs", "start_line": 9424, "end_line": 9457}
            ],
        }
        for i in range(1, 7)
    ]
    result = power_full.choice_options(
        "SELF", "回合开始获得格挡。", "自身", candidates, 2, exam=False
    )
    assert result is not None
    options, alternatives = result
    assert options[2] == "回合开始获得格挡。"
    assert set(options) - {options[2]} == {a["text"] for a in alternatives}


def test_duplicate_wire_identities_are_canonicalized_independently_of_declaration_order() -> (
    None
):
    code = source.production_rust(
        (source.ROOT / (source.CORE + "power_ids_generated.rs")).read_text()
    )
    forward = power_sources.identity_variants(code)
    backward = power_sources.identity_variants("\n".join(reversed(code.splitlines())))
    for ident, active, legacy in (
        ("SIC_EM", "SicEmPower", "SicEm"),
        ("DEVOUR_LIFE", "DevourLifePower", "DevourLife"),
    ):
        assert forward[ident]["variant"] == backward[ident]["variant"] == active
        assert set(forward[ident]["variants"]) == {active, legacy}
        assert forward[ident]["legacy_variants"] == [legacy]
        assert forward[ident]["wire_restore_ambiguous"] is True
    assert forward["MANGLE"]["variant"] == "Mangle"
    assert forward["MANGLE_POWER"]["variant"] == "ManglePower"
    assert forward["MANGLE"]["variants"] == ["Mangle"]
    assert not forward["MANGLE"]["wire_restore_ambiguous"]


def test_source_only_alias_rules_reference_the_real_handlers(
    full: dict[str, Any],
) -> None:
    for ident, variant in (
        ("SIC_EM", "SicEmPower"),
        ("DEVOUR_LIFE", "DevourLifePower"),
    ):
        entity = next(e for e in full["entities"] if e["entity_id"] == ident)
        assert entity["audit"]["source_mapping"]["variant"] == variant
        assert any(
            f"PowerKind::{variant}" in e["code"]
            for e in entity["evidence"]
            if e["kind"] == "source"
        )
        assert entity["audit"]["check_summary"]["engine_checks"] == 0
        assert all(q.get("question_type") != "calculation" for q in entity["qa"])
    sic_em = next(e for e in full["entities"] if e["entity_id"] == "SIC_EM")
    assert sic_em["audit"]["identity_alias"]


@pytest.mark.parametrize(
    ("card", "owner", "amount"), [("SIC_EM", "enemy", 3), ("DEVOUR_LIFE", "player", 1)]
)
def test_real_cards_emit_the_shared_wire_identity(
    card: str, owner: str, amount: int
) -> None:
    env, _ = powers.fixture("STRENGTH", 1, [card], 625)
    log: list[dict[str, Any]] = []
    powers._apply(env, card, log)
    observed = powers._wire(env)
    creature = observed["encounter"][0] if owner == "enemy" else observed["player"]
    assert powers._power(creature, card) == amount
    assert log[0]["execution_entry"] == "SpireEnv.step"
