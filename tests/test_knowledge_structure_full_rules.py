"""通用规则全量：玩家措辞、计算保留、真实抽查与源码核验分母。"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import pytest

from datagen.knowledge import lean_checks
from datagen.knowledge.structure import rules
from sim.env import SpireEnv


@pytest.fixture(scope="module")
def full_records() -> list[dict[str, Any]]:
    return rules.build_full_records()


@pytest.fixture(scope="module")
def audit() -> dict[str, Any]:
    return rules.audit_sampling()


def test_full_29_independent_topics_and_105_qa(
    full_records: list[dict[str, Any]],
) -> None:
    catalog = rules.inventory()
    assert len(full_records) == catalog["full_estimate_documents"] == 29
    assert sum(len(r["qa"]) for r in full_records) == catalog["full_estimate_qa"] == 105
    assert (
        sum(len(r["exam"]) for r in full_records) == catalog["full_estimate_exam"] == 29
    )
    assert catalog["full_coverage"] == {
        "numerator": 29,
        "denominator": 29,
        "unit": "已列规则主题",
    }
    assert catalog["full_uncovered"] == []
    assert {r["id"] for r in full_records} == {
        f"structure.rules.{r['id']}" for r in catalog["rules"]
    }
    assert len(rules.build_records()) == 9
    for record in full_records:
        assert record["category"] == "general_rules"
        assert len(record["qa"]) >= 3
        assert len({qa["question"] for qa in record["qa"]}) == len(record["qa"])
        assert len(record["exam"]) == 1
        assert record["metadata"]["sources"]
        assert record["metadata"]["game_version"] == "v0.111.0"
        questions = {qa["question"] for qa in record["qa"]}
        for exam in record["exam"]:
            assert exam["question"] not in questions
            if "choices" in exam:
                assert set(exam["choices"]) == set("ABCD")
                assert len(set(exam["choices"].values())) == 4
                assert exam["answer"] in exam["choices"]
            else:
                assert type(exam["answer"]) is int
    json.dumps(full_records, ensure_ascii=False, allow_nan=False)


def test_all_18_calculation_qa_survive_with_dependencies(
    full_records: list[dict[str, Any]],
) -> None:
    calculations = rules._calculations()
    expected = Counter(
        json.dumps(qa, ensure_ascii=False, sort_keys=True)
        for group in calculations.values()
        for qa in group["qa"]
    )
    actual: Counter[str] = Counter()
    assigned: dict[str, str] = {}
    for record in full_records:
        metadata = record["metadata"]
        indices = metadata["calculation_qa_indices"]
        for index in indices:
            actual[
                json.dumps(record["qa"][index], ensure_ascii=False, sort_keys=True)
            ] += 1
        if indices:
            assert len(indices) == len(metadata["calculation_cases"]) == 3
            assert metadata["calculation_sources"]
            assert all(
                s in metadata["sources"] for s in metadata["calculation_sources"]
            )
            assert metadata["calculation_rule_ids"]
            assigned[metadata["calculation_group"]] = record["id"]
    assert sum(actual.values()) == 18
    assert actual == expected
    assert assigned == {
        "hand": "structure.rules.full_draw",
        "shuffle": "structure.rules.reshuffle",
        "damage": "structure.rules.damage_order",
        "block": "structure.rules.block_order",
        "ascension_low": "structure.rules.ascension_2",
        "ascension_mid": "structure.rules.ascension_6",
    }
    hand = next(r for r in full_records if r["id"] == "structure.rules.full_draw")
    assert set(hand["metadata"]["calculation_rule_ids"]) == {
        "hand_limit",
        "full_draw",
        "full_generate",
    }


def test_model_visible_text_uses_player_language(
    full_records: list[dict[str, Any]],
) -> None:
    bodies = [oral["actual"] for oral in rules.inventory()["oral_checks"]]
    for record in full_records + rules.build_records():
        bodies.extend([record["title"], record["text"]])
        for qa in record["qa"]:
            bodies.extend([qa["question"], qa["answer"]])
        for exam in record["exam"]:
            bodies.append(exam["question"])
            bodies.extend(exam.get("choices", {}).values())
    visible = "\n".join(bodies)
    assert not re.search(r"[A-Za-z_]", visible)
    for developer_word in (
        "生产",
        "实现",
        "源码",
        "字段",
        "接口",
        "函数",
        "游标",
        "钳",
        "触发统计",
        "分配池",
        "数值表",
        "阈值",
        "保底偏移",
        "循环先检查",
    ):
        assert developer_word not in visible
    assert "满手时抽牌停止" in visible
    assert "若结果小于0，则按0计算" in visible
    assert "满手生成牌与相关效果" in visible


def test_hand_keywords_and_play_then_draw_have_production_evidence(
    full_records: list[dict[str, Any]],
) -> None:
    records = {row["metadata"]["facts"][0]["id"]: row for row in full_records}
    expected = {
        "turn_end_hand": ("移入弃牌堆", "之后可随普通洗牌再次抽到"),
        "retain": ("普通弃牌", "不抵消更早发生的虚无消耗"),
        "ethereal": ("仍在手中", "先于普通弃牌与保留处理", "不禁止打出"),
        "exhaust": ("结算后进入消耗牌堆", "洗牌不会", "不会永久删掉主牌组"),
        "innate": ("首次起手", "不保证之后每回合", "不改变打出后的消耗规则"),
    }
    for ident, phrases in expected.items():
        record = records[ident]
        assert all(phrase in record["text"] for phrase in phrases)
        assert len(record["qa"]) == 3 and len(record["exam"]) == 1
        evidence = "\n".join(s["quote"] for s in record["metadata"]["sources"])
        if ident != "turn_end_hand":
            assert f"pub const {ident.upper()}: Self" in evidence
        assert record["metadata"]["facts"][0]["qa_indices"] == [0, 1, 2]
    hand = records["full_draw"]
    assert any(
        "手牌9张" in q["question"] and "快速检索" in q["question"] for q in hand["qa"]
    )
    assert "先剩8张，再抽2张" in hand["text"]
    evidence = "\n".join(s["quote"] for s in hand["metadata"]["sources"])
    assert "card_uid, PileKind::Hand, PileKind::Play" in evidence
    assert "{ 4 } else { 3 }" in evidence
    assert "draw_via_state(state, draws)" in evidence
    assert "手牌10张" in hand["exam"][0]["question"]
    assert "快速检索" in hand["exam"][0]["question"]
    assert hand["exam"][0]["answer"] == 1
    # 原有直接抽牌条件仍独立保留：9张手牌直接要求抽3张只能抽1张。
    assert any(
        "手牌9张" in qa["question"]
        and "要求抽3张" in qa["question"]
        and "实际抽1张" in qa["answer"]
        for qa in hand["qa"]
    )


def test_full_generation_is_offline_and_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("全量生成不可启动引擎抽查或推进游戏")

    monkeypatch.setattr(rules, "audit_sampling", forbidden)
    monkeypatch.setattr(lean_checks, "run_check", forbidden)
    monkeypatch.setattr(SpireEnv, "reset", forbidden)
    assert rules.build_full_records() == rules.build_full_records()


def test_actual_sampling_denominators_and_full_record_ids(
    audit: dict[str, Any], full_records: list[dict[str, Any]]
) -> None:
    full_ids = {r["id"] for r in full_records}
    assert audit["game_version"] == "v0.111.0"
    assert audit["status"] == "passed"
    assert (
        audit["sampled_records"]
        == audit["passed_records"]
        == len(audit["record_ids"])
        == 13
    )
    assert set(audit["record_ids"]) <= full_ids
    assert audit["record_denominator"] == len(full_ids) == 29
    assert audit["runtime"]["scenario_count"] == len(audit["cases"]) == 26
    assert audit["seeds"] and min(audit["seeds"]) >= 20
    assert set(audit["seeds"]) == {c["seed"] for c in audit["cases"]}
    measured_ids: set[str] = set()
    check_count = 0
    for case in audit["cases"]:
        assert case["status"] == "passed"
        assert case["seed"] >= 20
        assert case["game_version"] == "v0.111.0"
        assert case["record_ids"]
        assert set(case["record_ids"]) <= full_ids
        measured_ids.update(case["record_ids"])
        assert case["observations"]
        for observation in case["observations"]:
            check_count += 1
            assert observation["status"] == "passed"
            assert observation["actual"] == observation["expected"]
    assert measured_ids == set(audit["record_ids"])
    assert audit["checks"] == audit["passed_checks"] == check_count == 134
    assert audit["source_checked_records"] == 29
    assert audit["source_verification"]["status"] == "passed"
    assert (
        audit["source_verification"]["matched_source_spans"]
        == audit["source_verification"]["checked_source_spans"]
        == len(
            {
                (s["path"], s["start_line"], s["end_line"])
                for row in rules.inventory()["rules"]
                for s in row["sources"]
            }
        )
    )
    assert audit["source_verification"]["topic_count"] == 29
    assert audit["sampled_records"] < audit["source_checked_records"]
    training_calculations = audit["runtime"]["training_calculation_checks"]
    assert training_calculations["checked_qa"] == 0
    assert training_calculations["qa_denominator"] == 18
    assert len(audit["runtime"]["untested_topics"]) == 16
    assert {row["id"] for row in audit["runtime"]["tested_topics"]} == {
        "hand_limit",
        "full_draw",
        "full_generate",
        "turn_draw",
        "turn_energy",
        "reshuffle",
        "potion_belt",
        "block_clear",
        "turn_end_hand",
        "retain",
        "ethereal",
        "exhaust",
        "innate",
    }
    json.dumps(audit, ensure_ascii=False, allow_nan=False)
