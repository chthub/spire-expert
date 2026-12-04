"""全量清单、仅源码事实保留和人工阅读格式的跨类别验收。"""

import importlib
import re
from typing import Any

import pytest

from datagen.knowledge.batch2.generate import (
    FULL_COUNTS,
    LABELS,
    pack_domain,
    validate_domain,
)


@pytest.fixture(scope="module")
def full_domains() -> dict[str, Any]:
    return {
        category: importlib.import_module(
            f"datagen.knowledge.batch2.{category}"
        ).generate(full=True)
        for category in LABELS
    }


def test_all_inventory_entities_keep_documents_and_questions(full_domains):
    for category, domain in full_domains.items():
        validate_domain(category, domain, full=True)
        extra_excluded = (
            {e["entity_id"] for e in domain.get("excluded", [])} - {"GRAVITY"}
            if category == "powers"
            else set()
        )
        assert len(domain["entities"]) == FULL_COUNTS[category] - len(extra_excluded)
        assert {e["entity_id"] for e in domain["entities"]} == set(domain["inventory"])
        assert all(
            e["document"] and e["qa"] and e["evidence"] for e in domain["entities"]
        )
    assert "GRAVITY" not in full_domains["powers"]["inventory"]


def test_engine_and_source_audit_denominators_are_explicit(full_domains):
    for domain in full_domains.values():
        for entity in domain["entities"]:
            checks = entity["audit"]["check_summary"]
            assert set(checks) >= {
                "engine_checks",
                "engine_passed",
                "source_checks",
                "source_passed",
            }
            assert 0 <= checks["engine_passed"] <= checks["engine_checks"]
            if checks["engine_passed"] < checks["engine_checks"]:
                assert entity["entity_id"] in {
                    p["entity_id"] for p in domain["pending"]
                }
            assert checks["source_checks"] == checks["source_passed"]
            assert checks["engine_checks"] + checks["source_checks"] > 0


def test_source_only_entities_do_not_gain_unexecuted_calculation_questions(
    full_domains,
):
    for domain in full_domains.values():
        for entity in domain["entities"]:
            checks = entity["audit"]["check_summary"]
            if not checks["engine_passed"]:
                for row in entity["qa"] + entity["exams"]:
                    assert row.get("question_type") != "calculation", entity[
                        "entity_id"
                    ]
                    assert row.get("kind") != "计算", entity["entity_id"]


def test_no_audit_placeholders_or_long_source_paths_in_documents(full_domains):
    forbidden = (
        "行动后敌人格挡0",
        "能力层数净变化：无",
        "玩家状态：无",
        "段数不含状态牌损血",
        "上表取自然行动路径",
        "基础工厂后应用",
        "仅合并行间空白",
    )
    for domain in full_domains.values():
        for entity in domain["entities"]:
            doc = entity["document"]
            prose = re.sub(r"```rust\n.*?```", "", doc, flags=re.DOTALL)
            assert not any(text in prose for text in forbidden), entity["entity_id"]
            assert "third_party/" not in prose, entity["entity_id"]
            assert not re.search(r"\.rs[:：]\d+|第\d+至\d+行", prose), entity[
                "entity_id"
            ]


def test_full_packing_never_formats_explanatory_strings(full_domains):
    for domain in full_domains.values():
        for row in pack_domain(domain, full=True)["qa"]:
            if row["metadata"]["format_instruction"]:
                value = row["metadata"]["answer_value"]
                assert type(value) in (int, float) or value in tuple("ABCD")
                assert "值为中文回答" not in row["prompt"][1]["content"]
