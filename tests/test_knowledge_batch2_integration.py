"""三类真实生成器的统一交付约束；逐实体执行断言由对应专项测试覆盖。"""

import importlib
import json
import re
from collections.abc import Iterator
from typing import Any

import pytest

from datagen.knowledge.batch2.generate import LABELS, pack_domain, validate_domain
from datagen.knowledge.source import scan_rust
from sim.env import EXCLUDED_EVENT_IDS


@pytest.fixture(scope="module")
def domains() -> dict[str, Any]:
    return {
        category: importlib.import_module(
            f"datagen.knowledge.batch2.{category}"
        ).generate()
        for category in LABELS
    }


def objects(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from objects(child)


def test_real_domains_validate_and_preserve_evidence(domains):
    for category, domain in domains.items():
        validate_domain(category, domain)
        assert len(domain["inventory"]) == len(set(domain["inventory"]))
        assert {e["entity_id"] for e in domain["entities"]} <= set(domain["inventory"])
        for entity in domain["entities"]:
            assert entity["audit"]
            assert len(entity["qa"]) >= 4
            assert entity["exams"]
        packed = pack_domain(domain)
        formatted = sum(r["metadata"]["format_instruction"] for r in packed["qa"])
        assert 0 < formatted / len(packed["qa"]) <= 0.35
        for row in packed["qa"]:
            if row["metadata"]["format_instruction"]:
                content = row["completion"][0]["content"]
                value = (
                    next(iter(json.loads(content).values()))
                    if row["metadata"]["response_format"].startswith("json_")
                    else content
                )
                expected = row["metadata"]["answer_value"]
                assert value == expected or value == str(expected)
        assert all(r["metadata"]["template_split"] == "exam" for r in packed["exam"])


def test_inventory_counts_and_event_exclusions(domains):
    # 数据库115实体之外，生产代码另有真实事件战斗的扭虫变体。
    inventory = set(domains["monsters"]["inventory"])
    assert len(inventory) == 116
    assert "DENSE_VEGETATION_WRIGGLER" in inventory
    assert not inventory & {
        "BIG_DUMMY",
        "ONE_HP_MONSTER",
        "TEN_HP_MONSTER",
        "SINGLE_ATTACK_MOVE_MONSTER",
        "MULTI_ATTACK_MOVE_MONSTER",
    }
    assert len(domains["powers"]["inventory"]) == 264
    assert "GRAVITY" not in domains["powers"]["inventory"]
    assert not set(domains["events"]["inventory"]) & set(EXCLUDED_EVENT_IDS)
    assert len(domains["events"]["inventory"]) == 57


def test_real_source_documents_have_no_comments_or_test_modules(domains):
    for domain in domains.values():
        for entity in domain["entities"]:
            blocks = re.findall(
                r"```(?:rust|rs)?\n(.*?)```", entity["document"], re.DOTALL
            )
            assert blocks, entity["entity_id"]
            for block in blocks:
                assert not any(t.kind == "comment" for t in scan_rust(block)), entity[
                    "entity_id"
                ]
                assert "#[cfg(test)]" not in block
                assert "mod tests" not in block


def test_execution_evidence_does_not_use_reserved_seeds(domains):
    seeds = []
    for domain in domains.values():
        for entity in domain["entities"]:
            for item in objects(entity):
                if isinstance(item.get("seed"), int):
                    seeds.append(item["seed"])
                if isinstance(item.get("seeds"), list):
                    seeds.extend(s for s in item["seeds"] if isinstance(s, int))
    assert seeds, "执行证据必须保留夹具种子"
    assert all(seed >= 20 for seed in seeds)
