"""本轮63项边界、245状态委派、修饰模块的延迟整合与玩家规则语言。"""

from __future__ import annotations

import copy
import json
from importlib.util import find_spec
from types import SimpleNamespace
from typing import Any

import pytest

from datagen.knowledge.structure import terms
from datagen.knowledge.structure.preview import normalize

MODULE = "datagen.knowledge.structure.modifiers"


def _fixture_modifiers() -> list[dict[str, Any]]:
    records = []
    for entry in terms._modifier_catalog():
        title = entry["title"]
        category = "卡牌侵蚀" if entry["id"].startswith("afflictions/") else "卡牌附魔"
        record = terms._spec(
            "fixture",
            title,
            [
                terms._fact(
                    f"{title}属于{category}。",
                    f"{title}属于哪种修饰？",
                    f"怎样归类{title}？",
                    f"{title}是哪一类卡牌效果？",
                )
            ],
            entry["sources"],
            [
                terms._choice(
                    f"在卡牌修饰目录中，{title}归入哪一类？",
                    ("遗物", category, "药水", "敌人"),
                )
            ],
        )
        record["id"] = entry["id"]
        record["metadata"]["engine_checks"] = {}
        records.append(record)
    return records


@pytest.fixture
def modifier_provider(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"records": _fixture_modifiers(), "calls": 0}

    def build() -> list[dict[str, Any]]:
        state["calls"] += 1
        return copy.deepcopy(state["records"])

    def import_fake(name: str) -> Any:
        assert name == MODULE
        return SimpleNamespace(build_records=build)

    monkeypatch.setattr(terms, "import_module", import_fake)
    return state


def test_full_target_is_34_core_plus_29_modifiers(
    modifier_provider: dict[str, Any],
) -> None:
    records = terms.build_full_records()
    assert len(records) == len({row["id"] for row in records}) == 63
    assert sum(row["id"].startswith("term/") for row in records) == 34
    assert sum(row["id"].startswith("afflictions/") for row in records) == 7
    assert sum(row["id"].startswith("enchantments/") for row in records) == 22
    assert len(normalize(records)) == 63
    assert all(row["metadata"]["target_scope"] == "full_structure" for row in records)
    assert modifier_provider["calls"] == 1
    assert len(terms.build_records()) == 22


def test_inventory_counts_real_returned_records_and_delegates_out_of_scope(
    modifier_provider: dict[str, Any],
) -> None:
    inventory = terms.inventory()
    assert len(inventory["directory"]) == 364
    assert inventory["total"] == inventory["semantics_ready_count"] == 63
    assert inventory["modifier_ready_count"] == 29
    assert inventory["pending"] == inventory["semantic_gaps"] == []
    assert inventory["pending_count"] == 0
    assert inventory["delegated_count"] == len(inventory["delegated"]) == 245
    delegated_ids = {row["id"] for row in inventory["delegated"]}
    target_ids = {row["id"] for row in inventory["target"]}
    assert not delegated_ids & target_ids
    assert all(row["category"] == "powers" for row in inventory["delegated"])
    assert all(
        row["target_scope"] == "delegated" and not row["in_target"]
        for row in inventory["delegated"]
    )
    assert all(
        row["metadata"]["delegated_to"]
        == row["delegated_to"]
        == "datagen/knowledge/batch2/"
        for row in inventory["delegated"]
    )
    assert all(row["title"] and row["sources"] for row in inventory["delegated"])
    assert inventory["full_estimate_documents"] == 63
    assert inventory["full_estimate_qa"] == 333
    assert inventory["full_estimate_exam"] == 63
    assert modifier_provider["calls"] == 1


def test_single_modifier_ids_and_cached_records_are_independent(
    modifier_provider: dict[str, Any],
) -> None:
    bound = terms.build_record("afflictions/BOUND")
    sharp = terms.build_record("enchantments/SHARP")
    assert bound["title"] == "魂缚"
    assert sharp["title"] == "锋利"
    bound["text"] = "污染"
    assert terms.build_record("afflictions/BOUND")["text"] != "污染"
    assert modifier_provider["calls"] == 1
    with pytest.raises(NotImplementedError, match="已委派至"):
        terms.build_record("powers/ACCURACY")


def test_core_preview_does_not_import_modifier_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(name: str) -> Any:
        raise AssertionError(f"预览不应导入{name}")

    monkeypatch.setattr(terms, "import_module", forbidden)
    assert len(terms.build_records()) == 22
    assert terms.build_record("term/weak")["title"] == "虚弱"


def test_missing_module_keeps_real_pending_and_full_build_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def absent(name: str) -> Any:
        raise ModuleNotFoundError("模块尚未提供", name=name)

    monkeypatch.setattr(terms, "import_module", absent)
    inventory = terms.inventory()
    assert inventory["total"] == 63
    assert inventory["semantics_ready_count"] == 34
    assert inventory["modifier_ready_count"] == 0
    assert inventory["pending_count"] == 29
    assert inventory["delegated_count"] == 245
    with pytest.raises(RuntimeError, match="尚未就绪"):
        terms.build_full_records()


@pytest.mark.parametrize("failure", ["missing", "duplicate", "english", "checks"])
def test_invalid_modifier_provider_is_rejected(
    modifier_provider: dict[str, Any], failure: str
) -> None:
    records = modifier_provider["records"]
    if failure == "missing":
        records.pop()
    elif failure == "duplicate":
        records.append(copy.deepcopy(records[0]))
    elif failure == "english":
        records[0]["text"] = "internal_field"
    else:
        records[0]["metadata"].pop("engine_checks")
    with pytest.raises(ValueError):
        terms.build_full_records()


def test_core_documents_questions_and_choices_use_player_language() -> None:
    records = terms._complete_records([*terms._specs(), *terms._additional_specs()])
    forbidden = (
        "钳零",
        "跳过标记",
        "重置标记",
        "注册",
        "合法动作",
        "覆盖效果",
        "内部字段",
        "实现",
    )
    for record in records:
        visible = [record["title"], record["text"]]
        visible += [value for qa in record["qa"] for value in qa.values()]
        for exam in record["exam"]:
            visible.append(exam["question"])
            visible += list(exam.get("choices", {}).values())
        assert not any(word in value for word in forbidden for value in visible), (
            record["id"]
        )
    assert sum(len(record["qa"]) for record in records) == 246


def test_unobtainable_state_is_absent_from_entire_json_inventory(
    modifier_provider: dict[str, Any],
) -> None:
    inventory = terms.inventory()
    payload = json.dumps(inventory, ensure_ascii=False).casefold()
    assert "gravity" not in payload
    assert "引力" not in payload
    assert "GRAVITY" in terms.EXCLUDED_POWER_IDS
    assert inventory["delegated_count"] == 245
    assert len(terms.build_full_records()) == 63


def test_real_modifier_module_when_available() -> None:
    # 并行开发阶段模块可尚未落地；该情况下严格检查pending，而不跳过测试。
    if find_spec(MODULE) is None:
        assert terms.inventory()["pending_count"] == 29
        return
    records = terms.build_full_records()
    assert len(normalize(records)) == 63
    inventory = terms.inventory()
    payload = json.dumps(
        {"inventory": inventory, "records": records}, ensure_ascii=False
    ).casefold()
    assert "gravity" not in payload and "引力" not in payload
    assert inventory["delegated_count"] == 245
    assert inventory["pending_count"] == 0
    assert inventory["semantics_ready_count"] == len(records)
    assert inventory["full_estimate_qa"] == sum(len(row["qa"]) for row in records)
    assert inventory["full_estimate_exam"] == sum(len(row["exam"]) for row in records)
