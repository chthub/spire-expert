"""只验本批十五词；所有数值来自正常v111场景与合法动作。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagen.knowledge.structure_terms import build, execute_checks, keyword_inventory


@pytest.fixture(scope="module")
def checks():
    return execute_checks()


@pytest.mark.parametrize("key", ["vulnerable", "weak", "weak_rounding", "weak_new_at_turn_end", "frail", "strength", "dexterity", "poison", "doom", "doom_lethal", "orb/Lightning", "orb/Frost", "orb/Dark", "orb/Plasma", "orb/Glass", "focus_glass", "dark_initial", "orb_slots", "orb_fifo", "orb_fifo_energy_damage", "glass_zero_floor", "glass_zero_no_damage", "focus/Lightning", "focus/Frost", "focus/Dark", "focus/Plasma", "ethereal", "innate_exhaust", "retain", "energy"])
def test_normal_v111_execution(checks, key):
    assert checks[key]["status"] == "passed"
    assert checks[key]["actual"] == checks[key]["expected"]


def test_inventory_and_schema():
    result = build()
    assert len(result["records"]) == 15
    assert len({r["id"] for r in result["records"]}) == 15
    assert result["inventory"]["orbs"]["count"] == 5
    assert result["inventory"]["selection"]["training_eligible"] is False
    for record in result["records"]:
        assert record["metadata"]["game_version"] == "v0.111.0"
        assert len(record["qa"]) >= 2
        for exam in record["exam"]:
            assert set(exam["choices"]) == set("ABCD")
            assert exam["answer"] == "A"
            assert len(set(exam["choices"].values())) == 4
        for source in record["metadata"]["sources"]:
            lines = Path(source["path"]).read_text().splitlines()
            assert 1 <= source["start_line"] <= source["end_line"] <= len(lines)
    assert result["verification"]["definition_only"]


def test_keyword_directory_upper_bound():
    inventory = keyword_inventory()
    assert inventory["constant_count"] == 10
    assert inventory["nonzero_flag_count"] == 9
    assert inventory["deduplicated_topic_upper_bound"] == 19
    assert {item["name"] for item in inventory["directory"]} == {"NONE", "UNPLAYABLE", "ETHEREAL", "RETAIN", "EXHAUST", "NON_REMOVABLE", "NON_UPGRADEABLE", "INNATE", "ETERNAL", "SLY"}


def test_named_examples_and_character_name():
    records = {r["id"]: r for r in build()["records"]}
    root = Path("gamedb/raw/codex_entities/v0.111.0")
    for topic, filename, identifier, chinese, english in [
        ("enchantment", "enchantments.json", "SHARP", "锋利", "Sharp"),
        ("affliction", "afflictions.json", "BOUND", "魂缚", "Bound"),
    ]:
        for language, expected in [("zhs", chinese), ("eng", english)]:
            entities = json.loads((root / language / filename).read_text())
            assert next(e["name"] for e in entities if e["id"] == identifier) == expected
        record = records[f"term/{topic}"]
        assert f"{chinese}（{english}）" in record["text"]
        assert all(not q["answer"].startswith("不是；") for q in record["qa"])
    assert "储君" in records["term/energy"]["text"]
    assert "君王" not in records["term/energy"]["text"]
    exam = records["term/enchantment"]["exam"][0]
    assert exam["choices"][exam["answer"]] == "增加这张牌的攻击伤害"
    assert "手牌处理之后" not in records["term/doom"]["text"]
    assert next(item["title"] for item in keyword_inventory()["directory"] if item["name"] == "SLY") == "奇巧"


def test_reviewed_scope_and_callsite_sources():
    records = {r["id"]: r for r in build()["records"]}
    assert "会配合魂缚锁链限制出牌" in records["term/affliction"]["text"]
    assert "同回合" not in records["term/affliction"]["text"]
    assert records["term/affliction"]["qa"][0]["answer"] == "侵蚀附在卡牌；中毒施加给生物。"
    assert "撤销" not in records["term/affliction"]["text"]
    assert "持久范围" not in records["term/enchantment"]["text"]
    required = {
        "weak": [("hooks.rs", 1744), ("combat_loop.rs", 13764)],
        "ethereal": [("combat_loop.rs", 3680), ("combat_loop.rs", 4228)],
        "enchantment": [("hooks.rs", 12745)],
        "affliction": [("combat_loop.rs", 11739), ("combat_loop.rs", 9073), ("combat_loop.rs", 12597), ("lib.rs", 4506), ("combat_loop.rs", 635)],
    }
    for term, locations in required.items():
        sources = records[f"term/{term}"]["metadata"]["sources"]
        for filename, line in locations:
            assert any(s["path"].endswith(filename) and s["start_line"] <= line <= s["end_line"] for s in sources)


def test_preview_matches_build():
    path = Path("data/knowledge/v0/preview/structure/terms.json")
    assert json.loads(path.read_text()) == build()
