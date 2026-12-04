"""描述回退审计与公开牌面分离，缓存预热后仍按调用捕获。"""

import copy
import json
import re

import pytest

from sim.descriptions import Descriptions, _database
from sim.render_audit import capture_fallbacks, note_fallback


def test_capture_default_off_nested_and_exception_cleanup():
    note_fallback("outside", entity="not retained")
    with capture_fallbacks() as outer:
        assert outer == []
        note_fallback("first")
        with pytest.raises(RuntimeError), capture_fallbacks() as inner:
            note_fallback("nested", entity="cards:BASH", detail="missing Damage")
            raise RuntimeError("test cleanup")
        note_fallback("last")
    assert [item["category"] for item in outer] == ["first", "nested", "last"]
    assert inner == [{"category": "nested", "entity": "cards:BASH", "detail": "missing Damage"}]
    note_fallback("after")
    assert len(outer) == 3
    with capture_fallbacks() as fresh:
        assert fresh == []


def test_warm_database_cache_and_repeated_description_calls_are_audited():
    d = Descriptions()
    card = {"id": "BASH"}
    uncaptured = d.card_data(card, in_combat=True)
    assert _database.cache_info().currsize == 1
    with capture_fallbacks() as records:
        first = d.card_data(card, in_combat=True)
        first_records = copy.deepcopy(records)
        second = Descriptions().card_data(card, in_combat=True)
    assert uncaptured == first == second
    assert first_records
    assert records == first_records + first_records
    assert set(first_records[0]) == {"category", "entity", "detail"}
    assert "category" not in first and "detail" not in first and "fallback" not in json.dumps(first)


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_text_status_alone_does_not_add_model_text_or_audit_records(lang):
    d = Descriptions(lang)
    d._db = copy.deepcopy(d._db)
    card = {"id": "BASH", "cost_override": 1}
    expected_card = d.card_data(card, in_combat=True, damage={0: 17})
    expected_relic = d.entity_data("relics", "BURNING_BLOOD")
    d._db["cards"]["BASH"]["text_status"] = "mismatch"
    d._db["relics"]["BURNING_BLOOD"]["text_status"] = "unchecked"
    with capture_fallbacks() as records:
        assert d.card_data(card, in_combat=True, damage={0: 17}) == expected_card
        assert d.entity_data("relics", "BURNING_BLOOD") == expected_relic
    assert records == []
    assert d._db["cards"]["BASH"]["text_status"] == "mismatch"


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_true_dynamic_zero_values_do_not_trigger_fallback(lang):
    d = Descriptions(lang)
    with capture_fallbacks() as records:
        attack = d.card_data({"id": "STRIKE_IRONCLAD", "cost_override": 0}, in_combat=True, damage={0: 0})
        defense = d.card_data({"id": "DEFEND_IRONCLAD", "cost_override": 0}, in_combat=True, block=0)
        strength = d.entity_data("powers", {"name": "STRENGTH", "amount": 0, "display_amount": 0})
    assert attack["cost"] == defense["cost"] == defense["block"] == strength["amount"] == 0
    assert attack["per_target_damage"] == [{"target": 0, "damage": 0}]
    assert records == []


def test_target_dependent_damage_retains_real_previews_and_audits_base_effect():
    with capture_fallbacks() as records:
        data = Descriptions().card_data({"id": "BASH", "cost_override": 1, "base_damage": 8},
                                        in_combat=True, damage={0: 17, 2: 23})
    assert data["cost"] == 1
    assert data["per_target_damage"] == [{"target": 0, "damage": 17}, {"target": 2, "damage": 23}]
    assert "基础效果（伤害非最终值）" in data["description"]
    assert records == [{"category": "card_damage", "entity": "cards:BASH",
                        "detail": "target-dependent damage; base effect used with per-target previews"}]


def test_fallbacks_preserve_bilingual_public_numbers_without_internal_state():
    zh, en = Descriptions(), Descriptions("eng")
    cases = [
        ("card", {"id": "BASH", "base_damage": 8}),
        ("card", {"id": "ASHEN_STRIKE", "calculated_value": 29}),
        ("powers", {"id": "SLOW", "amount": 3, "counter": 987654321}),
        ("orbs", {"type": "Lightning", "passive": 17, "combat_vars": {"secret": 987654321}}),
        ("relics", {"id": "PEN_NIB"}),
    ]
    for kind, item in cases:
        with capture_fallbacks() as records:
            a = zh.card(item, in_combat=True) if kind == "card" else zh.entity(kind, item)
            b = en.card(item, in_combat=True) if kind == "card" else en.entity(kind, item)
        assert records
        assert re.findall(r"\d+", a) == re.findall(r"\d+", b)
        assert "987654321" not in a + b and "secret" not in a + b
        assert not re.search(r"未核验|未校验|尚未|unverified|text_status=", a + b, re.IGNORECASE)
