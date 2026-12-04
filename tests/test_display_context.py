"""意图与牌堆文本使用公开数值，缺失原因仅记开发审计。"""

import copy
import re

import pytest

from sim.display_context import DisplayContext
from sim.render_audit import capture_fallbacks


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("kind", ["Attack", "DeathBlow"])
@pytest.mark.parametrize("damage_known,effective", [(True, None), (False, 987654321)])
def test_missing_intent_damage_is_clean_and_audited(lang, kind, damage_known, effective):
    context = DisplayContext(lang)
    with capture_fallbacks() as records:
        text, total = context._intent({"kind": kind, "effective_amount": effective, "amount": 123456789,
                                       "times": 2, "hidden_vars": {"secret": 456789123}}, damage_known)
    assert total is None
    assert "未知" in text if lang == "zhs" else "unknown" in text
    expected = ("濒死一击" if kind == "DeathBlow" else "攻击") if lang == "zhs" else ("Death blow" if kind == "DeathBlow" else "Attack")
    assert text.startswith(expected)
    assert not re.search(r"未核验|未校验|尚未|unverified|987654321|123456789|456789123|secret", text, re.IGNORECASE)
    assert records == [{"category": "intent_damage", "entity": kind, "detail": "effective damage unavailable"}]


@pytest.mark.parametrize("kind", ["Attack", "DeathBlow"])
@pytest.mark.parametrize("damage,hits", [(0, 3), (17, 2)])
def test_intent_dynamic_values_share_bilingual_numbers_without_fallback(kind, damage, hits):
    with capture_fallbacks() as records:
        zh, ztotal = DisplayContext()._intent({"kind": kind, "effective_amount": damage, "times": hits}, True)
        en, etotal = DisplayContext("eng")._intent({"kind": kind, "effective_amount": damage, "times": hits}, True)
    assert ztotal == etotal == damage * hits
    assert re.findall(r"\d+", zh) == re.findall(r"\d+", en) == [str(damage), str(hits), str(damage * hits)]
    assert records == []


def test_unknown_game_intent_and_missing_label_have_distinct_audits():
    context = DisplayContext()
    with capture_fallbacks() as records:
        assert context._intent({"kind": "Unknown"}, True) == ("未知", None)
        assert records == []
        assert context._intent({"kind": "FutureIntent"}, True) == ("未知意图", None)
    assert records == [{"category": "intent_kind", "entity": "FutureIntent", "detail": "intent label unavailable"}]


def test_pile_is_order_independent_and_does_not_emit_instance_fields():
    context = DisplayContext()
    cards = [{"id": "BASH", "upgraded": True, "uid": 987654321,
              "combat_vars": {"secret_future_cards": ["UNKNOWN_CARD"]}},
             {"id": "STRIKE_IRONCLAD", "stable_idx": 987654321},
             {"id": "BASH", "upgraded": True, "draw_order": [987654321]}]
    before = copy.deepcopy(cards)
    with capture_fallbacks() as records:
        text = context.pile(cards)
        assert text == context.pile(list(reversed(cards)))
    assert "痛击+ ×2" in text and "打击 ×1" in text
    assert all(value not in text for value in ("987654321", "secret_future_cards", "UNKNOWN_CARD", "draw_order"))
    assert cards == before and records == []
