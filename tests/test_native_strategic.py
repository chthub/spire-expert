"""原生公开投影的独立单测，不依赖宿主／权重或网络。"""
import pytest

from sim.compact_battle import BattleSummary, battle_summary_fields
from sim.compact_view import _Labels, _upgrade_text
from sim.native_strategic import NativePageError, NativeStrategicAdapter


@pytest.fixture
def adapter(tmp_path):
    (tmp_path / "events.json").write_text('{"E.description":"获得{Gold}金币。","E.energy":"获得{Energy:energyIcons()}。"}')
    return NativeStrategicAdapter(tmp_path)


def test_localized_current_numbers(adapter):
    assert adapter.localize("E.description", {"Gold": 27}) == "获得27金币。"
    assert adapter.localize("E.energy", {"Energy": 2}) == "获得2点能量。"


def test_missing_event_variables_are_explicit(adapter):
    with pytest.raises(NativePageError, match="Gold"):
        adapter.localize("E.description", {})


def test_unknown_name_is_not_a_successful_translation(adapter):
    with pytest.raises(NativePageError, match="名称对不上"):
        adapter.name("cards", "NO_SUCH_NATIVE_CARD")


def test_card_instance_damage_and_default_replay(adapter):
    card = {"id": "STRIKE_DEFECT", "up": 0}
    normal = adapter.raw_card(card, {"cost": 1, "BaseReplayCount": 0, "variables": {"Damage": {"base_value": 6}}})
    assert "base_replay_count" not in normal
    assert "base_damage" not in normal
    grown = adapter.raw_card(card, {"cost": 1, "BaseReplayCount": 2, "variables": {"Damage": {"base_value": 8}}})
    assert grown["base_damage"] == 8
    assert grown["base_replay_count"] == 2


def test_unplayable_card_is_not_x_cost(adapter):
    raw = adapter.raw_card({"id": "ASCENDERS_BANE", "up": 0, "cost": -1})
    assert raw["base_cost"] == -2


def test_upgrade_uses_native_post_upgrade_instance(adapter):
    raw = {"id": "STRIKE_DEFECT", "upgraded": False, "base_damage": 8}
    upgraded = {"id": "STRIKE_DEFECT", "upgraded": True, "base_damage": 11}
    row = {"牌组编号": 0, "升级后牌面": upgraded}
    deck = adapter.builder._translate(adapter.builder._deck([raw]))
    names = _Labels(deck, [raw], adapter.builder)
    result = _upgrade_text(row, adapter.builder._translate(adapter.builder._card(raw)), raw,
                           names, "打击", adapter.builder)
    assert "8" in result and "11" in result


def test_battle_encounter_and_potion_count_fallback(adapter):
    summary = BattleSummary((), 3, 7, (), "VANTOM_BOSS", 2)
    fields = battle_summary_fields(summary, adapter.text)
    assert fields == ["遭遇：墨影幻灵", "3回合", "掉血7", "用药2瓶"]
