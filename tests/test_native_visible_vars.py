"""原生事件对象变量与分步移除动作的回归。"""

from sim.native_action_plan import bind_recorded_removal, shop_removal_plans
from sim.textfmt import render_smart


def test_string_conditional():
    template = "{Relic.StringValue:cond:获得{Relic}|没有遗物}"
    assert (
        render_smart(template, {"Relic.StringValue": "石之剑", "Relic": "石之剑"})
        == "获得石之剑"
    )
    assert render_smart(template, {"Relic.StringValue": "", "Relic": ""}) == "没有遗物"


def test_numeric_conditional_unchanged():
    assert render_smart("{N:cond:>1?多|少}", {"N": 2}) == "多"
    assert render_smart("{N:cond:>1?多|少}", {"N": 1}) == "少"


def test_character_energy_prefix():
    assert (
        render_smart("{energyPrefix:energyIcons(1)}", {"energyPrefix": "defect"})
        == "[E]"
    )
    assert render_smart("{Energy:energyIcons()}", {"Energy": 2}) == "2[E]"


def test_shop_removal_uses_native_eligibility_and_root_indices():
    shop = {
        "state": {"choices": [["buy", "REMOVAL", 0, 75]]},
        "public_details": {
            "deck": [
                {"IsRemovable": True},
                {"IsRemovable": False},
                {"IsRemovable": True},
            ]
        },
    }
    plans = shop_removal_plans(shop)
    assert [plan.action for plan in plans] == [
        {"action": "shop_remove_card", "deck_idx": 0},
        {"action": "shop_remove_card", "deck_idx": 2},
    ]
    selection = {
        "action": 0,
        "state": {"choices": [["select", "A", 0]]},
        "public_details": {"choices": [{"deck_index": 2}]},
    }
    assert bind_recorded_removal(shop, selection) == plans[1]
    selection["state"]["choices"] = [["leave"]]
    assert bind_recorded_removal(shop, selection) is None
