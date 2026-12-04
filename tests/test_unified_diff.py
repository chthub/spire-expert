"""决策差异的纯函数回归，不调用网络和推理模型。"""

from typing import Any

import pytest

from train.sft.unified_diff_engine import canonical
from train.sft.unified_diff_holdout import normalized, reward_difference
from train.sft.unified_diff_live import hp_bucket, measures, semantic
from train.sft.unified_diff_report import dist, ratio


@pytest.mark.parametrize(
    ("hp", "expected"),
    [(29, "<30%"), (30, "30–50%"), (50, "30–50%"), (70, "50–70%"), (71, ">70%")],
)
def test_hp(hp, expected):
    assert hp_bucket(hp, 100) == expected


def test_defaults():
    assert normalized(
        {"name": "奖励", "arguments": {"领取": [], "弃药": [], "离开": False}}
    ) == {"name": "奖励", "arguments": {}}
    assert normalized({"name": "奖励", "arguments": {"离开": True}})["arguments"][
        "离开"
    ]


def test_reward_card_skip_separate_from_potion():
    row = {
        "reward_items": [
            {"slot": 0, "kind": "PotionReward"},
            {"slot": 1, "kind": "CardReward", "cards": [{"id": "STRIKE_IRONCLAD"}]},
        ],
        "gold": {"arguments": {"领取": [1, [2, 1]], "离开": True}},
        "model": {"arguments": {"领取": [1], "离开": True}},
        "difference": "选择不同",
    }
    assert reward_difference(row)["difference"] == "老师拿牌模型跳过"
    assert row["teacher_cards"] == ["STRIKE_IRONCLAD"]


def test_reward_order_not_inferred_equivalent():
    row = {
        "reward_items": [],
        "gold": {"arguments": {"领取": [1, 2]}},
        "model": {"arguments": {"领取": [2, 1]}},
        "difference": "领取集合相同顺序或写法不同",
        "equivalent": False,
    }
    assert not reward_difference(row)["equivalent"]


def test_engine_preserves_rng_and_potion_positions():
    a: dict[str, Any] = {
        "run": {
            "deck": [{"id": "B"}, {"id": "A"}],
            "relics": ["Y", "X"],
            "potions": ["P", None],
        },
        "rng_counters": {"draw": 1},
    }
    b: dict[str, Any] = {
        "run": {
            "deck": [{"id": "A"}, {"id": "B"}],
            "relics": ["X", "Y"],
            "potions": ["P", None],
        },
        "rng_counters": {"draw": 1},
    }
    assert canonical(a, {}) == canonical(b, {})
    b["rng_counters"]["draw"] = 2
    assert canonical(a, {}) != canonical(b, {})
    b["rng_counters"]["draw"] = 1
    b["run"]["potions"] = [None, "P"]
    assert canonical(a, {}) != canonical(b, {})


def test_duplicate_native_options_keep_occurrence():
    choices = [["event", "POTION"], ["event", "POTION"]]
    first = {"action": choices[0], "choices": choices, "native_action": 0}
    second = first | {"native_action": 1}
    assert semantic(first) != semantic(second)


def test_unopened_card_reward_is_skip():
    run = {
        "act": 0,
        "floor": 1,
        "coord": [0, 0],
        "deck": [],
        "potions": [],
        "hp": 80,
        "max_hp": 100,
        "gold": 0,
    }
    r = {
        "step": 0,
        "page": "REWARDS",
        "action": ["leave"],
        "run": run,
        "choices": [["leave"]],
        "details": {
            "reward_items": [
                {
                    "kind": "CardReward",
                    "slot": 2,
                    "selected": False,
                    "cards": [{"id": "ZAP"}],
                }
            ]
        },
        "map": {"nodes": []},
        "extra": {},
    }
    pair = {
        "job": {"key": "unit", "character": "DEFECT", "ascension": 10},
        "sides": {
            "model": {
                "decisions": [r],
                "terminal": {"deck": []},
                "battles": [],
                "result": {"win": False},
            }
        },
    }
    cards = [x for x in measures(pair, "model") if x["kind"] == "card_reward"]
    assert len(cards) == 1 and cards[0]["skip"] and cards[0]["offered"] == ["ZAP"]


def test_upgrade_target_uses_semantic_card_object():
    run = {
        "act": 0,
        "floor": 1,
        "coord": [0, 0],
        "deck": [{"id": "ZAP", "up": 0, "cost": 1}],
        "potions": [],
        "hp": 80,
        "max_hp": 100,
        "gold": 0,
    }
    base = {"run": run, "map": {"nodes": []}, "extra": {}}
    rest = base | {
        "step": 0,
        "page": "REST_SITE",
        "action": ["rest", "SMITH"],
        "choices": [["rest", "SMITH"]],
        "details": {},
    }
    choice = ["select", "ZAP", 0, 0]
    upgrade = base | {
        "step": 1,
        "page": "CARD_SELECT",
        "action": choice,
        "choices": [choice],
        "native_action": 0,
        "details": {"choices": [{"deck_index": 0}], "context": "选 1 张升级"},
    }
    pair = {
        "job": {"key": "unit", "character": "DEFECT", "ascension": 10},
        "sides": {
            "model": {
                "decisions": [rest, upgrade],
                "terminal": {"deck": [{"id": "ZAP", "CurrentUpgradeLevel": 1}]},
                "battles": [],
                "result": {"win": False},
            }
        },
    }
    targets = [x for x in measures(pair, "model") if x["kind"] == "upgrade"]
    assert len(targets) == 1 and targets[0]["card"] == "ZAP"


def test_distributions_and_empty_denominator():
    assert dist([1, 2, 3, 4, 5]).startswith("1.00／2.00／3.00／4.00／5.00")
    assert "0个" in ratio(0, 0)
    assert "3/4" in ratio(3, 4)
