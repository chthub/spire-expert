"""第二版过滤、配额和冻结清单的最小回归。"""

import json
import math
import random

import pytest

from train.sft import unified_v2_data as data
from train.sft.unified_v2_protocol import BUDGETS


def test_step_probability_not_joint():
    p = data.probabilities([{"selected_probabilities": [0.4, 0.4]}])
    assert math.prod(p) < 0.2 and not any(x < 0.2 for x in p)
    assert any(
        x < 0.2 for x in data.probabilities([{"selected_probabilities": [0.19, 1.0]}])
    )
    assert data.probabilities([{"selected_probabilities": []}]) == []


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_probabilities(bad):
    with pytest.raises(ValueError):
        data.probabilities([{"selected_probabilities": [bad]}])


def test_quotas():
    assert data.quotas({"a": 10, "b": 100}, {"a": 1, "b": 2}, 90) == {"a": 10, "b": 80}
    assert data.quotas({"a": 100, "b": 100}, {"a": 1, "b": 2}, 90) == {"a": 30, "b": 60}
    with pytest.raises(ValueError):
        data.quotas({"a": 10}, {"a": 1}, 11)


def test_replay_repeat_and_no_mutation():
    pool = [
        ({"id": str(i)}, {"input_ids": [1] * 10, "completion_mask": [0, 1] * 5})
        for i in range(3)
    ]
    picked = data.pick(pool, 80, random.Random(3), repeat=True)
    assert data.size(picked) == 80 and len(picked) == 8
    assert len({x[0]["id"] for x in picked}) == 3
    assert all(x[-1]["completion_mask"] == [0, 1] * 5 for x in pool)
    once = data.pick(pool, 20, random.Random(3))
    assert len({x[0]["id"] for x in once}) == 2


def test_equivalence_does_not_raise_sampling_weight():
    evidence = [
        {
            "category": "MAP",
            "n": 100,
            "strict_correct": 30,
            "net_correct": 30,
            "high_n": 20,
            "high_net_correct": 5,
        },
        {
            "category": "SHOP",
            "n": 100,
            "strict_correct": 30,
            "net_correct": 80,
            "high_n": 20,
            "high_net_correct": 10,
        },
        {
            "category": "REST",
            "n": 100,
            "strict_correct": 70,
            "net_correct": 70,
            "high_n": 20,
            "high_net_correct": 18,
        },
    ]
    weights = data.category_weights(evidence)
    assert weights["MAP"]["weight"] == 2
    assert weights["SHOP"]["mostly_equivalent"] and weights["SHOP"]["weight"] == 1
    assert weights["REST"]["weight"] == 1.2
    assert all(1 <= r["weight"] <= 2 for r in weights.values())


def test_first_map_and_room_filter(tmp_path, monkeypatch):
    path = "runs/DEFECT/A00/TEST/dialogue.json"
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    rooms = [
        {"act": 1, "turns": [{"page_type": "MAP", "text": "地图"}]},
        {"act": 1, "turns": [{"page_type": "MAP", "text": "地图"}]},
        {"act": 2, "turns": [{"page_type": "MAP", "text": "地图"}]},
    ]
    target.write_text(json.dumps({"rooms": rooms}))
    demos = [
        {
            "room_index": i,
            "role": "assistant",
            "category": "MAP",
            "selected_probabilities": p,
        }
        for i, p in enumerate(([0.4, 0.4], [0.1, 1.0], [1.0]))
    ]
    target.with_name("demonstrations.json").write_text(json.dumps(demos))
    monkeypatch.setattr(data.base, "TEACHER", tmp_path)
    metas, counts = data.inspect((path, {0, 1, 2}))
    assert [m["room_index"] for m in metas] == [0, 1, 2]
    assert [m["long"] for m in metas] == [True, False, True]
    assert (
        counts["ALL/eligible"] == 3
        and counts["ALL/rejected"] == 0
        and counts["ALL/step_would_reject"] == 1
        and counts["ALL/old_rejected"] == 2
    )


def test_sparse_cell_repeat_quotas():
    q, multiplier = data.repeat_quotas({"a": 10, "b": 100}, {"a": 1, "b": 2}, 220)
    assert q == {"a": 20, "b": 200} and multiplier == 2
    assert data.repeat_quotas({"a": 100, "b": 100}, {"a": 1, "b": 2}, 90)[1] == 1
    with pytest.raises(ValueError):
        data.repeat_quotas({"a": 0}, {"a": 1}, 1)


def test_budget():
    assert sum(BUDGETS.values()) == 320_000_000
    assert BUDGETS["局外"] == 240_000_000
    assert sum(2 if a >= 7 else 1 for a in range(11)) == 15
