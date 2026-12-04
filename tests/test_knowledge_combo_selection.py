"""候选池抽样：联合上限、可复现、负面配额和覆盖优先。"""

from collections import Counter

import pytest

from datagen.knowledge.combo.select_train import (
    Candidate,
    allocate,
    choose,
    negative_or_waste,
    occurrence_entities,
    pair_key,
)


def _candidates():
    return [
        Candidate(
            id=f"{i}.{v}",
            group=f"g{i}",
            stratum=("伤害", "Ironclad", "card_card", "Common"),
            negative=i % 3 == 0,
            entities=frozenset({"card:BASH"}),
            factors=frozenset({"card:BASH"}),
            configuration=str(v),
            rank=i * 31 + v,
        )
        for i in range(30)
        for v in range(3)
    ]


def test_state_options_are_not_misclassified_as_cards():
    row = {
        "metadata": {
            "hand_card_ids": ["BASH"],
            "card_ids": ["BASH"],
            "kind": "card_status",
            "options": [{"entity": "虚弱", "verified": True}],
        }
    }
    assert occurrence_entities(row) == {"card:BASH"}


def test_allocate_is_exact_capped_and_represents_sparse_strata():
    result = allocate(30, {"large": 100, "small": 1, "medium": 20})
    assert sum(result.values()) == 30
    assert result["small"] == 1
    assert result["medium"] > 0
    assert result == allocate(30, {"large": 100, "small": 1, "medium": 20})
    with pytest.raises(ValueError, match="容量不足"):
        allocate(122, {"large": 100, "small": 1, "medium": 20})


def test_shared_pair_cap_and_no_repeated_numeric_configuration():
    groups = Counter()
    configurations = set()
    coverage = Counter()
    first, one = choose(
        _candidates(), 10, coverage, groups, configurations, {"card:BASH"}
    )
    fourth, four = choose(
        _candidates(), 10, coverage, groups, configurations, {"card:BASH"}
    )
    assert len(first) == len(fourth) == 10
    assert not first & fourth
    assert one["negative_or_waste"] == four["negative_or_waste"] == 3
    assert max(groups.values()) <= 3
    assert len(configurations) == 20
    assert coverage["card:BASH"] >= 3
    assert len(groups) >= 19


def test_choose_is_reproducible():
    a, _ = choose(_candidates(), 20, Counter(), Counter(), set(), {"card:BASH"})
    b, _ = choose(
        list(reversed(_candidates())), 20, Counter(), Counter(), set(), {"card:BASH"}
    )
    assert a == b


def test_negative_direction_respects_cost_and_benefit():
    assert negative_or_waste({"component": "focus_playable", "interaction": -1})
    assert not negative_or_waste({"component": "enemy_hp_loss", "interaction": 3})
    assert negative_or_waste({"component": "player_hp_loss", "interaction": 3})
    assert not negative_or_waste({"component": "player_hp_loss", "interaction": -3})
    assert not negative_or_waste({"component": "discard_count", "interaction": 3})


def test_same_entities_share_cap_across_upgrade_order_and_character():
    def row(a, b, character):
        return {
            "metadata": {
                "full_spec": {
                    "kind": "card_card",
                    "a": a,
                    "b": b,
                    "character": character,
                }
            }
        }

    assert pair_key(row("BASH", "ANGER", "Ironclad")) == pair_key(
        row("ANGER", "BASH+", "Silent")
    )
