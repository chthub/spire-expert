"""Statistics and versioned repair selection checks on small deterministic fixtures."""

from combat_repair import repairable
from combat_statistics import METRICS, summarize


def entry(seed, delta):
    a = {
        "hp_change": delta,
        "dead": 0.0,
        "active_potions": 1.0,
        "rounds": 3.0,
        "wins": 8,
        "deaths": 0,
    }
    m = {
        "hp_change": 0.0,
        "dead": 0.0,
        "active_potions": 1.0,
        "rounds": 3.0,
        "wins": 7,
        "deaths": 0,
    }
    return {
        "source_seed": seed,
        "alpha": a,
        "mcts": m,
        "delta": {key: a[key] - m[key] for key in METRICS},
    }


def test_cluster_seed_is_shared_across_roles_and_entries():
    s = summarize(
        [entry("same", 1), entry("same", 1), entry("other", 1)], bootstrap=100
    )
    assert s["n"] == 3 and s["clusters"] == 2 and s["worlds_per_side"] == 24
    assert s["delta"]["hp_change"] == {"mean": 1.0, "ci95": [1.0, 1.0]}
    assert s["alpha_all8_mcts_notall8"] == 3
    assert s["alpha"]["win_count_distribution"][8] == 3


def test_empty_group_is_explicit_not_nan():
    assert summarize([]) == {"n": 0, "clusters": 0}


def test_one_cluster_does_not_fake_confidence_interval():
    s = summarize([entry("same", 1), entry("same", -1)])
    assert s["delta"]["hp_change"] == {"mean": 0.0, "ci95": None}


def test_repair_only_accepts_the_demonstrated_synthetic_phase_mismatch():
    assert repairable(
        "native_choice_continuation_mismatch: {'$.phase': ['PlayerDraw', 'PlayerPlayPhase']}"
    )
    assert not repairable(
        "native_choice_continuation_mismatch: {'$.phase': ['PlayerDraw', 'PlayerPlayPhase'], '$.player.hp': [2, 3]}"
    )
    assert not repairable("unrepresentable_opening: dropped={'card': 1}")
