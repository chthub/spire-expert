"""战斗 MCTS 出牌先验试验的最小回归：特征不读抽牌顺序、评测种子隔离、路线回放与命中率口径。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import sts2_rs

from scripts.combat_prior_dataset import canon, fight_samples
from scripts.combat_prior_labels import (
    load_rows,
    replay_route,
    sim_action,
    strip_potions,
)
from train.combat_prior.train import load, scores, uniform_scores

DECK = ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH", "ANGER", "SHRUG_IT_OFF"]


def scenario() -> dict:
    cs = sts2_rs.build_scenario_state(7, "Ironclad", DECK, 70, 80, [], "SLIMES_WEAK", ascension=10, potions=[],
                                      game_version="v0.111.0")
    return sts2_rs.state_to_dict(cs)


def test_features_ignore_draw_order() -> None:
    state = scenario()
    assert len(state["deck"]["draw_pile"]) >= 3
    shuffled = json.loads(json.dumps(state))
    shuffled["deck"]["draw_pile"] = list(reversed(shuffled["deck"]["draw_pile"]))
    for version in (1, 5):
        a = sts2_rs.rollout_features(sts2_rs.state_from_dict(state), version=version)
        b = sts2_rs.rollout_features(sts2_rs.state_from_dict(shuffled), version=version)
        assert a["state"] == b["state"]
        assert a["keys"] == b["keys"]
        assert a["x"] == b["x"]


def test_route_replay_and_samples() -> None:
    state = strip_potions(scenario())
    cs = sts2_rs.state_from_dict(state)
    hand = sts2_rs.state_to_dict(cs)["deck"]["hand"]
    first = hand[0]["id"]
    route = [{"kind": "PlayCard", "cardId": first, "cardOccurrence": 0, "targetIndex": 0, "turn": 1},
             {"kind": "EndTurn", "turn": 1}]
    assert sim_action(cs, {"kind": "PlayCard", "cardId": "NOPE", "cardOccurrence": 0}) is None
    result = replay_route(state, route)
    assert result["status"] == "done" and result["steps"] == 2
    samples, replay = fight_samples(state, route, 5)
    assert replay["matches"]
    assert samples, "出牌与结束回合都应产生决策样本"
    for sample in samples:
        assert sum(sample["label"]) >= 1
        assert len(sample["label"]) == len(sample["keys"]) == len(sample["x"])
    assert canon({"action": "end_turn"}) == canon({"action": "end_turn", "card_index": None})


def test_eval_seeds_never_enter_training(tmp_path: Path) -> None:
    base = tmp_path / "A" / "Ironclad"
    base.mkdir(parents=True)
    rows = [{"key": f"A_Ironclad_{s:02d}_00", "seed": s, "room_type": "boss", "pending_choice_turn1": False}
            for s in (3, 19, 20, 41)]
    (base / "seed-x.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert {r["seed"] for r in load_rows(tmp_path, allow_eval=False)} == {20, 41}
    npz = tmp_path / "Ironclad.npz"
    np.savez(npz, seed=np.array([20, 5]))
    npz.with_suffix(".vocab.json").write_text("{}", encoding="utf-8")
    with pytest.raises(AssertionError):
        load(npz)


def test_hit_rate_counts_duplicate_cards() -> None:
    batch = {"Y": np.array([[0, 1, 1, 0], [1, 0, 0, 0]], np.float32),
             "M": np.array([[1, 1, 1, 1], [1, 1, 0, 0]], bool)}
    logits = np.array([[0.0, 0.0, 5.0, 1.0], [0.0, 3.0, -1e9, -1e9]])
    s = scores(logits, batch, np.random.default_rng(0))
    assert s["top1"] == pytest.approx(0.5)
    assert s["top3"] == pytest.approx(1.0)
    u = uniform_scores(batch)
    assert u["top1"] == pytest.approx((2 / 4 + 1 / 2) / 2)
    assert u["top3"] == pytest.approx(1.0)


def test_pimc_choice_ignores_true_draw_order() -> None:
    from scripts.combat_pimc import choose
    from sim import combat_solver as solver

    state = strip_potions(scenario())
    shuffled = json.loads(json.dumps(state))
    shuffled["deck"]["draw_pile"] = list(reversed(shuffled["deck"]["draw_pile"]))
    budget = solver.Budget(4, 300, 6, 4, 4, 5.0, False, False, 1)
    a, _ = choose(sts2_rs.state_from_dict(state), 2, 7, budget)
    b, _ = choose(sts2_rs.state_from_dict(shuffled), 2, 7, budget)
    assert a == b
    assert a in sts2_rs.state_from_dict(state).legal_actions()
