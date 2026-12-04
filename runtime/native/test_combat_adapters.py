"""No-network unit checks for native references and the honest search boundary."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from combat_common import honest_native, sha
from combat_host import W
from combat_mcts import Mcts, engine, indexed_native, native_index
from sts2env.protocol import ActionKind, TokenKind, Zone


def test_unknown_order_and_rng_are_removed_before_conversion():
    a = {
        "rng": {"run_seed": 1, "counters": {"shuffle": 99}},
        "context": {},
        "draw_pile": [
            {"id": "CARD.ZAP", "index": 0},
            {"id": "CARD.DUALCAST", "index": 1},
        ],
        "enemies": [{"name": "A", "ai": {"future": 1}}],
    }
    b = deepcopy(a)
    b["rng"]["run_seed"] = 999
    b["draw_pile"].reverse()
    for index, card in enumerate(b["draw_pile"]):
        card["index"] = index
    row = {"floor": 17, "act": 1}
    left, right = honest_native(a, row), honest_native(b, row)
    assert sha(left) == sha(right)
    assert "rng" not in left and all("index" not in c for c in left["draw_pile"])
    assert "ai" not in left["enemies"][0]


def test_canonical_draw_indices_are_restored_without_future_order():
    raw = json.loads((W / "out/combat-vs-mcts/smoke-native.json").read_text())
    safe = honest_native(raw, {"floor": 2, "act": 1})
    reindexed = indexed_native(safe)
    assert [c["index"] for c in reindexed["draw_pile"]] == list(
        range(len(safe["draw_pile"]))
    )
    assert [c["id"] for c in reindexed["draw_pile"]] == [
        c["id"] for c in safe["draw_pile"]
    ]
    actor = Mcts()
    actor.begin({"character": "DEFECT", "room": "monster"}, 0)
    payload = actor.convert(safe)
    assert len(payload["deck"]["draw_pile"]) == len(safe["draw_pile"])


def fake_obs():
    ti = np.array(
        [
            [TokenKind.CREATURE, 1, Zone.ALLY, 0, 0],
            [TokenKind.CREATURE, 2, Zone.ENEMY, 0, 0],
            [TokenKind.CARD, 3, Zone.HAND, 0, 0],
            [TokenKind.POTION, 4, Zone.ALLY, 0, 0],
            [TokenKind.POTION, 4, Zone.ALLY, 0, 0],
        ]
    )
    tf = np.zeros((5, 20))
    tf[3, 0], tf[4, 0] = 0, 2
    ci = np.array(
        [
            [ActionKind.PLAY_CARD, 2, 1, 0, 0],
            [ActionKind.USE_POTION, 3, -1, 0, 0],
            [ActionKind.USE_POTION, 4, -1, 0, 0],
            [ActionKind.END_TURN, -1, -1, 0, 0],
        ]
    )
    return SimpleNamespace(tok_ints=ti, tok_feats=tf, cand_ints=ci)


def test_native_hand_and_enemy_references():
    obs = fake_obs()
    assert (
        native_index(obs, {}, {"action": "play_card", "hand_idx": 0, "target_index": 0})
        == 0
    )
    with pytest.raises(ValueError, match="No unique"):
        native_index(
            obs, {}, {"action": "play_card", "hand_idx": 0, "target_index": None}
        )
    assert native_index(obs, {}, {"action": "end_turn"}) == 3


def test_sparse_physical_potion_slots_are_not_dense_indices():
    board = {"player": {"potions": [{"index": 0}, {"index": 2}]}}
    assert (
        native_index(fake_obs(), board, {"action": "drink_potion", "potion_slot": 1})
        == 2
    )


def fixture_state():
    return engine.state_from_dict(
        json.loads((W / "out/combat-vs-mcts/smoke-wire.json").read_text())
    )


def test_policy_boundary_rejects_diagnostic_truth():
    actor = Mcts()
    actor.begin({"character": "DEFECT", "room": "monster"}, 0)
    cs = fixture_state()
    with pytest.raises(AssertionError, match="belief_view"):
        actor.manager(cs)
    assert actor.manager(cs.belief_view(0)).combat_state() is not None


def test_partial_choice_keeps_original_option_indices():
    cs = fixture_state()
    cards = engine.state_to_dict(cs)["deck"]["hand"]
    options = [
        {"id": c["id"], "upgraded": c["upgraded"], "pile": "hand", "index": i}
        for i, c in enumerate(cards)
    ]
    cs.open_injected_choice("discard_from_hand", options, 0, 3, can_skip=True)
    cs.apply_step({"action": "choose", "selection": [1]})
    assert len(cs.pending_choice()["cards"]) == len(cards)
    legal = [a["selection"] for a in cs.legal_actions()]
    assert [1] not in legal and [2] in legal
    cs.apply_step({"action": "choose", "selection": []})
    assert cs.pending_choice() is None
