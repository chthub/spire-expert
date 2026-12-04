"""验证同牌判定、排序对照及构造局面可复原。"""
from __future__ import annotations

import pytest

from scripts import combat_candidate_resolution as cr
from scripts.combat_candidate_followup import constructed_row, snapshot, toolbox_entry
from scripts.combat_candidate_followup import restore as restore_probe
from scripts.combat_candidate_followup_report import (
    group_copies,
    root_orders,
    search_seed,
    uniform,
)
from scripts.combat_decision_trace import JsonObject


def action(i: int, target: int | None = 0) -> dict[str, int | str | None]:
    return {"action": "play", "card_index": i, "target_index": target}


def test_copy_groups_and_root_rank():
    a = {"id": "STRIKE_NECROBINDER", "base_cost": 1, "stable_idx": 1}
    hand = [a, {**a, "stable_idx": 2}, {**a, "stable_idx": 3, "base_cost": 0}, {**a, "stable_idx": 4}]
    p = {"candidates": [{"action": action(0), "aliases": [action(1)]}, {"action": action(2), "aliases": []},
                         {"action": action(3, 1), "aliases": []}]}
    assert group_copies(p, hand) == [[(0, 0), (1, 0)]]
    assert root_orders({"actions": [{"q": 1.1, "visits": 5}, {"q": 1.2, "visits": 3},
                                   {"q": 1.2, "visits": 2}, {"q": None, "visits": 0}]}) == {"q": [1, 2], "visits": [0]}
    assert search_seed(0, 0) == 0x6E789E6AA1B965F4
    u = uniform({"means": [2, 2, 8], "stats": [{"deaths": d, "n": 32} for d in (0, 0, 6)]})
    assert u == pytest.approx({"hit": 2/3, "regret": 2, "death": 1/16})


def test_constructed_card_and_toolbox_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("STS2_RUNAI_HONEST", "belief")
    monkeypatch.setenv("STS2_RUNAI_MCTS_OVERRIDES", cr.OVERRIDES)
    deck = ["STRIKE_IRONCLAD"]*5 + ["DEFEND_IRONCLAD"]*5
    cs = cr.s.build_scenario_state(7, "Ironclad", deck, 62, 80, [], "SLIMES_WEAK",
                                   ascension=10, potions=["FIRE_POTION"], game_version="v0.111.0")
    row: JsonObject = {"key": "fixture", "state": cr.s.state_to_dict(cs), "character": "Ironclad", "room_type": "monster",
           "act": 1, "floor": 1, "seed": 7, "encounter": "SLIMES_WEAK",
           "spec": {"deck": [{"id": i, "upgrades": 0} for i in deck], "relics": [], "hp": 62, "max_hp": 80},
           "rm": {"seed": 7, "ascension": 10, "game_version": "v0.111.0"}}
    path = tmp_path / "fixture.jsonl"
    cr.dump(path, row)
    ref = str(path), 1
    derived = constructed_row(ref, "DISCOVERY")
    rm = cr.make_entry(derived)
    hand = cr.s.state_to_dict(rm.combat_state())["deck"]["hand"]
    assert len(hand) == len(row["state"]["deck"]["hand"]) and hand[-1]["id"] == "DISCOVERY"
    play = next(a for a in rm.available_actions() if a["action"] == "play_card" and a["hand_idx"] == len(hand)-1)
    cr.apply(rm, play)
    p = snapshot(derived, rm, [play], "generated", "DISCOVERY", 42)
    _, restored = restore_probe(p)
    assert restored.combat_state().pending_choice() == rm.combat_state().pending_choice()
    r, rm = toolbox_entry(ref)
    q = snapshot(r, rm, [], "generated", "TOOLBOX", 42)
    _, box = restore_probe(q)
    assert len(q["candidates"]) == 3 and box.combat_state().pending_choice()["kind"] == "add_generated_to_hand"
