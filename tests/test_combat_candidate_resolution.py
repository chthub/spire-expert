"""无药分支、选择屏复原与配对战损口径的最小回归。"""
from __future__ import annotations

import pytest

from scripts import combat_candidate_resolution as cr
from scripts.combat_candidate_summary import bounds, critical, pick_stats, truth_stats
from scripts.combat_decision_trace import action_key, run_action


def test_choice_replay_and_forced_branches(tmp_path, monkeypatch):
    monkeypatch.setenv("STS2_RUNAI_HONEST", "belief")
    monkeypatch.setenv("STS2_RUNAI_MCTS_OVERRIDES", cr.OVERRIDES)
    cs = cr.s.build_scenario_state(
        seed=47, character="Ironclad", deck=["DISCOVERY"] * 5 + ["STRIKE_IRONCLAD"] * 5,
        encounter="NIBBITS_NORMAL", hp=75, max_hp=80, relics=[], potions=["FIRE_POTION"],
        game_version="v0.111.0", ascension=10,
    )
    row = {"key": "test_choice", "state": cr.s.state_to_dict(cs), "character": "Ironclad", "room_type": "monster",
           "rm": {"seed": 47, "ascension": 10, "game_version": "v0.111.0"}}
    source = tmp_path / "entry.jsonl"
    cr.dump(source, row)
    rm = cr.make_entry(row)
    assert not any(a["action"] == "drink_potion" for a in rm.available_actions())
    raw = cr.s.state_to_dict(rm.combat_state())
    play = next(a for a in rm.available_actions() if a["action"] == "play_card"
                and raw["deck"]["hand"][a["hand_idx"]]["id"].endswith("DISCOVERY"))
    cr.apply(rm, play)
    cs = rm.combat_state()
    legal = rm.available_actions()
    point = {"id": "test_choice__0", "entry": row["key"], "source": [str(source), 1], "prefix": [play],
             "ordered_hash": cs.ordered_hash(), "search_hash": cs.search_hash(),
             "legal_run": legal, "pending": cs.pending_choice()}
    assert len(legal) >= 3
    _, restored = cr.restore(point)
    assert cr.structure(rm) == cr.structure(restored)
    world = cs.sample_world(624)
    assert world.observation_hash() == cs.observation_hash()
    view = cr.public_view().snapshot(cs, cr.s.state_to_dict(cs))
    rec = cr.CombatTeacher(seed=1, sims=20, boss_sims=20).agent.step(restored)
    point["candidates"] = cr.baseline_candidates(legal, rec, cr.s.state_to_dict(cs), view)
    assert all(r["visits"] for r in cr.root_stats(rec, point["candidates"])["actions"])
    for action in legal:
        # 同一个世界中，运行器强制动作与原生推演所用的接口走到同一后继。
        branch = world.clone()
        direct = cr.manager(row, world)
        a = run_action(action)
        assert action_key(a) in {action_key(b) for b in branch.legal_actions()}
        branch.apply(a)
        cr.apply(direct, action)
        assert branch.ordered_hash() == direct.combat_state().ordered_hash()
    a = point["candidates"][0]
    result = cr.finish(row, cs, a["run"], 624, 27, 15)
    assert result == cr.finish(row, cs, a["run"], 624, 27, 15)
    assert cr.rollout(cs, a["action"], [624, 111], [27, 19]) == cr.rollout(cs, a["action"], [624, 111], [27, 19])


def test_paired_uncertainty_and_ties():
    assert critical(32, 1) == pytest.approx(2.039513, abs=1e-5)
    assert critical(32, 10) > critical(32, 1)
    hp, xs = 30, list(range(32))
    assert bounds([x+3 for x in xs], xs, 3) == (3, 3, 3)
    data = [[{"hp": hp - loss, "gross": loss, "dead": hp == loss} for loss in [v] * 32] for v in (2, 2, 6, 30)]
    t = truth_stats(data, hp)
    assert t["gap"] == 28 and t["significant"]
    assert pick_stats(t, 1)["best"] and not pick_stats(t, 1)["bad"]
    assert pick_stats(t, 2)["regret"] == 4 and pick_stats(t, 2)["bad2"]
    assert t["stats"][-1]["deaths"] == 32
