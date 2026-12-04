"""真 CS 抽样诊断：遮蔽不变性、计划汇总与现成宿主合成冒烟。"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from scripts.combat_pimc_cs import (
    END,
    FixtureSolver,
    Proposal,
    UnsupportedState,
    advance_plans,
    cross_evaluate,
    fixture_request,
    fixture_state,
    fixture_world,
    legal_actions,
    reveals,
    search,
    sts2_rs,
    vote,
)
from scripts.combatsolver_bridge.pool import ResidentWorker
from scripts.combatsolver_bridge.spec import harness_path
from scripts.combatsolver_eval import tier_args


def changed_hidden_state(state: Any) -> Any:
    raw = deepcopy(sts2_rs.state_to_dict(state))
    raw["deck"]["draw_pile"].reverse()
    for name in raw["rng_counters"]:
        raw["rng_counters"][name] += 13
        raw["rng"]["counters"][name] += 13
    return sts2_rs.state_from_dict(raw)


@pytest.mark.parametrize("mode", ["vote", "cross"])
def test_hidden_order_and_rng_do_not_change_request_or_action(mode: str) -> None:
    state = fixture_state()
    other = changed_hidden_state(state)
    visible = [legal_actions(x) for x in (state, other)]
    assert visible[0] == visible[1]
    assert state.ordered_hash() != other.ordered_hash()
    assert state.observation_hash() == other.observation_hash()
    seen: list[tuple[dict, dict, int]] = []

    def solve(world: Any, seed: int) -> Proposal:
        board = sts2_rs.state_to_dict(world)
        request = fixture_request(world, seed)
        seen.append((request, board["rng"], board["rng_counters"]["shuffle"]))
        first = legal_actions(world)[seed % len(legal_actions(world))]
        return Proposal((first,) if first == END else (first, END), won=True, loss=0)

    outcomes = []
    for x in (state, other):
        plans, _ = search(x, solve, k=8, seed=479, decision=3, mode=mode)
        outcomes.append(vote(plans, legal_actions(x)))
    assert seen[:8] == seen[8:]
    assert len({req["Seed"] for req, _, _ in seen}) == 8
    assert len({tuple(c["CardId"] for c in req["Cards"] if c["Pile"] == "Draw") for req, _, _ in seen}) > 1
    assert outcomes[0] is not None and outcomes[0] == outcomes[1]


def test_sampling_preserves_known_top_and_bottom() -> None:
    raw = sts2_rs.state_to_dict(fixture_state())
    draw = raw["deck"]["draw_pile"]
    raw["deck"]["pinned_top"] = [0]
    raw["deck"]["pinned_bottom"] = [len(draw) - 1]
    a = sts2_rs.state_from_dict(raw)
    top, bottom = draw[0]["id"], draw[-1]["id"]
    draw[1:-1] = reversed(draw[1:-1])
    b = sts2_rs.state_from_dict(raw)
    for seed in (19, 31, 87):
        one, two = [fixture_request(fixture_world(s, seed), seed) for s in (a, b)]
        assert one == two
        ids = [c["CardId"] for c in one["Cards"] if c["Pile"] == "Draw"]
        assert (ids[0], ids[-1]) == (top, bottom)


def test_vote_retains_only_matching_suffixes() -> None:
    a = {"action": "play", "card_index": 0, "target_index": None}
    b = {"action": "play", "card_index": 1, "target_index": 0}
    plans = [Proposal((a, END), True, 3), Proposal((a, b, END), True, 2), Proposal((b, END), True, 0)]
    assert vote(plans, [a, b, END]) == a
    left = advance_plans(plans, a)
    assert len(left) == 2
    assert vote(left, [b, END]) == b
    assert vote(left, [a]) is None


def test_cross_evaluation_uses_all_worlds(monkeypatch: pytest.MonkeyPatch) -> None:
    a = {"action": "play", "card_index": 0, "target_index": None}
    b = {"action": "play", "card_index": 1, "target_index": 0}
    p, q = Proposal((a, END), True, 0), Proposal((b, END), True, 2)
    seen: list[tuple[int, str]] = []

    def score(world: int, plan: tuple[dict, ...]) -> tuple[int, int, int, int]:
        seen.append((world, "a" if plan[0] == a else "b"))
        return (0, 0, ((0, 10) if plan[0] == a else (2, 2))[world], 0)

    monkeypatch.setattr("scripts.combat_pimc_cs.turn_score", score)
    assert cross_evaluate([p, q], [0, 1], [a, b, END]) == q
    assert seen == [(0, "a"), (1, "a"), (0, "b"), (1, "b")]


def test_draw_is_boundary_and_unsupported_root_fails_closed() -> None:
    raw = sts2_rs.state_to_dict(fixture_state())
    raw["deck"]["hand"][0]["id"] = "SHRUG_IT_OFF"
    state = sts2_rs.state_from_dict(raw)
    action = next(a for a in legal_actions(state) if a.get("card_index") == 0)
    assert reveals(state, action, 7)
    assert reveals(changed_hidden_state(state), action, 7)
    assert reveals(state, END, 7)
    with pytest.raises(UnsupportedState):
        fixture_request(state.sample_world(1), 1)


@pytest.mark.skipif(not harness_path().exists(), reason="需要现成的真 CS 离线宿主")
def test_stock_cs_action_ignores_actual_future(tmp_path: Path) -> None:
    state = fixture_state()
    other = changed_hidden_state(state)
    host = ResidentWorker(tmp_path, rev="v0.50.1", dop=1)
    solver = FixtureSolver(host, "fast", 5000)
    try:
        plans, _ = search(state, solver, k=1, seed=479, decision=0, mode="vote")
        second, _ = search(other, solver, k=1, seed=479, decision=0, mode="vote")
        assert solver.calls[0]["draw"] == solver.calls[1]["draw"]
        a, b = vote(plans, legal_actions(state)), vote(second, legal_actions(other))
        assert a is not None and a == b
    finally:
        host.close()


_SWEEP_SPECS = Path("runtime/combatsolver/full/merged.specs.jsonl")


@pytest.mark.skipif(not (harness_path().exists() and _SWEEP_SPECS.exists()), reason="需要真 CS 宿主和留出集规格")
def test_native_route_forecast_matches_fixed_deployment(tmp_path: Path) -> None:
    key = "Bd_Defect_01_12"
    with _SWEEP_SPECS.open() as stream:
        spec = next(r["spec"] for line in stream if (r := json.loads(line))["key"] == key)
    host = ResidentWorker(tmp_path, rev="v0.50.1", dop=1)
    try:
        result = host.run(dict(spec, bridge_pimc={"k": 1, "mode": "route"}), tier_args("fast"),
                          dump=False, timeout=120)
        assert result["exit"] == 0, result.get("error") or result.get("tail")
        battle = result["pimc"]
        assert battle["status"] == "ok" and battle["solve_calls"] == 1
        assert battle["initial_forecast_win"] and not battle["dead"]
        assert battle["initial_forecast_loss"] == battle["loss"] == 0
        assert len(battle["alignment"]) == len(battle["trace"]) > 0
        assert all(a["expected_loss"] == a["actual_loss"] for a in battle["alignment"])
    finally:
        host.close()
