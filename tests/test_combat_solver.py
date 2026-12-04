"""整场战斗求解器：回放一致、穷举对照、不支持语义显式报错（上帝视角，仅诊断）。"""
from __future__ import annotations

import copy
from typing import Any

import pytest
import sts2_rs

from scripts.combat_solver_exhaustive import build, judge
from sim import combat_solver as solver
from sim.env import SpireEnv, Teacher

rs: Any = sts2_rs
FAST = solver.replace_budget("low", time_limit_s=20.0)


def _scenario(character: str, deck: list[str], encounter: str, potions: list[str] | None = None, seed: int = 0):
    return rs.build_scenario_state(seed=seed, character=character, deck=deck, encounter=encounter, hp=40,
                                        max_hp=60, relics=["BURNING_BLOOD"], potions=potions or [], ascension=10,
                                        game_version="v0.111.0")


def _replay(cs, result: solver.SolveResult):
    state = copy.copy(cs)
    for step in result.route:
        assert state.apply_step(step.action) not in ("invalid_target", "illegal_play")
        assert state.ordered_hash() == step.hash_after
    return state


def test_route_replays_exactly_on_combat_state_with_choices():
    cs = _scenario("Silent", ["ACROBATICS", "SURVIVOR", "PREPARED", "NEUTRALIZE", "STRIKE_SILENT", "DEFEND_SILENT",
                              "DEADLY_POISON", "DAGGER_THROW"], "NIBBITS_WEAK")
    result = solver.solve(cs, budget=FAST)
    assert result.won and result.complete
    assert any(step.action["action"] == "choose" for step in result.route)
    final = _replay(cs, result)
    assert final.terminal_value()[0]
    assert rs.state_to_dict(final)["player"]["hp"] == result.final_hp


def test_route_replays_on_run_manager_and_matches_prediction():
    env = SpireEnv().reset(3, "Ironclad", 10, mode="agent")
    teacher = Teacher(seed=0, sims=50, boss_sims=50)
    while not env.in_combat:
        teacher.step(env)
    cs = env.combat_state()
    result = solver.solve(cs, budget=FAST, context=solver.context_from_env(env))
    assert result.won
    _replay(cs, result)
    for step in result.route:
        solver.execute_step(env, step)  # 每步核对真实引擎状态哈希，不一致即抛 RouteDivergence
    assert not env.in_combat and not env.is_over
    rm: Any = env.rm
    lingering = rm.combat_state()
    assert rs.state_to_dict(lingering)["player"]["hp"] == result.final_hp


def test_choice_actions_map_to_run_manager_semantics():
    assert solver.to_run_action({"action": "choose", "index": 2, "selection": [2]}) == {
        "action": "combat_resolve_choice", "option": 2}
    assert solver.to_run_action({"action": "choose", "index": 0, "selection": []}) == {
        "action": "combat_resolve_choice", "option": None}
    assert solver.to_run_action({"action": "choose", "index": 0, "selection": [0, 3]}) == {
        "action": "combat_resolve_choice_selection", "selection": [0, 3]}


@pytest.mark.parametrize(("scenario", "seed", "ascension"), [(0, 0, 0), (2, 0, 0), (3, 0, 0), (0, 3, 10)])
def test_beam_matches_exhaustive_optimum_on_small_fights(scenario, seed, ascension):
    cs = build(scenario, seed, ascension)
    root_round = solver._observe(cs).round
    exhaustive = solver.exhaustive_best(cs, max_round=root_round + 3, node_limit=300_000)
    result = solver.solve(cs, budget="low")
    beam = {"won": result.won, "deficit": result.strategic_deficit, "ended_turn": result.ended_turn}
    assert judge(exhaustive, beam, 4) in ("equal", "beam_better_longer", "beam_better", "both_lose")


def test_default_solve_uses_no_potions_and_potion_mode_is_separate():
    cs = _scenario("Ironclad", ["STRIKE_IRONCLAD"] * 3 + ["DEFEND_IRONCLAD"] * 2, "NIBBITS_WEAK",
                   potions=["FIRE_POTION", "BLOCK_POTION"])
    base = solver.solve(cs, budget=FAST)
    assert not base.potions_used
    assert all(step.action["action"] not in ("drink_potion", "potion") for step in base.route)
    only_fire = solver.solve(cs, budget=FAST, allow_potions=[0], max_potion_uses=1)
    assert set(only_fire.potions_used) <= {"FIRE_POTION"}
    report = solver.evaluate_potions(cs, budget=FAST)
    assert [row.potion_id for row in report["per_potion"]] == ["FIRE_POTION", "BLOCK_POTION"]
    for row in report["per_potion"]:
        assert row.required_hp_saved == row.strategic_cost  # 普通战回血折算×1
        assert row.meets_threshold == (row.won and row.hp_saved >= row.strategic_cost) or not base.won


def test_engine_rejection_and_exceptions_stop_explicitly(monkeypatch):
    cs = _scenario("Ironclad", ["STRIKE_IRONCLAD"] * 3 + ["DEFEND_IRONCLAD"] * 2, "NIBBITS_WEAK")
    monkeypatch.setattr(solver, "_apply", lambda state, action: "illegal_play")
    with pytest.raises(solver.SolverUnsupported, match="拒绝"):
        solver.solve(cs, budget=FAST)

    def boom(state, action):
        raise ValueError("NotImplemented effect")

    monkeypatch.setattr(solver, "_apply", boom)
    with pytest.raises(solver.SolverUnsupported, match="推演失败"):
        solver.solve(cs, budget=FAST)


def test_finished_root_is_rejected():
    cs = _scenario("Ironclad", ["STRIKE_IRONCLAD"] * 3 + ["DEFEND_IRONCLAD"] * 2, "NIBBITS_WEAK")
    result = solver.solve(cs, budget=FAST)
    final = _replay(cs, result)
    with pytest.raises(solver.SolverUnsupported, match="已经结束"):
        solver.solve(final, budget=FAST)


def test_strategic_deficit_follows_boss_relief():
    assert solver.strategic_deficit(20, 0, 10, "none") == 10
    assert solver.strategic_deficit(20, 0, 10, "act_clear") == 18
    assert solver.strategic_deficit(20, 0, 10, "run_ending") == 20
    assert solver.strategic_deficit(20, 3, 0, "none") == 23
    assert solver.strategic_deficit(0, 0, 30, "none", death_save_restored=30) == 270


def test_effective_enemy_hp_counts_test_subject_forms():
    """实验体：第一形态有效生命＝本形态＋第二、第三形态（A10：111+212+313），与 CombatSolver EffectiveEnemyHp 一致。"""
    cs = _scenario("Ironclad", ["STRIKE_IRONCLAD"] * 5, "TEST_SUBJECT_BOSS")
    assert solver._observe(cs).enemy_hp == 111 + 212 + 313


def test_effective_enemy_hp_handles_sentinel_and_reviving_enemies():
    """蒸汽喷发哨兵生命计 0；幻象复活中计最大生命；残杀千足虫死段在有接续的同伴存活时计接续数值。"""
    adaptable = [{"id": "ADAPTABLE", "amount": 1}]
    reattach = [{"id": "REATTACH", "amount": 25}]
    rows = [
        (212, 0, True, adaptable, "TestSubject", 212),  # 第二形态：再计第三形态 313
        (0, 0, False, [{"id": "ILLUSION", "amount": 1}], "Fogmog", 78),
        (0, 0, False, reattach, "DecimillipedeSegmentFront", 50),
        (30, 0, True, reattach, "DecimillipedeSegmentMiddle", 46),
    ]
    assert solver._pending_enemy_hp(rows) == 313 + 78 + 25
    lonely = [(0, 0, False, reattach, "DecimillipedeSegmentFront", 50)]
    assert solver._pending_enemy_hp(lonely) == 0

    class _Erupting:
        def terminal_value(self):
            return (False, 0.0)

        def get_state(self):
            return {"player": {"hp": 50, "max_hp": 80, "block": 0, "energy": 3, "powers": []}, "round": 9,
                    "hand": [], "draw_pile_count": 0, "discard_pile_count": 0,
                    "enemies": [{"hp": 999_999_999, "max_hp": 999_999_999, "block": 0, "is_alive": True,
                                 "id": "WaterfallGiant", "powers": []}]}

    obs = solver._observe(_Erupting())
    assert obs.enemy_hp == 0 and obs.alive == 0
