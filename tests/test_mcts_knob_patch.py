"""补丁 0003（搜索开关接出）的回归：不设新开关时，诚实战斗 MCTS 的逐步出牌与补丁前录制的结果逐项相同。

基准 ``tests/data/mcts_knob_default.json`` 由 ``record()`` 在补丁前的扩展上录制（每步 200 次模拟、固定种子）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "data" / "mcts_knob_default.json"
SCENARIOS = [
    ("Ironclad", ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH", "ANGER", "SHRUG_IT_OFF"], "SLIMES_WEAK", "monster"),
    ("Silent", ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5 + ["NEUTRALIZE", "SURVIVOR", "BACKFLIP"], "CULTISTS_NORMAL", "monster"),
    ("Defect", ["STRIKE_DEFECT"] * 4 + ["DEFEND_DEFECT"] * 4 + ["ZAP", "DUALCAST", "COLD_SNAP", "BALL_LIGHTNING"],
     "BYRDONIS_ELITE", "elite"),
]


def play(character: str, deck: list[str], encounter: str, room: str) -> dict:
    import sts2_rs

    cs = sts2_rs.build_scenario_state(11, character, deck, 60, 80, [], encounter, ascension=10, potions=[],
                                      game_version="v0.111.0")
    rm = sts2_rs.RunManager(seed=11, character=character, ascension_level=10, game_version="v0.111.0")
    rm.debug_enter_combat(cs, room)
    agent = sts2_rs.MctsCombatAgent(seed=3, sims=200, boss_sims=200)
    actions = []
    while rm.phase() == "combat" and not rm.is_over() and len(actions) < 400:
        record = agent.step(rm)
        if record is None:
            break
        actions.append(json.dumps(record.get("action"), sort_keys=True))
    return {"actions": actions, "hp": rm.current_hp}


def record() -> list[dict]:
    os.environ.setdefault("STS2_RUNAI_HONEST", "belief")
    return [play(*s) for s in SCENARIOS]


def _run(env: dict[str, str]) -> list[dict]:
    code = "import json, tests.test_mcts_knob_patch as t; print(json.dumps(t.record()))"
    out = subprocess.check_output([sys.executable, "-c", code], env={**os.environ, **env},
                                  cwd=Path(__file__).parents[1], text=True)
    return json.loads(out.strip().splitlines()[-1])


@pytest.mark.skipif(not FIXTURE.exists(), reason="基准未录制")
def test_default_search_unchanged_by_patch() -> None:
    want = json.loads(FIXTURE.read_text(encoding="utf-8"))
    env = {"STS2_RUNAI_HONEST": "belief", "PYTHONPATH": str(Path(__file__).parents[1])}
    env.pop("STS2_RUNAI_MCTS_OVERRIDES", None)
    assert _run(env) == want
    # 显式关掉三个新开关也与默认相同
    off = "dominance_pruning=0,use_lethal_detector=0,use_quiescence=0"
    assert _run({**env, "STS2_RUNAI_MCTS_OVERRIDES": off}) == want


def test_new_knobs_are_accepted() -> None:
    env = {"STS2_RUNAI_HONEST": "belief", "PYTHONPATH": str(Path(__file__).parents[1]),
           "STS2_RUNAI_MCTS_OVERRIDES": "dominance_pruning=1,use_lethal_detector=1,use_quiescence=1"}
    rows = _run(env)
    assert len(rows) == len(SCENARIOS) and all(r["actions"] for r in rows)


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(record(), ensure_ascii=False), encoding="utf-8")
