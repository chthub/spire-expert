"""按角色绑定冠军权重与显式 encoder schema，不依赖进程环境变量。"""

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import sts2_rs

from sim.env import (
    CHAMPIONS_PATH,
    CHARACTERS,
    SpireEnv,
    Teacher,
    teacher_champion_config,
)

ENGINE: Any = sts2_rs  # PyO3 动态导出没有 PpoRunAgent 的类型桩。


def declared(character):
    with CHAMPIONS_PATH.open("rb") as stream:
        entry = tomllib.load(stream)[character.lower()]
    return entry, str(CHAMPIONS_PATH.parent / entry["onnx"])


@pytest.mark.parametrize("character", CHARACTERS)
def test_actual_constructor_receives_each_characters_manifest_schema_and_weights(monkeypatch, character):
    native = ENGINE.PpoRunAgent
    calls = []

    def tracked(**kwargs):
        calls.append(kwargs)
        return native(**kwargs)

    monkeypatch.setattr(ENGINE, "PpoRunAgent", tracked)
    env = SpireEnv().reset(0, character, mode="agent")
    rm: Any = env.rm
    teacher = Teacher(seed=37, sims=11, boss_sims=29)
    actual = teacher.agent.evaluate_with_actions(rm)
    entry, model_path = declared(character)
    expected_kwargs = {"seed": 37, "sims": 11, "boss_sims": 29, "model_path": model_path, "features": entry["features"]}
    assert calls == [expected_kwargs]
    expected = native(**expected_kwargs).evaluate_with_actions(rm)
    assert actual == expected and actual is not None
    record = teacher.step(env)
    assert record is not None and record["action"] == actual[0][actual[3]]
    assert calls == [expected_kwargs]  # 评分与执行共享同一实例。
    assert rm.mode == "agent"


def test_dynamic_dispatch_uses_rm_character_and_caches_per_role(monkeypatch):
    native = ENGINE.PpoRunAgent
    calls = []

    def tracked(**kwargs):
        calls.append(kwargs)
        return native(**kwargs)

    monkeypatch.setattr(ENGINE, "PpoRunAgent", tracked)
    teacher = Teacher(seed=7, sims=5, boss_sims=9)
    ironclad = SpireEnv().reset(0, "Ironclad", mode="agent")
    silent = SpireEnv().reset(0, "Silent", mode="agent")
    iron_rm: Any = ironclad.rm
    silent_rm: Any = silent.rm
    first = teacher.agent.evaluate(iron_rm)
    teacher.agent.evaluate_with_actions(silent_rm)
    assert teacher.agent.evaluate(iron_rm) == first
    # 自定义场景可能重新注入 rm；分派依据真实 rm，不能沿用 env 的旧角色字段。
    ironclad.rm = silent_rm
    record = teacher.step(ironclad)
    assert record is not None
    record = teacher.agent.step(iron_rm)
    assert record is not None
    assert [Path(c["model_path"]).name for c in calls] == [declared(c)[0]["onnx"] for c in ("Ironclad", "Silent")]
    assert [c["features"] for c in calls] == ["card_mods,reward_upgrade", ""]
    assert len(teacher.agent._agents) == 2


def test_hostile_environment_cannot_override_schema_or_weights_in_fresh_process():
    # 新进程确保 Rust Features::active 的 OnceLock 没有被此前测试预先初始化。
    program = """
from pathlib import Path
import tomllib
import sts2_rs
from sim.env import CHARACTERS, CHAMPIONS_PATH, SpireEnv, Teacher
with CHAMPIONS_PATH.open('rb') as stream:
    manifest = tomllib.load(stream)
teacher = Teacher(seed=0)
for character in CHARACTERS:
    rm = SpireEnv().reset(0, character, mode='agent').rm
    entry = manifest[character.lower()]
    expected = sts2_rs.PpoRunAgent(seed=0, model_path=str(CHAMPIONS_PATH.parent / entry['onnx']), features=entry['features'])
    assert teacher.agent.evaluate_with_actions(rm) == expected.evaluate_with_actions(rm)
assert len(teacher.agent._agents) == len(CHARACTERS)
print('all five roles matched explicit manifest settings')
"""
    env = {**os.environ, "STS2_PPO_FEATURES": "this_feature_must_not_be_read", "STS2_RUNAI_PPO": "/nonexistent/forbidden-override.onnx", "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all five roles matched explicit manifest settings" in result.stdout


def test_upgraded_reward_matches_manifest_probabilities_and_differs_from_empty_schema(monkeypatch):
    monkeypatch.setenv("STS2_PPO_FEATURES", "card_kind")
    env = SpireEnv().reset(0, mode="agent", neow_start=False)
    rm: Any = env.rm
    rm.force_add_card("INFLAME")
    rm.debug_open_card_offer([{"id": "Inflame", "upgraded": True}, "Bash", "Inflame"])
    entry, model_path = declared("Ironclad")
    teacher = Teacher(seed=0)
    actual = teacher.agent.evaluate_with_actions(rm)
    expected = ENGINE.PpoRunAgent(seed=0, model_path=model_path, features=entry["features"]).evaluate_with_actions(rm)
    empty = ENGINE.PpoRunAgent(seed=0, model_path=model_path, features="").evaluate_with_actions(rm)
    assert actual == expected and actual is not None and empty is not None
    actions, probabilities, value, argmax = actual
    assert probabilities[0] > 0.95 and probabilities[2] < 0.05
    assert abs(empty[1][0] - empty[1][2]) < 1e-7
    assert max(abs(a - b) for a, b in zip(probabilities, empty[1], strict=True)) > 0.46
    assert teacher.agent.evaluate(rm) == (probabilities, value, argmax)
    twin = env.clone()
    record = teacher.step(twin)
    assert record is not None and record["action"] == actions[argmax]
    twin_rm: Any = twin.rm
    assert twin_rm.master_deck_detailed()[-1] == ("Inflame", True)
    assert rm.master_deck_detailed()[-1] == ("Inflame", False)


def test_injected_agent_step_remains_compatible():
    env = SpireEnv().reset(0)
    chosen = env.legal_actions()[1]

    class Injected:
        def step(self, rm):
            rm.take_action(chosen)
            return {"action": chosen}

    teacher = Teacher(seed=0)
    teacher.agent = Injected()
    assert teacher.step(env) == {"action": chosen}


def test_manifest_path_is_independent_of_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = teacher_champion_config("Ironclad")
    assert config["manifest"] == str(CHAMPIONS_PATH)
    assert config["features"] == "card_mods,reward_upgrade"
    assert Path(config["model_path"]).is_file()


def test_unknown_role_does_not_fall_back_to_ironclad():
    with pytest.raises(ValueError, match="未知老师角色"):
        teacher_champion_config("Fool")
