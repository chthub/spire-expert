"""生成器测试使用真实先古与真实老师，测试产物不进入工程数据集。"""

import copy
import json
from typing import Any

import pytest
import yaml

import datagen.teacher_sft as generator
from datagen.teacher_sft import generate, label_record
from sim.actions import ActionMenu, execute_auto_step, prepare_actions
from sim.env import CHARACTERS, SpireEnv, Teacher
from train.sft.data import validate_dataset


@pytest.fixture(params=CHARACTERS)
def decision(request):
    env = SpireEnv().reset(10000, character=request.param)
    menu = prepare_actions(env)
    prompt = menu.prompt()
    metadata = {
        "split": "train",
        "seed": 10000,
        "character": request.param,
        "step": 1,
        "source": "Teacher/PPO+MCTS",
        "game_version": "v0.111.0",
        "neow_start": True,
        "hidden_info": "beliefdraw",
        "sims": 8,
        "boss_sims": 8,
        "teacher_audited": False,
    }
    record = Teacher(seed=10000, sims=8, boss_sims=8).step(env)
    return menu, prompt, record, metadata


def test_label_is_real_teacher_action_and_prompt_is_frozen(decision):
    menu, prompt, record, metadata = decision
    row = label_record(menu, prompt, record, metadata)
    number = json.loads(row["completion"][0]["content"])["动作"]
    assert menu.actions[number - 1] == row["metadata"]["teacher_action"]
    assert row["metadata"]["teacher_raw_action"] == record["action"]
    assert row["prompt"][1]["content"] == prompt
    assert "metadata" not in row["prompt"][1]["content"]
    assert json.loads(row["completion"][0]["content"]) == {"动作": number}


@pytest.mark.parametrize("mode", ["missing", "action", "phase", "invalid"])
def test_reject_unmatched_or_failed_teacher_record(decision, mode):
    menu, prompt, record, metadata = decision
    record = copy.deepcopy(record)
    if mode == "missing":
        record = None
    elif mode == "action":
        record["action"] = {"action": "end_turn"}
    elif mode == "phase":
        record["phase"] = "combat"
    else:
        record["result"] = "InvalidAction"
    with pytest.raises(ValueError):
        label_record(menu, prompt, record, metadata)


def test_refuse_clairvoyant_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("STS2_RUNAI_HONEST", "0")
    with pytest.raises(ValueError, match="非诚实"):
        generate(tmp_path / "data", 1, 1, 8, 8)


def test_small_real_generation_has_disjoint_seeds_and_all_characters(tmp_path):
    report = generate(tmp_path / "data", 1, 1, 8, 8)
    assert report["strategic_only"] is True
    assert report["input_mode"] == "independent"
    assert report["decision_mode"] == "agent"
    assert report["stable_order"] is True and report["stable_map"] is True
    for split in ("train", "validation"):
        assert report["splits"][split]["rows"] == 5
        assert report["splits"][split]["rejections"] == {}
    assert report["characters"] == list(CHARACTERS)
    assert report["multi_action_only"] is True
    datasets, _ = validate_dataset(tmp_path / "data")
    for rows in datasets.values():
        assert {row["metadata"]["character"] for row in rows} == set(CHARACTERS)
        assert all(len(row["metadata"]["legal_actions"]) > 1 for row in rows)
        assert all(row["metadata"]["step"] >= 1 for row in rows)
        assert all(row["metadata"]["phase"] != "combat" for row in rows)
    assert not set(report["splits"]["train"]["seeds"]) & set(
        report["splits"]["validation"]["seeds"]
    )


def test_label_record_preserves_raw_pick_and_maps_equivalent_target(decision):
    _, _, _, metadata = decision
    # 独立锻造夹具：真实执行同组中非代表的牌，不写入工程数据集。
    env = SpireEnv().reset(metadata["seed"], character=metadata["character"], mode="agent")
    assert env.rm is not None
    env.rm.debug_enter_rest_site()
    env.step({"action": "rest_option", "idx": 1})
    menu = prepare_actions(env)
    prompt = menu.prompt()
    raw = next(a for a in env.legal_actions() if menu.equivalent_action(a) != a)
    canonical = menu.equivalent_action(raw)
    phase = menu.phase
    result = env.step(raw)
    row = label_record(menu, prompt, {"phase": phase, "action": raw, "result": result}, metadata)
    assert row["metadata"]["teacher_raw_action"] == raw
    assert row["metadata"]["teacher_action"] == canonical
    assert menu.actions[json.loads(row["completion"][0]["content"])["动作"] - 1] == canonical


def test_label_record_rejects_single_action(decision):
    menu, _, _, metadata = decision
    single = ActionMenu(menu.phase, menu.actions[:1], menu.snapshot, menu.labels[:1])
    record = {"phase": single.phase, "action": single.actions[0], "result": "OK"}
    with pytest.raises(ValueError, match="至少两个合法动作"):
        label_record(single, single.prompt(), record, metadata)


def test_auto_steps_are_context_only_and_use_shared_prompt(tmp_path, monkeypatch):
    # 小型确定脚本：单选、单选、战斗、多选、单选、多选。
    # 使用真实共享菜单与自动执行函数，只替换环境和老师，不写工程集。
    teacher_calls = []

    class ScriptedEnv:
        def __init__(self):
            self.seed, self.character, self.index = 0, "Ironclad", 0
            self.mode = "parity"

        def reset(self, seed, character="Ironclad", *, mode="parity"):
            assert mode == "agent"
            self.seed, self.character, self.index = seed, character, 0
            self.mode = mode
            return self

        @property
        def is_over(self):
            return self.index >= 6

        @property
        def in_combat(self):
            return self.index == 2

        @property
        def phase(self):
            return "combat" if self.in_combat else "event"

        @property
        def floor(self):
            return self.index

        def legal_actions(self):
            if self.index in (0, 1, 4):
                return [{"action": "collect_treasure"}]
            if self.in_combat:
                return [{"action": "end_turn"}]
            return [{"action": "event_choice", "idx": i} for i in range(2)]

        def step(self, action):
            assert action in self.legal_actions()
            self.index += 1
            return "OK"

    class ScriptedTeacher:
        def __init__(self, **kwargs):
            pass

        def step(self, env):
            teacher_calls.append((env.seed, env.character, env.index))
            phase, action = env.phase, env.legal_actions()[0]
            result = env.step(action)
            return {"phase": phase, "action": action, "result": result}

    def observe(self, env, **kwargs):
        assert kwargs == {"stable_order": True, "stable_map": True, "map_layout": "full"}
        return {"角色": env.character, "测试种子": env.seed, "当前步骤": env.index}

    monkeypatch.setattr(generator, "SpireEnv", ScriptedEnv)
    monkeypatch.setattr(generator, "Teacher", ScriptedTeacher)
    monkeypatch.setattr("sim.actions.ObservationBuilder.observe", observe)
    output = tmp_path / "scripted"
    report = generate(output, 2, 2, 8, 8)
    datasets, _ = validate_dataset(output)
    assert len(teacher_calls) == 30  # 每角色每划分：战斗一步＋多选两步。
    assert {index for _, _, index in teacher_calls} == {2, 3, 5}
    for split, start in (("train", 10000), ("validation", 20000)):
        assert report["splits"][split]["rows"] == 10
        assert report["splits"][split]["counts"]["auto_steps_not_exported"] == 15
        assert report["splits"][split]["counts"]["combat_steps_not_exported"] == 5
        for character_index, character in enumerate(CHARACTERS):
            rows = [
                r for r in datasets[split] if r["metadata"]["character"] == character
            ]
            assert [r["metadata"]["step"] for r in rows] == [4, 6]
            env: Any = ScriptedEnv().reset(start + character_index, character, mode="agent")
            pending = [execute_auto_step(env, prepare_actions(env), step=1)]
            pending.append(execute_auto_step(env, prepare_actions(env), step=2))
            ScriptedTeacher().step(env)  # 战斗不加入自动执行历史。
            menu = prepare_actions(env, auto_steps=pending)
            assert rows[0]["prompt"][1]["content"] == menu.prompt()
            public = yaml.safe_load(rows[0]["prompt"][1]["content"].split("\n", 1)[1])
            assert public["公开局面"]["自动执行步骤"] == pending
            assert [entry["步"] for entry in pending] == [1, 2]
            ScriptedTeacher().step(env)
            pending.clear()
            assert len(menu.snapshot["自动执行步骤"]) == 2  # 共享菜单已深拷贝。
            pending.append(execute_auto_step(env, prepare_actions(env), step=5))
            assert (
                rows[1]["prompt"][1]["content"]
                == prepare_actions(env, auto_steps=pending).prompt()
            )
            assert all(len(row["metadata"]["legal_actions"]) == 2 for row in rows)
