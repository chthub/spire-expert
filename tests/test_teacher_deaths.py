"""老师死因审计：只用老师序列核验，重放替身不启动整局或模型。"""
from __future__ import annotations

import copy
import hashlib
import json
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import audit_teacher_deaths as audit


def test_original_teacher_log_has_only_sequence_and_terminal_fields(tmp_path):
    teacher = {"status": "death", "over": True, "won": False, "floor": 46, "steps": 2}
    (tmp_path / "summary.json").write_text(json.dumps({"teacher": teacher, "model": {"enemy": "SECRET_MODEL_FOE"}}))
    records: list[dict[str, Any]] = [{"类型": "开始"},
               {"类型": "老师执行", "步": 1, "阶段": "event", "层数": 0, "执行者": "PPO战略"},
               {"类型": "老师执行", "步": 2, "阶段": "combat", "层数": 46, "执行者": "诚实CombatTeacher"},
               {"类型": "结束", **teacher}]
    (tmp_path / "teacher.jsonl").write_text("\n".join(json.dumps(row) for row in records))
    original = audit.original_run(tmp_path)
    assert len(original["executions"]) == 2 and "enemy" not in original["log_keys"]
    assert "SECRET_MODEL_FOE" not in json.dumps(original)
    records[-1]["floor"] = 45
    (tmp_path / "teacher.jsonl").write_text("\n".join(json.dumps(row) for row in records))
    with pytest.raises(ValueError, match="floor"):
        audit.original_run(tmp_path)


def test_all_wins_produces_expected_empty_death_distribution():
    rows = [{"character": "Ironclad", "ascension": 5, "status": "victory", "floor": 45,
             "seed": seed, "teacher_log_has_enemy_fields": False} for seed in range(20)]
    stats = audit.floor_statistics(rows)
    iron = next(row for row in stats["groups"] if row["character"] == "Ironclad")
    assert iron["wins"] == 20 and iron["deaths"] == 0
    assert iron["death_floors"] == {} and iron["death_seeds"] == []
    assert stats["total_deaths"] == 0


def test_public_combat_reads_no_draw_order_rng_or_enemy_ai(monkeypatch):
    raw = {"turn": 2, "player": {"hp": 7, "max_hp": 95, "block": 12, "energy": 0},
           "encounter": [{"kind": "TestSubject", "hp": 240, "max_hp": 313, "block": 0,
                          "is_dead": False, "is_escaped": False, "ai": "SECRET_AI"}],
           "deck": {"draw_pile": "SECRET_FUTURE"}, "rng": "SECRET_CURSOR"}
    monkeypatch.setattr(audit.sts2_rs, "state_to_dict", lambda _: raw)
    env = SimpleNamespace(combat_state=lambda: object(), rm=SimpleNamespace(combat_state=lambda: object()))
    names = SimpleNamespace(name=lambda kind, identifier: "实验体 #C14")
    actual = audit.public_combat(env, names)
    assert actual is not None and actual["enemies"][0]["name"] == "实验体 #C14"
    assert "SECRET" not in json.dumps(actual)


@pytest.fixture
def fake_replay(tmp_path, monkeypatch):
    expected = [{"步": 1, "阶段": "event", "层数": 46, "执行者": "PPO战略"},
                {"步": 2, "阶段": "combat", "层数": 46, "执行者": "诚实CombatTeacher"},
                {"步": 3, "阶段": "combat", "层数": 46, "执行者": "诚实CombatTeacher"}]
    original = {"executions": expected,
                "summary": {"status": "death", "won": False, "over": True, "floor": 46, "steps": 3}}
    case = {"cell": "Ironclad_A10", "character": "Ironclad", "ascension": 10, "seed": 0,
            "source": str(tmp_path / "ORIGINAL"), "floor": 46, "status": "death",
            "protocol": {"game": {"sims": 1000, "boss_sims": 4000}, "game_version": "v0.111.0"}}

    class Env:
        step_number = 0
        rm: Any

        def __init__(self):
            self.rm = SimpleNamespace(act_index=3, current_room=lambda: {"room_type": "boss", "map_coord": (3, 17)},
                                      combat_state=lambda: self)

        @property
        def floor(self):
            return 0 if self.step_number == 0 else 46

        @property
        def phase(self):
            return "event" if self.step_number == 0 else "combat" if self.step_number < 3 else "run_over"

        @property
        def is_over(self):
            return self.step_number == 3

        @property
        def in_combat(self):
            return self.phase == "combat"

        @property
        def won(self):
            return False

        def combat_state(self):
            return self if self.in_combat else None

    env = Env()

    def step(value):
        value.step_number += 1
        value.rm.current_hp = 0 if value.step_number == 3 else 53
        value.rm.max_hp = 95
        return {}

    agents = []

    def agent(**config):
        assert config == {"seed": 0, "sims": 1000, "boss_sims": 4000}
        instance = SimpleNamespace(step=step)
        agents.append(instance)
        return instance

    def raw(value):
        hp = 0 if value.step_number == 3 else 53
        return {"turn": value.step_number, "player": {"hp": hp, "max_hp": 95, "block": 0, "energy": 3},
                "encounter": [{"kind": "TestSubject", "hp": 214, "max_hp": 313, "block": 0,
                               "is_dead": False, "is_escaped": False}]}

    monkeypatch.setattr(audit, "SpireEnv", lambda: SimpleNamespace(reset=lambda *a, **kw: env))
    monkeypatch.setattr(audit, "Teacher", agent)
    monkeypatch.setattr(audit, "CombatTeacher", agent)
    monkeypatch.setattr(audit, "Descriptions", lambda _: SimpleNamespace(name=lambda *a: "实验体 #C14"))
    monkeypatch.setattr(audit.sts2_rs, "state_to_dict", raw)
    monkeypatch.setattr(audit, "verify_protocol", lambda _: {"sha256": "verified"})
    monkeypatch.setattr(audit, "original_run", lambda _: original)
    return case, original, env, tmp_path / "AUDIT"


def test_verified_replay_keeps_entry_and_post_terminal_hp(fake_replay):
    case, _original, _env, output = fake_replay
    result = audit.replay(case, output)
    assert result["replay_status"] == "verified" and result["matched_steps"] == 3
    death = result["death_evidence"]
    assert death["last_battle"]["room_type"] == "boss"
    assert death["last_battle"]["entry"]["enemies"][0]["id"] == "TestSubject"
    assert death["post_terminal"]["player"]["hp"] == death["post_terminal_player"]["hp"] == 0
    stats = audit.aggregate_replays([result])
    assert stats["verified"] == 1 and stats["enemy_groups"][0]["enemy_names"] == ["实验体 #C14"]


@pytest.mark.parametrize("field,value", [("阶段", "map_choice"), ("层数", 45), ("执行者", "PPO战略")])
def test_any_sequence_mismatch_prevents_death_attribution(fake_replay, field, value):
    case, original, _env, output = fake_replay
    original["executions"][1][field] = value
    result = audit.replay(case, output)
    assert result["replay_status"] == "mismatch" and result["matched_steps"] == 1
    assert result["terminal"]["steps"] == 2
    assert "death_evidence" not in result
    stats = audit.aggregate_replays([result])
    assert stats["enemy_groups"] == [] and stats["mismatched"] == 1


def test_terminal_mismatch_prevents_death_attribution_even_when_sequence_matches(fake_replay):
    case, original, _env, output = fake_replay
    original["summary"].update(status="victory", won=True)
    result = audit.replay(case, output)
    assert result["matched_steps"] == 3 and result["replay_status"] == "mismatch"
    assert not result["terminal_matches"] and "death_evidence" not in result


def test_enemy_combinations_are_order_independent_and_count_each_death_once(fake_replay):
    case, _original, _env, output = fake_replay
    first = audit.replay(case, output)
    enemies = first["death_evidence"]["last_battle"]["entry"]["enemies"]
    enemies[:] = [{"id": "A", "name": "甲"}, {"id": "B", "name": "乙"}]
    second = copy.deepcopy(first)
    second["seed"] = 1
    second["death_evidence"]["last_battle"]["entry"]["enemies"].reverse()
    stats = audit.aggregate_replays([first, second])
    assert len(stats["enemy_groups"]) == 1
    assert stats["enemy_groups"][0]["deaths"] == 2
    assert len(stats["deaths"]) == 2
    assert stats["enemy_groups"][0]["enemy_ids"] == ["A", "B"]
    assert stats["deaths"][0]["evidence_path"].endswith("Ironclad_A10/seed-00.json")


def test_existing_result_is_reused_without_another_game(fake_replay, monkeypatch):
    case, _original, _env, output = fake_replay
    first = audit.replay(case, output)
    monkeypatch.setattr(audit, "SpireEnv", lambda: pytest.fail("重跑了已存在的重放"))
    assert audit.replay(case, output) == first


def test_encounter_names_require_exact_room_and_full_enemy_multiset():
    ids = ["DECIMILLIPEDE_SEGMENT_FRONT", "DECIMILLIPEDE_SEGMENT_MIDDLE", "DECIMILLIPEDE_SEGMENT_BACK"]
    row = {"id": "DECIMILLIPEDE_ELITE", "zhs": {"name": "残杀千足虫", "room_type": "Elite",
                                                               "monsters": [{"id": identifier} for identifier in ids]}}
    observed = ["DecimillipedeSegmentBack", "DecimillipedeSegmentFront", "DecimillipedeSegmentMiddle"]
    assert audit.encounter_matches(observed, "elite", [row]) == [{"id": "DECIMILLIPEDE_ELITE", "name": "残杀千足虫"}]
    assert audit.encounter_matches(observed[:-1], "elite", [row]) == []
    assert audit.encounter_matches(observed + observed[:1], "elite", [row]) == []
    assert audit.encounter_matches(observed, "monster", [row]) == []
    other = {**row, "id": "ANOTHER_ENCOUNTER"}
    assert len(audit.encounter_matches(observed, "elite", [row, other])) == 2
    random_group = {"id": "RANDOM_GROUP", "zhs": {"name": "随机组合", "room_type": "Elite", "monsters": None}}
    assert audit.encounter_matches(observed, "elite", [random_group]) == []


def test_verify_protocol_rejects_changed_weights_or_exclusions(tmp_path, monkeypatch):
    weights = tmp_path / "teacher.onnx"
    weights.write_bytes(b"fixture weights")
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    champion = {"model_path": str(weights), "sha256": sha, "features": "card_mods,reward_upgrade"}
    protocol = {"game_version": "v0.111.0", "neow_start": True, "teacher_decision_mode": "agent",
                "search": "beliefdraw", "combat_teacher_seed": 0, "game": {"sims": 1000, "boss_sims": 4000},
                "metadata": {"event_exclusions": {"ids": list(audit.EXCLUDED_EVENT_IDS)}}, "teacher_metadata": champion}
    case: dict[str, Any] = {"character": "Ironclad", "protocol": protocol}
    monkeypatch.setattr(audit, "teacher_champion_config", lambda _: champion)
    assert audit.verify_protocol(case)["sha256"] == sha
    changed = copy.deepcopy(case)
    changed["protocol"]["metadata"]["event_exclusions"]["ids"] = []
    with pytest.raises(ValueError, match="排除名单"):
        audit.verify_protocol(changed)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="权重/schema"):
        audit.verify_protocol(case)
