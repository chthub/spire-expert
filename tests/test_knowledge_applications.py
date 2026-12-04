"""逐题重跑40个CPU夹具，并用独立算术核对执行答案。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter

import pytest

from datagen.knowledge import applications as app
from datagen.knowledge import facts

EXPECTED = {
    "MEMENTO_MORI": (9 + 4 * 2, 11 + 5 * 1),
    "PRECISE_CUT": (13 - 2 * 1, 16 - 2 * 3),
    "REAVE": (10 + 3, 13 + 2 - 4),
    "ANGER": (6 + 2, 8 + 1 - 4),
    "ECHO_FORM": (1 + 1, 8 * 2),
    "ANCHOR": (10 + 5, 10 + 8),
    "VAJRA": (1 + 2, 1 + 5),
    "BURNING_BLOOD": (min(80, 70 + 6), min(80, 78 + 6)),
    "BAG_OF_PREPARATION": (min(10, 5 + 2), min(6, 5 + 2)),
    "MUMMIFIED_HAND": (0, 0),
    "FLEX_POTION": (2 + 5, 4 + 5),
    "STRENGTH_POTION": (2 + 2, 4 + 2),
    "DEXTERITY_POTION": (2 + 2, 4 + 2),
    "FIRE_POTION": (20 - 6, 20 - 13),
    "BLOCK_POTION": (4 + 12, 9 + 12),
    "SHRINKER_BEETLE": (7 + 2 - 3, 8 + 3 - 5),
    "NIBBIT": (12 + 2 - 3, 13 + 3 - 5),
    "FUZZY_WURM_CRAWLER": (4 + 2 - 3, 6 + 3 - 5),
    "LAGAVULIN_MATRIARCH": (19 + 2 - 3, 21 + 3 - 5),
    "AEONGLASS": (22 + 2 - 3, 26 + 3 - 5),
}
PARAMS = [(entity, split) for entity in EXPECTED for split in ("train", "exam")]


@pytest.fixture(scope="module")
def cases():
    return {(c["entity_id"], c["split"]): c for c in app.application_cases()}


def test_exact_twenty_entities_forty_disjoint_cases(cases):
    assert len(cases) == 40
    assert {entity for entity, _ in cases} == {
        id_ for ids in facts.SAMPLE_IDS.values() for id_ in ids
    }
    assert Counter(c["category"] for c in cases.values()) == dict.fromkeys(
        facts.SAMPLE_IDS, 10
    )
    assert len({c["id"] for c in cases.values()}) == 40
    assert len({c["question"] for c in cases.values()}) == 40
    for entity in EXPECTED:
        train, exam = cases[entity, "train"], cases[entity, "exam"]
        assert train["id"] != exam["id"]
        assert train["question"] != exam["question"]
        assert (
            train["source"]["fixture"]["scenario"]
            != exam["source"]["fixture"]["scenario"]
            or train["source"]["fixture"]["events"]
            != exam["source"]["fixture"]["events"]
        )
    for case in cases.values():
        assert case["source"]["kind"] == "engine_execution"
        assert (facts.ROOT / case["source"]["path"]).is_file()
        assert case["source"]["fixture"]["game_version"] == "v0.111.0"
        assert case["source"]["fixture"]["engine_build"]
        assert not re.search(r"[A-Za-z_]", case["question"] + case["answer_text"])
        assert case["question"].endswith("？") and case["answer_text"].endswith("。")
        if case["entity_id"] == "MUMMIFIED_HAND":
            assert case["answer"] == 0
            assert case["answer_text"] == (
                "这张牌本回合立即打出不消耗能量。干瘪之手把唯一的候选手牌设为了免费。"
            )
            assert case["source"]["fixture"]["formula"] == "设为免费，能量费用为0"
        else:
            assert (
                "计算为" in case["answer_text"]
                and str(case["answer"]) in case["answer_text"]
            )
        if case["entity_id"] == "MEMENTO_MORI":
            assert "生存者" not in case["question"]
        assert isinstance(case["answer"], int) and not isinstance(case["answer"], bool)
    json.dumps(list(cases.values()), ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize("entity,split", PARAMS)
def test_each_case_reexecutes_and_matches_independent_arithmetic(cases, entity, split):
    case = cases[entity, split]
    assert app.replay_case(case) == case["answer"] == EXPECTED[entity][split == "exam"]


def _independent_trace(case):
    fixture = case["source"]["fixture"]
    cs = facts._scenario(**fixture["scenario"])
    snapshots = [facts._serialize(cs)]
    assert cs.game_version == "v0.111.0"
    for event in fixture["events"]:
        if event["operation"] == "setup":
            cs = app._override(cs, event["values"])
        else:
            action = event["action"]
            assert action in cs.legal_actions()
            cs.apply(action)
        assert cs.game_version == "v0.111.0"
        snapshots.append(facts._serialize(cs))
    return snapshots


@pytest.mark.parametrize("entity,split", PARAMS)
def test_recorded_readings_are_actual_engine_states(cases, entity, split):
    case = cases[entity, split]
    fixture = case["source"]["fixture"]
    states = _independent_trace(case)
    before, after = states[fixture["start_after_events"]], states[-1]
    kind = fixture["measurement"]["kind"]
    if kind == "enemy_hp_loss":
        measured = before["encounter"][0]["hp"] - after["encounter"][0]["hp"]
    elif kind == "player_hp_loss":
        measured = before["player"]["hp"] - after["player"]["hp"]
    elif kind == "player_power":
        measured = facts._powers(after["player"])[fixture["measurement"]["power"]]
    elif kind == "hand_count":
        measured = len(after["deck"]["hand"])
    elif kind == "card_cost":
        measured = next(
            c["cost_override"]
            for c in after["deck"]["hand"]
            if c["id"] == fixture["measurement"]["card"]
        )
    else:
        measured = after["player"]["hp" if kind == "player_hp" else "block"]
    assert measured == case["answer"]
    assert app._read(before, fixture["measurement"]) == fixture["observed_before"]
    assert app._read(after, fixture["measurement"]) == fixture["observed_after"]


@pytest.mark.parametrize("split,count,preview", [("train", 2, 17), ("exam", 1, 16)])
def test_memento_uses_real_discard_actions(cases, split, count, preview):
    case = cases["MEMENTO_MORI", split]
    fixture = case["source"]["fixture"]
    assert not any(e["operation"] == "setup" for e in fixture["events"])
    assert sum(e["action"]["action"] == "choose" for e in fixture["events"]) == count
    states = _independent_trace(case)
    before = states[fixture["start_after_events"]]
    card = next(c for c in before["deck"]["hand"] if c["id"] == "MEMENTO_MORI")
    assert card["calculated_value"] == preview
    assert len(before["deck"]["discard_pile"]) >= count


def test_echo_conditions_distinguish_used_trigger_and_next_turn(cases):
    train = cases["ECHO_FORM", "train"]
    exam = cases["ECHO_FORM", "exam"]
    assert "追加播放已经用过" in train["question"]
    assert "上一回合" in exam["question"] and "第一张牌" in exam["question"]
    assert train["answer"] == 2 and exam["answer"] == 16
    assert any(
        e.get("action", {}).get("action") == "end_turn"
        for e in exam["source"]["fixture"]["events"]
    )


def test_opening_relics_are_generated_by_real_startup(cases):
    for split in ("train", "exam"):
        anchor = _independent_trace(cases["ANCHOR", split])
        vajra = _independent_trace(cases["VAJRA", split])
        assert anchor[0]["player"]["block"] == 10
        assert facts._powers(vajra[0]["player"])["STRENGTH"] == 1
        for entity in ("ANCHOR", "VAJRA", "BAG_OF_PREPARATION"):
            fixture = cases[entity, split]["source"]["fixture"]
            assert not any(e["operation"] == "setup" for e in fixture["events"])


def test_fixture_setup_only_changes_question_premises(cases):
    allowed = {
        "player_powers",
        "enemy_powers",
        "player_hp",
        "player_max_hp",
        "enemy_hp",
        "player_block",
        "enemy_block",
    }
    for case in cases.values():
        for event in case["source"]["fixture"]["events"]:
            if event["operation"] == "setup":
                assert set(event["values"]) <= allowed
    with pytest.raises(ValueError, match="不支持的夹具前提"):
        app._override(facts._scenario(), {"player_base_damage": 100})


def test_replay_reads_engine_not_recorded_answer(cases):
    changed = copy.deepcopy(cases["REAVE", "train"])
    changed["answer"] = 999
    changed["source"]["fixture"]["observed_after"] = 999
    assert app.replay_case(changed) == 13


def test_explicit_version_on_every_scenario(monkeypatch):
    calls = []
    original = app.ENGINE.build_scenario_state

    def checked(**kwargs):
        calls.append(kwargs["game_version"])
        return original(**kwargs)

    monkeypatch.setattr(app.ENGINE, "build_scenario_state", checked)
    assert len(app.application_cases()) == 40
    assert len(calls) == 40 and set(calls) == {"v0.111.0"}


def test_reject_wrong_version(cases):
    changed = copy.deepcopy(cases["ANGER", "exam"])
    changed["source"]["fixture"]["game_version"] = "v0.107.1"
    with pytest.raises(ValueError, match="版本不符"):
        app.replay_case(changed)
