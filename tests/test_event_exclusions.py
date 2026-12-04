"""事件池补丁：默认排除、上游兼容、耗尽与跨幕配对。全部使用CPU。"""

import hashlib
import json
import random
import re
from pathlib import Path

import pytest
import sts2_rs

from sim.env import CHARACTERS, EXCLUDED_EVENT_IDS, SpireEnv

PATCH_DIR = Path(__file__).resolve().parents[1] / "sim" / "patches"


def _event_id(name):
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).upper()


def _walk_controlled(seed, character, excluded_events):
    """三幕控制夹具：中性结束地图事件、每步注入1HP敌人及一张雷霆一击。

    保留真实房型、进入事件、地图移动、遭遇生成与跨幕推进；不计入胜率。
    """
    env = SpireEnv().reset(seed, character, excluded_events=excluded_events)
    events, combats, maps = [], [], []
    seen_events, seen_combats, seen_acts = set(), set(), set()
    for _ in range(5000):
        if env.is_over:
            assert env.won and len(maps) == 3
            return {"events": events, "combats": combats, "maps": maps}
        rm = env.rm
        rm.set_player(hp=100000, max_hp=100000)
        if rm.act_index not in seen_acts:
            seen_acts.add(rm.act_index)
            maps.append(rm.full_map())
        if env.in_combat:
            raw = sts2_rs.state_to_dict(env.combat_state())
            key = (rm.act_index, env.floor, rm.map_coord())
            if key not in seen_combats:
                seen_combats.add(key)
                combats.append((key, [e["kind"] for e in raw["encounter"]]))
            for enemy in raw["encounter"]:
                enemy.update(hp=1, block=0, powers=[])
            raw["player"].update(powers=[], energy=10)
            raw["deck"] = {
                key: [] for key in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
            }
            raw["deck"]["hand"] = [
                {"id": "THUNDERCLAP", "upgraded": False, "stable_idx": 0, "kind": "card"}
            ]
            rm.debug_enter_combat(
                sts2_rs.state_from_dict(raw), rm.current_room()["room_type"]
            )
        actions = env.legal_actions()
        assert actions, env.summary()
        if env.phase == "event":
            key = (rm.act_index, env.floor, rm.map_coord())
            if key not in seen_events:
                seen_events.add(key)
                events.append(_event_id(rm.current_event_name()))
            if rm.map_coord() is not None:
                col, row = rm.map_coord()
                visited = [
                    (n["col"], n["row"])
                    for nodes in rm.full_map()["rows"]
                    for n in nodes
                    if n["visited"]
                ]
                rm.debug_place_on_map(
                    act=rm.act_index, col=col, row=row, visited=visited,
                    act_floor=rm.act_floor(), total_floor=env.floor,
                )
                continue
        skip = next(
            (
                a for a in actions
                if a["action"] in ("leave_shop", "skip_relic")
                or a["action"] == "pick_card_reward" and a.get("idx") is None
            ),
            None,
        )
        attack = next((a for a in actions if a["action"] == "play_card"), None)
        env.step(attack or skip or actions[0])
    pytest.fail(f"跨幕控制夹具超过步数上限：{env.summary()}")


def test_single_default_list_and_disable_replace_clone():
    assert len(EXCLUDED_EVENT_IDS) == len(set(EXCLUDED_EVENT_IDS)) == 9
    original = SpireEnv().reset(0, excluded_events=None)
    enabled = SpireEnv().reset(0)
    assert enabled.excluded_events == EXCLUDED_EVENT_IDS
    assert enabled.summary()["excluded_events"] == list(EXCLUDED_EVENT_IDS)
    assert enabled.clone().summary() == enabled.summary()
    assert enabled.clone().rm.generated_rooms() == enabled.rm.generated_rooms()
    assert original.rm.rng_counters() == enabled.rm.rng_counters()
    assert original.rm.full_map() == enabled.rm.full_map()
    for before, after in zip(original.rm.generated_rooms(), enabled.rm.generated_rooms(), strict=True):
        assert after["events_shuffled"] == [
            event for event in before["events_shuffled"]
            if _event_id(event) not in EXCLUDED_EVENT_IDS
        ]
        for key in ("normal", "elite", "boss", "second_boss"):
            assert before[key] == after[key]
    assert SpireEnv().reset(0, excluded_events=()).rm.generated_rooms() == original.rm.generated_rooms()
    replacement = ["BRAIN_LEECH"]
    custom = SpireEnv().reset(0, excluded_events=replacement)
    replacement.clear()
    assert custom.excluded_events == ("BRAIN_LEECH",)
    names = {name for act in custom.rm.generated_rooms() for name in act["events_shuffled"]}
    assert "BrainLeech" not in names and "WoodCarvings" in names
    custom.reset(0)
    assert custom.excluded_events == EXCLUDED_EVENT_IDS
    generated = SpireEnv().reset(0, excluded_events=(e for e in EXCLUDED_EVENT_IDS))
    assert generated.excluded_events == EXCLUDED_EVENT_IDS
    assert generated.rm.generated_rooms() == enabled.rm.generated_rooms()


@pytest.mark.parametrize("bad", ["PUNCH_OFF", [1], [None]])
def test_bad_exclusion_sequence_is_rejected(bad):
    with pytest.raises(TypeError, match="excluded_events"):
        SpireEnv().reset(0, excluded_events=bad)


def test_unknown_exclusion_is_rejected():
    with pytest.raises(ValueError, match="(?i)event"):
        SpireEnv().reset(0, excluded_events=["NO_SUCH_EVENT"])


def test_missing_patch_has_build_instruction_and_disabled_still_works(monkeypatch):
    native = sts2_rs.RunManager

    def legacy(**kwargs):
        if "excluded_events" in kwargs:
            raise TypeError("RunManager.__new__() got an unexpected keyword argument 'excluded_events'")
        return native(**kwargs)

    monkeypatch.setattr(sts2_rs, "RunManager", legacy)
    with pytest.raises(RuntimeError, match=r"bash sim/patches/build_sts2_rs.sh"):
        SpireEnv().reset(0)
    assert SpireEnv().reset(0, excluded_events=None).phase == "event"


def test_other_constructor_type_error_is_not_masked(monkeypatch):
    def broken(**kwargs):
        raise TypeError("unrelated argument error")

    monkeypatch.setattr(sts2_rs, "RunManager", broken)
    with pytest.raises(TypeError, match="unrelated argument error"):
        SpireEnv().reset(0)


@pytest.mark.parametrize("character", CHARACTERS)
def test_100_natural_random_runs_never_enter_excluded_event(character):
    for seed in range(100):
        env = SpireEnv().reset(seed, character)
        rng = random.Random(seed)
        for _ in range(20000):
            if env.is_over:
                break
            actions = env.legal_actions()
            assert actions, (character, seed, env.summary())
            if env.phase == "event":
                assert _event_id(env.rm.current_event_name()) not in EXCLUDED_EVENT_IDS
            env.step(rng.choice(actions))
        assert env.is_over, (character, seed, env.summary())


@pytest.mark.parametrize("character", CHARACTERS)
def test_20_three_act_pairs_preserve_maps_and_encounter_rosters(character):
    for seed in range(20):
        legacy = _walk_controlled(seed, character, None)
        filtered = _walk_controlled(seed, character, EXCLUDED_EVENT_IDS)
        assert legacy["maps"] == filtered["maps"], (character, seed)
        assert legacy["combats"] == filtered["combats"], (character, seed)
        assert not set(filtered["events"]) & set(EXCLUDED_EVENT_IDS)


@pytest.mark.parametrize("character", CHARACTERS)
def test_single_safe_event_repeats_after_exhaustion_in_all_three_acts(character):
    for seed in range(5):
        original = SpireEnv().reset(seed, character, excluded_events=None)
        all_events = {
            name for act in original.rm.generated_rooms() for name in act["events_shuffled"]
        }
        # SelfHelpBook.is_allowed == always_allowed；其余候选全部排除。
        excluded = sorted(all_events - {"SelfHelpBook"})
        result = _walk_controlled(seed, character, excluded)
        assert set(result["events"]) == {"NEOW", "SELF_HELP_BOOK"}
        assert result["events"].count("SELF_HELP_BOOK") >= 3


def test_forced_fixture_can_still_enter_an_excluded_event():
    env = SpireEnv().reset(0)
    env.rm.force_event("PunchOff")
    assert env.rm.current_event_name() == "PunchOff"


def _draw_pool_events(rm, act, count):
    events = []
    for _ in range(count):
        rm.debug_place_on_map(
            act=act, col=3, row=0, visited=[], act_floor=7,
            total_floor=7 + (act - 1) * 17,
        )
        rm.debug_set_room_type("event")
        events.append(rm.materialize_event())
    return events


@pytest.mark.parametrize("options", [{}, {"excluded_events": None}, {"excluded_events": []}])
def test_unpatched_event_sequences_match_registered_compatibility_fixture(options):
    compatibility = json.loads((PATCH_DIR / "compatibility.json").read_text())
    assert compatibility["upstream_commit"] == "66979787682481dfd0277900e15e64e37ff57afb"
    assert len(compatibility["cases"]) == 20
    for case in compatibility["cases"]:
        rm = sts2_rs.RunManager(**case["kwargs"], **options)
        assert rm.current_event_name() == case["initial_event"]
        initial = hashlib.sha256(json.dumps(rm.full_map(), sort_keys=True).encode()).hexdigest()
        assert initial == case["map_sha256"]
        for act in (1, 2, 3):
            assert _draw_pool_events(rm, act, 64) == case["events_by_act"][str(act)]


@pytest.mark.parametrize("character", CHARACTERS)
def test_300_pool_draws_are_legal_safe_revisits_not_unfiltered_fallback(character):
    for seed in (0, 23):
        original = SpireEnv().reset(seed, character, excluded_events=None)
        all_events = {
            name for act in original.rm.generated_rooms() for name in act["events_shuffled"]
        }
        env = SpireEnv().reset(seed, character, excluded_events=sorted(all_events - {"SelfHelpBook"}))
        for act in (1, 2, 3):
            assert _draw_pool_events(env.rm, act, 100) == ["SelfHelpBook"] * 100
