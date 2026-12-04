"""特殊事件入口与限时挑战的最小回归。"""
from types import SimpleNamespace

from harness.combat import engine
from rl.combat.event_pool import (
    KNIGHT,
    MERCHANT,
    PUNCH,
    event_path,
    timed_kill_reward,
    timed_kill_score,
)
from scripts.combat_turn_preview import timed_challenge


def test_event_options_use_actual_engine():
    rm = engine.RunManager(seed=4013, character='Ironclad', ascension_level=0, game_version='v0.111.0')
    rm.debug_enter_event('FakeMerchant')
    assert event_path(rm, MERCHANT) == (None, [])
    rm.debug_set_potion_state(['FOUL_POTION'])
    state, path = event_path(rm, MERCHANT)
    assert state.phase() == 'combat' and len(path) == 1 and not state.potions()
    rm.debug_enter_event('TheLanternKey')
    state, path = event_path(rm, KNIGHT)
    assert state.phase() == 'combat' and len(path) == 2
    rm.debug_enter_event('PunchOff')
    assert event_path(rm, PUNCH) == (None, [])


def test_timeout_is_not_a_kill_even_if_engine_marks_victory():
    b = SimpleNamespace(suspended=False, raw={'encounter': [{'uid': 7, 'powers': [{'name': 'BATTLEWORN_DUMMY_TIME_LIMIT', 'amount': 1}]}]})
    a = SimpleNamespace(raw={'phase': 'Victory'}, view={'turn': 3})
    timeout = timed_challenge(b, a, [], ('end_turn',))
    lethal = [{'kind': 'damage', 'receiver': {'kind': 'monster', 'uid': 7}, 'hp_before': 3, 'hp_after': 0}]
    kill = timed_challenge(b, a, lethal, ('end_turn',))
    assert timeout == {'killed_in_time': False, 'rounds_used': 3, 'timed_out': True}
    assert kill == {'killed_in_time': True, 'rounds_used': 3, 'timed_out': False}
    assert timed_kill_score(kill) > timed_kill_score(timeout)
    assert timed_kill_reward(timeout) == 0
    assert 0 < timed_kill_reward(kill) < timed_kill_reward(kill | {'rounds_used': 1})
