"""木桩超时的真实事件入口、页面、工具和终局轨迹回归。"""
import pytest

from harness.combat import Combat, engine
from harness.loop import combat_loop
from harness.policies import Reply
from scripts.combat_turn_preview import DUMMY_TIMEOUT


def dummy(setting, *, lethal=False):
    rm = engine.RunManager(seed=4013, character='Ironclad', ascension_level=0,
                           game_version='v0.111.0', player_choices=True)
    if lethal:
        assert rm.debug_set_master_deck(['STRIKE_IRONCLAD+1'] * 10) == []
        rm.debug_set_potion_state(['FIRE_POTION'] * 3)
    rm.debug_enter_event('BattlewornDummy')
    rm.materialize_event()
    assert rm.take_action({'action': 'event_choice', 'idx': setting-1}) == 'advanced'
    rm.set_record_combat_log(True)
    rm.set_record_combat_triggers(True)
    return Combat(rm, {'room_type': 'event', 'floor': 40, 'act': 3,
                       'rm': {'seed': 4013, 'ascension': 0, 'game_version': 'v0.111.0'}})


@pytest.mark.parametrize('setting', [1, 2, 3])
def test_timeout_tool_page_and_trace(setting):
    game = dummy(setting)
    log = []

    def policy(messages, tools, number):
        return Reply({'role': 'assistant', 'content': ''}, ('结束回合', {})), {}

    result = combat_loop(game, policy, log.append)
    assert result['terminal'] and result['outcome'] == 'timeout'
    assert result['killed_in_time'] is False and result['rounds_used'] == 3 and result['timed_out']
    assert DUMMY_TIMEOUT in log[-1]['return'] and '胜利' not in log[-1]['return']
    assert '挑战结果: 限时已到，敌人离开，未击杀' in game.board.page.text(game.label(), opening=True)
    assert all(f'时间限制{n}' in r['messages'][1]['content'] for n, r in zip((3, 2, 1), log, strict=True))


def test_early_kill_keeps_victory():
    game = dummy(1, lethal=True)
    assert 'killed_in_time' not in game.outcome()
    while not game.terminal:
        key = next((k for k in game.actions if k[0] in {'potion', 'play'}), None)
        assert key is not None
        game.advance(key)
    result = game.outcome()
    assert result['killed_in_time'] and result['rounds_used'] == 1 and not result['timed_out']
