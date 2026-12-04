"""读页题与全量验收测算回归。"""
from types import SimpleNamespace

import pytest

from datagen.combat_tools.page_questions_preview import draw_status, trial_play
from datagen.combat_tools.v1_review import cap_three, round_mark
from harness.combat import Combat, engine
from harness.tools import dispatch


def test_draw_status_uses_known_top_bottom_and_uncertainty():
    assert draw_status(1, 4, 1, ['防御'], [], '防御') == '一定'
    assert draw_status(1, 4, 1, [], ['防御'], '防御') == '不可能'
    assert draw_status(3, 4, 2, [], [], '防御') == '一定'
    assert draw_status(2, 4, 2, [], [], '防御') == '可能'
    assert draw_status(5, 4, 2, [], [], '防御') is None


def test_cap_three_keeps_rare_labels_without_altering_input():
    rows = [('same', str(i), {'正常示范'}) for i in range(7)]
    rows += [('same', 'rare', {'停点截断续接'}), ('other', 'one', {'正常示范'})]
    a = cap_three(rows)
    assert len(rows) == a['rows'] == 9
    assert a['signatures'] == 2 and a['retained'] == 4
    assert a['sizes'] == {1: 1, 8: 1}
    assert a['after']['停点截断续接'] == 1


def test_round_mark_detects_ordinary_false_positive():
    b = SimpleNamespace(view={'turn': 4}, turn_start_choice=True, choice_kind='exhaust_from_hand')
    mark = round_mark(b, '第4回合（额外）|本场已掉1血', False, opening=True)
    assert mark['普通页误标额外'] == 1
    assert round_mark(b, '第4回合|本场已掉1血', False)['开场待选择有后缀'] == 0
    assert round_mark(b, '第4回合（开场待选择）|本场已掉1血', False)['开场待选择有后缀'] == 1


@pytest.mark.parametrize('extra', [False, True])
def test_extra_label_matches_engine_turn_witness(extra):
    deck = ['DEFEND_IRONCLAD'] * 15
    state = engine.build_scenario_state(7, 'Ironclad', deck, 80, 80, ['PAELS_EYE'] if extra else [], 'SLIMES_WEAK',
                                        ascension=0, potions=[], game_version='v0.111.0')
    rm = engine.RunManager(seed=7, character='Ironclad', ascension_level=0, game_version='v0.111.0')
    rm.debug_enter_combat(state, 'monster')
    rm.set_record_combat_log(True)
    row = {'rm': {'game_version': 'v0.111.0', 'ascension': 0}, 'act': 1, 'floor': 1, 'room_type': 'monster'}
    g = Combat(rm, row)
    hp = g.board.raw['player']['hp']
    trial = trial_play(rm.combat_state(), [('play', 0, None)])
    assert trial is not None and trial['player']['block'] == 5 and trial['player']['hp'] == hp
    assert g.board.raw['player']['block'] == 0
    payload, stop, _ = dispatch(g, '结束回合', {})
    assert stop == '新回合开始'
    assert bool(g.board.raw['player'].get('extra_turns_taken_this_combat')) == extra
    assert '手牌:' not in payload
    assert ('（额外）' in g.label()) == extra
    assert g.board.view['turn'] == (1 if extra else 2) and g.segment == 2
