"""夹击规则以实际战斗结算和回合页交叉验证。"""
from __future__ import annotations

import re

import pytest

from scripts.combat_harness_audit import Case, Coverage, rs
from sim.combat_encyclopedia import encyclopedia
from sim.combat_preview_visibility import facing

VERSION = 'v0.111.0'
FLANKS = ('KAISER_CRAB_BOSS',)


def scenario(encounter='KAISER_CRAB_BOSS', ascension=10, *, deck=None, potions=(), **kwargs):
    return rs.build_scenario_state(29, 'Ironclad', deck or ['STRIKE_IRONCLAD'] * 5, 80, 80,
                                   [], encounter, ascension=ascension, game_version=VERSION,
                                   potions=list(potions), **kwargs)


def case_for(state, *, room_type='boss'):
    case = Case(state, 'Ironclad', Coverage())
    case.view.row.update(act=2, floor=33, room_type=room_type)
    return case


def hit_values(board):
    hits = {}
    for slot, line in board.page.enemies.items():
        match = re.search(r'意图: 攻击 (\d+)(?:×\d+=(\d+))?', line)
        if match:
            hits[slot] = int(match[2] or match[1])
    return hits


def check_damage(case, board):
    expected = hit_values(board)
    assert int(board.page.fields['敌方攻击合计']) == sum(expected.values())
    _, step = case.invoke(board, '结束回合', {})
    received = {}
    for event in step.events:
        if event['kind'] == 'damage' and event['receiver']['kind'] == 'player':
            slot = case.view.enemy_ids[event['dealer']['uid']]
            received[slot] = received.get(slot, 0) + event['unblocked'] + event['blocked']
    assert received == expected
    assert board.raw['player']['hp'] - step.after.raw['player']['hp'] == sum(expected.values())


def test_census_of_v0111_encounters():
    observed = []
    for enc in rs.list_encounters():
        raw = rs.state_to_dict(scenario(enc['id'], ascension=0))
        if (state := facing(raw)) and set(state.sides.values()) == {'左', '右'}:
            observed.append(enc['id'])
    assert tuple(observed) == FLANKS


@pytest.mark.parametrize('encounter', FLANKS)
@pytest.mark.parametrize(('ascension', 'right', 'left'), [(0, {1: 18, 2: 3}, {1: 12, 2: 4}),
                                                          (10, {1: 21, 2: 4}, {1: 14, 2: 6})])
def test_opening_card_both_sides_potion_and_settlement(encounter, ascension, right, left):
    case = case_for(scenario(encounter, ascension, potions=['FIRE_POTION']))
    board = case.board()
    page = board.page.text('第1回合', opening=True)
    assert '|面向右' in page and '碾碎爪（左·背后）' in page and '火箭（右·正面）' in page
    assert '后方攻击1' not in page
    assert hit_values(board) == right
    result, step = case.invoke(board, '出牌', [1, 1])
    assert '你转向左侧' in result.text() and '火箭（右·背后）' in result.text()
    assert hit_values(step.after) == left
    result, step = case.invoke(step.after, '出牌', [1, 2])
    assert '你转向右侧' in result.text() and hit_values(step.after) == right
    result, step = case.invoke(step.after, '药水', {'药水': 1, '目标': 1})
    assert '你转向左侧' in result.text() and hit_values(step.after) == left
    check_damage(case, step.after)
    control = case_for(scenario(encounter, ascension))
    check_damage(control, control.board())


@pytest.mark.parametrize('dead', [0, 1])
def test_death_faces_survivor_and_resolves_rage(dead):
    raw = rs.state_to_dict(scenario())
    raw['encounter'][dead]['hp'] = 1
    case = case_for(rs.state_from_dict(raw))
    before = case.board()
    result, step = case.invoke(before, '出牌', [1, dead + 1])
    left = dead == 1
    survivor = 1 if left else 2
    assert list(step.after.page.enemies) == [survivor]
    assert ('|面向左' if left else '|面向右') in result.text()
    assert ('（左·正面）' if left else '（右·正面）') in step.after.page.enemies[survivor]
    assert hit_values(step.after) == {survivor: 20 if left else 10}
    assert '你转向' in result.text()
    check_damage(case, step.after)


def test_untargeted_all_random_and_self_potion_do_not_turn():
    deck = ['DEFEND_IRONCLAD', 'THUNDERCLAP', 'SWORD_BOOMERANG', 'STRIKE_IRONCLAD', 'STRIKE_IRONCLAD']
    for card in deck[:3]:
        case = case_for(scenario(deck=deck))
        board = case.board()
        i = next(i for i, c in enumerate(board.raw['deck']['hand'], 1) if c['id'] == card)
        result, step = case.invoke(board, '出牌', i)
        assert step.after.orientation == board.orientation
        assert '你转向' not in result.text()
    case = case_for(scenario(potions=['BLOCK_POTION']))
    result, step = case.invoke(case.board(), '药水', {'药水': 1})
    assert step.after.orientation.direction == '右'
    assert '你转向' not in result.text()


def test_card_turns_before_its_target_reflects_damage():
    raw = rs.state_to_dict(scenario())
    raw['encounter'][0]['powers'].append({'name': 'THORNS', 'amount': 4})
    case = case_for(rs.state_from_dict(raw))
    before = case.board()
    _, step = case.invoke(before, '出牌', [1, 1])
    # 若结算后才转向，左侧的荆棘会被放大为6点。
    assert before.raw['player']['hp'] - step.after.raw['player']['hp'] == 4
    assert step.after.orientation.direction == '左'


def test_weak_trace_reproduces_user_numbers():
    raw = rs.state_to_dict(scenario(potions=['FIRE_POTION']))
    for unit in raw['encounter']:
        unit['powers'].append({'name': 'WEAK', 'amount': 1})
    case = case_for(rs.state_from_dict(raw))
    board = case.board()
    assert hit_values(board) == {1: 15, 2: 3}
    _, step = case.invoke(board, '出牌', [1, 1])
    assert hit_values(step.after) == {1: 10, 2: 4}
    check_damage(case, step.after)


def test_roundtrip_preserves_explicit_facing_without_attacks():
    raw = rs.state_to_dict(scenario())
    raw['player']['powers'][0]['counter'] = 1
    raw['encounter'][0].update(move_state='ADAPT', intents=[{'kind': 'Buff'}])
    raw['encounter'][1].update(move_state='RECHARGE_MOVE', intents=[{'kind': 'Sleep'}])
    rebuilt = rs.state_to_dict(rs.state_from_dict(raw))
    assert facing(rebuilt).direction == '左'
    raw['player']['powers'][0].pop('counter')
    legacy = rs.state_to_dict(rs.state_from_dict(raw))
    assert facing(legacy).direction == '右'


def test_regular_fight_and_public_revival_and_form():
    normal = case_for(scenario('SLIMES_WEAK'), room_type='monster').board()
    page = normal.page.text('第1回合', opening=True)
    assert '面向' not in page and '·背后）' not in page and '·正面）' not in page
    raw = rs.state_to_dict(scenario('DECIMILLIPEDE_ELITE'))
    raw['encounter'][0]['hp'] = 1
    case = case_for(rs.state_from_dict(raw), room_type='elite')
    _, step = case.invoke(case.board(), '出牌', [1, 1])
    assert '待复活·不可选中' in step.after.page.enemies[1]
    assert not any(key[0] == 'play' and key[2] == 0 for key in step.after.legal)
    case = case_for(scenario('TEST_SUBJECT_BOSS'))
    assert '第一形态' in case.board().page.enemies[1]


def test_encyclopedia_links_flanked_encounter():
    assert encyclopedia('帝皇蟹').startswith('帝皇蟹|遭遇|【夹击】战')
    assert encyclopedia('转向').startswith('朝向|关键词|')
    text = encyclopedia('后方攻击')
    assert '持有者在你的左侧' in text and '持有者在你的右侧' in text
    for name in ('碾碎爪', '火箭'):
        assert '【帝皇蟹】是【夹击】战' in encyclopedia(name)