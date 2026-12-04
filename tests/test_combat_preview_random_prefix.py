"""随机后缀不抹掉引擎能在其前确定的首击。"""
import pytest
import sts2_rs

from harness.combat import Combat
from harness.tools import dispatch


@pytest.mark.parametrize(('character', 'card', 'expected', 'encounter'), [
    ('Ironclad', 'THRASH', 15, 'SHRINKER_BEETLE_WEAK'), ('Regent', 'PHOTON_CUT', 26, 'SHRINKER_BEETLE_WEAK'),
    ('Necrobinder', 'HIGH_FIVE', 11, 'SHRINKER_BEETLE_WEAK'), ('Necrobinder', 'HIGH_FIVE', 11, 'FLYCONID_NORMAL'),
    ('Necrobinder', 'SWEEPING_GAZE', 10, 'SHRINKER_BEETLE_WEAK'),
    ('Necrobinder', 'SWEEPING_GAZE', None, 'FLYCONID_NORMAL'),
])
def test_random_suffix_keeps_exact_hit(character, card, expected, encounter):
    attack = {'Ironclad': 'STRIKE_IRONCLAD', 'Regent': 'STRIKE_REGENT', 'Necrobinder': 'STRIKE_NECROBINDER'}[character]
    state = sts2_rs.build_scenario_state(7, character, [card] + [attack] * 15, 80, 80, [], encounter,
                                        ascension=0, potions=[], game_version='v0.111.0')
    raw = sts2_rs.state_to_dict(state)
    deck = raw['deck']
    target = raw['encounter'][0]
    target.update(hp=999, max_hp=999)
    for pile in ('hand', 'draw_pile'):
        for index, candidate in enumerate(deck[pile]):
            if candidate['id'] == card:
                item = deck[pile].pop(index)
                break
        else:
            continue
        break
    deck['hand'].insert(0, item)
    if card == 'THRASH':
        item.update(base_damage=10, upgraded=True, combat_vars={'thrash_fold_rem_num': 1, 'thrash_fold_rem_den': 2})
        raw['player']['powers'] = [{'name': 'STRENGTH', 'amount': 3}, {'name': 'WEAK', 'amount': 1}]
        target['powers'].append({'name': 'VULNERABLE', 'amount': 1})
    elif card == 'PHOTON_CUT':
        item.update(base_damage=13, upgraded=True)
        raw['player']['relics'] = [{'id': 'PEN_NIB', 'counter': 9}]
    else:
        raw['player']['osty'] = {'alive': True, 'hp': 5, 'max_hp': 5, 'block': 0}
        raw['player']['powers'] = [{'name': 'CALAMITY', 'amount': 1}, {'name': 'STRENGTH', 'amount': -2}]
    manager = sts2_rs.RunManager(seed=7, character=character, ascension_level=0, game_version='v0.111.0')
    manager.debug_enter_combat(sts2_rs.state_from_dict(raw), 'monster')
    manager.set_record_combat_log(True)
    game = Combat(manager, {'act': 1, 'floor': 1, 'room_type': 'monster', 'rm': {'game_version': 'v0.111.0', 'ascension': 0}})
    assert game.board.view['hand'][0].get('random_preview')
    if expected is None:
        assert not game.board.view['hand'][0].get('per_target_damage')
        return
    assert game.board.view['hand'][0]['per_target_damage'] == [
        {'target': i, 'damage': expected} for i in range(len(raw['encounter']))]
    assert f'造成{expected}点伤害' in game.board.page.hand[0]
    _, _, applied = dispatch(game, '出牌', {'序列': [1]})
    assert applied and applied[0][0] == 'play'
    event = next(e for e in manager.combat_log() if e['kind'] == 'damage' and (e.get('source') or {}).get('id') == card)
    assert event['blocked'] + event['unblocked'] == expected
