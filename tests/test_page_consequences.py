"""后果题使用引擎结算及公开路线，不依赖原轨迹后来怎么打。"""
import sts2_rs

from datagen.combat_tools.page_consequences import potions, route, trial, turn_counts
from harness.combat import Combat


def fixture():
    deck = ['DEFEND_IRONCLAD'] * 15
    cs = sts2_rs.build_scenario_state(7, 'Ironclad', deck, 75, 80, [], 'SHRINKER_BEETLE_WEAK',
                                     ascension=0, potions=['BLOCK_POTION'], game_version='v0.111.0')
    rm = sts2_rs.RunManager(seed=7, character='Ironclad', ascension_level=0, game_version='v0.111.0', player_choices=True)
    rm.debug_enter_combat(cs, 'monster')
    rm.set_record_combat_log(True)
    return Combat(rm, {'act': 1, 'floor': 1, 'room_type': 'monster', 'rm': {'ascension': 0, 'game_version': 'v0.111.0'}})


def test_counterfactual_does_not_change_original_game():
    g = fixture()
    after, _, _, applied, _ = trial(g, '出牌', {'序列': [1]})
    assert applied and turn_counts(after.board) == (0, 1, 0, 0)
    assert turn_counts(g.board) == (0, 0, 0, 0)
    assert next(potions(g)).answer.startswith('药水（0/')
    assert g.board.view['player']['potions'][0]['name'] == '格挡药水'


def test_route_uses_only_certain_room_types():
    q, = route('计划路线: 战(1,1)→[战(2,2)]→战(2,3)→精(3,4)→火(3,5)→首领(3,6)')
    assert q.answer == '2/2/精(3,4)'
    assert not list(route('计划路线: [战(2,2)]→?(2,3)→精(3,4)→火(3,5)'))
