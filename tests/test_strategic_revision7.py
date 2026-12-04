"""页面续接、资格及非法调用的最小回归。"""
from types import SimpleNamespace
from typing import Any, cast

import pytest

from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_tool_game import StrategicToolGame, Surface
from sim.strategic_tool_view import smith_description
from sim.strategic_tools import INVALID, dispatch, invalid_text


def reward_game(items, potions):
    game = object.__new__(NativeStrategicGame)
    game.surface = lambda: Surface('rewards', 0, {}, [], [])
    game.page = cast(Any, SimpleNamespace(actions=[]))
    game.row = {'public_details': {'reward_items': items}, 'state': {'run': {'potions': potions, 'potion_slots': 2}}}
    return game


def test_full_potion_reward_explains_recovery():
    game = reward_game([{'slot': 0, 'selected': False, 'kind': 'PotionReward'}], ['A', 'B'])
    with pytest.raises(ValueError, match='药水栏已满：先使用或丢弃一瓶药水，才能领取新的药水'):
        game.submit({'action': 'claim_reward', 'slot': 0})


@pytest.mark.parametrize('items,slot,text', [([], 0, '奖励编号不存在'), ([{'slot': 0, 'selected': True}], 0, '该奖励已领取')])
def test_missing_or_claimed_reward(items, slot, text):
    with pytest.raises(ValueError, match=text):
        reward_game(items, [None, None]).submit({'action': 'claim_reward', 'slot': slot})


class Shop(StrategicToolGame):
    def surface(self):
        return Surface('shop', 0, {'玩家': '金币5'}, [], [], inventory={('cards', 0): {'stock': True, 'price': 10}})

    def submit(self, action):
        raise AssertionError('非法动作不应提交')


def test_insufficient_gold_is_specific_and_keeps_state():
    with pytest.raises(ValueError, match='金币不足：先选择价格不超过当前金币的商品，或离开商店'):
        Shop().perform('购买', {'action': {'action': 'shop_buy_card', 'idx': 0}})


def test_invalid_schema_has_recovery_text():
    result = dispatch(Shop(), '购买', {'序列': ['无此编号']})
    assert result.reason == INVALID
    assert '请' in result.text()
    assert '；请' in invalid_text(ValueError('选项编号不存在'))


def test_smith_has_effect_but_no_repeated_target_count():
    assert smith_description(2, 14) == '本次升级2张牌。'


def test_cancel_reference_is_not_an_action_array_index():
    from sim.strategic_card_refs import public_targets
    surface = Surface('selection', 0, {'当前决策': {'选项': [{'动作': 4, '说明': '取消'}]}}, [{'action': 'remove_deck_card'}], [], deck_size=3, target_roots=[(0,)])
    page = public_targets(surface, ['打击', '防御', '打击']).snapshot['当前决策']
    assert page['选项'] == [{'动作': 4, '说明': '取消'}]
    assert page['可选牌面'] == '打击'


def test_reward_sacrifice_has_visible_choice_and_stops_for_result():
    from sim.strategic_card_choice import current_card_choices
    from sim.strategic_tool_game import information_changed
    action = {'action': 'sacrifice_card_reward'}
    assert current_card_choices([action], []) == {1: '献祭本次卡牌奖励'}
    surface = Surface('card_reward', 0, {}, [action], [])
    assert information_changed(surface, surface, action)


class MapEntry(StrategicToolGame):
    def __init__(self, entering=True):
        super().__init__()
        self.entering = entering
        self.submitted = []

    def graph(self):
        return SimpleNamespace(current=(3, 0), flight_charges_left=0, nodes={(3, 0): SimpleNamespace(kind='Ancient', children=((3, 1),)), (3, 1): SimpleNamespace(kind='Monster', children=())})

    def surface(self):
        return Surface('map_choice', (1, None), {}, [], [], map_entry=self.entering)

    def submit(self, action):
        self.submitted.append(action)
        return [0]


def test_entering_act_can_select_the_unvisited_ancient():
    game = MapEntry()
    game.navigate(['先古(3,0)', '战(3,1)'])
    assert game.submitted == [{'action': 'move', 'col': 3}]
    assert game.walked == ['先古(3,0)']
    assert game.plan == ['战(3,1)']


def test_normal_map_cannot_select_its_current_room_again():
    game = MapEntry(entering=False)
    with pytest.raises(ValueError, match='路线缺少连线'):
        game.navigate(['先古(3,0)'])
    assert not game.submitted


def test_visible_cost_damage_replay_upgrade_and_enchantment_have_distinct_names():
    from sim.observation import ObservationBuilder
    from sim.strategic_card_refs import deck_names
    builder = ObservationBuilder()
    base = {'id': 'STRIKE_IRONCLAD', 'upgraded': False, 'base_cost': 1}
    cards = [dict(base), dict(base), {**base, 'base_cost': 0}, {**base, 'base_damage': 9}, {**base, 'base_replay_count': 1}, {**base, 'upgraded': True}, {**base, 'enchantment': 'NIMBLE'}]
    names = deck_names(builder, cards)
    assert names[0] == names[1]
    assert len(set(names)) == len(cards) - 1
