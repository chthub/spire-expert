"""以无宿主公开夹具调用真实工具分派器，导出非法调用的返回原文。"""

from release_config import path as release_path
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_tool_game import StrategicToolGame, Surface
from sim.strategic_tools import INVALID, dispatch

OUT = release_path('STRATEGIC_REVISION7_INVALID_EXAMPLES_LOCAL_LOCAL_STRATEGIC_REVISION7_CHECKS', 'local/local-strategic-revision7-checks')


class PublicFixture(StrategicToolGame):
    def __init__(self, surface):
        super().__init__()
        self.current = surface

    def surface(self):
        return self.current

    def submit(self, action):
        raise AssertionError('非法夹具不应执行动作')


def reward(items, full=False):
    game = object.__new__(NativeStrategicGame)
    StrategicToolGame.__init__(game)
    entries = [{'slot': item['slot'], 'kind': 'potion'} for item in items if not item['selected']]
    game.surface = lambda: Surface('rewards', 0, {'玩家': '金币100|药水（2/2）: 1:能量药水, 2:火焰药水' if full else '金币100|药水（0/2）: 无'}, [], [], rewards=entries)
    game.page = cast(Any, SimpleNamespace(actions=[]))
    game.row = {'public_details': {'reward_items': items}, 'state': {'run': {'potions': ['ENERGY_POTION', 'FIRE_POTION'] if full else [None, None], 'potion_slots': 2}}}
    return game


def shop(gold=5, stock=True, kind='cards', full=False, removal=''):
    return PublicFixture(Surface('shop', 0, {'玩家': f'金币{gold}|药水（2/2）: 1:能量药水, 2:火焰药水' if full else f'金币{gold}|药水（0/2）: 无', '当前决策': {'移除一张牌': removal}}, [], [], inventory={(kind, 0): {'stock': stock, 'price': 10}}, deck_size=1, deck_names=['打击']))


def main():
    item = {'slot': 0, 'selected': False, 'kind': 'PotionReward'}
    cases = [
        ('满药栏领取', reward([item], True), '奖励', {'领取': [1]}),
        ('商品金币不足', shop(), '购买', {'序列': [1]}),
        ('商品已售出', shop(100, False), '购买', {'序列': [1]}),
        ('满药栏购买', shop(100, True, 'potions', True), '购买', {'序列': [1]}),
        ('奖励已领取', reward([{**item, 'selected': True}]), '奖励', {'领取': [1]}),
        ('奖励编号不存在', reward([item]), '奖励', {'领取': [9]}),
        ('移除金币不足', shop(removal='$75（买不起）：打击'), '购买', {'序列': [['移除', '打击']]}),
        ('移除服务已使用', shop(removal='$75（已使用）：打击'), '购买', {'序列': [['移除', '打击']]}),
        ('牌面名不可选', PublicFixture(Surface('selection', 0, {}, [{'action': 'remove_deck_card', 'idx': 0}], [], target_roots=[(0,)], deck_size=1, deck_names=['打击+'])), '选择', {'选项': ['打击']}),
        ('选项编号不存在', PublicFixture(Surface('event', 0, {}, [], [])), '选择', {'选项': [9]}),
        ('参数格式不合法', shop(), '奖励', {'领取': [0]}),
        ('工具名不存在', shop(), '不存在的工具', {}),
    ]
    rows = []
    for situation, game, name, args in cases:
        result = dispatch(game, name, args)
        assert result.reason == INVALID and not result.applied
        rows.append({'situation': situation, 'fixture': True, 'call': {'name': name, 'arguments': args}, 'return': result.visible_data(), 'text': result.text()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'invalid-examples.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 不合法情形与工具返回', '', '以下为公开状态夹具经真实工具分派器得到的返回原文；非法项不提交，已执行前缀保留。', '', '| 情形 | 返回文本 |', '|---|---|']
    for row in rows:
        lines.append('| ' + row['situation'] + ' | `' + row['text'] + '` |')
    (OUT / 'invalid-examples.md').write_text('\n'.join(lines) + '\n')
    print(f'{len(rows)}种非法情形均给出原因与重新调用方式')


if __name__ == '__main__':
    main()
