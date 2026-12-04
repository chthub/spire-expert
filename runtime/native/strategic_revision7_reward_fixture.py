"""战后删牌奖励的公开页面夹具；不生成老师动作，不计入实打局数。"""

from release_config import path as release_path
import copy
import gzip
import json
from pathlib import Path

from sim.compact_view import format_compact_text, parse_compact_text
from sim.native_strategic import NativeStrategicAdapter
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_presentation import visible_snapshot
from strategic_json_host import W

BASE = release_path('STRATEGIC_REVISION7_REWARD_FIXTURE_LOCAL_LOCAL_STRATEGIC_REVISION7_CAPTURE40', 'local/local-strategic-revision7-capture40')
OUT = release_path('STRATEGIC_REVISION7_REWARD_FIXTURE_LOCAL_LOCAL_STRATEGIC_REVISION7_CHECKS', 'local/local-strategic-revision7-checks')


def frame(row, adapter):
    game = NativeStrategicGame(None, adapter, lambda step: row)
    payload = {'公开局面': visible_snapshot(game.surface().snapshot)}
    text = format_compact_text(payload)
    assert parse_compact_text(text) == payload
    return {'snapshot': payload, 'text': text, 'round_trip': True}


def main():
    source = BASE / 'raw/review-IRONCLAD-24VQ8UQR7J/decisions.jsonl.gz'
    with gzip.open(source, 'rt') as stream:
        row = next(value for line in stream if (value := json.loads(line))['decision'] == 'REWARDS')
    row = copy.deepcopy(row)
    row.pop('probabilities', None)
    row.pop('value', None)
    row['action'] = 0
    row['decision'] = 'REWARDS'
    row['state']['decision'] = 'Rewards'
    row['state']['choices'] = [['reward', 'CardRemovalReward'], ['leave']]
    details = row['public_details']
    details['reward_items'] = [{'slot': 0, 'kind': 'CardRemovalReward', 'selected': False, 'group': -1}]
    details['choices'] = [{'kind': 'TakeReward', 'reward_slot': 0}, {'kind': 'Leave'}]
    details['reward_active_slot'] = -1
    adapter = NativeStrategicAdapter(W / 'out/game/res/localization/zhs', vocabulary=tuple((W / 'out/strategic-host-xver7/engine/catalog/vocab.txt').read_text().splitlines()))
    catalog = frame(row, adapter)
    row['decision'] = 'CARD_SELECT'
    row['state']['decision'] = 'CardSelect'
    details['context'] = 'CardRemovalReward.RemoveCard'
    details['reward_active_slot'] = 0
    row['state']['choices'] = []
    details['choices'] = []
    for root, (card, detail) in enumerate(zip(row['state']['run']['deck'], details['deck'], strict=True)):
        if not detail.get('IsRemovable'):
            continue
        row['state']['choices'].append(['select', card['id'], card.get('up', 0)])
        details['choices'].append({'kind': 'SelectCard', 'deck_index': root, 'a': detail})
    selection = frame(row, adapter)
    result = {'fixture': True, 'scope': '公开状态页面夹具，无老师选择，无真实结算，不计入40局实打覆盖。', 'engine_reference': 'CardRemovalReward.cs:34：领取该奖励进入移除主牌组卡牌的选择。', 'catalog': catalog, 'selection': selection}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'battle-remove-fixture.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 战后删牌奖励页面', '', result['scope'], '', '## 奖励目录', '```yaml', catalog['text'], '```', '', '## 领取后的牌组目标', '```yaml', selection['text'], '```', '', '工具顺序为先 `奖励({"领取":[1]})`，看到实际选择页后，再用 `选择({"选项":["牌面名"]})`；已有牌组目标使用牌组行完整名称。']
    (OUT / 'battle-remove-fixture.md').write_text('\n'.join(lines) + '\n')
    print('战后删牌奖励及选择页均可逆；该夹具不计入实打比例')


if __name__ == '__main__':
    main()
