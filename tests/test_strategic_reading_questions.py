"""公开文本往返、独立地图算法、整局隔离与缺陷房间排除。"""
import json
from typing import Any

import pytest
import yaml

from datagen.strategic_reading.build import Pool
from datagen.strategic_reading.flow import read
from datagen.strategic_reading.map_extra import questions as extra_questions
from datagen.strategic_reading.map_text import decode
from datagen.strategic_reading.maps import generated, questions
from datagen.strategic_reading.pages import answer, bad_raw, bad_room
from sim.strategic_map import full_map_snapshot


@pytest.mark.parametrize('seed,act', [(850021, 1), (850022, 2), (850023, 3)])
def test_independent_map_text_and_algorithms(seed, act):
    graph = generated(seed, 'Ironclad', act)
    snapshot = full_map_snapshot(graph)
    nodes, edges = decode([line for lines in snapshot.values() for line in lines])
    assert nodes == {p: n.kind for p, n in graph.nodes.items()}
    assert edges == {(p,c) for p,n in graph.nodes.items() for c in n.children}
    offered = list(questions(graph)) + list(extra_questions(graph))
    assert len(offered) > 250
    assert all(row[3] == row[4] for row in offered)
    assert any(row[1] == '进度_计划不一致' and row[3] is False for row in offered)
    assert any(row[1] == '展开_代号入口' for row in offered)
    assert all('规则：' not in row[0] for row in offered)
    expanded = [row for row in offered if row[1] == '候选_坐标展开']
    assert all(not route.startswith('先古') for row in expanded for route in row[3])
    from sim.compact_view import parse_compact_text
    candidate = next(row for row in offered if row[1] == '候选_具体路线数')
    restored = parse_compact_text(candidate[0])['局面更新']
    assert '本幕完整地图' in restored and '路线候选（本幕完整地图）' in restored
    import re
    for row in offered:
        if row[1] != '候选_计数区间':
            continue
        decoded = parse_compact_text(row[0])['局面更新']['路线候选（本幕完整地图）']
        label = next(iter(decoded.values()))[0]['说明'].partition(' | ')[2]
        shown = {k: [int(a), int(b or a)] for k, a, b in re.findall(r'([火精店问怪])([0-9]+)(?:–([0-9]+))?', label)}
        assert row[3] == shown


@pytest.mark.parametrize('text', [
    '{停点: 房间结束, 已执行: 2, 变化: {牌组: 新增充电}}',
    '{停点: 下一项不合法, 已执行: 1, 下一项: 2, 变化: {错误: "金币不足, 无法购买"}}',
    '{停点: 执行完, 已执行: 0, 变化: {a: [1, 2], b: true}}',
])
def test_independent_flow_parser(text):
    assert read(text) == yaml.safe_load(text)


def test_pool_rejects_wrong_answer_and_deduplicates():
    pool = Pool()
    meta = {'seed': 'R_TEST', 'character': 'IRONCLAD', 'act': 1}
    pool.add('train', meta, ('page', 'gold', '金币？', 50, 51, 1))
    pool.add('train', meta, ('page', 'gold', '金币？', 50, 50, 1))
    pool.add('train', meta, ('page', 'gold', '金币？', 50, 50, 1))
    assert pool.failures['gold'] == 1
    assert len(pool.rows['train', 'gold']) == 1
    with pytest.raises(ValueError, match='题量不足'):
        pool.pick('exam', 1, {})


def test_known_rooms_only():
    assert bad_room('train-REGENT-A00-R801_100010', {'room': '店(1,11)', 'act': 3})
    assert not bad_room('train-REGENT-A00-R801_100010', {'room': '战(1,12)', 'act': 3})
    assert bad_raw({'key': 'train-SILENT-A05-R802_100753', 'map': {'act': 2}, 'state': {'run': {'coord': [13,6]}}})


def test_map_selection_balances_roles_and_acts():
    pool = Pool()
    for act in (1, 2, 3):
        for role in ('IRONCLAD', 'SILENT'):
            for i in range(20):
                pool.add('train', {'seed': f'{role}-{act}-{i}', 'character': role, 'act': act},
                         (f'{role}/{act}/{i}', 'routes', '几条？', i, i, 1))
    rows = pool.pick('train', 90, {}, balance=True)
    from collections import Counter
    assert Counter(row['act'] for row in rows) == {1: 30, 2: 30, 3: 30}
    assert Counter(row['character'] for row in rows) == {'IRONCLAD': 45, 'SILENT': 45}


def test_frozen_public_sources_survive_producer_move(tmp_path):
    from datagen.strategic_reading.sources import FILES, freeze
    source = tmp_path / 'source'
    original = source / 'diagnostics' / 'run'
    original.mkdir(parents=True)
    for name in FILES:
        (original / name).write_text(name)
    cached = freeze(source, 'run', tmp_path / 'cache')
    attempt = source / 'diagnostics-attempts' / 'run' / 'attempt-000'
    attempt.parent.mkdir(parents=True)
    original.rename(attempt)
    assert freeze(source, 'run', tmp_path / 'cache') == cached
    assert (cached / FILES[0]).read_text() == FILES[0]
    second = freeze(source, 'run', tmp_path / 'second-cache')
    assert (second / FILES[0]).read_text() == FILES[0]


def test_shop_upgraded_name_keeps_plus(monkeypatch):
    from types import SimpleNamespace

    from datagen.strategic_reading import pages
    from sim.compact_view import potion_probability_text, rarity_probability_text
    card = {'名称': '打击', '已升级': True, '费用': 1, '类型': '攻击', '稀有度': '基础', '效果说明': '造成9点伤害。'}
    full = {'玩家': {'生命': 10, '最大生命': 20, '金币': 100, '药水容量': 2, '药水': []}, '角色': '铁甲战士', '进阶': 0, '地图': {'幕数': 1}, '牌组': [{'名称': '打击', '数量': 1}], '遗物': []}
    compact: dict[str, Any] = {'概要': 'v0.111.0|铁甲战士|进阶0|地图1|密林|仪式兽(3,16)|无|打击', '玩家': '10/20|金币100|药水（0/2）: 无', '当前房间': '先古(3,0)|层数0', '稀有牌概率': rarity_probability_text(0.,0), '药水掉落概率': potion_probability_text((.4,False,False)), '当前决策': {'标题': '商店', '选项': [], '货架': [{'货架号': 1, '名称': '打击', '价格': 50, '可购买': True, '条目类型': '卡牌', '牌面': card}]}}
    compact['当前决策']['货架'].append({'货架号': 2, '名称': '已售出', '价格': 100, '可购买': False, '不可购买原因': '已售出', '条目类型': '遗物'})
    surface = SimpleNamespace(snapshot=compact, inventory={('cards',0): {'stock': True, 'price': 50}, ('relics',0): {'stock': False, 'price': 100}})
    game = SimpleNamespace(page=SimpleNamespace(snapshot=full), surface=lambda: surface)
    monkeypatch.setattr(pages, 'NativeStrategicGame', lambda *args: game)
    rows = list(pages.page_questions(None, {'ascension': 0, 'public_details': {'rare_card_offset': 0., 'potion_reward_odds': [.4,False,False]}}))
    named = [r for r in rows if r[1] in {'商店_名称','牌面_名称'}]
    assert len(named) == 3
    upgraded = [r for r in named if '货架1' in r[2]]
    assert all(r[3] == r[4] == '打击+' for r in upgraded)
    assert not any(r[1] == '商店_条目类型' and '货架2' in r[2] for r in rows)


def test_receipt_tracks_resources_and_card_replacements():
    from datagen.strategic_reading.pages import apply_receipt, text_deck_counts
    before = text_deck_counts('v0|角色|进阶0|地图1|地图|首领|无|打击×3, 防御_灵巧2, 防御×3')
    resources, after = apply_receipt('81/81|金币700|药水（2/3）: 2:集中药水, 3:集中药水', before,
                                     {'玩家': '金币500', '牌组': '打击→暴涨；打击→碎片整理；防御_灵巧2→双倍能量；新增扩容；移除防御'})
    assert resources is not None and after is not None
    assert resources.split('|')[1] == '金币500'
    assert after['打击'] == 1 and after['防御'] == 2
    assert dict(after - before) == {'暴涨': 1, '碎片整理': 1, '双倍能量': 1, '扩容': 1}
    assert before['打击'] == 3


def test_split_manifest_keeps_previously_used_seeds():
    from datagen.strategic_reading.build import allocate_splits
    assigned = allocate_splits({'IRONCLAD': {'used_train','held_exam','new_a','new_b'}}, 2,
                               {'used_train': 'train', 'held_exam': 'exam'})
    assert assigned['used_train'] == 'train' and assigned['held_exam'] == 'exam'
    assert sum(v == 'exam' for v in assigned.values()) == 2


def test_rewording_preserves_answer_and_question_metadata():
    from datagen.strategic_reading.styles import normalize
    from datagen.strategic_reading.wording import variants
    assert len(set(variants('现在有多少金币？'))) == 3
    row = {'id': '0'*64, 'messages': [{'role': 'user','content': '页面\n请根据当前页面回答：现在有多少金币？'}, {'role':'assistant','content':'99'}]}
    result = normalize(row)
    assert result['question'] == '现在有多少金币？'
    assert result['messages'][1]['content'] == '99'


def test_pipeline_forwards_shared_and_split_options(monkeypatch, tmp_path):
    from datagen.strategic_reading import run
    calls = []
    monkeypatch.setattr('sys.argv', ['run','--source',str(tmp_path/'source'),'--output',str(tmp_path/'new'), '--split-manifest','old-summary.json','--weights','weights.json','--tokenizer','tokenizer.json','--exclusions','excluded.json','--include-native-pilot','--train','20','--exam','10'])
    monkeypatch.setattr(run.subprocess,'run',lambda argv, **kwargs: calls.append((argv,kwargs)))
    run.main()
    assert len(calls) == 8
    assert all(call[1]['env']['CUDA_VISIBLE_DEVICES'] == '' and call[1]['check'] for call in calls)
    assert '--split-manifest' in calls[0][0] and '--train' in calls[0][0]
    assert '--include-native-pilot' in calls[2][0]
    assert calls[-1][0][2] == 'datagen.strategic_reading.styles'
    assert '--tokenizer' in calls[-1][0]


def test_numeric_last_line():
    assert answer(12).splitlines()[-1] == '12'
    assert json.loads(answer([1,2])) == [1,2]
