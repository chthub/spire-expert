"""补充页面记号、实际战后摘要与候选引用题。"""
import gzip
import json
import sys
from collections import Counter

import yaml

from sim.compact_view import format_compact_text, parse_compact_text
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_presentation import visible_snapshot


def questions(source, record, adapter, diagnostics=None):
    key = record['key']
    diag = diagnostics or source / 'diagnostics' / key
    with gzip.open(diag / 'decisions.jsonl.gz', 'rt') as f:
        rows = [json.loads(line) for line in f]
    sys.path.insert(0, 'local/ours')
    from importlib import import_module
    public_battles = import_module('strategic_pages').public_battles
    _, summaries = public_battles(diag, rows, json.loads((diag / 'native-result.json').read_text()))
    from datagen.strategic_reading.pages import bad_raw
    used = Counter()
    for row in rows:
        if bad_raw(row):
            continue
        act, floor = row['map']['act'], row['state']['run']['floor']
        summary = summaries.get((act, floor))
        decision = row['decision']
        if summary is None and decision not in {'REST_SITE', 'CARD_SELECT', 'SHOP', 'REWARDS'}:
            continue
        if used[decision] >= 8:
            continue
        used[decision] += 1
        game = NativeStrategicGame(None, adapter, lambda _, row=row: row)
        game.battle_summaries = summaries
        surface = game.surface()
        assert game.page is not None
        page = format_compact_text({'公开局面': visible_snapshot(surface.snapshot)})
        inverse = parse_compact_text(page)['公开局面']
        parts = inverse.get('当前房间', '').split('|')
        if summary:
            for kind, title, value, prefix, suffix in [
                ('战后_回合', '上一场战斗用了几个回合？', summary.turns, '', '回合'),
                ('战后_战损', '上一场战斗共掉了多少血？', summary.hp_lost, '掉血', ''),
                ('战后_用药', '上一场战斗主动用了几瓶药水？', summary.potion_count, '用药', '瓶'),
            ]:
                if value is None:
                    continue
                cell = next((p for p in parts if p.startswith(prefix) and p.endswith(suffix) and (prefix or suffix) and p.removeprefix(prefix).removesuffix(suffix).isdigit()), None)
                if cell:
                    yield act + 1, (page, kind, title, value, int(cell.removeprefix(prefix).removesuffix(suffix)), 1)
        if summary and (summary.enemies or summary.encounter):
            from sim.compact_battle import battle_summary_fields
            enemy = battle_summary_fields(summary, adapter.text)[0]
            if len(parts) > 2:
                yield act + 1, (page, '战后_敌人', '当前房间行记录的敌人或遭遇是什么？按原文作答。', enemy, parts[2], 1)
        from sim.strategic_tools import dispatch
        for tool, arguments in [('不存在', {}), ('购买', {})]:
            response = dispatch(game, tool, arguments)
            payload = response.visible_data()
            shown = response.text()
            decoded_response = yaml.safe_load(shown)
            if isinstance(payload.get('变化'), dict) and '错误' in payload['变化']:
                prompt = page + '\n调用: ' + json.dumps({'name': tool, 'arguments': arguments}, ensure_ascii=False) + '\n工具返回:\n' + shown
                yield act + 1, (prompt, '工具返回_错误字段', '这条回执的变化中，错误字段具体写了什么？', payload['变化']['错误'], decoded_response['变化']['错误'], 1)
        overview = inverse['概要'].split('|')
        bosses = game.page.snapshot['地图']['本幕最终Boss']
        if bosses:
            import re
            shown = re.findall(r'([^(),]+)\(([0-9]+),([0-9]+)\)', overview[5])
            yield act + 1, (page, '概要_首领名称', '按概要中的顺序列出本幕已公开首领的名称。', [b['名称'] for b in bosses], [b[0] for b in shown], 1)
            yield act + 1, (page, '概要_首领位置', '按概要中的顺序列出本幕已公开首领的位置。', [b['位置'] for b in bosses], [f'首领({c},{r})' for _,c,r in shown], 1)
        yield act + 1, (page, '概要_版本', '概要最前面的版本号是什么？', game.page.snapshot['游戏版本'], overview[0], 1)
        yield act + 1, (page, '概要_地图名称', '概要中的本幕地图名称是什么？', game.page.snapshot['地图']['地图名称'], overview[4], 1)
        for relic in game.page.snapshot['遗物']:
            if '可见计数' in relic and '_' in page:
                yield act + 1, (page, '记号_遗物下划线', f'「{relic["名称"]}_{relic["可见计数"]}」中的下划线后数字表示什么？', '该遗物当前的公开计数', '该遗物当前的公开计数', 1)
                break
        for card in game.page.snapshot['牌组']:
            if card.get('数量', 1) > 1:
                yield act + 1, (page, '记号_牌组乘号', f'牌组行「{card["名称"]}×{card["数量"]}」中的×{card["数量"]}表示什么？', f'有{card["数量"]}张相同可见属性的该牌面', f'有{card["数量"]}张相同可见属性的该牌面', 1)
                break
        d = surface.snapshot['当前决策']
        for reward in d.get('奖励', []):
            if reward.get('类型') not in {'药水', '遗物'}:
                continue
            number = reward['奖励号']
            shown = inverse['当前决策'].get('奖励', {}).get(number)
            if not isinstance(shown, str):
                continue
            tags = shown.partition('（')[2].partition('）')[0].split('·')
            rarity = reward.get('稀有度', '')
            if reward['类型'] == '药水' and rarity and not rarity.endswith('药水'):
                rarity += '药水'
            if rarity:
                yield act + 1, (page, '奖励_稀有度标签', f'奖励{number}括号中的稀有度和品类标签原文是什么？', rarity, tags[0], 1)
            kind = '药水' if any('药水' in t for t in tags) else '遗物' if any('遗物' in t for t in tags) else None
            yield act + 1, (page, '奖励_品类', f'奖励{number}是药水还是遗物？', reward['类型'], kind, 1)
            if isinstance(reward.get('效果说明'), str):
                yield act + 1, (page, '奖励_效果说明', f'奖励{number}的效果说明是什么？', reward['效果说明'], shown.partition('：')[2], 1)
        select = row['public_details'].get('select_info')
        if select and '还需' in d['标题']:
            numbers = ''.join(ch if ch.isdigit() else ' ' for ch in d['标题']).split()
            if numbers:
                yield act + 1, (page, '选牌_还需数量', '本页还需要选择几张目标牌？', select['min'], int(numbers[-1]), 1)
        for shelf in d.get('货架', []):
            if '牌面' in shelf:
                card = shelf['牌面']
                if card.get('关键词'):
                    from sim.strategic_presentation import card_line
                    line = card_line(card)
                    other = line.partition('（')[2].partition('）')[0].split('·')[3:]
                    yield act + 1, (page, '牌面_关键词', f'货架{shelf["货架号"]}的牌面标有哪些关键词？', card['关键词'], [word for part in other for word in part.split('、')], 1)
            if not shelf.get('可购买', True):
                number = shelf['货架号']
                # 第二路径直接读公开文本中该货架的禁用标记。
                reason = shelf['不可购买原因']
                text = inverse['当前决策']['货架'][number]
                check = next((r for r in ('买不起', '药栏已满', '已售出', '不可购买') if r in text), None)
                yield act + 1, (page, '商店_禁用解释', f'货架{number}现在不能购买的原因是什么？', reason, check, 1)
        # 用整个候选集合渲染，正式输出会自动产生“同第N条”引用。
        candidate_key = '路线候选（本幕完整地图）'
        if candidate_key in surface.snapshot:
            value = surface.snapshot[candidate_key]
            rendered = format_compact_text({'局面更新': {candidate_key: value}})
            if '同第' in rendered:
                restored = parse_compact_text(rendered)['局面更新'][candidate_key]
                for section, candidates in value.items():
                    for item, back in zip(candidates, restored[section], strict=True):
                        yield act + 1, (page, '候选_引用展开', f'展开路线候选{section}第{item["编号"]}条的所有引用，完整表达式与计数是什么？', item['说明'], back['说明'], 2)
