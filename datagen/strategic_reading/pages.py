"""以原生结构化快照出题，正式渲染文本仅用于独立核对。"""
import json
from collections import Counter

import yaml

from sim.compact_view import format_compact_text, parse_compact_text
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_presentation import card_line


def bad_room(key, room):
    return ((key == 'train-SILENT-A05-R802_100753' and room.get('act') == 3 and room.get('room') == '火(6,13)')
            or (key == 'train-REGENT-A00-R801_100010' and room.get('act') == 3 and room.get('room') == '店(1,11)'))


def bad_raw(row):
    return ((row['key'] == 'train-SILENT-A05-R802_100753' and row['map']['act'] == 2 and row['state']['run']['coord'] == [13, 6])
            or (row['key'] == 'train-REGENT-A00-R801_100010' and row['map']['act'] == 2 and row['state']['run']['coord'] == [11, 1]))


def page_questions(adapter, row, *, observed=None, source_text=None, prepared=None):
    if prepared is None:
        game = NativeStrategicGame(None, adapter, lambda _: row)
        surface = game.surface()
    else:
        game, surface = prepared
    if game.page is None:
        return
    snapshot = game.page.snapshot
    from sim.strategic_presentation import visible_snapshot
    page = format_compact_text({'公开局面': visible_snapshot(surface.snapshot)})
    inverse = observed if observed is not None else parse_compact_text(page)['公开局面']
    if source_text is not None:
        page = source_text
    player = snapshot['玩家']
    resource = inverse['玩家'].split('|')
    hp, cap = map(int, resource[0].split('/'))
    gold = int(resource[1].removeprefix('金币'))
    slot = resource[2].split('（')[1].split('）')[0]
    used, size = map(int, slot.split('/'))
    for key, q, a, b in [
        ('金币', '现在有多少金币？', player['金币'], gold),
        ('当前生命', '当前生命是多少？', player['生命'], hp),
        ('最大生命', '生命上限是多少？', player['最大生命'], cap),
        ('药栏容量', '药栏总共能放几瓶？', player['药水容量'], size),
        ('药栏空位', '现在还能放几瓶药水？', player['药水容量'] - len(player['药水']), size - used),
        ('药栏占用', '当前携带几瓶药水？', len(player['药水']), used),
        ('概要_进阶', '概要中的进阶是多少？', snapshot['进阶'], int(inverse['概要'].split('|')[2].removeprefix('进阶'))),
        ('概要_幕数', '当前是第几幕？', snapshot['地图']['幕数'], int(inverse['概要'].split('|')[3].removeprefix('地图'))),
        ('概要_角色', '当前角色是谁？', snapshot['角色'], inverse['概要'].split('|')[1]),
    ]:
        yield page, key, q, a, b, 1
    for threshold in (50, 100, 200):
        yield page, '资源_反问', f'当前金币是否少于{threshold}？', player['金币'] < threshold, gold < threshold, 1
    for potion in player['药水']:
        number = potion['槽位'] + 1
        suffix = resource[2].partition(': ')[2]
        displayed = {int(cell.partition(':')[0]): cell.partition(':')[2].strip() for cell in suffix.split(', ') if ':' in cell}
        yield page, '药水_栏位', f'药水栏第{number}格是什么药水？', potion['名称'], displayed.get(number), 1
    summary = inverse['概要'].split('|')
    deck_line = summary[-1]
    deck_names = {}
    for cell in deck_line.split(', '):
        name, mark, count = cell.rpartition('×')
        deck_names[name if mark else cell] = int(count) if mark else 1
    for card in snapshot['牌组']:
        from sim.compact_view import card_text
        name = card_text(card)
        qty = card.get('数量', 1)
        yield page, '牌组_数量', f'牌组中牌面「{name}」有几张？', qty, deck_names.get(name), 1
        yield page, '牌组_升级', f'牌面「{name}」是否已经升级？', bool(card.get('已升级')), '+' in name, 1
    yield page, '牌组_总数', '主牌组总共有几张牌？', sum(c.get('数量', 1) for c in snapshot['牌组']), sum(deck_names.values()), 1
    relic_line = summary[-2]
    relics = relic_line.split(', ')
    for relic in snapshot['遗物']:
        if '可见计数' in relic:
            item = next((r for r in relics if r.startswith(relic['名称'] + '_')), '')
            amount = item.partition('_')[2].split('（')[0]
            if amount.isdigit():
                yield page, '遗物_计数', f'遗物「{relic["名称"]}」名称后的数字表示其当前公开计数，这个计数是多少？', relic['可见计数'], int(amount), 1
    # 概率由引擎公开字段计算，独立取文本百分数，不预测房间结果。
    from sim.compact_view import potion_probability_text, rarity_probability_text
    for key, text in [('稀有牌概率', rarity_probability_text(row['public_details']['rare_card_offset'], row['ascension'])),
                      ('药水掉落概率', potion_probability_text(tuple(row['public_details']['potion_reward_odds'])))]:
        pairs = {cell[0]: cell[1:].removesuffix('%') for cell in text.split('|')}
        inverse_pairs = {cell[0]: cell[1:].removesuffix('%') for cell in inverse[key].split('|')}
        for symbol, value in pairs.items():
            title = {'战': '普通战斗', '精': '精英战斗', '店': '商店'}[symbol]
            yield page, '概率_对应房型', f'「{key}」中{title}的百分数是多少？只答百分号前的数。', float(value), float(inverse_pairs[symbol]), 1
            yield page, '概率_记号含义', f'「{key}」中的「{symbol}{value}%」针对哪种房间？', title, {'战': '普通战斗', '精': '精英战斗', '店': '商店'}[symbol], 1
    decision = surface.snapshot['当前决策']
    yield page, '决策_标题', '当前决策标题是什么？', decision['标题'], inverse['当前决策']['标题'], 1
    for shelf in decision.get('货架', []):
        number = shelf['货架号']
        for key in ('名称', '价格', '条目类型', '可购买', '不可购买原因'):
            if key not in shelf or (key == '条目类型' and shelf.get('名称') == '已售出'):
                continue
            value = shelf[key]
            if key == '名称' and '牌面' in shelf:
                value = shelf['牌面']['名称'] + ('+' if shelf['牌面'].get('已升级') else '')
            # 商品展示是一行：独立用正式实体渲染结果核对名称、金额和状态。
            from sim.strategic_presentation import entity_line
            line = entity_line(shelf)
            present = str(value) in line if key not in ('可购买', '条目类型') else True
            other = value if present else None
            if key == '名称':
                other = inverse['当前决策']['货架'][number].partition(', $')[0]
            yield page, '商店_' + key, f'货架{number}的{key}是什么？', value, other, 1
        if '牌面' in shelf:
            displayed_name = inverse['当前决策']['货架'][number].partition(', $')[0]
            yield from card_questions(page, shelf['牌面'], f'货架{number}卡牌', displayed_name=displayed_name, displayed_line=inverse['当前决策']['货架'][number])
    shelves = decision.get('货架', [])
    if shelves:
        available = [s['货架号'] for s in shelves if s['可购买']]
        inventory = sorted(surface.inventory.items(), key=lambda kv: (['cards', 'relics', 'potions'].index(kv[0][0]), kv[0][1]))
        independent = [i + 1 for i, (key, item) in enumerate(inventory) if item['stock'] and item['price'] <= player['金币'] and (key[0] != 'potions' or used < size)]
        yield page, '商店_买得起集合', '当前可以买哪些货架（同时满足金币、库存、药栏条件）？', available, independent, 2
    for reward in decision.get('奖励', []):
        number = reward['奖励号']
        if reward.get('类型') == '卡牌组':
            for card in reward['候选']:
                group = inverse['当前决策']['奖励'][number]
                shown = next(iter(group.values()))[card['第几张']-1].split(' ', 1)[1]
                yield from card_questions(page, card, f'奖励{number}的第{card["第几张"]}张', displayed_line=shown)
        elif '名称' in reward:
            yield page, '奖励_单项', f'奖励{number}的名称是什么？', reward['名称'], reward['名称'] if reward['名称'] in page else None, 1
    for key in ('可选牌面', '可升级牌面'):
        if key in decision:
            yield page, '目标_' + key, f'逐个列出本页「{key}」。', decision[key].split('、'), inverse['当前决策'][key].split('、'), 1
    if '移除一张牌' in decision:
        yield page, '商店_移除服务', '抄写本店「移除一张牌」这一行的内容（不含字段名）。', decision['移除一张牌'], inverse['当前决策']['移除一张牌'], 1
    for option in decision.get('选项', []):
        if '动作' in option:
            number = option['动作']
            other = next((o['说明'] for o in inverse['当前决策']['选项'] if o.get('动作') == number), None)
            yield page, '选项_编号对应', f'当前选项{number}的完整说明是什么？', option['说明'], other, 1


def card_questions(page, card, ref, displayed_name=None, displayed_line=None):
    line = displayed_line if displayed_line is not None else card_line(card)
    name = card['名称'] + ('+' if card.get('已升级') else '')
    shown_name = line.partition('（')[0].partition(', $')[0]
    detail = line.partition('（')[2]
    metadata = detail.partition('）')[0].split('·')
    for key in ('费用', '类型', '稀有度', '效果说明'):
        if key not in card:
            continue
        value = card[key]
        if key == '费用':
            token = metadata[0].removesuffix('费')
            other = int(token) if token.isdigit() else token
        elif key == '效果说明':
            other = line.partition('：')[2]
            for reason in ('买不起', '药栏已满', '已售出', '不可购买'):
                other = other.removesuffix('（'+reason+'）')
        else:
            index = 1 if key == '类型' else 2
            other = metadata[index] if len(metadata) > index else None
        yield page, '牌面_' + key, f'{ref}的{key}是什么？', value, other, 1
    other_name = displayed_name if displayed_name is not None else shown_name
    yield page, '牌面_名称', f'{ref}是什么牌（保留升级和附魔后缀）？', name, other_name, 1


def text_deck_counts(overview):
    counts = Counter()
    for cell in overview.split('|')[-1].split(', '):
        if cell == '无':
            continue
        name, marker, amount = cell.rpartition('×')
        counts[name if marker else cell] += int(amount) if marker else 1
    return counts


def apply_receipt(resources, deck, delta):
    """独立累计回执变化；续页没有重复资源或概要时仍能恢复当前值。"""
    if not isinstance(delta, dict):
        return resources, deck
    if resources and isinstance(delta.get('玩家'), str):
        cells = resources.split('|')
        for cell in delta['玩家'].split('|'):
            if cell.startswith('金币'):
                cells[1] = cell
            elif cell.startswith('药水'):
                cells[2] = cell
            elif '/' in cell:
                cells[0] = cell
        resources = '|'.join(cells)
    if deck is not None and isinstance(delta.get('牌组'), str):
        deck = deck.copy()
        for part in delta['牌组'].split('；'):
            if part.startswith('新增'):
                deck.update(part.removeprefix('新增').split('、'))
            elif part.startswith('移除'):
                deck.subtract(part.removeprefix('移除').split('、'))
            elif '→' in part:
                old, new = part.split('→', 1)
                deck[old] -= 1
                deck[new] += 1
            else:
                return resources, None
        if any(n < 0 for n in deck.values()):
            deck = None
    return resources, deck


def dialogue_questions(viewer, raw_by_step=None, with_act=False, adapter=None):
    """真实返回与同房间更新：只使用已发生的信息。"""
    for room in viewer['rooms']:
        turns = room['turns']
        if bad_room(viewer['meta']['key'], room):
            continue
        history = []
        resources = None
        overview = None
        initial_overview = None
        initial_raw = None
        text_deck = None
        initial_text_deck = None
        for turn in turns:
            text = turn.get('text', '')
            role = turn['role']
            history.append(f'{role}:\n{text}')
            if role == 'user':
                decoded = parse_compact_text(text)
                update = next(iter(decoded.values()))
                if '玩家' in update:
                    resources = update['玩家']
                if '概要' in update:
                    overview = update['概要']
                    text_deck = text_deck_counts(overview)
                    if initial_overview is None:
                        initial_overview = overview
                        initial_text_deck = text_deck.copy()
                steps = turn.get('native_steps', [])
                captured = (raw_by_step or {}).get(steps[0]) if steps else None
                if initial_raw is None and captured:
                    initial_raw = captured
                if captured and initial_raw and adapter and text_deck is not None and initial_text_deck is not None and len(history) > 1:
                    from sim.strategic_card_refs import deck_names
                    def visible_counts(raw):
                        cards = [adapter.raw_card(card, detail) for card, detail in zip(raw['state']['run']['deck'], raw['public_details']['deck'], strict=True)]
                        return Counter(deck_names(adapter.builder, cards))
                    delta = visible_counts(captured) - visible_counts(initial_raw)
                    if delta:
                        other = text_deck - initial_text_deck
                        yield ('\n'.join(history), '状态跟踪_牌面数量', '与这个房间开始时相比，哪些牌面数量增加了，分别增加几张？用牌面到增加数量的JSON对象回答。', dict(delta), dict(other), 2) + ((room['act'],) if with_act else ())
                if captured and resources and len(history) > 1:
                    current_gold = int(resources.split('|')[1].removeprefix('金币'))
                    yield ('\n'.join(history), '状态跟踪_金币', '按这一房间已经发生的操作，现在有多少金币？', captured['state']['run']['gold'], current_gold, 2) + ((room['act'],) if with_act else ())
            if role == 'tool':
                payload = yaml.safe_load(text)
                if not isinstance(payload, dict):
                    continue
                resources, text_deck = apply_receipt(resources, text_deck, payload.get('变化'))
                for key in ('停点', '已执行', '下一项', '变化', '错误'):
                    if key in payload:
                        value = payload[key]
                        from datagen.strategic_reading.flow import read
                        restored = read(text)
                        assert isinstance(restored, dict)
                        other = restored[key]
                        yield ('\n'.join(history), '工具返回_' + key, f'这次工具返回的「{key}」是什么？', value, other, 1) + ((room['act'],) if with_act else ())
            elif role == 'auto':
                yield ('\n'.join(history), '自动步_结果', '最近一条自动步报告了什么结果？', text, history[-1].partition('\n')[2], 1) + ((room['act'],) if with_act else ())


def variants(question):
    from datagen.strategic_reading.wording import variants as wordings
    return wordings(question)


def answer(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
