"""v2：只拼接生产原文；快照用于答案，回执累计用于独立核对。"""
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from copy import deepcopy
from typing import Any

import yaml

from datagen.strategic_reading.pages import apply_receipt, bad_room, text_deck_counts
from sim.compact_view import parse_compact_text
from sim.strategic_card_refs import deck_names


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def answer(value):
    def convert(v):
        if isinstance(v, bool):
            return '是' if v else '否'
        if isinstance(v, dict):
            return {k: convert(x) for k, x in v.items()}
        if isinstance(v, list):
            return [convert(x) for x in v]
        return v
    value = convert(value)
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def history_text(turns):
    text = ''
    segments = []
    for index, turn in enumerate(turns):
        text += f'【{turn["role"]}】\n'
        start = len(text)
        text += turn['text']
        segments.append({'turn': index, 'role': turn['role'], 'start': start, 'end': len(text), 'sha256': sha(turn['text'])})
        text += '\n'
    return text, segments


def verify_segments(body, segments, room):
    return all(body[s['start']:s['end']] == room['turns'][s['turn']]['text'] and
               sha(body[s['start']:s['end']]) == s['sha256'] for s in segments)


def visible_deck(adapter, row):
    cards = [adapter.raw_card(c,d) for c,d in zip(row['state']['run']['deck'], row['public_details']['deck'], strict=True)]
    return Counter(deck_names(adapter.builder, cards))


def contexts(viewer, raw, *, room_indices=None, require_training_usable=False) -> Iterator[dict[str, Any]]:
    """用户页绑定第一native step；工具返回绑定最后执行step之后的快照。"""
    for ri, room in enumerate(viewer['rooms']):
        if room_indices is not None and ri not in room_indices:
            continue
        if require_training_usable:
            if room.get('training_usable') is not True:
                continue
        elif bad_room(viewer['meta']['key'], room):
            continue
        state = {}
        resource = None
        deck = None
        initial = None
        initial_text_deck = None
        for ti, turn in enumerate(room['turns']):
            role, text = turn['role'], turn['text']
            if role == 'user':
                update = next(iter(parse_compact_text(text).values()))
                state.update(update)
                resource = update.get('玩家', resource)
                if '概要' in update:
                    deck = text_deck_counts(update['概要'])
                    if initial_text_deck is None:
                        initial_text_deck = deck.copy()
                steps = turn.get('native_steps', [])
                row = raw.get(steps[0]) if steps else None
                if initial is None and row is not None:
                    initial = row
            elif role == 'tool':
                payload = yaml.safe_load(text)
                if isinstance(payload, dict):
                    resource, deck = apply_receipt(resource, deck, payload.get('变化'))
                steps = turn.get('native_steps', [])
                row = raw.get(max(steps)+1) if steps else None
            else:
                continue
            if row is None or row['map']['act']+1 != room['act']:
                continue
            if initial is not None and row['state']['run']['coord'] != initial['state']['run']['coord']:
                continue
            if resource:
                state['玩家'] = resource
            if deck is not None and '概要' in state:
                bits = state['概要'].split('|')
                bits[-1] = ', '.join(n+(f'×{q}' if q!=1 else '') for n,q in deck.items() if q>0) or '无'
                state['概要'] = '|'.join(bits)
            body, segments = history_text(room['turns'][:ti+1])
            assert verify_segments(body, segments, room)
            yield {'room_index': ri, 'turn_index': ti, 'room': room, 'turn': turn, 'row': row,
                   'initial': initial, 'initial_text_deck': initial_text_deck, 'state': deepcopy(state), 'deck': deck.copy() if deck is not None else None,
                   'body': body, 'segments': segments}


def tracking(adapter, ctx):
    row, initial = ctx['row'], ctx['initial']
    if ctx['turn']['role'] != 'tool' or initial is None:
        return
    resource = ctx['state'].get('玩家')
    if not resource:
        return
    parts = resource.split('|')
    gold = int(parts[1].removeprefix('金币'))
    run = row['state']['run']
    before = initial['state']['run']
    deck_changed = run['deck'] != before['deck'] or row['public_details']['deck'] != initial['public_details']['deck']
    observed = ctx['deck']
    if run['gold'] != before['gold']:
        yield '状态跟踪_金币', '按这个房间已执行的操作，现在有多少金币？', run['gold'], gold
        yield '状态跟踪_金币变化', '与房间最初页面相比，现在金币净变化多少？减少用负数。', run['gold']-before['gold'], gold-before['gold']
    # 玩家快照由原生观测构造，输出不含重新渲染的页面。
    if (run['potions'], run['potion_slots']) != (before['potions'], before['potion_slots']):
        from sim.native_strategic_game import NativeStrategicGame
        game = NativeStrategicGame(None,adapter,lambda _:row)
        game.surface()
        assert game.page is not None
        player = game.page.snapshot['玩家']
        slot_text = parts[2]
        used, cap = map(int,slot_text.split('（')[1].split('）')[0].split('/'))
        names = {str(p['槽位']+1):p['名称'] for p in player['药水']}
        shown = {cell.partition(':')[0]:cell.partition(':')[2] for cell in slot_text.partition(': ')[2].split(', ') if ':' in cell}
        yield '状态跟踪_药栏占用', '完成这些操作后，现在药栏里有几瓶药水？', len(player['药水']), used
        yield '状态跟踪_药栏空位', '完成这些操作后，现在药栏还空几个位置？', player['药水容量']-len(player['药水']), cap-used
        yield '状态跟踪_药栏内容', '完成这些操作后，药栏各非空栏位分别是什么药水？用栏位到名称的JSON对象回答。', names, shown
    if deck_changed and observed is not None and ctx['initial_text_deck'] is not None:
        now_deck = visible_deck(adapter,row)
        old_deck = visible_deck(adapter,initial)
        if now_deck == old_deck:
            return
        initial_text = ctx['initial_text_deck']
        yield '状态跟踪_牌面增加', '与房间最初页面相比，哪些牌面数量增加，分别增加几张？', dict(now_deck-old_deck), dict(observed-initial_text)
        yield '状态跟踪_牌面减少', '与房间最初页面相比，哪些牌面数量减少，分别减少几张？', dict(old_deck-now_deck), dict(initial_text-observed)
        yield '状态跟踪_牌组总数', '完成这些操作后，现在主牌组总共有几张牌？', sum(now_deck.values()),sum(observed.values())
