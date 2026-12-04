"""只从公开页面出题；反事实调用在独立副本执行。"""
import copy
import json
import re

from harness.tools import dispatch
from scripts.combat_turn_preview import INVALID, bind, card_name, tool_call
from sim.combat_encyclopedia import entries

ERRORS = {'漏目标': '需要指定目标', '能量不足': '能量不足', '已打出': '号牌已打出',
          '待选择': '当前须先选择', '不可打出': '当前状态不允许执行该动作', '药水栏位': '瓶号不存在'}
PILES = {'抽牌堆': 'draw_pile', '弃牌堆': 'discard_pile', '消耗堆': 'exhaust_pile'}


def clone(game):
    other = copy.copy(game)
    other.rm = game.rm.clone()
    other.preview = copy.copy(game.preview)
    other.preview.public = copy.deepcopy(game.preview.public)
    other.preview.enemy_ids = game.preview.enemy_ids.copy()
    other.moves = game.moves.copy()
    other.ns = game.ns.copy()
    other.ledger = list(game.ledger)
    # 首步也要隔离上次页面上的公开追踪状态。
    other.board = copy.deepcopy(game.board)
    return other


def interaction(messages, call, payload):
    identifier = f'call_{1 + sum(m["role"] == "assistant" for m in messages)}'
    messages.extend([{'role': 'assistant', 'tool_calls': [tool_call(*call, identifier)]},
                     {'role': 'tool', 'tool_call_id': identifier, 'content': payload}])


def invalid_candidates(game):
    b = game.board
    if b.choice_kind:
        yield '待选择', ('出牌', {'序列': [1]})
        return
    yield '药水栏位', ('药水', {'药水': len(b.view['player']['potions']) + 1})
    seen = set()
    for i, line in enumerate(b.page.hand):
        try:
            bind(b, '出牌', i + 1, b.page.hand_ids, set())
        except ValueError as exc:
            for kind in ('漏目标', '能量不足', '不可打出'):
                if kind not in seen and ERRORS[kind] in str(exc) and (kind != '不可打出' or '不可打出' in line):
                    seen.add(kind)
                    yield kind, ('出牌', {'序列': [i + 1]})


def stop_line(payload):
    return next(line.removeprefix('停在: ') for line in payload.splitlines() if line.startswith('停在: '))


def invalid_at(game, kind, call):
    payload, stop, applied = dispatch(clone(game), *call)
    if stop != INVALID or applied or ERRORS[kind] not in stop_line(payload):
        raise ValueError(f'注入未得到预期报错：{kind}')
    return payload


def duplicate_at(game, call, expected):
    """同一批次重复牌号：合法前缀只执行一次，整次错误调用都遮罩。"""
    if call[0] != '出牌' or expected['stop'] != '执行完' or not call[1]['序列'] or call[1].get('结束回合'):
        return None
    seq = call[1]['序列']
    altered = ('出牌', {'序列': [*seq, seq[-1]]})
    result, stop, applied = dispatch(clone(game), *altered)
    if stop == INVALID and ERRORS['已打出'] in stop_line(result) and len(applied) == len(seq):
        return altered, result
    return None


def page_questions(game):
    b = game.board
    p = b.page
    yield '敌方攻击合计', '当前敌方攻击合计是多少？只答数字。', p.fields['敌方攻击合计']
    if p.enemies:
        number, display = next(iter(p.enemies.items()))
        yield '敌人意图', f'敌{number}当前意图是什么？照抄意图字段。', display.split('|意图: ')[1].split('|')[0]
    for i, card in enumerate(b.view['hand'][:2]):
        if type(card['cost']) is int and not p.hand[i].startswith(card_name(card) + '（不可打出'):
            yield '当前费用', f'{i+1}号牌当前耗多少能量？只答数字。', str(card['cost'])
    for i, line in enumerate(p.hand):
        if value := re.search(r'获得(\d+)点格挡', line):
            yield '当前实值', f'{i+1}号牌的牌面现在写获得几点格挡？只答数字。', value[1]
            break
    for pile, rawkey in PILES.items():
        if b.view[rawkey]:
            c = b.view[rawkey][0]
            name = card_name(c)
            yield '三堆计数', f'{pile}中有几张{name}？包括已知位置的牌，区分升级。只答数字。', str(c['count'])
    if not b.choice_kind and (unplayable := [str(i+1) for i, line in enumerate(p.hand) if '不可打出' in line.split('）', 1)[0]]):
        yield '不可打出', '哪些牌的费用栏写着不可打出？按升序用顿号分隔牌号，再写冒号和原因。', '、'.join(unplayable) + '：牌面标记不可打出'


def predicted(game, call, page):
    """只出结算不抽牌、不推进回合且未消费随机流的题。"""
    if call[0] not in {'出牌', '药水'} or call[1].get('结束回合'):
        return
    trial = clone(game)
    before = trial.board.raw.get('rng')
    payload, stop, applied = dispatch(trial, *call)
    if before is None or trial.board.raw.get('rng') != before or trial.segment != game.segment or stop not in {INVALID, '执行完'}:
        return
    if trial.board.raw['player'].get('cards_drawn_this_combat') != game.board.raw['player'].get('cards_drawn_this_combat'):
        return
    def values(board):
        p = board.view['player']
        return [p['energy'], p['block'], {str(board.slots[e['index']]): max(0, e['hp']) for e in board.view['enemies']}]
    reason = stop_line(payload)
    if call[0] == '出牌' and (stop == '执行完' or '能量不足' in reason):
        question = f'{page}\n\n调用出牌 {json.dumps(call[1], ensure_ascii=False)}，序列是否因能量不足中断？只回答是或否。'
        yield '序列能量', question, '是' if stop == INVALID else '否'
    question = (f'{page}\n\n执行{call[0]} {json.dumps(call[1], ensure_ascii=False)}。'
                '按 JSON 数组回答：[已执行项目数,停点原文,能量,格挡,敌号到生命的字典]。')
    yield '预测返回', question, json.dumps([len(applied), reason, *values(trial.board)], ensure_ascii=False, separators=(',', ':'))


def read_result(payload, page, call, choice):
    question = f'{page}\n\n调用：{call[0]} {json.dumps(call[1], ensure_ascii=False)}\n工具返回：\n{payload}'
    if choice:
        return '回应选择', question + '\n现在应使用哪个工具？只答工具名。', '选择'
    if line := re.search(r'^1\. (.+)$', payload, re.MULTILINE):
        return '读实际结果', question + '\n实际结算的第一项是什么？照抄结果第一项，不含序号。', line[1]
    return None


def lookup_candidates(game, page):
    """保守白名单：只查询当前活跃状态或满足本回合触发条件的遗物。"""
    b = game.board
    live = [b.view['player'], *(e for e in b.view['enemies'] if not e['out_of_combat'])]
    # 这些名词分别影响当前攻击或格挡结算；没有相应牌或攻击意图不查。
    hand = b.view['hand']
    attacks = any(c['type'] == '攻击' for c in hand)
    incoming = b.view['total_intent_damage'] > 0
    relevant = {'虚弱', '力量', '易伤'} if attacks or incoming else set()
    if any('格挡' in line for line in b.page.hand):
        relevant.update(('敏捷', '脆弱'))
    if int(b.view['turn']) == 1 and incoming:
        relevant.add('香炉')
    visible = {p['name'] for entity in live for key in ('buffs', 'debuffs', 'other_effects')
               for p in entity.get(key, ()) if p.get('amount')}
    visible.update(r['name'] for r in b.view['player']['relics'] if r['name'] == '香炉' and '香炉_5' in b.page.head)
    for e in entries():
        if (e.category in {'能力与状态', '遗物'} and e.name in relevant & visible and e.name in page
                and e.description != '描述未收录' and e.description not in page
                and not any(e.name in line for line in b.page.hand)):
            yield e.name


def audit_page(page):
    if re.search(r'\b(?:draw_pile|pinned_top|pinned_bottom|stable_idx|rng_counters)\b', page):
        raise ValueError('模型输入含内部字段')
    for line in page.splitlines():
        if line.startswith(('抽牌堆（', '抽牌（')) and '无序' not in line:
            raise ValueError('抽牌堆必须无序')
