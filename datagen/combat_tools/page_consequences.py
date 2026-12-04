"""读页后果题：只出可审阅的实算样例，不接入第一阶段。"""
import argparse
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from datagen.combat_tools.build import replay
from datagen.combat_tools.collect import init_worker
from datagen.combat_tools.v1_render import overshoot, trace
from harness.combat import Combat, engine
from scripts.combat_turn_preview import (
    event_card_name,
    move_name,
    split_enemy_events,
    target_ref,
)

TITLES = ('本回合计数', '本场／遗物计数', '充能球', '牌面标记', '状态数字', '意图', '敌方顺序与友方', '药水', '金币', '工具返回', '计划路线', '触发句式')
COUNTS = ('本回合攻击', '本回合技能', '本回合能力', '本回合消耗')
PILES = {'hand': '手牌', 'draw_pile': '抽牌堆', 'discard_pile': '弃牌堆', 'exhaust_pile': '消耗堆', 'play_pile': '打出区'}


@dataclass(frozen=True)
class Question:
    family: int
    words: tuple[str, ...]
    question: str
    answer: str
    source: str
    rendered: str = ''


def trial(game, name, args, seed=0, *, no_orbs=False):
    """只在遮蔽副本执行反事实；不触碰原轨迹或真实牌序。"""
    game_state = game.rm.combat_state()
    rm = engine.RunManager(seed=0, character=game.board.raw['player']['class'],
                           ascension_level=game.row['rm']['ascension'], game_version=game_state.game_version,
                           player_choices=True)
    belief = game_state.belief_view(seed)
    if no_orbs:
        raw = engine.state_to_dict(belief, include_star_costs=True)
        raw['player']['orbs'] = []
        belief = engine.state_from_dict(raw).belief_view(seed)
    rm.debug_enter_combat(belief, 'boss' if game.row['room_type'] == 'boss' else 'monster')
    rm.set_record_combat_log(True)
    rm.set_record_combat_triggers(True)
    shadow = Combat(rm, game.row, legacy_turns=game.legacy_turns)
    shadow.preview.enemy_ids = game.preview.enemy_ids.copy()
    shadow.refresh()
    nxt, (payload, stop, applied), steps = trace(shadow, (name, args))
    return nxt, payload, stop, applied, steps


def refs(game, kind):
    board = game.board
    for key in sorted(k for k in board.legal if k[0] == kind):
        target = target_ref(board, key)
        n = key[1] + 1 if kind == 'play' else next(i for i, p in enumerate(board.view['player']['potions'], 1) if p['slot'] == key[1])
        yield n, target, key


def turn_counts(board):
    text = board.page.fields['本回合']
    return tuple(int(m[1]) if (m := re.search(rf'{word}(\d+)', text)) else 0 for word in ('攻击', '技能', '能力', '消耗'))


def seq_ref(n, target):
    return f'[{n}]' if target is None else f'[[{n},{target}]]'


def joined(items):
    return '/'.join(map(str, items))


def found_relics(board):
    return {m[1]: int(m[2]) for m in re.finditer(r'(?:^|, )([^,_]+)_(\d+)(?=,|$)', board.page.head.rsplit('|', 1)[-1])}


def orb_hits(step, *, orb=None, unattributed=False):
    damage = block = 0
    for e in step.events:
        source = e.get('trigger_source') or e.get('source') or {}
        if unattributed and (source or e.get('round') != step.before.view['turn'] or e.get('side') != 'player'):
            continue
        if orb is not None and (str(source.get('id', '')).upper() != str(orb).upper() or source.get('kind') != 'orb'):
            continue
        if e['kind'] == 'damage' and e['receiver']['kind'] == 'monster':
            damage += e['hp_before'] - max(0, e['hp_after'])
        if e['kind'] == 'block' and e['receiver']['kind'] == 'player':
            block += e['amount']
    return damage, block


def played(game, missing):
    board = game.board
    pc = turn_counts(board)
    relics = found_relics(board)
    orbs = board.raw['player'].get('orbs', ())
    full = bool(orbs) and len(orbs) == board.view['player'].get('orb_slots', 0)
    for n, target, _ in refs(game, 'play'):
        face = board.page.hand[n-1]
        special = tuple(w for w in ('保留', '虚无', '消耗', '永恒') if w in face.split('）', 1)[0])
        needs = ((1 in missing and ('消耗' in face or '0费' in face or '抽' in face))
                 or (2 in missing and relics.keys() & {'钢笔尖', '双截棍', '历石'})
                 or (3 in missing and full and '生成' in face and '充能球' in face) or (4 in missing and special))
        if not needs:
            continue
        args = {'序列': [[n, target] if target is not None else n]}
        a, _, _, actions, steps = trial(game, '出牌', args)
        if not actions or not steps or a.terminal or a.board.choice_kind:
            continue
        st = steps[0]
        # 这里只收未消耗随机流的出牌。
        old_rng = st.before.raw['rng_counters']
        new_rng = st.after.raw['rng_counters']
        changed = {k for k in old_rng.keys() | new_rng.keys() if old_rng.get(k) != new_rng.get(k)}
        one_enemy = sum(not e['is_dead'] and not e['is_escaped'] for e in st.before.raw['encounter']) == 1
        if changed and not (full and one_enemy and changed <= {'combat_targets'}):
            continue
        suffix = seq_ref(n, target)
        if 1 in missing:
            after = turn_counts(a.board)
            if sum(x != y for x, y in zip(pc, after, strict=True)) >= 2:
                yield Question(1, COUNTS, f'打出{suffix}后，本回合攻击／技能／能力／消耗各几次？', joined(after),
                               f'遮蔽试打：{joined(pc)}→{joined(after)}')
        if 2 in missing:
            for relic, start in relics.items():
                current = found_relics(a.board).get(relic)
                if current is None or current == start:
                    continue
                triggers = [e for e in st.events if e['kind'] == 'trigger' and e['source']['kind'] == 'relic'
                            and a.preview.public.name('relics', e['source']['id']) == relic]
                confirms = [e for e in triggers if e.get('double_attack') or e.get('energy') or e.get('block')
                            or e['end'] > e['start'] or e.get('extra')]
                # 只使用有明确的触发见证；不把计数变化本身当作触发。
                watches = {'钢笔尖', '双截棍', '历石'}
                if relic not in watches:
                    continue
                plays = a.board.raw['player'].get('card_plays_this_combat', 0)
                yield Question(2, ('本场计数', '遗物名_计数', '触发'), f'打出{suffix}后，本场出牌数、{relic}计数、是否触发？',
                               f'{plays}/{current}/{"是" if confirms else "否"}', f'遮蔽试打：本场出牌计数；遗物{start}→{current}、效果事件{len(confirms)}条')
        if 3 in missing and full:
            evoked = [e for e in st.events if e['kind'] == 'orb_evoked']
            if evoked and len(evoked) == 1:
                orb = evoked[0]['orb']
                effects = orb_hits(st, orb=orb)
                if not any(effects) and not any(e['kind'] == 'card_play_started' and e['auto_played'] for e in st.events):
                    effects = orb_hits(st, unattributed=True)
                if any(effects):
                    name = a.preview.public.name('orbs', orb)
                    yield Question(3, ('充能球', '栏位', '激发'), f'打出{suffix}，激发哪个球、掉血／格挡多少？',
                                   joined((name, *effects)), '遮蔽试打：激发事件、同源伤害／格挡事件')
        if 4 in missing and special:
            uid = board.page.hand_ids[n-1]
            places = [name for pile, name in PILES.items()
                      if any(c.get('stable_idx') == uid for c in a.board.raw['deck'].get(pile, ()))]
            if len(places) == 1:
                yield Question(4, special, f'打出{suffix}后，这张牌在哪个堆？', places[0], '遮蔽试打：出牌前后按卡牌实例核对所在堆')


def by_uid(board):
    return {e['uid']: e for e in board.raw['encounter']}


def powers(unit):
    return {p['name']: p['amount'] for p in unit['powers']}


def moved_end(step):
    """用卡实例和旧回合消耗事件确认首轮弃牌时的去向。"""
    hand = step.before.raw['deck']['hand']
    retained, exhaust = [], []
    after_hand = set(step.after.page.hand_ids)
    removed = Counter((e['card'], e['upgraded']) for e in step.events if e['kind'] in {'card_discarded', 'card_exhausted'})
    dst = {c['stable_idx'] for c in step.after.raw['deck']['exhaust_pile']}
    for i, c in enumerate(hand, 1):
        uid = c['stable_idx']
        if uid in dst:
            exhaust.append(i)
        elif uid in after_hand:
            if removed[c['id'], c['upgraded']]:
                return None
            retained.append(i)
    return retained, exhaust


def end_questions(game, step, missing):
    b, a = step.before, step.after
    pub = game.preview.public
    old, new = b.raw['player'], a.raw['player']
    units = by_uid(a)
    events = step.events
    _, moves = split_enemy_events(step)
    if (3 in missing and b.raw['player'].get('orbs')
            and not any(e['kind'] in {'orb_channeled', 'orb_evoked'} for e in events)):
        sources = {str((e.get('trigger_source') or e.get('source') or {}).get('id', '')).upper()
                   for e in events if (e.get('trigger_source') or e.get('source') or {}).get('kind') == 'orb'}
        effects = [orb_hits(step, orb=source) for source in sources]
        damage, block = (sum(xs) for xs in zip(*effects, strict=True)) if effects else (0, 0)
        if not (damage or block) and any(orb_hits(step, unattributed=True)):
            try:
                _, _, _, _, controls = trial(game, '结束回合', {}, no_orbs=True)
            except ValueError as exc:
                if 'affliction `Tainted` not allowed on card type Power' not in str(exc):
                    raise
                # 无法用导入后的状态作对照；只舍弃这道未归因的球题。
                controls = ()
            if controls and not any(orb_hits(controls[0], unattributed=True)):
                damage, block = orb_hits(step, unattributed=True)
        if damage or block:
            yield Question(3, ('充能球', '被动', '掉血', '格挡'), '直接结束回合，球的被动共让敌人掉多少血、让你得多少挡？',
                           joined((damage, block)), '结束回合：核对球来源事件；无来源标记时用移除充能球的对照确认')
    if 4 in missing and (words := tuple(w for w in ('保留', '虚无', '永恒')
                                       if any(w in face.split('）', 1)[0] for face in b.page.hand))) and (places := moved_end(step)) and any(places):
        nums = ['、'.join(map(str, group)) or '无' for group in places]
        yield Question(4, words, '结束回合后、下回合抽牌前，原手牌几号还在手／进消耗堆？',
                       joined(nums), '结束回合：卡牌实例、消耗堆与原回合移动事件交叉核对')
    if 5 in missing and a.view['turn'] > b.view['turn']:
        for i, e in enumerate(b.raw['encounter']):
            u = units.get(e['uid'])
            if u is None or u['is_dead'] or e['is_dead']:
                continue
            state = tuple(label for label in ('VULNERABLE', 'WEAK', 'POISON', 'STRENGTH') if label in powers(e) or label in powers(u))
            if state and powers(e) != powers(u):
                names = tuple(pub.name('powers', x) for x in state)
                order = f'按{"、".join(names)}的顺序作答。' if len(names) > 1 else ''
                yield Question(5, ('状态名后数字', *names), f'直接结束回合，到下回合开始时敌{b.slots[i]}的{"、".join(names)}剩多少层？{order}',
                               joined(powers(u).get(x, 0) for x in state), '结束回合：同一敌人跨回合快照的状态量')
            poison = [h for h in events if h['kind'] == 'damage' and h['receiver'].get('uid') == e['uid']
                      and (h.get('trigger_source') or h.get('source') or {}).get('id') == 'POISON']
            if poison:
                loss = sum(h['hp_before'] - max(h['hp_after'], 0) for h in poison)
                yield Question(5, ('状态名后数字', '中毒'), f'直接结束回合，敌{b.slots[i]}仅因中毒掉几血？', str(loss), '结束回合：按中毒来源归因的掉血事件')
        selected = tuple((k, pub.name('powers', k)) for k in ('WEAK', 'FRAIL', 'VULNERABLE') if k in powers(old))
        if selected and any(powers(old)[k] != powers(new).get(k, 0) for k, _ in selected):
            names = '、'.join(x[1] for x in selected)
            order = f'按{names}的顺序作答。' if len(selected) > 1 else ''
            yield Question(5, ('状态名后数字', *(s for _, s in selected)), f'直接结束回合，到下回合开始时你的{names}剩多少层？{order}',
                           joined(powers(new).get(k, 0) for k, _ in selected), '结束回合：玩家跨回合状态量')
    for move, effects in moves:
        uid = move['monster']['uid']
        slot = next((b.slots[i] for i, e in enumerate(b.raw['encounter']) if e['uid'] == uid), None)
        if slot is None:
            continue
        hits = [e for e in effects if e['kind'] == 'damage' and e['receiver']['kind'] == 'player'
                and (e.get('dealer') or {}).get('uid') == uid]
        if 6 in missing and hits and any('攻击' in x for x in b.page.enemies.get(slot, '').split('|')[3:]):
            chunks = '、'.join(str(e['blocked'] + e['unblocked']) for e in hits)
            yield Question(6, ('意图·攻击', '攻击a×n=b', '格挡'), f'直接结束回合，敌{slot}打你几段、各多少、总共挡掉多少？',
                           joined((len(hits), chunks, sum(e['blocked'] for e in hits))), '结束回合：按招式归因的逐次伤害事件')
        if 6 in missing and '召唤' in b.page.enemies.get(slot, '') and len(moves) == 1:
            spawned = [e for e in a.raw['encounter'] if e['uid'] not in by_uid(b) and not e['is_dead']]
            if spawned:
                yield Question(6, ('意图·召唤', '敌N'), f'直接结束回合，敌{slot}召唤什么、共几个？',
                               joined(('、'.join(pub.name('monsters', e['kind']) for e in spawned), len(spawned))),
                               '结束回合：唯一行动敌人、入场实体的名称和数量')
        if 6 in missing:
            added = [e for e in effects if e['kind'] == 'card_generated']
            up = [e for e in effects if e['kind'] == 'power' and e['amount'] > 0 and (e.get('receiver') or e.get('creature') or {}).get('uid') == uid]
            block = sum(e['amount'] for e in effects if e['kind'] == 'block' and e['receiver'].get('uid') == uid)
            if added and len({(e['card'], e['upgraded'], e['pile']) for e in added}) == 1:
                e = added[0]
                yield Question(6, ('意图·塞入状态牌', '牌堆'), f'直接结束回合，敌{slot}加了几张什么牌、进哪个堆？',
                               joined((len(added), event_card_name(pub, e['card'], e['upgraded']), PILES.get(e['pile'], e['pile']))), '结束回合：同一敌方招式新增牌的进入牌堆事件')
            elif up and len(up) == 1:
                k = up[0]
                yield Question(6, ('意图·强化', '状态名后数字'), f'直接结束回合，敌{slot}给自己加了哪个状态、几层？',
                               joined((pub.name('powers', k['power']), k['amount'])), '结束回合：按招式归因的状态应用事件')
            elif block:
                yield Question(6, ('意图·防御', '格挡'), f'直接结束回合，敌{slot}获得多少格挡？', str(block), '结束回合：按招式归因的敌方格挡事件')
    if 7 in missing and moves:
        move = moves[0][0]
        i = next((i for i, e in enumerate(b.raw['encounter']) if e['uid'] == move['monster']['uid']), None)
        title = move_name(pub, move)
        if i is not None and title and '敌方顺序' in b.page.fields:
            yield Question(7, ('敌方顺序', '敌方行动'), '直接结束回合，哪个敌人最先行动、用什么招式？',
                           joined((f'敌{b.slots[i]}', title)), '结束回合：第一条敌方招式事件')
        pet = old.get('osty') or {}
        pet_end = new.get('osty') or {}
        if pet.get('alive') and pet['hp'] > pet_end.get('hp', 0):
            yield Question(7, ('友N', '代受', '掉血'), '直接结束回合，你和奥斯提各掉多少血？',
                           joined((max(old['hp'] - new['hp'], 0), pet['hp'] - pet_end.get('hp', 0))),
                           '结束回合：玩家、奥斯提的生命差；两份遮蔽副本一致')


def end_game(game, missing):
    if ('end_turn',) not in game.board.legal:
        return
    a, _, _, legal, steps = trial(game, '结束回合', {})
    if not legal or not steps or a.terminal or a.board.choice_kind:
        return
    s = steps[0]
    if s.after.view['turn'] <= s.before.view['turn']:
        return
    changed = {k for k, v in s.before.raw['rng_counters'].items() if s.after.raw['rng_counters'].get(k) != v}
    # 常规换意图、开场抽牌和洗牌可变，但题面答案必须两次一致。
    allowed = {'monster_ai', 'shuffle', 'combat_draw'}
    if game.board.raw['player'].get('orbs') and sum(not e['is_dead'] and not e['is_escaped'] for e in game.board.raw['encounter']) == 1:
        allowed.add('combat_targets')
    if changed - allowed:
        return
    one = list(end_questions(game, s, missing))
    if not one:
        return
    b, _, _, applied, second = trial(game, '结束回合', {}, 7919)
    if applied and second and not b.terminal and not b.board.choice_kind:
        other = set(end_questions(game, second[0], missing))
        yield from (q for q in one if q in other)


def potions(game):
    names = ('格挡药水', '火焰药水', '能量药水', '鲜血药水', '力量药水', '敏捷药水', '星星药水')
    board = game.board
    if len(board.view['player']['potions']) == board.view['player']['potion_slots']:
        for n, target, key in refs(game, 'play'):
            if board.raw['deck']['hand'][key[1]]['id'] != 'ALCHEMIZE':
                continue
            a, _, _, actions, _ = trial(game, '出牌', {'序列': [n]})
            if actions and a.board.raw['player']['potions'] == board.raw['player']['potions']:
                yield Question(8, ('药水', '药水栏位', '满栏'), f'药栏已满，打出{seq_ref(n, target)}炼制药水后会获得新药水吗？',
                               '不会；药栏不变', '遮蔽试打炼制药水：满栏取得失败，原药水顺序和数量不变')
    for n, target, _ in refs(game, 'potion'):
        p = board.view['player']['potions'][n-1]
        if p['name'] not in names:
            continue
        args = {'药水': n} | ({'目标': target} if target is not None else {})
        a, _, _, applied, _ = trial(game, '药水', args)
        if applied and not a.terminal:
            suffix = '' if target is None else f'（目标敌{target}）'
            yield Question(8, ('药水', '药水栏位', '使用药水'), f'用掉{n}号{p["name"]}{suffix}后，药水行是什么？',
                           '药水' + a.board.page.fields['药水'], '遮蔽试用：药水栏消费、剩余顺序与容量')


def route(page):
    if match := re.search(r'^计划路线: .*?\[[^\]]+\]→([^\n]+)', page, re.MULTILINE):
        future = match[1].split('→')
        until = next((i for i, s in enumerate(future) if s == '火' or s.startswith('火(')), None)
        if until is None or until < 1 or any(not re.match(r'^[战精店宝火]\(\d+,\d+\)$', s) for s in future[:max(until, 2)]):
            return
        yield Question(11, ('计划路线', '当前房间方括号', '路线箭头', '篝火'),
                       '到下个篝火前经过几房、几场战斗？当前房之后第二个是什么？',
                       joined((until, sum(s.startswith(('战(', '精(')) for s in future[:until]), future[1])),
                       '公开路线计划：从当前房间沿有唯一房型的公开路径，数至第一个篝火')


def actual(game, row, missing):
    if row['call'][0] not in {'出牌', '药水', '结束回合', '选择'}:
        return
    after, (payload, stop, applied), steps = trace(game, row['call'])
    if '\n未执行: ' in payload and not row['call'][1].get('序列'):
        return
    if not steps or stop != row['stop']:
        return
    pub = game.preview.public
    if 9 in missing:
        changes = [(i, e) for i, s in enumerate(steps, 1) for e in s.events if e['kind'] == 'gold_changed']
        if len(changes) == 1:
            n, e = changes[0]
            if f'金币{e["before"]}→{e["after"]}' in payload:
                yield Question(9, ('金币', '金币a→b'), '哪一项改变了金币？金币变了多少？按项号、带正负号的变化量作答。',
                               joined((n, f'{e["after"] - e["before"]:+d}')),
                               f'真实调用重放：第{n}项金币变更{e["before"]}→{e["after"]}', payload)
    if 10 in missing:
        hits = [e for s in steps for _, effects in split_enemy_events(s)[1] for e in effects
                if e['kind'] == 'damage' and e['receiver']['kind'] == 'player' and (e.get('dealer') or {}).get('kind') == 'monster']
        if hits:
            ans = joined((len(hits), sum(e['hp_before'] - max(0, e['hp_after']) for e in hits), sum(e['blocked'] for e in hits)))
            yield Question(10, ('结果', '敌方行动', '掉血', '格挡'), '返回中敌人打你几次、实际掉几血、挡掉多少？', ans,
                           '真实调用重放：敌方招式下逐次标记的伤害、格挡及实际掉血', payload)
        extra = []
        if row['call'][0] == '出牌' and '\n未执行: ' not in payload:
            extra = list(overshoot(game, row['call'], stop, applied, after))
        returns = [(row['call'], payload)] if '\n未执行: ' in payload else [(x[2], x[3]) for x in extra]
        for call, reply in returns:
            if call[0] != '出牌':
                continue
            seq = call[1]['序列']
            done = sum(k[0] == 'play' for k in applied)
            rest = seq[done:]
            if not rest:
                continue
            item = rest[0]
            ordinal = item[0] if isinstance(item, list) else item
            if type(ordinal) is int and 1 <= ordinal <= len(game.board.page.hand_ids):
                uid = game.board.page.hand_ids[ordinal-1]
                if uid in after.board.page.hand_ids:
                    remaining = '、'.join(str(i) for i in range(done+1, len(seq)+1))
                    yield Question(10, ('未执行', '停在', '牌号'), '哪些项没执行、停点、第一张未执行牌的新牌号？',
                                   joined((remaining, stop, after.board.page.hand_ids.index(uid) + 1)),
                                   '引擎实际返回：合法前缀、停点与未执行牌实例重新编号', reply)
    if 12 in missing:
        for s in steps:
            for e in s.events:
                if e['kind'] != 'trigger':
                    continue
                source = e['source']
                table = {'relic': 'relics', 'power': 'powers', 'enemy_power': 'powers'}.get(source['kind'])
                if table is None:
                    continue
                name = pub.name(table, source['id'])
                if f'触发 {name}：' not in payload:
                    continue
                if ((counter := e.get('counter')) and counter[0] != counter[1]
                        and len(re.findall(r'触发 [^：\n]+：[^\n；]*计数-?\d+→-?\d+', payload)) == 1):
                    yield Question(12, ('触发X：', '计数a→b'), '哪件遗物或能力改变了计数？按来源、原计数、新计数作答。',
                                   joined((name, *counter)), '真实调用重放：触发范围的来源及计数前后值', payload)
                if (e.get('block', 0) > 0 and s.key[0] != 'end_turn' and s.before.view['turn'] == s.after.view['turn']
                        and re.search(rf'触发 {re.escape(name)}：[^\n；]*获得{e["block"]}格挡', payload)):
                    block = s.after.raw['player']['block']
                    if block >= e['block'] and steps[-1] is s:
                        yield Question(12, ('触发X：', '获得N格挡'),
                                       f'第{steps.index(s)+1}项触发了什么给你格挡？该项结算后，扣除这部分／实际各有几挡？',
                                       joined((name, block - e['block'], block)),
                                       '真实调用重放：该项最终格挡与引擎同源触发格挡增量', payload)
                if e.get('energy', 0) > 0 and s.key[0] != 'end_turn' and s.before.view['turn'] == s.after.view['turn']:
                    after_energy = s.after.raw['player']['energy']
                    if re.search(rf'触发 {re.escape(name)}：[^\n；]*获得{e["energy"]}能量', payload):
                        yield Question(12, ('触发X：', '能量'), f'第{steps.index(s)+1}项的哪件遗物或能力给了能量？'
                                       '扣除该触发、保留该项其余结算时，能量原本几、实际几？',
                                       joined((name, after_energy - e['energy'], after_energy)),
                                       '真实调用重放：同项能量结算减去引擎单独归因给触发的增量', payload)


def render_report(paths, output):
    samples = defaultdict(list)
    counts = Counter()
    pages = Counter()
    limit = 3
    for path in paths:
        for _, game, row in replay(path, refresh=True):
            missing = {i for i in range(1, len(TITLES)+1) if len(samples[i]) < limit}
            if not missing:
                break
            where = f'{path.stem}/{game.row["fight"]}/{row["segment"]}/{row["number"]}'
            page = game.board.page.text(game.label(), opening=True)
            # 一处真实状态最多取两题；展示新的后果或不同答案。
            taken = 0

            def add(pool, text, missing=missing, where=where):
                nonlocal taken
                for q in pool:
                    if taken >= 2 or pages[text] >= 2:
                        return
                    if q.family not in missing or len(samples[q.family]) >= limit or any(q.answer == prev[0].answer for prev in samples[q.family]):
                        continue
                    actual_text = q.rendered or text
                    if pages[actual_text] >= 2:
                        continue
                    samples[q.family].append((q, actual_text, where))
                    counts.update(set(q.words))
                    pages[actual_text] += 1
                    taken += 1

            relevant = set()
            for kind, marker in ((9, r'金币\d+→\d+'), (10, '敌方行动:|未执行:|停在: 抽到新牌'), (12, '触发 .+?：')):
                if kind in missing and re.search(marker, row['return']):
                    relevant.add(kind)
            if relevant:
                add(actual(game, row, relevant), row['return'])
            if 'opening' in row and 11 in missing:
                add(route(page), page)
            if game.board.choice_kind:
                continue
            if missing & {1, 2, 3, 4}:
                add(played(game, missing), page)
            if taken < 2 and (missing & {5, 6, 7} or (3 in missing and game.board.raw['player'].get('orbs'))
                              or (4 in missing and any('保留' in line or '虚无' in line for line in game.board.page.hand))):
                add(end_game(game, missing), page)
            if taken < 2 and 8 in missing:
                add(potions(game), page)
        if all(len(samples[i]) >= limit for i in range(1, 13)):
            break
    lines = ['# 读回合页后果题：审阅', '', '只写审阅样例，不生成题库。每一出处最多两题。计数是本稿按词直接考查的题数，不把词在页面中顺带出现当覆盖。', '',
             '| 考查词 | 样例数 |', '|---|---:|']
    lines.extend(f'| {w} | {n} |' for w, n in sorted(counts.items()))
    for i, title in enumerate(TITLES, 1):
        lines.extend(('', f'## {i}. {title}（{len(samples[i])}/3）', ''))
        for q, page, where in samples[i]:
            lines.extend((f'- `{where}` {q.question} → **{q.answer}**', f'  推导：{q.source}。', '',
                          '<details><summary>页面原文</summary>', '', '```text', page, '```', '</details>', ''))
    output.write_text('\n'.join(lines), encoding='utf-8')
    print({title: len(samples[i]) for i, title in enumerate(TITLES, 1)}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('paths', type=Path, nargs='+')
    a = p.parse_args()
    init_worker()
    render_report(a.paths, a.output)


if __name__ == '__main__':
    main()
