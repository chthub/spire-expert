"""用真实公开页和诚实试打枚举读页题，仅保存每型三条审阅样例及直方图。"""
import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.build import replay
from datagen.combat_tools.collect import init_worker
from harness.combat import engine
from scripts.combat_turn_preview import card_name, target_ref
from sim.combat_preview_visibility import facing

KINDS = ('结束回合掉血', '指定目标结算', '当前可打性', '重列后的牌号', '批次剩余资源', '夹击朝向', '牌堆计数与抽牌', '敌方上回合与意图')


def play_action(key):
    return {'action': 'play', 'card_index': key[1], 'target_index': key[2]}


def trial_play(cs, actions):
    """盲化副本一旦用到未知随机流、选择屏或进入终局，便不出题。"""
    trial = cs.belief_view(0)
    rng = trial.rng_fingerprint()
    for key in actions:
        if trial.apply_step(play_action(key)) != 'advanced' or trial.rng_fingerprint() != rng or trial.pending_choice():
            return None
    return engine.state_to_dict(trial, include_star_costs=True)


def end_witness(game, cs, seed):
    b = game.board
    blinded = cs.belief_view(seed)
    rm = engine.RunManager(seed=0, character=b.raw['player']['class'], ascension_level=game.row['rm']['ascension'],
                           game_version=cs.game_version)
    rm.debug_enter_combat(blinded, 'boss' if game.row['room_type'] == 'boss' else 'monster')
    rm.set_record_combat_log(True)
    offset = len(rm.combat_log())
    if rm.take_action({'action': 'end_turn'}) not in {'advanced', 'run_over'}:
        return None
    raw = engine.state_to_dict(rm.combat_state(), include_star_costs=True)
    turn = b.view['turn']
    events = [e for e in rm.combat_log()[offset:] if e['round'] == turn]
    hits = [e for e in events if e['kind'] == 'damage']
    moves = [e for e in events if e['kind'] == 'monster_move']
    if not moves or any(e['receiver']['kind'] != 'player' or (e.get('source') or {}).get('kind') != 'move' for e in hits):
        return None
    dealt = sum(e['hp_before'] - max(0, e['hp_after']) for e in hits)
    # 不计下一回合开场的失血，也不把治疗或复活混入题目。
    if b.raw['player']['hp'] - raw['player']['hp'] != dealt:
        return None
    # 抽牌、洗牌、敌人换下回合意图可用随机流；其他随机效果不纳入。
    before = engine.state_to_dict(blinded)['rng_counters']
    after = raw['rng_counters']
    if any(before.get(k) != after.get(k) for k in before.keys() | after.keys()
           if k not in {'shuffle', 'monster_ai', 'combat_draw'}):
        return None
    osty_lost = (b.raw['player'].get('osty') or {}).get('hp', 0) - (raw['player'].get('osty') or {}).get('hp', 0)
    return dealt, len(hits), tuple((e['blocked'], e['unblocked']) for e in hits), tuple(e['move_id'] for e in moves), osty_lost


@cache
def card_targets():
    return {r['id']: r['target'] for r in json.loads(Path('gamedb/v0.111.0/cards.json').read_text())}


def playability(b, index, available):
    if available:
        return '能'
    card = b.view['hand'][index]
    raw = b.raw['deck']['hand'][index]
    if '不可打出' in b.page.hand[index].split('）', 1)[0]:
        return '不可打出牌'
    missing = []
    for title, required, have in (('能量', card['cost'], b.view['player']['energy']),
                                  ('辉星', card.get('star_cost'), b.view['player'].get('stars', 0))):
        if type(required) is int and required > have:
            missing.append(f'{title}不足{required - have}')
    if missing:
        return '、'.join(missing)
    p = b.raw['player']
    powers = {effect['name']: effect['amount'] for effect in p['powers']}
    affliction = raw.get('affliction')
    affliction = affliction.get('id') if isinstance(affliction, dict) else affliction
    count = p.get('card_plays_this_turn', 0)
    known = {effect['name'] for group in ('buffs', 'debuffs', 'other_effects') for effect in b.view['player'].get(group, ())}
    for enabled, title in ((powers.get('SLOTH', count + 1) <= count, '懒惰'),
                           (powers.get('RINGING') and count and affliction == 'RINGING', '昏眩'),
                           (powers.get('SMOGGY') and affliction == 'SMOG', '烟雾弥漫')):
        if enabled and title in known:
            return title
    target = card_targets().get(raw['id'])
    if target == 'AnyEnemy' and not any(not e['out_of_combat'] and '不可选中' not in b.page.enemies.get(b.slots[e['index']], '')
                                       for e in b.view['enemies']):
        return '没有合法目标'
    return None


def draw_status(n, total, copies, top, bottom, name):
    if not 0 < n <= total or len(top) + len(bottom) > total:
        return None
    known = [*top[:n], *bottom[:max(0, n - (total - len(bottom)))]]
    unknown_cards = total - len(top) - len(bottom)
    unknown_copies = copies - top.count(name) - bottom.count(name)
    draws = n - len(known)
    if name in known or draws > unknown_cards - unknown_copies:
        return '一定'
    return '可能' if draws and unknown_copies else '不可能'


def questions(game, row):
    b = game.board
    if b.choice_kind or b.suspended:
        return
    page = b.page
    cs = game.rm.combat_state()
    by_card = defaultdict(list)
    for key in sorted(k for k in b.legal if k[0] == 'play'):
        by_card[key[1]].append(key)
    for index in range(len(page.hand)):
        if answer := playability(b, index, by_card[index]):
            label = answer.split('不足', 1)[0] + '不足' if '不足' in answer else answer
            yield 3, f'{index+1}号现在能打吗？不能则填限制或缺量。', answer, label

    if 'opening' not in row:
        return
    telegraph = cs.telegraph()
    if ('end_turn',) in b.legal and any(i['kind'] == 'Attack' and 'effective_amount' in i for group in telegraph for i in group):
        first = end_witness(game, cs, 0)
        if first is not None and first == end_witness(game, cs, 7919):
            features = ('多段' if first[1] > 1 else '单段') + ('＋格挡' if b.view['player']['block'] else '')
            if b.orientation:
                features += '＋夹击'
            if first[-1] > 0:
                features += '＋奥斯提代受'
            yield 1, '直接结束回合，你掉多少血？', str(first[0]), features

    for index, keys in by_card.items():
        for key in keys:
            if len(key) != 3 or key[2] is None:
                continue
            slot = target_ref(b, key)
            if type(slot) is not int:
                continue
            raw = trial_play(cs, [key])
            if raw is None:
                continue
            enemy = b.raw['encounter'][key[2]]
            after = next((e for e in raw['encounter'] if e['uid'] == enemy['uid']), None)
            if after is None:
                continue
            if after['hp'] < enemy['hp'] or after['block'] < enemy['block']:
                powers = {p['name'] for p in [*enemy['powers'], *b.raw['player']['powers']]}
                mods = '＋'.join(n for code, n in [('STRENGTH', '力量'), ('VULNERABLE', '易伤'), ('WEAK', '虚弱')]
                                if code in powers)
                features = '＋'.join(x for x in (mods, '敌有格挡' if enemy['block'] else '',
                                                    '多段牌' if '次。' in page.hand[index] else '') if x) or '无上述修正'
                yield 2, f'{index+1}号打敌{slot}，它掉血／剩挡？', f'{enemy["hp"]-max(0, after["hp"])}/{after["block"]}', features
            if b.orientation and b.orientation.direction and (f := facing(raw)) and f.direction:
                back = [f'敌{b.slots[i]}' for i, side in b.orientation.sides.items()
                        if side != b.orientation.direction and b.slots[i] in page.enemies]
                if len(back) == 1:
                    yield 6, f'谁在背后？{index+1}号打敌{slot}后朝哪边？', f'{back[0]}/{f.direction}', '转向' if f.direction != b.orientation.direction else '不转向'

    if row['call'][0] == '出牌' and len(row['applied']) >= 2 and all(k[0] == 'play' and len(k) == 3 for k in row['applied'][:2]):
        raw = trial_play(cs, row['applied'][:2])
        if raw is not None:
            seq = json.dumps(row['call'][1]['序列'][:2], ensure_ascii=False, separators=(',', ':'))
            new = {c['stable_idx']: j for j, c in enumerate(raw['deck']['hand'], 1)}
            for original, uid in enumerate(page.hand_ids, 1):
                if uid in new and original != new[uid]:
                    yield 4, f'打出{seq}后，原{original}号变几号？', str(new[uid]), f'原{original}号'
            stars = raw['player'].get('stars')
            suffix = '能量／辉星' if stars is not None else '能量'
            answer = str(raw['player']['energy']) + (f'/{stars}' if stars is not None else '')
            yield 5, f'打出{seq}后剩多少{suffix}？', answer, suffix

    draw = Counter({card_name(c): c['count'] for c in b.view['draw_pile']})
    discard = Counter({card_name(c): c['count'] for c in b.view['discard_pile']})
    top = page.fields.get('已知置顶', '').split('、') if '已知置顶' in page.fields else []
    bottom = page.fields.get('已知置底', '').split('、') if '已知置底' in page.fields else []
    total = draw.total()
    for name in sorted(draw.keys() | discard.keys()):
        for n in (n for n in (1, 3, 5) if n <= total):
            if status := draw_status(n, total, draw[name], top, bottom, name):
                yield 7, f'抽／弃牌堆各有几张{name}？只从当前抽牌堆再抽{n}张，能抽到吗？', f'{draw[name]}/{discard[name]}/{status}', status

    for index, intents in enumerate(telegraph):
        slot = b.slots.get(index)
        if slot not in page.last_moves or slot not in page.enemies:
            continue
        attacks = [i for i in intents if i['kind'] in {'Attack', 'DeathBlow'}]
        if not attacks or any(i.get('effective_amount') is None for i in attacks):
            continue
        damage = sum(i['effective_amount'] * i.get('times', 1) for i in attacks)
        move = page.last_moves[slot].split('（', 1)[0]
        if move != '无行动':
            yield 8, f'敌{slot}上回合招式／本回合意图总伤害？', f'{move}/{damage}', '多段' if sum(i.get('times', 1) for i in attacks) > 1 else '单段'


def scan(path):
    rng = random.Random(path.stem)
    tally, featured, samples = defaultdict(Counter), defaultdict(Counter), defaultdict(dict)
    openings = 0
    for _, game, row in replay(path, refresh=True):
        openings += 'opening' in row
        # 只计数；每种特征仅缓存少量样例用于选出三个不同答案。
        for kind, q, a, feature in questions(game, row):
            tally[kind][a] += 1
            featured[kind][feature] += 1
            for group in (kind, (kind, feature)):
                if len(samples[group]) < 4 or rng.randrange(tally[kind].total()) < 4:
                    scene = f'{path.stem}/{game.row["fight"]}/{row["segment"]}/{row["number"]}'
                    sample = (rng.random(), scene, q, a, feature, game.board.page.text(game.label(), opening='opening' in row))
                    samples[group][a] = sample
                    if len(samples[group]) > 4:
                        del samples[group][max(samples[group], key=lambda key, g=group: samples[g][key][0])]
    return path.name, openings, tally, featured, {k: list(v.values()) for k, v in samples.items()}


def scan_checked(path):
    try:
        return scan(path), None
    except ValueError as exc:
        return None, f'{path.name}：{exc}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--extra-raw', type=Path, action='append', default=[])
    p.add_argument('--runs', nargs='+')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--stats', type=Path, help='完整答案频数；不保存训练样本')
    args = p.parse_args()
    paths = sorted(p for root in [args.raw, *args.extra_raw] for p in root.glob('*.jsonl')
                   if not args.runs or p.stem in args.runs)
    tally, featured = defaultdict(Counter), defaultdict(Counter)
    selected = defaultdict(list)
    openings = 0
    rejected = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn'), initializer=init_worker) as pool:
        for n, (result, error) in enumerate(pool.map(scan_checked, paths), 1):
            if result is None:
                rejected.append(error)
                print(f'排除重放未通过整局：{error}', flush=True)
                continue
            name, turns, counts, features, samples = result
            openings += turns
            for k, c in counts.items():
                tally[k].update(c)
                featured[k].update(features[k])
            for k, values in samples.items():
                selected[k].extend(values)
            if n % 10 == 0 or n == len(paths):
                print(f'{n}/{len(paths)} 局，{openings} 回合；{name}', flush=True)
    accepted = len(paths) - len(rejected)
    lines = ['# 读回合页题：审阅样例', '',
             f'扫描 {len(paths)} 局，纳入 {accepted} 局、{openings:,} 个回合及其可行动续页；排除重放不符的 {len(rejected)} 局。只枚举计数并保留审阅样例。', '',
             '出牌结果来自遮蔽副本；隐藏随机流变动、待选或终局的候选不出出牌题。结束回合比较两份遮蔽副本，只计确定的敌方行动造成的掉血，不跨进下一回合触发，不纳入反伤；抽牌不跨洗牌。',
             '题量上限是本采集快照按当前枚举口径可出的问题实例数，未作跨局去重。试打条件按该页可见信息；示例中的回合定位为整局／战斗／回合段／调用号。', '',
             '| 类型 | 题量上限 | 不同答案 | 最常见答案（前五） |', '|---|---:|---:|---|']
    for k, title in enumerate(KINDS, 1):
        top = '，'.join(f'{a} × {n:,}' for a, n in tally[k].most_common(5))
        lines.append(f'| {title} | {tally[k].total():,} | {len(tally[k]):,} | {top} |')
    for k, title in enumerate(KINDS, 1):
        lines.extend(('', f'## {k}. {title}', '', f'特征分布：`{dict(featured[k].most_common())}`。', ''))
        preferred = {1: ('＋奥斯提代受', '＋夹击', '多段＋格挡'), 2: ('敌有格挡', '多段牌', '易伤'),
                     3: ('辉星不足', '不可打出牌', '能量不足'), 6: ('转向', '不转向'), 7: ('一定', '可能', '不可能'),
                     8: ('多段', '单段')}.get(k, ())
        options = sorted(selected[k])
        chosen, seen = [], set()
        for feature in preferred:
            groups = (s for key, values in selected.items() if isinstance(key, tuple) and key[0] == k for s in values)
            match = (s for s in sorted(groups) if s[3] not in seen and
                     (feature == s[4] if k == 7 else feature in s[4] or s[3].startswith(feature)))
            if one := next(match, None):
                chosen.append(one)
                seen.add(one[3])
        for sample in options:
            if len(chosen) >= 3:
                break
            if sample[3] not in seen:
                chosen.append(sample)
                seen.add(sample[3])
        for _, scene, q, a, feature, page in chosen:
            lines.extend((f'- `{scene}`　{q} → **{a}**', '', '  <details><summary>对应回合页</summary>', '',
                          '  ```text', *('  ' + line for line in page.splitlines()), '  ```', '  </details>', ''))
    args.output.write_text('\n'.join(lines), encoding='utf-8')
    if args.stats:
        args.stats.write_text(json.dumps({'runs': accepted, 'rounds': openings, 'answers': tally,
                                         'features': featured, 'rejected': rejected}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
