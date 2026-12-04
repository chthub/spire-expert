"""回报只读落盘的量；未完成单列，常规回报按阵亡计。"""
from statistics import mean, pstdev

CAPS = {'回合调用上限', '战斗回合上限'}


def old_reward(*, timed, hp_max, enemy_loss, potions_used, dead, incomplete, killed_in_time, rounds):
    """每瓶主动喝掉或自动触发的药水按 8/入场生命上限折算，再乘 0.08。弃瓶不计。"""
    if timed:
        return 1.0 / rounds if killed_in_time else 0.0
    return -(enemy_loss + 0.08 * 8 * potions_used) / hp_max - float(dead or incomplete)


def outcome(result):
    if result.get('timed_out') or result['outcome'] == 'timeout':
        return 'timeout'
    return result['outcome'] or 'incomplete'


def parts(result, timed, hp_max, *, potion_overflow=None):
    decision = outcome(result)
    return {'timed': timed, 'hp_max': hp_max, 'enemy_loss': result['enemy_loss'], 'self_loss': result['self_loss'],
            'unattributed_loss': result['unattributed_loss'], 'healing': result['positive_unlogged_delta'],
            'negative_unlogged_delta': result['negative_unlogged_delta'], 'heal_overflow': result['heal_overflow'],
            'potions': result['potions'], 'potion_overflow': potion_overflow,
            'potions_used': sum(p['mode'] in ('used', 'automatic') for p in result['potions']),
            'dead': decision == 'loss', 'incomplete': decision == 'incomplete',
            'killed_in_time': result.get('killed_in_time') is True,
            'rounds': result.get('rounds_used') or result['rounds'], 'hit_cap': result['stop'] in CAPS}


def reward(*, timed, hp_max, hp_before, hp_after, potion_cost, potion_gain, dead, incomplete, killed_in_time, rounds):
    """净生命变化减去按稀有度计的药水净成本；生命上限固定于入房之前。"""
    if timed:
        return 1.0 / rounds if killed_in_time else 0.0
    return (hp_after - hp_before - potion_cost + potion_gain) / hp_max - float(dead or incomplete)


def potion_terms(life, prices):
    cost = sum(prices[p['id']]['hp'] * (2 if p['mode'] == '自动复活' else 1)
               for p in life['removed_potions'] if p['carried'])
    gain = sum(prices[p['id']]['hp'] for p in life['settled_potions'] if not p['carried'])
    return {'potion_cost': cost, 'potion_gain': gain}


def score(metrics, old=False):
    p = metrics['parts']
    if old:
        return old_reward(**{key: p[key] for key in ('timed', 'hp_max', 'enemy_loss', 'potions_used', 'dead',
                                                     'incomplete', 'killed_in_time', 'rounds')})
    life = p['life']
    return reward(timed=p['timed'], hp_max=life['before_room']['hp_max'], hp_before=life['before_room']['hp'],
                  hp_after=life['settled']['hp'], potion_cost=life['potion_cost'], potion_gain=life['potion_gain'],
                  dead=p['dead'], incomplete=p['incomplete'], killed_in_time=p['killed_in_time'], rounds=p['rounds'])


def pick(rows, *, old=False):
    """八条都进入组均值、总体标准差；门槛与合法性分别过滤。"""
    scores = [score(r, old=old) for r in rows]
    mid, sd = mean(scores), pstdev(scores)
    if sd == 0:
        return mid, sd, []
    threshold = mid + max(0.5 * sd, 0.03)
    by_score = sorted(zip(scores, rows, strict=True), key=lambda pair: (-pair[0], pair[1]['job']['rep']))
    return mid, sd, [(s, r) for s, r in by_score if s >= threshold and not r['parts']['hit_cap']
                     and not r['parts']['incomplete'] and r['result']['requests'] > 0
                     and r['legal'] * 10 >= r['result']['requests'] * 9][:2]
