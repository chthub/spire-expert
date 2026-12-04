"""入房前生命、战后结算与药水来源账本；不参与策略输入。"""
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from datagen.combat_tools.collect import archived_turn_protocol, combat, rows, start
from harness.tools import dispatch
from rl.combat.event_pool import strategic
from rl.combat.pool import check_source
from scripts.combat_turn_preview import replay_stop_matches

POTIONS = Path('gamedb/v0.111.0/potions.json')
# 商店基价与 ±5% 浮动见 sts2-core/src/shop.rs:75–79、198–205、565–573。
COMMON_GOLD = 50
PRICES = {'Common': (COMMON_GOLD, '48–52'), 'Uncommon': (75, '71–79'), 'Rare': (100, '95–105'),
          'Event': (None, '不出售'), 'Token': (None, '不出售')}
REVIVE = {'FAIRYINABOTTLE'}


def norm(name):
    return ''.join(c for c in name.upper() if c.isalnum())


@lru_cache(maxsize=1)
def prices():
    value = {}
    for row in json.loads(POTIONS.read_text()):
        rarity = row['rarity']
        gold, band = PRICES[rarity]
        value[norm(row['id'])] = {'name': row['name']['zhs'], 'rarity': row['rarity_zhs'],
                                 'gold': gold, 'band': band, 'hp': 12 * gold / COMMON_GOLD if gold else 0.}
    return value


def snapshot(rm):
    return {'hp': rm.current_hp, 'hp_max': rm.max_hp, 'potions': [norm(p) for p in rm.potions()],
            'potion_overflow': rm.potions_overflow_dropped}


@lru_cache(maxsize=16)
def before_room(source, checksum, fight, event_line):
    check_source(source, checksum)
    stream = iter(rows(Path(source)))
    header = next(stream)
    version = archived_turn_protocol(header)
    env = start(header)
    rm = env.rm
    if rm is None:
        raise RuntimeError('整局未初始化')
    rm.set_record_combat_triggers(False)
    before = snapshot(rm)
    game = None
    for line, row in enumerate(stream, 2):
        if event_line == line and env.phase == 'event':
            return before
        match row['type']:
            case 'route_plan':
                env.set_route_group(row['choice'])
            case 'strategic':
                room = (env.floor, rm.current_room())
                state = snapshot(rm)
                strategic(env, header, row)
                if room != (env.floor, rm.current_room()):
                    before = state
            case 'fight':
                if event_line is None and row['fight'] == fight:
                    return before
                game = combat(env, row['fight'], protocol=version)
            case 'call':
                _, stop, applied = dispatch(game, *row['call'])
                if json.loads(json.dumps(applied)) != row['applied'] or not replay_stop_matches(stop, row['stop']):
                    raise ValueError('入房前账本重放和原轨迹不一致')
    raise ValueError('未找到入房前的生命快照')


def item(kind, carried):
    return {'id': kind, 'carried': carried}


def reconcile(remaining, observed):
    """保留尚存瓶子的来源；新瓶插进空位，不继承已移除瓶子的来源。"""
    # 模拟器公开的是紧凑编号。按最长同序匹配保留已有瓶，避免不相关的新瓶重置来源。
    table = [[[] for _ in range(len(observed)+1)] for _ in range(len(remaining)+1)]
    for i, old in enumerate(remaining, 1):
        for j, new in enumerate(observed, 1):
            best = max(table[i-1][j], table[i][j-1], key=len)
            table[i][j] = (table[i-1][j-1] + [(i-1, j-1)] if old['id'] == new and len(table[i-1][j-1])+1 > len(best)
                           else best)
    pairs = table[-1][-1]
    matched = {j: remaining[i] for i, j in pairs}
    gone = [old for i, old in enumerate(remaining) if not any(k == i for k, _ in pairs)]
    return [matched.get(j, item(kind, False)) for j, kind in enumerate(observed)], gone


class LifeLedger:
    def __init__(self, game, entry):
        self.before = before_room(entry['source'], entry['source_sha256'], entry.get('fight'), entry.get('event_line'))
        self.game = game
        self.removed = []
        self.opening = self.ids()
        self.belt, gone = reconcile([item(k, True) for k in self.before['potions']], self.opening)
        self.removed.extend(p | {'mode': '入场时移除'} for p in gone)
        self.advance = game.advance
        game.advance = self.observe

    def ids(self):
        return [norm(p) for p in self.game.board.raw['player']['potions']]

    def observe(self, key, direct=None):
        step = self.advance(key, direct=direct)
        key = step.key
        remaining = self.belt[:]
        removed = []
        if key[0] in ('potion', 'discard_potion'):
            removed.append(remaining.pop(key[1]) | {'mode': '主动使用' if key[0] == 'potion' else '主动丢弃'})
        observed = self.ids()
        for kind in REVIVE:
            net = max(0, sum(p['id'] == kind for p in remaining) - observed.count(kind))
            for _ in range(net):
                i = next(i for i, p in enumerate(remaining) if p['id'] == kind)
                removed.append(remaining.pop(i) | {'mode': '自动复活'})
        self.belt, gone = reconcile(remaining, observed)
        removed.extend(p | {'mode': '其他移除'} for p in gone)
        self.removed.extend(removed)
        self.game.ledger[-1]['reward_potions'] = removed
        self.game.ledger[-1]['reward_belt_after'] = self.belt
        return step

    def result(self) -> dict[str, Any]:
        rm = self.game.rm
        final = snapshot(rm)
        if self.game.terminal:
            self.belt, gone = reconcile(self.belt, final['potions'])
            self.removed.extend(p | {'mode': '结算移除'} for p in gone)
        else:
            final |= {'hp': self.game.board.raw['player']['hp'], 'potions': self.ids()}
        return {'before_room': self.before, 'opening_potions': self.opening, 'settled': final,
                'settled_potions': self.belt, 'removed_potions': self.removed,
                'revival_count': sum(p['mode'] == '自动复活' for p in self.removed)}
