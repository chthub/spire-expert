"""从真实入场验证指定遭遇；只导出复现引用与公开指纹。"""
import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from harness.combat import Combat, engine
from rl.combat.coverage import norm
from rl.combat.encounters import ABSTRACT, EVENTS, SNAPSHOT_ROOM, UNLISTED, database
from rl.combat.pool import anchor, seed_of, sha, store
from scripts.combat_decision_trace import configure


def combat_opening(rm, meta):
    game = Combat(rm, meta)
    if not game.actions or game.terminal:
        raise ValueError('指定遭遇没有可玩的首决策')
    return game


def player_signature(rm):
    return rm.master_deck_detailed(), rm.master_deck_enchantments(), rm.relics(), rm.potions()


def event_visit(rm, event, target):
    trial = rm.clone()
    trial.debug_enter_event(event)
    todo = [(trial, [])]
    for _ in range(80):
        if not todo:
            break
        state, steps = todo.pop()
        if state.phase() == 'combat':
            if norm(state.combat_state().encounter_id or '') == target:
                return state, steps
            continue
        if len(steps) >= 5 or state.phase() != 'event':
            continue
        state.materialize_event()
        for a in reversed(state.available_actions()):
            if a['action'] != 'event_choice':
                continue
            next_state = state.clone()
            if next_state.take_action(a) == 'advanced':
                todo.append((next_state, [*steps, a]))
    raise ValueError('指定事件的现有选项未进入目标战斗')


def scenario(rm, entry, target):
    # 主牌组为公开数据；引擎按新种子构建开局，不导出抽牌堆顺序。
    cards = []
    master, enchantments, _, _ = player_signature(rm)
    for (ident, upgraded), ench in zip(master, enchantments, strict=True):
        label = ident + ('+1' if upgraded else '')
        if ench:
            label += f'@{ench[0]}:{ench[1]}'
        cards.append(label)
    s = engine.state_to_dict(rm.combat_state().belief_view(0))['player']
    seed = seed_of('encounter-fixture', entry['key'], target['id'])
    cs = engine.build_scenario_state(seed, entry['character'], cards, s['hp'], s['max_hp'],
             [r['id'] for r in s['relics']], target['id'], ascension=entry['ascension'], potions=s['potions'],
             potion_slots=s['potion_slots'], game_version='v0.111.0', run_seed=seed,
             encounter_floor=entry['floor'])
    if cs.encounter_id != target['id']:
        raise ValueError('指定遭遇未命中')
    new = engine.state_to_dict(cs.belief_view(0))['player']
    # 只核验资料可以支持的字段。遗物计数、开场触发及敌我互动可能变化。
    if new['max_hp'] != s['max_hp'] or new['potions'] != s['potions']:
        raise ValueError('框架重建没有保留生命上限或药水栏')
    if new['hp'] != s['hp']:
        raise ValueError('开场生命值变化')
    trial = rm.clone()
    room = SNAPSHOT_ROOM.get(target['category'], 'monster')
    trial.debug_set_room_type(room)
    trial.debug_enter_combat(cs, room)
    return trial, []


def build(entry, key):
    target = database()[key]
    rm, meta = anchor(entry['source'], entry['source_sha256'], entry['fight'])
    if key == ABSTRACT or entry['act'] != target['act_index']:
        raise ValueError('抽象基类或不在同幕')
    if key in EVENTS:
        trial, steps = event_visit(rm, EVENTS[key][0], key)
        room = 'event'
    else:
        trial, steps = scenario(rm, entry, target)
        room = SNAPSHOT_ROOM.get(target['category'], 'monster')
        if player_signature(trial) != player_signature(rm):
            raise ValueError('整局公开装备变化')
    game = combat_opening(trial, meta | {'room_type': room})
    # 复播时由同一引用重新构造，不落盘任何引擎内部快照。
    return {'donor': entry, 'encounter': key, 'event_steps': steps, 'public_sha256': sha(game.board.page.text(game.label(), opening=True).encode())}


def attempt(job):
    entry, key = job
    result = {'encounter': key, 'donor': entry['key'], 'role': entry['character'], 'floor': entry['floor']}
    try:
        a = build(entry, key)
        b = build(entry, key)
        if a != b:
            raise ValueError('重复开始的公开指纹不同')
    except (ValueError, RuntimeError, StopIteration, KeyError, AttributeError) as exc:
        return result | {'ok': False, 'failure': str(exc).splitlines()[0]}
    return result | {'ok': True, 'fixture': a}


def jobs(entries, targets):
    db = database()
    samples = defaultdict(list)
    for e in entries:
        samples[e['encounter']].append(e)
    for key in targets:
        t = db[key]
        room = SNAPSHOT_ROOM.get(t['category'], 'monster')
        reference = [e['floor'] for e in samples[key]]
        by_role = defaultdict(list)
        for e in entries:
            if e['act'] != t['act_index'] or e['encounter'] == key:
                continue
            if t['act_index'] == 1 and db[e['encounter']]['act'] != t['act']:
                continue
            if room == 'event' or e['room'] == room:
                by_role[e['character']].append(e)
        for g in by_role.values():
            if not g:
                continue
            floor = sorted(reference)[len(reference)//2] if reference else sorted(e['floor'] for e in g)[len(g)//2]
            e = min(g, key=lambda e: (abs(e['floor']-floor), seed_of('target', key, e['key'])))
            yield e, key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    base = a.root / 'encounters'
    selected = json.loads((base / 'selected-real.json').read_text())
    seen = Counter(e['encounter'] for e in selected)
    db = database()
    targets = list(EVENTS) + [UNLISTED]
    for category in ('普通弱', '普通强', '精英', '首领'):
        candidates = [k for k, t in db.items() if t['category'] == category and seen[k]]
        targets.extend(sorted(candidates, key=lambda k: (seen[k], k))[:3])
    work = list(jobs(selected, targets))
    with ProcessPoolExecutor(a.workers, mp_context=get_context('spawn'), initializer=configure) as pool:
        results = list(pool.map(attempt, work))
    store(base / 'fixtures.json', results)
    print(f'指定遭遇：{sum(r["ok"] for r in results)}/{len(results)}；技术夹具单列。', flush=True)


if __name__ == '__main__':
    main()
