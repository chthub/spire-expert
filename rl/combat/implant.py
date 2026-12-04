"""从同一真实进房动作分叉，只在进房前更改主牌组，核对其余入场状态。"""
import argparse
import copy
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import archived_turn_protocol, combat, rows, start
from harness.combat import engine
from harness.tools import dispatch
from rl.combat.coverage import card_key, catalog
from rl.combat.pool import seed_of, store
from scripts.combat_decision_trace import configure
from scripts.combat_turn_preview import replay_stop_matches


def pre_entry(entry):
    records = iter(rows(Path(entry['source'])))
    header = next(records)
    version = archived_turn_protocol(header)
    env = start(header)
    env.rm.set_record_combat_triggers(False)
    game = last = None
    for r in records:
        match r['type']:
            case 'route_plan':
                env.set_route_group(r['choice'])
            case 'strategic':
                if header.get('route_plan'):
                    env.rm.set_record_combat_triggers(r['action'] in env.route_group_actions())
                prior = copy.copy(env)
                prior.rm = env.rm.clone()
                if env.step(r['action']) not in {'advanced', 'run_over'}:
                    raise ValueError('进房前的动作前缀失败')
                last = prior, r['action']
            case 'fight':
                if r['fight'] == entry['fight']:
                    if last is None or not env.in_combat:
                        raise ValueError('缺少确定性的进房动作')
                    return *last, env
                game = combat(env, r['fight'], protocol=version)
            case 'call':
                _, stop, applied = dispatch(game, *r['call'])
                if not replay_stop_matches(stop, r['stop']) or json.loads(json.dumps(applied)) != r['applied']:
                    raise ValueError('局内前缀重放失败')
    raise ValueError('未找到目标入场')


def non_deck(env):
    cs = env.rm.combat_state()
    # 先遮蔽，再作公开非牌组字段对照；这里不读取任何牌堆的顺序。
    raw = engine.state_to_dict(cs.belief_view(0))
    keep = {k: raw[k] for k in ('phase', 'round', 'player', 'encounter', 'allies') if k in raw}
    keep['room'] = env.rm.current_room()
    keep['encounter_id'] = cs.encounter_id
    keep['progress'] = (env.floor, env.rm.act_index)
    return keep


def live_card_count(env, ident, plus):
    raw = engine.state_to_dict(env.rm.combat_state().belief_view(0))
    return sum(card_key(c['id']) == ident and bool(c.get('upgraded')) == plus
               for pile in raw['deck'].values() if isinstance(pile, list)
               for c in pile if isinstance(c, dict) and 'id' in c)


def verify(entry):
    prior, action, base = pre_entry(entry)
    original = list(zip(prior.rm.master_deck_detailed(), prior.rm.master_deck_enchantments(), strict=True))
    have = {card_key(x[0][0]) for x in original}
    role = entry['character'].lower()
    options = sorted((k, v) for k, v in catalog()['cards'].items()
                     if k.endswith('+') and k[:-1] not in have and v[1] == role and v[2] in {'Common', 'Uncommon', 'Rare'})
    key, (label, _, _, ident) = random.Random(seed_of('implant', entry['key'])).choice(options)
    plus = entry['variant'] % 2 == 0
    results = {}
    for replace in (False, True):
        stage = copy.copy(prior)
        stage.rm = prior.rm.clone()
        expected = original.copy()
        if replace:
            # 未升级且未附魔，拿掉当前库中首张同名未升级牌，保留其余实例。
            index, ((remove, _), _) = next((i, x) for i, x in enumerate(expected) if not x[0][1] and x[1] is None
                                          and not any(p[0] == x[0] for p in expected[:i]))
            stage.rm.force_remove_card(remove)
            expected.pop(index)
        stage.rm.force_add_card(ident)
        upgraded = stage.rm.force_upgrade_card(ident) if plus else True
        current = list(zip(stage.rm.master_deck_detailed(), stage.rm.master_deck_enchantments(), strict=True))
        deck_ok = (current[:-1] == expected and card_key(current[-1][0][0]) == key[:-1]
                   and current[-1][0][1] == plus and current[-1][1] is None and upgraded)
        entered = stage.step(action) == 'advanced' and stage.in_combat
        changed = []
        count = 0
        if entered:
            a, b = non_deck(base), non_deck(stage)
            changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            count = live_card_count(stage, key[:-1], plus)
        results['replace' if replace else 'add'] = {'success': deck_ok and entered and not changed and count > 0,
            'deck_ok': deck_ok, 'entered': entered, 'non_deck_changed': changed, 'live_count': count}
    return {'entry': entry['key'], 'role': entry['character'], 'card': label if plus else label.removesuffix('+'), **results}


def worker(entry):
    try:
        return verify(entry)
    except Exception as exc:  # noqa: BLE001  每个真实入场单独记录验证失败。
        return {'entry': entry['key'], 'role': entry['character'], 'error': type(exc).__name__ + ': ' + str(exc)}


def main(root):
    pool = json.loads((root / 'pool.json').read_text())
    groups = defaultdict(list)
    for entry in pool['entries']:
        groups[entry['character']].append(entry)
    rng = random.Random(612205)
    jobs = [entry | {'variant': i} for g in groups.values() for i, entry in enumerate(rng.sample(g, 10))]
    with ProcessPoolExecutor(8, mp_context=get_context('spawn'), initializer=configure) as processes:
        results = list(processes.map(worker, jobs))
    store(root / 'implant.json', results)
    for role in groups:
        counts = Counter(m for r in results if r['role'] == role for m in ('add', 'replace') if r.get(m, {}).get('success'))
        print(role, dict(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
