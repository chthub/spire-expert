"""冻结每轮的入场与世界；遭遇和角色分别等权，随后才抽具体入场。"""
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from harness.combat import Combat
from rl.combat.encounters import database
from rl.combat.event_pool import reopen
from rl.combat.pool import V1, anchor, graft, public, seed_of, sha, store, wire
from rl.combat.rl_pools import CATEGORIES, WORLD_SKIP, panel_provenance, safe
from rl.combat.sources import SIZES, counts_for, deck_anchor, draw_specs
from scripts.combat_decision_trace import configure

MIX = ((10, '普通弱'), (30, '普通强'), (30, '精英'), (30, '首领'))


def load(path):
    return json.loads(path.read_bytes())


def validation_entries(probe):
    regular, event = (load(probe / 'encounters' / pool / 'validation-v1.json')
                      for pool in ('rl-split', 'event-pool'))
    return regular, event


def slots(size):
    if size <= 0 or size % 200:
        raise ValueError('入场组数须为 200 的正整数倍以保持配额')
    return [(source, category) for pct, source in ((70, 'train'), (25, 'A'))
            for weight, category in MIX for _ in range(size * pct * weight // 10000)] + [('event', '事件战斗')] * (size // 20)


def split_index(entries, db):
    layers = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for e in sorted(entries, key=lambda e: e['key']):
        layers[db[e['encounter']]['category']][e['encounter']][e['character']].append(e)
    return layers


def choose_entry(rng, layer):
    roles = layer[rng.choice(list(layer))]
    return rng.choice(roles[rng.choice(list(roles))])


def checked(candidate):
    source, base, world, peers, seed, size = candidate
    original = base.copy()
    try:
        if source == 'event':
            observed = public(reopen(original, world))
            if sha(observed) != original['public_sha256']:
                raise ValueError('事件公开指纹不一致')
        else:
            if source == 'A':
                rng = random.Random(seed)
                _, rate = counts_for(rng.choice(peers))
                original.pop('public_sha256', None)
                original |= {'key': f'A-{original["key"]}', 'original_key': original['key'],
                             'deck_override': draw_specs(original['character'].lower(), original['ascension'], size, rate, rng)}
                rm, row = deck_anchor(original)
            else:
                rm, row = anchor(original['source'], original['source_sha256'], original['fight'])
            observed = public(Combat(rm.clone(), row))
            if public(Combat(graft(rm.clone(), row, world), row)) != observed:
                raise ValueError('重抽改变了公开入场')
        return original | {'worlds': [world], 'public_sha256': sha(observed)}, None
    except (ValueError, RuntimeError, StopIteration, IndexError) as exc:
        return None, f'{type(exc).__name__}: {exc}'


def freeze(root, probe, size, round_name, workers):
    target = root / round_name / 'sample-plan.json'
    if target.exists():
        plan = load(target)
        if plan['size'] != size:
            raise ValueError('同一个轮次的组数不可改变')
        return plan
    val, hold_events = validation_entries(probe)
    train, events = (load(probe / 'encounters' / pool / 'train-v1.json')
                     for pool in ('rl-split', 'event-pool'))
    if train['validation_sha256'] != sha(wire(val)):
        raise ValueError('训练池与冻结验证池不配套')
    panel_keys, panel_runs = panel_provenance()
    held = set(map(tuple, val['permanent_holdout_runs']))
    held.update((e['character'], e['run_seed']) for e in hold_events['entries'])
    blocked_keys = set(panel_keys) | {e['key'] for p in (val, hold_events) for e in p['entries']}
    raw_train, raw_events = (safe(p['entries'], panel_runs, held) for p in (train, events))
    db = database()
    real = [e for e in raw_train if e['key'] not in blocked_keys and db[e['encounter']]['category'] in CATEGORIES]
    by_role = {role: [e for e in real if e['character'] == role] for role in {e['character'] for e in real}}
    index = split_index(real, db)
    event_index = split_index([e for e in raw_events if e['key'] not in blocked_keys], db)
    used = set(WORLD_SKIP) | {w for p in (val, hold_events) for e in p['entries'] for w in e['worlds']}
    used.update(load(V1 / 'sources.json')['exclusion']['world_seeds'])
    for prior in root.glob('*/sample-plan.json'):
        used.update(g['entry']['worlds'][0] for g in load(prior)['groups'])
    rng = random.Random(seed_of('iteration-v1', round_name))
    design = slots(size)
    rng.shuffle(design)
    groups, pending, rejected = {}, list(enumerate(design)), Counter()
    rejected_cells = Counter()
    # 换牌组长度沿用测量 A 的 12／18／24／30／36，按角色×类别轮换。
    deck_sizes = defaultdict(list)
    with ProcessPoolExecutor(workers, mp_context=get_context('fork'), initializer=configure) as pool:
        for _ in range(12):
            if not pending:
                break
            batch = []
            for i, (source, category) in pending:
                e = choose_entry(rng, (event_index if source == 'event' else index)[category])
                world = rng.randrange(20, 1 << 31)
                while world in used:
                    world = rng.randrange(20, 1 << 31)
                used.add(world)
                peers, deck_size = [], 0
                if source == 'A':
                    sizes = deck_sizes[e['character'], category]
                    if not sizes:
                        sizes.extend(SIZES)
                        rng.shuffle(sizes)
                    deck_size = sizes.pop()
                    peers = sorted(by_role[e['character']], key=lambda p: abs(p['floor'] - e['floor']))[:10]
                batch.append((source, e, world, peers, rng.randrange(1 << 32), deck_size))
            retry = []
            for (i, (source, category)), (entry, error) in zip(pending, pool.map(checked, batch, chunksize=2), strict=True):
                if entry is None:
                    retry.append((i, (source, category)))
                    rejected[error] += 1
                    rejected_cells[source] += 1
                else:
                    groups[i] = {'id': f'g{i+1:05d}', 'source': source, 'category': category, 'entry': entry}
            print(f'{round_name} 入场复验 {len(groups)}/{size}，本批拒绝 {len(retry)}', flush=True)
            pending = retry
    if pending:
        print(rejected.most_common(5), flush=True)
        raise ValueError('入场复验未达配额')
    plan = {'version': 1, 'size': size, 'round': round_name, 'validation': sha(wire(val)),
            'event_validation': sha(wire(hold_events)), 'train': sha(wire(train)), 'events': sha(wire(events)),
            'rejected': rejected, 'rejected_sources': rejected_cells, 'groups': [groups[i] for i in range(size)]}
    store(target, plan)
    return plan
