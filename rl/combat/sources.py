"""补充入场：真实进房前整组换牌，以及正常发牌的随机选牌整局。"""
import argparse
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import CHARACTERS, V1_ENGINE, combat, rows
from rl.combat.coverage import catalog, items
from rl.combat.implant import non_deck, pre_entry
from rl.combat.pool import (
    ROOMS,
    anchor,
    check_source,
    enter_world,
    freeze,
    public,
    seed_of,
    sha,
    store,
)
from rl.combat.sample import make_jobs, run_batch
from scripts.combat_decision_trace import configure

QUOTAS = {'monster': 8, 'elite': 6, 'boss': 6}
SIZES = (12, 18, 24, 30, 36)


def draw_specs(role, asc, size, upgrade_rate, rng):
    pools = defaultdict(list)
    for key, (_, owner, rarity, ident) in catalog()['cards'].items():
        if not key.endswith('+') and owner in (role, 'colorless') and rarity in ('Common', 'Uncommon', 'Rare'):
            pools[rarity].append(ident)
    # 通用发牌采用普通战基础概率；强制稀有/商店/事件有各自池，未混为同一发牌规则。
    rare = .0149 if asc >= 7 else .03
    weights = (1 - .37 - rare, .37, rare)
    tiers = rng.choices(('Common', 'Uncommon', 'Rare'), weights=weights, k=size)
    upgraded = set(rng.sample(range(size), round(size * upgrade_rate)))
    return [{'id': rng.choice(pools[tier]), 'upgraded': i in upgraded} for i, tier in enumerate(tiers)]


def deck_anchor(entry):
    prior, action, original = pre_entry(entry)
    failed = prior.rm.debug_set_master_deck(entry['deck_override'])
    if failed or prior.step(action) != 'advanced' or not prior.in_combat:
        raise ValueError('整组换牌不能重建实战')
    if not entry.get('public_sha256') and non_deck(prior) != non_deck(original):
        raise ValueError('整组换牌后的非牌组状态不一致')
    game = combat(prior, entry['fight'])
    return game.rm, game.row


@lru_cache(maxsize=6)
def cached_deck_anchor(entry_wire):
    entry = json.loads(entry_wire)
    check_source(entry['source'], entry['source_sha256'])
    return deck_anchor(entry)


def counts_for(entry):
    rm, _ = anchor(entry['source'], entry['source_sha256'], entry['fight'])
    cards = rm.master_deck_detailed()
    return entry, sum(u for _, u in cards) / len(cards)


def build_a(group):
    entries, empirical, count = group
    prepared = []
    rng = random.Random(seed_of('source-a', entries[0]['character'], entries[0]['room']))
    sizes = list(SIZES) * 2
    rng.shuffle(sizes)
    for original in entries:
        role = original['character'].lower()
        same_role = [(e, p) for e, p in empirical if e['character'].lower() == role]
        nearest = sorted(same_role, key=lambda v: abs(v[0]['floor'] - original['floor']))[:10]
        fraction = rng.choice(nearest)[1]
        size = sizes[len(prepared)]
        row = original | {'key': f'A-{original["key"]}', 'source_kind': 'A', 'original_key': original['key'],
                          'deck_override': draw_specs(role, original['ascension'], size, fraction, rng)}
        row.pop('public_sha256')
        try:
            rm, meta = deck_anchor(row)
            from harness.combat import Combat
            from rl.combat.pool import graft

            before = Combat(rm.clone(), meta)
            digest = sha(public(before))
            if any(sha(public(Combat(graft(rm.clone(), meta, w), meta))) != digest for w in row['worlds']):
                continue
        except ValueError:
            continue
        prepared.append(row | {'public_sha256': digest, 'inventory': items(before)})
        if len(prepared) == count:
            break
    return prepared


def source_b(root):
    groups = defaultdict(list)
    for path in sorted((root / 'random-runs').glob('*.jsonl')):
        log = list(rows(path))
        h = log[0]
        if h['seed'] in {*range(20), 913, 914} or log[-1]['type'] != 'done':
            continue
        for r in log:
            room = r.get('room_type')
            if r['type'] != 'fight' or room not in ROOMS:
                continue
            key = f'B-{path.stem}-f{r["fight"]:02d}'
            world_seeds = [20 + seed_of('B-world', key, i) % ((1 << 31) - 20) for i in range(2)]
            if len(set(world_seeds)) < 2 or set(world_seeds) & {913, 914}:
                raise ValueError('世界种子冲突')
            groups[h['character'], room].append({'key': key, 'source': str(path), 'fight': r['fight'], 'room': room,
                'character': h['character'], 'ascension': h['ascension'], 'run_seed': h['seed'], 'floor': r['floor'],
                'worlds': world_seeds, 'source_kind': 'B'})
    by_file = defaultdict(list)
    short = {}
    for role in CHARACTERS:
        for room, n in QUOTAS.items():
            g = groups[role, room]
            if len(g) < n:
                short[role, room] = len(g)
            used = Counter()
            for x in sorted(g, key=lambda x: seed_of('pool-b', x['key'])):
                coord = x['run_seed'], x['ascension']
                x['ordinal'] = used[coord]
                used[coord] += 1
            for x in sorted(g, key=lambda x: (x['ordinal'], seed_of('pool-b', x['key'])))[:n]:
                by_file[x['source']].append(x)
    return by_file, short


def build(root, kind):
    out = root / f'source-{kind}'
    out.mkdir(exist_ok=True)
    dest = out / 'pool.json'
    with ProcessPoolExecutor(12, mp_context=get_context('spawn'), initializer=configure) as pool:
        if dest.exists():
            return
        if kind == 'A':
            old = json.loads((root / 'pool.json').read_text())['entries']
            empirical = list(pool.map(counts_for, old))
            groups = defaultdict(list)
            for x in sorted(old, key=lambda x: seed_of('pool-a', x['key'])):
                groups[x['character'], x['room']].append(x)
            results = list(pool.map(build_a, [(g, empirical, QUOTAS[k[1]]) for k, g in groups.items()]))
            entries = [e for group in results for e in group]
        else:
            while True:
                by_file, short = source_b(root)
                if not short:
                    break
                print(f'等待随机整局：{short}', flush=True)
                time.sleep(30)
            entries = [r for group in pool.map(freeze, by_file.items()) for r in group]
            for e in entries:
                e.pop('ordinal')
        if len(entries) != 100:
            print(f'{kind} 入场配额不足：{Counter((e["character"], e["room"]) for e in entries)}', flush=True)
            store(out / 'short.json', {'engine': V1_ENGINE, 'entries': entries})
            raise ValueError('来源未达配额')
        store(dest, {'engine': V1_ENGINE, 'entries': entries})
        print(f'{kind} 已冻结 {len(entries)} 入场', flush=True)


def mcts_and_inventory(root, kind):
    out = root / f'source-{kind}'
    build(root, kind)
    entries = json.loads((out / 'pool.json').read_text())['entries']
    configure()
    store(out / 'inventory.json', {e['key']: (e['inventory'] if 'inventory' in e else items(enter_world(e, e['worlds'][0])))
                                   | {'character': e['character']} for e in entries})
    jobs = make_jobs(entries, 'mcts')
    random.Random(834).shuffle(jobs)
    status = run_batch(out / 'mcts', jobs, 12)
    store(out / 'mcts' / 'batch.json', status)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('kind', choices=('A', 'B'))
    args = p.parse_args()
    mcts_and_inventory(args.root, args.kind)
