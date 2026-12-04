"""冻结整局留出入场；用公开动作前缀重建，不导出模拟器内存或牌序。"""

from release_config import path as release_path
import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.build import replay
from datagen.combat_tools.collect import ASCENSIONS, CHARACTERS, V1_ENGINE, rows
from harness.combat import Combat, engine
from scripts.combat_decision_trace import configure

RAW = release_path('POOL_OUTPUTS_COMBAT_TOOLS_V1', 'outputs/combat-tools/v1')
V1 = release_path('POOL_DATA_COMBAT_TOOLS_V1', 'data/combat_tools/v1')
ROOMS = ('monster', 'elite', 'boss')
QUOTA = 20


def wire(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def store(path, data):
    part = path.with_suffix('.partial')
    part.write_bytes(wire(data) + b'\n')
    part.replace(path)


def public(game):
    return wire([game.board.page.text(game.label(), opening=True), list(game.actions)])


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256(wire(parts)).digest()[:4], 'big')


@lru_cache(maxsize=8)
def check_source(source, checksum):
    if sha(Path(source).read_bytes()) != checksum:
        raise ValueError(f'源轨迹已变更：{source}')


@lru_cache(maxsize=6)
def anchor(source, checksum, fight):
    check_source(source, checksum)
    for _, game, call in replay(Path(source), refresh=True):
        if game.row['fight'] == fight and call['number'] == 1:
            return game.rm.clone(), game.row
    raise ValueError(f'缺少入场：{source}/{fight}')


def graft(rm, row, seed):
    # 保留整局上下文，只替换原战斗的隐藏随机状态；不经过 wire 序列化。
    rm.debug_enter_combat(rm.combat_state().belief_view(seed), row['room_type'])
    return rm


def enter_world(entry, world):
    if world not in entry['worlds'] or engine.src_hash() != V1_ENGINE:
        raise ValueError('世界种子或引擎与清单不符')
    if 'deck_override' in entry:
        from rl.combat.sources import cached_deck_anchor

        rm, row = cached_deck_anchor(wire(entry))
    else:
        rm, row = anchor(entry['source'], entry['source_sha256'], entry['fight'])
    game = Combat(graft(rm.clone(), row, world), row)
    if sha(public(game)) != entry['public_sha256']:
        raise ValueError(f'入场公开局面不一致：{entry["key"]}')
    return game


def source_ids():
    metadata = json.loads((V1 / 'sources.json').read_text())
    # 清单覆盖被隔离的旧训练版本；另读实际训练行审计，按角色和种子整局隔离。
    blocked = {(name.split('-')[1], int(name.split('-')[0])) for name in metadata['runs']}
    training = {(x['character'], x['seed']) for x in rows(V1 / 'train.jsonl')}
    blocked |= training
    excluded = set(map(tuple, metadata['exclusion']['excluded']))
    forbidden = set(metadata['exclusion']['reserved_seeds']) | set(metadata['exclusion']['world_seeds'])
    return blocked | excluded, forbidden, len(training), len(excluded), len(metadata['exclusion']['panel'])


def candidates(root, blocked, forbidden):
    paths = {p.name: p for directory in (RAW / 'raw', RAW / 'raw-route', RAW / 'route-frozen', root / 'supplement')
             for p in sorted(directory.glob('*.jsonl'))}
    result = defaultdict(list)
    for name, path in paths.items():
        if name == 'progress.jsonl':
            continue
        seed, role, asc = name.removesuffix('.jsonl').split('-')
        if (role, int(seed)) in blocked or int(seed) in forbidden:
            continue
        data = list(rows(path))
        hdr, end = data[0], data[-1]
        if end['type'] != 'done' or hdr['engine'] != V1_ENGINE:
            continue
        if (hdr['character'], hdr['seed'], hdr['ascension']) != (role, int(seed), int(asc[1:])):
            raise ValueError(f'轨迹文件名与头部不符：{path}')
        for r in data:
            if r['type'] == 'fight' and r['room_type'] in ROOMS:
                key = f'{path.stem}-f{r["fight"]:02d}'
                result[role, r['room_type']].append({'key': key, 'source': str(path), 'fight': r['fight'],
                    'room': r['room_type'], 'character': role, 'ascension': int(asc[1:]),
                    'run_seed': int(seed), 'floor': r['floor']})
    return result


def select(groups):
    selected = []
    for role in CHARACTERS:
        for room in ROOMS:
            group = groups[role, room]
            # 先交织进阶，再在各进阶内轮流取不同整局的战斗。
            counts = Counter()
            buckets = defaultdict(list)
            for r in sorted(group, key=lambda x: seed_of('pool', x['key'])):
                run = r['run_seed'], r['ascension']
                buckets[r['ascension']].append((counts[run], seed_of('order', r['key']), r))
                counts[run] += 1
            ordered = [iter(r for _, _, r in sorted(buckets[a])) for a in ASCENSIONS]
            while len(group) and ordered:
                for it in ordered[:]:
                    if (r := next(it, None)) is None:
                        ordered.remove(it)
                    else:
                        selected.append(r)
                        if sum(x['character'] == role and x['room'] == room for x in selected) == QUOTA:
                            ordered.clear()
                            break
    return selected


def freeze(job):
    source, entries = job
    checksum = sha(Path(source).read_bytes())
    pending = {r['fight']: r for r in entries}
    for _, base, call in replay(Path(source), refresh=True):
        if call['number'] != 1 or (entry := pending.pop(base.row['fight'], None)) is None:
            continue
        rm, row = base.rm, base.row
        original = public(Combat(rm.clone(), row))
        for world in entry['worlds']:
            game = Combat(graft(rm.clone(), row, world), row)
            if public(game) != original:
                raise ValueError(f'世界重抽改变入场公开状态：{entry["key"]}')
        entry.update(source_sha256=checksum, public_sha256=sha(original))
        if not pending:
            return entries
    raise ValueError(f'找到的入场不足：{source} {len(pending)}')


def build(root):
    blocked, forbidden, training_runs, excluded, panel = source_ids()
    while True:
        groups = candidates(root, blocked, forbidden)
        short = {f'{c}/{r}': len(groups[c, r]) for c in CHARACTERS for r in ROOMS if len(groups[c, r]) < QUOTA}
        if not short:
            break
        print(f'等待补采：{short}', flush=True)
        time.sleep(20)
    used = forbidden.copy()
    rng = random.Random(9286731)
    by_file = defaultdict(list)
    entries = select(groups)
    for entry in entries:
        seeds = []
        while len(seeds) < 2:
            if (n := rng.randrange(1 << 31)) not in used:
                used.add(n)
                seeds.append(n)
        entry['worlds'] = seeds
        by_file[entry['source']].append(entry)
    assert len(entries) == 300
    with ProcessPoolExecutor(12, mp_context=get_context('spawn'), initializer=configure) as workers:
        checked = [e for batch in workers.map(freeze, by_file.items()) for e in batch]
    store(root / 'pool.json', {'engine': V1_ENGINE, 'entries': sorted(checked, key=lambda x: x['key']),
                              'training_role_seed_pairs': training_runs, 'evaluation_role_seed_pairs': excluded,
                              'evaluation_entries': panel, 'forbidden': sorted(forbidden)})
    print(f'已冻结并核验 {len(checked)} 个入场，各 2 个世界。', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    if engine.src_hash() != V1_ENGINE:
        parser.error('必须使用 harness 隔离构建')
    if not (args.root / 'pool.json').exists():
        build(args.root)
