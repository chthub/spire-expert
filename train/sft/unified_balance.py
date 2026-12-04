"""按角色×进阶55格等token重抽局外，生成独立数据版本，保留旧版本。"""
import argparse
import json
import pickle
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from train.sft import unified_data as data
from train.sft.combat_27b_data import digest
from train.sft.unified_data import LOCAL, load


def cell(meta):
    parts = Path(meta['path']).parts
    return parts[1] + '/' + parts[2]


def near(items, budget, rng):
    order = list(items)
    rng.shuffle(order)
    sizes = [len(item[-1]['input_ids']) for item in order]
    chosen, count = set(), 0
    for i, size in enumerate(sizes):
        if abs(count + size - budget) < abs(count - budget):
            chosen.add(i); count += size
    # 用单次替换减小整数token长度带来的配额误差。
    for _ in range(3):
        best = None
        distance = abs(count - budget)
        for i in chosen:
            for j in range(len(order)):
                if j in chosen:
                    continue
                candidate = abs(count - sizes[i] + sizes[j] - budget)
                if candidate < distance:
                    distance, best = candidate, (i, j)
        if best is None:
            break
        i, j = best
        chosen.remove(i); chosen.add(j)
        count += sizes[j] - sizes[i]
    return [item for i, item in enumerate(order) if i in chosen]


def waterfill(capacities, budget):
    remaining = dict(capacities)
    allocations = {}
    while remaining:
        share = budget / len(remaining)
        small = [name for name, cap in remaining.items() if cap <= share]
        if not small:
            allocations.update(dict.fromkeys(remaining, share))
            break
        for name in small:
            allocations[name] = remaining.pop(name)
            budget -= allocations[name]
    return allocations


def prepare(source, workers):
    if source.resolve() == LOCAL.resolve() or (LOCAL / 'DATA-FROZEN').exists():
        raise ValueError('均衡抽样须使用独立的新版本目录')
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name in ('live', 'initial.json', 'eval-targets.jsonl', 'eval-target-counts.json', 'live-jobs.json',
                 'combat-300.json', 'split', 'candidates-v4.pkl', 'encoded-rooms-v4.pkl'):
        target = LOCAL / name
        if not target.exists():
            target.symlink_to(source / name, target_is_directory=(source / name).is_dir())
    with (source / 'candidates-v4.pkl').open('rb') as stream:
        candidates, _ = pickle.load(stream)
    with (source / 'encoded-rooms-v4.pkl').open('rb') as stream:
        encoded = pickle.load(stream)
    cached = {(x[0]['path'], x[0]['room_index']): x for x in encoded}
    rng = random.Random(20261130)
    long_groups = defaultdict(list)
    for meta in candidates:
        if meta['long']:
            long_groups[cell(meta)].append(meta)
    cells = sorted(long_groups)
    if len(cells) != 55:
        raise ValueError('首次选路候选没有覆盖全部55格')
    wanted = []
    for i, key in enumerate(cells):
        group = long_groups[key]
        rng.shuffle(group)
        count = 4000 // 55 + int(i < 4000 % 55)
        if len(group) < count:
            raise ValueError(f'首次选路候选不足：{key}')
        wanted.extend(group[:count])
    missing = [meta for meta in wanted if (meta['path'], meta['room_index']) not in cached]
    if missing:
        data.init()
        missing.sort(key=lambda x: (x['path'], x['room_index']))
        with ProcessPoolExecutor(workers, mp_context=get_context('fork')) as pool:
            for record in pool.map(data.encode_room, missing, chunksize=8):
                cached[record[0]['path'], record[0]['room_index']] = record
    long = [(meta, *cached[meta['path'], meta['room_index']][1:]) for meta in wanted]
    long_by_cell = defaultdict(list)
    other_by_cell = defaultdict(lambda: defaultdict(list))
    for record in long:
        long_by_cell[cell(record[0])].append(record)
    for record in encoded:
        if not record[0]['long']:
            other_by_cell[cell(record[0])][record[0]['category']].append(record)
    selected, per_cell = [], {}
    target = 33_750_000 / 55
    for key in cells:
        chosen = list(long_by_cell[key])
        long_tokens = sum(len(x[-1]['input_ids']) for x in chosen)
        remaining = target - long_tokens
        groups = other_by_cell[key]
        available = {name: sum(len(x[-1]['input_ids']) for x in group) for name, group in groups.items()}
        if remaining <= 0 or sum(available.values()) < remaining:
            raise ValueError(f'角色×进阶候选token不足：{key}')
        allocated = waterfill(available, remaining)
        for name, group in sorted(groups.items()):
            chosen.extend(near(group, allocated[name], rng))
        total = sum(len(x[-1]['input_ids']) for x in chosen)
        if abs(total - target) > 7000:
            raise ValueError(f'角色×进阶token配额偏差过大：{key}, {total}/{target}')
        selected.extend(chosen)
        per_cell[key] = {'rows': len(chosen), 'tokens': total, 'long_rows': len(long_by_cell[key]),
                         'categories': dict(Counter(x[0]['category'] for x in chosen))}
    with (source / 'features.pkl').open('rb') as stream:
        vectors, pad = pickle.load(stream)
    with (source / 'raw.pkl').open('rb') as stream:
        raw = pickle.load(stream)
    vectors['局外'] = [x[-1] for x in selected]
    raw['局外'] = [x[-2] for x in selected]
    stats = load(source / 'data-stats.json')
    stats.update({'long_rooms': len(long), 'sampling': '角色×进阶等token；格内页面组合waterfill',
                  'strategic_categories': dict(Counter(x[0]['category'] for x in selected)),
                  'source_version': str(source), 'role_ascension': per_cell})
    stats['sources'] = {name: {'rows': len(group), 'tokens': sum(len(x['input_ids']) for x in group),
                                      'supervised': sum(sum(x['completion_mask'][1:]) for x in group)}
                        for name, group in vectors.items()}
    stats['total_tokens'] = sum(x['tokens'] for x in stats['sources'].values())
    for filename, value in [('features.pkl', (vectors, pad)), ('raw.pkl', raw)]:
        with (LOCAL / filename).open('wb') as stream:
            pickle.dump(value, stream, protocol=5)
    (LOCAL / 'data-stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n')
    isolation = load(source / 'isolation.json')
    isolation['sources'] = stats['sources']
    isolation['features_sha256'] = digest(LOCAL / 'features.pkl')
    isolation['role_ascension_tokens'] = {key: value['tokens'] for key, value in per_cell.items()}
    isolation['source_version'] = str(source)
    (LOCAL / 'isolation.json').write_text(json.dumps(isolation, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'rows': len(selected), 'tokens': sum(x['tokens'] for x in per_cell.values()),
                      'minimum_cell_tokens': min(x['tokens'] for x in per_cell.values()),
                      'maximum_cell_tokens': max(x['tokens'] for x in per_cell.values()), 'long': len(long)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    prepare(args.source, args.workers)
