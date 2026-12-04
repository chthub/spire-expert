"""分别构建允许复用 SFT 对局的训练池和永久留出的固定验证池。"""

from release_config import path as release_path
import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import ASCENSIONS, CHARACTERS, V1_ENGINE, rows
from rl.combat.encounters import (
    ACTS,
    checked_source,
    collect_job,
    database,
    inventory,
)
from rl.combat.pool import V1, seed_of, sha, store, wire
from rl.combat.sample import make_jobs, run_batch
from scripts.combat_decision_trace import configure
from sim.env import SpireEnv

CATEGORIES = ('普通弱', '普通强', '精英', '首领')
VAL_QUOTA = 2
SKIP = frozenset(range(20))
WORLD_SKIP = SKIP | {913, 914}
STRATEGIC = release_path('RL_POOLS_LOCAL_SFT', 'local/sft')


def run_id(entry):
    return entry['character'], entry['run_seed']


def read_training_sources():
    """局内工具、读页（含后果题）、试采及局外 SFT；按角色与种子留出整局。"""
    blocked, evidence = set(), {}
    directories = sorted(V1.parent.iterdir())
    for parent in [*directories, *sorted(STRATEGIC.glob('teacher-*')), *sorted(STRATEGIC.glob('rejected/teacher-*'))]:
        candidates = sorted(parent.glob('train*.jsonl'))
        sources = parent / 'sources.json'
        if sources.is_file():
            found = {(p.split('-')[1], int(p.split('-')[0])) for p in json.loads(sources.read_text())['runs']}
            blocked.update(found)
            evidence[str(sources)] = len(found)
        for path in candidates:
            found = set()
            for r in rows(path):
                m = r.get('metadata', r)
                if 'character' in m and 'seed' in m:
                    found.add((m['character'], int(m['seed'])))
                elif 'id' in r:
                    prefix = r['id'].split('/')[0].split('-')
                    if len(prefix) >= 3 and prefix[0].isdigit() and prefix[1] in CHARACTERS:
                        found.add((prefix[1], int(prefix[0])))
            if path.stat().st_size and not found:
                raise ValueError(f'训练来源无法按整局查验：{path}')
            blocked.update(found)
            evidence[str(path)] = len(found)
    return blocked, evidence


def panel_provenance():
    path = V1 / 'sources.json'
    ex = json.loads(path.read_text())['exclusion']
    # 核对来源即可；不加载固定评测的战斗内部状态。
    keys = ex['panel']
    runs = set()
    for key in keys:
        fields = key.split('_')
        if len(fields) != 4 or fields[1] not in CHARACTERS:
            raise ValueError('未识别的固定评测入场编号')
        runs.add((fields[1], int(fields[2])))
    if len(keys) != 35 or any(n not in SKIP for _, n in runs):
        raise ValueError('固定评测入场需要单独匹配，不能沿用保留种子推导')
    return keys, runs


def group(entries):
    out = defaultdict(list)
    for e in entries:
        out[e['encounter'], e['character']].append(e)
    return out


def safe(entries, explicit=(), held_out=()):
    blocked = set(explicit) | set(held_out)
    return [e for e in entries if e['run_seed'] not in SKIP and run_id(e) not in blocked]


def validation_order(entries):
    db = database()
    out = {}
    for cell, es in sorted(group(entries).items()):
        if db.get(cell[0], {}).get('category') not in CATEGORIES:
            continue
        # 选来自不同整局的入场；优先保证至少两档进阶。来源全程不读取结果好坏。
        es = sorted(es, key=lambda e: seed_of('validation-split', e['key']))
        first_run, asc = set(), set()
        ranked = []
        for e in es:
            a, rid = e['ascension'], run_id(e)
            ranked.append((rid in first_run, a in asc, e))
            first_run.add(rid)
            asc.add(a)
        out[cell] = [e for _, _, e in sorted(ranked, key=lambda v: v[:2])]
    return out


def take_validation(candidates, checked, quota=VAL_QUOTA):
    selected = []
    for es in candidates.values():
        seen = set()
        for e in es:
            rid = run_id(e)
            if rid not in seen and e['key'] in checked:
                selected.append(checked[e['key']])
                seen.add(rid)
                if len(seen) >= quota:
                    break
    return selected


def allocate_worlds(entries):
    used = set(WORLD_SKIP)
    world_entries = []
    for e in sorted(entries, key=lambda e: e['key']):
        worlds = []
        for i in range(100):
            value = 20 + seed_of('rl-validation-world', e['key'], i) % ((1 << 31) - 20)
            if value not in used:
                worlds.append(value)
                used.add(value)
            if len(worlds) == 2:
                break
        if len(worlds) != 2:
            raise ValueError('验证世界种子冲突')
        world_entries.append(e | {'worlds': worlds})
    return world_entries


def verify_candidates(candidates, workers):
    by_source = defaultdict(list)
    for es in candidates.values():
        # 同一格保留多于两条真实候选，用于替换无法构造的入口。
        for e in es[:6]:
            by_source[e['source']].append(e)
    entries = allocate_worlds([e for es in by_source.values() for e in es])
    by_source.clear()
    for entry in entries:
        by_source[entry['source']].append(entry)
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=configure) as pool:
        results = [pair for g in pool.map(checked_source, by_source.values()) for pair in g]
    return {x['key']: x for x, _ in results if x}, [err for _, err in results if err]


def freeze_validation(root, material, workers):
    base = root / 'encounters' / 'rl-split'
    dest = base / 'validation-v1.json'
    if dest.exists():
        return json.loads(dest.read_text())
    blocked, evidence = read_training_sources()
    panel, panel_runs = panel_provenance()
    candidates = validation_order(safe(material, blocked | panel_runs))
    checked, failures = verify_candidates(candidates, workers)
    selected = sorted(take_validation(candidates, checked), key=lambda e: e['key'])
    if not selected:
        raise ValueError('没有通过复验的验证入场')
    counts = Counter((e['encounter'], e['character']) for e in selected)
    missing = [{'encounter': k, 'character': role, 'count': counts[k, role]}
               for k, t in database().items() if t['category'] in CATEGORIES for role in CHARACTERS if counts[k, role] < VAL_QUOTA]
    manifest = {'version': 1, 'engine': V1_ENGINE, 'quota': VAL_QUOTA, 'entries': selected,
                'permanent_holdout_runs': sorted(map(list, {run_id(e) for e in selected})), 'reserved': sorted(WORLD_SKIP),
                'panel_entries': panel, 'training_audit': evidence, 'training_role_seed_count': len(blocked),
                'missing': missing, 'replay_rejections': failures}
    store(dest, manifest)
    print(f'验证 v1 已冻结 {len(selected)}/800 入场、{len(selected)*2}/1600 场；不足格 {len(missing)}。', flush=True)
    return manifest


def train_manifest(material, val):
    panel, panel_runs = panel_provenance()
    held_out = set(map(tuple, val['permanent_holdout_runs'])) if val else set()
    entries = safe(material, panel_runs, held_out)
    keys = {e['key'] for e in entries}
    if len(keys) != len(entries) or held_out & {run_id(e) for e in entries}:
        raise ValueError('训练数据重复或与验证整局重叠')
    return {'version': 1, 'engine': V1_ENGINE, 'entries': sorted(entries, key=lambda e: e['key']),
            'validation_sha256': sha(wire(val)) if val else None, 'excluded_validation_runs': len(held_out),
            'excluded_validation_entries': sum(run_id(e) in held_out for e in material), 'panel_entries': panel,
            'reserved_seed_exclusions': sum(e['run_seed'] in SKIP for e in material)}


def refresh(root):
    base = root / 'encounters' / 'rl-split'
    material, missing = inventory(root)
    val_file = base / 'validation-v1.json'
    val = json.loads(val_file.read_text()) if val_file.exists() else None
    result = train_manifest(material, val) | {'uncached_sources': missing}
    result['counts'] = [[k, role, len(es)] for (k, role), es in sorted(group(result['entries']).items())]
    target = base / ('train-v1.json' if val else 'train-candidates.json')
    tmp = target.with_name(f'{target.name}.{os.getpid()}.tmp')
    store(tmp, result)
    tmp.replace(target)
    print(f'训练池 {len(result["entries"])} 入场（已冻结验证={val is not None}）。', flush=True)
    return material


def baseline(root, workers):
    base = root / 'encounters' / 'rl-split'
    val = freeze_validation(root, refresh(root), min(workers, 20))
    refresh(root)
    jobs = make_jobs(val['entries'], 'mcts')
    random.Random(64127).shuffle(jobs)
    result = run_batch(base / 'mcts', jobs, workers)
    store(base / 'mcts' / 'batch.json', result | {'validation_sha256': sha(wire(val))})
    return int(bool(result['counts']['exception']))


def directed(root, workers, start, count):
    base = root / 'encounters' / 'rl-split'
    material = refresh(root)
    val_file = base / 'validation-v1.json'
    val = json.loads(val_file.read_text()) if val_file.exists() else None
    counts = Counter((e['encounter'], e['character']) for e in train_manifest(material, val)['entries'])
    gaps = Counter()
    db = database()
    for k, t in db.items():
        if t['category'] in CATEGORIES:
            for role in CHARACTERS:
                gaps[role, t['act']] += max(0, 8 - counts[k, role])
    out = root / 'encounters' / 'random-runs'
    cache = root / 'encounters' / 'cache'
    ranked = []
    for seed in range(start, start + count):
        for role in CHARACTERS:
            for a in ASCENSIONS:
                rm = SpireEnv().reset(seed, role, a, mode='agent').rm
                if rm is None:
                    raise RuntimeError('未能生成公开首幕')
                first = ACTS.get(f'Act 1 - {rm.act1.title()}', '')
                priority = gaps[role, first] + (gaps[role, '二幕·巢穴'] + gaps[role, '三幕·荣耀']) * (1-a/35)
                if priority:
                    ranked.append((-priority, seed_of('rl-gap', seed, role, a), (out, cache, seed, role, a)))
    jobs = [x[2] for x in sorted(ranked)[:count*5]]
    print(f'按训练池不足 8 的地图层安排 {len(jobs)} 局；使用公开首幕标签分配预算。', flush=True)
    stats = Counter()
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=configure) as pool:
        fs = {pool.submit(collect_job, j): j[2:] for j in jobs}
        for i, f in enumerate(as_completed(fs), 1):
            try:
                name = f.result()
                stats['ok'] += 1
            except (ValueError, RuntimeError, StopIteration) as exc:
                name = f'{fs[f]} {type(exc).__name__}'
                stats['failed'] += 1
            print(f'{i}/{len(jobs)} {name} {dict(stats)}', flush=True)
            if i % 30 == 0:
                refresh(root)
    refresh(root)
    store(base / f'directed-{start}.done.json', dict(stats))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('mode', choices=('refresh', 'watch', 'baseline', 'directed'))
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--seed-start', type=int, default=3900)
    p.add_argument('--seed-count', type=int, default=12)
    a = p.parse_args()
    (a.root / 'encounters' / 'rl-split').mkdir(exist_ok=True)
    if a.mode == 'watch':
        enc = a.root / 'encounters'
        while True:
            refresh(a.root)
            if (enc / 'directed.done.json').exists() and (enc / 'rl-split' / 'directed-3900.done.json').exists():
                break
            time.sleep(180)
        return 0
    if a.mode == 'baseline':
        return baseline(a.root, a.workers)
    if a.mode == 'directed':
        directed(a.root, a.workers, a.seed_start, a.seed_count)
    else:
        refresh(a.root)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
