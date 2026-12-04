"""按数据库遭遇与角色分层；补采正常整局，或生成单列的技术夹具。"""
import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import cycle
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.build import replay
from datagen.combat_tools.collect import ASCENSIONS, CHARACTERS, V1_ENGINE, rows
from harness.combat import Combat, engine
from rl.combat.coverage import DB, norm, scan
from rl.combat.pool import (
    RAW,
    anchor,
    check_source,
    graft,
    public,
    seed_of,
    sha,
    source_ids,
    store,
)
from rl.combat.random_runs import run
from scripts.combat_decision_trace import configure
from sim.env import SpireEnv

QUOTA = 8
ACTS = {'Act 1 - Overgrowth': '一幕·密林', 'Act 1 - Underdocks': '一幕·暗港',
        'Act 2 - Hive': '二幕·巢穴', 'Act 3 - Glory': '三幕·荣耀'}
EVENTS = {
    'DENSEVEGETATIONEVENTENCOUNTER': ('DenseVegetation', 1, '一幕·密林'),
    'FAKEMERCHANTEVENTENCOUNTER': ('FakeMerchant', 2, '二幕起'),
    'MYSTERIOUSKNIGHTEVENTENCOUNTER': ('TheLanternKey', 2, '二幕·巢穴'),
    'PUNCHOFFEVENTENCOUNTER': ('PunchOff', 1, '一幕·暗港'),
    'THEARCHITECTEVENTENCOUNTER': ('TheArchitect', 3, '三幕后结局'),
    **{f'BATTLEWORNDUMMYEVENTV{i}ENCOUNTER': ('BattlewornDummy', 3, '三幕／共用事件') for i in (1, 2, 3)},
}
ABSTRACT = 'BATTLEWORNDUMMYEVENTENCOUNTER'
UNLISTED = 'TUNNELERNORMAL'
SNAPSHOT_ROOM = {'普通弱': 'monster', '普通强': 'monster', '精英': 'elite', '首领': 'boss', '事件战斗': 'event'}


def database():
    records = {}
    for r in json.loads((DB / 'encounters.json').read_text()):
        key, z = norm(r['id']), r['zhs']
        name = z['name']
        if key.startswith('BATTLEWORNDUMMY'):
            name += '（抽象基类）' if key == ABSTRACT else f'（设置 {key.split("EVENTV")[1][0]}）'
        if key.startswith('PUNCH'):
            name += '（事件）' if key in EVENTS else '（普通）'
        if key in EVENTS or key == ABSTRACT:
            category = '事件战斗' if key != ABSTRACT else '事件抽象基类'
            act = EVENTS[key][2] if key in EVENTS else '不入幕池'
            number = EVENTS[key][1] if key in EVENTS else None
        elif key == UNLISTED:
            act, number, category = '二幕素材，未入池', 2, '普通强（未入池）'
        else:
            act, number = ACTS[z['act']], int(z['act'][4])
            category = {'Elite': '精英', 'Boss': '首领', 'Monster': '普通弱' if z['is_weak'] else '普通强'}[z['room_type']]
        records[key] = {'name': name, 'id': r['id'], 'act': act, 'act_index': number, 'category': category}
    return records


def inventory(root):
    new = root / 'encounters' / 'random-runs'
    paths = {p.name: (p, kind)
             for folder, kind in ((*[(RAW / name, '原采集') for name in ('raw', 'raw-route', 'route-frozen')],
                                   (root / 'supplement', '原补采'), (root / 'random-runs', '原随机'), (new, '新随机')))
             for p in sorted(folder.glob('*.jsonl'))}
    by_run, failures = {}, []
    for name, (path, kind) in paths.items():
        cache_file = root / ('encounters/cache' if kind == '新随机' else 'coverage/entries') / name
        if not cache_file.exists():
            cache_file = cache_file.with_suffix('.json')
        if not cache_file.exists() and kind == '原随机':
            new_cache = root / 'encounters' / 'prior-random'
            new_cache.mkdir(exist_ok=True)
            cache_file = new_cache / name
            if not cache_file.exists():
                try:
                    scan((path, cache_file))
                except (RuntimeError, ValueError):
                    failures.append(str(path))
                    continue
        if not cache_file.exists():
            failures.append(str(path))
            continue
        saved = json.loads(cache_file.read_text())
        seq = iter(rows(path))
        hdr = next(seq)
        if hdr['engine'] != V1_ENGINE:
            continue
        found = {}
        for r in seq:
            if r['type'] != 'fight':
                continue
            lookup = saved['entries'].get(str(r['fight']), {})
            seen = lookup.get('encounters', ())
            if len(seen) != 1:
                continue
            found[r['fight']] = {'key': f'{path.stem}-f{r["fight"]:02d}', 'encounter': seen[0],
                'source': str(path), 'source_sha256': saved['sha256'], 'kind': kind, 'fight': r['fight'],
                'floor': r['floor'], 'act': r['act'], 'room': r['room_type'], 'character': hdr['character'],
                'ascension': hdr['ascension'], 'run_seed': hdr['seed']}
        by_run[name] = list(found.values())
    return [r for rr in by_run.values() for r in rr], failures


def choose(entries, quota=QUOTA):
    """原采集优先，来源内尽量混进阶；同一整局同一遭遇只占一个名额。"""
    tiers = defaultdict(lambda: defaultdict(list))
    used = set()
    order = {'原采集': 0, '原补采': 1, '原随机': 2, '新随机': 2}
    for e in sorted(entries, key=lambda e: (order[e['kind']], seed_of('encounter-choice', e['key']))):
        key = e['run_seed'], e['character']
        if key in used:
            continue
        used.add(key)
        tiers[order[e['kind']]][e['ascension']].append(e)
    out = []
    for rank in sorted(tiers):
        qs = tiers[rank]
        for a in cycle(ASCENSIONS):
            if len(out) >= quota or not any(qs.values()):
                break
            if qs[a]:
                out.append(qs[a].pop(0))
    return out


def select(inventory_rows, blocked, forbidden):
    db = database()
    groups = defaultdict(list)
    for r in inventory_rows:
        if (r['character'], r['run_seed']) not in blocked and r['run_seed'] not in forbidden and r['encounter'] in db:
            groups[r['encounter'], r['character']].append(r)
    return {key: choose(group) for key, group in groups.items()}


def initial_snapshot(root):
    material, missing = inventory(root)
    blocked, forbidden, *_ = source_ids()
    selected = select(material, blocked, forbidden)
    store(root / 'encounters' / 'inventory.json', {'entries': material, 'uncached': missing})
    store(root / 'encounters' / 'selected-real.json', [r for g in selected.values() for r in g])
    return selected, blocked, forbidden


def collect_job(job):
    out, cache, seed, role, asc = job
    r = run((out, seed, role, asc))
    p = Path(r['file'])
    scan((p, cache / p.name))
    return p.name


def launch_collect(root, workers, start, limit, directed=False):
    base = root / 'encounters'
    cache, out = base / 'cache', base / 'random-runs'
    for p in (cache, out):
        p.mkdir(parents=True, exist_ok=True)
    selected, blocked, forbidden = initial_snapshot(root)
    # 以可自然进入的遭遇缺口为优先级；锁定独立种子，不用地图隐藏信息选种。
    db = database()
    roles = sorted(CHARACTERS, key=lambda role: -sum(QUOTA-len(selected.get((k, role), ()))
                   for k in db if k not in {ABSTRACT, UNLISTED} and k not in EVENTS))
    jobs = [(out, cache, seed, role, asc) for seed in range(start, start+limit)
            for asc in (*ASCENSIONS[seed % 3:], *ASCENSIONS[:seed % 3]) for role in roles
            if (role, seed) not in blocked and seed not in forbidden]
    if directed:
        gaps = Counter()
        for key, target in db.items():
            if target['category'] not in SNAPSHOT_ROOM or key in EVENTS:
                continue
            for role in roles:
                gaps[role, target['act']] += QUOTA - len(selected.get((key, role), ()))
        ranked = []
        for job in jobs:
            _, _, seed, role, asc = job
            # 开局可见的首幕类型可用于分配采集预算，不读取未揭示房型或后续敌人。
            act1 = SpireEnv().reset(seed, role, asc, mode='agent').rm.act1
            act = ACTS.get('Act 1 - ' + act1.title(), '')
            priority = gaps[role, act] + (gaps[role, '二幕·巢穴'] + gaps[role, '三幕·荣耀']) * (1 - asc / 40)
            ranked.append((-priority, seed_of('targeted-runs', seed, role, asc), job))
        jobs = [j for _, _, j in sorted(ranked)[:limit*8]]
    print(f'安排 {len(jobs)} 局；进阶及首幕按公开信息分配，定向={directed}', flush=True)
    started = Counter()
    opts = {'mp_context': get_context('spawn'), 'initializer': configure}
    with ProcessPoolExecutor(workers, **opts) as pool:
        futures = {pool.submit(collect_job, job): job[2:] for job in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                name = f.result()
            except (ValueError, RuntimeError, StopIteration) as exc:
                started['failed'] += 1
                print(f'{futures[f]} 失败：{type(exc).__name__} {str(exc).splitlines()[:1]}', flush=True)
            else:
                started['ok'] += 1
                print(f'{i}/{len(jobs)} {name} {dict(started)}', flush=True)
    initial_snapshot(root)
    store(base / ('directed.done.json' if directed else 'collect.done.json'), dict(started))


def finish_real(entry, rm=None, row=None):
    if rm is None:
        rm, row = anchor(entry['source'], entry['source_sha256'], entry['fight'])
    seed = 20 + seed_of('encounter-pool', entry['key']) % ((1 << 31)-20)
    if seed in {913, 914}:
        seed += 2
    original = public(Combat(rm.clone(), row))
    worlds = entry.get('worlds', [seed])
    if (any(public(Combat(graft(rm.clone(), row, w), row)) != original for w in worlds)
            or norm(rm.combat_state().encounter_id) != entry['encounter']):
        raise ValueError('入场复验不一致')
    return entry | {'world_seed': seed, 'public_sha256': sha(original)}


def reopen_real(entry):
    """v1 真实入场重建入口，可独立进程运行。"""
    check_source(entry['source'], entry['source_sha256'])
    rm, row = anchor(entry['source'], entry['source_sha256'], entry['fight'])
    game = Combat(graft(rm.clone(), row, entry['world_seed']), row)
    if sha(public(game)) != entry['public_sha256']:
        raise ValueError('入场指纹不一致')
    return game


def checked_source(group):
    first = group[0]
    pending = {e['fight']: e for e in group}
    checks = []
    err = '未找到入场'
    try:
        check_source(first['source'], first['source_sha256'])
        for _, game, call in replay(Path(first['source']), refresh=True):
            if call['number'] != 1 or (entry := pending.pop(game.row['fight'], None)) is None:
                continue
            try:
                checks.append((finish_real(entry, game.rm, game.row), None))
            except (ValueError, RuntimeError, StopIteration) as exc:
                checks.append((None, {'key': entry['key'], 'error': type(exc).__name__}))
            if not pending:
                break
    except (ValueError, RuntimeError, StopIteration) as exc:
        err = type(exc).__name__
    checks.extend((None, {'key': e['key'], 'error': err}) for e in pending.values())
    return checks


def freeze(root, workers):
    base = root / 'encounters'
    selected, _, _ = initial_snapshot(root)
    entries = [r for g in selected.values() for r in g]
    by_source = defaultdict(list)
    for entry in entries:
        by_source[entry['source']].append(entry)
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=configure) as pool:
        result = [pair for group in pool.map(checked_source, by_source.values()) for pair in group]
    store(base / 'pool-v1.json', {'engine': V1_ENGINE, 'quota': QUOTA,
          'entries': [ok for ok, _ in result if ok], 'rejected': [err for _, err in result if err]})
    print(f'真实入场已核验 {sum(bool(ok) for ok, _ in result)}/{len(result)}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('mode', choices=('snapshot', 'collect', 'freeze'))
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--seed-count', type=int, default=12)
    p.add_argument('--seed-start', type=int, default=3700)
    p.add_argument('--directed', action='store_true')
    a = p.parse_args()
    if a.seed_start < 100 or a.seed_count < 1:
        p.error('只补采种子 100 起的新整局')
    (a.root / 'encounters').mkdir(parents=True, exist_ok=True)
    if engine.src_hash() != V1_ENGINE:
        p.error('需要原采集使用的隔离引擎')
    if a.mode == 'snapshot':
        initial_snapshot(a.root)
    elif a.mode == 'collect':
        launch_collect(a.root, a.workers, a.seed_start, a.seed_count, a.directed)
    else:
        freeze(a.root, a.workers)


if __name__ == '__main__':
    main()
