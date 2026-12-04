"""逐局重放已缓存的不一致回合，按卡牌输出可复验的证据。"""
import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.build import replay
from datagen.combat_tools.collect import init_worker, rows, write_line
from datagen.combat_tools.v1_render import play_audit, rematerialize
from sim.combat_preview_faces import direct_events


def tracked(k):
    return k.startswith(('伤害·', '格挡·'))


def inspect(job):
    path, cached, keys = job
    wanted = {t['id']: t for t in keys}
    output = []
    got = defaultdict(Counter)
    for _, game, raw in replay(path, refresh=True):
        ident = f'{path.stem}/{game.row["fight"]}/{raw["segment"]}'
        if ident not in wanted:
            continue
        call, _, _, _, steps, _ = rematerialize(game, raw)

        def save(step, field, original, current, observed, reason, ident=ident, raw=raw, steps=steps):
            b = step.before
            c = b.raw['deck']['hand'][step.key[1]]
            face = b.view['hand'][step.key[1]]
            if isinstance(field, str):
                events = [e for e in direct_events(step.events, c['id']) if e['kind'] == 'block']
            else:
                uid = b.raw['encounter'][field[1]]['uid']
                events = [e for e in direct_events(step.events, c['id']) if e['kind'] == 'damage' and e['receiver']['uid'] == uid]
            output.append({'id': ident, 'call': raw['number'], 'card': c['id'], 'name': c.get('name') or face['name'],
                           'current_face': face['description'], 'field': field, 'original': original,
                           'current': current, 'observed': observed, 'reason': reason,
                           'random_preview': face.get('random_preview', False), 'events': events,
                           'powers': b.raw['player']['powers'], 'vars': c.get('combat_vars', {}),
                           'pos': next(i for i, s in enumerate(steps) if s is step),
                           'relics': [r['id'] for r in b.raw['player']['relics']],
                           'source_cache': cached.name})

        got[ident].update({k: n for k, n in play_audit(call, steps, witness=save).items() if tracked(k)})
    for key, expected in wanted.items():
        stat = {k: n for k, n in expected['stats'].items() if tracked(k)}
        if stat != dict(got[key]):
            raise ValueError(f'{key} 缓存计数 {stat} 与重放计数 {got[key]} 不同')
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tools', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('roots', nargs='+', type=Path)
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    files = {f.name: f for root in a.roots for f in root.glob('*.jsonl')}
    jobs = []
    stats = Counter()
    sources = json.loads((a.tools / 'sources.json').read_text())
    for n in sources['runs']:
        c = a.cache / n
        turns = rows(c)
        next(turns)
        affected = []
        for t in turns:
            stats.update(t['stats'])
            if any(tracked(k) for k in t['stats']):
                affected.append({'id': t['id'], 'stats': t['stats']})
        if affected:
            jobs.append((files[n], c, affected))
    part = a.output.with_suffix('.partial')
    with part.open('w', encoding='utf-8') as out, ProcessPoolExecutor(
        a.workers, mp_context=get_context('spawn'), initializer=init_worker
    ) as pool:
        write_line(out, {'stats': stats, 'runs': len(sources['runs'])})
        for i, records in enumerate(pool.map(inspect, jobs), 1):
            for record in records:
                write_line(out, record)
            if i % 10 == 0 or i == len(jobs):
                print(f'牌面残差已重放 {i}/{len(jobs)} 局', flush=True)
    part.replace(a.output)


if __name__ == '__main__':
    main()
