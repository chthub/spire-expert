"""覆盖度普查：统计真实入场的公开牌组和训练工具回包中的实际出牌。"""
import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.build import replay
from datagen.combat_tools.collect import rows
from rl.combat.pool import RAW, V1, sha, store
from scripts.combat_decision_trace import configure

DB = Path('gamedb/v0.111.0')
PLAY = re.compile(r'^\d+\. \d+号 ([^：→\n]+)(?:→[^：\n]+)?(?:：|$)', re.MULTILINE)


def norm(k):
    return re.sub('[^A-Z0-9]', '', k.upper().split('.')[-1])


@lru_cache(maxsize=1)
def catalog():
    data = {}
    for name in ('cards', 'relics', 'potions', 'monsters', 'encounters'):
        group = {}
        for r in rows_array(DB / f'{name}.json'):
            label = r['zhs']['name'] if name == 'encounters' else r['name']['zhs']
            k = norm(r['id'])
            group[k] = (label, r.get('character', name), r.get('rarity', ''), r['id'])
            if name == 'cards' and r.get('upgrade'):
                group[k + '+'] = (label + '+', r['character'], r['rarity'], r['id'])
        data[name] = group
    return data


def card_key(value):
    # 部分引擎枚举以 Card 结尾，图鉴则没有后缀。
    base = norm(value.removesuffix('+'))
    plus = '+' if value.endswith('+') else ''
    cards = catalog()['cards']
    if base not in cards and base.endswith('CARD') and base[:-4] in cards:
        base = base[:-4]
    if base == 'SLOTHSTATUS':
        base = 'SLOTH'
    return base + plus


def rows_array(path):
    return json.loads(path.read_text())


def items(game):
    rm = game.rm
    state = rm.combat_state()
    return {
        'cards': [norm(cid) + ('+' if plus else '') for cid, plus in rm.master_deck_detailed()],
        'relics': [norm(x) for x in rm.relics()],
        'potions': [norm(x) for x in rm.potions() if x and norm(x) not in {'NONE', 'INVALID'}],
        'monsters': [norm(e['kind']) for e in game.board.raw['encounter']],
        'encounters': [norm(state.encounter_id)] if state.encounter_id else [],
    }


def scan(job):
    source, dest = job
    h = sha(source.read_bytes())
    if dest.exists():
        old = json.loads(dest.read_text())
        if old['sha256'] == h:
            return old
    entries = {}
    for _, game, row in replay(source, refresh=True):
        if row['number'] == 1:
            entries[str(game.row['fight'])] = dict(items(game), character=game.board.raw['player']['class'])
    result = {'file': str(source), 'sha256': h, 'entries': entries}
    store(dest, result)
    return result


def training_plays():
    aliases = defaultdict(list)
    for k, (label, role, _, _) in catalog()['cards'].items():
        aliases[label].append((k, role))
    by_battle = defaultdict(Counter)
    unknown, sizes = Counter(), Counter()
    for tr in rows(V1 / 'train.jsonl'):
        run, fight, _ = tr['id'].split('/')
        counts = by_battle[f'{run}/{fight}']
        for i in tr['supervise']:
            msg = tr['messages'][i]
            if not msg.get('tool_calls') or msg['tool_calls'][0]['function']['name'] != '出牌':
                continue
            n = tr['cards'][(i - 2) // 2]
            response = tr['messages'][i + 1]['content']
            labels = PLAY.findall(response.split('\n停在:', 1)[0].split('\n敌方行动:', 1)[0])
            sizes['declared'] += n
            if len(labels) != n:
                sizes['mismatch_calls'] += 1
                # 无法保证正则命中的是实际出牌，整次调用排除并记录。
                sizes['discarded_plays'] += n
                continue
            for label in labels:
                opts = aliases[label]
                if len(opts) > 1:
                    opts = [x for x in opts if x[1] == tr['character'].lower()]
                if len(opts) != 1:
                    unknown[label] += 1
                    continue
                counts[opts[0][0]] += 1
    return by_battle, unknown, sizes


def aggregations(battles):
    groups = defaultdict(lambda: defaultdict(Counter))
    for v in battles:
        role = v['character'].lower()
        for key, vals in v.items():
            if key == 'character':
                continue
            if key == 'cards':
                vals = [card_key(k) for k in vals]
            counts = Counter(vals) if isinstance(vals, list) else vals
            groups[key]['incidence'].update(counts.keys())
            groups[key]['occurrences'].update(counts)
            groups[key][f'role:{role}'].update(counts)
    return groups


def main(root):
    dest = root / 'coverage'
    dest.mkdir(exist_ok=True)
    cache = dest / 'entries'
    cache.mkdir(exist_ok=True)
    directories = (RAW / 'raw', RAW / 'raw-route', RAW / 'route-frozen', root / 'supplement')
    paths = {x.stem: x for d in directories for x in sorted(d.glob('*.jsonl')) if x.name != 'progress.jsonl'}
    by_battle, unmapped, sizes = training_plays()
    p = json.loads((root / 'pool.json').read_text())
    pool_keys = {f'{Path(r["source"]).stem}/{r["fight"]}' for r in p['entries']}
    source_keys = set(paths)
    print(f'训练 {len(by_battle)} 个入场；普查 {len(paths)} 份完整轨迹', flush=True)
    inventory, failures = {}, {}
    with ProcessPoolExecutor(16, mp_context=get_context('spawn'), initializer=configure) as pool:
        futures = {pool.submit(scan, (x, cache / f'{name}.json')): name for name, x in paths.items()}
        for n, fut in enumerate(as_completed(futures), 1):
            name = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:  # noqa: BLE001  每批保留完整诊断，不把缺失当成未见。
                failures[name] = type(exc).__name__ + ': ' + str(exc).splitlines()[0]
                continue
            inventory.update({f'{name}/{k}': v for k, v in result['entries'].items()})
            if n % 100 == 0:
                print(f'已扫描 {n}/{len(paths)} 局', flush=True)
    trained = [inventory[k] | {'played': by_battle[k]} for k in sorted(by_battle.keys() & inventory.keys())]
    collected = [v for k, v in inventory.items() if not paths[k.split('/')[0]].is_relative_to(root / 'supplement')]
    panel = [inventory[k] for k in sorted(pool_keys & inventory.keys())]
    store(dest / 'summary.json', {'scopes': {n: {'N': len(v), 'items': aggregations(v)} for n, v in
            [('training', trained), ('collected', collected), ('pool', panel)]}, 'catalog': catalog(),
            'missing_training': sorted(by_battle.keys() - inventory.keys()), 'missing_pool': sorted(pool_keys - inventory.keys()),
            'unmapped_plays': unmapped, 'play_audit': sizes, 'failures': failures, 'source_runs': len(source_keys)})
    print(f'覆盖度汇总：训练 {len(trained)}，原采集 {len(collected)}，入场池 {len(panel)}，失败源 {len(failures)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
