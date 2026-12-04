"""老师药水审计补测：固定入场、三档整局配对、实际战斗分布。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib import import_module
from pathlib import Path
from statistics import mean, quantiles
from time import monotonic
from typing import Any

from scripts.combat_decision_trace import read_entries
from scripts.teacher_potion_audit import (
    ARMS,
    OUT,
    ROLES,
    config,
    ident,
    mcnemar,
    num,
    paired,
    rows,
    run_key,
    six,
    step,
    tables,
)

NETS = ('base', 'net-hold8', 'net-hold8+w20')
CASE_ARMS = (*ARMS, NETS[-1])
ENTRY = 'A_Ironclad_20_00'
LEVELS = (0, 5, 10)
ROOMS = {'monster': '普通', 'elite': '精英', 'boss': '首领'}
TERMINAL = {'death', 'victory'}
FIRST = ['STRIKE_IRONCLAD', 'STRIKE_IRONCLAD', 'DEFEND_IRONCLAD']


def case(arm, seed):
    s = import_module('sts2_rs')
    row, source = read_entries(release_path('TEACHER_POTION_FOLLOWUP_DATA_COMBAT_PRIOR_ENTRIES_A_IRONCLAD_SEED_20_JSONL', 'data/combat_prior/entries/A/Ironclad/seed-20.jsonl'), [ENTRY])[ENTRY]
    r = row['rm']
    rm = s.RunManager(seed=r['seed'], character=row['character'], ascension_level=r['ascension'],
                      game_version=r['game_version'])
    rm.debug_enter_combat(s.state_from_dict(row['state']), row['room_type'])
    assert list(map(ident, rm.potions())) == ['AMBERGRIS']
    agent = s.MctsCombatAgent(seed=seed, sims=1000, boss_sims=4000)
    first, moves, drinks = [], [], []
    first_turn = True
    for n in range(600):
        if rm.phase() != 'combat' or rm.is_over():
            raw = s.state_to_dict(rm.combat_state())
            assert raw['phase'] in ('Victory', 'Defeat')
            return {'arm': arm, 'seed': seed, 'status': 'ok', 'entry': ENTRY, 'source': source,
                    'binding': s.src_hash(), 'first_cards': first, 'first_exact': first == FIRST,
                    'first_no_potion_exact': first == FIRST and not any(a['first_turn'] for a in drinks),
                    'drinks': drinks, 'actions': moves, 'won': raw['phase'] == 'Victory',
                    'end_hp': raw['player']['hp']}
        cs = rm.combat_state()
        raw = s.state_to_dict(cs)
        belt = list(map(ident, rm.potions()))
        rm, rec = step(agent, rm, arm in ('no-normal', 'boss-only'))
        assert rec is not None
        k = run_key(rec['action'])
        move = {'step': n + 1, 'turn': raw['turn'], 'action': list(k), 'hp': raw['player']['hp']}
        if k[0] == 'play':
            card = raw['deck']['hand'][k[1]]
            name = card['id'] + ('+' if card.get('upgraded') else '')
            if first_turn:
                first.append(name)
            move['card'] = name
        elif k[0] == 'drink':
            drinks.append(move | {'potion': belt[k[1]], 'first_turn': first_turn})
        elif k[0] == 'end_turn':
            first_turn = False
        moves.append(move)
    raise RuntimeError('固定入场补测超过 600 步')


def run_id(r):
    return r['arm'], r['character'], r.get('asc', 10), r['seed']


def historical():
    data = {}
    for name, asc in [('matrix', 10), ('matrix-retry', 10), ('net-hold8', 10), ('a0', 0), ('a0-retry', 0)]:
        for r in rows(OUT / f'{name}.jsonl'):
            if r['status'] in TERMINAL:
                r = r | {'asc': r.get('asc', asc), 'source': name}
                data[run_id(r)] = r
    return data


def replay_data(names):
    data = historical()
    for name in names:
        p = OUT / f'{name}.jsonl'
        if p.exists():
            for r in rows(p):
                if r['status'] in TERMINAL:
                    data.setdefault(run_id(r), r | {'source': name})
    return data


def replication_keys():
    return [(a, c, d, seed) for seed in range(40) for d in LEVELS for c in ROLES for a in NETS]


def valid_uses(r):
    return sum(len(f['uses']) for f in r['fights']) == r['potions'].get('used', 0)


def launch_job(mode, job, timeout):
    if mode == 'cases':
        arm, seed = job
        role = 'Ironclad'
        payload = job
        command = [sys.executable, '-m', 'scripts.teacher_potion_followup', 'case-worker']
        key = {'arm': arm, 'seed': seed}
    else:
        arm, role, asc, seed = job
        payload = (arm, role, seed, False, asc)
        command = [sys.executable, '-m', 'scripts.teacher_potion_audit', 'worker']
        key = {'arm': arm, 'character': role, 'asc': asc, 'seed': seed}
    try:
        result = subprocess.run(command, input=json.dumps(payload), env=config(arm, role),
                                capture_output=True, text=True, timeout=timeout, check=False)
        if result.returncode == 0:
            return json.loads(result.stdout)
        error = result.stderr[-3000:]
    except subprocess.TimeoutExpired:
        error = f'超过 {timeout:g} 秒'
    return key | {'status': 'error', 'error': error}


def cpu_snapshot():
    with Path('/proc/stat').open() as f:
        values = list(map(int, f.readline().split()[1:9]))
    return sum(values), values[3]


def free_cpus(before, after, ncpu):
    work = after[0] - before[0]
    return ncpu * (after[1] - before[1]) / work if work > 0 else 0.0


def batch(args):
    # 原审计生成的文件仍在使用；只在缺失时重建相同配置。
    if not (OUT / 'hold-Ironclad.json').exists():
        tables()
    data = replay_data(args.include)
    if args.mode == 'cases':
        jobs = [(a, s) for a in CASE_ARMS for s in range(20)]
    elif args.mode == 'replicate':
        jobs = [k for k in replication_keys() if k not in data and args.first <= k[3] <= args.last]
    else:
        jobs = [k for k, r in data.items() if r['source'] not in args.include and k[2] == 10 and not valid_uses(r)]
    random.Random(153).shuffle(jobs)
    with (OUT / f'{args.name}.jsonl').open('x', buffering=1) as f, ThreadPoolExecutor(args.workers) as pool:
        pending = set()
        i = j = 0
        target = min(8, args.workers) if args.adaptive else args.workers
        previous = cpu_snapshot()
        seen = monotonic()
        ncpu = os.cpu_count() or 1
        print(f'待运行 {len(jobs)} 条，初始 {target}、最多 {args.workers} 个工作进程', flush=True)
        while pending or j < len(jobs):
            while j < len(jobs) and len(pending) < target:
                pending.add(pool.submit(launch_job, args.mode, jobs[j], args.timeout))
                j += 1
            done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                i += 1
                r = future.result()
                f.write(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n')
                if i % 10 == 0 or i == len(jobs) or r['status'] == 'error':
                    print(i, len(jobs), r['arm'], r['seed'], r['status'], r.get('error', ''), flush=True)
            if args.adaptive and monotonic() - seen >= 20:
                current = cpu_snapshot()
                idle = free_cpus(previous, current, ncpu)
                previous, seen = current, monotonic()
                old = target
                if idle >= 14:
                    target = min(args.workers, target + min(8, int(idle) - 10))
                elif idle < 5:
                    target = max(min(8, args.workers), target - 4)
                if old != target:
                    print(f'主机空闲约 {idle:.1f} 核；并发上限 {old} → {target}', flush=True)


def pct7(values):
    if not values:
        return []
    q = quantiles(values, n=20, method='inclusive') if len(values) > 1 else values * 19
    return [min(values), *(q[i - 1] for i in (2, 5, 10, 15, 18)), max(values)]


def combat_stats(runs):
    result = {}
    for room in ROOMS:
        fights = [(f, valid) for r in runs for valid in [valid_uses(r)] for f in r['fights'] if f['room'] == room]
        damage = [f['entry_hp'] - max(0, f['hp']) for f, _ in fights]
        pots = [len(f['uses']) for f, valid in fights if valid]
        result[room] = {'fights': len(fights), 'loss': pct7(damage), 'mean_loss': mean(damage) if damage else None,
                        'dead': sum(f['dead'] for f, _ in fights), 'zero_loss': damage.count(0),
                        'net_heal': sum(x < 0 for x in damage), 'potion_fights': len(pots),
                        'potion_distribution': pct7(pots), 'potion_total': sum(pots),
                        'no_use': pots.count(0), 'mean_potions': mean(pots) if pots else None}
    return result


def fight_table(stats, intro):
    lines = [intro, '净战损＝入场 HP−终战 HP，净回复为负，阵亡终战 HP=0。',
             '各臂到达战斗不同；药水分母只计逐场记录齐全的对局。', '',
             '| 臂 | 房型 | 场数 | 净战损最小／P10／P25／中位／P75／P90／最大 | 阵亡 | 零战损 | 用药覆盖 | 瓶/场 | 用药数七数 |',
             '|---|---|---:|---|---:|---:|---:|---:|---|']
    for arm, cells in stats.items():
        for room, z in cells.items():
            rate = f"{z['mean_potions']:.3f}" if z['potion_fights'] else '—'
            lines.append(f"| {arm} | {ROOMS[room]} | {z['fights']} | {num(z['loss'])} | {z['dead']} | {z['zero_loss']} | "
                         f"{z['potion_fights']}/{z['fights']} | {rate} | {num(z['potion_distribution'])} |")
    return '\n'.join(lines) + '\n'


def course_compare(data, arm, levels, first, last, roles=ROLES) -> dict[str, Any]:
    keys = [(c, d, s) for c in roles for d in levels for s in range(first, last + 1)]
    shared = [(data['base', *k], data[arm, *k]) for k in keys if ('base', *k) in data and (arm, *k) in data]
    up = sum(not b['won'] and r['won'] for b, r in shared)
    down = sum(b['won'] and not r['won'] for b, r in shared)
    return {'target': len(keys), 'pairs': len(shared), 'wins': [sum(b['won'] for b, _ in shared), sum(r['won'] for _, r in shared)],
            'flip': [up, down], 'p': mcnemar(up, down) if shared else None,
            'base_floors': six([b['floor'] for b, _ in shared]), 'floors': six([r['floor'] for _, r in shared]),
            'paired_floors': paired([r['floor'] - b['floor'] for b, r in shared])}


def summaries(names):
    archive = historical()
    data = replay_data(names)
    repairs = {run_id(r): r for name in names if name.startswith('repair-uses')
               and (OUT / f'{name}.jsonl').exists() for r in rows(OUT / f'{name}.jsonl') if r['status'] in TERMINAL}
    # 补跑可能随引擎变动；核对有效整局及逐战端点后，从补跑补入药水记录。
    patched = dict(archive)
    mismatch = []
    for k, old in archive.items():
        if valid_uses(old) or k not in repairs or not valid_uses(repairs[k]):
            continue
        new = repairs[k]

        def endpoint(r):
            return [(f['floor'], f['room'], f['encounter'], f['entry_hp'], f['hp'], f['dead']) for f in r['fights']]

        if (old['floor'], old['won'], old['potions'].get('used', 0), endpoint(old)) == (
            new['floor'], new['won'], new['potions'].get('used', 0), endpoint(new)
        ):
            patched[k] = new
        else:
            mismatch.append(k)
    stats = {}
    for a in ARMS:
        selected = [r for k, r in patched.items() if k[0] == a and k[2] == 10]
        stats[a] = combat_stats(selected)
    (OUT / 'fight-distributions.md').write_text(fight_table(stats, '进阶 10 原 12 臂，每臂 300 局。'))
    repaired = sum(not valid_uses(archive[k]) and valid_uses(r) for k, r in patched.items())
    pending = [k for k, r in patched.items() if k[2] == 10 and not valid_uses(r)]
    (OUT / 'fight-distributions.json').write_text(json.dumps({'arms': stats, 'repaired_runs': repaired,
                                                              'still_missing': pending, 'rerun_mismatch': mismatch}, indent=2) + '\n')
    rep_tables = []
    for level in LEVELS:
        common = [(c, level, s) for c in ROLES for s in range(40) if all((a, c, level, s) in data for a in NETS)]
        dist = {a: combat_stats([patched.get((a, *k), data[a, *k]) for k in common]) for a in NETS}
        rep_tables.append(fight_table(dist, f'### 进阶 {level}：种子 0–39，三臂共同完成的 {len(common)}/200 键'))
    (OUT / 'replication-fights.md').write_text('\n'.join(rep_tables))
    lines = ['仅使用共同完成的角色×进阶×种子。同档解读绝对层数，跨档解读配对层数差。',
             '进阶 10 复用原矩阵中 0–39 的基线和 net-hold8，每个键只计一次。',
             '同一角色种子跨进阶复用；总体 McNemar 栏为按局配对，须结合逐进阶行解读。',
            '不足预定对数的行仅用于监控，不据先结束的对局判断策略胜率。', '',
             '| 种子 | 进阶 | 臂 | 对数 | 胜局 | 负转胜／胜转负 | McNemar p | 基线层数六数 | 本臂层数六数 | 配对差 ± SE |',
             '|---|---|---|---:|---:|---:|---:|---|---|---|']
    comparisons = []
    by_role = []
    for first, last in ((0, 19), (20, 39), (0, 39)):
        for levels in [(d,) for d in LEVELS] + [LEVELS]:
            for a in NETS[1:]:
                z = course_compare(data, a, levels, first, last)
                comparisons.append({'seeds': [first, last], 'ascensions': levels, 'arm': a, **z})
                for role in ROLES:
                    by_role.append({'seeds': [first, last], 'ascensions': levels, 'arm': a, 'character': role,
                                    **course_compare(data, a, levels, first, last, (role,))})
                p = f"{z['p']:.5g}" if z['p'] is not None else '—'
                diff = z['paired_floors']
                d = f'{diff[0]:+.2f} ± {diff[1]:.2f}' if len(diff) == 2 and diff[1] is not None else '—'
                lines.append(f"| {first}–{last} | {'/'.join(map(str, levels))} | {a} | {z['pairs']}/{z['target']} | "
                             f"{z['wins'][0]}→{z['wins'][1]} | {z['flip'][0]}／{z['flip'][1]} | {p} | {num(z['base_floors'])} | "
                             f"{num(z['floors'])} | {d} |")
    (OUT / 'replication-runs.md').write_text('\n'.join(lines) + '\n')
    coverage = [sum(k in data for k in replication_keys() if k[0] == a) for a in NETS]
    (OUT / 'replication-summary.json').write_text(json.dumps({'coverage': dict(zip(NETS, coverage, strict=True)),
                                                             'comparisons': comparisons, 'by_role': by_role}, indent=2) + '\n')


def case_summary(name):
    data = defaultdict(dict)
    for r in rows(OUT / f'{name}.jsonl'):
        if r['status'] == 'ok':
            data[r['arm']][r['seed']] = r
    text = ['固定入场视图；搜索种子 0–19。第一回合截止于第一次结束回合，额外回合不算第一回合。',
            '', '| 臂 | 有效 | 全场喝龙涎香 | 首动作喝 | 第一回合牌序恰为打击、打击、防御 | 同牌序且首回合不喝 |',
            '|---|---:|---:|---:|---:|---:|']
    for a in CASE_ARMS:
        xs = data[a].values()
        n = sum(any(p['potion'] == 'AMBERGRIS' for p in x['drinks']) for x in xs)
        first_drink = sum(x['actions'][0]['action'][0] == 'drink' for x in xs)
        text.append(f"| {a} | {len(xs)}/20 | {n} | {first_drink} | {sum(x['first_exact'] for x in xs)} | "
                    f"{sum(x['first_no_potion_exact'] for x in xs)} |")
    (OUT / 'fixed-case.md').write_text('\n'.join(text) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('cases', 'case-worker', 'case-summary', 'replicate', 'repair-uses', 'summary'))
    p.add_argument('--name', default='followup')
    p.add_argument('--include', nargs='*', default=[])
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--adaptive', action='store_true', help='按整机空闲率增加并发，忙时不补满队列')
    p.add_argument('--timeout', type=int, default=10000)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--last', type=int, default=39)
    args = p.parse_args()
    if args.mode == 'case-worker':
        print(json.dumps(case(*json.load(sys.stdin)), ensure_ascii=False))
    elif args.mode == 'case-summary':
        case_summary(args.name)
    elif args.mode == 'summary':
        summaries(args.include)
    else:
        assert 1 <= args.workers <= 110
        batch(args)


if __name__ == '__main__':
    main()
