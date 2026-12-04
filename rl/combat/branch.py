"""用公开动作前缀保存回合；在独立进程复原和重抽，不导出牌序。"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns

from datagen.combat_tools.collect import rows
from harness.tools import dispatch
from rl.combat.iteration_rollout import enter
from rl.combat.pool import graft, public, seed_of, sha, store, wire
from scripts.combat_decision_trace import configure


def advance(game, row):
    opening = game.board.page.text(game.label(), opening=True)
    start = len(game.ledger)
    response, stop, actions = dispatch(game, *(row.get('call') or ('', None)))
    return {'opening': opening, 'return': response, 'stop': stop, 'applied': actions,
            'ledger': game.ledger[start:], 'outcome': game.outcome()}


def follow(game, suffix):
    trace = []
    for row in suffix:
        if game.terminal:
            break
        trace.append(advance(game, row))
    return trace


def seek(header, prefix):
    game = enter(header)
    for row in prefix:
        advance(game, row)
    return game


def save(job):
    path, trace, t = job
    data = list(rows(trace))
    header = data[0]
    requests = [r for r in data if r['type'] == 'request']
    before = [r for r in requests if r['segment'] < t]
    after = [r for r in requests if r['segment'] >= t]
    game = seek(header, before)
    if game.segment != t or game.terminal or not after:
        raise ValueError('检查点不在活跃回合开场')
    prefix = [{'call': row['call']} for row in before]
    expected_open = public(game)
    if game.board.page.text(game.label(), opening=True) != after[0]['messages'][1]['content']:
        raise ValueError('回合开场和实战不一致')
    start = perf_counter_ns()
    store(path, {'header': header, 'prefix': prefix, 'segment': t, 'public_sha256': sha(expected_open)})
    save_ns = perf_counter_ns() - start
    expected = follow(game, after)
    archived = all(wire(actual[k]) == wire(ref[k]) for actual, ref in zip(expected, after, strict=True)
                   for k in ('return', 'stop', 'applied', 'ledger'))
    if not archived:
        raise ValueError('原始实战回包不一致')
    return {'path': str(path), 'trace': str(trace), 'entry': header['entry']['key'], 'segment': t,
            'suffix': [{'call': row['call']} for row in after], 'expected': expected, 'save_ns': save_ns,
            'save_pid': os.getpid(), 'bytes': path.stat().st_size}


def restore(record):
    path = Path(record['path'])
    if os.getpid() == record['save_pid']:
        raise ValueError('保存和恢复必须在不同进程')
    # 两次恢复单独复原；记录的是同一状态的恢复时间及额外的重抽时间。
    start = perf_counter_ns()
    ckpt = json.loads(path.read_text())
    game = seek(ckpt['header'], ckpt['prefix'])
    restore_ns = perf_counter_ns() - start
    same = (game.segment == ckpt['segment'] and sha(public(game)) == ckpt['public_sha256']
            and wire(follow(game, record['suffix'])) == wire(record['expected']))
    alt = seek(ckpt['header'], ckpt['prefix'])
    original_state = public(alt)
    seed = seed_of('round-belief', ckpt['header']['id'], ckpt['segment'])
    start = perf_counter_ns()
    page = alt.board.page
    graft(alt.rm, alt.row, seed)
    alt.refresh()
    # 公开结算由 harness 的已公开事件递推，不在引擎快照里。
    alt.board.page.hp_lost = page.hp_lost
    alt.board.page.last_moves = page.last_moves.copy()
    alt.board.page.player_start = page.player_start
    resample_ns = perf_counter_ns() - start
    visible_equal = original_state == public(alt)
    next_trace = follow(alt, record['suffix'])
    changed = wire(next_trace) != wire(record['expected'])
    store(path.with_suffix('.comparison.json'), {'same_world_baseline': record['expected'], 'new_world': next_trace})
    return {k: v for k, v in record.items() if k not in ('suffix', 'expected')} | {
        'same_bytes': same, 'visible_equal': visible_equal, 'different_suffix': changed,
        'restore_ns': restore_ns, 'resample_ns': resample_ns, 'restore_pid': os.getpid(), 'new_seed': seed}


def select(root):
    samples = []
    seen = set()
    rng = random.Random(16372)
    paths = sorted((root / 'bench-32' / 'metrics').glob('*.json'))
    rng.shuffle(paths)
    for path in paths:
        row = json.loads(path.read_text())
        entry = row['job']['entry']['key']
        if entry in seen or not row['result']['terminal'] or len(row['per_round']) < 3:
            continue
        t = rng.randint(2, min(len(row['per_round']) - 1, 6))
        samples.append((path.parents[1] / 'traces' / path.with_suffix('.jsonl').name, t))
        seen.add(entry)
        if len(samples) == 20:
            return samples
    return []


def main(root):
    out = root / 'branch'
    out.mkdir(exist_ok=True)
    if (out / 'results.json').exists():
        return
    while not (samples := select(root)):
        time.sleep(10)
    jobs = [(out / f'{i:02d}.json', path, t) for i, (path, t) in enumerate(samples)]
    # 分离两个池，恢复端每次都从冷进程重建，不走父进程内存或上个任务缓存。
    opts = {'mp_context': get_context('spawn'), 'initializer': configure, 'max_tasks_per_child': 1}
    with ProcessPoolExecutor(5, **opts) as pool:
        checkpoints = list(pool.map(save, jobs))
    with ProcessPoolExecutor(5, **opts) as pool:
        results = list(pool.map(restore, checkpoints))
    store(out / 'results.json', results)
    print(f'同世界：{sum(r["same_bytes"] for r in results)}/{len(results)}；'
          f'同页面且后续变化：{sum(r["visible_equal"] and r["different_suffix"] for r in results)}/{len(results)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
