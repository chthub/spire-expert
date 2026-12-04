"""同一末步权重的32局并发补测；20局先核对，保留原8并发结果。"""
from release_config import path as release_path
import collections
import importlib
import json
import multiprocessing as mp
import os
import queue
import signal
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TypedDict
ROOT = Path(str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2-unfiltered'))
OUT = ROOT / 'parallel-eval'
LIVE = OUT / 'live'
REPO = Path(__file__).resolve().parents[2]

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def process_budget(replicas=4, concurrency=32):
    return replicas * 6 + concurrency * 2 + 7

def smoke_jobs(jobs):
    cells = collections.defaultdict(list)
    for i, j in enumerate(jobs):
        cells[j['character'], j['ascension']].append((i, j))
    chosen = [group[0] for _, group in sorted(cells.items())]
    chosen += [group[1] for (_, a), group in sorted(cells.items()) if a == 0]
    assert len(chosen) == 20
    return chosen

def subtree(root):
    rows = [x.split(None, 2) for x in subprocess.check_output(['ps', '-eo', 'pid=,ppid=,comm='], text=True).splitlines()]
    own = {root}
    while True:
        more = own | {int(p) for p, pp, c in rows if int(pp) in own}
        if more == own:
            return own
        own = more

def profile_worker(profile, items, endpoints, target, limit, activity, results, worker_threads=32):
    os.environ.update(LIVE_PROFILE=profile, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    mirror = release_path('NATIVE_MIRROR_MAP', 'local/native-runtime-cache/mapping.json')
    if mirror.is_file():
        os.environ.setdefault('AD_JSON_LOCAL_MIRROR', str(mirror))
    os.chdir(LIVE)
    log = (target / f'profile-{profile}.log').open('a', buffering=1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    sys.path.insert(0, str(LIVE / 'ours'))
    try:
        live_game = importlib.import_module('live_game')
        live_env = importlib.import_module('live_env')
        import torch
        torch.set_num_interop_threads(1)
        networks = {role: live_env.load_network(role) for role in sorted({j['character'] for _, j in items})}
        live_env.__dict__['load_network'] = lambda role: networks[role]

        def one(item):
            i, job = item
            with limit:
                directory = target / 'games' / job['key']
                args = ['--job', json.dumps(job), '--policy', 'llm', '--out', str(directory), '--endpoint', endpoints[i % len(endpoints)], '--model', 'mixed27b', '--key-file', str(ROOT / 'live/service/key'), '--room-requests', '20', '--combat', 'alphadefect']
                with activity.get_lock():
                    activity[0] += 1
                    activity[1] = max(activity[0], activity[1])
                try:
                    live_game.main(args)
                    result = json.loads((directory / 'result.json').read_text())
                    if not result['complete']:
                        raise ValueError('对局未完成')
                    return {'key': job['key'], 'complete': True, 'win': result['win']}
                finally:
                    with activity.get_lock():
                        activity[0] -= 1
        with ThreadPoolExecutor(max_workers=worker_threads) as pool:
            for future in as_completed([pool.submit(one, x) for x in items]):
                results.put(future.result())
    except BaseException:
        results.put({'error': traceback.format_exc(), 'profile': profile})
        raise

def batch(name, items, endpoints):
    target = OUT / name
    target.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')
    limit = ctx.BoundedSemaphore(32)
    activity = ctx.Array('i', [0, 0])
    results = ctx.Queue()
    grouped = collections.defaultdict(list)
    for item in items:
        grouped[item[1]['profile']].append(item)
    workers = [ctx.Process(target=profile_worker, args=(p, g, endpoints, target, limit, activity, results)) for p, g in grouped.items()]
    started = time.time()
    peak = 0
    done = []
    for worker in workers:
        worker.start()
    try:
        while len(done) < len(items):
            count = len(subtree(os.getpid())) + 2
            peak = max(peak, count)
            if count > 96:
                raise RuntimeError(f'自身进程数超过96：{count}')
            try:
                row = results.get(timeout=2)
            except queue.Empty:
                if any((w.exitcode not in (None, 0) for w in workers)):
                    raise RuntimeError('profile工作进程失败')
                continue
            if 'error' in row:
                raise RuntimeError(row['error'])
            done.append(row)
            print(name, len(done), '/', len(items), row['key'], flush=True)
        for worker in workers:
            worker.join()
            if worker.exitcode:
                raise RuntimeError('profile工作进程退出异常')
    finally:
        for worker in workers:
            if worker.is_alive() and worker.pid is not None:
                for pid in sorted(subtree(worker.pid), reverse=True):
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                worker.join(timeout=30)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
    record = {'jobs': len(items), 'concurrency': 32, 'replicas': len(endpoints), 'process_peak': peak, 'actual_game_peak': activity[1], 'started': started, 'finished': time.time(), 'wall_seconds': time.time() - started, 'wins': sum((r['win'] for r in done))}
    dump(target / 'timing.json', record)
    return record

class Comparison(TypedDict):
    n: int
    different_results: int
    different_wins: int
    different_win_or_floor: int
    cases: list[dict[str, Any]]

def compare(items, target) -> Comparison:
    differences = []
    for _, j in items:
        old = json.loads((ROOT / 'eval/final/live' / j['key'] / 'result.json').read_text())
        new = json.loads((target / 'games' / j['key'] / 'result.json').read_text())
        fields = ['win', 'floor', 'terminal', 'stop_reason', 'stuck']
        changed = [f for f in fields if old[f] != new[f]]
        state_changed = old['terminal_state'] != new['terminal_state']
        if changed or state_changed:
            differences.append({'key': j['key'], 'fields': changed, 'terminal_state_changed': state_changed, 'old_win': old['win'], 'new_win': new['win']})
    result: Comparison = {'n': len(items), 'different_results': len(differences), 'different_wins': sum(('win' in d['fields'] for d in differences)), 'different_win_or_floor': sum((bool(set(d['fields']) & {'win', 'floor'}) for d in differences)), 'cases': differences}
    dump(target / 'comparison.json', result)
    return result

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'done.json').exists():
        print('并发补测已完成，复用原计时与结果，不重复请求或覆盖墙钟。', flush=True)
        return
    os.environ['STS2_UNIFIED_ROOT'] = str(ROOT)
    assert process_budget() <= 96
    jobs = json.loads((ROOT / 'live-jobs.json').read_text())
    dump(OUT / 'protocol.json', {'concurrency': 32, 'replicas': 4, 'estimated_max_processes': process_budget(), 'smoke_n': 20, 'smoke_max_different_wins': 2, 'comparison_fields': ['win', 'floor', 'terminal', 'stop_reason', 'stuck', 'terminal_state'], 'weights_unchanged': True, 'teacher_unchanged': True, 'runtime_changes': ['live_game.main accepts argv', 'profile-local networks preloaded read-only; interop threads set once'], 'original_results': str(ROOT / 'eval/final/live')})
    from train.sft import unified_eval as base
    from train.sft import unified_gpu
    cards = [0, 1, 2, 3]
    while not unified_gpu.idle(cards, unified_gpu.snapshot(), unified_gpu.applications()):
        time.sleep(30)
    base.wait_for_gpus = lambda: cards
    adapter = Path((ROOT / 'final-adapter.path').read_text().strip())
    process = base.service(adapter, 'parallel-supplement')
    try:
        endpoints = list(base.ENDPOINTS)
        selected = smoke_jobs(jobs)
        dump(OUT / 'smoke-jobs.json', [j for _, j in selected])
        if not (OUT / 'smoke20/timing.json').exists():
            batch('smoke20', selected, endpoints)
        result = compare(selected, OUT / 'smoke20')
        print('smoke_comparison', json.dumps(result, ensure_ascii=False), flush=True)
        if result['different_wins'] > 2:
            raise ValueError('20局胜负差异超过2局，暂停全量并排查')
        batch('full600', list(enumerate(jobs)), endpoints)
        compare(list(enumerate(jobs)), OUT / 'full600')
        dump(OUT / 'done.json', {'status': 'complete', 'time': time.time()})
    finally:
        base.stop_service(process)
if __name__ == '__main__':
    main()
