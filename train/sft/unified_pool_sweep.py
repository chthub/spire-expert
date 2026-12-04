"""持续补位的整局工作池：20局核对，按进程实测上限逐档测吞吐。"""
from release_config import path as release_path
import collections
import json
import math
import multiprocessing as mp
import os
import queue
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any
from train.sft.unified_parallel_eval import ROOT, compare, dump, profile_worker, smoke_jobs, subtree
OUT = ROOT / 'pool-sweep'

def resource_cap(replicas, process_limit, base_processes, per_game=2, reserve=2):
    return min(replicas * 32, max(0, (process_limit - reserve - base_processes) // per_game))

def grades(cap):
    return sorted({32, cap} | {n for n in (48, 64, 96, 128, 192, 256) if 32 < n <= cap}) if cap >= 32 else []

def matched_jobs(jobs, each=8):
    cells = collections.defaultdict(list)
    for i, j in enumerate(jobs):
        cells[j['character'], j['ascension']].append((i, j))
    return [cells[k][n] for n in range(each) for k in sorted(cells)]

def telemetry(endpoints):
    row: dict[str, Any] = {'time': time.time()}
    own = subtree(os.getpid())
    row['processes'] = len(own) + 2
    commands = collections.Counter()
    ticks = collections.Counter()
    by_pid = {}
    for pid in own:
        try:
            comm = Path(f'/proc/{pid}/comm').read_text().strip()
            fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
            value = int(fields[11]) + int(fields[12])
            commands[comm] += 1
            ticks[comm] += value
            by_pid[str(pid)] = {'comm': comm, 'ticks': value}
        except (FileNotFoundError, ProcessLookupError):
            pass
    row['commands'] = dict(commands)
    row['cpu_ticks'] = dict(ticks)
    row['cpu_by_pid'] = by_pid
    try:
        row['gpus'] = [[int(v.strip()) for v in x.split(',')] for x in subprocess.check_output(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader,nounits'], text=True).splitlines()]
    except subprocess.SubprocessError as e:
        row['gpu_error'] = str(e)
    row['requests'] = []
    for endpoint in endpoints:
        try:
            request = urllib.request.Request(endpoint.removesuffix('/v1') + '/metrics', headers={'Authorization': 'Bearer ' + (ROOT / 'live/service/key').read_text().strip()})
            with urllib.request.urlopen(request, timeout=1) as response:
                text = response.read().decode()
            values = {}
            for line in text.splitlines():
                if line.startswith(('vllm:num_requests_running{', 'vllm:num_requests_waiting{')):
                    name = line.split('{', 1)[0]
                    values[name] = values.get(name, 0) + float(line.rsplit(' ', 1)[1])
            row['requests'].append(values)
        except (OSError, ValueError) as e:
            row['requests'].append({'error': str(e)})
    return row

def batch(name, items, endpoints, concurrency, process_limit):
    target = OUT / name
    target.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')
    limit = ctx.BoundedSemaphore(concurrency)
    activity = ctx.Array('i', [0, 0])
    results = ctx.Queue()
    grouped = collections.defaultdict(list)
    for item in items:
        grouped[item[1]['profile']].append(item)
    workers = [ctx.Process(target=profile_worker, args=(p, g, endpoints, target, limit, activity, results, concurrency)) for p, g in grouped.items()]
    started = time.time()
    done = []
    peak = 0
    last = 0
    samples = []
    for worker in workers:
        worker.start()
    try:
        with (target / 'telemetry.jsonl').open('w', buffering=1) as log:
            while len(done) < len(items):
                if time.monotonic() - last >= 5:
                    row = telemetry(endpoints)
                    row['active'] = activity[0]
                    row['completed'] = len(done)
                    samples.append(row)
                    log.write(json.dumps(row) + '\n')
                    last = time.monotonic()
                    peak = max(peak, row['processes'])
                    if row['processes'] > process_limit - 2:
                        raise RuntimeError(f'预留旁路2进程后超预算：{row['processes']}/{process_limit}')
                try:
                    r = results.get(timeout=1)
                except queue.Empty:
                    if any((w.exitcode not in (None, 0) for w in workers)):
                        raise RuntimeError('profile失败')
                    continue
                if 'error' in r:
                    raise RuntimeError(r['error'])
                done.append(r)
                print(name, len(done), '/', len(items), r['key'], flush=True)
            for worker in workers:
                worker.join()
                if worker.exitcode:
                    raise RuntimeError('profile退出异常')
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
    seconds = time.time() - started
    record = {'jobs': len(items), 'concurrency': concurrency, 'actual_peak': activity[1], 'process_peak': peak, 'process_limit': process_limit, 'replicas': len(endpoints), 'started': started, 'finished': time.time(), 'seconds': seconds, 'games_per_hour': len(items) * 3600 / seconds, 'wins': sum((r['win'] for r in done))}
    dump(target / 'timing.json', record)
    return (record, samples)

def available_processes():
    proof = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / 'collection-complete.json'))
    if proof.exists():
        data = json.loads(proof.read_text())
        if data.get('games') == 2000 and data.get('all_three_passed') == data.get('checked') and (data.get('checked', 0) > 0):
            return (110, {'collection_complete': str(proof), 'games': data['games'], 'all_three_passed': data['all_three_passed']})
    load = os.getloadavg()[0]
    return (max(1, math.floor(len(os.sched_getaffinity(0)) - load)), {'nproc': len(os.sched_getaffinity(0)), 'load1': load})

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'done.json').exists():
        print('分档测试已完成，保留原计时。')
        return
    os.environ['STS2_UNIFIED_ROOT'] = str(ROOT)
    process_limit, proof = available_processes()
    dump(OUT / 'resources.json', {'process_limit': process_limit, 'proof': proof, 'nproc': len(os.sched_getaffinity(0)), 'load': os.getloadavg(), 'per_game_processes': 2, 'per_game_measurement': '上一轮32个dotnet、40个bwrap（其中8个属4推理副本），独占宿主每局2进程；本轮telemetry再次核验', 'reserved_side_processes': 2})
    from train.sft import unified_eval as base
    from train.sft import unified_gpu
    cards = [0, 1, 2, 3]
    while not unified_gpu.idle(cards, unified_gpu.snapshot(), unified_gpu.applications()):
        time.sleep(30)
    base.wait_for_gpus = lambda: cards
    process = base.service(Path((ROOT / 'final-adapter.path').read_text().strip()), 'pool-sweep')
    try:
        endpoints = list(base.ENDPOINTS)
        jobs = json.loads((ROOT / 'live-jobs.json').read_text())
        selected = smoke_jobs(jobs)
        _smoke, samples = batch('smoke20', selected, endpoints, 20, process_limit)
        result = compare(selected, OUT / 'smoke20')
        print('smoke', json.dumps(result, ensure_ascii=False), flush=True)
        if result['different_wins'] > 2:
            raise RuntimeError('20局胜负差异超过2局，先查原因，不开分档')
        full = [r for r in samples if r['commands'].get('dotnet', 0) == 20]
        if not full:
            raise RuntimeError('未测到20个完整宿主的进程开销')
        overhead = max((r['processes'] - 40 for r in full))
        budget = resource_cap(len(endpoints), process_limit, overhead)
        schedule = grades(budget)
        dump(OUT / 'schedule.json', {'cpu_base_processes': overhead, 'per_game_processes': 2, 'inference_request_slots': len(endpoints) * 32, 'max_safe_games': budget, 'grades': schedule, 'process_limit': process_limit, 'matched_jobs': 120, 'stop_rule': '本档每小时完成数不高于前档则停止，选择已测最高吞吐档；资源硬上限先到则停，不声称已测到吞吐平台'})
        if not schedule:
            raise RuntimeError('资源不足32局')
        records = []
        best = None
        for n in schedule:
            record, _ = batch(f'c{n:03d}', matched_jobs(jobs), endpoints, n, process_limit)
            records.append(record)
            dump(OUT / 'progress.json', records)
            if best is not None and record['games_per_hour'] <= best['games_per_hour']:
                break
            best = record
        if best is None:
            raise RuntimeError('没有有效分档结果')
        final, _ = batch('full600', list(enumerate(jobs)), endpoints, best['concurrency'], process_limit)
        compare(list(enumerate(jobs)), OUT / 'full600')
        dump(OUT / 'done.json', {'status': 'complete', 'best': best, 'stages': records, 'final600': final, 'process_limit': process_limit, 'cap': budget})
    finally:
        base.stop_service(process)
if __name__ == '__main__':
    main()
