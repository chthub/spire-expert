"""CPU重标工作池持续补位；15路起，每半小时按负载与实际吞吐扩容，最多21路。"""
from __future__ import annotations
from release_config import path as release_path
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
FIX = BASE / 'fix-rewards'
RUNTIME = release_path('NATIVE_ROOT', 'local/native')

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def space():
    free = shutil.disk_usage(BASE).free
    old = BASE / 'data/strategic_dagger_v2model-rewards-single-step'
    remote = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model-rewards-single-step'))
    if free < 10 * (1 << 30) and old.exists():
        for name in ['manifest.json', 'training-rooms.jsonl']:
            assert hashlib.sha256((old / name).read_bytes()).digest() == hashlib.sha256((remote / name).read_bytes()).digest()
        shutil.rmtree(old)
        write(FIX / 'disk-cleanup.json', {'removed': str(old), 'mirrored_at': str(remote), 'free_before': free, 'free_after': shutil.disk_usage(BASE).free})

def run(job):
    folder = FIX / 'relabeled' / job['key']
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists() and json.loads((folder / 'complete.json').read_text()).get('compiler_revision', 0) >= 5 and (json.loads((folder / 'complete.json').read_text()).get('context_revision', 0) >= 3):
        return {'key': job['key'], 'cached': True}
    path = folder / 'job.json'
    write(path, job)
    profile = 'xver' if job['character'] in {'IRONCLAD', 'NECROBINDER'} else 'native'
    environment = os.environ | {'DAGGER_RUNTIME_ROOT': str(RUNTIME), 'DAGGER_REUSABLE_RESET': '1', 'LIVE_PROFILE': profile, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'DAGGER_HOST_DLL': str(RUNTIME / f'out/dagger/host-build/{profile}/release/Sts2Headless.dll')}
    with (folder / 'process.log').open('a') as log:
        process = subprocess.Popen([sys.executable, str(HERE / 'fix_relabel.py'), str(path)], env=environment, stdout=log, stderr=subprocess.STDOUT)
        (folder / 'process.pid').write_text(str(process.pid))
        code = process.wait()
    summary = json.loads((folder / 'complete.json').read_text()) if (folder / 'complete.json').exists() else {}
    return {'key': job['key'], 'exit': code, 'points': summary.get('points', 0), 'unknown_errors': summary.get('unknown_errors', {}), 'model_result_text_mismatches': summary.get('model_result_text_mismatches', 0)}
if __name__ == '__main__':
    jobs = json.loads((BASE / 'jobs.json').read_text())
    if '--probe' in sys.argv:
        jobs = jobs[:1]
    if '--probe' not in sys.argv:
        jobs = jobs[1:] + jobs[:1]
    target = 1 if '--probe' in sys.argv else 15
    start = time.time()
    last = start
    last_count = 0
    previous = None
    frozen = False
    records = []
    adjustments = []
    paused = False
    iterator = iter(jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=21) as pool:
        pending = {pool.submit(run, next(iterator)) for _ in range(min(target, len(jobs)))}
        while pending:
            completed, pending = concurrent.futures.wait(pending, timeout=30, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in completed:
                record = future.result()
                records.append(record)
                print(json.dumps(record), flush=True)
                points = sum((r.get('points', 0) for r in records))
                unknown = sum((sum(r.get('unknown_errors', {}).values()) for r in records))
                mismatches = sum((r.get('model_result_text_mismatches', 0) for r in records))
                if record.get('exit', 0) != 0 or (points >= 50 and (unknown / points > 0.02 or mismatches / points > 0.02)):
                    paused = True
                    write(FIX / 'relabel-paused.json', {'points': points, 'unknown_errors': unknown, 'model_result_mismatches': mismatches, 'example_job': record['key']})
            now = time.time()
            if now - last >= 1800:
                rate = (len(records) - last_count) * 3600 / (now - last)
                load = os.getloadavg()[0]
                if not frozen and target < 21 and (load < 100) and (previous is None or rate > previous):
                    target += 1
                elif previous is not None and rate <= previous:
                    frozen = True
                adjustments.append({'time': now, 'completed': len(records), 'games_per_hour': rate, 'load_1m': load, 'workers': target})
                previous = rate
                last = now
                last_count = len(records)
            space()
            while not paused and len(pending) < target:
                job = next(iterator, None)
                if job is None:
                    break
                pending.add(pool.submit(run, job))
            write(FIX / 'relabel-progress.json', {'records': records, 'seconds': now - start, 'workers': target, 'adjustments': adjustments, 'free_gib': shutil.disk_usage(BASE).free / (1 << 30)})
    if paused:
        raise SystemExit(2)
    write(FIX / 'relabel-complete.json', {'records': records, 'seconds': time.time() - start, 'workers': target, 'adjustments': adjustments})
