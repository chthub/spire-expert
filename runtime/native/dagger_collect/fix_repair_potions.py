"""补跑先前整屏推演中喝药的停点：当前调用只编译到真实药水工具边界。"""
from __future__ import annotations
from release_config import path as release_path
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
FIX = BASE / 'fix-rewards'
RUNTIME = release_path('NATIVE_ROOT', 'local/native')

def run(job):
    folder = FIX / 'relabeled' / job['key']
    profile = 'xver' if job['character'] in {'IRONCLAD', 'NECROBINDER'} else 'native'
    environment = os.environ | {'DAGGER_RUNTIME_ROOT': str(RUNTIME), 'DAGGER_REUSABLE_RESET': '1', 'LIVE_PROFILE': profile, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'DAGGER_HOST_DLL': str(RUNTIME / f'out/dagger/host-build/{profile}/release/Sts2Headless.dll')}
    path = folder / 'job.json'
    path.write_text(json.dumps(job))
    with (folder / 'potion-repair.log').open('a') as log:
        process = subprocess.Popen([sys.executable, str(HERE / 'fix_relabel.py'), str(path), '--repair-potions'], env=environment, stdout=log, stderr=subprocess.STDOUT)
        code = process.wait()
    return {'key': job['key'], 'exit': code}
if __name__ == '__main__':
    assert (FIX / 'relabel-complete.json').exists()
    jobs = []
    points = 0
    for job in json.loads((BASE / 'jobs.json').read_text()):
        folder = FIX / 'relabeled' / job['key']
        assert json.loads((folder / 'complete.json').read_text())['compiler_revision'] == 5
        tags = json.loads((folder / 'labels.json').read_text())
        selected = [t for t in tags if t.get('reward_relabelled') and t.get('potion_boundary_revision') != 1 and (any((a.get('choice', [None])[0] == 'potion' for a in t.get('source_actions') or [])) or str(t.get('error', '')).startswith('ValueError:终态含入口奖品不能解释的药水'))]
        if selected:
            jobs.append(job)
            points += len(selected)
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=21) as pool:
        for record in pool.map(run, jobs):
            records.append(record)
            print(json.dumps(record), flush=True)
    assert all((r['exit'] == 0 for r in records))
    (FIX / 'potion-repair-complete.json').write_text(json.dumps({'games': len(jobs), 'points': points, 'records': records}, indent=2))
