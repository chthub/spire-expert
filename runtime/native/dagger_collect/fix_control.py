"""CPU留出对照与持续补位调度；中间文件固定写本地盘。"""
from __future__ import annotations
from release_config import path as release_path
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / 'fix-rewards'))
RUNTIME = Path(str(release_path('NATIVE_ROOT', 'local/native') / ''))
DATA = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_teacher_v1'))
ROLES = ['DEFECT', 'REGENT', 'SILENT', 'IRONCLAD', 'NECROBINDER']

def jobs():
    source = json.loads((DATA / 'jobs.json').read_text())
    result = []
    for asc in range(11):
        for role in ROLES:
            candidates = [j for j in source if j['character'] == role and j['ascension'] == asc and (int(hashlib.sha256(j['seed'].encode()).hexdigest(), 16) % 20 == 0)]
            result.extend(candidates[:3])
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / 'validation-jobs.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result

def run_validation(job):
    folder = BASE / 'validation' / job['key']
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_mode = '--checkpoints' in sys.argv
    marker = folder / ('checkpoint-comparison-complete.json' if checkpoint_mode else 'complete.json')
    if marker.exists() and json.loads(marker.read_text()).get('compiler_revision', 1) >= (5 if checkpoint_mode else 3):
        return {'key': job['key'], 'cached': True}
    if not checkpoint_mode and marker.exists():
        archive = BASE / 'validation-v1' / job['key']
        archive.mkdir(parents=True, exist_ok=True)
        for name in ['complete.json', 'comparisons.json']:
            if (folder / name).exists():
                import shutil
                shutil.copyfile(folder / name, archive / name)
    path = folder / 'job.json'
    path.write_text(json.dumps(job))
    profile = 'xver' if job['character'] in {'IRONCLAD', 'NECROBINDER'} else 'native'
    environment = os.environ | {'DAGGER_RUNTIME_ROOT': str(RUNTIME), 'DAGGER_REUSABLE_RESET': '1', 'LIVE_PROFILE': profile, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'DAGGER_HOST_DLL': str(RUNTIME / f'out/dagger/host-build/{profile}/release/Sts2Headless.dll')}
    with (folder / 'process.log').open('a') as log:
        process = subprocess.Popen([sys.executable, str(HERE / ('fix_checkpoint_validate.py' if checkpoint_mode else 'fix_validate.py')), str(path)], env=environment, stdout=log, stderr=subprocess.STDOUT)
        (folder / 'process.pid').write_text(str(process.pid))
        code = process.wait()
    return {'key': job['key'], 'exit': code}
if __name__ == '__main__':
    selected = jobs()
    if '--selected' in sys.argv:
        keys = {row['key'] for row in json.loads((BASE / 'validation-selected.json').read_text())}
        selected = [job for job in selected if job['key'] in keys]
    if '--probe' in sys.argv:
        selected = selected[:1]
    with concurrent.futures.ThreadPoolExecutor(max_workers=1 if '--probe' in sys.argv else 20 if '--checkpoints' in sys.argv else 11) as pool:
        for record in pool.map(run_validation, selected):
            print(json.dumps(record), flush=True)
