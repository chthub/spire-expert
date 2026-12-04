"""新训练种子、20局冒烟与五工作进程正式采集，单局完成可重入。"""
from release_config import path as release_path
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
HERE = Path(__file__).resolve().parent
RUNTIME = release_path('NATIVE_ROOT', 'local/native')
ROLES = ['DEFECT', 'REGENT', 'SILENT', 'IRONCLAD', 'NECROBINDER']

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)

def jobs():
    path = BASE / 'jobs.json'
    if path.exists():
        return json.loads(path.read_text())
    excluded = set(json.loads(Path(str(release_path('DATA_ROOT', 'data') / 'strategic_teacher_v1/exclusions.json')).read_text())['excluded_seeds'])
    with Path(str(release_path('DATA_ROOT', 'data') / 'strategic_teacher_v1/training-rooms.jsonl')).open() as stream:
        for line in stream:
            row = json.loads(line)
            import re
            excluded.update(re.findall('R\\d+_\\d+', json.dumps(row)))
    for p in (RUNTIME / 'out/dagger').rglob('jobs/*.json'):
        excluded.add(json.loads(p.read_text())['seed'])
    all_jobs = []
    for role_index, role in enumerate(ROLES):
        n = 2000000
        for asc, count in enumerate([27, 27, 27, 27, 27, 27, 26, 53, 53, 53, 53]):
            for _ in range(count):
                while True:
                    seed = f'R{800 + role_index}_{n}'
                    n += 1
                    if seed not in excluded and int(hashlib.sha256(seed.encode()).hexdigest(), 16) % 20:
                        break
                all_jobs.append({'key': f'v2-{role}-A{asc:02d}-{seed}', 'character': role, 'ascension': asc, 'seed': seed})
    smoke = []
    for asc in [0, 5, 7, 10]:
        for role in ROLES:
            smoke.append(next((j for j in all_jobs if j['character'] == role and j['ascension'] == asc and (j not in smoke))))
    ordered = smoke + [j for j in all_jobs if j not in smoke]
    write(path, ordered)
    return ordered

def run(item):
    i, job = item
    folder = BASE / 'runs' / job['key']
    if (folder / 'result.json').exists():
        return {'key': job['key'], 'cached': True}
    folder.mkdir(parents=True, exist_ok=True)
    path = BASE / 'jobs' / (job['key'] + '.json')
    write(path, job)
    profile = 'xver' if job['character'] in ['IRONCLAD', 'NECROBINDER'] else 'native'
    env = os.environ | {'DAGGER_RUNTIME_ROOT': str(RUNTIME), 'DAGGER_REUSABLE_RESET': '1', 'LIVE_PROFILE': profile, 'DAGGER_HOST_DLL': str(RUNTIME / f'out/dagger/host-build/{profile}/release/Sts2Headless.dll'), 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'DAGGER_KEY_FILE': str(BASE / 'key')}
    with (folder / 'process.log').open('a') as log:
        p = subprocess.Popen([sys.executable, str(HERE / 'collect.py'), str(path), str(BASE / 'runs'), f'http://127.0.0.1:{18984 + i % 2}/v1'], env=env, stdout=log, stderr=subprocess.STDOUT)
        write(folder / 'process.json', {'pid': p.pid})
        code = p.wait()
    record = {'key': job['key'], 'exit': code}
    write(folder / 'exit.json', record)
    return record
if __name__ == '__main__':
    mode = sys.argv[1]
    selected = jobs()[:20] if mode == 'smoke' else jobs()
    start = time.time()
    records = []
    known_path = BASE / 'known-failures.json'
    known = set(json.loads(known_path.read_text())) if known_path.exists() else set()
    categories = {}
    paused = False
    tasks = iter(enumerate(selected))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        pending = {pool.submit(run, next(tasks)) for _ in range(min(6, len(selected)))}
        while pending:
            completed, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in completed:
                record = future.result()
                records.append(record)
                if record.get('exit', 0):
                    failure = BASE / 'runs' / record['key'] / 'failure.json'
                    category = json.loads(failure.read_text()).get('error', '执行异常') if failure.exists() else '执行异常'
                    record['failure_category'] = category
                    categories[category] = categories.get(category, 0) + 1
                    if category not in known and categories[category] / len(records) > 0.02:
                        paused = True
                        write(BASE / f'{mode}-paused.json', {'new_category': category, 'count': categories[category], 'completed': len(records)})
                write(BASE / f'{mode}-progress.json', {'records': records, 'seconds': time.time() - start})
                print(json.dumps(record), flush=True)
                if not paused:
                    task = next(tasks, None)
                    if task is not None:
                        pending.add(pool.submit(run, task))
    if not paused:
        write(BASE / f'{mode}-complete.json', {'records': records, 'seconds': time.time() - start})
