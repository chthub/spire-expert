"""各权重的离线与局内同时评测，已完成请求断点复用。"""
from release_config import path as release_path
import json
import os
import signal
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import ProxyHandler, Request, build_opener
from train.sft.unified_curve_protocol import LOCAL, REPO, dump, load
from train.sft.unified_data import lines
from train.sft.unified_eval import grade
OPENER = build_opener(ProxyHandler({}))

def reuse(ident, source):
    target = LOCAL / ident
    target.mkdir(exist_ok=True)
    selected = {r['id'] for r in lines(LOCAL / 'targets.jsonl')}
    rows = [r for r in lines(source / 'offline.jsonl') if r['id'] in selected]
    if len(rows) != 22988 or any((r.get('error') for r in rows)):
        raise ValueError('缓存离线子集不全')
    with (target / 'offline.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    cases = {r['id'] for r in load(LOCAL / 'combat-100.json')}
    records = [r for r in load(source / 'combat/summary.json') if r['job']['id'] in cases]
    if len(records) != 100:
        raise ValueError('缓存100战斗子集不全')
    dump(target / 'combat/summary.json', records)
    dump(target / 'done.json', {'reuse': str(source), 'offline': len(rows), 'combat': len(records)})

def offline(model, endpoints, abort):
    target = LOCAL / model['id']
    target.mkdir(exist_ok=True)
    path = target / 'offline.jsonl'
    previous = {r['id']: r for r in lines(path)} if path.exists() else {}
    tasks = list(lines(LOCAL / 'targets.jsonl'))
    secret = (LOCAL / 'key').read_text().strip()

    def one(pair):
        index, item = pair
        errors = []
        body = {'model': 'mixed27b', 'messages': item['messages'], 'temperature': 0, 'max_tokens': 768 if item['task'] == 'teacher' else 1024, 'chat_template_kwargs': {'enable_thinking': False}}
        if item['tools']:
            body['tools'] = item['tools']
        for _ in range(3):
            if abort.is_set():
                raise RuntimeError('本波评测已取消')
            started = time.time()
            try:
                request = Request(endpoints[index % len(endpoints)] + '/chat/completions', data=json.dumps(body, ensure_ascii=False).encode(), headers={'Authorization': 'Bearer ' + secret, 'Content-Type': 'application/json'})
                with OPENER.open(request, timeout=180) as response:
                    reply = json.load(response)
                return {'id': item['id'], 'task': item['task'], 'subtype': item['subtype'], 'correct': bool(grade(item, reply)), 'reply': reply, 'started': started, 'ended': time.time(), 'prior_errors': errors, 'checkpoint': model['id']}
            except (OSError, TimeoutError, ValueError, KeyError) as error:
                errors.append(repr(error))
        return {'id': item['id'], 'task': item['task'], 'subtype': item['subtype'], 'correct': False, 'error': errors, 'checkpoint': model['id']}
    pending = [(i, t) for i, t in enumerate(tasks) if t['id'] not in previous or previous[t['id']].get('error')]
    started = time.time()
    with path.open('a') as f, ThreadPoolExecutor(32) as pool:
        futures = [pool.submit(one, pair) for pair in pending]
        for i, future in enumerate(as_completed(futures)):
            row = future.result()
            previous[row['id']] = row
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            f.flush()
            if i % 1000 == 0:
                print(model['id'], 'offline', i, '/', len(pending), flush=True)
    ordered = [previous[t['id']] for t in tasks]
    errors = [r for r in ordered if r.get('error')]
    if errors:
        raise RuntimeError(f'{model['id']}离线接口错误{len(errors)}条，保留后重试')
    temporary = path.with_suffix('.canonical')
    with temporary.open('w') as f:
        for row in ordered:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)
    dump(target / 'offline-time.json', {'started': started, 'ended': time.time(), 'new_requests': len(pending), 'total': len(ordered)})

def combat(model, endpoints, abort):
    target = LOCAL / model['id']
    target.mkdir(exist_ok=True)
    imports = REPO / 'outputs/training-27b/client-deps'
    countdown = str(release_path('RELEASE_ROOT', '') / '_wt/combat-turn-preview/outputs/combat-turn-preview/merge-preview/countdowns/import')
    pythonpath = f'{REPO}:{imports}:{countdown}'
    if LOCAL.name == 'unified-curves-unfiltered':
        pythonpath = f'{REPO}:{countdown}'
    env = os.environ | {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONPATH': pythonpath}
    command = [str(release_path('RELEASE_ROOT', '') / '.venv/bin/python'), '-m', 'train.sft.unified_curve_combat', model['id'], '--endpoints', ','.join(endpoints), '--workers', '16']
    started = time.time()
    with (target / 'combat-worker.log').open('ab') as f:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if abort.is_set():
                    raise RuntimeError('本波评测已取消')
                time.sleep(1)
            if process.returncode:
                raise RuntimeError(f'{model['id']}局内子进程失败，见combat-worker.log')
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=90)
    dump(target / 'combat-time.json', {'started': started, 'ended': time.time()})

def evaluate(model, endpoints, abort):
    started = time.time()
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(offline, model, endpoints, abort), pool.submit(combat, model, endpoints, abort)]
        try:
            for future in as_completed(jobs):
                future.result()
        except BaseException:
            abort.set()
            raise
    rows = list(lines(LOCAL / model['id'] / 'offline.jsonl'))
    expected = Counter({'teacher': 21488, 'page': 500, 'map': 500, 'knowledge': 500})
    if Counter((r['task'] for r in rows)) != expected:
        raise ValueError('离线评测分母不同')
    battle = load(LOCAL / model['id'] / 'combat/summary.json')
    if len(battle) != 100 or any((r['model_errors'] for r in battle)):
        raise ValueError('100战斗清单不全或有接口错误')
    dump(LOCAL / model['id'] / 'done.json', {'started': started, 'ended': time.time(), 'offline': len(rows), 'combat': 100})
