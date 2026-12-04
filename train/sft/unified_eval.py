"""统一训练末步自动评测；与 step-001199 使用同一清单、提示和预算。"""
from release_config import path as release_path
import argparse
import json
import os
import random
import secrets
import shutil
import signal
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener
from train.sft.combat_27b_data import GENERAL, KNOW, digest
from train.sft.unified_data import LOCAL, READING, TEACHER, lines, load
from train.sft.unified_protocol import STRATEGIC_SYSTEM, held_out, reading_split_key, teacher_seed
LIVE = LOCAL / 'live'
MODEL = 'mixed27b'
ENDPOINTS = [f'http://127.0.0.1:{18980 + i}/v1' for i in range(8)]
OPENER = build_opener(ProxyHandler({}))

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

def targets():
    path = LOCAL / 'eval-targets.jsonl'
    if path.exists():
        return list(lines(path))
    from eval import general_regression as general
    from eval import knowledge_exam as knowledge
    result = []
    grouped = defaultdict(set)
    for index in lines(TEACHER / 'training-rooms.jsonl'):
        if held_out(teacher_seed(index)):
            grouped[index['dialogue']].add(index['room_index'])
    import runpy
    tools = runpy.run_path(str(release_path('RELEASE_ROOT', '') / '_wt/native-strategy/sim/strategic_tools.py'))['TOOLS']
    for dialogue, allowed in sorted(grouped.items()):
        data = load(TEACHER / dialogue)
        for room_index in sorted(allowed):
            messages: list[dict[str, Any]] = [{'role': 'system', 'content': STRATEGIC_SYSTEM}]
            category = None
            last_call = None
            for turn_index, turn in enumerate(data['rooms'][room_index]['turns']):
                role, text = (turn['role'], turn['text'])
                if role == 'assistant':
                    call = json.loads(text)
                    result.append({'id': f'teacher/{dialogue}/{room_index}/{turn_index}', 'task': 'teacher', 'subtype': category, 'messages': list(messages), 'tools': tools, 'gold': call})
                    last_call = f'call_{turn_index}'
                    messages.append({'role': 'assistant', 'content': '', 'tool_calls': [{'id': last_call, 'type': 'function', 'function': {'name': call['name'], 'arguments': json.dumps(call['arguments'], ensure_ascii=False)}}]})
                elif role == 'tool':
                    messages.append({'role': role, 'content': text, 'tool_call_id': last_call})
                else:
                    if role == 'user':
                        category = turn['page_type']
                    if messages[-1]['role'] == 'user' and role == 'auto':
                        messages[-1]['content'] += '\n' + text
                    else:
                        messages.append({'role': 'user', 'content': text})
    for task, filename in [('page', 'page_exam.jsonl'), ('map', 'map_exam.jsonl')]:
        for row in lines(READING / filename):
            index, = row['supervise']
            if not held_out(reading_split_key(row)):
                raise ValueError('读题考试种子不符合共用留出规则')
            result.append({'id': task + '/' + row['id'], 'task': task, 'subtype': row['subtype'], 'messages': row['messages'][:index], 'tools': [], 'gold': row['messages'][index]['content']})
    items = [r for r in knowledge.load_questions(KNOW / 'exam.jsonl') if 'answer' in r]
    selected = random.Random(20261128).sample(items, 2000)
    for row in selected:
        result.append({'id': 'knowledge/' + row['id'], 'task': 'knowledge', 'subtype': row.get('kind', row.get('category')), 'messages': knowledge.build_messages(row), 'tools': [], 'item': row})
    for row in general.load_questions(GENERAL):
        result.append({'id': 'general/' + row['id'], 'task': 'general', 'subtype': row.get('category'), 'messages': general.build_messages(row), 'tools': [], 'item': row})
    with path.open('w') as stream:
        for row in result:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    dump(LOCAL / 'eval-target-counts.json', dict(Counter((r['task'] for r in result))))
    return result

def same_answer(text, gold):
    from eval.knowledge_exam import answers_equal, strict_json
    try:
        expected = strict_json(gold.strip())
    except json.JSONDecodeError:
        return text.strip() == gold.strip()
    except ValueError:
        return False
    if type(expected) in (int, float):
        last = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), '')
        try:
            actual = strict_json(last)
        except ValueError:
            return False
        return type(actual) in (int, float) and answers_equal(actual, expected)
    try:
        return answers_equal(strict_json(text.strip()), expected)
    except ValueError:
        return False

def grade(item, reply):
    from eval import general_regression as general
    from eval import knowledge_exam as knowledge
    choice = reply['choices'][0]
    if choice.get('finish_reason') not in ('stop', 'tool_calls'):
        return False
    message = choice['message']
    if item['task'] == 'teacher':
        calls = message.get('tool_calls') or []
        if len(calls) != 1:
            return False
        call = calls[0]['function']
        args = call['arguments']
        try:
            args = knowledge.strict_json(args) if isinstance(args, str) else args
            actual = json.dumps(args, sort_keys=True, ensure_ascii=False, allow_nan=False)
            expected = json.dumps(item['gold']['arguments'], sort_keys=True, ensure_ascii=False, allow_nan=False)
        except ValueError:
            return False
        return call['name'] == item['gold']['name'] and actual == expected
    content = message.get('content') or ''
    if item['task'] == 'knowledge':
        return knowledge.grade_question(content, item['item'])['correct']
    if item['task'] == 'general':
        return general.grade_question(content, item['item'])['correct']
    return same_answer(content, item['gold'])

def offline(variant):
    data = targets()
    directory = LOCAL / 'eval' / variant
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / 'offline.jsonl'
    previous = {r['id']: r for r in lines(output)} if output.exists() else {}
    secret = (LIVE / 'service/key').read_text().strip()

    def one(pair):
        index, item = pair
        if item['id'] in previous and (not previous[item['id']].get('error')):
            return previous[item['id']]
        body = {'model': MODEL, 'messages': item['messages'], 'temperature': 0, 'max_tokens': 768 if item['task'] == 'teacher' else 1024, 'chat_template_kwargs': {'enable_thinking': False}}
        if item['tools']:
            body['tools'] = item['tools']
        errors = []
        for _ in range(3):
            stamp = time.monotonic()
            try:
                request = Request(ENDPOINTS[index % len(ENDPOINTS)] + '/chat/completions', data=json.dumps(body, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + secret})
                with OPENER.open(request, timeout=180) as response:
                    reply = json.load(response)
                return {'id': item['id'], 'task': item['task'], 'subtype': item['subtype'], 'correct': bool(grade(item, reply)), 'reply': reply, 'seconds': time.monotonic() - stamp, 'prior_errors': errors}
            except (OSError, TimeoutError, ValueError, KeyError) as error:
                errors.append(repr(error))
        return {'id': item['id'], 'task': item['task'], 'subtype': item['subtype'], 'correct': False, 'error': errors}
    records = []
    temporary = output.with_suffix('.partial')
    with temporary.open('w') as stream, ThreadPoolExecutor(64) as pool:
        for row in pool.map(one, enumerate(data)):
            records.append(row)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            if len(records) % 500 == 0:
                print(variant, 'offline', len(records), '/', len(data), flush=True)
    temporary.replace(output)
    groups = defaultdict(list)
    for row in records:
        groups[row['task'], row['subtype']].append(row)
    summary = [{'task': task, 'subtype': subtype, 'n': len(rows), 'correct': sum((r['correct'] for r in rows)), 'errors': sum((bool(r.get('error')) for r in rows))} for (task, subtype), rows in groups.items()]
    dump(directory / 'offline-summary.json', summary)
    if any((row.get('error') for row in records)):
        raise RuntimeError('离线评测存在三次请求均失败的题目，原文已保留')

def stop_service(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
    process.wait(timeout=180)
    for scratch in (LIVE / 'service/cache').glob(f'scratch-{process.pid}-*'):
        if scratch.is_dir() and (not scratch.is_symlink()):
            shutil.rmtree(scratch)

def wait_for_gpus():
    from train.sft.unified_gpu import evaluation_gpus
    return evaluation_gpus()

def service(adapter, variant):
    cards = wait_for_gpus()
    ENDPOINTS[:] = [f'http://127.0.0.1:{18980 + i}/v1' for i in cards]
    os.environ['STS2_UNIFIED_ENDPOINTS'] = json.dumps(ENDPOINTS)
    os.environ['STS2_UNIFIED_EVAL_GPUS'] = json.dumps(cards)
    directory = LOCAL / 'eval' / variant
    directory.mkdir(parents=True, exist_ok=True)
    key = LIVE / 'service/key'
    if not key.exists():
        key.write_text(secrets.token_hex(24))
        key.chmod(384)
    cache = release_path('FORMAL_MODEL_RUNTIME', 'local/formal-model-runtime')
    target = LIVE / 'service/cache'
    target.mkdir(exist_ok=True)
    for name in ('rootfs', 'model'):
        if not (target / name).exists():
            (target / name).symlink_to(cache / name)
    (target / 'image-id').write_text((cache / 'image-id').read_text())
    status_file = directory / 'service-status.json'
    attempt = str(time.time_ns())
    if status_file.exists():
        status_file.replace(directory / f'service-status-{attempt}.json')
    command = ['/tmp/alphadefect-xver/venv/bin/python', '-m', 'scripts.local_vllm_service', '--local', str(target), '--adapter', str(adapter), '--adapter-sha', digest(adapter / 'adapter_model.safetensors'), '--key', str(key), '--logs', str(directory / 'service-logs'), '--status', str(directory / 'service-status.json'), '--phase', 'unified-' + variant + '-' + attempt, '--replicas', str(len(cards)), '--batch', '2', '--port', '18980', '--reserve-gib', '1', '--image', (cache / 'image-id').read_text().strip(), '--manifest-sha', digest(cache / 'model/cache-manifest.json'), '--deadline', str(int(time.time()) + 86400)]
    log = (directory / 'service.log').open('ab')
    process = subprocess.Popen(command, cwd=LIVE / 'service', stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + 7200
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'{variant} 服务退出：{process.returncode}')
            if status_file.exists() and len(load(status_file).get('ready', [])) == len(ENDPOINTS):
                return process
            time.sleep(5)
        raise TimeoutError('推理服务未就绪')
    except BaseException:
        stop_service(process)
        raise

def combat(variant, adapter):
    command = [str(Path(str(release_path('RELEASE_ROOT', '') / '.venv/bin/python'))), '-m', 'train.sft.unified_combat_eval', variant, str(adapter)]
    imports = str(release_path('RELEASE_ROOT', '') / '_wt/combat-turn-preview/outputs/combat-turn-preview/merge-preview/countdowns/import')
    paths = f'{Path.cwd()}:{Path.cwd()}/outputs/training-27b/client-deps:{imports}'
    if LOCAL.name == 'unified-v2-unfiltered':
        paths = f'{Path.cwd()}:{imports}'
    subprocess.run(command, check=True, env=os.environ | {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONPATH': paths})

def evaluate(variant, adapter):
    process = service(adapter, variant)
    try:
        offline(variant)
        combat(variant, adapter)
        subprocess.run(['/tmp/alphadefect-xver/venv/bin/python', 'ours/live_batch.py', '--policy', 'llm', '--jobs', str(LOCAL / 'live-jobs.json'), '--concurrency', '8', '--endpoints', ','.join(ENDPOINTS), '--model', MODEL, '--key-file', str(LIVE / 'service/key'), '--combat', 'alphadefect', '--out', str(LOCAL / 'eval' / variant / 'live')], cwd=LIVE, check=True, env=os.environ | {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
    finally:
        stop_service(process)

def interrupted(signum, frame):
    raise KeyboardInterrupt(f'收到信号 {signum}')

def main():
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', type=Path, required=True)
    args = parser.parse_args()
    from train.sft.unified_train import INITIAL
    initial = load(LOCAL / 'initial.json')
    local_initial = Path(initial['local'])
    if initial['source'] != str(INITIAL) or digest(local_initial / 'adapter_model.safetensors') != initial['sha256']['adapter_model.safetensors']:
        raise ValueError('起点权重本地校验失败')
    evaluate('initial', local_initial)
    evaluate('final', args.final)
    dump(LOCAL / 'eval/done.json', {'initial': str(INITIAL), 'final': str(args.final), 'tasks': 'all'})
if __name__ == '__main__':
    main()
