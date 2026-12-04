"""按固定入场和世界种子比较本地模型与两种战斗参照。"""

from release_config import path as release_path
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns
from urllib.parse import urlsplit

from eval.llm_client import OpenAIClient
from harness.combat import Combat, engine, enter
from harness.loop import Config, combat_loop
from harness.policies import OpenAIPolicy, vllm_raw_policy
from harness.protocol import TURN_PROTOCOL_VERSION
from harness.run_combat import entry_hash, read_trace
from scripts.combat_decision_trace import configure, read_entries
from scripts.combat_turn_preview import dumps

SEEDS = (913, 914)
QUOTAS = {'monster': 3, 'elite': 2, 'boss': 2}
ARMS = ('4b-base', '4b-r5', '27b-base', '27b-r5', 'mcts', 'random')


def pick(rows):
    groups = {}
    for key, (row, _) in sorted(rows.items()):
        room = row['room_type']
        if room not in QUOTAS:
            continue
        groups.setdefault((row['character'], room), []).append((row['encounter'], key))
    assert len(groups) == 15 and all(len(g) >= QUOTAS[r] for (_, r), g in groups.items())
    selected = []
    for (_, room), group in groups.items():
        first = {}
        for encounter, key in group:
            first.setdefault(encounter, key)
        keys = list(first.values())
        keys.extend(key for encounter, key in group if first[encounter] != key)
        selected.extend(keys[:QUOTAS[room]])
    return sorted(selected)


def reference_combat(game, arm, log):
    from sim.env import CombatTeacher

    rng = random.Random(0)
    teacher = CombatTeacher(seed=0, sims=1000, boss_sims=1000).agent if arm == 'mcts' else None
    while not game.terminal and len(game.ledger) < 3000:
        if teacher is None:
            step = game.advance(rng.choice(list(game.actions)))
        else:
            step = game.advance(None, direct=teacher.step)
        log({'type': 'action', 'action': step.key, 'ledger': game.ledger[-1]})
    return game.outcome() | {'stop': '战斗结束' if game.terminal else '动作上限', 'requests': 0}


def run(job):
    row, seed, arm, endpoint, key_file, root, mode = job
    t = perf_counter_ns()
    config = Config()
    key = row['key']
    model = None
    if arm[0].isdigit():
        base = 'qwen3-4b-instruct-2507' if arm.startswith('4b') else 'qwen3.8-27b'
        model = base + ('-r5' if arm.endswith('r5') else '')
    options = {'temperature': 0.2, 'top_p': 0.95, 'max_tokens': 768, 'sampling_seed': 0}
    header = {'type': 'header', 'version': TURN_PROTOCOL_VERSION, 'entry': key, 'entry_hash': entry_hash(row),
              'engine': engine.src_hash(), 'arm': arm, 'model': model, 'config': asdict(config),
              'world_seed': seed, 'mode': mode, 'character': row['character'], 'room': row['room_type'],
              'options': options}
    path = root / mode / arm / f'{seed}-{key}.jsonl'
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        records = read_trace(path)
        if records[0] != header:
            raise ValueError('已有战斗日志的实验配置不同')
        if records[-1]['type'] == 'result' and records[-1]['stop'] != '模型请求失败':
            return arm, seed, key, records[-1]['stop']
    tmp = path.with_suffix('.partial')
    with tmp.open('w', encoding='utf-8') as f:
        def log(record):
            f.write(dumps(record) + '\n')

        log(header)
        game = Combat(enter(row, seed), row)
        if model:
            client = OpenAIClient(base_url=endpoint, model=model, api_key=key_file.read_text().strip(),
                                  timeout=300, max_tokens=options['max_tokens'])
            template = None if arm.startswith('4b') else {'enable_thinking': mode == 'on'}
            if mode == 'on':
                template['reasoning_effort'] = 'low'
            try:
                if mode == 'text-raw':
                    policy = vllm_raw_policy(client, temperature=options['temperature'], top_p=options['top_p'])
                else:
                    policy = OpenAIPolicy(client, seed=0, temperature=options['temperature'],
                                          template=template, top_p=options['top_p'], text_calls=mode == 'text')
                result = combat_loop(game, policy, log, config, started=t)
            finally:
                client.close()
        else:
            result = reference_combat(game, arm, log)
            result.update(wall_ns=perf_counter_ns()-t, ns=dict(game.ns))
        log({'type': 'result', **result})
    tmp.replace(path)
    return arm, seed, key, result['stop']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--arms', nargs='+', choices=ARMS, required=True)
    p.add_argument('--mode', choices=('off', 'on', 'text', 'text-raw'), default='off')
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--endpoint', default='http://127.0.0.1:18131/v1')
    p.add_argument('--key-file', type=Path)
    p.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    if urlsplit(args.endpoint).hostname != '127.0.0.1':
        p.error('只允许本机 127.0.0.1')
    if args.mode == 'on' and any(a.startswith('4b') for a in args.arms):
        p.error('4B Instruct 不支持思考组')
    if any(a[0].isdigit() for a in args.arms) and not args.key_file:
        p.error('指定密钥文件路径')
    configure()
    keys = release_path('COMPARE_KNOWLEDGE_DATA_COMBAT_PRIOR_SWEEP_CLEAN_KEYS_TXT', 'data/combat_prior/sweep_clean_keys.txt').read_text().split()
    rows = read_entries(release_path('COMPARE_KNOWLEDGE_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'), keys)
    entries = pick(rows)
    args.root.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        pending = {pool.submit(run, (rows[key][0], seed, arm, args.endpoint, args.key_file, args.root, args.mode)):
                   (arm, seed, key) for seed in args.seeds for key in entries for arm in args.arms}
        failed = False
        for f in as_completed(pending):
            try:
                out = f.result()
                failed |= out[-1] == '模型请求失败'
            except Exception as exc:  # noqa: BLE001  每场独立记错、保留部分轨迹。
                out = (*pending[f], type(exc).__name__)
                failed = True
            print(json.dumps(out, ensure_ascii=False), flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
