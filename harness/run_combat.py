"""固定入场战斗、跨场并行和按场续跑。"""

from release_config import path as release_path
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns

from eval.llm_client import OpenAIClient
from harness.combat import Combat, engine, enter
from harness.loop import Config, combat_loop
from harness.policies import MCTS, OpenAIPolicy, Replay
from harness.protocol import TURN_PROTOCOL_VERSION
from scripts.combat_decision_trace import configure, read_entries
from scripts.combat_turn_preview import dumps

LOCAL_URL = 'http://127.0.0.1:18101/v1'
LOCAL_MODEL = 'qwen3-4b-instruct-2507'
LOCAL_KEY = release_path('RUN_COMBAT_RUNTIME_QWEN4B_SECRETS_API_KEY', 'runtime/qwen4b/secrets/api-key')


def read_trace(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def replay_trace(row, path, log):
    rows = read_trace(path)
    head, final = rows[0], rows[-1]
    if (head['version'] not in (1, TURN_PROTOCOL_VERSION) or head['entry'] != row['key'] or head['entry_hash'] != entry_hash(row)
            or head['engine'] != engine.src_hash()):
        raise ValueError('轨迹版本或入场不符')
    game = Combat(enter(row, head['world_seed']), row, legacy_turns=head['version'] == 1)
    recorded = Replay(r for r in rows if r['type'] == 'request')
    result = combat_loop(game, recorded, log, Config(**head['config']))
    if (final['type'] != 'result' or result['requests'] != len(recorded.rows)
            or any(result[k] != final.get(k) for k in result if k not in {'ns', 'wall_ns'})):
        raise ValueError('终局与日志不符')
    return result


def entry_hash(row):
    return hashlib.sha256(dumps(row).encode()).hexdigest()


def run(job):
    row, args = job
    start = perf_counter_ns()
    key = row['key']
    if args.policy == 'replay':
        result = replay_trace(row, args.replay_log, lambda _: None)
        return {'entry': key, 'replay': result['requests'], 'stop': result['stop']}
    client = None
    config = Config(ascii_names=(args.policy == 'external'))
    header = {'type': 'header', 'version': TURN_PROTOCOL_VERSION, 'entry': key, 'entry_hash': entry_hash(row),
                  'character': row['character'], 'room': row['room_type'], 'engine': engine.src_hash(),
                  'world_seed': args.world_seed, 'sampling_seed': args.sampling_seed, 'policy': args.policy,
                  'config': asdict(config), 'sims': args.sims if args.policy == 'mcts' else None,
                  'model': args.model, 'reasoning_effort': args.reasoning_effort, 'max_tokens': args.max_tokens,
                  'text_calls': args.policy == 'qwen4b' and not args.native}
    path = args.output / f'{key}.jsonl'
    if path.is_file():
        rows = read_trace(path)
        if rows[0] != header:
            raise ValueError(f'{key}：已有日志的配置不同')
        if args.resume and rows[-1]['type'] == 'result' and rows[-1]['stop'] != '模型请求失败':
            return {'entry': key, 'resumed': True, 'stop': rows[-1]['stop'],
                    'direct_match': rows[-1].get('direct_match')}
    temporary = path.with_suffix('.partial')
    with temporary.open('w', encoding='utf-8') as file:
        def log(event):
            file.write(dumps(event) + '\n')

        log(header)
        try:
            game = Combat(enter(row, args.world_seed), row)
            if args.policy == 'mcts':
                policy = MCTS(game, args.sampling_seed, args.sims)
            else:
                client = OpenAIClient(base_url=args.base_url, model=args.model,
                                      api_key=args.key_file.read_text().strip(), max_tokens=args.max_tokens)
                policy = OpenAIPolicy(client, ascii_names=config.ascii_names, text_calls=header['text_calls'],
                                      seed=args.sampling_seed if not config.ascii_names else None,
                                      reasoning_effort=args.reasoning_effort,
                                      temperature=0.2 if not config.ascii_names else None)
            result = combat_loop(game, policy, log, config, started=start)
            log(dict(type='result', **result))
        finally:
            if client is not None:
                client.close()
    temporary.replace(path)
    return {'entry': key, **{k: result.get(k) for k in ('stop', 'outcome', 'requests', 'direct_match')}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--entry', action='append', default=[])
    p.add_argument('--entry-list', type=Path)
    p.add_argument('--entries', type=Path, default=release_path('RUN_COMBAT_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'))
    p.add_argument('--policy', required=True, choices=('mcts', 'qwen4b', 'replay', 'external'))
    p.add_argument('--world-seed', type=int, help='省略为入场原世界；指定则条件重采样')
    p.add_argument('--sampling-seed', type=int, default=0)
    p.add_argument('--sims', type=int, default=1000)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--output', type=Path, default=release_path('RUN_COMBAT_OUTPUTS_GAME_HARNESS_TRACES', 'outputs/combat-tools/traces'))
    p.add_argument('--resume', action='store_true')
    p.add_argument('--replay-log', type=Path)
    p.add_argument('--base-url')
    p.add_argument('--model')
    p.add_argument('--key-file', type=Path)
    p.add_argument('--reasoning-effort')
    p.add_argument('--max-tokens', type=int, default=384)
    p.add_argument('--native', action='store_true', help='4B 使用已开启解析器的原生协议')
    args = p.parse_args()
    if args.entry_list:
        args.entry += args.entry_list.read_text().split()
    if args.policy == 'qwen4b':
        if args.base_url and args.base_url != LOCAL_URL:
            p.error('4B 仅使用固定本地服务；其他地址请用 external')
        args.base_url, args.model, args.key_file = LOCAL_URL, args.model or LOCAL_MODEL, args.key_file or LOCAL_KEY
    if args.policy == 'external' and not (args.base_url and args.model and args.key_file):
        p.error('external 需要 --base-url、--model、--key-file')
    if args.policy == 'replay':
        if not args.replay_log or len(args.entry) > 1:
            p.error('replay 需要单场 --replay-log')
        if not args.entry:
            args.entry = [read_trace(args.replay_log)[0]['entry']]
    if not args.entry or min(args.workers, args.sims, args.max_tokens) < 1:
        p.error('需要入场编号和正数预算')
    configure()
    rows = read_entries(args.entries, args.entry)
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(rows[k][0], args) for k in dict.fromkeys(args.entry)]
    failed = False
    if args.workers == 1:
        results = map(run, jobs)
        for result in results:
            print(dumps(result), flush=True)
            failed |= result.get('direct_match') is False or result.get('stop') == '模型请求失败'
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
            futures = {pool.submit(run, job): job[0]['key'] for job in jobs}
            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001  批处理按场隔离，不能吞掉退出状态。
                    # SDK 异常已去敏；编程错误留类别，轨迹保留至最后完成的请求。
                    result = {'entry': futures[future], 'error': type(exc).__name__}
                    failed = True
                print(dumps(result), flush=True)
                failed |= result.get('direct_match') is False or result.get('stop') == '模型请求失败'
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
