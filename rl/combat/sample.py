"""按冻结清单采样，不训练；每场原子落盘，续跑跳过已完成的同配置样本。"""

from release_config import path as release_path
import argparse
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, perf_counter_ns
from urllib.parse import urlsplit

from openai import OpenAI

from eval.llm_client import OpenAIClient
from harness.loop import MAX_CALLS_PER_TURN, combat_loop
from harness.policies import vllm_raw_policy
from harness.protocol import TURN_PROTOCOL_VERSION
from harness.tools import REGISTRY
from rl.combat.pool import enter_world, seed_of, sha, store, wire
from scripts.combat_decision_trace import OVERRIDES, configure
from scripts.combat_turn_preview import INVALID, SYSTEM
from sim.env import CombatTeacher

MODEL = 'stable-B-final'
ADAPTER = release_path('SAMPLE_OUTPUTS_COMBAT_TOOLS_STABLE_B_STEP_002616_ADAPTER_MODEL_SAFETENSORS', 'outputs/combat-tools/stable/B/step-002616/adapter_model.safetensors')
K = 8
TEMPS = (0.2, 0.7, 1.0)
CONCURRENCIES = (32, 64, 128)
CLIENT = None


def protocol(*, legacy=False):
    prompt = [SYSTEM, [schema for schema, _ in REGISTRY.values()]]
    return sha(wire(prompt if legacy else [TURN_PROTOCOL_VERSION, *prompt]))


def worker_init(endpoint, key_file):
    global CLIENT
    configure()
    if endpoint:
        CLIENT = OpenAIClient(base_url=endpoint, api_key=key_file.read_text().strip(),
                              model=MODEL, timeout=300, max_tokens=768)


def make_jobs(entries, kind, adapter_sha=None):
    jobs = []
    for entry in entries:
        for world in entry['worlds']:
            if kind == 'mcts':
                options = [{'search_seed': 0, 'budget': 4000 if entry['room'] == 'boss' else 1000,
                            'search': 'beliefdraw', 'overrides': OVERRIDES}]
            elif kind == 'bench':
                options = [{'rep': 0, 'temperature': 0.2}] if world == entry['worlds'][0] else []
            else:
                temps = (0.7,) if kind == 'source' else TEMPS
                options = [{'rep': rep, 'temperature': temp} for temp in temps for rep in range(K)]
            for opt in options:
                key = f'{entry["key"]}-{world}'
                if kind != 'mcts':
                    key += f'-t{opt["temperature"]:.1f}-r{opt["rep"]}'
                    opt |= {'sampling_seed': seed_of('policy', key), 'checkpoint': MODEL, 'thinking': False,
                            'max_tokens': 768, 'top_p': 0.95, 'adapter_sha256': adapter_sha}
                jobs.append({'schema': 1, 'id': key, 'entry': entry, 'world_seed': world, 'kind': kind,
                             'protocol': protocol() if not jobs else jobs[0]['protocol'],
                             'calls_per_turn': MAX_CALLS_PER_TURN, **opt})
    return jobs


def request_stats(records):
    per_round = defaultdict(lambda: [0, 0, 0])
    seq = defaultdict(list)
    lat = []
    legal = 0
    missing = 0
    for r in records:
        segment = r['segment']
        counts = per_round[segment]
        counts[0] += 1
        if r.get('usage') is not None:
            counts[1] += r['usage']['prompt_tokens']
            counts[2] += r['usage']['completion_tokens']
        else:
            missing += 1
        lat.append(r['ns']['model_io'] / 1e6)
        legal += int(not r.get('protocol_error') and not r.get('model_error') and r['stop'] != INVALID)
        seq[segment].extend(r.get('applied', ()))
    return {'legal': legal, 'latency_ms': lat, 'per_round': list(per_round.values()), 'missing_usage': missing,
            'first_seq': sha(wire(seq[1])), 'all_seq': sha(wire(sorted(seq.items())))}


def mcts(game, job, emit):
    teacher = CombatTeacher(seed=job['search_seed'], sims=job['budget'], boss_sims=job['budget']).agent
    # 与冻结面板相同的逐原子动作老师，不把搜索算作模型请求。
    for _ in range(3000):
        if game.terminal or game.segment > 300:
            break
        step = game.advance(None, direct=teacher.step)
        emit({'type': 'step', 'segment': step.turn, 'applied': step.key,
              'page': game.board.page.text(game.label(), opening=True), 'ledger': game.ledger[-1]})
    return game.outcome() | {'stop': '战斗结束' if game.terminal else '老师战斗预算上限'}


def battle(args):
    out, job = args
    if job['protocol'] != protocol():
        raise ValueError('旧回合协议只用于离线回放')
    traces, metrics = out / 'traces', out / 'metrics'
    path = metrics / f'{job["id"]}.json'
    trace = traces / f'{job["id"]}.jsonl'
    if path.exists():
        prior = json.loads(path.read_text())
        if prior['job'] != job or not trace.exists():
            raise ValueError('已存轨迹的配置不同或文件缺失')
        if prior['result']['stop'] != '模型请求失败':
            return 'cached'
    started = perf_counter_ns()
    records = []
    game = enter_world(job['entry'], job['world_seed'])
    part = trace.with_suffix('.partial')
    with part.open('wb') as stream:
        def emit(row):
            stream.write(wire(row) + b'\n')

        emit({'type': 'header', **job})
        if job['kind'] == 'mcts':
            result = mcts(game, job, emit)
        else:
            policy = vllm_raw_policy(CLIENT, temperature=job['temperature'], top_p=job['top_p'], seed=job['sampling_seed'])

            def record(row):
                emit(row)
                records.append({k: row[k] for k in ('segment', 'usage', 'ns', 'stop', 'applied', 'protocol_error', 'model_error') if k in row})

            result = combat_loop(game, policy, record, started=started)
        emit({'type': 'result', **result})
    part.replace(trace)
    stats = request_stats(records) if job['kind'] != 'mcts' else {}
    store(path, {'job': job, 'result': result, **stats,
                 'start_ns': started, 'end_ns': perf_counter_ns()})
    return 'io_error' if result['stop'] == '模型请求失败' else 'ok'


def retry_battle(args):
    out, _ = args
    attempts = 1 if out.name.startswith('bench-') else 3
    for _ in range(attempts):
        status = battle(args)
        if status != 'io_error':
            return status
    return 'io_error'


def run_batch(out, jobs, n, endpoint=None, key_file=None):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metrics').mkdir(exist_ok=True)
    (out / 'traces').mkdir(exist_ok=True)
    begin = monotonic()
    totals = Counter()
    # 父进程不运行模拟器、不启动客户端；每个子进程独占环境与 HTTP 连接池。
    with ProcessPoolExecutor(n, mp_context=get_context('fork'), initializer=worker_init,
                             initargs=(endpoint, key_file)) as workers:
        futures = {workers.submit(retry_battle, (out, x)): x['id'] for x in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                totals[fut.result()] += 1
            except Exception as exc:  # noqa: BLE001  单场单独记账；异常类型不含请求凭据。
                totals['exception'] += 1
                print(f'{out.name} {futures[fut]} {type(exc).__name__}: {exc}', flush=True)
            if i % 100 == 0 or i == len(jobs):
                print(f'{out.name} {i}/{len(jobs)} {dict(totals)} 用时 {monotonic()-begin:.1f} 秒', flush=True)
    return {'jobs': len(jobs), 'workers': n, 'seconds': monotonic()-begin, 'counts': totals}


def benchmark_jobs(entries, adapter_sha):
    groups = defaultdict(list)
    for i in entries:
        groups[i['character'], i['room']].append(i)
    rng = random.Random(351413)
    panel = [x for group in groups.values() for x in rng.sample(group, 16)]
    jobs = make_jobs(panel, 'bench', adapter_sha)
    rng.shuffle(jobs)
    return jobs


def check_endpoint(endpoint):
    parts = urlsplit(endpoint)
    if parts.scheme != 'http' or parts.hostname != '127.0.0.1' or not parts.port or parts.path != '/v1' or parts.username:
        raise ValueError('只允许直连本机自有推理服务')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=('load', 'gpu', 'mcts', 'source'))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--endpoint')
    parser.add_argument('--key-file', type=Path)
    args = parser.parse_args()
    adapter_sha = None
    if args.mode != 'mcts':
        if args.endpoint is None or args.key_file is None:
            parser.error('推理需要指定本机端点和密钥文件')
        check_endpoint(args.endpoint)
        # 本地流量及凭据不经环境代理。
        for key in list(os.environ):
            if key.lower().endswith('_proxy'):
                os.environ.pop(key)
        adapter_sha = sha(ADAPTER.read_bytes())
        if args.mode == 'load':
            with OpenAI(base_url=args.endpoint, api_key=args.key_file.read_text().strip(), timeout=300,
                        max_retries=0) as client:
                client.post('load_lora_adapter', cast_to=object, body={'lora_name': MODEL,
                            'lora_path': '/checks/stable/B/step-002616'})
            print(f'已加载 {MODEL} {adapter_sha}', flush=True)
            return 0
    entries = json.loads((args.root / 'pool.json').read_text())['entries']
    if args.mode == 'mcts':
        jobs = make_jobs(entries, 'mcts')
        random.Random(164).shuffle(jobs)
        status = run_batch(args.root / 'mcts', jobs, args.workers or 16)
    elif args.mode == 'source':
        jobs = make_jobs(entries, 'source', adapter_sha)
        keys = sorted({x['entry']['key'] for x in jobs}, key=lambda k: seed_of('source-run', k))
        order = {k: i for i, k in enumerate(keys)}
        jobs.sort(key=lambda x: order[x['entry']['key']])
        status = run_batch(args.root / 'source', jobs, args.workers or 128, args.endpoint, args.key_file)
    else:
        jobs = benchmark_jobs(entries, adapter_sha)
        warm = args.root / 'warm'
        if not (warm / 'batch.json').exists():
            result = run_batch(warm, jobs[:16], 16, args.endpoint, args.key_file)
            if result['counts']['exception'] or result['counts']['io_error']:
                return 1
            store(warm / 'batch.json', result)
        for n in CONCURRENCIES:
            out = args.root / f'bench-{n}'
            if (out / 'batch.json').exists():
                continue
            # 中断的吞吐试验单独留档，计时不混用两次运行。
            if out.exists():
                out.rename(args.root / f'{out.name}-interrupted-{perf_counter_ns()}')
            result = run_batch(out, jobs, n, args.endpoint, args.key_file)
            store(out / 'batch.json', result)
            if result['counts']['exception'] or result['counts']['io_error'] > len(jobs) // 20:
                return 1
        jobs = make_jobs(entries, 'model', adapter_sha)
        # 三档温度按相同入场块推进，避免中期读数只有一个温度。
        entries_order = list(entries)
        random.Random(1368).shuffle(entries_order)
        order = {x['key']: i for i, x in enumerate(entries_order)}
        jobs.sort(key=lambda x: (order[x['entry']['key']], x['temperature']))
        status = run_batch(args.root / 'model', jobs, args.workers or 128, args.endpoint, args.key_file)
    result_dir = 'model' if args.mode == 'gpu' else args.mode
    store(args.root / result_dir / 'batch.json', status)
    # 请求失败保留未完轨迹，不能阻塞其余来源；结构异常必须续跑检查。
    return int(bool(status['counts']['exception'] or status['counts']['io_error'] > status['jobs'] // 20))


if __name__ == '__main__':
    raise SystemExit(main())
