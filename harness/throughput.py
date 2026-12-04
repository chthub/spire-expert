"""用实际战斗循环测本机采样吞吐；固定窗口，首尾在途战斗单列。"""

from release_config import path as release_path
import argparse
import json
import os
import random
import resource
import shutil
import subprocess
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, sleep
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from eval.llm_client import OpenAIClient
from harness.combat import Combat, enter
from harness.compare_knowledge import SEEDS, pick, reference_combat
from harness.loop import combat_loop
from harness.policies import OpenAIPolicy
from scripts.combat_decision_trace import configure, read_entries

HTTP = build_opener(ProxyHandler({}))


class WindowEnd(Exception):
    pass


def metrics(base_url):
    with HTTP.open(base_url.removesuffix('/v1') + '/metrics', timeout=2) as res:
        return parse_metrics(res.read().decode())


def parse_metrics(text):
    counters = defaultdict(float)
    for line in text.splitlines():
        if line.startswith('vllm:'):
            name, _, value = line.rpartition(' ')
            name = name.split('{')[0].removeprefix('vllm:')
            if not name.endswith('_bucket'):
                counters[name] += float(value)
    return dict(counters)


def server_cpu(container):
    pid = subprocess.check_output(['docker', 'inspect', '-f', '{{.State.Pid}}', container], text=True).strip()
    for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines():
        _, controller, cgroup = line.split(':', 2)
        root = Path('/sys/fs/cgroup')
        if not controller:
            return root / cgroup.lstrip('/') / 'cpu.stat'
        if 'cpuacct' in controller.split(','):
            return root / 'cpuacct' / cgroup.lstrip('/') / 'cpuacct.usage'
    raise RuntimeError('未找到服务的 CPU cgroup')


def cpu_seconds(paths):
    return sum(int(p.read_text())/1e9 if p.name == 'cpuacct.usage'
               else int(p.read_text().splitlines()[0].split()[1])/1e6 for p in paths)


def worker(i, args, jobs, start_clock, output):
    model = args.model
    target = args.endpoint[i % len(args.endpoint)] if model else None
    client = None
    policy = None
    if target:
        client = OpenAIClient(base_url=target, model=model, api_key=args.key_file.read_text().strip(),
                              timeout=max(args.seconds+args.warmup, 30), max_tokens=768)
        if args.cold:
            completion = client.completion
            salts = iter(range(10**9))

            def cold(messages, **kwargs):
                extra = kwargs.setdefault('extra_body', {})
                extra['cache_salt'] = f'rl-{os.getpid()}-{next(salts)}'
                return completion(messages, **kwargs)

            client.completion = cold
        policy = OpenAIPolicy(client, seed=0, temperature=.2, top_p=.95,
                              template={'enable_thinking': False} if model.startswith('qwen3.8') else None)
    while start_clock.value == 0:
        sleep(.025)
    start = start_clock.value
    stop = start + args.seconds
    absolute = args.offset
    try:
        with (output/f'{i}.jsonl').open('w', encoding='utf-8', buffering=1) as out:
            def write(row):
                out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n')

            while monotonic() < stop:
                r, seed = jobs[(i+absolute*args.workers) % len(jobs)]
                absolute += 1
                tick = monotonic()
                step_start = perf_counter_ns()
                total_tokens = Counter()
                try:
                    game = Combat(enter(r, seed), r)
                    if policy is not None:
                        def decide(messages, tools, number):
                            if monotonic() >= stop:
                                raise WindowEnd
                            return policy(messages, tools, number)

                        def log(x, tokens=total_tokens):
                            now = monotonic()
                            usage = x.get('usage') or {}
                            tokens.update({k: usage.get(k, 0) for k in ('prompt_tokens', 'completion_tokens')})
                            if start <= now <= stop:
                                write({'type': 'request', 'stop': x['stop'], 'ns': x.get('ns', {}),
                                       'prompt': usage.get('prompt_tokens', 0),
                                       'output': usage.get('completion_tokens', 0), 'error': x.get('model_error')})

                        res = combat_loop(game, decide, log, started=step_start)
                    else:
                        # 老师仍走实际合法动作、事件和公开快照；每个动作边界可停止窗口。
                        previous = [game.segment]

                        def check(_, game=game, previous=previous):
                            now = monotonic()
                            if now >= stop:
                                raise WindowEnd
                            if start <= now and (game.segment != previous[0] or game.terminal):
                                write({'type': 'teacher_round'})
                            previous[0] = game.segment
                        res = reference_combat(game, 'mcts', check)
                except WindowEnd:
                    break
                except (ValueError, RuntimeError, KeyError) as exc:
                    write({'type': 'worker_error', 'class': type(exc).__name__})
                    continue
                if start <= monotonic() <= stop:
                    write({'type': 'battle', 'terminal': res['terminal'], 'stop': res['stop'],
                           'full': tick >= start, 'rounds': res['rounds'], 'requests': res['requests'],
                           'wall': monotonic()-tick, 'entry': r['key'], 'seed': seed, 'tokens': dict(total_tokens)})
    finally:
        if client is not None:
            client.close()


def snapshot(endpoints):
    out = {}
    for e in endpoints:
        try:
            out[e] = metrics(e)
        except OSError:
            out[e] = {}
    return out


def gpu_sample(gpus):
    if not gpus:
        return []
    output = subprocess.check_output(['nvidia-smi', '-i', gpus, '--query-gpu=index,utilization.gpu,memory.used',
                                      '--format=csv,noheader,nounits'], text=True)
    return [[int(x) for x in row.split(',')] for row in output.splitlines()]


def client_seconds(workers):
    clock = os.sysconf('SC_CLK_TCK')
    total = 0.0
    for work in workers:
        try:
            stat = Path(f'/proc/{work.pid}/stat').read_text().rsplit(')', 1)[1].split()
        except FileNotFoundError:
            continue
        total += (int(stat[11])+int(stat[12]))/clock
    return total


def measure(args, jobs, output):
    ctx = get_context('fork')
    clock = ctx.RawValue('d', 0)
    workers = [ctx.Process(target=worker, args=(i, args, jobs, clock, output)) for i in range(args.workers)]
    cpu_paths = [server_cpu(s) for s in args.container]
    for w in workers:
        w.start()
    try:
        # 等工人打开客户端与初次入场；此段不计入吞吐。
        clock.value = monotonic() + args.warmup
        start, end = clock.value, clock.value + args.seconds
        sleep(max(0, start-monotonic()))
        server_start = snapshot(args.endpoint)
        cpu_start, client_start = cpu_seconds(cpu_paths), client_seconds(workers)
        samples = []
        while monotonic() < end:
            samples.append(gpu_sample(args.gpus))
            sleep(min(2, max(0, end-monotonic())))
        server_end = snapshot(args.endpoint)
        used_cpu = cpu_seconds(cpu_paths)-cpu_start
        local_cpu = client_seconds(workers)-client_start
    finally:
        for w in workers:
            if w.is_alive():
                w.terminate()
        for w in workers:
            w.join()
    return {'start': server_start, 'end': server_end, 'gpu': samples,
            'server_cores': used_cpu/args.seconds, 'client_cores': max(0, local_cpu)/args.seconds}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--cores', type=int, default=32)
    p.add_argument('--seconds', type=int, default=60)
    p.add_argument('--warmup', type=int, default=8)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--endpoint', action='append', default=[])
    p.add_argument('--container', action='append', default=[])
    p.add_argument('--gpus', default='')
    p.add_argument('--model')
    p.add_argument('--key-file', type=Path)
    p.add_argument('--cold', action='store_true')
    args = p.parse_args()
    if any(urlsplit(e).hostname != '127.0.0.1' for e in args.endpoint):
        p.error('只允许本机端点')
    if args.model and (not args.endpoint or not args.key_file):
        p.error('模型测量须指定地址和密钥文件')
    configure()
    # 全部测速组使用同规模 CPU 集；允许多组各自指定不重叠的 CPU 集。
    available = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, available[:args.cores])
    keys = release_path('THROUGHPUT_DATA_COMBAT_PRIOR_SWEEP_CLEAN_KEYS_TXT', 'data/combat_prior/sweep_clean_keys.txt').read_text().split()
    rows = read_entries(release_path('THROUGHPUT_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'), keys)
    jobs = [(rows[k][0], seed) for k in pick(rows) for seed in SEEDS]
    random.Random(20261119).shuffle(jobs)
    args.output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix='sts2-throughput-') as tmp:
        output = Path(tmp)
        meta = measure(args, jobs, output)
        with (args.output/'events.jsonl').open('w', encoding='utf-8') as f:
            for path in sorted(output.glob('*.jsonl')):
                with path.open(encoding='utf-8') as src:
                    shutil.copyfileobj(src, f)
    meta.update(workers=args.workers, cores=len(os.sched_getaffinity(0)), seconds=args.seconds,
                warmup=args.warmup, model=args.model, gpus=args.gpus, cold=args.cold, offset=args.offset,
                memory_children=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    (args.output/'meta.json').write_text(json.dumps(meta, ensure_ascii=False)+'\n', encoding='utf-8')
    print(args.output, flush=True)


if __name__ == '__main__':
    main()
