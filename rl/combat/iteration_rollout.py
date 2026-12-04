"""用相同公开回合工具采样或验证；每场原子保存，失败重跑不覆盖已完成场。"""
import gzip
import os
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from time import monotonic, perf_counter_ns
from typing import Any

from eval.llm_client import OpenAIClient
from harness.loop import Config, combat_loop
from harness.policies import vllm_raw_policy
from rl.combat.event_pool import DUMMIES, reopen
from rl.combat.iteration_life import LifeLedger, prices
from rl.combat.iteration_plan import load
from rl.combat.iteration_score import parts, potion_terms
from rl.combat.pool import enter_world, public, seed_of, sha, store, wire
from rl.combat.sample import check_endpoint, mcts, protocol, request_stats
from scripts.combat_decision_trace import configure

K, TOP_P, MAX_TOKENS = 8, .95, 768
CONFIG = Config(calls_per_turn=30)
client: OpenAIClient | None = None


def jobs(groups, namespace, *, model, digest, sampling) -> Iterator[dict[str, Any]]:
    for group in groups:
        e = group['entry']
        for world in e['worlds']:
            for rep in range(K if sampling else 1):
                ident = f'{group["id"]}-r{rep}' if sampling else f'{e["key"]}-{world}'
                yield group | {'id': ident, 'group': group['id'], 'world_seed': world, 'rep': rep,
                               'sampling_seed': seed_of('rl-policy', namespace, ident), 'temperature': .7 if sampling else .2,
                               'top_p': TOP_P, 'max_tokens': MAX_TOKENS, 'thinking': False,
                               'calls_per_turn': CONFIG.calls_per_turn, 'max_turns': CONFIG.max_turns,
                               'model': model, 'adapter_sha256': digest, 'protocol': protocol(),
                               **({'life_schema': 2} if sampling else {})}


def init_worker(endpoint, key_file, model):
    global client
    configure()
    if endpoint:
        client = OpenAIClient(base_url=endpoint, api_key=key_file.read_text().strip(), model=model,
                              timeout=120, max_tokens=MAX_TOKENS)


def enter(job):
    e, world = job['entry'], job['world_seed']
    # 仅回放原子动作的统计任务也可传入不带协议的入场描述。
    signature = job.get('protocol')
    legacy = signature == protocol(legacy=True)
    if signature is not None and not legacy and signature != protocol():
        raise ValueError('轨迹回合协议不受支持')
    if job.get('source') == 'event':
        game = reopen(e, world)
        if world not in e['worlds'] or sha(public(game)) != e['public_sha256']:
            raise ValueError('事件入场指纹与清单不符')
    else:
        game = enter_world(e, world)
    game.legacy_turns = legacy
    return game


def battle(out, job):
    if job['protocol'] != protocol():
        raise ValueError('旧回合协议只用于离线回放')
    start = perf_counter_ns()
    game = enter(job)
    hp_max = game.board.raw['player']['max_hp']
    initial_overflow = game.rm.potions_overflow_dropped
    timed = job['entry']['encounter'] in DUMMIES
    life = LifeLedger(game, job['entry']) if job.get('life_schema') else None
    trace = out / 'traces' / f'{job["id"]}.jsonl.gz'
    tmp = trace.with_suffix('.partial')
    records, model_errors = [], []
    with gzip.GzipFile(filename=str(tmp), mode='wb', compresslevel=1) as stream:
        def emit(row):
            stream.write(wire(row) + b'\n')

        emit({'type': 'header', **job, 'hp_max': hp_max, 'timed': timed,
              **({'before_room': life.before} if life else {})})
        if job['model'] is None:
            result = mcts(game, {'search_seed': 0, 'budget': 1000}, emit)
        else:
            if client is None:
                raise RuntimeError('采样 worker 未初始化模型客户端')
            policy = vllm_raw_policy(client, temperature=job['temperature'], top_p=job['top_p'], seed=job['sampling_seed'])

            def record(row):
                emit(row)
                records.append({k: row[k] for k in ('segment', 'usage', 'ns', 'stop', 'applied', 'protocol_error', 'model_error') if k in row})
                if row.get('model_error'):
                    model_errors.append(row['model_error'])

            result = combat_loop(game, policy, record, CONFIG, started=start)
        # 无任何动作时，账本没有这些累计字段；掉血和回复确实都是零。
        result = {key: 0 for key in ('enemy_loss', 'self_loss', 'unattributed_loss',
                                     'positive_unlogged_delta', 'negative_unlogged_delta')} | result
        fields = parts(result, timed, hp_max, potion_overflow=game.rm.potions_overflow_dropped - initial_overflow)
        if life:
            settled = life.result()
            fields['life'] = settled | potion_terms(settled, prices())
            fields['potions_used'] = sum(p['mode'] in ('主动使用', '自动复活') for p in settled['removed_potions'])
        emit({'type': 'result', **result, 'parts': fields, 'model_errors': model_errors})
    tmp.replace(trace)
    stats = request_stats(records) if job['model'] is not None else {}
    retryable = bool(model_errors and (model_errors != ['BadRequestError'] or len(records) < 2))
    store(out / 'metrics' / f'{job["id"]}.json', {'job': job, 'result': result, 'parts': fields, **stats,
                                                'model_errors': model_errors, 'retryable': retryable,
                                                'seconds': (perf_counter_ns() - start) / 1e9})
    return 'retryable' if retryable else 'bad_request' if model_errors else 'ok'


def run_job(out, job):
    for _ in range(2):
        if battle(out, job) == 'ok':
            return 'ok'
    return battle(out, job)


def run_group(out, group):
    outcomes = []
    # 同一个 worker 重用入场快照；每条仍独立重抽策略、另存轨迹。
    for job in group:
        try:
            outcomes.append(run_job(out, job))
        except Exception as exc:  # noqa: BLE001  单场异常不丢本组其余轨迹。
            outcomes.append('exception')
            print(f'{job["id"]} {type(exc).__name__}', flush=True)
    return outcomes


def replica_groups(pending, replicas):
    partitions = [defaultdict(list) for _ in range(replicas)]
    for job in pending:
        group = job['group']
        partitions[seed_of('rl-replica', group) % replicas][group].append(job)
    return [list(part.values()) for part in partitions]


def sampling_chunks(pending, replicas, chunk):
    """各副本均分整组，同组相邻分段入队；每场只执行一次且固定副本。"""
    groups = defaultdict(list)
    for job in pending:
        groups[job['group']].append(job)
    parts = [[] for _ in range(replicas)]
    workloads = [0] * replicas
    for group, jobs_ in sorted(groups.items(), key=lambda pair: (-len(pair[1]), seed_of('rl-replica', pair[0]))):
        rank = min(range(replicas), key=workloads.__getitem__)
        parts[rank].extend(jobs_[i:i+chunk] for i in range(0, len(jobs_), chunk))
        workloads[rank] += len(jobs_)
    return parts


def run_partition(out, groups, workers, endpoint, key_file, model, label):
    if not groups:
        return Counter()
    counts = Counter()
    started = monotonic()
    total = sum(map(len, groups))
    with ProcessPoolExecutor(min(workers, len(groups)), mp_context=get_context('fork'), initializer=init_worker,
                             initargs=(endpoint, key_file, model)) as pool:
        futures = [pool.submit(run_group, out, group) for group in groups]
        i = 0
        for fut in as_completed(futures):
            statuses = fut.result()
            counts.update(statuses)
            next_i = i + len(statuses)
            if next_i // 100 != i // 100 or next_i == total:
                print(f'{out} {label}{next_i}/{total} {dict(counts)} {monotonic()-started:.1f} 秒', flush=True)
            i = next_i
    return counts


def run_batch(out, batch, workers, endpoint=None, key_file=None, *, group_chunk=None, tolerate_data_errors=False):
    if not batch:
        raise ValueError('批量为空')
    endpoints = (endpoint,) if isinstance(endpoint, str) else tuple(endpoint or ())
    if len(set(endpoints)) != len(endpoints):
        raise ValueError('推理副本不能重复')
    for url in endpoints:
        check_endpoint(url)
    if endpoints:
        for key in list(os.environ):
            if key.lower().endswith('_proxy'):
                os.environ.pop(key)
    for name in ('metrics', 'traces'):
        (out / name).mkdir(parents=True, exist_ok=True)
    started = monotonic()
    plan_path = out / 'jobs.json'
    fingerprint = sha(wire(batch))
    if plan_path.exists():
        if load(plan_path)['sha256'] != fingerprint:
            raise ValueError('续跑参数或输入不匹配；请换输出目录')
    else:
        store(plan_path, {'count': len(batch), 'sha256': fingerprint})
    pending, counts = [], Counter()
    for job in batch:
        path = out / 'metrics' / f'{job["id"]}.json'
        if path.exists() and (out / 'traces' / f'{job["id"]}.jsonl.gz').exists():
            prior = load(path)
            if prior['job'] != job:
                raise ValueError('已保存的轨迹与任务配置不同')
            if not prior['retryable']:
                counts['cached'] += 1
                continue
        pending.append(job)
    if pending:
        replicas = max(1, len(endpoints))
        parts = sampling_chunks(pending, replicas, group_chunk) if group_chunk else replica_groups(pending, replicas)
        if len(parts) == 1:
            counts.update(run_partition(out, parts[0], workers, endpoints[0] if endpoints else None,
                                        key_file, batch[0]['model'], ''))
        else:
            # 每个协调进程单独建战斗进程池，固定副本和并发上限；不把路由加入任务指纹。
            with ProcessPoolExecutor(len(parts), mp_context=get_context('fork')) as pool:
                dispatched = [pool.submit(run_partition, out, part, workers, url, key_file, batch[0]['model'],
                                          f'副本 {i+1}：') for i, (url, part) in enumerate(zip(endpoints, parts, strict=True))]
                for fut in as_completed(dispatched):
                    counts.update(fut.result())
    report_path = out / 'batch.json'
    current = {'counts': counts, 'seconds': monotonic() - started}
    if len(endpoints) > 1:
        current.update(replicas=len(endpoints), workers_per_replica=workers)
    if group_chunk:
        current['group_chunk'] = group_chunk
    history = load(report_path)['attempts'] if report_path.exists() else []
    if pending or not history:
        history.append(current)
    store(report_path, {'jobs': len(batch), 'workers': workers, 'attempts': history, 'seconds': sum(a['seconds'] for a in history)})
    if tolerate_data_errors:
        # 重启时重新计入缓存轨迹中的失败，不能把它们视为成功。
        failures = Counter()
        for job in batch:
            ident = job['id']
            try:
                row = load(out / 'metrics' / f'{ident}.json')
                if not (out / 'traces' / f'{ident}.jsonl.gz').is_file():
                    failures['轨迹缺失'] += 1
                elif row.get('retryable'):
                    failures['可重试请求异常'] += 1
                elif row.get('model_errors'):
                    failures['模型请求异常'] += 1
            except (FileNotFoundError, ValueError):
                failures['指标缺失或损坏'] += 1
        store(report_path, load(report_path) | {'data_failures': failures})
        if failures:
            print(f'批量轨迹异常 {failures.total()}/{len(batch)}：{dict(failures)}', flush=True)
        if failures.total() * 20 > len(batch):
            raise RuntimeError('批量轨迹异常超过 5%，请检查单场指标')
    elif counts['exception'] or counts['retryable'] or counts['bad_request'] > len(batch) // 20:
        raise RuntimeError('批量轨迹有运行错误，请检查日志和单场指标后续跑')
