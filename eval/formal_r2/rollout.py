"""保序、断点续跑的协议 2 采样与固定池验证；仅通过本机八个副本。"""

from release_config import path as release_path
import argparse
import gzip
import json
import os
import subprocess
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from eval.formal_r2.formal_plan import MODEL, ORIGINAL, ROOT, require, write_once

from harness.protocol import TURN_PROTOCOL_VERSION
from rl.combat import iteration_rollout as ir
from rl.combat.iteration_plan import load
from rl.combat.pool import sha, store, wire
from scripts.combat_decision_trace import configure

KEY = release_path('ROLLOUT_LOCAL_API_KEY', 'local/api-key')
URL = [f'http://127.0.0.1:{18860+i}' for i in range(8)]
K = 6
OPENER = build_opener(ProxyHandler({}))
CONNECT = None


def check_services(deadline):
    secret = KEY.read_text().strip()
    ready = set()
    while time.time() < deadline and len(ready) < 8:
        for i, base in enumerate(URL):
            if i in ready:
                continue
            try:
                with OPENER.open(Request(base+'/v1/models', headers={'Authorization': 'Bearer '+secret}), timeout=4) as rsp:
                    rows = json.load(rsp)['data']
                if any(x['id'] == MODEL and x['root'] == '/adapter' for x in rows):
                    ready.add(i)
                    print(f'GPU{i}：健康且已加载 LoRA', flush=True)
            except (URLError, TimeoutError, ConnectionError):
                pass
        if len(ready) < 8:
            time.sleep(5)
    if len(ready) != 8:
        raise RuntimeError(f'仅有 {len(ready)}/8 个 LoRA 副本就绪')


def setup():
    configure()
    if TURN_PROTOCOL_VERSION != 2:
        raise ValueError('本轮只允许协议 2')


def run_one(out, job, replica):
    global CONNECT
    if CONNECT != replica:
        previous = ir.client
        ir.init_worker(URL[replica]+'/v1', KEY, MODEL)
        if previous is not None:
            previous.client.close()
        CONNECT = replica
    for _ in range(3):
        if ir.battle(out, job) == 'ok':
            return job['id']
    raise ValueError(f'{job["id"]} 三次执行仍有模型接口错误')


def assemble(stage, digest) -> tuple[list[dict[str, Any]], int]:
    if stage.startswith('supplement-B-'):
        frozen=load(ROOT/'state/supplement-B-plan.json')
        finals=load(ROOT/'supplement/evaluation-map.json')
        batch=frozen['jobs']
        require(sha(wire(batch))==frozen['sha256']==finals['extra_plan_sha256'] and [j['id'] for j in batch]==finals['extra'],'增补独立配对计划不同')
        required=ORIGINAL if stage.endswith('-before') else load(ROOT/'state/final-checkpoint.json')['adapter_digest']
        require(required==digest and all(j['adapter_sha256']==ORIGINAL for j in batch),'增补独立底座或末步权重不同')
        return [j|{'adapter_sha256':digest} for j in batch],1
    plan, count, width = {
        'sample-old':('sample-old',3000,K),
        'A-after':('A',1513,1), 'B-after':('B',2500,1),
        'new-B-before':('new-B-screened',load(ROOT/'sample-new/complete.json')['pairs'] if stage.startswith('new-B') else 0,1),
        'new-B-after':('new-B-screened',load(ROOT/'sample-new/complete.json')['pairs'] if stage.startswith('new-B') else 0,1),
    }[stage]
    frozen = load(ROOT / 'state' / f'{plan}-plan.json')
    batch = frozen['jobs']
    require(len(batch) == count and sha(wire(batch)) == frozen['sha256'], f'{stage} 冻结清单不同')
    if stage.startswith('sample') or stage == 'new-B-before':
        require(digest == ORIGINAL and all(j['adapter_sha256']==digest for j in batch), 'R1 末步权重不同')
    else:
        require(load(ROOT / 'state/final-checkpoint.json')['adapter_digest'] == digest != ORIGINAL, 'R2 末步 adapter 不同')
    return [j | {'adapter_sha256': digest} for j in batch], width


def metric(out, job):
    path = out / 'metrics' / f'{job["id"]}.json'
    trace = out / 'traces' / f'{job["id"]}.jsonl.gz'
    if not path.is_file() or not trace.is_file():
        return None
    row = load(path)
    if row['job'] != job:
        raise ValueError(f'已完成断点参数变更：{job["id"]}')
    return None if row['retryable'] or row['model_errors'] else row


def prefix(out, batch, width):
    first = 0
    for i in range(0, len(batch), width):
        if any(metric(out, j) is None for j in batch[i:i+width]):
            break
        first += width
    return first


def batch_run(out, batch, width, workers, drain_at, *, limit=None, on_prefix=None, replicas=8):
    for name in ('metrics', 'traces'):
        (out / name).mkdir(parents=True, exist_ok=True)
    write_once(out / 'jobs.json', {'jobs': batch, 'width': width, 'sha256': sha(wire(batch))})
    total = len(batch)
    if limit is not None:
        batch = batch[:limit]
    # NFS 上每个不存在的指标都会触发网络 lookup。一次列已有提交件，
    # 只校验实际存在的断点；首次启动不发送成千上万个负查找。
    cached_ids = {p.stem for p in (out/'metrics').glob('*.json')}
    done = {i for i, j in enumerate(batch) if j['id'] in cached_ids and metric(out, j) is not None}
    initial = len(done)
    start = time.monotonic()
    first = 0
    while first in done:
        first += 1
    if on_prefix:
        on_prefix(first//width)
    if len(done) < len(batch):
        # 队列与首个未完成组的距离固定上限；截止只取完整连续前缀。
        ahead = max(workers * 2, 64 * width)
        next_i, pending = first, {}
        with ProcessPoolExecutor(workers, mp_context=get_context('fork'), initializer=setup) as pool:
            last = -1
            while True:
                while next_i < min(len(batch), first+ahead) and len(pending) < workers and time.time() < drain_at:
                    if next_i not in done:
                        j = batch[next_i]
                        f = pool.submit(run_one, out, j, (next_i // width) % replicas)
                        pending[f] = next_i
                    next_i += 1
                if not pending:
                    break
                completed, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
                for f in completed:
                    i = pending.pop(f)
                    if f.result() != batch[i]['id']:
                        raise ValueError('工作进程返回了错误的场次 ID')
                    done.add(i)
                while first in done:
                    first += 1
                tick = int(time.monotonic()-start)//30
                if tick != last:
                    last = tick
                    status(out, first//width, len(done), total, len(pending), initial, start)
                    if on_prefix:
                        on_prefix(first//width)
    status(out, first//width, len(done), total, 0, initial, start)
    if on_prefix:
        on_prefix(first//width)
    return len(done)


def status(out, first, finished, total, pending, initial, start):
    wall = time.monotonic()-start
    row = {'complete_prefix': first, 'finished': finished, 'total': total, 'pending': pending,
           'cached_at_start': initial, 'wall_seconds': wall, 'epoch': int(time.time())}
    store(out / 'progress.json', row)
    with (out / 'timeline.jsonl').open('ab') as f:
        f.write(wire(row) + b'\n')
    print(f'{out.name}：完整前缀 {first}，完成 {finished}/{total} 场，在途 {pending}；{wall:.1f}s', flush=True)


def audit_smoke(out, batch):
    from rl.combat.sample import protocol

    seen = Counter()
    boundary = 0
    for i, j in enumerate(batch):
        with gzip.open(out / 'traces' / f'{j["id"]}.jsonl.gz', 'rt') as src:
            header, *requests, result = map(json.loads, src)
        if (header['protocol'] != protocol() or header['adapter_sha256'] != ORIGINAL or result['model_errors']
                or not requests or any(not r.get('usage') for r in requests)):
            raise ValueError(f'冒烟轨迹不合格：{j["id"]}')
        for prev, req in pairwise(requests):
            if req['segment'] != prev['segment']:
                if len(req['messages']) != 2:
                    raise ValueError('协议 2 跨段未重置消息')
                boundary += 1
        if any((r.get('usage') or {}).get('completion_tokens_details', {}).get('reasoning_tokens', 0)
               for r in requests if (r.get('usage') or {}).get('completion_tokens_details')):
            raise ValueError('关思考验收发现思考 token')
        seen[(i // K) % 8] += 1
    if set(seen) != set(range(8)) or boundary == 0:
        raise ValueError('冒烟未覆盖八卡及协议 2 跨段')
    store(out / 'audit.json', {'protocol': protocol(), 'cards': sorted(seen.items()), 'observed_segment_changes': boundary})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('sample-old','sample-new','A-after','B-after','new-B-before','new-B-after','supplement-B-before','supplement-B-after','health'))
    p.add_argument('--digest', default=ORIGINAL)
    p.add_argument('--workers', type=int, default=160)
    p.add_argument('--replicas', type=int, choices=(1, 8), default=8)
    p.add_argument('--output-root', type=Path, default=ROOT)
    p.add_argument('--close', type=int, required=True, help='停止投递的绝对 Unix 时间')
    args = p.parse_args()
    if args.stage == 'health':
        check_services(args.close)
        return
    if not 1 <= args.workers <= 192:
        p.error('并发上限不合法')
    if args.replicas == 1 and (args.stage != 'supplement-B-before' or args.workers > 20):
        p.error('单副本仅用于增补独立训前，最多 20 个客户端')
    subprocess.run(['sha256sum', '--check', '--quiet', str(ROOT / 'state/execution-source.sha256')], timeout=30, check=True)
    if args.stage=='sample-new':
        from screen_stage import run

        require(args.digest==ORIGINAL,'新候选筛查只能用 R1 末步')
        (ROOT/args.stage).mkdir(exist_ok=True)
        run(args,batch_run,metric)
        return
    batch, width = assemble(args.stage, args.digest)
    require(args.output_root == ROOT or args.stage.endswith('-after'), '本地中转仅用于末步评测')
    out = args.output_root / args.stage
    if args.stage=='sample-old':
        if not (out/'audit.json').is_file():
            batch_run(out, batch, width, args.workers, args.close, limit=48)
            audit_smoke(out, batch[:48])
        # 验收八个副本后先做新增筛查，使获准的首批老师尽早与 GPU 并行。
        if not (ROOT/'sample-new/complete.json').is_file():
            from screen_stage import run

            while not (ROOT/'state/cohort.json').is_file() and time.time()<args.close:
                time.sleep(5)
            require((ROOT/'state/cohort.json').is_file(),'首批新候选未通过正式入场核验')
            (ROOT/'sample-new').mkdir(exist_ok=True)
            run(args,batch_run,metric)
    completed=batch_run(out, batch, width, args.workers, args.close, replicas=args.replicas)
    require(completed==len(batch), '阶段未完成全量；继续原冻结清单')
    write_once(out / 'complete.json', {'count': len(batch), 'jobs_sha256': sha(wire(batch))})


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    main()
