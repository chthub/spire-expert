"""从原 1,513 场独立验证池冻结随机 300 场，沿用既有局内协议。"""

from release_config import path as release_path
import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from train.sft.combat_27b_data import digest
from train.sft.unified_data import LOCAL, load

ROOT = release_path('FORMAL_R2_ROOT', 'outputs/training-27b/formal-6plus6-r2').resolve()


def one(pair):
    from eval.formal_r2 import rollout
    index, (directory, job) = pair
    if rollout.metric(directory, job) is None:
        rollout.run_one(directory, job, index % len(rollout.URL))
    record = rollout.metric(directory, job)
    if record is None:
        raise ValueError('局内战斗没有完整指标')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant')
    parser.add_argument('adapter', type=Path)
    args = parser.parse_args()
    from eval.formal_r2 import rollout
    rollout.__dict__.update(KEY=LOCAL / 'live/service/key',
                            URL=[url.removesuffix('/v1') for url in json.loads(os.environ.get('STS2_UNIFIED_ENDPOINTS', json.dumps([f'http://127.0.0.1:{18980+i}' for i in range(8)])))])
    frozen = LOCAL / 'combat-300.json'
    if not frozen.exists():
        pool = load(ROOT / 'state/A-plan.json')['jobs']
        if len(pool) != 1513:
            raise ValueError('独立验证池大小不同')
        selected = random.Random(20261128).sample(pool, 300)
        frozen.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + '\n')
    adapter_sha = digest(args.adapter / 'adapter_model.safetensors')
    jobs = [job | {'adapter_sha256': adapter_sha} for job in load(frozen)]
    directory = LOCAL / 'eval' / args.variant / 'combat'
    for name in ('metrics', 'traces'):
        (directory / name).mkdir(parents=True, exist_ok=True)
    (directory / 'jobs.json').write_text(json.dumps(jobs, ensure_ascii=False, indent=2) + '\n')
    with ProcessPoolExecutor(int(os.environ.get('STS2_CPU_WORKERS', '8')), mp_context=get_context('fork'), initializer=rollout.setup) as pool:
        records = list(pool.map(one, enumerate((directory, job) for job in jobs)))
    (directory / 'summary.json').write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
