"""预先重放已经原子写完的整局，填充工具与读页题缓存。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import init_worker
from datagen.combat_tools.page_questions_build import cache_run
from datagen.combat_tools.v1 import stage_checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['tools', 'qa'])
    p.add_argument('cache', type=Path)
    p.add_argument('roots', type=Path, nargs='+')
    p.add_argument('--workers', type=int, default=14)
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    paths = sorted(src for root in args.roots for src in root.glob('*.jsonl'))
    func, suffix = (stage_checked, '') if args.mode == 'tools' else (cache_run, '.gz')
    jobs = [(src, args.cache / (src.name + suffix)) for src in paths]
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn'), initializer=init_worker) as pool:
        for n, (_, error) in enumerate(pool.map(func, jobs), 1):
            if error:
                print(error, flush=True)
            if n % 20 == 0 or n == len(jobs):
                print(f'{args.mode} {n}/{len(jobs)}', flush=True)


if __name__ == '__main__':
    main()
