"""固定同一批已有入场与种子，比较推理副本的采样/验证吞吐。"""
import argparse
from pathlib import Path

from rl.combat.iteration_plan import load
from rl.combat.iteration_rollout import jobs, run_batch
from rl.combat.iteration_validate import fixed_groups
from rl.combat.pool import seed_of, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('plan', type=Path)
    p.add_argument('probe', type=Path)
    p.add_argument('adapter', type=Path)
    p.add_argument('key', type=Path)
    p.add_argument('--endpoint', action='append', required=True)
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--group-chunk', type=int, choices=(1, 2, 4, 8))
    p.add_argument('--samples', type=int, default=256, help='采样组数，每组八场')
    p.add_argument('--validation-groups', type=int, default=192)
    args = p.parse_args()
    plan = load(args.plan)
    digest = sha(args.adapter.read_bytes())
    if args.samples:
        groups = sorted(plan['groups'], key=lambda g: seed_of('rl-speed-sample', g['id']))[:args.samples]
        batch = list(jobs(groups, plan['round'], model='stable-B-final', digest=digest, sampling=True))
        run_batch(args.out / 'sample', batch, args.workers, args.endpoint, args.key, group_chunk=args.group_chunk)
    if args.validation_groups:
        groups, _ = fixed_groups(args.probe)
        groups = sorted(groups, key=lambda g: seed_of('rl-speed-validation', g['id']))[:args.validation_groups]
        batch = list(jobs(groups, 'validation-fixed-v1', model='stable-B-final', digest=digest, sampling=False))
        run_batch(args.out / 'validation', batch, args.workers, args.endpoint, args.key)


if __name__ == '__main__':
    main()
