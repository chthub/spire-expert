"""一轮局内 RL：sample / select / train / validate；同轮次可从落盘状态继续。"""

from release_config import path as release_path
import argparse
import fcntl
import re
from pathlib import Path
from time import monotonic

from rl.combat.iteration_plan import freeze, store
from rl.combat.iteration_rollout import jobs, run_batch
from rl.combat.pool import sha
from rl.combat.sample import ADAPTER, MODEL

ROOT = release_path('ITERATION_OUTPUTS_COMBAT_RL_ITERATION_V1', 'outputs/combat-rl/iteration-v1')
PROBE = release_path('ITERATION_OUTPUTS_COMBAT_RL_PROBE', 'outputs/combat-rl/probe')


def sample(args):
    started = monotonic()
    size = 200 if args.smoke else 2000
    out = args.root / args.round
    with (args.root / 'plans.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = freeze(args.root, args.probe, size, args.round, min(args.workers, 16))
    timing = out / 'plan-timing.json'
    if not timing.exists():
        store(timing, {'seconds': monotonic() - started})
    if not args.prepare_only:
        batch = list(jobs(plan['groups'], args.round, model=args.model, digest=sha(args.adapter.read_bytes()), sampling=True))
        run_batch(out / 'sample', batch, args.workers, args.endpoint, args.key_file, group_chunk=args.group_chunk)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('sample', 'select', 'train', 'validate'):
        q = sub.add_parser(name)
        q.add_argument('--root', type=Path, default=ROOT)
        q.add_argument('--round', default=None)
        q.add_argument('--smoke', action='store_true')
        q.add_argument('--workers', type=int, default=128 if name in ('sample', 'validate') else 12)
        if name in ('sample', 'validate'):
            q.add_argument('--probe', type=Path, default=PROBE)
            q.add_argument('--model', default=MODEL)
            q.add_argument('--adapter', type=Path, default=ADAPTER, help='本地 LoRA 权重文件，用于续跑指纹')
            q.add_argument('--endpoint', action='append', help='本机副本，可重复；workers 为每副本并发')
            q.add_argument('--key-file', type=Path)
        if name == 'sample':
            q.add_argument('--prepare-only', action='store_true')
            q.add_argument('--group-chunk', type=int, choices=(1, 2, 4, 8), help='每个采样任务串行处理的组内对局上限')
        if name == 'validate':
            q.add_argument('--event-teacher-only', action='store_true')
            q.add_argument('--smoke-small', action='store_true', help='仅测少量固定池及事件池入场')
            q.add_argument('--event-teacher-dir', type=Path, help='只读的冻结事件老师轨迹目录')
            q.add_argument('--compare-dir', type=Path, help='只读的上一轮 full/metrics 目录')
            q.add_argument('--life-ledger', action='store_true', help='记录净生命和来源药水账本')
        if name == 'train':
            q.add_argument('--prepare-only', action='store_true')
            q.add_argument('--approval', type=Path, help='正式训练须有负责人的确认文件')
            q.add_argument('--prior-selection', type=Path)
            q.add_argument('--online-holdout', type=Path)
            q.add_argument('--adapter', type=Path, default=ADAPTER, help='起始 LoRA 权重')
    args = p.parse_args()
    args.round = args.round or ('smoke-200' if args.smoke else 'round-000' if args.command == 'validate' else 'round-001')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.round) or not 1 <= args.workers <= 128:
        p.error('轮次名或并发数不合法')
    offline = getattr(args, 'prepare_only', False) or getattr(args, 'event_teacher_only', False)
    if args.command in ('sample', 'validate') and not offline and (not args.endpoint or not args.key_file):
        p.error('指定本机独占服务端点和密钥文件')
    if args.command == 'train' and not (args.smoke or args.prepare_only or (args.approval and args.approval.is_file())):
        p.error('正式训练必须先由负责人确认')
    directory = args.root / ('event-teacher-v1' if getattr(args, 'event_teacher_only', False) else args.round)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'{args.command}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == 'sample':
            sample(args)
        elif args.command == 'validate':
            from rl.combat.iteration_validate import validate

            validate(args)
        elif args.command == 'select':
            from rl.combat.iteration_select import select

            select(args)
        else:
            from rl.combat.iteration_train import train

            train(args)


if __name__ == '__main__':
    main()
