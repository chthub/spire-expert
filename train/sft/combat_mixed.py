"""第二阶段：按预登记的混合方案启动或恢复一张卡的训练。"""
import argparse
import fcntl
import json
from pathlib import Path

from train.sft.combat_mixed_data import ROOT, load, make_plan
from train.sft.combat_tools_stable import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=('M1', 'M2', 'M3', 'M1b'))
    p.add_argument('--root', type=Path, default=ROOT)
    a = p.parse_args()
    tag = 'plans-M1b' if a.arm == 'M1b' else 'plans'
    spec = json.loads((a.root / f'{tag}.json').read_text())[a.arm]
    output = a.root / a.arm
    output.mkdir(exist_ok=True)
    with (output / 'train.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        vectors, _, _ = load(a.root / 'base.pkl')
        val, pad = load(a.root / spec['val'])
        if '后果 v2' in spec['recipe']:
            vectors['后果 v2'] = load(a.root / 'extra.pkl')
        mixed, plan, computed = make_plan(vectors, spec['recipe'])
        del vectors
        if any(spec[k] != value for k, value in computed.items()):
            raise ValueError('训练数据与预登记计划不一致')
        train(mixed, plan, val, pad, spec, output, {len(plan)}, resumable=True)


if __name__ == '__main__':
    main()
