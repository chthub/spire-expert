"""从已落盘的更新和三路验证核对预热，不访问训练进程。"""
import argparse
import json
import time
from pathlib import Path

from eval.combat_mixed_report import curve_rows
from train.sft.combat_mixed_data import ROOT, dump

TRAINED = {'M1': ('tool', 'page_qa', 'knowledge'), 'M2': ('tool', 'page_qa'), 'M3': ('knowledge',),
           'M1b': ('tool', 'page_qa', 'knowledge')}


def snapshot(root, only=None):
    plans = json.loads((root / 'plans.json').read_text())
    if (m1b := root / 'plans-M1b.json').is_file():
        plans.update(json.loads(m1b.read_text()))
    result = {}
    for arm, plan in (plans.items() if only is None else [(only, plans[only])]):
        ticks = list(curve_rows(root / arm / 'curve.jsonl'))
        updates = [r for r in ticks if 'loss' in r and not r.get('fatal')]
        checkpoints = [x for x in ticks if 'validation' in x]
        errors = [r['step'] for r in ticks if r.get('grad_over_100')]
        step = updates[-1]['step'] if updates else 0
        before, after = {}, {}
        loss = []
        if checkpoints:
            before, after = [{k: v['loss'] for k, v in x['validation'].items()} for x in (checkpoints[0], checkpoints[-1])]
        if updates:
            for segment in (updates[:20], updates[-20:]):
                loss.append(sum(r['loss'] * r['supervised'] for r in segment) / sum(r['supervised'] for r in segment))
        past = step > plan['warmup'] and len(checkpoints) > 1
        ok = past and loss[1] < loss[0] and not errors and all(after[k] < before[k] for k in TRAINED[arm])
        result[arm] = {'step': step, 'warmup': plan['warmup'], 'validated_after_start': len(checkpoints) > 1,
                       'past_warmup': past, 'validation_start': before, 'validation_latest': after,
                       'loss_first_last_20': loss, 'spikes': errors, 'ok': ok}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--wait-minutes', type=int, default=0)
    p.add_argument('--arm', choices=tuple(TRAINED))
    args = p.parse_args()
    limit = time.monotonic() + args.wait_minutes * 60
    name = f'warmup-{args.arm}-status.json' if args.arm else 'warmup-status.json'
    while True:
        result = snapshot(args.root, args.arm)
        dump(args.root / name, result)
        if all(x['past_warmup'] for x in result.values()) or time.monotonic() >= limit:
            print(json.dumps(result, ensure_ascii=False), flush=True)
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
