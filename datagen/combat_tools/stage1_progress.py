"""用真实训练曲线核对四档上卡后的吞吐与 loss。"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

ARMS = ('3000', '10000', 'full', 'noqa')


def weighted_loss(lines):
    return sum(x['loss'] * x['supervised'] for x in lines) / sum(x['supervised'] for x in lines)


def snapshot(root):
    result = {}
    for gpu, arm in enumerate(ARMS):
        directory = root / arm
        preflight, curve = (directory / name for name in ('preflight.json', 'curve.jsonl'))
        if not preflight.exists() or not curve.exists():
            continue
        try:
            total = json.loads(preflight.read_text())['steps']
            lines = list(map(json.loads, curve.read_text().splitlines()))
        except json.JSONDecodeError:
            continue  # 训练进程恰好正在追加。
        if len(lines) < 40:
            continue
        a, b = weighted_loss(lines[:20]), weighted_loss(lines[-20:])
        pace = median(x['seconds'] for x in lines[-50:])
        step = lines[-1]['step']
        eta = datetime.now().astimezone() + timedelta(seconds=(total - step) * pace)
        result[arm] = {'gpu': gpu, 'step': step, 'total': total, 'seconds': round(pace, 3),
                       'loss_head': round(a, 3), 'loss_tail': round(b, 3), 'eta': eta.isoformat(timespec='minutes')}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    print(json.dumps(snapshot(args.root), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
