"""按固定JSON清单顺序评测，输出逐局结果和角色×进阶汇总。"""
import argparse
import asyncio
import csv
import json
from collections import defaultdict
from pathlib import Path

from .room_driver import run


async def main(args):
    jobs = json.loads(Path(args.jobs).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    groups = defaultdict(lambda: dict(games=0, complete=0, wins=0))
    for i, job in enumerate(jobs):
        options = argparse.Namespace(base=args.base, config=args.config, max_rooms=300, max_calls=3000, out=str(out/f'game-{i:04d}'), **job)
        result = await run(options)
        results.append(result)
        for key in ('ALL', f"{job['character']}-A{job['ascension']}"):
            groups[key]['games'] += 1
            groups[key]['complete'] += bool(result['complete'])
            groups[key]['wins'] += bool(result['win'])
        (out/'games.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))
        (out/'summary.json').write_text(json.dumps(groups, ensure_ascii=False, indent=2))
    with (out/'games.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for r in results for k in r}))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--base', default='http://127.0.0.1:18765')
    p.add_argument('--config')
    asyncio.run(main(p.parse_args()))
