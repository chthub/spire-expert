"""逐局token分布、参数化价格与同房消息前缀估算。"""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path
from typing import Any

from release_config import path as release_path
BASE = release_path('COST_STRATEGIC', 'outputs/eval/live')
COMBAT = release_path('COST_COMBAT', 'outputs/combat/live')


def quantiles(values):
    v = sorted(values)
    if not v:
        raise ValueError('分位数需要至少一个样本')
    def q(p):
        k = (len(v)-1)*p
        i = int(k)
        return v[i] + (v[min(i+1,len(v)-1)]-v[i])*(k-i)
    return dict(zip(['min','p25','median','p75','max'], [q(p) for p in (0,.25,.5,.75,1)]))


def load(path, combat=False):
    r = json.loads(path.read_text())
    row = dict(key=r['key'], requests=r['model_requests'], input=r['usage']['prompt_tokens'], output=r['usage']['completion_tokens'])
    row['missing_usage'] = 0
    if combat:
        for p in (path.parent / 'combat-worker').glob('*/model-attempts.jsonl.gz'):
            with gzip.open(p, 'rt') as f:
                for line in f:
                    row['requests'] += 1
                    u = json.loads(line).get('usage')
                    if u is None:
                        row['missing_usage'] += 1
                    if u is not None:
                        row['input'] += u.get('prompt_tokens', 0)
                        row['output'] += u.get('completion_tokens', 0)
    return row


def cache(path):
    p = path.parent / 'requests.jsonl'
    if not p.exists():
        p = p.with_suffix('.jsonl.gz')
    opener = gzip.open if p.suffix == '.gz' else open
    previous, pending, reused, total = None, {}, 0., 0
    with opener(p, 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r.get('kind') == 'request':
                # 同一房间完整消息的公共前缀，以字符占比换算该请求输入token。
                text = json.dumps(dict(tools=r.get('tools'), messages=r.get('messages')), ensure_ascii=False)
                common = 0
                if previous and previous[0] == r.get('room'):
                    for a,b in zip(previous[1], text):
                        if a != b:
                            break
                        common += 1
                pending[r['id']] = common / max(1,len(text))
                previous = (r.get('room'), text)
            elif r.get('kind') == 'response':
                tokens = ((r.get('raw') or {}).get('usage') or {}).get('prompt_tokens')
                if tokens is not None:
                    total += tokens
                    reused += tokens * pending.get(r['id'], 0)
    return reused, total


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-price', type=float, default=0, help='每百万未缓存输入token价格')
    p.add_argument('--output-price', type=float, default=0)
    p.add_argument('--cached-price', type=float, default=0)
    p.add_argument('--out', default='outputs/cost.json')
    p.add_argument('--cache', action='store_true')
    p.add_argument('--strategic-root', type=Path, default=BASE)
    p.add_argument('--combat-root', type=Path, default=COMBAT)
    a = p.parse_args()
    result = {}
    for name, folder in [('strategic', a.strategic_root), ('combat_llm', a.combat_root)]:
        paths = sorted(folder.glob('*/result.json'))
        if not paths:
            result[name] = dict(games=0, status='没有输入对局')
            continue
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(load, paths, repeat(name == 'combat_llm')))
        item: dict[str, Any] = dict(games=len(rows), distribution={k:quantiles([r[k] for r in rows]) for k in ['requests','input','output']}, totals={k:sum(r[k] for r in rows) for k in ['requests','input','output','missing_usage']})
        item['mean_cost'] = (item['totals']['input']*a.input_price + item['totals']['output']*a.output_price)/len(rows)/1e6
        item['cache'] = None
        if a.cache and name == 'strategic':
            with ThreadPoolExecutor(max_workers=2) as pool:
                estimates = list(pool.map(cache, paths))
            reused, total = map(sum, zip(*estimates))
            item['cache'] = dict(estimated_reusable_input=reused, measured_input=total, fraction=reused/total,
                                 mean_savings=reused/len(rows)*(a.input_price-a.cached_price)/1e6,
                                 method='同房请求JSON公共前缀字符比例乘该请求prompt_tokens；未模拟提供方最短长度/块大小/失效/写入费用')
        result[name] = item
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
