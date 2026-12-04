"""剔除售出后原类别未显示的题，并以同局同幕的可见商品题补足。"""

from release_config import path as release_path
import argparse
import gzip
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from datagen.strategic_reading.audit import actual_value, audit, value
from datagen.strategic_reading.build import Pool, graph_digest, load
from datagen.strategic_reading.pages import bad_raw, page_questions
from datagen.strategic_reading.report import write_report
from datagen.strategic_reading.sources import freeze
from datagen.strategic_reading.styles import normalize
from sim.native_strategic import NativeStrategicAdapter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, default=release_path('REPAIR_LOCAL_TOKENIZER_JSON', 'local/tokenizer.json'))
    args = p.parse_args()
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    result = load(args.release / 'summary.json')
    check = audit(args.release)
    (args.release / 'visible-audit-before.json').write_text(json.dumps(check, ensure_ascii=False, indent=2))
    assert all(f['subtype'] == '商店_条目类型' and f['from_page'] is None for f in check['failures']), '发现需单独定位的牌面差异'
    data = {f'{name}_{split}.jsonl': [json.loads(line) for line in (args.release / f'{name}_{split}.jsonl').open()] for name in ('page','map') for split in ('train','exam')}
    ids = {row['id'] for rows in data.values() for row in rows}
    inputs = {row['messages'][0]['content'] for rows in data.values() for row in rows}
    adapter = NativeStrategicAdapter(release_path('REPAIR_LOCAL_ENG', 'local/eng'))
    sources = {r['seed']: r for r in result['sources']}
    map_ids = {s: set().union(*(set(result[n]['splits'][s]['map_ids']) for n in ('page','map'))) for s in ('train','exam')}
    raw_cache = {}
    replacements = {}
    for fail in check['failures']:
        rows = data[fail['file']]
        bad = next(row for row in rows if row['id'] == fail['id'])
        rec = sources[bad['seed']]
        if bad['seed'] not in raw_cache:
            folder = freeze(args.source, rec['key'], args.release.parent / 'input-cache')
            with gzip.open(folder / 'decisions.jsonl.gz','rt') as f:
                raw_cache[bad['seed']] = (folder, list(map(json.loads, f)))
        folder, raw = raw_cache[bad['seed']]
        found = None
        for row in raw:
            if row['decision'] != 'SHOP' or row['map']['act']+1 != bad['act'] or bad_raw(row):
                continue
            mid = graph_digest(adapter.graph(row,set()))
            if mid in map_ids['exam' if bad['split']=='train' else 'train']:
                continue
            meta = {'seed': bad['seed'], 'character': bad['character'], 'act': bad['act'], 'source': str(folder / 'decisions.jsonl.gz'), 'step': row['step'], 'map_id': mid}
            for q in page_questions(adapter,row):
                if q[1] != bad['subtype'] or q[3] != q[4]:
                    continue
                pool = Pool()
                pool.add(bad['split'],meta,q)
                new = normalize(pool.rows[bad['split'],bad['subtype']][0])
                if new['id'] in ids or new['messages'][0]['content'] in inputs:
                    continue
                tested, actual = actual_value(new)
                if tested and actual == value(new['messages'][1]['content']):
                    found = new
                    break
            if found:
                break
        if found is None:
            raise ValueError('无法在同局同幕找到替换题：'+bad['id'])
        replacements[bad['id']] = found
        ids.add(found['id'])
        inputs.add(found['messages'][0]['content'])
    if replacements:
        result['released'] = False
        (args.release.parent / 'READY').unlink(missing_ok=True)
        stage = args.release / 'visible-audit-stage'
        generation = 1
        while stage.exists():
            generation += 1
            stage = args.release / f'visible-audit-stage-{generation}'
        stage.mkdir()
        tok = Tokenizer.from_file(str(args.tokenizer))
        for file, rows in data.items():
            rows = [replacements.get(r['id'],r) for r in rows]
            data[file] = rows
            with (stage / file).open('x') as out:
                for row in rows:
                    out.write(json.dumps(row,ensure_ascii=False)+'\n')
            name,split = file.removesuffix('.jsonl').split('_')
            stats = result[name]['splits'][split]
            stats['map_ids'] = sorted({m for r in rows for m in r.get('map_ids',[r['map_id']] if r.get('map_id') else [])})
            assert dict(Counter(r['subtype'] for r in rows)) == stats['types']
            assert dict(Counter(r['character'] for r in rows)) == stats['characters']
            assert {str(k): v for k, v in Counter(r['act'] for r in rows).items()} == stats['acts']
            lengths = []
            for start in range(0,len(rows),128):
                lengths.extend(len(x.ids) for x in tok.encode_batch(['\n'.join(m['content'] for m in r['messages']) for r in rows[start:start+128]]))
            stats['tokens_min_p25_p50_p75_p95_max'] = np.quantile(lengths,[0,.25,.5,.75,.95,1]).tolist()
            stats['tokens_over4096'] = sum(n>4096 for n in lengths)
        for file in stage.glob('*.jsonl'):
            shutil.move(str(file),args.release/file.name)
    final = audit(args.release)
    assert not final['failures']
    result['visible_page_audit'] = {'checked': sum(final['checked'].values()), 'failures': 0, 'replaced_unreadable': len(replacements)}
    for kind,n in check['checked'].items():
        result['page']['verified_candidates'][kind] = result['page']['verified_candidates'].get(kind,0)+n
    result['page']['mismatches']['商店_条目类型'] = result['page']['mismatches'].get('商店_条目类型',0)+len(replacements)
    result['released'] = True
    examples = [r for rows in data.values() for r in random.Random(48).sample(rows,25)]
    (args.release/'samples100.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
    (args.release/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    (args.release/'visible-audit.json').write_text(json.dumps(final,ensure_ascii=False,indent=2))
    write_report(result,examples,args.report,args.release)
    print(json.dumps(result['visible_page_audit'],ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
