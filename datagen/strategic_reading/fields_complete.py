"""补齐概要首领、战后敌人及奖励单品字段，沿用整局/整幕隔离。"""

from release_config import path as release_path
import argparse
import gzip
import json
import shutil
from collections import defaultdict
from pathlib import Path

from datagen.strategic_reading.audit import audit
from datagen.strategic_reading.build import Pool, digest, graph_digest, load, publish
from datagen.strategic_reading.pages import bad_raw
from datagen.strategic_reading.report import write_report
from datagen.strategic_reading.sources import freeze
from datagen.strategic_reading.supplement import questions
from sim.native_strategic import NativeStrategicAdapter

KINDS = {'概要_首领名称', '概要_首领位置', '战后_敌人', '奖励_稀有度标签', '奖励_品类', '奖励_效果说明', '工具返回_错误字段'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--weights', type=Path)
    p.add_argument('--exclusions', type=Path)
    p.add_argument('--tokenizer', type=Path, default=release_path('FIELDS_COMPLETE_LOCAL_TOKENIZER_JSON', 'local/tokenizer.json'))
    args = p.parse_args()
    result = load(args.release / 'summary.json')
    result['released'] = False
    (args.release.parent/'READY').unlink(missing_ok=True)
    (args.release/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    pool = Pool()
    pool.seen.update(result['page']['verified_candidates'])
    pool.failures.update(result['page']['mismatches'])
    for split in ('train','exam'):
        for line in (args.release/f'page_{split}.jsonl').open():
            row = json.loads(line)
            pool.rows[split,row['subtype']].append(row)
            pool.sampling_seen[split,row['subtype']] += 1
            pool.identities.add(row['id'])
    owners = {s:set().union(*(set(result[n]['splits'][s]['map_ids']) for n in ('page','map'))) for s in ('train','exam')}
    adapter = NativeStrategicAdapter(release_path('FIELDS_COMPLETE_LOCAL_ENG', 'local/eng'))
    for i,record in enumerate(result['sources']):
        folder = freeze(args.source,record['key'],args.release.parent/'input-cache')
        graphs = {}
        act_ids = defaultdict(set)
        with gzip.open(folder/'decisions.jsonl.gz','rt') as stream:
            for row in map(json.loads,stream):
                if bad_raw(row):
                    continue
                key = (row['map']['act']+1,digest(row['map']))
                if key not in graphs:
                    graphs[key] = graph_digest(adapter.graph(row,set()))
                act_ids[key[0]].add(graphs[key])
        split = record['split']
        for act,q in questions(args.source,record,adapter,diagnostics=folder):
            if q[1] not in KINDS or act_ids[act] & owners['exam' if split=='train' else 'train']:
                continue
            owners[split].update(act_ids[act])
            pool.add(split,{'seed':record['seed'],'character':record['character'],'act':act,'source':str(folder/'decisions.jsonl.gz'),'map_ids':sorted(act_ids[act])},q)
        print(f'补齐字段 {i+1}/{len(result["sources"])}',flush=True)
    stage = args.release/'fields-stage'
    stage.mkdir()
    result['page'],examples = publish(pool,'page',stage,result['page']['splits']['train']['count'],result['page']['splits']['exam']['count'],load(args.weights) if args.weights else {},args.tokenizer)
    for split in ('train','exam'):
        shutil.move(str(stage/f'page_{split}.jsonl'),args.release/f'page_{split}.jsonl')
    maps = {s:set().union(*(set(result[n]['splits'][s]['map_ids']) for n in ('page','map'))) for s in ('train','exam')}
    seeds = {s:set().union(*(set(result[n]['splits'][s]['seeds']) for n in ('page','map'))) for s in ('train','exam')}
    assert not maps['train'] & maps['exam'] and not seeds['train'] & seeds['exam']
    excluded = set(map(str,load(args.exclusions or args.source/'exclusions.json')['excluded_seeds']))
    assert not (seeds['train'] | seeds['exam']) & excluded
    check = audit(args.release)
    assert not check['failures']
    result['visible_page_audit']['checked'] = sum(check['checked'].values())
    examples += [r for r in load(args.release/'samples100.json') if r['subtype'] in result['map']['splits'][r['split']]['types']]
    assert len(examples)==100
    result['fields_completed'] = True
    result['released'] = True
    (args.release/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    (args.release/'samples100.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
    (args.release/'visible-audit.json').write_text(json.dumps(check,ensure_ascii=False,indent=2))
    write_report(result,examples,args.report,args.release)
    print('页面字段补齐完成',flush=True)


if __name__=='__main__':
    main()
