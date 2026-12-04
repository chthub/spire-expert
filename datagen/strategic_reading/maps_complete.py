"""以正式完整页面渲染重建读图题；沿用已冻结的整局与独立地图分割。"""

from release_config import path as release_path
import argparse
import gzip
import json
import shutil
from pathlib import Path

from datagen.strategic_reading import map_extra, maps
from datagen.strategic_reading.build import Pool, graph_digest, load, publish
from datagen.strategic_reading.pages import bad_raw
from datagen.strategic_reading.report import write_report
from datagen.strategic_reading.sources import freeze
from sim.native_strategic import NativeStrategicAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--release', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--exclusions', type=Path)
    parser.add_argument('--tokenizer', type=Path, default=release_path('MAPS_COMPLETE_LOCAL_TOKENIZER_JSON', 'local/tokenizer.json'))
    args = parser.parse_args()
    result = load(args.release / 'summary.json')
    assert result['vocabulary_completed']
    result['released'] = False
    (args.release / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    owners = {s: set().union(*(set(result[name]['splits'][s]['map_ids']) for name in ('page', 'map'))) for s in ('train', 'exam')}
    seen = set()
    pool = Pool()
    records = []
    adapter = NativeStrategicAdapter(release_path('MAPS_COMPLETE_LOCAL_ENG', 'local/eng'))
    def offer(graph, meta, split):
        mid = graph_digest(graph)
        if mid in owners['exam' if split == 'train' else 'train'] or mid in seen:
            return
        seen.add(mid)
        owners[split].add(mid)
        meta = {**meta, 'map_id': mid}
        records.append({**meta, 'split': split})
        for q in maps.questions(graph):
            pool.add(split, meta, q)
        for q in map_extra.questions(graph):
            pool.add(split, meta, q)
    for i, record in enumerate(result['sources']):
        folder = freeze(args.source, record['key'], args.release.parent / 'input-cache')
        acts = set()
        with gzip.open(folder / 'decisions.jsonl.gz', 'rt') as stream:
            for row in map(json.loads, stream):
                act = row['map']['act'] + 1
                if act in acts or bad_raw(row):
                    continue
                acts.add(act)
                offer(adapter.graph(row, set()), {'seed': record['seed'], 'character': record['character'], 'act': act, 'origin': 'real'}, record['split'])
        print(f'正式地图 {i + 1}/{len(result["sources"])}', flush=True)
    for i, record in enumerate(result['synthetic_maps']):
        graph = maps.generated(int(record['seed']), record['character'].title(), record['act'])
        offer(graph, record, record['split'])
        print(f'独立地图 {i + 1}/{len(result["synthetic_maps"])}', flush=True)
    stage = args.release / 'maps-stage'
    generation = 1
    while stage.exists():
        generation += 1
        stage = args.release / f'maps-stage-{generation}'
    stage.mkdir()
    stats, examples = publish(pool, 'map', stage, result['map']['splits']['train']['count'], result['map']['splits']['exam']['count'], load(args.weights) if args.weights else {}, args.tokenizer)
    for split in ('train', 'exam'):
        shutil.move(str(stage / f'map_{split}.jsonl'), args.release / f'map_{split}.jsonl')
    result['map'] = stats
    result['maps_used'] = records
    seed_sets = {s: set().union(*(set(result[name]['splits'][s]['seeds']) for name in ('page', 'map'))) for s in ('train', 'exam')}
    map_sets = {s: set().union(*(set(result[name]['splits'][s]['map_ids']) for name in ('page', 'map'))) for s in ('train', 'exam')}
    excluded = set(map(str, load(args.exclusions or args.source / 'exclusions.json')['excluded_seeds'])) | set(map(str, range(20)))
    assert not seed_sets['train'] & seed_sets['exam']
    assert not map_sets['train'] & map_sets['exam']
    assert not (seed_sets['train'] | seed_sets['exam']) & excluded
    result['cross_dataset_map_overlap'] = 0
    result['maps_full_rendering'] = True
    result['released'] = True
    old_examples = load(args.release / 'samples100.json')
    examples = old_examples[:50] + examples
    assert len(examples) == 100
    (args.release / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    (args.release / 'samples100.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2))
    write_report(result, examples, args.report, args.release)
    print('正式地图题发布完成', flush=True)


if __name__ == '__main__':
    main()
