"""补齐稀有读页题、复查隔离并发布新目录；不会覆盖已有题库。"""

from release_config import path as release_path
import argparse
import gzip
import json
from pathlib import Path

from datagen.strategic_reading import map_extra, maps, pages, supplement
from datagen.strategic_reading.build import Pool, graph_digest, load, publish
from datagen.strategic_reading.execution import questions as execution_questions
from sim.native_strategic import NativeStrategicAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--tokenizer', type=Path, default=release_path('FINALIZE_LOCAL_TOKENIZER_JSON', 'local/tokenizer.json'))
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--exclusions', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('发布目录已存在')
    summary = load(args.stage / 'summary.json')
    args.output.mkdir(parents=True)
    pools = {'page': Pool(), 'map': Pool()}
    for name, pool in pools.items():
        pool.seen.update(summary[name]['verified_candidates'])
        pool.failures.update(summary[name]['mismatches'])
        for split in ('train', 'exam'):
            with (args.stage / f'{name}_{split}.jsonl').open() as stream:
                for line in stream:
                    row = json.loads(line)
                    # 真实对话题重建时补齐幕数，删除阶段文件中幕数为0的旧条目。
                    if row['act'] == 0 or (name == 'map' and row.get('origin') == 'generated'):
                        continue
                    pool.rows[split, row['subtype']].append(row)
                    pool.sampling_seen[split, row['subtype']] += 1
                    pool.identities.add(row['id'])
    adapter = NativeStrategicAdapter(release_path('FINALIZE_LOCAL_ENG', 'local/eng'))
    errors = []
    execution_splits = set()
    for i, record in enumerate(summary['sources']):
        split = record['split']
        viewer_path = args.source / 'runs' / record['character'] / record['key'].split('-')[2] / record['seed'] / 'dialogue.json'
        viewer = load(viewer_path)
        meta = {'seed': record['seed'], 'character': record['character'], 'source': str(viewer_path)}
        from datagen.strategic_reading.sources import freeze
        diagnostics = freeze(args.source, record['key'], args.stage / 'input-cache')
        with gzip.open(diagnostics / 'decisions.jsonl.gz', 'rt') as stream:
            raw = {r['step']: r for r in map(json.loads, stream)}
        for q in pages.dialogue_questions(viewer, raw, with_act=True, adapter=adapter):
            pools['page'].add(split, {**meta, 'act': q[-1]}, q[:-1])
        try:
            for act, q in supplement.questions(args.source, record, adapter, diagnostics=diagnostics):
                pools['page'].add(split, {**meta, 'act': act}, q)
        except (ValueError, KeyError, TypeError, AssertionError) as exc:
            errors.append([record['key'], type(exc).__name__, str(exc)])
        if split not in execution_splits and record['character'] == 'IRONCLAD':
            for q in execution_questions(args.source, viewer, adapter, args.output / 'clone-hosts', limit=1, diagnostics=diagnostics):
                pools['page'].add(split, {**meta, 'act': 1}, q)
            execution_splits.add(split)
        print(f'补充 {i + 1}/{len(summary["sources"])}', flush=True)
    # 与阶段生成地图相同，分割完全由来源清单决定。
    synthetic = []
    for index, record in enumerate(summary['synthetic_maps']):
        graph = maps.generated(int(record['seed']), record['character'].title(), record['act'])
        record = {**record, 'map_id': graph_digest(graph)}
        split = record.get('split', 'exam' if index // 15 % 10 == 0 else 'train')
        synthetic.append({**record, 'split': split})
        for q in maps.questions(graph):
            pools['map'].add(split, record, q)
        for q in map_extra.questions(graph):
            pools['map'].add(split, record, q)
        print(f'复核生成图 {index + 1}/{len(summary["synthetic_maps"])}', flush=True)
    result = {k: summary[k] for k in ('sources', 'synthetic_maps', 'excluded_rooms', 'vocabulary', 'fields', 'stops')}
    result['seed_assignments'] = summary.get('seed_assignments', {r['seed']: r['split'] for r in summary['sources']})
    result['synthetic_maps'] = synthetic
    result['stage_errors'] = summary['errors']
    result['supplement_errors'] = errors
    weights = load(args.weights) if args.weights else {}
    examples = []
    for name, pool in pools.items():
        train = summary[name]['splits']['train']['count']
        exam = summary[name]['splits']['exam']['count']
        result[name], sample = publish(pool, name, args.output, train, exam, weights, args.tokenizer)
        examples.extend(sample)
    forbidden = set(map(str, load(args.exclusions or args.source / 'exclusions.json')['excluded_seeds']))
    all_sets = {split: set().union(*(set(result[name]['splits'][split]['seeds']) for name in ('page', 'map'))) for split in ('train', 'exam')}
    assert not all_sets['train'] & all_sets['exam']
    assert not (all_sets['train'] | all_sets['exam']) & forbidden
    result['cross_dataset_seed_overlap'] = len(all_sets['train'] & all_sets['exam'])
    result['released'] = True
    (args.output / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    (args.output / 'samples100.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2))
    lines = ['# 局外读页与读图 v1', '', '包含训练区真实页面、工具回执和独立生成地图；排除整局评测种子及两处已知缺陷房间。', '',
             '每条为user/assistant问答，system留空、tools为空、supervise=[1]；种子、角色、幕、类型和来源仅作离线元数据。', '',
             '答案为紧凑JSON或短文本，数值答案独占末行。Qwen3.8-27B tokenizer统计user与assistant原文，不含空system或聊天模板。', '',
             '## 数据', '', '| 数据 | 训练 | 考试 |', '|---|---:|---:|']
    for name in ('page', 'map'):
        lines.append(f'| {name} | {result[name]["splits"]["train"]["count"]} | {result[name]["splits"]["exam"]["count"]} |')
    lines += ['', '`summary.json`保存题型、角色、幕、难度、token分布、种子与地图ID；`samples100.json`为固定随机种子的100条可读样例。',
              '', '主入口：`python -m datagen.strategic_reading.run --source SOURCE --output NEW_DIRECTORY`；必须在native-strategy工作树运行。',
              '', '每次使用新目录。`stage/`保留候选阶段及诊断，`release/`是发布文件；未出现release/summary.json中released=true时不可取用。']
    (args.output / 'README.md').write_text('\n'.join(lines) + '\n')
    if args.report:
        from datagen.strategic_reading.report import write_report
        write_report(result, examples, args.report, args.output)
    print('发布完成：' + str(args.output), flush=True)


if __name__ == '__main__':
    main()
