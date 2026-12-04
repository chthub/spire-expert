"""统一训练自动隔离核对，并从旧编码中重抽满足新留出规则的回放。"""

from release_config import path as release_path
import json
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np

from train.sft.combat_27b_data import (
    DATA,
    KNOW,
    MIXED,
    PROBE,
    canonical_question,
    digest,
)
from train.sft.unified_data import LOCAL, READING, TEACHER, lines, load, sample_tokens
from train.sft.unified_protocol import held_out, reading_split_key


def main():
    if (LOCAL / 'DATA-FROZEN').exists():
        raise FileExistsError('训练数据已冻结')
    rng = random.Random(20261129)
    old = release_path('UNIFIED_AUDIT_OUTPUTS_COMBAT_27B', 'outputs/training-27b')
    plan = load(old / 'plan.json')
    if digest(old / 'features.pkl') != plan['features_sha256']:
        raise ValueError('旧编码变化')
    with (old / 'features.pkl').open('rb') as stream:
        original, _, _ = pickle.load(stream)
    with (LOCAL / 'features.pkl').open('rb') as stream:
        vectors, pad = pickle.load(stream)
    with (LOCAL / 'raw.pkl').open('rb') as stream:
        raw = pickle.load(stream)
    manifest = load(DATA / 'v1/sources.json')
    blocked = set(range(20)) | {913, 914}
    blocked.update(seed for _, seed in manifest['exclusion']['excluded'])
    for file in ('encounters/rl-split/validation-v1.json', 'encounters/event-pool/validation-v1.json'):
        for entry in load(PROBE / file)['entries']:
            blocked.add(entry['run_seed'])
            blocked.update(entry['worlds'])
    blocked_strings = {str(x) for x in blocked}
    strategic_blocked = set(load(TEACHER / 'exclusions.json')['excluded_seeds'])
    blocked_ids, blocked_questions = set(), set()
    for name in ('真标准题', '稳健性', '通用回归'):
        # 旧计划已锁定这些文件；从固定源读取实际题目再核对。
        paths = {'真标准题': release_path('UNIFIED_AUDIT_LOCAL_DRAFT_JSONL', 'local/draft.jsonl'),
                 '稳健性': KNOW.parent / 'robust_v1/exam.jsonl',
                 '通用回归': release_path('UNIFIED_AUDIT_LOCAL_QUESTIONS_JSONL', 'local/questions.jsonl')}
        for row in lines(paths[name]):
            blocked_ids.add(row.get('id', row.get('qid')))
            blocked_questions.add(canonical_question(row['question']))
    exams = [r for file in ('page_exam.jsonl', 'map_exam.jsonl') for r in lines(READING / file)]
    exam_ids = {r['id'] for r in exams}
    exam_games = {r['seed'] for r in exams if r['origin'] == 'source'}
    exam_maps = {r['map_id'] for r in exams if r['map_id'] is not None}
    report: dict[str, Any] = {'overlap': {'reserved_seeds': 0, 'strategic_exclusions': 0, 'sha256_holdout': 0,
                          'protected_ids_or_questions': 0, 'reading_exam': 0, 'reading_exam_ids': 0,
                          'reading_exam_games': 0, 'reading_exam_maps': 0}, 'excluded_replay': {}}

    def eligible(row, name):
        seed = row.get('run_seed', row.get('seed', row.get('metadata', {}).get('seed')))
        if seed is None and name in ('工具', '读页 v1', '后果 v2'):
            seed = row['id'].split('-')[0]
        if seed is not None and (str(seed) in strategic_blocked or str(seed) in blocked_strings or held_out(str(seed))):
            return False
        world = row.get('world_seed', row.get('metadata', {}).get('world_seed'))
        if world is not None and str(world) in blocked_strings:
            return False
        if row.get('id') in blocked_ids:
            raise ValueError(f'保留题 ID：{row["id"]}')
        if name == '知识' and canonical_question(row['prompt'][-1]['content']) in blocked_questions:
            raise ValueError('知识训练与保留题原文重叠')
        return True

    paths = {'知识': KNOW / 'qa.jsonl', '工具': DATA / 'v1/train.jsonl',
             '读页 v1': DATA / 'page_qa_v1/train.jsonl', '后果 v2': DATA / 'page_qa_v2/train.jsonl'}
    full = {}
    for name, path in paths.items():
        if digest(path) != plan['inputs_sha256'][name]:
            raise ValueError(f'回放原始文件变化：{name}')
        rows = list(lines(path))
        if name == '工具':
            indices = load(MIXED / 'tool-indices.json')
            rows = [rows[i] for i in indices]
        elif name == '后果 v2':
            rows = [row for row in rows if '/后果/' in row['id']]
        if len(rows) != len(original[name]):
            raise ValueError(f'回放元数据未与编码逐行对齐：{name}')
        pairs = [(row, v) for row, v in zip(rows, original[name], strict=True) if eligible(row, name)]
        report['excluded_replay'][name] = len(rows) - len(pairs)
        full[name] = pairs
    prepared = release_path('UNIFIED_AUDIT_OUTPUTS_COMBAT_27B_FORMAL_6PLUS6_R2_TRAIN_FORMAL_RUN_PREPARED', 'outputs/training-27b/formal-6plus6-r2/train/formal-run/prepared')
    meta = load(prepared / 'meta.json')
    selected = prepared.parents[2] / 'combined-selection/selected.jsonl'
    if digest(selected) != meta['signature']['selected_sha256']:
        raise ValueError('R2 选样文件变化')
    ids = np.memmap(prepared / 'tokens.i32', dtype='<i4', mode='r')
    mask = np.memmap(prepared / 'mask.u8', dtype='u1', mode='r')
    rows = [r for r in lines(selected) if r['id'] not in set(meta['query_only_ids'])]
    if len(rows) != len(meta['offsets']) - 1:
        raise ValueError('R2 行与编码数量不同')
    full['R2'] = []
    for row, a, b in zip(rows, meta['offsets'], meta['offsets'][1:], strict=False):
        if eligible(row, 'R2'):
            full['R2'].append((row, {'input_ids': ids[a:b].tolist(), 'completion_mask': mask[a:b].tolist()}))
    report['excluded_replay']['R2'] = len(rows) - len(full['R2'])
    picked = sample_tokens(full['知识'], 9_750_000, rng)
    vectors['规则知识'] = [x[-1] for x in picked]
    raw['规则知识'] = [x[0] for x in picked]
    replay = {name: full[name] * (2 if name == '工具' else 1) for name in ('R2', '工具', '读页 v1', '后果 v2')}
    total = sum(len(v['input_ids']) for group in replay.values() for _, v in group)
    for name, group in replay.items():
        budget = 15_000_000 * sum(len(v['input_ids']) for _, v in group) / total
        picked = sample_tokens(group, budget, rng)
        vectors['局内/' + name] = [x[-1] for x in picked]
        raw['局内/' + name] = [x[0] for x in picked]
    for name, rows in raw.items():
        for row in rows:
            report['overlap']['reading_exam_ids'] += int(row['id'] in exam_ids)
            if name in ('局外', '读图', '局外读页'):
                seed = row['seed']
                if row.get('origin') != 'generated':
                    report['overlap']['reading_exam_games'] += int(seed in exam_games)
                if name in ('读图', '局外读页') and row.get('map_id') is not None:
                    report['overlap']['reading_exam_maps'] += int(row['map_id'] in exam_maps)
                report['overlap']['reserved_seeds'] += int(seed in blocked_strings)
                report['overlap']['strategic_exclusions'] += int(seed in strategic_blocked)
                split_key = reading_split_key(row) if name in ('读图', '局外读页') else seed
                report['overlap']['sha256_holdout'] += int(held_out(split_key))
                report['overlap']['reading_exam'] += int(row['split'] != 'train')
            elif not eligible(row, '知识' if name == '规则知识' else name.split('/')[-1]):
                raise ValueError('抽样后回放来源仍不合格')
    if any(report['overlap'].values()):
        raise ValueError(report)
    report['sources'] = {name: {'rows': len(group), 'tokens': sum(len(x['input_ids']) for x in group),
                                       'supervised': sum(sum(x['completion_mask'][1:]) for x in group)}
                         for name, group in vectors.items()}
    for filename, value in [('features.pkl', (vectors, pad)), ('raw.pkl', raw)]:
        with (LOCAL / (filename + '.partial')).open('wb') as stream:
            pickle.dump(value, stream, protocol=5)
        (LOCAL / (filename + '.partial')).replace(LOCAL / filename)
    report['features_sha256'] = digest(LOCAL / 'features.pkl')
    (LOCAL / 'isolation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
