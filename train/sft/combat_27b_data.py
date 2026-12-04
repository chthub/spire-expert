"""锁定 4B 抽样、重查整局隔离，用 27B 原生模板分词，不截断。"""

from release_config import path as release_path
import argparse
import hashlib
import json
import os
import random
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import exclusion, rows
from train.sft.combat_mixed_data import (
    consequence_rows,
    dump,
    knowledge_validation,
    make_plan,
)
from train.sft.combat_tools_train import encode_row, init_encoder
from train.sft.knowledge_27b import NoThinkTokenizer
from train.sft.knowledge_data import tokenize_row

HOME = release_path('INPUT_ROOT', '.')
WT = HOME
COMBAT = release_path('COMBAT_DATA_ROOT', '.')
KNOW = release_path('KNOWLEDGE', 'data/knowledge/v0/merged_v10')
ROOT = release_path('COMBAT_OUTPUT', 'outputs/training-27b')
MODEL = release_path('MODEL', 'models/Qwen3.8-27B')
PROBE = COMBAT / 'outputs/combat-rl/probe'
GENERAL = HOME / 'data/eval/general_regression_v1/questions.jsonl'
DATA = COMBAT / 'data/combat_tools'
STABLE = COMBAT / 'outputs/combat-tools/stable'
MIXED = COMBAT / 'outputs/combat-tools/mixed4b'
EXPECTED = {'知识': 159802, '工具': 10000, '读页 v1': 23140, '后果 v2': 28290}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical_question(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def run_key(name):
    seed, role, _ = name.removesuffix('.jsonl').split('-')
    return role, int(seed)


def checked_rows(path, split, allowed):
    seen = set()
    for row in rows(path):
        key = row['id']
        if key in seen or row['split'] != split or key.split('/')[0] + '.jsonl' not in allowed:
            raise ValueError(f'{path} 切分、来源或 ID 异常：{key}')
        seen.add(key)
        yield row


def knowledge_feature(row):
    from train.sft import combat_tools_train

    return tokenize_row(row, NoThinkTokenizer(combat_tools_train._TOKENIZER), 32768)


def prepare(root, workers):
    from transformers import AutoTokenizer

    root.mkdir(parents=True, exist_ok=True)
    paths = {
        'sources': DATA / 'v1/sources.json', '知识': KNOW / 'qa.jsonl', '工具': DATA / 'v1/train.jsonl',
        '读页 v1': DATA / 'page_qa_v1/train.jsonl', '后果 v2': DATA / 'page_qa_v2/train.jsonl',
        'v1 留出': DATA / 'page_qa_v1/holdout.jsonl', 'v2 留出': DATA / 'page_qa_v2/holdout.jsonl',
        'v2 验收': DATA / 'page_qa_v2/acceptance.json', '工具行号': MIXED / 'tool-indices.json',
        '工具验证': STABLE / 'validation-tool.jsonl', '读页验证': STABLE / 'validation-page_qa.jsonl',
        '闭卷': KNOW / 'exam.jsonl', '新增事件': KNOW / 'v10_delta_exam.jsonl',
        '真标准题': HOME / 'data/eval/gold_v1/draft.jsonl',
        '稳健性': KNOW.parent / 'robust_v1/exam.jsonl', '通用回归': GENERAL,
        'RL': PROBE / 'encounters/rl-split/validation-v1.json',
        '事件': PROBE / 'encounters/event-pool/validation-v1.json',
    }
    manifest = read(paths['sources'])
    frozen = manifest['exclusion']
    current, sweep, panel_keys = exclusion()
    worlds = set(range(20)) | {913, 914}
    panel = {tuple(x) for x in frozen['excluded']}
    if (current != panel or sweep != frozen['sweep'] or panel_keys != frozen['panel'] or
            set(frozen['reserved_seeds'] + frozen['world_seeds']) != worlds):
        raise ValueError('当前冻结入场来源与 4B 清单不一致')
    # 另外锁定 RL 两个验证池，但允许在线验证使用与 RL 同属留出的局。
    entries = read(paths['RL'])['entries'] + read(paths['事件'])['entries']
    rl = {(e['character'], e['run_seed']) for e in entries}
    rl_worlds = {w for e in entries for w in e['worlds']}
    if sum(len(e['worlds']) for e in entries) != 1513:
        raise ValueError('RL 评测题量变化')
    train, held = (set(manifest[k]) for k in ('runs', 'holdout_runs'))
    train_keys, hold_keys = ({run_key(n) for n in group} for group in (train, held))
    if (train_keys & (hold_keys | panel | rl) or hold_keys & panel or
            any(s in worlds | rl_worlds for _, s in train_keys) or any(s in worlds for _, s in hold_keys)):
        raise ValueError('工具或读页来源整局未隔离')
    selected = read(paths['工具行号'])
    order = list(range(64453))
    random.Random(42).shuffle(order)
    if selected != sorted(order[:10000]):
        raise ValueError('工具抽样与稳定 B 档不一致')
    tools = list(checked_rows(paths['工具'], 'train', train))
    if len(tools) != len(order):
        raise ValueError('工具原始文件行数发生变化')
    tools = [tools[i] for i in selected]
    for _ in checked_rows(paths['v1 留出'], 'holdout', held):
        pass
    accepted = read(paths['v2 验收'])
    expected_v2 = {k: accepted[k]['后果题'] for k in ('train', 'holdout')}
    if sum(expected_v2['holdout'].values()) != 2229:
        raise ValueError('v2 留出题量不符')
    for _ in consequence_rows(paths['v2 留出'], 'holdout', held, expected_v2['holdout']):
        pass
    forbidden_ids, forbidden_questions, forbidden_counts = set(), set(), {}
    for k in ('真标准题', '稳健性', '通用回归'):
        field = 'qid' if k == '真标准题' else 'id'
        protected = list(rows(paths[k]))
        forbidden_counts[k] = len(protected)
        forbidden_ids.update(r[field] for r in protected)
        forbidden_questions.update(canonical_question(r['question']) for r in protected)
    knowledge_excluded = worlds | rl_worlds | {s for _, s in panel | rl}
    know_ids = set()
    entrance = Counter()

    def knowledge_rows():
        for row in rows(paths['知识']):
            m, key = row['metadata'], row['id']
            if (key in know_ids or key in forbidden_ids or
                    canonical_question(row['prompt'][-1]['content']) in forbidden_questions or
                    ('seed' in m and int(m['seed']) in knowledge_excluded)):
                raise ValueError(f'知识训练 ID 或来源违规：{key}')
            know_ids.add(key)
            if 'entrance' in m:
                entrance[json.dumps(m['entrance'], sort_keys=True)] += 1
            yield row

    tk = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    validation = {k: list(checked_rows(paths[k], 'holdout', held)) for k in ('工具验证', '读页验证')}
    validation['知识验证'] = knowledge_validation(paths['闭卷'])
    if {len(v) for v in validation.values()} != {300}:
        raise ValueError('在线验证须各 300 条')
    print('开始用 27B 分词', flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context('fork'), initializer=init_encoder, initargs=(tk,)) as pool:
        vectors = {}
        for name, source, fn in (
            ('工具', tools, encode_row), ('知识', knowledge_rows(), knowledge_feature),
            ('读页 v1', checked_rows(paths['读页 v1'], 'train', train), encode_row),
            ('后果 v2', consequence_rows(paths['后果 v2'], 'train', train, expected_v2['train']), encode_row),
        ):
            vectors[name] = list(pool.map(fn, source, chunksize=64))
            if len(vectors[name]) != EXPECTED[name]:
                raise ValueError(f'{name} 题量不符')
            print(name, len(vectors[name]), flush=True)
        val = {k: list(pool.map(encode_row, data, chunksize=24)) for k, data in validation.items()}
    plans = {}
    for n in (2, 3):
        recipe = {'知识': n, '工具': 2, '读页 v1': 1, '后果 v2': 1}
        _, _, plan = make_plan(vectors, recipe)
        plans[str(n)] = plan | {'recipe': recipe}
    unique = {k: {'longest': max(len(r['input_ids']) for r in v),
                  'oversize': sum(len(r['input_ids']) > 4096 for r in v)} for k, v in vectors.items()}
    dump(root / 'features.pkl', (vectors, val, tk.pad_token_id))
    dump(root / 'plan.json', {'recipes': plans, 'unique': unique, 'features_sha256': digest(root / 'features.pkl'),
                              'inputs_sha256': {k: digest(p) for k, p in paths.items()},
                              'validation_ids': {k: [r['id'] for r in v] for k, v in validation.items()},
                              'isolation': {'train_role_seed': len(train_keys), 'holdout_role_seed': len(hold_keys),
                                            'rl_role_seed': len(rl), 'rl_entries': len(entries),
                                            'rl_eval_worlds': len(rl_worlds), 'knowledge_entrance_values': len(entrance),
                                            'protected_question_counts': forbidden_counts}})
    print('计划已保存', flush=True)


if __name__ == '__main__':
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--workers', type=int, default=28)
    args = parser.parse_args()
    prepare(args.root, args.workers)
