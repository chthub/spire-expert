"""第二阶段数据：复用 B 档抽样，各来源独立验收和计量。"""

from release_config import path as release_path
import argparse
import json
import pickle
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import rows
from eval.knowledge_exam import (
    build_messages,
    grade_question,
    load_questions,
    mock_completion,
)
from train.sft.combat_tools_stable_data import BASE, BUDGET, DATA, SEED, grouped_plan
from train.sft.combat_tools_train import encode_row, init_encoder
from train.sft.knowledge_data import tokenize_row

ROOT = release_path('COMBAT_MIXED_DATA_OUTPUTS_COMBAT_TOOLS_MIXED4B', 'outputs/combat-tools/mixed4b')
STABLE = release_path('COMBAT_MIXED_DATA_OUTPUTS_COMBAT_TOOLS_STABLE', 'outputs/combat-tools/stable')
KNOWLEDGE = release_path('COMBAT_MIXED_DATA_LOCAL_MERGED_V8', 'local/merged_v8')
V2 = release_path('COMBAT_MIXED_DATA_DATA_COMBAT_TOOLS_PAGE_QA_V2', 'data/combat_tools/page_qa_v2')
RECIPES = {'M1': {'知识': 3, '工具': 2, '读页 v1': 1}, 'M2': {'工具': 2, '读页 v1': 1}, 'M3': {'知识': 3}}


def dump(path, data):
    tmp = path.with_suffix('.partial')
    if path.suffix == '.pkl':
        with tmp.open('wb') as f:
            pickle.dump(data, f, protocol=5)
    else:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def load(path):
    with path.open('rb') as f:
        return pickle.load(f)


def knowledge_feature(row):
    from train.sft import combat_tools_train

    return tokenize_row(row, combat_tools_train._TOKENIZER, 32768)


def knowledge_rows(path, exclusion):
    excluded = {tuple(x) for x in exclusion['excluded']}
    blocked = set(exclusion['reserved_seeds']) | set(exclusion['world_seeds'])
    source_seeds = {seed for _, seed in excluded}
    seen = set()
    for row in rows(path):
        meta = row['metadata']
        if row['id'] in seen:
            raise ValueError('知识训练 ID 重复')
        seen.add(row['id'])
        if 'seed' in meta:
            seed = int(meta['seed'])
            if seed in blocked or seed in source_seeds:
                raise ValueError(f'知识训练引用了评测种子或入场整局：{row["id"]}')
        yield row


def knowledge_validation(path):
    rng = random.Random(SEED)
    items = [item for item in load_questions(path) if 'answer' in item]
    result = []
    for item in rng.sample(items, 300):
        text = mock_completion(item, 'perfect').content
        if not grade_question(text, item)['correct']:
            raise ValueError(f'知识验证题的金标与严格协议不一致：{item["id"]}')
        prompt = build_messages(item)
        result.append({'id': item['id'], 'messages': prompt + [{'role': 'assistant', 'content': text}],
                       'tools': [], 'supervise': [len(prompt)]})
    return result


def base_features(root, pool):
    cache = root / 'base.pkl'
    if cache.exists():
        vectors, validation, pad = load(cache)
        val = knowledge_validation(KNOWLEDGE / 'exam.jsonl')
        validation['knowledge'] = list(pool.map(encode_row, val, chunksize=24))
        dump(root / 'validation-knowledge-ids.json', [r['id'] for r in val])
        return vectors, validation, pad
    tools, page, validation, indices, pad = load(Path((STABLE / 'features.path').read_text().strip()))
    expected = list(range(64453))
    random.Random(SEED).shuffle(expected)
    assert indices == expected and len(tools) == len(indices) and len(page) == 23140
    selected = sorted(indices[:10000])
    tools = [tools[i] for i in selected]
    sources = json.loads((DATA / 'sources.json').read_text())
    train_runs = set(sources['runs'])
    holdout_runs = set(sources['holdout_runs'])
    assert not train_runs & holdout_runs
    excluded = {tuple(x) for x in sources['exclusion']['excluded']}
    blocked = set(sources['exclusion']['reserved_seeds'] + sources['exclusion']['world_seeds'])
    for name in train_runs | holdout_runs:
        seed, role, _ = name.removesuffix('.jsonl').split('-')
        assert int(seed) not in blocked and (role, int(seed)) not in excluded
    for key, path, allowed in (
        ('train', DATA / 'train.jsonl', train_runs),
        ('train', release_path('COMBAT_MIXED_DATA_DATA_COMBAT_TOOLS_PAGE_QA_V1_TRAIN_JSONL', 'data/combat_tools/page_qa_v1/train.jsonl'), train_runs),
        ('holdout', STABLE / 'validation-tool.jsonl', holdout_runs),
        ('holdout', STABLE / 'validation-page_qa.jsonl', holdout_runs),
    ):
        assert all(r['split'] == key and r['id'].split('/')[0] + '.jsonl' in allowed for r in rows(path))
    dump(root / 'tool-indices.json', selected)
    print('工具抽样和整局隔离已核对，开始知识分词', flush=True)
    knowledge = list(pool.map(knowledge_feature, knowledge_rows(KNOWLEDGE / 'qa.jsonl', sources['exclusion']), chunksize=128))
    assert len(knowledge) == 158418
    val = knowledge_validation(KNOWLEDGE / 'exam.jsonl')
    dump(root / 'validation-knowledge-ids.json', [r['id'] for r in val])
    validation['knowledge'] = list(pool.map(encode_row, val, chunksize=24))
    assert {len(x) for x in validation.values()} == {300}
    data = {'知识': knowledge, '工具': tools, '读页 v1': page}, validation, pad
    dump(cache, data)
    return data


def make_plan(vectors, recipe):
    """同一随机排列混合各来源的实际曝光次数，不在训练后半段切换任务。"""
    mixed, stats = [], {}
    for name, repeats in recipe.items():
        data = vectors[name]
        lengths = [len(x['input_ids']) for x in data]
        metrics = [sum(x['completion_mask'][1:]) for x in data]
        if not lengths or min(metrics) < 1 or max(lengths) > 32768:
            raise ValueError(f'{name} 有空样本或超长样本')
        mixed.extend(data * repeats)
        stats[name] = {'unique': len(data), 'repeats': repeats, 'rows': len(data)*repeats,
                           'tokens': sum(lengths)*repeats, 'supervised': sum(metrics)*repeats,
                           'oversize': sum(n > BUDGET for n in lengths)*repeats, 'truncated': 0}
    total_supervised = sum(x['supervised'] for x in stats.values())
    for item in stats.values():
        item['share'] = item['supervised'] / total_supervised
    plan = list(grouped_plan([len(x['input_ids']) for x in mixed], 1))
    return mixed, plan, {'sources': stats, 'updates': len(plan), 'warmup': max(100, round(len(plan)*.05)),
                             'microbatches': sum(map(len, plan))}


def consequence_rows(path, split, runs, expected):
    """只取十二型新增题；稀有词限额不替代整局隔离和题量核对。"""
    seen, counts = set(), Counter()
    for row in rows(path):
        key = row['id']
        if key in seen or row['split'] != split or key.split('/')[0] + '.jsonl' not in runs:
            raise ValueError(f'后果题 ID 重复、切分不符或来源违规：{key}')
        seen.add(key)
        if '/后果/' in key:
            counts[row['subtype']] += 1
            yield row
    if counts != expected:
        raise ValueError(f'后果题 {split} 题量与独立验收不一致')


def extra_features(root, pool, *, use_frozen_v2=False):
    acceptance = V2 / 'acceptance.json'
    if not acceptance.is_file():
        return None
    accepted = json.loads(acceptance.read_text())
    summary = json.loads((V2 / 'summary.json').read_text())
    deficits = {w: scores for w, scores in summary['train']['低于200'].items()}
    status = {'题型不足': {k: v['题型不足'] for k, v in accepted.items()}, '结构词不足': deficits,
              '各型训练覆盖的角色进阶': {k: len(v) for k, v in accepted['train']['角色进阶'].items()}}
    status['原覆盖目标达成'] = not any(status['题型不足'].values()) and not deficits and all(
        value == 15 for value in status['各型训练覆盖的角色进阶'].values())
    if not (use_frozen_v2 or status['原覆盖目标达成']):
        dump(root / 'v2-gate.json', status | {'通过': False})
        return None
    sources = json.loads((DATA / 'sources.json').read_text())
    train, holdout = (set(sources[k]) for k in ('runs', 'holdout_runs'))
    excluded = {tuple(x) for x in sources['exclusion']['excluded']}
    blocked = set(sources['exclusion']['reserved_seeds'] + sources['exclusion']['world_seeds'])
    if train & holdout or any(int(seed) in blocked or (role, int(seed)) in excluded
                              for seed, role, _ in (name.split('-') for name in train | holdout)):
        raise ValueError('后果题来源整局未隔离')
    expected = {split: accepted[split]['后果题'] for split in ('train', 'holdout')}
    if use_frozen_v2 and [sum(c.values()) for c in expected.values()] != [28290, 2229]:
        raise ValueError('M1b 只接受已登记的现有 v2 题量')
    for _ in consequence_rows(V2 / 'holdout.jsonl', 'holdout', holdout, expected['holdout']):
        pass
    data = list(pool.map(encode_row, consequence_rows(V2 / 'train.jsonl', 'train', train, expected['train']), chunksize=32))
    dump(root / 'v2-gate.json', status | {'通过': True, '采用现有题量': use_frozen_v2})
    return data


def prepare(root, workers, mode):
    from transformers import AutoTokenizer

    root.mkdir(parents=True, exist_ok=True)
    tk = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    with ProcessPoolExecutor(workers, mp_context=get_context('fork'), initializer=init_encoder, initargs=(tk,)) as pool:
        if mode == 'M1b':
            # 保留与 M1 完全相同的在线验证；v2 留出另在最终检查点评测。
            vectors, _, _ = load(root / 'base.pkl')
            val, pad = load(root / 'plans-val.pkl')
        else:
            vectors, val, pad = base_features(root, pool)
        extra = extra_features(root, pool, use_frozen_v2=(mode == 'M1b')) if mode != 'base' else None
        if mode == 'M1b' and extra is None:
            return
        if extra is not None:
            vectors['后果 v2'] = extra
            dump(root / 'extra.pkl', extra)
            if mode != 'M1b':
                by_type = defaultdict(list)
                for row in rows(V2 / 'holdout.jsonl'):
                    by_type[row['subtype']].append(row)
                rng = random.Random(SEED)
                pages = [r for _, group in sorted(by_type.items()) for r in rng.sample(group, 15)]
                val['page_qa'] = list(pool.map(encode_row, pages, chunksize=24))
    recipes = {'M1b': RECIPES['M1'] | {'后果 v2': 1}} if mode == 'M1b' else RECIPES.copy()
    if extra is not None and mode != 'M1b':
        recipes = {k: (v | {'后果 v2': 1} if k != 'M3' else v) for k, v in recipes.items()}
    tag = 'plans-M1b' if mode == 'M1b' else 'plans'
    dump(root / f'{tag}-val.pkl', (val, pad))
    plans = {}
    for arm, recipe in recipes.items():
        _, _, spec = make_plan(vectors, recipe)
        if arm == 'M1b':
            baseline = json.loads((root / 'plans.json').read_text())['M1']['sources']
            for source, old in baseline.items():
                current = spec['sources'][source]
                if any(current[k] != v for k, v in old.items() if k != 'share'):
                    raise ValueError(f'M1b 改变了 M1 的原始来源：{source}')
        plans[arm] = spec | {'recipe': recipe, 'val': f'{tag}-val.pkl'}
    dump(root / f'{tag}.json', plans)
    print(json.dumps(plans, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--workers', type=int, default=24)
    p.add_argument('--mode', choices=('auto', 'base', 'M1b'), default='auto')
    a = p.parse_args()
    prepare(a.root, a.workers, a.mode)
