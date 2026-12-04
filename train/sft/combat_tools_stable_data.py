"""稳定性复跑：一次分词，四档共用；验证整局隔离。"""

from release_config import path as release_path
import argparse
import json
import os
import pickle
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import rows, write_line
from train.sft.combat_tools_train import BASE, encode_rows, init_encoder
from train.sft.knowledge_fast import plan_microbatches

ARMS = {'A': (3000, True, 3), 'B': (10000, True, 2), 'C': (10000, False, 2), 'D': (None, True, 1)}
BUDGET, ACCUM, SEED = 4096, 8, 42
DATA = release_path('COMBAT_TOOLS_STABLE_DATA_DATA_COMBAT_TOOLS_V1', 'data/combat_tools/v1')
QA = release_path('COMBAT_TOOLS_STABLE_DATA_DATA_COMBAT_TOOLS_PAGE_QA_V1', 'data/combat_tools/page_qa_v1')


def grouped_plan(lengths, epochs):
    for epoch in range(epochs):
        micro = plan_microbatches(lengths, token_budget=BUDGET, seed=SEED, epoch=epoch)
        yield from (micro[i:i+ACCUM] for i in range(0, len(micro), ACCUM))


def validation(cache, output):
    from datagen.combat_tools.v1 import OUTPUT_SCHEMA, dialogue

    sources = json.loads((DATA / 'sources.json').read_text())
    assert not set(sources['runs']) & set(sources['holdout_runs'])
    by_group = defaultdict(list)
    excluded = set(sources['review_rounds'])
    for name in sources['holdout_runs']:
        seq = rows(cache / name)
        assert next(seq)['schema'] == OUTPUT_SCHEMA
        for r in seq:
            if not r['stats'].get('普通页误标额外') and r['id'] not in excluded:
                by_group[(r['character'], r['ascension'])].append(r)
    rng = random.Random(SEED)
    tools = []
    for _, group in sorted(by_group.items()):
        rng.shuffle(group)
    while len(tools) < 300:
        for _, group in sorted(by_group.items()):
            if group and len(tools) < 300:
                tools.append(dialogue(group.pop(), ('demo', None)) | {'split': 'holdout'})
    by_type = defaultdict(list)
    for row in rows(QA / 'holdout.jsonl'):
        assert row['split'] == 'holdout' and row['id'].split('/')[0] + '.jsonl' in sources['holdout_runs']
        by_type[row['subtype']].append(row)
    assert len(by_type) == 8
    qa = [r for i, (_, group) in enumerate(sorted(by_type.items())) for r in rng.sample(group, 38 if i < 4 else 37)]
    for name, examples in [('tool', tools), ('page_qa', qa)]:
        assert len(examples) == 300 and len({r['id'] for r in examples}) == 300
        with (output / f'validation-{name}.jsonl').open('w') as f:
            for r in examples:
                write_line(f, r)
    return {'tool': tools, 'page_qa': qa}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('encoded', type=Path)
    p.add_argument('--workers', type=int, default=36)
    a = p.parse_args()
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from transformers import AutoTokenizer

    a.output.mkdir(parents=True, exist_ok=True)
    val = validation(a.cache, a.output)
    tk = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    with ProcessPoolExecutor(a.workers, mp_context=get_context('fork'), initializer=init_encoder, initargs=(tk,)) as pool:
        tools = encode_rows(tk, rows(DATA / 'train.jsonl'), pool)
        page = encode_rows(tk, rows(QA / 'train.jsonl'), pool)
        val = {k: encode_rows(tk, v, pool) for k, v in val.items()}
    print(f'分词：工具 {len(tools)}，读页 {len(page)}，验证 {sum(map(len, val.values()))}', flush=True)
    permutation = list(range(len(tools)))
    random.Random(SEED).shuffle(permutation)
    info = {}
    for arm, (limit, with_qa, epochs) in ARMS.items():
        selected = sorted(permutation[:limit]) if limit else None
        feat = tools if selected is None else [tools[i] for i in selected]
        if with_qa:
            feat = feat + page
        lengths = [len(x['input_ids']) for x in feat]
        updates = list(grouped_plan(lengths, epochs))
        info[arm] = {'tool_rows': limit or len(tools), 'qa_rows': len(page) if with_qa else 0,
                     'epochs': epochs, 'updates': len(updates), 'microbatches': sum(map(len, updates)),
                     'warmup': max(100, round(len(updates)*.05)), 'tokens': sum(lengths)*epochs,
                     'supervised_tokens': sum(sum(x['completion_mask'][1:]) for x in feat)*epochs,
                     'validation_rows': {k: len(v) for k, v in val.items()}}
    with a.encoded.with_suffix('.partial').open('wb') as f:
        pickle.dump((tools, page, val, permutation, tk.pad_token_id), f, protocol=pickle.HIGHEST_PROTOCOL)
    a.encoded.with_suffix('.partial').replace(a.encoded)
    (a.output / 'plans.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
