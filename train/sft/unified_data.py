"""统一训练数据：本地组装、27B 原生分词、整局隔离与分层 token 配额。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import math
import os
import pickle
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

from train.sft.combat_27b_data import MODEL, digest
from train.sft.combat_tools_train import features
from train.sft.unified_protocol import (
    STRATEGIC_SYSTEM,
    held_out,
    reading_training_row,
    teacher_seed,
)

TEACHER = release_path('TEACHER', 'data/strategic_teacher_v1')
READING = release_path('READING', 'data/strategic_reading_v1/release-v3')
LOCAL = Path(os.environ.get('STS2_UNIFIED_ROOT', str(release_path('UNIFIED_DATA__LOCAL_SHARE_STS2_TRAIN_UNIFIED_V1', 'local/sts2-train/unified-v1'))))
PUBLISH = Path(os.environ.get('STS2_UNIFIED_PUBLISH', 'outputs/training-27b/unified-v1')).absolute()
_tools: list[dict[str, Any]] | None = None
_tokenizer: PreTrainedTokenizerBase | None = None


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def init():
    global _tools, _tokenizer
    from transformers import AutoTokenizer
    from sim.strategic_tools import TOOLS
    _tools = TOOLS
    cache = release_path('TOKENIZER', 'models/Qwen3.8-27B')
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        if digest(cache / name) != digest(MODEL / name):
            raise ValueError(f'本地 tokenizer 不同：{name}')
    _tokenizer = AutoTokenizer.from_pretrained(cache, local_files_only=True)


def inspect_run(item):
    path, allowed = item
    dialogue = load(TEACHER / path)
    demos = load((TEACHER / path).with_name('demonstrations.json'))
    by_room = defaultdict(list)
    for demo in demos:
        by_room[demo['room_index']].append(demo)
    result, low = [], 0
    for i, room in enumerate(dialogue['rooms']):
        if i not in allowed:
            continue
        entries = by_room[i]
        if not any(d['role'] == 'assistant' for d in entries):
            continue
        if any(math.prod(demo['selected_probabilities']) < .2 for demo in entries):
            low += 1
            continue
        categories = sorted({d['category'] for d in entries if d['role'] == 'assistant' and d['category'] != 'MAP'})
        long = any(t.get('page_type') == 'MAP' and '本幕完整地图:' in t['text'] for t in room['turns'])
        category = '+'.join(categories) or 'MAP'
        parts = Path(path).parts
        result.append({'path': path, 'room_index': i, 'category': category, 'long': long,
                       'stratum': f'{parts[1]}/{parts[2]}/{category}', 'seed': parts[-2]})
    return result, low


@lru_cache(maxsize=8)
def cached_dialogue(path):
    return load(TEACHER / path)


def encode_room(meta) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    room = cached_dialogue(meta['path'])['rooms'][meta['room_index']]
    messages: list[dict[str, Any]] = [{'role': 'system', 'content': STRATEGIC_SYSTEM}]
    supervise = []
    last_call = None
    for turn in room['turns']:
        role = turn['role']
        if role == 'assistant':
            call = json.loads(turn['text'])
            last_call = f'call_{len(messages)}'
            supervise.append(len(messages))
            messages.append({'role': role, 'content': '', 'tool_calls': [{'id': last_call, 'type': 'function',
                             'function': {'name': call['name'], 'arguments': json.dumps(call['arguments'], ensure_ascii=False)}}]})
        elif role == 'tool':
            messages.append({'role': role, 'content': turn['text'], 'tool_call_id': last_call})
        elif role in ('user', 'auto'):
            text = turn['text']
            if role == 'auto':
                if messages[-1]['role'] == 'user':
                    messages[-1]['content'] += '\n' + text
                    continue
                role = 'user'
            messages.append({'role': role, 'content': text})
        else:
            raise ValueError(role)
    row = {'id': f'{Path(meta["path"]).parent}/{meta["room_index"]}', 'messages': messages,
           'tools': _tools, 'supervise': supervise, 'seed': meta['seed'], 'split': 'train', 'category': meta['category']}
    if not supervise:
        raise ValueError(f'候选房间没有 assistant 调用：{row["id"]}')
    assert _tokenizer is not None and _tools is not None
    vec = features(_tokenizer, row)
    if len(vec['input_ids']) > 16384:
        raise ValueError(f'可用房间超过上下文：{row["id"]}')
    return meta, row, vec


def encode_reading(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    assert _tokenizer is not None
    return row, features(_tokenizer, row)


def sample_tokens(items, budget, rng):
    order = list(range(len(items)))
    rng.shuffle(order)
    selected, tokens = [], 0
    for i in order:
        vector = items[i][-1]
        size = len(vector['input_ids'])
        if abs(tokens + size - budget) <= abs(tokens - budget):
            selected.append(items[i]); tokens += size
        if tokens >= budget:
            break
    if tokens < budget * .98:
        raise ValueError(f'来源 token 不足：{tokens}/{budget}')
    return selected


def prepare(workers):
    if (LOCAL / 'DATA-FROZEN').exists():
        raise FileExistsError('训练数据已冻结，新增数据须另开版本目录')
    LOCAL.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261128)
    forbidden = set(load(TEACHER / 'exclusions.json')['excluded_seeds']) | {str(i) for i in range(20)} | {'913', '914'}
    grouped = defaultdict(set)
    for index in lines(TEACHER / 'training-rooms.jsonl'):
        seed = teacher_seed(index)
        if not held_out(seed) and seed not in forbidden:
            grouped[index['dialogue']].add(index['room_index'])
    candidates, low = [], 0
    scan = LOCAL / 'candidates-v4.pkl'
    if scan.exists():
        with scan.open('rb') as stream:
            candidates, low = pickle.load(stream)
    else:
        with ProcessPoolExecutor(workers) as pool:
            for batch, count in pool.map(inspect_run, grouped.items(), chunksize=8):
                candidates.extend(batch); low += count
        with scan.open('wb') as stream:
            pickle.dump((candidates, low), stream, protocol=5)
    print(json.dumps({'stage': 'rooms_scanned', 'candidates': len(candidates), 'low_probability_rooms': low}), flush=True)
    long = [x for x in candidates if x['long']]
    rng.shuffle(long)
    long = long[:4000]
    strata = defaultdict(list)
    for item in candidates:
        if not item['long']:
            strata[item['stratum']].append(item)
    chosen = list(long)
    for _, group in sorted(strata.items()):
        rng.shuffle(group)
        chosen.extend(group[:80])
    vectors, raw, stats = {}, {}, {'low_probability_rooms': low, 'candidates': len(candidates)}
    init()
    chosen.sort(key=lambda x: (x['path'], x['room_index']))
    with ProcessPoolExecutor(workers, mp_context=get_context('fork')) as pool:
        encoded_path = LOCAL / 'encoded-rooms-v4.pkl'
        if encoded_path.exists():
            with encoded_path.open('rb') as stream:
                encoded = pickle.load(stream)
        else:
            cached = {}
            previous = LOCAL / 'encoded-rooms-v3.pkl'
            if previous.exists():
                with previous.open('rb') as stream:
                    cached = {(x[0]['path'], x[0]['room_index']): x for x in pickle.load(stream)}
            missing = [x for x in chosen if (x['path'], x['room_index']) not in cached]
            for item in pool.map(encode_room, missing, chunksize=8):
                cached[item[0]['path'], item[0]['room_index']] = item
            encoded = [(x, *cached[x['path'], x['room_index']][1:]) for x in chosen]
            with encoded_path.open('wb') as stream:
                pickle.dump(encoded, stream, protocol=5)
        print(json.dumps({'stage': 'rooms_encoded', 'rows': len(encoded)}), flush=True)
        long_encoded = [x for x in encoded if x[0]['long']]
        rest = [x for x in encoded if not x[0]['long']]
        budget = 33_750_000 - sum(len(x[-1]['input_ids']) for x in long_encoded)
        # 各界面等 token 配额，界面内角色×进阶轮转。
        buckets = defaultdict(list)
        for item in rest:
            buckets[item[0]['category']].append(item)
        selected = list(long_encoded)
        remaining = budget
        for position, (_, bucket) in enumerate(sorted(buckets.items())):
            cap = remaining / (len(buckets) - position)
            available = sum(len(x[-1]['input_ids']) for x in bucket)
            if available <= cap:
                picked = bucket
            else:
                picked = sample_tokens(bucket, cap, rng)
            selected.extend(picked)
            remaining -= sum(len(x[-1]['input_ids']) for x in picked)
        if remaining > budget * .02:
            raise ValueError(f'局外候选不足：还缺 {remaining} token')
        vectors['局外'] = [x[-1] for x in selected]
        raw['局外'] = [x[-2] for x in selected]
        stats['long_rooms'] = len(long_encoded)
        stats['strategic_categories'] = dict(Counter(x[0]['category'] for x in selected))
        for name, filename, budget in [('读图', 'map_train.jsonl', 9_000_000), ('局外读页', 'page_train.jsonl', 7_500_000)]:
            rows = [r for r in lines(READING / filename) if reading_training_row(r) and r['seed'] not in forbidden]
            encoded_reading = list(pool.map(encode_reading, rows, chunksize=32))
            picked = sample_tokens(encoded_reading, budget, rng)
            vectors[name] = [x[-1] for x in picked]
            raw[name] = [x[0] for x in picked]
    # 第一版已验收的原版 27B 编码，散列锁定后只抽样，不重新定义监督边界。
    source = release_path('UNIFIED_DATA_OUTPUTS_COMBAT_27B', 'outputs/training-27b')
    plan = load(source / 'plan.json')
    if digest(source / 'features.pkl') != plan['features_sha256']:
        raise ValueError('原版混训特征 SHA256 不同')
    with (source / 'features.pkl').open('rb') as stream:
        original, _, pad = pickle.load(stream)
    picked = sample_tokens([(i, v) for i, v in enumerate(original['知识'])], 9_750_000, rng)
    vectors['规则知识'] = [x[-1] for x in picked]
    stats['knowledge_indices'] = [x[0] for x in picked]
    # R2 的全量选样特征与 JSONL 顺序一一对应。
    import numpy as np
    prepared = release_path('UNIFIED_DATA_OUTPUTS_COMBAT_27B_FORMAL_6PLUS6_R2_TRAIN_FORMAL_RUN_PREPARED', 'outputs/training-27b/formal-6plus6-r2/train/formal-run/prepared')
    meta = load(prepared / 'meta.json')
    selected_path = prepared.parents[2] / 'combined-selection/selected.jsonl'
    if digest(selected_path) != meta['signature']['selected_sha256']:
        raise ValueError('R2 选样散列不同')
    ids = np.memmap(prepared / 'tokens.i32', dtype=np.int32, mode='r')
    masks = np.memmap(prepared / 'mask.u8', dtype=np.uint8, mode='r')
    offsets = meta['offsets']
    r2 = [{'input_ids': ids[a:b].tolist(), 'completion_mask': masks[a:b].tolist()}
          for a, b in pairwise(offsets)]
    sources = {'R2': r2, '工具': original['工具'] * 2, '读页 v1': original['读页 v1'], '后果 v2': original['后果 v2']}
    total = sum(len(v['input_ids']) for group in sources.values() for v in group)
    for name, group in sources.items():
        picked = sample_tokens([(i, v) for i, v in enumerate(group)], 15_000_000 * sum(len(v['input_ids']) for v in group) / total, rng)
        vectors['局内/' + name] = [x[-1] for x in picked]
        stats[name + '_indices'] = [x[0] for x in picked]
    stats['sources'] = {name: {'rows': len(group), 'tokens': sum(len(x['input_ids']) for x in group),
                                      'supervised': sum(sum(x['completion_mask'][1:]) for x in group)}
                        for name, group in vectors.items()}
    stats['total_tokens'] = sum(x['tokens'] for x in stats['sources'].values())
    with (LOCAL / 'features.pkl').open('wb') as stream:
        pickle.dump((vectors, pad), stream, protocol=5)
    with (LOCAL / 'raw.pkl').open('wb') as stream:
        pickle.dump(raw, stream, protocol=5)
    (LOCAL / 'data-stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(stats['sources'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    prepare(parser.parse_args().workers)
