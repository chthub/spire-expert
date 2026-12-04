"""纠偏片段只编码一次；不按概率筛选，不携带同房历史。"""
from release_config import path as release_path
import argparse
import json
import os
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from train.sft import unified_data as base
from train.sft.combat_27b_data import digest
from train.sft.unified_protocol import STRATEGIC_SYSTEM, held_out
from train.sft.unified_v3_protocol import DAGGER, DATA, MAX_LENGTH, OUT, V2, dump, load

def encode(index):
    path = DAGGER / index['dialogue']
    dialogue = load(path)
    info = dialogue['meta']
    room = dialogue['rooms'][index['room_index']]
    users = [t for t in room['turns'] if t['role'] == 'user']
    assistants = [t for t in room['turns'] if t['role'] == 'assistant']
    if len(users) != 1 or len(assistants) != 1 or (not users[0].get('context_reset')):
        raise ValueError(f'纠偏不是独立整页：{index['key']}')
    if not index['training_usable'] or not room['training_usable'] or (not assistants[0]['training_usable']):
        raise ValueError('过滤入口含不可训练片段')
    if held_out(info['seed']):
        raise ValueError(f'纠偏含SHA留出种子：{info['seed']}')
    meta = {'path': index['dialogue'], 'room_index': index['room_index'], 'seed': info['seed'], 'category': index['page_type'], 'character': info['character'].upper(), 'ascension': int(info['ascension']), 'key': index['key'], 'source_game': index['source_game'], 'context_reset': True}
    _, row, vec = base.encode_room(meta)
    row['id'] = index['key']
    row['source'] = '纠偏'
    row['source_game'] = index['source_game']
    length = len(vec['input_ids'])
    if length > MAX_LENGTH:
        raise ValueError(f'纠偏超过最大上下文，不静默丢片段：{index['key']}/{length}')
    return (meta, row, vec)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    if (DATA / 'DATA-FROZEN').exists():
        raise FileExistsError('数据已冻结')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(base.lines(DAGGER / 'training-rooms.jsonl'))
    if len(rows) != 102363 or len({r['key'] for r in rows}) != 102363:
        raise ValueError('纠偏入口数量或唯一性不符')
    jobs = load(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / 'jobs.json'))
    assert len(jobs) == 2000 and len({j['seed'] for j in jobs}) == 2000
    assert {r['source_game'] for r in rows} <= {j['key'] for j in jobs}
    dump(DATA / 'inputs/dagger-jobs.json', jobs)
    with (V2 / 'encoded/0000000.pkl').open('rb') as f:
        first = pickle.load(f)[0]
    if first[1]['messages'][0]['content'] != STRATEGIC_SYSTEM:
        raise ValueError('第二版system变化')
    base.init()
    base._tools = first[1]['tools']
    base.TEACHER = DAGGER
    dump(DATA / 'inputs/strategic-prompt.json', {'system': STRATEGIC_SYSTEM, 'tools': base._tools})
    digest_index = digest(DAGGER / 'training-rooms.jsonl')
    dump(DATA / 'inputs/dagger-source.json', {'path': str(DAGGER), 'training_index_sha256': digest_index, 'rows': len(rows), 'probability_filter': False, 'weighted_sampling': False, 'each_once': True, 'system_same_as_second_version': True, 'tools_same_as_second_version': True, 'max_length': MAX_LENGTH})
    counts = Counter()
    tokens = Counter()
    supervised = Counter()
    long = Counter()
    files = {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context('fork')) as pool:
        for start in range(0, len(rows), 2048):
            target = DATA / 'dagger-encoded' / f'{start:07d}.pkl'
            target.parent.mkdir(exist_ok=True)
            if target.exists():
                with target.open('rb') as f:
                    batch = pickle.load(f)
            else:
                batch = list(pool.map(encode, rows[start:start + 2048], chunksize=16))
                temporary = target.with_suffix('.partial')
                with temporary.open('wb') as f:
                    pickle.dump(batch, f, protocol=5)
                temporary.replace(target)
            assert [r[0]['key'] for r in batch] == [r['key'] for r in rows[start:start + 2048]]
            for meta, row, vec in batch:
                counts[meta['category']] += 1
                tokens[meta['category']] += len(vec['input_ids'])
                supervised[meta['category']] += sum(vec['completion_mask'][1:])
                long[meta['category']] += len(vec['input_ids']) > 4096
            files[str(target.relative_to(DATA))] = digest(target)
            print(json.dumps({'stage': 'dagger_encoded', 'rows': sum(counts.values()), 'tokens': sum(tokens.values())}), flush=True)
    if digest(DAGGER / 'training-rooms.jsonl') != digest_index:
        raise ValueError('源索引编码中途变化')
    tokenizer = base._tokenizer
    assert tokenizer is not None
    summary = {'rows': sum(counts.values()), 'tokens': sum(tokens.values()), 'supervised': sum(supervised.values()), 'categories': {c: {'rows': counts[c], 'tokens': tokens[c], 'supervised': supervised[c], 'over_micro_budget_rows': long[c], 'excluded': 0} for c in counts}, 'excluded': {}, 'shards_sha256': files, 'pad_token_id': tokenizer.pad_token_id}
    dump(DATA / 'dagger-summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
