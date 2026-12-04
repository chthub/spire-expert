"""重算纠偏训练入口；复用已发布只读对话，不修改其标签或执行者。"""
from __future__ import annotations
from release_config import path as release_path
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
LOCAL = BASE / 'data/strategic_dagger_v2model'
SOURCE = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model'))
OUT = BASE / 'fix-rewards/filtered-v1'
VERSION = 'strategic_dagger_v2model-filtered-v1'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def exclusion_reasons(page_type, executor):
    reasons = []
    if page_type == 'MINIGAME':
        reasons.append('MINIGAME：按老师示范的水晶球小游戏排除规则')
    if executor == 'fallback':
        reasons.append('实际执行者为fallback')
    return reasons

def room_identity(run):
    return (run['act'], run['floor'], tuple(run['coord']) if run.get('coord') is not None else None)

def room_key(row):
    return json.dumps([row['source_game'], row['room_identity']])

def filter_whole_rooms(selected, excluded):
    all_rows = selected + excluded
    rooms = {room_key(row) for row in all_rows if row['page_type'] == 'MINIGAME'}
    kept = []
    rejected = list(excluded)
    for row in selected:
        if room_key(row) in rooms:
            rejected.append({**row, 'training_usable': False, 'exclusion_reasons': ['水晶球小游戏整房排除：同房间的其他页面']})
        else:
            kept.append(row)
    return (kept, rejected, rooms)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_index = LOCAL / 'training-rooms.jsonl'
    assert digest(source_index) == digest(SOURCE / 'training-rooms.jsonl')
    expected = {name: value for value, name in (line.split('  ', 1) for line in (LOCAL / 'SHA256SUMS').read_text().splitlines())}
    index = [json.loads(line) for line in source_index.read_text().splitlines()]
    by_key = {row['key']: row for row in index}
    assert len(index) == len(by_key) == 103729
    selected = []
    excluded = []
    counters = Counter()
    repeats = Counter()
    room_counts = Counter()
    detail = []
    for job in json.loads((BASE / 'jobs.json').read_text()):
        key = job['key']
        tags = json.loads((BASE / 'fix-rewards/relabeled' / key / 'labels.json').read_text())
        needed = {tag['native_step'] for tag in tags}
        states = {}
        with gzip.open(BASE / 'runs' / key / 'decisions.jsonl.gz', 'rt') as reader:
            for line in reader:
                native = json.loads(line)
                step = native['step']
                if step in needed:
                    value = (room_identity(native['state']['run']), native['decision'])
                    if step in states:
                        assert states[step] == value, (key, step)
                    states[step] = value
        visits = Counter()
        for tag in sorted(tags, key=lambda row: row['point']):
            identity, page_type = states[tag['native_step']]
            visits[identity] += 1
            ordinal = visits[identity]
            executor = tag.get('behavior_executor')
            counters['all_executor_unrecorded'] += executor is None
            counters['all_stops'] += 1
            counters['all_minigame'] += page_type == 'MINIGAME'
            counters['all_fallback'] += executor == 'fallback'
            sample_key = f'{key}-point-{tag['point']:04d}'
            row = by_key.get(sample_key)
            if row is None:
                continue
            data = (LOCAL / row['dialogue']).read_bytes()
            assert hashlib.sha256(data).hexdigest() == expected[row['dialogue']]
            doc = json.loads(data)
            room = doc['rooms'][row['room_index']]
            users = [turn for turn in room['turns'] if turn['role'] == 'user']
            assistants = [turn for turn in room['turns'] if turn['role'] == 'assistant']
            assert len(users) == len(assistants) == 1, sample_key
            assert room['turns'][0]['role'] == 'user' and users[0]['context_reset'] is True, sample_key
            assert users[0]['page_type'] == page_type, sample_key
            counters['full_page_reset_checked'] += 1
            counters['indexed_executor_unrecorded'] += executor is None
            repeats['before_filter_total'] += 1
            repeats['before_filter_later'] += ordinal >= 2
            reasons = exclusion_reasons(page_type, executor)
            record = {**row, 'behavior_executor': executor, 'behavior_executor_recorded': executor is not None, 'source_game': key, 'source_point': tag['point'], 'page_type': page_type, 'room_identity': identity, 'room_call_ordinal': ordinal}
            counters['indexed_minigame'] += page_type == 'MINIGAME'
            counters['indexed_fallback'] += executor == 'fallback'
            counters['indexed_overlap'] += page_type == 'MINIGAME' and executor == 'fallback'
            if reasons:
                excluded.append({**record, 'training_usable': False, 'exclusion_reasons': reasons})
            else:
                assert executor in {'model', None}, (sample_key, executor)
                selected.append(record)
                repeats['after_filter_total'] += 1
                repeats['after_filter_later'] += ordinal >= 2
                room_counts[key, *identity] += 1
            detail.append({'key': sample_key, 'room_identity': identity, 'ordinal': ordinal, 'behavior_executor': executor, 'included': not reasons})
        print(json.dumps({'games_done': counters['all_stops'], 'game': key, 'selected': len(selected)}), flush=True) if len(detail) % 10000 < len(tags) else None
    all_rows = selected + excluded
    selected, excluded, minigame_rooms = filter_whole_rooms(selected, excluded)
    counters['indexed_minigame_rooms'] = len(minigame_rooms)
    counters['indexed_minigame_whole_room'] = sum((room_key(row) in minigame_rooms for row in all_rows))
    counters['indexed_minigame_room_other_pages'] = counters['indexed_minigame_whole_room'] - counters['indexed_minigame']
    counters['whole_room_fallback_overlap'] = sum((room_key(row) in minigame_rooms and row['behavior_executor'] == 'fallback' for row in all_rows))
    kept_keys = {row['key'] for row in selected}
    for row in detail:
        row['included'] = row['key'] in kept_keys
    repeats['after_filter_total'] = len(selected)
    repeats['after_filter_later'] = sum((row['room_call_ordinal'] >= 2 for row in selected))
    room_counts = Counter((room_key(row) for row in selected))
    assert counters['all_stops'] == 104084
    assert counters['all_minigame'] == counters['indexed_minigame'] == 1038
    assert counters['all_fallback'] == counters['indexed_fallback'] == 16
    assert len(selected) + len(excluded) == len(index)
    assert counters['full_page_reset_checked'] == len(index)
    summary = {'version': VERSION, 'source': str(SOURCE), 'source_manifest_sha256': digest(LOCAL / 'manifest.json'), 'source_sha256sums_sha256': digest(LOCAL / 'SHA256SUMS'), 'source_training_index_sha256': digest(source_index), 'source_index_rows': len(index), 'training_rows': len(selected), 'newly_excluded_rows': len(excluded), 'counts': dict(counters), 'within_room_calls': dict(repeats), 'training_distinct_rooms': len(room_counts), 'room_identity_definition': 'source game + actual run act + actual run floor + actual coord; ordinal counts all saved stops before filtering', 'continuation': '每个停点独立重开完整页面，不带同房间之前的历史', 'reuse': 'runs和decisions链接到只读源版本；旧对话的技术可用字段保持不变，训练资格以本版索引为准'}
    for name, rows in [('training-rooms.jsonl', selected), ('excluded-stops.jsonl', excluded), ('room-call-ordinals.jsonl', detail)]:
        (OUT / name).write_text(''.join((json.dumps(row, ensure_ascii=False) + '\n' for row in rows)))
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
