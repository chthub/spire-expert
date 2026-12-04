"""发布后独立读回全部哈希、训练索引与片段标记。"""
from __future__ import annotations
from release_config import path as release_path
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
DATA = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model'))
FIX = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / 'fix-rewards'))

def check_hash(row):
    expected, name = row.rstrip('\n').split('  ', 1)
    path = Path(name)
    assert not path.is_absolute() and '..' not in path.parts
    digest = hashlib.sha256((DATA / path).read_bytes()).hexdigest()
    assert digest == expected, name
    return name

def check_room(row):
    assert row['training_usable'] is True
    doc = json.loads((DATA / row['dialogue']).read_text())
    assert doc['meta']['key'] == row['key']
    assert doc['meta']['teacher_compiler_revision'] == 5 and doc['meta']['context_revision'] == 3
    assert doc['meta']['confidence_revision'] == 2
    room = doc['rooms'][row['room_index']]
    assert room['training_usable'] is True and all(room['dagger_checks'].values())
    assistants = [turn for turn in room['turns'] if turn['role'] == 'assistant']
    assert len(assistants) == 1
    for turn in assistants:
        assert turn['training_usable'] is True
        for p in turn.get('selected_probabilities', []):
            assert math.isfinite(p) and 0 <= p <= 1
    return row['key']

def check_excluded(name):
    doc = json.loads((DATA / name).read_text())
    for room in doc['rooms']:
        assert room['training_usable'] is False, name
        for turn in room['turns']:
            if turn['role'] == 'assistant':
                assert turn['training_usable'] is False, name
    return name
if __name__ == '__main__':
    manifest = json.loads((DATA / 'manifest.json').read_text())
    assert manifest['teacher_compiler_revision'] == 5 and manifest['training_ready'] is True
    assert manifest['games'] == 2000 and manifest['model_requests'] == 104068
    hashes = (DATA / 'SHA256SUMS').read_text().splitlines()
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        verified = list(pool.map(check_hash, hashes))
    index = [json.loads(line) for line in (DATA / 'training-rooms.jsonl').read_text().splitlines()]
    assert len(index) == manifest['usable_rooms']
    assert len({(r['dialogue'], r['room_index']) for r in index}) == len(index)
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        rooms = list(pool.map(check_room, index))
    dialogues = {name for name in verified if name.startswith('runs/') and name.endswith('/dialogue.json')}
    assert len(dialogues) == manifest['samples']
    excluded = dialogues - {row['dialogue'] for row in index}
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        excluded_checked = list(pool.map(check_excluded, excluded))
    actual = sum((p.is_file() for p in DATA.rglob('*')))
    assert actual == len(hashes) + 1
    result = {'files': actual, 'sha256_checked': len(verified), 'sha256_mismatches': 0, 'indexed_rooms': len(rooms), 'eligible_rooms': manifest['usable_rooms'], 'excluded_dialogues_checked': len(excluded_checked), 'training_flags_passed': len(rooms), 'teacher_compiler_revision': 5}
    (FIX / 'delivery-complete.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result), flush=True)
