"""Independent readback; audit directory entries without serial NFS stat of every directory."""
from __future__ import annotations
from release_config import path as release_path
import concurrent.futures
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from runtime.native.dagger_collect.fix_delivery import DATA, FIX, check_excluded, check_hash, check_room

def check_directory(row):
    name, expected = row
    with os.scandir(DATA / name) as entries:
        actual = {entry.name for entry in entries}
    assert actual == expected, (name, sorted(actual - expected), sorted(expected - actual))
    return name

def main():
    begin = time.time()
    manifest = json.loads((DATA / 'manifest.json').read_text())
    assert manifest['teacher_compiler_revision'] == 5 and manifest['training_ready'] is True
    assert manifest['games'] == 2000 and manifest['model_requests'] == 104068
    hashes = (DATA / 'SHA256SUMS').read_text().splitlines()
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        verified = list(pool.map(check_hash, hashes))
    assert len(set(verified)) == len(verified)
    print(json.dumps({'phase': 'hashes', 'checked': len(verified), 'seconds': time.time() - begin}), flush=True)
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
    print(json.dumps({'phase': 'training_flags', 'indexed': len(rooms), 'excluded': len(excluded_checked), 'seconds': time.time() - begin}), flush=True)
    expected_entries = defaultdict(set)
    for name in [*verified, 'SHA256SUMS']:
        parts = PurePosixPath(name).parts
        for i, part in enumerate(parts):
            expected_entries['/'.join(parts[:i]) or '.'].add(part)
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        directories = list(pool.map(check_directory, expected_entries.items()))
    result = {'files': len(verified) + 1, 'sha256_checked': len(verified), 'sha256_mismatches': 0, 'indexed_rooms': len(rooms), 'eligible_rooms': manifest['usable_rooms'], 'excluded_dialogues_checked': len(excluded_checked), 'training_flags_passed': len(rooms), 'directories_checked': len(directories), 'teacher_compiler_revision': 5, 'checker': 'fix_delivery_fast.py', 'seconds': time.time() - begin, 'checker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (FIX / 'delivery-complete.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result), flush=True)
if __name__ == '__main__':
    main()
