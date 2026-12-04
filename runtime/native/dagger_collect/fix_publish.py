"""48个I/O线程复制并逐文件SHA256读回；全部通过后原子发布训练入口。"""
from __future__ import annotations
from release_config import path as release_path
import concurrent.futures
import hashlib
import json
import shutil
import time
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
FIX = BASE / 'fix-rewards'
LOCAL = BASE / 'data/strategic_dagger_v2model'
DEST = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model'))
STAGE = DEST.with_name('strategic_dagger_v2model-rewards-full-publishing')

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()

def copy(path):
    expected = digest(path)
    relative = path.relative_to(LOCAL)
    target = STAGE / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size != path.stat().st_size or digest(target) != expected:
        temporary = target.with_name(target.name + '.tmp-publish')
        shutil.copyfile(path, temporary)
        assert digest(temporary) == expected, str(relative)
        temporary.replace(target)
    assert digest(target) == expected, str(relative)
    return (str(relative), expected)
if __name__ == '__main__':
    summary = json.loads((FIX / 'build-complete.json').read_text())
    assert summary['games'] == 2000 and summary['usable_rooms'] == summary['usable_checks_passed']
    assert summary['teacher_compiler_revision'] == 5
    assert not DEST.exists(), '正式目录已有产物，拒绝覆盖'
    shutil.copyfile(str(release_path('DAGGER_REPORTS', 'outputs/dagger-reports') / 'DAGGER_V2MODEL.md'), LOCAL / 'README.md')
    paths = sorted((p for p in LOCAL.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'))
    hashes = []
    begin = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        futures = [pool.submit(copy, path) for path in paths]
        for future in concurrent.futures.as_completed(futures):
            hashes.append(future.result())
            if len(hashes) % 1000 == 0:
                progress = {'checked': len(hashes), 'files': len(paths), 'seconds': time.time() - begin, 'io_threads': 48}
                (FIX / 'publish-progress.json').write_text(json.dumps(progress))
                print(json.dumps(progress), flush=True)
    sums = ''.join((f'{value}  {name}\n' for name, value in sorted(hashes)))
    (LOCAL / 'SHA256SUMS').write_text(sums)
    (STAGE / 'SHA256SUMS').write_text(sums)
    assert digest(LOCAL / 'SHA256SUMS') == digest(STAGE / 'SHA256SUMS')
    STAGE.replace(DEST)
    (FIX / 'publish-complete.json').write_text(json.dumps({'files': len(hashes) + 1, 'sha256_mismatches': 0, 'seconds': time.time() - begin, 'io_threads': 48, 'destination': str(DEST)}, indent=2))
