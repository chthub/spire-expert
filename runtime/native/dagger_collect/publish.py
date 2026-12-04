"""采集及检查结束后并行复制小文件，哈希一致的成品跳过，写入原子改名。"""
from release_config import path as release_path
import concurrent.futures
import hashlib
import json
import shutil
import time
from pathlib import Path
from runtime.native.dagger_collect import batch
from runtime.native.dagger_collect.trim_artifact import trim
BASE = batch.BASE
LOCAL = BASE / 'data/strategic_dagger_v2model'
DEST = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model'))

def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()

def copy(path):
    target = DEST / path.relative_to(LOCAL)
    expected = digest(path)
    if target.exists() and target.stat().st_size == path.stat().st_size and (digest(target) == expected):
        return 'cached'
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.tmp-publish')
    shutil.copyfile(path, temporary)
    assert digest(temporary) == expected, str(target)
    temporary.replace(target)
    return 'copied'

def main():
    formal = json.loads((BASE / 'formal-complete.json').read_text())
    summary = json.loads((BASE / 'verification/summary.json').read_text())
    assert len(formal['records']) == 2000 and summary['games'] == 2000
    assert summary['usable_rooms'] == summary['usable_checks_passed']
    assert not summary['failures']
    assert trim(LOCAL) == 2000
    paths = sorted((p for p in LOCAL.rglob('*') if p.is_file()))
    start = time.time()
    cached = copied = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        futures = [pool.submit(copy, path) for path in paths]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            cached += result == 'cached'
            copied += result == 'copied'
            if (cached + copied) % 1000 == 0:
                record = {'files': len(paths), 'cached': cached, 'copied': copied, 'seconds': time.time() - start, 'io_threads': 48}
                batch.write(BASE / 'publish-progress.json', record)
                print(json.dumps(record), flush=True)
    batch.write(BASE / 'publish-complete.json', {'files': len(paths), 'cached': cached, 'copied': copied, 'seconds': time.time() - start, 'io_threads': 48})
    batch.write(BASE / 'collection-complete.json', summary)
if __name__ == '__main__':
    main()
