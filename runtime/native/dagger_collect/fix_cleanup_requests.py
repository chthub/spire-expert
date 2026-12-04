"""Remove only raw request copies whose decompressed archived bytes match SHA256."""
from release_config import path as release_path
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
ARCHIVE = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model-rewards-single-step/decisions'))

def clean(path: Path) -> dict:
    archive = ARCHIVE / f'{path.parent.name}.requests.jsonl.gz'
    if not archive.is_file():
        return {'key': path.parent.name, 'removed': False, 'reason': 'no archive'}
    raw_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with gzip.open(archive, 'rb') as reader:
        archived_hash = hashlib.sha256(reader.read()).hexdigest()
    if raw_hash != archived_hash:
        raise RuntimeError(f'archive mismatch: {path.parent.name}')
    size = path.stat().st_size
    path.unlink()
    return {'key': path.parent.name, 'removed': True, 'bytes': size, 'sha256': raw_hash}

def main() -> None:
    paths = sorted((BASE / 'runs').glob('*/requests.jsonl'))
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(clean, paths))
    output = {'records': rows, 'removed': sum((r['removed'] for r in rows)), 'bytes': sum((r.get('bytes', 0) for r in rows))}
    (BASE / 'fix-rewards/request-cleanup.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in output.items() if k != 'records'}), flush=True)
if __name__ == '__main__':
    main()
