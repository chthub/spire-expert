"""对原始、未改动的全部公开停点重新跑同源牌名检查。"""
from __future__ import annotations
from release_config import path as release_path
import json
import os
import sys
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
ROOT = release_path('NATIVE_ROOT', 'local/native')
os.environ['DAGGER_RUNTIME_ROOT'] = str(ROOT)
sys.path.insert(0, str(ROOT / 'ours/dagger'))
import replay_checkpoint as bootstrap
RUNTIME_ROOT = bootstrap.ROOT
from strategic_revision7_audit import check_source
if __name__ == '__main__':
    source = BASE / 'fix-rewards/name-check-source'
    (source / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = json.loads((BASE / 'jobs.json').read_text())
    for job in jobs:
        link = source / 'raw' / job['key']
        if not link.exists():
            link.symlink_to(BASE / 'runs' / job['key'], target_is_directory=True)
    (source / 'source150-panel.json').write_text(json.dumps(jobs, ensure_ascii=False))
    result = check_source(source)
    (BASE / 'fix-rewards/names.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'errors'}, ensure_ascii=False), flush=True)
