"""开发侧完整核验原件不变，发布包仅保留任务所需的决策与概率。"""
from release_config import path as release_path
import json
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
ROOTS = [BASE / 'data/strategic_dagger_v2model', Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model'))]

def trim(root):
    path = root / 'games.json'
    results = json.loads(path.read_text())
    for row in results:
        row.pop('terminal_state', None)
        row.pop('baseline', None)
    path.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    count = 0
    for path in sorted((root / 'decisions').glob('*.json')):
        tags = json.loads(path.read_text())
        for tag in tags:
            for field in ('compile_audit', 'traceback', 'expected_digest', 'start_digest', 'sample'):
                tag.pop(field, None)
            if not tag['prior_divergence'] and tag.get('net_equal') is False:
                tag['steps_since_first_divergence'] = 0
        path.write_text(json.dumps(tags, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        count += 1
    return count

def main():
    assert (BASE / 'collection-complete.json').exists()
    for root in ROOTS:
        print(str(root), trim(root), flush=True)
if __name__ == '__main__':
    main()
