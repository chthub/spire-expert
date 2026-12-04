"""从冻结验证池确定每角色 50 个不同入场，各取第一个冻结世界。"""

from release_config import path as release_path

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL = release_path('SELECT_ENTRIES_LOCAL_ENCOUNTERS', 'local/encounters')


def main():
    entries = []
    for source in ('rl-split/validation-v1.json', 'event-pool/validation-v1.json'):
        entries.extend(json.loads((POOL / source).read_text())['entries'])
    worlds = sum(len(e['worlds']) for e in entries)
    if worlds != 1513:
        raise ValueError(f'验证池共 {worlds} 个入场–世界对')
    chosen = []
    for role in ('Defect', 'Regent', 'Silent'):
        rows = sorted((e for e in entries if e['character'] == role),
                      key=lambda e: hashlib.sha256(e['key'].encode()).hexdigest())[:50]
        if len(rows) != 50:
            raise ValueError(f'{role} 入场不足 50')
        chosen.extend(dict(e, selected_world=e['worlds'][0]) for e in rows)
    with (ROOT / 'out/validation-selection.jsonl').open('w') as f:
        for row in chosen:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {
        'unique_entries': len(entries), 'entry_world_pairs': worlds,
        'selected_entries': len(chosen),
        'ascension': dict(collections.Counter(str(e['ascension']) for e in chosen)),
        'rooms': dict(collections.Counter(e['room'] for e in chosen)),
    }
    (ROOT / 'out/validation-selection.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
