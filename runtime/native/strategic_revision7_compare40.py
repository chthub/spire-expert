"""新宿主的四十局 CPU 贪心轨迹与 xver2 同种子逐动作对照。"""

from release_config import path as release_path
import gzip
import json
from collections import Counter
from pathlib import Path

BASE = release_path('STRATEGIC_REVISION7_COMPARE40_LOCAL_LOCAL_STRATEGIC_REVISION7_CAPTURE40', 'local/local-strategic-revision7-capture40')
REF = release_path('STRATEGIC_REVISION7_COMPARE40_LOCAL_EVAL', 'local/eval')
OUT = release_path('STRATEGIC_REVISION7_COMPARE40_LOCAL_REFERENCE40_JSON', 'local/reference40.json')


def replay(path):
    with gzip.open(path, 'rt') as stream:
        header = json.loads(next(stream))
        return header, [json.loads(line) for line in stream]


def main():
    result = []
    for job in json.loads((BASE / 'source150-panel.json').read_text()):
        folder = BASE / 'raw' / job['key']
        actual = json.loads((folder / 'result.json').read_text())
        paths = list((REF / job['character'] / 'A10/replays').glob('*_' + job['seed'] + '.jsonl.gz'))
        assert len(paths) == 1
        original, old = replay(paths[0])
        _, new = replay(folder / 'replay.jsonl.gz')
        differences = [{'step': step, 'old': a, 'new': b} for step, (a, b) in enumerate(zip(old, new)) if any(a[key] != b[key] for key in ('a', 'd'))]
        probabilities = Counter()
        with gzip.open(folder / 'decisions.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                step = row['step']
                expected = dict(old[step]['pr']).get(row['action'])
                probabilities['checked'] += 1
                probabilities['equal_3dp'] += round(row['probabilities'][row['action']], 3) == expected
        result.append({'key': job['key'], 'character': job['character'], 'seed': job['seed'], 'win': actual['win'], 'floor': actual['floor'], 'complete': actual['complete'], 'reference_win': original['win'], 'reference_floor': original['floor'], 'action_counts': [len(old), len(new)], 'actions_equal': len(old) == len(new) and not differences, 'differences': differences, 'selected_probability': dict(probabilities)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    assert len(result) == 40
    assert all(row['complete'] and row['win'] == row['reference_win'] and row['floor'] == row['reference_floor'] and row['action_counts'][0] == row['action_counts'][1] for row in result)
    print('40/40同种子、胜负、终层及动作数一致；索引变化另以公开动作语义重放核对')


if __name__ == '__main__':
    main()
