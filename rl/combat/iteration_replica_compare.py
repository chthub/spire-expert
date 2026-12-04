"""核对真实批量产物的字段、任务种子和动作序列，不修改比较目录。"""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from rl.combat.iteration_speed_audit import distribution


def trace_schema(path):
    shapes = set()
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            shapes.add((row['type'], tuple(sorted(row))))
    return shapes


def compare(reference, candidate):
    shared = sorted({f.name for f in (reference / 'metrics').glob('*.json')}
                    & {f.name for f in (candidate / 'metrics').glob('*.json')})
    if not shared:
        raise ValueError('没有同名任务')
    counts = Counter()
    observed, expected = set(), set()
    seconds = []
    for filename in shared:
        a, b = [json.loads((p / 'metrics' / filename).read_bytes()) for p in (reference, candidate)]
        seconds.append(b['seconds'])
        counts.update(job_match=a['job'] == b['job'], keys_match=a.keys() == b.keys(),
                      first_sequence_match=a['first_seq'] == b['first_seq'], sequence_match=a['all_seq'] == b['all_seq'],
                      outcomes_match=a['result']['outcome'] == b['result']['outcome'])
        trace = Path(filename).stem + '.jsonl.gz'
        expected.update(trace_schema(reference / 'traces' / trace))
        observed.update(trace_schema(candidate / 'traces' / trace))
    return {'paired': len(shared), 'matches': counts, 'extra_record_shapes': sorted(observed-expected),
            'missing_record_shapes': sorted(expected-observed), 'fight_seconds': distribution(seconds)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('candidate', type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
