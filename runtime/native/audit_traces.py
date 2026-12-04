"""核对逐步导出的形状、公开信息边界、全候选概率与终局。"""

import collections
import json
from pathlib import Path

from summarize_eval import stats

ROOT = Path(__file__).resolve().parents[1]


def main():
    result = {}
    for path in sorted((ROOT / 'out/traces').glob('*.jsonl')):
        counts = collections.Counter()
        values, inference_ms, interval_ms = [], [], []
        candidates = 0
        combat = 0
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                obs = row['observation']
                n, m = obs['header'][2:4]
                assert len(obs['tok_ints']) == len(obs['tok_feats']) == len(obs['tok_priv']) == n
                assert len(obs['cand_ints']) == len(obs['cand_feats']) == len(row['probabilities']) == m
                assert all(len(a) == 5 for a in obs['tok_ints'] + obs['cand_ints'])
                assert all(len(a) == 20 for a in obs['tok_feats'])
                assert all(len(a) == 12 for a in obs['cand_feats'])
                assert all(not any(a) for a in obs['tok_priv'])
                assert all(a[0] not in (17, 20) for a in obs['tok_ints'])
                assert set(obs['extra']) <= {'shop', 'combat'}
                assert abs(sum(row['probabilities']) - 1) < 1e-5
                assert 0 <= row['action'] < m
                assert row['probabilities'][row['action']] == max(row['probabilities'])
                counts[row['decision']] += 1
                combat += row['in_combat']
                candidates += m
                values.append(row['value'])
                inference_ms.append(row['inference_ms'])
                if row['interval_ms'] is not None:
                    interval_ms.append(row['interval_ms'])
        game = [json.loads(line) for line in (ROOT / f'out/export_eval/{path.stem}/runs_s0.jsonl').read_text().splitlines()]
        assert len(game) == 1 and not game[0]['stuck']
        result[path.stem] = {
            'seed': game[0]['seed'], 'win': game[0]['win'], 'floor': game[0]['floor'],
            'decisions': dict(counts), 'total_decisions': sum(counts.values()),
            'combat_decisions': combat, 'candidates': candidates, 'value': stats(values),
            'inference_ms': stats(inference_ms), 'interval_ms': stats(interval_ms),
            'timed_intervals': len(interval_ms),
        }
    assert len(result) == 3
    (ROOT / 'out/trace-audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
