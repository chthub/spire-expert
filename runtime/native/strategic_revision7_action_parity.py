"""重放新宿主实际动作，用公开候选语义核对 xver2，单独统计索引变化。"""

from release_config import path as release_path
import concurrent.futures
import gzip
import json
from pathlib import Path

import numpy as np
from strategic_json_host import JsonHost, W
from sts2rl.replay import describe

BASE = release_path('STRATEGIC_REVISION7_ACTION_PARITY_LOCAL_LOCAL_STRATEGIC_REVISION7_CAPTURE40', 'local/local-strategic-revision7-capture40')
REF = release_path('STRATEGIC_REVISION7_ACTION_PARITY_LOCAL_EVAL', 'local/eval')
OUT = release_path('STRATEGIC_REVISION7_ACTION_PARITY_LOCAL_ACTION_PARITY40_JSON', 'local/action-parity40.json')


def read_trace(path):
    with gzip.open(path, 'rt') as stream:
        header = json.loads(next(stream))
        return header, [json.loads(line) for line in stream]


def run(job):
    _, actual = read_trace(BASE / 'raw' / job['key'] / 'replay.jsonl.gz')
    paths = list((REF / job['character'] / 'A10/replays').glob('*_' + job['seed'] + '.jsonl.gz'))
    assert len(paths) == 1
    _, expected = read_trace(paths[0])
    host = JsonHost(job['key'] + '-public-action-parity', dll=W / 'out/strategic-host-xver7/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll')
    differences = []
    indexes = 0
    try:
        obs = host.obs({'op': 'reset', 'mode': 'run', 'character': job['character'], 'seed': job['seed'], 'ascension': 10, 'obs_format': 28, 'labels': True, 'snapshots': True, 'route_summary': True, 'loop_cut': True, 'stall_turns': 20})
        for step, (new, old) in enumerate(zip(actual, expected, strict=True)):
            p = np.zeros(obs.num_actions)
            p[new['a']] = 1
            public = describe(obs, new['a'], p)
            a, b = public['c'][new['a']], old['c'][old['a']]
            indexes += new['a'] != old['a']
            if a != b or public['g'] != old['g']:
                differences.append({'step': step, 'old_candidate': b, 'new_candidate': a, 'old_state': old['g'], 'new_state': public['g']})
            obs = host.obs({'op': 'step', 'action': new['a']})
    finally:
        host.close()
    return {'key': job['key'], 'steps': len(actual), 'index_changes': indexes, 'public_differences': differences}


def main():
    jobs = json.loads((BASE / 'source150-panel.json').read_text())
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(run, jobs):
            results.append(result)
            OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps({'key': result['key'], 'index_changes': result['index_changes'], 'public_differences': len(result['public_differences'])}), flush=True)
    assert len(results) == 40
    assert all(not row['public_differences'] for row in results)


if __name__ == '__main__':
    main()
