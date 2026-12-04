"""从模型轨迹的回合开场复制实战局面，计时四条诚实老师续打。"""

from release_config import path as release_path
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from harness.combat import Combat, enter
from harness.run_combat import read_trace
from harness.tools import dispatch
from scripts.combat_decision_trace import configure, read_entries


def worker(job):
    from sim.env import CombatTeacher

    group, trace, entry, segment = job
    game = Combat(enter(entry, trace[0]['world_seed']), entry, legacy_turns=trace[0].get('version', 1) == 1)
    for x in trace[1:-1]:
        if x['segment'] >= segment:
            break
        content, _, _ = dispatch(game, *(x.get('call') or ('', None)))
        if content != x['return']:
            raise ValueError('分叉前的工具回包与原轨迹不一致')
    if game.segment != segment or game.terminal:
        raise ValueError('分叉锚点不是仍在战斗的回合开场')
    rounds = trace[-1]['rounds']
    rows = []
    for seed in range(4):
        start = perf_counter_ns()
        cpu = process_time_ns()
        branch = Combat(game.rm.clone(), entry, legacy_turns=game.legacy_turns)
        teacher = CombatTeacher(seed=seed, sims=1000, boss_sims=1000).agent
        while not branch.terminal and len(branch.ledger) < 3000:
            branch.advance(None, direct=teacher.step)
        rows.append({'seed': seed, 'wall': (perf_counter_ns()-start)/1e9, 'cpu': (process_time_ns()-cpu)/1e9,
                     'terminal': branch.terminal, 'actions': len(branch.ledger), 'rounds': branch.segment})
    return {'group': group, 'entry': entry['key'], 'world_seed': trace[0]['world_seed'], 'segment': segment,
            'original_rounds': rounds, 'branches': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    configure()
    rng = random.Random(20261119)
    selected = []
    for group in ('4b-base', '27b-base'):
        traces = [read_trace(f) for f in sorted((args.root/'off'/group).glob('*.jsonl'))]
        candidates = [(trace, segment) for trace in traces if trace[-1]['terminal']
                      for segment in sorted({r['segment'] for r in trace if r['type']=='request'})]
        selected.extend((group, trace, segment) for trace, segment in rng.sample(candidates, 12))
    keys = [trace[0]['entry'] for _, trace, _ in selected]
    entries = read_entries(release_path('BRANCH_COST_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'), keys)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(group, trace, entries[trace[0]['entry']][0], segment) for group, trace, segment in selected]
        for r in pool.map(worker, jobs):
            print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
