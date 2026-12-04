"""第 2 轮报告确实使用动作记录与共同完赛分母。"""
import gzip
import json
import subprocess
from types import SimpleNamespace

from rl.combat import iteration_round2_report as report
from rl.combat.iteration_round2_report import NAMES, actions, comparisons, potion_report


def test_read_model_and_mcts_actions(tmp_path):
    path = tmp_path / 'trace.jsonl.gz'
    with gzip.open(path, 'wt') as f:
        for row in [{'type': 'header'}, {'type': 'request', 'applied': [['choose', [1, 4]], ['end_turn', None, None]]},
                    {'type': 'step', 'applied': ['potion', 0, None]}, {'type': 'result'}]:
            f.write(json.dumps(row) + '\n')
    assert list(actions(path)) == [('choose', (1, 4)), ('end_turn', None, None), ('potion', 0, None)]


def test_replay_no_committed_actions(tmp_path, monkeypatch):
    job = {'id': 'empty', 'entry': {'act': 1, 'character': 'Regent'}, 'world_seed': 44, 'category': '普通弱'}
    state = {'hp_start': 10, 'hp_end': 10, 'actions': 0, 'terminal': False, 'outcome': None}
    life = {'settled': {'hp': 10}, 'before_room': {'hp': 10}, 'removed_potions': [],
            'settled_potions': [], 'opening_potions': []}
    (tmp_path / 'metrics').mkdir()
    (tmp_path / 'metrics/empty.json').write_text(json.dumps({'job': job, 'result': state}))
    (tmp_path / 'traces').mkdir()
    (tmp_path / 'traces/empty.jsonl').write_text('{"type":"header"}\n')
    monkeypatch.setattr(report, 'enter', lambda _: SimpleNamespace(outcome=lambda: state))
    monkeypatch.setattr(report, 'LifeLedger', lambda *_: SimpleNamespace(result=lambda: life))
    row = report.read_fight((NAMES[0], tmp_path, job))
    assert row['damage'] == row['net'] == row['cost'] == 0 and row['outcome'] == 'incomplete'


def test_wait_for_gpu_quiescence():
    script = '''
        set -euo pipefail
        source rl/combat/iteration_replicas.sh
        idle=0
        gpu_activity() { if (( idle )); then echo 0,0; else echo 0,2; fi; }
        sleep() { idle=1; }
        wait_for_replicas_idle 1 3 4 7
    '''
    result = subprocess.run(['bash', '-c', script], check=True, capture_output=True, text=True)
    assert 'GPU 7：0,2' in result.stderr


def test_report_common_denominator():
    base = {'category': '首领', 'role': '储君', 'act': 1, 'net': -4, 'cost': 12, 'adjusted': -16,
            'reward_net': -16, 'used': [], 'held': True, 'damage': 7, 'legal': 3, 'requests': 4}
    rows = [base | {'policy': p, 'id': ident, 'outcome': 'incomplete' if p == NAMES[2] and ident == 'b' else 'win'}
            for p in NAMES for ident in ('a', 'b')]
    trial = next(line for line in comparisons(rows) if line.startswith('| 全体 | 第 2 轮 |'))
    assert '| 1 / 2 |' in trial and '1/2（50.0%）' in trial
    assert '共同完赛的 1 场' in '\n'.join(potion_report(rows))
