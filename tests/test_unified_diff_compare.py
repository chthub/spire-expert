"""四方行为统计继续使用第一版分母；压缩原件可无损读取。"""

import gzip
import json

from train.sft.unified_diff_compare import metric, value
from train.sft.unified_diff_extract import WORKERS, load


def test_worker_budget_includes_two_native_host_processes():
    assert 0 < WORKERS <= 3
    # shell、uv、batch、stage、外部wait共5个，其余每worker为Python+bwrap+dotnet。
    assert 5 + WORKERS * 3 <= 16


def test_opportunity_denominator_and_per_game_zeros():
    jobs = [{'key': 'x'}, {'key': 'y'}]
    rows = [
        {'key': 'x', 'kind': 'shop', 'can_remove': True, 'removed': False},
        {'key': 'y', 'kind': 'shop', 'can_remove': False, 'removed': True},
        {'key': 'x', 'kind': 'purchase', 'category': 'REMOVAL'},
        {'key': 'x', 'kind': 'purchase', 'category': 'CARD'},
    ]
    assert metric(rows, jobs, '可负担移除时实际移除') == (0, 1, None)
    k, n, distribution = metric(rows, jobs, '每局移除次数')
    assert (k, n) == (1, 2)
    assert distribution == [0, .25, .5, .75, 1]
    assert metric(rows, jobs, '每局买遗物次数') == (0, 2, [0, 0, 0, 0, 0])


def test_hp_buckets_and_rewards_keep_separate_denominators():
    rows = [
        {'kind': 'camp', 'hp_bucket': '<30%', 'decision': '休息'},
        {'kind': 'camp', 'hp_bucket': '>70%', 'decision': '锻造'},
        {'kind': 'card_reward', 'skip': True},
        {'kind': 'card_reward', 'skip': False},
    ]
    assert metric(rows, [], '休息/<30%') == (1, 1, None)
    assert metric(rows, [], '选牌奖励跳过') == (1, 2, None)
    assert value(metric(rows, [], '休息/30–50%')) == '无该类样本（0次）'


def test_compressed_pair_read_is_lossless(tmp_path):
    path = tmp_path / 'pair.json'
    row = {'sides': {'teacher': {'native_action': 8}}}
    with gzip.open(str(path) + '.gz', 'wt') as stream:
        json.dump(row, stream)
    assert load(path) == row


def test_reward_relic_auto_claim_aligned_only_after_identical_state():
    from train.sft.unified_diff_live import divergence
    reward = ['reward', 'CARDS', ['A']]
    choices = [reward, ['leave']]
    run = {'deck': [], 'relics': ['R'], 'act': 0, 'floor': 8, 'coord': [1, 1]}
    def row(step, action, state, options):
        return {'step': step, 'page': 'REWARDS', 'action': action, 'run': state, 'choices': options, 'details': {'context': '战斗奖励'}, 'map': {}}
    teacher = row(10, ['leave'], run, choices)
    claim = row(10, ['reward', 'RELIC', 'R'], run | {'relics': []}, [['reward', 'RELIC', 'R'], *choices])
    following = row(11, reward, run, choices)
    pair = {'job': {'key': 'x', 'character': 'REGENT', 'ascension': 0}, 'sides': {'teacher': {'decisions': [teacher]}, 'model': {'decisions': [claim, following]}}}
    result = divergence(pair)
    assert result['strict_same_state'] and result['model'] == reward
    assert result['automatic_equivalences'][0]['relic'] == 'R'
    following['run'] = run | {'relics': ['OTHER']}
    assert not divergence(pair)['strict_same_state']


def test_reward_order_gap_is_reported_not_falsely_same_state():
    from train.sft.unified_diff_live import divergence
    choices = [['reward', 'CARDS', ['A']], ['leave']]
    run = {'deck': [], 'relics': ['R'], 'act': 0, 'floor': 8, 'coord': [1, 1]}
    def row(step, action, state, options):
        return {'step': step, 'page': 'REWARDS', 'action': action, 'run': state, 'choices': options, 'details': {'context': '战斗奖励'}, 'map': {}}
    teacher = row(10, choices[0], run, choices)
    before = run | {'relics': []}
    discard = row(10, ['discard_potion', 'P'], before, [['reward', 'RELIC', 'R'], *choices, ['discard_potion', 'P']])
    claim = row(11, ['reward', 'RELIC', 'R'], before, [['reward', 'RELIC', 'R'], *choices])
    pair = {'job': {'key': 'x', 'character': 'DEFECT', 'ascension': 10}, 'sides': {'teacher': {'decisions': [teacher]}, 'model': {'decisions': [discard, claim]}}}
    result = divergence(pair)
    assert not result['strict_same_state']
    assert result['automatic_reward_mismatch_verified']
    assert result['missing_auto_relics'] == ['R']
    claim['action'] = ['leave']
    assert not divergence(pair).get('automatic_reward_mismatch_verified')


def test_filtered_report_comparison_uses_same_manifest(monkeypatch):
    from train.sft import unified_v2_report as report
    jobs = [{'key': f'{role}-{a}', 'character': role, 'ascension': a} for role in report.ROLES for a in (0, 5, 10)]
    offline = [{'id': task, 'task': task, 'correct': True} for task in report.TASKS]
    def fake_load(path):
        if path.name == 'live-jobs.json':
            return jobs
        if path.name == 'summary.json':
            return [True]
        assert path.name == 'result.json'
        return {'win': True}
    monkeypatch.setattr(report, 'load', fake_load)
    monkeypatch.setattr(report, 'lines', lambda _: iter(offline))
    monkeypatch.setattr(report, 'combat_win', bool)
    live = {v: {j['key']: {'win': True} for j in jobs} for v in ('teacher', 'v1', 'v2')}
    tasks = {v: {task: [r for r in offline if r['task'] == task] for task in report.TASKS} for v in ('v1', 'v2')}
    text = '\n'.join(report.filtered_comparison(jobs, live, tasks, {'v1': [True], 'v2': [True]}))
    assert '过滤版step-012017' in text and '取消概率过滤版' in text
    assert '局内300场' in text
