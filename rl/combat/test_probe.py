"""探针的离线最小回归。"""
import random
from pathlib import Path

import numpy as np

from datagen.combat_tools.build import replay
from rl.combat.coverage import PLAY, card_key
from rl.combat.pool import public, seed_of, wire
from rl.combat.random_runs import randomized_action
from rl.combat.report import model_groups, variance
from rl.combat.sample import make_jobs, request_stats
from rl.combat.sources import draw_specs


def test_frozen_design_and_jobs():
    e = {'key': 'e', 'worlds': [243, 508], 'room': 'boss'}
    jobs = make_jobs([e], 'model', 'x')
    assert len(jobs) == 48
    assert len({j['sampling_seed'] for j in jobs}) == 48
    assert make_jobs([e], 'mcts')[0]['budget'] == 4000
    assert all(j['temperature'] == .7 for j in make_jobs([e], 'source'))
    assert seed_of('test', 1) == seed_of('test', 1)
    assert wire({'b': 2, 'a': 1}) == b'{"a":1,"b":2}'


def test_checked_group_and_variance():
    e = {'key': 'e', 'worlds': [243, 508], 'room': 'boss'}
    jobs = [j for j in make_jobs([e], 'model') if j['temperature'] == .2]
    xs = [{'job': j, 'result': {'outcome': 'win'}} for j in jobs]
    assert len(model_groups(xs)[1]) == 2
    xs[0]['result']['outcome'] = None
    assert len(model_groups(xs)[1]) == 1
    # 入场均值不同，另两层无波动。
    a = np.asarray([[[1] * 8] * 2, [[11] * 8] * 2])
    assert variance(a)[0] == [50., 0., 0.]
    assert list(variance(a)[1]) == [1., 0., 0.]


def test_applied_sequences_and_requests():
    latency = {'model_io': 1_000_000}
    usage = {'prompt_tokens': 10, 'completion_tokens': 2}
    records = [{'segment': 1, 'applied': [['play', 0]], 'stop': '执行完', 'ns': latency, 'usage': usage},
               {'segment': 1, 'applied': [], 'stop': '下一项不合法', 'ns': latency, 'usage': usage},
               {'segment': 2, 'applied': [['end_turn']], 'stop': '执行完', 'ns': latency, 'usage': usage}]
    s = request_stats(records)
    assert s['legal'] == 2 and s['per_round'] == [[2, 20, 4], [1, 10, 2]]
    assert request_stats(records[:1])['first_seq'] == s['first_seq']
    assert request_stats(records[:1])['all_seq'] != s['all_seq']


def test_coverage_names_and_rarity():
    assert card_key('HellraiserCard+') == 'HELLRAISER+'
    assert PLAY.findall('1. 2号 扩容\n2. 1号 眼部攻击→敌1：敌1掉0血') == ['扩容', '眼部攻击']
    specs = draw_specs('defect', 5, 18, .5, random.Random(8))
    assert len(specs) == 18 and sum(x['upgraded'] for x in specs) == 9


def test_random_strategy_changes_only_card_target():
    actions = [{'action': 'pick_card_reward', 'idx': i} for i in (None, 0, 1)]
    actions.append({'action': 'shop_buy_potion', 'idx': 0})
    rng = random.Random(92)
    picks = [randomized_action(actions[0], actions, rng) for _ in range(100)]
    assert {x['idx'] for x in picks} == {None, 0, 1}
    assert all(x['action'] == 'pick_card_reward' for x in picks)
    assert randomized_action(actions[-1], actions, rng) == actions[-1]


def test_public_projection_is_deterministic():
    from pytest import skip

    from rl.combat.pool import RAW

    source = next(iter(sorted((RAW / 'raw').glob('*.jsonl'))), None)
    if source is None:
        skip('无原始采集夹具')
    _, a, _ = next(replay(Path(source), refresh=True))
    _, b, _ = next(replay(Path(source), refresh=True))
    assert public(a) == public(b)
