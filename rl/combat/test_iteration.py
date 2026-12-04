"""局内 RL 的回报、冻结分层、训练掩码及配对口径回归。"""
from collections import Counter
from types import SimpleNamespace

import pytest

from rl.combat import iteration_rollout
from rl.combat.iteration_life import prices, reconcile
from rl.combat.iteration_plan import load, slots
from rl.combat.iteration_score import old_reward, pick, potion_terms, reward
from rl.combat.iteration_select import dialogues, supervised
from rl.combat.iteration_train import exact_remainder, schedule
from rl.combat.iteration_validate import paired_stats
from scripts.combat_turn_preview import INVALID
from train.sft.combat_tools_train import BASE, features


def fields(**kwargs):
    return {'timed': False, 'hp_max': 80, 'enemy_loss': 0, 'potions_used': 0, 'dead': False, 'incomplete': False,
            'killed_in_time': False, 'rounds': 3, **kwargs}


def test_reward():
    assert old_reward(**fields(enemy_loss=20, potions_used=2)) == pytest.approx(-.266)
    new = {'timed': False, 'hp_max': 80, 'hp_before': 25, 'hp_after': 35, 'potion_cost': 12, 'potion_gain': 18,
               'dead': False, 'incomplete': False, 'killed_in_time': False, 'rounds': 2}
    assert reward(**new) == pytest.approx(.2)
    assert reward(**(new | {'dead': True, 'incomplete': True})) == pytest.approx(-.8)
    assert reward(**(new | {'incomplete': True})) == pytest.approx(-.8)
    assert reward(**(new | {'timed': True, 'killed_in_time': True})) == .5
    assert reward(**(new | {'timed': True})) == 0


def test_potion_provenance_and_revival():
    table = prices()
    common = next(k for k, p in table.items() if p['hp'] == 12)
    rare = 'FAIRYINABOTTLE'
    kept, gone = reconcile([{'id': common, 'carried': True}], [common, rare])
    assert not gone and kept == [{'id': common, 'carried': True}, {'id': rare, 'carried': False}]
    terms = potion_terms({'removed_potions': [{'id': rare, 'carried': True, 'mode': '自动复活'},
                                               {'id': rare, 'carried': False, 'mode': '自动复活'},
                                               {'id': common, 'carried': True, 'mode': '主动丢弃'}],
                          'settled_potions': kept}, table)
    assert terms == {'potion_cost': 60, 'potion_gain': 24}


def test_selection_excludes_caps_and_low_legality_and_preserves_ties():
    def row(rep, damage, legal=10, cap=False):
        return {'job': {'rep': rep}, 'parts': fields(enemy_loss=damage, hit_cap=cap),
                'result': {'requests': 10}, 'legal': legal}

    runs = [row(0, 0, legal=8), row(1, 0, cap=True), row(2, 4), row(3, 4, legal=9), row(4, 4)]
    runs += [row(i, 25) for i in range(5, 8)]
    _, _, chosen = pick(runs, old=True)
    assert [r['job']['rep'] for _, r in chosen] == [2, 3]
    assert pick([row(i, 2) for i in range(8)], old=True)[2] == []
    assert pick([row(i, i % 2) for i in range(8)], old=True)[2] == []


def test_fixed_quota():
    for size in (200, 2000):
        counts = Counter(slots(size))
        assert counts['event', '事件战斗'] == size // 20
        assert sum(n for (s, _), n in counts.items() if s == 'A') == size // 4
        assert counts['train', '普通弱'] == size * 7 // 100
        assert counts['A', '首领'] == size * 75 // 1000
        assert len(slots(size)) == size


def test_rollout_with_no_committed_action(tmp_path, monkeypatch):
    for name in ('metrics', 'traces'):
        (tmp_path / name).mkdir()
    game = SimpleNamespace(board=SimpleNamespace(raw={'player': {'max_hp': 80}}),
                           rm=SimpleNamespace(potions_overflow_dropped=0))
    monkeypatch.setattr(iteration_rollout, 'enter', lambda _: game)
    monkeypatch.setattr(iteration_rollout, 'client', SimpleNamespace())
    monkeypatch.setattr(iteration_rollout, 'combat_loop', lambda *a, **kw: {
        'stop': '回合调用上限', 'outcome': None, 'potions': [], 'heal_overflow': None, 'rounds': 1, 'requests': 30})
    job = {'id': 'empty', 'entry': {'encounter': '测试'}, 'model': '测试', 'temperature': .2, 'top_p': .95, 'sampling_seed': 1,
           'protocol': iteration_rollout.protocol()}
    assert iteration_rollout.battle(tmp_path, job) == 'ok'
    result = load(tmp_path / 'metrics/empty.json')
    assert result['parts']['enemy_loss'] == 0
    assert result['parts']['hit_cap'] and result['parts']['incomplete']


def test_original_sft_mask():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    opening = {'messages': [{'role': 'system', 'content': '请调用工具。'}, {'role': 'user', 'content': '当前回合。'}],
               'tools': [], 'segment': 1}
    records = [opening | {'call': ['出牌', {'序列': [12]}], 'return': '目标无效。', 'stop': INVALID},
               opening | {'return': '工具格式错误。', 'protocol_error': '解析失败'},
               opening | {'call': ['结束回合', {}], 'return': '下一回合。', 'stop': '新回合'}]
    [row] = list(dialogues(records, 'g1-r0'))
    assert row['supervise'] == [4]
    assert [m['role'] for m in row['messages']] == ['system', 'user', 'assistant', 'tool', 'assistant', 'tool']
    vec = features(tokenizer, row)
    text = tokenizer.decode([tok for tok, bit in zip(vec['input_ids'], vec['completion_mask'], strict=True) if bit])
    assert '结束回合' in text and '目标无效' not in text and '出牌' not in text and supervised(vec) > 0


def test_exact_replay_token_budget_and_lr():
    actual = exact_remainder(10, [(0, 7), (1, 9), (2, 3)])
    assert actual is not None and set(actual) == {0, 2}
    assert exact_remainder(10, [(0, 4), (1, 3)]) is None
    assert schedule(0, 100, 5) == pytest.approx(1e-5)
    assert schedule(4, 100, 5) == pytest.approx(5e-5)
    assert schedule(99, 100, 5) == 0


def test_paired_outcomes():
    def row(result, loss):
        return {'result': {'outcome': result, 'enemy_loss': loss, 'requests': 3}, 'legal': 2}

    actual = paired_stats([(row('win', 4), row('timeout', 0)), (row(None, 7), row('win', 2)),
                           (row('timeout', 0), row('win', 0))])
    assert actual['differences'] == [4, 0]
    assert actual['discordant'] == [1, 2]
    assert actual['completed_discordant'] == [1, 1]
    assert actual['legal'] == 6 and actual['requests'] == 9
