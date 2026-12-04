"""局内 27B 的组批、续训日程与训练/评测来源隔离。"""
import json
from itertools import pairwise

import pytest

from rl.combat.iteration_parallel_train import sum_gradients
from train.sft.combat_27b_data import checked_rows, run_key
from train.sft.combat_27b_train import assign, instability, micro_cost, schedule
from train.sft.combat_tools_stable_data import grouped_plan


def test_assignment_keeps_whole_batches_and_reduces_critical_path():
    c = [9000, 4200, 4000, 3600, 2800, 2300, 1900, 1100]
    wall = lambda dist: max(sum(c[i] for i in group) for group in dist)
    for n in (1, 4, 6, 7, 8):
        got = assign(c, n)
        assert len(got) == n
        assert sorted(i for g in got for i in g) == list(range(len(c)))
        assert all(g == sorted(g) for g in got)
        assert wall(got) <= wall(assign(c, n, 'cyclic'))
    assert assign([3], 8).count([]) == 7


def test_untruncated_long_singleton_and_schedule():
    lengths = [120, 90, 5100, 3600]
    assert [2] in [m for step in grouped_plan(lengths, 1) for m in step]
    assert micro_cost([0, 1], lengths) == 240
    lr = [schedule(i, 100, 5, 1e-4) for i in range(100)]
    assert lr[0] == pytest.approx(2e-5)
    assert lr[4] == lr[5] == 1e-4
    assert lr[-1] == pytest.approx(1e-5)
    assert all(a >= b for a, b in pairwise(lr[5:]))


def _gloo_worker(rank, rendezvous):
    import torch
    from torch import distributed as dist

    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        p = torch.nn.Parameter(torch.tensor([2., 3.]))
        loss = torch.tensor(0.)
        if rank == 0:
            loss = (p.square().sum() / 8)
            loss.backward()
        reduced = loss.detach().clone()
        sum_gradients([p], reduced)
        torch.testing.assert_close(p.grad, torch.tensor([.5, .75]))
        torch.testing.assert_close(reduced, torch.tensor(1.625))
    finally:
        dist.destroy_process_group()


def test_reduce_zero_for_empty_rank(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(_gloo_worker, args=(tmp_path / 'rendezvous',), nprocs=2, join=True)


def test_instability_rejects_sustained_regression_but_not_spikes():
    assert instability(3, 237, [(1., 101.)] * 3)
    assert instability(3, 237, [(1., 101.), (1., 4.), (1., 101.)]) is None
    history = [(1., 4.)] * 20 + [(1.2, 4.)] * 20 + [(1.5, 4.)] * 20
    assert instability(298, 237, history)
    assert instability(70, 237, history) is None
    assert instability(298, 237, list(reversed(history))) is None


def test_disallow_same_role_seed_or_wrong_split(tmp_path):
    name = '201-Silent-A10.jsonl'
    assert run_key(name) == run_key('201-Silent-A0.jsonl')
    path = tmp_path / 'data.jsonl'
    row = {'id': '201-Silent-A10/1', 'split': 'holdout'}
    path.write_text(json.dumps(row) + '\n')
    assert list(checked_rows(path, 'holdout', {name})) == [row]
    with pytest.raises(ValueError, match='切分'):
        list(checked_rows(path, 'train', {name}))
    with pytest.raises(ValueError, match='来源'):
        list(checked_rows(path, 'holdout', {'201-Silent-A0.jsonl'}))
