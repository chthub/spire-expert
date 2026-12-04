"""并行不改变轨迹任务定义、微批边界、全局监督分母或裁剪次序。"""

from rl.combat.iteration_parallel_train import sum_gradients
from rl.combat.iteration_rollout import jobs, replica_groups, sampling_chunks
from rl.combat.iteration_train import schedule, training_lengths
from train.sft.knowledge_fast import collate


def test_replica_keeps_jobs_and_seeds():
    groups = [{'id': f'g{i}', 'source': 'train', 'entry': {'key': f'g{i}', 'worlds': [100+i]}} for i in range(16)]
    for sampling in (False, True):
        batch = list(jobs(groups, 'round-002', model='test', digest='abc', sampling=sampling))
        original = {j['id']: j.copy() for j in batch}
        for n in (1, 2, 4):
            partitions = replica_groups(batch, n)
            assert {j['id']: j for p in partitions for g in p for j in g} == original
            assert all(len({j['group'] for j in g}) == 1 for p in partitions for g in p)
            assert sum(len(g) for p in partitions for g in p) == len(batch)


def test_sampling_chunks_balance_and_preserve_group():
    groups = [{'group': str(i), 'id': (i, j)} for i in range(29) for j in range(8 if i < 28 else 3)]
    parts = sampling_chunks(groups, 4, 2)
    totals = [sum(map(len, part)) for part in parts]
    assert max(totals) - min(totals) <= 3
    assert sorted(j['id'] for part in parts for group in part for j in group) == sorted(j['id'] for j in groups)
    assignments = {}
    for rank, part in enumerate(parts):
        for chunk in part:
            assert 0 < len(chunk) <= 2
            for job in chunk:
                assert assignments.setdefault(job['group'], rank) == rank


def test_trim_keeps_targets_and_shifted_positions():
    vectors = [{'input_ids': [1, 2, 3, 4, 5, 6, 7], 'completion_mask': [0, 1, 0, 0, 1, 0, 0]},
               {'input_ids': [8, 9, 10, 11, 12, 13], 'completion_mask': [0, 0, 1, 0, 0, 0]}]
    lengths, ends = training_lengths(vectors, 'fixed')
    assert lengths == [7, 6] and ends == [5, 3]
    assert training_lengths(vectors, 'replan') == (ends, ends)
    before, after = collate(vectors, [0, 1], 0), collate(vectors, [0, 1], 0, ends=ends)
    assert after['targets'].tolist() == before['targets'].tolist() == [2, 5, 10]
    assert after['positions'].tolist() == [0, 3, 6] and after['loss_tokens'] == before['loss_tokens']
    assert before['positions'].tolist() == [0, 3, 8] and after['padded_tokens'] == 10


def _gradient_curve(rank, world, init, results):
    import torch
    from torch import distributed as dist

    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = torch.nn.Linear(3, 2, dtype=torch.float64)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=0.)
    params = list(model.parameters())
    rng = torch.Generator().manual_seed(123)
    curve = []
    if world > 1:
        dist.init_process_group('gloo', init_method=init, rank=rank, world_size=world)
    try:
        for i in range(20):
            # 批间监督数不等；最后一步只有 3 个微批，第四卡仍参加同步。
            xs = [torch.randn(j+1, 3, generator=rng, dtype=torch.float64) for j in range(3 if i == 19 else 8)]
            denominator = sum(x.size(0) for x in xs)
            total = torch.zeros((), dtype=torch.float64)
            for x in xs[rank::world]:
                loss = (model(x) - 1).square().sum()
                (loss / denominator).backward()
                total += loss.detach()
            if world > 1:
                sum_gradients(params, total)
            g = torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.param_groups[0]['lr'] = schedule(i, 20, 1)
            opt.step()
            opt.zero_grad(set_to_none=True)
            curve.append(torch.stack([total / denominator, g]))
        torch.save((torch.stack(curve), torch.cat([p.detach().flatten() for p in params])), results / f'{world}-{rank}.pt')
    finally:
        if world > 1:
            dist.destroy_process_group()


def test_gradient_equivalence(tmp_path):
    import torch

    init = f'file://{tmp_path / "rendezvous"}'
    _gradient_curve(0, 1, init, tmp_path)
    torch.multiprocessing.start_processes(_gradient_curve, (4, init, tmp_path), nprocs=4, start_method='spawn')
    single = torch.load(tmp_path / '1-0.pt', weights_only=True)
    for rank in range(4):
        parallel = torch.load(tmp_path / f'4-{rank}.pt', weights_only=True)
        for ref, candidate in zip(single, parallel, strict=True):
            torch.testing.assert_close(ref, candidate, atol=1.e-12, rtol=1.e-12)
