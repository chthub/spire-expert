"""用固定检查点对照原形状、同卡重跑、跨卡梯度和截尾；从不更新参数。"""
import argparse
import json
import pickle
from pathlib import Path

from rl.combat.iteration_parallel_train import sum_gradients
from rl.combat.iteration_train import (
    load_model,
    loss_for_batch,
    set_recompute,
    supervised_ends,
)
from train.sft.combat_tools_stable_data import BUDGET, grouped_plan
from train.sft.knowledge_fast import build_loss_module, collate


def distance(a, b):
    import torch

    # 分块 FP64，避免两条近似相同的 FP32 向量余弦舍入为 1 或超过 1。
    sums = torch.zeros(4, dtype=torch.float64, device=a.device)
    for x, y in zip(a.split(2**22), b.split(2**22), strict=True):
        x, y = x.double(), y.double()
        d = x - y
        sums += torch.stack([x.dot(x), y.dot(y), x.dot(y), d.dot(d)])
    xx, yy, xy, dd = sums.tolist()
    return {'rel_l2': (dd / xx)**.5 if xx else float(dd != 0),
            'cosine': xy / (xx*yy)**.5 if xx and yy else float(not dd),
            'norm_a': xx**.5, 'norm_b': yy**.5}


def main():
    import os

    import torch
    from torch import distributed as dist

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('adapter', type=Path)
    args = parser.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    cards = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(cards) != 4 or set(cards) != {'1', '3', '4', '7'} or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        parser.error('使用 GPU 1、3、4、7 各一进程')
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    dist.init_process_group('nccl', device_id=device)
    with args.features.open('rb') as stream:
        vectors, pad = pickle.load(stream)  # 本机 prepare 缓存。
    lengths = [len(v['input_ids']) for v in vectors]
    ends = supervised_ends(vectors)
    plan = list(grouped_plan(lengths, 1))
    long_step = next(i for i, group in enumerate(plan, 1) if any(max(lengths[j] for j in ids) >= 8192 for ids in group))
    steps = [1, 2, 3, 7, 17, 27, 91, 169, 300, long_step]
    if len(set(steps)) < 10:
        steps[-1] = next(i for i, group in enumerate(plan, 1) if i not in steps and any(max(lengths[j] for j in ids) >= 8192 for ids in group))
    model = load_model(args.adapter)
    runner = build_loss_module(model, 256, False)
    params = [p for p in model.parameters() if p.requires_grad]
    size = sum(p.numel() for p in params)

    def reset():
        model.zero_grad(set_to_none=True)

    def backward(batch, n):
        set_recompute(model, batch['planned_tokens'] > BUDGET)
        loss = loss_for_batch(runner, batch)
        (loss / n).backward()
        return loss.detach()

    def pack():
        return torch.cat([p.grad.detach().view(-1) if p.grad is not None else p.detach().new_zeros(p.numel()) for p in params])

    def accumulated(batches, denominator):
        loss = torch.zeros((), device=device)
        for batch in batches:
            loss += backward(batch, denominator)
        return loss

    if rank == 0:
        print(json.dumps({'kind': 'header', 'steps': steps, 'adapter': str(args.adapter), 'gradient_elements': size,
                          'gpus': cards, 'device': torch.cuda.get_device_name()}), flush=True)
    for step in steps + [len(plan)]:
        group = plan[step-1]
        batches = [collate(vectors, ids, pad) | {'planned_tokens': len(ids)*max(lengths[j] for j in ids)} for ids in group]
        reduced = [collate(vectors, ids, pad, ends=[ends[j] for j in ids])
                   | {'planned_tokens': b['planned_tokens']} for ids, b in zip(group, batches, strict=True)]
        denominator = sum(b['loss_tokens'] for b in batches)
        # 正式路径的真实梯度累积与 NCCL SUM；这里的分母与单卡逐微批完全相同。
        reset()
        loss_rank = accumulated(batches[rank::4], denominator)
        sum_gradients(params, loss_rank)
        combined = pack() if rank == 0 else None
        reset()
        if rank == 0:
            loss_one = accumulated(batches, denominator)
            one = pack()
            reset()
            loss_repeat = accumulated(batches, denominator)
            repeat = pack()
            reset()
            loss_trim = accumulated(reduced, denominator)
            trim = pack()
            reset()
            print(json.dumps({'kind': 'sum', 'step': step, 'denominator': denominator, 'microbatches': len(group),
                              'loss': [x.item()/denominator for x in (loss_one, loss_repeat, loss_rank, loss_trim)],
                              'repeat': distance(one, repeat), 'parallel': distance(one, combined),
                              'trim': distance(one, trim)}), flush=True)
            del one, repeat, trim, combined
        for i, (batch, shorter) in enumerate(zip(batches, reduced, strict=True)):
            owner = i % 4
            if rank == owner and rank != 0:
                peer_loss = backward(batch, denominator)
                peer = pack()
                reset()
                dist.send(peer, 0)
                dist.send(peer_loss, 0)
                del peer
            if rank == 0:
                if owner:
                    peer = torch.empty(size, dtype=params[0].dtype, device=device)
                    peer_loss = torch.empty((), device=device)
                    dist.recv(peer, owner)
                    dist.recv(peer_loss, owner)
                else:
                    peer_loss = backward(batch, denominator)
                    peer = pack()
                    reset()
                vals = []
                for b in (batch, batch, shorter):
                    loss = backward(b, denominator)
                    vals.append((loss.item(), pack()))
                    reset()
                (loss, ref), (other, rep), (trimmed, short) = vals
                print(json.dumps({'kind': 'micro', 'step': step, 'i': i, 'gpu': cards[owner],
                                  'before': batch['padded_tokens'], 'after': shorter['padded_tokens'], 'supervised': batch['loss_tokens'],
                                  'loss': [loss, other, peer_loss.item(), trimmed], 'repeat': distance(ref, rep),
                                  'parallel': distance(ref, peer), 'trim': distance(ref, short)}), flush=True)
                del vals, ref, rep, short, peer
        dist.barrier(device_ids=[rank])
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
