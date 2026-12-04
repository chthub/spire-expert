"""每卡一份底座；保留原微批和更新计划，在裁剪前汇总 FP32 LoRA 梯度。"""
import argparse
import os
import pickle
from pathlib import Path


def sum_gradients(parameters, loss):
    import torch
    from torch import distributed as dist

    # 每个微批已经除以全局监督 token 数；这里是 SUM，不再除以进程数。
    # Qwen3 稠密模型的每个受监督微批均使用同一组 LoRA 参数；尾批空进程贡献零。
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in parameters])
    work = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True)
    dist.all_reduce(loss, op=dist.ReduceOp.SUM)
    work.wait()
    for parameter, gradient in zip(parameters, flat.split([p.numel() for p in parameters]), strict=True):
        parameter.grad = gradient.view_as(parameter)


def main():
    import torch
    from torch import distributed as dist

    from rl.combat.iteration_plan import load
    from rl.combat.iteration_train import fit
    from rl.combat.pool import sha

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path, help='带 features.pkl 和 training-data.json 的训练目录')
    p.add_argument('adapter', type=Path, help='起始 adapter_model.safetensors')
    p.add_argument('--output', type=Path)
    p.add_argument('--approval', type=Path)
    p.add_argument('--allow-reordered-sum', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--trim-tail', choices=('off', 'fixed', 'replan'), default='off',
                   help='试验选项：固定原组批截尾／截尾后重新组批，均可能改变 BF16 结果')
    p.add_argument('--benchmark-steps', type=int, choices=[20])
    args = p.parse_args()
    rank, world = int(os.environ.get('LOCAL_RANK', '0')), int(os.environ.get('WORLD_SIZE', '1'))
    cards = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if int(os.environ.get('RANK', '0')) != rank or world not in (1, 2, 4):
        p.error('仅支持单机 1／2／4 进程')
    if len(cards) != world or len(set(cards)) != world or not set(cards) <= {'0', '1', '2', '3', '4', '7'} or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        p.error('按 PCI_BUS_ID 显式指定 GPU 0／1／2／3／4／7 中的不同卡')
    if args.benchmark_steps and (not args.output or args.output == args.data or (args.output / 'curve.jsonl').exists()):
        p.error('基准测试必须使用独立空输出，不写正式检查点')
    if not args.benchmark_steps and not (args.approval and args.approval.is_file()):
        p.error('正式训练需要负责人确认')
    output = args.output or args.data
    output.mkdir(parents=True, exist_ok=True)
    info = load(args.data / 'training-data.json')
    if sha(args.adapter.read_bytes()) != info['adapter_sha256']:
        p.error('训练缓存与起始 LoRA 不匹配')
    with (args.data / 'features.pkl').open('rb') as stream:
        vectors, pad = pickle.load(stream)  # 本机 prepare 写出的可信缓存。
    val = None
    if 'holdout_sha256' in info and rank == 0:
        with (args.data / 'holdout.pkl').open('rb') as stream:
            val = pickle.load(stream)  # 与训练特征分开落盘，从不入训练计划。
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group(backend='nccl', device_id=torch.device('cuda', rank))
    try:
        fit(vectors, pad, output, info, False, adapter=args.adapter, rank=rank, world=world,
            benchmark_steps=args.benchmark_steps, trim=args.trim_tail, val=val)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
