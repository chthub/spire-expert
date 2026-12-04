"""27B 局内混训：组批与 GPU 数无关，梯度以全局监督 token 归一。"""
import argparse
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from statistics import mean
from typing import cast

from datagen.combat_tools.collect import write_line
from rl.combat.iteration_parallel_train import sum_gradients
from train.sft.checkpoint_publish import checkpoint_dirs, enqueue, require_local
from train.sft.combat_27b_data import HOME, MODEL, ROOT, digest, read
from train.sft.combat_mixed_data import dump, load, make_plan
from train.sft.combat_tools_stable import validation_steps
from train.sft.knowledge_27b import TARGET_PATTERNS, build_loss_module
from train.sft.knowledge_fast import collate

HISTORICAL = HOME / 'outputs/sft/knowledge-r5-20261118/runs27b/full/run/checkpoint-6240'


def assign(cost, world, mode='balanced'):
    """不拆微批；按实际计算的铺齐 token，先派最重的。

    同一步至多八个微批。用当前最轻卡贪心，保留每卡的原始微批相对顺序。
    """
    groups = [[] for _ in range(world)]
    totals = [0] * world
    order = sorted(range(len(cost)), key=lambda i: (-cost[i], i)) if mode == 'balanced' else range(len(cost))
    for i in order:
        rank = min(range(world), key=lambda r: (totals[r], r)) if mode == 'balanced' else i % world
        groups[rank].append(i)
        totals[rank] += cost[i]
    return [sorted(group) for group in groups]


def schedule(i, total, warmup, peak):
    if i < warmup:
        return peak * (i + 1) / warmup
    return peak * (.1 + .9 * (1 + math.cos(math.pi * (i - warmup) / max(1, total - warmup - 1))) / 2)


def instability(step, warmup, history):
    """抑制题型混合带来的单步抖动，只拦持续异常。"""
    if len(history) >= 3 and all(grad > 100 for _, grad in history[-3:]):
        return '连续 3 步裁剪前范数 >100'
    if step > warmup + 60 and len(history) == 60:
        a, b, c = (mean(loss for loss, _ in history[i:i+20]) for i in (0, 20, 40))
        if a < b < c and c > max(1.35 * a, a + .15):
            return f'连续三段损失回升：{a:.4f} → {b:.4f} → {c:.4f}'
    return None


def model_on(device, fixed):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from peft.tuners.lora.layer import LoraLayer
    from transformers import Qwen3_5ForConditionalGeneration

    base = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16,
                                                          attn_implementation='sdpa', device_map={'': device})
    base.config.use_cache = False
    if fixed:
        model = PeftModel.from_pretrained(base, HISTORICAL, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, lora_dropout=0,
                                               target_modules=TARGET_PATTERNS['all-linear'], task_type='CAUSAL_LM'))
    lora = [(name, part) for name, part in model.named_modules() if isinstance(part, LoraLayer)]
    if len(lora) != 496 or any('language_model.layers.' not in name for name, _ in lora):
        raise ValueError('LoRA 必须覆盖 496 个语言层线性模块')
    for _, module in lora:
        module.cast_input_dtype_enabled = False
    base = cast(Qwen3_5ForConditionalGeneration, model.get_base_model())
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    layers = base.model.language_model.layers
    if len(layers) != 64 or not all(layer.gradient_checkpointing for layer in layers):
        raise ValueError('必须开启 64 层重算')
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable or any(p.dtype != torch.float32 for p in trainable):
        raise ValueError('只汇总 FP32 LoRA 梯度')
    return model, build_loss_module(model, 256), trainable


def micro_cost(micro, lengths):
    return len(micro) * max(lengths[i] for i in micro)


def train(args, rank, world, device):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch import distributed as dist

    args.output.mkdir(parents=True, exist_ok=True)
    if args.publish_to:
        require_local(args.output)
        # 已完成的本地检查点也在恢复时重新提交，复制进程负责幂等核对。
        if rank == 0:
            for checkpoint in checkpoint_dirs(args.output):
                enqueue(checkpoint, args.publish_to / checkpoint.name)
    data_plan = read(args.root / 'plan.json')
    if rank == 0 and digest(args.root / 'features.pkl') != data_plan['features_sha256']:
        raise ValueError('特征内容已变化')
    vectors, val, pad = load(args.root / 'features.pkl')
    registered = data_plan['recipes'][str(args.knowledge_epochs)]
    mixed, plan, computed = make_plan(vectors, registered['recipe'])
    if any(registered[k] != v for k, v in computed.items()):
        raise ValueError('组批计划与登记不一致')
    signature = {'features': data_plan['features_sha256'], 'spec': registered, 'lr': args.lr,
                 'assignment': args.assignment, 'world': world, 'cards': os.environ['CUDA_VISIBLE_DEVICES'],
                 'lr_floor_ratio': .1}
    if args.mode == 'formal' and rank == 0:
        if read(args.approval) != signature | {'model': str(MODEL), 'approved': True}:
            raise ValueError('负责人确认文件必须匹配数据、超参和实际卡数')
        preflight = args.output / 'preflight.json'
        if preflight.exists() and read(preflight) != signature:
            raise ValueError('与已开训的配置不一致')
        dump(preflight, signature)
    if world > 1:
        dist.barrier()
    if args.pin_kernels:
        # 仅用于定位固定梯度的跨卡差异，正式配置不隐式改变数值路径。
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.manual_seed(42)
    model, loss_module, params = model_on(device, args.mode == 'fixed')
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0, fused=True)
    print(f'GPU {rank}: 模型已就绪，LoRA {sum(p.numel() for p in params)} 参数', flush=True)
    lengths = [len(x['input_ids']) for x in mixed]
    supervision = [sum(x['completion_mask'][1:]) for x in mixed]
    updates, warmup = len(plan), registered['warmup']
    start = 0
    closed = validation_steps(updates)
    if args.mode == 'formal':
        checkpoints = checkpoint_dirs(args.output)
        if checkpoints:
            resume = checkpoints[-1]
            set_peft_model_state_dict(model, load_file(str(resume / 'adapter_model.safetensors')))
            state = torch.load(resume / 'state.pt', map_location='cpu', weights_only=True)
            if state['signature'] != signature or state['step'] != int(resume.name.split('-')[1]):
                raise ValueError('检查点步数或配置不符')
            start = state['step']
            optimizer.load_state_dict(state['optimizer'])
    if args.mode in ('probe', 'bench'):
        # 短跑探测在有限步内观察越过预热后的峰值区；不写正式检查点。
        updates, warmup = args.steps, max(1, round(args.steps * .05))
    curve = args.output / 'curve.jsonl'
    history = deque(maxlen=60)
    if args.mode == 'formal' and start > 0 and curve.exists():
        with curve.open() as stream:
            for text in stream:
                if not text.endswith('\n'):
                    break
                row = json.loads(text)
                if 0 < row['step'] <= start:
                    history.append((row['loss'], row['preclip_grad']))
    if rank == 0 and curve.exists():
        if args.mode != 'formal':
            raise ValueError('试验使用独立的空输出目录')
        tmp_curve = curve.with_suffix('.partial')
        with curve.open() as source, tmp_curve.open('w') as target:
            for text in source:
                if not text.endswith('\n'):
                    break
                row = json.loads(text)
                if row['step'] <= start and start > 0:
                    write_line(target, row)
        tmp_curve.replace(curve)
    if world > 1:
        dist.barrier()

    def forward(x):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return loss_module(*(x[k].to(device) for k in ('input_ids', 'positions', 'targets')))

    def validate():
        result = {}
        model.eval()
        with torch.no_grad():
            for key, data in val.items():
                from train.sft.combat_tools_stable_data import grouped_plan

                micros = [m for step in grouped_plan([len(x['input_ids']) for x in data], 1) for m in step]
                count = 0
                total = torch.zeros((), device=device)
                for micro in micros[rank::world]:
                    batch = collate(data, micro, pad)
                    total += forward(batch)
                    count += batch['loss_tokens']
                acc = torch.stack((total, total.new_tensor(count)))
                if world > 1:
                    dist.all_reduce(acc)
                result[key] = float(acc[0] / acc[1])
        model.train()
        return result

    if args.mode == 'formal' and start == 0:
        initial = validate()
        if rank == 0:
            with curve.open('a') as stream:
                write_line(stream, {'step': 0, 'validation': initial})
    selected = (list(range(1, args.steps + 1)) if args.mode == 'fixed' and not args.fixed_steps else args.fixed_steps)
    step_indices = [i-1 for i in selected] if args.mode == 'fixed' else range(start, updates)
    for occurrence, idx in enumerate(step_indices, 1):
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stamp = time.monotonic()
        micro = plan[idx]
        counts = [sum(supervision[i] for i in part) for part in micro]
        costs = [micro_cost(part, lengths) for part in micro]
        groups = assign(costs, world, args.assignment)
        denominator = sum(counts)
        total = torch.zeros((), device=device)
        micro_losses = torch.zeros(len(micro), device=device) if args.mode == 'fixed' else None
        for j in groups[rank]:
            batch = collate(mixed, micro[j], pad)
            if batch['loss_tokens'] != counts[j]:
                raise ValueError('实际监督 token 数与计划不一致')
            value = forward(batch) / denominator
            total += value.detach()
            if micro_losses is not None:
                micro_losses[j] = value.detach()
            value.backward()
        if world > 1:
            sum_gradients(params, total)
            if micro_losses is not None:
                dist.all_reduce(micro_losses)
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1. if args.mode != 'fixed' else math.inf))
        loss = float(total)
        reason = None
        if not math.isfinite(grad) or not math.isfinite(loss):
            reason = 'loss 或裁剪前范数非有限'
        elif args.mode == 'formal':
            history.append((loss, grad))
            reason = instability(idx+1, warmup, list(history))
        if reason:
            if rank == 0:
                dump(args.output / 'stop.json', {'step': idx+1, 'reason': reason, 'loss': str(loss), 'preclip_grad': str(grad)})
            raise ValueError(f'第 {idx+1} 步停止：{reason}（损失 {loss}，裁剪前范数 {grad}）')
        lr = schedule(idx, updates, warmup, args.lr)
        if args.mode != 'fixed':
            optimizer.param_groups[0]['lr'] = lr
            optimizer.step()
        elif rank == 0 and args.save_gradient:
            gradients = []
            for parameter in params:
                assert parameter.grad is not None
                gradients.append(parameter.grad.reshape(-1).cpu())
            torch.save(torch.cat(gradients), args.output / f'grad-{idx+1}-{occurrence}.pt')
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        local = torch.tensor([time.monotonic()-stamp, torch.cuda.max_memory_allocated()/2**30,
                              torch.cuda.max_memory_reserved()/2**30], device=device, dtype=torch.float64)
        measured = [torch.empty_like(local) for _ in range(world)]
        if world > 1:
            dist.all_gather(measured, local)
        else:
            measured[0] = local
        stats = [t.tolist() for t in measured]
        line = {'step': idx+1, 'loss': loss, 'preclip_grad': grad, 'grad_gt_100': grad > 100,
                'lr': lr, 'seconds': max(x[0] for x in stats), 'per_card': stats,
                'denominator': denominator, 'padded_tokens': costs, 'assignment': groups}
        if micro_losses is not None:
            line['micro_losses'] = micro_losses.tolist()
        if args.mode == 'formal' and idx+1 in closed:
            line['validation'] = validate()
        if rank == 0:
            with curve.open('a') as stream:
                write_line(stream, line)
            print(line, flush=True)
            if args.mode == 'formal' and idx+1 in closed:
                dest = args.output / f'step-{idx+1:06d}'
                tmp = args.output / f'.step-{idx+1:06d}.partial'
                model.save_pretrained(tmp)
                torch.save({'step': idx+1, 'signature': signature, 'optimizer': optimizer.state_dict()}, tmp / 'state.pt')
                tmp.rename(dest)
                if args.publish_to:
                    enqueue(dest, args.publish_to / dest.name)
        if world > 1:
            dist.barrier()
    if rank == 0:
        if args.bench_adapter:
            tmp = args.output / '.adapter.partial'
            model.save_pretrained(tmp)
            tmp.rename(args.output / 'adapter')
        dump(args.output / 'done.json', {'mode': args.mode, 'updates': updates})


def main():
    import torch
    from torch import distributed as dist

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('fixed', 'bench', 'probe', 'formal'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--publish-to', type=Path, help='共享盘镜像；--output 指定本地盘，后台复制并校验')
    p.add_argument('--knowledge-epochs', type=int, choices=(2, 3), default=3)
    p.add_argument('--lr', type=float, choices=(7e-5, 1e-4, 1.41e-4), default=1e-4)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--fixed-steps', type=int, nargs='+')
    p.add_argument('--save-gradient', action='store_true')
    p.add_argument('--bench-adapter', action='store_true', help='另存计时短训的末步 LoRA，用于评测冒烟')
    p.add_argument('--pin-kernels', action='store_true')
    p.add_argument('--assignment', choices=('balanced', 'cyclic'), default='balanced')
    p.add_argument('--approval', type=Path)
    args = p.parse_args()
    rank = int(os.getenv('LOCAL_RANK', '0'))
    world = int(os.getenv('WORLD_SIZE', '1'))
    cards = os.getenv('CUDA_VISIBLE_DEVICES', '').split(',')
    if (len(cards) != world or len(set(cards)) != world or not set(cards) <= set('01234567') or
            rank != int(os.getenv('RANK', '0')) or os.getenv('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID'):
        p.error('只支持按 PCI_BUS_ID 显式选卡的单机运行')
    if args.mode == 'formal' and (args.approval is None or not args.approval.is_file() or world not in (7, 8)):
        p.error('正式训练需要负责人确认和七或八张卡')
    if args.bench_adapter and (args.mode != 'bench' or not 1 <= args.steps <= 32):
        p.error('冒烟 LoRA 只允许从 1–32 步计时短训保存')
    if args.pin_kernels and args.mode != 'fixed':
        p.error('固定算子只用于梯度诊断')
    if args.mode == 'probe' and not 200 <= args.steps <= 300:
        p.error('短跑限 200–300 步')
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    if world > 1:
        dist.init_process_group('nccl', device_id=device)
    try:
        train(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
