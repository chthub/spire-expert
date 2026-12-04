"""统一训练：八个 4096-token 微批、FP32 LoRA 求和、本地存档与异步镜像。"""

from release_config import path as release_path
import argparse
import hashlib
import json
import os
import pickle
import shutil
import time
from datetime import timedelta
from pathlib import Path
from typing import cast

from train.sft.checkpoint_publish import checkpoint_dirs, enqueue, require_local
from train.sft.combat_27b_data import MODEL, digest
from train.sft.combat_27b_train import schedule
from train.sft.combat_tools_stable_data import grouped_plan
from train.sft.unified_data import LOCAL, PUBLISH

INITIAL = release_path('INITIAL_ADAPTER', 'models/initial-step-001199').resolve()
CACHE = release_path('TOKENIZER', 'models/Qwen3.8-27B')


def complete_micro_batches(micros, width=8):
    """从全局可拆微批补足尾步，不丢行、不重复，不超过原微批预算。"""
    parts = [list(part) for part in micros]
    missing = (-len(parts)) % width
    for part in sorted(parts, key=len, reverse=True):
        while len(part) > 1 and missing:
            parts.append([part.pop()])
            missing -= 1
        if not missing:
            break
    if missing:
        raise ValueError('独立行不足，无法组为八个非空微批')
    return [parts[i:i+width] for i in range(0, len(parts), width)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'formal'))
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--gradient-probe', action='store_true')
    args = parser.parse_args()
    if args.save_every < 1:
        raise ValueError('检查点间隔必须为正整数')
    rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    if world not in (4, 7, 8) or os.environ['CUDA_VISIBLE_DEVICES'] != ','.join(map(str, range(world))):
        raise ValueError('统一训练要求四／七／八卡，更新始终使用八个微批')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
    if world == 4:
        os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '4'
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch import distributed as dist
    from transformers import Qwen3_5ForConditionalGeneration

    from rl.combat.iteration_parallel_train import sum_gradients
    from train.sft import combat_27b_train as core
    from train.sft.knowledge_fast import collate

    out = LOCAL / ('gradient-probe' if args.gradient_probe else args.mode)
    out.mkdir(exist_ok=True)
    require_local(out)
    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    dist.init_process_group('nccl', timeout=timedelta(seconds=540), device_id=device)
    try:
        with (LOCAL / 'features.pkl').open('rb') as stream:
            sources, pad = pickle.load(stream)
        vectors = [v for group in sources.values() for v in group]
        lengths = [len(v['input_ids']) for v in vectors]
        plan = complete_micro_batches(part for step in grouped_plan(lengths, 1) for part in step)
        plan_sha = hashlib.sha256(json.dumps(plan, separators=(',', ':')).encode()).hexdigest()
        registered = json.loads((LOCAL / 'planned.json').read_text())
        if plan_sha != registered['plan_sha256'] or len(plan) != registered['updates']:
            raise ValueError('实际组批与CPU预检登记不同')
        warmup = max(1, round(len(plan) * .05))
        initial_record = json.loads((LOCAL / 'initial.json').read_text())
        local_initial = Path(initial_record['local'])
        initial_digest = digest(local_initial / 'adapter_model.safetensors')
        if initial_record['source'] != str(INITIAL) or initial_digest != initial_record['sha256']['adapter_model.safetensors']:
            raise ValueError('本地初始权重与冻结起点不同')
        signature = {'features': digest(LOCAL / 'features.pkl'), 'initial': initial_digest, 'plan_sha256': plan_sha,
                     'updates': len(plan), 'warmup': warmup, 'peak': 1e-4, 'floor': 1e-5, 'clip': 1., 'world': world,
                     'microbudget': 4096, 'mode': args.mode}
        if world in (4, 7):
            signature['assignment'] = 'two-contiguous-micro-per-rank' if world == 4 else 'balanced-eight-micro-seven-rank'
        if args.save_every != 500:
            signature['save_every'] = args.save_every
        if (out / 'signature.json').exists() and json.loads((out / 'signature.json').read_text()) != signature:
            raise ValueError('恢复签名变化')
        if rank == 0:
            (out / 'signature.json').write_text(json.dumps(signature, indent=2) + '\n')
        core.MODEL = CACHE
        torch.manual_seed(42)
        model, loss_module, params = core.model_on(device, False)
        base = cast(Qwen3_5ForConditionalGeneration, model.get_base_model())
        base.config._name_or_path = str(MODEL)
        model.peft_config['default'].base_model_name_or_path = str(MODEL)
        checkpoints = checkpoint_dirs(out)
        previous = checkpoints[-1] if checkpoints else local_initial
        if checkpoints and not (previous / 'adapter_model.safetensors').exists():
            from train.sft.unified_disk import shared_checkpoint
            restored = shared_checkpoint(previous, wait=True)
            if restored is None:
                raise ValueError('缺少已验证的恢复存档')
            previous = restored
        loaded = set_peft_model_state_dict(model, load_file(str(previous / 'adapter_model.safetensors')))
        if loaded.unexpected_keys or any('lora_' in key for key in loaded.missing_keys):
            raise ValueError('LoRA 载入存在缺失或未预期的权重')
        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0, fused=True)
        start = 0
        if checkpoints:
            state = torch.load(previous / 'state.pt', map_location='cpu', weights_only=True)
            if state['signature'] != signature:
                raise ValueError('检查点签名变化')
            optimizer.load_state_dict(state['optimizer']); start = state['step']
        print(json.dumps({'event': 'RANK_READY', 'rank': rank, 'initial': initial_digest,
                          'source': str(previous), 'trainable': sum(p.numel() for p in params),
                          'planned_updates': len(plan), 'warmup': warmup}), flush=True)
        counts = [sum(v['completion_mask'][1:]) for v in vectors]
        if args.gradient_probe:
            from train.sft.unified_gradient_probe import run_probe
            run_probe(out, params, loss_module, vectors, plan[0], pad, rank, world, device, collate, sum_gradients)
            return
        limit = min(20, len(plan)) if args.mode == 'smoke' else len(plan)
        shared = PUBLISH / args.mode
        for i in range(start, limit):
            dist.barrier()
            torch.cuda.synchronize()
            stamp = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            micro = plan[i]
            if len(micro) != 8:
                raise ValueError('每步必须为八个独立微批')
            denominator = sum(counts[j] for part in micro for j in part)
            if world == 4:
                groups = [[2 * r, 2 * r + 1] for r in range(4)]
            elif world == 7:
                groups = core.assign([core.micro_cost(part, lengths) for part in micro], world)
            else:
                groups = [[r] for r in range(8)]
            total = torch.zeros((), device=device)
            for index in groups[rank]:
                batch = collate(vectors, micro[index], pad)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = loss_module(*(batch[k].to(device) for k in ('input_ids', 'positions', 'targets'))) / denominator
                total += loss.detach()
                loss.backward()
            sum_gradients(params, total)
            grad = float(torch.nn.utils.clip_grad_norm_(params, 1.))
            if not torch.isfinite(total) or not float('-inf') < grad < float('inf'):
                raise ValueError('损失或梯度非有限')
            lr = schedule(i, len(plan), warmup, 1e-4)
            optimizer.param_groups[0]['lr'] = lr
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            local = [time.monotonic() - stamp, torch.cuda.max_memory_allocated() / 2**30]
            measured: list[list[float]] = [local[:] for _ in range(world)]
            dist.all_gather_object(measured, local)
            row = {'step': i+1, 'loss': float(total), 'grad': grad, 'lr': lr, 'cards': measured,
                   'seconds': max(x[0] for x in measured), 'supervised_tokens': denominator}
            if rank == 0:
                with (out / 'curve.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                print(json.dumps(row), flush=True)
                if (i+1) % args.save_every == 0 or i+1 == limit:
                    from train.sft.unified_disk import preflight
                    if args.mode == 'formal' and world == 4:
                        preflight(LOCAL)
                    save_started = time.monotonic()
                    tmp = out / f'.step-{i+1:06d}.partial'
                    tmp.mkdir(exist_ok=False)
                    model.save_pretrained(str(tmp), safe_serialization=True, save_embedding_layers=False)
                    torch.save({'step': i+1, 'signature': signature, 'optimizer': optimizer.state_dict()}, tmp / 'state.pt')
                    destination = out / f'step-{i+1:06d}'
                    tmp.rename(destination)
                    copy_pid = enqueue(destination, shared / destination.name)
                    event = {'step': i+1, 'local_save_seconds': time.monotonic() - save_started,
                             'copy_pid': copy_pid, 'source': str(destination), 'asynchronous': True}
                    with (out / 'checkpoints.jsonl').open('a') as stream:
                        stream.write(json.dumps(event) + '\n')
                    print(json.dumps(event), flush=True)
                    for old in checkpoint_dirs(out)[:-2]:
                        receipt = out / f'{old.name}.publish.json'
                        if receipt.is_file() and json.loads(receipt.read_text())['status'] == 'verified':
                            shutil.rmtree(old)
            dist.barrier()
        if rank == 0:
            (out / 'done.json').write_text(json.dumps({'updates': limit, 'planned': len(plan), 'mode': args.mode}) + '\n')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
