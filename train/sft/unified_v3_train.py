"""第三版单卡20步无权重冒烟；正式8卡入口须显式传独立审查后的数据SHA。"""
from release_config import path as release_path
import argparse
import hashlib
import json
import os
import pickle
import shutil
import time
from bisect import bisect_right
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from train.sft.combat_27b_data import MODEL, digest
from train.sft.unified_v3_protocol import DATA, OUT, ROOT, dump, load

def choose_smoke_steps(plan, source_ends, n=20):

    def sources(step):
        return {bisect_right(source_ends, i) for part in step for i in part}
    selected = list(range(min(n, len(plan))))
    covered = set.union(*(sources(plan[i]) for i in selected))
    for wanted in set(range(len(source_ends))) - covered:
        replacement = next((i for i, step in enumerate(plan) if wanted in sources(step)))
        for at in range(len(selected) - 1, -1, -1):
            proposed = selected[:at] + selected[at + 1:] + [replacement]
            if covered | {wanted} <= set.union(*(sources(plan[i]) for i in proposed)):
                selected = proposed
                covered |= {wanted}
                break
        else:
            raise ValueError('20步无法覆盖全部来源')
    return selected

def verify_frozen(reviewed=None):
    actual = digest(DATA / 'manifest.json')
    frozen = (DATA / 'DATA-FROZEN').read_text().strip()
    if actual != frozen:
        raise ValueError('manifest与冻结回执不同')
    if reviewed is not None and reviewed != frozen:
        raise ValueError('批准的数据SHA不是冻结数据')
    record = load(DATA / 'manifest.json')
    for name in ('features.pkl', 'plan.pkl', 'initial.json', 'planned.json'):
        if digest(DATA / name) != record['files_sha256'][name]:
            raise ValueError(f'冻结文件变化：{name}')
    return (record, frozen)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'formal'))
    parser.add_argument('--reviewed-data-sha')
    args = parser.parse_args()
    if args.mode == 'formal' and (not args.reviewed_data_sha):
        raise ValueError('阶段A禁止正式训练；阶段B须负责人另行批准并传--reviewed-data-sha')
    manifest, frozen = verify_frozen(args.reviewed_data_sha)
    world = 1 if args.mode == 'smoke' else int(os.environ.get('WORLD_SIZE', '0'))
    rank = 0 if world == 1 else int(os.environ['LOCAL_RANK'])
    from train.sft import unified_gpu
    if args.mode == 'smoke':
        while True:
            cards = unified_gpu.snapshot()
            apps = unified_gpu.applications()
            idle = [i for i in (0, 1, 2, 3, 4, 6, 7) if unified_gpu.idle([i], cards, apps)]
            if idle:
                gpu = idle[0]
                break
            time.sleep(30)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    else:
        if world != 8:
            raise ValueError('第三版正式训练必须8卡各一个微批')
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5,6,7')
        if visible != '0,1,2,3,4,5,6,7':
            raise ValueError('阶段B须事先由负责人调配全部8卡')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
        gpu = rank
    free = shutil.disk_usage('/server').free
    if free < 10 * 1024 ** 3:
        raise ValueError(f'/server不足10GiB：{free}，先清自己已镜像内容')
    for name, folder in [('TORCHINDUCTOR_CACHE_DIR', 'compile-cache'), ('TRITON_CACHE_DIR', 'triton-cache'), ('TMPDIR', 'tmp')]:
        path = ROOT / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '4'
    import torch
    # GPU专用依赖在正式训练环境按训练锁文件安装，基础CPU环境只加载入口。
    from importlib import import_module
    set_peft_model_state_dict = import_module('peft').set_peft_model_state_dict
    from safetensors.torch import load_file
    from torch import distributed as dist
    Qwen3_5ForConditionalGeneration = import_module('transformers').Qwen3_5ForConditionalGeneration
    from rl.combat.iteration_parallel_train import sum_gradients
    from train.sft import combat_27b_train as core
    from train.sft.knowledge_fast import collate
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    if world == 8:
        dist.init_process_group('nccl', timeout=timedelta(seconds=3600), device_id=device)
    try:
        with (DATA / 'features.pkl').open('rb') as f:
            sources, pad = pickle.load(f)
        with (DATA / 'plan.pkl').open('rb') as f:
            plan = pickle.load(f)
        if hashlib.sha256(json.dumps(plan, separators=(',', ':')).encode()).hexdigest() != manifest['planned']['plan_sha256']:
            raise ValueError('实际组批签名变化')
        names = list(sources)
        vectors = [v for group in sources.values() for v in group]
        ends = []
        count = 0
        for group in sources.values():
            count += len(group)
            ends.append(count)
        supervised = [int(v['completion_mask'][1:].sum(dtype='int64')) for v in vectors]
        initial = manifest['initial']
        checkpoint = Path(initial['source'])
        if digest(checkpoint / 'adapter_model.safetensors') != initial['adapter_sha256']:
            raise ValueError('第二版起点权重变化')
        core.MODEL = release_path('TRAIN_MODEL_RUNTIME', str(release_path('FORMAL_MODEL_RUNTIME', 'local/formal-model-runtime') / 'model'))
        model, loss_module, params = core.model_on(device, False)
        cast(Any, model.get_base_model()).config._name_or_path = str(MODEL)
        model.peft_config['default'].base_model_name_or_path = str(MODEL)
        loaded = set_peft_model_state_dict(model, load_file(str(checkpoint / 'adapter_model.safetensors')))
        if loaded.unexpected_keys or any(('lora_' in key for key in loaded.missing_keys)):
            raise ValueError('起点LoRA键不完整')
        optimizer = torch.optim.AdamW(params, lr=0.0001, weight_decay=0, fused=True)
        if optimizer.state:
            raise ValueError('优化器未从空状态开始')
        steps = choose_smoke_steps(plan, ends) if args.mode == 'smoke' else list(range(len(plan)))
        root = OUT / 'smoke' if args.mode == 'smoke' else ROOT / 'formal'
        root.mkdir(parents=True, exist_ok=True)
        if (root / 'curve.jsonl').exists():
            raise FileExistsError('输出已有更新，不能覆盖实测记录')
        counts = {n: 0 for n in names}
        records = []
        for step_index, plan_index in enumerate(steps):
            if world == 8:
                dist.barrier()
            torch.cuda.synchronize()
            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            micro = plan[plan_index]
            denominator = sum((int(supervised[i]) for part in micro for i in part))
            if len(micro) != 8 or denominator <= 0:
                raise ValueError('8微批或监督分母错误')
            parts = micro if world == 1 else [micro[rank]]
            total = torch.zeros((), device=device)
            local_sources = {n: 0 for n in names}
            micro_seconds = []
            for part in parts:
                stamp = time.monotonic()
                batch = collate(vectors, part, pad)
                for i in part:
                    local_sources[names[bisect_right(ends, i)]] += int(supervised[i])
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = loss_module(*(batch[k].to(device) for k in ('input_ids', 'positions', 'targets'))) / denominator
                total += loss.detach()
                loss.backward()
                torch.cuda.synchronize()
                micro_seconds.append(time.monotonic() - stamp)
            if world == 8:
                sum_gradients(params, total)
                source_tensor = torch.tensor([local_sources[n] for n in names], dtype=torch.int64, device=device)
                dist.all_reduce(source_tensor, op=dist.ReduceOp.SUM)
                local_sources = dict(zip(names, source_tensor.cpu().tolist(), strict=True))
            grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if not torch.isfinite(total) or not float('-inf') < grad < float('inf'):
                raise ValueError('非有限损失或梯度')
            lr = core.schedule(step_index, len(plan), manifest['planned']['warmup'], 0.0001)
            optimizer.param_groups[0]['lr'] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            for name, n in local_sources.items():
                counts[name] += n
            row = {'step': step_index + 1, 'frozen_plan_index': plan_index, 'loss': float(total), 'grad': grad, 'lr': lr, 'seconds': time.monotonic() - started, 'micro_seconds': micro_seconds, 'supervised_tokens': denominator, 'source_supervised_tokens': local_sources, 'gpu_peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30}
            if rank == 0:
                with (root / 'curve.jsonl').open('a') as f:
                    f.write(json.dumps(row, allow_nan=False) + '\n')
                print(json.dumps(row), flush=True)
                records.append(row)
            if args.mode == 'formal' and (step_index + 1) % 1000 == 0 or (args.mode == 'formal' and step_index + 1 == len(plan)):
                if rank == 0:
                    if shutil.disk_usage('/server').free < 10 * 1024 ** 3:
                        raise ValueError('保存前/server不足10GiB')
                    from train.sft.checkpoint_publish import publish
                    destination = root / f'step-{step_index + 1:06d}'
                    destination.mkdir()
                    model.save_pretrained(str(destination), safe_serialization=True, save_embedding_layers=False)
                    torch.save({'step': step_index + 1, 'optimizer': optimizer.state_dict(), 'manifest_sha256': frozen}, destination / 'state.pt')
                    hashes = publish(destination, OUT / 'formal' / destination.name)
                    shutil.rmtree(destination)
                    destination.mkdir()
                    dump(destination / 'shared-checkpoint.json', {'verified': True, 'shared': str(OUT / 'formal' / destination.name), 'sha256': hashes})
                dist.barrier()
        if rank == 0:
            if args.mode == 'smoke' and (len(records) != 20 or any((n <= 0 for n in counts.values()))):
                raise ValueError('20步未覆盖所有来源')
            dump(root / 'done.json', {'mode': args.mode, 'updates': len(steps), 'manifest_sha256': frozen, 'gpu': gpu, 'world_size': world, 'planned_updates': len(plan), 'initial_adapter_sha256': initial['adapter_sha256'], 'optimizer_reset': True, 'scheduler_reset': True, 'saved_weights': 0 if args.mode == 'smoke' else '镜像校验后立即释放本地', 'source_supervised_tokens': counts})
    finally:
        if world == 8:
            dist.destroy_process_group()
if __name__ == '__main__':
    main()
