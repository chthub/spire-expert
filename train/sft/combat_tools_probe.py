"""三分钟 GPU 探针：从全量训练文件抽样，沿用同样的训练步。"""
import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

from train.sft.combat_tools_train import BASE, features
from train.sft.knowledge_fast import build_loss_module, collate, plan_microbatches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('--steps', type=int, default=60)
    a = p.parse_args()
    start = time.monotonic()
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from peft import LoraConfig, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError('需要独占一张支持 bf16 的卡')
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    with a.data.open('rb') as f:
        offsets = []
        while (offset := f.tell()) >= 0 and f.readline():
            offsets.append(offset)
        vectors = []
        for offset in sorted(random.Random(42).sample(offsets, 1600)):
            f.seek(offset)
            vectors.append(features(tokenizer, json.loads(f.readline())))
    lengths = [len(v['input_ids']) for v in vectors]
    model = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa')
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0, target_modules='all-linear', task_type='CAUSAL_LM'))
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            module.cast_input_dtype_enabled = False
    model.to('cuda')
    trainable = [x for x in model.parameters() if x.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0., fused=True)
    loss_module = build_loss_module(model, 256, False)
    print(json.dumps({'gpu': torch.cuda.get_device_name(), 'model_dtype': str(model.dtype), 'autocast': 'bfloat16',
                      'attention': model.config._attn_implementation, 'transformer_checkpointing': model.is_gradient_checkpointing,
                      'loss_checkpointing': True, 'setup_seconds': time.monotonic() - start}), flush=True)
    for remaining, budget in zip((3, 2, 1), (4096, 16384, 32768), strict=True):
        end = time.monotonic() + max(0., start + 169 - time.monotonic()) / remaining
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        batches = plan_microbatches(lengths, token_budget=budget, seed=42, epoch=0)
        stats = []
        oom = False
        kernel = []
        profiler = None

        def step(ids):
            batch = collate(vectors, ids, tokenizer.pad_token_id)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = loss_module(*(batch[k].to('cuda') for k in ('input_ids', 'positions', 'targets'))) / batch['loss_tokens']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            return batch['real_tokens']

        try:
            for i, ids in enumerate(batches[:a.steps+1]):
                if i and time.monotonic() >= end:
                    break
                t = time.monotonic()
                if not i:
                    if budget == 4096:
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                            step(ids)
                        kernel = sorted({x.key for x in profiler.key_averages() if 'scaled_dot_product' in x.key})
                    else:
                        step(ids)
                    continue
                tokens = step(ids)
                stats.append((tokens, time.monotonic()-t))
        except torch.OutOfMemoryError:
            oom = True
        optimizer.zero_grad(set_to_none=True)
        seconds = sum(t for _, t in stats)
        print(json.dumps({'budget': budget, 'steps': len(stats), 'tokens': sum(n for n, _ in stats), 'seconds': seconds,
                          'token_s': sum(n for n, _ in stats) / seconds if seconds else None, 'oom': oom,
                          'allocated_gib': torch.cuda.max_memory_allocated()/2**30,
                          'reserved_gib': torch.cuda.max_memory_reserved()/2**30, 'attention_ops': kernel}), flush=True)
        del profiler


if __name__ == '__main__':
    main()
