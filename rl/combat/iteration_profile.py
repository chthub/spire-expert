"""同一真实微批测前后向、显存、注意力内核及实现差异；不更新权重。"""
import argparse
import functools
import json
import pickle
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from train.sft.combat_tools_stable_data import grouped_plan
from train.sft.knowledge_fast import build_loss_module, collate


def main():
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('features', type=Path)
    p.add_argument('base', type=Path)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--27b', action='store_true', dest='large')
    p.add_argument('--budget', type=int, default=4096)
    p.add_argument('--flash-comparison', action='store_true')
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    if torch.cuda.device_count() != 1:
        raise ValueError('剖析只允许一张可见卡')
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    def emit(**info):
        print(json.dumps(info, ensure_ascii=False), flush=True)

    with args.features.open('rb') as stream:
        vectors, pad = pickle.load(stream)  # 本机训练缓存。
    lengths = [len(v['input_ids']) for v in vectors]
    plan = list(grouped_plan(lengths, 1))
    candidates = []
    for group in plan[:200]:
        for ids in group:
            n = len(ids) * max(lengths[i] for i in ids)
            if n <= 4096:
                ratio = sum(sum(vectors[i]['completion_mask'][1:]) for i in ids) / n
                candidates.append((n, ratio, ids))
    _, _, ids = min(candidates, key=lambda c: (c[0] < 4032, abs(c[1] - .02), -c[0]))
    if args.large:
        # 只测算力与容量：27B 不使用 4B 分词结果作训练数据。
        ids = [ids[0]]
        v = vectors[ids[0]]
        n = args.budget
        vectors = [{'input_ids': (v['input_ids'] * n)[:n], 'completion_mask': [int(i % 50 == 1) for i in range(n)]}]
        ids = [0]
    params = {'local_files_only': True, 'dtype': torch.bfloat16, 'attn_implementation': 'sdpa', 'device_map': {'': 0}}
    t = time.monotonic()
    if args.large:
        from transformers import Qwen3_5ForConditionalGeneration

        from train.sft.knowledge_27b import TARGET_PATTERNS
        from train.sft.knowledge_27b import build_loss_module as large_loss

        base = Qwen3_5ForConditionalGeneration.from_pretrained(args.base, **params)
        text = base.model.language_model
        model = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, lora_dropout=0., task_type='CAUSAL_LM',
                                               target_modules=TARGET_PATTERNS['all-linear']))
    else:
        base = AutoModelForCausalLM.from_pretrained(args.base, **params)
        text = base.model
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    base.config.use_cache = False
    model.train()
    counts = Counter()
    for name, module in model.named_modules():
        if isinstance(module, BaseTunerLayer):
            module.cast_input_dtype_enabled = False
            counts[name.rsplit('.', 1)[-1]] += 1
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], fused=True, weight_decay=0.)
    trainable = optimizer.param_groups[0]['params']
    emit(load_seconds=time.monotonic()-t, lora=counts, weight_dtypes=dict(Counter(str(p.dtype) for p in base.parameters())),
         trainable=sum(p.numel() for p in trainable), input_rows=ids, attention=text.config._attn_implementation,
         torch=torch.__version__, parameter_gib=torch.cuda.memory_allocated()/2**30)
    batch = collate(vectors, ids, pad)
    emit(batch={k: v for k, v in batch.items() if isinstance(v, int)})
    args_cuda = tuple(batch[k].to('cuda') for k in ('input_ids', 'positions', 'targets'))
    start = time.perf_counter()
    for _ in range(100):
        collate(vectors, ids, pad)
    emit(collate_ms=(time.perf_counter()-start)*10)
    baseline_gradient = None

    def trial(mode, *, profile=False, detail=False):
        nonlocal baseline_gradient
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        mem0 = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        layers = []
        handles = []
        if detail:
            def pre(_module, _inp):
                torch.cuda.reset_peak_memory_stats()

            def post(_module, _inp, out):
                layers.append({'retained_gib': (torch.cuda.memory_allocated()-mem0)/2**30,
                               'peak_above_start_gib': (torch.cuda.max_memory_allocated()-mem0)/2**30,
                               'dtype': str(out.dtype if isinstance(out, torch.Tensor) else out[0].dtype)})

            for layer in text.layers:
                handles.extend((layer.register_forward_pre_hook(pre), layer.register_forward_hook(post)))
        context = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if profile else nullcontext()
        runner = large_loss(model, 256) if args.large else build_loss_module(model, 256, mode == 'full_logits')

        def ce_no_checkpoint(input_ids, positions, targets):
            hidden = text(input_ids=input_ids, use_cache=False).last_hidden_state
            selected = hidden.flatten(0, 1).index_select(0, positions)
            return sum(torch.nn.functional.cross_entropy(base.lm_head(x).float(), y, reduction='sum')
                       for x, y in zip(selected.split(256), targets.split(256), strict=True))

        t0, t1, t2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        kernel = (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION)
                  if mode.startswith('flash') else nullcontext())
        with context as prof, kernel:
            t0.record()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = (ce_no_checkpoint if mode == 'ce_no_checkpoint' else runner)(*args_cuda)
            t1.record()
            fw_peak = torch.cuda.max_memory_allocated()
            for h in handles:
                h.remove()
            (loss / batch['loss_tokens']).backward()
            t2.record()
        t2.synchronize()
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in trainable])).item()
        comparison = None
        if not args.large and mode != 'warmup':
            if baseline_gradient is None:
                baseline_gradient = [p.grad.cpu() for p in trainable]
            else:
                comparison = torch.linalg.vector_norm(torch.stack([
                    (p.grad - g.to('cuda')).norm() for p, g in zip(trainable, baseline_gradient, strict=True)
                ])).item() / norm
        emit(mode=mode, profile=profile, layers=layers or None, fwd_ms=t0.elapsed_time(t1), bwd_ms=t1.elapsed_time(t2),
             before_gib=mem0/2**30, forward_peak_gib=fw_peak/2**30, peak_gib=torch.cuda.max_memory_allocated()/2**30,
             reserved_gib=torch.cuda.max_memory_reserved()/2**30, loss=loss.item()/batch['loss_tokens'], grad=norm,
             gradient_relative_l2=comparison,
             attention_ops=[e.key for e in prof.key_averages() if 'scaled_dot_product' in e.key] if prof else None)

    if args.large:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    trial('warmup')
    # 把 AdamW 状态纳入常态显存；lr=0，保证后面各试验权重不变。
    optimizer.param_groups[0]['lr'] = 0.
    optimizer.step()
    modes = (['baseline'] if args.large else ['baseline', 'flash', 'flash_causal'] if args.flash_comparison
             else ['baseline', 'full_logits', 'ce_no_checkpoint', 'mlp_checkpoint', 'all_checkpoint'])
    forward = text.forward
    for mode in modes:
        old = [layer.mlp.forward for layer in text.layers] if mode == 'mlp_checkpoint' else []
        try:
            if mode == 'flash_causal':
                # 本脚本只测不拼接、独立行且右补齐的批；因果边界由 SDPA 内核表达。
                assert not text.has_sliding_layers
                text.forward = functools.partial(forward, attention_mask={'full_attention': None})
            if old:
                for layer, fn in zip(text.layers, old, strict=True):
                    layer.mlp.forward = functools.partial(checkpoint, fn, use_reentrant=False, preserve_rng_state=False)
            if mode == 'all_checkpoint':
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            for _ in range(args.repeats):
                trial(mode)
            if not args.large and mode in ('baseline', 'flash_causal'):
                trial(mode, profile=True, detail=True)
        except torch.cuda.OutOfMemoryError:
            emit(mode=mode, oom=True)
        except RuntimeError as exc:
            if not mode.startswith('flash'):
                raise
            emit(mode=mode, error=str(exc))
        finally:
            text.forward = forward
            if old:
                for layer, fn in zip(text.layers, old, strict=True):
                    layer.mlp.forward = fn


if __name__ == '__main__':
    main()
