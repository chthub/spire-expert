"""一张卡、一份全新 LoRA：用整个更新的监督 token 作梯度分母。"""
import argparse
import json
import math
import os
import pickle
import time
from pathlib import Path

from datagen.combat_tools.collect import write_line
from train.sft.combat_tools_stable_data import ARMS, BASE, BUDGET, SEED, grouped_plan
from train.sft.knowledge_fast import build_loss_module, collate, plan_microbatches

LR = 1e-4


def schedule(i, total, warmup):
    if i < warmup:
        return LR * (i + 1) / warmup
    return LR * (1 + math.cos(math.pi * (i - warmup) / max(1, total - warmup - 1))) / 2


def validation_steps(total):
    return {(i * total + 19) // 20 for i in range(1, 21)}


def gradient_scale(supervised_per_micro):
    total = sum(supervised_per_micro)
    if total <= 0:
        raise ValueError('整次更新没有受监督 token')
    return total


def resume_checkpoint(output):
    ready = [p for p in output.glob('resume-*')
             if p.name.removeprefix('resume-').isdigit() and (p / 'optimizer.pt').is_file()]
    return max(ready, key=lambda p: int(p.name.removeprefix('resume-')), default=None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=tuple(ARMS))
    p.add_argument('root', type=Path)
    p.add_argument('features', type=Path)
    args = p.parse_args()
    limit, with_qa, epochs = ARMS[args.arm]
    spec = json.loads((args.root / 'plans.json').read_text())[args.arm]
    with args.features.open('rb') as f:
        tools, qa, val, indices, pad = pickle.load(f)  # 只读取本次本机分词进程生成的缓存。
    vectors = [tools[i] for i in sorted(indices[:limit])] if limit else tools
    if with_qa:
        vectors += qa
    del tools, qa, indices
    lengths = [len(x['input_ids']) for x in vectors]
    plan = list(grouped_plan(lengths, epochs))
    total, _warmup = len(plan), spec['warmup']
    assert total == spec['updates'] and sum(lengths) * epochs == spec['tokens']
    save = {total, (total + 1) // 2} if args.arm == 'D' else {total}
    assert (args.root / 'go').is_file()
    train(vectors, plan, val, pad, spec, args.root / args.arm, save)


def train(vectors, plan, val, pad, spec, output, save, *, resumable=False):
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer
    from transformers import AutoModelForCausalLM

    assert torch.cuda.device_count() == 1
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    supervised = [sum(r['completion_mask'][1:]) for r in vectors]
    total, warmup = len(plan), spec['warmup']
    steps_val = validation_steps(total)
    output.mkdir(exist_ok=True)
    curve = output / 'curve.jsonl'
    if not resumable and (any(output.glob('step-*')) or curve.exists()):
        raise ValueError('稳定复跑只允许从底座开始；不能覆盖已有曲线')
    final = output / f'step-{total:06d}'
    if resumable and (final / 'optimizer.pt').is_file():
        (output / 'done').touch()
        return
    resume = resume_checkpoint(output) if resumable else None
    start = int(resume.name.split('-')[1]) if resume else 0
    model = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa')
    model.config.use_cache = False
    if resume:
        model = PeftModel.from_pretrained(model, resume, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0, target_modules='all-linear', task_type='CAUSAL_LM'))
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            module.cast_input_dtype_enabled = False
    model.to('cuda').train()
    trainable = [x for x in model.parameters() if x.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0., fused=True)
    if resume:
        optimizer.load_state_dict(torch.load(resume / 'optimizer.pt', map_location='cpu', weights_only=True))
    runner = build_loss_module(model, 256, False)
    (output / 'preflight.json').write_text(json.dumps(spec | {'lr': LR, 'clip': 1.0, 'checkpoints': sorted(save),
                                                             'validation_steps': sorted(steps_val)}, indent=2) + '\n')

    def forward(batch):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return runner(*(batch[k].to('cuda') for k in ('input_ids', 'positions', 'targets')))

    def validate():
        runner.eval()
        result = {}
        with torch.no_grad():
            for name, vec in val.items():
                batches = plan_microbatches([len(x['input_ids']) for x in vec], token_budget=BUDGET, seed=SEED,
                                             epoch=0, shuffle=False)
                loss_sum, n = 0., 0
                for group in batches:
                    batch = collate(vec, group, pad)
                    loss_sum += forward(batch).item()
                    n += batch['loss_tokens']
                result[name] = {'loss': loss_sum / n, 'supervised': n, 'rows': len(vec)}
        runner.train()
        return result

    def save_at(dst):
        import shutil

        tmp = dst.with_suffix('.partial')
        if tmp.exists():
            shutil.rmtree(tmp)
        model.save_pretrained(tmp)
        torch.save(optimizer.state_dict(), tmp / 'optimizer.pt')
        tmp.replace(dst)

    if resume:
        prior = []
        with curve.open() as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break
                if row['step'] <= start:
                    prior.append(row)
        assert len(prior) == start + 1 and prior[-1]['step'] == start
        tmp = curve.with_suffix('.partial')
        with tmp.open('w') as f:
            for row in prior:
                write_line(f, row)
        tmp.replace(curve)
    checking = False
    with curve.open('a' if resume else 'w', buffering=1) as stream:
        if not resume:
            write_line(stream, {'step': 0, 'validation': validate()})
        for i in range(start, total):
            group = plan[i]
            t0 = time.monotonic()
            denominator = gradient_scale(sum(supervised[j] for j in ids) for ids in group)
            total_loss = torch.zeros((), device='cuda')
            tokens = 0
            lr = schedule(i, total, warmup)
            optimizer.param_groups[0]['lr'] = lr
            for ids in group:
                batch = collate(vectors, ids, pad)
                tokens += batch['real_tokens']
                recompute = batch['padded_tokens'] > BUDGET
                if recompute != checking:
                    if recompute:
                        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                    else:
                        model.gradient_checkpointing_disable()
                    checking = recompute
                loss = forward(batch)
                (loss / denominator).backward()
                total_loss += loss.detach()
            grad = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=False).item()
            row = {'step': i+1, 'lr': lr, 'tokens': tokens, 'supervised': denominator, 'microbatches': len(group),
                   'loss': total_loss.item() / denominator, 'preclip_grad': grad if math.isfinite(grad) else None,
                   'grad_over_100': grad > 100 or not math.isfinite(grad)}
            if not math.isfinite(grad) or not math.isfinite(row['loss']):
                write_line(stream, row | {'fatal': 'loss 或裁剪前梯度非有限'})
                raise FloatingPointError('loss 或裁剪前梯度非有限')
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            row['seconds'] = time.monotonic() - t0
            if i+1 in steps_val:
                v0 = time.monotonic()
                row['validation'] = validate()
                row['validation_seconds'] = time.monotonic() - v0
            write_line(stream, row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if i+1 in save:
                save_at(output / f'step-{i+1:06d}')
            elif resumable and (i+1 in steps_val or i+1 == warmup):
                import shutil

                dst = output / f'resume-{i+1:06d}'
                save_at(dst)
                for old in output.glob('resume-[0-9]*'):
                    if old != dst and old.is_dir() and not old.name.endswith('.partial'):
                        shutil.rmtree(old)
    (output / 'done').touch()


if __name__ == '__main__':
    main()
