"""单卡局内 LoRA；沿用知识训练的分桶、稀疏词表损失及优化器。"""

from release_config import path as release_path
import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import rows, write_line
from train.sft.knowledge_fast import (
    build_loss_module,
    collate,
    learning_rate_at,
    plan_microbatches,
)

BASE = release_path('COMBAT_TOOLS_TRAIN_MODELS_QWEN3_4B_INSTRUCT_2507', 'models/Qwen3-4B-Instruct-2507')
TEMPLATE = {'enable_thinking': False}
IM_START, IM_END = '<|im_start|>', '<|im_end|>'


def normalize_messages(messages):
    # vLLM 先把 OpenAI 协议中的 arguments 字符串解析为对象，再交给原生 Jinja。
    return [m if not m.get('tool_calls') else m | {'tool_calls': [
        c | {'function': c['function'] | {'arguments': json.loads(c['function']['arguments'])}}
        for c in m['tool_calls']]} for m in messages]


def render(tokenizer, messages, tools, prompt):
    return tokenizer.apply_chat_template(normalize_messages(messages), tools=tools or None, tokenize=False,
                                         add_generation_prompt=prompt, **TEMPLATE)


def features(tokenizer, row):
    messages = row['messages']
    indices = row['supervise']
    content = render(tokenizer, messages, row['tools'], False)
    spans = []
    for i in indices:
        if messages[i]['role'] != 'assistant':
            raise ValueError('只能监督 assistant 输出')
        before = render(tokenizer, messages[:i], row['tools'], True)
        after = render(tokenizer, messages[:i+1], row['tools'], False)
        if not content.startswith(after) or not after.startswith(before) or not after.endswith(IM_END + '\n'):
            raise ValueError(f'{row["id"]} 生成提示与监督边界不一致')
        start, stop = len(before), len(after) - 1
        chunk = content[start:stop]
        if IM_START in chunk or chunk.count(IM_END) != 1 or ('tool_calls' in messages[i] and '<tool_call>' not in chunk):
            raise ValueError('生成范围不唯一，或原生模板遗漏工具调用')
        spans.append((start, stop))
    encoded = tokenizer(content, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded['input_ids']
    mask = []
    for a, b in encoded['offset_mapping']:
        inside = any(s <= a < b <= e for s, e in spans)
        if not inside and any(a < e and s < b for s, e in spans):
            raise ValueError('分词跨过监督边界')
        mask.append(int(inside))
    if not any(mask[1:]) or ids[0] != tokenizer.convert_tokens_to_ids(IM_START):
        raise ValueError('缺少监督 token 或对话开头标记')
    return {'input_ids': ids, 'completion_mask': mask}


def stat(values):
    xs = sorted(values)
    return {str(q): xs[round(q*(len(xs)-1))] for q in (0, .25, .5, .75, .95, 1)} if xs else {}


_TOKENIZER = None


def encode_rows(tokenizer, rows, pool=None):
    if pool is None:
        return [features(tokenizer, row) for row in rows]
    return list(pool.map(encode_row, rows, chunksize=32))


def encode_row(row):
    return features(_TOKENIZER, row)


def init_encoder(tokenizer):
    global _TOKENIZER
    _TOKENIZER = tokenizer


def checkpoint_steps(total, quarters):
    return {max(1, (total * n + 3) // 4) for n in (1, 2)} if quarters else set()


def prepared(tokenizer, path, arm, limit, knowledge, seed, page_qa=None, *, pool=None):
    if limit and page_qa is not None:
        # 先用随机行号做嵌套样本，避免取文件开头的角色／种子偏置。
        with path.open('rb') as stream:
            offsets = []
            while (offset := stream.tell()) >= 0 and stream.readline():
                offsets.append(offset)
            if len(offsets) < limit:
                raise ValueError('工具回合不足指定档位')
            random.Random(seed).shuffle(offsets)
            data = []
            for offset in sorted(offsets[:limit]):
                stream.seek(offset)
                data.append(json.loads(stream.readline()))
    else:
        data = list(rows(path))
        if limit:
            data = data[:limit]
    if not data or any(r.get('split') != 'train' for r in data):
        raise ValueError('只读训练切分')
    if arm == 'C':
        data = data[:len(data)//2]
    vectors = encode_rows(tokenizer, data, pool)
    info = {kind: sum(len(vec['input_ids']) for row, vec in zip(data, vectors, strict=True) if row['kind'] == kind)
            for kind in Counter(r['kind'] for r in data)}
    target = sum(info.values())
    if arm == 'B':
        from train.sft.knowledge_data import validate_row

        # 两遍扫描：只缓存随机行号，不把数百 MB 的元数据留在内存。
        with knowledge.open('rb') as stream:
            offsets = []
            while (offset := stream.tell()) >= 0 and stream.readline():
                offsets.append(offset)
            random.Random(seed).shuffle(offsets)
            count = 0
            for offset in offsets:
                stream.seek(offset)
                r = json.loads(stream.readline())
                validate_row(r, 'qa')
                vec = features(tokenizer, {'id': r['id'], 'messages': r['prompt'] + r['completion'], 'tools': [], 'supervise': [2]})
                if len(vec['input_ids']) <= 16384:
                    vectors.append(vec)
                    count += len(vec['input_ids'])
                    if count >= target:
                        break
            if count < target:
                raise ValueError('知识子样本不足 1:1')
            info['knowledge'] = count
    if page_qa:
        questions = list(rows(page_qa))
        if not questions or any(r['split'] != 'train' or r['kind'] != 'page_qa' or r['tools'] or r['supervise'] != [1]
                                or [m['role'] for m in r['messages']] != ['user', 'assistant'] for r in questions):
            raise ValueError('读回合页题格式或切分不符')
        extra = encode_rows(tokenizer, questions, pool)
        vectors.extend(extra)
        info['page_qa'] = sum(len(x['input_ids']) for x in extra)
    if any(len(x['input_ids']) > 16384 for x in vectors):
        raise ValueError('样本超过服务窗口；不截断')
    return vectors, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--arm', choices=('A', 'B', 'C'), required=True)
    p.add_argument('--model', type=Path, default=BASE)
    p.add_argument('--knowledge', type=Path, default=release_path('COMBAT_TOOLS_TRAIN_DATA_KNOWLEDGE_V0_MERGED_V7_QA_JSONL', 'data/knowledge/v0/merged_v7/qa.jsonl'))
    p.add_argument('--limit', type=int)
    p.add_argument('--page-qa', type=Path)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--max-steps', type=int)
    p.add_argument('--checkpoint-every', type=int, default=0)
    p.add_argument('--decision-checkpoints-only', action='store_true')
    p.add_argument('--checkpoint-long-sequences', type=int, default=0)
    p.add_argument('--token-budget', type=int, choices=(4096, 16384, 32768))
    p.add_argument('--quarter-checkpoints', action='store_true')
    p.add_argument('--encode-workers', type=int, default=0)
    p.add_argument('--compile', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise ValueError('只暴露一张已确认空闲的卡')
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in {'encode_workers', 'token_budget', 'decision_checkpoints_only', 'checkpoint_long_sequences'}}
    budget = args.token_budget or 4096
    if not config['quarter_checkpoints']:
        del config['quarter_checkpoints']
    with args.data.open('rb') as stream:
        config['data_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if args.page_qa:
        with args.page_qa.open('rb') as stream:
            config['page_qa_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    config.update(rank=64, alpha=128, budget=budget, lr=2e-4, clip=1.0, warmup=.05, weight_decay=0.0)
    cfg = args.output / 'config.json'
    if cfg.exists():
        previous = json.loads(cfg.read_text())
        if args.decision_checkpoints_only:
            previous['checkpoint_every'] = config['checkpoint_every']
        if previous != config:
            raise ValueError('恢复配置不一致')
    else:
        cfg.write_text(json.dumps(config, indent=2) + '\n')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prepare_args = (tokenizer, args.data, args.arm, args.limit, args.knowledge, args.seed, args.page_qa)
    if args.encode_workers:
        with ProcessPoolExecutor(args.encode_workers, mp_context=get_context('fork'), initializer=init_encoder,
                                 initargs=(tokenizer,)) as pool:
            vectors, mix = prepared(*prepare_args, pool=pool)
    else:
        vectors, mix = prepared(*prepare_args)
    val_path = args.data.with_name('imitation.jsonl')
    val = [features(tokenizer, r) for i, r in enumerate(rows(val_path)) if i < 32] if val_path.exists() else []
    lengths = [len(f['input_ids']) for f in vectors]
    plan = [batch for epoch in range(args.epochs) for batch in plan_microbatches(
        lengths, token_budget=budget, seed=args.seed, epoch=epoch, sort_window=8192, max_rows=4096, rows_per_batch=None)]
    total = min(args.max_steps or len(plan), len(plan))
    milestones = checkpoint_steps(total, args.quarter_checkpoints)
    n_qa = sum(1 for _ in rows(args.page_qa)) if args.page_qa else 0
    supervised = [sum(v['completion_mask']) for v in vectors]
    info = {'samples': len(vectors), 'tool_samples': len(vectors) - n_qa, 'qa_samples': n_qa,
            'total_tokens': sum(lengths), 'supervised_tokens': sum(supervised), 'mix_token': mix,
            'training_tokens': sum(lengths[j] for batch in plan[:total] for j in batch),
            'training_supervised_tokens': sum(supervised[j] for batch in plan[:total] for j in batch),
            'lengths': stat(lengths), 'longest': max(lengths), 'truncated': 0,
            'steps': total, 'lr': config['lr'], 'epochs': args.epochs, 'budget': budget, 'milestones': sorted(milestones),
            'lora': {'rank': config['rank'], 'alpha': config['alpha'], 'dropout': 0, 'target': 'all-linear'}}
    (args.output / 'preflight.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(info, ensure_ascii=False), flush=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation='sdpa')
    base.config.use_cache = False
    completed = sorted(d for d in args.output.glob('step-*') if (d/'optimizer.pt').exists())
    last = completed[-1] if completed else None
    model = PeftModel.from_pretrained(base, last, is_trainable=True) if last else get_peft_model(base, LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0, target_modules='all-linear', bias='none', task_type='CAUSAL_LM'))
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            module.cast_input_dtype_enabled = False
    model.to('cuda')
    model.train()
    if args.compile:
        for layer in base.model.layers:
            layer.compile(dynamic=True)
    trainable = [x for n, x in model.named_parameters() if x.requires_grad and 'lora_' in n]
    assert len(trainable) == sum(x.requires_grad for x in model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.0, fused=True)
    begin = int(last.name.split('-')[1]) if last else 0
    if last:
        optimizer.load_state_dict(torch.load(last/'optimizer.pt', map_location='cpu', weights_only=True))
    runner = build_loss_module(model, 256, False)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def forward(batch):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return runner(*(batch[k].to('cuda') for k in ('input_ids', 'positions', 'targets'))) / batch['loss_tokens']

    checkpointing = False
    with (args.output/'curve.jsonl').open('a') as stream:
        for i in range(begin, total):
            started = time.monotonic()
            batch = collate(vectors, plan[i], pad)
            if i == 0:
                assert batch['loss_tokens'] == sum(sum(vectors[j]['completion_mask'][1:]) for j in plan[i])
                assert batch['loss_tokens'] < batch['real_tokens']
                probe = next(x for n, x in model.named_parameters() if 'lora_B' in n)
                prev = probe.detach().clone()
            lr = learning_rate_at(i, total, 2e-4, .05, 'cosine', 0)
            optimizer.param_groups[0]['lr'] = lr
            recompute = bool(args.checkpoint_long_sequences and batch['padded_tokens'] > args.checkpoint_long_sequences)
            if recompute != checkpointing:
                if recompute:
                    print(f'第{i+1}步启用重算：{list(batch["input_ids"].shape)}', flush=True)
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                else:
                    model.gradient_checkpointing_disable()
                checkpointing = recompute
            loss = forward(batch)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            row = {'step': i+1, 'loss': loss.item(), 'lr': lr, 'grad': grad.item(), 'tokens': batch['real_tokens'],
                       'supervised': batch['loss_tokens'], 'seconds': time.monotonic()-started}
            if i == 0:
                row['first_update_max_abs'] = (probe.detach() - prev).abs().max().item()
                assert row['first_update_max_abs'] > 0
            periodic = args.checkpoint_every and not args.decision_checkpoints_only and (i+1) % args.checkpoint_every == 0
            if periodic or i+1 == total or i+1 in milestones:
                if val:
                    runner.eval()
                    with torch.no_grad():
                        scored = [(forward(b).item(), b['loss_tokens']) for j in range(len(val)) if
                                  (b := collate(val, [j], pad))]
                    row['validation_loss'] = sum(v*n for v, n in scored) / sum(n for _, n in scored)
                    runner.train()
                dst = args.output / f'step-{i+1:06d}'
                tmp = dst.with_suffix('.partial')
                model.save_pretrained(tmp)
                torch.save(optimizer.state_dict(), tmp/'optimizer.pt')
                tmp.replace(dst)
            write_line(stream, row)
            print(json.dumps(row), flush=True)
    (args.output / 'done').touch()


if __name__ == '__main__':
    main()
