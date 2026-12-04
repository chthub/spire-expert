"""从已训练 LoRA 继续一轮：RL 工具回合、等监督量的 MCTS 回合和十分之一读页题。"""
import json
import math
import os
import pickle
import random
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from typing import Any

from datagen.combat_tools.collect import rows, write_line
from rl.combat.iteration_plan import load
from rl.combat.iteration_select import MAX_CONTEXT, supervised
from rl.combat.pool import sha, store
from rl.combat.sample import ADAPTER
from train.sft.combat_tools_stable import (
    gradient_scale,
    resume_checkpoint,
    validation_steps,
)
from train.sft.combat_tools_stable_data import (
    BASE,
    BUDGET,
    DATA,
    QA,
    SEED,
    grouped_plan,
)
from train.sft.combat_tools_train import encode_row, encode_rows, init_encoder
from train.sft.knowledge_fast import build_loss_module, collate

LR = 5e-5


def schedule(i, total, warmup):
    if i < warmup:
        return LR * (i + 1) / warmup
    return LR * (1 + math.cos(math.pi * (i - warmup) / max(1, total - warmup - 1))) / 2


def exact_remainder(target, pairs):
    """最后一小段做有界子集和，保持整个示范回合及其原始掩码。"""
    previous: dict[int, tuple[int, int]] = {0: (-1, 0)}
    for i, weight in pairs:
        if not 0 < weight <= target:
            continue
        for start in tuple(previous):
            stop = start + weight
            if stop <= target and stop not in previous:
                previous[stop] = (i, start)
        if target in previous:
            result = []
            while target:
                i, target = previous[target]
                result.append(i)
            return result
    return [] if target == 0 else None


def demos(tokenizer, pool, target, reference=DATA):
    path = reference / 'train.jsonl'
    with path.open('rb') as stream:
        eligible = []
        while (offset := stream.tell()) >= 0 and (line := stream.readline()):
            # 从存档读取实际字段，确保只抽原始示范而不是纠错等变体。
            r = json.loads(line)
            if r['split'] == 'train' and r['kind'] == 'demo':
                eligible.append(offset)
        random.Random(SEED).shuffle(eligible)
        picked, ids, remaining = [], [], target
        tail = []
        for start in range(0, len(eligible), 128):
            group = []
            for offset in eligible[start:start+128]:
                stream.seek(offset)
                group.append(json.loads(stream.readline()))
            for row, encoded in zip(group, encode_rows(tokenizer, group, pool), strict=True):
                if len(encoded['input_ids']) > MAX_CONTEXT:
                    continue
                n = supervised(encoded)
                if remaining > 1024 and n <= remaining - 128:
                    picked.append(encoded)
                    ids.append(row['id'])
                    remaining -= n
                else:
                    tail.append((row['id'], encoded, n))
            if remaining <= 1024:
                indices = exact_remainder(remaining, ((i, n) for i, (_, _, n) in enumerate(tail)))
                if indices is not None:
                    picked.extend(tail[i][1] for i in indices)
                    ids.extend(tail[i][0] for i in indices)
                    return picked, ids
        raise ValueError('原 MCTS 示范无法匹配指定的监督 token 总量')


def checked_records(path, failures):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                failures['行格式不符'] += 1
                continue
            if isinstance(row, dict):
                yield row
            else:
                failures['行格式不符'] += 1


def encoded_checked(row):
    try:
        vec = encode_row(row)
        if len(vec['input_ids']) > MAX_CONTEXT or not supervised(vec):
            return None, '窗口或监督掩码不符'
        return vec, None
    except (ValueError, TypeError, KeyError, IndexError):
        return None, '分词或掩码异常'


def check_preparation(scope, kept, failures):
    total = kept + failures.total()
    if failures:
        print(f'{scope} 数据丢弃 {failures.total()}/{total}：{dict(failures)}', flush=True)
    if failures.total() * 20 > total:
        raise ValueError(f'{scope} 数据丢弃超过 5%')
    if not kept:
        raise ValueError(f'{scope} 无可用数据')


def questions(path, failures=None):
    strata = defaultdict(list)
    for r in rows(path) if failures is None else checked_records(path, failures):
        if (r.get('split'), r.get('kind'), r.get('supervise'), r.get('tools')) != ('train', 'page_qa', [1], []) or not isinstance(r.get('subtype'), str):
            if failures is None:
                raise ValueError('读页题切分或掩码不符')
            failures['读页题切分或掩码不符'] += 1
            continue
        strata[r['subtype']].append(r)
    if failures is not None:
        check_preparation('读页题题库', sum(map(len, strata.values())), failures)
    # 分层按最大余数分配，取总数的十分之一（最近整数）。
    rng = random.Random(SEED)
    groups = sorted(strata.items(), key=lambda pair: (-(len(pair[1]) % 10), pair[0]))
    extra = round(sum(map(len, strata.values())) / 10) - sum(len(g) // 10 for _, g in groups)
    return [r for i, (_, g) in enumerate(groups) for r in rng.sample(g, len(g) // 10 + int(i < extra))]


def prepare(selection, output, workers, adapter=ADAPTER, *, reference=DATA, qa_path=QA, prior=None, holdout=None, correction_only=False):
    from transformers import AutoTokenizer

    started = monotonic()
    path = selection / 'turns.jsonl'
    adapter_sha = sha(adapter.read_bytes())
    selection_sha = sha(path.read_bytes())
    selections = [selection] + ([prior] if prior else [])
    targets = [load(p / 'summary.json')['supervised_tokens'] for p in selections]
    target = sum(targets)
    if correction_only and prior:
        raise ValueError('纠偏试验不允许混入旧轮次的监督')
    mcts_target = 0 if correction_only else target // 2 if prior else target
    # 奇数总量取下整；完整示范回合内不截断监督。
    extra = ({'prior_sha256': sha((prior / 'turns.jsonl').read_bytes()), 'mcts_target': mcts_target} if prior else {})
    if correction_only:
        extra['dataset'] = 'correction-mcts-only'
    scopes = ('工具', '读页')
    holdout_paths = dict(zip(scopes, (holdout / 'validation-tool.jsonl', holdout / 'validation-page_qa.jsonl'), strict=True)) if holdout else {}
    if holdout:
        extra['holdout_sha256'] = {name: sha(p.read_bytes()) for name, p in holdout_paths.items()}
    cache, manifest = output / 'features.pkl', output / 'training-data.json'
    if cache.exists() and manifest.exists():
        info = load(manifest)
        if ((info['selection_sha256'], info['adapter_sha256']) != (selection_sha, adapter_sha)
                or any(info.get(k) != extra.get(k) for k in ('prior_sha256', 'mcts_target', 'holdout_sha256', 'dataset'))):
            raise ValueError('训练输入与已备份的分词数据不匹配')
        with cache.open('rb') as stream:
            vectors, pad = pickle.load(stream)  # 仅加载该轮本机生成的缓存。
        return vectors, pad, info
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if target <= 0:
        raise ValueError('没有可用于训练的入选工具调用')
    tk = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    prep_failures = defaultdict(Counter)
    with ProcessPoolExecutor(workers, mp_context=get_context('fork'), initializer=init_encoder, initargs=(tk,)) as pool:
        def encode_for_trial(items, scope, accept):
            if not correction_only:
                return encode_rows(tk, items, pool)
            kept = []
            failures = prep_failures[scope]
            valid = []
            for row in items:
                if accept(row):
                    valid.append(row)
                else:
                    failures['切分或样本类型不符'] += 1
            for row, (vec, reason) in zip(valid, pool.map(encoded_checked, valid, chunksize=32), strict=True):
                if reason:
                    failures[reason] += 1
                elif vec is not None:
                    kept.append((row, vec))
            check_preparation(scope, len(kept), failures)
            return kept

        def checked_rows(directory):
            for row in rows(directory / 'turns.jsonl'):
                if (row['split'], row['kind']) != ('train', 'correction-mcts' if correction_only else 'rl'):
                    raise ValueError('回放混入非训练轨迹')
                yield row

        if correction_only:
            scope = '纠偏示范'
            corr = encode_for_trial(checked_records(path, prep_failures[scope]), scope,
                                    lambda r: (r.get('split'), r.get('kind')) == ('train', 'correction-mcts'))
            rl_parts = [[v for _, v in corr]]
            qa_rows = questions(qa_path / 'train.jsonl', prep_failures['读页题题库'])
            qa_pairs = encode_for_trial(qa_rows, '读页题', lambda r: isinstance(r.get('id'), str))
            qa_rows, qa = [r for r, _ in qa_pairs], [v for _, v in qa_pairs]
        else:
            rl_parts = [encode_rows(tk, checked_rows(directory), pool) for directory in selections]
            qa_rows = questions(qa_path / 'train.jsonl')
            qa = encode_rows(tk, qa_rows, pool)
        rl = [v for part in rl_parts for v in part]
        if not prep_failures['纠偏示范'] and [sum(map(supervised, part)) for part in rl_parts] != targets:
            raise ValueError('累积轨迹的监督数与选样不符')
        old, old_ids = demos(tk, pool, mcts_target, reference) if mcts_target else ([], [])
        val = {}
        for name, p in holdout_paths.items():
            if correction_only:
                scope = f'留出{name}'
                pairs = encode_for_trial(checked_records(p, prep_failures[scope]), scope,
                                         lambda r: r.get('split') == 'holdout')
                val[name] = [v for _, v in pairs]
            else:
                items = list(rows(p))
                if not items or any(row['split'] != 'holdout' for row in items):
                    raise ValueError('在线验证仅使用留出题')
                val[name] = encode_rows(tk, items, pool)
    vectors = rl + old + qa
    lengths = [len(v['input_ids']) for v in vectors]
    counts = {name: sum(map(supervised, data)) for name, data in [('RL', rl), ('MCTS', old), ('读页题', qa)]}
    if ((not prep_failures['纠偏示范'] and counts['RL'] != target)
            or counts['MCTS'] != mcts_target or max(lengths) > MAX_CONTEXT):
        raise ValueError('监督 token 或窗口大小与预检不符')
    info = {'selection_sha256': selection_sha, 'adapter_sha256': adapter_sha,
            'rows': {'RL': len(rl), 'MCTS': len(old), '读页题': len(qa)}, 'supervised': counts,
            'mcts_ids': old_ids, 'qa_ids': [r['id'] for r in qa_rows], 'seconds': monotonic() - started} | extra
    if correction_only:
        info['data_discards'] = {k: v for k, v in prep_failures.items() if v}
        for field in ('rows', 'supervised'):
            info[field]['纠偏 MCTS'] = info[field].pop('RL')
            info[field].pop('MCTS')
    if prior:
        info['rl_sources'] = [{'rows': len(part), 'supervised': count} for part, count in zip(rl_parts, targets, strict=True)]
    if val:
        tmp = output / 'holdout.partial'
        with tmp.open('wb') as stream:
            pickle.dump(val, stream, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(output / 'holdout.pkl')
    tmp = cache.with_suffix('.partial')
    with tmp.open('wb') as stream:
        pickle.dump((vectors, tk.pad_token_id), stream, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache)
    store(manifest, info)
    print(json.dumps({k: info[k] for k in ('rows', 'supervised', 'seconds')}, ensure_ascii=False), flush=True)
    return vectors, tk.pad_token_id, info


def check_gpu():
    index = os.environ.get('CUDA_VISIBLE_DEVICES')
    if index not in ('0', '1', '2', '3', '4', '7') or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        raise ValueError('只允许显式指定 GPU 0／1／2／3／4／7 中的一张（PCI_BUS_ID）')
    activity = subprocess.check_output(['nvidia-smi', '-i', index, '--query-gpu=memory.used,utilization.gpu',
                                        '--format=csv,noheader,nounits'], text=True)
    if ''.join(activity.split()) != '0,0':
        raise ValueError('指定训练卡不空闲')


def load_model(adapter):
    import torch
    from peft import PeftModel
    from peft.tuners.tuners_utils import BaseTunerLayer
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa')
    base.config.use_cache = False
    model: Any = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            layer: Any = module
            layer.cast_input_dtype_enabled = False
    return model.to('cuda').train()


def set_recompute(model, enabled):
    if enabled:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    else:
        model.gradient_checkpointing_disable()


def loss_for_batch(runner, batch):
    import torch

    with torch.autocast('cuda', dtype=torch.bfloat16):
        return runner(*(batch[k].to('cuda') for k in ('input_ids', 'positions', 'targets')))


def supervised_ends(vectors):
    """包含最后一个监督 token，不改原序列或监督掩码。"""
    ends = []
    for row in vectors:
        mask = row['completion_mask']
        ends.append(next((i+1 for i in range(len(mask)-1, 0, -1) if mask[i]), len(mask)))
    return ends


def training_lengths(vectors, trim):
    lengths = [len(v['input_ids']) for v in vectors]
    ends = supervised_ends(vectors) if trim != 'off' else None
    return (ends if trim == 'replan' else lengths), ends


def fit(vectors, pad, output, info, smoke, *, adapter=ADAPTER, rank=0, world=1, benchmark_steps=None, trim='off', val=None):
    import shutil

    import torch

    started = monotonic()
    if torch.cuda.device_count() != world:
        raise ValueError('可见卡数与训练进程数不同')
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    planned_lengths, ends = training_lengths(vectors, trim)
    plan = list(grouped_plan(planned_lengths, 1))
    total = len(plan)
    warmup = max(1, round(total * .05))
    resume_at = validation_steps(total) | {warmup}
    final = output / f'step-{total:06d}'
    spec = {'updates': total, 'epochs': 1, 'warmup': warmup, 'lr': LR, 'clip': 1.0, 'accumulation': 8,
            'optimizer': 'AdamW', 'schedule': 'cosine', 'smoke': smoke, 'input': info['selection_sha256'],
            'adapter': info['adapter_sha256']}
    existing = output / 'preflight.json'
    if benchmark_steps is not None:
        spec['benchmark_steps'] = benchmark_steps
    if world > 1:
        spec['reduction'] = 'sum-fp32'
    if trim != 'off':
        spec['trim_tail'] = trim
    for key in ('prior_sha256', 'mcts_target', 'holdout_sha256', 'dataset'):
        if key in info:
            spec[key] = info[key]
    if existing.exists() and load(existing) != spec:
        raise ValueError('续训配置与已有预检不同')
    if rank == 0:
        store(existing, spec)
    if (final / 'optimizer.pt').exists() and (output / 'done.json').exists():
        return
    resume = final if (final / 'optimizer.pt').exists() else resume_checkpoint(output)
    step = int(resume.name.split('-')[-1]) if resume else 0
    curve = output / 'curve.jsonl'
    history = []
    if step:
        with curve.open() as stream:
            history = [json.loads(line) for _, line in zip(range(step), stream)]
        if len(history) != step or history[-1]['step'] != step:
            raise ValueError('训练检查点缺少对应曲线')
    if world > 1:
        torch.distributed.barrier(device_ids=[rank])  # 所有进程先读取原曲线。
    if rank == 0:
        temp_curve = curve.with_suffix('.partial')
        with temp_curve.open('w') as stream:
            for r in history:
                write_line(stream, r)
        temp_curve.replace(curve)
    if step == total:
        if rank == 0:
            store(output / 'done.json', {'adapter': str(final), 'updates': total, 'seconds': sum(r['seconds'] for r in history)})
        return
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    model = load_model(resume or adapter.parent)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0., fused=True)
    previous_time = 0.
    if resume:
        saved = torch.load(resume / 'optimizer.pt', map_location='cpu', weights_only=True)
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        previous_time = saved['seconds']
    runner = build_loss_module(model, 256, False)
    ns = [supervised(v) for v in vectors]
    checking = False

    def validate_loss():
        from train.sft.knowledge_fast import plan_microbatches

        started_val = monotonic()
        metrics = {}
        runner.eval()
        with torch.no_grad():
            for name, vec in val.items():
                batches = plan_microbatches([len(v['input_ids']) for v in vec], token_budget=BUDGET,
                                            seed=SEED, epoch=0, shuffle=False)
                loss, count = 0., 0
                for ids in batches:
                    batch = collate(vec, ids, pad)
                    loss += loss_for_batch(runner, batch).item()
                    count += batch['loss_tokens']
                metrics[name] = {'loss': loss / count, 'supervised': count, 'rows': len(vec)}
        runner.train()
        return metrics, monotonic() - started_val

    if val and not step and rank == 0:
        metrics, seconds = validate_loss()
        store(output / 'initial-validation.json', {'validation': metrics, 'validation_seconds': seconds})
    with (curve if rank == 0 else Path(os.devnull)).open('a', buffering=1) as stream:
        stop = total if benchmark_steps is None else min(total, benchmark_steps)
        for i in range(step, stop):
            t0 = monotonic()
            group = plan[i]
            denominator = gradient_scale(sum(ns[j] for j in ids) for ids in group)
            lr = schedule(i, total, warmup)
            opt.param_groups[0]['lr'] = lr
            loss_sum = torch.zeros((), device='cuda')
            for ids in group[rank::world]:
                batch = collate(vectors, ids, pad, ends=[ends[j] for j in ids] if ends is not None else None)
                if not batch['loss_tokens'] and world > 1:
                    continue
                # 截尾不自动切换原微批的检查点；重排时按新微批预算计算。
                recompute = len(ids) * max(planned_lengths[j] for j in ids) > BUDGET
                if recompute != checking:
                    set_recompute(model, recompute)
                    checking = recompute
                loss = loss_for_batch(runner, batch)
                (loss / denominator).backward()
                loss_sum += loss.detach()
            if world > 1:
                from rl.combat.iteration_parallel_train import sum_gradients

                sum_gradients(trainable, loss_sum)
            grad = torch.nn.utils.clip_grad_norm_(trainable, 1.).item()
            loss = loss_sum.item() / denominator
            if not math.isfinite(grad) or not math.isfinite(loss):
                raise FloatingPointError(f'第 {i+1} 步损失或梯度非有限')
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            record = {'step': i+1, 'lr': lr, 'loss': loss, 'preclip_grad': grad, 'grad_over_100': grad > 100,
                      'supervised': denominator, 'microbatches': len(group), 'seconds': monotonic() - t0}
            if val and rank == 0 and i+1 in validation_steps(total):
                record['validation'], record['validation_seconds'] = validate_loss()
            write_line(stream, record)
            if rank == 0:
                print(json.dumps(record), flush=True)
            if rank == 0 and benchmark_steps is None and i+1 in resume_at:
                dst = final if i+1 == total else output / f'resume-{i+1:06d}'
                tmp = dst.with_suffix('.partial')
                if tmp.exists():
                    shutil.rmtree(tmp)
                model.save_pretrained(tmp)
                torch.save({'optimizer': opt.state_dict(), 'cpu_rng': torch.get_rng_state(),
                            'cuda_rng': torch.cuda.get_rng_state(), 'seconds': previous_time + monotonic() - started}, tmp / 'optimizer.pt')
                tmp.replace(dst)
                for old in output.glob('resume-*'):
                    if old.is_dir() and old != dst:
                        shutil.rmtree(old)
    if rank == 0 and benchmark_steps is None:
        store(output / 'done.json', {'adapter': str(final), 'updates': total, 'seconds': previous_time + monotonic() - started})


def train(args):
    directory = args.root / args.round
    if (load(directory / 'sample-plan.json')['size'] == 200) != args.smoke:
        raise ValueError('冒烟和正式轮次不能混用')
    if not args.prepare_only and not args.smoke and not (args.approval and args.approval.is_file()):
        raise ValueError('正式训练必须先由负责人确认')
    out = directory / 'train'
    out.mkdir(exist_ok=True)
    vectors, pad, info = prepare(directory / 'selection', out, args.workers, args.adapter,
                                 prior=args.prior_selection, holdout=args.online_holdout)
    if not args.prepare_only:
        check_gpu()
        fit(vectors, pad, out, info, args.smoke, adapter=args.adapter)
