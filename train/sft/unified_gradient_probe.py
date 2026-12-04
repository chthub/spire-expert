"""同一冻结八微批：单卡两次参考与四卡FP32累积的完整梯度比较。"""

import hashlib
import json


def run_probe(out, params, loss_module, vectors, micro, pad, rank, world, device, collate, reduce_gradients):
    import torch
    from torch import distributed as dist
    from torch._inductor import config as compiler_config

    compiler_config.compile_threads = 4
    if world != 4 or len(micro) != 8:
        raise ValueError("本次梯度冒烟固定四卡、八个原微批")
    if not params or any(p.dtype != torch.float32 for p in params):
        raise ValueError('等效冒烟要求全部可训练参数与累积梯度为FP32')
    counts = [sum(v['completion_mask'][1:]) for v in vectors]
    denominator = sum(counts[i] for part in micro for i in part)

    def clear():
        for p in params:
            p.grad = None

    def backward(indices):
        total = torch.zeros((), device=device)
        for index in indices:
            batch = collate(vectors, micro[index], pad)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                value = loss_module(*(batch[k].to(device) for k in ('input_ids', 'positions', 'targets'))) / denominator
            value.backward()
            total += value.detach()
        torch.cuda.synchronize()
        return total

    def flatten():
        return torch.cat([(p.grad.detach().cpu() if p.grad is not None else torch.zeros_like(p, device='cpu')).reshape(-1) for p in params])

    def compare(first, second):
        norm = diff = dot = other = 0.0
        for a, b in zip(first.split(4_000_000), second.split(4_000_000), strict=True):
            a, b = a.double(), b.double()
            norm += float(a.dot(a)); other += float(b.dot(b)); dot += float(a.dot(b))
            d = a - b; diff += float(d.dot(d))
        if not norm or not other:
            raise ValueError("梯度范数为空或为零")
        return {'relative_l2': (diff / norm) ** .5, 'cosine': dot / (norm * other) ** .5}

    references = []
    losses = []
    for repeat in range(2):
        dist.barrier()
        if rank == 0:
            clear()
            losses.append(float(backward(range(8))))
            references.append(flatten())
            clear()
            print(json.dumps({'probe_reference_completed': repeat + 1}), flush=True)
        dist.barrier()
    clear()
    total = backward([2 * rank, 2 * rank + 1])
    reduce_gradients(params, total)
    accepted = torch.zeros((), dtype=torch.int32, device=device)
    if rank == 0:
        actual = flatten()
        repeat = compare(references[0], references[1])
        delta = compare(references[0], actual)
        threshold = max(1e-5, 2 * repeat['relative_l2'])
        valid = all(bool(torch.isfinite(v).all()) for v in [*references, actual])
        passed = valid and delta['relative_l2'] <= threshold
        record = {'accepted': passed, 'single_gpu_repeat': repeat, 'four_gpu_vs_reference': delta, 'relative_l2_threshold': threshold, 'losses_reference': losses, 'loss_four_gpu': float(total), 'global_microbatches': 8, 'supervised_tokens': denominator, 'micro_indices': micro, 'fp32_sum': True, 'gradient_dtype': str(actual.dtype), 'compile_threads': compiler_config.compile_threads, 'optimizer_steps': 0, 'clip_calls': 0, 'gradient_sha256': [hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in [*references, actual]]}
        (out / 'gradient-equivalence.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
        torch.save({'reference': references[0][:256].clone(), 'repeat': references[1][:256].clone(), 'four_gpu': actual[:256].clone()}, out / 'gradient-sample.pt')
        print(json.dumps(record, allow_nan=False), flush=True)
        accepted.fill_(int(passed))
    dist.broadcast(accepted, src=0)
    if not int(accepted):
        raise ValueError("四卡同批梯度未达到单卡重算噪声门槛，禁止开正式训练")
    dist.barrier()
