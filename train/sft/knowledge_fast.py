"""知识 LoRA 提速训练：按 token 预算分桶组批、只在监督位置算词表，单卡或 torchrun DDP。

与 `knowledge_train` 读同一数据、同一分词与掩码（复用 `prepare_features`），差别只在执行：
- 微批按 token 预算组成（长度相近的样本同批，右侧 padding），一次 forward 处理上百条短问答；
- 右侧 padding 下不传 attention mask，SDPA 走因果 flash 内核，padding 位置只算不计损失；
- 只对下一 token 受监督的位置计算 lm_head 与交叉熵，按块重算避免整段 FP32 logits；
- 损失按一个 optimizer step 内（含累积与全部 rank）的监督 token 总数归一，和 TRL 的
  `num_items_in_batch` 口径一致；
- 预分词结果按数据与 tokenizer 指纹缓存在 `models/.sft-cache/knowledge_fast/`。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import time
from pathlib import Path
from typing import Any

from train.sft.knowledge_data import DATASET_CONFIGS, prepare_features
from train.sft.knowledge_snapshots import publish_snapshot
from train.sft.knowledge_train import assert_offline, prepare_validation_features
from train.sft.prepare import ROOT, configure_cache, repository_path

CACHE_VERSION = 1
ATTENTION_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--dataset-config",
        choices=tuple(DATASET_CONFIGS),
        help="三种全量配置之一；给 --mixture 时可省略，取清单的 doc_variant",
    )
    parser.add_argument(
        "--mixture",
        help="混合清单 JSON（ids[文件][类别]＝样本id、class_weights＝每轮期望采样次数）",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="models/Qwen3-4B-Instruct-2507")
    parser.add_argument(
        "--validation-file", help="独立QA JSONL，计算completion-only验证loss"
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.0,
        help="从训练QA按固定seed留出ceil(比例×QA数)条做验证、不参与训练（与稳定性扫描同法）",
    )
    parser.add_argument("--validation-seed", type=int, default=20261116)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument(
        "--tokens-per-microbatch",
        type=int,
        default=16384,
        help="每张卡每个微批的 padding 后 token 上限（行数×批内最长）",
    )
    parser.add_argument(
        "--rows-per-microbatch",
        type=int,
        help="改为固定行数组批（仅用于复现旧设置做对照）",
    )
    parser.add_argument("--max-rows-per-microbatch", type=int, default=4096)
    parser.add_argument(
        "--sort-window", type=int, default=8192, help="分桶排序窗口（样本数）"
    )
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument(
        "--max-steps", type=int, help="只跑前N步（测速）；调度仍按完整轮数"
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument(
        "--lr-scheduler", choices=("cosine", "constant", "linear"), default="cosine"
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument(
        "--target-modules", choices=("all-linear", "attention"), default="all-linear"
    )
    parser.add_argument(
        "--full-finetune",
        action="store_true",
        help="全参数微调：FP32 主权重＋AdamW，autocast BF16 计算；快照存 BF16 全量权重与 tokenizer",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--peft-input-cast",
        action="store_true",
        help="保留PEFT把激活转成FP32 adapter dtype的默认行为（对照；默认关闭，autocast下直接BF16）",
    )
    parser.add_argument("--compile", action="store_true", help="torch.compile 各解码层")
    parser.add_argument(
        "--full-logits",
        action="store_true",
        help="对全部位置计算词表（复现HF默认，做对照）",
    )
    parser.add_argument("--loss-chunk-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-every-steps", type=int, default=0)
    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument(
        "--save-every-epochs",
        type=float,
        default=0.0,
        help="每隔这么多轮保存一次adapter快照（按步数换算）",
    )
    parser.add_argument("--no-final-save", action="store_true")
    parser.add_argument(
        "--timing", action="store_true", help="逐步同步CUDA，拆分各阶段耗时"
    )
    parser.add_argument(
        "--profile", action="store_true", help="第3—5步用torch.profiler，写出算子耗时表"
    )
    parser.add_argument("--cache-dir", default="models/.sft-cache/knowledge_fast")
    args = parser.parse_args(argv)
    if args.tokens_per_microbatch < 2 or args.gradient_accumulation_steps < 1:
        raise ValueError("token 预算与累积步数必须为正")
    if args.rows_per_microbatch is not None and args.rows_per_microbatch < 1:
        raise ValueError("--rows-per-microbatch 必须为正")
    if not (args.learning_rate > 0 and math.isfinite(args.learning_rate)):
        raise ValueError("学习率必须为有限正数")
    if not 0 <= args.warmup_ratio <= 1 or not 0 <= args.min_lr_ratio <= 1:
        raise ValueError("warmup_ratio、min_lr_ratio 须在 [0,1]")
    if args.epochs <= 0 or (args.max_steps is not None and args.max_steps <= 0):
        raise ValueError("轮数与步数须为正")
    if args.lora_alpha is None:
        args.lora_alpha = 2 * args.lora_r
    if args.mixture:
        variant = json.loads(repository_path(args.mixture).read_text(encoding="utf-8"))[
            "doc_variant"
        ]
        if args.dataset_config not in (None, variant):
            raise ValueError(f"--dataset-config 与混合清单 doc_variant={variant} 不符")
        args.dataset_config = variant
    if args.dataset_config is None:
        raise ValueError("需要 --dataset-config 或 --mixture")
    return args


# ---------------------------------------------------------------- 数据与组批


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_cache_key(
    data_dir: Path, dataset_config: str, model_dir: Path, max_length: int
) -> str:
    parts: list[str] = [str(CACHE_VERSION), dataset_config, str(max_length)]
    for name in (*DATASET_CONFIGS[dataset_config], "config_manifests.json"):
        path = data_dir / name
        parts.append(f"{name}:{file_digest(path) if path.exists() else '-'}")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        parts.append(f"{name}:{file_digest(model_dir / name)}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:24]


def load_features_cached(
    data_dir: Path,
    dataset_config: str,
    tokenizer: Any,
    model_dir: Path,
    max_length: int,
    cache_dir: Path,
) -> tuple[list[dict[str, list[int]]], dict[str, Any], list[str], dict[str, Any]]:
    key = feature_cache_key(data_dir, dataset_config, model_dir, max_length)
    path = cache_dir / f"{dataset_config}-{key}.pkl"
    started = time.perf_counter()
    if path.is_file():
        with path.open("rb") as stream:
            features, report, types = pickle.load(stream)
        hit = True
    else:
        features, report, types = prepare_features(
            data_dir, dataset_config, tokenizer, max_length
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".tmp{os.getpid()}")
        with temporary.open("wb") as stream:
            pickle.dump((features, report, types), stream, protocol=5)
        temporary.replace(path)
        hit = False
    return (
        features,
        report,
        types,
        {"path": str(path), "hit": hit, "seconds": time.perf_counter() - started},
    )


def plan_microbatches(
    lengths: list[int],
    *,
    token_budget: int,
    seed: int,
    epoch: int,
    sort_window: int = 8192,
    max_rows: int = 4096,
    rows_per_batch: int | None = None,
    shuffle: bool = True,
    indices: list[int] | None = None,
) -> list[list[int]]:
    """长度分桶：打乱后每个窗口内按长度排序，贪心装到 rows×最长 ≤ 预算，再打乱批次顺序。

    超过预算的单条样本独占一个微批（长度上限由分词阶段保证）。`rows_per_batch`
    给定时改为固定行数、不排序，用于复现旧的逐条随机组批。
    """
    order = list(range(len(lengths))) if indices is None else list(indices)
    rng = random.Random(seed * 1_000_003 + epoch)
    if shuffle:
        rng.shuffle(order)
    batches: list[list[int]] = []
    if rows_per_batch is not None:
        return [
            order[start : start + rows_per_batch]
            for start in range(0, len(order), rows_per_batch)
        ]
    for start in range(0, len(order), sort_window):
        window = sorted(order[start : start + sort_window], key=lambda i: lengths[i])
        current: list[int] = []
        longest = 0
        for index in window:
            candidate = max(longest, lengths[index])
            if current and (
                candidate * (len(current) + 1) > token_budget
                or len(current) >= max_rows
            ):
                batches.append(current)
                current, candidate = [], lengths[index]
            current.append(index)
            longest = candidate
        if current:
            batches.append(current)
    if shuffle:
        rng.shuffle(batches)
    return batches


def group_steps(
    microbatches: list[list[int]], world_size: int, accumulation: int
) -> tuple[list[list[list[list[int]]]], int]:
    """按 step→rank→微批 排布；不足一个完整 step 的尾部微批丢弃并计数。"""
    per_step = world_size * accumulation
    usable = len(microbatches) - len(microbatches) % per_step
    steps = []
    for start in range(0, usable, per_step):
        chunk = microbatches[start : start + per_step]
        steps.append([chunk[rank::world_size] for rank in range(world_size)])
    return steps, len(microbatches) - usable


def collate(
    features: list[dict[str, list[int]]], indices: list[int], pad_token_id: int, *, ends: list[int] | None = None
) -> dict[str, Any]:
    """右侧 padding；返回 forward 输入与受监督位置（预测下一 token）。

    位置 t 的输出预测 t+1；当 completion_mask[t+1]==1 时计损失，与 TRL completion-only
    collator 的 labels 加 HF 内部 shift 完全对应。padding 位置永不进入损失。
    """
    import torch

    rows = [features[i] for i in indices]
    if ends is not None:
        rows = [{"input_ids": row["input_ids"][:end], "completion_mask": row["completion_mask"][:end]}
                for row, end in zip(rows, ends, strict=True)]
    width = max(len(row["input_ids"]) for row in rows)
    ids = torch.full((len(rows), width), pad_token_id, dtype=torch.long)
    positions: list[int] = []
    targets: list[int] = []
    real_tokens = 0
    for row_index, row in enumerate(rows):
        tokens, mask = row["input_ids"], row["completion_mask"]
        ids[row_index, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        real_tokens += len(tokens)
        base = row_index * width
        for t in range(len(tokens) - 1):
            if mask[t + 1]:
                positions.append(base + t)
                targets.append(tokens[t + 1])
    return {
        "input_ids": ids,
        "positions": torch.tensor(positions, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
        "rows": len(rows),
        "real_tokens": real_tokens,
        "padded_tokens": len(rows) * width,
        "loss_tokens": len(targets),
    }


def read_ids(directory: Path, dataset_config: str) -> list[str]:
    """按 load_rows 的文件与行序读出样本 id（与 prepare_features 的特征一一对应）。"""
    ids = []
    for name in DATASET_CONFIGS[dataset_config]:
        with (directory / name).open(encoding="utf-8") as stream:
            ids += [json.loads(line)["id"] for line in stream if line.strip()]
    return ids


def apply_mixture(
    mixture: dict[str, Any], ids: list[str]
) -> tuple[list[int], list[str], dict[str, float], dict[str, Any]]:
    """只保留清单列出的样本；返回保留下标、各自类别、类别权重与统计。"""
    if list(mixture["ids"]) != list(mixture["files"]):
        raise ValueError("混合清单 ids 的文件与 files 不一致")
    class_of: dict[str, str] = {}
    for by_class in mixture["ids"].values():
        for name, members in by_class.items():
            for identifier in members:
                if identifier in class_of:
                    raise ValueError(f"混合清单重复样本：{identifier}")
                class_of[identifier] = name
    weights = {name: float(value) for name, value in mixture["class_weights"].items()}
    if set(weights) != {name for by in mixture["ids"].values() for name in by}:
        raise ValueError("class_weights 与 ids 的类别不一致")
    if any(not math.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("类别权重须为非负有限数")
    keep = [i for i, identifier in enumerate(ids) if identifier in class_of]
    missing = len(class_of) - len(keep)
    if missing:
        raise ValueError(f"混合清单有 {missing} 个样本 id 不在数据文件中")
    classes = [class_of[ids[i]] for i in keep]
    counts: dict[str, int] = {}
    for name in classes:
        counts[name] = counts.get(name, 0) + 1
    return keep, classes, weights, {"rows": len(keep), "rows_by_class": counts}


def mixture_epoch_indices(
    classes: list[str], weights: dict[str, float], seed: int, epoch: int
) -> list[int]:
    """权重 w：每轮整份重复 floor(w) 次，再无放回抽取 round(小数部分×类内条数) 条，每轮重抽。"""
    rng = random.Random(seed * 7919 + epoch)
    members: dict[str, list[int]] = {}
    for index, name in enumerate(classes):
        members.setdefault(name, []).append(index)
    selected: list[int] = []
    for name in sorted(members):
        pool = members[name]
        whole = math.floor(weights[name])
        selected += pool * whole
        extra = round((weights[name] - whole) * len(pool))
        selected += rng.sample(pool, extra)
    return selected


def split_validation(
    features: list[dict[str, list[int]]],
    sample_types: list[str],
    fraction: float,
    seed: int,
) -> tuple[
    list[dict[str, list[int]]], list[str], list[dict[str, list[int]]], dict[str, Any]
]:
    """按 QA 在文件中的序号用 random.Random(seed).sample 留出 ceil(fraction×QA数) 条。"""
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction 须在 (0,1)")
    qa = [i for i, kind in enumerate(sample_types) if kind == "qa"]
    if qa != list(range(len(qa))):
        raise ValueError("QA 须位于特征列表开头")
    held = set(
        random.Random(seed).sample(range(len(qa)), math.ceil(len(qa) * fraction))
    )
    keep = [i for i in range(len(features)) if i not in held]
    validation = [features[i] for i in sorted(held)]
    return (
        [features[i] for i in keep],
        [sample_types[i] for i in keep],
        validation,
        {
            "source": "training_qa_holdout",
            "seed": seed,
            "fraction": fraction,
            "qa_rows": len(qa),
            "rows": len(validation),
            "held_out_indices": sorted(held),
        },
    )


def batch_composition(
    microbatches: list[list[int]], sample_types: list[str]
) -> dict[str, int]:
    """统计微批由单一样本类型还是混合类型组成。"""
    counts: dict[str, int] = {}
    for batch in microbatches:
        kinds = sorted({sample_types[i] for i in batch})
        key = kinds[0] if len(kinds) == 1 else "mixed"
        counts[key] = counts.get(key, 0) + 1
    return counts


def loss_tokens_of(feature: dict[str, list[int]]) -> int:
    return sum(feature["completion_mask"][1:])


def build_plan(epoch_plans: list[list[Any]], epochs: float) -> list[tuple[float, Any]]:
    """逐轮拼接 step；各轮微批数随打乱略有不同，末轮按比例截断。返回 (轮次进度, step)。"""
    plan: list[tuple[float, Any]] = []
    for epoch, steps in enumerate(epoch_plans):
        fraction = min(1.0, epochs - epoch)
        keep = len(steps) if fraction >= 1 else math.floor(len(steps) * fraction + 1e-9)
        plan += [
            (epoch + (index + 1) / len(steps), steps[index]) for index in range(keep)
        ]
    return plan


def learning_rate_at(
    step: int, total: int, base: float, warmup_ratio: float, schedule: str, floor: float
) -> float:
    """step 从 0 计；warmup 线性升到 base（首步非零），之后 cosine/linear 降到 floor×base。"""
    warmup = math.ceil(total * warmup_ratio)
    if step < warmup:
        return base * (step + 1) / warmup
    if schedule == "constant":
        return base
    progress = (step - warmup) / max(total - warmup, 1)
    if schedule == "linear":
        factor = 1 - progress
    else:
        factor = 0.5 * (1 + math.cos(math.pi * progress))
    return base * (floor + (1 - floor) * factor)


# ---------------------------------------------------------------- 模型


def base_of(model: Any) -> Any:
    """PEFT 包装取内部 CausalLM；全参数微调时就是模型本身。"""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def save_full_bf16(model: Any, tokenizer: Any, path: Path) -> None:
    """FP32 主权重转 BF16（在 CPU 上，保留共享张量）后保存，并写入 tokenizer。"""
    import torch

    copies: dict[int, Any] = {}
    state = {}
    for key, value in model.state_dict().items():
        pointer = value.data_ptr()
        if pointer not in copies:
            copies[pointer] = value.detach().to("cpu", torch.bfloat16)
        state[key] = copies[pointer]
    model.save_pretrained(str(path), state_dict=state)
    tokenizer.save_pretrained(str(path))


def build_loss_module(model: Any, chunk_tokens: int, full_logits: bool) -> Any:
    import torch
    from torch.nn import functional
    from torch.utils.checkpoint import checkpoint

    def chunk_ce(hidden: Any, weight: Any, targets: Any) -> Any:
        logits = functional.linear(hidden, weight).float()
        return functional.cross_entropy(logits, targets, reduction="sum")

    class LossModule(torch.nn.Module):
        """返回监督 token 的交叉熵之和；只在 positions 上计算词表。"""

        def __init__(self, causal_lm: Any) -> None:
            super().__init__()
            self.causal_lm = causal_lm

        def forward(self, input_ids: Any, positions: Any, targets: Any) -> Any:
            inner = base_of(self.causal_lm)
            hidden = inner.model(input_ids=input_ids, use_cache=False).last_hidden_state
            flat = hidden.reshape(-1, hidden.shape[-1])
            weight = inner.lm_head.weight
            if full_logits:
                # 复现 HF 默认：整段 logits 后再取监督位置。
                logits = inner.lm_head(flat).float()
                return functional.cross_entropy(
                    logits[positions], targets, reduction="sum"
                )
            selected = flat.index_select(0, positions)
            total = selected.new_zeros((), dtype=torch.float32)
            for start in range(0, selected.shape[0], chunk_tokens):
                part = selected[start : start + chunk_tokens]
                expected = targets[start : start + chunk_tokens]
                if torch.is_grad_enabled():
                    total = total + checkpoint(
                        chunk_ce,
                        part,
                        weight,
                        expected,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    total = total + chunk_ce(part, weight, expected)
            return total

    return LossModule(model)


def snapshot(
    model: Any,
    output: Path,
    name: str,
    *,
    step: int,
    epoch: float,
    phase: str,
    tokenizer: Any = None,
) -> str:
    path = output / name
    if tokenizer is not None:
        save_full_bf16(model, tokenizer, path)
    else:
        model.save_pretrained(str(path))
    publish_snapshot(path, output, global_step=step, epoch=epoch, phase=phase)
    return str(path)


# ---------------------------------------------------------------- 主流程


def main(argv: list[str] | None = None) -> None:
    started = time.perf_counter()
    args = parse_args(argv)
    configure_cache()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert_offline()
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise ValueError("需要 CUDA；用 CUDA_VISIBLE_DEVICES 选空闲卡")
    if world_size == 1 and torch.cuda.device_count() > 1:
        raise ValueError("单卡只暴露一张 GPU；多卡用 torchrun")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group("nccl", device_id=device)
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    output = repository_path(args.output)
    if rank == 0:
        if output.exists() and any(output.iterdir()):
            raise ValueError("产物目录非空，拒绝覆盖")
        output.mkdir(parents=True, exist_ok=True)
    model_dir = repository_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    data_dir = repository_path(args.data_dir)
    # rank0 先分词写缓存，其余 rank 读缓存。
    if rank != 0 and world_size > 1:
        dist.barrier()
    features, data_report, sample_types, cache = load_features_cached(
        data_dir,
        args.dataset_config,
        tokenizer,
        model_dir,
        args.max_length,
        repository_path(args.cache_dir),
    )
    if rank == 0 and world_size > 1:
        dist.barrier()
    mixture_classes: list[str] | None = None
    mixture_weights: dict[str, float] = {}
    if args.mixture:
        mixture = json.loads(repository_path(args.mixture).read_text(encoding="utf-8"))
        keep, mixture_classes, mixture_weights, mixture_report = apply_mixture(
            mixture, read_ids(data_dir, args.dataset_config)
        )
        features = [features[i] for i in keep]
        sample_types = [sample_types[i] for i in keep]
        data_report["mixture"] = {
            "path": args.mixture,
            "name": mixture.get("name"),
            "class_weights": mixture_weights,
            **mixture_report,
        }
    validation = None
    validation_report = None
    if args.validation_file and args.validation_fraction:
        raise ValueError("--validation-file 与 --validation-fraction 只能选一个")
    if args.validation_file:
        validation, validation_report = prepare_validation_features(
            repository_path(args.validation_file), tokenizer, args.max_length
        )
    elif args.validation_fraction:
        if mixture_classes is not None:
            # 先把类别随样本一起留出，保持下标对应。
            tagged = [{**row, "_class": [index]} for index, row in enumerate(features)]
            tagged, sample_types, validation, validation_report = split_validation(
                tagged, sample_types, args.validation_fraction, args.validation_seed
            )
            mixture_classes = [mixture_classes[row["_class"][0]] for row in tagged]
            features = [
                {
                    "input_ids": row["input_ids"],
                    "completion_mask": row["completion_mask"],
                }
                for row in tagged
            ]
        else:
            features, sample_types, validation, validation_report = split_validation(
                features, sample_types, args.validation_fraction, args.validation_seed
            )
    lengths = [len(row["input_ids"]) for row in features]
    # 超过预算的单条样本独占一个微批（长度上限已由 --max-length 保证），并记入报告。
    oversized = sum(length > args.tokens_per_microbatch for length in lengths)

    # 先按完整轮数排出全部 step，学习率调度以完整步数为准。
    whole_epochs = math.ceil(args.epochs)
    epoch_plans = []
    dropped = 0
    composition: dict[str, int] = {}
    for epoch in range(whole_epochs):
        micro = plan_microbatches(
            lengths,
            token_budget=args.tokens_per_microbatch,
            seed=args.seed,
            epoch=epoch,
            sort_window=args.sort_window,
            max_rows=args.max_rows_per_microbatch,
            rows_per_batch=args.rows_per_microbatch,
            indices=None
            if mixture_classes is None
            else mixture_epoch_indices(
                mixture_classes, mixture_weights, args.seed, epoch
            ),
        )
        if epoch == 0:
            composition = batch_composition(micro, sample_types)
        steps, lost = group_steps(micro, world_size, args.gradient_accumulation_steps)
        dropped += lost
        epoch_plans.append(steps)
    steps_per_epoch = len(epoch_plans[0])
    plan = build_plan(epoch_plans, args.epochs)
    total_steps = len(plan)
    run_steps = min(total_steps, args.max_steps or total_steps)

    dtype = torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.float32 if args.full_finetune else dtype,
        attn_implementation="sdpa",
    )
    base.config.use_cache = False
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules="all-linear"
        if args.target_modules == "all-linear"
        else ATTENTION_TARGETS,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model: Any = base if args.full_finetune else get_peft_model(base, lora)
    if not args.peft_input_cast and not args.full_finetune:
        # adapter 权重保持 FP32（优化器精度），但 autocast 下矩阵乘本就是 BF16；
        # 关闭 PEFT 先把整段激活转 FP32 的拷贝，省去每个 LoRA 层两次全尺寸类型转换。
        from peft.tuners.tuners_utils import BaseTunerLayer

        for module in model.modules():
            if isinstance(module, BaseTunerLayer):
                tuner_layer: Any = module
                tuner_layer.cast_input_dtype_enabled = False
    if args.gradient_checkpointing:
        base_of(model).gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.to(device)
    if args.compile:
        for layer in base_of(model).model.layers:
            layer.compile(dynamic=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not args.full_finetune and any(
        "lora_" not in name for name, p in model.named_parameters() if p.requires_grad
    ):
        raise ValueError("出现非 LoRA 可训练参数")
    loss_module = build_loss_module(model, args.loss_chunk_tokens, args.full_logits)
    runner: Any = loss_module
    if world_size > 1:
        runner = torch.nn.parallel.DistributedDataParallel(
            loss_module,
            device_ids=[local_rank],
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
        fused=True,
    )
    probe = next(
        p
        for n, p in model.named_parameters()
        if ("down_proj" if args.full_finetune else "lora_B") in n
    )

    def evaluate() -> dict[str, float]:
        assert validation is not None
        loss_module.eval()
        total = torch.zeros((), device=device, dtype=torch.float64)
        count = 0
        micro = plan_microbatches(
            [len(row["input_ids"]) for row in validation],
            token_budget=args.tokens_per_microbatch,
            seed=0,
            epoch=0,
            max_rows=args.max_rows_per_microbatch,
            shuffle=False,
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            for batch_indices in micro[rank::world_size]:
                batch = collate(validation, batch_indices, pad_token_id)
                total += loss_module(
                    batch["input_ids"].to(device),
                    batch["positions"].to(device),
                    batch["targets"].to(device),
                ).double()
                count += batch["loss_tokens"]
        reduced = torch.stack(
            [total, torch.tensor(float(count), device=device, dtype=torch.float64)]
        )
        if world_size > 1:
            dist.all_reduce(reduced)
        loss_module.train()
        return {
            "eval_loss": float(reduced[0] / reduced[1]),
            "eval_tokens": int(reduced[1]),
        }

    save_every = args.save_every_steps
    if args.save_every_epochs:
        save_every = max(1, round(steps_per_epoch * args.save_every_epochs))
    log_path = output / "train-log.jsonl"
    history: list[dict[str, Any]] = []
    saves: list[dict[str, Any]] = []
    totals = {"rows": 0, "real_tokens": 0, "padded_tokens": 0, "loss_tokens": 0}
    timing = {
        "collate": 0.0,
        "forward_backward": 0.0,
        "optimizer": 0.0,
        "eval": 0.0,
        "save": 0.0,
    }
    first_step_check: dict[str, Any] | None = None
    eval_initial = (
        evaluate() if validation is not None and args.validation_every_steps else None
    )
    if eval_initial is not None and rank == 0:
        history.append({"step": 0, "epoch": 0.0, **eval_initial})
    if world_size > 1:
        dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    train_started = time.perf_counter()
    measured_started = None
    measured_tokens = 0
    loss_module.train()
    profiler = None
    for step in range(run_steps):
        if step == 2:
            torch.cuda.synchronize()
            measured_started = time.perf_counter()
            measured_tokens = 0
            if args.profile and rank == 0:
                profiler = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                )
                profiler.__enter__()
        if profiler is not None and step == 5:
            torch.cuda.synchronize()
            profiler.__exit__(None, None, None)
            (output / "profile.txt").write_text(
                profiler.key_averages().table(sort_by="cuda_time_total", row_limit=40),
                encoding="utf-8",
            )
            profiler = None
        epoch_value, step_plan = plan[step]
        lr = learning_rate_at(
            step,
            total_steps,
            args.learning_rate,
            args.warmup_ratio if args.lr_scheduler != "constant" else 0.0,
            args.lr_scheduler,
            args.min_lr_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        t0 = time.perf_counter()
        batches = [collate(features, idx, pad_token_id) for idx in step_plan[rank]]
        step_loss_tokens = sum(
            loss_tokens_of(features[i]) for r in step_plan for mb in r for i in mb
        )
        step_real = sum(
            len(features[i]["input_ids"]) for r in step_plan for mb in r for i in mb
        )
        timing["collate"] += time.perf_counter() - t0
        t1 = time.perf_counter()
        local_sum = torch.zeros((), device=device, dtype=torch.float32)
        for micro_index, batch in enumerate(batches):
            sync = micro_index == len(batches) - 1
            context = (
                runner.no_sync() if world_size > 1 and not sync else _null_context()
            )
            with context, torch.autocast("cuda", dtype=dtype):
                ce_sum = runner(
                    batch["input_ids"].to(device, non_blocking=True),
                    batch["positions"].to(device, non_blocking=True),
                    batch["targets"].to(device, non_blocking=True),
                )
                loss = ce_sum * (world_size / step_loss_tokens)
            loss.backward()
            local_sum += ce_sum.detach()
            for key in ("rows", "real_tokens", "padded_tokens", "loss_tokens"):
                totals[key] += batch[key]
        if args.timing:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        timing["forward_backward"] += t2 - t1
        before = probe.detach().float().clone() if first_step_check is None else None
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if world_size > 1:
            dist.all_reduce(local_sum)
        loss_value = float(local_sum) / step_loss_tokens
        grad_value = float(grad_norm)
        if not math.isfinite(loss_value) or not math.isfinite(grad_value):
            raise ValueError(
                f"step {step + 1} loss/grad 非有限：{loss_value} {grad_value}"
            )
        if before is not None:
            changed = int((probe.detach().float() != before).sum())
            if not changed:
                raise ValueError("首个 optimizer step 后可训练参数没有变化")
            first_step_check = {"passed": True, "tensor_elements_changed": changed}
        timing["optimizer"] += time.perf_counter() - t2
        measured_tokens += step_real
        record = {
            "step": step + 1,
            "epoch": round(epoch_value, 6),
            "loss": loss_value,
            "grad_norm": grad_value,
            "lr": lr,
            "step_input_tokens": step_real,
            "step_loss_tokens": step_loss_tokens,
            "elapsed": time.perf_counter() - train_started,
        }
        if (
            validation is not None
            and args.validation_every_steps
            and ((step + 1) % args.validation_every_steps == 0 or step + 1 == run_steps)
        ):
            te = time.perf_counter()
            record.update(evaluate())
            timing["eval"] += time.perf_counter() - te
        if save_every and (step + 1) % save_every == 0 and step + 1 < run_steps:
            ts = time.perf_counter()
            if rank == 0:
                path = snapshot(
                    model,
                    output,
                    f"checkpoint-{step + 1}",
                    step=step + 1,
                    epoch=epoch_value,
                    phase="periodic",
                    tokenizer=tokenizer if args.full_finetune else None,
                )
                saves.append({"step": step + 1, "epoch": epoch_value, "path": path})
            if world_size > 1:
                dist.barrier()
            timing["save"] += time.perf_counter() - ts
        if rank == 0:
            history.append(record)
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - train_started
    steady_seconds = (
        time.perf_counter() - measured_started if measured_started is not None else None
    )
    final_path = None
    if not args.no_final_save:
        ts = time.perf_counter()
        if rank == 0:
            final_path = snapshot(
                model,
                output,
                "final",
                step=run_steps,
                epoch=plan[run_steps - 1][0],
                phase="final",
                tokenizer=tokenizer if args.full_finetune else None,
            )
            saves.append(
                {"step": run_steps, "epoch": plan[run_steps - 1][0], "path": final_path}
            )
        if world_size > 1:
            dist.barrier()
        timing["save"] += time.perf_counter() - ts
    local = torch.tensor(
        [totals[k] for k in ("rows", "real_tokens", "padded_tokens", "loss_tokens")],
        device=device,
        dtype=torch.float64,
    )
    peak = torch.tensor(
        [torch.cuda.max_memory_allocated()], device=device, dtype=torch.float64
    )
    if world_size > 1:
        dist.all_reduce(local)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    rows, real, padded, loss_tokens = (int(v) for v in local.tolist())
    if rank == 0:
        compute_seconds = train_seconds - timing["eval"] - timing["save"]
        report: dict[str, Any] = {
            "kind": "知识全参数提速训练"
            if args.full_finetune
            else "知识 LoRA 提速训练",
            "trainable_parameters": sum(p.numel() for p in trainable),
            "args": vars(args),
            "world_size": world_size,
            "data": data_report,
            "feature_cache": cache,
            "validation": validation_report,
            "plan": {
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps,
                "run_steps": run_steps,
                "dropped_tail_microbatches": dropped,
                "rows_over_token_budget": oversized,
                "epoch0_microbatch_composition": composition,
                "save_every_steps": save_every,
            },
            "consumed": {
                "rows": rows,
                "input_tokens": real,
                "padded_tokens": padded,
                "padding_fraction": 1 - real / padded if padded else 0.0,
                "loss_tokens": loss_tokens,
            },
            "runtime_seconds": {
                "total": time.perf_counter() - started,
                "training_loop": train_seconds,
                "training_excluding_eval_and_save": compute_seconds,
                "steady_after_step2": steady_seconds,
                "rank0_breakdown": timing,
            },
            "throughput": {
                "input_tokens_per_second": real / compute_seconds,
                "padded_tokens_per_second": padded / compute_seconds,
                "loss_tokens_per_second": loss_tokens / compute_seconds,
                "steady_input_tokens_per_second": measured_tokens / steady_seconds
                if steady_seconds
                else None,
                "steady_note": "第3步起的全部 rank 合计输入 token／墙钟秒",
            },
            "peak_gpu_memory_allocated_gib": float(peak[0]) / 2**30,
            "first_step_check": first_step_check,
            "history_tail": history[-3:],
            "validation_history": [h for h in history if "eval_loss" in h],
            "saves": saves,
            "final_path": final_path,
        }
        assert_offline()
        (output / "training-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "report": str(output / "training-report.json"),
                    "tokens_per_second": report["throughput"][
                        "input_tokens_per_second"
                    ],
                    "steady": report["throughput"]["steady_input_tokens_per_second"],
                    "peak_gib": report["peak_gpu_memory_allocated_gib"],
                },
                ensure_ascii=False,
            )
        )
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


class _null_context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


if __name__ == "__main__":
    if not str(Path.cwd().resolve()).startswith(str(ROOT)):
        raise SystemExit("请在仓库根目录运行")
    main()
