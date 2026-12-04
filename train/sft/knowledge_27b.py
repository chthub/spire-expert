"""Qwen3.8-27B 知识 LoRA 训练：复用 `knowledge_fast` 的分词、组批、调度与损失口径，只做架构适配。

适配点（`knowledge_fast*.py` 只读复用，不修改）：
- 架构 `Qwen3_5ForConditionalGeneration`：整模加载但只前向 `model.language_model`，视觉塔冻结且不参与；
  LoRA 目标用正则限定在语言模型的线性层（全注意力 q/k/v/o、GatedDeltaNet 投影、MLP）。
- 聊天模板强制 `enable_thinking=False`：问答样本形如 `assistant\\n<think>\\n\\n</think>\\n\\n答案<|im_end|>`，
  与评测 `knowledge_27b_eval.render_prompt_ids` 的生成前缀逐 token 一致（启动时核对）。
- 需要 transformers≥5（qwen3_5）与 flash-linear-attention，使用独立环境 `train/sft27b`。

uv run --project train/sft27b python -m train.sft.knowledge_27b --data-dir data/knowledge/v0/full \\
  --dataset-config qa_entity_code --output outputs/sft/<run> --learning-rate 1e-4 --epochs 2
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

from train.sft import knowledge_fast as fast
from train.sft.knowledge_data import DATASET_CONFIGS
from train.sft.knowledge_train import assert_offline
from train.sft.prepare import ROOT, configure_cache, repository_path

TEMPLATE_KWARGS = {"enable_thinking": False}
EMPTY_THINK = "<think>\n\n</think>\n\n"
LANGUAGE_LAYERS = r"model\.language_model\.layers\.\d+\."
TARGET_PATTERNS = {
    "all-linear": LANGUAGE_LAYERS
    + r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(gate|up|down)_proj)",
    "no-ab": LANGUAGE_LAYERS
    + r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)",
}


# 固定宽度档与每档行数（行数＝预算//宽度）：fla 的部分 Triton 核把批大小／总 token 数当编译常量，
# 任意形状会在每个新形状上重新编译（实测单步 4 秒→50 秒），固定档后全程只有十几种形状。
WIDTH_BUCKETS = (
    96,
    112,
    128,
    160,
    192,
    256,
    320,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
)


def bucket_width(length: int, budget: int) -> int:
    """不超预算的样本取预算内最小宽度档；超预算的单条样本取能容纳它的最小档、独占一个微批。"""
    for width in WIDTH_BUCKETS:
        if length <= width and (width <= budget or length > budget):
            return width
    raise ValueError(f"样本长度 {length} 超过最大宽度档 {WIDTH_BUCKETS[-1]}")


def plan_bucketed(
    lengths: list[int],
    *,
    token_budget: int,
    seed: int,
    epoch: int,
    shuffle: bool = True,
) -> list[list[int]]:
    """按宽度档分组，每档固定行数装批；与 `knowledge_fast.plan_microbatches` 同一随机种子口径。"""
    order = list(range(len(lengths)))
    rng = random.Random(seed * 1_000_003 + epoch)
    if shuffle:
        rng.shuffle(order)
    groups: dict[int, list[int]] = {}
    for index in order:
        groups.setdefault(bucket_width(lengths[index], token_budget), []).append(index)
    batches: list[list[int]] = []
    for width, indices in sorted(groups.items()):
        rows = max(1, token_budget // width)
        batches += [indices[s : s + rows] for s in range(0, len(indices), rows)]
    if shuffle:
        rng.shuffle(batches)
    return batches


def align_ranks(
    batches: list[list[int]],
    widths: list[int],
    group: int,
    seed: int,
) -> list[list[int]]:
    """把同一宽度档的微批每 group 个排成相邻一组（group＝卡数×累积步数），使同一步各卡形状相同、
    互不等待；单卡累积 N 步与 N 卡各 1 步得到相同的步内容。

    各档凑不满一组的余数集中放到末尾（`group_steps` 再按整步丢弃尾部）。group 为 1 时原样返回。
    """
    if group == 1:
        return batches
    by_width: dict[int, list[list[int]]] = {}
    for batch, width in zip(batches, widths, strict=True):
        by_width.setdefault(width, []).append(batch)
    groups: list[list[list[int]]] = []
    rest: list[list[int]] = []
    for width in sorted(by_width):
        members = by_width[width]
        usable = len(members) - len(members) % group
        groups += [members[s : s + group] for s in range(0, usable, group)]
        rest += members[usable:]
    random.Random(seed).shuffle(groups)
    return [batch for chunk in groups for batch in chunk] + rest


def collate_fixed(
    features: list[dict[str, list[int]]],
    indices: list[int],
    pad_token_id: int,
    budget: int,
) -> dict[str, Any]:
    """复用 `knowledge_fast.collate` 的掩码，再补齐到固定 (行数, 宽度)；补齐部分不计损失。"""
    import torch

    batch = fast.collate(features, indices, pad_token_id)
    ids = batch["input_ids"]
    width = ids.shape[1]
    fixed = bucket_width(width, budget)
    rows = max(len(indices), budget // fixed)
    padded = torch.full((rows, fixed), pad_token_id, dtype=torch.long)
    padded[: ids.shape[0], :width] = ids
    positions = batch["positions"]
    batch["positions"] = (positions // width) * fixed + positions % width
    batch["input_ids"] = padded
    batch["padded_tokens"] = rows * fixed
    return batch


def plan_packed(
    lengths: list[int],
    *,
    token_budget: int,
    seed: int,
    epoch: int,
    window: int = 8192,
) -> list[list[int]]:
    """带样本边界的拼接：打乱后按窗口内长度降序首次适配装进容量为预算的行，每行一个微批。

    超过预算的单条样本独占一行（宽度取能容纳它的宽度档）。与 `plan_bucketed` 同一随机种子口径。
    """
    order = list(range(len(lengths)))
    rng = random.Random(seed * 1_000_003 + epoch)
    rng.shuffle(order)
    rows: list[list[int]] = []
    for start in range(0, len(order), window):
        bins: list[list[int]] = []
        room: list[int] = []
        for index in sorted(order[start : start + window], key=lambda i: -lengths[i]):
            if lengths[index] > token_budget:
                rows.append([index])
                continue
            for b, left in enumerate(room):
                if lengths[index] <= left:
                    bins[b].append(index)
                    room[b] -= lengths[index]
                    break
            else:
                bins.append([index])
                room.append(token_budget - lengths[index])
        rows += bins
    rng.shuffle(rows)
    return rows


def collate_packed(
    features: list[dict[str, list[int]]],
    indices: list[int],
    pad_token_id: int,
    budget: int,
) -> dict[str, Any]:
    """把若干样本首尾拼进一行（宽度＝预算），返回逐样本重新计数的位置与边界 `cu_seqlens`。

    行尾补齐部分作为最后一段独立序列；受监督位置与 `knowledge_fast.collate` 同口径（预测下一 token）。
    """
    import torch

    total = sum(len(features[i]["input_ids"]) for i in indices)
    width = budget if total <= budget else bucket_width(total, budget)
    ids = torch.full((1, width), pad_token_id, dtype=torch.long)
    position_ids = torch.zeros((1, width), dtype=torch.long)
    positions: list[int] = []
    targets: list[int] = []
    bounds = [0]
    offset = 0
    for i in indices:
        tokens, mask = features[i]["input_ids"], features[i]["completion_mask"]
        n = len(tokens)
        ids[0, offset : offset + n] = torch.tensor(tokens, dtype=torch.long)
        position_ids[0, offset : offset + n] = torch.arange(n)
        for t in range(n - 1):
            if mask[t + 1]:
                positions.append(offset + t)
                targets.append(tokens[t + 1])
        offset += n
        bounds.append(offset)
    if offset < width:
        position_ids[0, offset:] = torch.arange(width - offset)
        bounds.append(width)
    return {
        "input_ids": ids,
        "position_ids": position_ids,
        "cu_seqlens": torch.tensor(bounds, dtype=torch.int32),
        "positions": torch.tensor(positions, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
        "rows": len(indices),
        "real_tokens": total,
        "padded_tokens": width,
        "loss_tokens": len(targets),
    }


# 当前微批的样本边界：GatedDeltaNet 的短卷积由 `install_varlen_conv` 换成 fla 变长卷积后从这里读取。
# 梯度检查点在同一微批的反向里重算前向，读到的仍是本微批的边界。
VARLEN: dict[str, Any] = {"cu_seqlens": None}


def install_varlen_conv(model: Any) -> int:
    """把各 GatedDeltaNet 层的短卷积换成 fla 的 Triton 因果卷积（支持 `cu_seqlens`，拼接时不跨样本）。

    transformers 在未安装 causal-conv1d 时走 torch conv1d，不认样本边界；fla 内核在 cu_seqlens 为空时
    与普通因果卷积等价。返回替换的层数。
    """
    from fla.modules.convolution import causal_conv1d

    def varlen_conv(
        x: Any,
        weight: Any,
        bias: Any = None,
        activation: str | None = None,
        seq_idx: Any = None,
    ) -> Any:
        del seq_idx
        out, _ = causal_conv1d(
            x.transpose(1, 2).contiguous(),
            weight=weight,
            bias=bias,
            activation=activation,
            cu_seqlens=VARLEN["cu_seqlens"],
        )
        return out.transpose(1, 2)

    count = 0
    for module in model.modules():
        if hasattr(module, "chunk_gated_delta_rule") and hasattr(module, "conv1d"):
            module.causal_conv1d_fn = varlen_conv
            count += 1
    return count


class NoThinkTokenizer:
    """包一层 tokenizer：所有 `apply_chat_template` 调用强制关闭思考，其余属性透传。"""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner(*args, **kwargs)

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any:
        kwargs.update(TEMPLATE_KWARGS)
        return self._inner.apply_chat_template(conversation, **kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--dataset-config", choices=tuple(DATASET_CONFIGS), required=True
    )
    parser.add_argument(
        "--mixture",
        help="混合清单 JSON（同 knowledge_fast：ids 限定样本、class_weights 为每轮期望采样次数）",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="models/Qwen3.8-27B")
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--validation-seed", type=int, default=20261116)
    parser.add_argument("--validation-every-steps", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--tokens-per-microbatch", type=int, default=4096)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument(
        "--targets", choices=tuple(TARGET_PATTERNS), default="all-linear"
    )
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--checkpoint-layers",
        type=float,
        default=1.0,
        help="开梯度检查点的解码层比例（前若干层）；1＝全部，0＝不开",
    )
    parser.add_argument(
        "--compile", action="store_true", help="torch.compile 各解码层（固定形状）"
    )
    parser.add_argument(
        "--pack",
        action="store_true",
        help="带样本边界的拼接：多条样本拼进一行（宽度＝微批 token 数），线性注意力与短卷积按 cu_seqlens 分段、全注意力按逐样本位置建块对角掩码",
    )
    parser.add_argument(
        "--resume",
        help="断点续训：checkpoint 目录，或 auto＝产物目录中最新的可续训快照",
    )
    parser.add_argument("--loss-chunk-tokens", type=int, default=1024)
    parser.add_argument("--save-every-epochs", type=float, default=0.25)
    parser.add_argument("--decode-batches", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cache-dir", default="models/.sft-cache/knowledge_27b_nothink"
    )
    args = parser.parse_args(argv)
    if not (args.learning_rate > 0 and math.isfinite(args.learning_rate)):
        raise ValueError("学习率必须为有限正数")
    if args.lora_alpha is None:
        args.lora_alpha = 2 * args.lora_r
    return args


TRAINER_STATE = "trainer_state.pt"


def plan_signature(args: argparse.Namespace, world_size: int) -> dict[str, Any]:
    """决定步计划与调度的参数；续训时须与快照一致（卡数可变，卡数×累积步数不可变）。"""
    return {
        "data_dir": str(args.data_dir),
        "dataset_config": args.dataset_config,
        "mixture": args.mixture,
        "seed": args.seed,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "tokens_per_microbatch": args.tokens_per_microbatch,
        # 卡数×累积步数相同则步内容相同（见 align_ranks／group_steps），续训可换卡数。
        "ranks_x_accumulation": world_size * args.gradient_accumulation_steps,
        "validation_fraction": args.validation_fraction,
        "lora_r": args.lora_r,
        "targets": args.targets,
    }


def save_trainer_state(
    checkpoint: Path, output: Path, step: int, optimizer: Any, signature: dict[str, Any]
) -> None:
    """快照旁存优化器状态与步数；只保留最新一份（AdamW 状态约 3.7 GB）。"""
    import torch

    temporary = checkpoint / (TRAINER_STATE + ".tmp")
    torch.save(
        {"step": step, "optimizer": optimizer.state_dict(), "signature": signature},
        temporary,
    )
    temporary.replace(checkpoint / TRAINER_STATE)
    for old in output.glob(f"checkpoint-*/{TRAINER_STATE}"):
        if old.parent != checkpoint:
            old.unlink()


def find_resume(output: Path, value: str) -> Path:
    if value != "auto":
        path = repository_path(value)
    else:
        found = sorted(
            (p.parent for p in output.glob(f"checkpoint-*/{TRAINER_STATE}")),
            key=lambda p: int(p.name.split("-")[1]),
        )
        if not found:
            raise ValueError(f"{output} 中没有可续训的快照")
        path = found[-1]
    if not (path / TRAINER_STATE).is_file():
        raise ValueError(f"{path} 没有 {TRAINER_STATE}")
    return path


def check_prompt_alignment(
    features: list[dict[str, list[int]]],
    rows: list[dict[str, Any]],
    tokenizer: Any,
    limit: int = 64,
) -> dict[str, Any]:
    """训练 QA 的 prompt 段须等于评测用的关闭思考生成前缀，答案以 `<|im_end|>` 收尾。"""
    checked = 0
    for feature, row in zip(features, rows, strict=False):
        if row["sample_type"] != "qa":
            continue
        mask = feature["completion_mask"]
        prompt_len = mask.index(1)
        expected = tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if feature["input_ids"][:prompt_len] != list(expected):
            raise ValueError(f"{row['id']}: 训练 prompt 与评测生成前缀不一致")
        prompt_text = tokenizer.decode(expected, skip_special_tokens=False)
        if not prompt_text.endswith("<|im_start|>assistant\n" + EMPTY_THINK):
            raise ValueError(f"{row['id']}: prompt 不以空思考块结尾")
        answer = tokenizer.decode(
            feature["input_ids"][prompt_len:], skip_special_tokens=False
        )
        if not answer.startswith(row["completion"][0]["content"]) or (
            tokenizer.eos_token_id not in feature["input_ids"][prompt_len:]
        ):
            raise ValueError(f"{row['id']}: 答案或 EOS 不完整")
        checked += 1
        if checked >= limit:
            break
    return {"qa_rows_checked": checked, "prompt_suffix": EMPTY_THINK}


def decode_batch(
    batch: dict[str, Any], tokenizer: Any, width_rows: int = 3, tail: bool = False
) -> str:
    """把一个微批的前几行解码，受监督（被预测）的 token 用 ⟦⟧ 括出，便于人工核对掩码与 EOS。"""
    ids = batch["input_ids"]
    width = ids.shape[1]
    supervised = set((batch["positions"] + 1).tolist())
    lines = []
    for row in range(min(width_rows, ids.shape[0])):
        pieces, inside = [], False
        for t in range(width):
            token = int(ids[row, t])
            flag = row * width + t in supervised
            if flag and not inside:
                pieces.append("⟦")
            if not flag and inside:
                pieces.append("⟧")
            inside = flag
            pieces.append(tokenizer.decode([token], skip_special_tokens=False))
        if inside:
            pieces.append("⟧")
        text = "".join(pieces).replace("<|endoftext|>", "")  # 去掉补齐 token 便于阅读
        if len(text) > 1500:
            text = text[:600] + " … " + text[-600:] if tail else text[:1500] + " …"
        lines.append(f"--- row {row} ---\n{text}")
    return "\n".join(lines)


def build_loss_module(model: Any, chunk_tokens: int) -> Any:
    """与 `knowledge_fast.build_loss_module` 同口径，只换成语言模型子模块前向。"""
    import torch
    from torch.nn import functional
    from torch.utils.checkpoint import checkpoint

    def chunk_ce(hidden: Any, weight: Any, targets: Any) -> Any:
        logits = functional.linear(hidden, weight).float()
        return functional.cross_entropy(logits, targets, reduction="sum")

    class LossModule(torch.nn.Module):
        def __init__(self, causal_lm: Any) -> None:
            super().__init__()
            self.causal_lm = causal_lm

        def forward(
            self,
            input_ids: Any,
            positions: Any,
            targets: Any,
            position_ids: Any = None,
            cu_seqlens: Any = None,
        ) -> Any:
            inner = self.causal_lm.get_base_model()
            extra: dict[str, Any] = {}
            if cu_seqlens is not None:
                # 拼接行：位置逐样本重计（全注意力层据此建块对角掩码），线性注意力层按 cu_seqlens 分段。
                extra = {"position_ids": position_ids, "cu_seq_lens_q": cu_seqlens}
            VARLEN["cu_seqlens"] = cu_seqlens
            hidden = inner.model.language_model(
                input_ids=input_ids, use_cache=False, **extra
            ).last_hidden_state
            flat = hidden.reshape(-1, hidden.shape[-1])
            selected = flat.index_select(0, positions)
            weight = inner.lm_head.weight
            total = selected.new_zeros((), dtype=torch.float32)
            for start in range(0, selected.shape[0], chunk_tokens):
                part = selected[start : start + chunk_tokens]
                expected = targets[start : start + chunk_tokens]
                if torch.is_grad_enabled():
                    total = total + checkpoint(
                        chunk_ce, part, weight, expected,
                        use_reentrant=False, preserve_rng_state=False,
                    )  # fmt: skip
                else:
                    total = total + chunk_ce(part, weight, expected)
            return total

    return LossModule(model)


def main(argv: list[str] | None = None) -> None:
    started = time.perf_counter()
    args = parse_args(argv)
    configure_cache()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert_offline()
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    from train.sft.knowledge_data import load_rows

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size == 1 and torch.cuda.device_count() != 1:
        raise ValueError(
            "单卡运行：用 CUDA_VISIBLE_DEVICES 只暴露一张空闲卡；多卡用 torchrun"
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group("nccl", device_id=device)
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    output = repository_path(args.output)
    if rank == 0 and not args.resume:
        if output.exists() and any(output.iterdir()):
            raise ValueError("产物目录非空，拒绝覆盖（续训用 --resume）")
        output.mkdir(parents=True, exist_ok=True)
    model_dir = repository_path(args.model)
    tokenizer = NoThinkTokenizer(
        AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    )
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    data_dir = repository_path(args.data_dir)
    # rank0 先分词写缓存，其余 rank 读缓存。
    if rank != 0 and world_size > 1:
        dist.barrier()
    features, data_report, sample_types, cache = fast.load_features_cached(
        data_dir,
        args.dataset_config,
        tokenizer,
        model_dir,
        args.max_length,
        repository_path(args.cache_dir),
    )
    if rank == 0 and world_size > 1:
        dist.barrier()
    rows, _ = load_rows(data_dir, args.dataset_config)
    alignment = check_prompt_alignment(features, rows, tokenizer)
    del rows
    classes: list[str] | None = None
    weights: dict[str, float] = {}
    if args.mixture:
        mixture = json.loads(repository_path(args.mixture).read_text(encoding="utf-8"))
        if mixture["doc_variant"] != args.dataset_config:
            raise ValueError("--dataset-config 与混合清单 doc_variant 不符")
        keep, classes, weights, mixture_report = fast.apply_mixture(
            mixture, fast.read_ids(data_dir, args.dataset_config)
        )
        features = [features[i] for i in keep]
        sample_types = [sample_types[i] for i in keep]
        data_report["mixture"] = {
            "path": args.mixture,
            "name": mixture.get("name"),
            "class_weights": weights,
            **mixture_report,
        }
    validation = None
    validation_report = None
    if args.validation_fraction:
        tagged = [{**row, "_class": [index]} for index, row in enumerate(features)]
        tagged, sample_types, validation, validation_report = fast.split_validation(
            tagged, sample_types, args.validation_fraction, args.validation_seed
        )
        if classes is not None:
            classes = [classes[row["_class"][0]] for row in tagged]
        features = [
            {"input_ids": row["input_ids"], "completion_mask": row["completion_mask"]}
            for row in tagged
        ]
    lengths = [len(row["input_ids"]) for row in features]

    whole_epochs = math.ceil(args.epochs)
    epoch_plans = []
    composition: dict[str, int] = {}
    for epoch in range(whole_epochs):
        # 混合清单：每轮按类别权重重新抽样（整数部分整份重复、小数部分无放回抽取）。
        chosen = (
            list(range(len(lengths)))
            if classes is None
            else fast.mixture_epoch_indices(classes, weights, args.seed, epoch)
        )
        micro = [
            [chosen[i] for i in batch]
            for batch in (plan_packed if args.pack else plan_bucketed)(
                [lengths[i] for i in chosen],
                token_budget=args.tokens_per_microbatch,
                seed=args.seed,
                epoch=epoch,
            )
        ]
        # 同一步内的微批（各卡×累积）取同一宽度档；单卡累积与多卡由此得到相同的步内容。
        budget = args.tokens_per_microbatch
        widths = [
            bucket_width(
                sum(lengths[i] for i in b) if args.pack else max(lengths[i] for i in b),
                budget,
            )
            if not args.pack or sum(lengths[i] for i in b) > budget
            else budget
            for b in micro
        ]
        micro = align_ranks(
            micro,
            widths,
            world_size * args.gradient_accumulation_steps,
            args.seed + epoch,
        )
        if epoch == 0:
            composition = fast.batch_composition(micro, sample_types)
        steps, _lost = fast.group_steps(
            micro, world_size, args.gradient_accumulation_steps
        )
        epoch_plans.append(steps)
    steps_per_epoch = len(epoch_plans[0])
    plan = fast.build_plan(epoch_plans, args.epochs)
    total_steps = len(plan)
    run_steps = min(total_steps, args.max_steps or total_steps)

    collate = collate_packed if args.pack else collate_fixed
    decoded = []
    for index in range(min(args.decode_batches, run_steps) if rank == 0 else 0):
        batch = collate(
            features, plan[index][1][0][0], pad_token_id, args.tokens_per_microbatch
        )
        decoded.append(f"===== step {index + 1} microbatch 0 =====")
        decoded.append(decode_batch(batch, tokenizer))
    for index in range(min(len(plan), 400) if rank == 0 else 0):
        indices = plan[index][1][0][0]
        if any(sample_types[i] != "qa" for i in indices):
            batch = collate(features, indices, pad_token_id, args.tokens_per_microbatch)
            decoded.append(f"===== step {index + 1}（含源码文档）=====")
            decoded.append(decode_batch(batch, tokenizer, width_rows=1, tail=True))
            break
    if rank == 0:
        (output / "decode-check.txt").write_text("\n".join(decoded) + "\n", "utf-8")

    load_started = time.perf_counter()
    dtype = torch.bfloat16
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=dtype,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    base.config.use_cache = False
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules=TARGET_PATTERNS[args.targets],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model: Any = get_peft_model(base, lora)
    from peft.tuners.tuners_utils import BaseTunerLayer

    lora_modules = 0
    for name, module in model.named_modules():
        if isinstance(module, BaseTunerLayer):
            if "visual" in name or "language_model" not in name:
                raise ValueError(f"LoRA 落到语言模型之外：{name}")
            tuner_layer: Any = module
            tuner_layer.cast_input_dtype_enabled = False
            lora_modules += 1
    layers = model.get_base_model().model.language_model.layers
    checkpointed = (
        0
        if args.no_gradient_checkpointing
        else round(len(layers) * args.checkpoint_layers)
    )
    if checkpointed:
        model.get_base_model().gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        for index, layer in enumerate(layers):
            layer.gradient_checkpointing = index < checkpointed
    varlen_layers = install_varlen_conv(model) if args.pack else 0
    if args.compile:
        if args.pack:
            raise ValueError(
                "--pack 与 --compile 不同用（每行样本数不同，cu_seqlens 形状会触发重编译）"
            )
        import torch._dynamo

        # 固定宽度档约十几种形状；默认每帧 8 个缓存会退回 eager。
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.accumulated_cache_size_limit = 4096
        for layer in layers:
            layer.compile(dynamic=False)
    model.to(device)
    load_seconds = time.perf_counter() - load_started
    trainable = [p for p in model.parameters() if p.requires_grad]
    if any(
        "lora_" not in name for name, p in model.named_parameters() if p.requires_grad
    ):
        raise ValueError("出现非 LoRA 可训练参数")
    trainable_count = sum(p.numel() for p in trainable)
    loss_module = build_loss_module(model, args.loss_chunk_tokens)
    runner: Any = loss_module
    if world_size > 1:
        runner = torch.nn.parallel.DistributedDataParallel(
            loss_module,
            device_ids=[local_rank],
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=0.0, fused=True,
    )  # fmt: skip
    probe = next(p for n, p in model.named_parameters() if "lora_B" in n)
    start_step = 0
    resume_info: dict[str, Any] | None = None
    if args.resume:
        resume_dir = find_resume(output, args.resume)
        state = torch.load(
            resume_dir / TRAINER_STATE, map_location=device, weights_only=False
        )
        expected = plan_signature(args, world_size)
        if state["signature"] != expected:
            raise ValueError(f"续训参数与快照不一致：{state['signature']} ≠ {expected}")
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        loaded = set_peft_model_state_dict(
            model, load_file(str(resume_dir / "adapter_model.safetensors"))
        )
        if getattr(loaded, "unexpected_keys", None):
            raise ValueError(f"续训 adapter 有多余键：{loaded.unexpected_keys[:3]}")
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        resume_info = {"from": str(resume_dir), "step": start_step}
        log_file = output / "train-log.jsonl"
        if rank == 0 and log_file.exists():
            # 丢掉快照之后、中断之前已记下的步，续训从快照步重新记录。
            kept = [
                line
                for line in log_file.read_text(encoding="utf-8").splitlines()
                if line.strip() and json.loads(line)["step"] <= start_step
            ]
            log_file.write_text("".join(x + "\n" for x in kept), encoding="utf-8")

    def evaluate() -> dict[str, float]:
        assert validation is not None
        loss_module.eval()
        total = torch.zeros((), device=device, dtype=torch.float64)
        count = 0
        micro = plan_bucketed(
            [len(row["input_ids"]) for row in validation],
            token_budget=args.tokens_per_microbatch,
            seed=0,
            epoch=0,
            shuffle=False,
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            for indices in micro[rank::world_size]:
                batch = collate_fixed(
                    validation, indices, pad_token_id, args.tokens_per_microbatch
                )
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

    save_every = max(1, round(steps_per_epoch * args.save_every_epochs))
    log_path = output / "train-log.jsonl"
    history: list[dict[str, Any]] = []
    saves: list[dict[str, Any]] = []
    totals = {"rows": 0, "real_tokens": 0, "padded_tokens": 0, "loss_tokens": 0}
    timing = {"eval": 0.0, "save": 0.0}
    first_step_check: dict[str, Any] | None = None
    if validation is not None and args.validation_every_steps:
        te = time.perf_counter()
        initial = evaluate()
        if rank == 0:
            history.append({"step": 0, "epoch": 0.0, **initial})
        timing["eval"] += time.perf_counter() - te
    if world_size > 1:
        dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    train_started = time.perf_counter()
    measured_started, measured_tokens = None, 0
    loss_module.train()
    for step in range(start_step, run_steps):
        if step == start_step + 2:
            torch.cuda.synchronize()
            measured_started, measured_tokens = time.perf_counter(), 0
        epoch_value, step_plan = plan[step]
        lr = fast.learning_rate_at(
            step, total_steps, args.learning_rate, args.warmup_ratio, "cosine", 0.0
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        batches = [
            collate(features, idx, pad_token_id, args.tokens_per_microbatch)
            for idx in step_plan[rank]
        ]
        # 损失按全部 rank 的受监督 token 归一（DDP 对梯度取平均，故乘 world_size）。
        step_loss_tokens = sum(
            fast.loss_tokens_of(features[i]) for r in step_plan for mb in r for i in mb
        )
        step_real = sum(
            len(features[i]["input_ids"]) for r in step_plan for mb in r for i in mb
        )
        local_sum = torch.zeros((), device=device, dtype=torch.float32)
        for micro_index, batch in enumerate(batches):
            context = (
                runner.no_sync()
                if world_size > 1 and micro_index < len(batches) - 1
                else contextlib.nullcontext()
            )
            with context, torch.autocast("cuda", dtype=dtype):
                ce_sum = runner(
                    batch["input_ids"].to(device, non_blocking=True),
                    batch["positions"].to(device, non_blocking=True),
                    batch["targets"].to(device, non_blocking=True),
                    *(
                        (
                            batch["position_ids"].to(device, non_blocking=True),
                            batch["cu_seqlens"].to(device, non_blocking=True),
                        )
                        if args.pack
                        else ()
                    ),
                )
                loss = ce_sum * (world_size / step_loss_tokens)
            loss.backward()
            local_sum += ce_sum.detach()
            for key in totals:
                totals[key] += batch[key]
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
                raise ValueError("首个 optimizer step 后 LoRA 参数没有变化")
            first_step_check = {"passed": True, "tensor_elements_changed": changed}
        measured_tokens += step_real
        record: dict[str, Any] = {
            "step": step + 1,
            "epoch": round(epoch_value, 6),
            "loss": loss_value,
            "grad_norm": grad_value,
            "lr": lr,
            "step_input_tokens": step_real,
            "step_loss_tokens": step_loss_tokens,
            "elapsed": time.perf_counter() - train_started,
            "max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        if (
            validation is not None
            and args.validation_every_steps
            and ((step + 1) % args.validation_every_steps == 0 or step + 1 == run_steps)
        ):
            te = time.perf_counter()
            record.update(evaluate())
            timing["eval"] += time.perf_counter() - te
        if (step + 1) % save_every == 0 and step + 1 < run_steps:
            ts = time.perf_counter()
            if rank == 0:
                path = fast.snapshot(
                    model, output, f"checkpoint-{step + 1}",
                    step=step + 1, epoch=epoch_value, phase="periodic",
                )  # fmt: skip
                save_trainer_state(
                    Path(path), output, step + 1, optimizer,
                    plan_signature(args, world_size),
                )  # fmt: skip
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
    ts = time.perf_counter()
    final_path = None
    if rank == 0:
        final_path = fast.snapshot(
            model, output, "final",
            step=run_steps, epoch=plan[run_steps - 1][0], phase="final",
        )  # fmt: skip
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
        [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
        device=device,
        dtype=torch.float64,
    )
    if world_size > 1:
        dist.all_reduce(local)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        # measured_tokens 已是全部 rank 的合计（按计划统计）。
    totals = dict(
        zip(("rows", "real_tokens", "padded_tokens", "loss_tokens"),
            (int(v) for v in local.tolist()), strict=True)
    )  # fmt: skip
    if rank != 0:
        if world_size > 1:
            dist.destroy_process_group()
        return
    compute_seconds = train_seconds - timing["eval"] - timing["save"]
    report: dict[str, Any] = {
        "kind": "Qwen3.8-27B 知识 LoRA 训练",
        "args": vars(args),
        "world_size": world_size,
        "resumed": resume_info,
        "checkpointed_layers": checkpointed,
        "packing": {"enabled": args.pack, "varlen_conv_layers": varlen_layers},
        "chat_template_kwargs": TEMPLATE_KWARGS,
        "lora_target_pattern": TARGET_PATTERNS[args.targets],
        "lora_modules": lora_modules,
        "trainable_parameters": trainable_count,
        "prompt_alignment": alignment,
        "data": data_report,
        "feature_cache": cache,
        "validation": {
            k: v
            for k, v in (validation_report or {}).items()
            if k != "held_out_indices"
        },
        "plan": {
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "run_steps": run_steps,
            "epoch0_microbatch_composition": composition,
            "save_every_steps": save_every,
        },
        "consumed": {
            "rows": totals["rows"],
            "input_tokens": totals["real_tokens"],
            "padded_tokens": totals["padded_tokens"],
            "loss_tokens": totals["loss_tokens"],
        },
        "runtime_seconds": {
            "total": time.perf_counter() - started,
            "model_load": load_seconds,
            "training_loop": train_seconds,
            "training_excluding_eval_and_save": compute_seconds,
            "steady_after_step2": steady_seconds,
            "breakdown": timing,
        },
        "throughput": {
            "input_tokens_per_second": totals["real_tokens"] / compute_seconds,
            "padded_tokens_per_second": totals["padded_tokens"] / compute_seconds,
            "steady_input_tokens_per_second": measured_tokens / steady_seconds
            if steady_seconds
            else None,
        },
        "peak_gpu_memory_allocated_gib": float(peak[0]) / 2**30,
        "peak_gpu_memory_reserved_gib": float(peak[1]) / 2**30,
        "first_step_check": first_step_check,
        "validation_history": [h for h in history if "eval_loss" in h],
        "saves": saves,
        "final_path": final_path,
    }
    assert_offline()
    (output / "training-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"report": str(output / "training-report.json"),
                      "tokens_per_second": report["throughput"]["input_tokens_per_second"],
                      "peak_gib": report["peak_gpu_memory_allocated_gib"]}, ensure_ascii=False))  # fmt: skip
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    if not str(Path.cwd().resolve()).startswith(str(ROOT)):
        raise SystemExit("请在仓库根目录运行")
    main()
