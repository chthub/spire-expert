"""纯离线混合知识 SFT；支持单卡和 torchrun DDP、LoRA／全参数训练。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

from train.sft.knowledge_data import (
    DATASET_CONFIGS,
    BatchMaskAudit,
    prepare_features,
    tokenize_row,
    validate_row,
)
from train.sft.knowledge_periodic import PeriodicEvaluator, make_periodic_callback
from train.sft.knowledge_snapshots import make_snapshot_callback, publish_snapshot
from train.sft.prepare import configure_cache, repository_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--dataset-config", choices=tuple(DATASET_CONFIGS), required=True
    )
    parser.add_argument("--config", default="train/sft/configs/knowledge_lora.json")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--max-steps", type=int, help="覆盖 optimizer step 数，必须为正数"
    )
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--max-length", type=int, help="含 EOS 的长度上限，超长报错")
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument(
        "--longest-sample-only",
        action="store_true",
        help="仅重复最长完整样本，供 --max-steps 2 显存验收；不代表完整数据训练",
    )
    parser.add_argument("--lr-scheduler-type", help="覆盖配置中的原生HF scheduler")
    parser.add_argument("--warmup-ratio", type=float)
    parser.add_argument(
        "--validation-file", help="独立QA JSONL；主预先留出，保持原qa.jsonl schema"
    )
    parser.add_argument("--validation-every-steps", type=int, default=500)
    parser.add_argument("--periodic-eval-spec")
    parser.add_argument("--eval-every-epochs", type=float)
    parser.add_argument("--eval-every-steps", type=int)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--eval-max-new-tokens", type=int, default=1024)
    parser.add_argument("--skip-eval-baseline", action="store_true")
    parser.add_argument("--skip-final-save", action="store_true")
    parser.add_argument(
        "--checkpoint-every-steps",
        type=int,
        help="每N个optimizer step只保存模型快照，供空闲GPU异步评测；不保存optimizer",
    )
    parser.add_argument("--save-best-checkpoint", action="store_true")
    # torchrun 的旧版 launcher 可能直接传入 local-rank；现代版本使用环境变量。
    parser.add_argument("--local-rank", "--local_rank", type=int, default=-1)
    return parser.parse_args(argv)


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    config: dict[str, Any] = {
        "seed": 42,
        "max_steps": -1,
        "max_length": 8192,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "lr_scheduler_type": "constant",
        "warmup_ratio": 0.0,
        "logging_steps": 1,
        "lora_dropout": 0.0,
        "dataloader_num_workers": 0,
        "activation_offloading": False,
        "group_by_length": False,
    }
    config.update(json.loads(repository_path(args.config).read_text(encoding="utf-8")))
    for field, value in (
        ("max_steps", args.max_steps),
        ("epochs", args.epochs),
        ("max_length", args.max_length),
        ("gradient_accumulation_steps", args.gradient_accumulation_steps),
        ("lr_scheduler_type", args.lr_scheduler_type),
        ("warmup_ratio", args.warmup_ratio),
    ):
        if value is not None:
            config[field] = value
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("--max-steps 必须为正整数")
    if args.checkpoint_every_steps is not None and args.checkpoint_every_steps <= 0:
        raise ValueError("--checkpoint-every-steps 必须为正整数")
    if args.validation_every_steps <= 0:
        raise ValueError("--validation-every-steps 必须为正整数")
    if (
        not isinstance(config["lr_scheduler_type"], str)
        or not config["lr_scheduler_type"].strip()
    ):
        raise ValueError("lr_scheduler_type 必须为非空的原生HF scheduler名称")
    warmup = config["warmup_ratio"]
    if (
        isinstance(warmup, bool)
        or not isinstance(warmup, (int, float))
        or not math.isfinite(warmup)
        or not 0 <= warmup <= 1
    ):
        raise ValueError("warmup_ratio 必须为[0,1]内有限数")
    if config.get("mode") not in {"lora", "full"}:
        raise ValueError("mode 必须为 lora 或 full")
    if not isinstance(config.get("model"), str):
        raise TypeError("配置必须包含 model 路径")
    config.setdefault(
        "model_dtype", "float32" if config["mode"] == "full" else "bfloat16"
    )
    if config["model_dtype"] not in {"float32", "bfloat16"}:
        raise ValueError("model_dtype 必须为 float32 或 bfloat16")
    if config["mode"] == "full" and config["model_dtype"] != "float32":
        raise ValueError("全参数训练使用 FP32 权重以保留小学习率更新")
    config.setdefault("loss_chunk_size", 128 if config["mode"] == "full" else 0)
    if type(config["loss_chunk_size"]) is not int or config["loss_chunk_size"] < 0:
        raise ValueError("loss_chunk_size 必须为非负整数，0 表示标准 loss")
    for field in (
        "max_length",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "logging_steps",
    ):
        if type(config[field]) is not int or config[field] <= 0:
            raise ValueError(f"{field} 必须为正整数")
    if type(config["group_by_length"]) is not bool:
        raise TypeError("group_by_length 必须为布尔值")
    if config["max_length"] < 2:
        raise ValueError("max_length 必须至少为 2")
    if type(config["max_steps"]) is not int or (
        config["max_steps"] != -1 and config["max_steps"] <= 0
    ):
        raise ValueError("max_steps 必须为正整数或 -1（按 epochs 训练）")
    for field in ("learning_rate", "epochs"):
        value = config.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{field} 必须为有限正数")
    if config["mode"] == "lora":
        for field in ("lora_r", "lora_alpha"):
            if type(config.get(field)) is not int or config[field] <= 0:
                raise ValueError(f"{field} 必须为正整数")
        if not config.get("target_modules"):
            raise ValueError("LoRA 必须配置 target_modules")
    return config


def prepare_validation_features(
    path: Path, tokenizer: Any, max_length: int
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
    """复用训练QA的schema、聊天模板和EOS检查；不读训练全集或闭卷题库。"""
    content = path.read_bytes()
    features = []
    seen: set[str] = set()
    for number, line in enumerate(content.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError("QA JSONL行必须为对象")
            validate_row(row, "qa")
            if row["id"] in seen:
                raise ValueError("重复validation id")
            seen.add(row["id"])
            features.append(tokenize_row(row, tokenizer, max_length))
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    if not features:
        raise ValueError("validation QA JSONL没有样本")
    return features, {
        "file": str(path),
        "sha256": hashlib.sha256(content).hexdigest(),
        "rows": len(features),
        "sample_type": "qa",
        "loss_mode": "completion_only",
        "input_tokens": sum(len(row["input_ids"]) for row in features),
        "supervised_tokens": sum(sum(row["completion_mask"]) for row in features),
        "causal_loss_tokens": sum(sum(row["completion_mask"][1:]) for row in features),
        "truncated_rows": 0,
        "training_split_managed_externally": True,
    }


def assert_offline() -> None:
    if any(
        name.split(".")[0] in {"sim", "sts2_rs", "eval", "datagen"}
        for name in sys.modules
    ):
        raise ValueError("离线训练进程意外导入了模拟器或 harness")


def uniform_indices(numel: int, limit: int, device: Any = None) -> Any:
    """全整数均匀索引；FP32 linspace 在超过 2**24 项时会舍入并越界。"""
    import torch

    if numel <= 0 or limit <= 0:
        raise ValueError("索引元素数和采样上限必须为正数")
    count = min(numel, limit)
    return (
        torch.arange(count, dtype=torch.int64, device=device)
        * (numel - 1)
        // max(count - 1, 1)
    )


class FirstStepAudit:
    """首步前后最多复制 8×4096 个参数元素，绝不复制完整模型。"""

    def __init__(self, max_tensors: int = 8, sample_size: int = 4096) -> None:
        self.max_tensors = max_tensors
        self.sample_size = sample_size
        self.snapshots: list[tuple[str, Any, Any, Any]] = []
        self.result: dict[str, Any] | None = None
        self.started_at = 0.0
        self.optimizer_step = 1
        self.zero_lr_steps_skipped = 0
        self.pre_step_learning_rates: list[float] | None = None

    def capture(self, model: Any, parameter_ids: set[int] | None = None) -> None:
        import torch

        if self.snapshots or self.result is not None:
            raise ValueError("首步参数检查被重复初始化")
        self.started_at = time.perf_counter()
        parameters = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
            and parameter.grad is not None
            and (parameter_ids is None or id(parameter) in parameter_ids)
        ]
        # LoRA B 初始为零且第一步有梯度。全参数优先矩阵，避免 BF16 的
        # RMSNorm（约为 1）无法表示 lr=1e-5 的更新。每个矩阵在全范围均匀
        # 探查至多 65536 项，再从非零梯度位置挑绝对值最小的参数元素。
        preferred = [item for item in parameters if "lora_B" in item[0]]
        if not preferred:
            preferred = [
                item
                for item in parameters
                if item[1].ndim >= 2 and "embed" not in item[0]
            ]
        if not preferred:
            preferred = parameters
        if len(preferred) > self.max_tensors:
            positions = uniform_indices(len(preferred), self.max_tensors)
            preferred = [preferred[index] for index in positions.tolist()]
        for name, parameter in preferred:
            flat = parameter.detach().view(-1)
            grad = parameter.grad.detach().view(-1)
            candidates = uniform_indices(flat.numel(), 65536, device=flat.device)
            values = flat[candidates].float()
            gradients = grad[candidates].float()
            if not torch.isfinite(values).all() or not torch.isfinite(gradients).all():
                raise ValueError(f"首步参数或梯度非有限: {name}")
            nonzero = gradients != 0
            indices = candidates[nonzero]
            if not indices.numel():
                continue
            count = min(self.sample_size, indices.numel())
            selected = values[nonzero].abs().topk(count, largest=False).indices
            indices = indices[selected]
            before = flat[indices].float().cpu().clone()
            self.snapshots.append((name, parameter, indices, before))
        if not self.snapshots:
            raise ValueError("首个 optimizer step 没有可检查的非零梯度参数")

    def verify(self) -> dict[str, Any]:
        import torch

        if not self.snapshots:
            raise ValueError("optimizer step 前没有参数快照")
        details = []
        for name, parameter, indices, before in self.snapshots:
            after = parameter.detach().view(-1)[indices].float().cpu()
            if not torch.isfinite(after).all():
                raise ValueError(f"首步更新后参数非有限: {name}")
            delta = (after - before).abs()
            details.append(
                {
                    "name": name,
                    "dtype": str(parameter.dtype),
                    "sampled_elements": before.numel(),
                    "changed_elements": int((delta != 0).sum()),
                    "max_abs_delta": float(delta.max()),
                }
            )
        if not any(item["changed_elements"] for item in details):
            raise ValueError("首个 optimizer step 参数没有实际更新（已检查小幅值参数）")
        self.result = {
            "passed": True,
            "optimizer_step": self.optimizer_step,
            "zero_lr_steps_skipped": self.zero_lr_steps_skipped,
            "pre_step_learning_rates": self.pre_step_learning_rates,
            "sampling": "最多8个张量，各从65536候选中取有梯度的小幅值元素",
            "sampled_elements": sum(item["sampled_elements"] for item in details),
            "changed_elements": sum(item["changed_elements"] for item in details),
            "elapsed_seconds": time.perf_counter() - self.started_at,
            "tensors": details,
        }
        self.snapshots.clear()
        return self.result


def chunked_causal_loss(
    logits: Any,
    labels: Any,
    vocab_size: int,
    num_items_in_batch: Any = None,
    ignore_index: int = -100,
    shift_labels: Any = None,
    *,
    chunk_size: int = 128,
    **kwargs: Any,
) -> Any:
    """与 Transformers ForCausalLMLoss 等价；分块重算词表 softmax。

    在模型 loss_function 接口内执行，避免整篇 logits.float() 和整篇
    log_softmax 的 FP32 分配。checkpoint 只保留 logits 视图，反向逐块
    重算 CE，不累积保存所有块的词表概率。权重精度、标签和长度不改变。
    """
    import torch
    from torch.nn import functional
    from torch.utils.checkpoint import checkpoint

    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正整数")
    if shift_labels is None:
        shift_labels = functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    flattened = logits.reshape(-1, vocab_size)
    targets = shift_labels.reshape(-1).to(logits.device)

    def cross_entropy(values: Any, expected: Any) -> Any:
        return functional.cross_entropy(
            values.float(), expected, reduction="sum", ignore_index=ignore_index
        )

    total = logits.new_zeros((), dtype=torch.float32)
    for start in range(0, flattened.shape[0], chunk_size):
        values = flattened[start : start + chunk_size]
        expected = targets[start : start + chunk_size]
        if torch.is_grad_enabled() and values.requires_grad:
            part = checkpoint(
                cross_entropy,
                values,
                expected,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            part = cross_entropy(values, expected)
        total = total + part
    denominator = (
        (targets != ignore_index).sum()
        if num_items_in_batch is None
        else torch.as_tensor(num_items_in_batch, device=logits.device)
    )
    return total / denominator


def summarize_training_timing(rank_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总逐 rank 实测耗时；共享开销仅按 F/B 时间占比分摊，不冒充实测。"""
    world_size = len(rank_reports)
    training_seconds = max(rank["training_seconds"] for rank in rank_reports)
    groups: dict[str, dict[str, Any]] = {}
    for rank in rank_reports:
        for kind, measured in rank["training_timing"]["by_sample_type"].items():
            group = groups.setdefault(kind, {"forward_backward_rank_seconds": 0.0})
            group["forward_backward_rank_seconds"] += measured[
                "forward_backward_seconds"
            ]
            for key in (
                "rows",
                "input_tokens",
                "supervised_tokens",
                "causal_loss_tokens",
                "microbatches",
            ):
                group[key] = group.get(key, 0) + measured[key]
            composition = group.setdefault("sample_type_rows", {})
            for sample_type, count in measured["sample_type_rows"].items():
                composition[sample_type] = composition.get(sample_type, 0) + count
    forward_seconds = (
        sum(group["forward_backward_rank_seconds"] for group in groups.values())
        / world_size
    )
    for group in groups.values():
        # 对单卡是实测 wall time；DDP 是累计 rank-seconds / world_size。
        seconds = group["forward_backward_rank_seconds"] / world_size
        group["forward_backward_seconds"] = seconds
        group["training_seconds_with_shared_overhead"] = (
            training_seconds * seconds / forward_seconds if forward_seconds else 0.0
        )
    return {
        "by_sample_type": groups,
        "training_seconds": training_seconds,
        "forward_backward_seconds": forward_seconds,
        "other_training_seconds": max(training_seconds - forward_seconds, 0.0),
        "mask_audit_rank_seconds": sum(
            rank["training_timing"]["mask_audit_seconds"] for rank in rank_reports
        ),
        "shared_overhead_allocation": "proportional_to_forward_backward_seconds",
        "other_training_includes": [
            "optimizer",
            "first_step_audit",
            "mask_audit",
            "dataloader",
            "setup_and_logging",
        ],
        "ddp_seconds_definition": "sum_rank_seconds_divided_by_world_size; includes communication and waiting",
        "mixed_batch_policy": "mixed 类型单列，不推测同批各类型的耗时",
    }


def make_training_classes() -> tuple[Any, Any]:
    """延迟导入隔离环境依赖，--help 与 schema 检查无需 CUDA。"""
    import torch
    from transformers import TrainerCallback
    from trl.trainer.sft_trainer import SFTTrainer

    class KnowledgeTrainer(SFTTrainer):
        def __init__(
            self,
            *args: Any,
            mask_audit: BatchMaskAudit,
            validation_mask_audit: BatchMaskAudit | None = None,
            **kwargs: Any,
        ):
            self.mask_audit = mask_audit
            self.validation_mask_audit = validation_mask_audit
            self.validation_seconds = 0.0
            self.gradient_batches_checked = 0
            self.training_timing: dict[str, Any] = {
                "by_sample_type": {},
                "mask_audit_seconds": 0.0,
            }
            super().__init__(*args, **kwargs)

        def prediction_step(
            self,
            model: Any,
            inputs: dict[str, Any],
            prediction_loss_only: bool,
            ignore_keys: Any = None,
        ) -> Any:
            if self.validation_mask_audit is not None:
                self.validation_mask_audit.check(inputs)
                prediction_loss_only = True
            result = super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys
            )
            if result[0] is not None and not torch.isfinite(result[0]).all():
                raise ValueError("validation loss非有限")
            return result

        def evaluate(self, *args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return super().evaluate(*args, **kwargs)
            finally:
                self.validation_seconds += time.perf_counter() - started

        def _wrap_model(self, *args: Any, **kwargs: Any) -> Any:
            wrapped = super()._wrap_model(*args, **kwargs)
            # Trainer 创建 handler 后、Accelerate 真正包装 DDP 前启用梯度桶视图，
            # 避免额外保留一整份 FP32 梯度缓冲。单卡 handler 为 None。
            if self.accelerator.ddp_handler is not None:
                self.accelerator.ddp_handler.gradient_as_bucket_view = True
            return wrapped

        def training_step(
            self, model: Any, inputs: dict[str, Any], num_items_in_batch: Any = None
        ) -> Any:
            # 检查真正用于 forward/backward 的批次，覆盖列裁剪、DDP 和累积。
            audit_started = time.perf_counter()
            batch_counts = self.mask_audit.check(inputs)
            self.training_timing["mask_audit_seconds"] += (
                time.perf_counter() - audit_started
            )
            started = time.perf_counter()
            loss = super().training_step(model, inputs, num_items_in_batch)
            # 将有限性结果转为 bool 已同步 CUDA 上的 backward；无需再加事件或同步。
            if not torch.isfinite(loss).all():
                raise ValueError("训练 loss 非有限")
            norms = [
                torch.linalg.vector_norm(parameter.grad.detach(), dtype=torch.float32)
                for parameter in model.parameters()
                if parameter.requires_grad and parameter.grad is not None
            ]
            if not norms or not torch.isfinite(torch.stack(norms)).all():
                raise ValueError("真实训练batch没有梯度或梯度非有限")
            if not (torch.stack(norms) > 0).any():
                raise ValueError("真实训练batch没有非零梯度")
            self.gradient_batches_checked += 1
            elapsed = time.perf_counter() - started
            kind = next(iter(batch_counts)) if len(batch_counts) == 1 else "mixed"
            group = self.training_timing["by_sample_type"].setdefault(
                kind,
                {
                    "forward_backward_seconds": 0.0,
                    "microbatches": 0,
                    "sample_type_rows": {},
                },
            )
            group["forward_backward_seconds"] += elapsed
            group["microbatches"] += 1
            for sample_type, counts in batch_counts.items():
                composition = group["sample_type_rows"]
                composition[sample_type] = (
                    composition.get(sample_type, 0) + counts["rows"]
                )
                for key, count in counts.items():
                    group[key] = group.get(key, 0) + count
            return loss

    class FirstStepCallback(TrainerCallback):
        def __init__(self, audit: FirstStepAudit, masks: BatchMaskAudit):
            self.audit = audit
            self.masks = masks

        def on_pre_optimizer_step(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            if self.audit.result is None:
                if not self.masks.counts["rows_checked"]:
                    raise ValueError("首步之前没有检查真实训练批次的 masks")
                groups = kwargs["optimizer"].param_groups
                rates = [float(group["lr"]) for group in groups]
                if any(not math.isfinite(rate) or rate < 0 for rate in rates):
                    raise ValueError("optimizer LR必须有限且非负")
                if not any(rate > 0 for rate in rates):
                    self.audit.zero_lr_steps_skipped += 1
                    return
                active = {
                    id(parameter)
                    for group, rate in zip(groups, rates, strict=True)
                    if rate > 0
                    for parameter in group["params"]
                }
                self.audit.optimizer_step = state.global_step + 1
                self.audit.pre_step_learning_rates = rates
                self.audit.capture(kwargs["model"], active)

        def on_optimizer_step(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            if self.audit.snapshots:
                self.audit.verify()
                assert self.audit.result is not None
                self.audit.result["actual_dataloader"] = self.masks.report()

        def on_train_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            if self.audit.result is None:
                raise ValueError(
                    "训练结束仍未完成首个非零LR optimizer step的实际更新检查"
                )

    return KnowledgeTrainer, FirstStepCallback


def write_report(output: Path, report: dict[str, Any]) -> None:
    (output / "training-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> None:
    started = time.perf_counter()
    args = parse_args(argv)
    config = load_config(args)
    periodic = None
    if args.periodic_eval_spec:
        periodic = PeriodicEvaluator(
            repository_path(args.periodic_eval_spec),
            repository_path(args.output) / "periodic-eval",
            every_epochs=args.eval_every_epochs,
            every_steps=args.eval_every_steps,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.eval_max_new_tokens,
            baseline=not args.skip_eval_baseline,
            save_best_checkpoint=args.save_best_checkpoint,
            base_model_path=repository_path(config["model"]),
        )
    elif (
        args.eval_every_epochs is not None
        or args.eval_every_steps is not None
        or args.save_best_checkpoint
    ):
        raise ValueError(
            "评测周期参数／--save-best-checkpoint 需要 --periodic-eval-spec"
        )
    configure_cache()
    # 混合短问答与长文档的实际显存验收使用此分配策略；保留外部显式设置。
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert_offline()
    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(max(args.local_rank, 0))))
    if not torch.cuda.is_available():
        raise ValueError("实际训练需要 CUDA；请通过 CUDA_VISIBLE_DEVICES 选择空闲 GPU")
    if world_size == 1 and torch.cuda.device_count() > 1:
        raise ValueError("单卡请只暴露一张 GPU；多卡请用 torchrun --nproc-per-node=N")
    if not 0 <= local_rank < torch.cuda.device_count():
        raise ValueError("LOCAL_RANK 超出可见 GPU 范围")
    torch.cuda.set_device(local_rank)
    torch.cuda.reset_peak_memory_stats()
    set_seed(config["seed"])
    output = repository_path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("产物目录非空；请更换 --output，避免覆盖")
    model_path = repository_path(config["model"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id
    if not isinstance(pad_token_id, int):
        raise TypeError("tokenizer 缺少有效的 padding token")
    features, data_report, sample_types = prepare_features(
        repository_path(args.data_dir),
        args.dataset_config,
        tokenizer,
        config["max_length"],
    )
    if args.longest_sample_only:
        index = max(range(len(features)), key=lambda i: len(features[i]["input_ids"]))
        data_report["selection"] = {
            "kind": "longest_sample_only_memory_check",
            "source_rows": len(features),
            "selected_rows": 1,
            "source_index": index,
            "input_tokens": len(features[index]["input_ids"]),
            "full_dataset_training": False,
        }
        features, sample_types = [features[index]], [sample_types[index]]
    dataset = Dataset.from_list(features)
    validation_dataset = validation_masks = validation_report = None
    if args.validation_file:
        validation_features, validation_report = prepare_validation_features(
            repository_path(args.validation_file), tokenizer, config["max_length"]
        )
        validation_dataset = Dataset.from_list(validation_features)
        validation_masks = BatchMaskAudit(
            validation_features, ["qa"] * len(validation_features)
        )
    masks = BatchMaskAudit(features, sample_types)
    update = FirstStepAudit()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=getattr(torch, config["model_dtype"]),
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if config["loss_chunk_size"]:
        model.loss_function = partial(
            chunked_causal_loss, chunk_size=config["loss_chunk_size"]
        )
    training_args = SFTConfig(
        output_dir=str(output),
        num_train_epochs=config["epochs"],
        max_steps=config["max_steps"],
        learning_rate=config["learning_rate"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        group_by_length=config["group_by_length"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        gradient_checkpointing=config["gradient_checkpointing"],
        activation_offloading=config["activation_offloading"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        fp16=False,
        optim="adamw_torch",
        lr_scheduler_type=config["lr_scheduler_type"],
        warmup_ratio=config["warmup_ratio"],
        weight_decay=config["weight_decay"],
        max_grad_norm=config["max_grad_norm"],
        logging_steps=config["logging_steps"],
        logging_nan_inf_filter=False,
        save_strategy="steps" if args.checkpoint_every_steps else "no",
        save_steps=args.checkpoint_every_steps or 500,
        save_only_model=True,
        eval_strategy="steps" if args.validation_file else "no",
        eval_steps=args.validation_every_steps,
        per_device_eval_batch_size=1,
        prediction_loss_only=True,
        report_to="none",
        seed=config["seed"],
        data_seed=config["seed"],
        local_rank=local_rank if world_size > 1 else -1,
        ddp_find_unused_parameters=False,
        max_length=None,
        packing=False,
        padding_free=False,
        completion_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        eos_token=tokenizer.eos_token,
        dataloader_num_workers=config["dataloader_num_workers"],
        dataloader_drop_last=False,
        remove_unused_columns=True,
    )
    peft_config = None
    if config["mode"] == "lora":
        peft_config = LoraConfig(
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
    trainer_class, callback_class = make_training_classes()
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForLanguageModeling(
            pad_token_id=pad_token_id,
            completion_only_loss=True,
            padding_free=False,
        ),
        peft_config=peft_config,
        # 原生 fused AdamW：FP32 权重对应 FP32 动量，避免 foreach 的整模型
        # 级临时张量；LoRA 底座保持 BF16，PEFT adapter 默认为 FP32。
        optimizer_cls_and_kwargs=(
            torch.optim.AdamW,
            {
                "lr": config["learning_rate"],
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "fused": True,
                "foreach": False,
            },
        ),
        mask_audit=masks,
        validation_mask_audit=validation_masks,
        callbacks=[callback_class(update, masks)],
    )
    if periodic is not None:
        trainer.add_callback(make_periodic_callback(periodic, trainer, tokenizer))
    if args.checkpoint_every_steps:
        trainer.add_callback(make_snapshot_callback())
    if trainer.train_dataset is not dataset:
        raise ValueError("Trainer 意外改变了预分词数据集")
    trainable_parameters = sum(
        parameter.numel()
        for parameter in trainer.model.parameters()
        if parameter.requires_grad
    )
    if not trainable_parameters:
        raise ValueError("没有可训练参数")
    if config["mode"] == "lora" and any(
        "lora_" not in name and parameter.requires_grad
        for name, parameter in trainer.model.named_parameters()
    ):
        raise ValueError("LoRA 模式中出现非 LoRA 可训练参数")
    assert_offline()
    trainer.accelerator.wait_for_everyone()
    train_started = time.perf_counter()
    metrics = trainer.train().metrics
    torch.cuda.synchronize()
    training_wall_seconds = time.perf_counter() - train_started
    periodic_seconds = periodic.total_seconds if periodic is not None else 0.0
    training_seconds = (
        training_wall_seconds - periodic_seconds - trainer.validation_seconds
    )
    if update.result is None or trainer.state.global_step < 1:
        raise ValueError("首步检查没有执行")
    losses = [item["loss"] for item in trainer.state.log_history if "loss" in item]
    if not losses or not all(math.isfinite(loss) for loss in losses):
        raise ValueError("训练 loss 缺失或非有限")
    trainer.accelerator.wait_for_everyone()
    save_started = time.perf_counter()
    final_path = None if args.skip_final_save else output / "final"
    if final_path is not None:
        trainer.save_model(str(final_path))
        if trainer.is_world_process_zero():
            tokenizer.save_pretrained(str(final_path))
    trainer.accelerator.wait_for_everyone()
    rank_report = {
        "rank": trainer.accelerator.process_index,
        "device": local_rank,
        "training_seconds": training_seconds,
        "training_wall_seconds": training_wall_seconds,
        "periodic_evaluation_seconds": periodic_seconds,
        "validation_evaluation_seconds": trainer.validation_seconds,
        "gradient_batches_checked": trainer.gradient_batches_checked,
        "peak_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_gpu_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
        "first_step_check": update.result,
        "actual_dataloader": masks.report(),
        "training_timing": trainer.training_timing,
    }
    rank_reports: list[Any] = [rank_report]
    if dist.is_initialized():
        rank_reports = [None] * dist.get_world_size()
        dist.all_gather_object(rank_reports, rank_report)
    if trainer.is_world_process_zero():
        if final_path is not None and args.checkpoint_every_steps:
            publish_snapshot(
                final_path,
                output,
                global_step=trainer.state.global_step,
                epoch=float(trainer.state.epoch or 0),
                phase="final",
            )
        if final_path is not None and (
            not (final_path / "config.json").exists()
            and not (final_path / "adapter_config.json").exists()
        ):
            raise ValueError("最终模型／adapter 配置没有保存")
        totals = {
            key: sum(rank["actual_dataloader"].get(key, 0) for rank in rank_reports)
            for key in (
                "rows_checked",
                "input_tokens",
                "supervised_tokens",
                "causal_loss_tokens",
                "microbatches_checked",
            )
        }
        seconds = max(rank["training_seconds"] for rank in rank_reports)
        report = {
            "kind": "纯离线知识 SFT",
            "status": "completed",
            "config": config,
            "model": str(model_path),
            "data": data_report,
            "world_size": trainer.accelerator.num_processes,
            "effective_batch_size": config["per_device_train_batch_size"]
            * config["gradient_accumulation_steps"]
            * trainer.accelerator.num_processes,
            "trainable_parameters": trainable_parameters,
            "precision": {
                "cuda_allocator_config": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                "loaded_model_dtype": config["model_dtype"],
                "autocast_dtype": "bfloat16",
                "loss_chunk_size": config["loss_chunk_size"],
                "loss_checkpoint_recompute": bool(config["loss_chunk_size"]),
                "activation_offloading": config["activation_offloading"],
                "optimizer": "torch.optim.AdamW(fused=True, foreach=False)",
                "optimizer_moments_dtype": "与对应可训练参数相同；全参数为 float32",
            },
            "optimizer_steps": trainer.state.global_step,
            "epochs_completed": trainer.state.epoch,
            "losses": losses,
            "training": metrics,
            "runtime_seconds": {
                "total": time.perf_counter() - started,
                "training": seconds,
                "training_with_periodic_evaluation": max(
                    rank["training_wall_seconds"] for rank in rank_reports
                ),
                "periodic_evaluation": max(
                    rank["periodic_evaluation_seconds"] for rank in rank_reports
                ),
                "native_validation": max(
                    rank["validation_evaluation_seconds"] for rank in rank_reports
                ),
                "save": time.perf_counter() - save_started,
            },
            "consumed_tokens": totals,
            "training_timing": summarize_training_timing(rank_reports),
            "throughput": {
                "input_tokens_per_second": totals["input_tokens"] / seconds,
                "supervised_tokens_per_second": totals["supervised_tokens"] / seconds,
                "causal_loss_tokens_per_second": totals["causal_loss_tokens"] / seconds,
                "rows_per_second": totals["rows_checked"] / seconds,
                "ddp_padding_repetitions_included": True,
            },
            "first_step_check": {
                "passed": all(
                    rank["first_step_check"]["passed"] for rank in rank_reports
                ),
                "all_ranks_checked": True,
                "ranks": [rank["first_step_check"] for rank in rank_reports],
            },
            "peak_gpu_memory_bytes": max(
                rank["peak_gpu_memory_allocated_bytes"] for rank in rank_reports
            ),
            "ranks": rank_reports,
            "simulator_or_harness_imported": False,
            "versions": {
                name: importlib.metadata.version(name)
                for name in (
                    "torch",
                    "transformers",
                    "trl",
                    "peft",
                    "accelerate",
                    "datasets",
                )
            },
            "output": str(output),
            "validation": {
                **validation_report,
                "every_optimizer_steps": args.validation_every_steps,
                "prediction_loss_only": True,
                "losses": [
                    item for item in trainer.state.log_history if "eval_loss" in item
                ],
                "actual_dataloader": validation_masks.report(),
            }
            if validation_report is not None and validation_masks is not None
            else None,
            "periodic_evaluation": periodic.report() if periodic is not None else None,
            "best_checkpoint": periodic.best_checkpoint
            if periodic is not None
            else None,
            "checkpointing": {
                "every_optimizer_steps": args.checkpoint_every_steps,
                "evaluation_in_training_process": periodic is not None
                or bool(args.validation_file),
                "optimizer_saved": False,
                "ready_marker": "snapshot-ready.json"
                if args.checkpoint_every_steps
                else None,
            },
            "final_save_skipped": args.skip_final_save,
            "final_save_path": str(final_path) if final_path is not None else None,
        }
        assert_offline()
        write_report(output, report)
        print(
            json.dumps(
                {
                    "report": str(output / "training-report.json"),
                    "final_save_path": str(final_path)
                    if final_path is not None
                    else None,
                },
                ensure_ascii=False,
            )
        )
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
