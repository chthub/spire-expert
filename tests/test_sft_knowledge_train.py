"""知识入口覆盖、首步参数更新和真实 CPU TRL/PEFT dataloader 回归。"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from train.sft.knowledge_train import (
    FirstStepAudit,
    chunked_causal_loss,
    load_config,
    make_training_classes,
    parse_args,
    prepare_validation_features,
    summarize_training_timing,
    uniform_indices,
    write_report,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("value", [True, False, "true", 1])
def test_length_grouping_requires_a_boolean(tmp_path, monkeypatch, value):
    config = json.loads((ROOT / "train/sft/configs/knowledge_lora.json").read_text())
    config["group_by_length"] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr("train.sft.knowledge_train.repository_path", lambda _: path)
    args = parse_args(
        ["--data-dir", "unused", "--dataset-config", "qa_only", "--output", "unused"]
    )
    if type(value) is bool:
        assert load_config(args)["group_by_length"] is value
    else:
        with pytest.raises(TypeError, match="group_by_length"):
            load_config(args)


def test_cli_and_config_overrides():
    args = parse_args(
        [
            "--data-dir",
            "data/knowledge/v0/preview",
            "--dataset-config",
            "qa_entity_engine_code",
            "--output",
            "outputs/test-unused",
            "--epochs",
            "3",
            "--max-steps",
            "2",
            "--max-length",
            "4096",
            "--gradient-accumulation-steps",
            "2",
        ]
    )
    config = load_config(args)
    assert config["epochs"] == 3
    assert config["max_steps"] == 2
    assert config["max_length"] == 4096
    assert config["gradient_accumulation_steps"] == 2
    assert config["model"] == "models/Qwen3-4B-Instruct-2507"
    assert config["lora_r"] == 64
    assert config["lora_alpha"] == 128
    assert config["target_modules"] == "all-linear"


@pytest.mark.parametrize("mode", ["lora", "full"])
@pytest.mark.parametrize("suffix", ["", "_smoke"])
def test_all_configs_are_valid_and_explicit_about_precision(mode, suffix):
    args = parse_args(
        [
            "--data-dir",
            "data/knowledge/v0/preview",
            "--dataset-config",
            "qa_only",
            "--output",
            "outputs/test-unused",
            "--config",
            f"train/sft/configs/knowledge_{mode}{suffix}.json",
        ]
    )
    config = load_config(args)
    assert config["model_dtype"] == ("float32" if mode == "full" else "bfloat16")
    assert config["learning_rate"] == (1e-5 if mode == "full" else 2e-4)
    if suffix:
        assert config["max_steps"] == 2
    else:
        assert config["max_steps"] == -1
        assert config["epochs"] == 5
        assert (
            config["per_device_train_batch_size"]
            * config["gradient_accumulation_steps"]
        ) == 8


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--epochs", "0"),
        ("--epochs", "nan"),
        ("--max-steps", "0"),
        ("--max-length", "1"),
        ("--gradient-accumulation-steps", "0"),
    ],
)
def test_invalid_cli_overrides_fail(flag, value):
    args = parse_args(
        [
            "--data-dir",
            "data/knowledge/v0/preview",
            "--dataset-config",
            "qa_only",
            "--output",
            "outputs/test-unused",
            flag,
            value,
        ]
    )
    with pytest.raises(ValueError):
        load_config(args)


def test_help_requires_no_gpu_or_heavy_imports():
    script = """
import sys
from train.sft.knowledge_train import parse_args
try:
    parse_args(['--help'])
except SystemExit as exc:
    assert exc.code == 0
assert not {'torch', 'trl', 'peft', 'sim', 'eval', 'datagen', 'sts2_rs'} & set(sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--gradient-accumulation-steps" in completed.stdout


@pytest.mark.parametrize(
    "numel", [1, 2, 2**24 + 1, 2**24 + 2, 151936 * 2560, 4_000_000_001]
)
def test_uniform_indices_int64_never_round_out_of_bounds(numel):
    torch = pytest.importorskip("torch")
    indices = uniform_indices(numel, 65536)
    assert indices.dtype == torch.int64
    assert indices.numel() == min(numel, 65536)
    assert int(indices.min()) == 0
    assert int(indices.max()) == numel - 1
    assert bool((indices[1:] > indices[:-1]).all())
    assert int(uniform_indices(numel, 1)[0]) == 0


def test_first_optimizer_step_checks_actual_change_without_full_clone():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(32, 32, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    model(torch.ones(1, 32)).sum().backward()
    audit = FirstStepAudit(max_tensors=1, sample_size=16)
    audit.capture(model)
    assert sum(item[3].numel() for item in audit.snapshots) == 16
    optimizer.step()
    report = audit.verify()
    assert report["optimizer_step"] == 1
    assert report["changed_elements"] == 16
    assert report["sampled_elements"] == 16
    assert not audit.snapshots


def test_first_step_fails_if_weights_do_not_change():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2, bias=False)
    model(torch.ones(1, 2)).sum().backward()
    audit = FirstStepAudit()
    audit.capture(model)
    with pytest.raises(ValueError, match="没有实际更新"):
        audit.verify()


def test_bf16_audit_prefers_small_values_over_rounded_large_values():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.weight[0, 0] = 0.0
    model(torch.ones(1, 32, dtype=torch.bfloat16)).sum().backward()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0)
    audit = FirstStepAudit(sample_size=1)
    audit.capture(model)
    optimizer.step()
    assert float(model.weight[1, 1].detach()) == 1.0
    assert audit.verify()["changed_elements"] == 1


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("denominator", [None, 50])
def test_chunked_loss_and_gradients_equal_transformers(dtype, denominator):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.loss.loss_utils import ForCausalLMLoss

    torch.manual_seed(5)
    logits = torch.randn(2, 17, 31, dtype=getattr(torch, dtype), requires_grad=True)
    other = logits.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 31, (2, 17))
    labels[0, :5] = -100
    labels[1, -3:] = -100
    reference = ForCausalLMLoss(logits, labels, 31, num_items_in_batch=denominator)
    actual = chunked_causal_loss(
        other, labels, 31, num_items_in_batch=denominator, chunk_size=4
    )
    reference.backward()
    actual.backward()
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(other.grad, logits.grad, atol=1e-6, rtol=1e-3)
    with torch.no_grad():
        evaluated = chunked_causal_loss(
            other, labels, 31, num_items_in_batch=denominator, chunk_size=4
        )
    torch.testing.assert_close(evaluated, reference.detach(), atol=1e-6, rtol=1e-6)


def test_report_json_forbids_nonfinite_values(tmp_path):
    with pytest.raises(ValueError):
        write_report(tmp_path, {"loss": float("nan")})
    write_report(tmp_path, {"final_save_path": str(tmp_path / "final")})
    assert json.loads((tmp_path / "training-report.json").read_text())[
        "final_save_path"
    ].endswith("/final")


def build_cpu_trainer(
    output,
    mode,
    *,
    ddp=False,
    corrupt=False,
    args_overrides=None,
    validation_features=None,
):
    """小型随机 Qwen3，只做 CPU 协议验收，不加载 4B，不接触 GPU。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    from datasets import Dataset
    from peft import LoraConfig
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    from train.sft.knowledge_data import BatchMaskAudit

    torch.set_num_threads(1)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "a": 3, "b": 4, "c": 5, "d": 6},
                unk_token="[UNK]",
            )
        ),
        pad_token="[PAD]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=7,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
            eos_token_id=2,
            use_cache=False,
        )
    )
    if mode == "full":
        from functools import partial

        model.loss_function = partial(chunked_causal_loss, chunk_size=2)
    features = [
        {"input_ids": [3, 4, 5, 2], "completion_mask": [0, 0, 1, 1]},
        {"input_ids": [3, 6, 2], "completion_mask": [1, 1, 1]},
        {"input_ids": [4, 3, 6, 5, 2], "completion_mask": [0, 0, 1, 1, 1]},
        {"input_ids": [6, 5, 2], "completion_mask": [1, 1, 1]},
    ]
    audit = BatchMaskAudit(features, ["qa", "entity_document", "qa", "engine_document"])
    update = FirstStepAudit()
    trainer_class, callback_class = make_training_classes()
    original = DataCollatorForLanguageModeling(
        pad_token_id=0, completion_only_loss=True
    )

    def collator(rows):
        batch = original(rows)
        if corrupt:
            batch["labels"][:, 0] = 0
        return batch

    training_kwargs: dict[str, Any] = {
        "output_dir": str(output),
        "max_steps": 2,
        "per_device_train_batch_size": 2 if not ddp else 1,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1e-3,
        "lr_scheduler_type": "constant",
        "bf16": False,
        "fp16": False,
        "use_cpu": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "ddp_find_unused_parameters": False,
        "max_length": None,
        "packing": False,
        "padding_free": False,
        "completion_only_loss": True,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "report_to": "none",
        "save_strategy": "no",
        "logging_steps": 1,
        "dataloader_pin_memory": False,
        "disable_tqdm": True,
        "seed": 42,
    }
    training_kwargs.update(args_overrides or {})
    validation_masks = (
        None
        if validation_features is None
        else BatchMaskAudit(validation_features, ["qa"] * len(validation_features))
    )
    trainer = trainer_class(
        model=model,
        args=SFTConfig(**training_kwargs),
        train_dataset=Dataset.from_list(features),
        eval_dataset=None
        if validation_features is None
        else Dataset.from_list(validation_features),
        processing_class=tokenizer,
        data_collator=collator,
        peft_config=LoraConfig(
            r=2, lora_alpha=4, target_modules="all-linear", task_type="CAUSAL_LM"
        )
        if mode == "lora"
        else None,
        optimizer_cls_and_kwargs=(
            torch.optim.AdamW,
            {"lr": 1e-3, "fused": True, "foreach": False},
        ),
        mask_audit=audit,
        validation_mask_audit=validation_masks,
        callbacks=[callback_class(update, audit)],
    )
    return trainer, audit, update


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_cpu_real_trl_peft_training_first_step_and_every_batch(
    tmp_path, mode, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    trainer, masks, update = build_cpu_trainer(tmp_path, mode)
    trainer.train()
    assert update.result is not None
    assert update.result["passed"]
    assert update.result["optimizer_step"] == 1
    assert update.result["actual_dataloader"]["rows_checked"] == 4
    assert masks.report()["rows_checked"] == 8
    assert masks.report()["sample_types"] == {
        "qa": 4,
        "entity_document": 2,
        "engine_document": 2,
    }
    assert masks.report()["padding_tokens_masked"] > 0
    timing = trainer.training_timing
    groups = timing["by_sample_type"]
    assert sum(group["rows"] for group in groups.values()) == 8
    assert sum(group["input_tokens"] for group in groups.values()) == 30
    assert sum(group["microbatches"] for group in groups.values()) == 4
    assert all(group["forward_backward_seconds"] > 0 for group in groups.values())
    assert timing["mask_audit_seconds"] > 0
    assert "completion_mask" in trainer._signature_columns
    trainer.save_model(str(tmp_path / "final"))
    assert (
        tmp_path
        / "final"
        / ("adapter_config.json" if mode == "lora" else "config.json")
    ).exists()


def test_actual_dataloader_corruption_fails_before_optimizer(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    trainer, _, update = build_cpu_trainer(tmp_path, "full", corrupt=True)
    with pytest.raises(ValueError, match="loss mask"):
        trainer.train()
    assert update.result is None


def test_cpu_torchrun_two_rank_ddp_first_step_and_masks(tmp_path):
    pytest.importorskip("trl")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(Path(__file__).resolve()),
            "--ddp-worker",
            str(tmp_path),
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONPATH": str(ROOT),
        },
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for rank in (0, 1):
        report = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert report["step"]["passed"]
        assert report["masks"]["rows_checked"] == 4
        assert report["gradient_as_bucket_view"] is True
        groups = report["training_timing"]["by_sample_type"]
        assert "mixed" not in groups  # batch=1 时按真实类型直接计时。
        assert sum(group["rows"] for group in groups.values()) == 4
        assert sum(group["microbatches"] for group in groups.values()) == 4


@pytest.mark.parametrize("world_size", [1, 2, 3])
def test_sample_type_timing_and_shared_overhead(world_size):
    groups = {
        "qa": {
            "forward_backward_seconds": 2.0,
            "rows": 10,
            "input_tokens": 100,
            "supervised_tokens": 40,
            "causal_loss_tokens": 40,
            "microbatches": 10,
            "sample_type_rows": {"qa": 10},
        },
        "engine_document": {
            "forward_backward_seconds": 6.0,
            "rows": 1,
            "input_tokens": 5000,
            "supervised_tokens": 5000,
            "causal_loss_tokens": 4999,
            "microbatches": 1,
            "sample_type_rows": {"engine_document": 1},
        },
    }
    ranks = [
        {
            "training_seconds": 12.0,
            "training_timing": {
                "by_sample_type": groups,
                "mask_audit_seconds": 0.5,
            },
        }
        for _ in range(world_size)
    ]
    report = summarize_training_timing(ranks)
    qa, engine = (report["by_sample_type"][kind] for kind in ("qa", "engine_document"))
    assert report["forward_backward_seconds"] == 8.0
    assert report["other_training_seconds"] == 4.0
    assert report["mask_audit_rank_seconds"] == 0.5 * world_size
    assert qa["forward_backward_seconds"] == 2.0
    assert qa["forward_backward_rank_seconds"] == 2.0 * world_size
    assert qa["rows"] == 10 * world_size
    assert qa["training_seconds_with_shared_overhead"] == 3.0
    assert engine["training_seconds_with_shared_overhead"] == 9.0
    assert (
        sum(
            group["training_seconds_with_shared_overhead"]
            for group in report["by_sample_type"].values()
        )
        == report["training_seconds"]
    )


def test_stability_config_defaults_overrides_and_validation_interval():
    base = ["--data-dir", "unused", "--dataset-config", "qa_only", "--output", "unused"]
    config = load_config(parse_args(base))
    assert (
        config["lr_scheduler_type"],
        config["warmup_ratio"],
        config["max_grad_norm"],
    ) == ("constant", 0.0, 1.0)
    args = parse_args(
        base
        + [
            "--lr-scheduler-type",
            "cosine",
            "--warmup-ratio",
            ".05",
            "--validation-file",
            "qa_validation.jsonl",
            "--validation-every-steps",
            "500",
            "--checkpoint-every-steps",
            "500",
        ]
    )
    config = load_config(args)
    assert config["lr_scheduler_type"] == "cosine" and config["warmup_ratio"] == 0.05
    assert args.validation_every_steps == args.checkpoint_every_steps == 500
    for ratio in ("nan", "inf", "-.1", "1.1"):
        with pytest.raises(ValueError, match="warmup_ratio"):
            load_config(parse_args(base + ["--warmup-ratio", ratio]))
    with pytest.raises(ValueError, match="validation-every-steps"):
        load_config(parse_args(base + ["--validation-every-steps", "0"]))


@pytest.mark.parametrize("mode", ["lora", "full"])
@pytest.mark.parametrize("scheduler", ["cosine", "linear", "constant_with_warmup"])
def test_native_warmup_audits_actual_pre_step_lr(
    tmp_path, monkeypatch, mode, scheduler
):
    from transformers import TrainerCallback

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    trainer, masks, update = build_cpu_trainer(
        tmp_path,
        mode,
        args_overrides={
            "max_steps": 4,
            "lr_scheduler_type": scheduler,
            "warmup_ratio": 0.5,
        },
    )
    pre_rates, next_rates = [], []

    class Rates(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
            assert optimizer is not None
            pre_rates.append(float(optimizer.param_groups[0]["lr"]))

        def on_step_end(self, args, state, control, optimizer=None, **kwargs):
            assert optimizer is not None
            next_rates.append(float(optimizer.param_groups[0]["lr"]))

    trainer.add_callback(Rates())
    trainer.train()
    assert pre_rates[0] == 0 and next_rates[0] > 0
    assert update.result is not None
    assert update.result["optimizer_step"] == 2
    assert update.result["zero_lr_steps_skipped"] == 1
    assert update.result["pre_step_learning_rates"][0] == pre_rates[1] > 0
    assert update.result["changed_elements"] > 0
    assert (
        trainer.gradient_batches_checked == masks.report()["microbatches_checked"] == 8
    )


def test_zero_lr_defers_but_nonzero_lr_still_requires_real_update():
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2, bias=False)
    model(torch.ones(1, 2)).sum().backward()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0)
    audit = FirstStepAudit()
    _, callback_class = make_training_classes()
    masks = SimpleNamespace(counts={"rows_checked": 1})
    callback = callback_class(audit, masks)
    callback.on_pre_optimizer_step(
        None, SimpleNamespace(global_step=0), None, model=model, optimizer=optimizer
    )
    optimizer.step()
    callback.on_optimizer_step(None, SimpleNamespace(global_step=0), None)
    assert not audit.snapshots and audit.result is None
    optimizer.param_groups[0]["lr"] = 0.001
    callback.on_pre_optimizer_step(
        None, SimpleNamespace(global_step=1), None, model=model, optimizer=optimizer
    )
    with pytest.raises(ValueError, match="没有实际更新"):
        callback.on_optimizer_step(None, SimpleNamespace(global_step=1), None)


def test_warmup_zero_lr_does_not_skip_gradient_checks(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    trainer, _, update = build_cpu_trainer(
        tmp_path,
        "full",
        args_overrides={"lr_scheduler_type": "cosine", "warmup_ratio": 0.5},
    )
    parameter = next(
        parameter for parameter in trainer.model.parameters() if parameter.requires_grad
    )
    parameter.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
    with pytest.raises(ValueError, match="梯度非有限"):
        trainer.train()
    assert update.result is None


def test_validation_jsonl_reuses_qa_masks_eos_and_strict_length(tmp_path):
    from tokenizers.pre_tokenizers import Whitespace

    trainer, _, _ = build_cpu_trainer(tmp_path / "trainer", "full")
    tokenizer = trainer.processing_class
    tokenizer.backend_tokenizer.pre_tokenizer = Whitespace()
    tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% if message['role'] == 'assistant' %}{{ eos_token }} {% endif %}{% endfor %}"
    row = {
        "id": "validation/1",
        "sample_type": "qa",
        "loss_mode": "completion_only",
        "metadata": {"template_split": "train", "game_version": "v0.111.0"},
        "prompt": [
            {"role": "system", "content": "a"},
            {"role": "user", "content": "b"},
        ],
        "completion": [{"role": "assistant", "content": "c"}],
    }
    path = tmp_path / "validation.jsonl"
    path.write_text(json.dumps(row) + "\n")
    features, report = prepare_validation_features(path, tokenizer, 32)
    assert features == [{"input_ids": [3, 4, 5, 2], "completion_mask": [0, 0, 1, 1]}]
    assert report["rows"] == 1 and report["supervised_tokens"] == 2
    assert len(report["sha256"]) == 64 and report["truncated_rows"] == 0
    with pytest.raises(ValueError, match="超过上限"):
        prepare_validation_features(path, tokenizer, 3)
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    )
    with pytest.raises(ValueError, match="EOS"):
        prepare_validation_features(path, tokenizer, 32)
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    # 恢复模板后检查重复ID，而不是因第一行缺EOS提前退出。
    tokenizer.chat_template += (
        "{% if not add_generation_prompt %}{{ eos_token }}{% endif %}"
    )
    with pytest.raises(ValueError, match="重复validation id"):
        prepare_validation_features(path, tokenizer, 32)
    path.write_text("")
    with pytest.raises(ValueError, match="没有样本"):
        prepare_validation_features(path, tokenizer, 32)


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_native_500_step_qa_eval_and_ready_snapshot_are_separate_from_training(
    tmp_path, monkeypatch, mode
):
    import math

    from train.sft.knowledge_snapshots import make_snapshot_callback

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    validation = [
        {"input_ids": [3, 5, 6, 2], "completion_mask": [0, 0, 1, 1]},
        {"input_ids": [4, 6, 2], "completion_mask": [0, 1, 1]},
    ]
    trainer, masks, update = build_cpu_trainer(
        tmp_path,
        mode,
        args_overrides={
            "max_steps": 501,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.05,
            "eval_strategy": "steps",
            "eval_steps": 500,
            "per_device_eval_batch_size": 1,
            "prediction_loss_only": True,
            "save_strategy": "steps",
            "save_steps": 500,
            "save_only_model": True,
        },
        validation_features=validation,
    )
    trainer.add_callback(make_snapshot_callback())
    trainer.train()
    points = [item for item in trainer.state.log_history if "eval_loss" in item]
    assert len(points) == 1 and points[0]["step"] == 500
    assert math.isfinite(points[0]["eval_loss"]) and points[0]["eval_loss"] > 0
    assert update.result is not None
    assert update.result["optimizer_step"] == 2
    before = masks.report()
    assert before["rows_checked"] == 501 * 4
    assert trainer.gradient_batches_checked == before["microbatches_checked"] == 501 * 2
    assert trainer._total_train_tokens == before["input_tokens"]
    assert trainer.validation_mask_audit.report()["rows_checked"] == 2
    assert trainer.validation_seconds > 0
    checkpoint = tmp_path / "checkpoint-500"
    ready = json.loads((checkpoint / "snapshot-ready.json").read_text())
    assert ready["global_step"] == 500 and not ready["optimizer_saved"]
    assert not (checkpoint / "optimizer.pt").exists()
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert any(
        point.get("step") == 500 and "eval_loss" in point
        for point in state["log_history"]
    )
    prediction = trainer.predict(trainer.eval_dataset)
    assert prediction.predictions is None and prediction.label_ids is None
    assert math.isfinite(prediction.metrics["test_loss"])
    assert masks.report() == before


if __name__ == "__main__" and "--ddp-worker" in sys.argv:
    directory = Path(sys.argv[-1])
    trainer, masks, update = build_cpu_trainer(directory / "trainer", "full", ddp=True)
    trainer.train()
    rank = trainer.accelerator.process_index
    (directory / f"rank{rank}.json").write_text(
        json.dumps(
            {
                "step": update.result,
                "masks": masks.report(),
                "training_timing": trainer.training_timing,
                "gradient_as_bucket_view": trainer.accelerator.ddp_handler.gradient_as_bucket_view,
            }
        )
    )
    trainer.accelerator.wait_for_everyone()
