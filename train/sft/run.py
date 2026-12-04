"""TRL/PEFT普通离线LoRA入口；仅消费落盘文本，默认使用3步冒烟配置。"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import sys

from train.sft.prepare import (
    ROOT,
    audit_collator,
    audit_trainer_dataloader,
    configure_cache,
    prepare,
    repository_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="train/sft/smoke.json")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--check-dataloader-only",
        action="store_true",
        help="加载已保存adapter，只验收真实首批labels，不进行任何训练",
    )
    args = parser.parse_args()
    config = json.loads(repository_path(args.config).read_text())
    steps = config["max_steps"] if args.max_steps is None else args.max_steps
    if type(steps) is not int or steps <= 0:
        raise ValueError("max_steps必须为正整数")
    configure_cache()
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, set_seed
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import SFTTrainer

    set_seed(config["seed"])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("请通过CUDA_VISIBLE_DEVICES显式指定一张空闲GPU")
    output = repository_path(config["output"])
    if output.exists() and any(output.iterdir()) and not args.check_dataloader_only:
        raise ValueError("产物目录非空；请改配置中的output，避免覆盖")
    model_path = repository_path(config["model"])
    tokenizer, datasets, quality = prepare(
        repository_path(config["data"]), model_path, config["max_length_guard"]
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if args.check_dataloader_only:
        model = PeftModel.from_pretrained(
            model, str(output), is_trainable=True, local_files_only=True
        )
    training_args = SFTConfig(
        output_dir=str(output),
        max_steps=steps,
        learning_rate=config["learning_rate"],
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        fp16=False,
        optim="adamw_torch",
        lr_scheduler_type="constant",
        logging_steps=1,
        logging_nan_inf_filter=False,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        seed=config["seed"],
        data_seed=config["seed"],
        max_length=None,
        packing=False,
        completion_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        eos_token="<|im_end|>",
        dataloader_num_workers=0,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        peft_config=None
        if args.check_dataloader_only
        else LoraConfig(
            r=config["lora_r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    if (
        trainer.train_dataset is not datasets["train"]
        or trainer.eval_dataset is not datasets["validation"]
    ):
        raise ValueError("skip_prepare_dataset后Trainer意外改变了输入数据集")
    actual_mask_report = {
        split: audit_collator(list(datasets[split]), trainer.data_collator)
        for split in ("train", "validation")
    }
    dataloader_report = audit_trainer_dataloader(trainer)
    if args.check_dataloader_only:
        report = {
            "optimizer_steps": 0,
            "saved_adapter_loaded": True,
            "actual_dataloader": dataloader_report,
        }
        (output / "dataloader-check.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if any(
        name.split(".")[0] in {"sim", "sts2_rs", "eval", "datagen"}
        for name in sys.modules
    ):
        raise ValueError("离线SFT进程意外导入了模拟器或harness")
    trainer_model = trainer.model
    if trainer_model is None:
        raise ValueError("Trainer未持有模型")
    trainable = {
        name: param
        for name, param in trainer_model.named_parameters()
        if param.requires_grad
    }
    if not trainable or any("lora_" not in name for name in trainable):
        raise ValueError("可训练参数必须全部属于LoRA")
    before = {name: param.detach().cpu().clone() for name, param in trainable.items()}
    metrics = trainer.train().metrics
    losses = [item["loss"] for item in trainer.state.log_history if "loss" in item]
    if len(losses) != steps or not all(math.isfinite(loss) for loss in losses):
        raise ValueError("训练loss数量不符或出现非有限值")
    deltas = {
        name: float((param.detach().cpu() - before[name]).abs().max())
        for name, param in trainable.items()
    }
    if not all(math.isfinite(value) for value in deltas.values()) or not any(
        deltas.values()
    ):
        raise ValueError("LoRA参数没有实际更新或含非有限值")
    # 独立验证集仅做离线teacher-forcing loss；不调用游戏，不报告游戏能力。
    evaluation = trainer.evaluate()
    if not math.isfinite(evaluation["eval_loss"]):
        raise ValueError("验证loss非有限值")
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    saved = load_file(str(output / "adapter_model.safetensors"))
    state = get_peft_model_state_dict(trainer.model)
    if set(saved) != set(state) or any(
        not torch.equal(saved[name], state[name].cpu()) for name in saved
    ):
        raise ValueError("落盘adapter与实际更新参数不一致")
    report = {
        "kind": "离线LoRA工程冒烟，不代表游戏能力",
        "max_steps": steps,
        "losses": losses,
        "training": metrics,
        "validation": evaluation,
        "trainable_parameters": sum(param.numel() for param in trainable.values()),
        "trainable_tensors": len(trainable),
        "changed_tensors": sum(value > 0 for value in deltas.values()),
        "max_parameter_delta": max(deltas.values()),
        "adapter_saved_exact_match": True,
        "simulator_or_harness_imported": any(
            name.split(".")[0] in {"sim", "sts2_rs", "eval", "datagen"}
            for name in sys.modules
        ),
        "actual_trainer_collator": actual_mask_report,
        "actual_dataloader": dataloader_report,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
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
        "quality": quality,
        "config": config,
        "output": str(output.relative_to(ROOT)),
    }
    (output / "smoke-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
