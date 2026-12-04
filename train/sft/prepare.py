"""离线数据质检、官方聊天模板分词及 TRL completion-only loss 掩码验收。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from train.sft.data import validate_dataset

ROOT = Path(__file__).resolve().parents[2]


def repository_path(value: str | Path) -> Path:
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("数据、模型、缓存和产物须放在仓库内")
    return path


def configure_cache() -> None:
    # 必须在导入 HF/torch 之前设置；不依赖 home 下的默认缓存。
    for key, relative in {
        "HF_HOME": "models/.sft-hf-home",
        "HF_DATASETS_CACHE": "models/.sft-hf-home/datasets",
        "XDG_CACHE_HOME": "models/.sft-cache",
        "TORCH_HOME": "models/.sft-cache/torch",
        "TRITON_CACHE_DIR": "models/.sft-cache/triton",
    }.items():
        os.environ[key] = str(ROOT / relative)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def tokenize_row(
    row: dict[str, Any], tokenizer: Any, max_length: int
) -> dict[str, Any]:
    prompt = tokenizer.apply_chat_template(
        row["prompt"], tokenize=False, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(
        row["prompt"] + row["completion"], tokenize=False, add_generation_prompt=False
    )
    if not full.startswith(prompt):
        raise ValueError("聊天模板的prompt并非完整对话前缀")
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("分词边界不一致；拒绝猜测loss边界")
    if len(ids) > max_length:
        raise ValueError(f"样本{len(ids)} token超过上限{max_length}；禁止截断答案")
    if len(ids) <= len(prompt_ids):
        raise ValueError("completion没有有效token")
    answer_ids = ids[len(prompt_ids) :]
    answer_text = tokenizer.decode(answer_ids, skip_special_tokens=False)
    if (
        row["completion"][0]["content"] not in answer_text
        or tokenizer.eos_token_id not in answer_ids
    ):
        raise ValueError("答案或EOS未完整保留")
    return {
        "input_ids": ids,
        "completion_mask": [0] * len(prompt_ids) + [1] * len(answer_ids),
    }


def audit_collator(features: list[dict[str, Any]], collator: Any) -> dict[str, int]:
    """直接检查 TRL 实际 collator 输出，不使用另写的loss或collator。"""
    prompt_tokens = completion_tokens = padding_tokens = 0
    # 每次一对含不同长度样本，覆盖真实padding及mask。
    for start in range(0, len(features), 2):
        chunk = features[start : start + 2]
        batch = collator(chunk)
        for index, feature in enumerate(chunk):
            labels = batch["labels"][index].tolist()
            ids, mask = feature["input_ids"], feature["completion_mask"]
            expected = [
                token if keep else -100 for token, keep in zip(ids, mask, strict=True)
            ]
            if labels[: len(ids)] != expected or any(
                x != -100 for x in labels[len(ids) :]
            ):
                raise ValueError("TRL loss掩码验收失败")
            prompt_tokens += mask.count(0)
            completion_tokens += mask.count(1)
            padding_tokens += len(labels) - len(ids)
    return {
        "prompt_tokens_masked": prompt_tokens,
        "completion_tokens_supervised": completion_tokens,
        "padding_tokens_masked": padding_tokens,
        "prompt_tokens_in_loss": 0,
        "truncated_rows": 0,
        "rows_checked": len(features),
    }


def audit_trainer_dataloader(trainer: Any) -> dict[str, Any]:
    """只取真实HF Trainer首批，覆盖remove_unused_columns后的实际labels。"""
    batch = next(iter(trainer.get_train_dataloader()))
    columns = trainer._signature_columns
    if not columns or "completion_mask" not in columns:
        raise ValueError("HF Trainer列裁剪没有保留completion_mask")
    source = list(trainer.train_dataset)
    rows = []
    for ids, labels, attention in zip(
        batch["input_ids"].tolist(),
        batch["labels"].tolist(),
        batch["attention_mask"].tolist(),
        strict=True,
    ):
        length = sum(attention)
        feature = next(
            (feature for feature in source if feature["input_ids"] == ids[:length]),
            None,
        )
        if feature is None:
            raise ValueError("实际训练批次无法匹配落盘样本")
        expected = [
            token if keep else -100
            for token, keep in zip(
                feature["input_ids"], feature["completion_mask"], strict=True
            )
        ]
        if labels[:length] != expected or any(
            label != -100 for label in labels[length:]
        ):
            raise ValueError("实际HF Trainer批次loss掩码错误")
        rows.append(
            {
                "tokens": length,
                "prompt_tokens_in_loss": 0,
                "supervised_tokens": sum(feature["completion_mask"]),
                "answer_intact": True,
            }
        )
    return {
        "rows_checked": len(rows),
        "signature_columns": columns,
        "completion_mask_survives_column_removal": True,
        "rows": rows,
    }


def prepare(
    data: Path, model: Path, max_length: int = 8192
) -> tuple[Any, Any, dict[str, Any]]:
    configure_cache()
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    raw, report = validate_dataset(data)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tokenizer.padding_side = "right"
    collator = DataCollatorForLanguageModeling(
        pad_token_id=tokenizer.pad_token_id, completion_only_loss=True
    )
    datasets = {}
    for split, rows in raw.items():
        features = [tokenize_row(row, tokenizer, max_length) for row in rows]
        lengths = sorted(len(feature["input_ids"]) for feature in features)
        report[split]["tokens"] = {
            "min": min(lengths),
            "median": lengths[len(lengths) // 2],
            "p95": lengths[min(len(lengths) - 1, int(len(lengths) * 0.95))],
            "max": max(lengths),
            "total": sum(lengths),
        }
        report[split]["loss_mask"] = audit_collator(features, collator)
        datasets[split] = Dataset.from_list(features)
    report["tokenizer"] = str(model.relative_to(ROOT))
    report["max_length_guard"] = max_length
    report["trainer_truncation"] = False
    return tokenizer, datasets, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sft/teacher-engineering-v4")
    parser.add_argument("--model", default="models/Qwen3-4B-Instruct-2507")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--output", default="data/sft/teacher-engineering-v4/prepared")
    args = parser.parse_args()
    _, datasets, report = prepare(
        repository_path(args.data), repository_path(args.model), args.max_length
    )
    output = repository_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for split, dataset in datasets.items():
        dataset.to_json(str(output / f"{split}.tokens.jsonl"), force_ascii=False)
    (output / "quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
