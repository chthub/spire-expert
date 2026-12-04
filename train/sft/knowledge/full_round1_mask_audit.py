"""只读R1冻结qa_entity_code，CPU重建五个真实TRL collator批次，不加载模型权重。"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, cast

ROOT = release_path('FULL_ROUND1_MASK_AUDIT_OUTPUTS_SFT_KNOWLEDGE_FULL_R1_20261116', 'outputs/sft/knowledge-full-r1-20261116')
DATA = ROOT / "input"
OUTPUT = ROOT / "stability/mask_audit"
MODEL = release_path('FULL_ROUND1_MASK_AUDIT_MODELS_QWEN3_4B_INSTRUCT_2507', 'models/Qwen3-4B-Instruct-2507')
CODE = (
    "train/sft/knowledge_data.py",
    "train/sft/prepare.py",
    "train/sft/knowledge_train.py",
)
Record = dict[str, Any]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def cpu_runtime(model: Path) -> tuple[Any, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoTokenizer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not isinstance(tokenizer.pad_token_id, int):
        raise TypeError("tokenizer缺少有效padding token")
    collator = DataCollatorForLanguageModeling(
        pad_token_id=tokenizer.pad_token_id,
        completion_only_loss=True,
        padding_free=False,
    )
    return tokenizer, collator


def selections(rows: list[Record], features: list[Record]) -> list[Record]:
    qa = [index for index, row in enumerate(rows) if row["sample_type"] == "qa"]
    docs = [
        index
        for index, row in enumerate(rows)
        if row["sample_type"] == "entity_document"
    ]
    natural = [
        index
        for index in qa
        if rows[index]["metadata"].get("answer_format") == "natural"
    ][:4]
    structured = [
        next(
            index for index in qa if rows[index]["metadata"].get("answer_format") == fmt
        )
        for fmt in ("number", "choice", "boolean", "json")
    ]
    structured[-1] = next(
        (
            index
            for index in qa
            if rows[index]["metadata"].get("answer_format") == "json"
            and type(rows[index]["metadata"].get("answer_value")) is bool
        ),
        structured[-1],
    )
    ordered = sorted(
        docs, key=lambda index: (len(features[index]["input_ids"]), rows[index]["id"])
    )
    documents = [
        ordered[index]
        for index in (0, len(ordered) // 4, len(ordered) // 2, len(ordered) - 1)
    ]
    mixed = [natural[0], documents[-1], structured[-1], documents[0]]
    cases = [
        ("01_纯QA_自然文本", natural),
        ("02_纯QA_短格式", structured),
        ("03_纯实体源码", documents),
        ("04_混合_QA首行", mixed),
        ("05_混合_源码首行", [mixed[1], mixed[0], mixed[3], mixed[2]]),
    ]
    if any(len(indices) != 4 or len(set(indices)) != 4 for _, indices in cases):
        raise ValueError("五个审计batch必须各含4个不同的实际冻结样本")
    return [{"name": name, "indices": indices} for name, indices in cases]


def ranges(positions: list[int]) -> list[tuple[int, int]]:
    result = []
    for position in positions:
        if result and result[-1][1] == position:
            result[-1] = (result[-1][0], position + 1)
        else:
            result.append((position, position + 1))
    return result


def decode(tokenizer: Any, ids: list[int]) -> str:
    return tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def row_audit(row: Record, feature: Record, actual: Record, tokenizer: Any) -> Record:
    ids, attention, labels = (
        actual[key] for key in ("input_ids", "attention_mask", "labels")
    )
    length = len(feature["input_ids"])
    active = ids[:length]
    positions = [index for index, label in enumerate(labels) if label != -100]
    spans = [
        {
            "start": start,
            "end_exclusive": end,
            "input_ids": ids[start:end],
            "decoded": decode(tokenizer, ids[start:end]),
        }
        for start, end in ranges(positions)
    ]
    prompt_length = feature["completion_mask"].count(0)
    qa = row["sample_type"] == "qa"
    expected = (
        tokenizer.apply_chat_template(
            row["prompt"] + row["completion"],
            tokenize=False,
            add_generation_prompt=False,
        )
        if qa
        else row["text"] + tokenizer.eos_token
    )
    decoded = decode(tokenizer, active)
    eos = [
        {
            "position": index,
            "label": labels[index],
            "attention": attention[index],
            "supervised": labels[index] != -100,
            "causal_target": index > 0 and labels[index] != -100,
        }
        for index, token in enumerate(ids)
        if token == tokenizer.eos_token_id
    ]
    role_starts = []
    marker = tokenizer.convert_tokens_to_ids("<|im_start|>")
    for index, token in enumerate(active):
        if token != marker:
            continue
        end = index + 1
        while end < length and "\n" not in decode(tokenizer, active[index:end]):
            end += 1
        role_starts.append(
            {
                "position": index,
                "end_exclusive": end,
                "header": decode(tokenizer, active[index:end]),
                "any_header_supervised": any(
                    label != -100 for label in labels[index:end]
                ),
            }
        )
    errors = []
    expected_labels = [
        token if keep else -100
        for token, keep in zip(active, feature["completion_mask"], strict=True)
    ] + [-100] * (len(ids) - length)
    checks = {
        "ids_unchanged": active == feature["input_ids"],
        "right_padding_attention": attention
        == [1] * length + [0] * (len(ids) - length),
        "padding_ids_correct": all(
            token == tokenizer.pad_token_id for token in ids[length:]
        ),
        "labels_match_feature_mask": labels == expected_labels,
        "decoded_matches_complete_input": decoded == expected,
        "one_contiguous_supervised_span": len(spans) == 1,
        "qa_prompt_masked": all(label == -100 for label in labels[:prompt_length]),
        "eos_present_supervised": any(
            item["supervised"] and item["attention"] for item in eos
        ),
        "role_headers_masked": all(
            not item["any_header_supervised"] for item in role_starts
        )
        if qa
        else not role_starts,
    }
    if qa:
        checks["completion_text_preserved"] = (
            spans[0]["decoded"]
            == row["completion"][0]["content"] + tokenizer.eos_token + "\n"
            if spans
            else False
        )
        checks["qa_role_sequence"] = [item["header"] for item in role_starts] == [
            f"<|im_start|>{role}\n" for role in ("system", "user", "assistant")
        ]
        checks["qa_only_final_eos_supervised"] = len(eos) == 3 and [
            item["supervised"] for item in eos
        ] == [False, False, True]
    else:
        checks["document_entire_text_supervised"] = all(
            label == token for label, token in zip(labels[:length], active, strict=True)
        )
        checks["document_appended_eos_last"] = bool(
            active
            and active[-1] == tokenizer.eos_token_id
            and labels[length - 1] == tokenizer.eos_token_id
        )
    errors.extend(key for key, value in checks.items() if not value)
    return {
        "id": row["id"],
        "sample_type": row["sample_type"],
        "source_row": row,
        "feature": feature,
        **actual,
        "active_length": length,
        "padding_tokens": len(ids) - length,
        "prompt_length": prompt_length,
        "decoded_active_input": decoded,
        "decoded_padded_input": decode(tokenizer, ids),
        "expected_complete_input": expected,
        "supervised_spans": spans,
        "decoded_causal_supervised_targets": decode(
            tokenizer, [ids[index] for index in positions if index > 0]
        ),
        "stored_supervised_tokens": len(positions),
        "causal_supervised_tokens": sum(index > 0 for index in positions),
        "first_token_label": labels[0],
        "first_token_is_causal_target": False,
        "role_starts": role_starts,
        "eos": eos,
        "checks": checks,
        "errors": errors,
        "source_replacement_chars": expected.count("\ufffd"),
        "decoded_replacement_chars": decoded.count("\ufffd"),
        "start_format": "chat_system_user_assistant"
        if qa
        else "raw_document_no_chat_roles",
    }


def print_batch(directory: Path, batch: Record, tokenizer: Any) -> None:
    save(directory / f"{batch['name']}.json", batch)
    text = [
        f"# {batch['name']}",
        f"真实collator shape={batch['shape']}；packing=False，padding_free=False。索引均为0基，end_exclusive不含末位。",
    ]
    table = [
        "row\tposition\tinput_id\tattention\tlabel\tcausal_supervised\ttoken_repr_json\tsingle_token_decoded_json"
    ]
    for row_index, row in enumerate(batch["rows"]):
        text += [
            f"\n## row {row_index}: {row['id']}",
            "完整原始训练正文/消息：\n```json\n"
            + json.dumps(
                {
                    key: row["source_row"][key]
                    for key in ("text", "prompt", "completion")
                    if key in row["source_row"]
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n```",
            "完整input_ids/attention_mask/labels：\n```json\n"
            + json.dumps(
                {key: row[key] for key in ("input_ids", "attention_mask", "labels")},
                ensure_ascii=False,
            )
            + "\n```",
            "完整active输入（保留特殊token）：\n```text\n"
            + row["decoded_active_input"]
            + "\n```",
            "实际监督片段：\n```json\n"
            + json.dumps(row["supervised_spans"], ensure_ascii=False, indent=2)
            + "\n```",
            "EOS与role头监督状态：\n```json\n"
            + json.dumps(
                {
                    key: row[key]
                    for key in (
                        "active_length",
                        "padding_tokens",
                        "stored_supervised_tokens",
                        "causal_supervised_tokens",
                        "role_starts",
                        "eos",
                        "checks",
                        "errors",
                    )
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n```",
        ]
        for position, (token, attention, label) in enumerate(
            zip(row["input_ids"], row["attention_mask"], row["labels"], strict=True)
        ):
            values = [
                row_index,
                position,
                token,
                attention,
                label,
                int(position > 0 and label != -100),
                json.dumps(tokenizer.convert_ids_to_tokens(token), ensure_ascii=False),
                json.dumps(decode(tokenizer, [token]), ensure_ascii=False),
            ]
            table.append("\t".join(str(value) for value in values))
    (directory / f"{batch['name']}.md").write_text("\n\n".join(text) + "\n")
    (directory / f"{batch['name']}.tokens.tsv").write_text("\n".join(table) + "\n")


def audit(
    data: Path = DATA,
    output: Path = OUTPUT,
    model: Path = MODEL,
    max_length: int = 8192,
) -> Record:
    if any("full_v1" in str(path.resolve()) for path in (data, output, model)):
        raise ValueError("本轮不读取full_v1")
    if output.resolve().is_relative_to(
        data.resolve()
    ) or output.resolve().is_relative_to(model.resolve()):
        raise ValueError("禁止写入冻结数据或模型")
    from train.sft.knowledge_data import BatchMaskAudit, load_rows, tokenize_row

    snapshots = {name: Path(name).read_bytes() for name in CODE}
    tokenizer, collator = cpu_runtime(model)
    rows, source_report = load_rows(data, "qa_entity_code")
    frozen = json.loads((data / "freeze_manifest.json").read_text())
    for entry in source_report["sources"]:
        if entry["sha256"] != frozen["files"][entry["file"]]["sha256"]:
            raise ValueError("输入文件与原R1冻结SHA不同")
    features = []
    totals: dict[str, Counter[str]] = {}
    marker_counts: dict[str, Counter[str]] = {}
    for row in rows:
        feature = tokenize_row(row, tokenizer, max_length)
        features.append(feature)
        totals.setdefault(row["sample_type"], Counter()).update(
            rows=1,
            input_tokens=len(feature["input_ids"]),
            stored_supervised_tokens=sum(feature["completion_mask"]),
            causal_supervised_tokens=sum(feature["completion_mask"][1:]),
        )
        marker_counts.setdefault(row["sample_type"], Counter()).update(
            eos_tokens=feature["input_ids"].count(tokenizer.eos_token_id),
            im_start_tokens=feature["input_ids"].count(
                tokenizer.convert_tokens_to_ids("<|im_start|>")
            ),
        )
    from datasets import Dataset
    from torch.utils.data import DataLoader

    mask_check = BatchMaskAudit(features, [row["sample_type"] for row in rows])
    batches = []
    output.mkdir(parents=True, exist_ok=True)
    for selection in selections(rows, features):
        indices = selection["indices"]
        dataset = Dataset.from_list([features[index] for index in indices])
        loader = DataLoader(
            cast(Any, dataset),
            batch_size=4,
            shuffle=False,
            num_workers=0,
            collate_fn=collator,
        )
        actual = next(iter(loader))
        if any(tensor.device.type != "cpu" for tensor in actual.values()):
            raise ValueError("仅允许CPU tensor")
        # 使用训练入口原有逐项检查器，不另写collator或loss。
        mask_check.check(actual)
        columns = {
            key: actual[key].tolist()
            for key in ("input_ids", "attention_mask", "labels")
        }
        batch_rows = [
            row_audit(
                rows[index],
                features[index],
                {key: values[position] for key, values in columns.items()},
                tokenizer,
            )
            for position, index in enumerate(indices)
        ]
        batch = {
            "name": selection["name"],
            "selection": "冻结样本组成的定向CPU重放；不冒充历史随机dataloader批次",
            "shape": list(actual["input_ids"].shape),
            "source_indices": indices,
            "feature_keys": list(features[indices[0]]),
            "rows": batch_rows,
        }
        print_batch(output, batch, tokenizer)
        batches.append(batch)
    cls_path = Path(inspect.getfile(type(collator)))
    from trl.trainer.sft_trainer import SFTTrainer

    mask_report = mask_check.report()
    mask_report["checker_original_every_training_batch_checked"] = mask_report.pop(
        "every_training_batch_checked"
    )
    mask_report["every_audit_batch_checked"] = True
    mask_report["historical_training_batches_replayed"] = False
    summary = {
        "dataset_config": "qa_entity_code",
        "model": str(model),
        "max_length": max_length,
        "batch_size": 4,
        "batches": len(batches),
        "rows_checked": sum(len(batch["rows"]) for batch in batches),
        "no_model_weights_loaded": True,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "tensor_device": "cpu",
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "trl", "datasets")
        },
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token": tokenizer.pad_token,
            "pad_token_id": tokenizer.pad_token_id,
            "chat_template": tokenizer.chat_template,
            "files_sha256": {
                name: sha(model / name)
                for name in (
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                )
                if (model / name).exists()
            },
        },
        "collator": {
            "class": f"{type(collator).__module__}.{type(collator).__name__}",
            "path": str(cls_path),
            "source_sha256": sha(cls_path),
            "completion_only_loss": True,
            "padding_free": False,
            "pad_token_id": tokenizer.pad_token_id,
        },
        "source_report": source_report,
        "all_frozen_rows_tokenized": len(features),
        "tokens_by_type": {key: dict(value) for key, value in totals.items()},
        "control_markers_by_type": {
            key: dict(value) for key, value in marker_counts.items()
        },
        "packing": False,
        "truncated_rows": 0,
        "training_BatchMaskAudit": mask_report,
        "sft_signature_columns_source": inspect.getsource(
            SFTTrainer._set_signature_columns_if_needed
        ),
        "source_sha256": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in snapshots.items()
        },
        "source_changed_during_audit": [
            name
            for name, content in snapshots.items()
            if Path(name).read_bytes() != content
        ],
        "errors": [
            {"batch": batch["name"], "id": row["id"], "checks": row["errors"]}
            for batch in batches
            for row in batch["rows"]
            if row["errors"]
        ],
        "batch_summary": [
            {
                "name": batch["name"],
                "shape": batch["shape"],
                "types": dict(Counter(row["sample_type"] for row in batch["rows"])),
                "padding_tokens": sum(row["padding_tokens"] for row in batch["rows"]),
                "ids": [row["id"] for row in batch["rows"]],
            }
            for batch in batches
        ],
        "scope": "CPU实际tokenizer+训练同类collator+Dataset/DataLoader；没有模型forward，没有测量权重或输出退化因果。",
        "audit_script_sha256": sha(Path(__file__)),
    }
    for name, content in snapshots.items():
        (output / (Path(name).stem + ".source.txt")).write_bytes(content)
    save(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    result = audit(args.data, args.output, args.model)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "batches",
                    "rows_checked",
                    "errors",
                    "batch_summary",
                    "tokens_by_type",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    raise SystemExit(bool(result["errors"]))


if __name__ == "__main__":
    main()
