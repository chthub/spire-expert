"""知识 SFT 的离线 schema、分词和真实训练批次掩码检查。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from train.sft.prepare import tokenize_row as tokenize_qa

DATASET_CONFIGS = {
    "qa_only": ("qa.jsonl",),
    "qa_entity_code": ("qa.jsonl", "entity_documents.jsonl"),
    "qa_entity_engine_code": (
        "qa.jsonl",
        "entity_documents.jsonl",
        "engine_documents.jsonl",
    ),
}
FILE_TYPES = {
    "qa.jsonl": "qa",
    "entity_documents.jsonl": "entity_document",
    "engine_documents.jsonl": "engine_document",
}


def validate_row(row: dict[str, Any], expected_type: str | None = None) -> None:
    """只允许训练问答／生产文档；不将元数据或闭卷题送入模型。"""
    kind = row.get("sample_type")
    if kind not in FILE_TYPES.values() or (
        expected_type is not None and kind != expected_type
    ):
        raise ValueError("未知或与文件不符的 sample_type")
    if not isinstance(row.get("id"), str) or not row["id"].strip():
        raise ValueError("训练样本必须有非空 id")
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise TypeError("训练样本缺少 metadata")
    if metadata.get("game_version", "v0.111.0") != "v0.111.0":
        raise ValueError("训练样本版本必须为 v0.111.0")
    if metadata.get("template_split", "train") != "train":
        raise ValueError("禁止将留出题目用于训练")
    if kind == "qa":
        if row.get("loss_mode") != "completion_only" or "text" in row:
            raise ValueError("QA 必须使用 completion_only，且不能包含 text")
        prompt, completion = row.get("prompt"), row.get("completion")
        if (
            not isinstance(prompt, list)
            or len(prompt) != 2
            or not isinstance(completion, list)
            or len(completion) != 1
        ):
            raise ValueError("QA 必须含 system/user prompt 和单条 assistant completion")
        for message, role in zip(
            prompt + completion, ("system", "user", "assistant"), strict=True
        ):
            if (
                not isinstance(message, dict)
                or message.get("role") != role
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise ValueError("QA 消息角色或正文无效")
    elif (
        row.get("loss_mode") != "full_text"
        or not isinstance(row.get("text"), str)
        or not row["text"].strip()
        or "prompt" in row
        or "completion" in row
    ):
        raise ValueError("文档必须使用非空 text 和 full_text")


def load_rows(
    directory: Path, dataset_config: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if dataset_config not in DATASET_CONFIGS:
        raise ValueError(f"未知 dataset_config: {dataset_config}")
    files = DATASET_CONFIGS[dataset_config]
    manifest_path = directory / "config_manifests.json"
    manifest = {}
    if manifest_path.exists():
        manifests = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = manifests[dataset_config]
        if manifest.get("files") != list(files):
            raise ValueError("配置清单文件与固定训练配置不一致；禁止引入评测题")
    rows: list[dict[str, Any]] = []
    sources = []
    seen: set[str] = set()
    for filename in files:
        path = directory / filename
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        count = 0
        for line_number, line in enumerate(content.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("JSONL 行必须为对象")
                validate_row(row, FILE_TYPES[filename])
                if row["id"] in seen:
                    raise ValueError(f"重复样本 id: {row['id']}")
                seen.add(row["id"])
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            rows.append(row)
            count += 1
        if not count:
            raise ValueError(f"{path}没有训练样本")
        if filename == "qa.jsonl" and "qa_sha256" in manifest:
            # 生成器清单哈希基于排序键的 canonical JSON 串接，不含行尾换行。
            canonical = "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True)
                for row in rows
                if row["sample_type"] == "qa"
            )
            if (
                hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                != manifest["qa_sha256"]
            ):
                raise ValueError("qa.jsonl canonical SHA256 与配置清单不符")
        sources.append({"file": filename, "sha256": digest, "rows": count})
    return rows, {
        "dataset_config": dataset_config,
        "data_dir": str(directory),
        "sources": sources,
        "source_manifest": manifest,
        "sample_types": dict(Counter(row["sample_type"] for row in rows)),
        "evaluation_files_loaded": False,
    }


def tokenize_row(
    row: dict[str, Any], tokenizer: Any, max_length: int
) -> dict[str, list[int]]:
    validate_row(row)
    if type(max_length) is not int or max_length < 2:
        raise ValueError("max_length 必须是至少为 2 的整数")
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer 缺少 EOS")
    if row["sample_type"] == "qa":
        feature = tokenize_qa(row, tokenizer, max_length)
    else:
        ids = tokenizer(row["text"], add_special_tokens=False, truncation=False)[
            "input_ids"
        ]
        if not ids:
            raise ValueError(f"{row['id']} 文档没有有效 token")
        # EOS 是文档边界，不将正文包装成聊天，也不拼入来源元数据。
        ids = ids + [tokenizer.eos_token_id]
        feature = {"input_ids": ids, "completion_mask": [1] * len(ids)}
    if len(feature["input_ids"]) > max_length:
        raise ValueError(
            f"{row['id']}: {len(feature['input_ids'])} token 超过上限 "
            f"{max_length}；禁止截断，请提高 --max-length 或离线拆分文档"
        )
    if not any(feature["completion_mask"][1:]):
        raise ValueError(f"{row['id']} 没有有效的自回归监督 token")
    return feature


def prepare_features(
    directory: Path, dataset_config: str, tokenizer: Any, max_length: int
) -> tuple[list[dict[str, list[int]]], dict[str, Any], list[str]]:
    rows, report = load_rows(directory, dataset_config)
    features = []
    types = []
    stats: dict[str, Counter[str]] = {}
    for row in rows:
        try:
            feature = tokenize_row(row, tokenizer, max_length)
        except ValueError as exc:
            raise ValueError(f"样本 {row['id']}: {exc}") from exc
        features.append(feature)
        kind = row["sample_type"]
        types.append(kind)
        counts = stats.setdefault(kind, Counter())
        counts.update(
            rows=1,
            input_tokens=len(feature["input_ids"]),
            supervised_tokens=sum(feature["completion_mask"]),
            causal_loss_tokens=sum(feature["completion_mask"][1:]),
        )
    lengths = sorted(len(feature["input_ids"]) for feature in features)
    report.update(
        rows=len(features),
        tokens={
            key: sum(counts[key] for counts in stats.values())
            for key in ("input_tokens", "supervised_tokens", "causal_loss_tokens")
        },
        tokens_by_type={key: dict(value) for key, value in stats.items()},
        lengths={
            "min": lengths[0],
            "median": lengths[len(lengths) // 2],
            "p95": lengths[min(len(lengths) - 1, int(len(lengths) * 0.95))],
            "max": lengths[-1],
        },
        max_length_guard=max_length,
        truncated_rows=0,
        packing=False,
    )
    return features, report, types


class BatchMaskAudit:
    """逐项核对实际 training_step 收到的 IDs、attention 和 labels（含 padding）。"""

    def __init__(
        self, features: list[dict[str, list[int]]], sample_types: list[str]
    ) -> None:
        self.expected: dict[tuple[int, ...], tuple[list[int], str]] = {}
        for feature, kind in zip(features, sample_types, strict=True):
            ids = tuple(feature["input_ids"])
            expected = (feature["completion_mask"], kind)
            if ids in self.expected and self.expected[ids] != expected:
                raise ValueError("同一 token 序列存在冲突的监督掩码")
            self.expected[ids] = expected
        self.counts: Counter[str] = Counter()
        self.by_type: Counter[str] = Counter()

    def check(self, batch: dict[str, Any]) -> dict[str, dict[str, int]]:
        batch_counts: dict[str, Counter[str]] = {}
        ids_rows, label_rows, attention_rows = (
            batch[key].detach().cpu().tolist()
            for key in ("input_ids", "labels", "attention_mask")
        )
        for ids, labels, attention in zip(
            ids_rows, label_rows, attention_rows, strict=True
        ):
            length = sum(attention)
            if not length or attention != [1] * length + [0] * (len(ids) - length):
                raise ValueError("真实 dataloader attention 必须使用右侧 padding")
            matched = self.expected.get(tuple(ids[:length]))
            if matched is None:
                raise ValueError("真实 dataloader 样本与完整落盘 token 不对应")
            mask, kind = matched
            expected = [
                token if keep else -100
                for token, keep in zip(ids[:length], mask, strict=True)
            ] + [-100] * (len(ids) - length)
            if labels != expected:
                raise ValueError("真实 dataloader labels 与逐项 loss mask 不对应")
            self.counts.update(
                rows_checked=1,
                input_tokens=length,
                supervised_tokens=sum(mask),
                causal_loss_tokens=sum(mask[1:]),
                prompt_tokens_masked=mask.count(0),
                padding_tokens_masked=len(ids) - length,
            )
            self.by_type[kind] += 1
            batch_counts.setdefault(kind, Counter()).update(
                rows=1,
                input_tokens=length,
                supervised_tokens=sum(mask),
                causal_loss_tokens=sum(mask[1:]),
            )
        self.counts["microbatches_checked"] += 1
        return {kind: dict(counts) for kind, counts in batch_counts.items()}

    def report(self) -> dict[str, Any]:
        return {
            **dict(self.counts),
            "sample_types": dict(self.by_type),
            "prompt_tokens_in_loss": 0,
            "padding_tokens_in_loss": 0,
            "every_training_batch_checked": True,
        }
