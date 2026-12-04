"""离线 greedy 闭卷评测（LoRA／全参数／底座），也可复用既有 HTTP 基线。

CUDA_VISIBLE_DEVICES=0 uv run --project train/sft python -m train.sft.knowledge.predict \
    --data-dir DATA --dataset-config qa_only --checkpoint CHECKPOINT --output OUT
不传 --checkpoint 评测底座；--input 可重复，默认纳入 exam 及存在的 explanation_exam。
所有模型输入均由 eval.knowledge_exam.build_messages 白名单构造。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from eval import knowledge_exam as exam
from train.sft.prepare import configure_cache

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "models/Qwen3-4B-Instruct-2507"
EXAM_FILES = ("exam.jsonl", "explanation_exam.jsonl")


def default_exam_inputs(data_dir: Path) -> tuple[list[Path], list[str]]:
    """基础 exam 必需；讲解题库可选，缺失时显式登记跳过。"""
    inputs = [data_dir / EXAM_FILES[0]]
    optional = data_dir / EXAM_FILES[1]
    if optional.exists():
        inputs.append(optional)
        return inputs, []
    return inputs, [EXAM_FILES[1]]


def training_files(data_dir: Path, dataset_config: str) -> list[Path]:
    """只读取 manifest 指定的训练文件，拒绝越界路径及空配置。"""
    manifest = exam.strict_json(
        (data_dir / "config_manifests.json").read_text(encoding="utf-8")
    )
    if not isinstance(manifest, dict) or dataset_config not in manifest:
        raise ValueError(f"manifest 无配置：{dataset_config}")
    entry = manifest[dataset_config]
    files = entry.get("files") if isinstance(entry, dict) else None
    if not isinstance(files, list) or not files:
        raise ValueError(f"配置 {dataset_config} 必须包含非空 files")
    paths = []
    for name in files:
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError("manifest 训练文件须为 data-dir 内的相对路径")
        path = (data_dir / name).resolve()
        if not path.is_relative_to(data_dir.resolve()):
            raise ValueError("manifest 训练文件不能超出 data-dir")
        if not path.is_file():
            raise ValueError(f"缺少训练文件：{path}")
        paths.append(path)
    return paths


def load_training_entities(data_dir: Path, dataset_config: str | None) -> set[str]:
    """实体出现仅以本配置训练行 metadata.entity_id 为准，不扫描答案或来源。"""
    identities: set[str] = set()
    if dataset_config is None:
        return identities
    for path in training_files(data_dir, dataset_config):
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = exam.strict_json(line)
                metadata = row.get("metadata", {}) if isinstance(row, dict) else None
                if not isinstance(metadata, dict):
                    raise TypeError(f"{path}:{number} metadata 必须为对象")
                identity = metadata.get("entity_id")
                if identity is not None:
                    if not isinstance(identity, str) or not identity:
                        raise ValueError(f"{path}:{number} entity_id 必须为非空字符串")
                    identities.add(identity)
    return identities


def entity_tags(item: dict[str, Any], trained_entities: set[str]) -> dict[str, Any]:
    identity = item.get("entity_id")
    if identity is None:
        identity = item.get("metadata", {}).get("entity_id")
    if identity is not None and (not isinstance(identity, str) or not identity):
        raise ValueError("题目 entity_id 必须为非空字符串或 null")
    scope = (
        "public_engine"
        if item["category"] == "engine"
        else ("entity" if identity is not None else "rule_or_public_engine")
    )
    return {
        "entity_id": identity,
        "training_entity_seen": identity in trained_entities
        if identity is not None
        else None,
        "content_scope": scope,
    }


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = exam.summarize(rows)
    dimensions = (
        ("training_entity_seen",),
        ("content_scope",),
        ("category", "question_type", "training_entity_seen", "content_scope"),
    )
    for names in dimensions:
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for row in rows:
            values = tuple(
                row["item"][name]
                if name in ("category", "question_type")
                else row[name]
                for name in names
            )
            groups.setdefault(values, []).append(row)
        summary["by_" + "_and_".join(names)] = [
            {
                **dict(zip(names, values, strict=True)),
                **{
                    key: value
                    for key, value in exam.summarize(group).items()
                    if not key.startswith("by_")
                },
            }
            for values, group in groups.items()
        ]
    return summary


class TransformersGenerator:
    """延迟加载 transformers；单进程单设备，无服务、无抽样、无输入截断。"""

    def __init__(self, model_path: Path, checkpoint: Path | None, device: str):
        configure_cache()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        if device == "cuda":
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not visible or "," in visible or torch.cuda.device_count() != 1:
                raise ValueError("离线评测须用 CUDA_VISIBLE_DEVICES 显式指定一张 GPU")
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        adapter = (
            checkpoint is not None and (checkpoint / "adapter_config.json").is_file()
        )
        source = model_path if adapter or checkpoint is None else checkpoint
        tokenizer_path = (
            checkpoint
            if checkpoint and (checkpoint / "tokenizer_config.json").is_file()
            else source
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, local_files_only=True, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            source,
            local_files_only=True,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
        )
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model, str(checkpoint), local_files_only=True, is_trainable=False
            )
        self.model.to(device)
        self.model.eval()
        self.synchronize()
        self.load_seconds = time.perf_counter() - start

    def synchronize(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def resources(self) -> dict[str, Any]:
        cuda = self.device == "cuda"
        return {
            "load_seconds": self.load_seconds,
            "peak_cuda_allocated_bytes": self.torch.cuda.max_memory_allocated()
            if cuda
            else None,
            "peak_cuda_reserved_bytes": self.torch.cuda.max_memory_reserved()
            if cuda
            else None,
        }

    def generate(
        self, messages: list[list[dict[str, str]]], max_new_tokens: int
    ) -> list[exam.Completion]:
        from transformers import GenerationConfig

        prompts = [
            self.tokenizer.apply_chat_template(
                item, tokenize=False, add_generation_prompt=True
            )
            for item in messages
        ]
        inputs = self.tokenizer(
            prompts, padding=True, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        width = inputs["input_ids"].shape[1]
        context = getattr(self.model.config, "max_position_embeddings", None)
        if context and width + max_new_tokens > context:
            raise ValueError("题目加输出预算超过模型上下文；禁止截断闭卷输入")
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
        )
        with self.torch.inference_mode():
            # transformers 4.56 会用模型默认值覆盖 GenerationConfig 中等于全局默认的值。
            # 双重固定：禁用模型默认合并，并以优先级最高的 kwargs 明确指定 greedy。
            output = self.model.generate(
                **inputs,
                generation_config=config,
                use_model_defaults=False,
                do_sample=False,
                num_beams=1,
            )
        self.synchronize()
        prompt_counts = inputs["attention_mask"].sum(dim=1).tolist()
        completions = []
        for index, sequence in enumerate(output[:, width:].tolist()):
            stop = next(
                (i for i, token in enumerate(sequence) if token in eos_ids), None
            )
            tokens = sequence if stop is None else sequence[: stop + 1]
            prompt_count, completion_count = prompt_counts[index], len(tokens)
            completions.append(
                exam.Completion(
                    self.tokenizer.decode(tokens, skip_special_tokens=True),
                    {
                        "prompt_tokens": prompt_count,
                        "completion_tokens": completion_count,
                        "total_tokens": prompt_count + completion_count,
                        "padded_prompt_tokens": width,
                    },
                    "stop" if stop is not None else "length",
                )
            )
        return completions


def run_prediction(
    questions: list[dict[str, Any]],
    generator: Any,
    *,
    trained_entities: set[str],
    model: str,
    batch_size: int = 4,
    max_new_tokens: int = 1024,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if batch_size < 1 or max_new_tokens < 1 or not questions:
        raise ValueError("题库非空且 batch-size、max-new-tokens 须为正整数")
    rows = []
    start = time.perf_counter()
    for offset in range(0, len(questions), batch_size):
        batch = questions[offset : offset + batch_size]
        messages = [exam.build_messages(item) for item in batch]
        before = time.perf_counter()
        completions = generator.generate(messages, max_new_tokens)
        elapsed = time.perf_counter() - before
        for index, (item, prompt, completion) in enumerate(
            zip(batch, messages, completions, strict=True), offset
        ):
            grade = exam.grade_question(completion.content, item)
            if completion.finish_reason not in (None, "stop"):
                grade = {
                    "correct": False,
                    "parsed_answer": None,
                    "error": {
                        "type": "response_error",
                        "message": "回复未正常结束（截断或拒答）",
                    },
                }
            rows.append(
                {
                    "record_type": "question",
                    "index": index,
                    "item": item,
                    "messages": prompt,
                    "model": model,
                    "base_url": None,
                    "mock": None,
                    "content": completion.content,
                    "usage": completion.usage,
                    "finish_reason": completion.finish_reason,
                    **grade,
                    **entity_tags(item, trained_entities),
                    "batch_index": offset // batch_size,
                    "batch_size": len(batch),
                    "batch_elapsed_seconds": elapsed,
                    "elapsed_seconds": elapsed / len(batch),
                }
            )
    summary = summarize_results(rows)
    summary["wall_seconds"] = time.perf_counter() - start
    summary.update(generator.resources())
    return rows, summary


def write_results(
    path: Path,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as target:
        for record in [
            *rows,
            {"record_type": "summary", "config": config, "summary": summary},
        ]:
            target.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "--dataset-config", help="实体分组参考的训练配置；未指定则训练实体集为空"
    )
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        help="可重复；默认 exam 及存在的 explanation_exam",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="结果目录，禁止覆盖已有结果"
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="本地底座路径"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="最终 LoRA adapter 或全参数目录"
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, help="每份题库最多题数，仅供小规模验收")
    parser.add_argument("--base-url", help="可选 HTTP 基线；不加载 torch 或本地模型")
    parser.add_argument("--endpoint-model", default="qwen3-4b-instruct-2507")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.max_new_tokens, args.concurrency) < 1:
        parser.error("batch-size、max-new-tokens、concurrency 必须为正整数")
    if args.limit is not None and args.limit < 1:
        parser.error("limit 必须为正整数")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout 必须为有限正数")
    if (args.dataset_config or not args.input) and args.data_dir is None:
        parser.error("默认题库或 dataset-config 需要 --data-dir")
    if args.checkpoint and args.base_url:
        parser.error("checkpoint 与 HTTP 基线不能同时指定")
    try:
        if args.base_url:
            parsed = urlsplit(args.base_url)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("base-url 须为不含凭据、查询参数及片段的 HTTP(S) 地址")
        if args.input:
            inputs, skipped_optional = args.input, []
        else:
            inputs, skipped_optional = default_exam_inputs(args.data_dir)
        if len({path.stem for path in inputs}) != len(inputs):
            raise ValueError("输入题库的文件名不能重名")
        targets = [args.output / f"{path.stem}.results.jsonl" for path in inputs]
        summary_path = args.output / "summary.json"
        if any(path.exists() for path in [*targets, summary_path]):
            raise ValueError("结果已存在；请使用新的 output 目录")
        datasets = [exam.load_questions(path)[: args.limit] for path in inputs]
        entities = load_training_entities(args.data_dir, args.dataset_config)
        api_key = ""
        if args.base_url and args.api_key_file:
            api_key = args.api_key_file.read_text(encoding="utf-8").strip()
            if not api_key or "\n" in api_key or "\r" in api_key:
                raise ValueError("密钥须为单行非空文本")
        if args.checkpoint and not args.checkpoint.is_dir():
            raise ValueError("checkpoint 目录不存在")
        generator = (
            None
            if args.base_url
            else TransformersGenerator(args.model, args.checkpoint, args.device)
        )
        config = {
            "backend": "endpoint" if args.base_url else "transformers",
            "model": args.endpoint_model if args.base_url else str(args.model),
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "base_url": args.base_url,
            "data_dir": str(args.data_dir) if args.data_dir else None,
            "dataset_config": args.dataset_config,
            "training_entity_count": len(entities),
            "training_entity_ids": sorted(entities),
            "training_entity_rule": "仅 dataset-config 文件 metadata.entity_id；未指定则为空集；不推断预训练知识",
            "scope_rule": "category=engine 单列 public_engine，与 ID 是否出现独立；无 ID 为 null",
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "limit": args.limit,
            "skipped_optional_exams": skipped_optional,
            "greedy": True,
            "token_count_rule": "prompt 不含左 padding；completion 含首个 EOS、不含后续 padding",
            "elapsed_rule": "离线逐题时间为批耗时均分；峰值显存为本进程加载及截至当前题库的峰值",
        }
        summaries = {}
        for path, target, questions in zip(inputs, targets, datasets, strict=True):
            if args.base_url:
                rows, summary = exam.run_exam(
                    questions,
                    base_urls=[args.base_url],
                    model=args.endpoint_model,
                    api_key=api_key,
                    concurrency=args.concurrency,
                    timeout=args.timeout,
                    max_tokens=args.max_new_tokens,
                )
                for row in rows:
                    row.update(entity_tags(row["item"], entities))
                wall_seconds = summary["wall_seconds"]
                summary = summarize_results(rows)
                summary.update(
                    wall_seconds=wall_seconds,
                    load_seconds=None,
                    peak_cuda_allocated_bytes=None,
                    peak_cuda_reserved_bytes=None,
                )
                if any(
                    row["error"]
                    and row["error"]["type"] in ("request_error", "internal_error")
                    for row in rows
                ):
                    write_results(target, rows, summary, config)
                    raise ValueError("HTTP 评测有请求／内部错误；详见逐题结果")
            else:
                rows, summary = run_prediction(
                    questions,
                    generator,
                    trained_entities=entities,
                    model=str(args.checkpoint or args.model),
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                )
            write_results(target, rows, summary, {**config, "input": str(path)})
            summaries[path.stem] = summary
            print(
                json.dumps({"exam": path.stem, "summary": summary}, ensure_ascii=False)
            )
        summary_path.write_text(
            json.dumps(
                {"config": config, "exams": summaries},
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
