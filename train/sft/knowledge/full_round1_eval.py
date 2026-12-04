"""全量第一轮：独立冻结grader＋离线vLLM容器批评测，不导入公共eval模块。

单次：uv run python -m train.sft.knowledge.full_round1_eval docker --gpu 2 \
  --input mid --checkpoint CKPT --output OUT
同一base一次加载、多adapter顺序评：增加 --jobs-file jobs.json（替代checkpoint）。
jobs.json 为 [{"name":"checkpoint-500","checkpoint":"绝对路径"}, ...]；baseline checkpoint为null。
只读CPU重判：... score --input all --predictions RAW.jsonl --output SUMMARY.json
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from train.sft.knowledge.full_round1_data import (
    DEFAULT_ROOT,
    ROOT,
    SCOPE_NOTE,
    content_type,
    read_json,
    sha256,
)

IMAGE = "vllm/vllm-openai:v0.25.1"
WRAPPER_VERSION = "full-r1-typed-wrapper-v1"


def frozen_grader(data_dir: Path) -> Any:
    path = data_dir / "scoring/knowledge_exam.py"
    expected = read_json(data_dir / "freeze_manifest.json")["files"][
        "scoring/knowledge_exam.py"
    ]["sha256"]
    if sha256(path) != expected:
        raise ValueError("独立冻结grader SHA不一致")
    name = "_sts2_full_r1_frozen_knowledge_exam_" + expected[:12]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ValueError("无法加载冻结grader")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def input_path(value: str, data_dir: Path) -> Path:
    return (
        data_dir / ("mid_exam.jsonl" if value == "mid" else "exam.jsonl")
        if value in ("mid", "all")
        else Path(value).resolve()
    )


def load_exam(
    path: Path, data_dir: Path, limit: int | None = None
) -> tuple[Any, list[dict[str, Any]]]:
    grader = frozen_grader(data_dir)
    if path.resolve() == (data_dir / "exam.jsonl").resolve():
        expected = read_json(data_dir / "freeze_manifest.json")["files"]["exam.jsonl"][
            "sha256"
        ]
    elif path.resolve() == (data_dir / "mid_exam.jsonl").resolve():
        expected = read_json(data_dir / "mid_exam_manifest.json")["mid_sha256"]
    else:
        expected = sha256(path)
    if sha256(path) != expected:
        raise ValueError("评测输入SHA不一致")
    items = grader.load_questions(path)
    if not items:
        raise ValueError("评测集为空")
    if any("answer_policy" in item.get("metadata", {}) for item in items):
        raise ValueError("本轮固定full v0，禁止接入新answer_policy")
    return grader, items[:limit]


def _typed_value(value: Any, expected_type: type, grader: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip().rstrip("。.!！")
    if expected_type is bool:
        if stripped.casefold() in ("true", "对", "是", "正确", "成立"):
            return True
        if stripped.casefold() in ("false", "错", "否", "错误", "不成立"):
            return False
    if expected_type in (list, dict):
        try:
            return grader.strict_json(value)
        except (ValueError, TypeError):
            return value
    return value


def loose_answer(grader: Any, content: str, item: dict[str, Any]) -> dict[str, Any]:
    expected = item["answer"]
    if (
        type(expected) in (int, float)
        or item.get("choices")
        or (isinstance(expected, str) and expected in ("A", "B", "C", "D"))
    ):
        return grader.grade_answer_loose(
            content, expected, item.get("choices"), question=item["question"]
        )
    strict = grader.grade_answer(content, expected)
    if strict["correct"]:
        return {**strict, "extraction_status": "strict"}
    text = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence[1]
    candidates = []

    def candidate(value: Any) -> None:
        if isinstance(value, dict) and "答案" in value:
            if set(value) != {"答案"}:
                raise ValueError("含多字段的对象不视作唯一最终值")
            value = value["答案"]
        candidates.append(_typed_value(value, type(expected), grader))

    try:
        try:
            candidate(grader.strict_json(text))
        except (json.JSONDecodeError, TypeError):
            pass
        if not candidates:
            for match in re.finditer(
                r"^(?:最终答案|最终结果|答案|answer|result)\s*[:：是为]?\s*(.+)$",
                text,
                re.MULTILINE | re.IGNORECASE,
            ):
                value = match[1].strip()
                try:
                    candidate(grader.strict_json(value))
                except (json.JSONDecodeError, TypeError):
                    candidate(value)
        if not candidates and type(expected) in (list, dict):
            decoder = json.JSONDecoder()
            position = 0
            while position < len(text):
                if text[position] not in "[{":
                    position += 1
                    continue
                try:
                    _, end = decoder.raw_decode(text, position)
                    candidate(grader.strict_json(text[position:end]))
                    position = end
                except (json.JSONDecodeError, TypeError):
                    position += 1
        if (
            not candidates
            and type(expected) is list
            and re.fullmatch(r"[-+]?\d+(?:\s*[、,，]\s*[-+]?\d+)+[。.]?", text)
        ):
            candidate([int(number) for number in re.findall(r"[-+]?\d+", text)])
        if not candidates and type(expected) in (bool, str):
            candidate(text)
    except (ValueError, TypeError, RecursionError):
        candidates = []
    unique = []
    for value in candidates:
        if not any(grader.answers_equal(value, other) for other in unique):
            unique.append(value)
    parsed = unique[0] if len(unique) == 1 else None
    type_ok = type(parsed) is type(expected)
    correct = len(unique) == 1 and type_ok and grader.answers_equal(parsed, expected)
    return {
        "correct": correct,
        "parsed_answer": parsed,
        "extraction_status": "unique_typed_value"
        if len(unique) == 1
        else "ambiguous_or_missing",
        "error": None
        if correct
        else {
            "type": "wrong_answer" if len(unique) == 1 else "ambiguous_answer",
            "message": "类型安全的唯一最终值不匹配或不唯一",
        },
    }


def _metric(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    n = len(rows)
    correct = sum(row[mode]["correct"] for row in rows)
    return {
        "correct": correct,
        "total": n,
        "accuracy_denominator": n,
        "accuracy": correct / n if n else None,
    }


def score_predictions(
    data_dir: Path, source: Path, raw_path: Path, target: Path, limit: int | None = None
) -> dict[str, Any]:
    if (
        target.resolve() == raw_path.resolve()
        or target.resolve().is_relative_to(data_dir.resolve())
        or target.with_suffix(".graded.jsonl").resolve() == raw_path.resolve()
    ):
        raise ValueError("禁止覆盖原始回复或冻结输入")
    grader, items = load_exam(source, data_dir, limit)
    lookup = {item["id"]: item for item in items}
    rows, seen = [], set()
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = grader.strict_json(line)
        identifier = raw["id"]
        if identifier not in lookup or identifier in seen:
            raise ValueError(f"重复或未知题目：{identifier}")
        seen.add(identifier)
        item = lookup[identifier]
        if raw.get("messages") != grader.build_messages(item):
            raise ValueError("实际messages与冻结build_messages不同")
        strict = grader.grade_answer(raw["content"], item["answer"])
        loose = loose_answer(grader, raw["content"], item)
        truncated = raw.get("finish_reason") not in (None, "stop")
        if truncated:
            strict = {
                **strict,
                "correct": False,
                "error": {
                    "type": "response_error",
                    "message": "回复未正常结束（截断或拒答）",
                },
            }
        rows.append(
            {
                **raw,
                "item": item,
                "strict": strict,
                "loose": loose,
                "truncated": truncated,
                "content_type": content_type(item),
                "answer_form": "选择"
                if item.get("choices")
                else type(item["answer"]).__name__,
            }
        )
    summary: dict[str, Any] = {
        "schema_version": 1,
        "input": str(source),
        "input_sha256": sha256(source),
        "scoring_sha256": sha256(data_dir / "scoring/knowledge_exam.py"),
        "base_loose_version": grader.LOOSE_GRADER_VERSION,
        "typed_wrapper_version": WRAPPER_VERSION,
        "typed_wrapper_source_sha256": sha256(Path(__file__)),
        "expected": len(items),
        "observed": len(rows),
        "complete": len(rows) == len(items),
        "strict": _metric(rows, "strict"),
        "loose": _metric(rows, "loose"),
        "truncated": sum(row["truncated"] for row in rows),
        "scope_note": SCOPE_NOTE,
        "report_dimension_note": "内容类型互斥；选择是独立作答方式，可与介绍/反查等重叠，不能相加作总体比例。hp_change归生命差计算，普通number不归应用。",
    }
    if rows:
        for field in ("checkpoint", "snapshot", "generation", "kind", "source_adapter"):
            if field in rows[0]:
                summary[field] = rows[0][field]
        summary["phase"] = rows[0].get("generation", {}).get("phase")
    for name, key in (
        ("category", None),
        ("question_type", None),
        ("content_type", "content_type"),
        ("answer_form", "answer_form"),
    ):
        values = sorted({row[key] if key else row["item"][name] for row in rows})
        summary["by_" + name] = [
            {
                name: value,
                "strict": _metric(
                    [r for r in rows if (r[key] if key else r["item"][name]) == value],
                    "strict",
                ),
                "loose": _metric(
                    [r for r in rows if (r[key] if key else r["item"][name]) == value],
                    "loose",
                ),
            }
            for value in values
        ]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    target.with_suffix(".graded.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
        ),
        encoding="utf-8",
    )
    return summary


def jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    values: Any
    if args.jobs_file:
        values = read_json(args.jobs_file)
        if isinstance(values, dict):
            values = values["checkpoints"]
    else:
        values = [
            {
                "name": "single",
                "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            }
        ]
    if not isinstance(values, list) or not values:
        raise ValueError("jobs-file须为非空job列表")
    result = []
    for value in values:
        if not isinstance(value, dict):
            raise TypeError("job必须为对象")
        name = value.get("name")
        if not isinstance(name, str):
            raise TypeError("job name必须为字符串")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
            raise ValueError("job name须为安全目录名")
        checkpoint_value = value.get("checkpoint")
        if checkpoint_value is not None and (
            not isinstance(checkpoint_value, str) or not checkpoint_value
        ):
            raise ValueError("checkpoint须为非空路径或null")
        checkpoint = (
            Path(checkpoint_value).resolve() if checkpoint_value is not None else None
        )
        kind, ready = "baseline", None
        if checkpoint:
            if not checkpoint.is_dir():
                raise ValueError(f"checkpoint目录不存在：{checkpoint}")
            kind = (
                "adapter" if (checkpoint / "adapter_config.json").is_file() else "full"
            )
            full_eval = getattr(args, "phase", None) == "full-eval"
            if full_eval and kind == "adapter":
                raise ValueError(
                    "full-eval禁止unmerged LoRA：请先CPU合并BF16，并用同一merged目录评测和部署"
                )
            ready_path = checkpoint / "snapshot-ready.json"
            if ready_path.is_file():
                ready = read_json(ready_path)
            elif not args.allow_unmarked_checkpoint and not (
                full_eval and kind == "full"
            ):
                raise ValueError(f"checkpoint未发布snapshot-ready.json：{checkpoint}")
            if (
                full_eval
                and kind == "full"
                and (
                    not (checkpoint / "config.json").is_file()
                    or not any(
                        (checkpoint / filename).is_file()
                        for filename in (
                            "model.safetensors",
                            "model.safetensors.index.json",
                            "pytorch_model.bin",
                            "pytorch_model.bin.index.json",
                        )
                    )
                )
            ):
                raise ValueError("全评full/merged目录缺少config或完整权重入口")
            if (
                kind == "adapter"
                and read_json(checkpoint / "adapter_config.json")["r"] > 64
            ):
                raise ValueError("adapter rank超过固定max_lora_rank64")
        destination = args.output / name if args.jobs_file else args.output
        if any(
            (destination / artifact).exists()
            for artifact in (
                "predictions.jsonl",
                "summary.json",
                "DONE.json",
                "summary.graded.jsonl",
            )
        ):
            raise ValueError(f"评测产物已存在，禁止覆盖：{destination}")
        result.append(
            {
                "name": name,
                "checkpoint": checkpoint,
                "kind": kind,
                "ready": ready,
                "output": destination,
            }
        )
    if len({job["name"] for job in result}) != len(result):
        raise ValueError("job name重复")
    if any(job["kind"] == "full" for job in result) and len(result) != 1:
        raise ValueError(
            "full权重须独立worker实例；多job仅支持同一base的adapter/baseline"
        )
    return result


def worker(args: argparse.Namespace) -> None:
    if os.environ.get("STS2_FULL_R1_CONTAINER") != "1":
        raise ValueError("请通过docker子命令限定获准单卡")
    torch = import_module("torch")
    vllm = import_module("vllm")
    LoRARequest = import_module("vllm.lora.request").LoRARequest

    if torch.cuda.device_count() != 1:
        raise ValueError("worker只允许看到一张GPU")
    source = input_path(args.input, args.data_dir)
    grader, items = load_exam(source, args.data_dir, args.limit)
    work = jobs(args)
    model = work[0]["checkpoint"] if work[0]["kind"] == "full" else args.base_model
    load_started = time.perf_counter()
    engine = vllm.LLM(
        model=str(model),
        dtype="bfloat16",
        tensor_parallel_size=1,
        enable_lora=True,
        max_lora_rank=64,
        max_num_seqs=128,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        safetensors_load_strategy="eager",
        generation_config="vllm",
        seed=20261116,
    )
    tokenizer = engine.get_tokenizer()
    params = vllm.SamplingParams(
        temperature=0,
        top_p=1,
        top_k=-1,
        min_p=0,
        repetition_penalty=1,
        presence_penalty=0,
        frequency_penalty=0,
        max_tokens=1024,
        seed=20261116,
    )
    generation = {
        "generation_config": "vllm",
        "seed": 20261116,
        "temperature": 0,
        "top_p": 1,
        "top_k": -1,
        "min_p": 0,
        "repetition_penalty": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "max_tokens": 1024,
        "batch_size": 128,
        "max_num_seqs": 128,
        "submission_batch_size": len(items),
        "scheduler_managed_batching": True,
        "actual_batch_size_definition": "一次generate提交的题数；内部同时活动序列上限为128",
        "dtype": "bfloat16",
        "safetensors_load_strategy": "eager",
        "enable_lora": True,
        "max_lora_rank": 64,
        "max_model_len": args.max_model_len,
        "enforce_eager": args.enforce_eager,
        "physical_gpu": args.gpu,
        "phase": args.phase,
        "model": str(model),
        "load_seconds": time.perf_counter() - load_started,
    }
    for index, job in enumerate(work, 1):
        destination = job["output"]
        destination.mkdir(parents=True, exist_ok=True)
        request = (
            LoRARequest(job["name"], index, str(job["checkpoint"]))
            if job["kind"] == "adapter"
            else None
        )
        raw_path = destination / "predictions.jsonl"
        start = time.perf_counter()
        with raw_path.open("w", encoding="utf-8") as stream:
            # 一次排入完整题集，由vLLM按128活动序列持续补入，避免等每批最长回复。
            for batch in (items,):
                messages = [grader.build_messages(item) for item in batch]
                tokens = [
                    tokenizer.apply_chat_template(
                        message,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=False,
                    )
                    for message in messages
                ]
                if any(len(ids) + 1024 > args.max_model_len for ids in tokens):
                    raise ValueError("题目超过模型上下文预算，禁止静默截断")
                before = time.perf_counter()
                outputs = engine.generate(
                    [{"prompt_token_ids": ids} for ids in tokens],
                    params,
                    lora_request=request,
                    use_tqdm=False,
                )
                elapsed = time.perf_counter() - before
                for item, message, ids, output in zip(
                    batch, messages, tokens, outputs, strict=True
                ):
                    completion = output.outputs[0]
                    prompt_tokens, completion_tokens = (
                        len(output.prompt_token_ids or ids),
                        len(completion.token_ids),
                    )
                    record = {
                        "id": item["id"],
                        "messages": message,
                        "content": completion.text,
                        "finish_reason": completion.finish_reason,
                        "stop_reason": completion.stop_reason,
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                        "generation": generation,
                        "actual_batch_size": len(batch),
                        "kind": job["kind"],
                        "source_adapter": str(args.source_adapter)
                        if args.source_adapter
                        else None,
                        "checkpoint": str(job["checkpoint"])
                        if job["checkpoint"]
                        else None,
                        "snapshot": job["ready"],
                        "batch_elapsed_seconds": elapsed,
                        "amortized_generation_seconds": elapsed / len(batch),
                    }
                    stream.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                stream.flush()
        generation_finished = time.perf_counter()
        summary = score_predictions(
            args.data_dir, source, raw_path, destination / "summary.json", args.limit
        )
        summary.update(
            phase=args.phase,
            source_adapter=str(args.source_adapter) if args.source_adapter else None,
            checkpoint=str(job["checkpoint"]) if job["checkpoint"] else None,
            kind=job["kind"],
            snapshot=job["ready"],
            generation=generation,
            generation_seconds=generation_finished - start,
            scoring_seconds=time.perf_counter() - generation_finished,
            worker_process_peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            worker_process_peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            cuda_memory_note="仅主worker进程PyTorch计数，非vLLM子进程或整卡峰值",
        )
        (destination / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (destination / "DONE.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "summary": str(destination / "summary.json"),
                    "input_sha256": summary["input_sha256"],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "job": job["name"],
                    "strict": summary["strict"],
                    "loose": summary["loose"],
                    "output": str(destination),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    del engine
    gc.collect()


def docker_command(args: argparse.Namespace) -> list[str]:
    if args.gpu not in (0, 1, 2):
        raise ValueError("只允许显式获准GPU0—2")
    paths = [
        args.data_dir,
        args.base_model,
        args.output,
        input_path(args.input, args.data_dir),
    ]
    paths += [
        path
        for path in (
            args.checkpoint,
            args.jobs_file,
            getattr(args, "source_adapter", None),
        )
        if path
    ]
    for path in paths:
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("容器路径必须位于本项目挂载根内")
    if not args.output.resolve().is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("评测输出须位于outputs挂载内")
    command = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--name",
        f"sts2-full-r1-g{args.gpu}-{os.getpid()}",
        "--gpus",
        f"device={args.gpu}",
        "--network",
        "none",
        "--ipc=host",
        "--entrypoint",
        "python3",
        "-w",
        str(ROOT),
    ]
    for key, value in {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONPATH": str(ROOT),
        "STS2_FULL_R1_CONTAINER": "1",
        "HOME": "/tmp",
        "USER": os.environ.get("USER", "sts2"),
    }.items():
        command += ["-e", f"{key}={value}"]
    for path, mode in ((ROOT, "ro"), (ROOT / "models", "ro"), (ROOT / "outputs", "rw")):
        command += ["-v", f"{path}:{path}:{mode}"]
    command += [
        IMAGE,
        "-m",
        "train.sft.knowledge.full_round1_eval",
        "worker",
        "--gpu",
        str(args.gpu),
        "--data-dir",
        str(args.data_dir.resolve()),
        "--input",
        str(input_path(args.input, args.data_dir).resolve()),
        "--base-model",
        str(args.base_model.resolve()),
        "--output",
        str(args.output.resolve()),
        "--max-model-len",
        str(args.max_model_len),
        "--phase",
        getattr(args, "phase", None)
        or ("full-eval" if args.input == "all" else "mid-select"),
    ]
    if getattr(args, "source_adapter", None):
        command += ["--source-adapter", str(args.source_adapter.resolve())]
    if args.checkpoint:
        command += ["--checkpoint", str(args.checkpoint.resolve())]
    if args.jobs_file:
        command += ["--jobs-file", str(args.jobs_file.resolve())]
    for flag in ("enforce_eager", "allow_unmarked_checkpoint"):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    if args.limit:
        command += ["--limit", str(args.limit)]
    return command


def require_idle_gpu(gpu: int) -> None:
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    if result.stdout.strip():
        raise ValueError(f"GPU{gpu}已有计算进程，禁止并占：{result.stdout.strip()}")
    memory = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    if int(memory.stdout.strip()) > 64:
        raise ValueError(f"GPU{gpu}显存未空闲：{memory.stdout.strip()} MiB")


def run_docker(args: argparse.Namespace) -> int:
    command = docker_command(args)
    jobs(args)
    load_exam(input_path(args.input, args.data_dir), args.data_dir, args.limit)
    require_idle_gpu(args.gpu)
    name = command[command.index("--name") + 1]

    def interrupted(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        return subprocess.run(command, check=False).returncode
    finally:
        subprocess.run(
            ["docker", "stop", "-t", "5", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        signal.signal(signal.SIGTERM, previous)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("worker", "docker", "score"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT / "input")
        sub.add_argument("--input", default="mid", help="mid/all或JSONL路径")
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--limit", type=int)
        sub.add_argument("--phase", choices=("mid-select", "full-eval", "smoke"))
        if name == "score":
            sub.add_argument("--predictions", type=Path, required=True)
        else:
            sub.add_argument("--gpu", type=int, choices=(0, 1, 2), required=True)
            sub.add_argument(
                "--base-model",
                type=Path,
                default=ROOT / "models/Qwen3-4B-Instruct-2507",
            )
            group = sub.add_mutually_exclusive_group()
            group.add_argument("--checkpoint", type=Path)
            group.add_argument("--jobs-file", type=Path)
            sub.add_argument("--max-model-len", type=int, default=8192)
            sub.add_argument("--enforce-eager", action="store_true")
            sub.add_argument(
                "--allow-unmarked-checkpoint",
                action="store_true",
                help="仅旧已保存adapter烟测；full-eval的完整merged目录不要求此开关",
            )
            sub.add_argument(
                "--source-adapter",
                type=Path,
                help="merged权重对应的原best adapter，仅记录来源，不加载",
            )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("limit必须为正整数")
    source = input_path(args.input, args.data_dir)
    args.phase = args.phase or (
        "smoke"
        if args.limit
        else "full-eval"
        if source.name == "exam.jsonl"
        else "mid-select"
    )
    if args.phase in ("mid-select", "full-eval"):
        expected = args.data_dir / (
            "mid_exam.jsonl" if args.phase == "mid-select" else "exam.jsonl"
        )
        if source.resolve() != expected.resolve() or args.limit is not None:
            parser.error(
                "mid-select/full-eval必须分别使用完整冻结mid_exam/exam；小样本用--phase smoke"
            )
    try:
        if args.command == "score":
            summary = score_predictions(
                args.data_dir,
                input_path(args.input, args.data_dir),
                args.predictions,
                args.output,
                args.limit,
            )
            print(json.dumps({"strict": summary["strict"], "loose": summary["loose"]}))
        elif args.command == "docker":
            return run_docker(args)
        else:
            worker(args)
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
