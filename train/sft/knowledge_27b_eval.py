"""Qwen3.8-27B 闭卷评测：沿用第一轮冻结题集、提示与判分，关闭思考、只加载语言模型。

与 `knowledge_fast_eval` 的差别只有三处（该文件只读复用，不修改）：
- 提示用 `apply_chat_template(..., enable_thinking=False)`，生成前缀为空思考块，与训练样本形态一致；
- vLLM 以 `language_model_only=True` 加载（视觉塔不加载），容器名带 `27b` 前缀；
- 不允许使用 4B 推理主服务所在的 GPU5；
- `--grader public／robust／general` 时改用对应公共判分模块读题与判分（同 `knowledge_fast_eval.PUBLIC_GRADERS`）。

宿主机：uv run python -m train.sft.knowledge_27b_eval docker --gpu 3 --jobs-file J --input mid --output O
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import signal
import subprocess
import time
from importlib import import_module
from pathlib import Path
from typing import Any

from train.sft import knowledge_fast_eval as fast
from train.sft.knowledge.full_round1_data import DEFAULT_ROOT, ROOT
from train.sft.knowledge.full_round1_eval import (
    IMAGE,
    input_path,
    load_exam,
    score_predictions,
)

BASE_MODEL = ROOT / "models/Qwen3.8-27B"
TEMPLATE_KWARGS = {"enable_thinking": False}


def render_prompt_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    """关闭思考的生成前缀；训练端 `knowledge_27b.NoThinkTokenizer` 用同一 kwargs。"""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        **TEMPLATE_KWARGS,
    )


def worker(args: argparse.Namespace) -> None:
    if os.environ.get(fast.CONTAINER_FLAG) != "1":
        raise ValueError("请通过 docker 子命令运行")
    vllm = import_module("vllm")
    lora_request = import_module("vllm.lora.request").LoRARequest
    source = input_path(args.input, args.data_dir)
    if args.grader in fast.PUBLIC_GRADERS:
        grader = import_module(fast.PUBLIC_GRADERS[args.grader])
        items = grader.load_questions(source)[: args.limit]
    else:
        grader, items = load_exam(source, args.data_dir, args.limit)
    items = fast.select_shard(items, args.shard)
    jobs = fast.load_jobs(args.jobs_file, args.output)
    adapters = [job for job in jobs if job["checkpoint"] is not None]
    load_started = time.perf_counter()
    engine = vllm.LLM(
        model=str(args.base_model),
        dtype="bfloat16",
        tensor_parallel_size=1,
        language_model_only=True,
        enable_lora=bool(adapters),
        max_lora_rank=64,
        max_loras=max(1, min(len(adapters), args.max_loras)),
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        generation_config="vllm",
        seed=20261116,
    )
    load_seconds = time.perf_counter() - load_started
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
    messages = [grader.build_messages(item) for item in items]
    tokens = [render_prompt_ids(tokenizer, message) for message in messages]
    if any(len(ids) + 1024 > args.max_model_len for ids in tokens):
        raise ValueError("题目超过上下文预算，禁止静默截断")
    requests = {
        job["name"]: lora_request(job["name"], index, str(job["checkpoint"]))
        for index, job in enumerate(adapters, 1)
    }
    prompts, lora, owners = [], [], []
    for job in jobs:
        for position, ids in enumerate(tokens):
            prompts.append({"prompt_token_ids": ids})
            lora.append(requests.get(job["name"]))
            owners.append((job, position))
    generation = {
        "model": str(args.base_model),
        "chat_template_kwargs": TEMPLATE_KWARGS,
        "language_model_only": True,
        "generation_config": "vllm",
        "seed": 20261116,
        "temperature": 0,
        "max_tokens": 1024,
        "max_num_seqs": args.max_num_seqs,
        "enforce_eager": args.enforce_eager,
        "jobs": len(jobs),
        "prompts": len(prompts),
        "shard": f"{args.shard[0]}/{args.shard[1]}",
        "physical_gpu": args.gpu,
        "load_seconds": load_seconds,
        "dtype": "bfloat16",
        "max_model_len": args.max_model_len,
    }
    started = time.perf_counter()
    outputs = engine.generate(prompts, params, lora_request=lora, use_tqdm=False)
    elapsed = time.perf_counter() - started
    generation["generate_seconds_all_jobs"] = elapsed
    streams = {}
    for job in jobs:
        job["output"].mkdir(parents=True, exist_ok=True)
        streams[job["name"]] = (job["output"] / "predictions.jsonl").open(
            "w", encoding="utf-8"
        )
    for (job, position), output in zip(owners, outputs, strict=True):
        completion = output.outputs[0]
        record = {
            "id": items[position]["id"],
            "messages": messages[position],
            "content": completion.text,
            "finish_reason": completion.finish_reason,
            "stop_reason": completion.stop_reason,
            "usage": {
                "prompt_tokens": len(tokens[position]),
                "completion_tokens": len(completion.token_ids),
            },
            "generation": generation,
            "kind": "adapter" if job["checkpoint"] else "baseline",
            "checkpoint": str(job["checkpoint"]) if job["checkpoint"] else None,
        }
        streams[job["name"]].write(json.dumps(record, ensure_ascii=False) + "\n")
    for stream in streams.values():
        stream.close()
    for job in jobs:
        if args.shard[1] == 1 and args.grader in fast.PUBLIC_GRADERS:
            summary = fast.score_public(
                grader,
                items,
                job["output"] / "predictions.jsonl",
                job["output"] / "summary.json",
            )
            print(
                json.dumps(
                    {
                        "job": job["name"],
                        "strict": summary["strict"]["correct"],
                        "loose": summary["loose"]["correct"],
                        "truncated": summary["truncated"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        elif args.shard[1] == 1:
            summary = score_predictions(
                args.data_dir,
                source,
                job["output"] / "predictions.jsonl",
                job["output"] / "summary.json",
                args.limit,
            )
            summary["generation"] = generation
            (job["output"] / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                json.dumps(
                    {
                        "job": job["name"],
                        "strict": summary["strict"]["correct"],
                        "loose": summary["loose"]["correct"],
                        "truncated": summary["truncated"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        (job["output"] / "DONE.json").write_text(
            json.dumps({"status": "completed", "generation": generation}) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({"load_seconds": load_seconds, "generate_seconds": elapsed}))
    del engine
    gc.collect()


def docker_command(args: argparse.Namespace) -> list[str]:
    if args.gpu in fast.FORBIDDEN_GPUS or args.gpu < 0:
        raise ValueError(f"GPU{args.gpu} 不允许使用")
    if not args.output.resolve().is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("评测输出须位于 outputs 内")
    command = [
        "docker", "run", "--rm", "--init",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--name", f"sts2-27b-calib-g{args.gpu}-{os.getpid()}",
        "--gpus", f"device={args.gpu}",
        "--network", "none", "--ipc=host",
        "--entrypoint", "python3", "-w", str(ROOT),
    ]  # fmt: skip
    for key, value in {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONPATH": str(ROOT),
        fast.CONTAINER_FLAG: "1",
        "HOME": "/tmp",
        "USER": os.environ.get("USER", "sts2"),
    }.items():
        command += ["-e", f"{key}={value}"]
    for path, mode in ((ROOT, "ro"), (ROOT / "outputs", "rw")):
        command += ["-v", f"{path}:{path}:{mode}"]
    command += [
        IMAGE, "-m", "train.sft.knowledge_27b_eval", "worker",
        "--gpu", str(args.gpu),
        "--data-dir", str(args.data_dir.resolve()),
        "--input", args.input,
        "--base-model", str(args.base_model.resolve()),
        "--jobs-file", str(args.jobs_file.resolve()),
        "--output", str(args.output.resolve()),
        "--max-num-seqs", str(args.max_num_seqs),
        "--max-loras", str(args.max_loras),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--shard", f"{args.shard[0]}/{args.shard[1]}",
        "--grader", args.grader,
    ]  # fmt: skip
    if args.enforce_eager:
        command.append("--enforce-eager")
    if args.limit:
        command += ["--limit", str(args.limit)]
    return command


def run_docker(args: argparse.Namespace) -> int:
    command = docker_command(args)
    fast.load_jobs(args.jobs_file, args.output)
    fast.require_free_memory(args.gpu, int(81920 * args.gpu_memory_utilization) + 1024)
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


def merge(args: argparse.Namespace) -> None:
    """合并各 shard 预测，用冻结判分器按完整题集判分。"""
    source = input_path(args.input, args.data_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output / "predictions.jsonl"
    if raw.exists():
        raise ValueError("合并产物已存在")
    lines: list[str] = []
    for shard in args.shards:
        lines += (shard / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.grader in fast.PUBLIC_GRADERS:
        grader = import_module(fast.PUBLIC_GRADERS[args.grader])
        summary = fast.score_public(
            grader, grader.load_questions(source), raw, args.output / "summary.json"
        )
    else:
        summary = score_predictions(
            args.data_dir, source, raw, args.output / "summary.json"
        )
    print(
        json.dumps(
            {
                "strict": summary["strict"]["correct"],
                "loose": summary["loose"]["correct"],
            }
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("worker", "docker", "merge"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT / "input")
        sub.add_argument("--input", default="mid", help="mid/all 或 JSONL 路径")
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument(
            "--grader",
            choices=("frozen-r1", *fast.PUBLIC_GRADERS),
            default="frozen-r1",
            help="frozen-r1：第一轮冻结评分（默认）；public：eval.knowledge_exam 新协议与分项",
        )
        if name == "merge":
            sub.add_argument("--shards", type=Path, nargs="+", required=True)
            continue
        sub.add_argument("--gpu", type=int, required=True)
        sub.add_argument("--jobs-file", type=Path, required=True)
        sub.add_argument("--base-model", type=Path, default=BASE_MODEL)
        sub.add_argument("--max-num-seqs", type=int, default=256)
        sub.add_argument("--max-loras", type=int, default=8)
        sub.add_argument("--max-model-len", type=int, default=8192)
        sub.add_argument("--gpu-memory-utilization", type=float, default=0.90)
        sub.add_argument("--enforce-eager", action="store_true")
        sub.add_argument("--limit", type=int)
        sub.add_argument("--shard", type=fast.parse_shard, default=(0, 1))
    args = parser.parse_args(argv)
    if args.command == "worker":
        worker(args)
        return 0
    if args.command == "merge":
        merge(args)
        return 0
    return run_docker(args)


if __name__ == "__main__":
    raise SystemExit(main())
