"""闭卷批量评测提速：一次加载底座，多 adapter 混排进同一次 vLLM generate。

沿用第一轮冻结的题集、build_messages、判分与 summary 口径（复用 `full_round1_eval`
的 `load_exam`／`score_predictions`），生成参数同为 greedy、max_tokens 1024。差别：
- 所有 job 的全部题目一次提交，每条 prompt 带自己的 LoRARequest，vLLM 跨 adapter 连续批处理；
- 默认启用 CUDA graph（不加 enforce-eager），`max_num_seqs` 可调；
- 可用 `--shard i/n` 把题目分到多张卡，`merge` 子命令合并后按全集判分。

宿主机：uv run python -m train.sft.knowledge_fast_eval docker --gpu 3 --jobs-file J --input mid --output O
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

from train.sft.knowledge.full_round1_data import DEFAULT_ROOT, ROOT, read_json
from train.sft.knowledge.full_round1_eval import (
    IMAGE,
    input_path,
    load_exam,
    score_predictions,
)

FORBIDDEN_GPUS = frozenset({5})
# --grader 取值 → 公共判分模块（同一接口：load_questions／build_messages／grade_question／
# grade_question_loose／summarize／LOOSE_GRADER_VERSION）。frozen-r1 为第一轮冻结评分。
PUBLIC_GRADERS = {
    "public": "eval.knowledge_exam",
    "robust": "eval.robust_exam",
    "general": "eval.general_regression",
}
# vLLM 接受的 max_lora_rank 取值（截至 256）。
LORA_RANKS = (8, 16, 32, 64, 128, 256)
CONTAINER_FLAG = "STS2_KNOWLEDGE_FAST_EVAL_CONTAINER"


def parse_shard(value: str) -> tuple[int, int]:
    index, _, count = value.partition("/")
    shard = (int(index), int(count))
    if shard[1] < 1 or not 0 <= shard[0] < shard[1]:
        raise ValueError("--shard 须为 i/n 且 0≤i<n")
    return shard


def load_jobs(path: Path, output: Path) -> list[dict[str, Any]]:
    values = read_json(path)
    if not isinstance(values, list) or not values:
        raise ValueError("jobs 文件须为非空列表")
    jobs = []
    for value in values:
        name, checkpoint = value["name"], value.get("checkpoint")
        if not name.replace("-", "").replace("_", "").replace(".", "").isalnum():
            raise ValueError(f"job 名须为安全目录名：{name}")
        if checkpoint is not None:
            checkpoint = Path(checkpoint).resolve()
            if not (checkpoint / "adapter_config.json").is_file():
                raise ValueError(f"只评 LoRA adapter 或底座：{checkpoint}")
            if read_json(checkpoint / "adapter_config.json")["r"] > LORA_RANKS[-1]:
                raise ValueError(f"adapter rank 超过 {LORA_RANKS[-1]}")
        destination = output / name
        if (destination / "predictions.jsonl").exists():
            raise ValueError(f"产物已存在，禁止覆盖：{destination}")
        jobs.append({"name": name, "checkpoint": checkpoint, "output": destination})
    if len({job["name"] for job in jobs}) != len(jobs):
        raise ValueError("job 名重复")
    return jobs


def max_lora_rank(adapters: list[dict[str, Any]]) -> int:
    """取各 adapter 秩的最大值，向上取到 vLLM 支持的档位（至少 64）。"""
    top = max(
        [64]
        + [
            read_json(job["checkpoint"] / "adapter_config.json")["r"]
            for job in adapters
            if job["checkpoint"] is not None
        ]
    )
    return next(rank for rank in LORA_RANKS if rank >= top)


def select_shard(items: list[Any], shard: tuple[int, int]) -> list[Any]:
    return items[shard[0] :: shard[1]]


def exam_path(args: argparse.Namespace) -> Path:
    """mid/all 解析到数据目录的 mid_exam.jsonl／exam.jsonl，其余视为路径。"""
    return input_path(args.input, args.data_dir)


def score_public(
    grader: Any, items: list[dict[str, Any]], raw_path: Path, target: Path
) -> dict[str, Any]:
    """用公共判分模块（默认 `eval.knowledge_exam`）的 grade_question／grade_question_loose 判分。

    未正常结束的回复两种口径都判错；summary 由公共 summarize 生成，含
    category／question_type／character 及 source_class／exam_skill／template_seen 分项。
    """
    lookup = {item["id"]: item for item in items}
    strict_rows, loose_rows, graded = [], [], []
    seen: set[str] = set()
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        identifier = raw["id"]
        if identifier not in lookup or identifier in seen:
            raise ValueError(f"重复或未知题目：{identifier}")
        seen.add(identifier)
        item = lookup[identifier]
        if raw["messages"] != grader.build_messages(item):
            raise ValueError("实际 messages 与 build_messages 不同")
        truncated = raw.get("finish_reason") not in (None, "stop")
        error = {"type": "response_error", "message": "回复未正常结束（截断或拒答）"}
        results = {}
        for mode, function in (
            ("strict", grader.grade_question),
            ("loose", grader.grade_question_loose),
        ):
            result = (
                {"correct": False, "parsed_answer": None, "error": error}
                if truncated
                else function(raw["content"], item)
            )
            results[mode] = result
        base = {
            "item": item,
            "usage": raw.get("usage"),
            "elapsed_seconds": 0.0,
        }
        strict_rows.append(
            {**base, "correct": results["strict"]["correct"],
             "error": results["strict"].get("error")}
        )  # fmt: skip
        loose_rows.append(
            {**base, "correct": results["loose"]["correct"],
             "error": results["loose"].get("error")}
        )  # fmt: skip
        graded.append({**raw, "item": item, "truncated": truncated, **results})
    summary = {
        "grader": f"{grader.__name__}.grade_question/grade_question_loose",
        "loose_grader_version": grader.LOOSE_GRADER_VERSION,
        "input": str(raw_path),
        "expected": len(items),
        "observed": len(graded),
        "complete": len(graded) == len(items),
        "truncated": sum(row["truncated"] for row in graded),
        "strict": grader.summarize(strict_rows),
        "loose": grader.summarize(loose_rows),
    }
    target.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    target.with_suffix(".graded.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in graded
        ),
        encoding="utf-8",
    )
    return summary


def worker(args: argparse.Namespace) -> None:
    if os.environ.get(CONTAINER_FLAG) != "1":
        raise ValueError("请通过 docker 子命令运行")
    vllm = import_module("vllm")
    lora_request = import_module("vllm.lora.request").LoRARequest
    source = exam_path(args)
    if args.grader in PUBLIC_GRADERS:
        grader = import_module(PUBLIC_GRADERS[args.grader])
        items = grader.load_questions(source)[: args.limit]
    else:
        grader, items = load_exam(source, args.data_dir, args.limit)
    items = select_shard(items, args.shard)
    jobs = load_jobs(args.jobs_file, args.output)
    adapters = [job for job in jobs if job["checkpoint"] is not None]
    load_started = time.perf_counter()
    engine = vllm.LLM(
        model=str(args.base_model),
        dtype="bfloat16",
        tensor_parallel_size=1,
        enable_lora=bool(adapters),
        max_lora_rank=max_lora_rank(adapters),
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
    tokens = [
        tokenizer.apply_chat_template(
            message, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        for message in messages
    ]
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
        "generation_config": "vllm",
        "seed": 20261116,
        "temperature": 0,
        "top_p": 1,
        "top_k": -1,
        "max_tokens": 1024,
        "max_num_seqs": args.max_num_seqs,
        "max_loras": args.max_loras,
        "enforce_eager": args.enforce_eager,
        "cross_adapter_batching": True,
        "jobs": len(jobs),
        "prompts": len(prompts),
        "shard": f"{args.shard[0]}/{args.shard[1]}",
        "physical_gpu": args.gpu,
        "grader": args.grader,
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
        if args.shard[1] == 1 and args.grader in PUBLIC_GRADERS:
            summary = score_public(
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


def merge(args: argparse.Namespace) -> None:
    """合并各 shard 的同名 job 预测，并按完整题集判分。"""
    source = exam_path(args)
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output / "predictions.jsonl"
    if raw.exists():
        raise ValueError("合并产物已存在")
    lines = []
    for shard in args.shards:
        lines += (shard / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.grader in PUBLIC_GRADERS:
        grader = import_module(PUBLIC_GRADERS[args.grader])
        summary = score_public(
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
                "complete": summary["complete"],
            }
        )
    )


def docker_command(args: argparse.Namespace) -> list[str]:
    if args.gpu in FORBIDDEN_GPUS or args.gpu < 0:
        raise ValueError(f"GPU{args.gpu} 不允许使用")
    if not args.output.resolve().is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("评测输出须位于 outputs 内")
    name = f"sts2-knowledge-fast-g{args.gpu}-{os.getpid()}"
    command = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--name",
        name,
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
        CONTAINER_FLAG: "1",
        "HOME": "/tmp",
        "USER": os.environ.get("USER", "sts2"),
    }.items():
        command += ["-e", f"{key}={value}"]
    for path, mode in ((ROOT, "ro"), (ROOT / "outputs", "rw")):
        command += ["-v", f"{path}:{path}:{mode}"]
    command += [
        IMAGE,
        "-m",
        "train.sft.knowledge_fast_eval",
        "worker",
        "--gpu",
        str(args.gpu),
        "--data-dir",
        str(args.data_dir.resolve()),
        "--input",
        args.input,
        "--base-model",
        str(args.base_model.resolve()),
        "--jobs-file",
        str(args.jobs_file.resolve()),
        "--output",
        str(args.output.resolve()),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-loras",
        str(args.max_loras),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--shard",
        f"{args.shard[0]}/{args.shard[1]}",
        "--grader",
        args.grader,
    ]
    if args.enforce_eager:
        command.append("--enforce-eager")
    if args.limit:
        command += ["--limit", str(args.limit)]
    return command


def require_free_memory(gpu: int, needed_mib: int) -> None:
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    used, total = (int(value) for value in result.stdout.split(","))
    if total - used < needed_mib:
        raise ValueError(f"GPU{gpu} 剩余显存 {total - used} MiB 不足 {needed_mib}")


def run_docker(args: argparse.Namespace) -> int:
    command = docker_command(args)
    load_jobs(args.jobs_file, args.output)
    require_free_memory(args.gpu, int(81920 * args.gpu_memory_utilization) + 1024)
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
    for name in ("worker", "docker", "merge"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT / "input")
        sub.add_argument("--input", default="mid", help="mid/all 或 JSONL 路径")
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument(
            "--grader",
            choices=("frozen-r1", *PUBLIC_GRADERS),
            default="frozen-r1",
            help="frozen-r1：第一轮冻结评分（默认）；public：eval.knowledge_exam 新协议与分项；"
            "robust：稳健性题库 eval.robust_exam；general：通用回归集 eval.general_regression",
        )
        if name == "merge":
            sub.add_argument("--shards", type=Path, nargs="+", required=True)
            continue
        sub.add_argument("--gpu", type=int, required=True)
        sub.add_argument("--jobs-file", type=Path, required=True)
        sub.add_argument(
            "--base-model", type=Path, default=ROOT / "models/Qwen3-4B-Instruct-2507"
        )
        sub.add_argument("--max-num-seqs", type=int, default=256)
        sub.add_argument("--max-loras", type=int, default=8)
        sub.add_argument("--max-model-len", type=int, default=8192)
        sub.add_argument("--gpu-memory-utilization", type=float, default=0.85)
        sub.add_argument("--enforce-eager", action="store_true")
        sub.add_argument("--limit", type=int)
        sub.add_argument("--shard", type=parse_shard, default=(0, 1))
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
