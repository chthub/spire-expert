"""一条命令：三个数据配置并行 LoRA 训练（knowledge_fast）＋vLLM 闭卷评测＋汇总表。

每个配置占 `--gpus-per-run` 张卡（>1 时用 torchrun DDP），配置之间按卡并行；训练结束后在
同组首卡上一次评完全部快照的中途2000题，再评 final 的全量题，最后写 summary.{json,md}。
评测题集、判分与第一轮相同（`knowledge_fast_eval` 复用冻结 grader）。

uv run python -m train.sft.knowledge_fast_run --data-dir data/knowledge/v0/full_v2 \\
  --output outputs/sft/knowledge-fast-XXX --gpus 0,1,2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from train.sft.knowledge_data import DATASET_CONFIGS

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_GPUS = frozenset({5})
TRAINER_PYTHON = ROOT / "train/sft/.venv/bin/python"
RECOMMENDED = {
    "learning_rate": 2e-4,
    "epochs": 3.0,
    "tokens_per_microbatch": 4096,
    "warmup_ratio": 0.05,
    "max_grad_norm": 1.0,
    "lora_r": 64,
    "validation_fraction": 0.02,
    "save_every_epochs": 0.5,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", required=True, help="逗号分隔，例如 0,1,2")
    parser.add_argument("--gpus-per-run", type=int, default=1)
    parser.add_argument(
        "--configs", default=",".join(DATASET_CONFIGS), help="逗号分隔的数据配置"
    )
    for key, value in RECOMMENDED.items():
        parser.add_argument(
            "--" + key.replace("_", "-"), type=type(value), default=value
        )
    parser.add_argument("--no-full-eval", action="store_true")
    args = parser.parse_args(argv)
    args.gpu_list = [int(value) for value in args.gpus.split(",") if value.strip()]
    args.config_list = [value for value in args.configs.split(",") if value.strip()]
    if not args.gpu_list or len(set(args.gpu_list)) != len(args.gpu_list):
        raise ValueError("--gpus 须为非空且不重复")
    if FORBIDDEN_GPUS & set(args.gpu_list):
        raise ValueError("GPU5 为推理主服务，禁止使用")
    if any(config not in DATASET_CONFIGS for config in args.config_list):
        raise ValueError(f"未知配置；可选 {sorted(DATASET_CONFIGS)}")
    if args.gpus_per_run < 1 or len(args.gpu_list) < args.gpus_per_run:
        raise ValueError("可用卡数少于 --gpus-per-run")
    return args


def gpu_groups(gpus: list[int], per_run: int) -> list[list[int]]:
    return [
        gpus[start : start + per_run]
        for start in range(0, len(gpus) - per_run + 1, per_run)
    ]


def train_command(
    args: argparse.Namespace, config: str, group: list[int], run: Path
) -> list[str]:
    launcher = (
        [
            str(TRAINER_PYTHON),
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={len(group)}",
        ]
        if len(group) > 1
        else [str(TRAINER_PYTHON)]
    )
    return launcher + [
        "-m", "train.sft.knowledge_fast",
        "--data-dir", args.data_dir,
        "--dataset-config", config,
        "--output", str(run),
        "--learning-rate", str(args.learning_rate),
        "--epochs", str(args.epochs),
        "--tokens-per-microbatch", str(args.tokens_per_microbatch),
        "--warmup-ratio", str(args.warmup_ratio),
        "--max-grad-norm", str(args.max_grad_norm),
        "--lora-r", str(args.lora_r),
        "--validation-fraction", str(args.validation_fraction),
        "--validation-every-steps", "60",
        "--save-every-epochs", str(args.save_every_epochs),
        "--compile",
    ]  # fmt: skip


def eval_command(gpu: int, jobs: Path, output: Path, exam: str) -> list[str]:
    return [
        sys.executable, "-m", "train.sft.knowledge_fast_eval", "docker",
        "--gpu", str(gpu), "--input", exam, "--jobs-file", str(jobs),
        "--output", str(output),
    ]  # fmt: skip


def snapshot_jobs(run: Path) -> list[dict[str, str]]:
    checkpoints = sorted(
        (path for path in run.iterdir() if path.name.startswith("checkpoint-")),
        key=lambda path: int(path.name.split("-")[1]),
    )
    return [
        {"name": path.name, "checkpoint": str(path.resolve())} for path in checkpoints
    ] + [{"name": "final", "checkpoint": str((run / "final").resolve())}]


def is_nonzero_calculation(item: dict[str, Any]) -> bool:
    """与稳定性报告同口径：upgrade/hp_change 且参考答案为非零数值。"""
    answer = item["answer"]
    return (
        item.get("question_type") in ("upgrade", "hp_change")
        and type(answer) in (int, float)
        and answer != 0
    )


def graded_scores(summary_path: Path) -> dict[str, Any]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in summary_path.with_suffix(".graded.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    nonzero = [row for row in rows if is_nonzero_calculation(row["item"])]
    return {
        "total": len(rows),
        "strict": summary["strict"]["correct"],
        "loose": summary["loose"]["correct"],
        "truncated": summary["truncated"],
        "nonzero_total": len(nonzero),
        "nonzero_strict": sum(row["strict"]["correct"] for row in nonzero),
        "nonzero_loose": sum(row["loose"]["correct"] for row in nonzero),
    }


def run_one(
    args: argparse.Namespace, config: str, group: list[int], root: Path, log: Any
) -> dict[str, Any]:
    run = root / "runs" / config
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, group)),
        "OMP_NUM_THREADS": "8",
    }
    started = time.perf_counter()
    with (root / f"{config}.train.log").open("w") as stream:
        subprocess.run(
            train_command(args, config, group, run), cwd=ROOT, env=environment,
            stdout=stream, stderr=subprocess.STDOUT, check=True,
        )  # fmt: skip
    trained = time.perf_counter()
    jobs = root / "evals" / f"{config}.mid.jobs.json"
    jobs.parent.mkdir(parents=True, exist_ok=True)
    jobs.write_text(json.dumps(snapshot_jobs(run), indent=1), encoding="utf-8")
    with (root / f"{config}.eval.log").open("w") as stream:
        subprocess.run(
            eval_command(group[0], jobs, root / "evals" / config, "mid"), cwd=ROOT,
            stdout=stream, stderr=subprocess.STDOUT, check=True,
        )  # fmt: skip
        if not args.no_full_eval:
            full = root / "evals" / f"{config}.full.jobs.json"
            full.write_text(json.dumps(snapshot_jobs(run)[-1:]), encoding="utf-8")
            subprocess.run(
                eval_command(group[0], full, root / "evals" / f"{config}-full", "all"),
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True,
            )  # fmt: skip
    evaluated = time.perf_counter()
    report = json.loads((run / "training-report.json").read_text(encoding="utf-8"))
    steps_per_epoch = report["plan"]["steps_per_epoch"]
    curve = []
    for summary in sorted((root / "evals" / config).glob("*/summary.json")):
        name = summary.parent.name
        step = (
            report["plan"]["run_steps"] if name == "final" else int(name.split("-")[1])
        )
        curve.append(
            {"step": step, "epoch": step / steps_per_epoch, **graded_scores(summary)}
        )
    curve.sort(key=lambda point: point["step"])
    result = {
        "config": config,
        "gpus": group,
        "train_minutes": (trained - started) / 60,
        "eval_minutes": (evaluated - trained) / 60,
        "input_tokens_per_second": report["throughput"]["input_tokens_per_second"],
        "validation": report["validation_history"],
        "mid_curve": curve,
        "mid_best": max(curve, key=lambda point: (point["loose"], -point["step"])),
        "mid_final": curve[-1],
        "full_final": None
        if args.no_full_eval
        else graded_scores(
            root / "evals" / f"{config}-full" / "final" / "summary.json"
        ),
    }
    print(
        json.dumps({"config": config, "done": True}, ensure_ascii=False),
        file=log,
        flush=True,
    )
    return result


def markdown(results: list[dict[str, Any]], wall_minutes: float) -> str:
    lines = [
        f"总墙钟 {wall_minutes:.1f} 分钟。中途集 2000 题；全量 23668 题；非零计算题口径同稳定性报告。",
        "",
        "| 配置 | 训练分 | 评测分 | token/s | 最佳(轮) 严格/宽松 | 末步 严格/宽松 | 全量末步 严格/宽松 | 全量非零计算 严格 |",
        "| --- | ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    for r in results:
        best, last, full = r["mid_best"], r["mid_final"], r["full_final"]
        full_text = f"{full['strict']}/{full['loose']}" if full else "—"
        nonzero = f"{full['nonzero_strict']}/{full['nonzero_total']}" if full else "—"
        lines.append(
            f"| {r['config']} | {r['train_minutes']:.1f} | {r['eval_minutes']:.1f} | "
            f"{r['input_tokens_per_second']:.0f} | {best['strict']}/{best['loose']}({best['epoch']:.2f}) | "
            f"{last['strict']}/{last['loose']} | {full_text} | {nonzero} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = (ROOT / args.output).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("产物目录非空，拒绝覆盖")
    root.mkdir(parents=True)
    groups = gpu_groups(args.gpu_list, args.gpus_per_run)
    queue = list(args.config_list)
    lock = threading.Lock()
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    started = time.perf_counter()

    def worker(group: list[int]) -> None:
        while True:
            with lock:
                if not queue or errors:
                    return
                config = queue.pop(0)
            try:
                result = run_one(args, config, group, root, sys.stdout)
                with lock:
                    results.append(result)
            except (
                subprocess.CalledProcessError,
                OSError,
                ValueError,
                KeyError,
            ) as exc:
                with lock:
                    errors.append(f"{config}: {exc}")

    threads = [threading.Thread(target=worker, args=(group,)) for group in groups]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = (time.perf_counter() - started) / 60
    results.sort(key=lambda result: args.config_list.index(result["config"]))
    payload = {"args": {k: v for k, v in vars(args).items()}, "wall_minutes": wall,
               "results": results, "errors": errors}  # fmt: skip
    (root / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (root / "summary.md").write_text(markdown(results, wall), encoding="utf-8")
    print((root / "summary.md").read_text(encoding="utf-8"))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0 if math.isfinite(wall) else 1


if __name__ == "__main__":
    raise SystemExit(main())
