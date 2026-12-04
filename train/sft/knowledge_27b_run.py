"""27B 知识训练一键入口：多卡 DDP 训练（可断点续训）＋中途集评全部快照＋全量评末步＋汇总。

训练：`torchrun` 在 `--gpus` 上启动 `knowledge_27b`（单卡时直接运行）；产物目录已有可续训快照时自动 `--resume auto`。
评测：训练结束后在同一组卡上按 `--shard i/n` 分片，每张卡一次加载底座与全部快照 adapter（vLLM 多 LoRA），
先评中途集（全部快照），再评全量（末步），分片合并后用公共判分。给 `--mid-gpu` 时训练期间在该卡上逐个评新快照。

uv run python -m train.sft.knowledge_27b_run --data-dir data/knowledge/v0/merged_v5 \\
  --mixture data/knowledge/v0/merged_v5/mixtures/all_full__qa_entity_code.json \\
  --output outputs/sft/<run> --gpus 0,1,2,3 --epochs 2
其余训练参数放在 `--` 之后原样传给 knowledge_27b（如 `-- --checkpoint-layers 0.5`）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_GPUS = frozenset({5})
RECOMMENDED = {
    "learning_rate": 1e-4,
    "epochs": 2.0,
    "tokens_per_microbatch": 4096,
    "lora_r": 64,
    "validation_fraction": 0.02,
    "validation_every_steps": 200,
    "save_every_epochs": 0.5,
    "seed": 42,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--mixture", help="混合清单 JSON；不给则用 --dataset-config 全量"
    )
    parser.add_argument("--dataset-config", default="qa_entity_code")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", required=True, help="逗号分隔，例如 0,1,2,3")
    parser.add_argument(
        "--mid-gpu", type=int, help="训练期间评新快照的卡（不在 --gpus 内）"
    )
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--no-full-eval", action="store_true")
    parser.add_argument("--exam-data-dir", help="题库目录（默认同 --data-dir）")
    for key, value in RECOMMENDED.items():
        parser.add_argument(
            "--" + key.replace("_", "-"), type=type(value), default=value
        )
    args = parser.parse_args(argv)
    args.extra = extra
    args.gpu_list = [int(v) for v in args.gpus.split(",") if v.strip()]
    if not args.gpu_list or len(set(args.gpu_list)) != len(args.gpu_list):
        raise ValueError("--gpus 须为非空且不重复")
    if FORBIDDEN_GPUS & set(args.gpu_list) or args.mid_gpu in FORBIDDEN_GPUS:
        raise ValueError("GPU5 为 4B 推理主服务，不允许使用")
    if args.mid_gpu is not None and args.mid_gpu in args.gpu_list:
        raise ValueError("--mid-gpu 不能与训练卡重叠")
    return args


def train_command(args: argparse.Namespace, run: Path) -> list[str]:
    python = ["uv", "run", "--project", "train/sft27b", "python"]
    n = len(args.gpu_list)
    launcher = (
        ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={n}", "-m"]
        if n > 1
        else ["-m"]
    )
    command = python + launcher + [
        "train.sft.knowledge_27b",
        "--data-dir", args.data_dir,
        "--dataset-config", args.dataset_config,
        "--output", str(run),
    ]  # fmt: skip
    if args.mixture:
        command += ["--mixture", args.mixture]
    for key in RECOMMENDED:
        command += ["--" + key.replace("_", "-"), str(getattr(args, key))]
    if any(run.glob("checkpoint-*/trainer_state.pt")):
        command += ["--resume", "auto"]
    return command + args.extra


def eval_command(
    gpu: int, jobs: Path, output: Path, exam: str, data_dir: str, shard: tuple[int, int]
) -> list[str]:
    return [
        "uv", "run", "python", "-m", "train.sft.knowledge_27b_eval", "docker",
        "--gpu", str(gpu), "--grader", "public", "--data-dir", data_dir,
        "--input", exam, "--jobs-file", str(jobs), "--output", str(output),
        "--max-loras", "2", "--shard", f"{shard[0]}/{shard[1]}",
    ]  # fmt: skip


def snapshot_jobs(run: Path) -> list[dict[str, str]]:
    paths = sorted(
        (p.parent for p in run.glob("*/snapshot-ready.json")),
        key=lambda p: (
            p.name == "final",
            int(p.name.split("-")[-1]) if "-" in p.name else 0,
        ),
    )
    return [{"name": p.name, "checkpoint": str(p.resolve())} for p in paths]


def sharded_eval(
    args: argparse.Namespace,
    root: Path,
    jobs: list[dict[str, str]],
    exam: str,
    name: str,
    log: Any,
) -> None:
    """在训练卡上按分片并行评测，再逐 job 合并判分。"""
    data_dir = args.exam_data_dir or args.data_dir
    gpus = args.gpu_list
    jobs_file = root / "evals" / f"{name}.jobs.json"
    jobs_file.parent.mkdir(parents=True, exist_ok=True)
    jobs_file.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    procs = []
    for index, gpu in enumerate(gpus):
        out = root / "evals" / f"{name}.shard{index}"
        if (out / jobs[-1]["name"] / "DONE.json").exists():
            continue
        stream = (root / "logs" / f"{name}.shard{index}.log").open("w")
        procs.append(subprocess.Popen(
            eval_command(gpu, jobs_file, out, exam, data_dir, (index, len(gpus))),
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
        ))  # fmt: skip
    for proc in procs:
        if proc.wait() != 0:
            raise RuntimeError(f"{name} 分片评测失败，见 logs/{name}.shard*.log")
    for job in jobs:
        out = root / "evals" / name / job["name"]
        if (out / "summary.json").exists():
            continue
        shards = [
            str(root / "evals" / f"{name}.shard{i}" / job["name"])
            for i in range(len(gpus))
        ]
        subprocess.run(
            ["uv", "run", "python", "-m", "train.sft.knowledge_27b_eval", "merge", "--grader", "public",
             "--data-dir", data_dir, "--input", exam, "--output", str(out), "--shards", *shards],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
        )  # fmt: skip


def mid_watcher(
    args: argparse.Namespace, root: Path, run: Path, stop: threading.Event
) -> None:
    """训练期间在 --mid-gpu 上逐个评新快照（单卡、单分片）。"""
    done: set[str] = set()
    data_dir = args.exam_data_dir or args.data_dir
    while True:
        pending = [
            j
            for j in snapshot_jobs(run)
            if j["name"] not in done and j["name"] != "final"
        ]
        if not pending and stop.is_set():
            return
        for job in pending:
            jobs_file = root / "evals" / f"mid-{job['name']}.jobs.json"
            jobs_file.write_text(json.dumps([job]), encoding="utf-8")
            with (root / "logs" / f"mid-{job['name']}.log").open("w") as stream:
                subprocess.run(
                    eval_command(args.mid_gpu, jobs_file, root / "evals" / "mid", "mid", data_dir, (0, 1)),
                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False,
                )  # fmt: skip
            done.add(job["name"])
        stop.wait(60)


def score(summary: Path) -> dict[str, Any] | None:
    if not summary.exists():
        return None
    s = json.loads(summary.read_text(encoding="utf-8"))
    return {
        "n": s["strict"]["total"],
        "strict": s["strict"]["correct"],
        "loose": s["loose"]["correct"],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = (ROOT / args.output).resolve()
    run = root / "run"
    (root / "logs").mkdir(parents=True, exist_ok=True)
    log = (root / "logs" / "driver.log").open("a")
    started = time.perf_counter()
    stop = threading.Event()
    watcher = None
    if args.mid_gpu is not None and not args.no_eval:
        (root / "evals").mkdir(exist_ok=True)
        watcher = threading.Thread(target=mid_watcher, args=(args, root, run, stop))
        watcher.start()
    if not (run / "training-report.json").exists():
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, args.gpu_list)),
            "OMP_NUM_THREADS": "8",
        }
        with (root / "logs" / "train.log").open("a") as stream:
            code = subprocess.run(
                train_command(args, run),
                check=False,
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            ).returncode
        if code != 0:
            stop.set()
            if watcher:
                watcher.join()
            print(
                f"训练失败（{code}），见 {root}/logs/train.log；重跑同一命令即从最新快照续训",
                file=sys.stderr,
            )
            return 1
    trained = time.perf_counter()
    stop.set()
    if watcher:
        watcher.join()
    if not args.no_eval:
        jobs = snapshot_jobs(run)
        if watcher is None:
            sharded_eval(args, root, jobs, "mid", "mid", log)
        else:
            sharded_eval(args, root, jobs[-1:], "mid", "mid-final", log)
        if not args.no_full_eval:
            sharded_eval(args, root, jobs[-1:], "all", "full", log)
    report = json.loads((run / "training-report.json").read_text(encoding="utf-8"))
    spe = report["plan"]["steps_per_epoch"]
    curve = []
    for d in sorted((root / "evals").glob("mid*/*/summary.json")):
        if ".shard" in d.parent.parent.name:
            continue
        name = d.parent.name
        step = (
            report["plan"]["run_steps"] if name == "final" else int(name.split("-")[1])
        )
        curve.append({"step": step, "epoch": round(step / spe, 3), **(score(d) or {})})
    curve.sort(key=lambda r: r["step"])
    summary = {
        "args": {k: v for k, v in vars(args).items()},
        "train_minutes": (trained - started) / 60,
        "eval_minutes": (time.perf_counter() - trained) / 60,
        "world_size": report.get("world_size", 1),
        "throughput": report["throughput"],
        "validation": report["validation_history"],
        "mid_curve": curve,
        "full_final": score(root / "evals" / "full" / "final" / "summary.json"),
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: summary[k] for k in ("train_minutes", "eval_minutes", "full_final")},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
