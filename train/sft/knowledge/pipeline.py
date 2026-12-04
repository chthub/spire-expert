"""一键四组：未训练底座＋三个 manifest 配置，每组训练后离线评测。

uv run python -m train.sft.knowledge.pipeline --data-dir DATA --gpus 0,1,2 \
    --method lora --output OUT --max-steps 2
默认先在第一张分配 GPU 评测离线底座，再按分配 GPU 数量排队训练及评测。
单卡串行，双卡复用先空闲的卡，三卡并行；同一 GPU 的训练＋评测链不重叠。
--baseline endpoint 使用既有 18101 服务，底座与 GPU 作业同时开始。
只管理本次创建的子进程组；任一作业失败或收到中断即停止其他自建进程。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from eval import knowledge_exam as exam
from train.sft.knowledge.predict import (
    ROOT,
    default_exam_inputs,
    load_training_entities,
)

DATASET_CONFIGS = ("qa_only", "qa_entity_code", "qa_entity_engine_code")
DEFAULT_PYTHON = ROOT / "train/sft/.venv/bin/python"


def parse_gpus(value: str) -> list[int]:
    try:
        gpus = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise ValueError("gpus 必须为 0、1、2 的非空唯一子集") from exc
    if not gpus or len(set(gpus)) != len(gpus) or not set(gpus) <= {0, 1, 2}:
        raise ValueError("必须显式分配 0、1、2 的非空唯一子集；禁止使用 3—7")
    return gpus


def check_idle_gpus(gpus: list[int]) -> list[dict[str, Any]]:
    """同时检查显存、利用率及计算进程；查询不会加载 CUDA 或改动 GPU。"""
    # 独立调用也不允许绕过 CLI 的 GPU 白名单。
    parse_gpus(",".join(map(str, gpus)))
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=15,
    )
    processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=15,
    )
    active = {
        row[0].strip()
        for row in csv.reader(processes.stdout.splitlines())
        if len(row) >= 2 and row[1].strip().isdigit()
    }
    available = {}
    for row in csv.reader(query.stdout.splitlines()):
        if len(row) != 4:
            raise ValueError("nvidia-smi 返回了无法解析的 GPU 数据")
        index, uuid, memory, utilization = [cell.strip() for cell in row]
        available[int(index)] = {
            "index": int(index),
            "uuid": uuid,
            "memory_used_mib": int(memory),
            "utilization_percent": int(utilization),
            "has_compute_process": uuid in active,
        }
    selected = []
    for gpu in gpus:
        if gpu not in available:
            raise ValueError(f"GPU {gpu} 不存在")
        status = available[gpu]
        if (
            status["memory_used_mib"] > 64
            or status["utilization_percent"] != 0
            or status["has_compute_process"]
        ):
            raise ValueError(f"分配 GPU {gpu} 未空闲：{status}；未启动任何任务")
        selected.append(status)
    return selected


def wait_for_idle_gpus(
    gpus: list[int], timeout: float = 5.0, poll_seconds: float = 0.5
) -> list[dict[str, Any]]:
    """仅用于自有 baseline 退出后的交接，等待显存释放及历史利用率采样刷新。"""
    if not all(math.isfinite(value) and value > 0 for value in (timeout, poll_seconds)):
        raise ValueError("GPU 交接等待时间与检查间隔必须为有限正数")
    deadline = time.monotonic() + timeout
    while True:
        try:
            return check_idle_gpus(gpus)
        except ValueError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError(
                    f"GPU 交接等待 {timeout:g} 秒后仍未空闲：{exc}"
                ) from exc
            time.sleep(min(poll_seconds, remaining))


@dataclass
class Job:
    name: str
    commands: list[list[str]]
    env: dict[str, str]
    log_dir: Path


def stop_children(processes: list[subprocess.Popen[bytes]]) -> None:
    """只向 start_new_session 创建的自有进程组发信号，包括 torch 子进程。"""
    # 即使 leader 已退出，也需要清理同一进程组中的遗留 worker。
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 5
    for process in processes:
        try:
            process.wait(timeout=max(0.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_jobs(jobs: list[Job], poll_seconds: float = 0.2) -> None:
    """GPU 按先空闲先分配，整条训练＋评测链独占一张卡；CPU 作业不占卡。"""
    running: dict[int, tuple[subprocess.Popen[bytes], TextIO, int]] = {}
    children: list[subprocess.Popen[bytes]] = []
    requested = [job.env.get("CUDA_VISIBLE_DEVICES", "") for job in jobs]
    gpu_pool = list(dict.fromkeys(gpu for gpu in requested if gpu))
    pending = list(range(len(jobs)))
    assigned: dict[int, str] = {}
    busy: set[str] = set()

    def launch(index: int, step: int) -> None:
        job = jobs[index]
        job.log_dir.mkdir(parents=True, exist_ok=True)
        if step == 0:
            (job.log_dir / "gpu.json").write_text(
                json.dumps(
                    {"CUDA_VISIBLE_DEVICES": job.env.get("CUDA_VISIBLE_DEVICES", "")}
                )
                + "\n",
                encoding="utf-8",
            )
        log = (job.log_dir / f"{step:02d}.log").open("w", encoding="utf-8")
        try:
            process = subprocess.Popen(
                job.commands[step],
                cwd=ROOT,
                env=job.env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            log.close()
            raise
        children.append(process)
        running[index] = process, log, step

    def dispatch() -> None:
        for index in list(pending):
            if requested[index]:
                gpu = next((value for value in gpu_pool if value not in busy), None)
                if gpu is None:
                    continue
                jobs[index].env = {**jobs[index].env, "CUDA_VISIBLE_DEVICES": gpu}
                assigned[index] = gpu
                busy.add(gpu)
            launch(index, 0)
            pending.remove(index)

    try:
        for job in jobs:
            if not job.commands:
                raise ValueError(f"空作业：{job.name}")
        while pending or running:
            completed = []
            for index, (process, log, step) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[index]
                if code != 0:
                    raise RuntimeError(
                        f"作业 {jobs[index].name} 第 {step + 1} 步失败（退出码 {code}），"
                        f"日志：{jobs[index].log_dir / f'{step:02d}.log'}"
                    )
                children.remove(process)
                completed.append((index, step + 1))
            # 先确认所有现存作业无失败，再启动后续步骤。
            for index, step in completed:
                if step < len(jobs[index].commands):
                    launch(index, step)
                elif index in assigned:
                    busy.remove(assigned.pop(index))
            dispatch()
            if running:
                time.sleep(poll_seconds)
    except BaseException:
        stop_children(children)
        raise
    finally:
        for _, log, _ in running.values():
            log.close()


def write_periodic_spec(
    data_dir: Path, output: Path, python: Path, limit: int | None = None
) -> Path:
    """中途只生成闭卷题，不重复生成全量训练问答，也不把答案传入训练进程。"""
    inputs, _ = default_exam_inputs(data_dir)
    rows = [
        {
            "id": item["id"],
            "messages": exam.build_messages(item),
            "max_new_tokens": 1024,
        }
        for path in inputs
        for item in exam.load_questions(path)[:limit]
    ]
    spec = {
        "schema_version": 1,
        "sets": {"exam": rows},
        "score_command": [
            str(python.absolute()),
            "-m",
            "train.sft.knowledge.retention",
            "score",
            "--data-dir",
            str(data_dir.resolve()),
            "--input",
            "{input}",
            "--output",
            "{output}",
        ],
    }
    output.write_text(
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output


def make_jobs(
    args: argparse.Namespace, gpus: list[int], model: Path
) -> tuple[Job, list[Job]]:
    # 保留 .venv/bin/python 符号链接路径；resolve 会绕过 pyvenv.cfg 并丢失隔离依赖。
    python = str(args.python.absolute())
    common = [
        python,
        "-m",
        "train.sft.knowledge.predict",
        "--data-dir",
        str(args.data_dir.resolve()),
        "--model",
        str(model),
        "--batch-size",
        str(args.batch_size),
        "--max-new-tokens",
        str(args.max_new_tokens),
    ]
    if args.limit is not None:
        common += ["--limit", str(args.limit)]

    def environment(gpu: int | None) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            CUDA_VISIBLE_DEVICES=str(gpu) if gpu is not None else "",
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="4",
        )
        return env

    base_dir = args.output / "base"
    base_command = common + [
        "--dataset-config",
        args.baseline_dataset_config,
        "--output",
        str(base_dir / "eval"),
    ]
    if args.baseline == "endpoint":
        base_command += [
            "--base-url",
            args.base_url,
            "--endpoint-model",
            args.endpoint_model,
            "--api-key-file",
            str(args.api_key_file.resolve()),
        ]
    baseline = Job(
        "base",
        [base_command],
        environment(gpus[0] if args.baseline == "offline" else None),
        base_dir / "logs",
    )
    jobs = []
    for index, config in enumerate(DATASET_CONFIGS):
        gpu = gpus[index % len(gpus)]
        group = args.output / config
        checkpoint = group / "checkpoint"
        train = [
            python,
            "-m",
            "train.sft.knowledge_train",
            "--data-dir",
            str(args.data_dir.resolve()),
            "--dataset-config",
            config,
            "--config",
            str(args.config.resolve()),
            "--output",
            str(checkpoint),
        ]
        if args.max_steps is not None:
            train += ["--max-steps", str(args.max_steps)]
        if args.epochs is not None:
            train += ["--epochs", str(args.epochs)]
        if getattr(args, "periodic_eval_spec", None) is not None:
            train += [
                "--periodic-eval-spec",
                str(args.periodic_eval_spec),
                "--eval-batch-size",
                str(args.eval_batch_size),
            ]
            if getattr(args, "save_best_checkpoint", False) and args.limit is None:
                train += ["--save-best-checkpoint"]
            if args.eval_every_steps:
                train += ["--eval-every-steps", str(args.eval_every_steps)]
            if args.eval_every_epochs is not None:
                train += ["--eval-every-epochs", str(args.eval_every_epochs)]
        predict = common + [
            "--dataset-config",
            config,
            "--checkpoint",
            str(checkpoint / "final"),
            "--output",
            str(group / "eval"),
        ]
        jobs.append(Job(config, [train, predict], environment(gpu), group / "logs"))
    return baseline, jobs


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# 四组知识闭卷评测",
        "",
        "包含未训练底座及三个训练配置，各可用题库分别计分；错误与截断题保留在正确率分母。",
        f"跳过的可选题库：{report['plan'].get('skipped_optional_exams', [])}（文件缺失）。",
        "实体出现仅按配置训练文件 metadata.entity_id；底座使用 baseline_dataset_config 作参考，不推断预训练知识。",
        "公共引擎题单列 content_scope=public_engine，与训练 ID 是否出现分别统计；无 ID 为 null。",
        "",
        "| 组别 | 题库 | 正确/总题数 | 正确率（分母=总题数） | 耗时秒 | 输入token | 输出token | 峰值allocated GiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, payload in report["groups"].items():
        for name, summary in payload["exams"].items():
            accuracy = summary["accuracy"]
            rate = f"{accuracy:.2%}" if accuracy is not None else "缺失"
            peak = summary.get("peak_cuda_allocated_bytes")
            memory = f"{peak / 1024**3:.3f}" if peak is not None else "缺失"
            usage = summary["usage"]
            lines.append(
                f"| {group} | {name} | {summary['correct']}/{summary['total']} | {rate} | "
                f"{summary['wall_seconds']:.3f} | {usage['prompt_tokens']} | "
                f"{usage['completion_tokens']} | {memory} |"
            )
    training_reports = report.get("training") or {}
    if training_reports:
        lines += [
            "",
            "## 训练汇总",
            "",
            "| 组别 | optimizer steps | epochs completed | training秒 | input tok/s | supervised tok/s | allocated峰值 GiB | reserved峰值 GiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]

        def number(value: Any, scale: int = 1) -> str:
            return "缺失" if value is None else f"{value / scale:.3f}"

        for group, training in training_reports.items():
            ranks = training.get("ranks", [])
            allocated = max(
                (
                    rank["peak_gpu_memory_allocated_bytes"]
                    for rank in ranks
                    if rank.get("peak_gpu_memory_allocated_bytes") is not None
                ),
                default=training.get("peak_gpu_memory_bytes"),
            )
            reserved = max(
                (
                    rank["peak_gpu_memory_reserved_bytes"]
                    for rank in ranks
                    if rank.get("peak_gpu_memory_reserved_bytes") is not None
                ),
                default=None,
            )
            throughput = training.get("throughput", {})
            steps = training.get("optimizer_steps")
            lines.append(
                f"| {group} | {steps if steps is not None else '缺失'} | "
                f"{number(training.get('epochs_completed'))} | "
                f"{number(training.get('runtime_seconds', {}).get('training'))} | "
                f"{number(throughput.get('input_tokens_per_second'))} | "
                f"{number(throughput.get('supervised_tokens_per_second'))} | "
                f"{number(allocated, 1024**3)} | {number(reserved, 1024**3)} |"
            )
        lines += [
            "",
            "训练吞吐的分母为 training 秒；epochs 为实际完成轮数。显存取各 rank 峰值的最大值，不加和；缺失记为缺失。",
            "",
        ]
    lines += ["", "## 分类汇总", ""]
    for group, payload in report["groups"].items():
        for name, summary in payload["exams"].items():
            lines += [f"### {group} / {name}", ""]
            for dimension in (
                "category",
                "question_type",
                "training_entity_seen",
                "content_scope",
            ):
                lines += [
                    f"按 `{dimension}`：",
                    "",
                    "| 类别 | 正确/总题数 | 正确率（分母=本类总题数） |",
                    "|---|---:|---:|",
                ]
                for row in summary[f"by_{dimension}"]:
                    accuracy = row["accuracy"]
                    rate = f"{accuracy:.2%}" if accuracy is not None else "缺失"
                    lines.append(
                        f"| {row[dimension]} | {row['correct']}/{row['total']} | {rate} |"
                    )
                lines.append("")
    lines += [
        "token 缺失显示 None；HTTP 峰值显存不可测，显示缺失。",
        "离线逐题耗时为同一批耗时均分；显存为模型加载及截至该题库的进程峰值。",
        "JSON 保留全部逐维及交叉分组统计，逐题 JSONL 另存于各组 eval/。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--gpus",
        required=True,
        help="显式指定 0—2 的非空唯一子集，如 0 或 0,2；不碰 3—7",
    )
    parser.add_argument("--method", choices=("lora", "full"), required=True)
    parser.add_argument("--output", type=Path, help="新的产物目录；不得非空")
    parser.add_argument(
        "--config", type=Path, help="默认 train/sft/configs/knowledge_METHOD.json"
    )
    parser.add_argument(
        "--python", type=Path, default=DEFAULT_PYTHON, help="隔离训练环境 Python"
    )
    parser.add_argument("--max-steps", type=int, help="传递给三个训练子进程")
    parser.add_argument("--epochs", type=float, help="传递给三个训练子进程")
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=500,
        help="每N个optimizer step生成闭卷曲线；0关闭step周期",
    )
    parser.add_argument(
        "--eval-every-epochs", type=float, help="可选：每N轮生成闭卷曲线"
    )
    parser.add_argument(
        "--eval-batch-size", type=int, default=4, help="训练内生成批量，1—4"
    )
    parser.add_argument(
        "--save-best-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="周期评测严格成绩超过基线/历史最佳时另存best权重；最终表仍评final",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, help="每份题库最多评测题数，仅供验收")
    parser.add_argument(
        "--baseline", choices=("offline", "endpoint"), default="offline"
    )
    parser.add_argument(
        "--baseline-dataset-config",
        choices=DATASET_CONFIGS,
        default="qa_entity_engine_code",
        help="底座实体分组的训练文件参考配置，不训练底座",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:18101/v1")
    parser.add_argument("--endpoint-model", default="qwen3-4b-instruct-2507")
    parser.add_argument(
        "--api-key-file",
        type=Path,
        default=ROOT / "runtime/qwen4b/secrets/api-key",
    )
    args = parser.parse_args(argv)
    if args.eval_every_steps < 0 or not 1 <= args.eval_batch_size <= 4:
        parser.error("eval-every-steps 须非负，eval-batch-size 须在1—4内")
    if args.eval_every_epochs is not None and (
        not math.isfinite(args.eval_every_epochs) or args.eval_every_epochs <= 0
    ):
        parser.error("eval-every-epochs 必须为有限正数")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps 必须为正整数")
    if args.epochs is not None and (not math.isfinite(args.epochs) or args.epochs <= 0):
        parser.error("epochs 必须为有限正数")
    if min(args.batch_size, args.max_new_tokens) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("batch-size、max-new-tokens、limit 必须为正整数")
    args.config = (
        args.config or ROOT / f"train/sft/configs/knowledge_{args.method}.json"
    )
    args.output = (
        args.output
        or ROOT
        / "outputs/sft"
        / (f"knowledge-{args.method}-{datetime.now():%Y%m%d-%H%M%S}")
    ).resolve()
    start = time.perf_counter()
    try:
        gpus = parse_gpus(args.gpus)
        if args.output.exists() and (
            not args.output.is_dir() or any(args.output.iterdir())
        ):
            raise ValueError("output 必须不存在或为空目录；禁止覆盖已有结果")
        if not args.python.is_file():
            raise ValueError(f"隔离环境 Python 不存在：{args.python}")
        config = exam.strict_json(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise TypeError("训练配置必须为 JSON 对象")
        if config.get("mode", config.get("method", args.method)) != args.method:
            raise ValueError("method 与训练配置不一致")
        model_name = config.get("model")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("训练配置缺少 model 路径")
        model = (ROOT / model_name).resolve()
        if not model.is_dir():
            raise ValueError(f"本地底座不存在：{model}")
        inputs, skipped_optional = default_exam_inputs(args.data_dir)
        for path in inputs:
            exam.load_questions(path)
        entity_counts = {
            name: len(load_training_entities(args.data_dir, name))
            for name in DATASET_CONFIGS
        }
        if args.baseline == "endpoint" and not args.api_key_file.is_file():
            raise ValueError("HTTP 基线密钥文件不存在")
        # 所有只读预检完成后，启动任何子进程之前最后检查分配的 GPU。
        idle = check_idle_gpus(gpus)
        args.output.mkdir(parents=True, exist_ok=True)
        args.periodic_eval_spec = None
        if args.eval_every_steps or args.eval_every_epochs is not None:
            args.periodic_eval_spec = write_periodic_spec(
                args.data_dir,
                args.output / "periodic-eval-spec.json",
                args.python,
                args.limit,
            )
        baseline, jobs = make_jobs(args, gpus, model)
        plan: dict[str, Any] = {
            "method": args.method,
            "data_dir": str(args.data_dir.resolve()),
            "config": str(args.config.resolve()),
            "model": str(model),
            "baseline": args.baseline,
            "baseline_dataset_config": args.baseline_dataset_config,
            "exam_files": [path.name for path in inputs],
            "skipped_optional_exams": skipped_optional,
            "gpu_preflight": idle,
            "gpu_pool": gpus,
            "gpu_assignment_rule": "整条训练＋评测链独占一张卡，先空闲先分配；实际分配见各组 logs/gpu.json",
            "training_entity_counts": entity_counts,
            "max_steps": args.max_steps,
            "epochs": args.epochs,
            "limit": args.limit,
            "periodic_eval_spec": str(args.periodic_eval_spec)
            if args.periodic_eval_spec
            else None,
            "eval_every_steps": args.eval_every_steps,
            "eval_every_epochs": args.eval_every_epochs,
            "eval_batch_size": args.eval_batch_size,
            "save_best_checkpoint": bool(
                args.save_best_checkpoint
                and args.periodic_eval_spec
                and args.limit is None
            ),
            "jobs": [
                {
                    "name": job.name,
                    "commands": job.commands,
                    "CUDA_VISIBLE_DEVICES": job.env["CUDA_VISIBLE_DEVICES"],
                }
                for job in [baseline, *jobs]
            ],
        }
        (args.output / "plan.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        previous_handler = signal.getsignal(signal.SIGTERM)

        def interrupted(_signum: int, _frame: Any) -> None:
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupted)
        try:
            if args.baseline == "offline":
                run_jobs([baseline])
                # 自有 baseline 退出后，有界等待利用率采样刷新；初始预检仍严格立即检查。
                wait_for_idle_gpus(gpus)
                run_jobs(jobs)
            else:
                run_jobs([baseline, *jobs])
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
        for entry, job in zip(plan["jobs"], [baseline, *jobs], strict=True):
            entry["CUDA_VISIBLE_DEVICES"] = job.env["CUDA_VISIBLE_DEVICES"]
        (args.output / "plan.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        groups = {
            name: exam.strict_json(
                (args.output / name / "eval/summary.json").read_text(encoding="utf-8")
            )
            for name in ("base", *DATASET_CONFIGS)
        }
        training_reports = {
            name: exam.strict_json(
                (args.output / name / "checkpoint/training-report.json").read_text(
                    encoding="utf-8"
                )
            )
            for name in DATASET_CONFIGS
        }
        report = {
            "plan": plan,
            "wall_seconds": time.perf_counter() - start,
            "groups": groups,
            "training": training_reports,
        }
        (args.output / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (args.output / "summary.md").write_text(
            markdown_report(report), encoding="utf-8"
        )
    except KeyboardInterrupt:
        print("已中断并停止本次创建的子进程。")
        return 130
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))
    print(f"四组评测完成：{args.output / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
