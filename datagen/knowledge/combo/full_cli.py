"""全量生成入口；各层生成器并行拥有独立环境，汇总顺序执行。"""

from __future__ import annotations

import importlib
import math
import os
from pathlib import Path

from datagen.knowledge.combo.full_common import Record, ensure_reference


def default_workers() -> int:
    count = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    load = math.ceil(os.getloadavg()[0]) if hasattr(os, "getloadavg") else 0
    return max(1, min(96, count - load - 8))


def run(
    stage: str,
    output: Path,
    report: Path,
    *,
    workers: int | None = None,
    train_count: int = 6000,
    exam_count: int = 300,
    audit_workers: int = 8,
) -> list[Record]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("RAYON_NUM_THREADS", "8")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    workers = default_workers() if workers is None else workers
    if workers < 1 or audit_workers < 1:
        raise ValueError("worker数量必须为正整数")
    if stage not in {"pairs", "turns", "real", "report", "all"}:
        raise ValueError(f"未知阶段：{stage}")
    output.mkdir(parents=True, exist_ok=True)
    ensure_reference(output)
    results = []
    stages = ("pairs", "turns", "real", "report") if stage == "all" else (stage,)
    for item in stages:
        if item == "report":
            from datagen.knowledge.combo.full_report import finalize

            result = finalize(output, report, audit_workers=min(audit_workers, workers))
        else:
            module = importlib.import_module(f"datagen.knowledge.combo.full_{item}")
            kwargs = {"workers": workers}
            if item != "pairs":
                kwargs.update(train_count=train_count, exam_count=exam_count)
            result = module.generate(output, **kwargs)
        results.append({"stage": item, "result": result})
    return results
