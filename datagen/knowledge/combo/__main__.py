"""生成组合题样例／全量数据，或重建各自的数据卡。"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "data/knowledge/v0/preview_combo"
DEFAULT_REPORT = ROOT / "log/提示词预览/知识组合题样例_v0.md"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("pairs", "turns", "real", "all", "report"), default="report"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--full", action="store_true", help="全量生成或全量数据卡；默认仍为样例"
    )
    parser.add_argument("--workers", type=int, help="全量worker数，默认按空闲CPU估算")
    parser.add_argument("--train-count", type=int, default=6000)
    parser.add_argument("--exam-count", type=int, default=300)
    parser.add_argument("--audit-workers", type=int, default=8)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    output = args.output or (
        ROOT / "data/knowledge/v0/full_combo" if args.full else DEFAULT_OUTPUT
    )
    if args.full:
        from datagen.knowledge.combo.full_cli import run

        if hasattr(os, "nice"):
            os.nice(10)
        results = run(
            args.stage,
            output,
            args.report,
            workers=args.workers,
            train_count=args.train_count,
            exam_count=args.exam_count,
            audit_workers=args.audit_workers,
        )
        for result in results:
            print(json.dumps(result, ensure_ascii=False))
        if any(item["result"].get("quality_failures") for item in results):
            raise SystemExit(1)
        return
    output.mkdir(parents=True, exist_ok=True)
    stages = ("pairs", "turns", "real") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "report":
            from datagen.knowledge.combo.report import build_report

            stats = build_report(output, args.report)
        else:
            module = importlib.import_module(f"datagen.knowledge.combo.{stage}")
            stats = module.generate(output)
        print(json.dumps({"stage": stage, "result": stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
