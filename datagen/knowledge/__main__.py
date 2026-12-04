"""生成同20实体的多样化短训工程集；本入口不生成全量。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datagen.knowledge.generate import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/knowledge/v0/diverse"
    )
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument(
        "--rebuild-cases",
        action="store_true",
        help="重做正常v0.111.0执行夹具与金标；不启动全量",
    )
    parser.add_argument(
        "--preview", type=Path, default=ROOT / "log/提示词预览/知识数据样例_v0.md"
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "data/knowledge/v0/diverse"):
        parser.error(
            "新短训工程集必须放在 data/knowledge/v0/diverse/ 内，保留旧实验数据"
        )
    if args.preview.resolve() != ROOT / "log/提示词预览/知识数据样例_v0.md":
        parser.error("本步仓库文档只写 log/提示词预览/知识数据样例_v0.md")
    if args.rebuild_cases:
        from datagen.knowledge import diverse_applications as execution
        from datagen.knowledge.structure import save

        cache = ROOT / "data/knowledge/v0/diverse/preview"
        save(cache / "application_cases.json", execution.application_cases())
        save(cache / "common_rule_rows.json", execution.common_rule_rows())
        save(cache / "entity_supplements.json", execution.entity_supplements())
    from datagen.knowledge.diversity import generate_diverse_preview
    from datagen.knowledge.diversity_report import (
        append_preview,
        export_comparison_exams,
        seal_reviewed_exams,
    )
    from datagen.knowledge.exam_quality import OUTPUT as EXAM_OUTPUT
    from datagen.knowledge.exam_quality import build
    from datagen.knowledge.structure import save

    report = generate_diverse_preview(output, args.tokenizer.resolve(), seed=args.seed)
    quality = build()
    destination = output / "preview"
    if destination != EXAM_OUTPUT:
        from shutil import copyfile

        for name in (
            "explanation_exam.jsonl",
            "quality_report.json",
            "review_input.json",
            "independent_approvals.json",
        ):
            if (EXAM_OUTPUT / name).exists():
                copyfile(EXAM_OUTPUT / name, destination / name)
    report["explanation_exam"] = {
        "counts": quality["counts"],
        "review": seal_reviewed_exams(destination),
    }
    report["evaluations"] = export_comparison_exams(destination)
    save(destination / "report.json", report)
    append_preview(args.preview, destination, report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "stage",
                    "entity_counts",
                    "qa_rows",
                    "exam_rows",
                    "formats",
                    "constrained",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
