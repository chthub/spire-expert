"""merged_v3 命令行：build（生成）、rules（通用规则补核对）、selfcheck（全量自检）、card（数据卡与摘要）。"""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.knowledge.merged_v3")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="生成 merged_v3 训练集、题库与混合配置")
    b.add_argument(
        "--force", action="store_true", help="清空并重建 merged_v3/（不触碰其他目录）"
    )
    b.add_argument("--workers", type=int, default=48)
    sub.add_parser("rules", help="通用规则剩余16主题的引擎执行核对")
    s = sub.add_parser("selfcheck", help="对 merged_v3 全量自检")
    s.add_argument("--workers", type=int, default=32)
    s.add_argument("--sample", type=int, default=300)
    sub.add_parser("card", help="写数据卡与摘要")
    sub.add_parser("v3_1", help="生成题库修订版 merged_v3_1（训练集硬链接 merged_v3）")
    rg = sub.add_parser("regrade", help="用新评分对已有模型输出重新判分")
    rg.add_argument("--exam", default="data/knowledge/v0/merged_v3_1/exam.jsonl")
    rg.add_argument("--predictions", action="append", required=True)
    rg.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        from datagen.knowledge.merged_v3.build import build

        report = build(force=args.force, workers=args.workers)
        print(
            json.dumps({k: report[k] for k in ("calc", "exam")}, ensure_ascii=False)[
                :4000
            ]
        )
    elif args.command == "rules":
        from datagen.knowledge.merged_v3.rules import main as rules_main

        rules_main()
    elif args.command == "selfcheck":
        from datagen.knowledge.merged_v3.selfcheck import main as selfcheck_main

        selfcheck_main(workers=args.workers, sample=args.sample)
    elif args.command == "v3_1":
        from datagen.knowledge.merged_v3.revise_v3_1 import build as v31

        print(json.dumps(v31(), ensure_ascii=False, indent=1)[:3000])
    elif args.command == "regrade":
        from pathlib import Path

        from datagen.knowledge.merged_v3.revise_v3_1 import regrade

        out = regrade(
            Path(args.exam), [Path(p) for p in args.predictions], Path(args.output)
        )
        for path, summary in out.items():
            print(
                path, {k: summary[k] for k in ("total", "strict", "loose", "truncated")}
            )
    else:
        from datagen.knowledge.merged_v3.card import main as card_main

        card_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
