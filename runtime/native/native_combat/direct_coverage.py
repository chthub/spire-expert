"""LV2b数据摸底：公开投影与桥接可用性分开记；不代表页面对照已通过。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from native_public import snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "process.pid").write_text(str(os.getpid()) + "\n")
    # 仅此诊断器导入桥接；native_public自身禁止模拟器依赖。
    from bridge import NativeCombat

    counts = Counter()
    groups = {}
    with gzip.open(args.out / "points.jsonl.gz", "wt") as target:
        for source in sorted(args.source.glob("*points.jsonl.gz")):
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with gzip.open(source, "rt") as stream:
                for number, line in enumerate(stream, 1):
                    record = json.loads(line)
                    context = record["context"]
                    key = "/".join(
                        str(context[k]) for k in ("character", "act", "room_type")
                    )
                    group = groups.setdefault(key, Counter())
                    counts["raw"] += 1
                    group["raw"] += 1
                    row = {
                        "source": str(source),
                        "source_sha256": digest,
                        "line": number,
                        "context": context,
                    }
                    try:
                        row["public"] = snapshot(record["before"], context)
                        counts["projected"] += 1
                        group["projected"] += 1
                    except Exception as error:  # noqa: BLE001 — 每个真实点保留投影失败
                        row["projection_error"] = (
                            type(error).__name__ + ":" + str(error)
                        )
                        counts["projection_error"] += 1
                    try:

                        def reject(_action):
                            raise AssertionError("摸底查询不得执行本体动作")

                        game = NativeCombat(record["before"], context, reject)
                        text = game.board.page.text(game.label(), opening=True)
                        row["bridge_page_sha256"] = hashlib.sha256(
                            text.encode()
                        ).hexdigest()
                        counts["bridge_renderable"] += 1
                        group["bridge_renderable"] += 1
                    except Exception as error:  # noqa: BLE001 — 保留真实不支持点的来源
                        row["bridge_error"] = type(error).__name__ + ":" + str(error)
                        counts["bridge_error"] += 1
                        group["bridge_error"] += 1
                    target.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    )
    report = {
        "counts": dict(counts),
        "strata": {key: dict(value) for key, value in sorted(groups.items())},
        "page_comparison_complete": False,
        "note": "仅摸底；未生成本体直接回合页，也未完成3000点逐字对照或200个人工样例。",
    }
    (args.out / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
