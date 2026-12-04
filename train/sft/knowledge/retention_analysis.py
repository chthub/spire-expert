"""汇总记忆实验原始生成，以同一版判分器重评分并导出数字曲线。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from train.sft.knowledge.retention import score_records, summary_markdown


def gather_predictions(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """只取已有完整 event 的快照；相同步数的 final 优先，防止重复计分。"""
    records: dict[tuple[Any, ...], dict[str, Any]] = {}
    reports = {}
    priority = {"baseline": 0, "periodic": 1, "final": 2}
    for run in sorted(root.iterdir()):
        directory = run / "periodic-eval"
        if not directory.is_dir():
            continue
        report = run / "training-report.json"
        if report.is_file():
            reports[run.name] = json.loads(report.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*/predictions.jsonl")):
            if not (path.parent / "event.json").is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                item["model"] = run.name
                item["source_predictions"] = str(path)
                key = (run.name, item["global_step"], item["set_name"], item["id"])
                previous = records.get(key)
                if previous is None or priority.get(
                    str(item.get("phase", "")), -1
                ) >= priority.get(str(previous.get("phase", "")), -1):
                    records[key] = item
    if not records:
        raise ValueError("没有已完成的周期生成快照")
    return list(records.values()), reports


def curve_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for snapshot in summary["snapshots"]:
        entity = snapshot["sets"]["exam"]["entity"]
        engine = snapshot["sets"]["exam"]["public_engine"]
        original = snapshot["sets"]["training_qa"]["all"]
        result.append(
            {
                "model": snapshot["model"],
                "epoch": snapshot["epoch"],
                "global_step": snapshot["global_step"],
                "strict_correct": entity["strict"]["correct"],
                "loose_correct": entity["loose"]["correct"],
                "entity_denominator": entity["observed"],
                "engine_strict_correct": engine["strict"]["correct"],
                "engine_loose_correct": engine["loose"]["correct"],
                "engine_denominator": engine["observed"],
                "original_status": original["status"],
                "original_exact_correct": original.get("strict", {}).get("correct"),
                "original_key_correct": original.get("loose", {}).get("correct"),
                "original_denominator": original["observed"],
            }
        )
    return sorted(result, key=lambda row: (row["model"], row["epoch"]))


def curves_svg(rows: list[dict[str, Any]]) -> str:
    models = sorted({row["model"] for row in rows})
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    maximum = max(30.0, max(float(row["epoch"]) for row in rows))
    height = 420 + 22 * len(models)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" viewBox="0 0 1120 {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#222">',
    ]
    for panel, (metric, label) in enumerate(
        [("strict_correct", "严格"), ("loose_correct", "宽松")]
    ):
        left, top, width, plot_height = 65 + panel * 550, 50, 470, 290
        parts.append(f'<text x="{left}" y="28">{label}正确率（分母99实体题）</text>')
        for percent in [0, 25, 50, 75, 100]:
            y = top + plot_height * (1 - percent / 100)
            parts.append(
                f'<line x1="{left}" x2="{left + width}" y1="{y}" y2="{y}" stroke="#ddd"/>'
            )
            parts.append(f'<text x="{left - 40}" y="{y + 5}">{percent}%</text>')
        for epoch in [0, 5, 10, 15, 20, 25, 30]:
            x = left + width * epoch / maximum
            parts.append(
                f'<text x="{x - 5}" y="{top + plot_height + 23}">{epoch}</text>'
            )
        parts.append(
            f'<text x="{left + width / 2}" y="{top + plot_height + 48}">训练轮数</text>'
        )
        for index, model in enumerate(models):
            selected = [row for row in rows if row["model"] == model]
            points = []
            for row in selected:
                if row["entity_denominator"] != 99:
                    raise ValueError("此图只接受完整99实体题快照")
                x = left + width * float(row["epoch"]) / maximum
                y = top + plot_height * (1 - row[metric] / row["entity_denominator"])
                points.append(f"{x:.2f},{y:.2f}")
                parts.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{colors[index % len(colors)]}"/>'
                )
            parts.append(
                f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[index % len(colors)]}" stroke-width="2"/>'
            )
    for index, model in enumerate(models):
        y = 415 + 22 * index
        parts.append(
            f'<line x1="65" x2="95" y1="{y}" y2="{y}" stroke="{colors[index % len(colors)]}" stroke-width="3"/>'
        )
        parts.append(f'<text x="108" y="{y + 5}">{escape(model)}</text>')
    return "\n".join([*parts, "</g></svg>"]) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    records, reports = gather_predictions(args.root)
    graded, summary = score_records(args.data_dir, records)
    rows = curve_rows(summary)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (args.output / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    (args.output / "graded.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in graded
        ),
        encoding="utf-8",
    )
    (args.output / "training-reports.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (args.output / "curves.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "curves.svg").write_text(curves_svg(rows), encoding="utf-8")
    print(
        json.dumps(
            {
                "models": len({row["model"] for row in rows}),
                "snapshots": len(rows),
                "records": len(graded),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
