"""发布300点逐项差异，不把同源渲染相等误作本体到Rust完整无损。"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audit", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with gzip.open(a.audit / "points.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    counts = Counter()
    strata = Counter()
    notes = []
    for r in rows:
        c = r["context"]
        strata[f"{c['character']}/{c['act']}/{c['room_type']}"] += 1
        if r["result_equal"]:
            continue
        reason = r["reason"]
        native = r["native_summary"]
        rust = r["rust_summary"]
        missing = r["missing_event_counts"]
        detail = ""
        if reason.startswith("敌方结算"):
            if "回响形态" in rust:
                category = "规则／实例状态：回响形态重放次数不同"
                detail = "Rust结果含回响形态追加施放；本体实际净伤害/状态变化未对应追加施放，不能归为随机牌序。可能同时存在充能球随机目标差异；缺少本回合已触发计数的恢复须单独核验。"
            elif "倾泻" in rust:
                category = "随机牌序：倾泻自动施放候选不同"
                detail = "倾泻使用诚实世界的未知牌序，实际本体施放了另一批牌；本体净差只能给出最后总伤害、格挡和手牌变化，未恢复自动施放的逐张来源。"
            elif "超质量体" in rust:
                category = "规则／实例状态：超质量体固定伤害不同"
                detail = "同一指定目标，本体掉12血，Rust掉7血；固定目标伤害的5点差异不能由随机目标解释，实例数值或局内计数恢复仍有缺口。"
            else:
                category = "待核验的规则／实例状态差异"
                detail = "完整两段结果和原始事件在逐项表中保留，未擅自标为随机。"
        elif reason.startswith("随机抽牌"):
            category = "未知牌序／候选及净变化计数差异"
            detail = "诚实Rust世界不使用本体真实未来牌序，两侧抽牌或生成后的可见手牌不同。宿主侧只按状态净差识别新手牌，同名牌抽入、移出或重放的中间步骤可能被抵消；此项不据文字单独证明规则相同。"
        else:
            category = "结果文字：缺少中间事件、次数或来源"
            detail = "两侧最终手牌和敌方简要结算一致，宿主侧以公开净变化重建；缺失事件类别及各自次数单列，未补造触发顺序或重复次数。"
        counts[category] += 1
        notes.append(
            {
                "point": r["point"],
                "context": c,
                "action": r["action"],
                "category": category,
                "detail": detail,
                "missing_event_counts": missing,
                "native_summary": native,
                "rust_summary": rust,
            }
        )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "differences.json").write_text(
        json.dumps(notes, ensure_ascii=False, indent=2) + "\n"
    )
    (a.out / "coverage.json").write_text(
        json.dumps(
            {
                "pages": len(rows),
                "page_equal": sum(r["page_equal"] for r in rows),
                "result_equal": sum(r["result_equal"] for r in rows),
                "selected_strata": dict(strata),
                "difference_categories": dict(counts),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    lines = [
        "# 300点工具结果逐项差异",
        "",
        "包含所选300点中全部不相等的结果段；同源页面相等只验证导入态的渲染，不能据此认定本体实例状态完全恢复。",
        "",
        "|点|角色/幕/房型|分类|本体净差文字|Rust执行文字|",
        "|---|---|---|---|---|",
    ]
    for r in notes:
        c = r["context"]
        lines.append(
            f"|{r['point']}|{c['character']}/{c['act']}/{c['room_type']}|{r['category']}|{r['native_summary'].replace('|', '／').replace(chr(10), '<br>')}|{r['rust_summary'].replace('|', '／').replace(chr(10), '<br>')}|"
        )
    (a.out / "differences.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(counts), ensure_ascii=False))


if __name__ == "__main__":
    main()
