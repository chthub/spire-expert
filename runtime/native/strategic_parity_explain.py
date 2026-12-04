"""按已逐条核对的五类文本来源差异，解释30个同局面的每条diff。"""

import json
import re
from collections import Counter
from pathlib import Path

W = Path(__file__).resolve().parents[1]
B = W / "out/strategic-pages"


def explain(rust, native):
    reasons = []
    transformed = rust
    if "拾起时，" in transformed:
        transformed = transformed.replace("拾起时，", "")
        reasons.append(
            "Rust静态遗物描述带「拾起时」，原生先古按钮使用不带此前缀的LocString；当前页面本身即在选择拾取该遗物。"
        )
    if "将一张随机稀有牌加入你的牌组。" in transformed:
        transformed = transformed.replace(
            "将一张随机稀有牌加入你的牌组。", "获得一张随机稀有牌。"
        )
        reasons.append(
            "奥术卷轴：Rust显式写牌加入牌组，原生按钮用「获得」；来自数据库成品描述与原生本地化模板两套文字。"
        )
    if "将你的最大生命值提升11。" in transformed:
        transformed = transformed.replace(
            "将你的最大生命值提升11。", "获得11点最大生命值。"
        )
        reasons.append(
            "营养牡蛎：两侧分别写「将最大生命值提升11」与「获得11点最大生命值」，数量同为11。"
        )
    if "为你的第一次卡牌奖励" in transformed:
        transformed = transformed.replace("为你的第一次卡牌奖励", "为第一次卡牌奖励")
        reasons.append(
            "华美发束：原生按钮省去「你的」，其余触发次数、附魔对象与效果文字相同。"
        )
    if "张牌并失去" in transformed:
        transformed = transformed.replace("张牌并失去", "张牌，然后失去")
        reasons.append(
            "松动羊毛剪：原生文字明确「移除，然后掉血」，Rust静态描述写「移除并掉血」；数值相同，顺序表达以原生文本更明确。"
        )
    assert transformed == native, (rust, native, transformed)
    return reasons


def main():
    summary = json.loads((B / "parity30-summary.json").read_text())
    rows = []
    totals = Counter()
    document = [
        "# 30个同局面逐字差异归因",
        "",
        "30/30个场景的公开状态一致，0/30页逐字一致。全部差异限定在先古按钮描述；每条差异的数量已比对一致。原始文本仍保留在各局diff.txt中。",
        "",
    ]
    for row in summary["rows"]:
        details = json.loads(
            (B / "parity30" / row["key"] / "native-public-details.json").read_text()
        )
        changes = []
        document += ["## " + row["key"], ""]
        for hunk in row["changes"]:
            assert len(hunk["rust"]) == len(hunk["native"])
            for rust, native in zip(hunk["rust"], hunk["native"], strict=True):
                reasons = explain(rust, native)
                match = re.search(r"- (\d+):", native)
                assert match is not None
                number = int(match[1])
                choice = details["choices"][number - 1]
                rv = re.findall(r"\d+", rust.split("；", 1)[-1])
                nv = re.findall(r"\d+", native.split("；", 1)[-1])
                assert rv == nv
                changes.append(
                    {
                        "number": number,
                        "rust": rust,
                        "native": native,
                        "native_localization_table": choice.get("description_table"),
                        "native_localization_key": choice.get("description_key"),
                        "numeric_values": rv,
                        "reasons": reasons,
                    }
                )
                totals.update(reasons)
                document += [
                    f"### 动作{number}",
                    "",
                    "```text",
                    "Rust: " + rust.strip(),
                    "原生: " + native.strip(),
                    "```",
                    "",
                    "\n".join("- " + reason for reason in reasons),
                    "",
                    f"原生本地化：`{choice.get('description_table')}:{choice.get('description_key')}`。",
                    "",
                ]
        rows.append(
            {"key": row["key"], "same_scene": row["same_scene"], "changes": changes}
        )
    result = {
        "scenes": len(rows),
        "same_scene": sum(r["same_scene"] for r in rows),
        "changed_lines": sum(len(r["changes"]) for r in rows),
        "reason_counts": dict(totals),
        "all_numeric_values_equal": True,
        "rows": rows,
    }
    (B / "parity30-explained.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    (B / "parity30-explained.md").write_text("\n".join(document))
    print(
        json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
