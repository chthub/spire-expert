"""把逐条检查结果写成产出：逐条结果、汇总统计、可入训清单（断言／问答／闭卷题）。

原 assertions.jsonl／qa.jsonl／exam.jsonl 只读，不覆盖。
"""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .registry import REASON_KINDS

CATS = ("cards", "relics", "potions", "monsters")
CAT_ZH = {
    "cards": "卡牌",
    "relics": "遗物",
    "potions": "药水",
    "monsters": "敌人／生物",
}
SCRIPT = "datagen/knowledge/engine_verify/checks_{cat}.py"


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    norm = [
        json.loads(json.dumps(r, ensure_ascii=False)) for r in rows
    ]  # 整数键统一为字符串
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in norm)
    )


def final_status(level: str, verdict: str | None) -> str:
    """入训口径：原完整实证沿用；本次实证通过即完整实证；其余维持原级别或剔除。"""
    if level == "完整实证":
        return "完整实证"
    if verdict == "pass":
        return "完整实证"
    if verdict == "fail":
        return "剔除"
    return level


def write_outputs(
    results: list[dict[str, Any]],
    assertions: list[dict[str, Any]],
    out: Path,
    build: dict[str, Any],
    revisions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    data = out.parent
    out.mkdir(parents=True, exist_ok=True)
    by_id = {r["id"]: r for r in results}
    rows = []
    for a in assertions:
        m = a["metadata"]
        r = by_id.get(a["id"])
        level = m["verification"]
        row = {
            "id": a["id"],
            "category": m["category"],
            "entity_id": m["entity_id"],
            "claim_id": m["claim_id"],
            "name_zh": m["name_zh"],
            "text": a["text"],
            "原级别": level,
            "verdict": r["verdict"] if r else None,
            "结论": r["结论"]
            if r
            else (
                "沿用原完整实证" if level == "完整实证" else "未补检（维持部分实证）"
            ),
            "原因分类": (r or {}).get("reason_kind", ""),
            "夹具": (r or {}).get("fixture", ""),
            "观测": (r or {}).get("observed", {}),
            "说明": (r or {}).get("note", ""),
            "复现命令": (r or {}).get("command", ""),
            "检查脚本": SCRIPT.format(cat=m["category"]) if r else "",
            "入训状态": final_status(level, r["verdict"] if r else None),
            "engine_build": build,
        }
        rows.append(row)
    _jsonl(out / "results.jsonl", rows)

    src = [r for r in rows if r["原级别"] == "仅源码"]
    part = [r for r in rows if r["原级别"] == "部分实证"]
    per_cat: dict[str, dict[str, int]] = {}
    for cat in CATS:
        c = Counter(r["结论"] for r in src if r["category"] == cat)
        per_cat[CAT_ZH[cat]] = {
            k: c.get(k, 0)
            for k in ("实证通过", "实证不符", "无法实证", "断言本身不可检验")
        }
        per_cat[CAT_ZH[cat]]["合计"] = sum(1 for r in src if r["category"] == cat)
    reasons: dict[str, dict[str, Any]] = {}
    for kind in REASON_KINDS:
        hit = [r for r in src if r["结论"] == "无法实证" and r["原因分类"] == kind]
        reasons[kind] = {
            "条数": len(hit),
            "示例": [{"id": r["id"], "说明": r["说明"]} for r in hit[:2]],
        }
    part_counter = Counter(r["结论"] for r in part)
    mismatches = [r for r in rows if r["verdict"] == "fail"]
    untestable = [r for r in src + part if r["verdict"] == "untestable"]
    trainable_ids = [r["id"] for r in rows if r["入训状态"] == "完整实证"]

    qa = [json.loads(x) for x in (data / "qa.jsonl").open()]
    exam = [json.loads(x) for x in (data / "exam.jsonl").open()]
    keep = set(trainable_ids)
    stamp = {
        r["id"]: (
            "完整实证（原有）"
            if r["原级别"] == "完整实证"
            else "完整实证（本次引擎补证）"
        )
        for r in rows
        if r["id"] in keep
    }

    def tag(rec: dict[str, Any], aid: str) -> dict[str, Any]:
        rec = copy.deepcopy(rec)
        md = rec.setdefault("metadata", {})
        md["verification_before"] = md.get("verification")
        md["verification"] = "完整实证"
        md["engine_verification"] = stamp[aid]
        return rec

    t_assert = [tag(a, a["id"]) for a in assertions if a["id"] in keep]
    t_qa = [
        tag(q, q["id"].split("/qa/")[0]) for q in qa if q["id"].split("/qa/")[0] in keep
    ]
    t_exam = [
        tag(e, e["id"].removesuffix("/exam"))
        for e in exam
        if e["id"].removesuffix("/exam") in keep
    ]
    rev_assert, rev_qa, rev_exam = revised_rows(
        revisions or [], {a["id"]: a for a in assertions}, qa, exam
    )
    t_assert += rev_assert
    t_qa += rev_qa
    t_exam += rev_exam
    trainable_ids = trainable_ids + [r["id"] for r in rev_assert]
    _jsonl(out / "trainable_assertions.jsonl", t_assert)
    _jsonl(out / "trainable_qa.jsonl", t_qa)
    _jsonl(out / "trainable_exam.jsonl", t_exam)
    (out / "trainable_ids.txt").write_text("".join(i + "\n" for i in trainable_ids))
    _jsonl(out / "mismatches.jsonl", mismatches)
    for name in ("revised_assertions_pending_review.jsonl",):
        stale = out / name
        if stale.exists():
            stale.unlink()
    _jsonl(out / "revised_assertions.jsonl", revisions or [])
    _jsonl(out / "revised_qa.jsonl", rev_qa)
    _jsonl(out / "revised_exam.jsonl", rev_exam)
    _jsonl(out / "untestable.jsonl", untestable)

    excluded: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["入训状态"] != "完整实证":
            excluded[r["入训状态"]].append(r["id"])
    summary = {
        "game_version": "v0.111.0",
        "engine_build": build,
        "仅源码484条结论": per_cat,
        "仅源码484条合计": dict(Counter(r["结论"] for r in src)),
        "无法实证原因分类(仅源码)": reasons,
        "部分实证172条": {
            "升级为完整实证": part_counter.get("实证通过", 0),
            "实证不符": part_counter.get("实证不符", 0),
            "无法补全": part_counter.get("无法实证", 0),
            "断言本身不可检验": part_counter.get("断言本身不可检验", 0),
            "未补检": part_counter.get("未补检（维持部分实证）", 0),
        },
        "实证不符条数": len(mismatches),
        "实证不符(parity代选，真实游戏由玩家选择)": [
            r["id"] for r in mismatches if r["原因分类"] == "parity代选"
        ],
        "修订断言(审核通过并入可入训)": [r["id"] for r in rev_assert],
        "可入训(完整实证)": {
            "断言": len(t_assert),
            "问答": len(t_qa),
            "闭卷题": len(t_exam),
            "其中原有完整实证": sum(1 for r in rows if r["原级别"] == "完整实证"),
            "其中本次补证": sum(
                1
                for r in rows
                if r["原级别"] != "完整实证" and r["入训状态"] == "完整实证"
            ),
            "其中修订断言": len(rev_assert),
        },
        "未入训(按状态)": {k: len(v) for k, v in excluded.items()},
        "文件": {
            "results.jsonl": "700条逐条结果（结论、原因分类、夹具、观测、复现命令、检查脚本）",
            "mismatches.jsonl": "实证不符清单（原因分类“parity代选”指断言描述了模拟器自动代选，真实游戏由玩家选择）",
            "revised_assertions.jsonl": "按交互式（agent）实证改写的修订断言及其实证记录，审核通过，已并入可入训集",
            "revised_qa.jsonl": "修订断言的训练问答（已并入 trainable_qa.jsonl）",
            "revised_exam.jsonl": "修订断言的闭卷题（已并入 trainable_exam.jsonl）",
            "untestable.jsonl": "断言本身不可检验清单",
            "trainable_ids.txt": "可入训断言id",
            "trainable_assertions.jsonl": "可入训断言（metadata.verification改为完整实证，原级别见verification_before）",
            "trainable_qa.jsonl": "可入训问答",
            "trainable_exam.jsonl": "可入训闭卷题",
        },
        "复现": "uv run python -m datagen.knowledge.engine_verify.run  （全量，CPU多进程）；单条加 --only ID",
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return summary


SYSTEM = "你熟悉《杀戮尖塔2》v0.111.0，用自然简洁的中文回答。未另行说明时没有其他实体的额外效果，目标有足够生命承受伤害。"


def revised_rows(
    revisions: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    qa: list[dict[str, Any]],
    exam: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """修订断言及其问答、闭卷题；id 为原断言 id 加后缀 r，元数据记录来源。"""
    out_a, out_q, out_e = [], [], []
    for rev in revisions:
        if rev.get("修订断言实证") != "实证通过":
            continue
        old = by_id[rev["id"]]
        aid = rev["id"] + "r"
        md = {
            **old["metadata"],
            "verification_before": old["metadata"].get("verification"),
            "claim_id": old["metadata"]["claim_id"] + "r",
            "verification": "完整实证",
            "engine_verification": "完整实证（交互式修订，审核通过）",
            "revises": rev["id"],
        }
        out_a.append({"id": aid, "metadata": md, "text": rev["修订断言"]})
        for i, (q, a, fmt) in enumerate(rev["qa"]):
            out_q.append(
                {
                    "completion": [{"content": a, "role": "assistant"}],
                    "id": f"{aid}/qa/{i}",
                    "loss_mode": "completion_only",
                    "metadata": {
                        **md,
                        "answer_format": fmt,
                        "question_type": "hidden_mechanism",
                        "template_split": "train",
                    },
                    "prompt": [
                        {"content": SYSTEM, "role": "system"},
                        {"content": q, "role": "user"},
                    ],
                    "sample_type": "qa",
                }
            )
        q, choices, ans = rev["exam"]
        out_e.append(
            {
                "answer": ans,
                "category": md["category"],
                "character": None,
                "choices": choices,
                "id": f"{aid}/exam",
                "metadata": {**md, "template_split": "exam"},
                "question": q,
                "question_type": "hidden_mechanism",
                "system_prompt": SYSTEM,
            }
        )
    return out_a, out_q, out_e
