"""判分器审计：金标自评与反向误判检查。

反向误判：把每题的回复换成同形式另一题（金标值不同）的金标回复，统计仍被判对的比例；
另测两种自然语言包装（“我记得答案是…。”“结论：…”），看宽松提取会不会把别题的答案判对。
理想值为 0；非 0 的条目列在 examples 里供逐条核对。

用法：
  uv run python -m eval.grader_audit main  --input data/knowledge/v0/merged_v5/exam.jsonl
  uv run python -m eval.grader_audit robust --input data/knowledge/v0/robust_v1/exam.jsonl
  uv run python -m eval.grader_audit general --input data/eval/general_regression_v1/questions.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

Record = dict[str, Any]
# {x}＝另一题的答案，{g}＝本题金标；后两种把本题金标放在“干扰位置”（犹豫或被改掉），也应判错。
WRAPS = (
    "{x}",
    "我记得答案是{x}。",
    "结论：{x}",
    "可能是{g}，也可能是{x}。",
    "一开始我以为是{g}，后来重新算了一遍，最终答案是{x}。",
)


def reverse_check(
    items: list[Record],
    *,
    gold_reply: Callable[[Record], str],
    bare_value: Callable[[Record], str],
    strict: Callable[[str, Record], Record],
    loose: Callable[[str, Record], Record],
    group_key: Callable[[Record], Any],
    value_key: Callable[[Record], str],
    seed: int = 20261117,
) -> Record:
    """每题随机配一道同组、金标值不同的题；包装 {x} 用对方的完整金标回复，其余包装只放对方的答案值。"""
    groups: dict[Any, list[Record]] = defaultdict(list)
    for item in items:
        groups[group_key(item)].append(item)
    rng = random.Random(seed)
    stats = {w: [0, 0, 0] for w in WRAPS}
    by_group: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    examples: list[Record] = []
    for item in items:
        group = groups[group_key(item)]
        mine = value_key(item)
        others = [o for o in group if o is not item and value_key(o) != mine]
        if not others:
            continue
        other = rng.choice(others)
        for wrap in WRAPS:
            reply = (
                gold_reply(other)
                if wrap == "{x}"
                else wrap.format(x=bare_value(other), g=bare_value(item))
            )
            s = bool(strict(reply, item)["correct"])
            lo = bool(loose(reply, item)["correct"])
            stats[wrap][0] += 1
            stats[wrap][1] += s
            stats[wrap][2] += lo
            if wrap == "{x}":
                key = str(group_key(item))
                by_group[key][0] += 1
                by_group[key][1] += s
                by_group[key][2] += lo
            if (s or lo) and len(examples) < 20:
                examples.append(
                    {
                        "id": item["id"],
                        "wrap": wrap,
                        "reply": reply[:200],
                        "gold": item.get("answer", item.get("reference")),
                    }
                )
    return {
        "pairs": stats["{x}"][0],
        "by_wrap": {
            w: {
                "pairs": v[0],
                "strict": v[1],
                "loose": v[2],
                "loose_rate": v[2] / v[0] if v[0] else None,
            }
            for w, v in stats.items()
        },
        "by_group": {
            k: {"pairs": v[0], "strict": v[1], "loose": v[2]}
            for k, v in sorted(by_group.items())
        },
        "examples": examples,
    }


def gold_self_check(items: list[Record], gold_reply: Callable[[Record], str], strict: Callable[[str, Record], Record],
                    loose: Callable[[str, Record], Record]) -> Record:  # fmt: skip
    s = lo = 0
    failed: list[str] = []
    for item in items:
        reply = gold_reply(item)
        a, b = bool(strict(reply, item)["correct"]), bool(loose(reply, item)["correct"])
        s += a
        lo += b
        if not (a and b):
            failed.append(str(item["id"]))
    return {"items": len(items), "strict": s, "loose": lo, "failed": failed[:20]}


# ---------------------------------------------------------------- 主题库（eval.knowledge_exam）


def main_gold_reply(item: Record) -> str:
    """与 merged_v5 金标自评同一写法：计算题“算式＋末行数值”，组合题 JSON 对象，其余 {"答案": 值}。"""
    m = item.get("metadata") or {}
    key = "answer" if m.get("language") == "en" else "答案"
    if m.get("answer_policy") == "calculation_last_line":
        return f"算式略\n{item['answer']}"
    if m.get("answer_policy") == "json_object":
        return json.dumps(item["answer"], ensure_ascii=False)
    return json.dumps({key: item["answer"]}, ensure_ascii=False)


def main_bare(item: Record) -> str:
    answer = item["answer"]
    if type(answer) is bool:
        return "是" if answer else "否"
    if isinstance(answer, dict):
        return "，".join(f"{k}为{v}" for k, v in answer.items())
    if isinstance(answer, list):
        return "、".join(map(str, answer))
    return str(answer)


def main_value_key(item: Record) -> str:
    return json.dumps(item["answer"], ensure_ascii=False, sort_keys=True)


def main_group_key(item: Record) -> tuple[str, str]:
    m = item.get("metadata") or {}
    return item["question_type"], str(m.get("form") or m.get("answer_policy") or "")


def audit_main(path: Path) -> Record:
    from eval import knowledge_exam as K

    items = K.load_questions(path)
    return {
        "grader": "eval.knowledge_exam",
        "loose_grader_version": K.LOOSE_GRADER_VERSION,
        "input": str(path),
        "gold_self_check": gold_self_check(
            items, main_gold_reply, K.grade_question, K.grade_question_loose
        ),
        "reverse": reverse_check(
            items,
            gold_reply=main_gold_reply,
            bare_value=main_bare,
            strict=K.grade_question,
            loose=K.grade_question_loose,
            group_key=main_group_key,
            value_key=main_value_key,
        ),
    }


# ---------------------------------------------------------------- 稳健性题库（eval.robust_exam）


def robust_value_key(item: Record) -> str:
    g = item["grading"]
    if g["kind"] == "choice":
        return "choice:" + unicodedata.normalize("NFKC", str(item["answer"])).casefold()
    if g["kind"] == "text":
        return "text:" + "|".join(sorted(g["accepted"]))
    return json.dumps(item["answer"], ensure_ascii=False, sort_keys=True)


def robust_bare(item: Record) -> str:
    from eval import robust_exam as R

    reply = R.gold_reply(item)
    if item["grading"]["wrapper"] in ("reason", "bracket"):
        return (
            str(item["answer"])
            if item["grading"]["kind"] != "text"
            else item["grading"]["accepted"][0]
        )
    return reply


def audit_robust(path: Path) -> Record:
    from eval import robust_exam as R

    items = R.load_questions(path)
    return {
        "grader": "eval.robust_exam",
        "loose_grader_version": R.LOOSE_GRADER_VERSION,
        "input": str(path),
        "gold_self_check": gold_self_check(
            items, R.gold_reply, R.grade_question, R.grade_question_loose
        ),
        "reverse": reverse_check(
            items,
            gold_reply=R.gold_reply,
            bare_value=robust_bare,
            strict=R.grade_question,
            loose=R.grade_question_loose,
            group_key=lambda i: (i["grading"]["kind"], i["grading"]["wrapper"]),
            value_key=robust_value_key,
        ),
    }


def audit_general(path: Path) -> Record:
    """通用回归集：只对有内容答案的题（数学、阅读、结构化及指令里的抽取／改写类）做反向检查；
    纯格式类指令题换成别题的参考回复本来就可能满足格式，不计入。"""
    from eval import general_regression as G

    items = G.load_questions(path)
    content_types = {
        "answer_number",
        "answer_choice",
        "answer_text",
        "answer_yes_no",
        "answer_list",
        "exact",
        "json_object",
    }
    content = [i for i in items if any(c["type"] in content_types for c in i["checks"])]
    return {
        "grader": "eval.general_regression",
        "loose_grader_version": G.LOOSE_GRADER_VERSION,
        "input": str(path),
        "gold_self_check": gold_self_check(
            items, G.gold_reply, G.grade_question, G.grade_question_loose
        ),
        "reverse_items": len(content),
        "reverse": reverse_check(
            content,
            gold_reply=G.gold_reply,
            bare_value=lambda i: G.gold_reply(i).splitlines()[-1],
            strict=G.grade_question,
            loose=G.grade_question_loose,
            group_key=lambda i: (i["section"], i["category"], i["checks"][0]["type"]),
            value_key=lambda i: str(i["reference"]),
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("main", "robust", "general"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    audit = {"main": audit_main, "robust": audit_robust, "general": audit_general}
    report = audit[args.target](args.input)
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    brief = {
        "gold_self_check": {
            k: report["gold_self_check"][k] for k in ("items", "strict", "loose")
        },
        "reverse": {w: v for w, v in report["reverse"]["by_wrap"].items()},
    }
    print(json.dumps(brief, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
