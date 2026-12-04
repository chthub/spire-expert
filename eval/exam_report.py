"""题库报告辅助：猜测基线、多数答案基线、校正分、按实体聚类自助法置信区间、逐题配对 McNemar。

输入一份题库 JSONL 与一到两份逐题判分结果。判分结果每行至少含 ``id``，正误取自
``correct``（布尔）或 ``loose``／``strict`` 子对象里的 ``correct``（``--metric`` 选口径），
可直接读 ``knowledge_fast_eval`` 的 ``summary.graded.jsonl``、``eval.robust_exam`` 的输出或
``eval.general_regression`` 的输出。

- 猜测基线：选择题 1/选项数（主题库读 ``choices``，稳健性题库读 ``grading.labels``），是非题 0.5，
  开放作答记 0，按组取平均；整组没有可猜题型时记 null。
- 多数答案基线：在同一分组内始终回答最常见的金标所得的分数。
- 校正分：(正确率 − 猜测基线)／(1 − 猜测基线)。
- 置信区间：按实体（``entity_id``，缺省用题 id）整簇有放回重抽，默认 2000 次，取 2.5%／97.5% 分位。
- McNemar：两组结果逐题配对，b＝只有 A 对、c＝只有 B 对，精确二项双侧 p 值。

用法：uv run python -m eval.exam_report --questions Q.jsonl --results A.graded.jsonl \
    [--compare B.graded.jsonl] [--metric loose] [--group question_type,form] [--output report.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

Record = dict[str, Any]


def read_jsonl(path: Path) -> list[Record]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("record_type") == "summary":
                continue
            rows.append(row)
    return rows


def correctness(rows: list[Record], metric: str) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for row in rows:
        identifier = row.get("id") if "id" in row else (row.get("item") or {}).get("id")
        if identifier is None:
            continue
        if isinstance(row.get(metric), dict):
            value = row[metric].get("correct")
        else:
            value = row.get("correct")
        if value is None:
            continue
        if identifier in out:
            raise ValueError(f"重复题目：{identifier}")
        out[str(identifier)] = bool(value)
    return out


def guess_rate(item: Record) -> float | None:
    grading = item.get("grading")
    if isinstance(grading, dict):
        if grading.get("kind") == "choice":
            return 1 / len(grading["labels"])
        if grading.get("kind") == "yes_no":
            return 0.5
        return None
    if isinstance(item.get("choices"), dict) and item["choices"]:
        return 1 / len(item["choices"])
    if type(item.get("answer")) is bool:
        return 0.5
    return None


def gold_key(item: Record) -> str:
    return json.dumps(item.get("answer"), ensure_ascii=False, sort_keys=True)


def cluster_of(item: Record) -> str:
    return str(item.get("entity_id") or item.get("id"))


def field(item: Record, name: str) -> Any:
    if name in item:
        return item[name]
    metadata = item.get("metadata") or {}
    return metadata.get(name)


def group_fn(spec: str) -> Callable[[Record], str]:
    names = [n.strip() for n in spec.split(",") if n.strip()]

    def key(item: Record) -> str:
        return "/".join(str(field(item, n)) for n in names)

    return key


def baselines(items: list[Record]) -> Record:
    rates = [guess_rate(i) for i in items]
    # 开放作答题猜中概率记 0；整组都没有可猜题型时记 null。
    guess = (
        sum(r or 0.0 for r in rates) / len(rates)
        if any(r is not None for r in rates)
        else None
    )
    counts = Counter(gold_key(i) for i in items)
    top, top_n = counts.most_common(1)[0] if counts else ("", 0)
    return {
        "guess": guess,
        "majority": top_n / len(items) if items else None,
        "majority_answer": json.loads(top) if top else None,
    }


def corrected(accuracy: float | None, guess: float | None) -> float | None:
    if accuracy is None or guess is None or guess >= 1:
        return None
    return (accuracy - guess) / (1 - guess)


def cluster_bootstrap(
    items: list[Record], correct: dict[str, bool], *, draws: int = 2000, seed: int = 20261117,
    other: dict[str, bool] | None = None,
) -> tuple[float, float] | None:  # fmt: skip
    """按实体整簇重抽；给 other 时返回差值（A−B）的区间。"""
    clusters: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for item in items:
        identifier = str(item["id"])
        if identifier not in correct or (other is not None and identifier not in other):
            continue
        a = int(correct[identifier])
        b = int(other[identifier]) if other is not None else 0
        clusters[cluster_of(item)].append((a, b))
    keys = sorted(clusters)
    if not keys:
        return None
    if len(keys) < 2:
        # 整组只有一个“实体”（如回合结束结算的伪实体）时退回按题重抽。
        clusters = {f"{k}#{n}": [v] for k in keys for n, v in enumerate(clusters[k])}
        keys = sorted(clusters)
    sums = [
        (
            sum(a for a, _ in clusters[k]),
            sum(b for _, b in clusters[k]),
            len(clusters[k]),
        )
        for k in keys
    ]
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        sample = rng.choices(sums, k=len(sums))
        total_a = sum(s[0] for s in sample)
        total_b = sum(s[1] for s in sample)
        total_n = sum(s[2] for s in sample)
        values.append(
            (total_a - total_b) / total_n if other is not None else total_a / total_n
        )
    values.sort()
    low = values[int(0.025 * (draws - 1))]
    high = values[math.ceil(0.975 * (draws - 1))]
    return low, high


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> Record:
    """精确二项双侧检验；只计两边都有结果的题。"""
    shared = sorted(set(a) & set(b))
    only_a = sum(a[k] and not b[k] for k in shared)
    only_b = sum(b[k] and not a[k] for k in shared)
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
        p = float(min(Fraction(1), Fraction(2 * tail, 2**n)))
    return {"paired": len(shared), "only_a": only_a, "only_b": only_b, "p_value": p}


def report(
    items: list[Record],
    results: dict[str, bool],
    *,
    compare: dict[str, bool] | None = None,
    group: Callable[[Record], str] | None = None,
    draws: int = 2000,
) -> Record:
    group = group or group_fn("question_type")
    groups: dict[str, list[Record]] = defaultdict(list)
    for item in items:
        groups[group(item)].append(item)
    groups["(全部)"] = list(items)
    out: Record = {"groups": {}}
    for name in sorted(groups, key=lambda g: (g != "(全部)", g)):
        members = groups[name]
        scored = [i for i in members if str(i["id"]) in results]
        acc = (
            sum(results[str(i["id"])] for i in scored) / len(scored) if scored else None
        )
        base = baselines(members)
        entry: Record = {
            "n": len(members),
            "scored": len(scored),
            "accuracy": acc,
            **base,
            "corrected": corrected(acc, base["guess"]),
            "ci95": cluster_bootstrap(scored, results, draws=draws),
            "clusters": len({cluster_of(i) for i in scored}),
        }
        if compare is not None:
            paired = [
                i
                for i in members
                if str(i["id"]) in results and str(i["id"]) in compare
            ]
            acc_b = (
                sum(compare[str(i["id"])] for i in paired) / len(paired)
                if paired
                else None
            )
            entry["compare_accuracy"] = acc_b
            entry["diff"] = (
                sum(results[str(i["id"])] for i in paired) / len(paired) - acc_b
                if paired and acc_b is not None
                else None
            )
            entry["diff_ci95"] = cluster_bootstrap(
                paired, results, other=compare, draws=draws
            )
            entry["mcnemar"] = mcnemar(
                {str(i["id"]): results[str(i["id"])] for i in paired},
                {str(i["id"]): compare[str(i["id"])] for i in paired},
            )
        out["groups"][name] = entry
    return out


def markdown(rep: Record) -> str:
    has_compare = any("mcnemar" in g for g in rep["groups"].values())
    head = "| 分组 | 题数 | 正确率 | 95%区间（按实体） | 猜测基线 | 多数答案基线 | 校正分 |"
    sep = "| --- | ---: | ---: | --- | ---: | ---: | ---: |"
    if has_compare:
        head += " 对照正确率 | 差值 | 差值区间 | McNemar p |"
        sep += " ---: | ---: | --- | ---: |"

    def pct(x: float | None) -> str:
        return "—" if x is None else f"{100 * x:.1f}"

    def ci(x: Any) -> str:
        return "—" if not x else f"{100 * x[0]:.1f}–{100 * x[1]:.1f}"

    lines = [head, sep]
    for name, g in rep["groups"].items():
        row = (f"| {name} | {g['n']} | {pct(g['accuracy'])} | {ci(g['ci95'])} | {pct(g['guess'])} | "
               f"{pct(g['majority'])} | {pct(g['corrected'])} |")  # fmt: skip
        if has_compare:
            m = g.get("mcnemar") or {}
            row += f" {pct(g.get('compare_accuracy'))} | {pct(g.get('diff'))} | {ci(g.get('diff_ci95'))} | "
            row += f"{m.get('p_value', float('nan')):.3g} |"
        lines.append(row)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--metric", choices=("loose", "strict"), default="loose")
    parser.add_argument(
        "--group",
        default="question_type",
        help="逗号分隔的字段名，可取题目顶层或 metadata 字段",
    )
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    items = read_jsonl(args.questions)
    results = correctness(read_jsonl(args.results), args.metric)
    compare = (
        correctness(read_jsonl(args.compare), args.metric) if args.compare else None
    )
    rep = report(
        items, results, compare=compare, group=group_fn(args.group), draws=args.draws
    )
    rep["markdown"] = markdown(rep)
    if args.output:
        args.output.write_text(
            json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(rep["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
