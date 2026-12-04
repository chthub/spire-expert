"""题库报告辅助（eval.exam_report）与判分器审计（eval.grader_audit）的测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval import exam_report as X
from eval import grader_audit as A


def items() -> list[dict[str, Any]]:
    out = []
    for k in range(40):
        out.append({"id": f"c{k}", "entity_id": f"E{k % 8}", "question_type": "choice_q", "answer": "A" if k % 4 else "B",
                    "choices": {"A": "1", "B": "2", "C": "3", "D": "4"}})  # fmt: skip
        out.append(
            {
                "id": f"y{k}",
                "entity_id": f"E{k % 8}",
                "question_type": "yn",
                "answer": k % 5 != 0,
            }
        )
        out.append(
            {
                "id": f"n{k}",
                "entity_id": f"E{k % 8}",
                "question_type": "num",
                "answer": k,
            }
        )
    return out


def test_baselines_and_corrected() -> None:
    rep = X.report(items(), {i["id"]: True for i in items()}, draws=200)
    choice = rep["groups"]["choice_q"]
    assert (
        choice["guess"] == 0.25
        and choice["majority"] == 0.75
        and choice["corrected"] == 1.0
    )
    assert (
        rep["groups"]["yn"]["guess"] == 0.5 and rep["groups"]["yn"]["majority"] == 0.8
    )
    assert rep["groups"]["num"]["guess"] is None
    robust = {
        "id": "r",
        "grading": {"kind": "choice", "labels": list("ABCDE")},
        "answer": "A",
    }
    assert X.guess_rate(robust) == 0.2


def test_mcnemar_exact() -> None:
    a = {str(k): k < 10 for k in range(20)}
    b = {str(k): False for k in range(20)}
    m = X.mcnemar(a, b)
    assert (m["only_a"], m["only_b"]) == (10, 0)
    assert abs(m["p_value"] - 2 / 2**10) < 1e-12
    assert X.mcnemar(a, a)["p_value"] == 1.0


def test_cluster_bootstrap_brackets_accuracy() -> None:
    data = items()
    results = {i["id"]: (int(i["id"][1:]) % 3 != 0) for i in data}
    low, high = X.cluster_bootstrap(data, results, draws=500) or (0, 0)
    acc = sum(results.values()) / len(results)
    assert low <= acc <= high and high - low < 0.5
    diff = X.cluster_bootstrap(
        data, results, other={k: True for k in results}, draws=300
    )
    assert diff is not None and diff[1] <= 0


def test_cli(tmp_path: Path) -> None:
    data = items()
    qpath, rpath, cpath = (
        tmp_path / "q.jsonl",
        tmp_path / "r.jsonl",
        tmp_path / "c.jsonl",
    )
    qpath.write_text("".join(json.dumps(i) + "\n" for i in data))
    rpath.write_text(
        "".join(
            json.dumps({"id": i["id"], "loose": {"correct": True}}) + "\n" for i in data
        )
    )
    cpath.write_text(
        "".join(json.dumps({"id": i["id"], "correct": False}) + "\n" for i in data)
    )
    assert X.main(["--questions", str(qpath), "--results", str(rpath), "--compare", str(cpath), "--draws", "50",
                   "--output", str(tmp_path / "o.json")]) == 0  # fmt: skip
    out = json.loads((tmp_path / "o.json").read_text())
    assert out["groups"]["(全部)"]["mcnemar"]["only_a"] == len(data)


def test_reverse_check_flags_permissive_grader() -> None:
    data = [{"id": str(k), "answer": k % 3} for k in range(30)]

    def exact(reply: str, item: dict[str, Any]) -> dict[str, Any]:
        return {"correct": reply == str(item["answer"])}

    def permissive(reply: str, item: dict[str, Any]) -> dict[str, Any]:
        del reply, item
        return {"correct": True}

    def gold(i: dict[str, Any]) -> str:
        return str(i["answer"])

    def group(i: dict[str, Any]) -> str:
        del i
        return "g"

    good = A.reverse_check(data, gold_reply=gold, bare_value=gold, strict=exact, loose=exact,
                           group_key=group, value_key=gold)  # fmt: skip
    bad = A.reverse_check(data, gold_reply=gold, bare_value=gold, strict=exact, loose=permissive,
                          group_key=group, value_key=gold)  # fmt: skip
    assert good["by_wrap"]["{x}"]["loose"] == 0
    assert bad["by_wrap"]["{x}"]["loose"] == bad["pairs"] == 30


def test_main_grader_reverse_on_sample() -> None:
    from eval import knowledge_exam as K

    sample = [
        {
            "id": "a",
            "question_type": "number",
            "answer": 3,
            "metadata": {"form": "number"},
        },
        {
            "id": "b",
            "question_type": "number",
            "answer": 5,
            "metadata": {"form": "number"},
        },
        {
            "id": "c",
            "question_type": "yes_no",
            "answer": True,
            "metadata": {"form": "yes_no", "yes_no_equivalent": True},
        },
        {
            "id": "d",
            "question_type": "yes_no",
            "answer": False,
            "metadata": {"form": "yes_no", "yes_no_equivalent": True},
        },
    ]
    for s in sample:
        s["question"] = "题"
    rep = A.reverse_check(sample, gold_reply=A.main_gold_reply, bare_value=A.main_bare, strict=K.grade_question,
                          loose=K.grade_question_loose, group_key=A.main_group_key, value_key=A.main_value_key)  # fmt: skip
    # 前三种包装（别题金标原文／自然句／结论行）应全判错；犹豫式包装的已知问题见评测设施报告。
    plain = ("{x}", "我记得答案是{x}。", "结论：{x}")
    assert all(rep["by_wrap"][w]["loose"] == 0 for w in plain)
