"""merged_v6_2 的回归：X费是非题正反例与训练两面样本、数值题训练答案末行格式、落盘数据与 merged_v6_1 的关系。"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import pytest

from datagen.knowledge import merged_v6_2 as M
from eval.knowledge_exam import grade_question


def _pair(card: str, up: bool, adopt: bool, name: str) -> dict[str, Any]:
    db = M.cards()
    c = db[card]
    upz = "升级后" if up else "未升级时"
    rule = "采用X费用" if adopt else "的耗能是固定数值，不是X费"
    item = {
        "id": f"exam/cards/{card}/x/{int(up)}",
        "category": "cards",
        "entity_id": card,
        "character": c["character"],
        "question": f"判断下述说法是否成立：{name}{upz}{rule}。",
        "answer": c["x_cost"] if adopt else not c["x_cost"],
        "metadata": {"answer_sources": [], "rebalanced": "negated", "exam_skill": "yes_no", "form": "yes_no"},
    }
    return M.xcost_pairs([item], db)[0]


def test_fixed_cost_rules() -> None:
    db = M.cards()
    assert M.fixed_cost_ok(db["ABRASIVE"])  # 固定3费
    assert not M.fixed_cost_ok(db["WHIRLWIND"])  # X费
    assert not M.fixed_cost_ok(db["BURN"])  # 不能被打出
    assert M.wrong_cost(0, "k") == 1
    assert all(M.wrong_cost(n, str(n)) != n and M.wrong_cost(n, str(n)) >= 0 for n in range(5))


def test_xcost_pairs_check_gamedb() -> None:
    p = _pair("WHIRLWIND", False, True, "旋风斩")
    assert p["card"]["x_cost"] and p["adopt"]
    bad = dict(_pair("ABRASIVE", False, True, "磨蚀")["item"], answer=True)
    with pytest.raises(ValueError):
        M.xcost_pairs([bad], M.cards())


def test_xcost_exam_counterexamples() -> None:
    pairs = [_pair("ABRASIVE", False, True, "磨蚀"), _pair("ABRASIVE", True, True, "磨蚀"), _pair("WHIRLWIND", True, True, "旋风斩"), _pair("BURN", False, False, "灼伤")]
    items, rep = M.xcost_exam(pairs)
    assert len(items) == 3  # 问“不是X费”的那一对不补
    by = {i["entity_id"] + i["id"].split("/")[-2]: i for i in items}
    assert by["WHIRLWINDup"]["answer"] is True and "是X费，不是固定数值" in by["WHIRLWINDup"]["question"]
    for k in ("ABRASIVEbase", "ABRASIVEup"):
        i = by[k]
        assert i["answer"] is False and i["metadata"][M.MARK] == "xcost_counter" and "rebalanced" not in i["metadata"]
        if i["metadata"]["xcost_variant"] == "wrong_cost":
            assert "固定的3费" not in i["question"] and i["metadata"]["true_cost"] == 3
    assert sum(rep.values()) == 3


def test_xcost_train_both_directions() -> None:
    pairs = [_pair("ABRASIVE", False, True, "磨蚀"), _pair("ABRASIVE", True, False, "磨蚀"), _pair("WHIRLWIND", False, True, "旋风斩")]
    rows, _ = M.xcost_train(pairs, set())
    per: dict[str, list[Any]] = {}
    for r in rows:
        assert r["metadata"][M.MARK] == "xcost_train" and r["metadata"]["source_class"] == "base"
        key = r["id"].rsplit("/", 1)[0]
        per.setdefault(key, []).append(r)
    for key, rs in per.items():
        nat = next(r for r in rs if r["id"].endswith("/natural"))
        pro = next(r for r in rs if r["id"].endswith("/protocol"))
        assert nat["metadata"]["xcost_direction"] != pro["metadata"]["xcost_direction"]
        assert nat["completion"][0]["content"].startswith("对。" if nat["metadata"]["answer_value"] else "不对。")
        assert json.loads(pro["completion"][0]["content"]) == {"答案": pro["metadata"]["answer_value"]}
    x = next(r for r in rows if r["metadata"]["entity_id"] == "WHIRLWIND" and r["id"].endswith("/natural"))
    assert "是X费牌" in x["completion"][0]["content"]


def test_fix_last_line_strict_gradable() -> None:
    def row(a: str, v: int, origin: str = "merged_v6_1/synergy") -> dict[str, Any]:
        return {
            "id": "r",
            "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "敌人一共失去多少生命？"}],
            "completion": [{"role": "assistant", "content": a}],
            "metadata": {"origin": origin, "answer_format": "natural", "answer_value": v},
        }

    rows = [row("规则：x\n应用：y\n结论：12。", 12), row("规则：x\n结论：全身撞击按5＋4＝9点格挡造成伤害。", 9, "merged_v6_1/play_timing_pair"), row("结论：12点。", 12, "merged_v6_1/play_timing_pair")]
    rep = M.fix_last_line(rows)
    assert rep["replaced"] == 2 and rep["appended"] == 1
    probe = {"answer": 0, "answer_type": "number", "metadata": {"answer_policy": "calculation_last_line"}}
    for r, v in zip(rows, (12, 9, 12), strict=True):
        a = r["completion"][0]["content"]
        assert a.splitlines()[-1] == str(v) and grade_question(a, {**probe, "answer": v})["correct"]
        assert r["prompt"][1]["content"].endswith(M.LAST_LINE_HINT)
    assert not grade_question("结论：12。", {**probe, "answer": 12})["correct"]  # 旧格式严格判分不认


@pytest.mark.skipif(not (M.OUT / "build_report.json").exists(), reason="merged_v6_2 未生成")
def test_built_data() -> None:
    old = {json.loads(x)["id"]: x for x in (M.SRC / "exam.jsonl").read_text().splitlines() if x.strip()}
    new = [json.loads(x) for x in (M.OUT / "exam.jsonl").read_text().splitlines() if x.strip()]
    kept = [i for i in new if not i["metadata"].get(M.MARK)]
    assert len(kept) == len(old) and all(i["id"] in old for i in kept)
    fam = Counter(i["answer"] for i in new if (m := M.XCOST_Q.match(i["question"])) and m["rule"] != "采用X费用")
    fam += Counter(i["answer"] for i in new if i["metadata"].get(M.MARK) == "xcost_counter")
    assert abs(fam[True] - fam[False]) <= 0.1 * sum(fam.values())
    exam_q = {i["question"] for i in new}
    fixed = 0
    with (M.OUT / "qa.jsonl").open() as fh:
        for line in fh:
            if '"v62_added"' not in line and '"v62_fix"' not in line:
                continue
            r = json.loads(line)
            q = r["prompt"][1]["content"]
            q = json.loads(q)["question"] if q.startswith("{") else q
            assert q not in exam_q
            if r["metadata"].get("v62_fix"):
                fixed += 1
                probe = {"answer": r["metadata"]["answer_value"], "answer_type": "number", "metadata": {"answer_policy": "calculation_last_line"}}
                assert grade_question(r["completion"][0]["content"], probe)["correct"]
    assert fixed == 95
