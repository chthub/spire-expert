"""稳健性题库判分器（eval.robust_exam）与构建产物的回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval import robust_exam as R

ROOT = Path(__file__).resolve().parents[1]
EXAM = ROOT / "data/knowledge/v0/robust_v1/exam.jsonl"


def q(answer: Any, **grading: Any) -> dict[str, Any]:
    return {
        "id": "t",
        "category": "cards",
        "question": "题",
        "answer": answer,
        "grading": grading,
    }


def strict(reply: str, item: dict[str, Any]) -> bool:
    return R.grade_question(reply, item)["correct"]


def loose(reply: str, item: dict[str, Any]) -> bool:
    return R.grade_question_loose(reply, item)["correct"]


def test_number_unit_strict_requires_unit_and_loose_extracts() -> None:
    item = q(7, kind="number", wrapper="unit", unit="点")
    assert strict("7点", item) and strict("7 点。", item)
    assert not strict("7", item) and not strict("答案是7点", item)
    assert (
        loose("7", item)
        and loose("算一下：3+4=7\n7点", item)
        and loose("结论：7", item)
    )
    assert not loose("8点", item) and not loose("我记得答案是8点。", item)


def test_choice_labels_nfkc_and_none_option() -> None:
    item = q("②", kind="choice", wrapper="plain", labels=["①", "②", "③"],
             options={"①": "弃牌堆", "②": "消耗牌堆", "③": "以上都不对"})  # fmt: skip
    assert strict("②", item) and loose("答案是②", item) and loose("消耗牌堆", item)
    assert (
        not strict("①", item)
        and not loose("以上都不对", item)
        and not loose("弃牌堆", item)
    )
    upper = q(
        "c",
        kind="choice",
        wrapper="plain",
        labels=list("abc"),
        options={"a": "x", "b": "y", "c": "z"},
    )
    assert strict("c", upper) and loose("C", upper) and not strict("C", upper)


def test_yes_no_custom_words_and_negation() -> None:
    item = q(False, kind="yes_no", wrapper="plain", words=["带", "不带"])
    assert strict("不带", item) and loose("不带。它没有这个关键词", item)
    assert not strict("带", item) and not loose("带", item)
    en = q(True, kind="yes_no", wrapper="plain", words=["yes", "no"])
    assert strict("Yes", en) and loose("yes, it can", en) and not loose("no", en)


def test_text_accepted_aliases_and_answer_space() -> None:
    item = q("消耗牌堆", kind="text", wrapper="plain", accepted=["消耗牌堆", "消耗堆"],
             answer_space=["手牌", "弃牌堆", "消耗牌堆", "抽牌堆"])  # fmt: skip
    assert strict("消耗堆", item) and loose("它会进入消耗牌堆。", item)
    assert not loose("弃牌堆", item) and not loose("可能是弃牌堆也可能是消耗牌堆", item)


def test_reason_bracket_json_kv_wrappers() -> None:
    reason = q(5, kind="number", wrapper="reason")
    assert strict("因为打了两下。\n结论：5", reason) and not strict("结论：5", reason)
    assert loose("结论：5", reason) and not loose("依据。\n结论：6", reason)
    bracket = q(9, kind="number", wrapper="bracket")
    assert (
        strict("算一下【9】", bracket)
        and not strict("【9】【9】", bracket)
        and loose("【8】后来改成【9】", bracket)
    )
    js = q(3, kind="number", wrapper="json", json_keys=["delta"])
    assert (
        strict('{"delta": 3}', js)
        and not strict('{"答案": 3}', js)
        and loose('```json\n{"delta": "3"}\n```', js)
    )
    kv = q({"原版": 2, "升级版": 3}, kind="multi", wrapper="kv_lines")
    assert strict("原版：2\n升级版：3", kv) and not strict("原版：2", kv)
    assert loose("原版是2，升级版是3。", kv) and not loose("原版：3\n升级版：2", kv)


def test_set_and_list() -> None:
    item = q(
        ["保留", "消耗"],
        kind="set",
        wrapper="plain",
        universe=["消耗", "保留", "虚无"],
        empty_words=["没有"],
    )
    assert strict("消耗、保留", item) and not strict("消耗", item)
    empty = q([], kind="set", wrapper="plain", universe=["消耗"], empty_words=["没有"])
    assert strict("没有", empty) and loose("无", empty)
    lst = q([40, 42, 44], kind="list", wrapper="plain")
    assert (
        strict("40 42 44", lst)
        and loose("可能是：40, 42, 44", lst)
        and not strict("40,42,44", lst)
    )


def test_validation_and_messages(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        R.validate_grading({"kind": "choice", "wrapper": "plain", "labels": ["A"]}, "B")
    path = tmp_path / "q.jsonl"
    path.write_text(
        json.dumps(q(1, kind="number", wrapper="plain")) + "\n", encoding="utf-8"
    )
    item = R.load_questions(path)[0]
    assert R.build_messages(item) == [{"role": "user", "content": "题"}]
    item["system_prompt"] = "系统"
    assert R.build_messages(item)[0] == {"role": "system", "content": "系统"}


@pytest.mark.skipif(not EXAM.exists(), reason="robust_v1 题库未构建")
def test_built_exam_gold_and_reverse() -> None:
    from eval import grader_audit as A

    report = A.audit_robust(EXAM)
    gold = report["gold_self_check"]
    assert gold["strict"] == gold["items"] == gold["loose"]
    for stats in report["reverse"]["by_wrap"].values():
        assert stats["loose"] <= 0.005 * stats["pairs"]
    items = R.load_questions(EXAM)
    assert 1800 <= len(items) <= 2300
    meta_keys = {
        "fact_ids",
        "robust_group",
        "style",
        "answer_form",
        "holdout_card",
        "boss_mechanic",
        "handcrafted",
        "language",
    }
    assert all(meta_keys <= set(i["metadata"]) for i in items)
    assert sum(i["metadata"]["holdout_card"] for i in items) >= 100
    assert {i["metadata"]["system_variant"] for i in items} >= {
        "none",
        "friend",
        "quiz",
        "en",
    }


def test_fast_eval_score_public_accepts_robust_and_general(tmp_path: Path) -> None:
    from importlib import import_module

    from train.sft import knowledge_fast_eval as fast

    assert set(fast.PUBLIC_GRADERS) == {"public", "robust", "general"}
    robust_item = q(7, kind="number", wrapper="unit", unit="点")
    general_item = {"id": "g", "section": "math", "category": "m", "question": "1+1",
                    "checks": [{"type": "answer_number", "value": 2}], "reference": "2"}  # fmt: skip
    for name, item, reply in (
        ("robust", robust_item, "7点"),
        ("general", general_item, "2"),
    ):
        grader = import_module(fast.PUBLIC_GRADERS[name])
        raw = tmp_path / f"{name}.jsonl"
        record = {
            "id": item["id"],
            "messages": grader.build_messages(item),
            "content": reply,
            "finish_reason": "stop",
        }
        raw.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
        summary = fast.score_public(
            grader, [item], raw, tmp_path / f"{name}.summary.json"
        )
        assert summary["strict"]["correct"] == summary["loose"]["correct"] == 1
        assert summary["grader"].startswith(fast.PUBLIC_GRADERS[name])


def test_hedged_or_revised_answers_rejected() -> None:
    num = q(3, kind="number", wrapper="unit", unit="点")
    assert not loose("可能是3点，也可能是5点。", num)
    assert not loose("一开始我以为是3，后来重新算了一遍，最终答案是5。", num)
    yn = q(True, kind="yes_no", wrapper="plain", words=["可能", "不可能"])
    assert not loose("可能是可能，也可能是不可能。", yn)
    text = q(
        "我赢",
        kind="text",
        wrapper="plain",
        accepted=["我赢"],
        answer_space=["我赢", "我死", "继续打"],
    )
    assert not loose("可能是我赢，也可能是我死。", text) and not loose(
        "我以为我赢，最终答案是我死", text
    )
    kv = q({"原版": 2, "升级版": 3}, kind="multi", wrapper="kv_lines")
    assert not loose("可能是原版：2\n升级版：3，也可能是原版：1\n升级版：1", kv)
