"""计算题末行协议与旧严格 JSON 协议隔离；不联网、不加载模型。"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from eval import knowledge_exam as exam


def calculation(**extra: Any) -> dict[str, Any]:
    return {
        "id": "calculation",
        "category": "卡牌",
        "question_type": "application",
        "character": None,
        "question": "基础伤害12，加4点力量，无其他修正，造成多少伤害？",
        "answer_type": "number",
        "answer": 16,
        "metadata": {"answer_policy": "calculation_last_line"},
        **extra,
    }


@pytest.mark.parametrize(
    "content",
    [
        "16",
        "12+4=16\n16",
        "12+4=16\n答案：16",
        "12+4=16\n16 点",
        "12+4=16\n答案: 16 点伤害",
        "  12+4=16\r\n\t16  \r\n  \r\n",
        "16.0",
        "+16",
        "1.6e1",
        # 主分数只读末行；矛盾、其他候选和错误算式均不覆盖最终答案。
        "12+4=999\n16",
        "答案：999\n16",
        '解释含多个数值12、4。\n{"答案":999}\n16',
        "NaN\n16",
    ],
)
def test_calculation_accepts_only_final_numeric_assertion(content: str) -> None:
    result = exam.grade_question(content, calculation())
    assert result == {"correct": True, "parsed_answer": 16, "error": None}
    assert exam.grade_answer(content, 16)["correct"] is False


@pytest.mark.parametrize(
    "content",
    [
        "",
        " \n\t\n",
        "12+4=16",
        "12+4=16\n答案：12+4=16",
        "12+4=16\n16=16",
        "12+4=16\n16、17",
        "12+4=16\n16 17",
        "12+4=16\n16 或 17",
        "12+4=16\n16/17",
        "12+4=16\n[16]",
        '12+4=16\n{"答案":16}',
        '12+4=16\n"16"',
        "12+4=16\n16\n补充说明",
        "12+4=16\n16\n```",
        "12+4=16\n不是17而是16",
        "12+4=16\n16点（基础12）",
        "12+4=16\n约16",
        "12+4=16\n16%",
        "12+4=16\nNaN",
        "12+4=16\ninf",
        "12+4=16\n-Infinity",
        "12+4=16\n答案：NaN",
        "12+4=16\n1e999",
        "12+4=16\n答案：-1e999 点",
        "12+4=16\ntrue",
        "12+4=16\n十六",
    ],
)
def test_calculation_rejects_non_single_or_nonfinite_last_line(content: str) -> None:
    result = exam.grade_question(content, calculation())
    assert result["correct"] is False
    assert result["parsed_answer"] is None
    assert result["error"]["type"] == "format_error"


@pytest.mark.parametrize(
    "content,expected",
    [("-2", -2), ("0", 0), (".5", 0.5), ("-1.25e-2", -0.0125)],
)
def test_calculation_preserves_numeric_value(content: str, expected: float) -> None:
    assert exam.grade_question(content, calculation(answer=expected))["correct"]


def test_calculation_wrong_final_value_cannot_use_earlier_correct_value() -> None:
    result = exam.grade_question("12+4=16\n16\n15", calculation())
    assert result == {
        "correct": False,
        "parsed_answer": 15,
        "error": {"type": "wrong_answer", "message": "答案与标准答案不符"},
    }
    # 提取结果与金标无关。
    assert exam.grade_question("12+4=16\n15", calculation(answer=15))["correct"]


@pytest.mark.parametrize(
    "answer,extra,content,correct",
    [
        (16, {}, '{"答案":16}', True),
        (16, {}, '{"答案":"16"}', False),
        (16, {}, '{"answer":16}', False),
        (16, {}, "16", False),
        (16, {}, "12+4=16\n16", False),
        (16, {}, '{"答案":true}', False),
        ("A", {"choices": {"A": "16", "B": "17"}}, '{"答案":"A"}', True),
        ("A", {"choices": {"A": "16", "B": "17"}}, "A", False),
        ("A", {"choices": {"A": "16", "B": "17"}}, '{"答案":16}', False),
        ("A", {"choices": {"A": "16", "B": "17"}}, '{"答案":"a"}', False),
    ],
)
def test_unmarked_items_keep_legacy_grading(
    answer: Any, extra: dict[str, Any], content: str, correct: bool
) -> None:
    item = calculation(answer=answer, metadata={"unrelated": "preserved"}, **extra)
    assert exam.grade_question(content, item) == exam.grade_answer(content, answer)
    assert exam.grade_question(content, item)["correct"] is correct
    assert exam.build_messages(item)[0]["content"] == exam.SYSTEM_PROMPT


def test_item_aware_prompt_whitelist_and_legacy_custom_prompt() -> None:
    item = calculation(
        answer=123456789,
        source="PRIVATE_SOURCE",
        system_prompt=exam.SYSTEM_PROMPT,
        metadata={
            "answer_policy": "calculation_last_line",
            "derivation": "PRIVATE_DERIVATION",
        },
    )
    messages = exam.build_messages(item)
    assert messages[0]["content"] == exam.CALCULATION_SYSTEM_PROMPT
    assert "最后" in messages[0]["content"]
    assert json.loads(messages[1]["content"]) == {"question": item["question"]}
    assert all(
        secret not in str(messages)
        for secret in ("123456789", "PRIVATE_SOURCE", "PRIVATE_DERIVATION")
    )
    legacy = {key: value for key, value in item.items() if key != "metadata"}
    assert exam.build_messages(legacy)[0]["content"] == exam.SYSTEM_PROMPT
    legacy["system_prompt"] = "保留旧自定义输入，逐字不变。"
    assert exam.build_messages(legacy)[0]["content"] == legacy["system_prompt"]


@pytest.mark.parametrize(
    "extra",
    [
        {"answer_type": "choice"},
        {"answer_type": "text"},
        {"answer_type": None},
        {"answer": "16"},
        {"answer": True},
        {"answer": [16]},
        {"answer": {"value": 16}},
        {"answer": None},
        {"answer": float("nan")},
        {"answer": float("inf")},
        {"choices": {}},
        {"choices": {"A": "16"}},
        {"question_type": "choice"},
        {"question_type": "multiple_choice"},
        {"question_type": "选择题"},
        {"metadata": {"answer_policy": "unknown"}},
        {"metadata": {"answer_policy": None}},
        {"metadata": {"answer_policy": ["calculation_last_line"]}},
        {"metadata": None},
    ],
)
def test_jsonl_loader_rejects_invalid_policy(
    tmp_path: Path, extra: dict[str, Any]
) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps(calculation(**extra)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="第 1 行"):
        exam.load_questions(path)
    with pytest.raises((ValueError, TypeError)):
        exam.build_messages(calculation(**extra))
    with pytest.raises((ValueError, TypeError)):
        exam.grade_question("16", calculation(**extra))


def test_jsonl_loader_requires_explicit_numeric_answer_type(tmp_path: Path) -> None:
    item = calculation()
    del item["answer_type"]
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="answer_type=number"):
        exam.load_questions(path)


def test_jsonl_loader_preserves_policy_and_native_number(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    item = calculation()
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    assert exam.load_questions(path) == [item]
    assert type(exam.load_questions(path)[0]["answer"]) is int


def test_run_exam_dispatches_by_item_and_preserves_full_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = "12+4=999\n第一行的计算有错也不影响末行评分。\n答案：16\n\n"
    monkeypatch.setattr(
        exam,
        "request_completion",
        lambda *args, **kwargs: exam.Completion(content, {"completion_tokens": 35}),
    )
    items = [calculation(), calculation(id="memory", metadata={})]
    rows, summary = exam.run_exam(items, base_urls=["http://invalid/v1"])
    assert summary["correct"] == 1
    assert summary["accuracy_denominator"] == 2
    assert [row["correct"] for row in rows] == [True, False]
    assert all(row["content"] == content for row in rows)
    assert rows[0]["item"] == items[0]
    assert rows[0]["messages"] == exam.build_messages(items[0])
    assert rows[1]["messages"][0]["content"] == exam.SYSTEM_PROMPT


def test_calculation_truncation_remains_response_error_and_preserves_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = "12+4=16\n16"
    monkeypatch.setattr(
        exam,
        "request_completion",
        lambda *args, **kwargs: exam.Completion(content, {"total_tokens": 7}, "length"),
    )
    rows, _ = exam.run_exam([calculation()], base_urls=["http://invalid/v1"])
    assert rows[0]["correct"] is False
    assert rows[0]["error"]["type"] == "response_error"
    assert rows[0]["content"] == content
    assert rows[0]["usage"] == {"total_tokens": 7}


@pytest.mark.parametrize(
    "mode,error",
    [
        ("perfect", None),
        ("wrong", "wrong_answer"),
        ("malformed", "format_error"),
        ("error", "request_error"),
    ],
)
def test_calculation_mock_modes(mode: str, error: str | None) -> None:
    rows, summary = exam.run_exam([calculation()], mock=mode)
    assert rows[0]["correct"] is (mode == "perfect")
    assert summary["errors"] == ({error: 1} if error else {})


def test_calculation_cli_mock_jsonl(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, output = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    source.write_text(json.dumps(calculation()) + "\n", encoding="utf-8")
    assert exam.main(["--mock", "--input", str(source), "--output", str(output)]) == 0
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert records[0]["content"] == "16"
    assert records[0]["correct"] is True
    assert records[-1]["summary"]["correct"] == 1
    assert json.loads(capsys.readouterr().out)["total"] == 1


def test_revision_is_pure_deep_copy_and_preserves_review_evidence() -> None:
    review = {"fingerprint": "old-fingerprint", "verdict": {"answer_valid": True}}
    old = calculation(
        metadata={"review": review, "answer_sources": [{"path": "source.rs"}]},
        system_prompt="旧输出协议，仅 JSON。",
    )
    del old["answer_type"]
    before = deepcopy(old)
    revised = exam.revise_calculation_protocol([old])[0]
    assert old == before
    assert revised["metadata"]["review"] == review
    assert revised["metadata"]["answer_sources"] == old["metadata"]["answer_sources"]
    assert revised["system_prompt"] == old["system_prompt"]
    revision = revised["metadata"]["exam_protocol_revision"]
    assert revision["kind"] == "format_protocol_only"
    assert revision["original_review"] == review
    assert revision["previous_system_prompt"] == old["system_prompt"]
    assert revision["previous_answer_type"] == {"present": False, "value": None}
    assert revision["previous_answer_policy"] == {"present": False, "value": None}
    assert revised["metadata"]["answer_policy"] == "calculation_last_line"
    assert revised["answer_type"] == "number"
    assert exam.build_messages(revised)[0]["content"] == exam.CALCULATION_SYSTEM_PROMPT
    revised["metadata"]["review"]["verdict"]["answer_valid"] = False
    revised["metadata"]["answer_sources"][0]["path"] = "changed.rs"
    assert old == before
    assert revision["original_review"] == review


@pytest.mark.parametrize(
    "extra",
    [
        {"question_type": "numeric"},
        {"question_type": "mechanism_explanation"},
        {"answer": "16"},
        {"answer": "A"},
        {"answer": True},
        {"answer": [16]},
        {"answer": {"value": 16}},
        {"answer": None},
        {"choices": {}},
        {"choices": {"A": "16"}},
    ],
)
def test_revision_leaves_memory_choice_and_non_numeric_items_unchanged(
    extra: dict[str, Any],
) -> None:
    old = calculation(metadata={"review": {"fingerprint": "preserved"}}, **extra)
    revised = exam.revise_calculation_protocol([old])
    assert revised == [old]
    assert revised[0] is not old
    assert revised[0]["metadata"] is not old["metadata"]


@pytest.mark.parametrize("answer", [float("nan"), float("inf"), float("-inf")])
def test_revision_does_not_mark_nonfinite_numbers(answer: float) -> None:
    old = calculation(answer=answer, metadata={})
    result = exam.revise_calculation_protocol([old])[0]
    assert result["metadata"] == {}


def test_revision_is_idempotent_and_supports_empty_or_missing_metadata() -> None:
    old = calculation()
    del old["metadata"]
    del old["answer_type"]
    once = exam.revise_calculation_protocol([old])
    twice = exam.revise_calculation_protocol(once)
    assert twice == once
    assert twice[0] is not once[0]
    assert exam.revise_calculation_protocol([]) == []
    assert exam.revise_calculation_protocol([calculation()]) == [calculation()]


def test_revision_tracks_existing_answer_type_and_revision() -> None:
    old = calculation(
        answer_type="legacy_number",
        metadata={"exam_protocol_revision": {"kind": "historical"}},
    )
    revised = exam.revise_calculation_protocol([old])[0]
    revision = revised["metadata"]["exam_protocol_revision"]
    assert revision["previous_answer_type"] == {
        "present": True,
        "value": "legacy_number",
    }
    assert revision["previous_revision"] == {"kind": "historical"}
    assert old["answer_type"] == "legacy_number"


@pytest.mark.parametrize(
    "filename,total,changed",
    [("paired_exam.jsonl", 107, 20), ("transfer_exam.jsonl", 10, 10)],
)
def test_legacy_diagnostic_revision_full_protocol_regression(
    tmp_path: Path,
    filename: str,
    total: int,
    changed: int,
) -> None:
    source = Path("data/knowledge/v0/diverse/preview") / filename
    if not source.exists():
        pytest.skip("旧诊断题库未在本地提供")
    original_bytes = source.read_bytes()
    old = exam.load_questions(source)
    revised = exam.revise_calculation_protocol(old)
    assert len(revised) == total
    assert sum(a != b for a, b in zip(old, revised, strict=True)) == changed
    output = tmp_path / filename
    output.write_text(
        "".join(
            json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n"
            for item in revised
        ),
        encoding="utf-8",
    )
    assert exam.load_questions(output) == revised
    for before, after in zip(old, revised, strict=True):
        for field in ("question", "answer", "choices"):
            assert (field in before) == (field in after)
            assert json.dumps(before.get(field), ensure_ascii=False) == json.dumps(
                after.get(field), ensure_ascii=False
            )
        assert exam.build_messages(before)[1] == exam.build_messages(after)[1]
        numeric = json.dumps(after["answer"], ensure_ascii=False, allow_nan=False)
        strict = json.dumps(
            {"答案": after["answer"]}, ensure_ascii=False, allow_nan=False
        )
        if before != after:
            assert exam.grade_question(f"1+1=999\n答案：{numeric}", after)["correct"]
            assert not exam.grade_question(f"{numeric}\n1+1=2", after)["correct"]
            assert not exam.grade_question(strict, after)["correct"]
            for field, value in before.get("metadata", {}).items():
                assert after["metadata"][field] == value
        else:
            assert exam.build_messages(before) == exam.build_messages(after)
            assert exam.grade_question(strict, after) == exam.grade_answer(
                strict, before["answer"]
            )
    rows, summary = exam.run_exam(revised, mock="perfect")
    assert len(rows) == summary["correct"] == total
    assert source.read_bytes() == original_bytes


def test_published_diagnostic_protocol_revision_matches_sources() -> None:
    root = Path("data/knowledge/v0/full_v1")
    manifest_path = root / "exam_protocol_revision.json"
    if not manifest_path.exists():
        pytest.skip("full_v1 诊断协议修订尚未发布")
    report = exam.strict_json(manifest_path.read_text(encoding="utf-8"))
    assert report["kind"] == "format_protocol_only"
    datasets = report["datasets"]
    assert sum(record["questions"] for record in datasets) == 117
    assert sum(record["policy_changed_questions"] for record in datasets) == 30
    for record in datasets:
        source, target = Path(record["source"]), Path(record["output"])
        assert (
            hashlib.sha256(source.read_bytes()).hexdigest() == record["source_sha256"]
        )
        revised = exam.revise_calculation_protocol(exam.load_questions(source))
        assert exam.load_questions(target) == revised
        assert len(revised) == record["questions"] == record["protocol_roundtrip_passed"]
        assert record["question_answer_choices_unchanged"] is True
