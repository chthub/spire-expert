"""闭卷评测验收：所有请求均离线替身，不访问真实接口或 GPU。"""

from __future__ import annotations

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

import pytest

from eval import knowledge_exam as exam


def question(
    identifier: str | int = "q1", answer: Any = 6, **extra: Any
) -> dict[str, Any]:
    return {
        "id": identifier,
        "category": "卡牌",
        "question_type": "数值",
        "character": "铁甲战士",
        "question": "打击的基础伤害是多少？",
        "answer": answer,
        **extra,
    }


def write_questions(path: Path, items):
    path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("content", "expected", "correct", "error"),
    [
        (' {"答案":6}\n', 6, True, None),
        ('{"答案":6.0}', 6, True, None),
        ('{"答案":"6"}', 6, False, "wrong_answer"),
        ('{"答案":true}', 1, False, "wrong_answer"),
        ('{"答案":1}', True, False, "wrong_answer"),
        ('{"答案":{"伤害":[true]}}', {"伤害": [1]}, False, "wrong_answer"),
        ('{"答案":{"伤害":6,"段数":1}}', {"段数": 1, "伤害": 6}, True, None),
        ('{"答案":[2,1]}', [1, 2], False, "wrong_answer"),
        ('{"答案":null}', None, True, None),
        ('{"答案":"A"}', "A", True, None),
        ('{"答案":" A "}', "A", False, "wrong_answer"),
        ('{"答案":6.00001}', 6, False, "wrong_answer"),
        ('{"答案":6,"理由":"猜测"}', 6, False, "format_error"),
        ('{"答案":0,"答案":6}', 6, False, "format_error"),
        ('{"答案":{"x":0,"x":1}}', {"x": 1}, False, "format_error"),
        ('```json\n{"答案":6}\n```', 6, False, "format_error"),
        ('解释：{"答案":6}', 6, False, "format_error"),
        ('{"答案":6} 其他文字', 6, False, "format_error"),
        ('{"答案":6}{"答案":6}', 6, False, "format_error"),
        ('{"答案":6', 6, False, "format_error"),
        ('[ {"答案":6} ]', 6, False, "format_error"),
        ("{}", 6, False, "format_error"),
        ('{"answer":6}', 6, False, "format_error"),
        ('{"答案":NaN}', 6, False, "format_error"),
        ('{"答案":Infinity}', 6, False, "format_error"),
        ('{"答案":1e999}', 6, False, "format_error"),
    ],
)
def test_strict_grading(content, expected, correct, error):
    result = exam.grade_answer(content, expected)
    assert result["correct"] is correct
    assert (result["error"]["type"] if result["error"] else None) == error


def test_request_input_is_whitelisted():
    item = question(
        answer="SECRET",
        choices={"A": "6", "B": "9"},
        source="PRIVATE",
        explanation="HIDDEN",
    )
    messages = exam.build_messages(item)
    assert messages[0] == {"role": "system", "content": exam.SYSTEM_PROMPT}
    assert json.loads(messages[1]["content"]) == {
        "question": item["question"],
        "choices": item["choices"],
    }
    assert len(messages) == 2
    assert not any(
        secret in str(messages)
        for secret in ("SECRET", "PRIVATE", "HIDDEN", "铁甲战士")
    )
    assert json.loads(exam.build_messages(question())[1]["content"]) == {
        "question": item["question"]
    }


@pytest.mark.parametrize(
    "mode,correct,error",
    [
        ("perfect", 3, None),
        ("wrong", 0, "wrong_answer"),
        ("malformed", 0, "format_error"),
        ("error", 0, "request_error"),
    ],
)
def test_mock_modes_are_completely_offline(monkeypatch, mode, correct, error):
    def forbidden(*args, **kwargs):
        pytest.fail("mock 禁止调用网络传输")

    monkeypatch.setattr(exam, "urlopen", forbidden)
    monkeypatch.setattr(exam, "request_completion", forbidden)
    items = [
        question(),
        question("q2", True, category="遗物", character=None),
        question("q3", [1, 2], question_type="生命区间"),
    ]
    rows, summary = exam.run_exam(
        items, mock=mode, concurrency=3, base_urls=["http://must-not-connect/v1"]
    )
    assert summary["correct"] == correct
    assert summary["total"] == summary["accuracy_denominator"] == 3
    assert summary["accuracy"] == correct / 3
    assert summary["errors"] == ({error: 3} if error else {})
    assert summary["usage"]["total_tokens"] is None
    assert summary["usage"]["total_tokens_reported_questions"] == 0
    assert [row["item"]["id"] for row in rows] == ["q1", "q2", "q3"]
    assert all(
        row["base_url"] is None and row["usage"] is None and row["elapsed_seconds"] >= 0
        for row in rows
    )
    assert summary["wall_seconds"] >= 0
    assert {entry["category"]: entry["total"] for entry in summary["by_category"]} == {
        "卡牌": 2,
        "遗物": 1,
    }
    assert {
        entry["question_type"]: entry["total"] for entry in summary["by_question_type"]
    } == {"数值": 2, "生命区间": 1}
    assert {
        entry["character"]: entry["total"] for entry in summary["by_character"]
    } == {"铁甲战士": 2, None: 1}


def test_round_robin_is_by_input_index_and_requests_are_concurrent(monkeypatch):
    barrier = threading.Barrier(3)
    lock = threading.Lock()
    seen = {}

    def fake(messages, *, base_url, **kwargs):
        text = json.loads(messages[1]["content"])["question"]
        with lock:
            seen[text] = (base_url, threading.get_ident())
        barrier.wait(timeout=5)
        return exam.Completion(
            '{"答案":6}',
            {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        )

    monkeypatch.setattr(exam, "request_completion", fake)
    items = [question(f"q{i}", question=f"题目{i}") for i in range(6)]
    rows, summary = exam.run_exam(
        items, concurrency=3, base_urls=["http://a/v1", "http://b/v1"], model="test"
    )
    assert [row["base_url"] for row in rows] == ["http://a/v1", "http://b/v1"] * 3
    assert [seen[f"题目{i}"][0] for i in range(6)] == [row["base_url"] for row in rows]
    assert len({value[1] for value in seen.values()}) == 3
    assert summary["correct"] == 6
    assert summary["usage"]["total_tokens"] == 84
    assert summary["usage"]["total_tokens_reported_questions"] == 6
    assert rows[0]["usage"]["completion_tokens_details"] == {"reasoning_tokens": 0}


def test_http_payload_and_metadata_without_network(monkeypatch):
    captured = {}

    def fake(request, **kwargs):
        captured.update(
            url=request.full_url,
            payload=json.loads(request.data),
            headers=dict(request.header_items()),
            **kwargs,
        )
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [
                        {"message": {"content": '{"答案":6}'}, "finish_reason": "stop"}
                    ],
                    "usage": {"total_tokens": 12},
                }
            ).encode()
        )

    monkeypatch.setattr(exam, "urlopen", fake)
    rows, summary = exam.run_exam(
        [question(source="SECRET")],
        base_urls=["https://example.invalid/v1/"],
        model="test",
        api_key="private-key",
        timeout=7,
        max_tokens=32,
    )
    assert captured["url"] == "https://example.invalid/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer private-key"
    assert captured["payload"] == {
        "model": "test",
        "messages": exam.build_messages(question()),
        "temperature": 0,
        "max_tokens": 32,
    }
    assert captured["timeout"] == 7
    assert summary["correct"] == 1
    assert rows[0]["usage"] == {"total_tokens": 12}
    assert "private-key" not in json.dumps(rows)


@pytest.mark.parametrize(
    "failure,kind",
    [
        (
            HTTPError("https://invalid", 429, "private-key", Message(), None),
            "request_error",
        ),
        (URLError("private-key"), "request_error"),
        (TimeoutError("private-key"), "request_error"),
        (RuntimeError("private-key"), "internal_error"),
    ],
)
def test_request_errors_are_recorded_without_secrets(monkeypatch, failure, kind):
    def fake(*args, **kwargs):
        raise failure

    monkeypatch.setattr(exam, "urlopen", fake)
    rows, summary = exam.run_exam(
        [question()], base_urls=["http://invalid/v1"], api_key="private-key"
    )
    assert rows[0]["error"]["type"] == kind
    assert summary["total"] == 1 and summary["correct"] == 0
    assert "private-key" not in json.dumps(rows)


@pytest.mark.parametrize(
    "body",
    [
        b"not JSON",
        b"{}",
        b'{"choices":[]}',
        b'{"choices":[{"message":{"content":null}}]}',
        b'{"choices":[{"message":{"content":"ok"}}],"usage":[]}',
    ],
)
def test_bad_response_is_an_error(monkeypatch, body):
    monkeypatch.setattr(exam, "urlopen", lambda *args, **kwargs: io.BytesIO(body))
    rows, _ = exam.run_exam([question()], base_urls=["http://invalid/v1"])
    assert rows[0]["error"]["type"] == "response_error"


def test_truncation_and_format_errors_keep_usage(monkeypatch):
    completions = [
        exam.Completion('{"答案":6}', {"total_tokens": 4}, "length"),
        exam.Completion("说明文字", {"total_tokens": 3}),
    ]
    # 单线程，保证替身返回次序。
    monkeypatch.setattr(
        exam, "request_completion", lambda *args, **kwargs: completions.pop(0)
    )
    rows, summary = exam.run_exam(
        [question(), question("q2")], base_urls=["http://invalid/v1"]
    )
    assert [row["error"]["type"] for row in rows] == ["response_error", "format_error"]
    assert summary["usage"]["total_tokens"] == 7
    assert summary["accuracy"] == 0


def test_partial_usage_has_explicit_denominators(monkeypatch):
    completions = [
        exam.Completion('{"答案":6}', {"prompt_tokens": 5, "total_tokens": 7}),
        exam.Completion('{"答案":6}', {"prompt_tokens": True, "total_tokens": -1}),
        exam.Completion('{"答案":6}'),
    ]
    monkeypatch.setattr(
        exam, "request_completion", lambda *args, **kwargs: completions.pop(0)
    )
    _, summary = exam.run_exam(
        [question(f"q{i}") for i in range(3)], base_urls=["http://invalid/v1"]
    )
    assert summary["usage"] == {
        "prompt_tokens": 5,
        "prompt_tokens_reported_questions": 1,
        "completion_tokens": None,
        "completion_tokens_reported_questions": 0,
        "total_tokens": 7,
        "total_tokens_reported_questions": 1,
    }


@pytest.mark.parametrize(
    "items",
    [
        [question(), question()],
        [question(choices=[])],
        [question(id=True)],
        [question(character=2)],
        [question(question="")],
        [{"id": "x"}],
    ],
)
def test_invalid_question_schema(tmp_path, items):
    path = tmp_path / "questions.jsonl"
    write_questions(path, items)
    with pytest.raises(ValueError, match="第 [12] 行"):
        exam.load_questions(path)


def test_empty_and_invalid_json_input(tmp_path):
    path = tmp_path / "questions.jsonl"
    for text in ("", "\n", "{bad}", '{"id":"x","id":"y"}', "[]"):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            exam.load_questions(path)


def test_cli_mock_output_and_unread_key_file(tmp_path, monkeypatch, capsys):
    source, target = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    write_questions(
        source, [question(extra="保留元数据"), question("q2", "A", choices={"A": 6})]
    )
    monkeypatch.setattr(
        exam, "urlopen", lambda *args, **kwargs: pytest.fail("禁止联网")
    )
    assert (
        exam.main(
            [
                "--input",
                str(source),
                "--output",
                str(target),
                "--mock",
                "--api-key-file",
                str(tmp_path / "absent-key"),
                "--concurrency",
                "2",
            ]
        )
        == 0
    )
    records = [
        json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["record_type"] for row in records] == [
        "question",
        "question",
        "summary",
    ]
    assert records[0]["item"]["extra"] == "保留元数据"
    assert records[-1]["summary"]["correct"] == 2
    assert records[-1]["config"]["mock"] == "perfect"
    assert json.loads(capsys.readouterr().out)["total"] == 2


def test_cli_help_and_validation(tmp_path, capsys):
    with pytest.raises(SystemExit) as caught:
        exam.main(["--help"])
    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    for flag in (
        "--concurrency",
        "--base-url",
        "--model",
        "--api-key-file",
        "--input",
        "--output",
        "--mock",
    ):
        assert flag in help_text
    source = tmp_path / "input.jsonl"
    write_questions(source, [question()])
    base = ["--input", str(source), "--output", str(tmp_path / "out.jsonl")]
    for options in (
        [],
        ["--mock", "--concurrency", "0"],
        ["--mock", "--timeout", "nan"],
        ["--model", "x", "--base-url", "https://user:secret@invalid/v1"],
    ):
        with pytest.raises(SystemExit) as caught:
            exam.main(base + options)
        assert caught.value.code == 2
    original = source.read_bytes()
    with pytest.raises(SystemExit):
        exam.main(["--input", str(source), "--output", str(source), "--mock"])
    assert source.read_bytes() == original


def test_group_null_character_does_not_collide_with_string():
    rows, summary = exam.run_exam(
        [question(character=None), question("q2", character="null")], mock="perfect"
    )
    assert len(summary["by_character"]) == 2
    assert len(rows) == 2
    assert exam.summarize([])["accuracy"] is None


def test_executor_implementation_is_standard_library():
    assert exam.ThreadPoolExecutor is ThreadPoolExecutor
