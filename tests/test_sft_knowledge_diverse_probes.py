"""有限应用探针协议及评分：生成请求不含 typed gold，任务与格式分别控制。"""

import json
from collections import Counter

import pytest

from eval import knowledge_exam as exam
from train.sft.knowledge.diverse_probes import (
    DEFAULT_INPUT,
    SET_NAMES,
    TRANSFER_PREFIX,
    build_output_only_probes,
    build_probes,
    expected_response,
    extract_boolean,
    grade_record,
)


def fixture_data(tmp_path):
    qa, cases, transfer = [], [], []
    for index in range(30):
        fmt = ["natural", "number", "choice", "boolean", "json"][index % 5]
        case_id = f"train/case/{index}"
        question = "当前有5点能量，支付3点能量后还剩多少？"
        case = {
            "id": case_id,
            "split": "train",
            "question": question,
            "answer": 2,
            "entity_id": "TEST",
            "parameters": {"energy": 5, "cost": 3},
        }
        cases.append(case)
        instruction = "请用旧格式输出。"
        content = {
            "natural": "2点。5－3＝2。",
            "number": "2",
            "choice": "B",
            "boolean": "错",
            "json": '{"答案": 2}',
        }[fmt]
        format_value = {
            "natural": 2,
            "number": "2",
            "choice": "B",
            "boolean": "错",
            "json": 2,
        }[fmt]
        suffix = {
            "natural": "",
            "number": "",
            "choice": "\nA. 1\nB. 2\nC. 3\nD. 4",
            "boolean": "\n有人回答3，这个作答对吗？",
            "json": "",
        }[fmt]
        qa.append(
            {
                "id": f"diverse/{case_id}",
                "prompt": [
                    {"role": "system", "content": "原系统"},
                    {"role": "user", "content": question + suffix + "\n" + instruction},
                ],
                "completion": [{"role": "assistant", "content": content}],
                "metadata": {
                    "question_type": "application",
                    "case_id": case_id,
                    "answer_value": 2,
                    "format": fmt,
                    "format_answer_value": format_value,
                    "format_instruction": instruction,
                    "entity_id": "TEST",
                    **(
                        {"choices": {"A": 1, "B": 2, "C": 3, "D": 4}}
                        if fmt == "choice"
                        else {}
                    ),
                },
            }
        )
    for index in range(10):
        transfer.append(
            {
                "id": f"transfer/{index}",
                "entity_id": "TEST",
                "question_type": "application",
                "question": TRANSFER_PREFIX + "当前有6点能量，支付3点后还剩多少？",
                "answer": 3,
                "metadata": {"parameters": {"energy": 6, "cost": 3}},
            }
        )
    for name, rows in [("qa.jsonl", qa), ("transfer_exam.jsonl", transfer)]:
        (tmp_path / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
    (tmp_path / "application_cases.json").write_text(json.dumps(cases))
    return qa, cases, transfer


def test_four_sets_and_gold_separation(tmp_path):
    qa, cases, _transfer = fixture_data(tmp_path)
    requests, targets = build_probes(tmp_path)
    assert Counter(row["set_name"] for row in requests) == dict(
        zip(SET_NAMES, [30, 30, 30, 10], strict=True)
    )
    assert len(targets) == 100
    assert all(
        not {"expected", "numeric_gold", "reference", "answer"}.intersection(row)
        for row in requests
    )
    assert requests[0]["messages"] == qa[0]["prompt"]
    preserved = next(
        row
        for row in requests
        if row["set_name"] == "task_preserving_json" and row["id"] == cases[2]["id"]
    )
    question = json.loads(preserved["messages"][-1]["content"])["question"]
    assert "A. 1\nB. 2" in question
    assert "请用旧格式输出。" not in question
    for row in requests:
        if row["set_name"] == "open_numeric_json":
            assert row["messages"][0]["content"] == exam.SYSTEM_PROMPT
            payload = json.loads(row["messages"][-1]["content"])
            assert set(payload) == {"question"}
            assert (
                payload["question"] == cases[int(row["id"].split("/")[-1])]["question"]
            )
        if row["set_name"] == "transfer_numeric_json":
            assert TRANSFER_PREFIX not in row["messages"][-1]["content"]
    numeric = next(
        row
        for row in targets
        if row["set_name"] == "task_preserving_json"
        and row["original_format"] == "number"
    )
    assert numeric["expected"] == 2 and numeric["expected_type"] == "int"


def test_output_only_control_keeps_natural_input_and_original_task(tmp_path):
    qa, _cases, _transfer = fixture_data(tmp_path)
    requests, targets = build_output_only_probes(tmp_path)
    assert len(requests) == len(targets) == 30
    assert all(row["set_name"] == "output_only_json" for row in requests)
    for request, original in zip(requests, qa, strict=True):
        user = request["messages"][-1]["content"]
        assert (
            user
            == original["prompt"][-1]["content"]
            .replace(original["metadata"]["format_instruction"], "")
            .strip()
        )
        assert not user.startswith('{"question"')
        assert request["messages"][0]["content"].startswith("原系统")
        assert "只输出合法JSON对象" in request["messages"][0]["content"]


def test_boolean_extraction_is_not_gold_guided():
    assert extract_boolean("对")["parsed_answer"] == "对"
    assert extract_boolean("该答案错误。实际结果为26。")["parsed_answer"] == "错"
    assert extract_boolean('{"答案":"错"}')["parsed_answer"] == "错"
    assert extract_boolean("对。错。")["extraction_status"] == "ambiguous"
    assert extract_boolean("正确答案是26。")["extraction_status"] == "no_answer"


def test_arithmetic_contradiction_and_ambiguous_answers_not_passed():
    target = {
        "expected": 2,
        "reference": None,
        "question": "还有多少？",
        "case_question": "5减3还有多少？",
        "choices": None,
    }
    correct = grade_record({"content": '{"答案":2}', "finish_reason": "stop"}, target)
    assert correct["strict"] and correct["automatic_content_correct"]
    bad = grade_record(
        {"content": "答案是2。计算为5－3＝4。", "finish_reason": "stop"}, target
    )
    assert bad["arithmetic"]["contradictory"] and not bad["automatic_content_correct"]
    ambiguous = grade_record(
        {"content": "答案可能2，也可能3。", "finish_reason": "stop"}, target
    )
    assert not ambiguous["automatic_content_correct"]
    truncated = grade_record(
        {"content": '{"答案":2}', "finish_reason": "length"}, target
    )
    assert not truncated["strict"] and not truncated["automatic_content_correct"]


def test_choice_answer_can_be_mapped_from_public_options():
    target = {
        "expected": "B",
        "reference": "B",
        "question": "支付3点后剩多少能量？A.1 B.2 C.3 D.4",
        "case_question": "5减3",
        "choices": {"A": 1, "B": 2, "C": 3, "D": 4},
    }
    row = grade_record({"content": "B", "finish_reason": "stop"}, target)
    assert row["exact"] and row["loose"]
    assert (
        expected_response(
            {"metadata": {"format": "number", "format_answer_value": "0"}}
        )
        == 0
    )


def test_real_frozen_scope_when_installed():
    if not (DEFAULT_INPUT / "qa.jsonl").is_file():
        pytest.skip("冻结诊断数据未安装")
    requests, targets = build_probes(DEFAULT_INPUT)
    assert len(requests) == len(targets) == 100
    assert Counter(row["set_name"] for row in requests) == dict(
        zip(SET_NAMES, [30, 30, 30, 10], strict=True)
    )
