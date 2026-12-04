"""离线生成按item选择评分协议，完整原文和结束状态仍保存。"""

from types import SimpleNamespace

import pytest

from train.sft.knowledge.predict import run_prediction


class Generator:
    def __init__(self, content, finish_reason="stop"):
        self.content = content
        self.finish_reason = finish_reason

    def generate(self, messages, max_new_tokens):
        return [
            SimpleNamespace(
                content=self.content, finish_reason=self.finish_reason, usage={}
            )
        ]

    def resources(self):
        return {}


@pytest.mark.parametrize("policy", [None, "calculation_last_line"])
def test_predict_dispatches_policy_and_preserves_full_content(policy):
    item = {
        "id": "policy/test",
        "category": "cards",
        "entity_id": "REAVE",
        "question_type": "application",
        "character": "necrobinder",
        "answer_type": "number",
        "question": "计算后回答数值。",
        "answer": 13,
        "metadata": {"answer_policy": policy} if policy else {},
    }
    content = "前行算式：6＋3＝100。\n13"
    rows, _ = run_prediction(
        [item], Generator(content), trained_entities={"REAVE"}, model="test"
    )
    assert rows[0]["correct"] is (policy is not None)
    assert rows[0]["content"] == content
    assert rows[0]["finish_reason"] == "stop"


def test_predict_legacy_json_still_uses_exact_answer():
    item = {
        "id": "legacy/test",
        "category": "cards",
        "entity_id": "REAVE",
        "question_type": "number",
        "character": "necrobinder",
        "question": "数值是多少？",
        "answer": 13,
    }
    rows, _ = run_prediction(
        [item], Generator('{"答案":13}'), trained_entities=set(), model="test"
    )
    assert rows[0]["correct"]
    rows, _ = run_prediction(
        [item], Generator('{"答案":"13"}'), trained_entities=set(), model="test"
    )
    assert not rows[0]["correct"]
