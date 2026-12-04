"""真实JSON监督与金标类型必须一致，不能把真假写成中文字符串。"""

import json
from typing import Any

import pytest

from datagen.knowledge import full_v1 as v1


def sample(value: Any, expected: Any) -> dict[str, Any]:
    return {
        "id": "qa/json",
        "completion": [
            {
                "role": "assistant",
                "content": json.dumps({"答案": value}, ensure_ascii=False),
            }
        ],
        "metadata": {"answer_format": "json", "answer_value": expected},
    }


@pytest.mark.parametrize("value", [True, False, 13, "A"])
def test_json_preserves_native_gold_type(value: Any) -> None:
    assert v1.validate_json_answers([sample(value, value)])["mismatches"] == 0


@pytest.mark.parametrize(
    "value,expected", [("是", True), ("否", False), (1, True), (0, False), ("13", 13)]
)
def test_json_type_mismatch_is_rejected(value: Any, expected: Any) -> None:
    with pytest.raises(ValueError, match="原生类型"):
        v1.validate_json_answers([sample(value, expected)])


def test_diverse_json_choice_uses_format_answer_value() -> None:
    row = sample("B", 13)
    row["metadata"] = {"format": "json", "answer_value": 13, "format_answer_value": "B"}
    assert v1.validate_json_answers([row])["json_rows_checked"] == 1
