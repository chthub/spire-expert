"""全量格式层的纯离线回归；不生成对局、不调用模型。"""

from __future__ import annotations

import copy

import pytest

from datagen.knowledge.combo import SYSTEM
from datagen.knowledge.combo.full_common import (
    Record,
    appeared_ids,
    format_row,
    hand_key,
    json_line,
    question_key,
    validate_row,
)


def _row(identifier="full.0", layer=2, split="train") -> Record:
    question = "本回合最多造成多少伤害？"
    text = "造成10点伤害，6＋力量4＝10。"
    return {
        "id": identifier,
        "layer": layer,
        "split": split,
        "question": question,
        "answer": {"总伤害": 10},
        "answer_text": text,
        "metadata": {
            "game_version": "v0.111.0",
            "preview_only": False,
            "character": "Ironclad",
            "hand_card_ids": ["BASH", "WOUND"],
            "card_ids": ["BASH"],
        },
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
            {"role": "assistant", "content": text},
        ],
    }


def _formatted_example(row):
    for i in range(100):
        candidate = copy.deepcopy(row)
        candidate["id"] = f"format.selected.{i}"
        result = format_row(candidate)
        if result["metadata"]["format_instruction"]:
            return result
    raise AssertionError("固定种子未选到格式题")


def test_hand_key_preserves_multiplicity_but_ignores_upgrade_order_and_role():
    first, second = _row(), _row()
    second["metadata"].update(character="Silent", hand_card_ids=["WOUND", "BASH+1"])
    assert hand_key(first) == hand_key(second)
    second["metadata"]["hand_card_ids"].append("WOUND")
    assert hand_key(first) != hand_key(second)
    assert appeared_ids(first) == {"BASH", "WOUND"}


def test_missing_hand_cannot_bypass_leakage_check():
    row = _row()
    del row["metadata"]["hand_card_ids"]
    with pytest.raises(ValueError, match="缺少完整初始手牌槽"):
        hand_key(row)


def test_number_format_preserves_engine_answer_and_source_question_key():
    row = _row()
    row["format_options"] = {
        "number": {"question": "最多造成多少伤害？只输出一个整数。", "answer": 10}
    }
    original = copy.deepcopy(row)
    formatted = _formatted_example(row)
    assert formatted["metadata"]["response_format"] == "number"
    assert formatted["messages"][2]["content"] == "10"
    assert formatted["answer"] == {"总伤害": 10}
    assert formatted["response_answer"] == 10
    assert "format_options" not in formatted
    assert row == original
    assert question_key(formatted) == formatted["metadata"]["canonical_question_hash"]
    assert format_row(formatted) == formatted
    validate_row(formatted)


def test_multiple_asked_values_use_json_without_dropping_labels():
    row = _row(layer=1)
    row["answer"] = {"结果": 10, "变化": 4}
    row["question"] = "造成多少伤害，比没有力量时多多少？"
    formatted = _formatted_example(row)
    assert formatted["metadata"]["response_format"] == "json"
    assert formatted["response_answer"] == {"结果": 10, "变化": 4}
    validate_row(formatted)


def test_requesting_sequence_never_gets_implicit_number_only_target():
    row = _row()
    row["question"] += "给出一种最优顺序。"
    formatted = _formatted_example(row)
    assert formatted["metadata"]["response_format"] == "json"


def test_letter_changes_option_labels_without_changing_engine_choice():
    row = _row(layer=4)
    row["question"] = "铁甲战士应选哪项？甲：力量；乙：敏捷；丙：集中；丁：易伤。"
    row["answer"] = {"选项": "乙"}
    row["answer_text"] = "选乙，敏捷增加格挡。"
    formatted = _formatted_example(row)
    assert formatted["metadata"]["response_format"] == "letter"
    assert formatted["messages"][2]["content"] == "B"
    assert "A：力量" in formatted["question"]
    assert "铁甲战士" in formatted["question"]
    assert formatted["answer"] == {"选项": "乙"}
    validate_row(formatted)


def test_exam_is_always_fixed_json_and_natural_train_has_no_extra_instruction():
    exam = format_row(_row(split="exam"))
    assert exam["metadata"]["response_format"] == "json"
    validate_row(exam)
    formats = [format_row(_row(f"ratio.{i}")) for i in range(1000)]
    count = sum(r["metadata"]["format_instruction"] for r in formats)
    assert 260 <= count <= 340
    natural = next(r for r in formats if not r["metadata"]["format_instruction"])
    assert natural["question"] == _row()["question"]
    assert natural["messages"][2]["content"] == natural["answer_text"]
    validate_row(natural)


def test_shared_system_allows_explicit_output_formats_and_does_not_mutate_source():
    row = _row(split="exam")
    row["messages"][0]["content"] = "必须先解释再给答案。"
    row["question"] += "输出JSON。"
    result = format_row(row)
    assert result["messages"][0]["content"] == SYSTEM
    assert row["messages"][0]["content"] == "必须先解释再给答案。"
    assert result["question"].count("JSON") == 1
    assert format_row(result) == result
    validate_row(result)


def test_format_options_cannot_change_physics_truth():
    row = _row()
    row["format_options"] = {"number": {"question": "只回答最大伤害。", "answer": 999}}
    with pytest.raises(ValueError, match="引擎标签不一致"):
        _formatted_example(row)
    row = _row(split="exam")
    row["format_options"] = {
        "json": {"question": "只输出JSON。", "answer": {"总伤害": 999}}
    }
    with pytest.raises(ValueError, match="引擎标签不一致"):
        validate_row(format_row(row))


def test_empty_json_and_stale_natural_target_are_rejected():
    row = _row(split="exam")
    row["format_options"] = {"json": {"question": "只输出JSON。", "answer": {}}}
    with pytest.raises(ValueError, match="引擎标签不一致"):
        validate_row(format_row(row))
    natural = next(
        r
        for i in range(100)
        if (r := format_row(_row(str(i))))["metadata"]["response_format"] == "natural"
    )
    natural["response_answer"] = "旧解释"
    with pytest.raises(ValueError, match="自然语言响应不一致"):
        validate_row(natural)


@pytest.mark.parametrize("marker", ["（升级）", "(升级)"])
def test_upgraded_card_names_use_plus(marker):
    row = _row(split="exam")
    row["question"] += "打击" + marker
    with pytest.raises(ValueError, match="升级牌名"):
        validate_row(format_row(row))


def test_format_target_key_disambiguates_block_from_damage():
    row = _row()
    row["answer"]["格挡"] = 5
    row["format_options"] = {
        "number": {
            "question": "有多少格挡？只输出整数。",
            "answer": 5,
            "answer_key": "格挡",
        }
    }
    formatted = _formatted_example(row)
    assert formatted["response_answer"] == 5
    assert formatted["metadata"]["response_answer_key"] == "格挡"
    validate_row(formatted)


def test_formal_records_require_question_and_explicit_full_hand():
    row = format_row(_row(split="exam"))
    row["question"] = row["messages"][1]["content"] = ""
    with pytest.raises(ValueError, match="完整初手"):
        validate_row(row)
    row = format_row(_row(split="exam"))
    del row["metadata"]["hand_card_ids"]
    with pytest.raises(ValueError, match="完整初手"):
        validate_row(row)


def test_formal_records_reject_preview_wrong_version_and_nonfinite_numbers():
    row = format_row(_row())
    row["metadata"]["preview_only"] = True
    with pytest.raises(ValueError, match="preview_only"):
        validate_row(row)
    with pytest.raises(ValueError):
        json_line({"number": float("nan")})
