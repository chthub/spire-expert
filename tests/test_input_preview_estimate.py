"""每牌一行仅离线估计，完整字段类型与其它页面结构不变。"""
from __future__ import annotations

import copy
import json

import yaml

from eval.llm_client import request_messages
from scripts.preview_model_inputs import one_line_deck_messages
from sim.render import format_text


def test_one_line_deck_preserves_every_value_type_and_non_deck_structure():
    payload = {"公开局面": {"牌组": [
        {"编号": [0, 1], "数量": 2, "名称": "true", "已升级": False,
         "费用": 1, "效果说明": "含冒号: #与[括号], 竖线｜", "数值": 1.125, "关键词": ["消耗"]},
        {"编号": 2, "名称": "null", "已升级": True, "费用": None, "效果说明": "跨\n行"},
    ]}, "合法动作": [{"动作": 1, "说明": "选择牌"}]}
    messages = request_messages("具体选择依据\n" + format_text(payload))
    original = copy.deepcopy(messages)
    result = one_line_deck_messages(messages)
    restored = yaml.safe_load(result[-1]["content"].split("\n", 1)[1])
    assert json.dumps(restored, ensure_ascii=False) == json.dumps(payload, ensure_ascii=False)
    assert messages == original
    assert result[0] == messages[0]
    assert "合法动作:\n- 动作: 1" in result[-1]["content"]
    cards = [line for line in result[-1]["content"].splitlines() if line.startswith("  - {")]
    assert len(cards) == 2
