"""断言直接携带参数化配置；无需逐实体检查函数或预置目录。"""

import copy
from typing import Any

import pytest

from datagen.knowledge import auto_checks, lean_pipeline


@pytest.mark.parametrize("card,damage", [("BASH", 8), ("STRIKE_IRONCLAD", 6)])
def test_model_parameters_drive_native_engine_without_catalog(card, damage):
    packet: dict[str, Any] = {
        "auto_checks": True,
        "materials": [
            {
                "entity_id": card,
                "category": "cards",
                "name_zh": "示例",
                "facts": {},
                "evidence": [],
                "check_catalog": [],
                "scenario_hint": {"deck": [card], "game_version": "v0.111.0"},
            }
        ],
    }
    draft = {
        "documents": [
            {
                "entity_id": card,
                "claims": [
                    {
                        "id": "r1",
                        "text": "限定场景的伤害",
                        "check_specs": [
                            {
                                "template": "card_damage",
                                "steps": [{"op": "play", "card": card, "target": 0}],
                                "checks": [
                                    {
                                        "key": "damage",
                                        "path": "enemy_hp",
                                        "measure": "loss",
                                        "expected": damage,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
    }
    request = copy.deepcopy(lean_pipeline.prompt(packet, "draft"))
    auto_checks.bind_checks(packet, draft)
    assert packet["generated_checks"][0]["execution"]["status"] == "passed"
    assert draft["documents"][0]["claims"][0]["check_ids"]
    assert lean_pipeline.prompt(packet, "draft") == request
    review = lean_pipeline.prompt(packet, "review", draft)
    assert "实际执行结果" in review[1]["content"]


def test_unsupported_setup_does_not_invent_a_check():
    packet: dict[str, Any] = {
        "materials": [{"entity_id": "BASH", "scenario_hint": {"deck": ["BASH"]}}]
    }
    draft = {
        "documents": [
            {
                "entity_id": "BASH",
                "claims": [
                    {
                        "id": "r1",
                        "text": "力量场景",
                        "check_specs": [
                            {
                                "template": "card_damage",
                                "scenario": {"player_powers": {"STRENGTH": 2}},
                                "steps": [],
                                "checks": [
                                    {
                                        "key": "block",
                                        "path": "block",
                                        "measure": "value",
                                        "expected": 0,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ]
    }
    auto_checks.bind_checks(packet, draft)
    assert packet["generated_checks"][0]["execution"]["status"] == "review_only"


def test_dowsing_question_filter_removes_whole_candidate_not_rewrites():
    raw = {
        "documents": [
            {
                "entity_id": "DOWSING",
                "claims": [
                    {
                        "id": "bad",
                        "text": "类型说明",
                        "qa": {"question": "探寻能主动打出吗？", "answer": "不能"},
                        "exam": {"question": "探寻属于哪种牌？"},
                    }
                ],
            }
        ]
    }
    clean, rejected = lean_pipeline.filter_constraints(raw)
    assert clean["documents"][0]["claims"] == []
    assert rejected[0]["claim"] == raw["documents"][0]["claims"][0]
    assert len(raw["documents"][0]["claims"]) == 1
