"""重试预算、人工剔除、公共依赖及评测提示的一致性。"""

from typing import Any

import pytest

from datagen.knowledge import lean_pipeline as pipeline
from datagen.knowledge import source
from datagen.knowledge.material_dependencies import names_and_dependencies
from eval.knowledge_exam import build_messages, load_questions


def test_dependencies_include_actual_picker_and_reward_name():
    material: dict[str, Any] = {
        "evidence": [
            {
                "id": "d",
                **source._fn(source.CORE + "runstate.rs", "tick_dowsing_quests_v0111"),
            }
        ]
    }
    names_and_dependencies(material)
    assert material["referenced_names"]["ABUNDANCE"]["zhs"] == "富足"
    material = {
        "evidence": [
            {
                "id": "m",
                **source._fn(
                    source.CONTENT + "monsters/act1_underdocks.rs",
                    "create_sludge_spinner_ai",
                ),
            }
        ]
    }
    names_and_dependencies(material)
    picker = next(
        e for e in material["evidence"] if e["id"] == "shared_weighted_picker"
    )
    assert "remainder <= 0.0" in picker["code"]
    names_and_dependencies(material)
    assert sum(e["id"] == "shared_weighted_picker" for e in material["evidence"]) == 1


def test_preexisting_calls_never_repeat(tmp_path):
    pipeline.dump(tmp_path / "usage.json", [])
    with pytest.raises(ValueError, match="禁止重复"):
        pipeline.execute(tmp_path, "http://invalid", "invalid", "invalid", 50_000_000)
    with pytest.raises(ValueError, match="已有模型调用"):
        pipeline.prepare([{"entity_id": "X"}], tmp_path / "batches")


def test_empty_materials_and_excess_budget_do_not_call_model(tmp_path):
    with pytest.raises(ValueError, match="材料清单为空"):
        pipeline.prepare([], tmp_path / "batches")
    pipeline.dump(tmp_path / "batches/plan.json", {"max_total_tokens_bound": 100})
    with pytest.raises(ValueError, match="未发起"):
        pipeline.execute(tmp_path, "http://invalid", "invalid", "invalid", 99)
    assert not (tmp_path / "execution_started.json").exists()


def test_custom_exam_system_is_actual_reviewed_assumptions(tmp_path):
    item: dict[str, Any] = {
        "id": "i",
        "category": "cards",
        "character": None,
        "question_type": "mechanism_explanation",
        "question": "问题",
        "choices": {"A": "甲", "B": "乙", "C": "丙", "D": "丁"},
        "answer": "A",
        "system_prompt": pipeline.QA_SYSTEM + "只输出JSON。",
    }
    path = tmp_path / "exam.jsonl"
    path.write_text(pipeline.compact(item) + "\n")
    messages = build_messages(load_questions(path)[0])
    assert messages[0]["content"] == item["system_prompt"]
    assert '"answer"' not in messages[1]["content"]
    item["system_prompt"] = 3
    path.write_text(pipeline.compact(item) + "\n")
    with pytest.raises(ValueError, match="system_prompt"):
        load_questions(path)


def test_manual_exclusion_cannot_silently_bind_other_text():
    claim = {"id": "c", "text": "原文", "verification": "仅复核"}
    result: dict[str, Any] = {
        "documents": [{"entity_id": "E", "claims": [claim]}],
        "rejected": [],
        "per_entity": [{"entity_id": "E", "kept": 1, "verified": 0}],
    }
    with pytest.raises(ValueError, match="原文已改动"):
        pipeline.apply_manual_exclusions(
            [result], [{"entity_id": "E", "claim_id": "c", "text": "另一版"}]
        )
    pipeline.apply_manual_exclusions(
        [result],
        [{"entity_id": "E", "claim_id": "c", "text": "原文", "reason": "不成立"}],
    )
    assert result["documents"] == []
    assert result["per_entity"][0]["kept"] == 0
