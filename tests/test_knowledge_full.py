"""第一批全量编排：沿用preview schema，保持题库与三种训练配置隔离。"""

from copy import deepcopy
from typing import Any

import pytest

from datagen.knowledge import full
from datagen.knowledge.generate import qa_row


def entity(**changes: Any) -> full.Record:
    row: full.Record = {
        "category": "cards",
        "id": "ANGER",
        "name_zh": "愤怒",
        "name_en": "Anger",
        "character": "ironclad",
        "rarity": "Common",
        "type": "Attack",
        "target": "AnyEnemy",
        "game_version": "v0.111.0",
        "can_upgrade": True,
        "facts": [
            {
                "key": "base_cost",
                "value": 0,
                "variant": v,
                "source": {"kind": "engine_execution"},
            }
            for v in ("base", "upgraded")
        ],
        "descriptions": {
            "zhs": {"base": "造成6点伤害。", "upgraded": "造成8点伤害。"},
            "eng": {"base": "Deal 6 damage.", "upgraded": "Deal 8 damage."},
        },
    }
    row.update(changes)
    return row


def segments() -> list[full.Record]:
    return [
        {
            "path": "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards/ironclad/anger.rs",
            "start_line": 1,
            "end_line": 1,
            "code": "pub fn play_anger() {}",
            "source_sha256": "unit",
        }
    ]


def groups() -> dict[str, list[full.Record]]:
    record = entity()
    return {
        "qa": [
            qa_row(
                "qa/anger", record, "愤怒的效果是什么？", "造成6点伤害。", [], "effect"
            )
        ],
        "entity_documents": [full.entity_document(record, segments())],
        "engine_documents": [
            {
                "id": "engine/unit",
                "sample_type": "engine_document",
                "loss_mode": "full_text",
                "text": "伤害计算\npub fn damage() {}",
                "metadata": {"game_version": "v0.111.0"},
            }
        ],
        "exam": [
            {
                "id": "exam/anger",
                "category": "cards",
                "entity_id": "ANGER",
                "question": "未升级愤怒的基础伤害数值是多少？",
                "answer": 6,
            }
        ],
    }


def test_entity_document_uses_preview_contract_and_sources():
    row = full.entity_document(entity(), segments())
    assert row["sample_type"] == "entity_document" and row["loss_mode"] == "full_text"
    assert "```rust\npub fn play_anger() {}" in row["text"]
    assert "English: Deal 6 damage." in row["text"]
    assert "升级效果：造成8点伤害。" in row["text"]
    assert row["metadata"]["entity_id"] == "ANGER"


def test_quest_negative_cost_is_not_x():
    record = entity(id="DOWSING", can_upgrade=False, is_x_cost=False)
    record["facts"][0]["value"] = -1
    text = full.entity_document(record, segments())["text"]
    assert "不能主动打出" in text and "X点能量" not in text
    assert "不能升级。" in text and "升级效果" not in text


def test_real_x_cost_is_named_without_numeric_negative_cost():
    text = full.entity_document(entity(is_x_cost=True), segments())["text"]
    assert "X点能量" in text


def test_card_star_cost_is_displayed_separately_from_energy():
    record = entity(character="regent")
    record["facts"] += [
        {"key": "star_cost", "value": 2, "variant": "base", "source": {}},
        {"key": "star_cost", "value": 1, "variant": "upgraded", "source": {}},
    ]
    text = full.entity_document(record, segments())["text"]
    assert "费用：0点能量" in text
    assert "星星费用：2颗星星" in text
    assert "升级星星费用：1颗星星" in text


def test_entity_document_requires_real_source():
    with pytest.raises(ValueError, match="没有生产源码"):
        full.entity_document(entity(), [])


def test_pet_is_not_presented_as_hostile_and_discrete_hp_is_preserved():
    record = entity(
        category="monsters",
        id="OSTY",
        display_kind="伙伴",
        facts=[
            {"key": "hp_min", "value": 1, "ascension": 0, "source": {}},
            {"key": "hp_max", "value": 7, "ascension": 0, "source": {}},
            {"key": "hp_values", "value": [1, 4, 7], "ascension": 0, "source": {}},
        ],
        descriptions={},
    )
    text = full.entity_document(record, segments())["text"]
    assert "生物 · 伙伴" in text and "初始生命1、4、7点" in text
    assert "初始生命1—7点" not in text


def test_schema_and_configs_do_not_include_exam():
    rows = groups()
    full.validate_schema(rows)
    manifests = full.manifests(rows, len)
    assert [m["samples"] for m in manifests.values()] == [1, 2, 3]
    assert len({m["qa_sha256"] for m in manifests.values()}) == 1
    assert all("exam.jsonl" not in m["files"] for m in manifests.values())
    assert rows["exam"][0]["metadata"]["training_eligible"] is False


def test_actual_train_exam_overlap_fails_closed():
    rows = groups()
    rows["exam"][0]["question"] = rows["qa"][0]["prompt"][-1]["content"]
    with pytest.raises(ValueError, match="题面重合"):
        full.validate_schema(rows)


def test_same_prompt_conflicting_answer_fails_closed():
    rows = groups()["qa"]
    other = deepcopy(rows[0])
    other["id"] = "different"
    other["completion"][0]["content"] = "造成5点伤害。"
    with pytest.raises(ValueError, match="同题不同答案"):
        full.deduplicate(rows + [other], "qa")


def test_exact_duplicates_removed_without_removing_numbers_or_negations():
    docs = [
        {"id": "a", "text": "获得3点力量。"},
        {"id": "b", "text": "获得3点力量。"},
        {"id": "c", "text": "不获得3点力量。"},
    ]
    retained, stats = full.deduplicate(docs, "document")
    assert [r["id"] for r in retained] == ["a", "c"]
    assert stats["removed"] == 1


def test_oversized_entity_source_fails_before_publication():
    rows = groups()
    rows["entity_documents"][0]["text"] = "x" * 6001
    with pytest.raises(ValueError, match="检查来源粒度"):
        full.validate_document_lengths(rows, len)


def test_category_token_counts_sum_to_file_total():
    report = full.statistics(groups(), len)
    for values in report.values():
        assert (
            sum(row["rows"] for row in values["per_category"].values())
            == values["rows"]
        )
        assert (
            sum(row["tokens"] for row in values["per_category"].values())
            == values["tokens"]
        )
