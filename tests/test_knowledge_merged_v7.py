"""新版题库的号位、事件门槛与留出检查。"""

import json

from datagen.knowledge import merged_v7 as v7
from datagen.knowledge import merged_v7_revisions as revisions


def test_u32_gate_revision_has_expected_coverage_and_updates_protocol():
    counts = {}
    for ident, edit in revisions.QUESTIONS.items():
        if edit.issue == "U32":
            entity = ident.split("/")[3]
            counts[entity] = counts.get(entity, 0) + 1
    assert counts == {
        "LUMINOUS_CHOIR": 6,
        "MORPHIC_GROVE": 6,
        "SLIPPERY_BRIDGE": 5,
        "FIELD_OF_MAN_SIZED_HOLES": 5,
    }
    assert sum(issue == "U32" for issue, _ in revisions.DOCS.values()) == 4
    ident = "batch2/qa/events/LUMINOUS_CHOIR/14#protocol"
    row = {
        "id": ident,
        "prompt": [{}, {"content": '{"question": "问题"}'}],
        "completion": [{"content": '{"答案": true}'}],
        "metadata": {"answer_format": "yes_no", "answer_value": True},
    }
    revisions.revise_qa(row, revisions.QUESTIONS[ident])
    assert row["id"] == ident
    assert "遗物袋" in json.loads(row["prompt"][1]["content"])["question"]
    assert not row["metadata"]["answer_value"]
    assert json.loads(row["completion"][0]["content"]) == {"答案": False}


def test_mid_exam_uses_revised_records_and_preserves_numbers():
    old = [{"id": "原题1"}, {"id": "原题2", "answer": False}]
    corrected = [old[0], {"id": "原题2", "answer": True}]
    hidden = [
        {"id": f"新题{i}", "metadata": {"rule_group": str(i % 8)}} for i in range(60)
    ]
    mid = v7.mid_exam(old, corrected + hidden, hidden)
    assert mid[:2] == corrected
    assert len(mid) == 42
    assert len({x["metadata"]["rule_group"] for x in mid[2:]}) == 8
    assert v7.delta(old, corrected + hidden) == {
        "old": 2,
        "new": 62,
        "added": [r["id"] for r in hidden],
        "corrected": ["原题2"],
        "deleted": [],
    }


def test_reserved_seed_detection_includes_nested_evidence():
    assert v7.reserved({"sources": [{"seed": 0}]})
    assert v7.reserved({"inner": [{"seeds": [20, 19]}]})
    assert v7.reserved({"nested": {"split_seed": 7}})
    assert not v7.reserved({"floor": 9, "nested": {"seed": 20, "split_seed": 20}})
    assert not v7.reserved({"seed": False, "seeds": [True, 20]})
