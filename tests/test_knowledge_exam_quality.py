"""题干泄露与选项推导不对称的最小对照；不启动模型或GPU。"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any

import pytest

import datagen.knowledge.exam_quality as quality


def _item(question: str, choices: dict[str, str] | None = None) -> dict[str, Any]:
    return {
        "id": "unseen/id/never_in_revision_map",
        "question": question,
        "choices": choices or {"A": "2点。", "B": "4点。", "C": "6点。", "D": "8点。"},
        "answer": "C",
    }


def _codes(item: dict[str, Any]) -> set[str]:
    return {issue["code"] for issue in quality.audit_exam(item)["issues"]}


@pytest.mark.parametrize(
    "clue",
    [
        "6点，因为4＋2＝6。",
        "6点，所以结果是6。",
        "6点，即4加2。",
        "六点，新增两点与原有数值相加。",
    ],
)
def test_correct_only_derivation_rejected_and_pure_numbers_accepted(clue: str) -> None:
    good = _item("已有4点敏捷，喝敏捷药水后立刻有几点敏捷？")
    bad = copy.deepcopy(good)
    bad["choices"]["C"] = clue
    assert "correct_only_derivation" in _codes(bad)
    assert quality.audit_exam(good)["accepted"]


def test_equally_explained_choices_accepted() -> None:
    row = _item(
        "已有4点敏捷，喝敏捷药水后立刻有几点敏捷？",
        {
            "A": "2点，因为4−2＝2。",
            "B": "4点，因为4＋0＝4。",
            "C": "6点，因为4＋2＝6。",
            "D": "8点，因为4＋4＝8。",
        },
    )
    assert quality.audit_exam(row)["accepted"]


@pytest.mark.parametrize("condition", ["没有弃牌", "尚未弃牌", "未弃牌", "弃牌次数为0"])
def test_zero_discard_count_rejected_but_damage_question_accepted(
    condition: str,
) -> None:
    bad = _item(f"本回合{condition}。铭记死亡获得几次弃牌加成？")
    good = _item(
        f"本回合{condition}。未升级铭记死亡对无格挡且无其他效果的目标造成多少伤害？"
    )
    assert "zero_discard_count_given" in _codes(bad)
    assert quality.audit_exam(good)["accepted"]


@pytest.mark.parametrize(
    "conditions",
    [
        "本回合的操作只有正常打出一张牌，以及消耗另一张牌",
        "本回合仅进行了出牌和消耗",
        "这回合只出牌",
        "本回合只消耗了一张手牌",
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        "某卡的弃牌加成按几张计算？",
        "某卡获得几次弃牌加成？",
        "某卡的弃牌加成次数是多少？",
    ],
)
def test_implicit_zero_count_rejected_but_damage_question_accepted(
    conditions: str,
    target: str,
) -> None:
    bad = _item(f"{conditions}。{target}")
    good = _item(f"{conditions}。未升级铭记死亡造成多少伤害？")
    assert "implicit_zero_discard_count" in _codes(bad)
    assert quality.audit_exam(good)["accepted"]


def test_implicit_zero_guard_preserves_discard_and_turn_window_rules() -> None:
    discarded = _item(
        "本回合只打出生存者并弃掉一张手牌。铭记死亡的弃牌加成按几张计算？"
    )
    reset = _item(
        "上一回合弃掉三张牌，本回合只出牌和消耗。铭记死亡的弃牌加成按几张计算？"
    )
    assert quality.audit_exam(discarded)["accepted"]
    assert quality.audit_exam(reset)["accepted"]


def test_turn_window_still_requires_game_rule() -> None:
    row = _item("上一回合弃掉三张牌，本回合尚未弃牌。铭记死亡的弃牌加成按多少张计算？")
    assert quality.audit_exam(row)["accepted"]


@pytest.mark.parametrize(
    "given", ["普通攻击修正并取整后为10点", "最终伤害为10点", "普通攻击造成10点伤害"]
)
def test_final_damage_plain_block_subtraction_rejected(given: str) -> None:
    bad = _item(f"{given}，目标有12点格挡。结算后目标失去多少生命、剩多少格挡？")
    good = _item(
        "普通攻击基础伤害为6，角色有3点力量和虚弱，目标有易伤和12点格挡。结算后目标失去多少生命、剩多少格挡？"
    )
    assert "final_damage_plain_block_subtraction" in _codes(bad)
    assert quality.audit_exam(good)["accepted"]


def test_explicit_expiry_vs_hidden_relic_rule() -> None:
    bad = _item("遗物让一张牌本回合免费后未打出，回合结束时这项费用修改如何变化？")
    good = _item("干瘪之手对一张牌施加费用修改，该牌一直未打出。这项修改持续到何时？")
    assert "expiry_already_given" in _codes(bad)
    assert quality.audit_exam(good)["accepted"]


def test_copy_semantics_alone_vs_game_specific_destination() -> None:
    bad = _item("升级后的某牌生成复制牌。这张复制牌的升级状态如何？")
    good = _item("升级后的愤怒生成复制牌。这张复制牌位于哪里、升级状态如何？")
    assert "copy_identity_only" in _codes(bad)
    assert quality.audit_exam(good)["accepted"]


def test_result_repetition_and_trigger_drift() -> None:
    bad = _item(
        "生命70、上限80，携带某遗物赢得战斗后会怎样？",
        {
            "A": "每回合回复到76。",
            "B": "击败任意一名敌人回复到76。",
            "C": "回复到76。",
            "D": "回复到80。",
        },
    )
    good = _item(
        bad["question"], {"A": "74点。", "B": "75点。", "C": "76点。", "D": "80点。"}
    )
    assert "repeated_outcome_trigger_drift" in _codes(bad)
    assert quality.audit_exam(good)["accepted"]


def test_numeric_aliases_do_not_create_two_correct_options() -> None:
    row = _item("伤害是多少？")
    row["choices"]["A"] = "六点。"
    assert "duplicate_numeric_meaning" in _codes(row)
    row["choices"] = {"A": "18点。", "B": "十八点。", "C": "9点。", "D": "0点。"}
    assert "duplicate_numeric_meaning" in _codes(row)


def test_revised_choices_have_parallel_shape_without_unique_correct_length() -> None:
    for row in quality.revised_explanation_exams():
        if "quality_revision" not in row["metadata"]:
            continue
        options = row["choices"]
        answer_text = options[row["answer"]]
        # 所有修订题的正确项均不独占某个长度，也不独占数值个数；不依赖这些特征判答案。
        assert sum(len(value) == len(answer_text) for value in options.values()) >= 2
        counts = [
            len(re.findall(rf"{quality.NUMBER}(?:点|层|张|次)", value))
            for value in options.values()
        ]
        assert len(set(counts)) == 1


def test_schema_and_identical_choices_rejected() -> None:
    row = _item("伤害是多少？")
    row["choices"]["A"] = row["choices"]["C"]
    assert "duplicate_choices" in _codes(row)
    row["answer"] = "E"
    assert "invalid_choice_schema" in _codes(row)


def test_memento_revision_replaces_implicit_count_and_preserves_other_nine() -> None:
    before = quality._read_jsonl(quality.ROUND1_EXAMS)
    after = quality.revised_explanation_exams()
    for old, row in zip(before, after, strict=True):
        if row["id"] != "explanation/memento_discard_events/exam":
            assert row == old
            continue
        assert "implicit_zero_discard_count" in _codes(old)
        assert quality.audit_exam(row)["accepted"]
        assert "伤害" in row["question"]
        assert "没有弃牌" not in row["question"]
        assert "9" not in row["question"]
        meta = row["metadata"]["quality_revision"]
        assert (
            meta["previous_revision"]["fingerprint"]
            == old["metadata"]["quality_revision"]["new_fingerprint"]
        )
        assert meta["new_fingerprint"] != meta["previous_revision"]["fingerprint"]
        assert row["choices"][row["answer"]] == "9点。"
        assert (
            meta["engine_evidence_ref"]["sha256"]
            == hashlib.sha256(quality.MEMENTO_EVIDENCE.read_bytes()).hexdigest()
        )


def test_memento_evidence_replays_native_v111_legal_actions_without_restore() -> None:
    from datagen.knowledge import facts

    evidence, _ = quality._memento_evidence()
    fixture = evidence["source"]["fixture"]
    scenario = {
        key: value
        for key, value in fixture["scenario"].items()
        if key != "game_version"
    }
    cs = facts._scenario(**scenario)
    assert cs.game_version == "v0.111.0"
    before = None
    for index, event in enumerate(fixture["events"]):
        assert event["operation"] == "action"
        assert event["action"] in cs.legal_actions()
        if index == fixture["start_after_events"]:
            before = facts._serialize(cs)["encounter"][0]["hp"]
        cs.apply(event["action"])
    after = facts._serialize(cs)
    assert before is not None
    assert before == fixture["observed_before"]
    assert after["encounter"][0]["hp"] == fixture["observed_after"]
    assert before - after["encounter"][0]["hp"] == evidence["answer"] == 9
    assert [card["id"] for card in after["deck"]["exhaust_pile"]] == ["DEFEND_IRONCLAD"]


def test_all_42_preserve_scope_schema_history_and_actual_rejections() -> None:
    originals = quality._read_jsonl(quality.ORIGINAL / "explanation_exam.jsonl")
    rows = quality.revised_explanation_exams()
    assert len(rows) == 42
    assert {r["entity_id"] for r in rows} == {r["entity_id"] for r in originals}
    changed = []
    for old, row in zip(originals, rows, strict=True):
        assert old.keys() == row.keys()
        assert row["id"] == old["id"]
        assert row["answer"] == old["answer"]
        assert quality.audit_exam(row)["accepted"], row["id"]
        if old != row:
            changed.append(row)
            assert not quality.audit_exam(old)["accepted"], row["id"]
            meta = row["metadata"]["quality_revision"]
            assert meta["original"] == quality._view(old)
            assert meta["original_review"] == old["metadata"]["review"]
            assert meta["original_fingerprint"] != meta["new_fingerprint"]
            assert meta["new_fingerprint"] == quality._fingerprint(row)
            assert row["metadata"]["review"]["status"] == "pending_independent_review"
            assert "verdict" not in row["metadata"]["review"]
        else:
            assert row == old
    assert len(changed) == 10  # 7道实质问题，以及全42复核中另3道选项算式不对称。
    assert (
        sum(r["metadata"]["quality_revision"]["kind"] == "substantive" for r in changed)
        == 7
    )
    # 删除/伪造ID完全不影响启发式结果。
    for row in originals:
        anonymized = dict(row, id="unknown", entity_id="anonymous", metadata={})
        assert quality.audit_exam(row) == quality.audit_exam(anonymized)


def test_build_report_full_source_packet_and_no_historical_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in quality._history_paths()
    }
    monkeypatch.setattr(quality, "OUTPUT", tmp_path)
    report = quality.build()
    assert report["counts"] == {
        "all": 42,
        "substantive": 7,
        "choice_shape_only": 3,
        "unchanged": 32,
    }
    assert len(report["items"]) == 42
    assert len(report["substantive_problem_ids"]) == 7
    assert len(report["additional_shape_ids"]) == 3
    assert len(quality._read_jsonl(tmp_path / "explanation_exam.jsonl")) == 42
    packet = json.loads((tmp_path / "review_input.json").read_text())
    assert packet["review_status"] == "pending_independent_review"
    assert len(packet["items"]) == 10
    single = json.loads((tmp_path / "review_input_memento.json").read_text())
    assert [item["id"] for item in single["items"]] == [
        "explanation/memento_discard_events/exam"
    ]
    assert single["items"][0]["engine_result"]["answer"] == 9
    assert single["items"][0]["previous_revision"]["exam"]["question"].endswith(
        "按几张计算？"
    )
    assert all(source["complete_definition"] for source in packet["sources"].values())
    assert all(
        item["original_qa"] and item["original_statements"] for item in packet["items"]
    )
    for source in packet["sources"].values():
        assert (
            len(source["code"].splitlines())
            == source["end_line"] - source["start_line"] + 1
        )
    assert before == {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before
    }
