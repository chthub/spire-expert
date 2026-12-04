"""格挡吸收独立数据集：原生HP/格挡差、clone与公式三方核查。"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import diverse_applications as diverse

Record = dict[str, Any]


@pytest.fixture(scope="module")
def blocks() -> list[Record]:
    return diverse.block_absorption_cases()


def test_echo_all_energy_conditions_are_paired() -> None:
    rows = [r for r in diverse.application_cases() if r["entity_id"] == "ECHO_FORM"]
    assert len(rows) == 16
    assert Counter(r["split"] for r in rows) == {"train": 12, "exam": 4}
    for energy in range(3, 11):
        pair = [r for r in rows if r["parameters"]["initial_energy"] == energy]
        assert [r["upgraded"] for r in pair] == [False, True]
        assert [r["answer"] for r in pair] == [energy - 3] * 2
        assert {r["split"] for r in pair} == {"train" if energy <= 8 else "exam"}
        assert all(
            r["answer_text"].startswith(f"{energy}－3＝{energy - 3}") for r in pair
        )
        for row in pair:
            assert diverse.replay_fixture(row["source"]["fixture"]) == energy - 3


def test_absorption_counts_and_all_relations(blocks: list[Record]) -> None:
    assert len(blocks) == len({r["id"] for r in blocks}) == 24
    assert Counter(r["split"] for r in blocks) == {"train": 12, "exam": 12}
    for split in ("train", "exam"):
        for direction in ("enemy_to_player", "card_to_enemy", "potion_to_enemy"):
            rows = [
                r
                for r in blocks
                if r["split"] == split and r["parameters"]["direction"] == direction
            ]
            assert len(rows) == 4
            values = [
                (
                    r["parameters"]["damage_before_block"],
                    r["parameters"]["block_before"],
                )
                for r in rows
            ]
            if split == "train":
                assert any(b == 0 for d, b in values)
                assert any(b == d for d, b in values)
            assert any(0 < b < d for d, b in values)
            assert any(b > d for d, b in values)
            assert len({r["answer"] for r in rows}) >= 3
    train = {
        json.dumps(r["parameters"], sort_keys=True)
        for r in blocks
        if r["split"] == "train"
    }
    exam = {
        json.dumps(r["parameters"], sort_keys=True)
        for r in blocks
        if r["split"] == "exam"
    }
    assert train.isdisjoint(exam)
    train_questions = {r["question"] for r in blocks if r["split"] == "train"}
    exam_questions = {r["question"] for r in blocks if r["split"] == "exam"}
    assert train_questions.isdisjoint(exam_questions)
    from datagen.knowledge.facts import SAMPLE_IDS

    assert all(r["entity_id"] in SAMPLE_IDS[r["category"]] for r in blocks)


def test_absorption_numeric_conditions_are_held_out(blocks: list[Record]) -> None:
    # 只按实际算术条件比较，不让HP、进阶或构造动作掩盖重复数值。
    def condition(row: Record) -> tuple[str, int, int]:
        p = row["parameters"]
        return p["direction"], p["damage_before_block"], p["block_before"]

    train = {condition(row) for row in blocks if row["split"] == "train"}
    exam = {condition(row) for row in blocks if row["split"] == "exam"}
    assert len(train) == len(exam) == 12
    assert train.isdisjoint(exam)
    potion = [row for row in blocks if row["entity_id"] == "FIRE_POTION"]
    assert [
        row["parameters"]["block_before"] for row in potion if row["split"] == "train"
    ] == [0, 12, 20, 32]
    assert [
        row["parameters"]["block_before"] for row in potion if row["split"] == "exam"
    ] == [4, 13, 25, 37]


def test_absorption_native_differences_and_formula(blocks: list[Record]) -> None:
    for row in blocks:
        p = row["parameters"]
        fixture = row["source"]["fixture"]
        v = fixture["verification"]
        damage, block = p["damage_before_block"], p["block_before"]
        expected = max(0, damage - block)
        assert row["answer"] == p["hp_loss"] == expected
        assert row["answer_text"].startswith(f"max(0, {damage}－{block})＝{expected}。")
        assert str(damage) in row["question"] and str(block) in row["question"]
        assert Path(row["source"]["path"]).is_file()
        assert row["source"]["kind"] == "engine_execution"
        assert (
            fixture["game_version"] == fixture["scenario"]["game_version"] == "v0.111.0"
        )
        assert fixture["scenario"]["seed"] >= 20
        assert v["hp_before"] - v["hp_after"] == expected
        assert v["block_before"] == block
        assert v["block_after"] == max(0, block - damage)
        assert v["hp_after"] == v["clone_hp_after"]
        assert v["block_after"] == v["clone_block_after"]
        assert v["independent_damage"] == v["damage_from_hp_and_block_loss"] == damage
        assert v["hp_before"] - v["hp_after"] + block - v["block_after"] == damage
        assert diverse.replay_fixture(fixture) == expected


def test_native_source_values_are_independent(blocks: list[Record]) -> None:
    for row in blocks:
        p = row["parameters"]
        direction = p["direction"]
        if direction == "enemy_to_player":
            assert p["damage_before_block"] == (13 if p["ascension"] >= 9 else 12)
        elif direction == "card_to_enemy":
            assert p["damage_before_block"] == (8 if p["upgraded"] else 6)
        else:
            assert row["entity_id"] == "FIRE_POTION"
            assert p["damage_before_block"] == 20
            if p["block_before"]:
                assert row["source"]["fixture"]["events"][-1]["step"]["op"] == "drink"
    # 壁垒保留大于伤害的剩余格挡，避免将回合清空格挡错误计为吸收。
    high = [
        r
        for r in blocks
        if r["parameters"]["direction"] == "enemy_to_player"
        and r["parameters"]["block_before"] > r["parameters"]["damage_before_block"]
    ]
    assert [r["source"]["fixture"]["verification"]["block_after"] for r in high] == [
        12,
        3,
    ]


def test_absorption_not_implicitly_added_to_old_applications(
    blocks: list[Record],
) -> None:
    old = diverse.application_cases()
    assert {r["entity_id"] for r in old} == set(diverse.CARD_PATHS)
    assert len(old) == 48
    assert {r["id"] for r in blocks}.isdisjoint(r["id"] for r in old)


def test_no_future_draw_or_rng_saved(blocks: list[Record]) -> None:
    forbidden = {
        "draw_pile",
        "draw_order",
        "rng",
        "rng_state",
        "rng_cursor",
        "snapshots",
    }

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            assert forbidden.isdisjoint(value)
            assert not any("rng" in key.lower() for key in value)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(blocks + diverse.application_cases() + diverse.common_rule_rows())


def test_generators_do_not_write_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("数据函数不得写入任何缓存")

    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    assert len(diverse.block_absorption_cases()) == 24
    assert len(diverse.application_cases()) == 48


def test_replay_checks_block_observations(blocks: list[Record]) -> None:
    fixture = copy.deepcopy(blocks[0]["source"]["fixture"])
    fixture["verification"]["block_after"] += 1
    with pytest.raises(AssertionError, match="格挡观测不一致"):
        diverse.replay_fixture(fixture)


def test_fixture_rejects_held_out_seed() -> None:
    with pytest.raises(ValueError, match="种子必须≥20"):
        diverse._Fixture(seed=19)


def test_all_answers_put_calculation_before_result() -> None:
    rows = diverse.application_cases() + diverse.common_rule_rows()
    rows.append(diverse.memento_exhaust_exam_case())
    for row in rows:
        assert "＝" in row["answer_text"]
        assert row["answer_text"].index("＝") < row["answer_text"].index("所以结果为")


def test_native_damage_formula_mismatch_is_rejected() -> None:
    f = diverse._Fixture(deck=["ANGER"])
    with pytest.raises(AssertionError, match="独立伤害"):
        diverse._absorption_case(
            f, "train", "card_to_enemy", 7, {"op": "play", "card": "ANGER"}, {}
        )
