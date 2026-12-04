"""29种目标版本修饰的语义、来源与真实CPU战斗边界；不写数据产物。"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import pytest

from datagen.knowledge import source
from datagen.knowledge.structure import modifiers


@pytest.fixture(scope="module")
def records() -> list[dict[str, Any]]:
    return modifiers.build_records()


def test_exact_target_catalog_and_independent_inventory(
    records: list[dict[str, Any]],
) -> None:
    expected = {}
    for kind, count in (("afflictions", 7), ("enchantments", 22)):
        rows = json.loads(
            (
                source.ROOT / f"gamedb/raw/codex_entities/v0.111.0/zhs/{kind}.json"
            ).read_text()
        )
        assert len(rows) == count
        expected.update({f"{kind}/{r['id']}": r["name"] for r in rows})
    assert len(records) == len(expected) == 29
    assert {r["id"]: r["title"] for r in records} == expected
    inv = modifiers.inventory()
    assert inv["complete"] is True
    assert inv["by_kind"] == {"afflictions": 7, "enchantments": 22}
    assert inv["source_checked_records"] == 29
    assert {r["id"] for r in inv["directory"]} == set(expected)
    assert all(r["complete"] and r["sources"] for r in inv["directory"])
    # 不经terms的目录入口，避免其全量生成回调造成循环依赖。
    own = (source.ROOT / "datagen/knowledge/structure/modifiers.py").read_text()
    assert "terms.inventory(" not in own and "terms.build_full_records(" not in own


def test_player_language_templates_sources_and_no_gravity(
    records: list[dict[str, Any]],
) -> None:
    train_questions, exam_questions = set(), set()
    for row in records:
        assert row["category"] == "terms"
        meta = row["metadata"]
        assert meta["game_version"] == "v0.111.0"
        assert meta["complete"] and meta["semantic_basis"] == "source_checked"
        assert "engine_checks" in meta
        assert meta["sources"]
        for ref in meta["sources"]:
            actual = source._source(ref["path"], ref["start_line"], ref["end_line"])
            assert ref["quote"] == actual["code"] and ref["quote"].strip()
            assert "#[test]" not in ref["quote"]
            assert "#[cfg(test)]" not in ref["quote"]
            assert "Gravity" not in ref["quote"] and "GRAVITY" not in ref["quote"]
        prose = [row["title"], row["text"]]
        for question in row["qa"]:
            train_questions.add(question["question"])
            prose.extend([question["question"], question["answer"]])
        counts = Counter(q["answer"] for q in row["qa"])
        assert all(count >= 3 for count in counts.values())
        for fact in meta["facts"]:
            assert len(fact["qa_indices"]) == 3
            assert {row["qa"][i]["answer"] for i in fact["qa_indices"]} == {
                fact["answer"]
            }
        for exam in row["exam"]:
            exam_questions.add(exam["question"])
            prose.append(exam["question"])
            if "choices" in exam:
                assert set(exam["choices"]) == set("ABCD")
                assert len(set(exam["choices"].values())) == 4
                assert exam["answer"] in exam["choices"]
                prose.extend(exam["choices"].values())
            else:
                assert type(exam["answer"]) is int
        assert all(not re.search(r"[A-Za-z_]", text) for text in prose)
        assert all(
            not re.search(r"源码|引擎|枚举|内部字段|生产实现|兼容|注册|钩子", text)
            for text in prose
        )
    assert not train_questions & exam_questions


def test_numeric_cases_vary_without_claiming_execution(
    records: list[dict[str, Any]],
) -> None:
    numeric = [r for r in records if r["metadata"]["calculation_cases"]]
    assert len(numeric) >= 12
    for row in numeric:
        cases = row["metadata"]["calculation_cases"]
        assert len(cases) == 3
        assert len({c["question"] for c in cases}) == 3
        assert len({c["answer_value"] for c in cases}) >= 2
        assert "source_derived_arithmetic" in row["metadata"]["calculation_basis"]


def test_sampling_denominators_and_source_only_clone() -> None:
    audit = modifiers.audit_sampling()
    assert audit["status"] == "passed"
    executed = {c["record_id"] for c in audit["cases"]}
    assert audit["sampled_records"] == audit["passed_records"] == len(executed) == 28
    assert set(audit["record_ids"]) == executed
    assert audit["passed_checks"] == audit["checks"] == len(audit["cases"])
    assert audit["source_checked_records"] == 29
    assert audit["source_only_record_ids"] == ["enchantments/CLONE"]
    assert "enchantments/CLONE" not in executed
    assert audit["seeds"] and min(audit["seeds"]) >= 20
    for kind, expected in (("afflictions", 7), ("enchantments", 21)):
        assert audit["by_kind"][kind]["sampled_records"] == expected
    for case in audit["cases"]:
        assert case["engine_checked"] and case["status"] == "passed"
        assert case["actual"] == case["expected"]
        assert case["game_version"] == "v0.111.0" and case["seed"] >= 20
        assert "move_states" not in case["scenario"]
        assert "rng_counters" not in case["scenario"]


def _case(record_id: str, name: str) -> dict[str, Any]:
    return next(
        c
        for c in modifiers.audit_sampling()["cases"]
        if c["record_id"] == record_id and c["case"] == name
    )


@pytest.mark.parametrize(
    ("record_id", "case_name", "expected"),
    [
        ("enchantments/CORRUPTED", "附魔倍率不乘力量部分", 11),
        ("enchantments/INSTINCT", "附魔倍率不乘力量部分", 14),
        ("enchantments/MOMENTUM", "逐次实际伤害", [6, 9]),
        ("enchantments/VIGOROUS", "逐次实际伤害", [9, 6]),
        ("enchantments/GLAM", "逐次实际伤害", [12, 6]),
        ("enchantments/SPIRAL", "逐次实际伤害", [12, 12]),
        ("enchantments/INKY", "小刀不额外加伤但施加虚弱", {"damage": 4, "weak": 1}),
        ("enchantments/INKY", "其他牌无小刀专属虚弱触发", 0),
        ("enchantments/GOOPY", "首次先给五格挡再成长", {"block": 5, "amount": 2}),
        ("enchantments/SOWN", "每场首次先付费后获能量", [5, 2]),
        (
            "afflictions/GALVANIZED",
            "流电自伤允许格挡",
            {"amount": 6, "hp_loss": 1, "block_after": 0},
        ),
        (
            "afflictions/TAINTED",
            "每次污染技能叠加且敌方回合结束清状态",
            {"per_play": [2, 4, 6], "after_enemy_turn": 0},
        ),
    ],
)
def test_real_engine_key_boundaries(
    record_id: str,
    case_name: str,
    expected: Any,
) -> None:
    assert _case(record_id, case_name)["actual"] == expected


def test_replay_and_post_play_resource_questions_include_combat_window(
    records: list[dict[str, Any]],
) -> None:
    by_id = {r["id"]: r for r in records}
    for ident, condition in (
        ("GLAM", "各次结算及所有重放期间战斗均持续"),
        ("SPIRAL", "各次结算及所有重放期间战斗均持续"),
        ("SOWN", "牌本身结算后战斗仍持续"),
        ("SWIFT", "牌自身结算后及额外抽牌期间战斗均持续"),
        ("GOOPY", "两次结算期间战斗均持续"),
    ):
        row = by_id[f"enchantments/{ident}"]
        for exam in row["exam"]:
            assert condition in exam["question"]
        for case in row["metadata"]["calculation_cases"]:
            assert condition in case["question"]
            # 变数值题的三种训练问法都保留该条件。
            variants = [q for q in row["qa"] if case["question"] in q["question"]]
            assert len(variants) == 3
            assert all(condition in q["question"] for q in variants)
    assert "递归" not in by_id["enchantments/CLONE"]["text"]


@pytest.mark.parametrize("ident", ["SOWN", "SWIFT", "GLAM", "ADROIT"])
def test_killing_last_enemy_changes_post_play_effects(ident: str) -> None:
    actual = _case(f"enchantments/{ident}", "首次结算击杀最后敌人的后续效果")["actual"]
    assert actual == {
        "enemy_hp": 0,
        "energy": 2,
        "drawn": 0,
        "plays": 1,
        # 伶俐的格挡仍获得，不能把回能和抽牌的停止条件套到所有附魔上。
        "block": 4 if ident == "ADROIT" else 0,
    }


def test_spiral_third_play_can_end_after_fifth_effect() -> None:
    assert _case("enchantments/SPIRAL", "第三次首次结算击杀最后敌人而停止重放")[
        "actual"
    ] == {"per_manual_play": [2, 2, 1], "total": 5, "enemy_hp": 0}


def test_independent_return_values_do_not_pollute_cached_evidence() -> None:
    records = modifiers.build_records()
    records[0]["metadata"]["sources"][0]["quote"] = "修改副本"
    assert modifiers.build_records()[0]["metadata"]["sources"][0]["quote"] != "修改副本"
    audit = modifiers.audit_sampling()
    audit["cases"][0]["actual"] = "修改副本"
    assert modifiers.audit_sampling()["cases"][0]["actual"] != "修改副本"
