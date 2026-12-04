"""讲解撰写者的结构、Rust证据与真实CPU机制回归；不标记独立复核通过。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import facts
from datagen.knowledge.check_relics_monsters import run_checks

ROOT = Path(__file__).resolve().parents[1]
DATA = (
    ROOT
    / "data/knowledge/v0/preview/explanation_drafts/explanation_relics_monsters.json"
)
CHECK_IDS = (
    "mummified_hand_paid_priority",
    "mummified_hand_turn_expiry",
    "burning_blood_victory_heal",
    "anchor_opening_block",
    "vajra_opening_strength",
    "bag_first_turn_only",
    "shrinker_infinite_duration",
    "shrinker_birth_hp",
    "nibbit_hiss_strength",
    "nibbit_birth_hp",
    "fuzzy_inhale_strength",
    "fuzzy_acid_base_damage",
    "lagavulin_natural_sleep",
    "lagavulin_damage_wake",
    "lagavulin_birth_hp",
    "aeonglass_increasing_strength",
    "aeonglass_laser_strength_per_hit",
    "aeonglass_birth_hp",
)
CLAIM_CHECKS = {check_id: check_id for check_id in CHECK_IDS}
CLAIM_CHECKS["mummified_hand_global_surcharge"] = "mummified_hand_paid_priority"


@pytest.fixture(scope="module")
def entities() -> list[dict[str, Any]]:
    return json.loads(DATA.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def checks() -> dict[str, dict[str, Any]]:
    return run_checks()


def test_exact_scope_and_schema(entities):
    assert len(entities) == 10
    assert {row["category"] for row in entities} == {"relics", "monsters"}
    for category in ("relics", "monsters"):
        assert {
            row["entity_id"] for row in entities if row["category"] == category
        } == set(facts.SAMPLE_IDS[category])
    ids = []
    for row in entities:
        assert set(row) == {"entity_id", "category", "title", "summary", "claims"}
        assert re.search(r"[\u4e00-\u9fff]", row["title"])
        assert row["summary"].endswith("。")
        assert 1 <= len(row["claims"]) <= 3
        if row["entity_id"] in {
            "BURNING_BLOOD",
            "ANCHOR",
            "VAJRA",
            "BAG_OF_PREPARATION",
        }:
            assert len(row["claims"]) == 1
        for claim in row["claims"]:
            assert set(claim) == {
                "id",
                "text",
                "evidence",
                "train_qa",
                "exam",
                "engine_check",
                "engine_check_reason",
            }
            assert re.fullmatch(r"[a-z][a-z0-9_]*", claim["id"])
            ids.append(claim["id"])
            assert claim["text"].endswith("。")
            assert 1 <= len(claim["train_qa"]) <= 2
            for qa in claim["train_qa"]:
                assert set(qa) == {"question", "answer"}
                assert qa["question"].endswith("？") and qa["answer"].endswith("。")
            exam = claim["exam"]
            assert set(exam) == {"question", "choices", "answer"}
            assert set(exam["choices"]) == set("ABCD")
            assert exam["answer"] in exam["choices"]
            assert len(set(exam["choices"].values())) == 4
            assert all(choice.endswith("。") for choice in exam["choices"].values())
            assert claim["engine_check"] == CLAIM_CHECKS[claim["id"]]
            assert claim["engine_check_reason"] is None
    assert len(ids) == len(set(ids)) == 19
    assert set(ids) == set(CLAIM_CHECKS)


def test_player_prose_has_no_internal_protocol(entities):
    for row in entities:
        prose = [row["title"], row["summary"]]
        for claim in row["claims"]:
            prose.append(claim["text"])
            for qa in claim["train_qa"]:
                prose.extend(qa.values())
            prose.append(claim["exam"]["question"])
            prose.extend(claim["exam"]["choices"].values())
        for text in prose:
            assert not re.search(
                r"[A-Z][A-Z0-9_]{2,}|\.rs\b|第\d+行|免责|仅供参考", text
            )
            assert row["entity_id"] not in text


def test_all_quotes_are_exact_production_rust(entities):
    for row in entities:
        for claim in row["claims"]:
            assert claim["evidence"]
            for evidence in claim["evidence"]:
                assert set(evidence) == {"path", "start_line", "end_line", "quote"}
                path = evidence["path"]
                assert path.startswith("third_party/spire-mentor/sts2-rs/crates/")
                assert path.endswith(".rs") and not Path(path).is_absolute()
                raw = (ROOT / path).read_text()
                start, end = evidence["start_line"], evidence["end_line"]
                assert 1 <= start <= end <= len(raw.splitlines())
                production = facts._production(path).splitlines()
                assert end <= len(production), f"引用落入测试区：{claim['id']} {path}"
                raw_span = "\n".join(raw.splitlines()[start - 1 : end])
                production_span = "\n".join(production[start - 1 : end])
                assert evidence["quote"] in raw_span
                assert evidence["quote"] in production_span
                assert not re.search(r"//|/\*|\*/", evidence["quote"])
                assert "assert_eq!" not in evidence["quote"]


@pytest.mark.parametrize("check_id", CHECK_IDS)
def test_each_attached_engine_check_passes(check_id, checks):
    result = checks[check_id]
    assert set(result) == {"passed", "observed", "expected", "game_version", "fixture"}
    assert type(result["passed"]) is bool
    assert result["passed"], (check_id, result["observed"], result["expected"])
    assert result["observed"] == result["expected"]
    assert result["game_version"] == "v0.111.0"
    assert result["fixture"]["runs"]
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_every_claim_has_executed_check(entities, checks):
    attached = {c["engine_check"] for row in entities for c in row["claims"]}
    assert attached == set(checks) == set(CHECK_IDS)


def test_hp_thresholds_cover_all_ascensions_and_roll_endpoints(checks):
    for check_id in (
        "shrinker_birth_hp",
        "nibbit_birth_hp",
        "lagavulin_birth_hp",
        "aeonglass_birth_hp",
    ):
        result = checks[check_id]
        assert [row["ascension"] for row in result["observed"]] == list(range(11))
        assert len(result["fixture"]["runs"]) == 11
        for run in result["fixture"]["runs"]:
            assert run["seeds"] == list(range(32))
            assert len(run["samples"]) == 32
        assert result["observed"][7]["seen"] != result["observed"][8]["seen"]
        assert result["observed"][8]["seen"] == result["observed"][9]["seen"]


def test_repeated_buffs_and_damage_are_not_first_observation_only(checks):
    assert checks["nibbit_hiss_strength"]["observed"][8] == [2, 2, 2]
    assert checks["nibbit_hiss_strength"]["observed"][9] == [3, 3, 3]
    assert checks["fuzzy_inhale_strength"]["observed"] == [[7, 7, 7]] * 11
    assert checks["fuzzy_acid_base_damage"]["observed"][0] == [
        [4, 0, 4],
        [4, 7, 11],
        [4, 7, 11],
        [4, 14, 18],
        [4, 14, 18],
    ]
    assert checks["fuzzy_acid_base_damage"]["observed"][9] == [
        [6, 0, 6],
        [6, 7, 13],
        [6, 7, 13],
        [6, 14, 20],
        [6, 14, 20],
    ]
    assert checks["aeonglass_increasing_strength"]["observed"][8] == {
        "gains": [3, 4, 5, 6],
        "totals": [3, 7, 12, 18],
        "buff_intents": [3, 4, 5, 6],
    }
    assert checks["aeonglass_increasing_strength"]["observed"][9] == {
        "gains": [4, 5, 6, 7],
        "totals": [4, 9, 15, 22],
        "buff_intents": [4, 5, 6, 7],
    }


def test_wake_and_shrink_mechanism_boundaries(checks):
    for row in checks["shrinker_infinite_duration"]["observed"]:
        assert row == [0, -1, -1, -1, -1, -1]
    for row in checks["lagavulin_natural_sleep"]["observed"]:
        assert [entry[:2] for entry in row[:4]] == [
            ["SLEEP", 3],
            ["SLEEP", 2],
            ["SLEEP", 1],
            ["SLASH", 0],
        ]
    for blocked, one_damage, six_damage in checks["lagavulin_damage_wake"]["observed"]:
        assert blocked == ["SLEEP", 3, 12, 0, "SLEEP"]
        assert one_damage == six_damage == ["WAKE_UP_MOVE", 0, 0, 0, "SLASH"]


def test_relic_trigger_expiry_and_short_deck_boundaries(checks):
    assert checks["mummified_hand_paid_priority"]["observed"]["controls"] == [1, 1]
    expiry = checks["mummified_hand_turn_expiry"]["observed"]["costs"]
    assert [state["effective"] for state in expiry] == [1, 0, 1]
    assert [state["printed_base"] for state in expiry] == [1, 1, 1]
    assert checks["burning_blood_victory_heal"]["observed"]["controls"] == [70, 70, 80]
    assert checks["burning_blood_victory_heal"]["observed"]["replays"] == [76, 80]
    assert checks["bag_first_turn_only"]["observed"] == {
        "hands": [[5, 5, 5], [7, 5, 5]],
        "replays": [7, 6],
    }
    assert checks["anchor_opening_block"]["observed"]["opening_and_next_turn"] == [
        [0, 0],
        [10, 0],
    ]
    assert checks["vajra_opening_strength"]["observed"]["opening_and_next_turn"] == [
        [0, 0],
        [1, 1],
    ]


def test_mummified_hand_global_surcharge_boundary(checks):
    result = checks["mummified_hand_paid_priority"]
    without_relic, with_relic = result["observed"]["global_surcharge_boundary"]
    assert without_relic["after"]["modifiers"] == [[0, 9]]
    assert with_relic["after"]["modifiers"] == [[0, 9], [0, 13]]
    for row in (without_relic, with_relic):
        assert row["before"]["effective"] == row["after"]["effective"] == 1
        assert row["before"]["local"] == row["after"]["local"] == 0
        assert row["before"]["printed_base"] == row["after"]["printed_base"] == 1
        assert row["anger_effective"] == 0
        assert row["energy_paid"] == 1
    runs = [run for run in result["fixture"]["runs"] if "boundary" in run]
    assert len(runs) == 2
    for run in runs:
        assert run["game_version"] == "v0.111.0"
        setup = next(e for e in run["events"] if e["operation"] == "setup")
        assert setup["values"]["player_powers"] == {
            "BORROWED_TIME": 1,
            "FREE_ATTACK": 1,
        }
        cost_setup = next(
            e for e in run["events"] if e["operation"] == "setup_card_cost"
        )
        assert cost_setup["card"] == "DEFEND_IRONCLAD"
        assert cost_setup["values"]["cost_mods"] == {"base": 1, "mods": [[0, 9]]}


def test_mummified_hand_expiry_removes_only_its_temporary_modifier(checks):
    observed = checks["mummified_hand_turn_expiry"]["observed"]
    timeline = observed["global_surcharge_expiry"]
    assert [state["effective"] for state in timeline] == [1, 1, 0]
    assert [state["local"] for state in timeline] == [0, 0, 0]
    assert [state["printed_base"] for state in timeline] == [1, 1, 1]
    assert [state["modifiers"] for state in timeline] == [
        [[0, 9]],
        [[0, 9], [0, 13]],
        [[0, 9]],
    ]
    assert observed["borrowed_time"] == [1, 1, 0]


def test_mummified_hand_wording_does_not_override_other_cost_effects(entities):
    entity = next(row for row in entities if row["entity_id"] == "MUMMIFIED_HAND")
    paid, expiry, _ = entity["claims"]
    assert entity["summary"].startswith("没有其他费用修正时，")
    assert all(
        text.startswith("没有其他费用修正时，")
        for text in (
            paid["text"],
            paid["train_qa"][0]["question"],
            paid["exam"]["question"],
        )
    )
    assert expiry["text"] == (
        "干瘪之手给予的本回合免费效果会在回合结束时失效，不会永久改写牌面基础费用。"
    )
    prose = [
        expiry["text"],
        *expiry["train_qa"][0].values(),
        expiry["exam"]["question"],
        expiry["exam"]["choices"]["A"],
    ]
    assert not any("恢复原" in text or "恢复为原本" in text for text in prose)


def test_mummified_hand_interaction_claim_reuses_executed_boundary(entities, checks):
    entity = next(row for row in entities if row["entity_id"] == "MUMMIFIED_HAND")
    assert len(entity["claims"]) == 3
    claim = entity["claims"][2]
    assert claim["id"] == "mummified_hand_global_surcharge"
    assert claim["text"] == (
        "干瘪之手附加的是本回合的局部免费修正；全局加费仍会继续参与实际费用计算。"
    )
    assert claim["engine_check"] == "mummified_hand_paid_priority"
    result = checks[claim["engine_check"]]
    assert result["passed"]
    with_relic = result["observed"]["global_surcharge_boundary"][1]
    assert with_relic["after"]["local"] == 0
    assert [0, 13] in with_relic["after"]["modifiers"]
    assert with_relic["after"]["effective"] == with_relic["energy_paid"] == 1
    assert len(claim["train_qa"]) == 1
    assert "除此之外没有费用修正" in claim["train_qa"][0]["question"]
    assert "0＋1＝1能量" in claim["train_qa"][0]["answer"]
    exam = claim["exam"]
    assert "除此之外没有费用修正" in exam["question"]
    assert exam["answer"] == "A"
    assert exam["choices"]["A"] == "需要1能量，局部免费之后仍会计算全局加费。"
    assert {
        proof["start_line"]
        for proof in claim["evidence"]
        if proof["path"].endswith("/hooks.rs")
    } == {
        6189,
        14426,
        14238,
    }


def test_nibbit_exam_asks_complete_range_with_one_correct_choice(entities, checks):
    claim = next(
        claim
        for row in entities
        for claim in row["claims"]
        if claim["id"] == "nibbit_birth_hp"
    )
    exam = claim["exam"]
    assert exam["question"] == "单人进阶8的小啃兽，完整的初始生命取值范围是什么？"
    assert exam["answer"] == "A"
    assert exam["choices"] == {
        "A": "44—48点中的一个整数。",
        "B": "固定为46点。",
        "C": "42—46点中的一个整数。",
        "D": "只有44或48点，不会出现中间数值。",
    }
    complete_range = set(checks["nibbit_birth_hp"]["observed"][8]["seen"])
    option_ranges = {
        "A": set(range(44, 49)),
        "B": {46},
        "C": set(range(42, 47)),
        "D": {44, 48},
    }
    assert [
        key for key, values in option_ranges.items() if values == complete_range
    ] == ["A"]


def test_sleep_qa_requires_no_damage_from_any_source(entities):
    claim = next(
        claim
        for row in entities
        for claim in row["claims"]
        if claim["id"] == "lagavulin_natural_sleep"
    )
    assert claim["train_qa"][0] == {
        "question": "一直没有受到任何伤害的乐加维林族母，在第几次敌方行动开始斩击？",
        "answer": "第四次；前三次敌方行动都在沉睡。",
    }


def test_checks_reexecute_deterministically(checks):
    assert run_checks() == checks
