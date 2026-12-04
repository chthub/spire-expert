"""作者自测：重跑全部公共引擎断言及留存动作，独立算术检查顺序区分力。"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

import datagen.knowledge.check_engine_explanations as checks
from datagen.knowledge import applications as app
from datagen.knowledge import facts, source

DATA = (
    Path(__file__).resolve().parents[1]
    / "data/knowledge/v0/preview/explanation_drafts/explanation_engine.json"
)
TOPICS = json.loads(DATA.read_text())
CLAIMS = [claim for topic in TOPICS for claim in topic["claims"]]
IDS = [claim["engine_check"] for claim in CLAIMS]


@pytest.fixture(scope="module")
def results():
    return checks.run_checks()


def test_three_topics_eight_atomic_claims_and_complete_question_schema(results):
    assert {t["entity_id"] for t in TOPICS} == {
        "ENGINE_DAMAGE",
        "ENGINE_STATUS_TURN_END",
        "ENGINE_CARD_PLAY",
    }
    assert len(TOPICS) == 3 and len(CLAIMS) == 8
    assert len({c["id"] for c in CLAIMS}) == len(CLAIMS)
    assert len(set(IDS)) == len(IDS) and set(IDS) == set(results)
    for topic in TOPICS:
        assert topic["category"] == "engine"
        assert topic["game_version"] == "v0.111.0"
        assert 2 <= len(topic["claims"]) <= 4
        assert topic["title"] and topic["summary"].endswith("。")
        assert "review" not in topic
    for claim in CLAIMS:
        assert claim["text"].endswith("。") and claim["evidence"]
        assert claim["engine_check_reason"] is None
        assert 1 <= len(claim["train_qa"]) <= 2
        for qa in claim["train_qa"]:
            assert qa["question"].endswith("？") and qa["answer"].endswith("。")
        exam = claim["exam"]
        assert set(exam["choices"]) == set("ABCD")
        assert len(set(exam["choices"].values())) == 4
        assert exam["answer"] in exam["choices"]
        assert exam["question"].endswith("？")
        player_text = claim["text"] + json.dumps(claim["train_qa"], ensure_ascii=False)
        assert "v0." not in player_text and "免责" not in player_text
        assert "review" not in claim
    json.dumps(results, ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize("claim", CLAIMS, ids=[c["id"] for c in CLAIMS])
def test_every_quote_is_real_rust_production_code_at_recorded_lines(claim):
    for evidence in claim["evidence"]:
        path = evidence["path"]
        assert path.startswith("third_party/spire-mentor/sts2-rs/crates/")
        assert path.endswith(".rs") and "tests/" not in path
        raw = (facts.ROOT / path).read_text().splitlines()
        start, end = evidence["start_line"], evidence["end_line"]
        assert 1 <= start <= end <= len(raw)
        span = "\n".join(raw[start - 1 : end])
        assert evidence["quote"] in span
        tokens = source.scan_rust(evidence["quote"])
        assert tokens and all(token.kind != "comment" for token in tokens)
        production = facts._production(path).splitlines()
        production_span = "\n".join(production[start - 1 : end])
        assert evidence["quote"] in production_span


def _replay(fixture):
    cs = facts._scenario(**fixture["scenario"])
    assert cs.game_version == "v0.111.0"
    snapshots = [facts._serialize(cs)]
    for event in fixture["events"]:
        if event["operation"] == "setup":
            cs = app._override(cs, event["values"])
        else:
            assert event["operation"] == "action"
            assert event["action"] in cs.legal_actions()
            cs.apply(event["action"])
        assert cs.game_version == "v0.111.0"
        snapshots.append(facts._serialize(cs))
    return snapshots


def _independent_measure(states, measurement):
    def damage(i):
        return states[i - 1]["encounter"][0]["hp"] - states[i]["encounter"][0]["hp"]

    if "damage_events" in measurement:
        return [damage(i) for i in measurement["damage_events"]]
    if "damage_and_block_event" in measurement:
        i = measurement["damage_and_block_event"]
        return {"hp_loss": damage(i), "block_after": states[i]["encounter"][0]["block"]}
    return {
        power: [
            next(
                (
                    p["amount"]
                    for p in states[i]["player"]["powers"]
                    if p["name"] == power
                ),
                0,
            )
            for i in measurement["power_events"]
        ]
        for power in measurement["powers"]
    }


@pytest.mark.parametrize("check_id", IDS)
def test_each_check_passes_and_all_recorded_actions_reexecute(results, check_id):
    result = results[check_id]
    assert result["passed"] is True
    assert result["observed"] == result["expected"]
    assert result["game_version"] == result["fixture"]["game_version"] == "v0.111.0"
    assert result["fixture"]["engine_build"]
    replayed = {
        name: _independent_measure(
            _replay(fixture), result["fixture"]["measurements"][name]
        )
        for name, fixture in result["fixture"]["cases"].items()
    }
    assert replayed == result["observed"] == result["expected"]


def test_strength_order_examples_distinguish_strength_after_multipliers(results):
    actual = results["engine.damage.strength_order"]
    multipliers = {
        "weak": Fraction(3, 4),
        "vulnerable": Fraction(3, 2),
        "both": Fraction(9, 8),
    }
    for name, multiplier in multipliers.items():
        correct = int((6 + 3) * multiplier)
        wrong = int(6 * multiplier) + 3
        assert correct != wrong
        assert actual["observed"][name] == [correct]
        assert (
            actual["fixture"]["counterfactual_arithmetic"][
                "strength_after_multipliers"
            ][name]
            == wrong
        )


def test_rounding_example_distinguishes_both_intermediate_floor_orders(results):
    correct = int(9 * Fraction(3, 4) * Fraction(3, 2))
    wrong_weak_first = int(int(9 * Fraction(3, 4)) * Fraction(3, 2))
    wrong_vulnerable_first = int(int(9 * Fraction(3, 2)) * Fraction(3, 4))
    assert correct == 10 and wrong_weak_first == wrong_vulnerable_first == 9
    result = results["engine.damage.single_floor"]
    assert result["observed"]["combined"] == [correct]
    assert result["fixture"]["counterfactual_arithmetic"] == {
        "combined_single_floor": correct,
        "floor_after_weak_then_vulnerable": wrong_weak_first,
        "floor_after_vulnerable_then_weak": wrong_vulnerable_first,
    }


def test_block_example_distinguishes_before_and_between_multiplier_orders(results):
    correct = int(9 * Fraction(9, 8)) - 4
    alternatives = {
        "block_before_both_multipliers": int((9 - 4) * Fraction(9, 8)),
        "block_between_weak_and_vulnerable_without_early_floor": int(
            (9 * Fraction(3, 4) - 4) * Fraction(3, 2)
        ),
        "block_between_vulnerable_and_weak_without_early_floor": int(
            (9 * Fraction(3, 2) - 4) * Fraction(3, 4)
        ),
    }
    assert correct == 6 and set(alternatives.values()) == {4, 5, 7}
    result = results["engine.damage.block_order"]
    assert result["observed"]["partial"] == {"hp_loss": correct, "block_after": 0}
    assert result["observed"]["full"] == {"hp_loss": 0, "block_after": 2}
    contrasts = result["fixture"]["counterfactual_arithmetic"]
    assert contrasts == {"actual_partial": correct, **alternatives}


def test_every_rebuilt_independent_scenario_passes_explicit_version(monkeypatch):
    calls = []
    original = app.ENGINE.build_scenario_state

    def checked(**kwargs):
        calls.append(kwargs["game_version"])
        return original(**kwargs)

    monkeypatch.setattr(app.ENGINE, "build_scenario_state", checked)
    fresh = checks.run_checks()
    assert len(calls) == 13 and set(calls) == {"v0.111.0"}
    assert all(result["passed"] for result in fresh.values())


def test_incorrect_engine_readings_cannot_report_pass(monkeypatch):
    monkeypatch.setattr(checks, "_damage_at", lambda f, indices: [999] * len(indices))
    broken = checks.run_checks()
    for check_id in (
        "engine.damage.strength_order",
        "engine.damage.single_floor",
        "engine.damage.block_order",
        "engine.play.echo_first_n",
        "engine.play.echo_turn_reset",
    ):
        assert broken[check_id]["passed"] is False


def test_record_mutation_does_not_change_next_execution(results):
    fresh = checks.run_checks()
    fresh["engine.damage.single_floor"]["expected"]["combined"][0] = 999
    again = checks.run_checks()
    assert again == results
    assert again["engine.damage.single_floor"]["passed"] is True


def test_checker_does_not_use_legacy_catalog_or_model_services():
    text = Path(checks.__file__).read_text()
    for forbidden in ("monster_moves(", "card_kinds(", "openai", "llm_client", "torch"):
        assert forbidden not in text
