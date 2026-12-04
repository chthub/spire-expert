"""通用规则原生执行、公开证据和夹具边界回归；不请求模型。"""

from __future__ import annotations

import ast
import inspect
import json
from typing import Any

import pytest

from datagen.knowledge.lean_checks import _action, _scenario
from datagen.knowledge.structure import general_checks as checks

Record = dict[str, Any]
TOPICS = {
    "hand_limit",
    "full_draw",
    "full_generate",
    "turn_draw",
    "turn_energy",
    "reshuffle",
    "block_clear",
    "potion_belt",
    "turn_end_hand",
    "retain",
    "ethereal",
    "exhaust",
    "innate",
}
CASE_IDS = [
    "skim_from_9",
    "skim_from_10",
    "full_swift_draw_0",
    "full_swift_draw_8",
    "cunning_from_9",
    "cunning_from_10",
    "blade_dance_from_10",
    "blade_dance_from_9",
    "pyramid_full_turn",
    "retain_full_turn",
    "ordinary_turn",
    "surplus_energy_reset",
    "reshuffle_excludes_exhaust",
    "only_exhaust_remains",
    "ethereal_unplayed",
    "ethereal_played",
    "ethereal_without_exhaust_played",
    "innate_exhaust_unplayed",
    "innate_exhaust_played",
    "expertise_retain_expires",
    "ethereal_over_temporary_retain",
    "ethereal_over_pyramid",
    "potion_belt_a0",
    "potion_belt_a3",
    "potion_belt_a4",
    "potion_belt_a10",
]


@pytest.fixture(scope="module")
def report() -> Record:
    return checks.audit()


@pytest.fixture(scope="module")
def cases(report: Record) -> Record:
    return {case["id"]: case for case in report["cases"]}


def test_audit_schema_and_exact_scope(report: Record, cases: Record) -> None:
    assert type(report) is dict
    assert report["status"] == "passed"
    assert len(report["cases"]) == len(CASE_IDS) == len(cases)
    assert set(cases) == set(CASE_IDS)
    assert {topic for case in report["cases"] for topic in case["topic_ids"]} == TOPICS
    for case in report["cases"]:
        assert {
            "id",
            "topic_ids",
            "game_version",
            "seed",
            "setup",
            "steps",
            "observed",
            "expected",
            "status",
        } <= case.keys()
        assert (
            case["game_version"]
            == case["setup"]["scenario"]["game_version"]
            == "v0.111.0"
        )
        assert case["seed"] == case["setup"]["scenario"]["seed"] >= 20
        assert case["setup"]["scope"]
        assert case["topic_ids"] and set(case["topic_ids"]) <= TOPICS
        assert len(case["steps"]) <= 8
    assert json.loads(json.dumps(report, ensure_ascii=False)) == report


@pytest.mark.parametrize("ident", CASE_IDS)
def test_each_native_case_and_replay(cases: Record, ident: str) -> None:
    case = cases[ident]
    assert case["status"] == "passed"
    assert case["observed"] == case["expected"]
    # 每步重新匹配原生合法动作，并用当前值复核保存的证据。
    state = _scenario(case["setup"]["scenario"])
    assert checks._snapshot(state) == case["setup"]["initial"]
    for step in case["steps"]:
        requested = {
            key: value
            for key, value in step.items()
            if key not in {"legal_action", "after"}
        }
        action = _action(state, requested)
        assert action == step["legal_action"]
        assert action in state.legal_actions()
        state.apply(action)
        assert checks._snapshot(state) == step["after"]
        assert step["after"]["game_version"] == "v0.111.0"
        assert step["after"]["counts"]["hand"] <= 10


@pytest.mark.parametrize("hand,drawn,remaining", [(9, 2, 7), (10, 1, 7)])
def test_skim_frees_slot_before_pure_draw(
    cases: Record, hand: int, drawn: int, remaining: int
) -> None:
    case = cases[f"skim_from_{hand}"]
    before = case["steps"][-2]["after"]
    after = case["steps"][-1]["after"]
    assert before["counts"]["hand"] == hand
    assert after["counts"]["hand"] == 10
    assert case["observed"]["actually_drawn"] == drawn
    assert before["counts"]["draw_pile"] - after["counts"]["draw_pile"] == drawn
    assert after["counts"]["draw_pile"] == remaining
    assert after["counts"]["discard_pile"] == before["counts"]["discard_pile"] + 1
    assert sum(after["counts"].values()) == sum(before["counts"].values()) == 20
    assert before["powers"] == after["powers"] == []
    assert set(case["setup"]["scenario"]["deck"]) == {"SKIM"}
    assert all(not card["upgraded"] for card in after["cards"]["hand"])


@pytest.mark.parametrize("remaining", [0, 8])
def test_full_hand_potion_is_consumed_without_draw_or_discard_transfer(
    cases: Record, remaining: int
) -> None:
    case = cases[f"full_swift_draw_{remaining}"]
    before, after = [step["after"] for step in case["steps"][-2:]]
    assert before["counts"] == after["counts"]
    assert before["counts"]["hand"] == 10
    assert before["counts"]["draw_pile"] == remaining
    assert before["counts"]["discard_pile"] == 2
    assert before["cards"] == after["cards"]
    assert before["potions"] == ["SWIFT_POTION"] and after["potions"] == []


@pytest.mark.parametrize(
    "ident,in_hand,in_discard",
    [
        ("cunning_from_9", 1, 2),
        ("cunning_from_10", 0, 3),
        ("blade_dance_from_9", 2, 1),
        ("blade_dance_from_10", 1, 2),
    ],
)
def test_generated_cards_are_accounted_for(
    cases: Record, ident: str, in_hand: int, in_discard: int
) -> None:
    observed = cases[ident]["observed"]
    assert observed["generated_hand"] == in_hand
    assert observed["generated_discard"] == in_discard
    assert observed["generated_exhaust"] == 0
    assert observed["generated_total"] == in_hand + in_discard == 3
    assert observed["draw_unchanged"]


@pytest.mark.parametrize("ident", ["pyramid_full_turn", "retain_full_turn"])
def test_turn_start_full_hand_keeps_same_entities(cases: Record, ident: str) -> None:
    s = [step["after"] for step in cases[ident]["steps"]]
    assert (
        s[0]["counts"]
        == s[1]["counts"]
        == {"hand": 10, "draw_pile": 10, "discard_pile": 0, "exhaust_pile": 0}
    )
    assert s[0]["cards"]["hand"] == s[1]["cards"]["hand"]
    assert s[1]["turn"] > s[0]["turn"]


def test_native_keyword_retain_is_measured_in_hand(cases: Record) -> None:
    case = cases["retain_full_turn"]
    assert set(case["setup"]["scenario"]["deck"]) == {"REAP"}
    initial = case["setup"]["initial"]
    final = case["steps"][-1]["after"]
    assert checks._ids(initial, "hand", "REAP") <= checks._ids(final, "hand", "REAP")
    assert checks._count(final, "hand", "REAP") == 10
    assert final["counts"]["discard_pile"] == 0


@pytest.mark.parametrize("kind", ["played", "unplayed"])
def test_innate_fixture_has_more_cards_than_opening_hand(
    cases: Record, kind: str
) -> None:
    case = cases[f"innate_exhaust_{kind}"]
    initial = case["setup"]["initial"]
    assert len(case["setup"]["scenario"]["deck"]) == 16
    assert initial["counts"]["hand"] == 5
    assert initial["counts"]["draw_pile"] == 11
    assert checks._count(initial, "hand", "BOOT_SEQUENCE") == 1
    final = case["steps"][-1]["after"]
    destination = "exhaust_pile" if kind == "played" else "discard_pile"
    assert checks._ids(initial, "hand", "BOOT_SEQUENCE") == checks._ids(
        final, destination, "BOOT_SEQUENCE"
    )


def test_pyramid_interaction_checks_each_requested_pile(cases: Record) -> None:
    case = cases["ethereal_over_pyramid"]
    initial = case["setup"]["initial"]
    final = case["steps"][-1]["after"]
    apparition = checks._ids(initial, "hand", "APPARITION")
    assert len(apparition) == 1
    assert apparition == checks._ids(final, "exhaust_pile", "APPARITION")
    assert not checks._ids(final, "hand", "APPARITION")
    assert not checks._ids(final, "discard_pile", "APPARITION")
    assert checks._ids(initial, "hand", "DEFEND_IRONCLAD") == checks._ids(
        final, "hand", "DEFEND_IRONCLAD"
    )


def test_turn_end_evidence_is_correctly_limited(cases: Record) -> None:
    case = cases["ordinary_turn"]
    observed = case["observed"]
    assert observed["energy"] == [3, 2, 3]
    assert observed["hand_counts"] == [5, 4, 5]
    assert observed["old_hand_in_discard"] and observed["new_hand_is_new_draw"]
    assert observed["blocks"] == [0, 5, 0]
    assert observed["enemy_announced_damage"] - observed["hp_lost_across_end_turn"] == 5
    assert "不能直接采样" in case["setup"]["scope"]
    assert cases["surplus_energy_reset"]["observed"]["energy"] == [3, 5, 3]


def test_keyword_interactions_and_reshuffle(cases: Record) -> None:
    assert (
        cases["ethereal_without_exhaust_played"]["observed"]["final"]["discard_pile"]
        == 1
    )
    assert cases["ethereal_played"]["observed"]["final"]["exhaust_pile"] == 1
    assert cases["ethereal_unplayed"]["observed"]["same_card_exhausted"]
    assert cases["innate_exhaust_unplayed"]["observed"]["boot_discard"] == 1
    assert cases["innate_exhaust_played"]["observed"]["boot_exhaust"] == 1
    assert (
        cases["expertise_retain_expires"]["observed"]["drawn_discarded_second_end"] == 2
    )
    assert cases["ethereal_over_temporary_retain"]["observed"]["drawn_exhausted"] == 2
    assert cases["ethereal_over_pyramid"]["observed"]["ordinary_cards_retained"] == 4
    result = cases["reshuffle_excludes_exhaust"]["observed"]
    assert result["discarded_defend_redrawn"] and result["discarded_skim_redrawn"]
    assert result["boot_stays_exhausted"]
    assert cases["only_exhaust_remains"]["observed"]["after"]["hand"] == 0


def test_potion_belt_native_defaults(cases: Record) -> None:
    assert [
        cases[f"potion_belt_a{a}"]["observed"]["potion_slots"] for a in (0, 3, 4, 10)
    ] == [3, 3, 2, 2]
    for a in (0, 3, 4, 10):
        assert "potion_slots" not in cases[f"potion_belt_a{a}"]["setup"]["scenario"]


def test_no_hidden_order_rng_or_restoration_in_delivery(report: Record) -> None:
    serialized = json.dumps(report, ensure_ascii=False)
    for forbidden in (
        "rng",
        "rng_counters",
        "shuffle_stream_counter",
        "true_draw_top",
        "pinned_top",
        "pinned_bottom",
    ):
        assert f'"{forbidden}"' not in serialized
    for case in report["cases"]:
        snapshots = [
            case["setup"]["initial"],
            *[step["after"] for step in case["steps"]],
        ]
        assert all("draw_pile" not in snapshot["cards"] for snapshot in snapshots)
    text = inspect.getsource(checks)
    tree = ast.parse(text)
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
    }
    assert not called & {
        "state_from_dict",
        "patch",
        "transplant_hidden",
        "sample_world",
        "arm_turn_start_resume",
        "arm_turn_start_resume_after_power",
        "open_injected_choice",
    }


@pytest.mark.parametrize("seed", [0, 19, -1, True, "20"])
def test_rejects_bad_seed_before_construction(seed: Any) -> None:
    with pytest.raises(ValueError, match="种子"):
        checks._run({"seed": seed, "game_version": "v0.111.0"}, [])


@pytest.mark.parametrize("version", [None, "v0.107.1", "v0.113.0"])
def test_requires_explicit_target_version(version: Any) -> None:
    with pytest.raises(ValueError, match="显式"):
        checks._run({"seed": 20, "game_version": version}, [])


def test_rejects_too_many_steps_before_construction() -> None:
    with pytest.raises(ValueError, match="8个动作"):
        checks._run({"seed": 20, "game_version": "v0.111.0"}, [{"op": "end_turn"}] * 9)
