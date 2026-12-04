"""四种夹具、五角色非基础机制、来源消融与四选项逐格复现。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from datagen.knowledge.combo import pairs


def _case(a: str, b: str):
    return next(
        c for c in pairs._catalog() if c["spec"]["a"] == a and c["spec"]["b"] == b
    )


def test_pool_contains_595_identities_and_1190_requests():
    pool = pairs.enumerate_pool()
    assert len(pool) == 1190
    assert len({p["id"] for p in pool}) == 595
    for id_ in {p["id"] for p in pool}:
        assert {p["requested_upgraded"] for p in pool if p["id"] == id_} == {
            False,
            True,
        }
    assert {
        "necrobinder",
        "regent",
        "colorless",
        "status",
        "token",
        "curse",
        "event",
        "quest",
    } <= {p["category"] for p in pool}


@pytest.mark.parametrize(
    ("kind", "card", "other", "component", "expected"),
    [
        ("card_status", "TWIN_STRIKE", "力量", "enemy_hp_loss", 4),
        ("card_status", "TWIN_STRIKE", "易伤", "enemy_hp_loss", 4),
        ("card_status", "DEFEND_IRONCLAD", "敏捷", "player_block", 2),
        ("card_relic", "TWIN_STRIKE", "VAJRA", "enemy_hp_loss", 2),
        ("card_card", "BASH", "TWIN_STRIKE", "enemy_hp_loss", 4),
        ("card_relic", "TWIN_STRIKE+1", "VAJRA", "enemy_hp_loss", 2),
    ],
)
def test_known_interactions(kind, card, other, component, expected):
    result = pairs.measure(pairs._spec(kind, card, other))
    assert result["status"] == "measured", result.get("error")
    cells = result["cells"]
    assert result["interaction"][component] == expected
    assert expected == (
        cells["AB"]["Y"].get(component, 0)
        - cells["A"]["Y"].get(component, 0)
        - cells["B"]["Y"].get(component, 0)
        + cells["0"]["Y"].get(component, 0)
    )


@pytest.mark.parametrize("card", ["CLAW", "CLAW+1"])
def test_two_independent_copies_and_target_only_measurement(card):
    result = pairs.measure(pairs._spec("card_card", card, card, character="Defect"))
    assert result["status"] == "measured"
    hand = result["cells"]["AB"]["constructor_cards"]["hand"]
    assert len(hand) == 2
    assert len({c["stable_idx"] for c in hand}) == 2
    assert result["interaction"]["enemy_hp_loss"] == (3 if card == "CLAW+1" else 2)
    assert result["cells"]["A"]["Y"]["focus_enemy_hp_loss"] == 0
    assert result["cells"]["AB"]["Y"]["focus_enemy_hp_loss"] == (
        7 if card == "CLAW+1" else 5
    )


def test_preparatory_energy_is_not_target_energy_cost():
    case = _case("CORRUPTION", "TRUE_GRIT")
    result = pairs.measure(case["spec"])
    assert result["status"] == "measured"
    assert result["cells"]["AB"]["Y"]["play_energy_spent"] == 3
    assert result["cells"]["AB"]["Y"]["focus_energy_spent"] == 0
    assert result["cells"]["B"]["Y"]["focus_energy_spent"] == 1
    assert result["interaction"]["focus_energy_spent"] == -1
    meta = pairs._metadata(result, case, "train")
    assert meta["source_count"] == 1
    assert meta["influence_sources"][0]["id"] == "CORRUPTION"


def test_relic_energy_pair_is_nonlinear_after_retention():
    case = _case("ICE_CREAM", "LANTERN")
    actual = pairs.measure(case["spec"])
    assert actual["status"] == "measured"
    assert {k: c["Y"]["player_energy"] for k, c in actual["cells"].items()} == {
        "0": 3,
        "A": 7,
        "B": 3,
        "AB": 9,
    }
    assert actual["interaction"]["player_energy"] == 2
    meta = pairs._metadata(actual, case, "exam")
    assert meta["source_count"] == 2
    assert {s["id"] for s in meta["influence_sources"]} == {"ICE_CREAM", "LANTERN"}


def test_wasted_source_does_not_inflate_source_count():
    case = _case("ANCHOR", "ODDLY_SMOOTH_STONE")
    actual = pairs.measure(case["spec"])
    assert {k: c["Y"]["player_hp_loss"] for k, c in actual["cells"].items()} == {
        "0": 4,
        "A": 0,
        "B": 3,
        "AB": 0,
    }
    assert actual["interaction"]["player_hp_loss"] == 1
    meta = pairs._metadata(actual, case, "exam")
    assert meta["negative_or_waste"] is True
    assert meta["source_count"] == 1
    assert meta["active_relic_ids"] == ["ANCHOR"]
    assert meta["relic_ids"] == ["ANCHOR", "ODDLY_SMOOTH_STONE"]
    assert all(s["delta"] for s in meta["influence_sources"])


def test_metadata_does_not_mutate_shared_probe():
    case = _case("ANCHOR", "ODDLY_SMOOTH_STONE")
    spec = {**case["spec"], "b": "MUMMIFIED_HAND"}
    before = copy.deepcopy(spec)
    observed = pairs.measure(spec)
    assert observed["status"] == "measured"
    pairs._metadata(observed, case, "exam")
    assert spec == before


def test_real_drawn_instances_and_hand_cap():
    case = _case("COOLHEADED", "FIDDLE")
    actual = pairs.measure(case["spec"])
    assert actual["cells"]["A"]["Y"]["focus_known_drawn"] == 1
    assert actual["cells"]["A"]["Y"]["draw_count"] == 5
    assert actual["cells"]["AB"]["Y"]["focus_known_drawn"] == 0
    assert actual["cells"]["AB"]["Y"]["draw_count"] == 6
    capped = pairs.measure(
        pairs._spec(
            "card_relic",
            "BACKFLIP",
            "FIDDLE",
            character="Silent",
            hand=["BACKFLIP"] + ["WOUND"] * 9,
            draw=["WOUND"] * 6,
        )
    )
    assert capped["cells"]["A"]["opening"]["hand_count"] == 10
    assert capped["cells"]["A"]["Y"]["focus_known_drawn"] == 1
    assert capped["cells"]["A"]["Y"]["hand_count"] == 10
    assert capped["cells"]["AB"]["Y"]["focus_known_drawn"] == 0
    for cell in capped["cells"].values():
        for action in cell["action_audit"]:
            assert action["hand_before"] <= 10
            assert action["hand_after"] <= 10
    crash = pairs.measure(_case("CRASH_LANDING+1", "易伤")["spec"])
    assert crash["cells"]["AB"]["Y"]["hand_count"] == 10


def test_versioned_constructor_and_complete_card_fields(monkeypatch):
    build, restore = pairs.ENGINE.build_scenario_state, pairs.ENGINE.state_from_dict
    generated = []

    def fields(deck):
        return Counter(
            json.dumps(c, sort_keys=True) for pile in deck.values() for c in pile
        )

    def checked_build(**kwargs):
        assert kwargs["game_version"] == "v0.111.0"
        cs = build(**kwargs)
        generated.append(copy.deepcopy(pairs.ENGINE.state_to_dict(cs)["deck"]))
        return cs

    def checked_restore(wire):
        assert wire["game_version"] == "v0.111.0"
        assert any(fields(wire["deck"]) == fields(deck) for deck in generated)
        for cards in wire["deck"].values():
            for card in cards:
                assert {
                    "base_damage",
                    "base_block",
                    "base_cost",
                    "cost_override",
                    "upgraded",
                    "id",
                } <= card.keys()
        return restore(wire)

    monkeypatch.setattr(pairs.ENGINE, "build_scenario_state", checked_build)
    monkeypatch.setattr(pairs.ENGINE, "state_from_dict", checked_restore)
    actual = pairs.measure(_case("COOLHEADED", "FIDDLE")["spec"], 859901)
    assert actual["status"] == "measured", actual.get("error")
    assert len(generated) == 5


def test_invalid_upgrade_and_zero_interaction_are_not_success_or_negative():
    invalid = pairs.measure(pairs._spec("card_relic", "WOUND+1", "VAJRA"))
    assert invalid["status"] == "illegal_or_unsupported"
    assert invalid["unmeasurable_reason"] == "不可升级请求"
    assert "interaction" not in invalid
    assert pairs._summary([invalid])["zero_vectors"] == 0
    valid = pairs.measure(pairs._spec("card_relic", "SHIV+1", "VAJRA"))
    assert valid["cells"]["AB"]["constructor_cards"]["hand"][0]["upgraded"] is True
    case = _case("FOOTWORK", "SPIKED_GAUNTLETS")
    independent = pairs.measure({**case["spec"], "b": "ANCHOR"})
    meta = pairs._metadata(independent, case, "train")
    assert not independent["nonzero"]
    assert meta["negative_or_waste"] is False
    assert meta["negative_reason"] is None
    assert meta["source_count"] == 0


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    path = tmp_path_factory.mktemp("combo_pairs")
    return path, pairs.generate(path)


def _rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_sample_and_full_denominators_include_repeat_forms_and_all_states(generated):
    output, stats = generated
    full = stats["full_estimate"]
    assert (
        full["cards"] == 595 and full["card_forms"] == 1190 and full["ascension"] == 0
    )
    assert full["by_kind_attempts"] == {
        "card_relic": 1190 * 298,
        "card_status": 1190 * len(pairs.STATUS),
        "card_card": 1190**2,
        "relic_relic": 298 * 297 // 2 * 3,
    }
    assert full["total_attempts"] == 1911809
    assert stats["attempted"] < 2000
    assert stats["attempted"] == stats["screened"] + stats["illegal_or_unsupported"]
    assert stats["hits"] + stats["zero_vectors"] == stats["eligible"]
    assert stats["screening_wall_seconds"] > 0
    screen = json.loads((output / "pairs_screen.json").read_text())
    assert len(screen["pool"]) == 1190
    assert len(screen["results"]) == stats["attempted"]
    ref = stats["legacy_round2_comparison"]
    reference_count = stats["denominators"]["round2_replayed_reference_fixtures"]
    assert reference_count in {0, 93}
    assert (
        ref["reference_hits_reproduced"]
        == ref["reference_fixtures_remeasured"]
        == reference_count
    )
    assert ref["new_hit_fixtures"] > 0
    assert ref["new_canonical_pairs"] > 0
    assert any(e["a"] == "CORRUPTION" for e in ref["new_pair_examples"])
    previous = stats["previous_preview_comparison"]
    assert previous["reference_fixtures"] in {0, 150}
    assert previous["reference_hits_reproduced"] == previous["reference_fixtures"]
    assert (
        stats["hits"]
        == previous["reference_hits_reproduced"] + previous["new_hit_fixtures"]
    )


def test_role_kind_and_nonbasic_card_diversity(generated):
    output, stats = generated
    assert stats["question_counts"] == {
        "pairs_train": 20,
        "identify_train": 20,
        "pairs_exam": 10,
        "identify_exam": 10,
    }
    for layer in (1, 4):
        records = [
            r
            for stem in stats["question_counts"]
            for r in _rows(output / f"{stem}.jsonl")
            if r["layer"] == layer
        ]
        assert len(records) == 30
        for role in pairs.CHARACTERS.values():
            groups = {
                pairs._group_key(r["metadata"]["fixture"])
                for r in records
                if r["metadata"]["character"] == role
            }
            assert len(groups) >= 4
        kinds = Counter(r["metadata"]["fixture"]["kind"] for r in records)
        assert all(kinds[k] >= 4 for k in ("card_card", "card_status", "relic_relic"))
        cards = {c for r in records for c in r["metadata"]["card_ids"]}
        active_relics = {c for r in records for c in r["metadata"]["active_relic_ids"]}
        assert len(cards) >= 20 and len(active_relics) >= 10
        assert not cards & {"ACCURACY", "CAPACITOR"}
        assert {c for c in cards if c.startswith(("STRIKE_", "DEFEND_"))} == {
            "DEFEND_SILENT"
        }
        assert set(stats["layer_coverage"][str(layer)]["card_pool_roles"]) == {
            r["character"] for r in pairs._db("cards")
        }
        assert set(stats["layer_coverage"][str(layer)]["rarities_present"]) == {
            r["rarity"] for r in pairs._db("cards")
        }
        assert "VAJRA" not in active_relics
        assert "ODDLY_SMOOTH_STONE" not in active_relics
        assert stats["layer_coverage"][str(layer)]["distinct_card_count"] == len(cards)
        assert stats["layer_coverage"][str(layer)]["effective_relic_count"] == len(
            active_relics
        )
        assert sum(r["metadata"]["source_count"] >= 2 for r in records) >= 2


def test_schema_six_topics_negative_quota_and_natural_language(generated):
    output, stats = generated
    questions = {"train": set(), "exam": set()}
    for stem, count in stats["question_counts"].items():
        records = _rows(output / f"{stem}.jsonl")
        assert len(records) == count
        assert {r["metadata"]["interaction_type"] for r in records} == set(pairs.TOPICS)
        assert sum(r["metadata"]["negative_or_waste"] for r in records) * 4 >= count
        for row in records:
            assert set(row) == {
                "id",
                "layer",
                "split",
                "messages",
                "question",
                "answer",
                "answer_text",
                "metadata",
            }
            meta = row["metadata"]
            assert meta["preview_only"] is True
            assert meta["game_version"] == "v0.111.0"
            assert meta["character"] == meta["fixture"]["character"]
            assert all("+" not in c for c in meta["card_ids"])
            assert set(meta["card_pool_roles"]) == set(meta["card_ids"])
            assert set(meta["card_pool_roles"].values()) <= {
                meta["character"].lower(),
                "colorless",
                "event",
                "curse",
                "status",
                "token",
                "quest",
            }
            assert "目标牌未升级" not in row["question"]
            assert "升级后的" not in row["question"] + row["answer_text"]
            assert not re.search(
                r"[＋+]\s*(?:活力|敏捷|力量)?\s*0(?!\d)|[×*]\s*1(?![\d.])",
                row["answer_text"],
            )
            assert meta["split_seed"] > 19
            assert "敌人生命充足且没有格挡" in row["question"]
            assert (
                "比较值" not in row["answer_text"]
                and "变化为" not in row["answer_text"]
            )
            if row["layer"] == 1:
                assert "比没有" in row["question"]
                assert "没有" in row["answer_text"] and "时是" in row["answer_text"]
            if "known_drawn" in meta["asked_component"] and row["layer"] == 1:
                assert "这张牌实际抽到几张牌" in row["question"]
            questions[row["split"]].add(row["question"])
            if row["split"] == "exam":
                assert (
                    row["messages"][0]["content"]
                    == pairs.SYSTEM + "只输出题目要求的JSON。"
                )
                assert row["messages"][-1]["content"] == json.dumps(
                    row["answer"], ensure_ascii=False
                )
                assert "输出JSON" in row["question"]
            else:
                assert row["messages"][0]["content"] == pairs.SYSTEM
                assert row["messages"][-1]["content"] == row["answer_text"]
                assert "输出JSON" not in row["question"]
    assert not questions["train"] & questions["exam"]


def test_every_question_sources_and_four_zero_options_replay(generated):
    output, stats = generated
    screen = json.loads((output / "pairs_screen.json").read_text())["results"]
    lookup = {pairs._spec_key(r["spec"]): r for r in screen}
    for stem in stats["question_counts"]:
        for row in _rows(output / f"{stem}.jsonl"):
            meta = row["metadata"]
            observed = pairs.measure(meta["fixture"], meta["split_seed"])
            assert observed["status"] == "measured", (row["id"], observed.get("error"))
            assert observed["cells"] == meta["four_cells"]
            assert observed["interaction"] == meta["interaction"]
            component = meta["asked_component"]
            benefit = observed["interaction"][component] * pairs._direction(component)
            assert meta["negative_or_waste"] == (benefit < 0)
            if benefit < 0:
                assert meta["negative_reason"]
                evidence = meta["negative_evidence"]
                assert evidence["raw_interaction"] == observed["interaction"][component]
                assert evidence["benefit_interaction"] == benefit < 0
                assert evidence["four_cells"] == {
                    k: observed["cells"][k]["Y"].get(component, 0)
                    for k in ("0", "A", "B", "AB")
                }
            else:
                assert meta["negative_reason"] is None
            assert meta["source_count"] == len(meta["influence_sources"])
            for source in meta["influence_sources"]:
                ab = observed["cells"]["AB"]["Y"].get(component, 0)
                baseline = observed["cells"][source["without_cell"]]["Y"].get(
                    component, 0
                )
                assert source["delta"] == ab - baseline != 0
                assert source["value_with"] == ab
                assert source["value_without"] == baseline
            if row["layer"] == 1:
                y = observed["cells"]["AB"]["Y"].get(component, 0)
                baseline = observed["cells"][meta["comparison_cell"]]["Y"].get(
                    component, 0
                )
                assert row["answer"] == {"结果": y, "变化": y - baseline}
            else:
                assert len(meta["options"]) == 4
                assert {o["label"] for o in meta["options"]} == set("甲乙丙丁")
                matching, fixtures = [], []
                field = "a" if meta["fixture"]["kind"] == "card_card" else "b"
                for option in meta["options"]:
                    replay = pairs.measure(option["fixture"], option["split_seed"])
                    assert replay["cells"] == option["four_cells"]
                    assert replay["interaction"] == option["interaction"]
                    if replay["nonzero"]:
                        matching.append(option["label"])
                    else:
                        assert not lookup[pairs._spec_key(option["fixture"])]["nonzero"]
                    fixtures.append(
                        {k: v for k, v in option["fixture"].items() if k != field}
                    )
                assert matching == [row["answer"]["选项"]]
                assert all(f == fixtures[0] for f in fixtures)


def test_inert_quest_is_observed_not_forced_or_failed_as_zero():
    case = _case("BYRDONIS_EGG", "CLASH")
    result = pairs.measure(case["spec"])
    assert result["status"] == "measured"
    assert result["cells"]["B"]["Y"]["focus_playable"] == 1
    assert result["cells"]["AB"]["Y"]["focus_playable"] == 0
    assert result["interaction"]["focus_playable"] == -1
    assert all(not c["actions"] for c in result["cells"].values())
    query = result["cells"]["AB"]["legality_observations"]
    assert query == [
        {
            "card": "CLASH",
            "legal_play_actions": [],
            "playable": False,
            "executed": False,
        }
    ]
    meta = pairs._metadata(result, case, "train")
    assert meta["card_ids"] == ["BYRDONIS_EGG", "CLASH"]
    assert meta["negative_or_waste"] is True
    assert meta["measurement_mode"] == "legal_actions合法性查询"
    assert meta["object_evidence"][0]["forced_play"] is False
    explanation = pairs._explanation(case, result)
    assert "因此不能合法打出。" in explanation
    assert "未尝试" not in explanation
    for spec in pairs._option_specs(case):
        if spec["a"] != "BYRDONIS_EGG":
            other = pairs.measure(spec)
            assert other["status"] == "measured"
            assert not other["nonzero"]


def test_discarded_objects_contribute_rarities_not_unrelated_inventory():
    case = _case("CALCULATED_GAMBLE+1", "TOUGH_BANDAGES")
    actual = pairs.measure(case["spec"])
    assert actual["status"] == "measured"
    assert actual["interaction"]["focus_block_gain"] == 9
    meta = pairs._metadata(actual, case, "train")
    objects = {e["card_id"] for e in meta["object_evidence"]}
    assert objects == {"DOUBT", "SOOT", "DEFEND_SILENT"}
    assert objects <= set(meta["card_ids"])
    assert set(meta["card_rarities"].values()) == {
        "Uncommon",
        "Curse",
        "Status",
        "Basic",
    }
    assert "WOUND" not in meta["card_ids"]
    assert pairs._name("CALCULATED_GAMBLE+1", pairs._names()).endswith("+")
    assert "升级" not in pairs._name("CALCULATED_GAMBLE+1", pairs._names())


def test_sloth_alias_is_native_inert_and_legally_discardable():
    assert pairs._card_id("SLOTH") == "SLOTH_STATUS"
    assert pairs._card_id("SLOTH+1") == "SLOTH_STATUS+1"
    assert pairs._canonical("SLOTH_STATUS") == "SLOTH"
    cs = pairs._build(["SURVIVOR", "SLOTH"], [], "Ironclad", 858001)
    wire = pairs._checked_wire(cs)
    sloth = next(c for c in wire["deck"]["hand"] if c["id"] == "SLOTH_STATUS")
    assert pairs._matches(sloth, "SLOTH")
    assert not sloth["upgraded"]
    assert "unplayable" in sloth["flags"]
    actions = []
    pairs._play(cs, "SURVIVOR", actions)
    after = pairs._checked_wire(cs)
    assert any(c["id"] == "SLOTH_STATUS" for c in after["deck"]["discard_pile"])
    assert all(
        a["action"] != "play" or a["card_index"] != wire["deck"]["hand"].index(sloth)
        for a in actions
    )
    assert pairs._name("SLOTH_STATUS", pairs._names()) == pairs._names()["SLOTH"]
    with pytest.raises(ValueError, match="不可升级请求：SLOTH"):
        pairs._build(["SLOTH+1"], [], "Ironclad", 858001)


def test_availability_partitions_all_595_and_is_separate_from_sampling(generated):
    _, stats = generated
    audit = stats["availability"]
    all_ids = {r["id"] for r in pairs._db("cards")}
    usable = set(audit["usable_card_ids"])
    unavailable = set(audit["unavailable_reasons"])
    assert usable | unavailable == all_ids
    assert not usable & unavailable
    assert set(audit["roles"]) == usable == set(audit["evidence"])
    assert set(audit["roles"].values()) <= {"playable", "inert"}
    assert len(usable) > stats["denominators"]["attempted_card_identities"]
    assert not audit["unavailable_reasons"]
    assert len(usable) == 595
    assert audit["roles"]["SLOTH"] == "inert"
    assert audit["roles"]["MIDNIGHT"] == "playable"
    for card in ("BYRDONIS_EGG", "DOUBT", "SOOT", "LANTERN_KEY", "SLOTH"):
        assert audit["roles"][card] == "inert"
        witness = audit["evidence"][card]
        assert witness["mode"] == "native_legal_discard"
        assert pairs._canonical(witness["native_card"]["id"]) == card
        assert witness["actions"][0]["action"] == "play"
        assert witness["discard_verified"] is True
        assert pairs._canonical(witness["discarded_card"]["id"]) == card
    for card in usable:
        witness = audit["evidence"][card]
        assert witness["native_card"]
        if audit["roles"][card] == "playable":
            assert witness["actions"][0]["action"] == "play"
    assert audit["audit_stats"]["identities"] == 595
    assert audit["audit_stats"]["audit_wall_seconds"] > 0
