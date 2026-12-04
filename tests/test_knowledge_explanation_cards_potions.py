"""撰写侧验收：结构、源码定位、实际执行及机制边界；不充当独立复核。"""

from __future__ import annotations

import json
import re
from collections import Counter

import pytest

import datagen.knowledge.check_cards_potions as checker
from datagen.knowledge import applications as app
from datagen.knowledge import facts

CHECK_IDS = {
    "memento_discard_events",
    "memento_turn_reset",
    "precise_other_cards",
    "precise_signed_before_strength",
    "reave_random_draw_position",
    "reave_soul_upgrade",
    "anger_copy_upgrade",
    "echo_stacks_widen_window",
    "echo_no_self_retroactive",
    "flex_reverts_only_temporary",
    "fire_respects_block",
    "fire_ignores_strength",
    "dexterity_adds_to_existing",
    "strength_adds_to_existing",
    "block_ignores_dexterity_frail",
}


@pytest.fixture(scope="module")
def records():
    path = (
        facts.ROOT
        / "data/knowledge/v0/preview/explanation_drafts/explanation_cards_potions.json"
    )
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def checks():
    return checker.run_checks()


def _trace(case):
    """从记录独立重建夹具并重放；不调用检查模块的结算／手牌辅助函数。"""
    assert case["game_version"] == "v0.111.0"
    cs = facts._scenario(**case["scenario"])
    steps = []
    for event in case["events"]:
        before = facts._serialize(cs)
        if event["operation"] == "setup":
            cs = app._override(cs, event["values"])
        elif event["operation"] == "setup_hand":
            wire = facts._serialize(cs)
            hand, draw = wire["deck"]["hand"], wire["deck"]["draw_pile"]
            if event["all_cards"]:
                hand.extend(draw)
                draw.clear()
            elif not any(c["id"] == event["card"] for c in hand):
                index = next(i for i, c in enumerate(draw) if c["id"] == event["card"])
                hand[0], draw[index] = draw[index], hand[0]
            cs = app.ENGINE.state_from_dict(wire)
        else:
            assert event["operation"] == "action"
            assert event["action"] in cs.legal_actions()
            cs.apply(event["action"])
        assert cs.game_version == "v0.111.0"
        steps.append({"before": before, "after": facts._serialize(cs), "event": event})
    assert steps
    return steps


@pytest.fixture(scope="module")
def traces(checks):
    return {
        key: [_trace(case) for case in value["fixture"]["cases"]]
        for key, value in checks.items()
    }


def _last(trace):
    return trace[-1]["after"]


def _power(wire, name):
    return {p["name"]: p["amount"] for p in wire["player"]["powers"]}.get(name, 0)


def _hits(trace, card_id):
    hits = []
    for step in trace:
        action = step["event"].get("action", {})
        if action.get("action") != "play":
            continue
        card = step["before"]["deck"]["hand"][action["card_index"]]
        if card["id"] == card_id:
            hits.append(
                step["before"]["encounter"][0]["hp"]
                - step["after"]["encounter"][0]["hp"]
            )
    return hits


def test_only_requested_ten_entities(records):
    expected = {
        entity
        for category in ("cards", "potions")
        for entity in facts.SAMPLE_IDS[category]
    }
    assert len(records) == 10
    assert {r["entity_id"] for r in records} == expected
    assert Counter(r["category"] for r in records) == {"cards": 5, "potions": 5}
    for category in ("cards", "potions"):
        rows = json.loads((facts.ROOT / f"gamedb/v0.111.0/{category}.json").read_text())
        names = {r["id"]: r["name"]["zhs"] for r in rows}
        for record in records:
            if record["category"] == category:
                assert record["title"] == names[record["entity_id"]]


def test_claim_schema_chinese_and_exact_engine_mapping(records, checks):
    ids, linked_checks = [], []
    for record in records:
        assert set(record) == {"entity_id", "category", "title", "summary", "claims"}
        assert record["summary"].endswith("。")
        assert len(record["summary"].split("。")) == 2
        assert 1 <= len(record["claims"]) <= 3
        bodies = [record["summary"], record["title"]]
        for claim in record["claims"]:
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
            assert claim["engine_check"] in checks
            assert claim["engine_check_reason"] is None
            linked_checks.append(claim["engine_check"])
            assert 1 <= len(claim["train_qa"]) <= 2
            assert claim["text"].endswith("。")
            bodies.append(claim["text"])
            for qa in claim["train_qa"]:
                assert set(qa) == {"question", "answer"}
                assert qa["question"].endswith("？") and qa["answer"].endswith("。")
                assert qa["question"] != claim["exam"]["question"]
                bodies.extend(qa.values())
            exam = claim["exam"]
            assert set(exam) == {"question", "choices", "answer"}
            assert set(exam["choices"]) == set("ABCD")
            assert exam["answer"] in exam["choices"]
            assert len(set(exam["choices"].values())) == 4
            assert exam["question"].endswith("？")
            bodies.append(exam["question"])
            for choice in exam["choices"].values():
                assert choice.endswith("。")
                assert record["title"] not in choice
                bodies.append(choice)
        assert not re.search(r"[A-Za-z_]", "".join(bodies))
        assert all("不是" not in body and "免责" not in body for body in bodies)
    assert len(ids) == len(set(ids)) == 15
    assert set(linked_checks) == set(checks) == CHECK_IDS
    assert len(linked_checks) == len(set(linked_checks))
    json.dumps(records, ensure_ascii=False, allow_nan=False)


def test_every_evidence_quote_is_exact_production_rust(records):
    for record in records:
        for claim in record["claims"]:
            assert claim["evidence"]
            for evidence in claim["evidence"]:
                assert set(evidence) == {"path", "start_line", "end_line", "quote"}
                path = evidence["path"]
                assert path.startswith("third_party/spire-mentor/sts2-rs/crates/")
                assert path.endswith(".rs") and ".." not in path.split("/")
                raw = (facts.ROOT / path).read_text()
                lines = raw.splitlines()
                start, end = evidence["start_line"], evidence["end_line"]
                assert 1 <= start <= end <= len(lines)
                assert evidence["quote"] in "\n".join(lines[start - 1 : end])
                assert "//" not in evidence["quote"] and "/*" not in evidence["quote"]
                assert not any(
                    line.lstrip().startswith(("//", "/*", "*"))
                    for line in evidence["quote"].splitlines()
                )
                test_module = re.search(r"#\[cfg\(test\)\]\s*mod tests\s*\{", raw)
                if test_module is not None:
                    assert end <= raw[: test_module.start()].count("\n")
                # 铭记死亡只引用v0.111实际到达的末尾分支，不纳入v0.113的自动选敌逻辑。
                if path.endswith("cards/silent/memento_mori.rs"):
                    active_start = (
                        raw[: raw.index("    let extra: i32")].count("\n") + 1
                    )
                    assert start >= active_start
                    assert "V0_113_0" not in evidence["quote"]


@pytest.mark.parametrize("check_id", sorted(CHECK_IDS))
def test_each_executable_claim_passes_real_engine(checks, traces, check_id):
    result = checks[check_id]
    assert set(result) == {"passed", "observed", "expected", "game_version", "fixture"}
    assert result["passed"] is True
    assert result["observed"] == result["expected"]
    assert result["game_version"] == "v0.111.0"
    assert result["fixture"]["engine_build"]
    assert traces[check_id]
    assert all(
        any(s["event"]["operation"] == "action" for s in trace)
        for trace in traces[check_id]
    )
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_discard_play_and_exhaust_are_distinct(traces):
    modes = traces["memento_discard_events"]
    assert [_hits(t, "MEMENTO_MORI") for t in modes] == [[9], [9], [9], [13]]
    assert len(_last(modes[2])["deck"]["exhaust_pile"]) == 1
    assert _last(modes[2])["deck"]["exhaust_pile"][0]["id"] == "ANGER"
    assert _hits(modes[1], "ANGER") == [6]
    assert any(s["event"].get("action", {}).get("action") == "choose" for s in modes[3])


def test_discard_scaling_resets_for_both_upgrades(traces):
    for trace, base in zip(traces["memento_turn_reset"], (9, 11), strict=True):
        assert any(
            s["event"].get("action", {}).get("action") == "end_turn" for s in trace
        )
        assert _hits(trace, "MEMENTO_MORI") == [base]


def test_precise_counts_itself_zero_and_all_other_types(traces):
    assert [_hits(t, "PRECISE_CUT") for t in traces["precise_other_cards"]] == [
        [13],
        [11],
        [11],
        [11],
    ]
    assert [
        _hits(t, "PRECISE_CUT") for t in traces["precise_signed_before_strength"]
    ] == [[0], [0], [2]]
    for trace in traces["precise_signed_before_strength"]:
        before_play = trace[-1]["before"]
        assert len(before_play["deck"]["hand"]) == 9
        assert len(before_play["deck"]["draw_pile"]) == 0


def test_reave_random_insertion_and_upgrade_flags(traces):
    positions = []
    for trace in traces["reave_random_draw_position"]:
        wire = _last(trace)
        assert wire["encounter"][0]["hp"] > 0
        for pile, cards in wire["deck"].items():
            souls = [i for i, c in enumerate(cards) if c["id"] == "SOUL"]
            if pile == "draw_pile":
                assert len(souls) == 1 and len(cards) == 6
                positions.extend(souls)
            else:
                assert not souls
    assert len(set(positions)) > 1
    for trace, upgraded in zip(
        traces["reave_soul_upgrade"], (False, True), strict=True
    ):
        souls = [c for c in _last(trace)["deck"]["draw_pile"] if c["id"] == "SOUL"]
        assert len(souls) == 1 and souls[0]["upgraded"] is upgraded


def test_anger_copy_is_a_distinct_card_preserving_upgrade(traces):
    for trace, upgraded in zip(
        traces["anger_copy_upgrade"], (False, True), strict=True
    ):
        cards = _last(trace)["deck"]["discard_pile"]
        assert len(cards) == 2 and all(c["id"] == "ANGER" for c in cards)
        assert len({c["stable_idx"] for c in cards}) == 2
        assert all(c["upgraded"] is upgraded for c in cards)


def test_echo_window_not_repetition_count_and_no_retroactive_self(traces):
    trace = traces["echo_stacks_widen_window"][0]
    assert _hits(trace, "ANGER") == [12, 12, 6, 12]
    for step in trace:
        if step["event"]["operation"] == "action":
            for state in (step["before"], step["after"]):
                assert _power(state, "ECHO_FORM") == 2
                assert state["player"]["hp"] > 0
                assert state["encounter"][0]["hp"] > 0
    fresh = traces["echo_no_self_retroactive"][0]
    assert _hits(fresh, "ANGER") == [6, 12]
    assert _power(_last(fresh), "ECHO_FORM") == 1


def test_revised_claims_and_derived_questions_keep_necessary_conditions(records):
    claims = {c["id"]: c for record in records for c in record["claims"]}
    echo = claims["echo_stacks_widen_window"]
    assert "层数保持不变" in echo["text"]
    for body in [
        echo["text"],
        echo["exam"]["question"],
        *(qa["question"] for qa in echo["train_qa"]),
    ]:
        assert "没有其他重放来源" in body
        assert "战斗在出牌及重放期间持续" in body
    for question in [
        echo["exam"]["question"],
        *(qa["question"] for qa in echo["train_qa"]),
    ]:
        assert "前三张牌都不改变回响层数" in question
    assert any(
        e["quote"] == "        if !multi_play_stops_v0111(state) {"
        for e in echo["evidence"]
    )
    flex = claims["flex_reverts_only_temporary"]
    assert "自身提供的临时量" in flex["text"]
    for body in [flex["text"], *(qa["answer"] for qa in flex["train_qa"])]:
        assert "不会直接清空总力量" in body
        assert "保留" not in body and "另行获得" not in body
    reave = claims["reave_random_draw_position"]
    for question in [
        reave["exam"]["question"],
        *(qa["question"] for qa in reave["train_qa"]),
    ]:
        assert "剥夺结算后战斗仍继续" in question


def test_echo_first_card_can_change_layers_so_example_excludes_it():
    f = app._Fixture(character="Defect", deck=["ECHO_FORM_CARD", "ANGER", "ANGER"])
    f.patch(player_powers={"ECHO_FORM": 2}, enemy_hp=500, enemy_max_hp=500)
    f.play("ECHO_FORM_CARD")
    assert _power(facts._serialize(f.cs), "ECHO_FORM") == 4
    f.play("ANGER")
    f.play("ANGER")
    trace = _trace(
        {"game_version": "v0.111.0", "scenario": f.scenario, "events": f.events}
    )
    assert _hits(trace, "ANGER") == [12, 12]


@pytest.mark.parametrize("case_index,plays,enemy_hp", [(1, 2, 488), (2, 1, 0)])
def test_echo_lethal_boundary_counts_actual_plays_and_damage_events(
    checks, case_index, plays, enemy_hp
):
    case = checks["echo_stacks_widen_window"]["fixture"]["cases"][case_index]
    app.ENGINE.set_damage_trace(True)
    try:
        trace = _trace(case)
        rows = app.ENGINE.take_damage_trace()
        dropped = app.ENGINE.damage_trace_dropped()
    finally:
        app.ENGINE.set_damage_trace(False)
    assert dropped == case["damage_trace_dropped"] == 0
    assert rows == case["damage_trace"]
    assert len(rows) == plays
    assert all(row["source"] == "card:Anger" and row["hp_loss"] == 6 for row in rows)
    wire = _last(trace)
    assert wire["player"]["cards_played_this_turn"][0] == plays
    assert wire["encounter"][0]["hp"] == enemy_hp
    assert (wire["phase"] == "Victory") is (enemy_hp == 0)
    assert _power(wire, "ECHO_FORM") == 2


def test_flex_subtracts_amount_instead_of_restoring_old_total(traces):
    for trace in traces["flex_reverts_only_temporary"][:2]:
        assert _power(_last(trace), "STRENGTH") == 3 + 2
        assert _power(_last(trace), "FLEX_POTION") == 0
        assert _power(trace[-1]["before"], "STRENGTH") in (3 + 5 + 2, 3 + 10 + 2)


def test_reptile_trinket_temporary_strength_expires_separately(checks, traces):
    cases = checks["flex_reverts_only_temporary"]["fixture"]["cases"][2:]
    replayed = traces["flex_reverts_only_temporary"][2:]
    assert len(cases) == len(replayed) == 2
    losses = []
    for case, trace, potion, strength, flex in zip(
        cases, replayed, ("FIRE_POTION", "FLEX_POTION"), (6, 11), (0, 5), strict=True
    ):
        assert case["scenario"]["relics"] == ["REPTILE_TRINKET"]
        assert case["scenario"]["potions"] == [potion]
        before, after = trace[-1]["before"], _last(trace)
        assert _power(before, "STRENGTH") == strength
        assert _power(before, "REPTILE_TRINKET") == 3
        assert _power(before, "FLEX_POTION") == flex
        assert _power(after, "STRENGTH") == 3
        assert _power(after, "REPTILE_TRINKET") == 0
        assert _power(after, "FLEX_POTION") == 0
        losses.append(_power(before, "STRENGTH") - _power(after, "STRENGTH"))
    assert losses == [3, 8]
    assert losses[1] - losses[0] == 5


def test_fire_block_threshold_and_strength_independence(traces):
    for trace, hp_loss, block in zip(
        traces["fire_respects_block"], (14, 0), (0, 5), strict=True
    ):
        wire = _last(trace)
        assert 500 - wire["encounter"][0]["hp"] == hp_loss
        assert wire["encounter"][0]["block"] == block
    for trace in traces["fire_ignores_strength"]:
        assert 500 - _last(trace)["encounter"][0]["hp"] == 20


@pytest.mark.parametrize(
    "check_id,power",
    [
        ("dexterity_adds_to_existing", "DEXTERITY"),
        ("strength_adds_to_existing", "STRENGTH"),
    ],
)
def test_attribute_potions_add_even_to_negative_values(traces, check_id, power):
    assert [_power(_last(t), power) for t in traces[check_id]] == [0, 2, 6]
    assert [_power(t[-1]["before"], power) for t in traces[check_id]] == [-2, 0, 4]


def test_block_ignores_positive_negative_dexterity_and_frail(traces):
    cases = traces["block_ignores_dexterity_frail"]
    assert [
        (_power(t[-1]["before"], "DEXTERITY"), _power(t[-1]["before"], "FRAIL"))
        for t in cases
    ] == [(5, 0), (-3, 0), (0, 1), (5, 1)]
    assert [_last(t)["player"]["block"] for t in cases] == [16] * 4
    assert all(t[-1]["before"]["player"]["block"] == 4 for t in cases)


def test_every_fresh_fixture_requests_explicit_version(monkeypatch):
    calls = []
    original = app.ENGINE.build_scenario_state

    def checked(**kwargs):
        calls.append(kwargs["game_version"])
        return original(**kwargs)

    monkeypatch.setattr(app.ENGINE, "build_scenario_state", checked)
    result = checker.run_checks()
    fixture_count = sum(len(v["fixture"]["cases"]) for v in result.values())
    assert fixture_count == len(calls) == 47
    assert set(calls) == {"v0.111.0"}


def test_passed_is_computed_from_actual_measurement(monkeypatch):
    monkeypatch.setattr(checker, "_damage", lambda *_: 0)
    result = checker.run_checks()
    assert result["precise_other_cards"]["passed"] is False
    assert result["memento_discard_events"]["passed"] is False
    assert result["echo_stacks_widen_window"]["passed"] is False
