"""五角色、1190请求审计、NOSL整回合穷举、真实hit算式与来源反事实。"""

from __future__ import annotations

import itertools
import json
import re
from collections import Counter, deque
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.combo import turn_cases, turn_explain, turn_support, turns

Record = dict[str, Any]
Generated = tuple[Path, Record, list[Record]]
IDS = [
    f"combo_turns_{split}_{i:03d}"
    for split, n in (("train", 15), ("exam", 10))
    for i in range(1, n + 1)
]


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    directory = tmp_path_factory.mktemp("turns_five_characters")
    stats = turns.generate(directory)
    rows = [
        json.loads(line)
        for split in ("train", "exam")
        for line in (directory / f"turns_{split}.jsonl").read_text().splitlines()
    ]
    return directory, stats, rows


def _restore(metadata: Record) -> Any:
    return turns._case_state(metadata["case_spec"], metadata["split_seed"])[0]


def _bfs(state: Any, minimum: int) -> tuple[list[Record], int]:
    initial_hp = sum(e["hp"] for e in turns.ENGINE.state_to_dict(state)["encounter"])
    queue: deque[tuple[Any, list[Record]]] = deque([(state.clone(), [])])
    finished: list[Record] = []
    nodes = 0
    while queue:
        current, actions = queue.popleft()
        nodes += 1
        wire = turns.ENGINE.state_to_dict(current)
        assert len(wire["deck"]["hand"]) <= 10
        if not current.pending_choice() and wire["player"]["block"] >= minimum:
            finished.append(
                {
                    "actions": actions,
                    "damage": initial_hp - sum(e["hp"] for e in wire["encounter"]),
                    "block": wire["player"]["block"],
                }
            )
        for action in current.legal_actions():
            if action["action"] not in {"play", "choose"}:
                continue
            child = current.clone()
            child.apply_step(action)
            queue.append((child, [*actions, action]))
    best = max(o["damage"] for o in finished)
    return [o for o in finished if o["damage"] == best], nodes


def _key(solution: Record) -> str:
    return json.dumps(
        {k: solution[k] for k in ("actions", "damage", "block")}, sort_keys=True
    )


def test_schema_diversity_roles_frequency_and_tasks(generated: Generated) -> None:
    directory, stats, rows = generated
    assert stats["train"] == 15 and stats["exam"] == 10
    assert len(rows) == stats["global_complete"] == stats["complete"] == 25
    assert {r["id"] for r in rows} == set(IDS)
    assert stats["workers"] == stats["threads"] == 1
    assert (
        stats["hand_size"] == 5
        and stats["hand_limit"] == 10
        and stats["play_limit"] == 20
    )
    assert json.loads((directory / "turns_stats.json").read_text()) == stats
    assert stats["distinct_hand_cards"] >= 35 and stats["distinct_relics"] > 3
    counts: Counter[str] = Counter()
    seeds: dict[str, set[int]] = {"train": set(), "exam": set()}
    for split, per_role in (("train", 3), ("exam", 2)):
        selected = [r for r in rows if r["split"] == split]
        assert Counter(r["metadata"]["character"] for r in selected) == Counter(
            dict.fromkeys(turn_support.CHARACTERS, per_role)
        )
        assert (
            sum(r["metadata"]["task"] != "specified_sequence" for r in selected)
            > len(selected) / 2
        )
        assert sum(r["metadata"]["minimum_block"] > 0 for r in selected) >= 2
    for row in rows:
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
        assert type(row["layer"]) is int and row["layer"] == 2
        m = row["metadata"]
        assert m["preview_only"] is True and m["game_version"] == "v0.111.0"
        assert m["build_info"] == turns.ENGINE.build_info()
        assert m["search"]["global_complete"] is True
        assert m["damage_definition"] == turns.DAMAGE_DEFINITION
        assert m["search"]["damage_definition"] == turns.DAMAGE_DEFINITION
        assert "结束回合前" in row["question"] or "不结束回合" in row["question"]
        assert (
            m["search"]["use_potions"] is False
            and m["search"]["known_draw"] == m["known_draw"]
        )
        assert (
            m["search"]["stop_reason"] is None and not m["search"]["play_limit_reached"]
        )
        assert len(m["initial_state"]["deck"]["hand"]) == 5
        assert m["hand_card_ids"] == [
            turn_support.canonical(c["id"]) for c in m["initial_state"]["deck"]["hand"]
        ]
        assert len(m["hand_card_ids"]) == 5
        assert m["initial_state"]["player"]["energy"] == 3
        assert len(m["relic_ids"]) <= len(m["fixture"]["relics"]) <= 3
        assert set(m["relic_ids"]) == {
            s["entity_id"] for s in m["influence_sources"] if s["kind"] == "relic"
        }
        assert set(m["fixture"]["relics"]) == set(m["relic_ids"]) | {
            s["entity_id"] for s in m["supplementary_sources"]
        }
        assert m["source_count"] == len(m["influence_sources"])
        assert (
            len({(s["kind"], s["entity_id"]) for s in m["influence_sources"]})
            == m["source_count"]
        )
        assert m["optimal_solution_count"] == len(m["all_optimal_solutions"]) > 0
        assert m["minimum_block"] <= m["engine_result"]["block"]
        assert m["task"] in {"maximum_damage", "constrained_maximum_damage"}
        for card in m["initial_state"]["deck"]["hand"]:
            cid = turn_support.canonical(card["id"])
            counts[cid] += 1
            assert cid in m["hand_card_ids"]
            assert turn_support.allowed_for_character(cid, m["character"])
        for source in m["influence_sources"]:
            assert source["kind"] in {"card", "relic", "enemy_block"}
            assert source["evidence"]
            if source["kind"] == "card":
                assert source["modifier_proofs"]
                for proof in source["modifier_proofs"]:
                    assert (
                        proof["producer_action_index"] < proof["consumer_action_index"]
                    )
            if "source" in source:
                assert (turn_support.ROOT / source["source"]["path"]).is_file()
        seeds[row["split"]].add(m["split_seed"])
        assert not re.search(
            r"未核验|静态参考|[A-WY-Za-z_]", row["question"].replace("JSON", "")
        )
        assert "星能" not in row["question"] + row["answer_text"]
        assert "本题不使用药水" in row["question"]
        assert row["messages"][1] == {"role": "user", "content": row["question"]}
        if row["split"] == "exam":
            assert row["answer"] == {"总伤害": m["engine_result"]["damage"]}
            assert type(row["answer"]["总伤害"]) is int
            assert row["messages"][0]["content"] == turns.EXAM_SYSTEM
            assert row["messages"][2]["content"] == json.dumps(
                row["answer"], ensure_ascii=False
            )
            assert "键为“总伤害”" in row["question"]
        else:
            assert row["messages"][0]["content"] == turns.SYSTEM
            assert row["messages"][2]["content"] == row["answer_text"]
    assert not seeds["train"] & seeds["exam"] and min(seeds["train"]) > 19
    assert dict(sorted(counts.items())) == stats["hand_card_counts"]
    assert all(
        v <= 3
        for k, v in counts.items()
        if turn_support.database()[k]["rarity"] != "Basic"
    )
    assert {
        "X费",
        "抽牌",
        "弃牌",
        "消耗",
        "生成牌",
        "零费",
        "多段",
        "能力",
        "选择",
        "充能球",
        "灾厄",
        "中毒",
        "星星",
    } <= set(stats["mechanics"])


@pytest.mark.parametrize("row_id", IDS)
def test_all_optimal_paths_independent_bfs_original_replay_and_formula(
    generated: Generated, row_id: str
) -> None:
    row = next(r for r in generated[2] if r["id"] == row_id)
    m = row["metadata"]
    state = _restore(m)
    original_hash = state.ordered_hash()
    assert turns._snapshot(state, m["known_draw"]) == m["initial_state"]
    expected, nodes = _bfs(state, m["minimum_block"])
    assert nodes == m["search"]["nodes"]
    actual = m["all_optimal_solutions"]
    assert len(actual) == len(expected) == len({_key(s) for s in actual})
    assert {_key(s) for s in actual} == {_key(s) for s in expected}
    if m["task"] != "specified_sequence":
        assert row["answer"]["总伤害"] == expected[0]["damage"]
    for solution in actual:
        current = state.clone()
        for action in solution["actions"]:
            assert action in current.legal_actions()
            current.apply_step(action)
        wire = turns.ENGINE.state_to_dict(current)
        assert 5000 - sum(e["hp"] for e in wire["encounter"]) == solution["damage"]
        assert wire["player"]["block"] == solution["block"] >= m["minimum_block"]
    description = turns.describe_actions(
        state, m["actions"], known_draw=m["known_draw"]
    )
    assert description["damage"] == row["answer"]["总伤害"]
    assert description["block"] == m["engine_result"]["block"]
    calculation, proofs = turn_explain.explain(description["trace"])
    assert calculation in row["answer_text"] and proofs == m["calculation_proofs"]
    assert all(
        p["damage_formula_verified"] and p["block_formula_verified"] for p in proofs
    )
    assert row["answer_text"] != description["answer_text"]
    for step in m["engine_trace"]:
        assert step["damage_trace_dropped"] == 0
        assert step["enemy_hp_loss"] == sum(
            h["hp_loss"]
            for h in step["damage_trace"]
            if h["target_uid"] in {e["uid"] for e in step["before"]["encounter"]}
        )
        assert (
            len(step["before"]["deck"]["hand"]) <= 10
            and len(step["after"]["deck"]["hand"]) <= 10
        )
        for hit in step["damage_trace"]:
            assert hit["hp_before"] - hit["hp_after"] == hit["hp_loss"]
    assert state.ordered_hash() == original_hash
    assert '"rng_counters"' not in json.dumps(m["engine_trace"])


def test_constraint_costs_are_real(generated: Generated) -> None:
    selected = [r for r in generated[2] if r["metadata"]["minimum_block"]]
    assert len(selected) >= 4
    for row in selected:
        m = row["metadata"]
        unconstrained = turns.enumerate_turn(_restore(m), known_draw=m["known_draw"])
        assert unconstrained["global_complete"] is True
        assert unconstrained["maximum_damage"] == m["unconstrained_maximum_damage"]
        assert (
            m["constraint_damage_cost"]
            == unconstrained["maximum_damage"] - row["answer"]["总伤害"]
            > 0
        )
        assert all(s["block"] >= m["minimum_block"] for s in m["all_optimal_solutions"])


def test_relic_counterfactuals_and_generated_causal_chains(
    generated: Generated,
) -> None:
    for row in generated[2]:
        m = row["metadata"]
        for source in [*m["influence_sources"], *m["supplementary_sources"]]:
            if source["kind"] != "relic":
                continue
            spec = m["case_spec"]
            reduced = turns._case_state(
                spec,
                m["split_seed"],
                [r for r in spec["relics"] if r != source["entity_id"]],
            )[0]
            evidence = source["evidence"]
            if evidence.get("without_relic_path_legal") is False:
                with pytest.raises(StopIteration):
                    turns._normalized_replay(
                        reduced, m["engine_trace"], m["known_draw"]
                    )
            else:
                counterfactual = turns._normalized_replay(
                    reduced, m["engine_trace"], m["known_draw"]
                )
                assert counterfactual["damage"] == evidence["without_relic_damage"]
                assert counterfactual["block"] == evidence["without_relic_block"]
                assert (
                    (counterfactual["damage"], counterfactual["block"])
                    != (m["engine_result"]["damage"], m["engine_result"]["block"])
                    or evidence["actual_enemy_powers"]
                    != evidence["without_relic_enemy_powers"]
                    or evidence["actual_player_powers"]
                    != evidence["without_relic_player_powers"]
                )
    generated_sword = next(
        r for r in generated[2] if r["id"] == "combo_turns_train_014"
    )
    assert "SOVEREIGN_BLADE" in generated_sword["metadata"]["card_ids"]
    assert all(
        s["entity_id"] != "SOVEREIGN_BLADE"
        for s in generated_sword["metadata"]["influence_sources"]
    )
    poisoned = next(r for r in generated[2] if r["id"] == "combo_turns_train_004")
    assert (
        "中毒" in poisoned["metadata"]["mechanics"] and poisoned["answer"]["总伤害"] > 0
    )
    assert "立即触发" in poisoned["answer_text"]
    doom = next(r for r in generated[2] if r["id"] == "combo_turns_train_010")
    assert "当前灾厄" in doom["answer_text"]


def test_final_block_question_and_exam_target_specific_attribution(
    generated: Generated,
) -> None:
    supplemental_relics = set()
    for row in generated[2]:
        m = row["metadata"]
        if row["split"] == "train":
            assert row["answer"]["格挡"] == m["engine_result"]["block"]
            if m["task"] != "specified_sequence":
                assert "并说明该顺序最后有多少格挡" in row["question"]
        else:
            assert set(row["answer"]) == {"总伤害"}
            for source in m["influence_sources"]:
                if source["kind"] != "relic":
                    continue
                evidence = source["evidence"]
                if evidence.get("without_relic_path_legal") is not False:
                    assert (
                        evidence["actual_damage"] != evidence["without_relic_damage"]
                        or evidence["without_relic_block"]
                        < m["minimum_block"]
                        <= evidence["actual_block"]
                    )
            for source in m["supplementary_sources"]:
                evidence = source["evidence"]
                assert source["counted_in_source_count"] is False
                assert source["unasked_quantity"] == "格挡"
                assert evidence["actual_damage"] == evidence["without_relic_damage"]
                assert source["entity_id"] not in m["relic_ids"]
                assert source["entity_id"] in m["fixture"]["relics"]
                assert source not in m["influence_sources"]
                supplemental_relics.add(source["entity_id"])
    assert supplemental_relics == {"TOUGH_BANDAGES", "ODDLY_SMOOTH_STONE"}
    poison_background = next(
        r for r in generated[2] if r["id"] == "combo_turns_train_006"
    )["metadata"]
    assert "SNECKO_SKULL" not in poison_background["relic_ids"]
    assert any(
        s["entity_id"] == "SNECKO_SKULL" and s["unasked_quantity"] == "中毒"
        for s in poison_background["supplementary_sources"]
    )
    for row_id in ("combo_turns_train_014", "combo_turns_train_015"):
        row = next(r for r in generated[2] if r["id"] == row_id)
        assert row["answer"]["格挡"] == 4
        assert "REGALITE" in {
            s["entity_id"] for s in row["metadata"]["influence_sources"]
        }


def test_extra_sources_exclude_card_bodies_and_preserve_execution_evidence(
    generated: Generated,
) -> None:
    for row in generated[2]:
        m = row["metadata"]
        executed_indices = {
            e["action_index"]
            for source in m["executed_card_sources"]
            for e in source["evidence"]
        }
        assert executed_indices == set(range(len(m["engine_trace"])))
    eradicate = next(r for r in generated[2] if r["id"] == "combo_turns_train_012")[
        "metadata"
    ]
    assert eradicate["source_count"] == 1
    assert [(s["kind"], s["entity_id"]) for s in eradicate["influence_sources"]] == [
        ("relic", "CHEMICAL_X")
    ]
    assert any(
        s["entity_id"] == "ERADICATE" for s in eradicate["executed_card_sources"]
    )
    fear = next(r for r in generated[2] if r["id"] == "combo_turns_train_011")[
        "metadata"
    ]
    fear_sources = [s for s in fear["influence_sources"] if s["entity_id"] == "FEAR"]
    assert len(fear_sources) == 1 and fear_sources[0]["modifier_proofs"]
    assert not any(s["entity_id"] == "VULNERABLE" for s in fear["influence_sources"])
    shuriken = next(r for r in generated[2] if r["id"] == "combo_turns_exam_003")[
        "metadata"
    ]
    assert "SHURIKEN" in {s["entity_id"] for s in shuriken["influence_sources"]}
    assert "BACKSTAB" not in {s["entity_id"] for s in shuriken["influence_sources"]}
    arsenal = next(r for r in generated[2] if r["id"] == "combo_turns_train_015")[
        "metadata"
    ]
    assert sum(s["entity_id"] == "ARSENAL" for s in arsenal["influence_sources"]) == 1
    assert "COLLISION_COURSE" not in {
        s["entity_id"] for s in arsenal["influence_sources"]
    }
    # 纯打击只有本体伤害，额外影响来源为0是预期结果，没有来源数量门槛。
    spec = turn_cases.case("Ironclad", ["STRIKE_IRONCLAD"] * 5, [], [])
    basic = turns._make_record("train", 1, spec)
    assert basic["metadata"]["source_count"] == 0
    assert basic["metadata"]["influence_sources"] == []
    assert basic["metadata"]["executed_card_sources"]


def test_initial_role_resources_and_required_zero_histories(
    generated: Generated,
) -> None:
    for row in generated[2]:
        m, question = row["metadata"], row["question"]
        player = m["initial_state"]["player"]
        if m["character"] == "Regent":
            assert f"当前星星{player.get('stars', 0)}" in question.split("。", 1)[0]
        if m["character"] == "Necrobinder":
            osty = player.get("osty", {})
            if osty.get("alive"):
                assert (
                    question.count(f"奥斯提生命{osty['hp']}、格挡{osty['block']}") == 1
                )
            else:
                assert "奥斯提不在场" in question
        hand = {
            turn_support.canonical(c["id"]) for c in m["initial_state"]["deck"]["hand"]
        }
        relics = set(m["fixture"]["relics"])
        if "MEMENTO_MORI" in hand:
            assert "本回合已弃牌0张" in question
        if "FINISHER" in hand or relics & {"SHURIKEN", "KUNAI", "ORNAMENTAL_FAN"}:
            assert "本回合已打出攻击牌0张" in question
        if "LUNAR_BLAST" in hand or "LETTER_OPENER" in relics:
            assert "本回合已打出技能牌0张" in question
        if "BEAT_INTO_SHAPE" in hand:
            assert "本回合尚未命中过该敌人" in question
        if "DEATHS_DOOR" in hand:
            assert "本回合尚未施加灾厄" in question
        if hand & {"FLATTEN", "FETCH"}:
            assert "本回合奥斯提尚未攻击" in question
        if "FETCH" in hand:
            assert "取回本回合尚未打出" in question


def test_all_595_base_upgrade_requests_real_evidence(generated: Generated) -> None:
    report = json.loads((generated[0] / "turns_support.json").read_text())
    variants = report["variants"]
    assert (
        report["identities"] == 595
        and report["variant_requests"] == len(variants) == 1190
    )
    assert {(v["card_id"], v["upgraded_request"]) for v in variants} == set(
        itertools.product(turn_support.database(), (False, True))
    )
    supported = [v for v in variants if v["supported"]]
    assert (
        len({v["card_id"] for v in supported}) == report["supported_identities"] >= 100
    )
    assert (
        sum(v["supported"] for v in variants)
        == generated[1]["support_report"]["supported_variant_requests"]
    )
    for variant in variants:
        if variant["supported"]:
            assert variant["native_card"]["upgraded"] == variant["upgraded_request"]
            assert variant["execution"] and variant["nodes"] > 0
            assert variant["role"] in {"playable", "inert"}
            if variant["role"] == "inert":
                evidence = variant["inert_evidence"]
                assert "unplayable" in evidence["initial_card"]["flags"]
                assert evidence["complete"] and evidence["rng_unchanged"]
                assert evidence["target_retained_every_node"]
                assert (
                    len(evidence["all_stop_actions"])
                    == evidence["stopping_positions"]
                    == variant["nodes"]
                )
                assert evidence["max_other_plays"] >= 1
                assert not any(
                    a["action"] == "play" and a["card_index"] == 0
                    for a in evidence["initial_legal_actions"]
                )
            assert variant["fixture"]["game_version"] == "v0.111.0"
            assert variant["probe_layout"]["known_draw"] is True
        else:
            assert variant["reason"] and "not_selected" not in variant["reason"]
        if variant.get("native_card"):
            assert {
                "base_damage",
                "base_block",
                "base_cost",
                "cost_override",
                "stable_idx",
            } <= variant["native_card"].keys()
    assert all(
        not v["supported"]
        for v in variants
        if v.get("reason") == "upgrade_not_applicable"
    )
    assert not any("hidden draw order" in str(v.get("reason")) for v in variants)


def test_native_layout_keeps_complete_instances(generated: Generated) -> None:
    for row in generated[2]:
        m = row["metadata"]
        native = turns.ENGINE.build_scenario_state(**m["fixture"])
        expected = Counter(
            json.dumps(turn_support.preserved_card(c), sort_keys=True)
            for c in turn_explain.cards(turns.ENGINE.state_to_dict(native)).values()
        )
        actual = Counter(
            json.dumps(turn_support.preserved_card(c), sort_keys=True)
            for c in turn_explain.cards(m["initial_state"]).values()
        )
        assert expected == actual
        if m["known_draw"]:
            state = _restore(m)
            assert len(state.draw_pile_knowledge()["pinned_top"]) == len(
                m["layout"]["draw"]
            )
            snapshot = turns._snapshot(state, True)
            assert [
                turn_support.canonical(c["id"]) for c in snapshot["deck"]["draw_pile"]
            ] == m["layout"]["draw"]


def test_raw_unknown_draw_nondrawing_complete_and_original_untouched() -> None:
    raw, _ = turn_support.native_state(["STRIKE_IRONCLAD"] * 10, "Ironclad", 17)
    before = raw.ordered_hash()
    with pytest.raises(ValueError, match="hidden draw order"):
        raw.rng_fingerprint()
    result = turns.enumerate_turn(raw)
    assert result["global_complete"] is True and result["maximum_damage"] == 18
    assert result["optimal_solution_count"] == 60
    assert raw.ordered_hash() == before
    assert turns.enumerate_turn(raw.sample_world(19))["maximum_damage"] == 18


def test_unknown_draw_or_random_legal_action_invalidates_entire_tree() -> None:
    native, _ = turn_support.native_state(
        ["SHRUG_IT_OFF"] + ["STRIKE_IRONCLAD"] * 9, "Ironclad", 18
    )
    known = turn_support.reorder_native(
        native, ["SHRUG_IT_OFF"] + ["STRIKE_IRONCLAD"] * 4, ["STRIKE_IRONCLAD"] * 5
    )
    wire = turns.ENGINE.state_to_dict(known)
    wire["deck"].pop("pinned_top")
    unknown = turns.ENGINE.state_from_dict(wire)
    result = turns.enumerate_turn(unknown)
    assert (
        not result["global_complete"]
        and result["maximum_damage"] is None
        and not result["all_optimal_solutions"]
    )
    assert turns.enumerate_turn(known, known_draw=True)["global_complete"] is True
    with pytest.raises(ValueError, match="登记已知位置"):
        turns.enumerate_turn(unknown, known_draw=True)
    random_card, _ = turn_support.native_state(
        ["WHITE_NOISE", "STRIKE_DEFECT"], "Defect", 18
    )
    assert not turns.enumerate_turn(random_card)["global_complete"]


def test_potion_inventory_allowed_but_not_searched() -> None:
    native, config = turn_support.native_state(["STRIKE_IRONCLAD"], "Ironclad", 19)
    config["potions"] = ["FIRE_POTION"]
    native = turns.ENGINE.build_scenario_state(**config)
    before = native.ordered_hash()
    assert any(
        a["action"] in {"potion", "drink_potion"} for a in native.legal_actions()
    )
    result = turns.enumerate_turn(native)
    assert (
        result["global_complete"]
        and result["maximum_damage"] == 6
        and result["use_potions"] is False
    )
    assert native.ordered_hash() == before
    with pytest.raises(ValueError, match="use_potions=False"):
        turns.enumerate_turn(native, use_potions=True)
    missing = json.loads(
        (
            turn_support.ROOT
            / "data/knowledge/v0/preview_combo/real_solver_missing_relics.json"
        ).read_text()
    )
    assert set(missing) <= turn_support.SAFE_RELIC_IDS
    assert {"DIVINE_RIGHT", "BOUND_PHYLACTERY"} <= turn_support.SAFE_RELIC_IDS


def test_budget_and_trace_drop_never_claim_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native, _ = turn_support.native_state(["STRIKE_IRONCLAD"] * 3, "Ironclad", 20)
    result = turns.enumerate_turn(native, max_nodes=1)
    assert not result["global_complete"] and result["maximum_damage"] is None
    capped = turns.enumerate_turn(native, max_plays=1)
    assert (
        capped["complete"]
        and not capped["global_complete"]
        and capped["maximum_damage"] == 6
    )
    monkeypatch.setattr(turns.ENGINE, "damage_trace_dropped", lambda: 1)
    assert not turns.enumerate_turn(native)["global_complete"]


def test_time_limit_and_minimum_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    native, _ = turn_support.native_state(["STRIKE_IRONCLAD"], "Ironclad", 21)
    clock = itertools.count(step=10)
    monkeypatch.setattr(turns, "perf_counter", lambda: float(next(clock)))
    result = turns.enumerate_turn(native, max_seconds=1)
    assert result["stop_reason"] == "max_seconds" and not result["global_complete"]
    invalid: tuple[Any, ...] = (-1, True, 1.5)
    for value in invalid:
        with pytest.raises(ValueError, match="minimum_block"):
            turns.enumerate_turn(native, minimum_block=value)


def test_choices_not_counted_as_plays_and_all_paths_kept() -> None:
    native, _ = turn_support.native_state(
        ["ARMAMENTS", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BODY_SLAM+1"],
        "Ironclad",
        22,
    )
    result = turns.enumerate_turn(native, max_plays=1)
    assert not result["global_complete"]
    assert any(
        len(o["actions"]) == 2 and o["actions"][-1]["action"] == "choose"
        for o in result["outcomes"]
    )
    assert all(
        sum(a["action"] == "play" for a in o["actions"]) <= 1
        for o in result["outcomes"]
    )
    state, _ = turn_support.native_state(["STRIKE_IRONCLAD"] * 3, "Ironclad", 22)
    result = turns.enumerate_turn(state)
    assert result["nodes"] == 16 and result["optimal_solution_count"] == 6


def test_numerical_grader_ignores_equivalent_order(generated: Generated) -> None:
    row = next(
        r
        for r in generated[2]
        if r["split"] == "exam"
        and len({tuple(s["sequence"]) for s in r["metadata"]["all_optimal_solutions"]})
        > 1
    )
    for solution in row["metadata"]["all_optimal_solutions"]:
        prediction = {
            "总伤害": row["answer"]["总伤害"],
            "最优顺序": solution["sequence"],
        }
        assert turns.grade_answer(row, prediction)
        assert turns.grade_answer(row, json.dumps(prediction, ensure_ascii=False))
    assert not turns.grade_answer(row, {"总伤害": row["answer"]["总伤害"] + 1})
    assert not turns.grade_answer(row, {"总伤害": True})
    assert not turns.grade_answer(row, {"总伤害": float(row["answer"]["总伤害"])})
    assert not turns.grade_answer(row, "null")


def test_generator_rejects_incomplete_before_writing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    original = turns.enumerate_turn
    monkeypatch.setattr(
        turns,
        "enumerate_turn",
        lambda state, **kwargs: original(state, **kwargs, max_nodes=1),
    )
    monkeypatch.setattr(turn_support, "audit_support", dict)
    with pytest.raises(ValueError, match="未完成真正最优"):
        turns.generate(tmp_path)
    assert not list(tmp_path.glob("*.jsonl"))


def test_hand_cap_and_two_splits_distinct(generated: Generated) -> None:
    with pytest.raises(ValueError, match="超过10张"):
        turns._check_hand({"deck": {"hand": [{}] * 11}})
    assert len(turn_cases.TRAIN) == 15 and len(turn_cases.EXAM) == 10
    fingerprints = {
        split: {
            json.dumps(r["metadata"]["case_spec"], sort_keys=True)
            for r in generated[2]
            if r["split"] == split
        }
        for split in ("train", "exam")
    }
    assert not fingerprints["train"] & fingerprints["exam"]


def test_availability_partitions_all_identities_with_native_roles(
    generated: Generated,
) -> None:
    report = json.loads((generated[0] / "turns_support.json").read_text())
    availability = generated[1]["availability"]
    assert availability == report["availability"]
    usable, unavailable = (
        set(availability["usable_card_ids"]),
        availability["unavailable_reasons"],
    )
    assert usable.isdisjoint(unavailable)
    assert usable | unavailable.keys() == turn_support.database().keys()
    assert len(usable) + len(unavailable) == 595
    assert set(availability["roles"]) == usable
    assert set(availability["roles"].values()) == {"playable", "inert"}
    assert all(re.search(r"[\u4e00-\u9fff]", v) for v in unavailable.values())
    assert usable == {v["card_id"] for v in report["variants"] if v["supported"]}
    for cid in ("INJURY", "WOUND", "LANTERN_KEY", "SLOTH"):
        assert availability["roles"][cid] == "inert"
    for cid in ("SHIV", "CLASH", "GRAND_FINALE", "HIGH_FIVE", "TEMPEST"):
        assert availability["roles"][cid] == "playable"
    base = {v["card_id"]: v for v in report["variants"] if not v["upgraded_request"]}
    assert base["GRAND_FINALE"]["probe_layout"]["draw"] == []
    assert base["HIGH_FIVE"]["fixture"]["relics"] == ["BOUND_PHYLACTERY"]
    assert base["TEMPEST"]["probe_layout"]["energy"] == 3
    assert len(base["TEMPEST"]["execution"][0]["player"]["orbs"]) == 3


def test_all_ten_rarities_in_real_initial_hands_and_empirical_mix(
    generated: Generated,
) -> None:
    counts: Counter[str] = Counter()
    rarity: Counter[str] = Counter()
    for row in generated[2]:
        m = row["metadata"]
        counts.update(m["hand_card_ids"])
        rarity.update(turn_support.database()[k]["rarity"] for k in m["hand_card_ids"])
        for step in m["engine_trace"]:
            if step["action"]["action"] == "play":
                cid = turn_support.canonical(
                    step["before"]["deck"]["hand"][step["action"]["card_index"]]["id"]
                )
                assert cid in m["card_ids"]
        idle = set(m["hand_card_ids"]) & {
            "INJURY",
            "WOUND",
            "LANTERN_KEY",
            "DOUBT",
            "BURN",
            "CLUMSY",
            "DAZED",
        }
        assert not idle & set(m["card_ids"])
        assert not any(
            x in row["question"] + row["answer_text"]
            for x in (
                "非最终预览",
                "＋力量0",
                "＋活力0",
                "＋敏捷0",
                "＋精准0",
                "＋集中0",
                "1击共",
            )
        )
    assert sum(counts.values()) == 125
    assert len(rarity) == 10
    assert rarity["Curse"] == rarity["Status"] == 3
    assert (
        rarity["Quest"] >= 1
        and rarity["Token"] >= 1
        and rarity["Event"] >= 1
        and rarity["Ancient"] >= 1
    )
    sampling = generated[1]["hand_sampling"]
    assert (
        sampling["slots"] == 125
        and sampling["status_slots"] + sampling["curse_slots"] == 6
    )
    assert sampling["reference"] == {
        "games": 48,
        "snapshots": 3323,
        "hand_slots": 19176,
        "status_slots": 516,
        "curse_slots": 390,
    }
    assert "非随机抽样" in sampling["scope"]


@pytest.mark.parametrize(
    "cid", ["INJURY", "WOUND", "LANTERN_KEY", "NORMALITY", "SLOTH"]
)
def test_inert_hands_complete_without_playing_unplayable_cards(cid: str) -> None:
    hand = [cid] + ["STRIKE_IRONCLAD"] * 4
    native, _ = turn_support.native_state(hand, "Ironclad", 811)
    state = turn_support.reorder_native(native, hand, energy=4)
    result = turns.enumerate_turn(state)
    assert result["global_complete"] and result["maximum_damage"] == (
        18 if cid == "NORMALITY" else 24
    )
    replay = turns.describe_actions(state, result["optimal"]["actions"])
    assert any(
        turn_support.canonical(c["id"]) == cid
        for c in replay["final_state"]["deck"]["hand"]
    )


def test_sloth_limit_is_native_power_not_merely_holding_description_card() -> None:
    # 知识恶魔选择SLOTH时施加同名power；持有说明牌本身不会施加它。
    hand = ["SLOTH"] + ["STRIKE_IRONCLAD"] * 4
    native, _ = turn_support.native_state(hand, "Ironclad", 814)
    state = turn_support.reorder_native(native, hand, energy=4, powers={"SLOTH": 3})
    result = turns.enumerate_turn(state)
    assert result["global_complete"] and result["maximum_damage"] == 18


@pytest.mark.parametrize("cid", ["ENTHRALLED", "SPORE_MIND"])
def test_legal_unsupported_curse_not_silently_classified_inert(cid: str) -> None:
    state, _ = turn_support.native_state([cid, "STRIKE_IRONCLAD"], "Ironclad", 812)
    hand = turns.ENGINE.state_to_dict(state)["deck"]["hand"]
    assert any(
        a["action"] == "play"
        and turn_support.canonical(hand[a["card_index"]]["id"]) == cid
        for a in state.legal_actions()
    )
    result = turns.enumerate_turn(state)
    assert not result["global_complete"] and result["maximum_damage"] is None
    assert "不支持的合法打牌" in result["stop_reason"]


def test_event_visual_owner_overrides_and_shared_event_ownership() -> None:
    source = (
        (turn_support.ROOT / turn_support.VISUAL_OWNER_SOURCE)
        .read_text()
        .split("const CHARACTER_VISUAL_POOL_V0111", 1)[1]
        .split("];", 1)[0]
    )
    declarations = re.findall(r"CardId::\w+,\s*// (\w+): (\w+)CardPool", source)
    assert len(declarations) == len(turn_support.VISUAL_OWNER_V0111) == 10
    for native_id, owner in declarations:
        cid = re.sub(r"(?<!^)(?=[A-Z])", "_", native_id).upper()
        assert turn_support.card_owner(cid) == owner.lower()
        assert all(
            turn_support.allowed_for_character(cid, ch) == (ch.lower() == owner.lower())
            for ch in turn_support.CHARACTERS
        )
    assert all(
        turn_support.allowed_for_character("FEEDING_FRENZY", ch)
        for ch in turn_support.CHARACTERS
    )
    assert not turn_support.allowed_for_character("BREAK", "Defect")


def test_inert_status_text_and_end_turn_burn_damage() -> None:
    states = {}
    for cid in ("BURN", "DAZED"):
        hand = [cid] + ["DEFEND_IRONCLAD"] * 4
        native, _ = turn_support.native_state(hand, "Ironclad", 813)
        state = turn_support.reorder_native(native, hand)
        face = turns._card_face(turns.ENGINE.state_to_dict(state)["deck"]["hand"][0])
        assert "不能被打出" in face and "0费" not in face
        if cid == "BURN":
            assert "2点伤害" in face and "0点伤害" not in face
        state.apply_step({"action": "end_turn"})
        states[cid] = turns.ENGINE.state_to_dict(state)["player"]["hp"]
    assert states["DAZED"] - states["BURN"] == 2
