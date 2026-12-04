"""五角色真实局面：原始执行、完整最优、独立归因及自然中文边界。"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.combo import real, real_rarity, turns
from datagen.knowledge.combo import real_curriculum as curriculum
from datagen.knowledge.combo import real_formula as formula
from datagen.knowledge.combo.turn_support import canonical


@pytest.fixture(scope="module")
def rows() -> list[dict[str, Any]]:
    paths = [real.OUTPUT_DIR / f"real_{s}.jsonl" for s in ("train", "exam")]
    if not all(p.exists() for p in paths):
        pytest.skip("先生成专属人工验收数据")
    return [json.loads(line) for p in paths for line in p.read_text().splitlines()]


@pytest.fixture(scope="module")
def runs() -> dict[tuple[str, str, int], dict[str, Any]]:
    paths = real.OUTPUT_DIR / "real_private"
    if not paths.exists():
        pytest.skip("需要真实取样缓存；测试不重跑Teacher")
    result = {}
    for p in paths.glob("*.json"):
        run = json.loads(p.read_text())
        m = run["metadata"]
        result[(m["split"], m["character"], m["seed"])] = run
    extra = json.loads((real.OUTPUT_DIR / "real_early_quest_cache.json").read_text())
    m = extra["metadata"]
    result[(m["split"], m["character"], m["seed"])]["snapshots"].extend(
        extra["snapshots"]
    )
    return result


def _snapshot(
    row: dict[str, Any], runs: dict[tuple[str, str, int], dict[str, Any]]
) -> dict[str, Any]:
    m = row["metadata"]
    run = runs[(row["split"], m["character"], m["seed"])]
    return next(
        s
        for s in run["snapshots"]
        if len(s["metadata"]["action_prefix"]) == len(m["action_prefix"])
    )


def test_five_characters_and_strict_diversity(rows: list[dict[str, Any]]) -> None:
    assert len(rows) == len({r["id"] for r in rows}) == 25
    assert len({r["question"] for r in rows}) == 25
    for split, n in (("train", 3), ("exam", 2)):
        assert Counter(
            r["metadata"]["character"] for r in rows if r["split"] == split
        ) == Counter(dict.fromkeys(real.CHARACTERS, n))
    assert sum(r["metadata"]["source_count"] >= 2 for r in rows) >= 13
    assert sum(r["metadata"]["trivial"] for r in rows) <= 2
    assert (
        8 <= sum(r["metadata"]["question_type"].startswith("turn_") for r in rows) <= 9
    )
    types = Counter(r["metadata"]["question_type"] for r in rows)
    assert types["inactive_relics"] >= 1 and types["conflict"] >= 1
    nonbasic = {k for r in rows for k in r["metadata"]["card_ids"]} - formula.BASIC
    asked = {
        k
        for r in rows
        if not r["metadata"]["question_type"].startswith("turn_")
        and r["metadata"]["question_type"] != "inactive_relics"
        for k in r["metadata"]["card_ids"]
    } - formula.BASIC
    assert len(nonbasic) >= 12 and len(asked) >= 12
    assert len({k for r in rows for k in r["metadata"]["relic_ids"]}) >= 8


def test_schema_preview_messages_and_no_hidden_wire(rows: list[dict[str, Any]]) -> None:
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
        assert row["layer"] == 3 and isinstance(row["answer"], dict)
        m = row["metadata"]
        assert m["preview_only"] is True and m["game_version"] == "v0.111.0"
        assert m["neow_start"] is True and m["seed"] > 19
        if m.get("scale_exception") == "early_quest":
            assert m["deck_size"] == 12 and m["relic_count"] == 2
        else:
            assert 20 <= m["deck_size"] <= 40 and 5 <= m["relic_count"] <= 20
        assert m["build_info"]["src_hash"] and m["observed_at"]
        assert m["source_count"] == len(m["influence_sources"])
        assert set(m["active_relic_ids"]) <= set(m["relic_ids"])
        assert set(m["active_relic_ids"]) == {
            s["id"] for s in m["influence_sources"] if s["kind"] == "遗物"
        }
        if m["question_type"] == "turn_constrained_maximum_damage":
            assert m["unconditioned_maximum_damage"] > row["answer"]["最大伤害"]
        if m["question_type"] == "influence":
            state = curriculum.replay(m)
            assert {
                (s["id"], s["owner"]) for s in curriculum._source_probes(state)
            } == {(s["id"], s["owner"]) for s in m["source_comparisons"]}
        assert all(canonical(k) == k for k in m["card_ids"])
        assert row["messages"] == [
            {
                "role": "system",
                "content": real.SYSTEM
                + ("只输出题目要求的JSON。" if row["split"] == "exam" else ""),
            },
            {"role": "user", "content": row["question"]},
            {
                "role": "assistant",
                "content": json.dumps(row["answer"], ensure_ascii=False)
                if row["split"] == "exam"
                else row["answer_text"],
            },
        ]
        serialized = json.dumps(row, ensure_ascii=False)
        for field in ('"draw_pile"', '"rng"', '"rng_counters"', '"wire"'):
            assert field not in serialized
    assert {r["metadata"]["seed"] for r in rows if r["split"] == "train"}.isdisjoint(
        {r["metadata"]["seed"] for r in rows if r["split"] == "exam"}
    )


def test_original_clone_roundtrip_all_twenty_five(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        m = row["metadata"]
        state = curriculum.replay(m)
        actual = curriculum.execute(state, m["test_actions"])
        rebuilt = curriculum.execute(real._rebuild(state), m["test_actions"])
        assert actual == rebuilt == m["engine_result"]
        assert m["roundtrip_result"] == actual
        assert m["roundtrip_matches_original"] is True
        if m["question_type"] == "counterfactual":
            assert (
                curriculum.execute(
                    real._rebuild(state, m["removed_relic"]), m["test_actions"]
                )
                == m["counterfactual_result"]
            )


def test_complete_original_and_rebuilt_maxima(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        m = row["metadata"]
        if not m["question_type"].startswith("turn_"):
            continue
        state = curriculum.replay(m)
        for original in (state, real._rebuild(state)):
            search = turns.enumerate_turn(
                original,
                minimum_block=m["minimum_block"],
                max_nodes=100000,
                max_seconds=10,
                known_draw=False,
                use_potions=False,
            )
            assert search["global_complete"] is True
            assert search["maximum_damage"] == row["answer"]["最大伤害"]
            assert all(
                o["block"] >= m["minimum_block"]
                for o in search["all_optimal_solutions"]
            )
        assert (
            m["search"]["global_complete"] and m["roundtrip_search"]["global_complete"]
        )
        assert not m["search"]["known_draw"] and not m["search"]["use_potions"]
        assert not m["search"]["play_limit_reached"]
        assert "只出牌、不用药水" in row["question"] and "结束回合前" in row["question"]
        assert "最多能打掉多少生命" in row["question"]


def test_maximum_sources_change_optimum_not_only_plan(
    rows: list[dict[str, Any]],
) -> None:
    for row in rows:
        m = row["metadata"]
        if not m["question_type"].startswith("turn_"):
            continue
        for source in m["influence_sources"]:
            evidence = source["evidence"]
            assert evidence["method"] == "global_optimum_single_removal"
            assert evidence["global_complete"] is True
            assert evidence["baseline"] == row["answer"]["最大伤害"]
            assert evidence["without"] != evidence["baseline"]
            state = curriculum.replay(m)
            power = (
                tuple(evidence["removed_power"])
                if evidence["removed_power"] is not None
                else None
            )
            altered = real._rebuild(state, evidence["removed_relic"], power)
            cf = turns.enumerate_turn(
                altered,
                minimum_block=m["minimum_block"],
                max_nodes=100000,
                max_seconds=10,
                known_draw=False,
                use_potions=False,
            )
            assert cf["global_complete"] and cf["maximum_damage"] == evidence["without"]


def test_inactive_relic_compares_every_complete_route(
    rows: list[dict[str, Any]],
) -> None:
    row = next(r for r in rows if r["metadata"]["question_type"] == "inactive_relics")
    m = row["metadata"]
    state = curriculum.replay(m)
    left = turns.enumerate_turn(
        state, max_seconds=10, known_draw=False, use_potions=False
    )
    right = turns.enumerate_turn(
        real._rebuild(state, m["inactive_relic_id"]),
        max_seconds=10,
        known_draw=False,
        use_potions=False,
    )
    assert left["global_complete"] and right["global_complete"]
    assert curriculum._signature(left) == curriculum._signature(right)
    proof = m["all_routes_comparison"]
    assert proof["same_action_path_set"] and proof["every_legal_prefix_same_damage"]
    assert proof["compared_paths"] == len(left["outcomes"]) > 1
    assert m["source_count"] == 0 and m["active_relic_ids"] == []
    assert m["relic_ids"] == [m["inactive_relic_id"]]


def test_conflict_count_not_unknown_draw_identity(rows: list[dict[str, Any]]) -> None:
    row = next(r for r in rows if r["metadata"]["question_type"] == "conflict")
    m = row["metadata"]
    state = curriculum.replay(m)
    original = curriculum.execute(state, m["test_actions"])
    cf = curriculum.execute(
        real._rebuild(state, "FIDDLE"), m["test_actions"], allow_draw=True
    )
    assert original["drawn"] == 0 and cf["drawn"] == m["counterfactual_draw_count"] > 0
    assert m["no_draw_identity_revealed"] is True
    assert row["answer"] == {"抽牌数": 0, "冲突遗物": "小提琴"}
    assert m["active_relic_ids"] == ["FIDDLE"]


def test_persistent_card_values_and_legal_binding(rows: list[dict[str, Any]]) -> None:
    state = curriculum.replay(rows[0]["metadata"])
    before = real.engine.state_to_dict(state)
    rebuilt = real._rebuild(state)
    assert real._without_instance_ids(before["deck"]) == real._without_instance_ids(
        real.engine.state_to_dict(rebuilt)["deck"]
    )
    original_relic = before["player"]["relics"][0]["id"]
    cf = real._rebuild(state, original_relic)
    after = real.engine.state_to_dict(cf)
    persistent = lambda deck: {
        p: [
            {k: v for k, v in c.items() if k not in {"stable_idx", "calculated_value"}}
            if isinstance(c, dict)
            else c
            for c in cards
        ]
        for p, cards in deck.items()
    }
    assert real._without_instance_ids(
        persistent(before["deck"])
    ) == real._without_instance_ids(persistent(after["deck"]))
    with pytest.raises(ValueError, match="恰好移除"):
        real._rebuild(state, "ABSENT_RELIC")
    with pytest.raises(ValueError, match="不合法"):
        curriculum.execute(
            state, [{"action": "play", "card_index": 999, "target_index": 0}]
        )


def test_actual_hand_limit_and_damage_trace(
    rows: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    for row in rows:
        for step in row["metadata"]["engine_result"]["steps"]:
            assert step["hand_size_before"] <= 10 and step["hand_size_after"] <= 10
            assert step["damage_trace_dropped"] == 0
            assert (
                sum(
                    h["hp_loss"]
                    for h in step["damage_trace"]
                    if h["target_index"] is not None
                )
                == step["damage"]
            )

    class TooMany:
        def clone(self) -> TooMany:
            return self

    monkeypatch.setattr(
        curriculum.ENGINE, "state_to_dict", lambda _: {"deck": {"hand": [None] * 11}}
    )
    with pytest.raises(ValueError, match="10张"):
        curriculum.execute(TooMany(), [])


def test_counter_values_are_visible_even_zero(
    rows: list[dict[str, Any]], runs: dict[tuple[str, str, int], dict[str, Any]]
) -> None:
    for row in rows:
        for counter in row["metadata"]["visible_counters"].values():
            assert counter["text"] in row["question"]
        m = row["metadata"]
        if "HELIX_DRILL" in m["card_ids"]:
            assert "energy_spent_this_turn" in m["visible_counters"]
        if "SOUL_STORM" in m["card_ids"]:
            assert "exhausted_souls" in m["visible_counters"]
    sample = _snapshot(
        next(r for r in rows if r["metadata"]["character"] == "Regent"), runs
    )
    counters = real._visible_counters(
        sample["wire"], ["SOUL_STORM", "FINISHER", "LUNAR_BLAST"]
    )
    assert counters["exhausted_souls"]["value"] == sum(
        c["id"] == "SOUL" for c in sample["wire"]["deck"]["exhaust_pile"]
    )
    assert (
        "attacks_played_this_turn" in counters and "skills_played_this_turn" in counters
    )


def test_public_game_faces_and_modifiers(
    rows: list[dict[str, Any]], runs: dict[tuple[str, str, int], dict[str, Any]]
) -> None:
    for row in rows:
        snapshot = _snapshot(row, runs)
        for actual, public in zip(
            snapshot["wire"]["deck"]["hand"], snapshot["public"]["手牌"], strict=True
        ):
            printed = real._printed_card(actual, public)
            assert real._game_description(printed) in row["question"]
            if actual["id"].startswith("STRIKE_"):
                assert f"造成{actual['base_damage']}点伤害" in printed["效果说明"]
        assert len(row["question"].splitlines()) <= 12
        hand = next(s for s in row["question"].splitlines() if s.startswith("手牌"))
        assert "基础伤害" not in hand and "基础格挡" not in hand


def test_temporary_strength_localization_does_not_add_strength(
    rows: list[dict[str, Any]], runs: dict[tuple[str, str, int], dict[str, Any]]
) -> None:
    row = next(r for r in rows if r["id"] == "combo_real_train_012")
    snapshot = _snapshot(row, runs)
    before = copy.deepcopy(snapshot)
    rendered = real._public_question(snapshot, snapshot["wire"], [])
    assert "自身状态：力量3层、临时力量3层。" in rendered
    assert "Temporary Strength" not in rendered
    assert snapshot == before
    assert "自身状态：力量3层、临时力量3层。" in row["question"]
    assert row["messages"][1]["content"] == row["question"]
    assert row["answer"] == {"伤害": 39}
    assert "（6＋力量3）" in row["answer_text"]
    assert row["metadata"]["source_count"] == 2
    assert {s["id"] for s in row["metadata"]["influence_sources"]} == {
        "STRENGTH",
        "VULNERABLE",
    }
    assert row["metadata"]["engine_result"]["damage"] == 39


def test_player_language_and_conclusion_first(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        question, answer = row["question"], row["answer_text"]
        for phrase in (
            "初始手牌",
            "目标为0号",
            "完全相同的当前时刻",
            "保留已生效状态",
            "与实际生命损失一致",
            "按引擎取整得",
            "基础伤害0，基础格挡0",
        ):
            assert phrase not in question and phrase not in answer
        assert "Decimillipede" not in question
        assert 2 <= answer.count("。") <= 3
        assert any(s in answer for s in ("＝", "×", "＋"))
        assert not answer.startswith(("第1张结算", "引擎", "执行结果"))


def test_causal_chain_is_not_double_counted_and_boot_floor(
    rows: list[dict[str, Any]],
) -> None:
    boot = next(r for r in rows if r["metadata"].get("removed_relic") == "THE_BOOT")
    assert "发条靴将未格挡伤害补至5" in boot["answer_text"]
    assert boot["answer"]["有遗物时伤害"] == 5
    for row in rows:
        m = row["metadata"]
        if m.get("causal_chains"):
            assert "RED_SKULL" in m["active_relic_ids"]
            assert not any(s["id"] == "THORNS" for s in m["influence_sources"])
            assert "红头骨因此提供3点力量" in row["answer_text"]


def test_rarity_hand_ids_are_real_and_not_whole_deck(
    rows: list[dict[str, Any]], runs: dict[tuple[str, str, int], dict[str, Any]]
) -> None:
    seen = set()
    for row in rows:
        snapshot = _snapshot(row, runs)
        ids = [canonical(c["id"]) for c in snapshot["wire"]["deck"]["hand"]]
        assert row["metadata"]["hand_card_ids"] == ids
        assert len(ids) <= 10 < row["metadata"]["deck_size"]
        seen.update(real_rarity.database()[k]["rarity"] for k in ids)
    assert seen == {
        "Basic",
        "Common",
        "Uncommon",
        "Rare",
        "Ancient",
        "Event",
        "Curse",
        "Status",
        "Token",
        "Quest",
    }
    audit = json.loads((real.OUTPUT_DIR / "real_rarity_trajectory.json").read_text())
    assert audit["runs"] == 48 and audit["legal_actions_replayed"] == 28099
    assert (
        audit["quest_hand_frames"] == 15 and audit["quest_qualified_hand_frames"] == 0
    )
    frames = [f for r in audit["records"] for f in r["quest_frames"]]
    assert all(
        12 <= f["deck_size"] <= 14 and 2 <= f["relic_count"] <= 3 and not f["qualified"]
        for f in frames
    )


def test_availability_partitions_all_identities(rows: list[dict[str, Any]]) -> None:
    data = json.loads((real.OUTPUT_DIR / "real_stats.json").read_text())["availability"]
    usable, unavailable = set(data["usable_card_ids"]), set(data["unavailable_reasons"])
    assert len(real_rarity.database()) == 595
    assert usable.isdisjoint(unavailable) and usable | unavailable == set(
        real_rarity.database()
    )
    assert set(data["roles"]) == usable and set(data["roles"].values()) <= {
        "playable",
        "inert",
    }
    assert set(data["restrictions"]) == usable
    assert {k for r in rows for k in r["metadata"]["hand_card_ids"]} <= usable
    assert {real_rarity.database()[k]["rarity"] for k in usable} == {
        c["rarity"] for c in real_rarity.database().values()
    }
    assert all(data["roles"][k] == "inert" for k in real_rarity.QUEST_IDS)
    assert formula.BASIC == {
        k for k, row in real_rarity.database().items() if row["rarity"] == "Basic"
    }
    # helper间接抽牌的身份不能仅凭外层源码没有draw标记就宣称可主动执行。
    for k in (
        "CALCULATED_GAMBLE",
        "CLEANSE",
        "PILLAGE",
        "SCRAPE",
        "SECRET_TECHNIQUE",
        "SECRET_WEAPON",
        "WISH",
    ):
        assert data["roles"].get(k) != "playable"
    assert all(
        reason and "_" not in reason for reason in data["unavailable_reasons"].values()
    )
    assert (
        "global_complete" in next(iter(data["restrictions"].values()))
        or "不等于" in data["scope"]
    )


def test_cached_history_and_numeric_explanation_cleanup(
    rows: list[dict[str, Any]], runs: dict[tuple[str, str, int], dict[str, Any]]
) -> None:
    for row in rows:
        assert "完成一次公开选牌" not in row["question"]
        assert "基础伤害（非最终预览）" not in row["question"]
        assert "×1＝" not in row["answer_text"] and "（0＋" not in row["answer_text"]
    snapshot = _snapshot(rows[0], runs)
    rendered = real._public_question(
        snapshot, snapshot["wire"], ["第1回合：完成一次公开选牌", "第1回合：打出防御"]
    )
    assert "完成一次公开选牌" not in rendered and "第1回合：打出防御" in rendered
    bully = next(r for r in rows if "BULLY" in r["metadata"]["card_ids"])
    state = real._rebuild(
        curriculum.replay(bully["metadata"]), removed_power=(0, "VULNERABLE")
    )
    wire = real.engine.state_to_dict(state)
    card = next(c for c in wire["deck"]["hand"] if c["id"] == "BULLY")
    _, expr, _, _ = formula.base_rule(
        wire, card, 0, curriculum.ObservationBuilder().text
    )
    assert expr == str(card["base_damage"])


def test_one_real_early_quest_exception_and_complete_turn(
    rows: list[dict[str, Any]], runs: dict[tuple[str, str, int], dict[str, Any]]
) -> None:
    early = [r for r in rows if r["metadata"].get("scale_exception") == "early_quest"]
    assert len(early) == 1
    row = early[0]
    m = row["metadata"]
    assert (row["split"], m["character"], m["seed"]) == ("exam", "Regent", 31300)
    assert (
        len(m["action_prefix"]) == 23 and m["deck_size"] == 12 and m["relic_count"] == 2
    )
    assert m["hand_card_ids"] == [
        "WROUGHT_IN_WAR",
        "FALLING_STAR",
        "BYRDONIS_EGG",
        "STRIKE_REGENT",
        "DEFEND_REGENT",
    ]
    assert m["quest_role"] == "inert" and m["minimum_block"] == 5
    assert m["question_type"] == "turn_constrained_maximum_damage"
    assert row["answer"] == {"最大伤害": 27} and m["unconditioned_maximum_damage"] == 43
    assert m["search"]["global_complete"] and m["roundtrip_search"]["global_complete"]
    assert all(
        "君王之剑" not in "、".join(o["sequence"])
        for o in m["search"]["outcomes"]
        if o["block"] >= 5
    )
    assert all(s["card_id"] != "BYRDONIS_EGG" for s in m["engine_result"]["steps"])
    assert "遗物（2件）" in row["question"] and "完整牌组（12张" in row["question"]
    assert "改打铸造后的君王之剑" in row["answer_text"]
    state = curriculum.replay(m)
    snapshot = _snapshot(row, runs)
    assert real._without_instance_ids(
        real.engine.state_to_dict(state)
    ) == real._without_instance_ids(snapshot["wire"])
    unconditioned = turns.enumerate_turn(
        state, known_draw=False, use_potions=False, max_seconds=10
    )
    assert unconditioned["global_complete"] and unconditioned["maximum_damage"] == 43
    assert "君王之剑" in "、".join(unconditioned["optimal"]["sequence"])
    typical = [r for r in rows if not r["metadata"].get("scale_exception")]
    assert len(typical) == 24 and all(
        20 <= r["metadata"]["deck_size"] <= 40
        and 5 <= r["metadata"]["relic_count"] <= 20
        for r in typical
    )


def test_four_complete_new_examples(rows: list[dict[str, Any]]) -> None:
    examples = [
        json.loads(s)
        for s in (real.OUTPUT_DIR / "real_examples.jsonl").read_text().splitlines()
    ]
    assert len(examples) == 5
    assert [r["split"] for r in examples] == ["train", "train", "train", "exam", "exam"]
    assert {r["metadata"]["character"] for r in examples} >= {"Regent", "Necrobinder"}
    rarities = {
        real_rarity.database()[k]["rarity"]
        for r in examples
        for k in r["metadata"]["hand_card_ids"]
    }
    assert rarities >= {"Ancient", "Event", "Curse", "Status", "Quest"}
    by_id = {r["id"]: r for r in rows}
    assert all(row == by_id[row["id"]] for row in examples)


def test_cached_sampling_cpu_and_generate_api(
    rows: list[dict[str, Any]],
    runs: dict[tuple[str, str, int], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def forbidden(_: Any) -> Any:
        raise AssertionError("测试不可重跑Teacher")

    monkeypatch.setattr(real, "_harvest", forbidden)
    assert len(real._collect(real.OUTPUT_DIR)) == 48 and real.WORKERS <= 10
    assert all(r["metadata"]["cpu_threads"] == 1 for r in runs.values())
    monkeypatch.setattr(curriculum, "scan", lambda _: (list(runs.values()), []))
    monkeypatch.setattr(curriculum, "_choose", lambda *_: copy.deepcopy(rows))
    audit = json.loads((real.OUTPUT_DIR / "real_rarity_trajectory.json").read_text())
    monkeypatch.setattr(real_rarity, "trajectory_audit", lambda _: audit)
    result = real.generate(tmp_path)
    assert result["train"] == 15 and result["exam"] == 10
    assert result["two_source_questions"] >= 13 and result["maximum_questions"] == 8
    assert all(
        (tmp_path / f).exists()
        for f in (
            "real_train.jsonl",
            "real_exam.jsonl",
            "real_rollouts.jsonl",
            "real_examples.jsonl",
            "real_stats.json",
        )
    )
