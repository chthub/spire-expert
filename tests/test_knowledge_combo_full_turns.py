"""第二层全量：完整树、三数值变体、比例、手牌隔离与原生重新建局。"""

from __future__ import annotations

import gzip
import json
from collections import Counter, deque
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.combo import full_turns as full
from datagen.knowledge.combo import turn_explain as explanation
from datagen.knowledge.combo import turn_support as support
from datagen.knowledge.combo import turns


def _spec(character: str = "Ironclad", hand: list[str] | None = None) -> dict[str, Any]:
    return {
        "split": "train",
        "group_id": 17,
        "character": character,
        "hand": hand
        or ["BASH", "STRIKE_IRONCLAD", "IRON_WAVE", "DEFEND_IRONCLAD", "BARRICADE"],
        "primary": "BASH",
        "mechanism": "攻击与状态",
        "variation_group": "test-group",
        "seed": 1911111,
        "constraint": False,
        "parameters": [
            {
                "energy": 3,
                "stars": 3,
                "enemy_block": 2,
                "player_powers": {"STRENGTH": 2 * v, "DEXTERITY": v, "FOCUS": v},
                "enemy_powers": {},
                "player_hp": 60 - 5 * v,
                "player_max_hp": 80,
                "frost_orbs": 1 if character == "Defect" else 0,
            }
            for v in range(3)
        ],
    }


@pytest.fixture(scope="module")
def sample(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    directory = tmp_path_factory.mktemp("full_turns")
    stats = full.generate(directory, workers=2, train_count=30, exam_count=15)
    rows = [
        json.loads(line)
        for split in ("train", "exam")
        for line in (directory / f"turns_{split}.jsonl").read_text().splitlines()
    ]
    return directory, stats, rows


def test_hand_key_merges_upgrade_order_but_preserves_multiplicity() -> None:
    assert full.hand_key(["BASH+1", "INJURY", "BASH"]) == full.hand_key(
        ["BASH", "BASH", "INJURY"]
    )
    assert full.hand_key(["BASH", "BASH"]) != full.hand_key(["BASH"])


def test_catalog_keeps_all_535_and_ten_rarities() -> None:
    data = full.catalog()
    assert len(data["availability"]["usable_card_ids"]) == 535
    assert len(data["rarities"]) == 10
    assert set(data["shapes"]) == set(data["availability"]["usable_card_ids"])
    assert support.allowed_for_character("CALTROPS", "Silent")
    assert not support.allowed_for_character("CALTROPS", "Defect")
    for n in (75, 500, 10000):
        assert sum(full._targets(n).values()) == n


def test_native_context_preserves_complete_card_instances() -> None:
    spec = _spec()
    state, fixture, initial = full.build_state(spec, 1)
    native = turns.ENGINE.build_scenario_state(**fixture)
    assert full._card_signature(
        turns.ENGINE.state_to_dict(native)
    ) == full._card_signature(initial)
    assert state.game_version == "v0.111.0"
    assert initial["player"]["energy"] == 3
    assert turns._powers(initial["player"])["STRENGTH"] == 2
    assert len(initial["deck"]["hand"]) == 5
    assert len(initial["deck"]["draw_pile"]) == 16
    assert "rng" not in initial and "rng_counters" not in initial


def test_complete_optimum_matches_independent_native_bfs() -> None:
    spec = _spec()
    state, _, initial = full.build_state(spec, 0)
    queue = deque([(state, [])])
    outcomes = []
    while queue:
        node, actions = queue.popleft()
        wire = turns.ENGINE.state_to_dict(node)
        if not node.pending_choice():
            outcomes.append(
                {
                    "actions": actions,
                    "damage": 5000 - wire["encounter"][0]["hp"],
                    "block": wire["player"]["block"],
                }
            )
        for action in node.legal_actions():
            if action["action"] not in {"play", "choose"}:
                continue
            child = node.clone()
            child.apply_step(action)
            queue.append((child, [*actions, action]))
    row, _ = full._make_variant(spec, 0)
    best = max(o["damage"] for o in outcomes)
    optimal = [o for o in outcomes if o["damage"] == best]
    assert row["answer"]["总伤害"] == best
    assert row["metadata"]["optimal_solutions_sha256"] == full._solution_digest(optimal)
    assert initial["player"].get("cards_played_this_turn", [0] * 5) == [0] * 5


def test_legal_random_branch_rejects_entire_group() -> None:
    spec = _spec("Defect", ["TEMPEST", "HOTFIX", "DEFEND_DEFECT", "BUFFER", "LEAP"])
    for parameter in spec["parameters"]:
        parameter.update(energy=4, frost_orbs=0)
    result = full._generate_group(spec)
    assert not result["ok"]
    assert "整树不完整" in result["reason"]
    assert "rows" not in result


def test_node_guard_never_becomes_maximum(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(full, "MAX_NODES", 1)
    result = full._generate_group(_spec())
    assert not result["ok"] and "max_nodes" in result["reason"]


def test_small_generation_and_real_reserve(
    sample: tuple[Path, dict[str, Any], list[dict[str, Any]]],
) -> None:
    directory, stats, rows = sample
    assert (
        stats["train"] == 30 and stats["exam"] == 15 and stats["global_complete"] == 45
    )
    assert stats["extra_exam_candidates"] >= 15
    assert len(rows) == 45
    keys = {
        split: {
            r["metadata"]["hand_combination_key"] for r in rows if r["split"] == split
        }
        for split in ("train", "exam")
    }
    assert not keys["train"] & keys["exam"]
    assert not (keys["train"] | keys["exam"]) & full._preview_hands()
    assert Counter(
        r["metadata"]["character"] for r in rows if r["split"] == "train"
    ) == Counter(dict.fromkeys(support.CHARACTERS, 6))
    reserves = [
        json.loads(line)
        for line in (directory / "turns_exam_candidates.jsonl").read_text().splitlines()
    ]
    assert not {r["metadata"]["hand_combination_key"] for r in reserves} & (
        keys["train"] | keys["exam"]
    )
    assert set(stats["train_card_appearances"]) == set(
        full.catalog()["availability"]["usable_card_ids"]
    )
    for split in ("train", "exam"):
        dist = stats["rarities"][split]
        assert sum(dist["actual_slots"].values()) == stats[split] * 5
        assert dist["maximum_absolute_slot_deviation"] <= 3
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        m = row["metadata"]
        groups.setdefault(m["variation_group"], []).append(row)
        assert row["layer"] == 2 and m["preview_only"] is False
        assert len(m["hand_card_ids"]) == 5
        assert m["search"]["global_complete"] and not m["search"]["play_limit_reached"]
        assert row["messages"][1]["content"] == row["question"]
        assert row["messages"][2]["content"] == (
            row["answer_text"]
            if row["split"] == "train"
            else json.dumps(row["answer"], ensure_ascii=False)
        )
        number = row["format_options"]["number"]
        assert (
            "给出一种" not in number["question"]
            and "只回答一个整数" in number["question"]
        )
        assert (
            type(number["answer"]) is int
            and number["answer"] == row["answer"]["总伤害"]
        )
        for cid in m["hand_card_ids"]:
            assert support.allowed_for_character(cid.split("+", 1)[0], m["character"])
        if m["minimum_block"]:
            assert m["constraint_damage_cost"] > 0
        ref = m["all_optimal_solutions_ref"]
        with gzip.open(directory / ref["path"], "rt") as stream:
            evidence = json.load(stream)["evidence"][ref["variation_index"]]
        assert (
            full._solution_digest(evidence["all_optimal_solutions"])
            == m["optimal_solutions_sha256"]
        )
        assert all(
            proof.get("verified")
            or (
                proof.get("damage_formula_verified")
                and proof.get("block_formula_verified")
            )
            for proof in m["calculation_proofs"]
        )
        assert all(
            text not in row["answer_text"]
            for text in ("＋力量0", "＋活力0", "＋敏捷0", "1击共")
        )
    assert all(len(g) == 3 for g in groups.values())
    assert all(
        len(
            {
                (r["answer"]["总伤害"], r["metadata"]["engine_result"]["block"])
                for r in g
            }
        )
        >= 2
        for g in groups.values()
    )


def test_independent_replay_and_tampered_cache(
    sample: tuple[Path, dict[str, Any], list[dict[str, Any]]],
) -> None:
    for ch in support.CHARACTERS:
        row = next(r for r in sample[2] if r["metadata"]["character"] == ch)
        result = full.replay_record(row)
        assert result["ok"], result
        bad = json.loads(json.dumps(row))
        bad["metadata"]["engine_result"]["damage"] += 1
        assert not full.replay_record(bad)["ok"]


def test_prompt_discloses_public_history_intent_and_pet_maximum() -> None:
    spec = _spec(
        "Necrobinder", ["UNLEASH", "BODYGUARD", "FEAR", "SACRIFICE", "PROTECTOR"]
    )
    _, _, initial = full.build_state(spec, 0)
    prefix = full._prefix(initial)
    assert "战斗第1回合" in prefix and "所有历史计数均从0开始" in prefix
    assert "奥斯提生命1/1" in prefix and "当前公开意图：攻击12" in prefix
    assert "金币99" in prefix and "生命5000/5000" in prefix


def test_monster_choice_status_text_does_not_claim_a_hand_passive() -> None:
    spec = _spec(hand=["SLOTH", "BASH", "IRON_WAVE", "STRIKE_IRONCLAD", "NORMALITY"])
    _, _, initial = full.build_state(spec, 0)
    faces = {
        support.canonical(c["id"]): full._full_card_face(c)
        for c in initial["deck"]["hand"]
    }
    assert "在知识恶魔的诅咒选择中" in faces["SLOTH"]
    assert "单纯持在手牌中不会施加该状态" in faces["SLOTH"]
    assert "知识恶魔" not in faces["NORMALITY"]


def test_resume_keeps_all_groups_without_new_search(
    sample: tuple[Path, dict[str, Any], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory, _, _ = sample
    before = sorted(str(p) for p in (directory / "turns_evidence").glob("*/*.json.gz"))

    def reject_submit(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("完整检查点不应重新提交搜索")

    monkeypatch.setattr(full.ProcessPoolExecutor, "submit", reject_submit)
    resumed = full.generate(directory, workers=1, train_count=30, exam_count=15)
    assert (
        resumed["train"] == 30
        and resumed["exam"] == 15
        and resumed["extra_exam_candidates"] == 15
    )
    assert (
        sorted(str(p) for p in (directory / "turns_evidence").glob("*/*.json.gz"))
        == before
    )


@pytest.mark.parametrize("double", [False, True])
def test_native_damage_composes_weak_vulnerable_before_one_floor(double: bool) -> None:
    native, _ = support.native_state(["STRIKE_IRONCLAD+1"], "Ironclad", 918721)
    powers = {"WEAK": 1, **({"DOUBLE_DAMAGE": 1} if double else {})}
    state = support.reorder_native(native, ["STRIKE_IRONCLAD+1"], powers=powers)
    state = turns._apply_conditions(state, {"enemy_powers": {"VULNERABLE": 1}})
    action = next(a for a in state.legal_actions() if a["action"] == "play")
    _, step = turns._execute_checked(state, action, False)
    factors = [("0.75", Fraction(3, 4)), ("1.5", Fraction(3, 2))] + (
        [("2", Fraction(2))] if double else []
    )
    value, text = explanation.damage_math(9, "9", factors)
    assert value == step["damage_trace"][0]["final_damage"] == (20 if double else 10)
    assert "最后统一向下取整" in text
    assert ("20.25" if double else "10.125") in text
    # 逐层floor会得到18/9，与原生20/10不同。
    assert value != (18 if double else 9)


def test_fiend_fire_exact_intermediate_and_identity_math() -> None:
    assert explanation.damage_math(7, "7", []) == (7, "7")
    value, text = explanation.damage_math(9, "（7＋力量2）", [("1.5", Fraction(3, 2))])
    assert value == 13 and "＝13.5，最后统一向下取整为13" in text
    hand = ["FIEND_FIRE"] + ["STRIKE_IRONCLAD"] * 4
    native, _ = support.native_state(hand, "Ironclad", 918722)
    state = support.reorder_native(native, hand, powers={"STRENGTH": 2})
    state = turns._apply_conditions(state, {"enemy_powers": {"VULNERABLE": 1}})
    action = next(
        a
        for a in state.legal_actions()
        if a["action"] == "play" and a["card_index"] == 0
    )
    _, step = turns._execute_checked(state, action, False)
    rendered, _ = explanation.explain([step])
    assert "13.5" in rendered and "向下取整为13" in rendered
    assert "每次7＝7" not in rendered


def test_blocked_fallback_has_natural_damage_units() -> None:
    spec = _spec(
        "Necrobinder",
        ["PROTECTOR", "BODYGUARD", "FEAR", "SACRIFICE", "DEFEND_NECROBINDER"],
    )
    state, _, _ = full.build_state(spec, 0)
    action = next(
        a
        for a in state.legal_actions()
        if a["action"] == "play" and a["card_index"] == 0
    )
    _, step = turns._execute_checked(state, action, True)
    text, _ = full.explain_trace([step])
    assert "实际造成9点伤害" in text
    assert "实际损失" not in text and "点伤害点伤害" not in text


@pytest.mark.parametrize("style", ["natural", "number", "json"])
def test_frozen_text_revision_preserves_parent_formats_and_physics(
    sample: tuple[Path, dict[str, Any], list[dict[str, Any]]], style: str
) -> None:
    original = json.loads(
        json.dumps(
            next(
                r for r in sample[2] if r["split"] == "train" and r["id"].endswith("_2")
            )
        )
    )
    original["metadata"]["response_format"] = style
    original["metadata"]["canonical_question_hash"] = "unchanged-semantic-id"
    original["question"] = original["question"].replace("+", "（升级）")
    original["messages"][1]["content"] = original["question"]
    if style == "natural":
        original["response_answer"] = original["answer_text"]
    elif style == "number":
        original["response_answer"] = original["answer"]["总伤害"]
        original["messages"][2]["content"] = str(original["response_answer"])
    else:
        original["response_answer"] = {"总伤害": original["answer"]["总伤害"]}
        original["messages"][2]["content"] = json.dumps(
            original["response_answer"], ensure_ascii=False
        )
    result = full._rewrite_frozen_row(original, "每次13.5最后统一向下取整为13。", [])
    assert full._physical_record(result) == full._physical_record(original)
    assert result["metadata"]["response_format"] == style
    assert result["metadata"]["canonical_question_hash"] == "unchanged-semantic-id"
    assert "（升级）" not in result["question"]
    assert result["question"] == result["messages"][1]["content"]
    if style == "natural":
        assert (
            result["response_answer"]
            == result["answer_text"]
            == result["messages"][2]["content"]
        )
    else:
        assert result["response_answer"] == original["response_answer"]
        assert result["messages"][2] == original["messages"][2]


def test_negative_damage_is_floored_then_clamped_like_native() -> None:
    native, _ = support.native_state(["STRIKE_IRONCLAD"], "Ironclad", 918723)
    state = support.reorder_native(
        native, ["STRIKE_IRONCLAD"], powers={"STRENGTH": -8, "WEAK": 1}
    )
    state = turns._apply_conditions(state, {"enemy_powers": {"VULNERABLE": 1}})
    action = next(a for a in state.legal_actions() if a["action"] == "play")
    _, step = turns._execute_checked(state, action, False)
    text, _ = explanation.explain([step])
    assert step["damage_trace"][0]["final_damage"] == 0
    assert "＝-2.25" in text and "向下取整为-3" in text and "伤害下限为0" in text


def test_invalid_job_sizes_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        full.generate(tmp_path, workers=33)
    with pytest.raises(ValueError):
        full.generate(tmp_path, workers=1, train_count=14, exam_count=15)
