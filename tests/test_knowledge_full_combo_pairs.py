"""全量层1/4：原生确定性、全网格编码、分片准入与回放。"""

import copy
import json

import pytest

from datagen.knowledge.combo import SYSTEM, pairs
from datagen.knowledge.combo import full_pairs as full


@pytest.fixture(scope="module", autouse=True)
def init_native():
    full._init(pairs.audit_availability()["roles"])


def fixture(a="TWIN_STRIKE", b="VAJRA", kind="card_relic", mode="play"):
    return {
        "kind": kind,
        "a": a,
        "b": b,
        "character": "Ironclad",
        "mode": mode,
        "probe": [],
        "fixed_hand": None,
        "end_turn": False,
        "trigger": "single_play",
        "numeric": {},
        "extra_hand": [],
        "draw_fillers": 0,
        "layout": True,
    }


def test_complete_grid_denominators_and_form_endpoints():
    assert full.PLAN == {
        "card_relic": 354620,
        "card_status": 8330,
        "card_card": 1416100,
        "relic_relic": 132759,
    }
    assert full.TOTAL == 1911809
    assert len(full._POOL) == 1190
    assert len(full._RELICS) == 298
    for kind, n in full.PLAN.items():
        for i in (0, n - 1):
            assert full.grid_spec(kind, i)["kind"] == kind


def test_random_generation_is_unmeasurable_not_zero():
    result = full.measure_full(fixture("INFERNAL_BLADE"))
    assert result["ok"] is False
    assert result["reason"] == "随机分支未展开"
    assert "nonzero" not in result


def test_random_starting_cost_is_rejected():
    result = full.measure_full(fixture(b="SNECKO_EYE"))
    assert not result["ok"]
    assert result["reason"] == "随机分支未展开"


def test_public_native_pins_allow_fixed_draw():
    spec = fixture("BACKFLIP")
    spec["draw_fillers"] = 3
    result = full.measure_full(spec)
    assert result["ok"]
    assert result["cells"]["AB"]["Y"]["focus_known_drawn"] == 2
    assert result["cells"]["AB"]["opening"]["known_draw"] == ["WOUND"] * 3
    cs, wire = full._prepare(spec, True, True, full.SCREEN_SEED)
    assert wire["deck"]["pinned_top"] == [0, 1, 2]
    assert cs.draw_pile_knowledge()["deferred_draw_order"]


def test_unknown_order_rejected_on_belief_view():
    spec = fixture("BACKFLIP")
    spec.update(draw_cards=["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"], known_draw=False)
    result = full.measure_full(spec)
    assert not result["ok"]
    assert result["reason"] == "未知牌序不可测"


def test_initial_shuffle_is_exhausted_not_just_seed_replayed():
    proof = full._prove_initial_order(
        ("INFLAME", "TWIN_STRIKE"), (), "Ironclad", full.SCREEN_SEED
    )
    assert proof == {"permutations": 2, "covered": 2}


def test_relic_upgrade_keeps_same_actor():
    result = full.measure_full(fixture("ABRASIVE", "BELLOWS"))
    assert result["ok"]
    assert not result["legality"]
    assert result["cells"]["AB"]["opening"]["hand"][0]["card"] == "ABRASIVE+1"


def test_inert_alias_legality_never_forces_play():
    result = full.measure_full(fixture("SLOTH", "CLASH", "card_card", "object"))
    assert result["ok"] and result["legality"]
    assert result["cells"]["B"]["Y"]["focus_playable"] == 1
    assert result["cells"]["AB"]["Y"]["focus_playable"] == 0
    assert all(not c["actions"] for c in result["cells"].values())


def test_unupgradable_request_is_failure_not_zero():
    result = full.measure_full(fixture("WOUND+1"))
    assert not result["ok"]
    assert result["reason"] == "不可升级请求"


def test_row_real_replay_mc_unique_and_messages_synchronized():
    result = full.measure_full(fixture())
    assert result["ok"]
    group = full._group(result["spec"])
    for layer in (1, 4):
        for split in ("train", "exam"):
            row = full._make_row(result, "enemy_hp_loss", group, 0, split, layer)
            assert full.replay_record(row)["ok"]
            assert row["messages"][0]["content"] == SYSTEM
            assert row["question"] == row["messages"][1]["content"]
            assert row["metadata"]["preview_only"] is False
            assert row["metadata"]["hand_card_ids"] == ["TWIN_STRIKE"]
            assert row["metadata"]["explanation_mode"]
            if split == "exam":
                assert row["messages"][-1]["content"] == json.dumps(
                    row["answer"], ensure_ascii=False
                )
            if layer == 4:
                assert row["metadata"]["mc_kind"] == "entity"
                assert (
                    sum(o["interaction"] != 0 for o in row["metadata"]["options"]) == 1
                )
                assert (
                    sum(o["interaction"] == 0 for o in row["metadata"]["options"]) == 3
                )
                assert sum(o["correct"] for o in row["metadata"]["options"]) == 1
            tampered = copy.deepcopy(row)
            tampered["answer"]["结果"] += 1
            assert not full.replay_record(tampered)["ok"]


def test_hand_key_ignores_order_upgrade_and_preserves_multiplicity():
    assert full.hand_key(["SLOTH_STATUS", "CLASH+1"]) == full.hand_key(
        ["CLASH", "SLOTH"]
    )
    assert full.hand_key(["CLASH"] * 2) != full.hand_key(["CLASH"])


def test_old_strategy_shards_cannot_be_reused(tmp_path):
    root = tmp_path / "_pairs_shards"
    root.mkdir()
    (root / "card_relic_00000000_00004000.counts.json").write_text("{}")
    with pytest.raises(ValueError, match="策略失效"):
        full.scan_grid(tmp_path, workers=1)


def test_four_cell_formula_omits_zero_terms():
    assert full._decomposition({"0": 0, "A": 10, "B": 0, "AB": 12}) == "10＋2＝12"
    assert full._decomposition({"0": 0, "A": 0, "B": 0, "AB": 0}) == ""
    assert full._decomposition({"0": 0, "A": 7, "B": 0, "AB": 7}) == ""


def test_numeric_fallback_is_interaction_and_hand_capacity_formula():
    spec = fixture("WOUND", "BLADE_DANCE+1", "card_card", "object")
    spec.update(
        post_start_objects=True,
        extra_hand=["WOUND"] * 6,
        background_relics=["LANTERN"],
        trigger="coverage_handcap",
    )
    result = full.measure_full(spec)
    assert result["ok"] and result["nonzero"]["focus_new_hand:SHIV:0"] == -1
    row = full._make_row(
        result, "focus_new_hand:SHIV:0", full._group(spec), 0, "train", 4
    )
    assert row["metadata"]["mc_kind"] == "numeric"
    assert row["metadata"]["mc_fallback_reason"]
    assert row["metadata"]["mc_numeric_target"] == "interaction"
    assert row["metadata"]["explanation_mode"] == "hand_capacity_formula"
    assert full.replay_record(row)["ok"]


def test_damage_fraction_rounding_is_explicit():
    result = full.measure_full(fixture("TWIN_STRIKE", "虚弱", "card_status"))
    assert result["ok"]
    row = full._make_row(
        result, "enemy_hp_loss", full._group(result["spec"]), 0, "train", 1
    )
    assert row["metadata"]["explanation_mode"] == "public_damage_formula"
    assert "向下取整" in row["answer_text"]
    assert "（升级）" not in row["question"] + row["answer_text"]


def test_explicit_readonly_legality_can_measure_all_false():
    spec = fixture("MIDNIGHT", "ANCHOR")
    assert not full.measure_full(spec)["ok"]
    spec.update(force_legality=True, query_instance_count=True)
    result = full.measure_full(spec)
    assert result["ok"] and result["legality"]
    assert all(
        cell["Y"]["focus_playable"] == 0 and not cell["actions"]
        for cell in result["cells"].values()
    )


def test_damage_multipliers_combine_before_one_final_floor():
    spec = fixture("STRIKE_REGENT+1", "虚弱", "card_status")
    spec["numeric"] = {
        "existing_power": {"owner": "enemy", "name": "VULNERABLE", "amount": 1}
    }
    result = full.measure_full(spec)
    assert result["ok"]
    assert result["cells"]["AB"]["Y"]["focus_enemy_hp_loss"] == 10
    row = full._make_row(result, "enemy_hp_loss", full._group(spec), 0, "train", 1)
    assert row["metadata"]["explanation_mode"] == "public_damage_formula"
    assert "81/8" in row["answer_text"]
    assert "向下取整为10" in row["answer_text"]


def test_pinned_indices_are_not_cards_and_single_public_return_is_deterministic():
    cs = pairs._build(
        ["SHINING_STRIKE"], ["WHISPERING_EARRING"], "Regent", full.SCREEN_SEED
    )
    wire = pairs._checked_wire(cs)
    assert wire["deck"]["pinned_top"] == [0]
    spec = fixture("SHINING_STRIKE", "WHISPERING_EARRING")
    spec["character"] = "Regent"
    spec["layout"] = False
    result = full.measure_full(spec)
    assert result["ok"] and result["legality"]
    assert result["nonzero"]["focus_playable"] == -1
    variants, why = full._variants(result)
    assert len(variants) == 3, why
    assert [r["cells"]["AB"]["Y"]["focus_playable"] for r, _ in variants] == [0, 1, 2]
    assert [r["cells"]["A"]["Y"]["focus_playable"] for r, _ in variants] == [1, 2, 3]
    assert all(r["nonzero"]["focus_playable"] == -1 for r, _ in variants)


def test_public_gold_orb_absence_and_explicit_capacity_roundtrip():
    result = full.measure_full(fixture("STRIKE_IRONCLAD", "VAJRA"))
    assert result["ok"]
    opening = result["cells"]["AB"]["opening"]
    assert opening["gold"] == 99 and opening["orb_slots"] == 0
    spec = fixture("STORM", "TANK", "card_card")
    spec["numeric"] = {"copies_a": 2, "energy": 12, "orb_slots": 10}
    result = full.measure_full(spec)
    assert result["ok"], result
    assert result["cells"]["AB"]["opening"]["orb_slots"] == 10
    assert result["cells"]["AB"]["Y"]["orb_count:Lightning"] == 3


def test_visible_hand_quantity_enters_actual_four_cell_values():
    spec = fixture("ALL_FOR_ONE", "SPOILS_OF_BATTLE", "card_card")
    spec.update(character="Regent", layout=False)
    result = full.measure_full(spec)
    assert result["ok"]
    variants, why = full._variants(result)
    assert len(variants) == 3, why
    assert [r["cells"]["AB"]["Y"]["hand_count"] for r, _ in variants] == [2, 3, 4]
    assert [r["cells"]["0"]["Y"]["hand_count"] for r, _ in variants] == [2, 3, 4]


def test_native_reboot_4_6_supply_plateau_and_evidence_replay():
    spec = fixture("STRIKE_IRONCLAD", "REBOOT", "card_card")
    spec.update(character="Defect", layout=False)
    original = full.measure_full(spec)
    row = full._make_row(original, "hand_count", full._group(spec), 0, "train", 1)
    additions, failures = full.supplement_draw_platform(row)
    assert len(additions) == 1, failures
    candidate = additions[0]
    assert full._scalar(original, "hand_count") == full._scalar(candidate, "hand_count")
    proof = candidate["platform_evidence"]
    assert all(
        (
            c["base_request"],
            c["candidate_request"],
            c["available"],
            c["slots"],
            c["obtained"],
        )
        == (4, 6, 1, 10, 1)
        for c in proof["cells"]
    )
    assert all(c["native_upgraded"] == [False, True] for c in proof["cells"])
    new = full._make_row(candidate, "hand_count", full._group(spec), 1, "train", 1)
    assert "min(4,1,10)与min(6,1,10)都为1" in new["answer_text"]
    assert full.replay_record(new)["ok"]
    new["metadata"]["platform_evidence"]["cells"][0]["available"] = 9
    assert not full.replay_record(new)["ok"]


def test_platform_rejects_random_shuffle_and_no_draw_gate():
    spec = fixture("STRIKE_IRONCLAD", "REBOOT", "card_card")
    spec.update(layout=False, extra_hand=["WOUND"])
    random = full.measure_full(spec)
    assert not random["ok"] and random["reason"] in {"未知牌序不可测", "随机分支未展开"}
    spec = fixture("BATTLE_TRANCE", "REBOOT", "card_card")
    spec["layout"] = False
    original = full.measure_full(spec)
    upgraded = copy.deepcopy(spec)
    upgraded["b"] = "REBOOT+1"
    candidate = full.measure_full(upgraded)
    assert original["ok"] and candidate["ok"]
    assert full._draw_request_platform(original, candidate, "hand_count") is None


def test_power_localization_and_native_auto_moved_card_references():
    spec = fixture("SHINING_STRIKE", "WHISPERING_EARRING")
    spec.update(character="Regent", layout=False)
    result = full.measure_full(spec)
    row = full._make_row(result, "focus_playable", full._group(spec), 0, "train", 1)
    assert not row["metadata"]["hand_card_ids"]
    assert "SHINING_STRIKE" in row["metadata"]["card_ids"]
    row["metadata"]["card_ids"] = []
    row["question"] += '敌人的Temporary Strength Down最终层数；计数{"counter": 1}。'
    answer = copy.deepcopy(row["answer"])
    assert full.repair_visible_compatibility(row)
    assert "临时力量降低" in row["question"] and "计数1" in row["question"]
    assert "counter" not in row["question"] and "Temporary" not in row["question"]
    assert row["messages"][1]["content"] == row["question"]
    assert "SHINING_STRIKE" in row["metadata"]["card_ids"] and row["answer"] == answer


def test_shared_card_owner_and_current_role_pure_cached_render(monkeypatch):
    full._text_init()
    assert full._name("DEFEND_SILENT") == "静默猎手的防御"
    assert full._name("DEFEND_REGENT+1") == "储君的防御+"
    spec = fixture("DEFEND_SILENT", "DEFEND_REGENT", "card_card")
    spec["character"] = "Regent"
    result = full.measure_full(spec)
    assert result["ok"]
    row = full._make_row(result, "hand_count", full._group(spec), 0, "train", 1)
    row["metadata"].pop("identity_render_version", None)
    for field in ("question", "answer_text"):
        row[field] = (
            row[field]
            .replace("静默猎手的防御", "防御")
            .replace("储君的防御", "防御")
            .replace("当前角色：储君。\n", "")
        )

    def no_native(*args, **kwargs):
        raise AssertionError("文本重渲染不允许调用物理测量")

    monkeypatch.setattr(full, "measure_full", no_native)
    monkeypatch.setattr(full, "_entity_options", no_native)
    new = full.rerender_cached_identity(row)
    assert "当前角色：储君。" in new["question"]
    assert "静默猎手的防御" in new["question"] and "储君的防御" in new["question"]
    assert "不打出前面的静默猎手的防御" in new["answer_text"]
    assert new["answer"] == row["answer"]
    assert new["metadata"]["four_cells"] == row["metadata"]["four_cells"]
    assert full.rerender_cached_identity(new) == new


def test_cached_entity_option_same_name_distinct_owners():
    full._text_init()
    row = {
        "id": "ui-only",
        "question": "A. 防御。该候选的初始差异：初始手牌各槽为1.防御（前置，费用1）、2.防御（目标，费用1）。",
        "metadata": {
            "full_spec": {
                "kind": "card_card",
                "a": "DEFEND_SILENT",
                "b": "DEFEND_DEFECT",
            },
            "public_counterfactual_initials": {},
        },
    }
    text = full._cached_identity_description(
        row, {"label": "A", "entity": "DEFEND_SILENT"}
    )
    assert "1.静默猎手的防御（前置" in text
    assert "2.故障机器人的防御（目标" in text
