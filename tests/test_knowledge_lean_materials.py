"""第二批材料：正常建牌、真实执行、源码隔离与输入成本。"""

from __future__ import annotations

import ast
import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from datagen.knowledge import lean_materials as lean
from datagen.knowledge import source
from datagen.knowledge.lean_checks import SCENARIO_KEYS, run_check


@pytest.fixture(scope="module")
def materials():
    lean.prepare_materials.cache_clear()
    original_build = lean.ENGINE.build_scenario_state
    calls = []

    def build(**kwargs):
        assert kwargs["game_version"] == "v0.111.0"
        calls.append(kwargs)
        return original_build(**kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("材料不得通过wire或state_from_dict构造/恢复数值")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lean.ENGINE, "build_scenario_state", build)
        for name in ("state_from_dict", "state_from_json", "state_from_wire"):
            if hasattr(lean.ENGINE, name):
                patch.setattr(lean.ENGINE, name, forbidden)
        result = lean.prepare_materials()
    assert calls
    return result


def test_fixed_twenty_new_entities_and_schema(materials):
    expected = {i for ids in lean.IDS.values() for i in ids}
    assert len(materials) == 20
    assert {m["entity_id"] for m in materials} == expected
    assert Counter(m["category"] for m in materials) == {
        "cards": 10,
        "relics": 5,
        "potions": 2,
        "monsters": 3,
    }
    old = {i for ids in source.SUPPORTED_ENTITIES.values() for i in ids}
    assert not expected & old
    required = {
        "entity_id",
        "category",
        "name_zh",
        "name_en",
        "description",
        "facts",
        "evidence",
        "check_catalog",
        "rule_seeds",
        "notes",
    }
    assert all(required <= m.keys() for m in materials)
    assert all(m["name_zh"] and m["name_en"] and m["description"] for m in materials)
    assert all(m["notes"]["game_version"] == "v0.111.0" for m in materials)
    assert not any(m["notes"].get("check_failures") for m in materials)


@pytest.mark.parametrize("entity_id", [i for ids in lean.IDS.values() for i in ids])
def test_evidence_is_clean_versioned_and_bounded(materials, entity_id):
    material = next(m for m in materials if m["entity_id"] == entity_id)
    assert material["evidence"]
    for e in material["evidence"]:
        assert 1 <= e["start_line"] <= e["end_line"]
        path = lean.ROOT / e["path"]
        assert path.is_file()
        assert e["end_line"] <= len(path.read_text().splitlines())
        assert e["code"].strip() and len(e["code"]) < 8000
        tokens = source.scan_rust(e["code"])
        assert not any(t.kind == "comment" for t in tokens)
        assert "V0_113_" not in e["code"] and "V0_107_" not in e["code"]
        joined = "".join(t.text for t in tokens if t.kind == "code")
        assert "#[cfg(test)]" not in joined and "#[test]" not in joined
        source._pairs(source._tokens(e["code"]))


def test_evidence_ids_and_rule_references_are_local_and_unambiguous(materials):
    all_ids = [e["id"] for m in materials for e in m["evidence"]]
    assert len(all_ids) == len(set(all_ids))
    assert sum(r["hidden"] for m in materials for r in m["rule_seeds"]) >= 5
    for material in materials:
        assert len(material["rule_seeds"]) == 2
        evidence_ids = {e["id"] for e in material["evidence"]}
        check_ids = {c["id"] for c in material["check_catalog"]}
        for seed in material["rule_seeds"]:
            assert set(seed["evidence_ids"]) <= evidence_ids
            assert set(seed["check_ids"]) <= check_ids
            if seed["verification"] == "仅复核":
                assert seed["check_ids"] == []
            else:
                assert seed["check_ids"], "空检查目录不得写成执行证据"


@pytest.mark.parametrize("entity_id", [i for ids in lean.IDS.values() for i in ids])
def test_every_catalog_spec_replays_with_generic_runner(materials, entity_id):
    material = next(m for m in materials if m["entity_id"] == entity_id)
    if entity_id == "DOWSING":
        assert material["check_catalog"] == []
        return
    assert material["check_catalog"]
    for c in material["check_catalog"]:
        assert c["id"] == c["spec"]["id"]
        assert set(c["spec"]["scenario"]) <= SCENARIO_KEYS
        assert c["spec"]["checks"]
        result = run_check(c["spec"])
        assert result["status"] == "passed", result
        assert material["facts"]["execution"][c["id"]] == {
            o["key"]: o["actual"] for o in result["observations"]
        }


def test_squeeze_actual_damage_and_preview_discrepancy(materials):
    m = next(m for m in materials if m["entity_id"] == "SQUEEZE")
    assert (m["facts"]["base"]["damage"], m["facts"]["upgraded"]["damage"]) == (25, 30)
    assert (
        m["facts"]["base"]["hand_calculated_value"],
        m["facts"]["upgraded"]["hand_calculated_value"],
    ) == (30, 36)
    assert m["notes"]["discrepancies"]
    for c in m["check_catalog"]:
        scenario = c["spec"]["scenario"]
        assert scenario["character"] == "Necrobinder"
        assert scenario["relics"] == ["BOUND_PHYLACTERY"]
    missing = copy.deepcopy(m["check_catalog"][0]["spec"])
    missing["scenario"]["relics"] = []
    missing["checks"][0]["expected"] = 0
    assert run_check(missing)["status"] == "passed"


def test_dowsing_is_quest_and_never_has_play_question(materials):
    m = next(m for m in materials if m["entity_id"] == "DOWSING")
    assert m["facts"]["card_type"] == "Quest"
    assert not m["facts"]["base"]["playable_in_fixture"]
    assert m["check_catalog"] == []
    assert all(r["verification"] == "仅复核" for r in m["rule_seeds"])
    code = "\n".join(e["code"] for e in m["evidence"])
    assert "UNPLAYABLE" in code and "tick_dowsing_quests_v0111" in code
    assert "dowsing_strips_fights" not in code
    assert "V0_113_0" not in code


def test_headbutt_distinguishes_top_from_bottom_without_index_observation(materials):
    m = next(m for m in materials if m["entity_id"] == "HEADBUTT")
    spec = m["check_catalog"][0]["spec"]
    assert len(spec["scenario"]["deck"]) > 5
    assert spec["steps"][-1] == {"op": "play", "card": "SHRUG_IT_OFF"}
    checks = {c["key"]: c for c in spec["checks"]}
    assert checks["other_draw_card"]["after"] == 3
    assert checks["other_draw_card"]["expected"] == 1
    assert checks["drawn"]["card"] == "ANGER" and checks["drawn"]["pile"] == "hand"
    assert all(c.get("field") != "index" for c in spec["checks"])
    assert run_check(spec)["status"] == "passed"


def test_potion_auto_target_and_measured_powers(materials):
    for ident, power in (
        ("WEAK_POTION", "weak_applied"),
        ("VULNERABLE_POTION", "vulnerable"),
    ):
        m = next(m for m in materials if m["entity_id"] == ident)
        assert len(m["check_catalog"]) == 1
        c = m["check_catalog"][0]
        assert c["spec"]["steps"][0] == {"op": "drink", "slot": 0}
        assert m["facts"]["execution"][c["id"]][power] == 3


def test_twig_creates_slimed_not_nonexistent_goop_id(materials):
    m = next(m for m in materials if m["entity_id"] == "TWIG_SLIME_M")
    assert m["facts"]["execution"][m["check_catalog"][0]["id"]]["slimed_created"] == 1
    assert any('name: "SLIMED"' in e["code"] for e in m["evidence"])


def test_monster_samples_are_actual_versioned_births(materials):
    for m in materials:
        if m["category"] != "monsters":
            continue
        assert [s["ascension"] for s in m["facts"]["initial_samples"]] == [0, 8, 9]
        for sample in m["facts"]["initial_samples"]:
            assert sample["initial_hp"] > 0
            assert sample["initial_move"]
        if m["entity_id"] == "TWIG_SLIME_M":
            assert all(s["initial_attack"] == [] for s in m["facts"]["initial_samples"])
            assert "没有攻击意图" in m["notes"]["hp_scope"]
        if m["entity_id"] == "FROG_KNIGHT":
            assert m["rule_seeds"][1]["verification"] == "仅复核"


def test_module_does_not_read_database_numbers_or_descriptions():
    tree = ast.parse(Path(lean.__file__).read_text())
    forbidden = {
        "vars",
        "vars_upgraded",
        "desc",
        "desc_upgraded",
        "base_damage_from_db",
    }
    assert not any(
        isinstance(n, ast.Subscript)
        and isinstance(n.slice, ast.Constant)
        and n.slice.value in forbidden
        for n in ast.walk(tree)
    )


def test_all_materials_fit_real_qwen_token_budget(materials):
    tokenizers = pytest.importorskip("tokenizers")
    path = lean.ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"
    if not path.is_file():
        pytest.skip("本地Qwen tokenizer未缓存")
    tk = tokenizers.Tokenizer.from_file(str(path))
    tk.no_truncation()
    tk.no_padding()
    counts = [
        len(
            tk.encode(
                json.dumps(
                    m, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ),
                add_special_tokens=False,
            ).ids
        )
        for m in materials
    ]
    assert all(0 < n <= 2500 for n in counts), list(
        zip([m["entity_id"] for m in materials], counts, strict=True)
    )
    assert sorted(counts)[len(counts) // 2] <= 1800
