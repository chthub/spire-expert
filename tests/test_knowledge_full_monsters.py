"""第一批116种生产敌人基础事实的全枚举、原生数值和信息边界验收。"""

from __future__ import annotations

import copy
import json
from hashlib import sha256
from typing import Any

import pytest

import datagen.knowledge.full_monsters as m

Record = dict[str, Any]


@pytest.fixture(scope="module")
def records() -> dict[str, Record]:
    return {record["id"]: record for record in m.load_records()}


def _facts(record: Record, ascension: int) -> dict[str, Record]:
    return {
        fact["key"]: fact for fact in record["facts"] if fact["ascension"] == ascension
    }


def test_inventory_accounts_for_every_enum_database_and_location_entry():
    inv = m.inventory()
    assert inv["counts"] == {
        "engine_enum": 121,
        "database": 115,
        "location_catalog": 107,
        "included": 116,
        "excluded_test_fixtures": 5,
        "database_missing": 1,
        "outside_location_catalog": 9,
        "unimplemented": 0,
        "unexplained": 0,
    }
    included = set(inv["ids"])
    excluded = {entry["id"] for entry in inv["excluded"]}
    db = json.loads((m.source.ROOT / m.DB_PATH).read_text())
    assert {row["id"] for row in db} <= included
    assert included | excluded == m._variants().keys()
    assert not included & excluded
    assert included - {row["id"] for row in db} == {"DENSE_VEGETATION_WRIGGLER"}
    assert {row["id"] for row in inv["entries"] if not row["in_location_catalog"]} == {
        "ARCHITECT",
        "BYRDPIP",
        "DECIMILLIPEDE_SEGMENT",
        "FAKE_MERCHANT_MONSTER",
        "OSTY",
        "PAELS_LEGION",
        "THE_ADVERSARY_MK_ONE",
        "THE_ADVERSARY_MK_TWO",
        "THE_ADVERSARY_MK_THREE",
    }
    assert excluded == {
        "BIG_DUMMY",
        "ONE_HP_MONSTER",
        "TEN_HP_MONSTER",
        "SINGLE_ATTACK_MOVE_MONSTER",
        "MULTI_ATTACK_MOVE_MONSTER",
    }
    for entry in [*inv["entries"], *inv["excluded"]]:
        assert entry["reason"] and entry["sources"]
    assert inv["aliases"] == []
    assert inv["base_templates"] == ["DECIMILLIPEDE_SEGMENT"]
    assert (
        inv["production_aliases"]["DENSE_VEGETATION_WRIGGLER"]
        == "DenseVegetationWriggler"
    )


def test_descriptions_contain_only_game_facts_and_pet_identity(records):
    forbidden = (
        "独立正常",
        "生产",
        "工厂",
        "模板",
        "行为树",
        "召唤闭包",
        "位置索引",
        "不含",
        "native",
        "template",
        "catalog",
        "excludes",
        "scope",
    )
    for record in records.values():
        metadata = record["metadata_source"]
        assert metadata["scope"] == {"zhs": m.SCOPE_ZH, "eng": m.SCOPE_EN}
        assert metadata["scope_reason"]
        for lang in ("zhs", "eng"):
            body = record["descriptions"][lang]["base"]
            assert not any(term in body.lower() for term in forbidden)
            assert metadata["scope"][lang] not in body
            assert metadata["scope_reason"] not in body
            assert len(body.splitlines()) == 12  # 名称/伙伴身份加11档基础数值。
        for fact in record["facts"]:
            assert "scope" not in fact and "reason" not in fact
    assert "是伙伴（宠物）" in records["OSTY"]["descriptions"]["zhs"]["base"]
    assert "is a companion (pet)" in records["OSTY"]["descriptions"]["eng"]["base"]


def test_display_kind_preserves_all_nine_non_location_entities(records):
    entries = {entry["id"]: entry for entry in m.inventory()["entries"]}
    kinds = {"普通敌人", "精英", "首领", "伙伴", "生物"}
    for ident, record in records.items():
        entry = entries[ident]
        assert record["display_kind"] in kinds
        assert record["display_kind"] == entry["display_kind"]
        assert record["category"] == "monsters"
        if ident == "OSTY":
            assert record["display_kind"] == "伙伴"
        elif not entry["in_location_catalog"]:
            assert record["display_kind"] == "生物"
        else:
            assert (
                record["display_kind"]
                == {
                    "Normal": "普通敌人",
                    "Elite": "精英",
                    "Boss": "首领",
                }[record["type"]]
            )
    assert len(set(m.OUTSIDE_LOCATIONS) & records.keys()) == 9
    assert records["NIBBIT"]["display_kind"] == "普通敌人"
    assert records["DECIMILLIPEDE_SEGMENT_FRONT"]["display_kind"] == "精英"
    assert records["AEONGLASS"]["display_kind"] == "首领"


def test_every_production_record_has_eleven_hp_ranges_and_native_checks(records):
    assert set(records) == set(m.inventory()["ids"])
    assert len(records) == 116
    for ident, record in records.items():
        assert record["category"] == "monsters"
        assert record["character"] == "shared"
        assert record["game_version"] == "v0.111.0"
        assert {
            "rarity",
            "type",
            "target",
            "metadata_source",
            "engine_build",
        } <= record.keys()
        assert record["engine_build"]["src_hash"]
        assert record["name_zh"] and record["name_en"]
        assert record["verification"]["independent_native_builds"] == 33
        assert record["verification"]["seeds"] == [20, 21, 22]
        for lang in ("zhs", "eng"):
            assert record["descriptions"][lang]["base"]
        for ascension in range(11):
            facts = _facts(record, ascension)
            assert {"hp_min", "hp_max", "initial_block"} <= facts.keys()
            low, high = facts["hp_min"]["value"], facts["hp_max"]["value"]
            assert type(low) is int and type(high) is int and 0 < low <= high
            assert facts["hp_min"]["source"]["kind"] == "engine_source"
            measured = [
                p
                for p in record["verification"]["samples"]
                if p["ascension"] == ascension
            ]
            assert {p["seed"] for p in measured} == {20, 21, 22}
            for sample in measured:
                assert low <= sample["hp"] <= high
                assert facts["initial_block"]["value"] == sample["block"]
                assert {
                    key.split(".", 1)[1]: f["value"]
                    for key, f in facts.items()
                    if key.startswith("initial_power.")
                } == sample["powers"]
        keys = [(f["key"], f["ascension"]) for f in record["facts"]]
        assert len(set(keys)) == len(keys), ident
        for fact in record["facts"]:
            assert fact["label"] and fact["source"] and 0 <= fact["ascension"] <= 10
            assert fact["key"] in {
                "hp_min",
                "hp_max",
                "hp_values",
                "initial_block",
            } or fact["key"].startswith("initial_power.")


@pytest.mark.parametrize(
    "ident,base,tough",
    [
        ("NIBBIT", (42, 46), (44, 48)),
        ("AEONGLASS", (512, 512), (535, 535)),
        ("EXOSKELETON", (24, 28), (26, 30)),
        ("ENTOMANCER", (145, 145), (165, 165)),
        ("DENSE_VEGETATION_WRIGGLER", (17, 21), (18, 22)),
        ("AXEBOT", (70, 78), (76, 86)),
    ],
)
def test_reviewed_hp_endpoints_and_v111_overrides(records, ident, base, tough):
    for ascension in range(11):
        fs = _facts(records[ident], ascension)
        assert (fs["hp_min"]["value"], fs["hp_max"]["value"]) == (
            tough if ascension >= 8 else base
        )


def test_segment_base_and_all_visual_wrappers_keep_even_spawn_domain(records):
    for ident in m.SEGMENTS:
        assert ident in records
        for ascension in range(11):
            fs = _facts(records[ident], ascension)
            expected = [46, 48, 50, 52] if ascension >= 8 else [40, 42, 44, 46]
            assert fs["hp_values"]["value"] == expected
            assert fs["hp_min"]["value"] == min(expected)
            assert fs["hp_max"]["value"] == max(expected)
            assert any(
                ref["start_line"] == 1694 for ref in fs["hp_min"]["source"]["sources"]
            )
    assert records["DECIMILLIPEDE_SEGMENT_FRONT"]["name_zh"] == "残杀千足虫（左）"
    assert records["DENSE_VEGETATION_WRIGGLER"]["name_zh"] == "扭动虫"


def test_native_group_spawns_and_legal_end_turn_do_not_skip_difficult_entities(records):
    # 所有怪物先经过单体正常构造；这里额外检查实际多体初始搭配，不伪称自然召唤轨迹。
    rosters = [
        (
            "DECIMILLIPEDE_SEGMENT_FRONT",
            "DECIMILLIPEDE_SEGMENT_MIDDLE",
            "DECIMILLIPEDE_SEGMENT_BACK",
        ),
        ("QUEEN", "TORCH_HEAD_AMALGAM"),
        ("FOGMOG", "EYE_WITH_TEETH"),
        ("FABRICATOR", "ZAPBOT", "STABBOT", "GUARDBOT", "NOISEBOT"),
        ("OVICOPTER", "TOUGH_EGG"),
    ]
    for roster in rosters:
        for ascension in (0, 8, 10):
            for seed in (27, 31):
                state = m.ENGINE.build_scenario_state(
                    seed=seed,
                    character="Ironclad",
                    game_version=m.VERSION,
                    deck=["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH"],
                    hp=80,
                    max_hp=80,
                    relics=[],
                    potions=[],
                    encounter="NIBBITS_WEAK",
                    monsters=list(roster),
                    ascension=ascension,
                )
                assert state.game_version == m.VERSION
                enemies = m.ENGINE.state_to_dict(state)["encounter"]
                assert [e["kind"] for e in enemies] == [
                    m._variants()[ident] for ident in roster
                ]
                for ident, enemy in zip(roster, enemies, strict=True):
                    fs = _facts(records[ident], ascension)
                    assert (
                        fs["hp_min"]["value"]
                        <= enemy["max_hp"]
                        <= fs["hp_max"]["value"]
                    )
                if roster[0].startswith("DECIMILLIPEDE"):
                    assert len({e["max_hp"] for e in enemies}) == 3
                    assert all(e["max_hp"] % 2 == 0 for e in enemies)
                action = next(
                    a for a in state.legal_actions() if a["action"] == "end_turn"
                )
                state.apply(action)


def test_facts_sources_have_real_paths_lines_and_file_sha(records):
    refs: dict[tuple[str, int, int], Record] = {}
    for record in records.values():
        for fact in record["facts"]:
            evidence = fact["source"]
            for ref in [evidence, *evidence.get("sources", [])]:
                refs[(ref["path"], ref["start_line"], ref["end_line"])] = ref
    assert refs
    for (path, low, high), ref in refs.items():
        raw = (m.source.ROOT / path).read_bytes()
        assert 1 <= low <= high <= len(raw.splitlines())
        assert sha256(raw).hexdigest() == ref["sha256"]
        assert ref["game_version"] == m.VERSION


def test_db_numeric_fields_are_never_used(monkeypatch, records):
    original = m.json.loads
    poisoned = 987654321

    def loads(text: str) -> Any:
        result = original(text)
        if isinstance(result, list):
            for row in result:
                if isinstance(row, dict) and row.get("id") == "NIBBIT":
                    row.update(
                        hp={"min": poisoned, "max": poisoned},
                        moves=[poisoned],
                        innate_powers=[poisoned],
                        attack_pattern=poisoned,
                    )
        return result

    monkeypatch.setattr(m.json, "loads", loads)
    fresh = m.load_records(("NIBBIT",))[0]
    assert fresh["facts"] == records["NIBBIT"]["facts"]
    assert str(poisoned) not in json.dumps(fresh)


def test_only_visible_base_values_are_retained_no_rng_draw_order_or_second_batch(
    records,
):
    forbidden = {
        "rng",
        "rng_counters",
        "rng_state",
        "draw",
        "draw_pile",
        "deck",
        "move_state",
        "ai",
        "intent_history",
        "attack_pattern",
        "behavior_tree",
    }

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            assert not forbidden & value.keys()
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for record in records.values():
        visit(record)
    assert sum(len(r["verification"]["samples"]) for r in records.values()) == 3828


def test_requested_ids_order_empty_unknown_and_fresh_records():
    assert m.load_records(()) == []
    for ids in (("NOT_A_MONSTER",), ("BIG_DUMMY",), ("NIBBIT", "NIBBIT")):
        with pytest.raises(ValueError):
            m.load_records(ids)
    rows = m.load_records(("OSTY", "ARCHITECT"))
    assert [r["id"] for r in rows] == ["OSTY", "ARCHITECT"]
    before = copy.deepcopy(rows[0])
    rows[0]["facts"][0]["value"] = -1
    assert m.load_records(("OSTY",))[0] == before


def test_native_probe_rejects_evaluation_seeds_and_invalid_ascensions():
    for ascension, seed in ((0, 19), (-1, 20), (11, 20)):
        with pytest.raises(ValueError):
            m._native_probe("NIBBIT", ascension, seed)
