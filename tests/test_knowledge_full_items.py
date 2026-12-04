"""全量首批实体守恒、原生证据边界及错误来源回归（纯CPU读快照）。"""

from __future__ import annotations

import copy
from collections import Counter
from typing import Any

import pytest

import datagen.knowledge.full_items as items


@pytest.fixture(scope="module")
def records() -> list[dict[str, Any]]:
    return items.load_records()


@pytest.fixture(scope="module")
def by_id(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in records}


def fact(row: dict[str, Any], key: str, variant: str | None = "base") -> dict[str, Any]:
    return next(
        f for f in row["facts"] if f["key"] == key and f.get("variant") == variant
    )


def test_full_conservation_and_no_empty_records(records):
    assert Counter(r["category"] for r in records) == items.EXPECTED_COUNTS
    assert len(records) == 957
    assert len({(r["category"], r["id"]) for r in records}) == 957
    required = {
        "category",
        "id",
        "name_zh",
        "name_en",
        "character",
        "rarity",
        "type",
        "target",
        "game_version",
        "facts",
        "descriptions",
        "metadata_source",
        "engine_build",
    }
    for row in records:
        assert required <= row.keys()
        assert row["name_zh"] and row["name_en"] and row["facts"]
        assert row["game_version"] == "v0.111.0"
        assert all(
            {"key", "label", "value", "source"} <= f.keys() for f in row["facts"]
        )
        for lang in ("zhs", "eng"):
            assert row["descriptions"][lang]["base"]
            for text in row["descriptions"][lang].values():
                assert "{" not in text and "}" not in text and "UNKNOWN" not in text
        assert any(f["source"]["kind"].startswith("engine_") for f in row["facts"])


def test_inventory_lists_every_unavailable_and_explicit_exclusion(monkeypatch, records):
    monkeypatch.setattr(items, "load_records", lambda: records)
    inv = items.inventory()
    assert inv["total"] == 957
    assert inv["counts"] == {"cards": 595, "relics": 298, "potions": 64}
    assert inv["excluded"][0]["id"] == "DEPRECATED_RELIC"
    assert len(inv["excluded"]) == 1
    original_numeric = {"cards": 322, "relics": 53, "potions": 1}
    assert inv["unavailable_counts"] == {
        c: original_numeric[c] - inv["production_definition_numeric_resolved_counts"][c]
        for c in items.CATEGORIES
    }
    assert inv["presentation_counts"] == {"cards": 0, "relics": 12, "potions": 1}
    assert inv["unavailable_counts"] == {"cards": 92, "relics": 0, "potions": 1}
    assert inv["production_definition_resolved_counts"] == {
        "cards": 230,
        "relics": 54,
        "potions": 0,
    }
    assert inv["production_definition_numeric_resolved_counts"] == {
        "cards": 230,
        "relics": 53,
        "potions": 0,
    }
    assert inv["audit_unavailable_counts_including_presentation"] == {
        "cards": 322,
        "relics": 66,
        "potions": 2,
    }
    assert inv["upgradeable_cards"] == 557
    assert [r["id"] for r in inv["unavailable_variables"]["potions"]] == ["FOUL_POTION"]


def test_native_pod_all_1190_variants_agree_with_binding(records):
    native = {
        r["id"]: r for r in items._read(items.DB / "engine_observations.json")["cards"]
    }
    bound = {
        r["id"]: r for r in items._read(items.DB / "binding_observations.json")["cards"]
    }
    count = 0
    for row in records:
        if row["category"] != "cards":
            continue
        assert row["can_upgrade"] == native[row["id"]]["variants"][0]["upgradable"]
        for up, variant in enumerate(("base", "upgraded")):
            pod = row["metadata"]["native_pod"][variant]
            n, b = native[row["id"]]["variants"][up], bound[row["id"]]["variants"][up]
            for field, wire in (
                ("cost", "base_cost"),
                ("damage", "base_damage"),
                ("block", "base_block"),
            ):
                assert pod[field] == n[field] == b[wire]
            count += 1
    assert count == 1190


def test_no_fake_upgrade_teaching(by_id):
    assert (
        sum(not r["can_upgrade"] for r in by_id.values() if r["category"] == "cards")
        == 38
    )
    for id_ in ("DOWSING", "ASCENDERS_BANE", "WOUND", "BYRDONIS_EGG", "WITHER"):
        row = by_id[id_]
        assert row["can_upgrade"] is False
        assert row["metadata"]["legal_variants"] == ["base"]
        assert not any(f.get("variant") == "upgraded" for f in row["facts"])
        assert set(row["descriptions"]["zhs"]) == {"base"}
        assert "upgraded" in row["metadata"]["native_pod"]


def test_x_cost_and_unplayable_are_distinct(by_id):
    row = by_id["DOWSING"]
    assert fact(row, "base_cost")["value"] == -2
    assert row["is_x_cost"] is False
    assert fact(row, "x_cost")["value"] is False
    assert fact(row, "flags")["value"] == ["Unplayable"]
    assert row["metadata"]["native_pod"]["base"]["cost"] == -1
    assert not any(f["key"] == "probe_executed_damage" for f in row["facts"])
    assert fact(row, "is_x_cost")["value"] is False
    assert fact(row, "unplayable")["value"] is True
    assert by_id["WHIRLWIND"]["is_x_cost"] is True
    assert fact(by_id["WHIRLWIND"], "base_cost")["value"] == -1


def test_squeeze_execution_not_hand_preview(by_id):
    row = by_id["SQUEEZE"]
    for variant, actual, preview in (("base", 25, 30), ("upgraded", 30, 36)):
        assert fact(row, "calculation_base", variant)["value"] == actual
        assert fact(row, "probe_executed_damage", variant)["value"] == actual
        assert (
            fact(row, "probe_executed_damage", variant)["source"]["evidence_kind"]
            == "execution"
        )
        assert not any(
            f["key"] in {"calculated_damage", "executed_damage"} for f in row["facts"]
        )
        assert (
            row["metadata"]["calculated_samples"][variant][0]["hand_calculated"]
            == preview
        )
        assert f"造成{actual}点伤害" in row["descriptions"]["zhs"][variant]
    # 升级POD字段仍为25，不能把基础存储字段当成升级后的实际伤害。
    assert fact(row, "base_damage", "upgraded")["value"] == 25


def test_echo_form_upgrade_only_removes_ethereal_and_sly_translation(by_id):
    row = by_id["ECHO_FORM"]
    assert fact(row, "flags")["value"] == ["Ethereal"]
    assert fact(row, "flags", "upgraded")["value"] == []
    assert (
        fact(row, "base_cost")["value"]
        == fact(row, "base_cost", "upgraded")["value"]
        == 3
    )
    for lang in ("zhs", "eng"):
        assert (
            row["descriptions"][lang]["base"] == row["descriptions"][lang]["upgraded"]
        )
    assert "Sly" in fact(by_id["ABRASIVE"], "flags")["value"]
    assert by_id["ABRASIVE"]["metadata"]["keyword_names_zh"]["Sly"] == "奇巧"


def test_evidence_layers_never_include_unavailable_or_icons(records, by_id):
    for row in records:
        for f in row["facts"]:
            assert f["value"] is not None
            assert f["source"].get("evidence_kind") != "unavailable"
            assert f["source"].get("field") not in items.PRESENTATION_FIELDS
        for omitted in row["metadata"]["unavailable_variables"]:
            assert omitted["evidence_kind"] == "unavailable"
            assert omitted["reason"]
    assert fact(by_id["FIRE_POTION"], "damage", None)["value"] == 20
    assert (
        fact(by_id["FIRE_POTION"], "damage", None)["source"]["evidence_kind"]
        == "execution"
    )
    compiled = [
        f
        for row in records
        if row["category"] == "relics"
        for f in row["facts"]
        if f["source"].get("evidence_kind") == "compiled_definition"
        and f["key"] != "native_registered"
    ]
    assert len(compiled) == 150
    assert not any(f["key"] == "gold" for f in by_id["FOUL_POTION"]["facts"])
    assert (
        by_id["FOUL_POTION"]["metadata"]["unavailable_variables"][0]["field"] == "Gold"
    )


def test_calculated_count_samples_do_not_become_static_auxiliary_execution(records):
    count = 0
    for row in records:
        if row["category"] != "cards":
            continue
        for variant, samples in row["metadata"]["calculated_samples"].items():
            assert [s["count"] for s in samples] == [0, 1]
            if variant in row["metadata"]["legal_variants"]:
                for f in row["facts"]:
                    if (
                        f.get("variant") == variant
                        and f["source"].get("field", "").startswith("Calculated")
                        and not f["source"]["field"].endswith("count0_1")
                    ):
                        pytest.fail("静态Calculated变量不能充当动态牌面事实")
            count += 1
    assert count == 84
    derived = [x for r in records for x in r["metadata"]["static_derived_variables"]]
    assert len(derived) == 84
    assert all(x["source"]["evidence_kind"] == "static_derived" for x in derived)


def test_production_definition_overrides_are_never_execution(records):
    resolved = 0
    for row in records:
        for entry in row["metadata"]["audit_unavailable_resolved_by_definition"]:
            variant = entry["variant"]
            definition = (
                row["metadata"]["card_production_definitions"]
                .get(variant, {})
                .get(
                    entry["field"],
                    row["metadata"]["production_definitions"].get(entry["field"]),
                )
            )
            assert definition is not None
            resolved += 1
            if not entry["legal_variant"]:
                assert not any(f.get("variant") == variant for f in row["facts"])
                continue
            key = items._snake(entry["field"])
            if entry["field"] in {"StrengthPower", "DexterityPower"}:
                key = items._snake(entry["field"][:-5])
            matches = [
                f
                for f in row["facts"]
                if f["key"] == key and f.get("variant") == variant
            ]
            assert matches, (row["id"], entry["field"])
            for f in matches:
                assert f["value"] == definition["value"]
                assert f["source"]["evidence_kind"] == "production_definition"
                assert f["source"]["sources"] == definition["sources"]
                assert "不作为执行观测" in f["scope"]
            assert not any(
                x["field"] == entry["field"] and x["variant"] == entry["variant"]
                for x in row["metadata"]["unavailable_variables"]
            )
    from datagen.knowledge.full_card_definitions import overrides as card_overrides
    from datagen.knowledge.full_item_overrides import overrides

    assert resolved == len(overrides()) + len(card_overrides()) == 284


@pytest.mark.parametrize(
    ("entity_id", "field", "key", "values"),
    [
        ("ACCELERANT", "Accelerant", "accelerant", (1, 2)),
        ("NOXIOUS_FUMES", "PoisonPerTurn", "poison_per_turn", (2, 3)),
    ],
)
def test_card_production_definitions_keep_base_and_upgraded_values(
    by_id, entity_id, field, key, values
):
    row = by_id[entity_id]
    for variant, value in zip(("base", "upgraded"), values, strict=True):
        definition = row["metadata"]["card_production_definitions"][variant][field]
        result = fact(row, key, variant)
        assert definition["value"] == result["value"] == value
        assert result["source"]["field"] == field
        assert result["source"]["evidence_kind"] == "production_definition"
        assert result["source"]["value_kind"] == "numeric"
        assert result["source"]["sources"] == definition["sources"]
        assert "不作为执行观测" in result["scope"]
        assert all(
            source["game_version"] == "v0.111.0" for source in definition["sources"]
        )
        assert not any(
            gap["field"] == field and gap["variant"] == variant
            for gap in row["metadata"]["unavailable_variables"]
        )


def test_card_definition_resolution_conserves_audit_gaps_and_never_adds_execution(
    records,
):
    audit = items._read(items.DB / "numeric_audit.json")["cards"]["variants"]
    original_gaps = {
        (row["id"], check["field"], "upgraded" if row["upgraded"] else "base")
        for row in audit
        for check in row["checks"]
        if check["status"] == "unavailable"
    }
    resolved = {
        (row["id"], entry["field"], entry["variant"])
        for row in records
        if row["category"] == "cards"
        for entry in row["metadata"]["audit_unavailable_resolved_by_definition"]
    }
    remaining = {
        (row["id"], entry["field"], entry["variant"])
        for row in records
        if row["category"] == "cards"
        for entry in row["metadata"]["unavailable_variables"]
    }
    assert len(original_gaps) == 322
    assert len(resolved) == 230
    assert len(remaining) == 92
    assert resolved.isdisjoint(remaining)
    assert resolved | remaining == original_gaps
    for row in records:
        if row["category"] != "cards":
            continue
        for result in row["facts"]:
            key = (row["id"], result["source"].get("field"), result.get("variant"))
            if key in original_gaps:
                assert key in resolved
                assert result["source"]["evidence_kind"] == "production_definition"
            if result["source"].get("evidence_kind") == "production_definition":
                assert key in resolved


def test_filtering_and_unknown_ids():
    assert {r["id"] for r in items.load_records(ids={"BASH", "FIRE_POTION"})} == {
        "BASH",
        "FIRE_POTION",
    }
    assert [r["id"] for r in items.load_records(ids={"cards": {"BASH"}})] == ["BASH"]
    assert items.load_records(ids=set()) == []
    with pytest.raises(KeyError):
        items.load_records(ids={"NO_SUCH_CARD"})
    with pytest.raises(KeyError):
        items.load_records(ids={"cards": {"FIRE_POTION"}})
    with pytest.raises(KeyError):
        items.load_records(ids={"events": {"BASH"}})


def test_database_numbers_and_finished_descriptions_are_not_sources(monkeypatch):
    read = items._read

    def corrupt_numbers(path):
        data = copy.deepcopy(read(path))
        if path.name == "cards.json":
            for row in data:
                row.update(
                    cost=999999,
                    upgraded_cost=999999,
                    vars={},
                    vars_upgraded={},
                    desc={},
                )
        return data

    monkeypatch.setattr(items, "_read", corrupt_numbers)
    row = items.load_records(ids={"BASH"})[0]
    assert fact(row, "base_cost")["value"] == 2
    assert fact(row, "damage")["value"] == 8
    assert "造成8点伤害" in row["descriptions"]["zhs"]["base"]


def test_current_source_fingerprint_and_fail_closed(monkeypatch, records):
    provenance = records[0]["metadata"]["source_fingerprint"]
    assert (
        provenance["observed_source_sha256"]
        == items._read(items.DB / "numeric_audit.json")["source_sha256"]
    )
    assert provenance["status"] in {"exact", "registered_event_patch"}
    if provenance["status"] == "registered_event_patch":
        assert provenance["patched_files"]
        assert (
            provenance["current_source_sha256"] != provenance["observed_source_sha256"]
        )
    monkeypatch.setattr(items, "_git", lambda *_args: b"unregistered source change")
    with pytest.raises(ValueError, match="源码指纹失配"):
        items._source_fingerprint("0" * 64)


def test_native_binding_mismatch_fails_closed(monkeypatch):
    read = items._read

    def corrupt_binding(path):
        data = copy.deepcopy(read(path))
        if path.name == "binding_observations.json":
            next(r for r in data["cards"] if r["id"] == "BASH")["variants"][0][
                "base_damage"
            ] = 999
        return data

    monkeypatch.setattr(items, "_read", corrupt_binding)
    with pytest.raises(ValueError, match="原生/Python绑定/POD审计不一致"):
        items.load_records(ids={"BASH"})
