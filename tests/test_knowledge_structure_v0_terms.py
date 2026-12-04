"""术语预览、完整生产目录、版本交集、显式缺口与非评测种子检查。"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import pytest

from datagen.knowledge import source
from datagen.knowledge.structure import terms
from datagen.knowledge.structure.preview import normalize, validate_seeds


@pytest.fixture(scope="module")
def records() -> list[dict[str, Any]]:
    return terms.build_records()


@pytest.fixture(scope="module")
def catalog() -> dict[str, Any]:
    return terms.inventory()


def test_preview_schema_and_independent_exam(records: list[dict[str, Any]]) -> None:
    assert len(records) == 22
    assert len({r["id"] for r in records}) == 22
    assert sum(len(r["qa"]) for r in records) == 210
    assert len(normalize(records)) == 22
    for record in records:
        assert record["category"] == "terms"
        assert len(record["qa"]) >= 3
        assert record["metadata"]["game_version"] == "v0.111.0"
        questions = {row["question"] for row in record["qa"]}
        assert not questions & {row["question"] for row in record["exam"]}
        text = [record["title"], record["text"]]
        text += [value for qa in record["qa"] for value in qa.values()]
        for exam in record["exam"]:
            text.append(exam["question"])
            if "choices" in exam:
                assert set(exam["choices"]) == set("ABCD")
                assert len(set(exam["choices"].values())) == 4
                assert exam["answer"] in exam["choices"]
                text += list(exam["choices"].values())
            else:
                assert type(exam["answer"]) is int
        assert not any(re.search(r"[A-Za-z_]", value) for value in text)
        assert not any(
            word in record["text"] for word in ("核验", "校验", "未实现", "免责声明")
        )
        for group in record["metadata"]["fact_groups"]:
            assert len(group["questions"]) == len(set(group["questions"])) == 3
            assert group["answer"] in record["text"]
            assert group["source_indices"]
            assert all(
                index < len(record["metadata"]["sources"])
                for index in group["source_indices"]
            )


def test_required_terms(records: list[dict[str, Any]]) -> None:
    titles = {r["title"] for r in records}
    assert {
        "易伤",
        "虚弱",
        "脆弱",
        "灾厄",
        "中毒",
        "消耗",
        "虚无",
        "保留",
        "召唤",
    } <= titles
    assert {
        "闪电充能球",
        "冰霜充能球",
        "黑暗充能球",
        "等离子充能球",
        "玻璃充能球",
    } <= titles


def test_full_directory_exactly_matches_production_enums(
    catalog: dict[str, Any],
) -> None:
    directory = catalog["directory"]
    assert len({row["id"] for row in directory}) == len(directory) == 364
    assert Counter(row["category"] for row in directory) == {
        "powers": 313,
        "keywords": 10,
        "orbs": 6,
        "afflictions": 9,
        "enchantments": 23,
        "mechanics": 3,
    }
    path = source.CORE + "power_ids_generated.rs"
    mapping = source._symbol(path, "fn:python_name")["code"]
    ids = set(re.findall(r'Self::\w+\s*=>\s*"([A-Z_0-9]+)"', mapping))
    assert {
        row["id"].split("/")[1].split("#")[0]
        for row in directory
        if row["category"] == "powers"
    } == ids - terms.EXCLUDED_POWER_IDS
    for row in directory:
        assert re.search(r"[\u4e00-\u9fff]", row["title"])
        # 官方中文名本身含拉丁字母的（如“创造性AI”）按游戏原文保留。
        assert not re.search(r"[A-Za-z_]", row["title"].replace("创造性AI", ""))
        assert row["sources"]
        assert row["semantic_status"] in {
            "preview_generated",
            "semantics_ready",
            "pending_semantics",
            "delegated",
        }


def test_v111_catalog_cross_check_excludes_future_and_registry_only(
    catalog: dict[str, Any],
) -> None:
    database = json.loads((source.ROOT / "gamedb/v0.111.0/powers.json").read_text())
    eligible_powers = [
        row
        for row in catalog["directory"]
        if row["category"] == "powers" and row["target_version_eligible"]
    ]
    assert len(database) == catalog["power_catalog_count"] == 265
    assert {r["id"].split("/")[1] for r in eligible_powers} == {
        r["id"] for r in database if r["id"] not in terms.EXCLUDED_POWER_IDS
    }
    assert catalog["engine_v111_power_registry_count"] == 279
    assert len(catalog["power_registry_only"]) == 13
    assert len(catalog["power_alias_entries"]) == 2
    assert {row["alias_of"] for row in catalog["power_alias_entries"]} == {
        "powers/SIC_EM",
        "powers/DEVOUR_LIFE",
    }
    assert len(catalog["future_power_entries"]) == 32
    assert len(catalog["removed_power_entries"]) == 2
    assert all(
        not row["target_version_eligible"]
        for key in (
            "power_registry_only",
            "power_alias_entries",
            "future_power_entries",
            "removed_power_entries",
        )
        for row in catalog[key]
    )
    assert "powers/AIM" in catalog["excluded_version_or_alias_entries"]
    assert "powers/DIAMOND_DIADEM" in catalog["excluded_version_or_alias_entries"]
    assert "powers/GENERIC" in catalog["excluded_version_or_alias_entries"]
    assert "orbs/Empty" in catalog["excluded_version_or_alias_entries"]


def test_coverage_and_explicit_semantic_gaps(catalog: dict[str, Any]) -> None:
    assert catalog["total"] == catalog["total_entities"] == 63
    assert catalog["core_entities"] == 34
    assert catalog["modifier_entities"] == 29
    assert catalog["semantics_ready_count"] == 34 + catalog["modifier_ready_count"]
    assert catalog["pending_count"] == 29 - catalog["modifier_ready_count"]
    assert catalog["delegated_count"] == 245
    assert all(
        row["metadata"]["delegated_to"] == "datagen/knowledge/batch2/"
        for row in catalog["delegated"]
    )
    assert not {row["id"] for row in catalog["delegated"]} & {
        row["id"] for row in catalog["target"]
    }
    assert catalog["total"] == len(catalog["semantics_ready"]) + len(catalog["pending"])
    assert len(catalog["covered_semantics"]) == catalog["semantics_ready_count"]
    assert {row["id"] for row in catalog["pending"]} == set(
        catalog["pending_semantics"]
    )
    assert all(
        row["title"] and row["sources"] and not row["record_ids"]
        for row in catalog["pending"]
    )
    assert catalog["full_estimate_qa"] > catalog["preview_qa"]
    assert catalog["full_estimate_exam"] > catalog["preview_exam"]
    assert "并非已生成" in catalog["estimate_basis"]
    assert catalog["semantic_gaps"] == catalog["pending_semantics"]


def test_all_sources_are_production_and_reproducible(
    records: list[dict[str, Any]], catalog: dict[str, Any]
) -> None:
    citations = [item for r in records for item in r["metadata"]["sources"]]
    citations += [item for r in catalog["directory"] for item in r["sources"]]
    for row in catalog["semantics_ready"]:
        if row["record_ids"][0].startswith("term/"):
            record = terms.build_record(row["record_ids"][0])
            citations += record["metadata"]["sources"]
    unique = {(c["path"], c["start_line"], c["end_line"]): c for c in citations}
    for (path, start, end), citation in unique.items():
        assert path.startswith("third_party/spire-mentor/sts2-rs/crates/")
        assert "/tests/" not in path
        assert citation["quote"].strip()
        expected = source._source(path, start, end)
        assert citation["quote"] == expected["code"]
        assert "#[test]" not in citation["quote"]
        assert "#[cfg(test)]" not in citation["quote"]
        assert not any(t.kind == "comment" for t in source.scan_rust(citation["quote"]))


def test_seed_is_explicit_and_initial_uses_spire_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[dict[str, Any]] = []
    scenario = terms._scenario

    def spy(config: dict[str, Any]) -> Any:
        observed.append(config)
        assert config["seed"] >= 20
        assert config["game_version"] == "v0.111.0"
        return scenario(config)

    monkeypatch.setattr(terms, "_scenario", spy)
    terms.execute_checks.cache_clear()
    checks = terms.execute_checks()
    assert observed and all(config["seed"] == 20 for config in observed)
    assert len(checks) == 28
    for check in checks.values():
        assert check["seed"] == 20
        assert check["game_version"] == "v0.111.0"
        assert check["status"] == "passed"
    initial = [check for key, check in checks.items() if key.startswith("initial/")]
    assert len(initial) == 3
    assert all(
        check["kind"] == "SpireEnv.reset" and check["phase"] == "event"
        for check in initial
    )
    validate_seeds(checks)
    for seed in (-1, 0, 19, True):
        with pytest.raises(ValueError, match="种子"):
            terms._run({"seed": seed}, [])


def test_checks_and_source_only_status_remain_distinct(
    records: list[dict[str, Any]], catalog: dict[str, Any]
) -> None:
    by_id = {r["id"]: r for r in records}
    assert by_id["term/artifact"]["metadata"]["engine_checks"] == {}
    assert (
        by_id["term/artifact"]["metadata"]["semantic_basis"]
        == "production_source_review"
    )
    # 人工制品的生效入口是目标定向门控，旧的全局try_block_debuff已经不被使用。
    assert all(
        "try_block_debuff" not in c["quote"]
        for c in by_id["term/artifact"]["metadata"]["sources"]
    )
    checks = terms.execute_checks()
    assert checks["summon"]["actual"] == [[0, 0], [5, 5], [10, 10], [0, 10], [5, 5]]
    assert checks["focus/Glass"]["actual"] == [5, 10]
    assert checks["intangible"]["actual"] == [1, 1, 0]
    assert checks["poison"]["actual"] == [5, 4, 4, 3, 15, 15]
    assert (
        sum(
            row["engine_checked"]
            for row in catalog["semantics_ready"]
            if row["record_ids"][0].startswith("term/")
        )
        == 21
    )


def test_by_id_generation_explicitly_rejects_pending(catalog: dict[str, Any]) -> None:
    assert terms.build_record("powers/NO_DRAW")["id"] == "term/no_draw"
    assert terms.build_record("VULNERABLE")["title"] == "易伤"
    for row in catalog["semantics_ready"]:
        generated = terms.build_record(row["record_ids"][0])
        assert generated["id"] == row["record_ids"][0]
        assert len(generated["qa"]) >= 3
        normalize([generated])
    for row in catalog["pending"][:3]:
        with pytest.raises(NotImplementedError, match="尚未实现"):
            terms.build_record(row["id"])
    for row in catalog["delegated"][:3]:
        with pytest.raises(
            NotImplementedError, match="已委派至 datagen/knowledge/batch2/"
        ):
            terms.build_record(row["id"])
    with pytest.raises(NotImplementedError, match="不属于目标版本"):
        terms.build_record("powers/AIM")
    with pytest.raises(KeyError):
        terms.build_record("不存在的术语")


def test_repeated_builds_are_independent_and_inventory_does_not_rerun_core_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = terms.build_records()
    first[0]["qa"][0]["answer"] = "污染"
    assert terms.build_records()[0]["qa"][0]["answer"] != "污染"

    def forbidden() -> dict[str, Any]:
        raise AssertionError("目录不能重新运行核心检查")

    monkeypatch.setattr(terms, "execute_checks", forbidden)
    assert terms.inventory()["total_entities"] == 63


@pytest.mark.parametrize("slug", ["vulnerable", "weak", "frail"])
def test_duration_first_fact_covers_enemy_turn_end_and_fresh_branch(
    records: list[dict[str, Any]], slug: str
) -> None:
    record = next(row for row in records if row["id"] == f"term/{slug}")
    answer = record["metadata"]["fact_groups"][0]["answer"]
    assert "无论玩家还是敌人持有，均在敌方回合结束时减少1层" in answer
    assert "减到0时移除" in answer
    assert "新施加给原本没有该状态的玩家时" in answer
    assert "第一次敌方回合结束不会减层，从再下一次敌方回合结束起正常减层" in answer
    assert "新施加给敌人时，第一次敌方回合结束就正常减层" in answer
    assert "已有同种状态再增加层数，不会重新延后减层时间" in answer
    assert "标记" not in answer
    assert all(qa["answer"] == answer for qa in record["qa"][:3])
    citations = record["metadata"]["sources"]
    for filename, line in [
        ("hooks.rs", 19111),
        ("hooks.rs", 1744),
        ("card_effects.rs", 1888),
        ("card_effects.rs", 1924),
        ("card_effects.rs", 1472),
        ("card_effects.rs", 1530),
    ]:
        assert any(
            c["path"].endswith(filename) and c["start_line"] <= line <= c["end_line"]
            for c in citations
        )


@pytest.mark.parametrize("curse,power", [("DOUBT", "WEAK"), ("SHAME", "FRAIL")])
def test_player_fresh_duration_skips_once_and_reapplication_does_not_reset(
    curse: str, power: str
) -> None:
    # 首次回合末新施加的1层保留；下一回合末追加1层后正常减1，仍为1。
    snapshots = terms._run(
        {"seed": 20, "deck": [curse, "ANGER"]},
        [{"op": "end_turn"}, {"op": "end_turn"}],
    )
    assert [terms._power(wire, power) for wire in snapshots] == [0, 1, 1]
    assert terms.execute_checks()["vulnerable"]["actual"][2:] == [2, 1]


def test_glass_passive_decays_even_if_block_absorbs_all_damage(
    records: list[dict[str, Any]],
) -> None:
    snapshots = terms._run(
        {
            "seed": 20,
            "character": "Defect",
            "deck": ["GLASSWORK"],
            "monsters": ["FROG_KNIGHT"],
        },
        [terms._play("GLASSWORK"), {"op": "end_turn"}],
    )
    before, after = snapshots[1:]
    assert before["encounter"][0]["block"] >= 4
    assert before["encounter"][0]["hp"] == after["encounter"][0]["hp"]
    assert before["player"]["orbs"][0]["passive"] == 4
    assert after["player"]["orbs"][0]["passive"] == 3
    record = next(row for row in records if row["id"] == "term/glass")
    assert "格挡是否吸收不改变衰减" in record["text"]
    assert "被动值小于或等于0时不触发，也不衰减" in record["text"]
    assert "有效造成被动伤害" not in record["text"]
    assert any(
        c["path"].endswith("orbs.rs")
        and c["start_line"] <= 836
        and c["end_line"] >= 852
        for c in record["metadata"]["sources"]
    )


def test_glass_zero_passive_preserves_base_until_temporary_focus_recovers() -> None:
    snapshots = terms._run(
        {
            "seed": 20,
            "character": "Defect",
            "deck": ["GLASSWORK", "HYPERBEAM", "HYPERBEAM"],
            "monsters": ["FROG_KNIGHT"],
            "potions": ["ENERGY_POTION"],
        },
        [
            {"op": "drink"},
            terms._play("GLASSWORK"),
            terms._play("HYPERBEAM"),
            terms._play("HYPERBEAM"),
            {"op": "end_turn"},
        ],
    )
    before, after = snapshots[-2:]
    assert terms._power(before, "FOCUS") == -6
    assert before["player"]["orbs"][0]["passive"] == 0
    assert before["encounter"][0]["hp"] == after["encounter"][0]["hp"]
    assert terms._power(after, "FOCUS") == 0
    # 临时集中恢复后仍是初始4，证明零值触发没有将基础值减为3。
    assert after["player"]["orbs"][0]["passive"] == 4
