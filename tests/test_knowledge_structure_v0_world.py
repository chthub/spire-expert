"""世界结构样例：只读、CPU、种子二十及以上。"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pytest

from datagen.knowledge import source
from datagen.knowledge import structure_world as old
from datagen.knowledge.structure import world
from sim import env as sim_env


@pytest.fixture(scope="module")
def records() -> list[dict[str, Any]]:
    return world.build_records()


@pytest.fixture(scope="module")
def inv() -> dict[str, Any]:
    return world.inventory()


def test_record_contract_and_chinese(records: list[dict[str, Any]]) -> None:
    assert Counter(r["category"] for r in records) == {
        "map_contents": 4,
        "enemy_locations": 3,
        "encounter_rules": 2,
    }
    assert len({r["id"] for r in records}) == 9
    for record in records:
        assert set(record) == {
            "id",
            "category",
            "title",
            "text",
            "qa",
            "exam",
            "metadata",
        }
        assert len(record["qa"]) >= 3
        prose = [record["title"], record["text"]]
        train_questions = {q["question"] for q in record["qa"]}
        assert len(train_questions) == len(record["qa"])
        for qa in record["qa"]:
            assert set(qa) == {"question", "answer"}
            prose.extend(qa.values())
        for exam in record["exam"]:
            assert exam["question"] not in train_questions
            prose.append(exam["question"])
            if "choices" in exam:
                assert set(exam["choices"]) == set("ABCD")
                assert len(set(exam["choices"].values())) == 4
                assert exam["answer"] in exam["choices"]
                prose.extend(exam["choices"].values())
            else:
                assert isinstance(exam["answer"], int)
        assert not any(re.search(r"[A-Za-z_]", text) for text in prose)
        assert all(
            word not in record["text"]
            for word in ("来源：", "源码：", "metadata", "sources")
        )
        assert record["metadata"]["game_version"] == "v0.111.0"
        # 每组同一事实有三种问法，训练中共同包含完整答案。
        for offset in range(0, len(record["qa"]), 3):
            group = record["qa"][offset : offset + 3]
            assert len(group) == 3 and len({q["answer"] for q in group}) == 1


def test_quotes_are_exact_production_spans(records: list[dict[str, Any]]) -> None:
    files: dict[str, list[str]] = {}
    for record in records:
        assert record["metadata"]["sources"]
        for ref in record["metadata"]["sources"]:
            path = ref["path"]
            if path not in files:
                raw = (old.ROOT / path).read_text()
                files[path] = (
                    source.production_rust(raw) if path.endswith(".rs") else raw
                ).splitlines()
            assert 1 <= ref["start_line"] <= ref["end_line"] <= len(files[path])
            assert ref["quote"] == "\n".join(
                files[path][ref["start_line"] - 1 : ref["end_line"]]
            )
            assert ref["quote"].strip()
            assert "#[test]" not in ref["quote"]
            assert "#[cfg(test)]" not in ref["quote"]
            assert "decompiled C#" not in ref["quote"]


def test_full_production_pools_and_combinations(inv: dict[str, Any]) -> None:
    assert [m["id"] for m in inv["maps"]] == [
        "overgrowth",
        "underdocks",
        "hive",
        "glory",
    ]
    for item in inv["maps"]:
        table = next(m[3] for m in old.MAPS if m[0] == item["id"])
        expected = set(re.findall(r'id: "(\w+)"', old.const(table)[0]))
        actual = {e["id"] for entries in item["encounters"].values() for e in entries}
        assert actual == expected
        expected_counts = {
            "overgrowth": [4, 12, 3, 3],
            "underdocks": [4, 10, 3, 3],
            "hive": [4, 10, 3, 3],
            "glory": [3, 9, 3, 3],
        }
        assert [
            len(item["encounters"][k]) for k in ("weak", "strong", "elite", "boss")
        ] == expected_counts[item["id"]]
        for kind, entries in item["encounters"].items():
            for entry in entries:
                assert entry["rosters"]
                for enemy in {e for r in entry["rosters"] for e in r}:
                    rows = inv["enemy_locations"][enemy]
                    row = next(
                        r
                        for r in rows
                        if r["map"] == item["id"] and r["encounter"] == entry["id"]
                    )
                    assert row["category"] == kind
                    assert row["rosters"] == [r for r in entry["rosters"] if enemy in r]
    assert not inv["combat_origin_graph"]["unresolved"]
    assert "Guardbot" in inv["combat_origin_graph"]["enemy_maps"]
    assert len(inv["enemy_locations"]["TwigSlimeM"]) > 1


def test_exclusions_use_single_public_source(inv: dict[str, Any]) -> None:
    assert set(inv["excluded_events"]) == set(sim_env.EXCLUDED_EVENT_IDS)
    assert len(sim_env.EXCLUDED_EVENT_IDS) == 9
    assert inv["exclusion_source"]["path"] == "sim/env.py"
    for item in inv["maps"]:
        assert not {e["id"] for e in item["events"]} & set(sim_env.EXCLUDED_EVENT_IDS)
        assert all(
            item["act"] in old.eligible_acts(e["python_name"]) for e in item["events"]
        )
    # 显式传入多一项的名单，只检查纯提取器，不修改任何共享全局。
    candidate = inv["maps"][0]["events"][0]["id"]
    catalog = world._catalog_for((*sim_env.EXCLUDED_EVENT_IDS, candidate))
    assert all(candidate not in {e["id"] for e in m["events"]} for m in catalog["maps"])


def test_oral_claims_and_source_numbers(
    inv: dict[str, Any], records: list[dict[str, Any]]
) -> None:
    oral = inv["oral_checks"]
    assert len(oral) == 3
    assert all({"claim", "actual", "result", "evidence"} <= set(row) for row in oral)
    assert [r["result"] for r in oral] == ["相符（首轮）", "相符", "有差异"]
    nibbit = inv["enemy_locations"]["Nibbit"]
    assert {(r["map"], r["category"]) for r in nibbit} == {
        ("overgrowth", "weak"),
        ("overgrowth", "strong"),
    }
    assert {
        r["category"]: [len(roster) for roster in r["rosters"]] for r in nibbit
    } == {"weak": [1], "strong": [2]}
    assert {(r["map"], r["category"]) for r in inv["enemy_locations"]["Aeonglass"]} == {
        ("glory", "boss")
    }
    nibbit_record = next(r for r in records if r["id"].endswith("/nibbit"))
    assert "数量增加1只" in nibbit_record["text"]
    assert any(e.get("answer") == 3 for e in nibbit_record["exam"])
    assert all(
        ref["start_line"] > 0 and ref["quote"] for r in oral for ref in r["evidence"]
    )


def test_native_execution_only_training_seeds(inv: dict[str, Any]) -> None:
    checks = inv["runtime_checks"]
    assert min(checks["seeds"]) >= 20
    assert checks["game_version"] == "v0.111.0"
    assert checks["ascensions"] == [0, 10]
    assert len(checks["runs"]) == 10
    assert set(checks["observed_maps"]) == {m["id"] for m in inv["maps"]}
    assert all(r["seed"] >= 20 and r["actual_entries"] > 40 for r in checks["runs"])
    # 不导出任何未来种子队列或随机数游标。
    assert all("normal" not in run and "rng" not in run for run in checks["runs"])


def test_inventory_denominators_and_uncovered(inv: dict[str, Any]) -> None:
    coverage = inv["coverage"]
    enemies = coverage["enemy_documents"]
    assert enemies["selected"] == 3
    assert len(enemies["uncovered"]) == enemies["total"] - 3
    assert set(enemies["uncovered"]).isdisjoint(world.PREVIEW_ENEMIES)
    assert inv["uncovered"]
    assert set(inv["category_estimates"]) == {
        "enemy_locations",
        "map_contents",
        "encounter_rules",
    }
    assert (
        inv["category_estimates"]["enemy_locations"]["total_entities"]
        == enemies["total"]
    )
    assert inv["estimate"]["full_documents"] == enemies["total"] + 6
    assert inv["estimate"]["preview_documents"] == 9
    runtime = coverage["runtime_encounters"]
    assert runtime["selected"] + len(runtime["uncovered"]) == runtime["total"]


@pytest.mark.parametrize(
    "enemy",
    [
        "Guardbot",
        "FatGremlin",
        "Parafright",
        "DecimillipedeSegmentFront",
        "TwoTailedRat",
        "BattleFriendV1",
    ],
)
def test_on_demand_enemy_generation(enemy: str, inv: dict[str, Any]) -> None:
    assert enemy in inv["combat_origin_graph"]["enemy_maps"]
    record = world.enemy_record(enemy)
    assert record["metadata"]["enemy_id"] == enemy
    assert len(record["qa"]) >= 9
    assert not re.search(r"[A-Za-z_]", record["text"])
    assert all(
        not re.search(r"[A-Za-z_]", value)
        for value in record["exam"][0]["choices"].values()
    )
    if enemy == "Guardbot":
        assert record["metadata"]["initial_member"] is False
        assert "Fabricator" in record["metadata"]["generation_ancestors"]
        assert "召唤" in record["text"]
    assert world.enemy_record(old.snake(enemy))["id"] == record["id"]


def test_no_legacy_seeded_entry_points_or_global_patching() -> None:
    code = (old.ROOT / "datagen/knowledge/structure/world.py").read_text()
    assert not re.search(
        r"old\.(?:inventory|build|encounter_inventory|verify_engine|scenario_roster)\(",
        code,
    )
    assert "monkeypatch" not in code
    assert "old.SEEDS" not in code
    assert len(world.build_records()) == 9
    with pytest.raises(ValueError, match="不在完整生产来源索引"):
        world.enemy_record("not_a_monster")
