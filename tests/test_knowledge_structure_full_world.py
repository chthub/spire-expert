"""全量世界结构只在内存构建；源码核对与真实进房抽样分别计数。"""

from __future__ import annotations

import re
from collections import Counter
from itertools import pairwise
from typing import Any

import pytest

from datagen.knowledge import structure_world as old
from datagen.knowledge.structure import world


@pytest.fixture(scope="module")
def full_records() -> list[dict[str, Any]]:
    return world.build_full_records()


@pytest.fixture(scope="module")
def sampling() -> dict[str, Any]:
    return world.audit_sampling()


def test_full_population_and_preview_unchanged(
    full_records: list[dict[str, Any]],
) -> None:
    assert len(full_records) == len({r["id"] for r in full_records}) == 113
    assert Counter(r["category"] for r in full_records) == {
        "enemy_locations": 107,
        "map_contents": 4,
        "encounter_rules": 2,
    }
    assert Counter(r["category"] for r in world.build_records()) == {
        "enemy_locations": 3,
        "map_contents": 4,
        "encounter_rules": 2,
    }
    catalog = world._catalog()
    assert {
        r["metadata"]["enemy_id"]
        for r in full_records
        if r["category"] == "enemy_locations"
    } == set(catalog["combat_origin_graph"]["enemy_maps"])


def test_every_encounter_classification_roster_and_path(
    full_records: list[dict[str, Any]],
) -> None:
    catalog = world._catalog()
    edges = catalog["combat_origin_graph"]["edges"]
    translate = world._translator(catalog)
    edge_keys = {(e["parent"], e["child"], e["mechanism"]) for e in edges}
    for record in full_records:
        if record["category"] != "enemy_locations":
            continue
        metadata = record["metadata"]
        enemy = metadata["enemy_id"]
        details = metadata["encounter_details"]
        assert details
        roots = {enemy}
        while True:
            expanded = roots | {e["parent"] for e in edges if e["child"] in roots}
            if expanded == roots:
                break
            roots = expanded
        expected = {
            (
                r["act"],
                r["map"],
                r["category"],
                r.get("encounter", r.get("event")),
                root,
            )
            for root in roots
            for r in catalog["enemy_locations"].get(root, [])
        }
        actual = {
            (d["act"], d["map"], d["category"], d["encounter"], d["origin_enemy"])
            for d in details
        }
        assert actual == expected, enemy
        source_keys = set()
        for detail in details:
            row = next(
                r
                for r in catalog["enemy_locations"][detail["origin_enemy"]]
                if (
                    r["act"],
                    r["map"],
                    r["category"],
                    r.get("encounter", r.get("event")),
                )
                == (
                    detail["act"],
                    detail["map"],
                    detail["category"],
                    detail["encounter"],
                )
            )
            assert detail["category_name"] == old.LABELS[row["category"]]
            assert detail["rosters"] == row["rosters"]
            assert all(detail["origin_enemy"] in roster for roster in detail["rosters"])
            assert detail["sources"] and all(
                s["quote"].strip() for s in detail["sources"]
            )
            path = detail["generation_path"]
            assert all(
                (e["parent"], e["child"], e["mechanism"]) in edge_keys for e in path
            )
            if path:
                assert detail["source_kind"] == "generated"
                assert path[0]["parent"] == detail["origin_enemy"]
                assert path[-1]["child"] == enemy
                assert all(a["child"] == b["parent"] for a, b in pairwise(path))
            else:
                assert (
                    detail["source_kind"] == "initial"
                    and detail["origin_enemy"] == enemy
                )
            key = (
                detail["map"],
                detail["category"],
                detail["encounter"],
                detail["origin_enemy"],
                tuple((e["parent"], e["child"], e["mechanism"]) for e in path),
            )
            assert key not in source_keys
            source_keys.add(key)
            # 每一条来源的分类、地图、遭遇名、编组及生成链独立出现在正文和三个训练问法中。
            rendered = world._detail_text(detail, translate)
            assert rendered in record["text"]
            assert sum(q["answer"] == rendered for q in record["qa"]) == 3


def test_nibbit_single_and_pair_are_labeled_separately() -> None:
    record = world.enemy_record("Nibbit")
    details = record["metadata"]["encounter_details"]
    assert {(d["category"], tuple(d["rosters"][0])) for d in details} == {
        ("weak", ("Nibbit",)),
        ("strong", ("Nibbit", "Nibbit")),
    }
    assert "第1幕密林的弱小普通战斗，小啃兽遭遇：初始敌人为小啃兽×1" in record["text"]
    assert (
        "第1幕密林的强大普通战斗，两只小啃兽遭遇：初始敌人为小啃兽×2" in record["text"]
    )


def test_event_multimap_and_self_generation_sources() -> None:
    event = world.enemy_record("BattleFriendV1")
    assert all(
        d["category"] == "event" and d["event"] == "BattlewornDummy"
        for d in event["metadata"]["encounter_details"]
    )
    assert {d["map"] for d in event["metadata"]["encounter_details"]} == {"glory"}
    multimap = world.enemy_record("CubexConstruct")
    assert {d["map"] for d in multimap["metadata"]["encounter_details"]} == {
        "overgrowth",
        "glory",
    }
    generated = world.enemy_record("Guardbot")
    assert all(
        d["source_kind"] == "generated"
        for d in generated["metadata"]["encounter_details"]
    )
    assert all(
        d["generation_path"][-1]["parent"] == "Fabricator"
        for d in generated["metadata"]["encounter_details"]
    )
    egg = world.enemy_record("ToughEgg")
    assert any(
        [e["parent"] for e in d["generation_path"]] == ["Ovicopter", "ToughEgg"]
        for d in egg["metadata"]["encounter_details"]
    )
    rat = world.enemy_record("TwoTailedRat")
    assert {d["source_kind"] for d in rat["metadata"]["encounter_details"]} == {
        "initial",
        "generated",
    }


def test_all_prose_chinese_player_rules_and_exam_disjoint(
    full_records: list[dict[str, Any]],
) -> None:
    forbidden = (
        "生产来源",
        "模拟器",
        "源码",
        "实现",
        "内部字段",
        "预生成",
        "队列",
        "回绕",
        "直接返回空",
        "随机数游标",
        "无约束兜底",
        "未发现",
    )
    for record in full_records:
        visible = [record["title"], record["text"]]
        train_questions = {q["question"] for q in record["qa"]}
        assert len(train_questions) == len(record["qa"])
        for q in record["qa"]:
            visible.extend(q.values())
        for q in record["exam"]:
            assert q["question"] not in train_questions
            visible.append(q["question"])
            if "choices" in q:
                assert set(q["choices"]) == set("ABCD")
                assert len(set(q["choices"].values())) == 4
                visible.extend(q["choices"].values())
            else:
                assert isinstance(q["answer"], int)
        assert not any(re.search(r"[A-Za-z_]", value) for value in visible), record[
            "id"
        ]
        assert not any(word in value for word in forbidden for value in visible), (
            record["id"]
        )
        for i in range(0, len(record["qa"]), 3):
            assert len({q["answer"] for q in record["qa"][i : i + 3]}) == 1


def test_category_execution_audit_denominators(
    sampling: dict[str, Any], full_records: list[dict[str, Any]]
) -> None:
    by_id = {r["id"]: r for r in full_records}
    assert set(sampling) == {"enemy_locations", "map_contents", "encounter_rules"}
    for category, audit in sampling.items():
        assert audit["status"] == "passed"
        assert audit["source_status"] == "source_checked"
        assert audit["source_checked_records"] == sum(
            r["category"] == category for r in full_records
        )
        assert min(audit["seeds"]) >= 20
        assert (
            audit["sampled_records"]
            == audit["passed_records"]
            == len(audit["record_ids"])
        )
        assert audit["sampled_records"] == len({c["record_id"] for c in audit["cases"]})
        assert (
            audit["checks"]
            == audit["passed_checks"]
            == sum(c["checks"] for c in audit["cases"])
        )
        assert all(by_id[i]["category"] == category for i in audit["record_ids"])
        assert all(
            c["seed"] >= 20
            and c["status"] == "passed"
            and c["actual"]
            and c["expected"]
            for c in audit["cases"]
        )
        assert audit["source_only_facts"]
        assert audit["sampled_records_denominator"] and audit["checks_denominator"]
        if category == "enemy_locations":
            assert audit["sampled_records"] < audit["source_checked_records"]
            assert len(audit["source_only_entities"]) + audit["sampled_records"] == 107
            assert (
                audit["execution_detail_variants"]
                + audit["source_only_detail_variants"]
                == audit["source_detail_variants"]
            )
        else:
            assert audit["sampled_records"] == audit["source_checked_records"]
            assert all(c["actual"] == c["expected"] for c in audit["cases"])


def test_inventory_full_counts_match_records(
    full_records: list[dict[str, Any]],
) -> None:
    inv = world.inventory()
    assert set(inv["audit_sampling"]) == {
        "enemy_locations",
        "map_contents",
        "encounter_rules",
    }
    for category, estimate in inv["category_estimates"].items():
        group = [r for r in full_records if r["category"] == category]
        assert estimate["total_entities"] == len(group)
        assert estimate["full_estimate_qa"] == sum(len(r["qa"]) for r in group)
        assert estimate["full_estimate_exam"] == sum(len(r["exam"]) for r in group)
        assert inv["full_coverage"][category]["records"] == len(group)
    runtime = inv["runtime_checks"]
    assert len(runtime["actual_samples"]) == sum(
        r["actual_entries"] for r in runtime["runs"]
    )
