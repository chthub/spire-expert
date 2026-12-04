"""世界结构只读生产池与 CPU 原生进入回归；不调用模型。"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import lru_cache
from typing import Any

import pytest

from datagen.knowledge import structure_world as world
from datagen.knowledge.constraints import EXCLUDED_EVENT_IDS
from sim.env import SpireEnv


@lru_cache(maxsize=1)
def result() -> dict[str, Any]:
    return world.build()


def test_complete_catalog_exact_production_pool_and_exclusions() -> None:
    maps = result()["inventory"]["maps"]
    assert [m["id"] for m in maps] == ["overgrowth", "underdocks", "hive", "glory"]
    catalog = world.engine.list_encounters()
    assert len(EXCLUDED_EVENT_IDS) == 9
    expected_counts = [
        (4, 12, 3, 3, 20, 20, 1),
        (4, 10, 3, 3, 13, 13, 0),
        (4, 10, 3, 3, 24, 24, 1),
        (3, 9, 3, 3, 15, 15, 1),
    ]
    for item, config, counts in zip(maps, world.MAPS, expected_counts, strict=True):
        assert tuple(item["counts"].values()) == counts
        # 另一生产入口：绑定 catalog，独立于 GenEnc 文本解析。
        native = [e for e in catalog if e["act_name"] == item["name"]]
        for kind, tier in [
            ("weak", "Weak"),
            ("strong", "Normal"),
            ("elite", "Elite"),
            ("boss", "Boss"),
        ]:
            actual_pool = {e["id"] for e in item["encounters"][kind]}
            registry_pool = {e["id"] for e in native if e["tier"] == tier}
            # TunnelerNormal 虽注册，但 GenerateRooms 的 Hive 池没有它。
            unused = (
                {"TUNNELER_NORMAL"}
                if item["id"] == "hive" and kind == "strong"
                else set()
            )
            assert registry_pool - actual_pool == unused
            assert actual_pool <= registry_pool
        events = {e["id"] for e in item["events"]}
        assert not events & EXCLUDED_EVENT_IDS
        expected = {
            world.snake(x)
            for x in world.strings(config[4]) + world.strings("SHARED_EVENTS")
        } - EXCLUDED_EVENT_IDS
        configured = item["metadata"]["configured_events_after_exclusions"]
        assert {e["id"] for e in configured} == expected
        assert events == {e["id"] for e in configured if e["act_eligible"]}
        assert len(events) == len(item["events"])
        assert (
            item["event_pool_kind"]
            == "random_event_pool_after_exclusions_and_allowed_acts_before_player_state_gates"
        )
        assert not set(item["ancient_pool"]["own"]) & {
            e["python_name"] for e in item["events"]
        }
        # 事件池与其引发的战斗保持两个清单。
        assert not any(
            "EVENT_ENCOUNTER" in e["id"]
            for pool in item["encounters"].values()
            for e in pool
        )


@pytest.mark.parametrize("seed", world.SEEDS)
@pytest.mark.parametrize("ascension", [0, 10])
def test_multiseed_actual_native_rooms_and_target_reverse_index(
    seed: int, ascension: int
) -> None:
    env = SpireEnv().reset(seed, ascension=ascension, mode="agent")
    rm = env.rm
    assert rm is not None and env.neow_start
    maps = {m["id"]: m for m in result()["inventory"]["maps"]}
    locations = result()["inventory"]["enemy_locations"]
    queues = rm.generated_rooms()
    for act, key in enumerate((rm.act1, "hive", "glory"), 1):
        item = maps[key]
        q = queues[act - 1]
        assert set(q["events_shuffled"]) == {
            e["python_name"]
            for e in item["metadata"]["configured_events_after_exclusions"]
        }
        for i in range(6):
            if i == 1:
                elite = world.enter(rm, act, "elite", i)
                assert elite["encounter"] == q["elite"][0]
            actual = world.enter(rm, act, "monster", i)
            assert actual["encounter"] == q["normal"][i]
            category = "weak" if i < item["weak_first"] else "strong"
            assert actual["encounter"] in {
                e["id"] for e in item["encounters"][category]
            }
            for enemy in actual["enemies"]:
                assert any(
                    loc["map"] == key
                    and loc["category"] == category
                    and loc.get("encounter") == actual["encounter"]
                    and actual["enemies"] in loc["rosters"]
                    for loc in locations[enemy]
                )
        boss = world.enter(rm, act, "boss", 7)
        assert boss["encounter"] == q["boss"]
        assert boss["encounter"] in {e["id"] for e in item["encounters"]["boss"]}
        if act == 3 and ascension == 10:
            second = world.enter(rm, act, "boss", 8, second=True)
            assert second["encounter"] == q["second_boss"] != boss["encounter"]


def test_all_actual_entry_traces_have_valid_source_and_wrapping() -> None:
    data = result()
    seen = set()
    for run in data["verification"]["runs"]:
        normal: dict[int, list[str]] = defaultdict(list)
        elite: dict[int, list[str]] = defaultdict(list)
        for entry in run["actual_entries"]:
            seen.update(entry["enemies"])
            if entry.get("room_type") == "monster":
                normal[entry["act"]].append(entry["encounter"])
            if entry.get("room_type") == "elite":
                elite[entry["act"]].append(entry["encounter"])
            key = (
                run["act1"]
                if entry["act"] == 1
                else "hive"
                if entry["act"] == 2
                else "glory"
            )
            for enemy in entry["enemies"]:
                assert any(
                    loc["map"] == key
                    and entry["enemies"] in loc["rosters"]
                    and (
                        loc.get("encounter") == entry.get("encounter")
                        if "encounter" in entry
                        else loc.get("event") == entry["event"]
                    )
                    for loc in data["inventory"]["enemy_locations"][enemy]
                )
        assert all(
            len(seq) == 18 - act and seq[0] == seq[-2] and seq[1] == seq[-1]
            for act, seq in normal.items()
        )
        assert all(len(seq) == 16 and seq[0] == seq[-1] for seq in elite.values())
    assert set(world.TARGETS) <= seen


@pytest.mark.parametrize(
    ("event", "choices", "enemies"),
    [
        ("DenseVegetation", ["rest", "fight"], ["DenseVegetationWriggler"] * 4),
        ("TheLanternKey", ["keep_key", "fight"], ["MysteriousKnight"]),
        ("BattlewornDummy", ["setting_1"], ["BattleFriendV1"]),
        ("BattlewornDummy", ["setting_2"], ["BattleFriendV2"]),
        ("BattlewornDummy", ["setting_3"], ["BattleFriendV3"]),
    ],
)
def test_actual_event_fight_does_not_consume_normal_count(
    event: str, choices: list[str], enemies: list[str]
) -> None:
    env = SpireEnv().reset(13, mode="agent")
    rm = env.rm
    assert rm is not None
    queue = rm.generated_rooms()[0]["normal"]
    assert world.enter(rm, 1, "monster", 0)["encounter"] == queue[0]
    actual = world.enter_event_fight(rm, event, choices)
    assert actual["enemies"] == enemies
    rm.debug_enter_event("AROMA_OF_CHAOS")
    assert world.enter(rm, 1, "monster", 2)["encounter"] == queue[1]


def test_ten_positions_and_user_claims() -> None:
    data = result()
    enemy_records = [r for r in data["records"] if r["category"] == "enemy_locations"]
    assert len(enemy_records) == 10
    locations = data["inventory"]["enemy_locations"]
    assert {(x["map"], x["category"]) for x in locations["Nibbit"]} == {
        ("overgrowth", "weak"),
        ("overgrowth", "strong"),
    }
    assert {(x["act"], x["map"], x["category"]) for x in locations["Aeonglass"]} == {
        (3, "glory", "boss")
    }
    assert {x["map"] for x in locations["CubexConstruct"]} == {"overgrowth", "glory"}
    assert {x["category"] for x in locations["TwigSlimeM"]} == {"weak", "strong"}
    assert len(locations["TwigSlimeM"]) == 4
    assert len(data["differences"]) == 3
    # 两个额外实体此前不在旧机制怪物样例中。
    from datagen.knowledge.facts import SAMPLE_IDS

    assert "CUBEX_CONSTRUCT" not in SAMPLE_IDS["monsters"]
    assert "ENTOMANCER" not in SAMPLE_IDS["monsters"]
    audit = data["inventory"]["target_summon_audit"]
    assert audit["initial_roster_index"]
    assert set(audit["target_summoned_locations"]) == set(world.TARGETS)
    assert all(not sources for sources in audit["target_summoned_locations"].values())
    assert len(audit["production_spawn_calls"]) == 12


def test_records_are_complete_natural_prose_and_sources_are_production() -> None:
    data = result()
    assert len(data["records"]) == 16
    assert sum(r["category"] == "map_contents" for r in data["records"]) == 4
    assert sum(r["category"] == "encounter_rules" for r in data["records"]) == 2
    for r in data["records"]:
        assert len(r["qa"]) >= 2 and len(r["exam"]) >= 1
        assert r["metadata"]["game_version"] == "v0.111.0"
        assert r["metadata"]["engine_checks"]
        text = r["title"] + r["text"]
        for pair in r["qa"]:
            assert isinstance(pair["answer"], str) and pair["answer"]
            text += pair["question"] + pair["answer"]
        for exam in r["exam"]:
            assert set(exam["choices"]) == set("ABCD")
            assert len(set(exam["choices"].values())) == 4
            assert exam["answer"] in exam["choices"]
            text += exam["question"] + "".join(exam["choices"].values())
        assert not re.search(r"[A-Z][A-Z0-9]+_[A-Z]", text)
        assert not any(
            x in text
            for x in ["源码", "测试", "免责声明", "start_line", "state_from_dict"]
        )
        for ref in r["metadata"]["sources"]:
            raw = (world.ROOT / ref["path"]).read_text().split("#[cfg(test)]", 1)[0]
            assert 1 <= ref["start_line"] <= ref["end_line"] <= len(raw.splitlines())
        if r["category"] == "map_contents":
            item = next(
                x for x in data["inventory"]["maps"] if r["id"] == "map/" + x["id"]
            )
            assert all(e["name"] in r["text"] for e in item["events"])
            assert all(
                e["name"] in r["text"]
                for pool in item["encounters"].values()
                for e in pool
            )


def test_shared_events_distinguish_pool_membership_and_act_eligibility() -> None:
    inv = result()["inventory"]
    assert set(
        inv["metadata"]["configured_shared_events_after_exclusions"]["DollRoom"][
            "pool_maps"
        ]
    ) == {
        "overgrowth",
        "underdocks",
        "hive",
        "glory",
    }
    assert inv["metadata"]["configured_shared_events_after_exclusions"]["DollRoom"][
        "eligible_maps"
    ] == ["hive"]
    assert "DollRoom" not in inv["shared_events"]
    assert inv["enemy_locations_scope"].startswith(
        "全部正常遭遇与事件战斗的初始编组索引"
    )
    assert (
        inv["metadata"]["configured_shared_events_after_exclusions"][
            "WarHistorianRepy"
        ]["eligible_maps"]
        == []
    )
    assert set(inv["shared_events"]["ThisOrThat"]["eligible_maps"]) == {
        "overgrowth",
        "underdocks",
        "hive",
        "glory",
    }


def test_unknown_monster_room_consumes_normal_count_separately_from_event_script() -> (
    None
):
    probes = result()["verification"]["unknown_room_probes"]
    assert len(probes) == len(world.SEEDS) * 2
    for probe in probes:
        entries = probe["actual_unknown_entries"]
        assert all(e["resolved_room_type"] != "monster" for e in entries[:-1])
        assert entries[-1]["resolved_room_type"] == "monster"
        assert probe["next_normal"]["room_type"] == "monster"
    assert "源码边界" in result()["verification"]["queue_wrap_scope"]


def test_prose_and_shared_table_only_include_allowed_event_candidates() -> None:
    data = result()
    for item in data["inventory"]["maps"]:
        record = next(r for r in data["records"] if r["id"] == "map/" + item["id"])
        text = record["text"] + "".join(
            x["question"] + x["answer"] for x in record["qa"]
        )
        assert all(e["act_eligible"] for e in item["events"])
        for event in item["metadata"]["configured_events_after_exclusions"]:
            assert (event["name"] in text) == event["act_eligible"]
    for event in data["inventory"]["shared_events"].values():
        assert event["pool_maps"] == event["eligible_maps"]
    assert [
        m["metadata"]["configured_event_count_after_exclusions"]
        for m in data["inventory"]["maps"]
    ] == [28, 21, 26, 22]


def test_event_reverse_qa_covers_all_allowed_maps_and_one_shared_and_one_single_act() -> (
    None
):
    data = result()
    maps = data["inventory"]["maps"]
    locations = data["inventory"]["event_locations"]
    for item in maps:
        record = next(r for r in data["records"] if r["id"] == "map/" + item["id"])
        reverse = [qa for qa in record["qa"] if "可能在哪些地图及幕" in qa["question"]]
        assert 2 <= len(reverse) <= 4
        act_counts = set()
        for qa in reverse:
            event, location = next(
                (event, location)
                for event, location in locations.items()
                if qa["question"].startswith(location["name"] + " ")
            )
            assert world.snake(event) not in EXCLUDED_EVENT_IDS
            expected_maps = [
                m for m in maps if any(e["python_name"] == event for e in m["events"])
            ]
            assert set(location["maps"]) == {m["id"] for m in expected_maps}
            assert all(
                f"第{m['act']}幕 {m['name']}" in qa["answer"] for m in expected_maps
            )
            assert all(
                m["name"] not in qa["answer"] for m in maps if m not in expected_maps
            )
            act_counts.add(len(location["acts"]))
        assert 1 in act_counts and any(count > 1 for count in act_counts)


def test_exclusive_enemy_lists_are_initial_roster_scoped_and_compare_all_maps_and_events() -> (
    None
):
    data = result()
    maps = data["inventory"]["maps"]
    initial_maps: dict[str, set[str]] = defaultdict(set)
    for item in maps:
        for entry in [
            *(e for pool in item["encounters"].values() for e in pool),
            *item["event_battles"],
        ]:
            for roster in entry["rosters"]:
                for enemy in roster:
                    initial_maps[enemy].add(item["id"])
    for item in maps:
        standard = {
            enemy
            for pool in item["encounters"].values()
            for e in pool
            for roster in e["rosters"]
            for enemy in roster
        }
        expected = {enemy for enemy in standard if initial_maps[enemy] == {item["id"]}}
        assert {
            enemy["enemy"] for enemy in item["standard_initial_exclusive_enemies"]
        } == expected
        record = next(r for r in data["records"] if r["id"] == "map/" + item["id"])
        assert "本地图专属敌人" in record["text"]
        assert all(
            enemy["name"] in record["text"]
            for enemy in item["standard_initial_exclusive_enemies"]
        )
        assert "生产召唤" in item["exclusive_enemy_scope"]
        assert record["metadata"]["engine_checks"][
            "standard_initial_exclusive_enemy_count"
        ] == len(expected)
        assert "CubexConstruct" not in expected


def test_production_origin_edges_closure_and_legal_action_crosschecks() -> None:
    data = result()
    inv = data["inventory"]
    graph = inv["combat_origin_graph"]
    edges = {(e["parent"], e["child"]) for e in graph["edges"]}
    assert len(edges) == 18 and graph["unresolved"] == []
    assert ("PhrogParasite", "Wriggler") in edges
    assert ("Ovicopter", "ToughEgg") in edges
    assert ("ToughEgg", "ToughEgg") in edges
    assert not any(parent == "LouseProgenitor" for parent, _ in edges)
    assert graph["scan"]["classified_v111_spawn_calls"] == 10
    expected = {
        enemy: {loc["map"] for loc in rows}
        for enemy, rows in inv["enemy_locations"].items()
    }
    for _ in range(20):
        for parent, child in edges:
            expected.setdefault(child, set()).update(expected.get(parent, set()))
    assert graph["enemy_maps"] == {
        enemy: sorted(maps) for enemy, maps in sorted(expected.items())
    }
    for item in inv["maps"]:
        exclusive = {enemy for enemy, maps in expected.items() if maps == {item["id"]}}
        assert {e["enemy"] for e in item["exclusive_enemies"]} == exclusive
        record = next(r for r in data["records"] if r["id"] == "map/" + item["id"])
        assert all(e["name"] in record["text"] for e in item["exclusive_enemies"])
    checks = data["verification"]["combat_origin_checks"]
    observed: dict[str, set[str]] = defaultdict(set)
    for check in checks:
        assert check["legal_action_only"] and check["game_version"] == "v0.111.0"
        for frame in check["actual_enemy_trajectory"]:
            observed[check["encounter"]].update(e["kind"] for e in frame)
    assert {"EyeWithTeeth"} <= observed["FOGMOG_NORMAL"]
    assert {"Wriggler"} <= observed["PHROG_PARASITE_ELITE"]
    assert {"FatGremlin", "SneakyGremlin"} <= observed["GREMLIN_MERC_NORMAL"]
    assert {"GasBomb"} <= observed["LIVING_FOG_NORMAL"]
    assert {"Parafright"} <= observed["THE_OBSCURA_NORMAL"]
    assert {"ToughEgg"} <= observed["OVICOPTER_NORMAL"]
    assert {"Zapbot", "Stabbot", "Guardbot", "Noisebot"} <= observed[
        "FABRICATOR_NORMAL"
    ]
    assert not any(
        child in world.TARGETS and parent != child for parent, child in edges
    )
    # cfg(test) 局部函数不会把后续生产工厂一起截掉。
    core = world.production(world.CORE + "lib.rs")
    assert "pub fn spawn_enemy(" in core and "fn drop_plan(" not in core


def test_reviewed_six_records_have_required_question_scope_and_source_chain() -> None:
    data = result()
    twig = next(r for r in data["records"] if r["id"] == "enemy/twig_slime_m")
    assert "包含树枝史莱姆（中）时" in twig["qa"][1]["question"]
    chain = world.event_pool_chain_sources()
    for item in data["inventory"]["maps"]:
        r = next(r for r in data["records"] if r["id"] == "map/" + item["id"])
        assert all(ref in r["metadata"]["sources"] for ref in chain)
    gen_code = world.production(world.GEN)
    assert "fn event_pools_for" in gen_code
    declared = next(
        ref for ref in chain if ref["path"] == world.GEN and ref["start_line"] == 81
    )
    assert declared["end_line"] == 81
    draw = next(
        r for r in data["records"] if r["id"] == "encounter/draw_and_repetition"
    )
    bag = world.block(world.GEN, r"impl GrabBag")[1]
    assert bag in draw["metadata"]["sources"]
    assert "不移除条目，也不进行随机抽取" in draw["text"]
    assert "用户指定" in data["inventory"]["metadata"]["event_inclusion_policy"]


def test_war_historian_is_quest_override_not_random_pool_or_user_exclusion() -> None:
    data = result()
    maps = data["inventory"]["maps"]
    assert [m["counts"]["events"] for m in maps] == [20, 13, 24, 15]
    assert "WAR_HISTORIAN_REPY" not in EXCLUDED_EVENT_IDS
    for item in maps:
        assert "WarHistorianRepy" not in {e["python_name"] for e in item["events"]}
        assert len(item["special_events"]) == (1 if item["id"] == "glory" else 0)
    quest = maps[-1]["special_events"][0]
    assert not quest["random_pool_candidate"]
    assert quest["replacement_conditions"] == {
        "act": 3,
        "master_deck_contains": "LANTERN_KEY",
    }
    assert quest["other_pick_event_identity_overrides"] == []
    glory = next(r for r in data["records"] if r["id"] == "map/glory")
    assert "任务事件：战史学家 付袭" in glory["text"]
    assert any(
        "战史学家 付袭" in qa["question"] and "普通随机事件池不会抽到" in qa["answer"]
        for qa in glory["qa"]
    )
    assert all(ref in glory["metadata"]["sources"] for ref in quest["sources"])
    check = data["verification"]["special_event_checks"][0]
    assert check["actual_event"] == "WarHistorianRepy" and check["act"] == 3
    assert check["actual_room"]["room_type"] == "event"


def test_actual_default_nine_config_selects_safe_dispatch_and_keeps_quest_available() -> (
    None
):
    from sim.env import EXCLUDED_EVENT_IDS as native_defaults

    env = SpireEnv().reset(13, mode="agent")
    assert env.excluded_events == native_defaults
    assert frozenset(env.excluded_events) == EXCLUDED_EVENT_IDS
    assert len(env.excluded_events) == 9
    assert "WAR_HISTORIAN_REPY" not in env.excluded_events
    config = result()["inventory"]["metadata"]["default_event_configuration"]
    assert config["excluded_event_ids"] == sorted(env.excluded_events)
    assert config["additional_excluded_event_ids"] == []
    assert config["dispatch_branch"] == "pick_event_with_exclusions"
    assert (
        config["exactly_default_nine"] and not config["empty_exclusion_fallback_used"]
    )
    assert any(ref["path"] == "sim/env.py" for ref in config["sources"])
    assert any(
        ref["path"].endswith("sts2-py/src/run_manager.rs") for ref in config["sources"]
    )
    assert all(
        ref in r["metadata"]["sources"]
        for r in result()["records"]
        if r["category"] == "map_contents"
        for ref in config["sources"]
    )
    quest = result()["verification"]["special_event_checks"][0]
    assert quest["actual_excluded_events"] == sorted(env.excluded_events)
    assert quest["uses_exactly_default_nine_exclusions"]
    assert quest["actual_event"] == "WarHistorianRepy"


def test_preview_reproducible_and_no_future_queue_or_hidden_draw_order() -> None:
    data = result()
    on_disk = json.loads(
        (world.ROOT / "data/knowledge/v0/preview/structure/world.json").read_text()
    )
    assert data == on_disk
    payload = json.dumps(data)
    for forbidden in [
        "events_shuffled",
        "rng_counters",
        "draw_pile",
        "pinned_top",
        "pinned_bottom",
        "normal_encounters",
        "elite_encounters",
    ]:
        assert forbidden not in payload
