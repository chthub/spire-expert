"""真实引擎执行、公开文本边界及目标版本生产源码漂移回归。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from typing import Any

import pytest

from datagen.knowledge.batch2 import event_support, events
from datagen.knowledge.source import CONTENT, CORE, ROOT, production_rust, scan_rust
from sim.env import EXCLUDED_EVENT_IDS, SpireEnv


@pytest.fixture(scope="module")
def generated() -> dict[str, Any]:
    return events.generate()


def test_generation_contract_and_exhaustive_inventory(generated):
    assert len(generated["entities"]) == 16
    catalog = event_support.event_catalog()
    assert len(catalog) == 57  # 66项数据库事件减去统一排除的9项。
    assert set(generated["inventory"]) == set(catalog)
    selected = {row["entity_id"] for row in generated["entities"]}
    pending = {row["entity_id"] for row in generated["pending"]}
    assert not selected & pending
    assert selected | pending == set(catalog)
    assert not selected & set(EXCLUDED_EVENT_IDS)
    assert not set(EXCLUDED_EVENT_IDS) & set(catalog)
    assert not {"DEPRECATED_EVENT", "DEPRECATED_ANCIENT_EVENT", "NEOWS_BLESSING"} & set(
        catalog
    )
    assert len(pending) == 41
    assert "MUSEUM_OF_TORTURE" not in catalog  # 仅 v0.113 的事件。
    for row in generated["pending"]:
        assert row["status"] in {"blocked", "not_sampled"}
        assert row["reason"] and row["reason_category"]
        assert not re.search(r"[A-Za-z]", row["reason_category"])
        assert row["status"] == "not_sampled"  # 当前首屏广度扫描未遇到接口异常。
    json.dumps(generated, ensure_ascii=False, allow_nan=False)


def test_chinese_public_text_and_independent_templates(generated):
    train_questions, exam_questions = set(), set()
    for entity in generated["entities"]:
        assert entity["category"] == "events"
        assert "```rust" in entity["document"]
        for row in entity["qa"]:
            train_questions.add(row["question"])
            assert not re.search(r"[A-Za-z_]", row["question"] + row["answer"])
            assert "JSON" not in row["question"]
        for row in entity["exams"]:
            exam_questions.add(row["question"])
            assert not re.search(r"[A-Za-z_]", row["question"])
            if "options" in row:
                assert len(set(row["options"])) == 4
                assert row["answer"] in "ABCD"
                assert not any(
                    re.search(r"[A-Za-z_]", option) for option in row["options"]
                )
            else:
                assert type(row["answer"]) is int
        assert entity["audit"]["train_seeds"] == [20, 21, 22]
        assert entity["audit"]["exam_seeds"] == [23, 24]
    assert not train_questions & exam_questions


def test_every_path_executed_with_five_numerical_variations(generated):
    total = 0
    for event, entity in zip(events.EVENTS, generated["entities"], strict=True):
        records = [r for r in entity["evidence"] if r["kind"] == "engine_execution"]
        assert len(records) == len(event.choices) * 5
        for choice, group in zip(
            event.choices,
            [records[i : i + 5] for i in range(0, len(records), 5)],
            strict=True,
        ):
            assert {r["seed"] for r in group} == set(range(20, 25))
            assert len({r["before"]["hp"] for r in group}) == 5
            assert len({r["before"]["max_hp"] for r in group}) == 5
            assert len({r["before"]["gold"] for r in group}) == 5
            assert len({len(r["before"]["deck"]) for r in group}) == 5
            for record in group:
                assert record["game_version"] == "v0.111.0"
                assert record["advance_via"] == "SpireEnv.step"
                events.validate_execution(event, choice, record)
        for exam in entity["exams"]:
            if "options" not in exam:
                actual = entity["evidence"][exam["evidence_index"]]
                choice = event.choices[int(exam["fact_group"].rsplit(":", 1)[-1])]
                after = actual["after"]
                assert exam["answer"] == (
                    len(after["deck"])
                    if choice.metric == "deck"
                    else after[choice.metric]
                )
        total += len(records)
    assert total == 175


def test_live_source_units_strip_comments_tests_and_other_version_branch(generated):
    for entity in generated["entities"]:
        for record in entity["evidence"]:
            if record["kind"] != "source":
                continue
            assert (ROOT / record["path"]).is_file()
            assert record["start_line"] <= record["end_line"]
            assert record["game_version"] == "v0.111.0"
            assert not any(t.kind == "comment" for t in scan_rust(record["code"]))
            assert "#[test]" not in record["code"]
            assert "#[cfg(test)]" not in record["code"]
    unrest = next(e for e in generated["entities"] if e["entity_id"] == "UNREST_SITE")
    rarity = next(
        r
        for r in unrest["evidence"]
        if r["kind"] == "source" and "fn event_relic_rarity" in r["code"]
    )
    assert "state.roll_reward_relic_rarity()" in rarity["code"]
    assert "V0_113_0" not in rarity["code"]
    assert rarity["specialized_branches"] == 1


def test_live_source_gate_thresholds_and_pool_maps():
    refs = events.condition_guards(event_support.event_catalog())
    assert len(refs) == 6
    code = production_rust((ROOT / (CONTENT + "events/act1_overgrowth.rs")).read_text())
    assert "THE_LEGENDS_HP_THRESHOLD: i32 = 10" in code
    assert "TEA_MASTER_BONE_COST: i32 = 50" in code
    assert "TEA_MASTER_EMBER_COST: i32 = 150" in code
    code = production_rust((ROOT / (CONTENT + "events/shared.rs")).read_text())
    assert "COLOSSAL_FLOWER_HP_GATE: i32 = 19" in code
    code = production_rust((ROOT / (CORE + "runstate.rs")).read_text())
    assert "0.83" in code  # 50%普通，33%罕见，17%稀有的生产分界。
    assert event_support.pool_locations("SunkenStatue") == [
        "第一幕的密林",
        "第一幕的暗港",
    ]
    assert event_support.pool_locations("HungryForMushrooms") == ["第三幕的荣耀"]


@pytest.mark.parametrize(
    ("gold", "enabled"),
    [
        (49, [False, False, True]),
        (50, [True, False, True]),
        (149, [True, False, True]),
        (150, [True, True, True]),
    ],
)
def test_tea_master_available_actions_follow_real_gold_gate(gold, enabled):
    env = event_support.fixture(30, gold=gold)
    rm: Any = env.rm
    rm.debug_enter_event("TEA_MASTER")
    infos = rm.event_option_infos()
    assert [row["enabled"] for row in infos] == enabled
    choices = {a["idx"] for a in env.legal_actions() if a["action"] == "event_choice"}
    assert choices == {i for i, allowed in enumerate(enabled) if allowed}


def test_healing_caps_and_max_hp_loss_clamps_are_engine_results():
    for ident, option, hp, maximum, expected_hp, expected_max in (
        ("SAPPHIRE_SEED", "eat", 78, 80, 80, 80),
        ("SPIRIT_GRAFTER", "let_it_in", 75, 80, 80, 80),
        ("DROWNING_BEACON", "climb", 78, 80, 67, 67),
        ("UNREST_SITE", "kill", 10, 15, 7, 7),
    ):
        event = next(e for e in events.EVENTS if e.ident == ident)
        choice = next(c for c in event.choices if c.path == (option,))
        record = event_support.execute(
            ident, (option,), 20, hp=hp, max_hp=maximum, act=event.act
        )
        events.validate_execution(event, choice, record)
        assert record["after"]["hp"] == expected_hp
        assert record["after"]["max_hp"] == expected_max


@pytest.mark.parametrize(
    ("ident", "option", "minimum", "maximum"),
    [("LOST_WISP", "search", 45, 75), ("SUNKEN_STATUE", "dive", 101, 121)],
)
def test_real_random_gold_respects_display_and_reaches_both_endpoints(
    ident, option, minimum, maximum
):
    observed = set()
    for seed in range(20, 200):
        record = event_support.execute(ident, (option,), seed)
        gained = record["after"]["gold"] - record["before"]["gold"]
        assert minimum <= gained <= maximum
        assert gained == record["event_actions"][0]["vars"]["Gold"]
        observed.add(gained)
    assert min(observed) == minimum
    assert max(observed) == maximum


def test_deferred_effects_and_interactive_choices_use_spire_env(monkeypatch):
    calls = []
    original = SpireEnv.step

    def wrapped(self, action):
        calls.append(action["action"])
        return original(self, action)

    monkeypatch.setattr(SpireEnv, "step", wrapped)
    record = event_support.execute("SPIRIT_GRAFTER", ("rejection",), 25)
    assert record["immediate"]["hp"] == 40
    assert record["after"]["hp"] == 30
    assert calls == ["event_choice", "upgrade_deck_card"]
    calls.clear()
    record = event_support.execute("WELLSPRING", ("bathe",), 25)
    assert not any(c[0] == "Guilty" for c in record["immediate"]["deck"])
    assert Counter(c[0] for c in record["after"]["deck"])["Guilty"] == 1
    assert calls == ["event_choice", "remove_deck_card"]
    assert len(record["before"]["deck"]) == len(record["after"]["deck"])


def test_validation_rejects_false_labels_and_reserved_training_seeds():
    event = next(e for e in events.EVENTS if e.ident == "SPIRIT_GRAFTER")
    choice = next(c for c in event.choices if c.path == ("rejection",))
    record = event_support.execute(event.ident, choice.path, 25)
    forged = copy.deepcopy(record)
    forged["after"]["hp"] += 1
    with pytest.raises(AssertionError):
        events.validate_execution(event, choice, forged)
    with pytest.raises(ValueError, match="保留评测"):
        event_support.fixture(19)
    with pytest.raises(ValueError, match="禁止入训"):
        event_support.execute(EXCLUDED_EVENT_IDS[0], ("abstain",), 20)


@pytest.fixture(scope="module")
def full_generated() -> dict[str, Any]:
    return events.generate(full=True)


def test_full_inventory_retains_text_for_all_57_events(full_generated):
    from datagen.knowledge.batch2.generate import validate_domain

    validate_domain("events", full_generated, full=True)
    assert len(full_generated["entities"]) == 57
    assert {e["entity_id"] for e in full_generated["entities"]} == set(
        full_generated["inventory"]
    )
    assert len(full_generated["pending"]) == 41
    for row in full_generated["pending"]:
        assert row["status"] == "blocked"
        assert "未选样例" not in row["reason_category"] + row["reason"]
    for entity in full_generated["entities"]:
        assert entity["document"] and entity["qa"]
        counts = entity["audit"]["check_summary"]
        assert counts["source_checks"] == counts["source_passed"] > 0
        assert counts["engine_checks"] == counts["engine_passed"]
        assert not entity["audit"].get("probe_error")
        if entity["audit"]["support_level"] != "engine_verified_fixture_paths":
            assert not any(
                type(row.get("answer_value")) in (int, float) for row in entity["qa"]
            )
            assert not any("options" not in row for row in entity["exams"])
            assert entity["audit"]["unverified_scope"]
    json.dumps(full_generated, ensure_ascii=False, allow_nan=False)


def test_source_format_and_short_source_labels(full_generated):
    example = "fn f() {\n    call();\n\n    next();\n}\n"
    assert event_support.compact(example) == example.rstrip("\n")
    for entity in full_generated["entities"]:
        blocks = entity["document"].split("```rust\n")
        outside = blocks[0]
        for block in blocks[1:]:
            code, tail = block.split("```", 1)
            assert "\n" in code and "    " in code
            outside += tail
        assert "third_party/" not in outside
        assert not re.search(r"第\d+至\d+行|实现：", outside)
        assert not any(
            word in outside
            for word in (
                "无额外资源门槛",
                "没有随机范围",
                "两个选项均可用",
                "审计",
                "夹具",
            )
        )


def test_only_scalar_training_answers_are_format_eligible(full_generated):
    scalar_count = 0
    for entity in full_generated["entities"]:
        train = {row["question"] for row in entity["qa"]}
        assert not train & {row["question"] for row in entity["exams"]}
        for row in entity["qa"]:
            assert not re.search(
                r"[A-Za-z_]", row["question"] + "".join(row.get("options", []))
            )
            if "answer_value" not in row:
                assert not re.search(r"[A-Za-z_]", row["answer"])
                assert "JSON" not in row["question"]
                continue
            scalar_count += 1
            value = row["answer_value"]
            if type(value) is str:
                assert value in "ABCD" and len(value) == 1
                assert len(set(row["options"])) == 4
            else:
                assert type(value) in (int, float)
                record = entity["evidence"][row["evidence_index"]]
                assert record["kind"] == "engine_execution"
    assert scalar_count > 100


def test_distractors_are_provenanced_real_options(full_generated):
    from datagen.knowledge.batch2.event_full import clean_prose
    from datagen.knowledge.batch2.event_rules import as_records

    facts = as_records()
    allowed = {
        (e.ident, c.label, clean_prose(c.effect))
        for e in events.EVENTS
        for c in e.choices
    }
    allowed |= {
        (ident, c["label"], clean_prose(c["effect"]))
        for ident, item in facts.items()
        for c in item["choices"]
    }
    for entity in full_generated["entities"]:
        for row in entity["qa"] + entity["exams"]:
            if "options" not in row:
                continue
            assert len(row["distractor_sources"]) == 3
            for source in row["distractor_sources"]:
                assert (
                    source["entity_id"],
                    source["label"],
                    source["effect"],
                ) in allowed
                assert source["effect"] in row["options"]
            assert "不改变生命、金币、牌组或遗物，直接离开。" not in row["options"]


def test_normal_ancient_pools_do_not_use_three_fallback_relics(full_generated):
    entities = {e["entity_id"]: e for e in full_generated["entities"]}
    for ident in ("NONUPEIPE", "TANX", "VAKUU", "TEZCATARA", "PAEL", "OROBAS", "DARV"):
        entity = entities[ident]
        assert entity["audit"]["source_option_count"] >= 10
        source_units = [r for r in entity["evidence"] if r["kind"] == "source"]
        assert any(r["path"].endswith("boss_ancient_offers.rs") for r in source_units)
        assert not any(r["path"].endswith("shared.rs") for r in source_units)
        assert not any(
            "V0_107_1 =>" in r["code"] or "V0_113_0 =>" in r["code"]
            for r in source_units
        )
    assert "沙堡" in entities["OROBAS"]["document"]
    assert "第三幕" in entities["WAR_HISTORIAN_REPY"]["qa"][2]["answer"]


def test_source_facts_fail_on_semantic_source_drift():
    from datagen.knowledge.batch2.event_full import source_checks
    from datagen.knowledge.batch2.event_rules import as_records

    catalog = event_support.event_catalog()
    source_units = event_support.entity_sources("ZEN_WEAVER", catalog)
    forged = copy.deepcopy(source_units)
    for record in forged:
        record["code"] = record["code"].replace(
            "ZEN_WEAVER_BREATHING_COST: i32 = 50", "ZEN_WEAVER_BREATHING_COST: i32 = 25"
        )
    with pytest.raises(AssertionError):
        source_checks("ZEN_WEAVER", as_records()["ZEN_WEAVER"], forged)
