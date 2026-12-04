"""仅检查首批20实体；CPU机制夹具，不使用模型、搜索或GPU。"""

from __future__ import annotations

import copy
import json
from collections import Counter

import pytest

from datagen.knowledge import facts as module


@pytest.fixture(scope="module")
def records():
    return {r["id"]: r for r in module.sample_facts()}


def fact(records, id_, key, *, variant=None, ascension=None):
    matches = [
        f
        for f in records[id_]["facts"]
        if f["key"] == key
        and f.get("variant") == variant
        and f.get("ascension") == ascension
    ]
    assert len(matches) == 1, (id_, key, variant, ascension)
    return matches[0]


def test_exact_twenty_entities_and_provenance(records):
    assert len(records) == 20
    assert Counter(r["category"] for r in records.values()) == dict.fromkeys(
        module.SAMPLE_IDS, 5
    )
    assert set(records) == {id_ for ids in module.SAMPLE_IDS.values() for id_ in ids}
    for record in records.values():
        assert record["game_version"] == "v0.111.0"
        assert record["name_zh"] and record["name_en"]
        assert "character" in record and "rarity" in record
        assert record["engine_build"]
        assert set(record["descriptions"]) == {"zhs", "eng"}
        for f in record["facts"]:
            assert {"key", "label", "value", "source"} <= f.keys()
            source = f["source"]
            assert source["kind"] in {
                "engine_source",
                "engine_execution",
                "database_field",
            }
            if source["kind"] == "database_field":
                assert record["category"] == "cards"
                assert f["key"] in {"card_type", "target_type"}
                assert source["entity_id"] == record["id"]
                assert source["field"] in {"type", "target"}
                assert isinstance(f["value"], str)
                rows = json.loads((module.ROOT / source["path"]).read_text())
                row = next(r for r in rows if r["id"] == source["entity_id"])
                assert f["value"] == row[source["field"]]
            assert (module.ROOT / source["path"]).is_file()
            assert source["detail"] and source["game_version"] == "v0.111.0"
            if source["kind"] == "engine_source":
                assert source["line"] > 0
    # 可直接序列化，未夹入Path、set或引擎对象。
    json.dumps(list(records.values()), ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize(
    "id_,cost,base_damage,upgraded_damage",
    [
        ("MEMENTO_MORI", 1, 9, 11),
        ("PRECISE_CUT", 0, 13, 16),
        ("REAVE", 1, 10, 13),
        ("ANGER", 0, 6, 8),
        ("ECHO_FORM", 3, 0, 0),
    ],
)
def test_card_variants_from_versioned_instances(
    records, id_, cost, base_damage, upgraded_damage
):
    for variant, damage in (("base", base_damage), ("upgraded", upgraded_damage)):
        assert fact(records, id_, "base_cost", variant=variant)["value"] == cost
        assert fact(records, id_, "base_damage", variant=variant)["value"] == damage
        assert records[id_]["descriptions"]["eng"][variant]
        assert records[id_]["type"] in {"Attack", "Power"}
        assert records[id_]["target"]
        for key, field in (("card_type", "type"), ("target_type", "target")):
            classification = fact(records, id_, key, variant=variant)
            assert classification["value"] == records[id_][field]
            assert classification["source"]["kind"] == "database_field"
            assert classification["source"]["field"] == field
        if id_ != "ECHO_FORM":
            assert (
                fact(records, id_, "executed_damage", variant=variant)["value"]
                == damage
            )


def test_two_calculated_cards_are_rerendered_not_codex_fallback(records):
    for id_, base, upgraded in (("MEMENTO_MORI", 9, 11), ("PRECISE_CUT", 13, 16)):
        for variant, value in (("base", base), ("upgraded", upgraded)):
            assert (
                fact(records, id_, "calculated_damage", variant=variant)["value"]
                == value
            )
            for lang in ("zhs", "eng"):
                assert str(value) in records[id_]["descriptions"][lang][variant]
                assert "{" not in records[id_]["descriptions"][lang][variant]
    assert (
        fact(records, "MEMENTO_MORI", "extra_damage", variant="upgraded")["value"] == 5
    )
    assert (
        fact(records, "PRECISE_CUT", "extra_damage", variant="upgraded")["value"] == 2
    )


def test_generated_cards_and_echo_keyword_change(records):
    for variant, upgraded in (("base", False), ("upgraded", True)):
        assert fact(records, "REAVE", "generated_souls", variant=variant)["value"] == {
            "count": 1,
            "upgraded": [upgraded],
        }
        assert fact(records, "ANGER", "generated_copies", variant=variant)["value"] == 1
        assert fact(records, "ECHO_FORM", "echo_form", variant=variant)["value"] == 1
    assert "ethereal" in fact(records, "ECHO_FORM", "flags", variant="base")["value"]
    assert (
        "ethereal"
        not in fact(records, "ECHO_FORM", "flags", variant="upgraded")["value"]
    )


@pytest.mark.parametrize(
    "id_,key,value",
    [
        ("FLEX_POTION", "strength", 5),
        ("FIRE_POTION", "damage", 20),
        ("DEXTERITY_POTION", "dexterity", 2),
        ("BLOCK_POTION", "block", 12),
        ("STRENGTH_POTION", "strength", 2),
    ],
)
def test_potions_actual_execution(records, id_, key, value):
    assert fact(records, id_, key)["value"] == value
    assert fact(records, id_, key)["source"]["kind"] == "engine_execution"
    assert str(value) in records[id_]["descriptions"]["eng"]
    assert str(value) in records[id_]["descriptions"]["zhs"]
    if id_ == "FLEX_POTION":
        assert fact(records, id_, "strength_after_turn")["value"] == 0


@pytest.mark.parametrize(
    "id_,key",
    [("ANCHOR", "block"), ("VAJRA", "strength"), ("BAG_OF_PREPARATION", "extra_draw")],
)
def test_relic_source_numbers_match_engine_execution(records, id_, key):
    # 让牌组足够长，以免抽牌数被牌组大小截断。
    deck = ["ANGER"] * 10
    plain = module._serialize(module._scenario(deck=deck))
    boosted = module._serialize(module._scenario(deck=deck, relics=[id_]))
    if id_ == "ANCHOR":
        actual = boosted["player"]["block"] - plain["player"]["block"]
    elif id_ == "VAJRA":
        actual = module._powers(boosted["player"]).get("STRENGTH", 0)
    else:
        actual = len(boosted["deck"]["hand"]) - len(plain["deck"]["hand"])
    assert actual == fact(records, id_, key)["value"]
    # 事实主来源确实是源码；本测试执行交叉核对并不改写主来源类型。
    assert fact(records, id_, key)["source"]["kind"] == "engine_source"


def test_burning_blood_source_matches_victory(records):
    env = module._owner(
        module._scenario(deck=["ANGER+1"] * 5, relics=["BURNING_BLOOD"])
    )
    # 先自然承受一次BUTT，避免满血时治疗被上限截断。
    module._end_turn(env)
    victory_before_hp = None
    for _ in range(20):
        if not env.in_combat:
            break
        actions = env.legal_actions()
        attacks = [a for a in actions if a["action"] == "play_card"]
        if attacks:
            victory_before_hp = module._wire(env)["player"]["hp"]
            env.step(attacks[0])
        else:
            module._end_turn(env)
    assert not env.in_combat
    assert env.rm is not None and victory_before_hp is not None
    assert (
        env.rm.current_hp - victory_before_hp
        == fact(records, "BURNING_BLOOD", "heal")["value"]
    )


def test_mummified_hand_real_trigger(records):
    env = module._owner(
        module._scenario(deck=["ECHO_FORM_CARD", "REAVE"], relics=["MUMMIFIED_HAND"])
    )
    before = module._wire(env)
    hand = before["deck"]["hand"]
    power_index = next(i for i, c in enumerate(hand) if c["id"] == "ECHO_FORM_CARD")
    env.step(
        next(
            a
            for a in env.legal_actions()
            if a["action"] == "play_card" and a["hand_idx"] == power_index
        )
    )
    after = module._wire(env)
    assert after["deck"]["hand"][0]["cost_override"] == 0
    assert (
        fact(records, "MUMMIFIED_HAND", "candidate_pools")["source"]["kind"]
        == "engine_source"
    )


@pytest.mark.parametrize(
    "id_,low,high",
    [
        ("SHRINKER_BEETLE", (38, 40), (40, 42)),
        ("NIBBIT", (42, 46), (44, 48)),
        ("FUZZY_WURM_CRAWLER", (55, 57), (58, 59)),
        ("LAGAVULIN_MATRIARCH", (222, 222), (233, 233)),
        ("AEONGLASS", (512, 512), (535, 535)),
    ],
)
def test_hp_all_eleven_ascensions_and_actual_spawns(records, id_, low, high):
    for ascension in range(11):
        expected = high if ascension >= 8 else low
        assert fact(records, id_, "hp_min", ascension=ascension)["value"] == expected[0]
        assert fact(records, id_, "hp_max", ascension=ascension)["value"] == expected[1]
        for seed in range(8):
            cs = module._scenario(id_, ascension, seed=seed)
            assert cs.game_version == "v0.111.0"
            hp = module._serialize(cs)["encounter"][0]["max_hp"]
            assert expected[0] <= hp <= expected[1]


def test_every_monster_move_every_ascension(records):
    for id_, (_, _, _, moves) in module.MONSTERS.items():
        for ascension in range(11):
            actual = {
                f["key"].split(".")[1]
                for f in records[id_]["facts"]
                if f.get("ascension") == ascension and f["key"].startswith("move.")
            }
            assert actual == moves | (
                {"WAKE_UP_MOVE"} if id_ == "LAGAVULIN_MATRIARCH" else set()
            )
            for move in moves:
                for field in ("damage_per_hit", "hits", "block_gain"):
                    f = fact(records, id_, f"move.{move}.{field}", ascension=ascension)
                    assert f["source"]["kind"] == "engine_execution"
                    assert isinstance(f["value"], int)
        for value in records[id_]["move_execution_audit"]:
            assert (
                value["actual_player_hp_loss"]
                == (value["damage_per_hit"] + value["strength_before"]) * value["hits"]
            )
    assert (
        fact(records, "LAGAVULIN_MATRIARCH", "move.WAKE_UP_MOVE.intent", ascension=0)[
            "source"
        ]["kind"]
        == "engine_source"
    )
    assert not any(
        "follow_up" in f["key"] for record in records.values() for f in record["facts"]
    )


def test_a8_a9_thresholds_current_version_and_statuses(records):
    def move(id_, name, a):
        prefix = f"move.{name}."
        return {
            f["key"].removeprefix(prefix): f["value"]
            for f in records[id_]["facts"]
            if f["key"].startswith(prefix) and f.get("ascension") == a
        }

    for a in range(11):
        assert move("NIBBIT", "SLICE", a)["block_gain"] == (6 if a >= 8 else 5)
        assert move("NIBBIT", "SLICE", a)["damage_per_hit"] == (7 if a >= 9 else 6)
        assert move("NIBBIT", "HISS", a)["self_power_changes.STRENGTH"] == (
            3 if a >= 9 else 2
        )
        assert move("AEONGLASS", "EBB_MOVE", a)["damage_per_hit"] == (
            26 if a >= 9 else 22
        )
        assert move("AEONGLASS", "EBB_MOVE", a)["block_gain"] == 33
        assert move("AEONGLASS", "EYE_LASERS_MOVE", a)["hits"] == 2
        assert move("AEONGLASS", "INCREASING_INTENSITY_MOVE", a)[
            "generated_wither"
        ] == (2 if a >= 9 else 1)
        assert move("SHRINKER_BEETLE", "SHRINK", a)["player_power_changes.SHRINK"] == -1
        siphon = move("LAGAVULIN_MATRIARCH", "SOUL_SIPHON", a)
        assert (
            siphon["player_power_changes.STRENGTH"]
            == siphon["player_power_changes.DEXTERITY"]
            == -2
        )
        assert move("LAGAVULIN_MATRIARCH", "SLEEP", a)["block_gain"] == 0
    # 不把Inhale后的实际11伤害当成永久基础4伤害，也不把旧catalog的26当新版A0 EBB。
    assert move("FUZZY_WURM_CRAWLER", "ACID_GOOP", 0)["damage_per_hit"] == 4
    audit = next(
        x
        for x in records["FUZZY_WURM_CRAWLER"]["move_execution_audit"]
        if x["move"] == "ACID_GOOP" and x["ascension"] == 0
    )
    assert audit["actual_player_hp_loss"] == 11


def test_database_numeric_fields_and_ready_descriptions_are_never_authority(
    records, monkeypatch
):
    original_loads = json.loads

    def poisoned_loads(text, *args, **kwargs):
        rows = original_loads(text, *args, **kwargs)
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and row.get("id") in records:
                    row["vars"] = {"CalculatedDamage": 987654}
                    row["vars_upgraded"] = {"CalculatedDamage": 987654}
                    row["hp"] = {"min": 987654, "max": 987654}
                    row["cost"] = 987654
                    row["desc"] = {"eng": "987654", "zhs": "987654"}
        return rows

    monkeypatch.setattr(module.json, "loads", poisoned_loads)
    assert {r["id"]: r for r in module.sample_facts()} == records


def test_unknown_hp_syntax_fails_closed(monkeypatch):
    production = module._production

    def changed(path):
        text = production(path)
        if path.endswith("/monsters.rs"):
            text = text.replace(
                "get_value_if_ascension(ascension, ToughEnemies, 44, 42)",
                "unknown_hp(ascension)",
            )
        return text

    monkeypatch.setattr(module, "_production", changed)
    with pytest.raises(ValueError, match="未知HP语法"):
        module._hp_bounds("Nibbit", 0)


def test_block_gain_rejects_prior_block(monkeypatch):
    original_wire = module._wire

    def with_old_block(env):
        wire = original_wire(env)
        if wire["encounter"][0]["move_state"] == "SLICE":
            wire["encounter"][0]["block"] = 1
        return wire

    monkeypatch.setattr(module, "_wire", with_old_block)
    row = next(
        r
        for r in json.loads((module.ROOT / "gamedb/v0.111.0/monsters.json").read_text())
        if r["id"] == "NIBBIT"
    )
    with pytest.raises(ValueError, match="旧格挡或覆甲"):
        module._monster_facts({"facts": []}, row)


def test_records_are_fresh_and_no_other_knowledge_module_is_needed(records):
    independent = copy.deepcopy(records["MEMENTO_MORI"])
    independent["facts"][0]["value"] = "污染副本"
    assert records["MEMENTO_MORI"]["facts"][0]["value"] != "污染副本"
    source = (module.ROOT / "datagen/knowledge/facts.py").read_text()
    assert "from datagen.knowledge" not in source
    assert "monster_moves(" not in source
