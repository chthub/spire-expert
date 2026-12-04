"""全量候选独立于历史样例：枚举守恒、真实来源、版本、预算与去重。"""

import json
import re
from hashlib import sha256
from pathlib import Path

import pytest

from datagen.knowledge import full_source as full
from datagen.knowledge import source


@pytest.fixture(scope="module")
def all_entities():
    result = {}
    failures = {}
    for category in ("cards", "relics", "potions", "monsters"):
        result[category] = {}
        failures[category] = {}
        for ident in full.entity_ids(category):
            try:
                result[category][ident] = full.entity_sources(category, ident)
            except ValueError as exc:
                failures[category][ident] = str(exc)
    return result, failures


def test_all_database_ids_accounted_for(all_entities):
    records, failures = all_entities
    expected = {"cards": 595, "relics": 298, "potions": 64, "monsters": 116}
    for category, count in expected.items():
        ids = full.entity_ids(category)
        assert len(ids) == len(set(ids)) == count
        assert set(records[category]) | set(failures[category]) == set(ids)
        assert not failures[category], failures[category]
        assert len(records[category]) == count
    assert "DENSE_VEGETATION_WRIGGLER" in records["monsters"]
    assert not (
        {
            "BIG_DUMMY",
            "ONE_HP_MONSTER",
            "TEN_HP_MONSTER",
            "SINGLE_ATTACK_MOVE_MONSTER",
            "MULTI_ATTACK_MOVE_MONSTER",
        }
        & set(records["monsters"])
    )


def test_full_entity_sources_are_real_clean_and_deduplicated(all_entities):
    records, _ = all_entities
    files = {}
    for category in records.values():
        for ident, rows in category.items():
            assert rows, ident
            keys = []
            for row in rows:
                path = source.ROOT / row["path"]
                assert path.is_file()
                if path not in files:
                    raw = path.read_bytes()
                    files[path] = (len(raw.splitlines()), sha256(raw).hexdigest())
                line_count, digest = files[path]
                assert 1 <= row["start_line"] <= row["end_line"] <= line_count
                assert row["source_sha256"] == digest
                assert row["code_sha256"] == sha256(row["code"].encode()).hexdigest()
                tokens = source.scan_rust(row["code"])
                assert row["code"] and not any(t.kind == "comment" for t in tokens)
                normalized = "".join(t.text for t in tokens if t.kind == "code")
                assert "#[test]" not in normalized and "#[cfg(test)]" not in normalized
                assert "#[doc=" not in normalized
                assert "v0.111.0" in row["version_note"]
                assert row["version_status"] in {
                    "v0.111.0",
                    "version_parameter_fixed",
                    "contains_other_versions",
                }
                assert (
                    "unit_kind" in row
                    and "parent_signature" in row
                    and "is_fragment" in row
                )
                keys.append(
                    (
                        row["path"],
                        row["start_line"],
                        row["end_line"],
                        row["code_sha256"],
                    )
                )
            assert len(keys) == len(set(keys)), ident


@pytest.mark.parametrize(
    "category", ["cards", "relics", "potions", "monsters", "unrecognized"]
)
def test_unknown_ids_fail_explicitly(category):
    with pytest.raises(KeyError):
        full.entity_sources(category, "THIS_ENTITY_DOES_NOT_EXIST")


def test_new_api_does_not_expand_historical_approval():
    with pytest.raises(KeyError):
        source.extract_entity("cards", "CALCULATED_GAMBLE")
    assert full.entity_sources("cards", "CALCULATED_GAMBLE")
    assert (
        full.entity_sources("card", "anger")[0]["code"]
        == full.entity_sources("cards", "ANGER")[0]["code"]
    )


def test_card_aliases_and_actual_v0111_overlay():
    for ident in ("ECHO_FORM", "AUTOMATION", "ONE_FOR_ALL", "SLOTH"):
        assert full.entity_sources("cards", ident)
    reave = full.entity_sources("cards", "REAVE")
    code = "\n".join(r["code"] for r in reave)
    assert "s.base_damage = 10" in code and "CardId::Reave => damage(13)" in code
    assert any("v0.111.0 专用覆盖" in r["version_note"] for r in reave)
    assert "soul.rs" in "\n".join(r["path"] for r in reave)


def test_dowsing_is_real_unplayable_quest_not_missing_implementation():
    rows = full.entity_sources("cards", "DOWSING")
    code = "\n".join(r["code"] for r in rows)
    assert "CardId::Dowsing" in code and "UNPLAYABLE" in code
    assert "tick_dowsing_quests_v0111" in code and "CardId::Abundance" in code
    maximum = next(r for r in rows if "fn dowsing_max_rooms" in r["code"])
    assert "5" in maximum["code"] and "V0_113_0" not in maximum["code"]


def test_entity_sources_are_specific_not_entire_dispatch_tables():
    anchor = full.entity_sources("relics", "ANCHOR")
    assert any(r["path"].endswith("relic_effects/anchor.rs") for r in anchor)
    assert all("listener_alchemical_coffer" not in r["code"] for r in anchor)
    fire = full.entity_sources("potions", "FIRE_POTION")
    assert any("drink_fire_potion" in r["code"] for r in fire)
    assert all("PotionKind::BloodPotion" not in r["code"] for r in fire)
    fishing = full.entity_sources("relics", "FISHING_ROD")
    assert any(
        r["path"].endswith("run_bridge.rs") and "FishingRod" in r["code"]
        for r in fishing
    )
    assert any("FISHING_ROD_COMBATS: i32 = 3" in r["code"] for r in fishing)
    knight = full.entity_sources("monsters", "MECHA_KNIGHT")
    dispatch = [r for r in knight if r["path"].endswith("monster_dispatch.rs")]
    assert len(dispatch) == 1
    assert "create_mecha_knight_v0111_ai" in dispatch[0]["code"]
    assert "create_mecha_knight_ai()" not in dispatch[0]["code"]


def test_whispering_earring_keeps_only_its_implementation_and_special_cases(
    token_count,
):
    from datagen.knowledge.full import entity_document

    rows = full.entity_sources("relics", "WHISPERING_EARRING")
    assert len(rows) <= 10
    code = "\n".join(row["code"] for row in rows)
    definitions = set(re.findall(r"\bfn\s+([A-Za-z_]\w*)", code))
    dedicated = {
        "whispering_earring_auto_play",
        "whispering_earring_first_playable",
        "whispering_earring_target",
    }
    assert definitions == dedicated | {"paels_eye_any_cards_played_this_turn"}
    assert "WHISPERING_EARRING_MAX_CARDS: u8 = 13" in code
    assert "Self::WhisperingEarring =>" in code
    assert any(
        row["unit_kind"] == "match_arm"
        and "RelicKind::WhisperingEarring" in row["code"]
        for row in rows
    )
    # 保留完整专用函数及通用函数调用，不靠截断/拆篇去掉公共实现。
    for name in dedicated:
        original = full._symbol(source.CORE + "combat_loop.rs", "fn:" + name)
        assert any(row["code"] == original["code"] for row in rows)
    assert "resolve_auto_played_card_with(" in code
    assert "effective_card_cost(" in code
    assert "fn resolve_auto_played_card_with" not in code
    assert "fn effective_card_cost" not in code
    assert "fn relic_modify_max_energy" not in code

    db = json.loads((source.ROOT / "gamedb/v0.111.0/relics.json").read_text())
    relic = next(row for row in db if row["id"] == "WHISPERING_EARRING")
    entity = {
        "id": relic["id"],
        "category": "relics",
        "facts": [],
        "name_zh": relic["name"]["zhs"],
        "name_en": relic["name"]["eng"],
        "rarity": relic["rarity"],
        "character": relic.get("pool", "shared"),
        "descriptions": relic["desc"],
    }
    document = entity_document(entity, rows)
    assert document["metadata"]["sources"] == rows
    assert token_count(document["text"]) < 6000


def test_public_dependency_boundary_stops_generic_dispatch_recursion(monkeypatch):
    path = source.CORE + "hooks.rs"
    catalog = {
        "fn:dispatch_after_card_played": [(1, 1)],
        "fn:whispering_earring_helper": [(2, 2)],
        "const:WHISPERING_EARRING_MAX_CARDS": [(3, 3)],
        "fn:shared_game_rule": [(4, 4)],
    }
    bodies = {
        1: "fn dispatch_after_card_played() { shared_game_rule(); }",
        2: "fn whispering_earring_helper() { dispatch_after_card_played(); shared_game_rule(); WHISPERING_EARRING_MAX_CARDS; }",
        3: "const WHISPERING_EARRING_MAX_CARDS: u8 = 13;",
        4: "fn shared_game_rule() {}",
    }
    monkeypatch.setattr(full, "_catalog", lambda _: catalog)
    monkeypatch.setattr(
        full,
        "_record",
        lambda path, a, b, **_: {
            "path": path,
            "start_line": a,
            "end_line": b,
            "code": bodies[a],
        },
    )
    seed = {
        "path": path,
        "start_line": 100,
        "end_line": 100,
        "code": "dispatch_after_card_played(); whispering_earring_helper();",
    }
    rows = full._dependencies([seed], [path], entity_stem="whispering_earring")
    assert {row["start_line"] for row in rows} == {100, 2, 3}
    assert full._dependencies([seed], [path]) == [seed]


def test_future_pruning_preserves_boolean_or_guard_syntax():
    code = """fn f() { match card {
Some(CardId::WahCho) if a || b => { future(); }
Some(CardId::Anger) if a || b => { current(); }
_ => {}
} }"""
    cleaned = full._prune_future(code)
    assert "future()" not in cleaned
    assert "Some(CardId::Anger) if a || b" in cleaned
    source._pairs(source._tokens(cleaned))
    array = full._prune_future(
        "const X: &[PowerKind] = &[PowerKind::Strength, PowerKind::Quietus];"
    )
    assert "PowerKind::Strength" in array and "PowerKind::Quietus" not in array
    assert "false" in full._specialize(
        "fn f() -> bool { self.game_version >= crate::GameVersion::V0_113_0 && unknown() }"
    )
    assert "future()" not in full._specialize(
        "fn f() { let child_seeded = version >= crate::GameVersion::V0_113_0; if child_seeded { future(); } current(); }"
    )


@pytest.mark.parametrize(
    "spelling", ["upper", "pascal", "snake", "literal", "raw_literal"]
)
def test_incomplete_event_aliases_use_canonical_ids(spelling):
    from sim.env import EXCLUDED_EVENT_IDS

    for ident in EXCLUDED_EVENT_IDS:
        value = {
            "upper": ident,
            "pascal": "".join(word.title() for word in ident.split("_")),
            "snake": ident.lower(),
            "literal": f'"{ident}"',
            "raw_literal": f'r##"{ident}"##',
        }[spelling]
        row = {
            "path": source.CORE + "run_manager.rs",
            "code": f"fn rule() {{ consume({value}); }}",
        }
        assert set(full._event_scope_matches(row)) == {ident}


def test_event_scope_uses_current_canonical_list_and_exact_identifiers(monkeypatch):
    from sim import env

    monkeypatch.setattr(env, "EXCLUDED_EVENT_IDS", ("TRIAL",))
    assert full._event_scope_matches(
        {"path": source.CORE + "runstate.rs", "code": 'fn x() { consume("TRIAL"); }'}
    ) == {"TRIAL": ["TRIAL"]}
    assert not full._event_scope_matches(
        {
            "path": source.CORE + "runstate.rs",
            "code": "fn x() { consume(EventId::FakeMerchant); }",
        }
    )
    monkeypatch.undo()
    for code in (
        "fn create_fake_merchant_monster_ai() { MonsterKind::FakeMerchantMonster; }",
        'fn x() { consume("FAKE_MERCHANT_MONSTER"); RelicId::FakeMerchantsRug; }',
        "fn x() {} // TRIAL FAKE_MERCHANT",
    ):
        assert not full._event_scope_matches(
            {"path": source.CONTENT + "monster_dispatch.rs", "code": code}
        )
    dedicated = {
        "path": source.CONTENT + "events/mod.rs",
        "code": "fn fake_merchant_allowed() -> bool { true }",
    }
    assert full._event_scope_matches(dedicated) == {
        "FAKE_MERCHANT": ["fake_merchant_allowed"]
    }
    assert full.entity_sources("monsters", "FAKE_MERCHANT_MONSTER")


@pytest.fixture(scope="module")
def token_count():
    tokenizers = pytest.importorskip("tokenizers")
    path = source.ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"
    if not path.is_file():
        pytest.skip("本地真实 tokenizer 不存在")
    tokenizer = tokenizers.Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count


@pytest.fixture(scope="module")
def engine(token_count):
    count = token_count
    docs, inventory = full.engine_documents(count)
    print(
        f"公共引擎：{len(docs)}篇，{len(inventory['files'])}文件，候选{inventory['coverage_totals']['candidate_tokens']} tokens/{inventory['coverage_totals']['candidate_units']}定义，scope排除{inventory['coverage_totals']['scope_excluded_units']}定义/{inventory['coverage_totals']['scope_excluded_tokens']} tokens，缺口{len(inventory['uncovered'])}。"
    )
    return docs, inventory, count


def test_engine_covers_all_public_candidate_files_and_units(engine):
    docs, inventory, _ = engine
    assert len(docs) > 15
    assert {r["path"] for r in inventory["files"]} == set(source._public_paths())
    assert not inventory["uncovered"], inventory["uncovered"]
    for row in inventory["files"]:
        assert (
            row["candidate_units"]
            == row["included_candidate_units"] + row["uncovered_units"]
        )
        assert row["candidate_tokens"] == row["included_candidate_tokens"]
        assert row["public_source_budget_tokens"] >= 0
    included = {r["path"] for doc in docs for r in doc["sources"]}
    for path in (
        "runstate.rs",
        "run_manager.rs",
        "lib.rs",
        "relic_effects/channels.rs",
    ):
        assert source.CORE + path in included
    assert any("仅含注释" in r["reason"] for r in inventory["files"])


def test_engine_scope_excludes_entire_incomplete_event_definitions(engine):
    from sim.env import EXCLUDED_EVENT_IDS

    docs, inventory, count = engine
    assert inventory["excluded_event_ids"] == list(EXCLUDED_EVENT_IDS)
    exclusions = inventory["scope_exclusions"]
    assert exclusions
    assert {ident for row in exclusions for ident in row["event_ids"]} == set(
        EXCLUDED_EVENT_IDS
    )
    assert all(
        not full._event_scope_matches(row) for doc in docs for row in doc["sources"]
    )
    aliases = full._event_aliases(tuple(EXCLUDED_EVENT_IDS))
    # 正文也核验完整标识；不把 FakeMerchantMonster 等独立实体名当成事件。
    markers = re.compile(
        r"(?<![A-Za-z0-9_])(?:"
        + "|".join(re.escape(alias) for alias in aliases)
        + r")(?![A-Za-z0-9_])"
    )
    assert all(not markers.search(doc["text"]) for doc in docs)
    chosen = [row for doc in docs for row in doc["sources"]]
    for row in exclusions:
        assert (
            row["exclusion_type"] == "scope_exclusion"
            and row["scope"] == "incomplete_events"
        )
        assert "scope exclusion" in row["reason"]
        assert row in inventory["excluded"]
        original = next(
            unit
            for unit in full._units(row["path"])
            if unit["symbol"] == row["symbol"]
            and unit["start_line"] == row["start_line"]
            and unit["end_line"] == row["end_line"]
        )
        assert row["code_sha256"] == original["code_sha256"]
        assert row["tokens"] == count(original["code"])
        assert row["matched_identifiers"] == full._event_scope_matches(original)
        assert not any(
            part["path"] == row["path"]
            and row["start_line"]
            <= part["start_line"]
            <= part["end_line"]
            <= row["end_line"]
            for part in chosen
        )
    totals = inventory["coverage_totals"]
    assert totals["candidate_units"] == totals["included_candidate_units"]
    assert (
        totals["scope_excluded_units"]
        == len(exclusions)
        == sum(row["scope_excluded_units"] for row in inventory["files"])
    )
    assert "scope exclusions" in totals["denominator"]
    assert not inventory["uncovered"]


def test_engine_schema_token_limit_cleanliness_and_uniqueness(engine):
    docs, inventory, count = engine
    keys = []
    for doc in docs:
        assert (
            doc["sample_type"] == "engine_document" and doc["loss_mode"] == "full_text"
        )
        assert doc["tokens"] == count(doc["text"]) <= 6000
        assert doc["sources"] == doc["metadata"]["sources"]
        assert doc["metadata"]["target_version"] == "v0.111.0"
        assert doc["metadata"]["game_version"] == "v0.111.0"
        assert "version_note" not in doc["text"] and "去注释" not in doc["text"]
        for row in doc["sources"]:
            assert not full._excluded(row["symbol"].split(":", 1)[1])
            assert not any(t.kind == "comment" for t in source.scan_rust(row["code"]))
            assert (
                row["source_sha256"]
                == sha256(Path(source.ROOT / row["path"]).read_bytes()).hexdigest()
            )
            assert row["code_sha256"] == sha256(row["code"].encode()).hexdigest()
            if row.get("parts"):
                assert row["is_fragment"] and row["parent_signature"]
            keys.append(
                (row["path"], row["start_line"], row["end_line"], row["code_sha256"])
            )
    assert len(keys) == len(set(keys))
    assert len(inventory["documents"]) == len(docs)
    assert len({d["id"] for d in docs}) == len(docs)
    assert inventory["coverage_totals"]["included_tokens"] > 0
    assert all("v0113" not in r["symbol"].lower() for d in docs for r in d["sources"])
    assert all(not full._search_evaluation(r) for d in docs for r in d["sources"])
    code = "\n".join(r["code"] for d in docs for r in d["sources"])
    assert "EVAL_FEATURE_WEIGHTS" not in code
    assert "PowerKind::Quietus" not in code
    assert "canonicalize_unknown_middle" not in code


def test_oversized_split_is_only_at_complete_match_arms(engine):
    docs, _, _ = engine
    hp = [r for d in docs for r in d["sources"] if r["symbol"] == "fn:hp_roll"]
    assert len(hp) > 1
    arms = [r for r in hp if r["unit_kind"] == "match_arms"]
    assert arms and all(r["parent_scope"].startswith("match ") for r in arms)
    for row in arms:
        source._pairs(source._tokens(row["code"]))
    assert "MonsterKind::Aeonglass" in "\n".join(r["code"] for r in arms)


def test_invalid_token_counter_rejected(engine):
    with pytest.raises(ValueError, match="非负整数"):
        full.engine_documents(lambda _: -1)
