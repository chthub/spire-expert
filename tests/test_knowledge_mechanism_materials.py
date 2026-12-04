"""全量机制材料：计数、生产证据、dispatch/helper闭包及lean调用合同。"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import datagen.knowledge.mechanism_materials as materials
from datagen.knowledge import lean_pipeline, source
from datagen.knowledge.auto_checks import bind_checks

Record = dict[str, Any]


@pytest.fixture(scope="module")
def rows() -> list[Record]:
    import sts2_rs

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("机制材料抽取不得运行游戏或恢复状态")

    with pytest.MonkeyPatch.context() as patch:
        for name in (
            "build_scenario_state",
            "state_from_dict",
            "state_from_json",
            "state_from_wire",
        ):
            if hasattr(sts2_rs, name):
                patch.setattr(sts2_rs, name, forbidden)
        return materials.build_materials()


@pytest.fixture(scope="module")
def by_id(rows: list[Record]) -> dict[str, Record]:
    # 仅在测试明确不重名的实体时使用；全量统计始终按(category,id)。
    return {row["entity_id"]: row for row in rows}


def _code(row: Record) -> str:
    return "\n".join(item["code"] for item in row["evidence"])


def test_exact_population_and_database_missing_creature(rows: list[Record]) -> None:
    assert len(rows) == 1073
    assert Counter(row["category"] for row in rows) == materials.COUNTS
    assert len({(row["category"], row["entity_id"]) for row in rows}) == 1073
    db = json.loads((materials.ROOT / "gamedb/v0.111.0/monsters.json").read_text())
    database_ids = {row["id"] for row in db}
    production = {row["entity_id"] for row in rows if row["category"] == "monsters"}
    assert len(database_ids) == 115 and "OSTY" in database_ids
    assert production - database_ids == {"DENSE_VEGETATION_WRIGGLER"}
    assert not database_ids - production
    assert not production & {
        "BIG_DUMMY",
        "ONE_HP_MONSTER",
        "TEN_HP_MONSTER",
        "SINGLE_ATTACK_MOVE_MONSTER",
        "MULTI_ATTACK_MOVE_MONSTER",
    }
    counts = Counter(row["entity_id"] for row in rows)
    assert {ident for ident, n in counts.items() if n > 1} == {
        "BYRDPIP",
        "PAELS_LEGION",
    }


def test_uniform_lean_schema_and_check_honesty(rows: list[Record]) -> None:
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
        "scenario_hint",
        "short_answer_count",
        "common_fixture_cards",
    }
    all_ids = []
    for row in rows:
        assert required <= row.keys()
        assert row["name_zh"] and row["name_en"] and row["description"]
        assert row["short_answer_count"] in {1, 2}
        assert row["check_catalog"] == [] and row["rule_seeds"] == []
        assert row["notes"]["game_version"] == materials.VERSION
        assert row["notes"]["verified_checks"] == 0
        assert row["scenario_hint"]["game_version"] == materials.VERSION
        assert row["scenario_hint"]["seed"] >= 20
        all_ids.extend(e["id"] for e in row["evidence"])
        json.dumps(row, allow_nan=False)
    assert len(all_ids) == len(set(all_ids))


def test_all_evidence_reconstructs_from_clean_production(rows: list[Record]) -> None:
    seen = set()
    failures = []
    for row in rows:
        assert row["evidence"], row["entity_id"]
        for evidence in row["evidence"]:
            identity = (
                evidence["path"],
                evidence["start_line"],
                evidence["end_line"],
                hashlib.sha256(evidence["code"].encode()).hexdigest(),
            )
            if identity in seen:
                continue
            seen.add(identity)
            try:
                materials.verify_evidence(evidence)
                assert evidence["game_version"] == "v0.111.0"
                assert evidence["code"].strip()
                tokens = source.scan_rust(evidence["code"])
                assert not any(token.kind == "comment" for token in tokens)
                code = "".join(token.text for token in tokens if token.kind == "code")
                assert "#[cfg(test)]" not in code and "#[test]" not in code
                assert "GameVersion::V0_113_0" not in code
                assert "GameVersion::V0_107_1" not in code
                source._pairs(source._tokens(evidence["code"]))
                if (
                    evidence["path"] == source.CORE + "card_effects.rs"
                    and evidence.get("unit_kind") == "registration"
                ):
                    assert "as PlayCardFn" in evidence["code"]
            except (ValueError, AssertionError) as exc:
                failures.append(
                    (
                        row["entity_id"],
                        evidence["path"],
                        evidence["start_line"],
                        evidence["end_line"],
                        str(exc),
                    )
                )
    assert not failures, failures


@pytest.mark.parametrize(
    "ident,handler",
    [
        ("BASH", "play_bash"),
        ("STRIKE_IRONCLAD", "play_strike_ironclad"),
        ("DEFEND_IRONCLAD", "play_defend_ironclad"),
        ("ASCENDERS_BANE", "play_noop"),
    ],
)
def test_core_starter_dispatch_not_only_spec(
    by_id: dict[str, Record], ident: str, handler: str
) -> None:
    code = _code(by_id[ident])
    assert "fn " + handler in code
    assert handler + " as PlayCardFn" in code
    if ident == "BASH":
        assert code.index("deal_damage_player_to_enemy(state, t, base)") < code.index(
            "apply_power_to_enemy(state, t, PowerKind::Vulnerable, amt)"
        )
        assert "fn current_card_upgraded" in code
        assert "fn resolving_card_upgraded" in code


def test_passive_power_card_has_actual_hook_and_effect_dispatch(
    by_id: dict[str, Record],
) -> None:
    row = by_id["DEMON_FORM"]
    code = _code(row)
    assert "fn play_demon_form" in code
    assert "PowerKind::DemonForm =>" in code
    assert any(e["path"].endswith("hooks.rs") for e in row["evidence"])
    assert "PowerKind::NoxiousFumes =>" not in code
    assert "Effect::ApplyPower {" in code
    assert "fn owner_of_listener" in code
    assert "fn creature_ref_side" in code


def test_fatal_and_osty_helpers_included(by_id: dict[str, Record]) -> None:
    assert "fn should_owner_death_trigger_fatal" in _code(by_id["FEED"])
    assert "fn fatal_with" in _code(by_id["FEED"])
    assert "fn is_osty_attack" in _code(by_id["SQUEEZE"])
    assert "resolving_card_uid" in _code(by_id["SQUEEZE"])
    assert by_id["SQUEEZE"]["notes"]["preview_discrepancy"]["actual_zero_count"] == [
        25,
        30,
    ]


def test_draw_then_tail_is_not_missing(by_id: dict[str, Record]) -> None:
    row = by_id["BIG_BANG"]
    assert any(
        e["path"].endswith("cards/draw_then.rs") and "DrawThen::BigBang =>" in e["code"]
        for e in row["evidence"]
    )
    assert "fn forge_from_card" in _code(row)


def test_monster_random_helpers_and_death_dispatch(by_id: dict[str, Record]) -> None:
    for ident in ("SLUDGE_SPINNER", "TWIG_SLIME_M"):
        code = _code(by_id[ident])
        assert "fn effective_weight" in code
        assert "fn resolve_random_branch" in code
        assert "fn br(" in code or "WeightedBranch {" in code
        assert "struct WeightedBranch" in code
        assert "enum MoveRepeatType" in code
    code = _code(by_id["PHROG_PARASITE"])
    assert "fn infested_after_death_spawn" in code


def test_versioned_overlay_dowsing_and_legacy_windows(by_id: dict[str, Record]) -> None:
    reave = by_id["REAVE"]
    assert "s.base_damage = 10" in _code(reave)
    assert any("覆盖" in e.get("version_note", "") for e in reave["evidence"])
    row = by_id["DOWSING"]
    code = _code(row)
    assert "UNPLAYABLE" in code and "tick_dowsing_quests_v0111" in code
    assert "dowsing_max_rooms" in code and "v0113" not in code
    assert row["facts"]["base"].get("unplayable") is True
    assert any(
        "完整语法边界" in e.get("version_note", "")
        for e in by_id["ECHO_FORM"]["evidence"]
    )


def test_pure_version_match_is_specialized(by_id: dict[str, Record]) -> None:
    code = _code(by_id["DIVINE_DESTINY"])
    assert "V0_113_0" not in code and "V0_107_1" not in code
    assert "fn divine_destiny_stars" in code
    assert "7" in code
    raw = "fn f(version: GameVersion) { match version { GameVersion::V0_107_1 => 6, GameVersion::V0_111_0 | GameVersion::V0_113_0 => 7, } }"
    normalized = materials._normalize(raw)
    assert "V0_113_0" not in normalized and "V0_107_1" not in normalized
    assert "7" in normalized and "6" not in normalized
    source._pairs(source._tokens(normalized))


def test_orichalcum_has_zero_block_snapshot(by_id: dict[str, Record]) -> None:
    assert (
        "state.combat_log.block_zero_at_turn_end = state.player.block == 0;"
        in _code(by_id["ORICHALCUM"])
    )
    assert "fn gain_block_player_unpowered" in _code(by_id["ORICHALCUM"])


def test_full_descriptions_parameters_and_common_fixture_cards(
    by_id: dict[str, Record],
) -> None:
    row = by_id["BASH"]
    assert "8" in row["description"] and "10" in row["description"]
    assert row["facts"]["base"]["base_cost"] == 2
    assert row["facts"]["base"]["base_damage"] == 8
    assert row["facts"]["upgraded"]["base_damage"] == 10
    assert "probe_executed_damage" not in row["facts"]["base"]
    for evidence in row["notes"]["numeric_sources"] + [
        row["notes"]["description_source"]
    ]:
        assert (
            hashlib.sha256((materials.ROOT / evidence["path"]).read_bytes()).hexdigest()
            == evidence["sha256"]
        )
    common = row["common_fixture_cards"]
    assert common["DEFEND_IRONCLAD"]["block"] == 5
    assert common["STRIKE_IRONCLAD"]["damage"] == 6
    assert common["ANGER"]["cost"] == 0 and common["ANGER"]["damage"] == 6
    assert all(value["name_zh"] and value["name_en"] for value in common.values())


def test_rainbow_visible_keywords_and_upgrade() -> None:
    row = materials.entity_material("cards", "RAINBOW")
    assert row["facts"]["base"]["flags"] == ["Exhaust"]
    assert row["facts"]["upgraded"]["flags"] == []
    assert (
        row["facts"]["base"]["base_cost"] == row["facts"]["upgraded"]["base_cost"] == 2
    )


def test_necrobinder_fixture_does_not_duplicate_bound_phylactery() -> None:
    hint = materials._scenario(
        "relics", "BOUND_PHYLACTERY", {"character": "necrobinder"}
    )
    assert hint["character"] == "Necrobinder"
    assert hint["relics"] == ["BOUND_PHYLACTERY"]


def test_scenario_hint_is_not_a_claimed_success(by_id: dict[str, Record]) -> None:
    for ident, role in (("SQUEEZE", "Necrobinder"), ("BIG_BANG", "Regent")):
        assert by_id[ident]["scenario_hint"]["character"] == role
        assert by_id[ident]["notes"]["verified_checks"] == 0
    assert "BOUND_PHYLACTERY" in by_id["SQUEEZE"]["scenario_hint"]["relics"]
    scope = by_id["DENSE_VEGETATION_WRIGGLER"]["notes"]["creature_scope"]
    assert scope["in_database"] is False and scope["display_kind"]


def test_prompt_inline_bind_then_validate(by_id: dict[str, Record]) -> None:
    row = copy.deepcopy(by_id["BASH"])
    packet: Record = {
        "materials": [row],
        "auto_checks": True,
        "game_version": materials.VERSION,
    }
    messages = lean_pipeline.prompt(packet, "draft")
    assert len(messages) == 2 and "参数化检查说明" in json.loads(messages[1]["content"])
    claim: Record = {
        "id": "damage",
        "text": "痛击先造成八点伤害。",
        "evidence_ids": [row["evidence"][0]["id"]],
        "check_ids": ["temporary"],
        "check_specs": [
            {
                "template": "card_damage",
                "scenario": {"deck": ["BASH"]},
                "steps": [{"op": "play", "card": "BASH", "target": 0}],
                "checks": [
                    {
                        "key": "damage",
                        "path": "enemy_hp",
                        "enemy": 0,
                        "measure": "loss",
                        "expected": 8,
                        "before": 0,
                        "after": "final",
                    }
                ],
            }
        ],
        "qa": {"question": "痛击的基础伤害是多少？", "answer": "8。"},
        "exam": {
            "question": "痛击的基础伤害是多少？",
            "options": {"A": "8", "B": "10", "C": "6", "D": "12"},
            "answer": "A",
        },
    }
    draft = {
        "documents": [
            {"entity_id": "BASH", "summary": "痛击造成伤害。", "claims": [claim]}
        ]
    }
    bind_checks(packet, draft)
    assert len(packet["generated_checks"]) == 1
    result = packet["generated_checks"][0]
    assert result["status"] == "passed", result
    assert claim["check_ids"] == ["bash.damage.0"]
    lean_pipeline.validate_draft(packet, draft)


def test_size_inventory_reports_all_large_objects_without_truncating(
    rows: list[Record],
) -> None:
    report = materials.inventory(rows)
    print(json.dumps(report, ensure_ascii=False))
    assert report["counts"] == materials.COUNTS and report["total"] == 1073
    actual = {
        (row["category"], row["entity_id"]): len(
            json.dumps(
                row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
        )
        for row in rows
    }
    assert {
        (row["category"], row["entity_id"]): row["bytes"]
        for row in report["over_limit"]
    } == {ident: size for ident, size in actual.items() if size > 35000}
    assert report["max_bytes"] == max(actual.values())
    assert sum(size <= 35000 for size in actual.values()) >= 1000


def test_each_single_entity_fits_lean_draft_input_cap(rows: list[Record]) -> None:
    bounds = []
    for row in rows:
        messages = lean_pipeline.prompt(
            {"materials": [row], "auto_checks": True}, "draft"
        )
        bound = lean_pipeline.check_input(messages)
        bounds.append(bound)
    print("max_single_draft_bound", max(bounds))
    from datagen.knowledge.mechanism_contract import writer_messages

    contract_bounds = []
    for row in rows:
        messages = writer_messages({"materials": [row]})
        contract_bounds.append(lean_pipeline.check_input(messages))
    print("max_single_contract_writer_bound", max(contract_bounds))


def _function(row: Record, name: str) -> str:
    for evidence in row["evidence"]:
        code = evidence["code"]
        tokens = source._tokens(code)
        pairs = source._pairs(tokens)
        for i, token in enumerate(tokens[:-1]):
            if token.text == "fn" and tokens[i + 1].text == name:
                opening = next(
                    j for j in range(i + 2, len(tokens)) if tokens[j].text == "{"
                )
                return code[token.start : tokens[pairs[opening]].end]
    pytest.fail(f"缺少完整必要函数：{row['entity_id']}/{name}")


@pytest.mark.parametrize("ident", ["SQUEEZE", "SNAP", "UNLEASH"])
def test_osty_alive_gate_and_damage_entry_are_shared(
    by_id: dict[str, Record], ident: str
) -> None:
    row = by_id[ident]
    dealer = _function(row, "osty_dealer_ref")
    assert "state.player.pet_uid?" in dealer
    assert "c.current_hp > 0" in dealer
    assert "alive.then_some(CreatureRef::Enemy(pet_uid))" in dealer
    damage = _function(row, "deal_damage_from_osty_to_enemy")
    guard = damage.index("let Some(dealer) = osty_dealer_ref(state) else")
    assert (
        guard < damage.index("return 0;", guard) < damage.index("damage::apply_damage(")
    )


@pytest.mark.parametrize("dead", [False, True])
def test_squeeze_normal_missing_or_dead_osty_deals_zero(dead: bool) -> None:
    from datagen.knowledge.lean_checks import run_check

    steps = ([{"op": "play", "card": "SACRIFICE+1"}] if dead else []) + [
        {"op": "play", "card": "SQUEEZE", "target": 0}
    ]
    spec = {
        "id": "squeeze.osty_gate",
        "template": "card_damage",
        "scenario": {
            "game_version": "v0.111.0",
            "seed": 20,
            "character": "Necrobinder",
            "deck": (["SACRIFICE+1"] if dead else []) + ["SQUEEZE"],
            "relics": ["BOUND_PHYLACTERY"] if dead else [],
            "hp": 78,
            "max_hp": 80,
            "monsters": ["NIBBIT"],
        },
        "steps": steps,
        "checks": [
            {
                "key": "damage",
                "path": "enemy_hp",
                "enemy": 0,
                "measure": "loss",
                "before": 1 if dead else 0,
                "after": "final",
                "expected": 0,
            }
        ],
    }
    result = run_check(spec)
    assert result["status"] == "passed", result


@pytest.mark.parametrize("ident", ["ORICHALCUM", "FAKE_ORICHALCUM"])
def test_zero_block_snapshot_precedes_early_grants_and_normal_relics(
    by_id: dict[str, Record], ident: str
) -> None:
    row = by_id[ident]
    ordering = next(
        e["code"]
        for e in row["evidence"]
        if "block_zero_at_turn_end = state.player.block == 0;" in e["code"]
    )
    assert (
        ordering.index("block_zero_at_turn_end =")
        < ordering.index("hooks::TurnEndPass::Early")
        < ordering.index("hooks::TurnEndPass::Normal")
        < ordering.index(
            "crate::relic_effects::dispatch_before_turn_end(state, Side::Player)"
        )
    )
    assert "PowerKind::Plating | PowerKind::Regen" in _function(
        row, "is_before_turn_end_early"
    )
    assert "early != (pass == TurnEndPass::Early)" in _function(
        row, "dispatch_before_turn_end_seated"
    )
    code = _code(row)
    assert (
        "PowerKind::Plating =>" in code and "Effect::GainBlockCreatureUnpowered" in code
    )
    assert "state.player.block.saturating_add(final_block)" in _function(
        row, "gain_block_creature"
    )


@pytest.mark.parametrize("relic,hp_loss", [("ORICHALCUM", 0), ("FAKE_ORICHALCUM", 2)])
def test_early_plating_block_does_not_cancel_zero_block_relic(
    relic: str, hp_loss: int
) -> None:
    from datagen.knowledge.lean_checks import run_check

    result = run_check(
        {
            "id": "orichalcum.plating",
            "template": "sequence",
            "scenario": {
                "game_version": "v0.111.0",
                "seed": 20,
                "character": "Ironclad",
                "deck": ["DEFEND_IRONCLAD"],
                "relics": [relic],
                "potions": ["HEART_OF_IRON"],
                "hp": 78,
                "max_hp": 80,
                "monsters": ["NIBBIT"],
            },
            "steps": [{"op": "drink", "slot": 0}, {"op": "end_turn"}],
            "checks": [
                {
                    "key": "block_before_end",
                    "path": "block",
                    "measure": "value",
                    "after": 1,
                    "expected": 0,
                },
                {
                    "key": "hp_loss",
                    "path": "hp",
                    "measure": "loss",
                    "expected": hp_loss,
                },
            ],
        }
    )
    assert result["status"] == "passed", result


@pytest.mark.parametrize("ident", ["SLUDGE_SPINNER", "TWIG_SLIME_M"])
def test_weighted_picker_includes_actual_mega_random_zero_endpoint(
    by_id: dict[str, Record], ident: str
) -> None:
    row = by_id[ident]
    picker = _function(row, "resolve_random_branch")
    assert "rng.next_float_f32_max(total)" in picker
    assert "remainder -= w;" in picker and "if remainder <= 0.0" in picker
    assert "(self.base.sample() * f64::from(max)) as f32" in _function(
        row, "next_float_f32_max"
    )
    sample = _function(row, "sample")
    assert "(self.next_u64() >> 11) as f64" in sample
    assert any(
        e.get("parent_signature") == "impl MegaRandom" and "fn sample(" in e["code"]
        for e in row["evidence"]
    )
    assert "self.base.sample()" not in sample
    # 取高53位后的抽样区间包含0；不把零权重误写成位精确的绝对不可达。
    assert all((value >> 11) * 2**-53 == 0 for value in (0, 1, 2047))
    assert (2048 >> 11) * 2**-53 > 0


@pytest.mark.parametrize("ident", ["VULNERABLE_POTION", "WEAK_POTION", "BASH"])
def test_duration_apply_side_gate_enemy_schedule_and_tick_are_connected(
    by_id: dict[str, Record], ident: str
) -> None:
    row = by_id[ident]
    code = _code(row)
    assert "skip_next_tick: arm_skip_next_tick(state, target_uid, kind)" in code
    skip = _function(row, "arm_skip_next_tick")
    assert "let is_player = target_is_player(state, target_uid)" in skip
    assert (
        "(is_player" in skip
        and "PowerKind::Vulnerable | PowerKind::Weak | PowerKind::Frail" in skip
    )
    assert "state.player.creature_uid.map(|u| u.0) == Some(target_uid.0)" in _function(
        row, "target_is_player"
    )
    assert "true" in _function(row, "side_gate_arms_skip") and "V0_113_0" not in code
    assert (
        "hooks::dispatch_after_turn_end(state, &TurnSideCtx { side: Side::Enemy })"
        in code
    )
    assert (
        "if ctx.side == Side::Enemy {" in code
        and "collect_on_turn_end_enemy_side(state, &TurnSelfCtx::default())" in code
    )
    assert "for listener in iter_power_listeners(state)" in _function(
        row, "collect_on_turn_end_enemy_side"
    )
    assert ".chain(enemy_powers)" in code
    assert "delta: -1" in code and "Effect::TickPowerOrSkip" in code
    assert "if power.skip_next_tick" in code and "power.skip_next_tick = false" in code
    assert (
        "power.amount.saturating_add(delta).max(0)" in code
        and "state.powers.retain(|p| p.id != pid)" in code
    )


def test_enemy_vulnerable_normally_ticks_three_two_one_removed() -> None:
    from datagen.knowledge.lean_checks import run_check

    checks = [
        {
            "key": f"duration_{step}",
            "path": "enemy_power",
            "enemy": 0,
            "power": "VULNERABLE",
            "measure": "value",
            "after": step,
            "expected": value,
        }
        for step, value in enumerate((3, 2, 1, 0), 1)
    ]
    result = run_check(
        {
            "id": "vulnerable.duration",
            "template": "sequence",
            "scenario": {
                "game_version": "v0.111.0",
                "seed": 20,
                "character": "Ironclad",
                "deck": ["DEFEND_IRONCLAD"],
                "relics": [],
                "potions": ["VULNERABLE_POTION"],
                "hp": 78,
                "max_hp": 80,
                "monsters": ["NIBBIT"],
            },
            "steps": [{"op": "drink", "slot": 0}] + [{"op": "end_turn"}] * 3,
            "checks": checks,
        }
    )
    assert result["status"] == "passed", result
    assert [o["actual"] for o in result["observations"]] == [3, 2, 1, 0]
    from datagen.knowledge import lean_checks as checker

    cs = checker._scenario(result["source"]["scenario"])
    checker._execute(
        cs,
        {
            "template": "sequence",
            "steps": [{"op": "drink", "slot": 0}] + [{"op": "end_turn"}] * 3,
            "checks": checks,
        },
    )
    powers = checker._wire(cs)["encounter"][0].get("powers", [])
    assert not any(p["name"] == "VULNERABLE" for p in powers)


def test_global_factory_indexes_are_not_recursively_copied(
    by_id: dict[str, Record],
) -> None:
    for ident in (
        "ABUNDANCE",
        "JACKPOT",
        "WHITE_NOISE",
        "UP_MY_SLEEVE",
        "MANIFEST_AUTHORITY",
        "COSMIC_CONCOCTION",
    ):
        assert not any(
            e["path"].endswith(
                ("cards/spec_index.rs", "pool_order_generated.rs", "/specs.rs")
            )
            for e in by_id[ident]["evidence"]
        )


def test_qualified_helpers_do_not_mix_characters() -> None:
    candidates = [
        (source.CONTENT + f"cards/{role}/helpers.rs", "fn:apply_power_to_player")
        for role in ("regent", "silent", "ironclad")
    ]
    assert materials._qualified_helpers(
        candidates,
        "apply_power_to_player",
        "super::regent::helpers::apply_power_to_player(state, p, 1)",
    ) == [candidates[0]]


def test_filter_aliases_unknown_ids_and_fresh_objects(by_id: dict[str, Record]) -> None:
    selected = materials.prepare_materials({"card": ["bash"]})
    assert [row["entity_id"] for row in selected] == ["BASH"]
    assert selected[0] == by_id["BASH"]
    selected[0]["facts"]["base"]["base_damage"] = -999
    assert (
        materials.entity_material("cards", "BASH")["facts"]["base"]["base_damage"] == 8
    )
    for invalid in (
        {"events": ["ANCIENT"]},
        {"cards": ["MISSING"]},
        {"cards": ["WAH_CHO"]},
        {"monsters": ["BIG_DUMMY"]},
    ):
        with pytest.raises(KeyError):
            materials.build_materials(invalid)
    with pytest.raises(TypeError):
        materials.build_materials({"cards": "BASH"})
    assert materials.build_materials({}) == []


def test_modified_evidence_is_rejected(by_id: dict[str, Record]) -> None:
    evidence = copy.deepcopy(by_id["BASH"]["evidence"][0])
    evidence["code"] += " altered"
    with pytest.raises(ValueError, match="代码不能"):
        materials.verify_evidence(evidence)
    evidence = copy.deepcopy(by_id["BASH"]["evidence"][0])
    evidence["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="文件 SHA256"):
        materials.verify_evidence(evidence)


def test_no_export_entrypoint() -> None:
    text = Path(materials.__file__).read_text()
    assert ".write_text(" not in text and ".write_bytes(" not in text
    assert "from_file(" not in text and "def main(" not in text
