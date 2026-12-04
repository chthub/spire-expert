"""第二批能力：真实CPU执行、版本/源码漂移与接口契约回归。"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import pytest

from datagen.knowledge import source
from datagen.knowledge.batch2 import power_sources, powers


@pytest.fixture(scope="module")
def domain() -> dict[str, Any]:
    return powers.generate()


def wire(state: Any) -> dict[str, Any]:
    return powers._wire(state)


def act(state: Any, card: str | None = None) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    powers._apply(state, card, steps)
    return steps


def test_full_database_inventory_and_honest_pending(domain: dict[str, Any]) -> None:
    native_db = json.loads((source.ROOT / "gamedb/v0.111.0/powers.json").read_text())
    assert set(domain["inventory"]) == {r["id"] for r in native_db} - {"GRAVITY"}
    assert len(domain["inventory"]) == 264
    assert [e["entity_id"] for e in domain["excluded"]] == ["GRAVITY"]
    assert len(domain["entities"]) == 18
    assert len(domain["pending"]) == 246
    sampled = {e["entity_id"] for e in domain["entities"]}
    pending = {p["entity_id"] for p in domain["pending"]}
    assert not sampled & pending
    assert sampled | pending == set(domain["inventory"])
    blocked = [p for p in domain["pending"] if p["status"] == "blocked"]
    assert not blocked
    assert all(p["status"] == "execution_pending" for p in domain["pending"])
    assert all(
        re.search("[\u4e00-\u9fff]", p["reason_category"]) for p in domain["pending"]
    )


def test_inventory_mapping_points_to_real_production() -> None:
    mapping = power_sources.source_mapping()
    assert len(mapping) == 265
    for row in mapping.values():
        assert row["variant"] and row["enum_line"]
        actual = (
            (source.ROOT / row["enum_path"])
            .read_text()
            .splitlines()[row["enum_line"] - 1]
        )
        assert f"Self::{row['variant']}" in actual
    # 源码只有枚举而没有监听器的长尾必须保留，不能从inventory静默丢弃。
    assert not mapping["GRAVITY"]["locations"]
    assert sum(bool(r["locations"]) for r in mapping.values()) == 264
    for ident in powers.IDS:
        assert any(p["path"].endswith("hooks.rs") for p in mapping[ident]["locations"])


def test_documents_are_comment_free_version_fixed_and_balanced(
    domain: dict[str, Any],
) -> None:
    for entity in domain["entities"]:
        assert entity["category"] == "powers"
        assert entity["name"] in entity["document"]
        assert "```rust\n" in entity["document"]
        for evidence in entity["evidence"]:
            if evidence["kind"] != "source":
                continue
            code = evidence["code"]
            assert "#[test]" not in code and "#[cfg(test)]" not in code
            assert "//" not in code and "/*" not in code
            assert "V0_113" not in code and "V0_107" not in code
            assert source.strip_comments(code) == code
            source._pairs(source._tokens(code))
            assert evidence["version_status"] == "v0.111.0"
            assert (
                evidence["file_sha256"]
                == hashlib.sha256(
                    (source.ROOT / evidence["path"]).read_bytes()
                ).hexdigest()
            )


def test_native_cases_have_actual_observations_and_independent_exam_conditions(
    domain: dict[str, Any],
) -> None:
    assert sum(len(e["qa"]) for e in domain["entities"]) == 270
    assert sum(len(e["exams"]) for e in domain["entities"]) == 54
    for entity in domain["entities"]:
        evidence = entity["evidence"]
        executions = [e for e in evidence if e["kind"] == "engine_execution"]
        assert len(executions) == entity["audit"]["engine_cases"] == 5
        summary = entity["audit"]["check_summary"]
        assert summary["engine_checks"] == sum(len(e["checks"]) for e in executions)
        assert summary["engine_passed"] == summary["engine_checks"]
        assert summary["source_checks"] == summary["source_passed"] == 4
        assert all(
            e["assertions_passed"] and e["observed_answer"] == e["source_expected"]
            for e in executions
        )
        assert all(
            e["seed"] >= 20 and e["config"]["game_version"] == "v0.111.0"
            for e in executions
        )
        assert all(e["preserved_native_cards"] and e["steps"] for e in executions)
        train = {
            (q["parameters"]["amount"], q["parameters"]["count"])
            for q in entity["qa"]
            if q["kind"] == "计算"
        }
        exam = {
            (q["parameters"]["amount"], q["parameters"]["count"])
            for q in entity["exams"]
            if q["kind"] == "计算"
        }
        assert len(train) == 3 and len(exam) == 2 and not train & exam
        for question in entity["qa"] + entity["exams"]:
            assert question["evidence_indices"]
            assert any(
                evidence[i]["kind"] == "source" for i in question["evidence_indices"]
            )
            if question["kind"] == "计算":
                assert any(
                    evidence[i]["kind"] == "engine_execution"
                    for i in question["evidence_indices"]
                )


def test_plain_chinese_questions_and_answers_and_four_options(
    domain: dict[str, Any],
) -> None:
    train, exams = set(), set()
    for entity in domain["entities"]:
        for qa in entity["qa"]:
            train.add(qa["question"])
            assert not re.search(r"[A-Za-z_]", qa["question"] + qa["answer"])
            assert "JSON" not in qa["question"] and "只答" not in qa["question"]
        for exam in entity["exams"]:
            exams.add(exam["question"])
            assert not re.search(r"[A-Za-z_]", exam["question"])
            if "options" in exam:
                assert len(exam["options"]) == len(set(exam["options"])) == 4
                assert exam["answer"] in "ABCD"
                assert not any(re.search(r"[A-Za-z_]", t) for t in exam["options"])
            else:
                assert type(exam["answer"]) is int
    assert not train & exams


def test_repeat_generation_is_deterministic(domain: dict[str, Any]) -> None:
    assert powers.generate() == domain


@pytest.mark.parametrize("ident", powers.IDS)
def test_each_state_reexecutes_against_engine(
    ident: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    resets: list[dict[str, Any]] = []
    original_step, original_reset = powers.SpireEnv.step, powers.SpireEnv.reset

    def checked_reset(self: Any, *args: Any, **kwargs: Any) -> Any:
        resets.append(kwargs)
        return original_reset(self, *args, **kwargs)

    def checked_step(self: Any, action: dict[str, Any]) -> str:
        assert self.in_combat and self.game_version == "v0.111.0"
        calls.append(action)
        return original_step(self, action)

    monkeypatch.setattr(powers.SpireEnv, "reset", checked_reset)
    monkeypatch.setattr(powers.SpireEnv, "step", checked_step)
    result = powers.run_case(ident, 4, 1 if ident == "REGEN" else 2, 1001)
    assert (
        result["evidence"]["observed_answer"] == result["evidence"]["source_expected"]
    )
    assert len(resets) == 1
    assert resets[0]["game_version"] == "v0.111.0" and resets[0]["mode"] == "agent"
    assert resets[0]["neow_start"] is False
    assert calls and len(calls) == len(result["evidence"]["steps"])
    assert all(a["action"] in {"play_card", "end_turn"} for a in calls)
    assert result["evidence"]["environment"] == "sim.env.SpireEnv"
    assert all(
        s["execution_entry"] == "SpireEnv.step" for s in result["evidence"]["steps"]
    )


def test_source_drift_is_rejected_before_extracting(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    relative = source.CORE + "card_effects.rs"
    original = (source.ROOT / relative).read_text()
    changed = original.replace(
        "pow.amount.saturating_add(amount)", "pow.amount.saturating_sub(amount)", 1
    )
    assert changed != original
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_text(changed)
    monkeypatch.setattr(source, "ROOT", tmp_path)
    monkeypatch.setattr(
        power_sources, "PINNED", {relative: power_sources.PINNED[relative]}
    )
    with pytest.raises(ValueError, match="源码已漂移"):
        power_sources.sources_for("AFTERIMAGE")


def test_reserved_fixture_seeds_are_rejected() -> None:
    with pytest.raises(ValueError, match="种子>=20"):
        powers.fixture("AFTERIMAGE", 2, ["STRIKE_IRONCLAD"], 19)


def test_afterimage_native_stack_uses_before_play_amount() -> None:
    state, _ = powers.fixture("AFTERIMAGE", 2, ["AFTERIMAGE"], 400)
    act(state, "AFTERIMAGE")
    assert powers._power(wire(state)["player"], "AFTERIMAGE") == 3
    assert wire(state)["player"]["block"] == 2


def test_buffer_does_not_spend_when_block_prevents_hp_loss() -> None:
    state, _ = powers.fixture("BUFFER", 2, [], 401, block=100)
    act(state)
    assert wire(state)["player"]["hp"] == 700
    assert powers._power(wire(state)["player"], "BUFFER") == 2


def test_curl_up_waits_for_all_hits_and_triggers_on_blocked_card() -> None:
    state, _ = powers.fixture(
        "CURL_UP", 7, ["WHIRLWIND"], 402, owner="enemy", enemy_block=10, energy=3
    )
    act(state, "WHIRLWIND")
    enemy = wire(state)["encounter"][0]
    assert enemy["hp"] == 4995 and enemy["block"] == 7
    assert powers._power(enemy, "CURL_UP") == 0
    state, _ = powers.fixture(
        "CURL_UP", 7, ["STRIKE_IRONCLAD"], 403, owner="enemy", enemy_block=20
    )
    act(state, "STRIKE_IRONCLAD")
    enemy = wire(state)["encounter"][0]
    assert enemy["hp"] == 5000 and enemy["block"] == 21
    assert powers._power(enemy, "CURL_UP") == 0


def test_dark_embrace_virtual_exhaust_is_delayed_and_no_draw_can_veto() -> None:
    state, _ = powers.fixture("DARK_EMBRACE", 2, ["DAZED", "DAZED"], 404, block=100)
    before = len(wire(state)["deck"]["draw_pile"])
    act(state)
    result = wire(state)
    # 两张虚无消耗补抽4张，再加下一回合常规5张；counter已经清零。
    assert before - len(result["deck"]["draw_pile"]) == 9
    assert len(result["deck"]["hand"]) == 9
    assert (
        sum(
            p["counter"]
            for p in result["player"]["powers"]
            if p["name"] == "DARK_EMBRACE"
        )
        == 0
    )
    state, _ = powers.fixture("DARK_EMBRACE", 2, ["SHIV"], 405, extras={"NO_DRAW": 1})
    before = len(wire(state)["deck"]["draw_pile"])
    act(state, "SHIV")
    assert len(wire(state)["deck"]["draw_pile"]) == before


def test_real_enemy_applied_ritual_skips_first_tick() -> None:
    state = powers.ENGINE.build_scenario_state(
        seed=406,
        character="Ironclad",
        deck=["ANGER"] * 20,
        hp=700,
        max_hp=1000,
        relics=[],
        potions=[],
        encounter="NIBBITS_WEAK",
        monsters=["DEVOTED_SCULPTOR"],
        ascension=0,
        game_version="v0.111.0",
    )
    state = powers._enter_combat(state, 406)
    assert powers._power(wire(state)["encounter"][0], "RITUAL") == 0
    act(state)
    enemy = wire(state)["encounter"][0]
    assert powers._power(enemy, "RITUAL") == 9
    assert powers._power(enemy, "STRENGTH") == 0
    act(state)
    assert powers._power(wire(state)["encounter"][0], "STRENGTH") == 9


def test_enemy_plating_first_round_and_later_decay() -> None:
    state, _ = powers.fixture("PLATING", 6, [], 407, owner="enemy", block=100)
    act(state)
    enemy = wire(state)["encounter"][0]
    assert powers._power(enemy, "PLATING") == 6 and enemy["block"] == 6
    act(state)
    enemy = wire(state)["encounter"][0]
    # 第二次小啃兽原生切割另有5点格挡；不能把它归因于覆甲。
    assert powers._power(enemy, "PLATING") == 5 and enemy["block"] == 10


def test_regen_caps_at_max_hp_but_still_decays() -> None:
    state, _ = powers.fixture("REGEN", 3, [], 408, block=100)
    state_wire = wire(state)
    state_wire["player"]["hp"] = 999
    state = powers._enter_combat(powers.ENGINE.state_from_dict(state_wire), 408)
    act(state)
    assert wire(state)["player"]["hp"] == 1000
    assert powers._power(wire(state)["player"], "REGEN") == 2


def test_last_blur_stack_retains_block_before_expiring() -> None:
    state, _ = powers.fixture("BLUR", 1, [], 409, block=40)
    act(state)
    assert wire(state)["player"]["block"] == 28
    assert powers._power(wire(state)["player"], "BLUR") == 0


def test_gravity_is_excluded_and_has_no_acquisition_reference() -> None:
    assert powers.verified_rules("GRAVITY") == []
    assert powers.verified_rule_sources("GRAVITY") == []
    assert power_sources.source_mapping()["GRAVITY"]["locations"] == []
