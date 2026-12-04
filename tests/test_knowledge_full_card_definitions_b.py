"""后半卡牌静态定义：范围、语义绑定、变体与证据完整性；不运行游戏。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import datagen.knowledge.full_card_definitions_b as definitions
from datagen.knowledge.source import production_rust

ROOT = Path(__file__).resolve().parents[1]

# 独立人工复核的生产参数；不从DB候选值生成测试期望。
EXPECTED = {
    ("NEOWS_FURY", "Cards"): (2, 3),
    ("NOXIOUS_FUMES", "PoisonPerTurn"): (2, 3),
    ("NO_ESCAPE", "DoomThreshold"): (10, 10),
    ("OBLIVION", "DoomPower"): (3, 4),
    ("OBLIVION", "Doom"): (3, 4),
    ("ONE_TWO_PUNCH", "Attacks"): (1, 2),
    ("ORBIT", "Energy"): (1, 1),
    ("OUTMANEUVER", "Energy"): (2, 3),
    ("PACTS_END", "Cards"): (3, 3),
    ("PANACHE", "PanacheDamage"): (10, 14),
    ("PANIC_BUTTON", "Turns"): (2, 2),
    ("PHOTON_CUT", "PutBack"): (1, 1),
    ("PURITY", "Cards"): (3, 5),
    ("PUTREFY", "Power"): (2, 3),
    ("PYRE", "Energy"): (1, 2),
    ("QUADCAST", "Repeat"): (4, 4),
    ("RAGE", "Power"): (3, 5),
    ("RAMPAGE", "Increase"): (5, 10),
    ("REFINE_BLADE", "Energy"): (1, 1),
    ("RELAX", "Energy"): (2, 3),
    ("RIGHT_HAND_HAND", "Energy"): (2, 2),
    ("ROLLING_BOULDER", "IncrementAmount"): (5, 5),
    ("RUPTURE", "StrengthPower"): (1, 2),
    ("RUPTURE", "Strength"): (1, 2),
    ("SACRIFICE", "CalculationExtra"): (3, 3),
    ("SCAVENGE", "Energy"): (2, 3),
    ("SEANCE", "Cards"): (1, 1),
    ("SEEKER_STRIKE", "Cards"): (3, 3),
    ("SHADOWMELD", "Power"): (1, 1),
    ("SHOCKWAVE", "Power"): (3, 5),
    ("SIDESTEP", "Energy"): (1, 2),
    ("SPIRIT_OF_ASH", "BlockOnExhaust"): (4, 5),
    ("SPUR", "Heal"): (5, 7),
    ("STAMPEDE", "Power"): (1, 1),
    ("SUNDER", "Energy"): (3, 3),
    ("THE_BALL", "Increase"): (10, 15),
    ("THE_SCYTHE", "Increase"): (5, 7),
    ("TORIC_TOUGHNESS", "Turns"): (2, 2),
    ("UPPERCUT", "Power"): (1, 2),
}


@pytest.fixture(scope="module")
def overlays() -> dict[definitions.Key, definitions.Record]:
    return definitions.overrides()


def test_exact_reviewed_base_upgraded_pairs(
    overlays: dict[definitions.Key, definitions.Record],
) -> None:
    expected = {
        (entity, field, upgraded): pair[int(upgraded)]
        for (entity, field), pair in EXPECTED.items()
        for upgraded in (False, True)
    }
    assert {key: row["value"] for key, row in overlays.items()} == expected
    assert len(overlays) == 78


def test_only_sorted_ids_after_first_eighty_and_complete_unresolved_partition(
    overlays: dict[definitions.Key, definitions.Record],
) -> None:
    audit = json.loads((ROOT / "gamedb/v0.111.0/numeric_audit.json").read_text())
    gaps = {
        (v["id"], c["field"], v["upgraded"])
        for v in audit["cards"]["variants"]
        for c in v["checks"]
        if c["status"] == "unavailable"
    }
    ids = sorted({key[0] for key in gaps})
    shard = {key for key in gaps if key[0] in ids[80:]}
    pending = definitions.unresolved()
    unresolved = {(row["id"], row["field"], row["upgraded"]) for row in pending}
    assert ids[80] == "NEOWS_FURY"
    assert len(ids[80:]) == 49
    assert len(shard) == 110
    assert len(unresolved) == len(pending) == 32
    assert set(overlays).isdisjoint(unresolved)
    assert set(overlays) | unresolved == shard
    assert not ({key[0] for key in overlays} & set(ids[:80]))
    for entity, field, upgraded in shard:
        assert (entity, field, not upgraded) in shard
    for row in pending:
        assert row["status"] == "unresolved"
        assert len(row["reason"]) > 15
        assert "value" not in row
        assert "database" not in row
        assert "未取得字段语义" not in row["reason"]


def test_every_citation_exact_production_quote_lines_and_raw_sha(
    overlays: dict[definitions.Key, definitions.Record],
) -> None:
    checked: set[tuple[str, int, int]] = set()
    for row in overlays.values():
        assert row["evidence_kind"] == "production_definition"
        assert "未编译或执行合法动作验证" in row["validation_note"]
        assert len(row["sources"]) >= 4
        for citation in row["sources"]:
            path = citation["path"]
            assert path.startswith(definitions.BASE)
            assert path.endswith(".rs")
            assert "tests" not in Path(path).parts
            raw = (ROOT / path).read_bytes()
            assert citation["sha256"] == hashlib.sha256(raw).hexdigest()
            assert citation["game_version"] == "v0.111.0"
            key = path, citation["start_line"], citation["end_line"]
            if key in checked:
                continue
            checked.add(key)
            lines = production_rust(raw.decode()).splitlines()
            start, end = citation["start_line"], citation["end_line"]
            assert 1 <= start <= end <= len(lines)
            assert citation["quote"] == "\n".join(lines[start - 1 : end]).strip()
            assert "#[cfg(test)]" not in citation["quote"]
            assert "decompiled C#" not in citation["quote"]
    assert len(checked) > 120


def test_source_semantic_binding_not_number_coincidence(
    overlays: dict[definitions.Key, definitions.Record],
) -> None:
    for d in definitions.DEFINITIONS:
        for upgraded in (False, True):
            row = overlays[d.entity, d.field, upgraded]
            quotes = [definitions._compact(s["quote"]) for s in row["sources"]]
            assert any(
                all(definitions._compact(anchor) in quote for anchor in d.anchors)
                for quote in quotes
            )
            assert any("CardId::" in q and "as PlayCardFn" in q for q in quotes)
            assert any("card_model_entry" in q for q in quotes)
    rolling = overlays["ROLLING_BOULDER", "IncrementAmount", True]
    assert rolling["value"] == 5  # 初始升级层数10不能代替每回合增长常量5。
    assert any(
        "pow.amount = pow.amount.saturating_add(5);" in s["quote"]
        for s in rolling["sources"]
    )
    assert overlays["RAMPAGE", "Increase", True]["value"] == 10
    assert overlays["SACRIFICE", "CalculationExtra", False]["value"] == 3
    assert overlays["THE_SCYTHE", "Increase", True]["value"] == 7


def test_database_candidate_poison_does_not_change_values_or_evidence(
    monkeypatch: pytest.MonkeyPatch,
    overlays: dict[definitions.Key, definitions.Record],
) -> None:
    original = json.loads

    def poisoned(*args: Any, **kwargs: Any) -> Any:
        audit = original(*args, **kwargs)
        for row in audit["cards"]["variants"]:
            for check in row["checks"]:
                check["database"] = "禁止使用DB候选数值"
        return audit

    monkeypatch.setattr(definitions.json, "loads", poisoned)
    assert definitions.overrides() == overlays


def test_changed_semantic_call_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    original = definitions._Sources.code

    def changed(self: definitions._Sources, path: str) -> str:
        code = original(self, path)
        if path.endswith("cards/colorless/neows_fury.rs"):
            code = code.replace(
                "let want: usize = if current_upgraded(state) { 3 } else { 2 };",
                "let want: usize = if current_upgraded(state) { 2 } else { 3 };",
            )
        return code

    monkeypatch.setattr(definitions._Sources, "code", changed)
    with pytest.raises(ValueError, match="字段语义绑定改变"):
        definitions.overrides()


def test_changed_production_registration_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = definitions._Sources.code

    def changed(self: definitions._Sources, path: str) -> str:
        code = original(self, path)
        if path.endswith("cards/colorless/mod.rs"):
            code = code.replace(
                "neows_fury::play_neows_fury", "neows_fury::other_handler"
            )
        return code

    monkeypatch.setattr(definitions._Sources, "code", changed)
    with pytest.raises(ValueError, match="handler注册未唯一定位"):
        definitions.overrides()
