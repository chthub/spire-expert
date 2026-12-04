"""前80项的可靠静态子集：来源可定位、版本和实际handler绑定、缺口守恒。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import datagen.knowledge.full_card_definitions_a as module
from datagen.knowledge.source import production_rust, scan_rust


@pytest.fixture(scope="module")
def rows() -> dict[module.Key, module.Record]:
    return module.overrides()


@pytest.fixture(scope="module")
def pending() -> list[module.Record]:
    return module.unresolved()


def _tokens(text: str) -> list[str]:
    return [token.text for token in scan_rust(text)]


def _contains(code: str, needle: str) -> bool:
    actual, wanted = _tokens(code), _tokens(needle)
    return any(actual[i : i + len(wanted)] == wanted for i in range(len(actual)))


def test_scope_is_exactly_first_80_ids_and_field_partition_is_complete(
    rows: dict[module.Key, module.Record], pending: list[module.Record]
) -> None:
    audit = json.loads((module.ROOT / "gamedb/v0.111.0/numeric_audit.json").read_text())
    variants = audit["cards"]["variants"]
    ids = sorted(
        {
            r["id"]
            for r in variants
            if any(c["status"] == "unavailable" for c in r["checks"])
        }
    )
    assert len(ids) == 129  # 161组是字段组数；对应129个不同ID、322个字段变体。
    assert tuple(ids[:80]) == module.SCOPE_IDS
    assert module.SCOPE_IDS[0] == "ACCELERANT"
    assert module.SCOPE_IDS[-1] == "MONOLOGUE"
    expected = {
        (r["id"], c["field"], r["upgraded"])
        for r in variants
        if r["id"] in module.SCOPE_IDS
        for c in r["checks"]
        if c["status"] == "unavailable"
    }
    unresolved_keys = {(r["id"], r["field"], r["upgraded"]) for r in pending}
    assert len(expected) == 212
    assert len(rows) == 152
    assert len(pending) == len(unresolved_keys) == 60
    assert len({key[0] for key in rows}) == 63
    assert len({key[0] for key in unresolved_keys}) == 17
    assert not rows.keys() & unresolved_keys
    assert rows.keys() | unresolved_keys == expected
    assert not {key[0] for key in rows} & set(ids[80:])


def test_reviewed_basic_and_upgraded_definitions(
    rows: dict[module.Key, module.Record],
) -> None:
    # 独立人工审阅的定义参数，未读取DB候选值。
    expected = {
        ("ACCELERANT", "Accelerant"): (1, 2),
        ("BLUR", "Blur"): (1, 1),
        ("BURST", "Skills"): (1, 2),
        ("AUTOMATION", "Energy"): (1, 1),
        ("CACOPHONY", "Cards"): (33, 33),
        ("CACOPHONY", "Damage"): (66, 99),
        ("BLAZE", "StrengthPower"): (5, 7),
        ("BUBBLE_BUBBLE", "Poison"): (9, 12),
        ("CHARGE", "Cards"): (2, 2),
        ("CHARGE_BATTERY", "Energy"): (1, 1),
        ("CHILD_OF_THE_STARS", "BlockForStars"): (2, 3),
        ("BORROWED_TIME", "ExtraCost"): (1, 1),
        ("DEMON_FORM", "Strength"): (3, 4),
        ("DEMESNE", "Cards"): (1, 1),
        ("DEMESNE", "Energy"): (1, 1),
        ("DECISIONS_DECISIONS", "Repeat"): (3, 3),
        ("DIRGE", "Summon"): (3, 4),
        ("EQUILIBRIUM", "Equilibrium"): (1, 1),
        ("EXPOSE", "Power"): (2, 3),
        ("FASTEN", "ExtraBlock"): (4, 6),
        ("FEED", "MaxHp"): (3, 4),
        ("FLAME_BARRIER", "DamageBack"): (4, 6),
        ("FURNACE", "Forge"): (5, 7),
        ("GENESIS", "StarsPerTurn"): (2, 3),
        ("GLIMMER", "PutBack"): (1, 1),
        ("GLITTERSTREAM", "BlockNextTurn"): (5, 7),
        ("HAND_OF_GREED", "Gold"): (20, 25),
        ("HAUNT", "HpLoss"): (7, 9),
        ("HIDDEN_GEM", "Replay"): (2, 3),
        ("IMITATION_LEARNING", "ImitationLearning"): (2, 3),
        ("MAUL", "Increase"): (2, 3),
        ("METAMORPHOSIS", "Cards"): (3, 5),
    }
    for (entity, field), pair in expected.items():
        assert (
            tuple(rows[entity, field, upgraded]["value"] for upgraded in (False, True))
            == pair
        )
    for (entity, field, upgraded), row in rows.items():
        assert (entity, field, not upgraded) in rows
        assert row["upgraded"] is upgraded
        assert type(row["value"]) is int
        assert row["value_kind"] == "numeric"
        assert row["evidence_kind"] == "production_definition"
        assert row["validation_note"] and row["validation_scope"]
        assert row["game_version"] == "v0.111.0"


def test_all_sources_match_real_production_intervals_and_sha(
    rows: dict[module.Key, module.Record],
) -> None:
    files: dict[str, tuple[bytes, list[str]]] = {}
    for key, row in rows.items():
        assert row["sources"], key
        assert row["value_anchors"]
        quotes = [source["quote"] for source in row["sources"]]
        for anchor in row["value_anchors"]:
            assert any(_contains(quote, anchor) for quote in quotes), (key, anchor)
        # 首个来源是生产注册tuple，第二个来源是该函数的真实实现。
        assert "CardId::" in quotes[0] and "as PlayCardFn" in quotes[0]
        assert "fn play_" in quotes[1]
        if row["power_kind"]:
            assert "PowerKind::" + row["power_kind"] in quotes[1]
        for source in row["sources"]:
            path = source["path"]
            assert path.startswith(module.CRATES) and "/src/" in path
            assert path.endswith(".rs") and "/tests/" not in path
            assert "gamedb/" not in path
            if path not in files:
                raw = (module.ROOT / path).read_bytes()
                files[path] = raw, production_rust(raw.decode()).splitlines()
            raw, lines = files[path]
            first, last = source["start_line"], source["end_line"]
            assert 1 <= first <= last <= len(lines)
            assert source["quote"] == "\n".join(lines[first - 1 : last]).strip()
            assert source["sha256"] == hashlib.sha256(raw).hexdigest()
            assert source["game_version"] == "v0.111.0"
            assert "#[test]" not in source["quote"] and "//" not in source["quote"]


def test_delayed_power_and_version_branch_evidence(
    rows: dict[module.Key, module.Record],
) -> None:
    def evidence(entity: str, field: str) -> str:
        return "\n".join(s["quote"] for s in rows[entity, field, False]["sources"])

    for entity, field in (
        ("DEMON_FORM", "Strength"),
        ("HAUNT", "HpLoss"),
        ("MAUL", "Increase"),
    ):
        code = evidence(entity, field)
        assert "fn is_v0111" in code
        assert "version >= GameVersion::V0_111_0" in code
        assert "if crate::cards::v0111::is_v0111(state.game_version)" in code
    assert _contains(
        evidence("DEMON_FORM", "Strength"),
        "kind: PowerKind::Strength, amount: power.amount,",
    )
    assert "self.gain_energy(instance_amount)" in evidence("AUTOMATION", "Energy")
    assert "const CACOPHONY_CARDS: i32 = 33;" in evidence("CACOPHONY", "Cards")
    assert "self.cacophony_hit(instance_amount)" in evidence("CACOPHONY", "Damage")
    assert _contains(
        evidence("FURNACE", "Forge"), "Effect::Forge { forger, amount: power.amount, }"
    )
    assert _contains(
        evidence("GENESIS", "StarsPerTurn"),
        "Effect::GainStars { amount: power.amount, }",
    )
    assert "decisions_repeat_run(self, uid, 3)" in evidence(
        "DECISIONS_DECISIONS", "Repeat"
    )
    assert "ChoiceKind::PutBack, options, 1, 1, false" in evidence("GLIMMER", "PutBack")
    assert "PowerKind::RetainHand" in evidence("EQUILIBRIUM", "Equilibrium")
    assert "modify_player_block_move(state, bnt)" in evidence(
        "GLITTERSTREAM", "BlockNextTurn"
    )
    assert (
        "基础参数" in rows["GLITTERSTREAM", "BlockNextTurn", False]["validation_note"]
    )


def test_unresolved_does_not_invent_conditional_or_noop_fields(
    pending: list[module.Record],
) -> None:
    assert all(
        r["status"] == "unresolved" and r["reason"] and "value" not in r
        for r in pending
    )
    counts = Counter(r["id"] for r in pending)
    assert counts["MAD_SCIENCE"] == 20
    assert counts["DOWSING"] == 2
    assert all("mode" in r["reason"] for r in pending if r["id"] == "MAD_SCIENCE")
    assert all("NotImplemented" in r["reason"] for r in pending if r["id"] == "DOWSING")


def test_overrides_never_read_database_or_write_files(
    monkeypatch: pytest.MonkeyPatch, rows: dict[module.Key, module.Record]
) -> None:
    original = Path.read_bytes

    def production_only(path: Path) -> bytes:
        assert str(path).startswith(str(module.ROOT / module.CRATES))
        assert path.suffix == ".rs"
        return original(path)

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("静态定义接口不应读DB或写文件")

    monkeypatch.setattr(Path, "read_bytes", production_only)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "write_bytes", forbidden)
    assert module.overrides() == rows


@pytest.mark.parametrize(
    ("relative", "old", "new"),
    [
        (
            "sts2-content/src/cards/silent/accelerant.rs",
            "{ 2 } else { 1 }",
            "{ 9 } else { 1 }",
        ),
        (
            "sts2-content/src/cards/silent/mod.rs",
            "burst::play_burst as PlayCardFn",
            "blur::play_blur as PlayCardFn",
        ),
        (
            "sts2-content/src/cards/silent/bubble_bubble.rs",
            "PowerKind::Poison, poison_amt",
            "PowerKind::Weak, poison_amt",
        ),
        (
            "sts2-content/src/cards/colorless/helpers.rs",
            "const HIDDEN_GEM_REPLAY: i32 = 2;",
            "const HIDDEN_GEM_REPLAY: i32 = 7;",
        ),
        (
            "sts2-core/src/lib.rs",
            "const CACOPHONY_CARDS: i32 = 33;",
            "const CACOPHONY_CARDS: i32 = 34;",
        ),
    ],
)
def test_source_changes_fail_closed_without_touching_upstream(
    monkeypatch: pytest.MonkeyPatch, relative: str, old: str, new: str
) -> None:
    original = Path.read_bytes
    target = module.ROOT / module.CRATES / relative
    assert old in original(target).decode()

    def changed(path: Path) -> bytes:
        raw = original(path)
        return raw.decode().replace(old, new).encode() if path == target else raw

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ValueError):
        module.overrides()
