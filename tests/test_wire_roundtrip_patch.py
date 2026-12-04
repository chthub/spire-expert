"""登记补丁 0002：v0.111.0 战斗状态经 state_to_dict→state_from_dict 后保留版本化关键词与战斗计数。

主环境绑定按 `bash sim/patches/build_sts2_rs.sh` 重建前，这些测试整体 skip。
"""

from __future__ import annotations

import pytest
import sts2_rs

VERSION = "v0.111.0"
SEED = 1000  # 种子0—19保留评测


def _scenario(character: str, deck: list[str], **extra):
    return sts2_rs.build_scenario_state(
        seed=SEED, character=character, deck=deck, encounter="NIBBITS_WEAK", hp=80, max_hp=80,
        relics=[], potions=[], ascension=0, game_version=VERSION, **extra,
    )


def _patched() -> bool:
    cs = _scenario("Ironclad", ["STRIKE_IRONCLAD"] * 5)
    return "cards_drawn_this_combat" in sts2_rs.state_to_dict(cs)["player"]


pytestmark = pytest.mark.skipif(
    not _patched(), reason="已安装绑定未含登记补丁0002（主环境绑定待按 sim/patches/build_sts2_rs.sh 重建）"
)


def _roundtrip(cs):
    return sts2_rs.state_from_dict(sts2_rs.state_to_dict(cs))


def _play_first(cs, card_id: str) -> None:
    hand = sts2_rs.state_to_dict(cs)["deck"]["hand"]
    idx = next(i for i, c in enumerate(hand) if c["id"] == card_id)
    plays = [a for a in cs.legal_actions() if a["action"] == "play" and a["card_index"] == idx]
    cs.apply_step(plays[0])
    for _ in range(10):  # 待选项取第一个，保证两侧相同
        if not cs.pending_choice():
            break
        picks = [a for a in cs.legal_actions() if a["action"] == "choose"]
        cs.apply_step(([a for a in picks if a.get("selection")] or picks)[0])


def _where(cs, card_id: str) -> str:
    d = sts2_rs.state_to_dict(cs)["deck"]
    for pile in ("exhaust_pile", "discard_pile", "hand", "draw_pile"):
        if any(c["id"] == card_id for c in d.get(pile, [])):
            return pile
    return "missing"


@pytest.mark.parametrize(
    ("character", "card", "upgraded", "expected"),
    [
        ("Necrobinder", "EIDOLON", False, "exhaust_pile"),
        ("Defect", "SHATTER", False, "exhaust_pile"),
        ("Necrobinder", "TIMES_UP", False, "discard_pile"),
        ("Defect", "SYNCHRONIZE", False, "discard_pile"),
        ("Silent", "MIRAGE", True, "discard_pile"),
        ("Necrobinder", "LEGION_OF_BONE", False, "discard_pile"),
    ],
)
def test_versioned_keywords_survive_roundtrip(character, card, upgraded, expected):
    name = card + ("+1" if upgraded else "")
    native = _scenario(character, [name])
    rebuilt = _roundtrip(native)
    _play_first(native, card)
    _play_first(rebuilt, card)
    assert _where(native, card) == expected
    assert _where(rebuilt, card) == expected


def test_combat_counters_survive_roundtrip():
    native = _scenario("Silent", ["MURDER", "GOLD_AXE", "STRIKE_SILENT", "STRIKE_SILENT", "STRIKE_SILENT"])
    _play_first(native, "STRIKE_SILENT")
    before = sts2_rs.state_to_dict(native)["player"]
    assert before["cards_drawn_this_combat"] >= 5
    assert before["card_plays_this_combat"] == 1
    rebuilt = _roundtrip(native)
    after = sts2_rs.state_to_dict(rebuilt)
    for key in ("cards_drawn_this_combat", "card_plays_this_combat"):
        assert after["player"][key] == before[key]
    native_hand = {c["id"]: c.get("calculated_value") for c in sts2_rs.state_to_dict(native)["deck"]["hand"]}
    rebuilt_hand = {c["id"]: c.get("calculated_value") for c in after["deck"]["hand"]}
    assert native_hand == rebuilt_hand
