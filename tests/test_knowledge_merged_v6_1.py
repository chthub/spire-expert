"""merged_v6_1 新增生成器的回归：联动框架、事件选项文字、结算时机、首领日志重放、挑战组合门禁。"""

from __future__ import annotations

from datagen.knowledge import merged_v6_1 as M
from datagen.knowledge import v61_events as E
from datagen.knowledge import v61_synergy as S


def test_squash_merges_repeated_plays() -> None:
    ops = ["打出小刀（造成4点伤害，消耗）", "打出小刀，打向墨影幻灵", "打出小刀，打向墨影幻灵", "结束回合", "结束回合"]
    assert S.squash(ops) == ["打出小刀（造成4点伤害，消耗）", "打出2张小刀，都打向墨影幻灵", "连续结束2个回合"]


def test_interaction_term() -> None:
    assert S.interaction({"AB": 10, "aB": 6, "Ab": 9, "ab": 6}) == 1
    assert not S.nonzero(S.interaction({"AB": 3, "aB": 1, "Ab": 3, "ab": 1}))


def test_event_template_render() -> None:
    assert E.render("获得[green]{MaxHp}[/green]点最大生命值。受到[red]{Damage}[/red]点伤害。", {"MaxHp": 2, "Damage": 3}) == "获得2点最大生命值。受到3点伤害。"
    assert E.render("{Cards:plural:card|cards}", {"Cards": 1}) == "card"
    assert E.render("支付150金币。{Unknown}", {}) == "支付150金币。"


def test_challenge_combo_gate() -> None:
    text = "带着精致折扇、苦无、手里剑，打出亮剑"
    assert M.challenge_violation(text)
    assert not M.challenge_violation("带着苦无，打出小刀")


def test_vantom_shiv_group_measures_interaction() -> None:
    from datagen.knowledge import v61_syn_run  # noqa: F401 - 注册各组

    g = next(x for x in S.GROUPS if x.gid == "vantom_slippery_shiv")
    full = S.run_case(g, 1, 0)
    assert "墨影幻灵" in full["q"] and "滑溜" in full["q"] and "意图" in full["q"]
    corners = {k: S.run_case(g, 1, 0, A, B)["value"] for k, A, B in (("AB", True, True), ("aB", False, True), ("Ab", True, False), ("ab", False, False))}
    assert S.nonzero(S.interaction(corners))


def test_sealed_throne_cost_checked_before_play() -> None:
    from datagen.knowledge.v61_timing import throne_case

    r = throne_case("CLOAK_OF_STARS", 0)
    assert r["stars"] == 0 and not r["playable"]
    r = throne_case("CLOAK_OF_STARS", 1)
    assert r["playable"] and r["after"] == 1


def test_boss_hand_steps_replay() -> None:
    from datagen.knowledge.boss_hand import run_hand

    _, _, items = run_hand(("SOUL_FYSH_BOSS", 10))
    assert isinstance(items, list) and items
    assert any("过程（引擎逐步记录）" in h["a"] for h in items)
    assert all(h["steps_ok"] for h in items)


def test_card_text_has_no_duplicate_punctuation() -> None:
    import json
    from pathlib import Path

    from datagen.knowledge.v61_engine import DUP_PUNCT, card_text, tidy_punct

    assert card_text("CALCULATED_GAMBLE").startswith("丢弃你的所有手牌,然后")
    assert tidy_punct("甲,，乙。。丙；;丁") == "甲,乙。丙；丁"
    root = Path(__file__).resolve().parents[1]
    for c in json.loads((root / "gamedb/v0.111.0/cards.json").read_text()):
        if c["desc"]["zhs"]["base"]:
            assert not DUP_PUNCT.search(card_text(c["id"])), c["id"]
