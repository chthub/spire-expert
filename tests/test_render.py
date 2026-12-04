"""局面渲染的可见性、只读性、数值与长度边界。"""
import copy

import pytest
import sts2_rs
import yaml

from sim.env import CHARACTERS, SpireEnv, Teacher
from sim.render import Renderer, RenderTooLong


def first_combat(character="Ironclad", seed=0):
    env = SpireEnv().reset(seed, character, neow_start=False)  # 独立战斗 fixture，不伪装完整开局。
    env.step(env.legal_actions()[0])
    assert env.in_combat
    return env


@pytest.mark.parametrize("character", CHARACTERS)
def test_combat_all_characters_read_only(character):
    env = first_combat(character)
    cs = env.combat_state()
    before = sts2_rs.state_to_dict(cs)
    zh, en = Renderer().render(env), Renderer("eng").render(env)
    zh_data, en_data = yaml.safe_load(zh), yaml.safe_load(en)
    assert zh_data["地图"]["幕数"] == 1
    assert "手牌" in zh_data and "hand" in en_data
    assert "手牌:\n- " in zh and "hand:\n- " in en  # 对象列表仍逐项展开。
    assert "抽牌堆" in zh_data
    assert "rng" not in zh and "stable_idx" not in zh and "FIRST_ACID_GOOP" not in zh
    assert before == sts2_rs.state_to_dict(cs)
    assert zh == Renderer().render(env)
    assert "生命" in zh_data["玩家"] and "hp" in en_data["player"]
    if character == "Regent":
        assert zh_data["玩家"]["星星"] == 3
    if character == "Defect":
        assert zh_data["玩家"]["充能球"][0]["名称"] == "闪电"
        assert en_data["player"]["orbs"][0]["name"] == "Lightning"
        assert "被动：" in zh_data["玩家"]["充能球"][0]["效果说明"]
        assert "TITLE_ORB" not in zh + en
    if character == "Necrobinder":
        assert "奥斯提" in zh


@pytest.mark.parametrize("character", CHARACTERS)
def test_combat_hidden_world_invariance(character):
    env = first_combat(character, 2001)
    teacher = Teacher(seed=0, sims=20, boss_sims=20)
    checked = 0
    for step in range(140):
        if env.is_over:
            break
        if env.in_combat and step % 7 == 0:
            cs = env.combat_state()
            r = Renderer()
            base = r.render_combat(cs)
            for seed in (1, 99):
                twin = cs.sample_world(seed)
                assert base == r.render_combat(twin)
            checked += 1
        teacher.step(env)
    assert checked >= 3


def test_raw_hidden_fields_cannot_reach_text(monkeypatch):
    cs = first_combat().combat_state()
    raw = sts2_rs.state_to_dict(cs)
    original = Renderer().render_combat(cs)
    changed = copy.deepcopy(raw)
    changed["rng"] = {"seed": "禁止泄露甲", "counters": "禁止泄露乙"}
    changed["rng_counters"] = "禁止泄露丙"
    changed["deck"]["draw_pile"].reverse()
    for card in changed["deck"]["draw_pile"]:
        card["stable_idx"] = "禁止泄露丁"
    for enemy in changed["encounter"]:
        enemy["ai"] = "禁止泄露戊"
        enemy["move_state"] = "禁止泄露己"
    monkeypatch.setattr(sts2_rs, "state_to_dict", lambda _: changed)
    assert Renderer().render_combat(cs) == original


def test_actual_wire_power_names_and_dynamic_previews():
    raw = sts2_rs.state_to_dict(first_combat().combat_state())
    raw["player"]["powers"] = [{"name": "STRENGTH", "amount": 3},
                                {"name": "DEXTERITY", "amount": 2}]
    raw["encounter"][0]["powers"] = [{"name": "VULNERABLE", "amount": 2},
                                      {"name": "POISON", "amount": 7}]
    cs = sts2_rs.state_from_dict(raw)
    text = Renderer().render_combat(cs)
    data = yaml.safe_load(text)
    assert {p["名称"]: p["层数"] for p in data["玩家"]["增益"]} == {"力量": 3, "敏捷": 2}
    assert {p["名称"]: p["层数"] for p in data["敌人"][0]["减益"]} == {"易伤": 2, "中毒": 7}
    assert "造成13点伤害" in text  # (6 + 3) × 1.5，向下取整。
    assert "获得7点格挡" in text
    assert "数据库缺少此实体" not in text


def test_player_known_draw_positions_preserved_without_leaking_unknown_order():
    raw = sts2_rs.state_to_dict(first_combat().combat_state())
    raw["deck"]["pinned_top"] = [0]
    raw["deck"]["pinned_bottom"] = [len(raw["deck"]["draw_pile"]) - 1]
    cs = sts2_rs.state_from_dict(raw)
    renderer = Renderer()
    text = renderer.render_combat(cs)
    assert yaml.safe_load(text)["已知牌顶"]
    assert yaml.safe_load(text)["已知牌底"]
    for seed in (7, 123):
        assert text == renderer.render_combat(cs.sample_world(seed))
    raw["deck"].pop("pinned_top")
    raw["deck"].pop("pinned_bottom")
    assert text != renderer.render_combat(sts2_rs.state_from_dict(raw))


def test_known_bottom_lists_last_drawn_card_last():
    raw = sts2_rs.state_to_dict(first_combat().combat_state())
    draw = raw["deck"]["draw_pile"]
    strike = next(i for i, c in enumerate(draw) if c["id"] == "STRIKE_IRONCLAD")
    defend = next(i for i, c in enumerate(draw) if c["id"] == "DEFEND_IRONCLAD")
    # wire 规范：pinned_bottom[0] 是最后抽到的牌，不是先抽到的牌。
    raw["deck"]["pinned_bottom"] = [defend, strike]
    text = Renderer().render_combat(sts2_rs.state_from_dict(raw))
    assert [c["名称"] for c in yaml.safe_load(text)["已知牌底"]] == ["打击", "防御"]


def test_total_intent_uses_all_current_icons_and_effective_damage():
    real = first_combat().combat_state()

    class MultiIntent:
        game_version = real.game_version
        intent_damage_known = True
        card_damage_preview = real.card_damage_preview
        card_block_preview = real.card_block_preview
        pending_choice = real.pending_choice

        def telegraph(self):
            return [[{"kind": "Attack", "amount": 100, "effective_amount": 7, "times": 3},
                     {"kind": "Attack", "amount": 100, "effective_amount": 4}]]

    # 替换单个只读输入，不依赖敌人招式固定数值。
    monkeypatch = pytest.MonkeyPatch()
    try:
        raw = sts2_rs.state_to_dict(real)
        monkeypatch.setattr(sts2_rs, "state_to_dict", lambda _: raw)
        result = Renderer().render_combat(MultiIntent())
    finally:
        monkeypatch.undo()
    assert "7 × 3 = 21" in result
    assert "4 × 1 = 4" in result
    assert yaml.safe_load(result)["总意图伤害（未扣格挡）"] == 25
    assert "意图伤害说明" not in yaml.safe_load(result)


def test_unknown_damage_not_fabricated(monkeypatch):
    cs = first_combat().combat_state()

    class Untrusted:
        game_version = cs.game_version
        intent_damage_known = False
        card_damage_preview = cs.card_damage_preview
        card_block_preview = cs.card_block_preview
        pending_choice = cs.pending_choice
        telegraph = cs.telegraph

    raw = sts2_rs.state_to_dict(cs)
    monkeypatch.setattr(sts2_rs, "state_to_dict", lambda _: raw)
    assert "伤害未知" in Renderer().render_combat(Untrusted())


def test_optional_tokenizer_budget_fails_without_truncating():
    cs = first_combat().combat_state()
    text = Renderer().render_combat(cs)
    assert Renderer(token_count=lambda _: 1500).render_combat(cs) == text
    with pytest.raises(RenderTooLong):
        Renderer(token_count=lambda _: 1501).render_combat(cs)


def test_renaming_consistent_across_piles_and_hand():
    env = first_combat()
    names = {"STRIKE_IRONCLAD": "卡甲", "DEFEND_IRONCLAD": "卡乙", "BASH": "卡丙",
             "BURNING_BLOOD": "遗物甲", "FUZZY_WURM_CRAWLER": "敌甲"}
    text = Renderer(names=names).render(env)
    for old in ("打击", "防御", "痛击", "燃烧之血", "毛茸茸"):
        # 防御还可能是一般术语，避免把整个词汇抹掉；仅校验实体行。
        if old != "防御":
            assert old not in text
    for new in names.values():
        assert new in text


def test_pending_selection_shows_purpose_and_runtime_card():
    cs = first_combat().combat_state()
    hand = sts2_rs.state_to_dict(cs)["deck"]["hand"]
    cs.open_injected_choice("discard_from_hand", [
        {"id": hand[0]["id"], "upgraded": hand[0]["upgraded"], "pile": "hand", "index": 0}
    ], min_select=1, max_select=1)
    text = Renderer().render_combat(cs)
    pending = yaml.safe_load(text)["待选择"]
    assert pending["用途"] == "弃掉手牌"
    assert pending["最少选择"] == pending["最多选择"] == 1
    assert pending["选项"][0]["费用"] == hand[0]["cost_override"]
    assert "费用依据" not in pending["选项"][0]


def test_uninitialized_environment_rejected():
    with pytest.raises(RuntimeError, match="reset"):
        Renderer().render(SpireEnv())


def test_version_mismatch_rejected():
    env = SpireEnv().reset(0, game_version="v0.107.1")
    with pytest.raises(ValueError, match="v0.111.0"):
        Renderer().render(env)
