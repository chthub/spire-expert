"""非战斗屏幕：可见接口边界、候选索引、本地化与只读渲染。"""
from __future__ import annotations

import re

import pytest

from sim.actions import prepare_actions
from sim.display_context import DisplayContext
from sim.env import SpireEnv
from sim.render import Renderer
from sim.strategic import strategy_lines


class Guard:
    """禁止未来接口，也禁止读取不是当前屏幕的库存／奖励。"""

    def __init__(self, rm, *, denied=(), **overrides):
        self.rm, self.denied, self.overrides = rm, set(denied), overrides

    def __getattr__(self, name):
        if name.startswith(("dump_", "debug_")) or name in {
            "generated_rooms", "rng_counters", "act_map_for", "seed", "run_seed", "combat_state", "path_plan",
        } | self.denied:
            raise AssertionError(f"读取了禁止接口：{name}")
        return self.overrides[name] if name in self.overrides else getattr(self.rm, name)


def output(env, lang="zhs", names=None):
    return "\n".join(strategy_lines(env, Renderer(lang, names)))


def event(env, name="AbyssalBaths"):
    env.rm.debug_enter_event(name)
    return env


@pytest.fixture
def env():
    # 本组为直接定位决策屏的单元夹具，刻意跳过 Neow，不代表正常整局启动。
    return SpireEnv().reset(42, neow_start=False)


def test_public_resources_and_current_map_only(env):
    rm = env.rm
    env.rm = Guard(rm, denied={"shop_inventory", "card_reward_option_ids", "event_option_infos", "relic_reward_ids"})
    text = output(env)
    assert "生命 80/80；金币 99" in text
    assert "牌组（下标从0开始）" in text
    assert "[0, 1, 2, 3, 4]:" in text and "数量5" in text and "药水（容量3）" in text
    assert "当前幕地图" in text and "可前往列" not in text
    assert "Available columns" not in output(env, "eng")
    assert "本幕首领" in text
    assert "THE_KIN_BOSS" not in text
    assert "seed" not in text.lower() and "rng" not in text.lower()
    en = output(env, "eng")
    assert "HP 80/80; Gold 99" in en and "Current act map" in en


def test_unknown_map_boss_never_becomes_raw_chinese_id(env):
    visible = env.rm.full_map()
    visible["boss"]["id"] = "SECRET_INTERNAL_BOSS"
    env.rm = Guard(env.rm, full_map=lambda: visible)
    text = output(env)
    assert "名称未知" in text
    assert "SECRET_INTERNAL_BOSS" not in text


def test_events_dynamic_numbers_and_masked_preview(env):
    event(env)
    rm = env.rm
    original = rm.event_option_infos
    calls = []

    def infos(*, masked=False):
        calls.append(masked)
        result = original(masked=masked)
        # 克隆执行得到的净 HP 改变并不是面板里的伤害值；禁止展示。
        for option in result:
            option.update(hp_delta=987654, gold_delta=987654, relics_gained="SECRET")
        return result

    env.rm = Guard(rm, denied={"full_map", "shop_inventory", "card_reward_option_ids"}, event_option_infos=infos)
    zh, en = output(env), output(env, "eng")
    assert calls == [True, True]
    assert "事件本地化尚未逐字校验" not in zh
    assert "Event localization has not been checked verbatim against the engine" not in en
    assert "深渊浴场" in zh and "受到3点伤害" in zh and "回复10点生命" in zh
    assert "Take 3 damage" in en and "Heal 10 HP" in en
    assert "987654" not in zh + en and "SECRET" not in zh + en
    assert re.findall(r"\d+", "\n".join(zh.splitlines()[-2:])) == re.findall(r"\d+", "\n".join(en.splitlines()[-2:]))
    # 不读取事件未来页面正文。
    assert "你最终还是没能承受住" not in zh


def test_event_whitelist_does_not_read_even_enabled_or_option_id(env):
    event(env)

    class OnlyDisplayFields(dict):
        def get(self, key, default=None):
            assert key in {"label", "description", "loc_key", "vars", "title_vars"}
            return super().get(key, default)

    infos = [OnlyDisplayFields(option) for option in env.rm.event_option_infos(masked=True)]
    env.rm = Guard(env.rm, event_option_infos=lambda *, masked: infos)
    assert "投身其中" in output(env)


def test_event_unknown_localization_and_missing_variables_use_clean_unknowns(env):
    event(env)
    infos = [
        {"label": "Observe", "description": "Transform 2 cards.", "loc_key": "MISSING.ROW", "vars": {}, "title_vars": {}},
        {"label": "Immerse", "description": "+2 Max HP, take 3 damage", "loc_key": "ABYSSAL_BATHS.pages.INITIAL.options.IMMERSE", "vars": {}, "title_vars": {}},
        {"label": None, "description": None, "loc_key": "MISSING.EMPTY", "vars": {}, "title_vars": {}},
    ]
    env.rm = Guard(env.rm, current_event_name=lambda: "UncataloguedEvent", event_option_infos=lambda *, masked: infos)
    zh = output(env)
    assert "名称未知" in zh and "选项" in zh and "效果未知" in zh
    assert not any(word in zh for word in ("未核验", "未校验", "尚未", "unverified"))
    assert "UncataloguedEvent" not in zh
    assert "{Damage}" not in zh and "0点" not in zh
    # 中文模板缺失或变量缺失时保留 masked 引擎静态说明，而非丢弃已知效果。
    for text in (zh, output(env, "eng")):
        assert "Observe" in text and "Transform 2 cards." in text
        assert "+2 Max HP, take 3 damage" in text


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("layout", ["full", "brief"])
@pytest.mark.parametrize("mode", ["agent", "parity"])
def test_morphic_grove_group_uses_public_single_player_template(env, lang, layout, mode):
    from sim.observation import ObservationBuilder
    from sim.render_audit import capture_fallbacks

    env.mode = mode
    env.rm.set_player(gold=238)
    event(env, "MorphicGrove")
    rm = env.rm
    infos = rm.event_option_infos(masked=True)
    assert infos[0]["loc_key"] == "MORPHIC_GROVE.pages.INITIAL.options.GROUP"
    assert infos[0]["vars"] == {}  # 绑定不提供 IsMultiplayer；单人模式本身公开确定。
    before = (rm.current_hp, rm.gold, rm.master_deck_detailed(), rm.rng_counters())

    class OnlyDisplayFields(dict):
        def get(self, key, default=None):
            assert key in {"label", "description", "loc_key", "vars", "title_vars"}
            return super().get(key, default)

    def masked_infos(*, masked=False):
        assert masked is True
        return [OnlyDisplayFields({**row, "gold_delta": 987654, "cards_gained": "SECRET_REWARD"}) for row in infos]

    env.rm = Guard(rm, event_option_infos=masked_infos)
    with capture_fallbacks() as audit:
        state = ObservationBuilder(lang).observe(env, map_layout=layout)
    decision = state["当前决策" if lang == "zhs" else "decision"]
    text = "\n".join(decision["页面说明" if lang == "zhs" else "page_text"])
    assert text == ("变形灵林谷" if lang == "zhs" else "Morphic Grove")
    assert "大群变形灵：失去所有金币。变化2张牌。" in prepare_actions(env).labels[0]
    assert "效果未知" not in text and "Unknown effect" not in text
    assert "987654" not in text and "SECRET_REWARD" not in text and "IsMultiplayer" not in text
    assert not any(row["category"] == "event_option_description" for row in audit)
    assert (rm.current_hp, rm.gold, rm.master_deck_detailed(), rm.rng_counters()) == before


@pytest.mark.parametrize("entity_name,entity_id", [
    ("BURNING_BLOOD.title", "BURNING_BLOOD"), ("Burning Blood", "BURNING_BLOOD"), ("燃烧之血", "BURNING_BLOOD"),
    ("GOOPY.title", "GOOPY"), ("ENCHANTMENT.GOOPY.title", "GOOPY"), ("Goopy", "GOOPY"), ("黏糊", "GOOPY"),
    ("BASH_CARD.title", "BASH"), ("CARD.BASH_CARD.title", "BASH"), ("BashCard", "BASH"),
])
@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_event_variables_resolve_entity_names_and_renames(env, entity_name, entity_id, lang):
    event(env)
    # 借真实模板检验字符串变量经实体数据库解析，而非输出 loc key。
    infos = [{"label": "", "description": "", "loc_key": "FAKE.pages.INITIAL.options.PICK",
              "vars": {"Relic": entity_name}, "title_vars": {}}]
    from sim import strategic
    original = strategic._localization

    # 在当前屏幕的选项模板上测试，不伪造游戏效果。
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(strategic, "_localization", lambda lang, table: {
            "FAKE": {"pages": {"INITIAL": {"options": {"PICK": {"title": "{Relic}", "description": "{Relic}"}}}}}
        } if table == "events" else original(lang, table))
        env.rm = Guard(env.rm, event_option_infos=lambda *, masked: infos)
        text = output(env, lang, names={entity_id: "测试实体"})
    assert "0: 测试实体：测试实体" in text
    assert entity_name not in text


def test_rest_site_uses_actual_healing_and_upgrade_count(env):
    env.rm.debug_enter_rest_site()
    text = output(env)
    rest = next(line for line in text.splitlines() if line.startswith("0: 休息；"))
    smith = next(line for line in text.splitlines() if line.startswith("1: 锻造；"))
    assert "休息后生命增加0点" in rest  # 满血截断，不显示理论24点。
    assert "本次升级1张牌；可升级目标有10张" in smith
    assert "{Heal}" not in text and "{Count}" not in text
    english = output(env, "eng")
    assert "HP increases by 0 after resting" in english
    assert "Upgrade 1 card(s) this time; 10 upgradeable target(s)" in english
    env.step({"action": "rest_option", "idx": 1})
    env.rm = Guard(env.rm, denied={"rest_site_options", "full_map", "event_option_infos", "shop_inventory"})
    text = output(env)
    assert "锻造选牌" in text
    assert "0: " in text and "9: " in text
    assert "0: 休息" not in text


@pytest.mark.parametrize("screen", ["remove", "upgrade", "transform", "enchant", "grant", "potion"])
def test_pending_selections_preempt_shop_and_preserve_indices(env, screen):
    rm = env.rm
    rm.debug_open_shop({"cards": [], "relics": [], "potions": [], "removal_cost": 75, "removal_used": False})
    if screen == "remove":
        rm.debug_set_master_deck(["StrikeIronclad", "Injury", "DefendIronclad"])
        rm.debug_queue_deck_removals(1)
        title, expected = "移除牌", "0: " + Renderer().text.name("cards", "Injury")
    elif screen == "upgrade":
        rm.debug_set_master_deck(["Injury", "StrikeIronclad", "DefendIronclad"])
        rm.debug_queue_deck_upgrades(1)
        title, expected = "升级牌", "0: " + Renderer().text.name("cards", "StrikeIronclad")
    elif screen == "transform":
        rm.debug_queue_deck_transforms(2, basic_only=True)
        title, expected = "变化牌", "还需变化2张"
    elif screen == "enchant":
        rm.debug_queue_deck_enchant("GOOPY", optional=True)
        title, expected = "附魔牌", "可提前结束"
    elif screen == "grant":
        rm.debug_queue_card_grant(["Anger", "Bash"], pick=2, min_pick=0)
        title, expected = "获得牌", "2: 确认选牌"
    else:
        rm.debug_set_potion_state(["FIRE_POTION"])
        rm.debug_queue_potion_swap("ENERGY_POTION")
        title, expected = "药水交换", "替换药水槽0"
    assert env.phase == "shop"
    env.rm = Guard(rm, denied={"shop_inventory", "full_map", "card_reward_option_ids", "event_option_infos"})
    text = output(env)
    assert title in text and expected in text
    assert "商店：" not in text


def test_card_reward_upgrades_enchantments_and_forced_skip(env):
    env.rm.debug_open_card_offer([{"id": "Bash", "upgraded": True}, "Anger"], can_skip=False, choose_screen=True)
    env.rm = Guard(env.rm, denied={"full_map", "shop_inventory", "relic_reward_ids", "event_option_infos"})
    text = output(env, names={"BASH": "甲牌"})
    assert "选牌：" in text and "0: 甲牌+" in text
    assert "可跳过" not in text and "卡牌奖励：" not in text


def test_bundle_screen_does_not_query_unshown_single_cards(env):
    env.rm.debug_open_card_offer([], bundles=[["Bash", "Anger", "Anger"], ["DefendIronclad"]])
    env.rm = Guard(env.rm, denied={"card_reward_option_ids", "card_reward_option_upgraded", "relic_reward_ids"})
    text = output(env, names={"ANGER": "甲牌"})
    assert "选择牌包" in text and "甲牌 ×2" in text
    assert "可跳过" not in text


def test_relic_reward_only_reads_current_relic(env):
    env.rm = Guard(env.rm, phase=lambda: "card_reward",
                   available_actions=lambda: [{"action": "pick_relic_reward"}, {"action": "skip_relic"}],
                   relic_reward_ids=lambda: ["BurningBlood", "SECRET_LATER_RELIC"],
                   denied={"card_reward_bundles", "card_reward_option_ids", "shop_inventory", "full_map"})
    text = output(env)
    assert "当前遗物奖励" in text and "可跳过" in text
    assert "SECRET_LATER_RELIC" not in text


def test_boss_relic_options(env):
    env.rm.debug_open_boss_relic(["BurningBlood", "Anchor"])
    env.rm = Guard(env.rm, denied={"relic_reward_ids", "shop_inventory", "full_map", "event_option_infos"})
    text = output(env)
    assert "选择遗物" in text and "0:" in text and "1:" in text


def test_shop_displayed_prices_stock_and_action_indices(env):
    rm = env.rm
    rm.debug_open_shop({
        "cards": [{"id": "Bash", "price": 20, "available": True, "on_sale": True, "upgraded": True},
                  {"id": "Anger", "price": 150, "available": True}, {"price": 999999, "available": False}],
        "relics": [{"id": "RELIC.ANCHOR", "price": 120, "available": True}],
        "potions": [{"id": "FirePotion", "price": 30, "available": True}],
        "removal_cost": 75, "removal_used": False,
    })
    inventory = rm.shop_inventory()
    env.rm = Guard(rm, denied={"card_reward_option_ids", "full_map", "event_option_infos"})
    text = output(env, names={"BASH": "测试牌", "ANCHOR": "测试遗物"})
    assert "卡牌 0: 测试牌+" in text and f"价格{inventory['cards'][0]['price']}" in text
    assert "特价" in text and "当前不可购买" in text and "卡牌 2: 已售罄" in text
    assert "可移除的牌组下标" in text and "可离开商店" in text
    assert "遗物 0: 测试遗物" in text


@pytest.mark.parametrize("phase,actions,won,expected", [
    ("treasure", [{"action": "collect_treasure"}], False, "打开宝箱"),
    ("run_over", [], True, "本局胜利"),
    ("run_over", [], False, "本局结束：未获胜"),
])
def test_treasure_and_run_over(env, phase, actions, won, expected):
    env.rm = Guard(env.rm, phase=lambda: phase, available_actions=lambda: actions, player_won=won,
                   denied={"shop_inventory", "full_map", "relic_reward_ids", "event_option_infos"})
    assert expected in output(env)


def test_render_is_repeatable_and_does_not_advance_live_rng(env):
    event(env)
    env.legal_actions()  # 当前事件预先落地。
    rm = env.rm
    counters, actions, deck = rm.rng_counters(), env.legal_actions(), rm.master_deck_detailed()
    env.rm = Guard(rm)
    first = output(env)
    assert first == output(env)
    assert counters == rm.rng_counters()
    assert actions == env.legal_actions()
    assert deck == rm.master_deck_detailed()


def test_enchantment_and_card_names_use_shared_renaming(env):
    env.rm.debug_queue_deck_enchant("GOOPY")
    text = output(env, names={"GOOPY": "甲附魔", "STRIKE_IRONCLAD": "甲牌"})
    assert "甲附魔" in text and "0: 甲牌" in text


def test_reward_enchantment_is_forwarded_to_card_description(env):
    env.rm.debug_open_card_offer([{"id": "Bash", "enchantment": "GOOPY", "enchantment_amount": 2}])
    text = output(env)
    assert "附魔" in text
    assert "黏糊" in text


def test_event_title_vars_override_description_vars_only(env, monkeypatch):
    from sim import strategic
    event(env)
    infos = [{"label": "", "description": "", "loc_key": "FAKE.pages.INITIAL.options.PICK",
              "vars": {"Gold": 12}, "title_vars": {"Gold": 34}}]
    monkeypatch.setattr(strategic, "_localization", lambda lang, table: {
        "FAKE": {"pages": {"INITIAL": {"options": {"PICK": {"title": "{Gold}", "description": "{Gold}"}}}}}
    })
    env.rm = Guard(env.rm, event_option_infos=lambda *, masked: infos)
    assert "0: 34：12" in output(env)


def test_claws_confirm_only_screen_preempts_map(env):
    # 达到上限时不再有 transform_deck_card，只有确认；仍应识别为选牌屏。
    env.rm = Guard(env.rm, denied={"full_map", "shop_inventory"},
                   available_actions=lambda: [{"action": "confirm_deck_selection"}],
                   pending_claws_select=True, claws_select_max=6, claws_select_picked=6,
                   transform_select_deck_indices=list)
    text = output(env)
    assert "最多6张；已选6张" in text and "确认已选牌" in text
    assert "当前幕地图" not in text


@pytest.mark.parametrize("screen,option_idx", [("upgrade", 2), ("remove", 4), ("transform", 2), ("shop", 3)])
def test_grouped_deck_keeps_master_and_selection_action_indices(env, screen, option_idx):
    rm = env.rm
    rm.debug_set_master_deck(["Injury", "StrikeIronclad", "DefendIronclad", "StrikeIronclad", "Injury"])
    if screen == "upgrade":
        rm.debug_queue_deck_upgrades(1)
        kind = "upgrade_deck_card"
        assert rm.upgrade_select_deck_indices() == [1, 2, 3]
    elif screen == "remove":
        rm.debug_queue_deck_removals(1)
        kind = "remove_deck_card"
        assert [cid for cid, _ in rm.card_removal_options()] == ["Injury", "Injury", "StrikeIronclad", "DefendIronclad", "StrikeIronclad"]
    elif screen == "transform":
        rm.debug_queue_deck_transforms(1, basic_only=True)
        kind = "transform_deck_card"
        assert rm.transform_select_deck_indices() == [1, 2, 3]
    else:
        rm.debug_open_shop({"cards": [], "relics": [], "potions": [], "removal_cost": 0, "removal_used": False})
        kind = "shop_remove_card"
    before = rm.master_deck_detailed()
    menu = prepare_actions(env)
    assert [card["编号"] for card in menu.snapshot["牌组"]] == [[0, 4], [1, 3], 2]
    index_field = "deck_idx" if screen == "shop" else "idx"
    chosen = next(i for i, action in enumerate(menu.actions) if action["action"] == kind and action[index_field] == option_idx)
    assert "打击" in menu.labels[chosen] and f"动作{chosen + 1}" in menu.labels[chosen]
    groups = menu.snapshot["当前决策"]["目标牌组"]
    assert len(groups) == (5 if screen in {"remove", "shop"} else 3)
    assert sum(group["名称"] == "打击" for group in groups) == 2
    assert all("编号" not in group and "代表编号" not in group for group in groups)
    env.step(menu.actions[chosen])
    after = rm.master_deck_detailed()
    if screen in {"remove", "shop"}:
        assert after == before[:3] + before[4:]
    elif screen == "upgrade":
        assert after[:3] == before[:3] and after[4:] == before[4:]
        assert after[3] == (before[3][0], True)
    else:
        # 引擎将被变化实例移除，新牌追加在末尾；保留其他牌的相对顺序。
        assert after[:-1] == before[:3] + before[4:]
        assert after[-1] != before[3]


@pytest.mark.parametrize("page", ["event", "rest_site", "treasure", "run_over"])
def test_fallback_pages_do_not_repeat_full_root_deck(env, page):
    if page == "event":
        event(env)
    elif page == "rest_site":
        env.rm.debug_enter_rest_site()
    else:
        actions = [{"action": "collect_treasure"}] if page == "treasure" else []
        env.rm = Guard(env.rm, phase=lambda: page, available_actions=lambda: actions, player_won=False)
    state = Renderer().observe(env)
    assert state["牌组"][0]["编号"] == [0, 1, 2, 3, 4]
    assert state["牌组"][0]["数量"] == 5
    lines = state.get("当前决策", {}).get("页面说明", [])
    assert all(not line.startswith(("生命 ", "遗物", "药水")) for line in lines)
    assert "牌组（下标从0开始）：" not in lines
    assert not any("造成6点伤害" in line for line in lines)
    legacy = "\n".join(strategy_lines(env, Renderer()))
    assert legacy.count("[0, 1, 2, 3, 4]: 打击") == 1
    assert "数量5" in legacy
    without_deck = "\n".join(strategy_lines(env, Renderer(), include_deck=False))
    assert "牌组（下标从0开始）" not in without_deck


def test_legacy_strategy_accepts_display_context_and_uses_complete_visible_faces(env):
    env.rm.debug_set_master_deck([
        "StrikeIronclad", "DefendIronclad", "StrikeIronclad",
        {"id": "StrikeIronclad", "upgraded": True},
        {"id": "StrikeIronclad", "enchantment": "GOOPY", "enchantment_amount": 2},
    ])
    env.rm.debug_enter_rest_site()
    for lang in ("zhs", "eng"):
        context = DisplayContext(lang, names={"STRIKE_IRONCLAD": "甲牌"})
        text = "\n".join(strategy_lines(env, context))
        assert "[0, 2]: 甲牌" in text
        assert "3: 甲牌+" in text and "4: 甲牌" in text
        assert ("数量2" if lang == "zhs" else "Count 2") in text


def test_uninitialized_environment_raises_clear_error():
    with pytest.raises(RuntimeError, match="环境尚未 reset"):
        strategy_lines(SpireEnv(), Renderer())


@pytest.mark.parametrize("value", ["Goopy", "GOOPY", "GOOPY.title", "黏糊"])
@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_enchantment_variables_use_localized_database_names(value, lang):
    from sim.strategic import _var
    renderer = Renderer(lang)
    assert _var(value, renderer) == renderer.text.name("enchantments", "GOOPY")


def test_card_suffix_only_resolves_known_cards():
    from sim.strategic import _var
    renderer = Renderer()
    assert _var("UNKNOWN_CARD.title", renderer) == "名称未知"
    assert _var("GOOPY_CARD.title", renderer) == "名称未知"


@pytest.mark.parametrize("option_id,template", [
    ("HEAL", "回复{HasTarget, select, true {自己} other {其他角色}}的生命{Heal}{ExtraText}"),
    ("SMITH", "{Flag, select, true {升级{Count}张牌} other {获得999金币}}"),
    ("SMITH", "Upgrade {Count, plural, one {one} other {#}} cards."),
    ("COOK", "Remove {Cards} cards and gain {MaxHp} Max HP."),
])
def test_rest_fallback_rejects_unknown_conditions_and_other_options(option_id, template):
    from sim.strategic import _rest_description
    assert _rest_description(option_id, template, Renderer()) is None
