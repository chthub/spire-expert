"""战略页只留独有信息：生产与旧公开菜单复用同一纯变换。"""
from __future__ import annotations

import copy
import json
from typing import Any

import pytest
import yaml

from sim.actions import prepare_actions
from sim.decision_view import clean_decision, decision_labels
from sim.deck_choices import visible_key
from sim.env import SpireEnv
from sim.json_render import JsonRenderer
from sim.observation import ObservationBuilder
from sim.render import Renderer
from sim.render_audit import capture_fallbacks


def _indices(value):
    return value if isinstance(value, list) else [value]


def fixture(page, mode="agent"):
    env = SpireEnv().reset(42, mode=mode, neow_start=False)
    assert env.rm is not None
    rm = env.rm
    rm.set_player(hp=10, gold=300)
    rm.debug_set_master_deck(["Injury", "StrikeIronclad", "DefendIronclad", "StrikeIronclad", "Bash"])
    if page == "event":
        rm.debug_enter_event("MorphicGrove")
    elif page in {"rest", "smith"}:
        rm.debug_enter_rest_site()
        if page == "smith":
            env.step({"action": "rest_option", "idx": 1})
    elif page == "reward":
        rm.debug_open_card_offer(["Bash", {"id": "Anger", "upgraded": True}])
    elif page == "bundle":
        rm.debug_open_card_offer([], bundles=[["Bash", "Anger"], ["DefendIronclad"]])
    elif page == "relic":
        rm.debug_open_boss_relic(["Anchor", "BurningBlood"])
    elif page == "shop":
        rm.debug_open_shop({
            "cards": [{"id": "Bash", "price": 20, "available": True}, {"price": 999, "available": False}],
            "relics": [{"id": "Anchor", "price": 80, "available": True}],
            "potions": [{"id": "FirePotion", "price": 30, "available": True}],
            "removal_cost": 75, "removal_used": False,
        })
    elif page == "grant":
        rm.debug_queue_card_grant(["Bash", "Anger"], pick=2, min_pick=0)
    elif page == "potion":
        rm.debug_set_potion_state(["FIRE_POTION"])
        rm.debug_queue_potion_swap("ENERGY_POTION")
    elif page == "remove":
        rm.debug_queue_deck_removals(2)
    elif page == "upgrade":
        rm.debug_queue_deck_upgrades(2)
    elif page == "transform":
        rm.debug_queue_deck_transforms(2, basic_only=True)
    elif page == "enchant":
        rm.debug_queue_deck_enchant("GOOPY", optional=True)
    return env


@pytest.mark.parametrize("mode", ["agent", "parity"])
@pytest.mark.parametrize("layout", ["full", "brief"])
@pytest.mark.parametrize("page", ["event", "rest", "smith", "reward", "bundle", "relic", "shop", "grant", "potion", "remove", "upgrade", "transform", "enchant"])
def test_all_pages_use_one_action_number_and_no_global_resources_in_page_text(page, layout, mode):
    env = fixture(page, mode)
    assert env.rm is not None
    before = env.rm.rng_counters(), env.rm.master_deck_detailed(), env.rm.current_hp, env.rm.gold
    menu = prepare_actions(env, map_layout=layout)
    decision = menu.snapshot.get("当前决策", {})
    page_text = decision.get("页面说明", [])
    assert all(not line.startswith(("生命 ", "遗物：", "药水", "0:", "1:")) for line in page_text)
    for field in ("目标牌组", "选项", "卡牌", "遗物", "药水", "牌包"):
        rows = decision.get(field, [])
        numbers = []
        for row in rows:
            assert "编号" not in row and "代表编号" not in row
            if field == "目标牌组":
                assert set(row) <= {"名称", "牌组编号", "动作", "升级变化"}
                assert type(row["牌组编号"]) is int or len(row["牌组编号"]) > 1
            if "动作" in row:
                number = row["动作"]
                assert type(number) is int and 1 <= number <= len(menu.actions)
                numbers.append(number)
        assert numbers == sorted(numbers)
    for fmt in ("json", "text"):
        prompt = menu.prompt(format=fmt).split("\n", 1)[1]
        restored = json.loads(prompt) if fmt == "json" else yaml.safe_load(prompt)
        assert restored == menu.payload()
    assert (env.rm.rng_counters(), env.rm.master_deck_detailed(), env.rm.current_hp, env.rm.gold) == before
    assert all("编号" in card for card in menu.snapshot["牌组"])


@pytest.mark.parametrize("mode", ["agent", "parity"])
@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_eleven_shop_removal_instances_have_names_master_indices_and_final_actions(mode, lang):
    env = SpireEnv().reset(42, mode=mode, neow_start=False)
    assert env.rm is not None
    env.rm.debug_set_master_deck(["StrikeIronclad"] * 5 + ["DefendIronclad"] * 4 + ["Bash", "Anger"])
    env.rm.debug_open_shop({"cards": [], "relics": [], "potions": [], "removal_cost": 0, "removal_used": False})
    raw_removals = [a for a in env.legal_actions() if a["action"] == "shop_remove_card"]
    assert [a["deck_idx"] for a in raw_removals] == list(range(11))
    before = env.rm.master_deck_detailed(), env.rm.rng_counters()
    menu = prepare_actions(env)
    state = menu.snapshot if lang == "zhs" else ObservationBuilder(lang).observe(env)
    decision_key, targets_key, number_key, master_key, name_key = (
        ("当前决策", "目标牌组", "动作", "牌组编号", "名称") if lang == "zhs" else
        ("decision", "target_options", "action_number", "deck_indices", "name")
    )
    targets = state[decision_key][targets_key]
    assert sorted(index for row in targets for index in _indices(row[master_key])) == list(range(11))
    assert len(targets) == (11 if mode == "parity" else 4)
    chinese_targets = menu.snapshot["当前决策"]["目标牌组"]
    for row, chinese in zip(targets, chinese_targets, strict=True):
        number = row[number_key]
        action = menu.actions[number - 1]
        assert action["action"] == "shop_remove_card"
        assert action["deck_idx"] == _indices(row[master_key])[0]
        assert chinese["名称"] in menu.labels[number - 1]
        assert row[name_key]
        assert "编号" not in row and "代表编号" not in row and "index" not in row
        if mode == "parity":
            assert row[master_key] == action["deck_idx"]
            assert set(chinese) == {"名称", "牌组编号", "动作"}
            face = next(card for card in menu.snapshot["牌组"] if card["编号"] == action["deck_idx"]
                        or isinstance(card["编号"], list) and action["deck_idx"] in card["编号"])
            assert face["名称"] == chinese["名称"]
            assert "费用" in face and "效果说明" in face
        for master in _indices(row[master_key]):
            assert menu.equivalent_action({"action": "shop_remove_card", "deck_idx": master}) == action
    if mode == "parity":
        assert menu.actions == tuple(env.legal_actions())
    assert (env.rm.master_deck_detailed(), env.rm.rng_counters()) == before


def test_legacy_parity_shop_generic_labels_restore_all_eleven_public_master_links():
    old = {
        "当前阶段": "商店",
        "牌组": [
            {"编号": [0, 1, 2, 3, 4], "数量": 5, "名称": "打击", "费用": 1, "效果说明": "造成6点伤害。"},
            {"编号": [5, 6, 7, 8], "数量": 4, "名称": "防御", "费用": 1, "效果说明": "获得5点格挡。"},
            {"编号": 9, "名称": "痛击", "费用": 2, "效果说明": "造成8点伤害。"},
            {"编号": 10, "名称": "愤怒", "费用": 0, "效果说明": "造成6点伤害。"},
        ],
        "当前决策": {"移除牌价格": 0, "可移除牌组编号": list(range(11))},
    }
    labels = ["付费移除牌"] * 11 + ["离开当前商店或篝火"]
    public = [{"动作": i, "说明": label} for i, label in enumerate(labels, 1)]
    with capture_fallbacks() as audit:
        state, actual_labels = clean_decision(old, public, labels)
    assert not audit
    targets = state["当前决策"]["目标牌组"]
    assert [row["动作"] for row in targets] == list(range(1, 12))
    assert [row["牌组编号"] for row in targets] == list(range(11))
    assert all(set(row) == {"名称", "牌组编号", "动作"} for row in targets)
    assert state["牌组"] == old["牌组"]
    assert [row["费用"] for row in state["牌组"]] == [1, 1, 2, 0]
    assert "可移除牌组编号" not in state["当前决策"]
    assert all(row["名称"] in actual_labels[row["动作"] - 1] for row in targets)
    assert all("编号" not in row and "代表编号" not in row for row in targets)
    assert clean_decision(state, public, actual_labels) == (state, actual_labels)


def test_shop_removal_label_reads_master_entity_index_without_target_options():
    snapshot = {"当前阶段": "商店", "牌组": [
        {"编号": [0, 2], "名称": "打击"}, {"编号": 1, "名称": "痛击"},
    ], "当前决策": {"选项": [{"编号": 1, "名称": "无关商品"}]}}
    actions = [{"action": "shop_remove_card", "deck_idx": index} for index in (2, 1, 0)]
    assert decision_labels(snapshot, actions) == ("付费移除牌：打击", "付费移除牌：痛击", "付费移除牌：打击")


def test_rest_event_and_shop_keep_unique_values_in_exactly_one_location():
    rest = prepare_actions(fixture("rest"))
    assert "当前决策" not in rest.snapshot
    assert "休息后生命增加24点" in rest.labels[0]
    assert "本次升级1张牌；可升级目标有4张" in rest.labels[1]
    event = prepare_actions(fixture("event"))
    assert event.snapshot["当前决策"] == {"页面说明": ["变形灵林谷"]}
    assert "失去所有金币。变化2张牌。" in event.labels[0]
    assert "获得5点最大生命" in event.labels[1]
    shop = prepare_actions(fixture("shop"))
    card = shop.snapshot["当前决策"]["卡牌"][0]
    assert card["价格"] == 20 and card["费用"] == 2 and "造成8点伤害" in card["效果说明"]
    assert shop.actions[card["动作"] - 1] == {"action": "shop_buy_card", "idx": 0}
    assert shop.snapshot["当前决策"]["移除牌价格"] == 75
    potion = prepare_actions(fixture("potion"))
    assert potion.snapshot["当前决策"]["待获得药水"]["效果说明"] == "获得2点能量。"
    assert all("能量药水" in label for label in potion.labels)


@pytest.mark.parametrize("page", ["event", "rest", "smith", "reward", "bundle", "shop", "grant", "potion", "remove"])
def test_native_and_pure_paths_share_decision_transformation(page):
    env = fixture(page)
    builder = ObservationBuilder()
    raw = builder._translate(builder._strategy(env))
    actions = tuple(action for action in env.legal_actions() if not any(
        original == action and representative != action for original, representative in builder._action_aliases
    ))
    expected, labels = clean_decision(raw, actions, decision_labels(raw, actions))
    actual_builder = ObservationBuilder()
    actual = actual_builder.observe(env)
    assert actual.get("当前决策") == expected.get("当前决策")
    assert [next(label for raw_action, label in actual_builder._action_labels if raw_action == action)
            for action in actions] == list(labels)
    assert clean_decision(expected, actions, labels) == (expected, labels)


def test_public_only_legacy_menu_moves_values_without_replay_and_keeps_inputs_unchanged():
    snapshot = {
        "当前阶段": "篝火", "玩家": {"生命": 10, "最大生命": 80, "金币": 99, "药水": []},
        "遗物": [{"名称": "燃烧之血", "效果说明": "战斗后回复6点生命"}],
        "牌组": [{"编号": [0, 2], "名称": "打击", "费用": 1, "数量": 2}],
        "地图": {"路线候选": [{"编号": 1, "表达式": "火(1,2)→首领(3,16)"}]},
        "当前决策": {"页面说明": [
            "生命 10/80；金币 99", "遗物：", "燃烧之血；战斗后回复6点生命", "药水（容量3）：", "无", "篝火：",
            "0: 休息；休息后生命增加24点。", "1: 锻造；本次升级1张牌；可升级目标有10张。",
        ]},
    }
    labels = ("选择篝火选项：休息；休息后生命增加24点。", "选择篝火选项：锻造；本次升级1张牌；可升级目标有10张。")
    public = [{"动作": i, "说明": label} for i, label in enumerate(labels, 1)]
    before = copy.deepcopy((snapshot, public, labels))
    with capture_fallbacks() as audit:
        cleaned, actual = clean_decision(snapshot, public, labels)
    assert not audit and actual == labels and "当前决策" not in cleaned
    assert cleaned["牌组"] == snapshot["牌组"] and cleaned["地图"] == snapshot["地图"]
    assert (snapshot, public, labels) == before
    assert clean_decision(cleaned, public, actual) == (cleaned, actual)


def test_public_only_groups_link_by_old_entity_locator_then_use_final_action_numbers():
    snapshot = {
        "当前阶段": "篝火", "牌组": [
            {"编号": 1, "名称": "打击", "费用": 1, "效果说明": "造成6点伤害"},
            {"编号": 3, "名称": "打击", "费用": 0, "效果说明": "造成6点伤害"},
        ],
        "当前决策": {"用途": "锻造升级目标", "目标牌组": [
            {"用途": "锻造升级目标", "编号": [0], "代表编号": 0, "牌组编号": [1], "名称": "打击", "费用": 1, "效果说明": "造成6点伤害"},
            {"用途": "锻造升级目标", "编号": [2], "代表编号": 2, "牌组编号": [3], "名称": "打击", "费用": 0, "效果说明": "造成6点伤害"},
        ]},
    }
    labels = ("锻造牌：打击（牌组编号3）", "锻造牌：打击（牌组编号1）")
    public = [{"动作": i, "说明": label} for i, label in enumerate(labels, 1)]
    with capture_fallbacks() as audit:
        cleaned, actual = clean_decision(snapshot, public, labels)
    groups = cleaned["当前决策"]["目标牌组"]
    assert not audit and [g["牌组编号"] for g in groups] == [3, 1]
    assert [g["动作"] for g in groups] == [1, 2]
    assert all("费用" not in g and "效果说明" not in g for g in groups)
    assert cleaned["牌组"] == snapshot["牌组"]
    assert actual == ("锻造牌：打击（动作1）", "锻造牌：打击（动作2）")
    assert all("编号" not in g and "代表编号" not in g for g in groups)
    assert clean_decision(cleaned, public, actual) == (cleaned, actual)


def test_missing_legacy_link_keeps_public_face_and_records_missing_data():
    snapshot = {"当前阶段": "奖励", "当前决策": {"选项": [
        {"编号": 0, "名称": "痛击", "费用": 2, "效果说明": "造成8点伤害"},
        {"编号": 1, "名称": "痛击", "费用": 0, "效果说明": "造成8点伤害"},
    ]}}
    with capture_fallbacks() as audit:
        actual, _ = clean_decision(snapshot, [{"动作": 1}], ["领取卡牌奖励：痛击"])
    rows = actual["当前决策"]["选项"]
    assert [r["费用"] for r in rows] == [2, 0]
    assert all("动作" not in row for row in rows)
    assert len([row for row in audit if row["category"] == "decision_action_link"]) == 2


def test_saved_parity_text_preserves_details_when_typed_face_cannot_be_recovered():
    old = {"当前阶段": "篝火", "当前决策": {"页面说明": [
        "升级牌：", "还需升级1张", "0: 痛击；费用2；造成8点伤害。",
    ]}}
    with capture_fallbacks() as audit:
        actual, labels = clean_decision(old, [{"动作": 1}], ["升级牌：痛击；费用2；造成8点伤害。"])
    assert actual["当前决策"]["页面说明"] == ["还需升级1张"]
    assert actual["当前决策"]["选项"] == [{"动作": 1, "效果说明": "痛击；费用2；造成8点伤害。"}]
    assert labels == ("升级牌：痛击",)
    assert any(row["category"] == "legacy_card_details_text" for row in audit)


def test_saved_bundle_menu_recovers_only_unique_visible_bundle_names():
    old = {"当前阶段": "奖励", "当前决策": {"牌包": [
        [{"名称": "痛击", "费用": 2, "效果说明": "造成8点伤害"}],
        [{"名称": "愤怒", "费用": 0, "效果说明": "造成6点伤害"}],
    ]}}
    public = [{"动作": 1}, {"动作": 2}]
    with capture_fallbacks() as audit:
        actual, labels = clean_decision(old, public, ["领取牌包：愤怒", "领取牌包：痛击"])
    assert not audit
    bundles = actual["当前决策"]["牌包"]
    assert [bundle["动作"] for bundle in bundles] == [1, 2]
    assert bundles[0]["卡牌"][0]["费用"] == 0
    assert clean_decision(actual, public, labels) == (actual, labels)


def test_saved_potion_exchange_keeps_full_effect_once_and_drops_menu_echoes():
    old = {"当前阶段": "奖励", "当前决策": {"页面说明": [
        "药水交换：", "待获得药水：能量药水；获得2点能量。", "替换药水槽0", "放弃新药水",
    ]}}
    public = [{"动作": 1}, {"动作": 2}]
    with capture_fallbacks() as audit:
        actual, labels = clean_decision(old, public, ["用新药水替换槽位0的药水", "放弃新药水"])
    assert actual["当前决策"] == {"待获得药水": {"效果说明": "能量药水；获得2点能量。"}}
    assert [row["category"] for row in audit] == ["legacy_potion_details_text"]
    assert clean_decision(actual, public, labels) == (actual, labels)


@pytest.mark.parametrize("page", ["smith", "upgrade"])
@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("mode", ["agent", "parity"])
def test_native_upgrade_changes_rebuild_complete_pre_cleanup_face(page, lang, mode):
    env = fixture(page, mode)
    builder = ObservationBuilder(lang)
    raw = builder._translate(builder._strategy(env))
    actual = builder.observe(env)
    k = (lambda key: {"decision": "当前决策", "target_options": "目标牌组", "deck_indices": "牌组编号",
                      "deck": "牌组", "index": "编号", "count": "数量", "after_upgrade": "升级后",
                      "upgrade_changes": "升级变化", "removed_fields": "移除字段"}[key]) if lang == "zhs" else (lambda key: key)
    for target in actual[k("decision")][k("target_options")]:
        master = _indices(target[k("deck_indices")])[0]
        base = next(card for card in actual[k("deck")] if master in _indices(card[k("index")]))
        restored = {key: value for key, value in base.items() if key not in {k("index"), k("count")}}
        changes = target[k("upgrade_changes")]
        for field in changes.get(k("removed_fields"), []):
            restored.pop(field)
        restored.update({key: value for key, value in changes.items() if key != k("removed_fields")})
        full = next(row[k("after_upgrade")] for row in raw[k("decision")][k("target_options")]
                    if master in _indices(row[k("deck_indices")]))
        assert visible_key(restored) == visible_key(full)
        assert k("after_upgrade") not in target
        assert all(key not in changes or visible_key(changes[key]) != visible_key(value)
                   for key, value in base.items() if key not in {k("index"), k("count")})


@pytest.mark.parametrize("keyword_change", [False, True])
def test_upgrade_delta_reconstructs_types_null_missing_and_removed_fields(keyword_change):
    base = {"名称": "甲牌", "已升级": False, "费用": 1, "效果说明": "造成6点伤害。",
            "关键词": ["保留"], "费用依据": None, "星星费用": True,
            "被动数值": {"n": 1}, "激发数值": [True]}
    after: dict[str, Any] = {"名称": "甲牌", "已升级": True, "费用": True, "效果说明": "造成9点伤害。",
             "星星费用": 1, "被动数值": {"n": True}, "激发数值": [1], "稀有度": None}
    if keyword_change:
        after["关键词"] = ["先天"]
    snapshot = {"当前阶段": "篝火", "牌组": [{"编号": 9, **base}],
                "当前决策": {"目标牌组": [{"用途": "锻造升级目标", "编号": [0], "代表编号": 0,
                                         "牌组编号": [9], "数量": 1, **base, "升级后": after}]}}
    actions = [{"action": "smith_card", "idx": 0}]
    before = copy.deepcopy(snapshot)
    cleaned, labels = clean_decision(snapshot, actions, ["锻造牌：甲牌"])
    target = cleaned["当前决策"]["目标牌组"][0]
    assert target["牌组编号"] == 9 and "用途" not in target and "升级后" not in target
    assert set(target) == {"名称", "牌组编号", "动作", "升级变化"}
    changes = target["升级变化"]
    assert changes["已升级"] is True and type(changes["费用"]) is bool
    assert type(changes["星星费用"]) is int and changes["稀有度"] is None
    assert "名称" not in changes and "费用依据" in changes["移除字段"]
    assert ("关键词" in changes) == keyword_change
    assert ("关键词" in changes["移除字段"]) != keyword_change
    restored = copy.deepcopy(base)
    for field in changes["移除字段"]:
        restored.pop(field)
    restored.update({key: value for key, value in changes.items() if key != "移除字段"})
    assert visible_key(restored) == visible_key(after)
    assert snapshot == before and cleaned["牌组"] == snapshot["牌组"]
    assert clean_decision(cleaned, actions, labels) == (cleaned, labels)


def test_missing_root_face_is_reported_instead_of_guessing_upgrade_base():
    old = {"当前阶段": "篝火", "当前决策": {"目标牌组": [{
        "用途": "锻造升级目标", "牌组编号": [9], "动作": 1, "名称": "甲牌", "费用": 2,
        "升级后": {"名称": "甲牌", "费用": 1, "已升级": True},
    }]}}
    before = copy.deepcopy(old)
    with capture_fallbacks() as audit, pytest.raises(ValueError, match="根牌面"):
        clean_decision(old, [{"动作": 1}], ["锻造牌：甲牌"])
    assert audit[-1]["category"] == "target_reference_base" and old == before


def test_sparse_public_menu_retains_original_final_action_numbers_and_is_idempotent():
    old = {"当前阶段": "商店", "牌组": [{"编号": 9, "名称": "甲牌", "费用": 2}],
           "当前决策": {"目标牌组": [{"用途": "付费移除目标", "牌组编号": [9],
                                    "动作": 3, "名称": "甲牌", "费用": 2}]}}
    menu = [{"动作": 8, "说明": "离开当前商店或篝火"}]
    cleaned, labels = clean_decision(old, menu, ["离开当前商店或篝火"])
    assert cleaned["当前决策"]["目标牌组"] == [{"名称": "甲牌", "牌组编号": 9, "动作": 3}]
    assert cleaned["当前决策"]["用途"] == "付费移除目标"
    assert labels == ("离开当前商店或篝火",)
    assert clean_decision(cleaned, menu, labels) == (cleaned, labels)


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_shop_omits_only_default_true_flags_and_preserves_unavailable_items(lang):
    env = fixture("shop")
    assert env.rm is not None
    env.rm.set_player(gold=50)
    env.rm.debug_open_shop({
        "cards": [{"id": "Bash", "price": 20, "available": True},
                  {"id": "Anger", "price": 999, "available": True}, {"price": 0, "available": False}],
        "relics": [], "potions": [], "removal_cost": 75, "removal_used": False,
    })
    builder = ObservationBuilder(lang)
    raw = builder._translate(builder._strategy(env))
    actions = tuple(env.legal_actions())
    state, labels = clean_decision(raw, actions, decision_labels(raw, actions))
    k = (lambda key: {"decision": "当前决策", "cards": "卡牌", "available": "未售罄", "can_buy": "可购买"}[key]) if lang == "zhs" else (lambda key: key)
    cards = state[k("decision")][k("cards")]
    assert k("available") not in cards[0] and k("can_buy") not in cards[0]
    assert cards[0].get(k("available"), True) is True and cards[0].get(k("can_buy"), True) is True
    assert k("available") not in cards[1] and cards[1][k("can_buy")] is False
    assert cards[2][k("available")] is False
    assert clean_decision(state, actions, labels) == (state, labels)


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_formats_share_number_types_without_private_action_metadata(lang):
    env = fixture("shop")
    state = JsonRenderer(lang).observe(env)
    assert json.loads(JsonRenderer(lang).render(env)) == yaml.safe_load(Renderer(lang).render(env)) == state
    encoded = json.dumps(state, ensure_ascii=False)
    assert "_action_labels" not in encoded and "representative_index" not in encoded
    assert "deck_idx" not in encoded and "代表编号" not in encoded
