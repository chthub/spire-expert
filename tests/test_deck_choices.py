"""agent 目标选择：真实引擎执行及公开牌面归组的局部测试。"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from eval.conversation import Conversation, reconstruct
from sim.actions import ActionMenu, execute_auto_step, prepare_actions
from sim.deck_choices import target_choices, visible_key
from sim.display_context import DisplayContext
from sim.env import SpireEnv
from sim.observation import ObservationBuilder
from sim.strategic import strategy_lines


def _indices(value):
    return value if isinstance(value, list) else [value]


def _face(snapshot, master):
    card = next(card for card in snapshot["牌组"] if master in _indices(card["编号"]))
    return {key: value for key, value in card.items() if key not in {"编号", "数量"}}


def _upgrade_face(snapshot, target):
    result = copy.deepcopy(_face(snapshot, _indices(target["牌组编号"])[0]))
    changes = target["升级变化"]
    for field in changes.get("移除字段", []):
        result.pop(field)
    result.update({key: value for key, value in changes.items() if key != "移除字段"})
    return result


@pytest.fixture
def env():
    # 独立决策屏单元夹具，显式跳过 Neow；不改变生产调试方法的输出。
    result = SpireEnv().reset(42, mode="agent", neow_start=False)
    assert result.rm is not None
    result.rm.debug_set_master_deck(
        [
            "Injury",
            "StrikeIronclad",
            "DefendIronclad",
            "StrikeIronclad",
            "Injury",
        ]
    )
    return result


def open_shop(env):
    env.rm.debug_open_shop(
        {
            "cards": [],
            "relics": [],
            "potions": [],
            "removal_cost": 0,
            "removal_used": False,
        }
    )


def setup_target(env, screen):
    rm = env.rm
    if screen == "smith":
        rm.debug_enter_rest_site()
        env.step({"action": "rest_option", "idx": 1})
        return "smith_card"
    if screen == "shop":
        open_shop(env)
        return "shop_remove_card"
    if screen == "remove":
        rm.debug_queue_deck_removals(1)
        return "remove_deck_card"
    if screen == "upgrade":
        rm.debug_queue_deck_upgrades(1)
        return "upgrade_deck_card"
    if screen == "transform":
        rm.debug_queue_deck_transforms(1, basic_only=True)
        return "transform_deck_card"
    rm.debug_queue_deck_enchant("GOOPY")
    return "enchant_deck_card"


@pytest.mark.parametrize(
    "screen", ["smith", "shop", "remove", "upgrade", "transform", "enchant"]
)
def test_local_indices_group_alias_and_real_target_execution(env, screen):
    kind = setup_target(env, screen)
    before = env.rm.master_deck_detailed()
    legal = env.legal_actions()
    menu = prepare_actions(env)
    groups = menu.snapshot["当前决策"]["目标牌组"]
    strike = next(g for g in groups if g["名称"] == "打击")
    # remove 的 curse-first 局部编号 2/4；升级子集的局部编号 0/2；
    # shop 使用 master deck 编号 1/3。三种编号空间不可互换。
    expected = [1, 3] if screen == "shop" else [2, 4] if screen == "remove" else [0, 2]
    assert "编号" not in strike and "代表编号" not in strike
    assert strike["牌组编号"] == [1, 3] and "数量" not in strike
    field = "deck_idx" if screen == "shop" else "idx"
    raw = {"action": kind, field: expected[-1]}
    representative = {"action": kind, field: expected[0]}
    assert raw in legal and representative in legal
    assert raw not in menu.actions
    assert menu.equivalent_action(raw) == representative
    assert menu.equivalent_action({"action": kind, field: 99999}) is None
    assert (
        menu.equivalent_action({"action": "event_choice", "idx": expected[0]}) is None
    )
    i = menu.actions.index(representative)
    assert strike["动作"] == i + 1
    assert strike["名称"] in menu.labels[i]
    assert "原编号" not in menu.labels[i] and "代表编号" not in menu.labels[i]
    assert all(a in legal for a in menu.actions)
    env.step(menu.actions[i])
    after = env.rm.master_deck_detailed()
    if screen in {"shop", "remove"}:
        assert after == before[:1] + before[2:]
    elif screen in {"smith", "upgrade"}:
        assert after == before[:1] + [(before[1][0], True)] + before[2:]
        assert _face(menu.snapshot, 1)["已升级"] is False
        assert strike["升级变化"]["已升级"] is True
        assert "造成6点伤害" in _face(menu.snapshot, 1)["效果说明"]
        assert "造成9点伤害" in strike["升级变化"]["效果说明"]
    elif screen == "transform":
        assert after[:-1] == before[:1] + before[2:]
        assert "升级变化" not in strike
    else:
        assert env.rm.master_deck_enchantments()[1] == ("GOOPY", 1)
        assert env.rm.master_deck_enchantments()[3] is None


@pytest.mark.parametrize(
    "event,option,kind,master",
    [
        ("AromaOfChaos", 0, "transform_deck_card", 2),
        ("AromaOfChaos", 1, "upgrade_deck_card", 2),
        ("ZenWeaver", 1, "remove_deck_card", 2),
    ],
)
def test_real_event_target_screen_preempts_map_and_executes_selected_card(
    env, event, option, kind, master
):
    env.rm.set_player(gold=300)
    env.rm.debug_enter_event(event)
    env.step({"action": "event_choice", "idx": option})
    assert env.phase == "map_choice"
    assert all(a["action"] == kind for a in env.legal_actions())
    menu = prepare_actions(env)
    assert not menu.allows_routes
    decision = menu.snapshot["当前决策"]
    assert "目标牌组" in decision
    assert decision["页面说明"] == [
        {
            "transform_deck_card": "还需变化1张",
            "upgrade_deck_card": "还需升级1张",
            "remove_deck_card": "还需移除1张",
        }[kind]
    ]
    group = next(g for g in decision["目标牌组"] if g["牌组编号"] == master)
    assert group["名称"] == "防御"
    raw = menu.actions[group["动作"] - 1]
    assert raw["action"] == kind
    before = env.rm.master_deck_detailed()
    env.step(menu.equivalent_action(raw))
    after = env.rm.master_deck_detailed()
    if kind == "upgrade_deck_card":
        assert (
            after
            == before[:master] + [(before[master][0], True)] + before[master + 1 :]
        )
    elif kind == "remove_deck_card":
        assert after == before[:master] + before[master + 1 :]
    else:
        assert after[:-1] == before[:master] + before[master + 1 :]


@pytest.mark.parametrize("screen", ["shop", "remove", "upgrade", "smith", "transform"])
def test_different_upgrade_and_enchantment_attributes_never_merge(env, screen):
    env.rm.debug_set_master_deck(
        [
            "StrikeIronclad",
            "StrikeIronclad",
            {"id": "StrikeIronclad", "upgraded": True},
            {"id": "StrikeIronclad", "enchantment": "GOOPY", "enchantment_amount": 1},
            {"id": "StrikeIronclad", "enchantment": "GOOPY", "enchantment_amount": 2},
        ]
    )
    setup_target(env, screen)
    menu = prepare_actions(env)
    groups = menu.snapshot["当前决策"]["目标牌组"]
    assert [g["牌组编号"] for g in groups] == (
        [[0, 1], 3, 4]
        if screen in {"upgrade", "smith"}
        else [[0, 1], 2, 3, 4]
    )
    for group in groups:
        master = _indices(group["牌组编号"])[0]
        assert "效果说明" not in group
        if master in {3, 4}:
            assert f"×{master - 2}" in _face(menu.snapshot, master)["效果说明"]
            if screen in {"upgrade", "smith"}:
                assert f"×{master - 2}" in _upgrade_face(menu.snapshot, group)["效果说明"]
    # 完整牌组仍按同一份公开属性分组，不因当前操作改变。
    assert [g["编号"] for g in menu.snapshot["牌组"]] == [[0, 1], 2, 3, 4]


def test_complete_visible_face_cost_affliction_effect_types_and_operation_separation():
    # 纯 helper 的局部 fixture：模拟将来公开牌面里已有的实例属性。
    # 不让 RunManager 调试接口额外输出隐藏信息或未来状态。
    builder = ObservationBuilder()
    cards = [
        {"id": "StrikeIronclad"},
        {"id": "StrikeIronclad"},
        {"id": "StrikeIronclad", "base_cost": 0},
        {"id": "StrikeIronclad", "base_damage": 17},
        {"id": "StrikeIronclad", "affliction": "DAMAGE", "affliction_stacks": 2},
        {"id": "StrikeIronclad", "base_replay_count": 2},
    ]
    actions = [
        {"action": kind, "idx": i}
        for kind in ["upgrade_deck_card", "transform_deck_card"]
        for i in range(len(cards))
    ]
    local: Any = SimpleNamespace(
        rm=SimpleNamespace(
            upgrade_select_deck_indices=lambda: list(range(len(cards))),
            transform_select_deck_indices=lambda: list(range(len(cards))),
        )
    )
    groups, aliases = target_choices(local, cards, actions, builder._card)
    assert len(groups) == 10  # 每种操作各5组，仅普通打击两张等价。
    assert len(aliases) == len(actions)
    assert [g["index"] for g in groups].count([0, 1]) == 2
    assert visible_key({"cost": True}) != visible_key({"cost": 1})
    assert visible_key({"cost": 1}) != visible_key({"cost": 1.0})


@pytest.mark.parametrize(
    "screen", ["smith", "upgrade", "remove", "transform", "enchant"]
)
def test_single_group_auto_execution_uses_prepared_count(env, screen):
    env.rm.debug_set_master_deck(["StrikeIronclad", "StrikeIronclad"])
    setup_target(env, screen)
    assert len(env.legal_actions()) == 2
    menu = prepare_actions(env)
    assert len(menu.actions) == 1
    record = execute_auto_step(env, menu, step=7)
    assert record["步"] == 7 and "打击" in record["说明"]
    assert menu.snapshot["当前决策"]["目标牌组"][0]["牌组编号"] == [0, 1]
    assert "数量" not in menu.snapshot["当前决策"]["目标牌组"][0]


@pytest.mark.parametrize("layout", ["full", "brief"])
@pytest.mark.parametrize("mode", ["independent", "conversation"])
def test_both_formats_input_modes_layouts_and_updates(env, layout, mode):
    context = Conversation(input_mode=mode, token_count=lambda _: 100)
    env.rm.debug_enter_rest_site()
    first = prepare_actions(env, map_layout=layout)
    request = context.prepare(first)
    context.commit(first, request, '{"理由":"测试锚点","动作":1}')
    setup_target(env, "upgrade")
    menu = prepare_actions(env, map_layout=layout)
    before = copy.deepcopy(menu.snapshot)
    text = yaml.safe_load(menu.prompt(format="text").split("\n", 1)[1])
    encoded = json.loads(menu.prompt(format="json").split("\n", 1)[1])
    assert json.dumps(text, ensure_ascii=False) == json.dumps(
        encoded, ensure_ascii=False
    )
    assert encoded == menu.payload()
    request = context.prepare(menu)
    assert reconstruct(request.messages) == menu.snapshot == before
    assert menu.snapshot["当前决策"]["目标牌组"][0]["动作"] == 1
    assert menu.snapshot["当前决策"]["目标牌组"][0]["牌组编号"] == [1, 3]
    serialized = json.dumps(request.messages, ensure_ascii=False)
    assert "_action_aliases" not in serialized and "deck_idx" not in serialized
    assert "upgrade_deck_card" not in serialized
    assert "说明" not in menu.snapshot["当前决策"]
    assert not any(word in serialized for word in ("未核验", "未校验", "尚未", "unverified"))


@pytest.mark.parametrize("card,cost_before,cost_after", [("Zap", 1, 0), ("Bash", 2, 2)])
def test_upgrade_preview_cost_effect_and_enchantment_match_actual_upgraded_public_card(
    env, card, cost_before, cost_after
):
    env.rm.debug_set_master_deck(
        [
            "Injury",
            {"id": card, "enchantment": "GOOPY", "enchantment_amount": 2},
            "StrikeIronclad",
        ]
    )
    setup_target(env, "smith")
    menu = prepare_actions(env)
    group = menu.snapshot["当前决策"]["目标牌组"][0]
    assert group["牌组编号"] == 1
    assert _face(menu.snapshot, 1)["费用"] == cost_before
    expected = _upgrade_face(menu.snapshot, group)
    assert expected["费用"] == cost_after
    assert ("费用" in group["升级变化"]) == (cost_before != cost_after)
    assert "费用" not in group and "黏糊×2" in expected["效果说明"]
    env.step(menu.actions[0])
    actual = next(
        g for g in ObservationBuilder().observe(env)["牌组"] if g["编号"] == 1
    )
    actual.pop("编号")
    assert actual == expected


@pytest.mark.parametrize("screen", ["smith", "shop"])
def test_parity_preserves_specific_actions_and_direct_menu_identity(screen):
    # parity 自身也有锻造／付费移除具体选牌，不人为关闭这些原有合法动作。
    env = SpireEnv().reset(42, mode="parity", neow_start=False)
    assert env.rm is not None
    env.rm.debug_set_master_deck(
        ["Injury", "StrikeIronclad", "DefendIronclad", "StrikeIronclad"]
    )
    kind = setup_target(env, screen)
    menu = prepare_actions(env)
    assert menu.actions == tuple(env.legal_actions())
    assert sum(a["action"] == kind for a in menu.actions) == (
        3 if screen == "smith" else 4
    )
    groups = menu.snapshot["当前决策"]["目标牌组"]
    assert len(groups) == (3 if screen == "smith" else 4)
    assert all(type(group["牌组编号"]) is int and "数量" not in group and "用途" not in group for group in groups)
    if screen == "shop":
        assert all(set(group) == {"名称", "牌组编号", "动作"} for group in groups)
    assert [group["动作"] for group in groups] == list(range(1, len(groups) + 1))
    assert menu.equivalent_action(menu.actions[2]) == menu.actions[2]
    direct = ActionMenu("event", ({"action": "event_choice", "idx": 0},), {}, ("选择",))
    assert direct.equivalent_action(dict(direct.actions[0])) is direct.actions[0]
    assert direct.equivalent_action({"action": "event_choice", "idx": 1}) is None


@pytest.mark.parametrize("phase", ["event", "shop", "map_choice", "card_reward"])
def test_selection_preempts_background_phase_and_reads_no_future(env, phase):
    rm = env.rm
    if phase == "event":
        rm.debug_enter_event("AbyssalBaths")
    elif phase == "shop":
        open_shop(env)
    elif phase == "card_reward":
        rm.debug_open_card_offer(["Anger", "Bash"])
    rm.debug_queue_deck_upgrades(1)
    assert env.phase == phase
    counters, deck = rm.rng_counters(), rm.master_deck_detailed()

    class CurrentOnly:
        def __getattr__(self, name):
            if name.startswith(("debug_", "dump_")) or name in {
                "generated_rooms",
                "rng_counters",
                "seed",
                "run_seed",
                "combat_state",
                "act_map_for",
                "event_option_infos",
                "shop_inventory",
                "card_reward_option_ids",
            }:
                raise AssertionError(f"读取了非当前选择或隐藏接口：{name}")
            return getattr(rm, name)

    env.rm = CurrentOnly()
    first = prepare_actions(env)
    second = prepare_actions(env)
    assert first.snapshot == second.snapshot and first.actions == second.actions
    assert "目标牌组" in first.snapshot["当前决策"]
    assert first.snapshot["当前决策"]["页面说明"] == ["还需升级1张"]
    english = ObservationBuilder("eng").observe(env)
    assert english["decision"]["purpose"] == "Upgrade target"
    assert english["decision"]["target_options"][0]["action_number"] == 1
    assert english["decision"]["target_options"][0]["deck_indices"] == [1, 3]
    assert rm.rng_counters() == counters and rm.master_deck_detailed() == deck


def test_agent_strategy_lines_use_current_group_and_upgrade_preview(env):
    setup_target(env, "smith")
    text = "\n".join(strategy_lines(env, DisplayContext(), include_deck=False))
    assert "目标牌组" in text and "升级后" in text
    assert "代表编号" in text and "造成9点伤害" in text
    assert list(prepare_actions(env).snapshot["当前决策"]) == [
        "用途",
        "目标牌组",
    ]


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("screen", ["remove", "upgrade", "transform"])
def test_agent_selection_context_remaining_counts_update_after_each_pick(
    env, lang, screen
):
    rm = env.rm
    if screen == "remove":
        rm.debug_queue_deck_removals(2)
        zh, en = "还需移除{}张", "Remaining removals: {}"
    elif screen == "upgrade":
        rm.debug_queue_deck_upgrades(2)
        zh, en = "还需升级{}张", "Remaining upgrades: {}"
    else:
        rm.debug_queue_deck_transforms(2, basic_only=True)
        zh, en = "还需变化{}张", "Remaining transforms: {}"
    decision_key = "当前决策" if lang == "zhs" else "decision"
    page_key = "页面说明" if lang == "zhs" else "page_text"
    for remaining in [2, 1]:
        expected = (zh if lang == "zhs" else en).format(remaining)
        state = ObservationBuilder(lang).observe(env)
        assert state[decision_key][page_key] == [expected]
        lines = strategy_lines(env, DisplayContext(lang), include_deck=False)
        assert lines.count(expected) == 1
        menu = prepare_actions(env)
        text = yaml.safe_load(menu.prompt(format="text").split("\n", 1)[1])
        encoded = json.loads(menu.prompt(format="json").split("\n", 1)[1])
        assert text == encoded == menu.payload()
        assert text["公开局面"]["当前决策"]["页面说明"] == [zh.format(remaining)]
        if remaining == 2:
            env.step(menu.actions[0])


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("optional", [False, True])
def test_agent_enchantment_context_preserves_name_count_and_optional_requirement(
    env, lang, optional
):
    env.rm.debug_queue_deck_enchant("GOOPY", count=2, optional=optional)
    decision_key = "当前决策" if lang == "zhs" else "decision"
    page_key = "页面说明" if lang == "zhs" else "page_text"
    names = {"GOOPY": "测试附魔"}
    for remaining in [2, 1]:
        requirement = (
            f"剩余{remaining}张；" + ("可提前结束" if optional else "必须选择")
            if lang == "zhs"
            else f"Remaining: {remaining}; " + ("optional" if optional else "mandatory")
        )
        state = ObservationBuilder(lang, names=names).observe(env)
        assert state[decision_key][page_key] == ["测试附魔", requirement]
        lines = strategy_lines(
            env, DisplayContext(lang, names=names), include_deck=False
        )
        assert requirement in lines and "测试附魔" in lines
        menu = prepare_actions(env)
        assert menu.snapshot["当前决策"]["页面说明"][0] == "黏糊"
        assert len(menu.snapshot["当前决策"]["页面说明"]) == 2
        if remaining == 2:
            env.step(menu.actions[0])


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_agent_claws_context_keeps_maximum_and_picked_counts_through_confirmation(
    env, lang
):
    # 局部交互夹具：真实领取 Claws，验证选择中以及达到上限后的确认屏。
    env.rm.debug_set_master_deck(["StrikeIronclad"] * 8)
    env.rm.force_add_relic("Claws")
    decision_key = "当前决策" if lang == "zhs" else "decision"
    page_key = "页面说明" if lang == "zhs" else "page_text"
    for picked in range(7):
        expected = (
            f"最多6张；已选{picked}张"
            if lang == "zhs"
            else f"Up to 6; selected {picked}"
        )
        state = ObservationBuilder(lang).observe(env)
        assert expected in state[decision_key][page_key]
        assert (
            strategy_lines(env, DisplayContext(lang), include_deck=False).count(
                expected
            )
            == 1
        )
        menu = prepare_actions(env)
        if picked < 6:
            # 页头不重复列目标牌；未选目标仍由原有目标牌组提供。
            assert state[decision_key][page_key] == [expected]
            env.step(
                next(a for a in menu.actions if a["action"] == "transform_deck_card")
            )
        else:
            assert menu.actions == ({"action": "confirm_deck_selection"},)
