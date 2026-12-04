"""当步中文动作编号与严格输出解析。"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from sim.actions import (
    ActionMenu,
    Decision,
    _disambiguate_labels,
    action_label,
    execute_auto_step,
    parse_decision,
    prepare_actions,
    resolve_decision,
)
from sim.env import SpireEnv
from sim.json_render import format_json
from sim.json_samples import finish_neow
from sim.observation import ObservationBuilder
from sim.render import format_text
from strategic_prompt import SYSTEM_PROMPT, USER_INPUT_HEADER


def test_neow_actions_prepared_before_observation_and_labels_use_event_not_deck(
    monkeypatch,
):
    env = SpireEnv().reset(0)
    original_actions = env.legal_actions
    original_observe = ObservationBuilder.observe
    prepared = False

    def legal_actions():
        nonlocal prepared
        actions = original_actions()
        prepared = True
        return actions

    def observe(builder, observed_env, **kwargs):
        assert prepared
        return original_observe(builder, observed_env, **kwargs)

    monkeypatch.setattr(env, "legal_actions", legal_actions)
    monkeypatch.setattr(ObservationBuilder, "observe", observe)
    menu = prepare_actions(env)
    assert menu.phase == "event"
    assert menu.actions == tuple(env.legal_actions())
    assert [row["动作"] for row in menu.public_actions()] == [1, 2, 3]
    assert "涅奥的苦痛" in menu.labels[0]
    assert "打击；攻击" not in menu.labels[0]
    assert "event_choice" not in menu.prompt()
    assert "NEOWS_TORMENT" not in menu.prompt()
    assert (
        resolve_decision(
            env, menu, parse_decision('{"理由":"选择药瓶皮套","动作":2}', menu)
        )
        == menu.actions[1]
    )
    assert env.phase == "event"  # 解析／编号绑定不推进游戏。


@pytest.mark.parametrize(
    "output",
    [
        "",
        "abc",
        "[]",
        "3",
        '{"动作":0}',
        '{"动作":4}',
        '{"动作":true}',
        '{"动作":1.0}',
        '{"动作":"1"}',
        '{"动作":1,"路线组":"候选1"}',
        '{"理由":"选1"}',
        '{"动作":1,"代码":"env.step(...)"}',
        '{"理由":{},"动作":1}',
        '{"动作":1,"动作":2}',
        '{"路线组":"候选1"}',
        '{"动作":1} then execute',
    ],
)
def test_invalid_outputs_rejected(output):
    with pytest.raises(ValueError):
        parse_decision(output, prepare_actions(SpireEnv().reset(0)))


@pytest.mark.parametrize("legacy_order", [False, True])
@pytest.mark.parametrize("field,value", [("动作", 2), ("路线组", "候选1")])
def test_decision_reason_key_order_and_action_only_remain_compatible(
    legacy_order, field, value
):
    menu = (
        prepare_actions(finish_neow(SpireEnv().reset(0)))
        if field == "路线组"
        else prepare_actions(SpireEnv().reset(0))
    )
    pairs = (
        [(field, value), ("理由", "具体选择依据")]
        if legacy_order
        else [("理由", "具体选择依据"), (field, value)]
    )
    decision = parse_decision(json.dumps(dict(pairs), ensure_ascii=False), menu)
    assert decision == parse_decision(
        json.dumps({field: value}, ensure_ascii=False), menu
    )
    assert decision == (
        Decision(number=value) if field == "动作" else Decision(route=value)
    )


def test_prompt_examples_require_reason_first_but_parser_remains_compatible():
    menu = prepare_actions(finish_neow(SpireEnv().reset(0)))
    assert menu.prompt().split("\n", 1)[0] == USER_INPUT_HEADER
    assert '{"理由":"具体依据","动作":1}' in SYSTEM_PROMPT
    assert "利弊" in SYSTEM_PROMPT and "具体事实" in SYSTEM_PROMPT
    assert "甲花30金币、乙花50" in SYSTEM_PROMPT
    assert "防御" not in SYSTEM_PROMPT and "打击" not in SYSTEM_PROMPT
    assert "简短" not in SYSTEM_PROMPT
    assert "具体事实" not in menu.prompt()
    assert '"路线组":"候选2"' in menu.rules()
    assert "本步规则" in menu.payload()


@pytest.mark.parametrize(
    "kind",
    [
        "shop_remove_card",
        "remove_deck_card",
        "upgrade_deck_card",
        "transform_deck_card",
        "enchant_deck_card",
        "smith_card",
    ],
)
@pytest.mark.parametrize(
    "index,name", [(0, "打击"), (1, "打击"), (2, "防御"), (4, "打击+")]
)
def test_deck_index_labels_support_grouped_and_single_card_numbers(kind, index, name):
    snapshot = {
        "牌组": [
            {"编号": [0, 1], "数量": 2, "名称": "打击"},
            {"编号": 2, "名称": "防御"},
            {"编号": 4, "名称": "打击+"},
        ],
        "当前决策": {"选项": [{"编号": index, "名称": "不能误用的页面选项"}]},
    }
    label = action_label({"action": kind, "deck_idx": index}, snapshot)
    assert label.endswith(f"：{name}")
    assert "编号" not in label
    assert "不能误用" not in label
    assert (
        action_label({"action": kind, "deck_idx": index, "idx": 99}, snapshot) == label
    )


def test_grouped_option_lookup_still_uses_original_candidate_indices():
    snapshot = {
        "当前决策": {
            "选项": [
                {"编号": [0, 2], "数量": 2, "名称": "打击"},
                {"编号": 3, "名称": "防御"},
            ]
        }
    }
    assert (
        action_label({"action": "pick_card_reward", "idx": 2}, snapshot)
        == "领取卡牌奖励：打击"
    )
    assert (
        action_label({"action": "pick_card_reward", "idx": 1}, snapshot)
        == "领取卡牌奖励（见当前决策说明）"
    )


def test_only_duplicate_names_show_internal_location_numbers():
    actions = tuple({"action": "pick_card_reward", "idx": i} for i in range(3))
    snapshot = {"当前决策": {"选项": [
        {"编号": 0, "名称": "打击", "费用": 1},
        {"编号": 1, "名称": "打击", "费用": 2},
        {"编号": 2, "名称": "防御", "费用": 1},
    ]}}
    labels = [action_label(action, snapshot) for action in actions]
    assert labels == ["领取卡牌奖励：打击", "领取卡牌奖励：打击", "领取卡牌奖励：防御"]
    assert _disambiguate_labels(actions, snapshot, labels) == [
        "领取卡牌奖励：打击（动作1）",
        "领取卡牌奖励：打击（动作2）",
        "领取卡牌奖励：防御",
    ]


def test_reason_is_not_executed_and_mapping_is_a_snapshot():
    env = SpireEnv().reset(0)
    menu = prepare_actions(env)
    decision = parse_decision(
        json.dumps({"理由": '__import__("os").system("false")', "动作": 1}), menu
    )
    action = resolve_decision(env, menu, decision)
    action["idx"] = 999
    assert menu.actions[0]["idx"] == 0
    assert env.phase == "event"


def test_route_candidate_and_full_expression_bind_same_legal_first_step():
    env = finish_neow(SpireEnv().reset(0))
    menu = prepare_actions(env)
    choice = parse_decision('{"路线组":"候选1"}', menu)
    first = resolve_decision(env, menu, choice)
    assert first in menu.actions
    expression = menu.snapshot["地图变化"]["路线候选"][0]["表达式"]
    decision = parse_decision(json.dumps({"路线组": expression}), menu)
    assert resolve_decision(env, menu, decision) == first
    assert env.step_route_group() == first


@pytest.mark.parametrize("prior", ["group", "points"])
@pytest.mark.parametrize("stable_map", [False, True])
def test_multi_branch_route_requires_explicit_first_step_and_rolls_back(prior, stable_map):
    env = finish_neow(SpireEnv().reset(0))
    menu = prepare_actions(env, stable_map=stable_map)
    left = "战(0,1)→?→店→战→战→?→?→精→宝1→火→战→精→战→战→火1→首领"
    right = "战(6,1)→战→战→?→战→火→战→火→宝4→?→精→火→战→精→火3→首领"
    if prior == "group":
        env.set_route_group("候选1")
    else:
        env.set_route_plan([(3, 0), (0, 1)])
    old_group = env.route_group
    old_plan, old_act = env.route_plan, env.route_plan_act
    decision = parse_decision(json.dumps({"路线组": f"({left})/({right})"}), menu)
    with pytest.raises(ValueError, match="多个合法首步") as error:
        resolve_decision(env, menu, decision)
    for i, (action, label) in enumerate(zip(menu.actions, menu.labels, strict=True), 1):
        if action["col"] in {0, 6}:
            assert f"{i}：{label}" in str(error.value)
    assert env.route_group is old_group
    assert (env.route_plan, env.route_plan_act) == (old_plan, old_act)
    assert env.floor == 0
    number = next(i for i, a in enumerate(menu.actions, 1) if a["col"] == 6)
    action = resolve_decision(
        env, menu, parse_decision(json.dumps({"动作": number}), menu)
    )
    assert action["col"] == 6
    env.step(action)
    assert env.floor == 1


def test_pending_selection_overrides_map_phase():
    menu = ActionMenu(
        "map_choice", ({"action": "remove_deck_card", "idx": 0},), {}, ("移除牌",)
    )
    assert not menu.allows_routes
    assert "也可输出" not in menu.prompt()
    with pytest.raises(ValueError, match="路线组"):
        parse_decision('{"路线组":"候选1"}', menu)


def test_move_labels_show_public_room_type_unknown_and_flight_cost():
    env = finish_neow(SpireEnv().reset(0))
    assert env.rm is not None
    assert all(label.startswith("前往 战(") for label in prepare_actions(env).labels)
    assert "当前决策" not in prepare_actions(env).snapshot
    env.rm.force_add_relic("WINGED_BOOTS")
    env.rm.debug_place_on_map(
        act=1, col=0, row=1, visited=[(0, 1)], act_floor=1, total_floor=1
    )
    before = env.rm.rng_counters()
    menu = prepare_actions(env)
    labels = dict(zip((a["col"] for a in menu.actions), menu.labels, strict=True))
    assert labels[0] == "前往 ?(0,2)"
    assert "消耗1次飞鞋" not in labels[0]
    assert any("消耗1次飞鞋" in label for label in menu.labels)
    assert "房间类型见公开地图" not in menu.prompt()
    assert "最小列" not in menu.prompt()
    assert "可前往列" not in menu.prompt()
    assert env.rm.rng_counters() == before


@pytest.mark.parametrize("seed", [0, 23])
@pytest.mark.parametrize("flights", [False, True])
def test_map_move_names_match_native_routes_and_every_candidate_first_step(
    seed, flights
):
    env = finish_neow(SpireEnv().reset(seed))
    assert env.rm is not None
    if flights:
        env.rm.force_add_relic("WINGED_BOOTS")
        col = env.legal_actions()[0]["col"]
        # 显式地图夹具：在第一房后检查普通边与飞行目标，不运行战斗。
        env.rm.debug_place_on_map(
            act=1,
            col=col,
            row=1,
            visited=[(col, 1)],
            act_floor=1,
            total_floor=1,
        )
    menu = prepare_actions(env)
    native = "\n".join(
        line
        for section in menu.snapshot["地图"]["原生路线"]
        for line in section["表达式行"]
    )
    names = {
        action["col"]: label.removeprefix("前往 ").split("（", 1)[0]
        for action, label in zip(menu.actions, menu.labels, strict=True)
    }
    assert all(name in native for name in names.values())
    for candidate in menu.snapshot["地图变化"]["路线候选"]:
        env.set_route_group(candidate["编号"])
        allowed = env.route_group_actions()
        assert allowed and all(action in menu.actions for action in allowed)
        for action in allowed:
            assert names[action["col"]] in candidate["表达式"]


def test_relic_reward_prompt_names_pending_relic_and_separates_owned():
    env = SpireEnv().reset(4)
    env.step(prepare_actions(env).actions[0])  # 选择涅奥的护符，尚未领取。
    menu = prepare_actions(env)
    assert menu.snapshot["遗物"][0]["名称"] == "燃烧之血"
    assert menu.snapshot["当前决策"]["选项"][0]["名称"] == "涅奥的护符"
    assert menu.labels[0] == "领取遗物【涅奥的护符】"
    assert menu.labels[1] == "跳过遗物【涅奥的护符】"
    payload = yaml.safe_load(menu.prompt().split("\n", 1)[1])
    assert "当前任务" not in payload
    assert payload["公开局面"]["当前决策"]["选项"][0]["名称"] == "涅奥的护符"
    assert payload["公开局面"]["遗物"][0]["名称"] == "燃烧之血"
    assert payload["公开局面"] == menu.snapshot
    assert "根据本次奖励名称和效果选择" in menu.payload()["本步规则"]
    assert "燃烧之血" not in menu.labels[0]
    assert "&id" not in menu.prompt() and "*id" not in menu.prompt()


def test_relic_reward_label_never_guesses_from_owned_items():
    snapshot = {"玩家": {"遗物": [{"名称": "燃烧之血"}]}, "当前决策": {"选项": []}}
    label = action_label({"action": "pick_relic_reward"}, snapshot)
    assert label.startswith("领取遗物【遗物】") and "燃烧之血" not in label
    assert "未核验" not in label


def test_auto_steps_are_copied_into_shared_snapshot_and_both_formats_match():
    env = SpireEnv().reset(0)
    history = [{"步": 2, "层数": 1, "说明": "前往 战(2,1)"}]
    menu = prepare_actions(env, auto_steps=history)
    assert yaml.safe_load(format_text(menu.snapshot)) == json.loads(
        format_json(menu.snapshot)
    )
    assert yaml.safe_load(menu.prompt().split("\n", 1)[1])["公开局面"] == menu.snapshot
    assert menu.snapshot["自动执行步骤"] == history
    assert menu.snapshot["自动执行步骤"] is not history
    assert menu.snapshot["自动执行步骤"][0] is not history[0]
    history[0]["说明"] = "已修改"
    history.append({"步": 3, "层数": 1, "说明": "后续"})
    assert menu.snapshot["自动执行步骤"] == [
        {"步": 2, "层数": 1, "说明": "前往 战(2,1)"}
    ]
    assert "自动执行步骤" not in prepare_actions(env).snapshot
    assert "自动执行步骤" not in prepare_actions(env, auto_steps=[]).snapshot


@pytest.mark.parametrize("count,in_combat", [(0, False), (2, False), (1, True)])
def test_auto_step_rejects_nonunique_menu_or_combat_without_execution(count, in_combat):
    calls = []
    env: Any = SimpleNamespace(in_combat=in_combat, floor=1, step=calls.append)
    menu = ActionMenu(
        "event",
        tuple({"action": "collect_treasure"} for _ in range(count)),
        {},
        tuple("打开宝箱" for _ in range(count)),
    )
    with pytest.raises(ValueError, match="恰好有一个合法动作"):
        execute_auto_step(env, menu, step=3)
    assert not calls


def test_auto_step_returns_post_action_floor_and_unchanged_label():
    calls = []
    env: Any = SimpleNamespace(in_combat=False, floor=4)

    def step(action):
        calls.append(action)
        env.floor = 5

    env.step = step
    action = {"action": "move", "col": 2}
    menu = ActionMenu("map_choice", (action,), {}, ("前往 战(2,5)（消耗1次飞鞋）",))
    assert execute_auto_step(env, menu, step=8) == {
        "步": 8,
        "层数": 5,
        "说明": menu.labels[0],
    }
    assert calls == [action]


@pytest.mark.parametrize("stable_order", [False, True])
@pytest.mark.parametrize("stable_map", [False, True])
def test_prepare_snapshot_matches_explicit_observation_and_payload_formats(stable_order, stable_map):
    env = SpireEnv().reset(23)
    menu = prepare_actions(env, stable_order=stable_order, stable_map=stable_map)
    assert menu.stable_order is stable_order
    expected = ObservationBuilder().observe(env, stable_order=stable_order, stable_map=stable_map)
    assert json.dumps(menu.snapshot, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)
    text_rules, text_body = menu.prompt().split("\n", 1)
    json_rules, json_body = menu.prompt(format="json").split("\n", 1)
    assert text_rules == json_rules == USER_INPUT_HEADER
    assert list(yaml.safe_load(text_body)) == list(json.loads(json_body)) == list(menu.payload())
    assert yaml.safe_load(text_body) == json.loads(json_body) == menu.payload()
    with pytest.raises(ValueError, match="输入格式"):
        menu.prompt(format="xml")


def test_page_rules_only_appear_on_the_matching_page():
    rules = []
    for phase, action in [
        ("map_choice", {"action": "move", "col": 0}),
        ("map_choice", {"action": "remove_deck_card", "idx": 0}),
        ("event", {"action": "event_choice", "idx": 0}),
        ("rest_site", {"action": "rest_option", "idx": 0}),
        ("shop", {"action": "leave_shop"}),
        ("card_reward", {"action": "pick_card_reward", "idx": 0}),
        ("card_reward", {"action": "pick_relic_reward"}),
        ("boss_relic", {"action": "pick_boss_relic", "idx": 0}),
        ("treasure", {"action": "collect_treasure"}),
        ("combat", {"action": "end_turn"}),
    ]:
        menu = ActionMenu(phase, (action,), {}, ("测试动作",), stable_order=True)
        rules.append(menu.rules())
        assert next(iter(menu.payload())) == "公开局面"
        assert list(menu.payload())[-1] == "合法动作"
    assert "路线组" in rules[0]
    assert rules[1:6] == [""] * 5
    assert "待领取奖励" in rules[6]
    assert rules[7:] == [""] * 3
    assert all("\n" not in value for value in rules)


def test_legacy_layout_keeps_only_relevant_relic_rules_without_duplicate_task():
    env = SpireEnv().reset(4)
    menu = prepare_actions(env, stable_order=False, stable_map=False)
    assert "也可输出" not in menu.rules() and "遗物奖励确认" not in menu.rules()
    env.step(menu.actions[0])
    menu = prepare_actions(env, stable_order=False, stable_map=False)
    assert list(menu.payload()) == ["公开局面", "本步规则", "合法动作"]
    assert "待领取奖励" in menu.rules()
    assert "角色" not in menu.snapshot and "名称" in menu.snapshot["玩家"]


def test_stable_prefix_reaches_deck_before_hp_gold_and_automatic_steps():
    env = finish_neow(SpireEnv().reset(23))
    assert env.rm is not None
    first = prepare_actions(env)
    env.rm.set_player(hp=31, gold=123)
    history = [{"步": 1, "层数": 1, "说明": "自动执行"}]
    second = prepare_actions(env, auto_steps=history)
    assert list(second.snapshot)[:8] == ["路线语法", "游戏版本", "角色", "进阶", "地图", "遗物", "牌组", "玩家"]
    assert list(second.snapshot).index("自动执行步骤") < list(second.snapshot).index("层数")
    assert list(second.snapshot).index("自动执行步骤") < list(second.snapshot).index("当前阶段")
    a = first.prompt().split("  玩家:", 1)[0]
    b = second.prompt().split("  玩家:", 1)[0]
    assert "牌组:" in a and a == b
    assert first.snapshot["玩家"]["生命"] != second.snapshot["玩家"]["生命"]
    assert first.snapshot["玩家"]["金币"] != second.snapshot["玩家"]["金币"]
    history[0]["说明"] = "修改调用方列表"
    assert second.snapshot["自动执行步骤"][0]["说明"] == "自动执行"


def test_invalid_route_preserves_prior_plan():
    env = finish_neow(SpireEnv().reset(0))
    menu = prepare_actions(env)
    resolve_decision(env, menu, Decision(route="候选1"))
    old_group = env.route_group
    with pytest.raises(ValueError, match="无法绑定"):
        resolve_decision(env, menu, Decision(route="不存在→首领"))
    assert env.route_group is old_group
    assert env.phase == "map_choice"
