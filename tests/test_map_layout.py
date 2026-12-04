"""full 兼容旧输入；brief 仅在真实选路时提供完整图，其他页面只留公开概况。"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
import yaml

from sim.actions import Decision, prepare_actions, resolve_decision
from sim.env import SpireEnv
from sim.json_render import JsonRenderer
from sim.json_samples import finish_neow
from sim.map_forecast import forward_overview
from sim.map_view import public_map_from_env, public_map_snapshot
from sim.mapfmt import room_label
from sim.observation import ObservationBuilder
from sim.render import Renderer


def _page(page: str) -> SpireEnv:
    env = finish_neow(SpireEnv().reset(23))
    rm = env.rm
    assert rm is not None
    if page == "event":
        rm.debug_enter_event("AbyssalBaths")
    elif page == "rest_site":
        rm.debug_enter_rest_site()
    elif page == "shop":
        rm.debug_open_shop({"cards": [], "relics": [], "potions": [],
                            "removal_cost": 75, "removal_used": False})
    elif page == "card_reward":
        rm.debug_open_card_offer(["Bash", "Anger"])
    elif page == "boss_relic":
        rm.debug_open_boss_relic(["BurningBlood", "Anchor"])
    elif page == "selection":
        rm.debug_queue_deck_removals(1)
    elif page == "combat":
        env.step(env.legal_actions()[0])
        assert env.in_combat
    elif page != "map_choice":
        raise ValueError(page)
    return env


def _same_tree(actual, expected):
    """同时核对数值、精确类型与所有嵌套 dict 的顺序。"""
    assert type(actual) is type(expected)
    if isinstance(actual, dict):
        assert list(actual) == list(expected)
        for key in actual:
            _same_tree(actual[key], expected[key])
    elif isinstance(actual, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _same_tree(left, right)
    else:
        assert actual == expected


def _all_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _all_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_keys(item)


@pytest.mark.parametrize("stable_order", [False, True])
@pytest.mark.parametrize("stable_map", [False, True])
@pytest.mark.parametrize("page", ["event", "rest_site", "shop", "card_reward",
                                 "boss_relic", "selection", "combat"])
def test_brief_non_route_pages_keep_only_forecast_and_small_map_metadata(
    page, stable_order, stable_map, monkeypatch,
):
    env = _page(page)
    assert env.rm is not None
    if page == "selection":
        assert env.phase == "map_choice"
        assert all(a["action"] != "move" for a in env.legal_actions())
    before = copy.deepcopy((env.rm.full_map(), env.rm.rng_counters(),
                            env.route_plan, env.route_group))
    raw = public_map_snapshot(public_map_from_env(env, full=True))

    def forbidden(*args, **kwargs):
        pytest.fail("brief 非选路页面不应构建原生路线或候选")

    monkeypatch.setattr("sim.observation.map_presentation", forbidden)
    monkeypatch.setattr("sim.observation.route_view", forbidden)
    state = ObservationBuilder().observe(
        env, stable_order=stable_order, stable_map=stable_map, map_layout="brief",
    )
    assert state["前方概况"] == forward_overview(env)
    assert set(state["地图"]) == {"幕数", "地图名称", "本幕最终Boss"}
    assert state["地图"]["幕数"] == 1
    assert state["地图"]["地图名称"] and state["地图"]["本幕最终Boss"]
    assert not ({"路线语法", "原生路线", "路线候选", "当前计划路线", "可达路线",
                 "_route_aliases", "aliases"} & set(_all_keys(state)))
    if stable_order:
        assert list(state)[-1] == "地图"
        assert list(state).index("遗物") < list(state).index("玩家")
        if not env.in_combat:
            assert list(state).index("牌组") < list(state).index("玩家")
        assert list(state).index("玩家") < list(state).index("前方概况")
    assert (env.rm.full_map(), env.rm.rng_counters(), env.route_plan, env.route_group) == before
    assert public_map_snapshot(public_map_from_env(env, full=True)) == raw


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("stable_order", [False, True])
@pytest.mark.parametrize("stable_map", [False, True])
def test_brief_map_is_same_complete_map_candidates_and_aliases_as_full(
    lang, stable_order, stable_map,
):
    env = _page("map_choice")
    assert env.rm is not None
    # 已经过第一房，完整图与旧版当前位置剪枝图明确不同。
    env.rm.debug_place_on_map(act=1, col=3, row=3, visited=[(3, 3)],
                             act_floor=3, total_floor=3)
    full_builder, brief_builder = ObservationBuilder(lang), ObservationBuilder(lang)
    full = full_builder.observe(env, stable_order=stable_order, stable_map=True)
    brief = brief_builder.observe(env, stable_order=stable_order, stable_map=stable_map,
                                  map_layout="brief")
    key = "地图" if lang == "zhs" else "map"
    _same_tree(brief[key], full[key])
    if stable_order:
        changes = "地图变化" if lang == "zhs" else "map_changes"
        _same_tree(brief[changes], full[changes])
        trailing = ["路线语法", "地图", "地图变化"] if lang == "zhs" else [
            "route_syntax", "map", "map_changes",
        ]
        assert list(brief)[-3:] == trailing
    assert brief_builder._route_aliases == full_builder._route_aliases
    assert brief_builder._route_aliases
    assert not ({"_route_aliases", "aliases"} & set(_all_keys(brief)))
    overview = "前方概况" if lang == "zhs" else "forward_overview"
    assert overview not in brief
    assert brief == full  # 选路信息量相同，stable_order 只改变 root 顺序。


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("stable_order", [False, True])
@pytest.mark.parametrize("stable_map", [False, True])
@pytest.mark.parametrize("page", ["map_choice", "event", "combat"])
def test_brief_json_yaml_types_values_and_order_match(lang, stable_order, stable_map, page):
    env = _page(page)
    kwargs: dict[str, Any] = {"stable_order": stable_order, "stable_map": stable_map, "map_layout": "brief"}
    expected = ObservationBuilder(lang).observe(env, **kwargs)
    text, structured = Renderer(lang), JsonRenderer(lang)
    _same_tree(text.observe(env, **kwargs), expected)
    _same_tree(structured.observe(env, **kwargs), expected)
    _same_tree(yaml.safe_load(text.render(env, **kwargs)), expected)
    _same_tree(json.loads(structured.render(env, **kwargs)), expected)


@pytest.mark.parametrize("stable_order", [False, True])
@pytest.mark.parametrize("stable_map", [False, True])
@pytest.mark.parametrize("page", ["map_choice", "event", "combat"])
def test_full_defaults_and_core_legacy_flags_are_unchanged(page, stable_order, stable_map):
    env = _page(page)
    kwargs = {"stable_order": stable_order, "stable_map": stable_map}
    builder = ObservationBuilder()
    default = builder.observe(env, **kwargs)
    _same_tree(builder.observe(env, **kwargs, map_layout="full"), default)
    assert "前方概况" not in default
    if stable_order:
        assert list(default)[:6] == (["路线语法", "游戏版本", "角色", "进阶", "地图", "遗物"]
                                    if stable_map or not env.in_combat else
                                    ["游戏版本", "角色", "进阶", "地图", "遗物", "玩家"])
    else:
        assert "角色" not in default and "名称" in default["玩家"]
        assert list(default)[:4] == ["游戏版本", "当前阶段", "层数", "进阶"]
    assert ("原生路线" in default["地图"]) is (not env.in_combat or stable_map)
    # 动作菜单用于战略页面；战斗沿用 CombatTeacher，不扩展出牌标签。
    if not env.in_combat:
        full = prepare_actions(env, **kwargs)
        assert full.map_layout == "full"
        _same_tree(full.snapshot, default)
        if not stable_map:
            assert full._route_aliases is None


@pytest.mark.parametrize("stable_map", [False, True])
def test_brief_alias_execution_still_binds_complete_map_and_rejects_unreachable(stable_map):
    env = _page("map_choice")
    assert env.rm is not None
    env.rm.debug_place_on_map(act=1, col=3, row=3, visited=[(3, 3)],
                             act_floor=3, total_floor=3)
    graph = public_map_from_env(env)
    target = (2, 4)
    tail = []
    point = target
    while True:
        node = graph.nodes[point]
        tail.append(room_label(node.kind, point))
        if not node.children:
            break
        point = node.children[0]
    full = prepare_actions(env)
    brief = prepare_actions(env, stable_map=stable_map, map_layout="brief")
    assert brief.map_layout == "brief"
    assert brief._route_aliases == full._route_aliases
    assert brief._route_aliases is not None and brief._route_aliases[target] == "F"
    expression = "→".join(["F", *tail[1:]])
    expected = resolve_decision(env, full, Decision(route=expression))
    action = resolve_decision(env, brief, Decision(route=expression))
    assert action == expected == {"action": "move", "col": 2}
    assert "_route_aliases" not in brief.prompt() + brief.prompt(format="json") + repr(brief)
    old_group = copy.deepcopy(env.route_group)
    with pytest.raises(ValueError, match="无法绑定"):
        resolve_decision(env, brief, Decision(route="起点→首领"))
    assert env.route_group == old_group
    env.step(action)
    assert env.floor == 4


@pytest.mark.parametrize("stable_order", [False, True])
def test_brief_menu_history_and_json_yaml_payload_order(stable_order):
    env = _page("map_choice")
    history = [{"步": 1, "层数": 0, "说明": "先古选择"}]
    menu = prepare_actions(env, auto_steps=history, stable_order=stable_order,
                           stable_map=False, map_layout="brief")
    assert menu.snapshot["自动执行步骤"] == history
    assert menu.snapshot["自动执行步骤"] is not history
    if stable_order:
        assert list(menu.snapshot)[-3:] == ["路线语法", "地图", "地图变化"]
        assert menu.rules() == prepare_actions(env).rules()
    text_rules, text = menu.prompt().split("\n", 1)
    json_rules, structured = menu.prompt(format="json").split("\n", 1)
    assert text_rules == json_rules
    _same_tree(yaml.safe_load(text), menu.payload())
    _same_tree(json.loads(structured), menu.payload())


@pytest.mark.parametrize("layout", ["", "FULL", "Compact", "late", None, [], {}])
def test_invalid_map_layout_is_rejected_by_every_shared_entrypoint(layout):
    env = _page("event")
    for call in [prepare_actions, ObservationBuilder().observe, Renderer().observe,
                 Renderer().render, JsonRenderer().observe, JsonRenderer().render]:
        with pytest.raises(ValueError, match="map_layout"):
            call(env, map_layout=layout)
