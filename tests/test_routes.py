"""路线只使用公开图：真实连线剪枝、有限飞行、计划校验和显式演示计划。"""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from sim.descriptions import Descriptions
from sim.env import SpireEnv
from sim.routes import demo_route, route_view


class CurrentActOnly:
    def __init__(self, number=1):
        self.number = number
        self.reads = []

    def __getattr__(self, name):
        assert name == "act_index", f"不允许读取引擎接口：{name}"
        self.reads.append(name)
        return self.number


def coord(col, row):
    return {"col": col, "row": row}


def node(col, row, kind, children=(), *, visited=False, current=False):
    return {**coord(col, row), "type": kind, "children": [coord(*p) for p in children],
            "visited": visited, "current": current}


@pytest.fixture
def visible():
    return {"rows": [
        [node(3, 0, "Ancient", [(0, 1), (2, 1)], visited=True)],
        [node(0, 1, "Monster", [(0, 2)], visited=True, current=True),
         node(2, 1, "Monster", [(2, 2)])],
        [node(0, 2, "Unknown", [(1, 3)]), node(2, 2, "Shop", [(1, 3)]),
         node(4, 2, "Elite", [(4, 3)])],
        [node(1, 3, "RestSite", [(1, 4)]), node(4, 3, "Elite", [(1, 4)])],
    ], "boss": {**coord(1, 4), "id": "VANTOM_BOSS", "type": "Boss"},
       "second_boss": None, "current_coord": coord(0, 1)}


@pytest.fixture
def env():
    return SimpleNamespace(rm=CurrentActOnly(), route_plan=(), route_plan_act=None, flight_charges_left=0)


def positions(view):
    return {(n["position"]["column"], n["position"]["row"]) for n in view["reachable_nodes"]}


def set_plan(env, *path, act=1):
    env.route_plan, env.route_plan_act = tuple(path), act


def test_selected_branch_is_pruned_but_merge_and_meta_boss_remain(env, visible):
    set_plan(env, (0, 1), (0, 2), (1, 3), (1, 4))
    result = route_view(env, visible, Descriptions())
    assert positions(result) == {(0, 1), (0, 2), (1, 3), (1, 4)}
    assert result["planned_route"] == "先古(3,0)（涅奥）→战(0,1)（当前位置）→?(0,2)→火(1,3)→首领(1,4)（墨影幻灵）"
    assert result["reachable_nodes"][0]["type"] == "普通战斗"
    assert result["reachable_nodes"][0]["current"] is True
    assert result["reachable_nodes"][-1]["children"] == []
    assert "flight_charges_left" not in result
    assert env.rm.reads == ["act_index"]


def test_flight_keeps_all_higher_nodes_but_not_same_row_or_past(env, visible):
    env.flight_charges_left = 1
    result = route_view(env, visible, Descriptions())
    assert positions(result) == {(0, 1), (0, 2), (2, 2), (4, 2), (1, 3), (4, 3), (1, 4)}
    assert result["flight_charges_left"] == 1
    # 保留未来节点不等于伪造从当前位置飞向所有节点的边。
    current = result["reachable_nodes"][0]
    assert current["children"] == [{"column": 0, "row": 2}]
    env.flight_charges_left = 0
    assert positions(route_view(env, visible, Descriptions())) == {(0, 1), (0, 2), (1, 3), (1, 4)}


def test_flight_plan_uses_only_available_charges(env, visible):
    set_plan(env, (0, 1), (2, 2), (4, 3), (1, 4))  # 两次非连线，相邻行。
    env.flight_charges_left = 1
    assert "超过剩余飞鞋次数" in route_view(env, visible, Descriptions())["planned_route"]
    env.flight_charges_left = 2
    text = route_view(env, visible, Descriptions())["planned_route"]
    assert "需重新规划" not in text and "店(2,2)→精(4,3)→首领(1,4)" in text


def test_exhausted_flight_cannot_validate_off_path_move(env, visible):
    set_plan(env, (2, 2), (1, 3), (1, 4))
    assert "需重新规划" in route_view(env, visible, Descriptions())["planned_route"]
    env.flight_charges_left = 1
    assert "需重新规划" not in route_view(env, visible, Descriptions())["planned_route"]


@pytest.mark.parametrize("path", [((0, 1), (1, 3)), ((0, 1), (2, 1)), ((0, 1), (0, 2), (0, 1))])
def test_flight_never_allows_skipping_rows_lateral_or_reverse_moves(env, visible, path):
    env.flight_charges_left = 99
    set_plan(env, *path)
    text = route_view(env, visible, Descriptions())["planned_route"]
    assert "需重新规划" in text and "逐行前进" in text


def test_no_plan_is_not_replaced_by_an_automatic_route(env, visible, monkeypatch):
    monkeypatch.setattr("sim.routes.demo_route", lambda *_: pytest.fail("不能自动替玩家生成路线"))
    text = route_view(env, visible, Descriptions())["planned_route"]
    assert text == "先古(3,0)（涅奥）→战(0,1)（当前位置）→后续未规划"
    assert "墨影幻灵" not in text and "篝火" not in text


def test_partial_plan_preserves_unplanned_remainder(env, visible):
    set_plan(env, (0, 2))
    text = route_view(env, visible, Descriptions())["planned_route"]
    assert text.endswith("?(0,2)→后续未规划") and "首领" not in text


def test_deviation_is_reported_even_if_original_route_can_be_rejoined(env, visible):
    visible["current_coord"] = coord(2, 1)
    visible["rows"][1][0].update(visited=False, current=False)
    visible["rows"][1][1].update(visited=True, current=True)
    set_plan(env, (3, 0), (0, 1), (0, 2), (1, 3), (1, 4))
    result = route_view(env, visible, Descriptions())
    assert "已偏离原计划" in result["planned_route"]
    assert positions(result) == {(2, 1), (2, 2), (1, 3), (1, 4)}
    assert "首领(1,4)（墨影幻灵）" not in result["planned_route"]


def test_old_plan_is_trimmed_against_actual_visited_prefix(env, visible):
    set_plan(env, (3, 0), (0, 1), (0, 2), (1, 3), (1, 4))
    visible["current_coord"] = coord(0, 2)
    visible["rows"][1][0]["current"] = False
    visible["rows"][2][0].update(visited=True, current=True)
    text = route_view(env, visible, Descriptions())["planned_route"]
    assert text == "先古(3,0)（涅奥）→战(0,1)→?(0,2)（当前位置）→火(1,3)→首领(1,4)（墨影幻灵）"
    assert text.count("?(0,2)") == 1


def test_past_flights_do_not_consume_current_remaining_budget(env, visible):
    set_plan(env, (3, 0), (0, 1), (2, 2), (1, 3), (1, 4))
    visible["current_coord"] = coord(2, 2)
    visible["rows"][1][0]["current"] = False
    visible["rows"][2][1].update(visited=True, current=True)
    assert "需重新规划" not in route_view(env, visible, Descriptions())["planned_route"]


@pytest.mark.parametrize("act", [None, 2])
def test_cross_act_or_unregistered_plans_require_replanning(env, visible, act):
    set_plan(env, (0, 2), (1, 3), (1, 4), act=act)
    assert "计划不属于当前幕" in route_view(env, visible, Descriptions())["planned_route"]


def test_missing_or_malformed_plan_coordinates_are_not_printed(env, visible):
    env.route_plan, env.route_plan_act = (("SECRET", 2),), 1
    text = route_view(env, visible, Descriptions())["planned_route"]
    assert "需重新规划" in text and "SECRET" not in text


def test_before_start_all_nodes_are_kept_and_demo_plan_is_explicit(env, visible):
    visible["current_coord"] = None
    for row in visible["rows"]:
        for n in row:
            n.update(current=False, visited=False)
    unplanned = route_view(env, visible, Descriptions())
    assert len(unplanned["reachable_nodes"]) == 9
    assert unplanned["planned_route"] == "后续未规划"
    plan = demo_route(env, visible)
    assert plan == [(3, 0), (0, 1), (0, 2), (1, 3), (1, 4)]
    assert env.route_plan == ()
    set_plan(env, *plan)
    assert "需重新规划" not in route_view(env, visible, Descriptions())["planned_route"]


def test_before_start_plan_may_begin_with_first_selectable_row(env, visible):
    visible["current_coord"] = None
    for row in visible["rows"]:
        for n in row:
            n.update(current=False, visited=False)
    set_plan(env, (2, 1), (2, 2), (1, 3), (1, 4))
    assert "需重新规划" not in route_view(env, visible, Descriptions())["planned_route"]
    set_plan(env, (4, 2), (4, 3), (1, 4))
    assert "需重新规划" in route_view(env, visible, Descriptions())["planned_route"]


def test_double_boss_metadata_merges_rows_and_keeps_true_public_sequence(env, visible):
    second = node(1, 5, "Boss")
    visible["rows"].extend([[], [second]])
    visible["second_boss"] = {**coord(1, 5), "type": "Boss", "id": "TEST_SUBJECT_BOSS"}
    set_plan(env, (0, 2), (1, 3), (1, 4), (1, 5))
    result = route_view(env, visible, Descriptions())
    assert len([n for n in result["reachable_nodes"] if n["position"]["row"] == 5]) == 1
    first = next(n for n in result["reachable_nodes"] if n["position"]["row"] == 4)
    assert first["children"] == [{"column": 1, "row": 5}]
    assert (1, 5) in positions(result) and "需重新规划" not in result["planned_route"]
    assert demo_route(env, visible)[-2:] == [(1, 4), (1, 5)]


def test_readonly_and_localization_with_entity_renaming(env, visible):
    original_map, original_env = deepcopy(visible), (env.route_plan, env.route_plan_act, env.flight_charges_left)
    set_plan(env, (0, 2), (1, 3), (1, 4))
    state = (env.route_plan, env.route_plan_act, env.flight_charges_left)
    renderer = Descriptions(names={"NEOW": "甲先古", "VANTOM_BOSS": "乙首领"})
    text = route_view(env, visible, renderer)["planned_route"]
    assert "甲先古" in text and "乙首领" in text and "涅奥" not in text
    english = route_view(env, visible, Descriptions("eng"))
    assert "战(0,1) (current position)" in english["planned_route"] and "Vantom" in english["planned_route"]
    assert visible == original_map
    assert (env.route_plan, env.route_plan_act, env.flight_charges_left) == state
    assert original_env == ((), None, 0)


def test_unknown_boss_identity_does_not_print_raw_internal_id(env, visible):
    visible["boss"]["id"] = "SECRET_BOSS"
    set_plan(env, (0, 2), (1, 3), (1, 4))
    text = route_view(env, visible, Descriptions())["planned_route"]
    assert "身份未核验" in text and "SECRET_BOSS" not in text


def test_real_public_map_demo_route_and_double_boss():
    env = SpireEnv().reset(0, ascension=10)
    env.rm.debug_place_on_map(3, 3, 0, [], 0, 0)
    visible = env.visible_map()
    before, counters = deepcopy(visible), env.rm.rng_counters()
    plan = demo_route(env, visible)
    assert plan[-2:] == [(3, 14), (3, 15)]
    env.route_plan, env.route_plan_act = tuple(plan), 3
    assert env.flight_charges_left == 0
    result = route_view(env, visible, Descriptions())
    assert "需重新规划" not in result["planned_route"]
    assert result["planned_route"].count("首领(") == 2
    assert counters == env.rm.rng_counters() and before == visible


def test_empty_map_and_uninitialized_environment(env):
    result = route_view(env, {}, Descriptions())
    assert result["reachable_nodes"] == [] and "地图不可用" in result["planned_route"]
    assert demo_route(env, {}) == []
    env.rm = None
    with pytest.raises(RuntimeError, match="尚未 reset"):
        route_view(env, {}, Descriptions())


def test_current_boss_outside_rows_is_kept_with_its_second_boss(env, visible):
    visible["current_coord"] = coord(1, 4)
    visible["second_boss"] = {**coord(1, 5), "id": "TEST_SUBJECT_BOSS", "type": "Boss"}
    for row in visible["rows"]:
        for n in row:
            n["current"] = False
    set_plan(env, (1, 4), (1, 5))
    result = route_view(env, visible, Descriptions())
    assert positions(result) == {(1, 4), (1, 5)}
    assert result["reachable_nodes"][0]["current"] is True
    assert "首领(1,4)（墨影幻灵）（当前位置）" in result["planned_route"]
    assert "需重新规划" not in result["planned_route"]


def test_completed_plan_at_nonterminal_node_does_not_invent_continuation(env, visible):
    set_plan(env, (3, 0), (0, 1))
    text = route_view(env, visible, Descriptions())["planned_route"]
    assert text.endswith("战(0,1)（当前位置）→后续未规划")
    assert "墨影幻灵" not in text


def test_second_boss_history_uses_explicit_primary_visit_record(env, visible):
    visible["second_boss"] = {**coord(1, 5), "id": "TEST_SUBJECT_BOSS", "type": "Boss"}
    visible["boss"]["visited"] = True
    visible["current_coord"] = coord(1, 5)
    visited = {(3, 0), (0, 1), (0, 2), (1, 3)}
    for row in visible["rows"]:
        for n in row:
            n.update(visited=(n["col"], n["row"]) in visited, current=False)
    set_plan(env, (3, 0), (0, 1), (0, 2), (1, 3), (1, 4), (1, 5))
    result = route_view(env, visible, Descriptions())
    assert "需重新规划" not in result["planned_route"]
    assert result["planned_route"].count("首领(") == 2
    assert positions(result) == {(1, 5)}


@pytest.mark.parametrize("raw", [None, (1, 4), [1, 4], "SECRET"])
def test_malformed_boss_metadata_is_not_used_as_a_node(env, visible, raw):
    visible["boss"] = raw
    result = route_view(env, visible, Descriptions())
    assert (1, 4) not in positions(result)
    assert "SECRET" not in result["planned_route"]
