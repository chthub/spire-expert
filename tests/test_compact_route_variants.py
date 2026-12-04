"""可选分段、两房配对与真实行动回归。"""

import io
import json
from dataclasses import replace
from itertools import product

import pytest

from eval.llm_client import ModelReply
from eval.run_game import model_step
from sim.actions import parse_decision, plan_menu, prepare_actions
from sim.compact_route_variants import (
    complete_candidates,
    expand_two_room,
    join_variant,
)
from sim.compact_view import format_plan_route
from sim.env import SpireEnv
from sim.json_samples import finish_neow
from sim.map_view import public_map_from_env
from sim.mapfmt import PublicMap, PublicNode


def test_three_segments_validate_every_interface_and_keep_default_menu():
    env = finish_neow(SpireEnv().reset(1, mode="agent"))
    menu = plan_menu(prepare_actions(env, map_layout="compact", full_plan_map=True), "制定本幕计划路线", None)
    original = menu.prompt()
    experimental = plan_menu(prepare_actions(env, map_layout="compact", full_plan_map=True,
                                              compact_cut="min-width", compact_two_room=False), "制定本幕计划路线", None)
    parts = experimental.variant_paths
    assert list(parts) == ["起步段", "宝箱前中段", "后半程"]
    assert "原生路线" not in experimental.snapshot and menu.prompt() == original
    assert experimental.actions == menu.actions and experimental.plan_moves == menu.plan_moves
    accepted = rejected = 0
    for numbers in product(*(range(1, len(rows) + 1) for rows in parts.values())):
        choice = dict(zip(parts, numbers, strict=True))
        record = parse_decision(json.dumps({"动作": 1, **choice}), experimental)
        assert record.segments == choice
        left, middle, right = (rows[index - 1] for rows, index in zip(parts.values(), numbers, strict=True))
        if left[-1] != middle[0] or middle[-1] != right[0]:
            with pytest.raises(ValueError, match="接口坐标不匹配"):
                join_variant(parts, choice)
            rejected += 1
        else:
            joined = join_variant(parts, choice)
            assert len(joined) == len(left) + len(middle) + len(right) - 2
            accepted += 1
    assert accepted and rejected
    with pytest.raises(ValueError, match="全部路段"):
        join_variant(parts, {"起步段": 1})
    four = plan_menu(prepare_actions(env, map_layout="compact", compact_cut="both-min-widths"), "制定本幕计划路线", None)
    assert list(four.variant_paths) == ["起步段", "宝箱前中段", "宝箱后中段", "收尾段"]
    assert '"收尾段":N' in four.rules() and menu.prompt() == original
    env.rm.force_add_relic("WingedBoots")
    boots = plan_menu(prepare_actions(env, map_layout="compact", compact_cut="min-width"), "制定本幕计划路线", None)
    assert boots.variant_paths == parts and "原生路线" not in boots.snapshot
    with pytest.raises(ValueError, match="未支持"):
        parse_decision('{"动作":1,"计划路线":"路线"}', boots)


@pytest.mark.parametrize("problem", ["无当前位置", "无宝箱", "无首步", "无首领", "提前终点"])
def test_candidate_generation_without_regular_map(problem):
    start, chest, first, second = (3, 0), (3, 1), (3, 2), (3, 3)
    nodes = {p: PublicNode(p, kind, (q,) if q is not None else ()) for p, kind, q in (
        (start, "Ancient", chest), (chest, "Treasure", first), (first, "Boss", second), (second, "Boss", None),
    )}
    full = PublicMap(nodes, start)
    graph, columns = full, frozenset({3})
    assert complete_candidates(graph, full, columns, cut="two", two_room=True)
    if problem == "无当前位置":
        graph = replace(graph, current=None)
    elif problem == "无宝箱":
        graph = full = replace(full, nodes={**nodes, chest: replace(nodes[chest], kind="Monster")})
    elif problem == "无首步":
        columns = frozenset()
    elif problem == "无首领":
        graph = full = replace(full, nodes={**nodes, first: replace(nodes[first], kind="Monster"),
                                           second: replace(nodes[second], kind="RestSite")})
    else:
        graph = replace(graph, nodes={p: replace(n, children=()) if p == first else n
                                      for p, n in nodes.items() if p != second})
    result = complete_candidates(graph, full, columns, cut="two", two_room=True)
    assert set(result) == ({"全程"} if problem == "无宝箱" else set())


def test_two_room_choices_stay_paired_and_walk_to_real_boss():
    env = finish_neow(SpireEnv().reset(98, "Ironclad", 10, mode="agent"))
    rm = env.rm

    def park(col, row):
        # 跳过前序战斗与事件结算；所有测试中的移动均走引擎合法动作。
        rm.debug_place_on_map(act=1, col=col, row=row, visited=[(col, row)], act_floor=row, total_floor=row)

    park(3, 12)
    menu = plan_menu(prepare_actions(env, map_layout="compact"), "制定本幕计划路线", None)
    text = menu.snapshot["路线候选（从当前位置可达）"]["后半程"][0]["说明"]
    assert text == "?(3,13)→战/精/?→火→首领(3,16) | 火1 精0–1 店0 问1–2 怪0–1"
    with pytest.raises(ValueError, match="未支持"):
        parse_decision('{"动作":1,"计划路线":"路线"}', menu)
    with pytest.raises(ValueError, match="未支持"):
        parse_decision('{"动作":1,"前半程":1,"后半程":1}', menu)
    with pytest.raises(ValueError, match="全部路段"):
        parse_decision('{"动作":1}', menu)
    path = join_variant(menu.variant_paths, {"后半程": 1})
    expected = {((3, 12), (3, 13), (2, 14), (2, 15), (3, 16)),
                ((3, 12), (3, 13), (3, 14), (3, 15), (3, 16)),
                ((3, 12), (3, 13), (4, 14), (5, 15), (3, 16))}
    assert expand_two_room((path,)) == expected
    plans = []
    model_step(env, menu, lambda _: ModelReply('{"动作":1,"后半程":1}'), io.StringIO(),
               step=1, request_budget=1, on_plan=plans.append)
    assert tuple(rm.map_coord()) == (3, 13)
    plan = plans[0]
    plan.advance((3, 13), env.flight_charges_left, 1)
    assert "?(3,13)→战(2,14)/精(3,14)/?(4,14)→火→首领(3,16)" in format_plan_route(plan)
    park(3, 13)
    assert plan.reconcile(public_map_from_env(env), 1)
    fork = plan_menu(prepare_actions(env, map_layout="compact", route_plan=plan), "岔路口", plan)
    assert {a["col"] for a in fork.actions if a["action"] == "move"} == {2, 3, 4}
    model_step(env, fork, lambda _: ModelReply('{"动作":1}'), io.StringIO(), step=2, request_budget=1,
               on_plan=plans.append)
    assert tuple(rm.map_coord()) == (2, 14)
    plan.advance((2, 14), env.flight_charges_left, 1)
    assert [step.position for step in plan.next_steps] == [(2, 15)]
    park(2, 14)
    assert plan.reconcile(public_map_from_env(env), 1)
    assert [a for a in env.legal_actions() if a["action"] == "move"] == [{"action": "move", "col": 2}]
    env.step(env.legal_actions()[0])
    assert tuple(rm.map_coord()) == (2, 15)
    plan.advance((2, 15), env.flight_charges_left, 1)
    rest = next(a for a in env.legal_actions() if a["action"] == "rest_option"
                and rm.rest_site_options()[a["idx"]][0] == "HEAL")
    env.step(rest)
    assert [a for a in env.legal_actions() if a["action"] == "move"] == [{"action": "move", "col": 3}]
    env.step(env.legal_actions()[0])
    assert tuple(rm.map_coord()) == (3, 16) and env.in_combat
    plan.advance((3, 16), env.flight_charges_left, 1)
    assert plan.status == "completed"
