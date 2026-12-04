"""紧凑协议的路线状态、合并锻造和只读概率回归。"""

import io
import json
import re
from dataclasses import replace

import pytest
import sts2_rs

import eval.run_game as runner
from eval.compact_conversation import reconstruct_compact
from eval.llm_client import ModelReply
from sim.actions import execute_action, parse_decision, plan_menu, prepare_actions
from sim.compact_route_variants import (
    candidate_numbers_for_path,
    expand_two_room,
    join_variant,
)
from sim.compact_routes import (
    BACK,
    FRONT,
    WHOLE,
    candidate_rows,
    candidate_segments,
    covered_paths,
    route_text,
    terminal_fires,
)
from sim.compact_view import (
    bind_plan_route,
    compact_reachable_map,
    fallback_plan_route,
    format_plan_route,
    rarity_probability_text,
    split_plan_line,
)
from sim.env import SpireEnv
from sim.json_samples import finish_neow
from sim.map_view import public_map_from_env
from sim.mapfmt import PublicMap, PublicNode
from strategic_prompt import COMPACT_ROOM_SYSTEM_PROMPT


@pytest.mark.parametrize("separator", ["→", " → ", " "])
def test_route_validation_and_flights(separator):
    nodes = {(3, 0): PublicNode((3, 0), "Ancient", ((0, 1), (1, 1))),
             (0, 1): PublicNode((0, 1), "Monster", ((0, 2),)),
             (1, 1): PublicNode((1, 1), "Unknown", ((1, 2),)),
             (0, 2): PublicNode((0, 2), "RestSite", ((3, 3),)),
             (1, 2): PublicNode((1, 2), "Elite", ((3, 3),)),
             (3, 3): PublicNode((3, 3), "Boss", ())}
    graph = PublicMap(nodes, (3, 0))
    moves = tuple({"action": "move", "col": col} for col in (0, 1))
    correct = separator.join(("先古(3,0)", "战(0,1)", "火(0,2)", "首领(3,3)"))
    plan = bind_plan_route(graph, 1, correct, moves)
    assert plan.next_steps[0].position == (0, 1)
    assert plan.reconcile(graph, 1)
    changed = replace(graph, nodes={**nodes, (0, 2): replace(nodes[(0, 2)], kind="Shop")})
    assert not plan.reconcile(changed, 1) and plan.status == "invalid"
    for bad, message in ((correct.replace("战(0,1)" + separator, ""), "跳格"),
                         (correct.replace("火(0,2)", "店(0,2)"), "房型"),
                         (correct.removesuffix(separator + "首领(3,3)"), "最终首领")):
        with pytest.raises(ValueError, match=message):
            bind_plan_route(graph, 1, bad, moves)
    flying = correct.replace("火(0,2)", "精(1,2)")
    with pytest.raises(ValueError, match="飞鞋不足"):
        bind_plan_route(graph, 1, flying, moves)
    with pytest.raises(ValueError, match="首步不在当前合法移动"):
        bind_plan_route(graph, 1, flying, moves[1:])
    plan = bind_plan_route(replace(graph, flight_charges_left=1), 1, flying, moves)
    plan.advance((0, 1), 1, 1)
    assert plan.next_steps[0].flight_cost == 1
    plan.advance((1, 2), 0, 1)
    plan.advance((3, 3), 0, 1)
    assert plan.status == "completed"


def test_compact_reachability_spends_finite_flight_budget():
    # 孤立的未来房间要连续飞两次才可达；默认保守图可包含它，紧凑地图不能显示它。
    nodes = {(0, 1): PublicNode((0, 1), "Monster", ()),
             (1, 2): PublicNode((1, 2), "RestSite", ((1, 3),)),
             (1, 3): PublicNode((1, 3), "Boss", ()),
             (5, 3): PublicNode((5, 3), "Shop", ())}
    graph = PublicMap(nodes, (0, 1), flight_charges_left=1)
    assert compact_reachable_map(graph).nodes.keys() == nodes.keys() - {(5, 3)}
    assert compact_reachable_map(replace(graph, flight_charges_left=2)).nodes.keys() == nodes.keys()


def test_compact_map_uses_current_reachable_nodes_after_formulation():
    env = finish_neow(SpireEnv().reset(0, mode="agent"))
    graph = public_map_from_env(env)
    route = fallback_plan_route(graph, env.legal_actions())
    plan = bind_plan_route(graph, 1, route, env.legal_actions())
    initial = prepare_actions(env, map_layout="compact", stable_map=False, full_plan_map=True).snapshot
    assert "地图范围" not in initial and "原生路线" not in initial
    assert set(initial["路线候选（本幕完整地图）"]) == {FRONT, BACK}

    env.step(env.legal_actions()[0])
    plan.advance(tuple(env.rm.map_coord()), env.flight_charges_left, 1)
    env.rm.debug_place_on_map(act=1, col=plan.current[0], row=1, visited=[plan.current], act_floor=1, total_floor=1)
    graph = public_map_from_env(env)
    menu = prepare_actions(env, map_layout="compact", route_plan=plan, stable_map=True)
    state = menu.snapshot
    assert "地图范围" not in state and "原生路线" not in state
    assert state["计划路线"] == format_plan_route(plan)
    assert set(state["路线候选（从当前位置可达）"]) == {FRONT, BACK}
    shown = set().union(*(expand_two_room(rows) for rows in menu.variant_paths.values()))
    assert {p for route in shown for p in route} == graph.nodes.keys()


def test_compact_candidates_keep_merge_coordinates_after_a_parent_is_pruned():
    env = finish_neow(SpireEnv().reset(23, mode="agent"))
    current, merge = (5, 3), (4, 8)
    env.rm.debug_place_on_map(act=1, col=5, row=3, visited=[current], act_floor=3, total_floor=3)
    full = public_map_from_env(env, full=True)
    reachable = public_map_from_env(env)
    assert sum(merge in node.children for node in full.nodes.values()) > 1
    assert sum(merge in node.children for node in reachable.nodes.values()) == 1
    menu = prepare_actions(env, map_layout="compact")
    rows = menu.snapshot["路线候选（从当前位置可达）"][FRONT]
    matching = [row["说明"] for route, row in zip(menu.variant_paths[FRONT], rows, strict=True)
                if any(merge in path[2:] for path in expand_two_room((route,)))]
    assert matching and all("?(4,8)" in text for text in matching)


def test_candidate_coordinates_use_full_act_ordinary_indegree():
    start, other = (0, 1), (3, 1)
    first, omitted = (0, 2), (2, 2)
    merge, single = (1, 3), (0, 4)
    next_room, fire, boss = (2, 4), (1, 5), (3, 6)
    nodes = {
        start: PublicNode(start, "Monster", (first,)),
        other: PublicNode(other, "Monster", (omitted,)),
        first: PublicNode(first, "Monster", (merge,)),
        omitted: PublicNode(omitted, "Unknown", (merge,)),
        merge: PublicNode(merge, "Unknown", (single, next_room)),
        single: PublicNode(single, "Monster", (fire,)),
        next_room: PublicNode(next_room, "Shop", (fire,)),
        fire: PublicNode(fire, "RestSite", (boss,)),
        boss: PublicNode(boss, "Boss", ()),
    }
    full = PublicMap(nodes, start)
    reachable = replace(full, nodes={p: node for p, node in nodes.items() if p not in {other, omitted}})
    route = {WHOLE: (tuple((p,) for p in (start, first, merge, single, fire, boss)),)}
    expected = "战(0,2)→?(1,3)→战→火→首领(3,6) | 火1 精0 店0 问1 怪2"
    for graph in (full, reachable):
        assert candidate_rows(graph, route, full_graph=full)[WHOLE][0]["说明"] == expected
    # 飞鞋解锁额外移动，但不增加普通入度；有飞鞋时末火照旧不抽象。
    with_flight = replace(full, flight_charges_left=1)
    text = candidate_rows(with_flight, route, full_graph=with_flight)[WHOLE][0]["说明"]
    assert text == expected.replace("→火→", "→火(1,5)→")


def test_candidate_only_adds_coordinates_to_distinguish_collisions():
    start, first, left, right, chest, fire, boss = (3, 0), (3, 1), (2, 2), (4, 2), (3, 3), (3, 4), (3, 5)
    graph = PublicMap({start: PublicNode(start, "Ancient", (first,)),
                       first: PublicNode(first, "Monster", (left, right)),
                       left: PublicNode(left, "Unknown", (chest,)), right: PublicNode(right, "Unknown", (chest,)),
                       chest: PublicNode(chest, "Treasure", (fire,)), fire: PublicNode(fire, "RestSite", (boss,)),
                       boss: PublicNode(boss, "Boss", ())}, start)
    segments = candidate_segments(graph, graph, frozenset({3}))
    rows = candidate_rows(graph, segments, full_graph=graph)
    assert [r["说明"] for r in rows[FRONT]] == [
        "战(3,1)→?(2,2)/?(4,2)→宝(3,3) | 火0 精0 店0 问1 怪1",
    ]
    assert [r["说明"] for r in rows[BACK]] == ["宝(3,3)→火→首领(3,5) | 火1 精0 店0 问0 怪0"]
    assert not terminal_fires(replace(graph, flight_charges_left=1))


def test_two_independent_diamonds_do_not_merge_two_room_detours():
    start, middle, end = (3, 0), (3, 2), (3, 4)
    left, right, left2, right2 = (2, 1), (4, 1), (2, 3), (4, 3)
    graph = PublicMap({start: PublicNode(start, "Ancient", (left, right)),
                       left: PublicNode(left, "Elite", (middle,)), right: PublicNode(right, "Monster", (middle,)),
                       middle: PublicNode(middle, "Monster", (left2, right2)),
                       left2: PublicNode(left2, "Monster", (end,)), right2: PublicNode(right2, "Elite", (end,)),
                       end: PublicNode(end, "Boss", ())}, start)
    segments = candidate_segments(graph, graph, frozenset({2, 4}))
    assert len(segments[WHOLE]) == 1 and len(covered_paths(segments, graph)) == 4
    row = candidate_rows(graph, segments, full_graph=graph)[WHOLE][0]["说明"]
    assert row == "精(2,1)/战(4,1)→战(3,2)→战/精→首领(3,4) | 火0 精0+第1岔1/0+第2岔0/1 店0 问0 怪1+第1岔0/1+第2岔1/0"

    # 两条路经过两房后才相汇，压成两个斜杠会造出实际不存在的路线。
    left2, right2, end = (2, 2), (4, 2), (3, 3)
    nodes = {p: graph.nodes[p] for p in (start, left, right)}
    nodes.update({left: replace(nodes[left], children=(left2,)), right: replace(nodes[right], children=(right2,)),
                  left2: PublicNode(left2, "Monster", (end,)), right2: PublicNode(right2, "Elite", (end,)),
                  end: PublicNode(end, "Boss", ())})
    graph = PublicMap(nodes, start)
    segments = candidate_segments(graph, graph, frozenset({2, 4}))
    assert len(segments[WHOLE]) == len(covered_paths(segments, graph)) == 2
    assert all("/" not in row["说明"] for row in candidate_rows(graph, segments, full_graph=graph)[WHOLE])


def test_chest_reservation_chooses_best_front_even_if_best_full_uses_another_chest():
    root, left, alt, right = (3, 0), (0, 1), (2, 1), (5, 1)
    chest1, chest2, fire1, fire2, combat, boss = (1, 2), (5, 2), (5, 3), (4, 4), (1, 3), (3, 5)
    tail = (1, 4)
    graph = PublicMap({root: PublicNode(root, "Ancient", (left, alt, right)),
                       left: PublicNode(left, "Monster", (chest1,)), alt: PublicNode(alt, "RestSite", (chest1,)),
                       right: PublicNode(right, "Monster", (chest2,)),
                       chest1: PublicNode(chest1, "Treasure", (combat,)), chest2: PublicNode(chest2, "Treasure", (fire1,)),
                       combat: PublicNode(combat, "Monster", (tail,)), tail: PublicNode(tail, "Monster", (boss,)),
                       fire1: PublicNode(fire1, "RestSite", (fire2,)), fire2: PublicNode(fire2, "RestSite", (boss,)),
                       boss: PublicNode(boss, "Boss", ())}, root)
    segments = candidate_segments(graph, graph, frozenset({0, 2, 5}))
    assert set(segments[FRONT][0][1]) == {alt, left}
    assert segments[FRONT][0][1][0] == alt  # 保留该箱火最多的分支，另一分支排在后面。
    assert {r[0][0] for r in segments[BACK]} == {chest1, chest2}
    filtered = candidate_segments(graph, graph, frozenset({5}))
    assert {r[-1][0] for r in filtered[FRONT]} == {r[0][0] for r in filtered[BACK]} == {chest2}


def test_candidate_segments_share_front_and_join_only_same_chest():
    env = finish_neow(SpireEnv().reset(1, mode="agent"))
    graph = public_map_from_env(env)
    menu = plan_menu(prepare_actions(env, map_layout="compact", full_plan_map=True), "制定本幕计划路线", None)
    segments = menu.variant_paths
    pairs = [{FRONT: i, BACK: j} for i, front in enumerate(segments[FRONT], 1)
             for j, back in enumerate(segments[BACK], 1) if front[-1] == back[0]]
    paths = {p for pair in pairs for p in expand_two_room((join_variant(segments, pair),))}
    assert len(paths) > 20
    assert {p[-1][0][0] for p in segments[FRONT]} == {p[0][0][0] for p in segments[BACK]} == {
        p for p, n in graph.nodes.items() if n.kind == "Treasure"
    }
    assert len(segments[FRONT]) == len(set(segments[FRONT]))
    rows = menu.snapshot["路线候选（本幕完整地图）"]
    for block in rows.values():
        assert len({r["说明"].split(" | ")[0] for r in block}) == len(block)
        assert all(re.fullmatch(r"(?:[火精店问怪]\d+(?:–\d+)? ?){5}", r["说明"].split(" | ")[1]) for r in block)
    decision = parse_decision(json.dumps({"动作": 1, **pairs[0]}), menu)
    assert decision.segments == pairs[0]
    path = join_variant(segments, pairs[0])
    bad = next({FRONT: 1, BACK: j} for j, back in enumerate(segments[BACK], 1) if back[0] != segments[FRONT][0][-1])
    with pytest.raises(ValueError, match="接口坐标不匹配"):
        join_variant(segments, bad)
    with pytest.raises(ValueError, match="不在本次列表"):
        join_variant(segments, {FRONT: 999, BACK: 1})
    with pytest.raises(ValueError, match="未支持"):
        parse_decision('{"动作":1,"前半程":1,"后半程":1,"计划路线":"先古"}', menu)
    node = next(iter(expand_two_room((path,))))[-4]
    env.rm.debug_place_on_map(act=1, col=node[0], row=node[1], visited=[node], act_floor=node[1], total_floor=node[1])
    assert prepare_actions(env, map_layout="compact").variant_paths.keys() == {BACK}
    assert candidate_segments(graph, replace(graph, nodes={p: replace(n, kind="Monster") if n.kind == "Treasure" else n
                                                           for p, n in graph.nodes.items()}),
                              frozenset(a["col"] for a in menu.plan_moves)).keys() == {WHOLE}


@pytest.mark.parametrize("scenario", ["单步", "确认", "改写", "候选改写", "失效"])
def test_loop_runs_route_protocol(monkeypatch, scenario):
    env = finish_neow(SpireEnv().reset(0 if scenario == "单步" else 23, mode="agent"))

    class SkipFirstFight:
        def __init__(self, **kwargs):
            pass

        def step(self, env):
            col, row = env.rm.map_coord()
            assert row == 1
            env.rm.debug_place_on_map(act=1, col=col, row=row, visited=[(col, row)], act_floor=1, total_floor=1)
            if scenario == "失效":
                env.rm.force_add_relic("WINGED_BOOTS")
            return {}

    monkeypatch.setattr(runner, "CombatTeacher", SkipFirstFight)
    calls = []
    expected = []

    def call(messages):
        assert messages[0]["content"] == COMPACT_ROOM_SYSTEM_PROMPT
        user = messages[-1]["content"]
        state = reconstruct_compact(messages)["公开局面"]
        title = state["当前决策"]["标题"]
        calls.append(title)
        assert "前方概况" not in state and "路线语法" not in user
        assert "原生路线" not in state
        scope = "本幕完整地图" if title == "制定本幕计划路线" else "从当前位置可达"
        assert f"路线候选（{scope}）" in state
        if title == "岔路口":
            options = state["当前决策"]["选项"]
            assert options[0]["说明"].startswith("按计划走") and options[1]["说明"] == "改写计划"
            if scenario == "确认":
                parts = split_plan_line(state["计划路线"], state["当前房间"])
                assert parts is not None
                _, upcoming = parts
                expected[:] = [int(upcoming.split("→")[1].split("(")[1].split(",")[0])]
                return ModelReply('{"动作":1}')
            if scenario == "候选改写":
                paths = prepare_actions(env, map_layout="compact").variant_paths
                front = paths[FRONT][0]
                back = next(i for i, path in enumerate(paths[BACK], 1) if path[0] == front[-1])
                column = front[1][0][0][0]
                expected[:] = [column]
                return ModelReply(json.dumps({"动作": 2, FRONT: 1, BACK: back, "首步列": column}))
            if len(calls) == 2:
                return ModelReply('{"动作":2,"计划路线":"先古(3,0) 战(0,2)"}')
            assert user.startswith("上次输出不合法：")
            number = 2
            moves = env.legal_actions()[-1:]
        else:
            number = 1
            moves = prepare_actions(env, map_layout="compact").actions
        route = fallback_plan_route(replace(public_map_from_env(env), flight_charges_left=0), moves)
        index = 2 if title == "制定本幕计划路线" else 1
        expected[:] = [int(route.split()[index].split("(")[1].split(",")[0])]
        paths = prepare_actions(env, map_layout="compact").variant_paths
        numbers = candidate_numbers_for_path(paths, route)
        assert numbers is not None
        return ModelReply(json.dumps({"动作": number, **numbers}, ensure_ascii=False))

    stream = io.StringIO()
    result = runner.run_game(env, call, stream, max_steps=3, sims=1, boss_sims=1,
                             map_layout="compact", token_count=lambda _: 1, auto_single_action=False)
    logs = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert result["status"] == "max_steps", logs[-2:]
    names = [r["类型"] for r in logs]
    assert "制定本幕计划路线" in names
    if scenario == "失效":
        assert calls == ["制定本幕计划路线", "重新制定计划路线"]
        assert "计划失效" in names and "重新制定计划路线" in names
        assert env.rm.map_coord() == (expected[0], 2)
    else:
        assert env.rm.map_coord() == (expected[0], 2)
        event = {"单步": "自动执行", "确认": "确认计划路线", "改写": "改写计划路线", "候选改写": "改写计划路线"}[scenario]
        assert event in names
        if scenario == "候选改写":
            assert next(row for row in logs if row["类型"] == event)[FRONT] == 1
        assert len(calls) == {"单步": 1, "确认": 2, "改写": 3, "候选改写": 2}[scenario]
        assert result["invalid_outputs"] == int(scenario == "改写")


@pytest.mark.parametrize("at_fork", [False, True])
def test_selected_diamond_defers_or_explicitly_selects_current_branch(monkeypatch, at_fork):
    env = finish_neow(SpireEnv().reset(1, mode="agent"))
    rm = env.rm
    row = 13 if at_fork else 12
    rm.debug_place_on_map(act=1, col=0, row=row, visited=[(0, row)], act_floor=row, total_floor=row)
    calls = []

    class FinishBattle:
        def __init__(self, **kwargs):
            pass

        def step(self, env):
            coordinate = tuple(rm.map_coord())
            assert coordinate == (0, 13)
            rm.debug_place_on_map(act=1, col=0, row=13, visited=[coordinate], act_floor=13, total_floor=13)
            return {}

    monkeypatch.setattr(runner, "CombatTeacher", FinishBattle)

    def call(messages):
        user = messages[-1]["content"]
        state = reconstruct_compact(messages)["公开局面"]
        title = state["当前决策"]["标题"]
        calls.append(title)
        if title == "岔路口":
            assert "战(0,13)→精(0,14)/战(1,14)→火→首领(3,16)" in state["计划路线"]
            options = state["当前决策"]["选项"]
            assert [r["说明"] for r in options] == [
                "按计划走：前往 精(0,14)", "按计划走：前往 战(1,14)", "改写计划",
            ]
            return ModelReply('{"动作":2}')
        pair = {"动作": 1, BACK: 1}
        if at_fork and len(calls) == 2:
            assert "请填写首步列" in user
            pair["首步列"] = 1
        return ModelReply(json.dumps(pair, ensure_ascii=False))

    stream = io.StringIO()
    result = runner.run_game(env, call, stream, max_steps=1 if at_fork else 3, sims=1, boss_sims=1,
                             map_layout="compact", token_count=lambda _: 1)
    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert result["status"] == "max_steps", records[-2:]
    assert tuple(rm.map_coord()) == (1, 14)
    assert calls == ["制定本幕计划路线", "制定本幕计划路线" if at_fork else "岔路口"]
    assert result["invalid_outputs"] == int(at_fork)
    assert any(r["类型"] == "确认计划路线" for r in records) != at_fork
    graph = public_map_from_env(env)
    # 自写计划仍拒绝斜杠。
    with pytest.raises(ValueError, match="自写"):
        bind_plan_route(graph, 1, "战(1,14) 火/火 首领", env.legal_actions())


@pytest.mark.parametrize("act", [1, 2, 3])
def test_terminal_fire_abstraction_resolves_and_executes_real_rooms(act):
    env = SpireEnv().reset(1, mode="agent")
    rm = env.rm
    # 仅用夹具摆到末火前；进火、离开篝火、进首领均执行真实合法动作。
    rm.debug_place_on_map(act=act, col=3, row=0, visited=[], act_floor=0, total_floor=0)
    full = public_map_from_env(env, full=True)
    fires = terminal_fires(full)
    assert fires
    previous = next(p for p, node in full.nodes.items() if set(node.children) & fires)
    rm.debug_place_on_map(act=act, col=previous[0], row=previous[1], visited=[previous],
                          act_floor=previous[1], total_floor=previous[1])
    graph = public_map_from_env(env)
    moves = env.legal_actions()
    room = route_text(graph, (previous,))
    plan = bind_plan_route(graph, act, f"{room} 火 首领", moves)
    fire = plan.next_steps[0].position
    assert graph.nodes[previous].children == (fire,) and fire in fires
    state = prepare_actions(env, map_layout="compact", route_plan=plan).snapshot
    assert "原生路线" not in state
    assert state["路线候选（从当前位置可达）"][BACK][0]["说明"].startswith("火→首领(")
    assert len(moves) == 1
    env.step(moves[0])
    assert tuple(rm.map_coord()) == fire and env.phase == "rest_site"
    plan.advance(fire, 0, act)
    rest = next(a for a in env.legal_actions() if a["action"] == "rest_option"
                and rm.rest_site_options()[a["idx"]][0] == "HEAL")
    env.step(rest)
    assert len(env.legal_actions()) == 1
    env.step(env.legal_actions()[0])
    plan.advance(tuple(rm.map_coord()), 0, act)
    assert plan.status == "completed" and env.in_combat


@pytest.mark.parametrize("single", [False, True])
def test_every_merged_campfire_action_executes(single):
    env = finish_neow(SpireEnv().reset(23, mode="agent"))
    rm = env.rm
    rm.debug_set_master_deck(["Bash"] if single else ["Bash", "StrikeIronclad", "StrikeIronclad"])
    rm.force_add_relic("SHOVEL")
    rm.set_player(hp=30)
    rm.debug_enter_rest_site()
    before = rm.master_deck_detailed()
    menu = prepare_actions(env, map_layout="compact")
    assert rm.master_deck_detailed() == before and rm.current_hp == 30
    rows = menu.snapshot["当前决策"]["选项"]
    assert len(rows) == (3 if single else 4)
    if not single:
        assert any("2张中的1张" in row["说明"] for row in rows)
    for row in rows:
        probe = env.clone()
        execute_action(probe, menu.actions[row["动作"] - 1])
        assert not any(action["action"] == "smith_card" for action in probe.legal_actions())
        text = row["说明"]
        if text.startswith("锻造："):
            changes = [x for x, y in zip(probe.rm.master_deck_detailed(), before, strict=True) if x != y]
            assert changes == [("Bash" if "痛击" in text else "StrikeIronclad", True)]
        elif text.startswith("休息"):
            assert probe.rm.current_hp > 30
        else:
            assert text.startswith("挖掘") and probe.rm.relics() != rm.relics()


@pytest.mark.parametrize(("ascension", "offsets", "texts"), [
    (0, (-0.05, -0.02, 0.01), ("战0%|精5%|店4%", "战1%|精8%|店7%", "战4%|精11%|店10%")),
    (7, (-0.05, -0.035, -0.02), ("战0%|精0%|店0%", "战0%|精2%|店1%", "战0%|精3%|店3%")),
])
@pytest.mark.parametrize("choices", [False, True])
def test_rarity_advances_for_generated_cards_not_shop(ascension, offsets, texts, choices):
    env = finish_neow(SpireEnv().reset(0, ascension=ascension, mode="agent", player_choices=choices))

    def offered_card_count():
        if choices:
            return sum(len(row["cards"]) for row in env.rm.reward_menu() if row["kind"] == "cards")
        return len(env.rm.card_reward_option_ids())
    rm = env.rm
    assert rm.card_rarity_offset == pytest.approx(offsets[0])
    assert prepare_actions(env, map_layout="compact").snapshot["稀有牌概率"] == texts[0]
    with pytest.raises(AttributeError):
        rm.card_rarity_offset = 0
    env.step(env.legal_actions()[0])
    raw = sts2_rs.state_to_dict(env.combat_state())
    raw["encounter"][0]["hp"] = 1
    fight = sts2_rs.state_from_dict(raw)
    for offset, text in zip(offsets[1:], texts[1:], strict=True):
        rm.debug_enter_combat(fight, "monster")
        env.step(next(a for a in env.legal_actions() if a.get("target_index") is not None))
        assert offered_card_count() == 3
        assert rm.card_rarity_offset == pytest.approx(offset)
        assert prepare_actions(env, map_layout="compact").snapshot["稀有牌概率"] == text
        if choices:
            env.step({"action": "leave_rewards"})
    shop = env.clone()
    shop.rm.dump_shop()
    assert shop.rm.card_rarity_offset == rm.card_rarity_offset
    # 真实首领奖励跨进度重置，每张固定稀有。
    boss = rm.full_map()["boss"]
    pos = (boss["col"], boss["row"])
    rm.debug_place_on_map(act=1, col=pos[0], row=pos[1], visited=[pos], act_floor=pos[1], total_floor=pos[1])
    rm.debug_enter_combat(fight, "boss")
    env.step(next(a for a in env.legal_actions() if a.get("target_index") is not None))
    assert offered_card_count() == 3
    assert rm.card_rarity_offset == pytest.approx(-0.05)
    assert prepare_actions(env, map_layout="compact").snapshot["稀有牌概率"] == texts[0]
    assert rarity_probability_text(0.4, 0) == "战43%|精50%|店49%"
    assert rarity_probability_text(0.4, 7) == "战41%|精45%|店45%"
