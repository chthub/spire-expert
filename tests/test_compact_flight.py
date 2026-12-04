"""羽翼之靴的普通页、展开页与真实移动。"""

import io
import json
import re
from dataclasses import replace

import pytest

import eval.run_game as runner
from eval.compact_conversation import reconstruct_compact
from eval.llm_client import ModelCallError, ModelReply
from sim.actions import FLIGHT_TASK, OPEN_FLIGHT_LABEL, prepare_actions
from sim.compact_route_variants import (
    candidate_graph,
    candidate_numbers_for_path,
    expand_two_room,
    move_targets,
)
from sim.compact_view import (
    FLIGHT_CANDIDATES,
    fallback_plan_route,
    parse_compact_text,
    split_plan_line,
)
from sim.env import SpireEnv
from sim.json_samples import finish_neow
from sim.map_view import public_map_from_env
from sim.mapfmt import room_label


def opening():
    env = SpireEnv().reset(32, "Ironclad", mode="agent", player_choices=False)
    menu = prepare_actions(env, map_layout="compact")
    choice = next(a for a, label in zip(menu.actions, menu.labels, strict=True) if "羽翼之靴" in label)
    env.step(choice)
    return finish_neow(env)


def park(env, p):
    env.rm.debug_place_on_map(act=1, col=p[0], row=p[1], visited=[p], act_floor=p[1], total_floor=p[1])


def plan_reply(env, col, *, fly=False, number=1):
    menu = prepare_actions(env, map_layout="compact", compact_flight_page=fly)
    full = public_map_from_env(env, full=True)
    p = (col, full.current[1] + 1)
    route = fallback_plan_route(candidate_graph(full, (p,)), [{"action": "move", "col": col}])
    numbers = candidate_numbers_for_path(menu.variant_paths, route)
    assert numbers is not None
    return ModelReply(json.dumps({"动作": number, **numbers}))


def test_flight_spend_three_then_resume_auto(monkeypatch):
    env = opening()
    normal_step = env.step
    moved = []
    plans = []
    original = runner.model_step

    def observe_plan(env, menu, *args, **kwargs):
        callback = kwargs.get("on_plan")
        if menu.flight_page:
            assert parse_compact_text(menu.prompt().split("\n", 1)[1]) == json.loads(menu.prompt(format="json").split("\n", 1)[1])
        if callback:
            def remember(plan):
                plans.append((plan, plan.next_steps[0].flight_cost))
                callback(plan)
            kwargs["on_plan"] = remember
        return original(env, menu, *args, **kwargs)

    def skip_room(action):
        result = normal_step(action)
        if action["action"] == "move":
            p = tuple(env.rm.map_coord())
            moved.append((p, env.flight_charges_left))
            park(env, p)
        return result

    monkeypatch.setattr(env, "step", skip_room)
    monkeypatch.setattr(runner, "model_step", observe_plan)
    pages = []
    flights = iter((2, 0, 2))

    def call(messages):
        user = messages[-1]["content"]
        payload = parse_compact_text(user.split("本步输入：\n", 1)[1])
        state = reconstruct_compact(messages)["公开局面"]
        page = state["当前决策"]
        title = page["标题"]
        pages.append(title)
        assert "原生路线" not in state and "地图范围" not in state
        if title == "制定本幕计划路线":
            assert env.rm.map_coord() is None
            assert len(page["选项"]) == 1 and env.flight_charges_left == 3
            return plan_reply(env, 0)
        full = public_map_from_env(env, full=True)
        route = state["计划路线"]
        assert "|" not in route
        parts = split_plan_line(route, state["当前房间"])
        assert parts is not None
        walked, remaining = parts
        assert [tuple(map(int, xy)) for xy in re.findall(r"\((\d+),(\d+)\)", walked)] == [p for p, _ in moved[:-1]]
        assert "飞" not in walked and remaining.startswith(room_label(full.nodes[full.current].kind, full.current))
        actual = {a["col"] for a in env.legal_actions()}
        ordinary, allowed = move_targets(full, frozenset(actual), can_fly=True)
        if FLIGHT_CANDIDATES in state:
            menu = prepare_actions(env, map_layout="compact", compact_flight_page=True)
            first = next(iter(menu.variant_paths.values()))
            assert {path[1] for path in expand_two_room(first)} == set(allowed)
            assert {p[0] for p in allowed} == actual - {p[0] for p in ordinary}
            assert set(payload["局面更新"]) == {FLIGHT_CANDIDATES, "当前决策"}
            assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
            n = env.flight_charges_left
            assert page["选项"][-1]["说明"] == f"飞行并改写计划（飞鞋 {n}→{n - 1}）"
            return plan_reply(env, next(flights), fly=True, number=page["选项"][-1]["动作"])
        assert FLIGHT_CANDIDATES not in state
        menu = prepare_actions(env, map_layout="compact")
        assert {path[1] for path in expand_two_room(next(iter(menu.variant_paths.values())))} == set(ordinary)
        expected = 2 if len(ordinary) == 1 else 3
        assert page["选项"][0]["说明"].startswith("按计划走")
        if expected == 3:
            assert page["选项"][1]["说明"] == "改写计划"
        assert page["选项"][-1] == {"动作": expected, "说明": OPEN_FLIGHT_LABEL}
        return ModelReply(json.dumps({"动作": expected}))

    stream = io.StringIO()
    result = runner.run_game(env, call, stream, max_steps=5, sims=1, boss_sims=1,
                             map_layout="compact", token_count=lambda _: 1)
    logs = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert result["status"] == "max_steps" and not result["invalid_outputs"], logs[-2:]
    assert len(pages) == 7 and pages[1:4] == ["按计划走", FLIGHT_TASK, "按计划走"]
    assert moved == [((0, 1), 3), ((2, 2), 2), ((0, 3), 1), ((2, 4), 0), ((2, 5), 0)]
    assert [cost for _, cost in plans] == [0, 1, 1, 1]
    assert plans[-1][0].current == (2, 5) and plans[-1][0].flights_left == 0
    assert all(p.status == "active" for p, _ in plans)
    assert [r["类型"] for r in logs].count("展开飞鞋候选") == 3
    assert [r["类型"] for r in logs].count("战略执行") == 4
    assert [r["类型"] for r in logs].count("自动执行") == 1
    requests = [r for r in logs if r["类型"] == "模型输出"]
    for first, expanded in zip(requests[1::2], requests[2::2], strict=True):
        assert first["步"] == expanded["步"] and not first.get("飞鞋展开") and expanded["飞鞋展开"]
        assert expanded["messages"][:2] == first["messages"]
        assert expanded["messages"][2]["content"] == first["外部响应"]["content"]


@pytest.mark.parametrize("mode", ["按计划走", "普通改写", "展开失败", "展开修复", "请求用尽", "上下文超限"])
def test_expansion_reuses_context_and_executes_ordinary_action(monkeypatch, mode):
    env = opening()
    normal_step = env.step
    path = []
    sent = []
    fork = mode == "普通改写"

    def skip_room(action):
        result = normal_step(action)
        p = tuple(env.rm.map_coord())
        path.append(p)
        park(env, p)
        return result

    monkeypatch.setattr(env, "step", skip_room)

    def call(messages):
        sent.append(messages)
        payload = parse_compact_text(messages[-1]["content"].split("本步输入：\n", 1)[1])
        delta = payload.get("局面更新", {})
        full = reconstruct_compact(messages)["公开局面"]
        if full["当前决策"]["标题"] == FLIGHT_TASK:
            assert path == [((3 if fork else 0), 1)] and env.flight_charges_left == 3
            if mode == "上下文超限":
                assert len(messages) == 2 and FLIGHT_CANDIDATES in full
                return ModelReply('{"动作":1}')
            if len(messages) == 6:
                assert mode == "展开修复" and not delta and "请填写" in messages[-1]["content"]
                return ModelReply('{"动作":1}')
            assert set(delta) == {FLIGHT_CANDIDATES, "当前决策"}
            assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
            assert messages[:2] == sent[1]
            assert messages[2]["content"] == ('{"理由":"先看再选","动作":3}' if fork else '{"理由":"先看再选","动作":2}')
            assert delta["当前决策"]["选项"][0]["说明"].startswith("按计划走：前往")
            assert len(delta["当前决策"]["选项"]) == (3 if fork else 2)
            if fork:
                assert delta["当前决策"]["选项"][1] == {"动作": 2, "说明": "改写计划"}
                assert "上一页普通候选" in payload["本步规则"]
                return plan_reply(env, 4, number=2)
            if mode == "展开失败":
                raise ModelCallError("Timeout", 0)
            if mode == "展开修复" and len(sent) == 3:
                return ModelReply('{"动作":2}')  # 飞行缺候选编号。
            return ModelReply('{"动作":1}')
        assert [m["role"] for m in messages] == ["system", "user"]
        if len(sent) == 1:
            return plan_reply(env, 3 if fork else 0)
        if len(sent) == 2:
            assert payload["公开局面"]["当前决策"]["选项"][-1]["说明"] == OPEN_FLIGHT_LABEL
            return ModelReply('{"理由":"先看再选","动作":3}' if fork else '{"理由":"先看再选","动作":2}')
        return ModelReply('{"动作":1}')

    stream = io.StringIO()
    result = runner.run_game(env, call, stream, max_steps=3, max_requests=2 if mode == "请求用尽" else 10,
                             sims=1, boss_sims=1, map_layout="compact", token_count=len,
                             **({"context_budget_tokens": 10, "max_output_tokens": 7} if mode == "上下文超限" else {}))
    logs = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert env.flight_charges_left == 3
    if mode == "请求用尽":
        assert result["status"] == "max_requests"
        assert result["requests"] == 2 and result["steps"] == 1 and path == [(0, 1)]
        return
    if mode == "上下文超限":
        assert result["context_resets"] == 1
        assert any(r.get("context_reset_reason") == "room_context_budget" for r in logs)
    assert result["status"] == "max_steps", logs[-2:]
    assert path[1] == ((4 if fork else 0), 2)
    assert len(path) == 3 and len(sent[-1]) == 2
    assert result["transport_errors"] == (mode == "展开失败")
    assert result["invalid_outputs"] == (mode == "展开修复")
    if mode == "展开修复":
        assert sent[2][:3] == sent[3][:3] and sent[3][-1]["content"].startswith("上次输出不合法：")
    records = [r for r in logs if r["类型"] in {"模型输出", "请求失败"}]
    assert [r["messages"] for r in records] == sent
    assert [r["input_tokens"] for r in records] == [len(m) for m in sent]
    assert [r["类型"] for r in logs if r.get("步") == 2 and r["类型"] in
            {"确认计划路线", "改写计划路线", "使用飞鞋更改路线"}] == ["改写计划路线" if fork else "确认计划路线"]


@pytest.mark.parametrize("row", [14, 15])
def test_last_campfire_and_boss_keep_ordinary_auto_move(monkeypatch, row):
    env = opening()
    graph = public_map_from_env(env, full=True)
    p = next(q for q in graph.nodes if q[1] == row)
    park(env, p)
    ordinary = graph.nodes[p].children
    assert len(ordinary) == 1
    if row == 14:
        off = next(a for a in env.legal_actions() if a["col"] != ordinary[0][0])
        probe = env.clone()
        probe.step(off)
        assert probe.flight_charges_left == 2 and probe.phase == "rest_site"
    else:
        assert env.legal_actions() == [{"action": "move", "col": ordinary[0][0]}]
    assert not prepare_actions(env, map_layout="compact").boot_prompt

    # 正常计划和无活动计划两种情况下，末火及首领前都不再询问。
    park(env, next(q for q, n in graph.nodes.items() if p in n.children))
    normal_step = env.step

    def skip_room(action):
        result = normal_step(action)
        if action["action"] == "move" and env.rm.map_coord()[1] < 16:
            park(env, tuple(env.rm.map_coord()))
        return result

    monkeypatch.setattr(env, "step", skip_room)
    stream = io.StringIO()
    outcome = runner.run_game(env, lambda _: plan_reply(env, p[0]), stream, max_steps=2,
                              sims=1, boss_sims=1, map_layout="compact", token_count=lambda _: 1)
    assert outcome["status"] == "max_steps"
    assert (outcome["requests"], outcome["auto_steps"]) == ((1, 1) if row == 14 else (0, 2))
    assert env.rm.map_coord() == ordinary[0] and env.flight_charges_left == 3


def test_ordinary_boot_candidates_match_without_boots():
    env = opening()
    park(env, (0, 3))
    full = public_map_from_env(env, full=True)
    menu = prepare_actions(env, map_layout="compact")
    assert menu.boot_prompt and menu.flight_moves
    assert {a["col"] for a in menu.actions} == {p[0] for p in full.nodes[(0, 3)].children}
    plain = replace(full, flight_charges_left=0)
    assert move_targets(plain, frozenset(a["col"] for a in env.legal_actions()), can_fly=True)[1] == ()
