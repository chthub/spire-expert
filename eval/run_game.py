"""单进程顺序整局：模型战略 + 诚实 MCTS 战斗。仅用于运行验证／评测。"""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, TextIO

from eval.compact_conversation import CompactRoomConversation
from eval.conversation import ContextBudgetError, Conversation
from eval.error_trace import error_trace
from eval.llm_client import (
    Messages,
    ModelCallError,
    ModelInput,
    ModelReply,
    OpenAIClient,
    mock_reply,
    parse_base_urls,
    request_messages,
)
from eval.usage import server_usage, summarize_usage
from sim.actions import (
    ActionMenu,
    Decision,
    execute_action,
    execute_auto_step,
    flight_menu,
    legal_plan_moves,
    parse_decision,
    plan_menu,
    prepare_actions,
    resolve_decision,
)
from sim.compact_route_variants import (
    CUT_MODES,
    bind_variant,
    candidate_numbers_for_path,
    join_variant,
)
from sim.compact_view import fallback_plan_route, format_plan_line, format_plan_route
from sim.env import CHARACTERS, CombatTeacher, SpireEnv
from sim.map_view import public_map_from_env
from sim.observation import MAP_LAYOUTS
from sim.route_groups import RouteGroupPlan, bind_route_group
from strategic_prompt import COMPACT_SYSTEM_PROMPT


def _log(stream: TextIO, record: dict[str, Any]) -> None:
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    stream.flush()


def model_step(
    env: SpireEnv,
    menu: ActionMenu,
    call: Callable[..., ModelReply],
    stream: TextIO,
    *,
    step: int,
    request_budget: int,
    conversation: Conversation | None = None,
    usage_records: list[dict[str, Any]] | None = None,
    endpoint: str | None = None,
    on_plan: Callable[[RouteGroupPlan], None] | None = None,
    on_flight_open: Callable[[Messages], None] | None = None,
    flight_history: Messages | None = None,
    room_conversation: CompactRoomConversation | None = None,
    ancient_basis: tuple[RouteGroupPlan, dict[str, int], int | None] | None = None,
    on_ancient: Callable[[RouteGroupPlan, dict[str, int], int | None], None] | None = None,
) -> dict[str, int]:
    """最多一次输出修复；传输错误单独标记并直接合法回退，不冒充正常模型动作。"""
    prompt = menu.prompt()
    requests, invalid, transport = 0, 0, 0
    decision = Decision(number=1)
    action = menu.actions[0]
    source = "invalid_fallback"
    error = ""
    prepared = None
    valid_reply = None
    messages: Messages = []
    compact = menu.map_layout == "compact"
    graph = ancient_basis[0].graph if ancient_basis else public_map_from_env(env) if menu.plan_task else None
    act = ancient_basis[0].act if ancient_basis else env.rm.act_index if graph is not None and env.rm is not None else None
    bound_plan = None
    # 任一页失败时均执行第一个普通选项，不替模型消耗飞鞋。
    fallback_number = (next(i for i, a in enumerate(menu.actions, 1) if a["action"] == "event_choice")
                       if menu.ancient_plan else 1)
    opened_flight = False
    route_numbers: dict[str, int] = {}
    route_first: int | None = None
    selection: dict[str, Any]

    def default_segments() -> dict[str, int]:
        assert graph is not None
        paths, moves = menu.plan_binding("compact_plan")
        route = fallback_plan_route(replace(graph, flight_charges_left=0), moves)
        numbers = candidate_numbers_for_path(paths, route)
        if numbers is None:
            raise RuntimeError("列全候选未包含普通兜底路线")
        return numbers
    for attempt in range(min(2, request_budget)):
        repair = (
            ""
            if attempt == 0
            else "上次输出不合法："
            + error
            + "。请按system要求先给比较依据，再给合法动作JSON。"
        )
        request = repair + prompt
        actual: ModelInput = request
        metadata: dict[str, Any] = {
            "endpoint": endpoint,
            "decision_mode": env.mode,
            "input_mode": "independent",
            "map_layout": menu.map_layout,
            "context_reset": None,
            "conversation_segment": 1,
            "input_tokens": None,
        }
        if room_conversation is not None:
            try:
                actual, room_metadata = room_conversation.prepare(env._battle_room(), menu.full_payload(), repair=repair)
            except ContextBudgetError as exc:
                exc.counts = {"requests": requests, "invalid_outputs": invalid, "transport_errors": transport, "fallbacks": 0}
                raise
            request = actual[-1]["content"]
            metadata.update(room_metadata)
            if menu.flight_page:
                metadata["飞鞋展开"] = True
            if menu.ancient_child:
                metadata["先古后续"] = True
            metadata["合法动作"] = menu.full_payload().get("合法动作", [])
        elif compact:
            # 独立调用保留原有飞鞋接口。
            if flight_history is None:
                actual = request_messages(request)
                actual[0]["content"] = COMPACT_SYSTEM_PROMPT
            else:
                actual = [*copy.deepcopy(flight_history), {"role": "user", "content": request}]
                metadata["飞鞋展开"] = True
            if conversation is not None:
                count = conversation.token_count(actual)
                metadata["input_tokens"] = count
                if count + conversation.max_output_tokens > conversation.limit:
                    exc = ContextBudgetError(
                        f"完整输入{count} tokens＋预留输出{conversation.max_output_tokens} tokens"
                        f"超过上下文上限{conversation.limit} tokens"
                    )
                    exc.counts = {"requests": requests, "invalid_outputs": invalid,
                                  "transport_errors": transport, "fallbacks": 0}
                    raise exc
        elif conversation is not None:
            try:
                prepared = conversation.prepare(menu, repair=repair)
            except ContextBudgetError as exc:
                exc.counts = {
                    "requests": requests,
                    "invalid_outputs": invalid,
                    "transport_errors": transport,
                    "fallbacks": 0,
                }
                raise
            request = prepared.user
            actual = (
                prepared.messages
                if conversation.input_mode == "conversation"
                else request
            )
            metadata.update(
                input_mode=conversation.input_mode,
                context_reset=prepared.reset_reason or None,
                conversation_segment=prepared.context_segment,
                input_tokens=prepared.input_tokens,
            )
        messages = request_messages(actual)
        metadata.update(messages=messages, 公开局面=copy.deepcopy(
            menu.full_payload()["公开局面"] if room_conversation is not None else menu.snapshot))
        requests += 1
        started = time.monotonic()
        try:
            if compact and call is mock_reply:
                answer: dict[str, Any] = {"动作": fallback_number}
                primary = menu.actions[fallback_number - 1]
                if menu.ancient_plan or primary["action"] == "compact_plan":
                    answer.update(default_segments())
                elif primary["action"] == "compact_follow" and len(primary["cols"]) > 1:
                    answer["首步列"] = primary["cols"][0]
                reply = ModelReply(json.dumps(answer, ensure_ascii=False))
            else:
                reply = call(actual)
        except ModelCallError as exc:
            transport += 1
            source = "transport_fallback"
            usage = server_usage(None)
            if usage_records is not None:
                usage_records.append({"step": step, "attempt": attempt + 1, **usage})
            _log(
                stream,
                {
                    "类型": "请求失败",
                    "步": step,
                    "尝试": attempt + 1,
                    "输入": request,
                    **metadata,
                    "错误类别": exc.kind,
                    "耗时秒": exc.latency_seconds,
                    **usage,
                },
            )
            break
        usage = server_usage(reply.usage)
        if usage_records is not None:
            usage_records.append({"step": step, "attempt": attempt + 1, **usage})
        _log(
            stream,
            {
                "类型": "模型输出",
                "步": step,
                "尝试": attempt + 1,
                "输入": request,
                **metadata,
                "外部响应": asdict(reply),
                **usage,
                "调用耗时秒": time.monotonic() - started,
            },
        )
        if room_conversation is not None:
            room_conversation.reply(reply.content)
        try:
            bound_plan = None
            if reply.finish_reason == "length":
                raise ValueError(
                    "模型输出被截断（finish_reason=length），本次内容不执行"
                )
            if reply.refusal:
                raise ValueError("模型拒绝选择")
            decision = parse_decision(reply.content, menu)
            action = resolve_decision(env, menu, decision)
            if decision.segments is not None or (menu.ancient_child and decision.first_col is not None):
                assert graph is not None and act is not None
                paths, moves = menu.plan_binding(action["action"])
                route_numbers, route_first = dict(decision.segments or {}), decision.first_col
                if ancient_basis is not None:
                    _, prior_numbers, prior_col = ancient_basis
                    front = next(iter(paths))
                    if route_first is None and route_numbers.get(front, prior_numbers[front]) == prior_numbers[front]:
                        route_first = prior_col
                    route_numbers = prior_numbers | route_numbers
                bound_plan = bind_variant(graph, act, join_variant(paths, route_numbers),
                                          {a["col"] for a in moves}, route_first, fly=action["action"] == "compact_fly")
            if (menu.ancient_plan and action["action"] == "event_choice"
                    and not take_ancient_choice(env, action)):
                raise ValueError("先古选择未成功，请重新选择先古和路线")
        except ValueError as exc:
            invalid += 1
            # 只回传我们产生的校验信息，避免引擎错误或模型理由成为执行指令。
            error = str(exc)
            _log(
                stream,
                {"类型": "非法输出", "步": step, "尝试": attempt + 1, "错误": error,
                 **({"路线决策": menu.plan_task} if menu.plan_task else {})},
            )
            decision, action = Decision(number=1), menu.actions[0]
            continue
        source = "model" if attempt == 0 else "repaired_model"
        valid_reply = reply.content
        break
    if menu.ancient_plan:
        if valid_reply is None:
            assert graph is not None and act is not None
            decision = Decision(number=fallback_number)
            route_numbers = default_segments()
            route_first = route_numbers.pop("首步列", None)
            bound_plan = bind_variant(graph, act, join_variant(menu.variant_paths, route_numbers),
                                      {a["col"] for a in menu.plan_moves}, route_first)
            if not take_ancient_choice(env, menu.actions[fallback_number - 1]):
                raise RuntimeError("先古合法回退未成功")
        elif action["action"] != "event_choice":
            execute_action(env, action)  # 本页仍可弃药等；不建立计划。
        assert decision.number is not None
        selection = {"动作": decision.number, "说明": menu.labels[decision.number - 1]}
    elif menu.ancient_child:
        if valid_reply is None:
            bound_plan = None
            decision, action = Decision(number=1), menu.actions[0]
        execute_action(env, action)
        assert decision.number is not None
        selection = {"动作": decision.number, "说明": menu.labels[decision.number - 1]}
    elif graph is not None:
        assert act is not None
        if valid_reply is None:
            decision = Decision(number=fallback_number)
            action = menu.actions[fallback_number - 1]
        assert decision.number is not None
        selection = {"动作": decision.number, "说明": menu.labels[decision.number - 1]}
        kind = action["action"]
        if kind == "compact_open_flight":
            assert on_flight_open is not None and valid_reply is not None
            on_flight_open([*messages, {"role": "assistant", "content": valid_reply}])
            opened_flight = True
            route_event = "展开飞鞋候选"
        elif kind in {"compact_plan", "compact_fly"}:
            assert on_plan is not None
            paths, moves = menu.plan_binding(kind)
            if bound_plan is None:
                assert kind == "compact_plan"
                numbers = default_segments()
                first = numbers.pop("首步列", None)
                bound_plan = bind_variant(graph, act, join_variant(paths, numbers), {a["col"] for a in moves}, first)
            allowed = legal_plan_moves(bound_plan, moves)
            if len(allowed) != 1:
                raise RuntimeError("新计划没有唯一合法首步")
            selection["计划路线"] = format_plan_route(bound_plan)
            if decision.segments is not None:
                selection.update(decision.segments)
            action = allowed[0]
            selection["首步"] = action["col"]
            execute_action(env, action)
            on_plan(bound_plan)
            if kind == "compact_fly":
                route_event = "使用飞鞋更改路线"
            else:
                task = menu.ordinary_menu.plan_task if menu.ordinary_menu is not None else menu.plan_task
                route_event = "改写计划路线" if task == "岔路口" else task
        else:
            if kind == "compact_follow":
                action = {"action": "move", "col": decision.first_col if decision.first_col is not None else action["cols"][0]}
            execute_action(env, action)
            route_event = "确认计划路线"
        _log(stream, {"类型": route_event, "步": step, "来源": source, **selection})
    elif decision.route is not None:
        # 已验证路线组首步唯一；只执行一房间，不自动执行整段计划。
        executed = env.step_route_group()
        if executed != action:
            raise RuntimeError("路线组首步与已校验动作不一致")
        selection = {
            "路线组": decision.route,
            "说明": menu.labels[menu.actions.index(action)],
        }
    else:
        execute_action(env, action)
        selection = {
            "动作": decision.number,
            "说明": menu.labels[(decision.number or 1) - 1],
        }
    if (menu.ancient_plan or menu.ancient_child) and bound_plan is not None:
        if on_ancient is not None:
            on_ancient(bound_plan, route_numbers, route_first)
        selection.update(route_numbers)
        selection["计划路线"] = format_plan_route(bound_plan)
        selection["首步"] = bound_plan.next_steps[0].position[0]
    if conversation is not None and prepared is not None:
        conversation.commit(menu, prepared, valid_reply)
    if not opened_flight:
        _log(stream, {"类型": "战略执行", "步": step, "来源": source, "选择": selection})
    return {
        "requests": requests,
        "invalid_outputs": invalid,
        "transport_errors": transport,
        "fallbacks": int(source.endswith("fallback")),
    }


def take_ancient_choice(env: SpireEnv, action: dict[str, Any]) -> bool:
    # 拒绝的事件动作不推进引擎；合法选择只在两个决定均通过校验后执行。
    return env.step(action).lower() in {"advanced", "runover", "run_over"}


def run_game(
    env: SpireEnv,
    call: Callable[..., ModelReply],
    stream: TextIO,
    *,
    max_steps: int = 10000,
    max_requests: int = 1000,
    sims: int = 1000,
    boss_sims: int = 4000,
    auto_single_action: bool = True,
    input_mode: str = "independent",
    map_layout: str = "full",
    stable_order: bool = True,
    stable_map: bool = True,
    context_budget_tokens: int = 16384,
    server_max_model_len: int = 16384,
    max_output_tokens: int = 512,
    token_count: Callable[[Messages], int] | None = None,
    tokenizer_path: str = "models/Qwen3-4B-Instruct-2507",
    endpoint: str | None = None,
    compact_cut: str = "two",
    compact_two_room: bool = True,
    compact_merge_ancient: bool = True,
) -> dict[str, Any]:
    """不调用 summary，不向模型／日志复制 seed、RNG、隐藏状态或搜索内部记录。"""
    if (
        min(
            max_steps,
            max_requests,
            sims,
            boss_sims,
            context_budget_tokens,
            server_max_model_len,
            max_output_tokens,
        )
        <= 0
    ):
        raise ValueError("步数、请求数、搜索及上下文预算必须为正整数")
    if input_mode not in {"independent", "conversation"}:
        raise ValueError("input_mode必须是independent或conversation")
    if map_layout not in MAP_LAYOUTS:
        raise ValueError("map_layout必须是full、brief或compact")
    experiment = compact_cut != "two" or not compact_two_room
    if compact_cut not in CUT_MODES or (experiment and map_layout != "compact"):
        raise ValueError("候选实验只用于紧凑布局，且须使用已登记分段方式")
    if map_layout == "compact" and input_mode != "independent":
        raise ValueError("紧凑布局使用专用文本排版，目前只支持independent输入模式")
    if os.environ.get("STS2_RUNAI_HONEST") not in (None, "belief"):
        raise ValueError(
            "整局只允许诚实beliefdraw搜索：STS2_RUNAI_HONEST须未设置或为belief"
        )
    if not env.neow_start:
        raise ValueError("完整整局要求真实先古开局")
    teacher = CombatTeacher(seed=0, sims=sims, boss_sims=boss_sims)
    totals = {
        "steps": 0,
        "auto_steps": 0,
        "requests": 0,
        "invalid_outputs": 0,
        "transport_errors": 0,
        "fallbacks": 0,
    }
    pending_auto_steps: list[dict[str, Any]] = []
    usage_records: list[dict[str, Any]] = []
    conversation: Conversation | None = None
    started = time.monotonic()
    status = "max_steps"
    plan: RouteGroupPlan | None = None
    pending_ancient: tuple[RouteGroupPlan, dict[str, int], int | None] | None = None
    ancient_menu: ActionMenu | None = None
    room_conversation: CompactRoomConversation | None = None
    if map_layout == "compact":
        env.enable_compact_battle_summary()

    def keep_ancient(bound: RouteGroupPlan, numbers: dict[str, int], first: int | None) -> None:
        nonlocal pending_ancient
        pending_ancient = bound, numbers, first

    def keep_plan(bound: RouteGroupPlan) -> None:
        nonlocal plan
        plan = bound

    _log(
        stream,
        {
            "类型": "开始",
            "endpoint": endpoint,
            "decision_mode": env.mode,
            "版本": env.game_version,
            "角色": env.character,
            "真实先古开局": True,
            "最大步数": max_steps,
            "最大请求数": max_requests,
            "auto_single_action": auto_single_action,
            "auto_steps": 0,
            "input_mode": input_mode,
            "map_layout": map_layout,
            "stable_order": stable_order,
            "stable_map": stable_map,
            "context_budget_tokens": context_budget_tokens,
            "server_max_model_len": server_max_model_len,
            "max_output_tokens": max_output_tokens,
            "tokenizer_path": str(tokenizer_path),
            "战斗搜索": "beliefdraw",
            "搜索次数": sims,
            "首领搜索次数": boss_sims,
        },
    )
    try:
        while totals["steps"] < max_steps and not env.is_over:
            step = totals["steps"] + 1
            if env.in_combat:
                record = teacher.step(env)
                if record is None:
                    raise RuntimeError("战斗老师没有执行动作")
                _log(
                    stream,
                    {
                        "类型": "战斗执行",
                        "步": step,
                        "层数": env.floor,
                        "执行者": "诚实MCTS",
                    },
                )
            else:
                route_task = ""
                move_page = False
                start = None
                if map_layout == "compact":
                    moves = tuple(a for a in env.legal_actions() if a["action"] == "move")
                    move_page = env.phase == "map_choice" and bool(moves)
                    if plan is not None and env.rm.act_index != plan.act:
                        plan = None
                    if pending_ancient is not None and env.rm.act_index != pending_ancient[0].act:
                        pending_ancient = None
                    if pending_ancient is not None and move_page:
                        graph = public_map_from_env(env)
                        previous, pending_ancient = pending_ancient[0], None
                        try:
                            # 飞鞋数量可能因先古变化；按原公开房型和普通连线检查，再按实际余量绑定。
                            if not previous.reconcile(replace(graph, flight_charges_left=previous.flights_left),
                                                      env.rm.act_index):
                                raise ValueError(previous.reason)
                            bound = bind_route_group(graph, previous.original_expression,
                                                     act=env.rm.act_index, candidate_count=0)
                            allowed = legal_plan_moves(bound, moves)
                            if len(allowed) != 1 or bound.next_steps[0].flight_cost:
                                raise ValueError("先古结算后计划首步不再可按普通连线执行")
                        except ValueError as exc:
                            _log(stream, {"类型": "计划失效", "步": step, "原因": str(exc)})
                        else:
                            execute_action(env, allowed[0])
                            bound.advance(bound.next_steps[0].position, env.flight_charges_left, env.rm.act_index)
                            plan = bound
                            entry = {"步": step, "层数": env.floor, "说明": "按先古页所选计划走首步"}
                            pending_auto_steps.append(entry)
                            totals["auto_steps"] += 1
                            totals["steps"] += 1
                            _log(stream, {"类型": "自动执行", **entry})
                            continue
                    if plan is not None or move_page:
                        graph = public_map_from_env(env)
                        start = graph.current
                        if plan is not None and plan.status in {"active", "completed"}:
                            valid = plan.reconcile(graph, env.rm.act_index)
                            if valid and move_page and not legal_plan_moves(plan, moves):
                                plan.invalidate("计划首步不在当前合法移动中")
                            if plan.status == "invalid":
                                _log(stream, {"类型": "计划失效", "步": step, "原因": plan.reason})
                    if move_page:
                        if plan is None:
                            route_task = "制定本幕计划路线"
                        elif plan.status != "active":
                            route_task = "重新制定计划路线"
                menu = prepare_actions(
                    env,
                    auto_steps=pending_auto_steps,
                    stable_order=stable_order,
                    stable_map=stable_map,
                    map_layout=map_layout,
                    **({"route_plan": plan, "full_plan_map": route_task == "制定本幕计划路线" or (
                            compact_merge_ancient and plan is None and pending_ancient is None and env.phase == "event"),
                        "compact_cut": compact_cut, "compact_two_room": compact_two_room}
                       if map_layout == "compact" else {}),
                )
                if menu.ancient_plan:
                    ancient_menu = menu
                elif pending_ancient is not None and ancient_menu is not None:
                    candidate_fields = {k: v for k, v in ancient_menu.snapshot.items() if k.startswith("路线候选（")}
                    menu = replace(menu, ancient_child=True, plan_task="先古后续选择", variant_paths=ancient_menu.variant_paths,
                                   plan_moves=ancient_menu.plan_moves, snapshot={**menu.snapshot, **candidate_fields,
                                       "计划路线": format_plan_line(env, pending_ancient[0], menu.snapshot["当前房间"].split("|", 1)[0]),
                                       "先古计划编号": pending_ancient[1] | ({"首步列": pending_ancient[2]}
                                                        if pending_ancient[2] is not None else {})})
                if move_page:
                    if env.flight_charges_left and not menu.boot_prompt:
                        route_task = ""
                    elif not route_task:
                        if len(menu.actions) > 1:
                            route_task = "岔路口"
                        elif menu.boot_prompt:
                            route_task = "按计划走"
                    if route_task:
                        menu = plan_menu(menu, route_task, plan)
                leave_empty_rewards = map_layout == "compact" and menu.actions == ({"action": "leave_rewards"},)
                if (not (route_task or menu.ancient_plan or menu.ancient_child)
                        and len(menu.actions) == 1 and (move_page or auto_single_action or leave_empty_rewards)):
                    entry = execute_auto_step(env, menu, step=step)
                    pending_auto_steps.append(entry)
                    totals["auto_steps"] += 1
                    _log(stream, {"类型": "自动执行", **entry})
                else:
                    if totals["requests"] >= max_requests:
                        status = "max_requests"
                        break
                    if conversation is None:
                        if token_count is None:
                            from eval.token_count import load_token_counter

                            token_count = load_token_counter(tokenizer_path)
                        conversation = Conversation(
                            input_mode=input_mode,
                            token_count=token_count,
                            context_budget_tokens=context_budget_tokens,
                            server_max_model_len=server_max_model_len,
                            max_output_tokens=max_output_tokens,
                        )
                    if map_layout == "compact" and room_conversation is None:
                        room_conversation = CompactRoomConversation(conversation.token_count, conversation.limit,
                                                                    max_output_tokens)
                    flight_history: Messages = []
                    counts = model_step(
                        env,
                        menu,
                        call,
                        stream,
                        step=step,
                        request_budget=max_requests - totals["requests"],
                        conversation=conversation,
                        usage_records=usage_records,
                        endpoint=endpoint,
                        room_conversation=room_conversation,
                        ancient_basis=pending_ancient if menu.ancient_child else None,
                        on_ancient=keep_ancient if menu.ancient_plan or menu.ancient_child else None,
                        on_plan=keep_plan if route_task else None,
                        on_flight_open=flight_history.extend if route_task else None,
                    )
                    for key, count in counts.items():
                        totals[key] += count
                    if flight_history:
                        if totals["requests"] >= max_requests:
                            status = "max_requests"
                            break
                        expanded = prepare_actions(env, auto_steps=pending_auto_steps, stable_order=stable_order,
                                                   stable_map=stable_map, map_layout=map_layout, route_plan=plan,
                                                   compact_cut=compact_cut, compact_two_room=compact_two_room,
                                                   compact_flight_page=True)
                        counts = model_step(
                            env, flight_menu(expanded, menu, env.flight_charges_left), call, stream,
                            step=step, request_budget=max_requests - totals["requests"], conversation=conversation,
                            usage_records=usage_records, endpoint=endpoint, on_plan=keep_plan,
                            flight_history=flight_history, room_conversation=room_conversation,
                        )
                        for key, count in counts.items():
                            totals[key] += count
                    pending_auto_steps.clear()
                if move_page and plan is not None:
                    coord = env.rm.map_coord()
                    if coord is not None and tuple(coord) != start:
                        plan.advance(tuple(coord), env.flight_charges_left, env.rm.act_index)
                        if plan.status == "deviated":
                            _log(stream, {"类型": "计划失效", "步": step, "原因": plan.reason})
            totals["steps"] += 1
        if env.is_over:
            status = "victory" if env.won else "death"
    except Exception as exc:  # noqa: BLE001 — 顶层运行边界需把异常与胜亡区分并保留日志。
        status = "error"
        if isinstance(exc, ContextBudgetError) and exc.counts:
            for key, count in exc.counts.items():
                totals[key] += count
        # 不落异常正文（可能带原始引擎状态／响应），保留类别并与正常终局区别。
        _log(
            stream,
            {
                "类型": "运行异常",
                "步": totals["steps"] + 1,
                "错误类别": type(exc).__name__,
                "异常栈": error_trace(exc),
                **({"错误": str(exc)} if isinstance(exc, ContextBudgetError) else {}),
            },
        )
    result = {
        "status": status,
        "endpoint": endpoint,
        "decision_mode": env.mode,
        "auto_single_action": auto_single_action,
        "input_mode": input_mode,
        "map_layout": map_layout,
        "stable_order": stable_order,
        "stable_map": stable_map,
        "context_budget_tokens": context_budget_tokens,
        "server_max_model_len": server_max_model_len,
        "max_output_tokens": max_output_tokens,
        "context_resets": (room_conversation.resets if room_conversation is not None else
                           conversation.resets if conversation is not None else 0),
        **totals,
        **summarize_usage(usage_records),
        "elapsed_seconds": time.monotonic() - started,
        "floor": env.floor,
        "won": env.won,
        "over": env.is_over,
    }
    _log(stream, {"类型": "结束", **result})
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mock", "api"), default="mock")
    parser.add_argument("--decision-mode", choices=("agent", "parity"), default="agent")
    parser.add_argument("--player-choices", action=argparse.BooleanOptionalAction, default=None,
                        help="显式启用玩家选择（agent 模式下含自选奖励）")
    parser.add_argument("--seed", type=int, default=0, help="仅用于环境，不传给模型")
    parser.add_argument("--character", choices=CHARACTERS, default="Ironclad")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--log", type=Path, help="JSONL文件；默认创建临时目录")
    parser.add_argument("--base-url", action="append", help="兼容API地址，可重复或逗号分隔")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--max-requests", type=int, default=1000)
    parser.add_argument("--sims", type=int, default=1000)
    parser.add_argument("--boss-sims", type=int, default=4000)
    parser.add_argument(
        "--auto-single-action", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--input-mode", choices=("independent", "conversation"), default="independent"
    )
    parser.add_argument("--map-layout", choices=MAP_LAYOUTS, default="full")
    parser.add_argument("--compact-cut", choices=CUT_MODES, default="two")
    parser.add_argument("--compact-two-room", action=argparse.BooleanOptionalAction, default=True, help="紧凑候选合并两房分岔")
    parser.add_argument(
        "--stable-order", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--stable-map", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--context-budget-tokens", type=int, default=16384)
    parser.add_argument("--server-max-model-len", type=int, default=16384)
    parser.add_argument("--tokenizer-path", default="models/Qwen3-4B-Instruct-2507")
    args = parser.parse_args(argv)
    if (
        min(
            args.max_steps,
            args.max_requests,
            args.sims,
            args.boss_sims,
            args.max_tokens,
            args.context_budget_tokens,
            args.server_max_model_len,
            args.timeout,
        )
        <= 0
    ):
        parser.error("所有预算和超时须为正数")
    base_urls = parse_base_urls(
        args.base_url if args.base_url is not None else os.environ.get("OPENAI_BASE_URL")
    )
    # 单局CLI只创建一局，按种子列表位置0选择；不按seed取模。
    endpoint = base_urls[0] if base_urls else None
    client = None
    if args.mode == "api":
        if endpoint is None or not all((args.model, args.api_key)):
            parser.error(
                "api模式需要base_url、model、api_key（或对应OPENAI_*环境变量）"
            )
        client = OpenAIClient(
            base_url=endpoint,
            model=args.model,
            api_key=args.api_key,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
        )
    log = args.log or Path(tempfile.mkdtemp(prefix="spire-run-")) / "game.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        # 不覆盖已有实验日志。
        with log.open("x", encoding="utf-8") as stream:
            result = run_game(
                SpireEnv().reset(
                    args.seed, args.character, args.ascension, mode=args.decision_mode,
                    interactive_stolen_card_reward=True, player_choices=args.player_choices,
                ),
                client if client is not None else mock_reply,
                stream,
                max_steps=args.max_steps,
                max_requests=args.max_requests,
                sims=args.sims,
                boss_sims=args.boss_sims,
                auto_single_action=args.auto_single_action,
                input_mode=args.input_mode,
                map_layout=args.map_layout,
                compact_cut=args.compact_cut,
                compact_two_room=args.compact_two_room,
                stable_order=args.stable_order,
                stable_map=args.stable_map,
                context_budget_tokens=args.context_budget_tokens,
                server_max_model_len=args.server_max_model_len,
                max_output_tokens=args.max_tokens,
                tokenizer_path=args.tokenizer_path,
                endpoint=endpoint,
            )
    finally:
        if client is not None:
            client.close()
    print(json.dumps({**result, "log": str(log)}, ensure_ascii=False))
    return (
        0
        if result["status"] in ("victory", "death") and not result["transport_errors"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
