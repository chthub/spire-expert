"""实时原生整局：房间工具对话与战斗贪心网络分离，逐步落盘。"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import live_env as env
from combat_backends import make_backend
from eval.strategic_tool_harness import StrategicToolHarness
from live_actions import as_call, safe_indices
from live_messages import parsing_failure
from live_native_game import RuntimeGame
from native_legacy_combat import bind_action
from native_legacy_combat import observation as combat_observation
from recorded_combat import RecordedAlphaDefect
from sim.native_strategic import NativeStrategicAdapter
from sim.strategic_tools import INVALID
from strategic_json_host import JsonHost
from strategic_pages import public_battles
from strategic_tool_trace import ToolTrace


def dump(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--policy", choices=["replay", "random", "llm"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18980/v1")
    ap.add_argument("--model", default="mixed27b")
    ap.add_argument("--key-file", type=Path, default=env.W / "service/key")
    ap.add_argument("--room-requests", type=int, default=20)
    ap.add_argument("--exercise-queries", action="store_true", help="脚本策略核对查询工具，并在首个合法药栏页弃药一次以核对药水工具")
    ap.add_argument("--diagnostic-stop", type=int)
    ap.add_argument("--diagnostic-keep-strategic-tools", action="store_true")
    ap.add_argument(
        "--combat",
        choices=["alphadefect", "llm", "llm+rollout", "model", "model-simulation"],
        default="alphadefect",
    )
    a = ap.parse_args()
    job = json.loads(a.job)
    role = job["character"]
    key = job["key"]
    root = a.out
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").exists() and json.loads(
        (root / "result.json").read_text()
    ).get("complete"):
        return
    start = time.monotonic()
    if a.policy == "replay":
        backend = RecordedAlphaDefect(env.W / "out/baseline" / key / "replay.jsonl.gz")
    else:
        backend = make_backend(a.combat, role)
    executor = getattr(backend, "executor", "AlphaDefect")
    rng = random.Random(job["seed"] + a.policy)
    trace = ToolTrace(job)
    if getattr(backend, "native_tools", False):
        os.environ["STS2_GAME_DIR"] = str(env.W / "out/game")
    host = JsonHost(
        a.policy + "-" + key,
        dll=(env.W / f"out/native-combat/hosts/{env.PROFILE}/release/Sts2Headless.dll")
        if getattr(backend, "native_tools", False)
        else env.W / f"out/strategic-host-v8/{env.PROFILE}/Sts2Headless.dll",
        root=env.W / "out/hosts",
        capture=root / "battles.jsonl",
    )
    (root / "battles.jsonl").write_text("")
    bind_backend = getattr(backend, "bind", None)
    if callable(bind_backend):
        bind_backend(host, job, root, a.endpoint, a.key_file, a.model)
    adapter = NativeStrategicAdapter(
        env.W / "out/game/res/localization/zhs",
        vocabulary=tuple(
            (env.W / f"out/strategic-host-v8/{env.PROFILE}/catalog/vocab.txt")
            .read_text()
            .splitlines()
        ),
    )
    rows = []
    summaries = {}
    potion_counts = Counter()
    query_tools_exercised = False
    potion_tool_exercised = False
    model_requests = 0
    request_seconds = 0.0
    usage = Counter()
    invalid = Counter()
    fallbacks = []
    page_requests = Counter()
    first = {}
    room_requests = Counter()
    room_bad = Counter()
    total_calls = 0
    combat_steps = 0
    sync_cursor = 0
    events = (root / "events.jsonl").open("w", buffering=1)
    rawcalls = (root / "requests.jsonl").open("w", buffering=1)
    states = gzip.open(root / "native.jsonl.gz", "wt")  # noqa: SIM115 — 在finally统一关闭

    def event(kind, **data):
        events.write(
            json.dumps({"kind": kind, "time": time.time(), **data}, ensure_ascii=False)
            + "\n"
        )

    def factory(step):
        row = host.public_row(
            key, role, job["ascension"], job["seed"], step, tool_mode=True
        )
        if "public_details" in row:
            rows.append(row)
            if (root / "battles.jsonl").stat().st_size:
                _, current = public_battles(
                    root, rows, {"active_potions": potion_counts}
                )
                summaries.update(current)
        states.write(json.dumps(row, ensure_ascii=False) + "\n")
        states.flush()
        return row

    replay = []
    replay_cursor = 0
    if a.policy == "replay":
        saved = json.loads(
            (env.W / "out/teacher-tools" / key / "tool-trace.json").read_text()
        )
        from strategic_shop_plan import teacher_action

        with gzip.open(
            env.W / "out/baseline" / key / "decisions.jsonl.gz", "rt"
        ) as stream:
            source_rows = {row["step"]: row for row in map(json.loads, stream)}
        for room in saved["rooms"]:
            for turn in room["turns"]:
                common = {
                    "act": room["act"],
                    "floor": room["floor"],
                    "role": turn["role"],
                }
                if turn["role"] == "assistant":
                    replay.append({**json.loads(turn["text"]), **common})
                elif turn["role"] == "auto":
                    step = next(iter(turn.get("native_steps", [])), None)
                    source = source_rows.get(step)
                    action = teacher_action(source, adapter) if source else None
                    replay.append({**common, "action": action})
    client = None
    if a.policy == "llm":
        from eval.llm_client import OpenAIClient

        client = OpenAIClient(
            model=a.model,
            base_url=a.endpoint,
            api_key=a.key_file.read_text().strip(),
            max_tokens=768,
            timeout=240,
        )
        client.client.max_retries = 0
    reset = {
        "op": "reset",
        "mode": "run",
        "character": role,
        "ascension": job["ascension"],
        "seed": job["seed"],
        "obs_format": env.ROLES[role][1],
        "labels": True,
        "snapshots": True,
        "route_summary": True,
        "loop_cut": job.get("loop_cut", False),
        "stall_turns": job.get("stall_turns", 0),
    }
    game = None
    h = None

    def sync(owner=None):
        nonlocal sync_cursor
        assert game is not None and h is not None
        room = owner or trace.current
        for row in h.trace[sync_cursor:]:
            if row["role"] == "user" and game.surface().snapshot.get("当前房间"):
                room = trace.room(game)
            if room is None:
                continue
            room["turns"].append(row)
            event("dialogue", room=room["room"], turn=row)
        sync_cursor = len(h.trace)

    def save_view():
        obs = host.last_observation
        doc = trace.document(
            {"win": bool(obs.victory) if obs.done else None, "floor": obs.floor},
            complete=bool(obs.done),
        )
        doc["meta"].update(
            actor={"llm": "27B", "replay": "老师回放", "random": "随机"}[a.policy]
            + "局外＋"
            + executor
            + "战斗",
            policy=a.policy,
            combat_executor=executor,
        )
        for room in doc["rooms"]:
            room.update(usable=True, validation_level="native_legality")
        dump(root / "tool-trace.json", doc)

    def call(name, args, *, call_id=None, arguments=None, raw_message=None):
        nonlocal total_calls
        assert h is not None and game is not None
        owner = trace.room(game)
        result = h.call(name, args, call_id=call_id, arguments=arguments)
        total_calls += 1
        if raw_message and raw_message.get("content"):
            h.conversation.messages[-2]["content"] = raw_message["content"]
        sync(owner)
        save_view()
        event(
            "tool",
            name=name,
            arguments=args,
            result=asdict(result),
            native_step=game.native_step,
        )
        return result

    def fallback(reason):
        assert game is not None
        before = game.native_step
        surface = game.surface()
        for index in safe_indices(surface):
            try:
                name, args = as_call(game, index)
            except (ValueError, IndexError, KeyError):
                continue
            result = call(name, args)
            if result.reason != INVALID or game.native_step != before:
                row = {
                    "reason": reason,
                    "room": surface.room,
                    "phase": surface.phase,
                    "native_step": before,
                    "name": name,
                    "arguments": args,
                    "result": result.text(),
                }
                fallbacks.append(row)
                event("fallback", **row)
                return
        raise RuntimeError("当前合法菜单无法编译出可推进的兜底工具")

    def consume_replay_auto():
        nonlocal replay_cursor
        assert game is not None
        while replay_cursor < len(replay):
            item = replay[replay_cursor]
            if item["role"] == "auto":
                proof = game.consume_source_auto(item)
                event("teacher_source_auto", source=item, proof=proof)
                replay_cursor += 1
                continue
            proof = game.consume_automatic(item)
            if proof is None:
                break
            event("teacher_call_satisfied_by_automatic", call=item, proof=proof)
            replay_cursor += 1

    try:
        host.obs(reset)
        event("reset", request=reset)
        if a.exercise_queries:
            dump(root / "ui-capabilities.json", host.json("ui_capabilities"))
        game = RuntimeGame(host, adapter, factory)
        game.battle_summaries = summaries
        h = StrategicToolHarness(game, trace.conversation.token_count, 32768, 768)
        h.conversation.system_prompt = (
            "你在打《杀戮尖塔2》，用工具行动。\n每次调用一个工具，读结果再继续。"
        )
        trace.conversation = h.conversation
        while True:
            if game.native_step > 15000:
                raise RuntimeError("whole_game_action_limit_15000")
            s = game.surface()
            if s.terminal:
                break
            if s.phase == "combat":
                begin_battle = getattr(backend, "begin_battle", None)
                if callable(begin_battle):
                    begin_battle()
                entry = host.json("capture_poll")
                event(
                    "combat_entry",
                    state=game.row["state"],
                    capture=entry,
                    executor=executor,
                    observation_format=env.ROLES[role][1],
                )
                while (
                    host.last_obs.in_combat
                    and not host.last_obs.done
                    and not host.last_obs.stuck
                ):
                    if game.native_step >= 15000:
                        dump(root / "action-limit-state.json", host.json("state"))
                        raise RuntimeError("whole_game_action_limit_15000")
                    obs = host.last_obs
                    native_choices = current_choices = None
                    if not a.diagnostic_keep_strategic_tools and not getattr(
                        backend, "native_tools", False
                    ):
                        obs, native_choices, current_choices = combat_observation(host)
                    if (
                        a.diagnostic_stop is not None
                        and game.native_step >= a.diagnostic_stop
                    ):
                        before_state = host.json("state")
                        fresh = host.obs({"op": "strategic_observation"})
                        fields = (
                            "header",
                            "tok_ints",
                            "tok_feats",
                            "cand_ints",
                            "cand_feats",
                        )
                        public = host.json("strategic_public")
                        host.json("strategic_tools_disable")
                        native = host.obs({"op": "strategic_observation"})
                        dump(
                            root / "diagnostic-stop.json",
                            {
                                "state": before_state,
                                "cached": {k: getattr(obs, k).tolist() for k in fields},
                                "cached_labels": obs.labels,
                                "fresh": {
                                    k: getattr(fresh, k).tolist() for k in fields
                                },
                                "fresh_labels": fresh.labels,
                                "native": {
                                    k: getattr(native, k).tolist() for k in fields
                                },
                                "native_labels": native.labels,
                                "public": public,
                            },
                        )
                        raise RuntimeError("diagnostic_stop")
                    decision = backend.choose(
                        obs,
                        {
                            "character": role,
                            "native_step": game.native_step,
                            "room": game.row["state"].get("run", {}).get("room"),
                        },
                    )
                    policy_action = decision.action
                    action = (
                        bind_action(policy_action, native_choices, current_choices)
                        if native_choices is not None
                        else policy_action
                    )
                    before = game.native_step
                    if int(obs.cand_ints[policy_action][0]) == 3:
                        active = host.json("capture_poll").get("active_id")
                        if active is not None:
                            potion_counts[str(active)] += 1
                    selected = (
                        obs.labels[policy_action]
                        if hasattr(obs, "labels") and len(obs.labels) > policy_action
                        else None
                    )
                    next_obs = host.obs({"op": "step", "action": action})
                    game.native_step += 1
                    combat_steps += 1
                    event(
                        "combat_action",
                        native_step=before,
                        action=action,
                        policy_action=policy_action,
                        legacy_actions=obs.num_actions,
                        label=selected,
                        hp=obs.hp,
                        next_hp=next_obs.hp,
                        executor=decision.executor,
                    )
                finish_backend = getattr(backend, "finish", None)
                if callable(finish_backend):
                    finish_backend()
                out = host.json("capture_poll")
                host.json("strategic_tools_enable")
                host.obs({"op": "strategic_observation"})
                game.refresh()
                event(
                    "combat_outcome",
                    state=game.row["state"],
                    capture=out,
                    executor=executor,
                )
                save_view()
                if host.last_obs.stuck:
                    raise RuntimeError("native_combat_stuck")
                continue
            owner = trace.room(game)
            game.record_automatic = True
            try:
                request = h.request()
            finally:
                game.record_automatic = False
            sync(owner)
            if request is None:
                continue
            s = game.surface()
            room = repr(s.room)
            page = (room, s.phase, game.native_step)
            if a.policy == "llm" and (
                room_bad[room] >= 6 or room_requests[room] >= a.room_requests
            ):
                fallback("连续6次非法" if room_bad[room] >= 6 else "本房间模型请求上限")
                room_bad[room] = 0
                continue
            if a.policy == "replay":
                consume_replay_auto()
                if replay_cursor >= len(replay):
                    raise RuntimeError("老师工具调用提前用尽")
                item = replay[replay_cursor]
                replay_cursor += 1
                name, args = item["name"], item["arguments"]
                result = call(name, args)
                if result.reason == INVALID:
                    raise RuntimeError("老师工具回放非法：" + result.text())
                continue
            if a.policy == "random":
                if a.exercise_queries and not query_tools_exercised:
                    call("查看", {"对象": "牌组"})
                    call("百科", {"关键词": "打击"})
                    query_tools_exercised = True
                if a.exercise_queries and not potion_tool_exercised:
                    potion_index = next((i for i, action in enumerate(s.actions) if action["action"] == "discard_potion"), None)
                    if potion_index is not None:
                        name, args = as_call(game, potion_index)
                        result = call(name, args)
                        if result.reason == INVALID:
                            raise RuntimeError("脚本合法弃药动作未能通过药水工具")
                        potion_tool_exercised = True
                        continue
                candidates = [
                    i
                    for i, action in enumerate(s.actions)
                    if action["action"] != "discard_potion"
                ]
                rng.shuffle(candidates)
                legal = False
                for i in candidates:
                    try:
                        name, args = as_call(game, i)
                    except (ValueError, IndexError, KeyError):
                        continue
                    result = call(name, args)
                    if result.reason != INVALID:
                        legal = True
                        break
                if not legal:
                    raise RuntimeError("随机合法策略找不到可执行工具")
                continue
            model_requests += 1
            room_requests[room] += 1
            page_requests[s.phase] += 1
            request_id = model_requests
            rawcalls.write(
                json.dumps(
                    {
                        "kind": "request",
                        "id": request_id,
                        "room": s.room,
                        "phase": s.phase,
                        **request,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            began = time.monotonic()
            raw = None
            parse_error = None
            message = None
            tc = None
            assert client is not None
            try:
                response = client.client.chat.completions.create(
                    model=a.model,
                    messages=request["messages"],
                    tools=request["tools"],
                    tool_choice="auto",
                    parallel_tool_calls=False,
                    max_tokens=768,
                    temperature=0,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                raw = response.model_dump()
                message = raw["choices"][0]["message"]
                if raw.get("usage"):
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        usage[k] += raw["usage"].get(k) or 0
                    usage["reasoning_tokens"] += (
                        raw["usage"].get("completion_tokens_details") or {}
                    ).get("reasoning_tokens") or 0
                calls = message.get("tool_calls") or []
                if calls:
                    tc = calls[0]
                    name = tc["function"]["name"]
                    arguments = tc["function"]["arguments"]
                    args = json.loads(arguments)
                else:
                    parse_error = "没有工具调用"
                    name, args = "__没有工具调用__", {}
            except Exception as exc:  # noqa: BLE001 — 模型接口和参数错误逐次记录并返回
                parse_error = type(exc).__name__ + ":" + str(exc)
                name, args = "__调用解析失败__", {}
            elapsed = time.monotonic() - began
            request_seconds += elapsed
            rawcalls.write(
                json.dumps(
                    {
                        "kind": "response",
                        "id": request_id,
                        "seconds": elapsed,
                        "raw": raw,
                        "parse_error": parse_error,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if parse_error:
                owner = trace.room(game)
                result = parsing_failure(h, game, message, parse_error)
                sync(owner)
                save_view()
                event("parse_error", error=parse_error, result=asdict(result))
                error_type = (
                    "参数JSON错误"
                    if isinstance(parse_error, str) and "JSON" in parse_error
                    else "无工具调用或接口错误"
                )
            else:
                assert tc is not None and message is not None
                result = call(
                    name,
                    args,
                    call_id=tc["id"],
                    arguments=arguments,
                    raw_message=message,
                )
                error_type = "工具名或参数/当前动作非法"
                if len(message.get("tool_calls") or []) > 1:
                    h.conversation.messages[-2]["tool_calls"] = message["tool_calls"]
                    for tail in message["tool_calls"][1:]:
                        h.conversation.tool_result(
                            "本次仅执行首个工具；请依据新的停点重新决定。", tail["id"]
                        )
            valid = result.reason != INVALID and parse_error is None
            is_first = page not in first
            if is_first:
                first[page] = valid
            room_bad[room] = 0 if valid else room_bad[room] + 1
            if not valid:
                invalid[error_type + "：" + result.text()] += 1
            event(
                "model_result",
                id=request_id,
                valid=valid,
                first_for_page=is_first,
                parse_error=parse_error,
                seconds=elapsed,
            )
        if a.policy == "replay":
            consume_replay_auto()
        if isinstance(backend, RecordedAlphaDefect):
            backend.verify_complete()
        # native_status只描述当前CombatRoom；整局结局由run观察与战果记录判断。
        terminal_state = host.json("state")
        dump(root / "terminal-state.json", terminal_state)
        end = host.json("strategic_public")
        dump(root / "terminal-public.json", end)
        expected = (
            json.loads((env.W / "out/baseline" / key / "result.json").read_text())
            if (env.W / "out/baseline" / key / "result.json").exists()
            else None
        )
        result = {
            "complete": True,
            "host_mode": "strategic_tools_everywhere_DIAGNOSTIC"
            if a.diagnostic_keep_strategic_tools
            else "native_combat_observation_tool_world",
            "policy": a.policy,
            "combat_executor": executor,
            **job,
            "win": bool(host.last_obs.victory),
            "floor": host.last_obs.floor,
            "stuck": bool(host.last_obs.stuck),
            "native_steps": game.native_step,
            "combat_steps": combat_steps,
            "combat_records": getattr(backend, "records", []),
            "tool_calls": total_calls,
            "model_requests": model_requests,
            "page_requests": dict(page_requests),
            "first_legal": sum(first.values()),
            "first_pages": len(first),
            "invalid_requests": sum(invalid.values()),
            "invalid_types": dict(invalid),
            "fallbacks": fallbacks,
            "usage": dict(usage),
            "request_seconds": request_seconds,
            "seconds": time.monotonic() - start,
            "baseline": expected,
            "terminal_state": terminal_state,
            "replay_calls_consumed": sum(
                item["role"] == "assistant" for item in replay[:replay_cursor]
            ),
            "replay_calls_expected": sum(
                item["role"] == "assistant" for item in replay
            ),
            "replay_turns_consumed": replay_cursor,
            "replay_turns_expected": len(replay),
        }
        if a.policy == "replay":
            result["replay_equal"] = (
                expected is not None
                and (result["win"], result["floor"])
                == (expected["win"], expected["floor"])
                and replay_cursor == len(replay)
            )
        save_view()
        dump(root / "result.json", result)
        event("terminal", result=result)
        print(
            key,
            a.policy,
            "win",
            result["win"],
            "floor",
            result["floor"],
            "requests",
            model_requests,
            flush=True,
        )
    except BaseException as exc:
        event("failure", type=type(exc).__name__, error=str(exc))
        dump(
            root / "failure.json",
            {
                "type": type(exc).__name__,
                "error": str(exc),
                "native_step": game.native_step if game else None,
            },
        )
        raise
    finally:
        close_backend = getattr(backend, "close", None)
        if callable(close_backend):
            close_backend()
        host.close()
        events.close()
        rawcalls.close()
        states.close()
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
