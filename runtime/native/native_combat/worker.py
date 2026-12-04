"""独立CPU战斗harness进程；与局外Python包隔离，stdout仅传宿主执行协议。"""

# ruff: noqa: BLE001 — 协议边界逐项记录异常，战斗失败整场退回。
from __future__ import annotations

import copy
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from bridge import NativeCombat
from harness.combat import Step
from harness.policies import OpenAIPolicy, Reply
from harness.tools import REGISTRY, dispatch
from scripts.combat_turn_preview import SYSTEM, tool_arguments, tool_call


def send(record):
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def receive():
    line = sys.stdin.readline()
    if not line:
        raise EOFError("主进程断开")
    return json.loads(line)


def script_policy(game, number):
    legal = list(game.board.legal)
    key = next((k for k in legal if k[0] == "play"), legal[0])
    name, args, _ = tool_arguments(
        [cast(Step, SimpleNamespace(key=key, before=game.board))]
    )
    return Reply(
        {"role": "assistant", "tool_calls": [tool_call(name, args, f"call_{number}")]},
        (name, args),
    ), {"scripted": True}


def rollout(game, policy, messages, tools, number, root):
    from import_state import COMBAT_ROOT
    from scripts.combat_diag import depth as d
    from scripts.combat_diag import honest as h
    from scripts.combat_diag import program as p

    if (COMBAT_ROOT / "leaf-nets").is_dir():
        p.p.NETS = COMBAT_ROOT / "leaf-nets"
    from rl.combat import iteration_life as life
    from rl.combat.iteration_life import item, norm

    # 药水价格固定取独立渲染目录，保持与启动工作目录无关。
    potions = COMBAT_ROOT / "gamedb/v0.111.0/potions.json"
    if life.POTIONS != potions:
        life.POTIONS = potions
        life.prices.cache_clear()
    h.OUT = Path(root) / "program"
    h.OUT.mkdir(parents=True, exist_ok=True)
    if not hasattr(game, "depth_life"):
        game.depth_life = d.attach(
            game, [item(norm(v), True) for v in game.board.raw["player"]["potions"]]
        )
    with ThreadPoolExecutor(max_workers=8) as pool:
        candidates = list(
            pool.map(lambda i: policy(messages, tools, number * 8 + i), range(8))
        )
    public = h.digest(messages)
    seeds = [h.seed("beliefdraw", public, 0, w) for w in range(4)]
    leaf = h.seed("leaf-policy", public, 0)
    # 在纯Rust副本上推演，8×4世界顺序执行；真实宿主不参与评分。
    from harness.combat import Combat

    class Simulation(Combat):
        depth_life: SimpleNamespace

    simulation = Simulation(game.rm.inner.clone(), game.row)
    simulation.board.page.player_start = game.board.page.player_start
    simulation.board.page.hp_lost = game.board.page.hp_lost
    simulation.board.page.last_moves = game.board.page.last_moves.copy()
    simulation.board.page.combat_start = game.board.page.combat_start
    simulation.depth_life = SimpleNamespace(belt=copy.deepcopy(game.depth_life.belt))
    worlds = {
        i: [p.evaluate(simulation, r, seeds[w], leaf, "R贪心") for w in range(4)]
        for i, (r, _) in enumerate(candidates)
    }
    scores = {
        i: tuple(sum(d.score(v, True)[j] for v in values) / 4 for j in range(4))
        for i, values in worlds.items()
    }
    selected = max(range(8), key=lambda i: scores[i])
    reply, wire = candidates[selected]
    return reply, {
        **wire,
        "proposal_usages": [r.usage for r, _ in candidates],
        "proposal_worlds": worlds,
        "proposal_scores": scores,
        "chosen": selected,
        "proposal_wires": [w for _, w in candidates],
    }


def fight(config):
    def execute(action):
        send({"kind": "execute", "action": action})
        response = receive()
        if response.get("kind") == "abort":
            raise RuntimeError(response["reason"])
        return response

    game = NativeCombat(config["board"], config["context"], execute)
    path = Path(config["out"])
    path.mkdir(parents=True, exist_ok=True)
    policy = None
    proposal_policy = None
    meter_lock = threading.Lock()

    def measured(base):
        def call(messages, tools, number):
            begin = time.time()
            reply = None
            error = None
            try:
                reply, wire = base(messages, tools, number)
                return reply, wire
            except Exception as exc:
                error = type(exc).__name__ + ":" + str(exc)
                raise
            finally:
                record = {
                    "number": number,
                    "started": begin,
                    "seconds": time.time() - begin,
                    "usage": reply.usage if reply is not None else None,
                    "error": error,
                }
                with meter_lock, (path / "model-attempts.jsonl").open("a") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")

        return call

    if not config.get("scripted"):
        from eval.llm_client import OpenAIClient

        client = OpenAIClient(
            model=config["model"],
            base_url=config["endpoint"],
            api_key=Path(config["key_file"]).read_text().strip(),
            max_tokens=768,
            timeout=240,
        )
        policy = measured(
            OpenAIPolicy(client, temperature=0, template={"enable_thinking": False})
        )
        proposal_policy = measured(
            OpenAIPolicy(
                client, temperature=0.7, top_p=0.95, template={"enable_thinking": False}
            )
        )
    tools = [schema for schema, _ in REGISTRY.values()]
    requests = 0
    forced = []
    started = time.monotonic()
    with (path / "requests.jsonl").open("w", buffering=1) as log:
        for _ in range(300):
            if game.terminal:
                break
            segment = game.segment
            bad = 0
            history = [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": game.board.page.text(game.label(), opening=True),
                },
            ]
            for call_no in range(30):
                requests += 1
                if config["mode"] == "llm+rollout":
                    propose = (
                        (lambda messages, schemas, number: script_policy(game, number))
                        if config.get("scripted")
                        else proposal_policy
                    )
                    assert propose is not None
                    reply, wire = rollout(game, propose, history, tools, requests, path)
                elif config.get("scripted"):
                    reply, wire = script_policy(game, requests)
                else:
                    assert policy is not None
                    reply, wire = policy(history, tools, requests)
                text, stop, applied = dispatch(game, *(reply.call or ("", None)))
                record = {
                    "number": requests,
                    "messages": copy.deepcopy(history),
                    "tools": tools,
                    "assistant": reply.assistant,
                    "call": reply.call,
                    "wire": wire,
                    "usage": reply.usage,
                    "return": text,
                    "stop": stop,
                    "applied": applied,
                }
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                send({"kind": "request_record", "record": record})
                history.append(reply.assistant)
                calls = reply.assistant.get("tool_calls") or []
                history.extend(
                    [
                        {"role": "tool", "tool_call_id": c["id"], "content": text}
                        for c in calls
                    ]
                    if calls
                    else [{"role": "user", "content": text}]
                )
                bad = bad + 1 if stop == "非法动作" or "项不合法" in stop else 0
                if game.terminal or game.segment != segment:
                    break
                if bad >= 6 or call_no == 29:
                    reason = "连续6次不合法" if bad >= 6 else "单回合30次请求上限"
                    if game.board.choice_kind:
                        choice = next(
                            (k for k in game.board.legal if k[0] == "choose"), None
                        )
                        if choice is None:
                            raise RuntimeError("兜底选择没有合法动作")
                        game.advance(choice)
                    text, stop, applied = dispatch(game, "结束回合", {})
                    forced.append(
                        {"reason": reason, "return": text, "applied": applied}
                    )
                    send({"kind": "forced_end_turn", "record": forced[-1]})
                    if not game.terminal and game.segment == segment:
                        raise RuntimeError("兜底结束回合未推进")
                    break
        if not game.terminal:
            raise RuntimeError("战斗300回合上限")
    return {
        "requests": requests,
        "forced": forced,
        "seconds": time.monotonic() - started,
        "outcome": game.outcome(),
    }


def main():
    while True:
        try:
            config = receive()
            if config.get("kind") == "close":
                break
            send({"kind": "finished", "record": fight(config)})
        except EOFError:
            break
        except BaseException as error:
            send(
                {
                    "kind": "fallback",
                    "reason": type(error).__name__ + ":" + str(error),
                    "traceback": traceback.format_exc(),
                }
            )


if __name__ == "__main__":
    main()
