"""用原生宿主回放相同前缀，验证两种调用顺序的净状态；只用CPU。"""

import hashlib
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import Any

from train.sft.unified_diff_extract import LIVE, OUT, TEACHER, WORKERS, lines, load


@lru_cache(maxsize=8)
def native_rows(path):
    return list(lines(path / "decisions.jsonl.gz"))


def canonical(state, details):
    state = json.loads(json.dumps(state))
    run = state.get("run")
    if run:
        for name in ("deck", "relics"):
            run[name] = sorted(run[name], key=lambda x: json.dumps(x, sort_keys=True))
    return {
        "state": state,
        "reward_items": details.get("reward_items"),
        "event_vars": details.get("event_vars"),
        "select_info": details.get("select_info"),
    }


def branch(row, call, which) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path[:0] = [str(LIVE / "project"), str(LIVE / "deps"), str(LIVE / "ours")]
    NativeStrategicAdapter = importlib.import_module(
        "sim.native_strategic"
    ).NativeStrategicAdapter
    NativeStrategicGame = importlib.import_module(
        "sim.native_strategic_game"
    ).NativeStrategicGame
    dispatch = importlib.import_module("sim.strategic_tools").dispatch
    JsonHost = importlib.import_module("strategic_json_host").JsonHost

    path, room_index, turn_index = row["id"][8:].rsplit("/", 2)
    result = load((TEACHER / path).with_name("result.json"))
    native = TEACHER / "native" / result["key"]
    replay = iter(lines(native / "replay.jsonl.gz"))
    header = next(replay)
    tag = hashlib.sha256(row["id"].encode()).hexdigest()[:16] + "-" + which
    host = JsonHost(
        tag,
        dll=LIVE / f"out/strategic-host-v8/{result['profile']}/Sts2Headless.dll",
        root=OUT / "engine-hosts",
    )
    try:
        reset = header.get(
            "reset",
            {
                "op": "reset",
                "mode": "run",
                "character": result["character"],
                "seed": result["seed"],
                "ascension": result["ascension"],
                "obs_format": {
                    "DEFECT": 19,
                    "REGENT": 20,
                    "SILENT": 23,
                    "IRONCLAD": 28,
                    "NECROBINDER": 28,
                }[result["character"]],
                "labels": True,
                "snapshots": True,
                "route_summary": True,
                "loop_cut": result["loop_cut"],
                "stall_turns": result["stall_turns"],
            },
        )
        original = native_rows(native)
        before = next(r for r in original if r["step"] == row["native_step"])
        room = before["state"]["run"]
        entry = next(
            r["step"]
            for r in original
            if all(r["state"]["run"][k] == room[k] for k in ("act", "floor", "coord"))
        )
        reward_pages = {"REWARDS", "CARD_REWARD", "CARD_SELECT", "BUNDLE"}
        if row["page"] in reward_pages:
            same_room = [
                r for r in original if entry <= r["step"] <= row["native_step"]
            ]
            barrier = max(
                (r["step"] + 1 for r in same_room if r["decision"] not in reward_pages),
                default=entry,
            )
            entry = next(r["step"] for r in same_room if r["step"] >= barrier)
        toggle = max(0, entry - 1)
        host.obs(reset)
        for i in range(entry):
            if i == toggle:
                host.json("strategic_tools_enable")
                host.obs({"op": "strategic_observation"})
            host.obs({"op": "step", "action": next(replay)["a"]})
        if entry == 0:
            host.json("strategic_tools_enable")
            host.obs({"op": "strategic_observation"})
        adapter = NativeStrategicAdapter(LIVE / "out/game/res/localization/zhs")
        game = NativeStrategicGame(
            host,
            adapter,
            lambda n: host.public_row(
                result["key"],
                result["character"],
                result["ascension"],
                result["seed"],
                n,
            ),
        )
        game.native_step = entry
        game.refresh()
        dialogue = load(TEACHER / path)
        for turn in dialogue["rooms"][int(room_index)]["turns"][: int(turn_index)]:
            if (
                turn["role"] == "assistant"
                and turn.get("native_steps")
                and turn["native_steps"][0] >= entry
            ):
                previous = turn.get("call") or json.loads(turn["text"])
                outcome = dispatch(game, previous["name"], previous["arguments"])
                if outcome.reason == "下一项不合法":
                    raise ValueError("房内老师前置调用无法重放")
        initial_state = host.json("state")
        initial_row = game.row
        response = dispatch(game, call["name"], call["arguments"])
        state = host.json("state")
        details = host.json("strategic_public")
        return {
            "signature": canonical(state, details),
            "reason": response.reason,
            "applied": len(response.applied),
            "response": response.result,
            "initial_state": initial_state,
            "initial_row": initial_row,
        }
    finally:
        host.close()


def one(row):
    file = (
        OUT
        / "engine-equivalence-v2"
        / (hashlib.sha256(row["id"].encode()).hexdigest() + ".json")
    )
    if (
        file.exists()
        and "error" not in load(file)
        and load(file).get("validated")
        and load(file).get("entry_tools_mode")
        and (
            int(row["id"].rsplit("/", 1)[-1]) <= 1
            or load(file).get("history_replayed") == 2
        )
    ):
        return load(file)
    try:
        gold = branch(row, row["gold"], "teacher")
        model = branch(row, row["model"], "model")
        valid = gold["applied"] > 0 and gold["reason"] != "下一项不合法"
        result = {
            "id": row["id"],
            "equivalent": valid and gold["signature"] == model["signature"],
            "validated": valid,
            "entry_tools_mode": True,
            "history_replayed": 2,
            "gold_reason": gold["reason"],
            "model_reason": model["reason"],
            "method": "同原生动作前缀双分支回放；保留随机计数，牌组与遗物按集合比较",
        }
    except (
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OSError,
    ) as exc:
        result = {
            "id": row["id"],
            "validated": False,
            "equivalent": False,
            "error": type(exc).__name__ + ":" + str(exc),
        }
    file.write_text(json.dumps(result, ensure_ascii=False) + "\n")
    return result


def main():
    (OUT / "engine-equivalence-v2").mkdir(exist_ok=True)
    records = [
        r
        for r in lines(OUT / "holdout.jsonl")
        if r.get("engine_candidate") and not r["equivalent"]
    ]
    print("需验证", len(records), flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, r in enumerate(pool.map(one, records)):
            if i % 10 == 0:
                print(i + 1, r.get("error", "已核验"), flush=True)


if __name__ == "__main__":
    main()
