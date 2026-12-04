"""CPU原生合法动作代理与独立停点SFT样本；标注不修改实际对局。"""
# ruff: noqa: BLE001
# 逐页面保存异常及不可用标记，游戏本身的异常仍终止当前对局。

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import random
import re
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_checkpoint as bootstrap

RUNTIME_ROOT = bootstrap.ROOT
from automatic import automatic_native
from replay_checkpoint import canonical, digest
from strategic_tool_trace import ToolTrace
from teacher import ReplayHost, Teacher, current_observation, env, inference


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    tmp.replace(path)


def validate_training_job(job):
    match = re.fullmatch(r"R(80[0-4])_(\d+)", job["seed"])
    roles = ("DEFECT", "REGENT", "SILENT", "IRONCLAD", "NECROBINDER")
    if (
        match is None
        or int(match[2]) < 900000
        or int(match[1]) != 800 + roles.index(job["character"])
    ):
        raise ValueError("仅接受本轮新训练区R800–R804、整数900000起且角色对应的种子")
    if int(hashlib.sha256(job["seed"].encode()).hexdigest(), 16) % 20 == 0:
        raise ValueError("SHA256(seed)%20=0为留出，不能采集")


def collect(job, out, *, annotate, policy, max_steps=15000):
    validate_training_job(job)
    begin = time.monotonic()
    folder = Path(out) / job["key"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        return
    teacher = Teacher(job, folder, with_branches=annotate)
    paired_global = None
    paired_path = (
        Path(out).parent.parent
        / "baseline"
        / Path(out).name
        / job["key"]
        / "initial-global-rng.json"
    )
    if annotate and paired_path.exists():
        paired_global = json.loads(paired_path.read_text())
    host = ReplayHost(
        "actual",
        folder=folder / "hosts",
        capture=folder / "hosts/actual/battles.jsonl",
        global_rng=paired_global,
    )
    write(folder / "initial-global-rng.json", host.initial_global_rng)
    raw_file = gzip.open(folder / "decisions.jsonl.gz", "wt")  # noqa: SIM115 — 在整个执行循环的finally中关闭。
    rng = random.Random("DAgger-proxy-v1:" + job["seed"])
    labels = []
    actions = []
    states = []
    all_states = []
    sample_errors = []
    first_maps = set()
    index = 0
    try:
        host.obs(
            {
                "op": "reset",
                "mode": "run",
                "character": job["character"],
                "ascension": job["ascension"],
                "seed": job["seed"],
                "obs_format": env.ROLES[job["character"]][1],
                "labels": True,
                "snapshots": True,
                "route_summary": True,
                "loop_cut": True,
                "stall_turns": 20,
            }
        )
        # CPU替身使用发布老师的原生菜单语义；样本执行分支使用八工具菜单。
        game = teacher.game(host, enable_tools=False)
        while index < max_steps:
            obs, mapping = current_observation(host)
            if obs.done or obs.stuck:
                break
            choice, probs = inference(teacher.net, obs)
            is_combat = bool(obs.in_combat)
            forced = None
            if not is_combat:
                game.native_step = index
                game.refresh()
                page = game.surface()
                forced = automatic_native(game.row, teacher.adapter, game)
                if forced is not None:
                    if forced not in mapping:
                        raise ValueError("自动动作不在合法候选中")
                    choice = mapping.index(forced)
                raw_file.write(
                    json.dumps(
                        {**game.row, "action": mapping[choice]}, ensure_ascii=False
                    )
                    + "\n"
                )
                raw_file.flush()
                checkpoint_start = time.monotonic()
                checkpoint = host.checkpoint()
                if annotate and forced is None:
                    checkpoint_path = folder / "checkpoints" / f"{index:05d}.json.gz"
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    with gzip.open(checkpoint_path, "wt") as f:
                        f.write(
                            json.dumps(checkpoint, ensure_ascii=False, allow_nan=False)
                        )
                    label_start = checkpoint_start
                    full_route = (
                        page.phase == "map_choice" and obs.act not in first_maps
                    )
                    try:
                        tag = teacher.label(checkpoint, page, full_route=full_route)
                    except Exception as exc:
                        tag = {
                            "label": None,
                            "usable": False,
                            "error": type(exc).__name__ + ":" + str(exc),
                            "traceback": traceback.format_exc(),
                            "source_actions": [],
                            "probabilities": [],
                            "seconds": time.monotonic() - label_start,
                        }
                    if full_route and (tag.get("label") or {}).get("name") == "前往":
                        first_maps.add(obs.act)
                    tag.update(
                        point=len(labels),
                        native_step=index,
                        phase=page.phase,
                        behavior_first_action=mapping[choice],
                        start_digest=checkpoint["digest"],
                    )
                    # 真正执行净调用的结果也保留：独立会话只含当前完整公开页和老师响应。
                    if tag["label"] is not None:
                        try:
                            target = teacher.pool[1].restore_into(checkpoint)
                            sample_game = teacher.game(target, index)
                            recorder = ToolTrace(
                                {**job, "key": job["key"] + f"-point-{len(labels):04d}"}
                            )
                            name = tag["label"]["name"]
                            args = tag["label"]["arguments"]
                            compiled_probabilities = []

                            def selected_probability(
                                owner, command, result=compiled_probabilities
                            ):
                                before, indices = current_observation(owner)
                                greedy, distribution = inference(teacher.net, before)
                                selected = command["action"]
                                result.append(
                                    {
                                        "action": selected,
                                        "probability": distribution[
                                            indices.index(selected)
                                        ]
                                        if selected in indices
                                        else 0.0,
                                        "greedy_action": indices[greedy],
                                        "decision": before.decision.name,
                                    }
                                )

                            target.step_hook = selected_probability
                            response = recorder.call(sample_game, name, args)
                            target.step_hook = None
                            tag["compiled_probabilities"] = compiled_probabilities
                            if response.reason == "invalid":
                                raise ValueError(response.text())
                            sample_dir = folder / "samples" / f"{len(labels):04d}"
                            sample_dir.mkdir(parents=True, exist_ok=True)
                            doc = recorder.document(
                                {"win": None, "floor": obs.floor}, complete=True
                            )
                            for room in doc["rooms"]:
                                room.update(
                                    usable=tag["usable"],
                                    training_usable=tag["usable"],
                                    unusable_reasons=[]
                                    if tag["usable"]
                                    else [tag["error"]],
                                )
                                for turn in room["turns"]:
                                    if turn["role"] == "assistant":
                                        turn.update(
                                            training_usable=tag["usable"],
                                            selected_probabilities=[
                                                p["probability"]
                                                for p in compiled_probabilities
                                            ],
                                            dagger_point=len(labels),
                                        )
                            doc["meta"].update(
                                dagger=True,
                                seed=job["seed"],
                                source_native_step=index,
                                teacher="AlphaDefect greedy",
                                checkpoint_digest=checkpoint["digest"],
                            )
                            write(sample_dir / "viewer.json", doc)
                            tag["sample"] = str(sample_dir / "viewer.json")
                        except Exception as exc:
                            tag.update(
                                usable=False,
                                error="样本执行:" + type(exc).__name__ + ":" + str(exc),
                            )
                            sample_errors.append(tag["error"])
                        finally:
                            teacher.pool[1].step_hook = None
                    after = host.json("strategic_checkpoint")
                    if (
                        canonical(after) != canonical(checkpoint["save"])
                        or host.json("dagger_rng") != checkpoint["global_rng"]
                    ):
                        raise RuntimeError("标注改变了原始对局")
                    tag["original_state_unchanged"] = True
                    tag["total_seconds"] = time.monotonic() - label_start
                    labels.append(tag)
                    write(folder / "labels.json", labels)
                    if len(labels) % 5 == 0:
                        print(
                            job["key"],
                            "labels",
                            len(labels),
                            "floor",
                            obs.floor,
                            "seconds",
                            round(time.monotonic() - begin, 1),
                            flush=True,
                        )
                states.append({"native_step": index, "digest": checkpoint["digest"]})
            actual = choice
            deviated = False
            eligible = not is_combat and forced is None and len(mapping) > 1
            if policy == "proxy" and eligible and rng.random() < 0.3:
                actual = rng.choice([i for i in range(len(mapping)) if i != choice])
                deviated = True
            action = mapping[actual]
            actions.append(
                {
                    "a": action,
                    "combat": is_combat,
                    "probability": probs[actual],
                    "greedy": mapping[choice],
                    "deviated": deviated,
                    "eligible": eligible,
                    "automatic": forced is not None,
                }
            )
            host.obs({"op": "step", "action": action})
            host.json("capture_poll")
            index += 1
            step_state = host.json("state")
            all_states.append(
                {
                    "native_step": index,
                    "digest": hashlib.sha256(
                        json.dumps(
                            {
                                "state": step_state,
                                "global_rng": host.json("dagger_rng"),
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                            allow_nan=False,
                        ).encode()
                    ).hexdigest(),
                }
            )
            if index % 100 == 0:
                write(
                    folder / "progress.json",
                    {
                        "steps": index,
                        "labels": len(labels),
                        "seconds": time.monotonic() - begin,
                        "floor": host.last_obs.floor,
                    },
                )
        state = host.json("state")
        final = host.json("strategic_checkpoint")
        final_global = host.json("dagger_rng")
        write(folder / "terminal-global-rng.json", final_global)
        verified = 0
        failures = []
        if policy == "teacher":
            for tag in labels:
                expected = [a["a"] for a in tag["source_actions"]]
                position = tag["native_step"]
                actual = [a["a"] for a in actions[position : position + len(expected)]]
                equal = bool(expected) and expected == actual
                tag["self_equal"] = equal
                if equal:
                    verified += 1
                else:
                    failures.append(
                        {
                            "point": tag["point"],
                            "native_step": position,
                            "expected": expected,
                            "actual": actual,
                            "error": tag.get("error"),
                        }
                    )
        write(folder / "labels.json", labels)
        write(folder / "actions.json", actions)
        write(folder / "states.json", states)
        write(folder / "all-states.json", all_states)
        write(folder / "terminal.json", state)
        write(folder / "terminal-checkpoint.json", final)
        result = {
            "job": job,
            "policy": policy,
            "annotate": annotate,
            "complete": bool(state.get("over")),
            "win": bool(state.get("won")),
            "stuck": bool(host.last_obs.stuck),
            "floor": host.last_obs.floor,
            "steps": index,
            "labels": len(labels),
            "usable": sum(l["usable"] for l in labels),
            "self_verified": verified,
            "self_failures": failures,
            "seconds": time.monotonic() - begin,
            "label_seconds": sum(l.get("total_seconds", 0) for l in labels),
            "sample_errors": sample_errors,
            "terminal_digest": digest(
                {"save": canonical(final), "global_rng": final_global}
            ),
            "global_rng_paired": paired_global is not None,
            "eligible": sum(a["eligible"] for a in actions),
            "deviations": sum(a["deviated"] for a in actions),
        }
        write(folder / "result.json", result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        raw_file.close()
        host.close()
        teacher.close()


if __name__ == "__main__":

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--annotate", action="store_true")
    p.add_argument("--policy", choices=["teacher", "proxy"], default="proxy")
    p.add_argument("--max-steps", type=int, default=15000)
    p.add_argument(
        "--endpoint", help="以后真实模型接入所用的OpenAI兼容端点；本轮CPU代理不调用端点"
    )
    p.add_argument("--model", default="mixed27b")
    p.add_argument("--api-key-env", default="DAGGER_API_KEY")
    a = p.parse_args()
    job = json.loads(a.job.read_text())
    lock_dir = a.out / job["key"]
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        collect(job, a.out, annotate=a.annotate, policy=a.policy, max_steps=a.max_steps)
