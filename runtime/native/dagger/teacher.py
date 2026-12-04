"""从实际局面分支推演，复用现有原生动作→净工具编译器。"""
# ruff: noqa: BLE001
# 编译器的所有异常逐条落盘并禁用相应标签，保留未知界面的证据。

from __future__ import annotations

import gzip
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_checkpoint as bootstrap

RUNTIME_ROOT = bootstrap.ROOT
import strategic_reward_pair as pair
from automatic import automatic_native
from replay_checkpoint import ROOT, ReplayHost, env
from sim.native_strategic import NativeStrategicAdapter
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_tools import INVALID, dispatch
from strategic_generic_plan import generic_call

from sim.mapfmt import room_label


def inference(net, obs):
    import numpy as np
    import torch
    from sts2rl.features import Ragged, collate_ragged

    assert not obs.tok_priv.any()
    assert not any(int(t[0]) in {17, 20} for t in obs.tok_ints)
    with torch.inference_mode():
        batch = collate_ragged(
            Ragged.from_obs([obs], np.array([1])), attend=net.cfg.macro_attend
        ).to("cpu")
        logits, _ = net(batch)
        scores = logits[0, : obs.num_actions].float()
        p = torch.softmax(scores, -1).tolist()
        return int(scores.argmax().item()), p


def current_observation(host):
    obs = host.obs({"op": "strategic_observation"})
    # 选牌时只给发布网络原生候选；追加的局外药水不属于原观察接口。
    if int(obs.decision) == 2:
        from copy import copy as shallow

        keep = [i for i, a in enumerate(obs.cand_ints) if int(a[0]) not in {3, 4}]
        native = shallow(obs)
        native.header = obs.header.copy()
        native.header[3] = len(keep)
        native.cand_ints = obs.cand_ints[keep].copy()
        native.cand_feats = obs.cand_feats[keep].copy()
        native.labels = [obs.labels[i] for i in keep] if obs.labels else []
        return native, keep
    return obs, list(range(obs.num_actions))


class Teacher:
    def __init__(self, job, folder, *, with_branches=True):
        self.job = job
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        import torch

        torch.manual_seed(0)
        self.net = env.load_network(job["character"])
        self.adapter = NativeStrategicAdapter(
            ROOT / "out/game/res/localization/zhs",
            vocabulary=tuple(
                (ROOT / f"out/strategic-host-v8/{env.PROFILE}/catalog/vocab.txt")
                .read_text()
                .splitlines()
            ),
        )
        self.pool = (
            [
                ReplayHost("pool-" + str(i), folder=self.folder / "hosts")
                for i in range(2)
            ]
            if with_branches
            else []
        )
        self.counter = 0

    def game(self, host, step=0, *, enable_tools=True):
        j = self.job
        result = NativeStrategicGame(
            host if enable_tools else None,
            self.adapter,
            lambda n: host.public_row(
                j["key"], j["character"], j["ascension"], j["seed"], n, tool_mode=True
            ),
        )
        result.native_step = step
        return result

    def close(self):
        for host in self.pool:
            host.close()

    def label(self, checkpoint, page, *, full_route=False):
        start = time.monotonic()
        self.counter += 1
        source = self.pool[0].restore_into(checkpoint)
        # 老师按发布网络的原生菜单推演，跳过牌奖表示本次不再尝试该牌奖。
        source.json("strategic_tools_disable")
        source.obs({"op": "strategic_observation"})
        restore_time = time.monotonic() - start
        initial_state = source.json("state")
        original_act = source.last_obs.act
        initial_row = source.public_row(
            self.job["key"],
            self.job["character"],
            self.job["ascension"],
            self.job["seed"],
            0,
            tool_mode=True,
        )
        rows = []
        replay = []
        probabilities = []
        route = []
        boundary = False
        phase = page.phase
        for step in range(6000 if full_route else 100):
            obs, mapping = current_observation(source)
            state = source.json("state")
            if obs.done or obs.stuck:
                boundary = True
                break
            if full_route:
                if obs.act != original_act:
                    boundary = True
                    break
            elif step:
                current = str(state["decision"])
                if obs.in_combat or state.get("run", {}).get(
                    "coord"
                ) != initial_state.get("run", {}).get("coord"):
                    boundary = True
                    break
                if phase in {"rewards", "card_reward"} and current not in {
                    "Rewards",
                    "CardReward",
                    "CardSelect",
                }:
                    boundary = True
                    break
                if phase == "shop" and current not in {
                    "Shop",
                    "CardSelect",
                    "Rewards",
                    "CardReward",
                    "Bundle",
                }:
                    boundary = True
                    break
                if phase == "rest_site" and current not in {
                    "RestSite",
                    "CardSelect",
                    "Rewards",
                    "CardReward",
                }:
                    boundary = True
                    break
                if phase not in {"shop", "rest_site", "rewards", "card_reward"}:
                    boundary = True
                    break
            selected, p = inference(self.net, obs)
            actual = mapping[selected]
            forced = None
            if not obs.in_combat:
                row = source.public_row(
                    self.job["key"],
                    self.job["character"],
                    self.job["ascension"],
                    self.job["seed"],
                    step,
                    tool_mode=True,
                )
                forced = automatic_native(row, self.adapter)
                if forced is not None:
                    if forced not in mapping:
                        raise ValueError("共用自动动作不在原生候选中")
                    actual = forced
                    selected = mapping.index(actual)
                row["action"] = actual
                rows.append(row)
                if str(state["decision"]) == "Map":
                    choice = state["choices"][actual]
                    if choice[0] == "map":
                        graph = self.adapter.graph(initial_row, set())
                        coord = (int(choice[2]), int(choice[1]))
                        route.append(room_label(graph.nodes[coord].kind, coord))
            probabilities.append(
                {
                    "step": step,
                    "action": actual,
                    "native_action": selected,
                    "probability": p[selected],
                    "decision": obs.decision.name,
                    "combat": bool(obs.in_combat),
                    "automatic": forced is not None,
                }
            )
            replay.append(
                {"a": actual, "combat": bool(obs.in_combat), "d": int(obs.decision)}
            )
            source.obs({"op": "step", "action": actual})
        terminal = source.json("state")
        expected = source.json("strategic_checkpoint")
        rollout_time = time.monotonic() - start - restore_time
        label = None
        error = None
        compile_audit = None
        if full_route:
            if route:
                label = {"name": "前往", "arguments": {"路线": route}}
                if rows and rows[0]["state"]["choices"][rows[0]["action"]][0] != "map":
                    target = self.pool[1].restore_into(checkpoint)
                    game = self.game(target)
                    name, args, _, _, _ = generic_call(
                        game, rows[0], rows, self.adapter
                    )
                    label = {"name": name, "arguments": args}
            else:
                error = "选路推演未产生地图移动"
            if not (route and route[-1].startswith("首领(")):
                error = "老师未到本幕结尾，路线仅有实际走过的前缀"
        elif not rows:
            error = "当前页没有可编译的老师原生动作"
        elif phase not in {"shop", "rewards", "card_reward"}:
            target = self.pool[1].restore_into(checkpoint)
            game = self.game(target)
            try:
                name, args, _, _, _ = generic_call(game, rows[0], rows, self.adapter)
                if name is None:
                    raise ValueError("当前页编译成自动动作")
                from sim.strategic_card_refs import named_arguments

                args = named_arguments(game.surface(), name, args)
                response = dispatch(game, name, args)
                if response.reason == INVALID:
                    raise ValueError(response.text())
                label = {"name": name, "arguments": args}
            except Exception as exc:
                error = type(exc).__name__ + ":" + str(exc)
        else:
            # 编译器原样使用，仅把它的两条独立宿主起点换成当前动作检查点。
            key = f"{self.job['key']}-point-{self.counter}"
            work = self.folder / "compile"
            raw = work / "source/raw" / key
            raw.mkdir(parents=True, exist_ok=True)
            with gzip.open(raw / "replay.jsonl.gz", "wt") as f:
                f.write(json.dumps({"win": None}) + "\n")
                for r in replay:
                    f.write(json.dumps(r) + "\n")
            with gzip.open(raw / "decisions.jsonl.gz", "wt") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            (raw / "battles.jsonl").write_text("")
            (raw / "result.json").write_text(
                json.dumps(
                    {"win": None, "floor": source.last_obs.floor, "active_potions": {}}
                )
            )
            pool = self.pool
            prefix = checkpoint

            class Proxy:
                def __init__(self, key, **kwargs):
                    self.slot = 0 if "pair-original" in key else 1
                    self.host = pool[self.slot]

                def obs(self, args):
                    if args.get("op") == "reset":
                        self.host.restore_into(prefix)
                        if self.slot == 0:
                            self.host.json("strategic_tools_disable")
                            self.host.obs({"op": "strategic_observation"})
                        return self.host.last_obs
                    return self.host.obs(args)

                def __getattr__(self, key):
                    return getattr(self.host, key)

                def close(self):
                    pass

            previous = pair.JsonHost
            pair.JsonHost = Proxy
            try:
                job = {
                    **self.job,
                    "key": key,
                    "replay": str(raw / "replay.jsonl.gz"),
                    "host_dll": str(
                        ROOT / f"out/strategic-host-v8/{env.PROFILE}/Sts2Headless.dll"
                    ),
                }
                result = pair.run_job(
                    job, work / "source", work / "compiled", ("REWARDS", "SHOP"), True
                )
                doc = json.loads((work / "compiled" / key / "viewer.json").read_text())
                turns = [
                    turn
                    for room in doc["rooms"]
                    for turn in room["turns"]
                    if turn["role"] == "assistant"
                ]
                compile_audit = result
                if turns:
                    label = json.loads(turns[0]["text"])
                if (
                    result.get("status") == "error"
                    or result.get("different")
                    or result.get("resets")
                    or result.get("final_differences")
                ):
                    error = "净工具编译未通过完整存档对拍"
                if not turns:
                    error = error or "本页只产生自动步骤"
            except Exception as exc:
                error = type(exc).__name__ + ":" + str(exc)
            finally:
                pair.JsonHost = previous
            if error:
                diagnostic = self.folder / "compile-errors" / str(self.counter)
                diagnostic.parent.mkdir(parents=True, exist_ok=True)
                if diagnostic.exists():
                    shutil.rmtree(diagnostic)
                shutil.move(str(work), str(diagnostic))
                if (
                    phase in {"rewards", "card_reward"}
                    and terminal.get("run") is not None
                ):
                    # 先跳牌再领取其余奖品时，直接编译净结果，避免停在尚未返回的牌奖页。
                    try:
                        target = self.pool[1].restore_into(checkpoint)
                        game = self.game(target)
                        arguments = pair.net_reward_arguments(
                            game.row, rows, terminal["run"]
                        )
                        response = dispatch(game, "奖励", arguments)
                        from replay_checkpoint import canonical

                        if response.reason != INVALID and canonical(
                            target.json("strategic_checkpoint")
                        ) == canonical(expected):
                            label = {"name": "奖励", "arguments": arguments}
                            compile_audit = {
                                "initial": compile_audit,
                                "net_fallback_equal": True,
                                "diagnostic": str(diagnostic),
                            }
                            error = None
                    except Exception as fallback_error:
                        compile_audit = {
                            "initial": compile_audit,
                            "net_fallback_error": repr(fallback_error),
                            "diagnostic": str(diagnostic),
                        }
            else:
                shutil.rmtree(work)
        elapsed = time.monotonic() - start
        return {
            "label": label,
            "usable": label is not None and error is None,
            "error": error,
            "source_actions": replay,
            "probabilities": probabilities,
            "route": full_route,
            "route_label": {"name": "前往", "arguments": {"路线": route}}
            if full_route and route
            else None,
            "restore_seconds": restore_time,
            "rollout_seconds": rollout_time,
            "seconds": elapsed,
            "compile_audit": compile_audit,
            "expected_digest": __import__("replay_checkpoint").digest(expected),
            "start_digest": checkpoint["digest"],
            "boundary": boundary,
        }
