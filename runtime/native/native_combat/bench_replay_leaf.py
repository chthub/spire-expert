"""同宿主存档随机流＋完整动作重放的复制/贪心开销；原地快照仅用于保护诊断主线。"""

from __future__ import annotations

from release_config import path as release_path

import copy
import json
import os
import time
from collections import Counter
from pathlib import Path

import replay_failure as replay
from combat_backends import AlphaDefectBackend
from native_legacy_combat import bind_action, observation

ROOT = release_path('BENCH_REPLAY_LEAF_LOCAL_NATIVE', 'local/native')
BASE = replay.JsonHost


class ReplayLeafHost(BASE):
    def __init__(self, *args, **kwargs):
        self.record = False
        self.tape = []
        self.samples = []
        self.counts = Counter()
        self.steps = 0
        kwargs["dll"] = ROOT / "release/Sts2Headless.dll"
        kwargs["capture"] = None
        super().__init__(*args, **kwargs)
        self.initial_rng = self.json("dagger_rng")
        self.alpha = AlphaDefectBackend("REGENT")
        self.record = True

    def request(self, args):
        if self.record and args["op"] in {
            "reset",
            "step",
            "strategic_tools_enable",
            "strategic_tools_disable",
            "reseed",
            "branch",
        }:
            self.tape.append(copy.deepcopy(args))
        return super().request(args)

    def obs(self, request):
        old = getattr(self, "last_obs", None)
        if request.get("op") != "step" or old is None or not old.in_combat:
            return super().obs(request)
        self.steps += 1
        before = self.json("native_board")
        choice = before.get("native_choice") or {}
        category = choice.get("source_model") or ("generated" if choice else "normal")
        selected = (
            (category == "ENTROPY_POWER" and self.counts[category] < 1)
            or (category == "BEGONE" and self.counts[category] < 1)
            or (not choice and self.steps % 83 == 0 and self.counts[category] < 2)
        )
        if selected:
            tape = copy.deepcopy(self.tape)
            rng = self.json("dagger_rng")
            self.json("copy_snapshot")
            self.record = False
            try:
                start = time.perf_counter()
                self.request({"op": "dagger_rng_restore", "value": self.initial_rng})
                for command in tape:
                    if command["op"] in {"reset", "step", "reseed", "branch"}:
                        super().obs(command)
                    else:
                        self.request(command)
                copy_s = time.perf_counter() - start
                copied = self.json("native_board")
                copied_rng = self.json("dagger_rng")
                if before != copied or rng != copied_rng:
                    (ROOT / "replay-leaf-failure.json").write_text(
                        json.dumps(
                            {
                                "before": before,
                                "copied": copied,
                                "rng": rng,
                                "copied_rng": copied_rng,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    raise AssertionError("保存随机流后从头重放未恢复相同局面")
                start = time.perf_counter()
                n = 0
                potions = 0
                while (
                    self.last_obs.in_combat
                    and not self.last_obs.done
                    and not self.last_obs.stuck
                    and n < 512
                ):
                    obs, native, current = observation(self)
                    decision = self.alpha.choose(obs, {})
                    idx = bind_action(decision.action, native, current)
                    if self.last_obs.labels and self.last_obs.labels[idx].startswith(
                        "用 "
                    ):
                        potions += 1
                    super().obs({"op": "step", "action": idx})
                    n += 1
                leaf_s = time.perf_counter() - start
                hp = int(self.last_obs.hp)
                finished = not bool(self.last_obs.in_combat)
                super().obs({"op": "copy_restore"})
                unchanged = before == self.json("native_board") and rng == self.json(
                    "dagger_rng"
                )
                if not unchanged:
                    raise AssertionError("重放推演后的诊断主线恢复不一致")
                sample = {
                    "step": self.steps,
                    "category": category,
                    "prefix_commands": len(tape),
                    "copy_rpc_s": copy_s,
                    "rollout_s": leaf_s,
                    "leaf_actions": n,
                    "leaf_hp": hp,
                    "completed": finished,
                    "active_potions": potions,
                    "original_unchanged": unchanged,
                    "world": "diagnostic-original-rng",
                }
                self.samples.append(sample)
                self.counts[category] += 1
                (ROOT / "replay-leaf-bench.json").write_text(
                    json.dumps(
                        {"complete": False, "samples": self.samples},
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n"
                )
                print(json.dumps(sample), flush=True)
            finally:
                self.record = True
        return super().obs(request)

    def close(self):
        try:
            super().close()
        finally:
            (ROOT / "replay-leaf-bench.json").write_text(
                json.dumps(
                    {"complete": False, "samples": self.samples},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    (ROOT / "replay-leaf-bench.pid").write_text(str(os.getpid()) + "\n")
    replay.JsonHost = ReplayLeafHost
    replay.main()
    path = ROOT / "replay-leaf-bench.json"
    report = json.loads(path.read_text())
    report["complete"] = True
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
