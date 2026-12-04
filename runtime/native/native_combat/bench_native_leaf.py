"""原地复制＋原生AlphaDefect完整战斗推演开销；此处原随机流只作诊断，不作NOSL验收。"""

from __future__ import annotations

from release_config import path as release_path

import json
import os
import time
from collections import Counter
from pathlib import Path

import replay_failure as replay
from combat_backends import AlphaDefectBackend
from native_legacy_combat import bind_action, observation

ROOT = release_path('BENCH_NATIVE_LEAF_LOCAL_NATIVE', 'local/native')
BASE = replay.JsonHost


class LeafHost(BASE):
    def __init__(self, *args, **kwargs):
        kwargs["dll"] = ROOT / "release/Sts2Headless.dll"
        kwargs["capture"] = None
        super().__init__(*args, **kwargs)
        start = time.perf_counter()
        self.alpha = AlphaDefectBackend("REGENT")
        self.network_load_s = time.perf_counter() - start
        self.samples = []
        self.counts = Counter()
        self.steps = 0

    def obs(self, request):
        old = getattr(self, "last_obs", None)
        if request.get("op") != "step" or old is None or not old.in_combat:
            return super().obs(request)
        self.steps += 1
        before = self.json("native_board")
        choice = before.get("native_choice") or {}
        category = (
            str((choice.get("source_model"), choice.get("prompt_key")))
            if choice
            else "normal"
        )
        selected = (bool(choice) and self.counts[category] < 1) or (
            not choice and self.steps % 83 == 0 and self.counts[category] < 2
        )
        if selected:
            rng = self.json("dagger_rng")
            start = time.perf_counter()
            snap = self.json("copy_snapshot")
            copy_s = time.perf_counter() - start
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
                if self.last_obs.labels and self.last_obs.labels[idx].startswith("用 "):
                    potions += 1
                super().obs({"op": "step", "action": idx})
                n += 1
            leaf_s = time.perf_counter() - start
            hp = int(self.last_obs.hp)
            finished = not bool(self.last_obs.in_combat)
            stuck = bool(self.last_obs.stuck)
            start = time.perf_counter()
            super().obs({"op": "copy_restore"})
            restore_s = time.perf_counter() - start
            if before != self.json("native_board") or rng != self.json("dagger_rng"):
                raise AssertionError("完整贪心推演后恢复原局不一致")
            sample = {
                "step": self.steps,
                "category": category,
                "world": "diagnostic-original-rng",
                "copy_rpc_s": copy_s,
                "capture_engine_ms": snap["ms"],
                "rollout_s": leaf_s,
                "restore_frame_rpc_s": restore_s,
                "leaf_actions": n,
                "leaf_hp": hp,
                "completed": finished,
                "stuck": stuck,
                "active_potions": potions,
                "original_unchanged": True,
            }
            self.samples.append(sample)
            self.counts[category] += 1
            (ROOT / "native-leaf-bench.json").write_text(
                json.dumps(
                    {
                        "complete": False,
                        "network_load_s": self.network_load_s,
                        "samples": self.samples,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(sample), flush=True)
        return super().obs(request)

    def close(self):
        try:
            super().close()
        finally:
            (ROOT / "native-leaf-bench.json").write_text(
                json.dumps(
                    {
                        "complete": False,
                        "network_load_s": self.network_load_s,
                        "samples": self.samples,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    (ROOT / "native-leaf-bench.pid").write_text(str(os.getpid()) + "\n")
    replay.JsonHost = LeafHost
    replay.main()
    path = ROOT / "native-leaf-bench.json"
    report = json.loads(path.read_text())
    report["complete"] = True
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
