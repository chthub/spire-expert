"""独立宿主的原地复制诊断：真实中途/待选，恢复根与同动作再现逐字段核对。"""

from __future__ import annotations

from release_config import path as release_path

import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import replay_failure as replay

DLL = release_path('BENCH_HEAP_COPY_LOCAL_STS2HEADLESS_DLL', 'local/Sts2Headless.dll')
OUTPUT = release_path('BENCH_HEAP_COPY_LOCAL_HEAP_BENCH_JSON', 'local/heap-bench.json')
BASE = replay.JsonHost


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class BenchHost(BASE):
    def __init__(self, *args, **kwargs):
        kwargs["dll"] = DLL
        super().__init__(*args, **kwargs)
        self.samples = []
        self.choice_samples = Counter()
        self.steps = 0

    def obs(self, request):
        previous = getattr(self, "last_obs", None)
        if request.get("op") != "step" or previous is None or not previous.in_combat:
            return super().obs(request)
        self.steps += 1
        before = self.json("native_board")
        choice = before.get("native_choice") or {}
        category = (
            str((choice.get("source_model"), choice.get("prompt_key")))
            if choice
            else "normal"
        )
        selected = (
            bool(choice) and self.choice_samples[category] < 2
        ) or self.steps % 37 == 0
        if not selected:
            return super().obs(request)
        rng_before = self.json("dagger_rng")
        t = time.perf_counter()
        snapshot = self.json("copy_snapshot")
        capture_s = time.perf_counter() - t
        result = super().obs(request)
        after = self.json("native_board")
        rng_after = self.json("dagger_rng")
        t = time.perf_counter()
        super().obs({"op": "copy_restore"})
        restore_s = time.perf_counter() - t
        restored = self.json("native_board")
        rng_restored = self.json("dagger_rng")
        if before != restored or rng_before != rng_restored:
            OUTPUT.with_suffix(".failure.json").write_text(
                json.dumps(
                    {
                        "before": before,
                        "restored": restored,
                        "rng_before": rng_before,
                        "rng_restored": rng_restored,
                    },
                    ensure_ascii=False,
                )
            )
            raise AssertionError("原地恢复根局面不一致，诊断已保存")
        result = super().obs(request)
        repeated = self.json("native_board")
        rng_repeated = self.json("dagger_rng")
        if after != repeated or rng_after != rng_repeated:
            OUTPUT.with_suffix(".failure.json").write_text(
                json.dumps(
                    {
                        "after": after,
                        "repeated": repeated,
                        "rng_after": rng_after,
                        "rng_repeated": rng_repeated,
                    },
                    ensure_ascii=False,
                )
            )
            raise AssertionError("恢复后同动作重现不一致，诊断已保存")
        row = {
            "step": self.steps,
            "category": category,
            "objects": snapshot["objects"],
            "capture_engine_ms": snapshot["ms"],
            "capture_rpc_s": capture_s,
            "restore_frame_rpc_s": restore_s,
            "root_sha256": digest(before),
            "result_sha256": digest(after),
            "root_equal": True,
            "action_equal": True,
            "chaotic_equal": True,
        }
        self.samples.append(row)
        self.choice_samples[category] += 1
        OUTPUT.write_text(
            json.dumps(
                {"complete": False, "samples": self.samples},
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        print(json.dumps(row), flush=True)
        return result

    def close(self):
        try:
            super().close()
        finally:
            OUTPUT.write_text(
                json.dumps(
                    {"complete": False, "steps": self.steps, "samples": self.samples},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    OUTPUT.with_suffix(".pid").write_text(str(os.getpid()) + "\n")
    replay.JsonHost = BenchHost
    replay.main()
    report = json.loads(OUTPUT.read_text())
    report["complete"] = True
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
