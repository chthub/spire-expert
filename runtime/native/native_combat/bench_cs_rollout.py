"""对相同中途/待选根测真CS快档完整求解；原随机流只作开销诊断。"""

from __future__ import annotations

import json
import os
import time

import bench_cs_copy as capture


class RolloutHost(capture.SolverHost):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        previous = json.loads((capture.ROOT / "cs-copy-bench.json").read_text())
        for row in previous["samples"]:
            category = row["category"]
            if (
                category != "normal"
                and "BEGONE" not in category
                and "ENTROPY_POWER" not in category
            ):
                self.counts[category] = 1

    def json(self, op):
        if op == "cs_copy_bench":
            start = time.perf_counter()
            result = super().json("cs_rollout_bench")
            result["rpc_s"] = time.perf_counter() - start
            result["world"] = "diagnostic-original-rng"
            return result
        return super().json(op)


if __name__ == "__main__":
    capture.OUTPUT = capture.ROOT / "cs-rollout-bench.json"
    (capture.ROOT / "cs-rollout-bench.pid").write_text(str(os.getpid()) + "\n")
    capture.replay.JsonHost = RolloutHost
    capture.replay.main()
    report = json.loads(capture.OUTPUT.read_text())
    report["complete"] = True
    capture.OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
