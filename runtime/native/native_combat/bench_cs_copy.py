"""在现有v0.111决策点同进程调用真CS状态复制，记录可行性和原局核对。"""

from __future__ import annotations

from release_config import path as release_path

import json
import os
from collections import Counter
from pathlib import Path

import replay_failure as replay

ROOT = release_path('BENCH_CS_COPY_LOCAL_NATIVE', 'local/native')
OUTPUT = ROOT / "cs-copy-bench.json"
BASE = replay.JsonHost


class SolverHost(BASE):
    def __init__(self, *args, **kwargs):
        kwargs["dll"] = ROOT / "release/Sts2Headless.dll"
        super().__init__(*args, **kwargs)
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
            sample = self.json("cs_copy_bench")
            sample.update(step=self.steps, category=category)
            sample["original_unchanged"] = before == self.json(
                "native_board"
            ) and rng == self.json("dagger_rng")
            self.samples.append(sample)
            self.counts[category] += 1
            OUTPUT.write_text(
                json.dumps(
                    {"complete": False, "samples": self.samples},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(sample, ensure_ascii=False), flush=True)
            if not sample["original_unchanged"]:
                raise AssertionError("CS复制改变了本体状态")
        return super().obs(request)

    def close(self):
        try:
            super().close()
        finally:
            OUTPUT.write_text(
                json.dumps(
                    {"complete": False, "samples": self.samples},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    (ROOT / "cs-copy-bench.pid").write_text(str(os.getpid()) + "\n")
    replay.JsonHost = SolverHost
    replay.main()
    path = OUTPUT
    report = json.loads(path.read_text())
    report["complete"] = True
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
