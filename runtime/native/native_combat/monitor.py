"""每10分钟在同一进程内压缩和汇总，避免bash/sleep/子解释器占用进程预算。"""

from __future__ import annotations

from release_config import path as release_path

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import compress_logs
import metrics
from watch_rollout import identity

ROOT = release_path('MONITOR_LOCAL_NATIVE_COMBAT', 'local/native-combat')


def expand_rollout(llm_pid, started):
    marker = ROOT / "formal/rollout-expanded.json"
    if marker.exists() or (started is not None and identity(llm_pid) == started):
        return
    if len(list((ROOT / "formal/llm").glob("*/panel-result.json"))) != 300:
        print("LLM控制器已退出但300局未齐，暂不扩容以免与残留工作进程重叠", flush=True)
        return
    with (ROOT / "formal-rollout.log").open("a") as log, open("/dev/null") as null:
        child = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("run_panel.py")),
                "--jobs",
                str(ROOT / "live-jobs-v1.json"),
                "--out",
                str(ROOT / "formal"),
                "--arms",
                "llm+rollout",
                "--workers",
                "6",
                "--key-file",
                str(ROOT / "service/key"),
            ],
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            stdin=null,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (ROOT / "rollout-controller.pid").write_text(str(child.pid) + "\n")
    marker.write_text(json.dumps({"pid": child.pid, "started_at": time.time()}) + "\n")
    print("expanded_rollout_controller", child.pid, flush=True)


def main():
    llm_pid = int((ROOT / "formal-llm.pid").read_text())
    started = identity(llm_pid)
    while True:
        expand_rollout(llm_pid, started)
        print(datetime.now().astimezone().isoformat(), flush=True)
        try:
            sys.argv = ["compress_logs.py", str(ROOT / "formal")]
            compress_logs.main()
            sys.argv = [
                "metrics.py",
                str(ROOT / "formal"),
                "--references",
                str(ROOT / "references.json"),
                "--out",
                str(ROOT / "metrics-progress.json"),
            ]
            metrics.main()
            report = json.loads((ROOT / "metrics-progress.json").read_text())
            print(
                json.dumps(
                    {
                        arm: {
                            k: summary[k]
                            for k in ("games", "wins", "fallback", "combat_count")
                        }
                        for arm, summary in report["summary"].items()
                    }
                ),
                flush=True,
            )
            if len(report["rows"]) == 600:
                (ROOT / "EVAL_COLLECTED_600").touch()
                return
        except (OSError, ValueError):
            traceback.print_exc()
        time.sleep(600)


if __name__ == "__main__":
    main()
