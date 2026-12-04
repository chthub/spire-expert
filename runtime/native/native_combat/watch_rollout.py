"""单进程等待LLM队列退出，再接手六个推演工作进程，预留QA进程预算。"""

from __future__ import annotations

from release_config import path as release_path

import os
import sys
import time
from pathlib import Path

ROOT = release_path('WATCH_ROLLOUT_LOCAL_NATIVE_COMBAT', 'local/native-combat')
SOURCE = Path(__file__).resolve().parent


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def main():
    pid = int((ROOT / "formal-llm.pid").read_text())
    started = identity(pid)
    while started is not None and identity(pid) == started:
        time.sleep(60)
    with (ROOT / "formal-rollout.log").open("a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.execv(
        sys.executable,
        [
            sys.executable,
            str(SOURCE / "run_panel.py"),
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
    )


if __name__ == "__main__":
    main()
