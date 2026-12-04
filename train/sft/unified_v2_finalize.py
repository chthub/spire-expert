"""等待自己的控制器，自动完成资源核对、报告和归档；异常保留证据。"""

import fcntl
import json
import os
import signal
import time
from pathlib import Path

from train.sft.unified_v2_protocol import LOCAL, dump, load
from train.sft.unified_v2_verify import (
    audit,
    gpu_pids,
    record_owned,
    release,
    starttime,
)


def owned_active():
    path = LOCAL / "owned-gpu-pids.json"
    records = load(path) if path.exists() else {}
    return [p for p in gpu_pids() if starttime(p) in records.get(str(p), [])]


def clean_owned():
    deadline = time.monotonic() + 180
    while owned_active() and time.monotonic() < deadline:
        time.sleep(5)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in owned_active():
            # starttime再次核对，防止已退出进程的PID被其它任务复用。
            records = load(LOCAL / "owned-gpu-pids.json")
            tick = starttime(pid)
            if tick is not None and tick in records.get(str(pid), []):
                os.kill(pid, sig)
                with (LOCAL / "gpu-cleanup.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            {
                                "pid": pid,
                                "starttime": tick,
                                "signal": int(sig),
                                "time": time.time(),
                            }
                        )
                        + "\n"
                    )
        for _ in range(12):
            if not owned_active():
                break
            time.sleep(5)
    return release()


def main():
    lock = (LOCAL / "finalizer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        failure = LOCAL / "FINALIZATION-FAILED.json"
        if failure.exists():
            failure.rename(LOCAL / f"FINALIZATION-FAILED-attempt-{time.time_ns()}.json")
        controller = load(LOCAL / "controller.json")
        pid = controller["pid"]
        tick = starttime(pid)
        try:
            process = Path(f"/proc/{pid}")
            expected = b"STS2_UNIFIED_ROOT=" + str(LOCAL).encode()
            if b"train.sft.unified_v2_control" not in (
                process / "cmdline"
            ).read_bytes().split(b"\0") or expected not in (
                process / "environ"
            ).read_bytes().split(b"\0"):
                tick = None
        except OSError:
            tick = None
        if not (LOCAL / "owned-gpu-pids.json").exists():
            dump(LOCAL / "owned-gpu-pids.json", {})
        print(
            json.dumps({"phase": "watch", "controller_pid": pid, "starttime": tick}),
            flush=True,
        )
        while tick is not None and starttime(pid) == tick:
            record_owned(pid)
            time.sleep(30)
        if not (LOCAL / "ALL-DONE").exists():
            raise RuntimeError(
                "控制器已退出但训练／评测未全部完成；查看controller-failure.json及阶段日志"
            )
        print(json.dumps({"phase": "resource_release"}), flush=True)
        clean_owned()
        from train.sft import unified_v2_publish as publication
        from train.sft import unified_v2_report as report

        print(json.dumps({"phase": "report"}), flush=True)
        report.main()
        print(json.dumps({"phase": "archive"}), flush=True)
        publication.artifacts()
        result = audit()
        publication.report()
        summary = load(LOCAL / "report-summary.json")
        ready = {
            "status": "complete",
            "report": summary["report"],
            "paired600": summary["paired"]["全部600"],
            "verification": result,
            "finished": time.time(),
        }
        dump(LOCAL / "DELIVERY-READY.json", ready)
        print(json.dumps(ready, ensure_ascii=False), flush=True)
    except BaseException as error:
        dump(
            LOCAL / "FINALIZATION-FAILED.json",
            {"error": repr(error), "time": time.time()},
        )
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
