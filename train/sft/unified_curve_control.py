"""先第一版、后第二版；两权重各4副本，离线与局内同时运行。"""

import fcntl
import json
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from train.sft.unified_curve_eval import evaluate, reuse
from train.sft.unified_curve_protocol import LOCAL, V1, dump, freeze, load
from train.sft.unified_curve_service import Services


def interrupt(signum, frame):
    raise KeyboardInterrupt(f"收到信号{signum}")


def main():
    freeze()
    lock = (LOCAL / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, interrupt)
    dump(LOCAL / "controller.json", {"pid": os.getpid(), "started": time.time()})
    try:
        if not (LOCAL / "initial/done.json").exists():
            reuse("initial", V1 / "eval/initial")
        models = load(LOCAL / "models.json")
        for m in models:
            if m["reuse_full"] and not (LOCAL / m["id"] / "done.json").exists():
                reuse(m["id"], Path(m["reuse_full"]))
        for version in ("v1", "v2"):
            pending = [
                m
                for m in models
                if m["version"] == version
                and not (LOCAL / m["id"] / "done.json").exists()
            ]
            for start in range(0, len(pending), 2):
                wave = pending[start : start + 2]
                attempt = 0
                while True:
                    attempt += 1
                    abort = threading.Event()
                    try:
                        print(
                            json.dumps(
                                {
                                    "wave": [m["id"] for m in wave],
                                    "attempt": attempt,
                                    "time": time.time(),
                                }
                            ),
                            flush=True,
                        )
                        with (
                            Services(wave) as services,
                            ThreadPoolExecutor(len(wave)) as pool,
                        ):
                            futures = [
                                pool.submit(
                                    evaluate, m, services.mapping[m["id"]], abort
                                )
                                for m in wave
                            ]
                            try:
                                while not all(f.done() for f in futures):
                                    services.check()
                                    for future in futures:
                                        if future.done():
                                            future.result()
                                    time.sleep(5)
                                for future in futures:
                                    future.result()
                            except BaseException:
                                abort.set()
                                raise
                        break
                    except (RuntimeError, TimeoutError, OSError) as error:
                        dump(
                            LOCAL / f"wave-{version}-{start}-{attempt}-failure.json",
                            {"error": repr(error), "time": time.time()},
                        )
                        if attempt >= 3:
                            raise
                        time.sleep(30)
                from train.sft.unified_curve_report import main as report

                report()
        (LOCAL / "ALL-DONE").write_text(str(time.time()) + "\n")
        from train.sft.unified_curve_report import main as report

        report()
    except BaseException as error:
        dump(LOCAL / "FAILED.json", {"error": repr(error), "time": time.time()})
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
