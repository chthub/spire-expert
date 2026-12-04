"""固定第一版300开局，两种战斗配法的可恢复整局队列。"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import fcntl
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RUNTIME = release_path('RUN_PANEL_LOCAL_LIVE_RUN', 'local/native-runtime')


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--arms", default="llm,llm+rollout")
    p.add_argument("--reverse", action="store_true")
    p.add_argument(
        "--endpoints", default="http://127.0.0.1:19186/v1,http://127.0.0.1:19187/v1"
    )
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--model", default="mixed27b")
    a = p.parse_args()
    if not 1 <= a.workers <= 8:
        p.error("含两卡服务总进程48预算内，最多8个整局工作进程")
    jobs = json.loads(a.jobs.read_text())
    assert len(jobs) == 300 and len({j["key"] for j in jobs}) == 300
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "jobs.json").write_text(
        json.dumps(jobs, ensure_ascii=False, indent=2) + "\n"
    )
    endpoints = a.endpoints.split(",")
    arms = a.arms.split(",")
    tasks = []
    # 交错角色和进阶，避免早期进度只反映一个组合。
    groups = {}
    for job in jobs:
        groups.setdefault((job["character"], job["ascension"]), []).append(job)
    ordered = [group[i] for i in range(20) for _, group in sorted(groups.items())]
    for i, job in enumerate(ordered):
        for arm in arms:
            tasks.append((job, arm, endpoints[i % len(endpoints)]))

    if a.reverse:
        tasks.reverse()

    def run_locked(task):
        job, arm, endpoint = task
        folder = a.out / arm / job["key"]
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "panel-result.json").exists():
            return json.loads((folder / "panel-result.json").read_text()) | {
                "cached": True
            }
        cmd = [
            "local/python",
            str(RUNTIME / "ours/live_game.py"),
            "--job",
            json.dumps(job),
            "--policy",
            "llm",
            "--combat",
            arm,
            "--endpoint",
            endpoint,
            "--key-file",
            str(a.key_file),
            "--model",
            a.model,
            "--out",
            str(folder),
        ]
        started = time.time()
        with (folder / "process.log").open("a") as log:
            process = subprocess.Popen(
                cmd,
                env={
                    **os.environ,
                    "LIVE_PROFILE": job["profile"],
                    "CUDA_VISIBLE_DEVICES": "",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "RAYON_NUM_THREADS": "1",
                },
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            (folder / "process.pid").write_text(str(process.pid) + "\n")
            try:
                status = process.wait(timeout=14400)
            except subprocess.TimeoutExpired:
                import signal

                # 原生宿主各有独立会话，按父子关系只清理本任务整棵进程树。
                parents = {}
                for entry in Path("/proc").iterdir():
                    if entry.name.isdigit():
                        try:
                            parents[int(entry.name)] = int(
                                (entry / "stat")
                                .read_text()
                                .rsplit(")", 1)[1]
                                .split()[1]
                            )
                        except (OSError, ValueError, IndexError):
                            pass
                owned = {process.pid}
                while True:
                    more = owned | {
                        pid for pid, parent in parents.items() if parent in owned
                    }
                    if more == owned:
                        break
                    owned = more
                groups = {
                    os.getpgid(pid) for pid in owned if Path("/proc", str(pid)).exists()
                }
                if not groups <= owned:
                    raise RuntimeError("拒绝清理不属于本任务的进程组")
                for group in groups:
                    try:
                        os.killpg(group, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                status = process.wait(timeout=30)
        result = (
            json.loads((folder / "result.json").read_text())
            if (folder / "result.json").exists()
            else {
                "complete": False,
                "win": False,
                "failure": json.loads((folder / "failure.json").read_text())
                if (folder / "failure.json").exists()
                else {"error": "子进程无结算", "exit": status},
            }
        )
        result |= {
            "job": job,
            "arm": arm,
            "exit": status,
            "wall_started": started,
            "wall_ended": time.time(),
            "wall_seconds": time.time() - started,
        }
        temp = folder / "panel-result.json.tmp"
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temp.replace(folder / "panel-result.json")
        return result

    def run(task):
        job, arm, _ = task
        folder = a.out / arm / job["key"]
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "collection.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return run_locked(task)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run, t) for t in tasks]
        for future in as_completed(futures):
            r = future.result()
            print(
                json.dumps(
                    {
                        "key": r["job"]["key"],
                        "arm": r["arm"],
                        "complete": r["complete"],
                        "win": r["win"],
                        "seconds": r["wall_seconds"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    (a.out / "COLLECTED").write_text(str(len(tasks)) + "\n")


if __name__ == "__main__":
    main()
