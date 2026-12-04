"""批量入口：隔离每局网络模块及宿主，按文件完成状态断点续跑。"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

W = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--policy",
        choices=["baseline", "compile", "replay", "random", "llm"],
        required=True,
    )
    p.add_argument("--jobs", type=Path, default=W / "out/jobs.json")
    p.add_argument("--characters", default="")
    p.add_argument("--seeds", type=Path)
    p.add_argument("--ascension", type=int)
    p.add_argument(
        "--endpoints", default="http://127.0.0.1:18980/v1,http://127.0.0.1:18981/v1"
    )
    p.add_argument("--model", default="mixed27b")
    p.add_argument("--key-file", type=Path, default=W / "service/key")
    p.add_argument(
        "--combat",
        choices=["alphadefect", "llm", "llm+rollout", "model", "model-simulation"],
        default="alphadefect",
    )
    p.add_argument("--room-requests", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.combat != "alphadefect" and a.concurrency > 9:
        p.error("模型战斗最多9个整局工作进程，给宿主、harness与推理服务预留48进程预算")
    jobs = json.loads(a.jobs.read_text())
    if a.characters:
        jobs = [j for j in jobs if j["character"] in a.characters.split(",")]
    if a.ascension is not None:
        jobs = [
            {
                **j,
                "ascension": a.ascension,
                "key": f"{j['character']}-A{a.ascension}-{j['seed']}",
            }
            for j in jobs
        ]
    ascension = 10 if a.ascension is None else a.ascension
    if a.seeds:
        seeds = json.loads(a.seeds.read_text())
        seeds = seeds.get("seeds", seeds) if isinstance(seeds, dict) else seeds
        roles = (
            a.characters.split(",")
            if a.characters
            else sorted({j["character"] for j in jobs})
        )
        jobs = [
            {
                "key": f"{r}-A{ascension}-{s}",
                "character": r,
                "seed": s,
                "ascension": ascension,
                "profile": "xver" if r in ("IRONCLAD", "NECROBINDER") else "native",
                "loop_cut": r in ("IRONCLAD", "NECROBINDER"),
                "stall_turns": 20 if r in ("IRONCLAD", "NECROBINDER") else 0,
            }
            for r in roles
            for s in seeds
        ]
    out = a.out or W / "out" / a.policy
    out.mkdir(parents=True, exist_ok=True)

    def run(item):
        i, job = item
        if Path(job["key"]).name != job["key"] or job["key"] in (".", ".."):
            raise ValueError("开局key必须是文件名")
        locks = W / "out/locks"
        locks.mkdir(exist_ok=True)
        with (locks / (a.policy + "-" + job["key"] + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return run_locked(i, job)

    def run_locked(i, job):
        target = out / job["key"]
        target.mkdir(exist_ok=True)
        if (target / "result.json").exists() and json.loads(
            (target / "result.json").read_text()
        ).get("complete"):
            return job["key"], 0, "cached"
        if (
            (target / "failure.json").exists()
            or (target / "events.jsonl").exists()
            or (target / "replay.jsonl.gz").exists()
        ):
            attempts = W / "out/attempts" / a.policy / job["key"]
            attempts.mkdir(parents=True, exist_ok=True)
            target.rename(attempts / str(time.time_ns()))
            target.mkdir()
        cmd = [
            sys.executable,
            str(
                W
                / "ours"
                / (
                    {
                        "baseline": "live_baseline.py",
                        "compile": "live_compile_teacher.py",
                    }.get(a.policy, "live_game.py")
                )
            ),
            "--job",
            json.dumps(job),
        ]
        if a.policy not in ("baseline", "compile"):
            cmd += [
                "--policy",
                a.policy,
                "--out",
                str(target),
                "--endpoint",
                a.endpoints.split(",")[i % len(a.endpoints.split(","))],
                "--model",
                a.model,
                "--key-file",
                str(a.key_file),
                "--room-requests",
                str(a.room_requests),
                "--combat",
                a.combat,
            ]
        env = os.environ | {
            "LIVE_PROFILE": job["profile"],
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        with (target / "worker.log").open("a") as f:
            code = subprocess.run(
                cmd, check=False, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=W
            ).returncode
        return job["key"], code, "ran"

    bad = []
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        for fut in as_completed([pool.submit(run, x) for x in enumerate(jobs)]):
            row = fut.result()
            print(*row, flush=True)
            if row[1]:
                bad.append(row)
    if bad:
        raise RuntimeError(bad)
    if a.policy not in ("baseline", "compile"):
        subprocess.run(
            [sys.executable, str(W / "ours/live_summary.py"), "--root", str(out)],
            check=True,
        )


if __name__ == "__main__":
    main()
