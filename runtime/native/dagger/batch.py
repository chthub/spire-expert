"""断点续跑：四个CPU工作进程，连同各自三个宿主及调度不超过30个进程。"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = ("DEFECT", "REGENT", "SILENT", "IRONCLAD", "NECROBINDER")


def jobs(folder):
    folder.mkdir(parents=True, exist_ok=True)
    result = []
    for cohort, count, begin in [("self", 4, 900100), ("proxy", 10, 901000)]:
        for role_index, role in enumerate(ROLES):
            number = begin
            for index in range(count):
                while True:
                    seed = f"R{800 + role_index}_{number}"
                    number += 1
                    if int(hashlib.sha256(seed.encode()).hexdigest(), 16) % 20 != 0:
                        break
                asc = (
                    [0, 5, 10, 10]
                    if cohort == "self"
                    else [0, 5, 10, 0, 5, 10, 0, 5, 10, 10]
                )[index]
                job = {
                    "key": f"{cohort}-{role}-A{asc:02d}-{seed}",
                    "character": role,
                    "ascension": asc,
                    "seed": seed,
                    "cohort": cohort,
                    "training_seed": True,
                    "holdout_hash_mod20": int(
                        hashlib.sha256(seed.encode()).hexdigest(), 16
                    )
                    % 20,
                }
                path = folder / (job["key"] + ".json")
                path.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n")
                result.append((job, path))
    return result


def run(task):
    job, path, out, annotate = task
    target = out / job["key"]
    target.mkdir(parents=True, exist_ok=True)
    if (target / "result.json").exists():
        return {"key": job["key"], "cached": True, "annotate": annotate}
    profile = "xver" if job["character"] in {"IRONCLAD", "NECROBINDER"} else "native"
    runtime = Path(os.environ.get("DAGGER_RUNTIME_ROOT", "local/native-runtime"))
    environment = {
        **os.environ,
        "LIVE_PROFILE": profile,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "DAGGER_REUSABLE_RESET": "1",
        "DAGGER_HOST_DLL": str(
            runtime / f"out/dagger/host-build/{profile}/release/Sts2Headless.dll"
        ),
    }
    command = [
        sys.executable,
        str(HERE / "collect.py"),
        "--job",
        str(path),
        "--out",
        str(out),
        "--policy",
        "teacher" if job["cohort"] == "self" else "proxy",
    ]
    if annotate:
        command.append("--annotate")
    start = time.time()
    with (target / "process.log").open("a") as log:
        p = subprocess.Popen(
            command, env=environment, stdout=log, stderr=subprocess.STDOUT
        )
        (target / "process.pid").write_text(str(p.pid) + "\n")
        code = p.wait()
    (target / "process.exit").write_text(str(code) + "\n")
    return {
        "key": job["key"],
        "annotate": annotate,
        "exit": code,
        "seconds": time.time() - start,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, default=release_path('BATCH_LOCAL_FORMAL_V1', 'local/formal-v1')
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cohort", choices=["self", "proxy", "all"], default="all")
    p.add_argument("--mode", choices=["baseline", "annotated", "both"], default="both")
    a = p.parse_args()
    if not 1 <= a.workers <= 4:
        p.error("每个工作进程含三个原生宿主；工作进程最多4个")
    all_jobs = jobs(a.out / "jobs")
    tasks = []
    modes = (False, True) if a.mode == "both" else (a.mode == "annotated",)
    for annotate in modes:
        for job, path in all_jobs:
            if a.cohort != "all" and job["cohort"] != a.cohort:
                continue
            tasks.append(
                (
                    job,
                    path,
                    a.out / ("annotated" if annotate else "baseline") / job["cohort"],
                    annotate,
                )
            )
    begin = time.time()
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(run, tasks):
            records.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            (a.out / f"batch-{a.mode}-{a.cohort}-progress.json").write_text(
                json.dumps(
                    {"records": records, "seconds": time.time() - begin},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
    (a.out / f"batch-{a.mode}-{a.cohort}-complete.json").write_text(
        json.dumps(
            {
                "records": records,
                "seconds": time.time() - begin,
                "workers": a.workers,
                "failed": sum(r.get("exit", 0) != 0 for r in records),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
