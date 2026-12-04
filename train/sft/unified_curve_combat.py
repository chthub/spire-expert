"""曲线评测共用100场与原采样参数，独立进程隔离每份权重。"""

import argparse
import importlib
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from train.sft.combat_27b_data import digest
from train.sft.unified_curve_protocol import LOCAL, REPO, dump, load

sys.path.insert(0, str(REPO / "outputs/training-27b/formal-6plus6-r2"))
rollout = importlib.import_module("rollout")
ENDPOINTS = []


def one(pair):
    index, (directory, job) = pair
    if rollout.metric(directory, job) is None:
        rollout.run_one(directory, job, index % len(ENDPOINTS))
    row = rollout.metric(directory, job)
    if row is None:
        raise RuntimeError(f"局内未完成：{job['id']}")
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ident")
    p.add_argument("--endpoints", required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    ENDPOINTS[:] = args.endpoints.split(",")
    model = next(m for m in load(LOCAL / "models.json") if m["id"] == args.ident)
    from pathlib import Path

    sha = digest(Path(model["source"]) / "adapter_model.safetensors")
    jobs = [j | {"adapter_sha256": sha} for j in load(LOCAL / "combat-100.json")]
    rollout.__dict__.update(
        KEY=LOCAL / "key", URL=[url.removesuffix("/v1") for url in ENDPOINTS]
    )
    directory = LOCAL / args.ident / "combat"
    for name in ("metrics", "traces"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    dump(directory / "jobs.json", jobs)
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("fork"), initializer=rollout.setup
    ) as pool:
        records = list(pool.map(one, enumerate((directory, j) for j in jobs)))
    dump(directory / "summary.json", records)


if __name__ == "__main__":
    main()
