"""沿用第一版全部评测；补测第一版新增300局，第二版跑满600局。"""

import argparse
import importlib
import os
import signal
import subprocess
import time
from collections import Counter

from train.sft.combat_27b_data import digest
from train.sft.unified_v2_protocol import LOCAL, SOURCE, dump, load


def batch(base, jobs, variant):
    command = [
        "local/python",
        "ours/live_batch.py",
        "--policy",
        "llm",
        "--jobs",
        str(jobs),
        "--concurrency",
        "8",
        "--endpoints",
        ",".join(base.ENDPOINTS),
        "--model",
        base.MODEL,
        "--key-file",
        str(base.LIVE / "service/key"),
        "--combat",
        "alphadefect",
        "--out",
        str(LOCAL / "eval" / variant / "live"),
    ]
    subprocess.run(
        command,
        cwd=base.LIVE,
        check=True,
        env=os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )


def live_complete(variant, jobs):
    for job in jobs:
        path = LOCAL / "eval" / variant / "live" / job["key"] / "result.json"
        if not path.exists() or not load(path)["complete"]:
            return False
    return True


def validate():
    jobs = load(LOCAL / "live-jobs.json")
    original = load(LOCAL / "live-jobs-original.json")
    from train.sft.unified_data import lines

    expected = Counter(r["task"] for r in lines(LOCAL / "eval-targets.jsonl"))
    records = list(lines(LOCAL / "eval/final/offline.jsonl"))
    if (
        Counter(r["task"] for r in records) != expected
        or len({r["id"] for r in records}) != len(records)
        or any(r.get("error") for r in records)
    ):
        raise ValueError("离线清单不全或存在服务错误")
    combat = load(LOCAL / "eval/final/combat/summary.json")
    if len(combat) != 300 or any(r["model_errors"] for r in combat):
        raise ValueError("局内300场未完成或存在接口错误")
    if not live_complete("final", jobs) or not live_complete("v1", jobs):
        raise ValueError("600局配对未完成")
    teacher = [
        load(LOCAL / "live/out/baseline" / j["key"] / "result.json") for j in jobs
    ]
    if len(teacher) != 600 or not all(r["complete"] for r in teacher):
        raise ValueError("老师600局未完成")
    if (
        sum(
            load(LOCAL / "eval/v1/live" / j["key"] / "result.json")["win"]
            for j in original
        )
        != 181
    ):
        raise ValueError("第一版原300局结果发生变化")
    return {
        "tasks": dict(expected),
        "live_pairs": len(jobs),
        "teacher_games": len(teacher),
        "combat": len(combat),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", required=True)
    args = parser.parse_args()
    os.environ["STS2_UNIFIED_ROOT"] = str(LOCAL)
    os.environ.setdefault(
        "AD_JSON_LOCAL_MIRROR", "local/mapping.json"
    )
    base = importlib.import_module("train.sft.unified_eval")
    if base.LOCAL.resolve() != LOCAL.resolve():
        raise ValueError("评测目录绑定错误")
    signal.signal(signal.SIGTERM, base.interrupted)
    added = load(LOCAL / "live-jobs-added.json")
    first = SOURCE / "formal/step-002744"
    if (
        digest(first / "adapter_model.safetensors")
        != "6fe586afb87aa0478c108be5f4c08fec2f80f9c2d2cf03e4fec53d4fe2a6ef99"
    ):
        raise ValueError("第一版末步权重散列不符")
    if not live_complete("v1", added):
        process = base.service(first, "v1")
        try:
            batch(base, LOCAL / "live-jobs-added.json", "v1")
        finally:
            base.stop_service(process)
    # 相同targets、temperature、max_tokens、工具、局内池和15000原生动作预算。
    directory = LOCAL / "eval/final"
    directory.mkdir(parents=True, exist_ok=True)
    partial = directory / "offline.partial"
    if partial.exists():
        partial.rename(directory / f"offline-interrupted-{time.time_ns()}.jsonl")
    from pathlib import Path

    from train.sft.unified_disk import shared_checkpoint
    shared = shared_checkpoint(Path(args.final), wait=True) if LOCAL.name == 'unified-v2-unfiltered' else None
    if shared is not None:
        args.final = str(shared)
        (LOCAL / 'final-adapter.path').write_text(args.final + '\n')
    base.evaluate("final", Path(args.final))
    result = validate()
    dump(
        LOCAL / "eval/done.json",
        result
        | {
            "initial": "reused original 300 and fixed exams",
            "v1": str(first),
            "final": args.final,
            "finished": time.time(),
        },
    )


if __name__ == "__main__":
    main()
