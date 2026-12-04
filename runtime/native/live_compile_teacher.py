"""复用既有八工具编译器，从20局原生老师轨迹生成回放调用。"""

import argparse
import json
import time

import live_env as env
from strategic_reward_pair import run_job


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True)
    a = p.parse_args()
    job = json.loads(a.job)
    folder = env.W / "out/teacher-tools" / job["key"]
    if (folder / "tool-trace.json").exists():
        return
    if folder.exists() and any(folder.iterdir()):
        attempts = env.W / "out/attempts/compile" / job["key"]
        attempts.mkdir(parents=True, exist_ok=True)
        folder.rename(attempts / str(time.time_ns()))
    job = {
        **job,
        "replay": str(env.W / "out/baseline" / job["key"] / "replay.jsonl.gz"),
        "host_dll": str(
            env.W / f"out/strategic-host-v8/{env.PROFILE}/Sts2Headless.dll"
        ),
    }
    result = run_job(
        job,
        env.W / "out/teacher-source",
        env.W / "out/teacher-tools",
        scene_types=("REWARDS", "SHOP"),
        emit_tools=True,
    )
    if (
        result.get("status") == "error"
        or result.get("errors")
        or result.get("different")
        or result.get("resets")
    ):
        raise RuntimeError(
            "老师工具编译出现状态差异：" + json.dumps(result, ensure_ascii=False)
        )
    doc = json.loads((folder / "viewer.json").read_text())
    (folder / "tool-trace.json").write_text(json.dumps(doc, ensure_ascii=False) + "\n")
    print(job["key"], "compiled", result, flush=True)


if __name__ == "__main__":
    main()
