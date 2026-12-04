"""采集同开局原生网络全程，供回放策略自检。"""

import argparse
import gzip
import json
import time

import live_env as env
from strategic_json_host import JsonHost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    a = ap.parse_args()
    job = json.loads(a.job)
    root = env.W / "out/baseline" / job["key"]
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").exists():
        return
    role = job["character"]
    net = env.load_network(role)
    capture = root / "battles.jsonl"
    capture.write_text("")
    host = JsonHost(
        "baseline-" + job["key"],
        dll=env.W / f"out/strategic-host-v8/{env.PROFILE}/Sts2Headless.dll",
        root=env.W / "out/hosts",
        capture=capture,
    )
    reset = {
        "op": "reset",
        "mode": "run",
        "character": role,
        "ascension": job["ascension"],
        "seed": job["seed"],
        "obs_format": env.ROLES[role][1],
        "labels": True,
        "snapshots": True,
        "route_summary": True,
        "loop_cut": job["loop_cut"],
        "stall_turns": job["stall_turns"],
    }
    start = time.monotonic()
    steps = 0
    try:
        obs = host.obs(reset)
        with (
            gzip.open(root / "replay.jsonl.gz", "wt") as replay,
            gzip.open(root / "decisions.jsonl.gz", "wt") as rows,
        ):
            replay.write(json.dumps({"reset": reset, "job": job}) + "\n")
            while not obs.done and not obs.stuck:
                if steps >= 15000:
                    raise RuntimeError("原生老师达到15000动作上限")
                action = env.infer(net, obs)
                if not obs.in_combat:
                    row = host.public_row(
                        job["key"],
                        role,
                        job["ascension"],
                        job["seed"],
                        steps,
                        tool_mode=False,
                    )
                    row["action"] = action
                    rows.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows.flush()
                replay.write(
                    json.dumps(
                        {
                            "a": action,
                            "combat": bool(obs.in_combat),
                            "d": int(obs.decision),
                        }
                    )
                    + "\n"
                )
                replay.flush()
                obs = host.obs({"op": "step", "action": action})
                host.json("capture_poll")
                steps += 1
        result = {
            "complete": bool(obs.done),
            "win": bool(obs.victory),
            "floor": obs.floor,
            "stuck": bool(obs.stuck),
            "steps": steps,
            "seconds": time.monotonic() - start,
        }
        (root / "terminal-public.json").write_text(
            json.dumps(host.json("strategic_public"), ensure_ascii=False)
        )
        (root / "result.json").write_text(json.dumps(result, ensure_ascii=False) + "\n")
        print(job["key"], result, flush=True)
    finally:
        host.close()


if __name__ == "__main__":
    main()
