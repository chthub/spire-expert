"""保存、在分支推演、重新恢复后的完整随机状态与逐步动作一致性。"""

from release_config import path as release_path

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_checkpoint import ReplayHost, canonical, env

OUT = release_path('PROBE_RESTORE_LOCAL_RESTORE_PROBE', 'local/restore-probe')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    net = env.load_network("DEFECT")
    reset = {
        "op": "reset",
        "mode": "run",
        "character": "DEFECT",
        "ascension": 0,
        "seed": "DAGGER_TRAIN_20261128_000001",
        "obs_format": 19,
        "labels": True,
        "snapshots": True,
        "route_summary": True,
        "loop_cut": True,
        "stall_turns": 20,
    }
    a = ReplayHost("original", folder=OUT / "hosts")
    b = None
    records = []
    try:
        a.obs(reset)
        for point in range(6):
            while a.last_obs.in_combat and not a.last_obs.done:
                a.obs({"op": "step", "action": env.infer(net, a.last_obs)})
            if a.last_obs.done:
                break
            before = a.checkpoint()
            start = time.monotonic()
            b = ReplayHost.restore("branch-" + str(point), before, folder=OUT / "hosts")
            for _ in range(5):
                if b.last_obs.done:
                    break
                b.obs({"op": "step", "action": env.infer(net, b.last_obs)})
            b.close()
            b = ReplayHost.restore(
                "restore-" + str(point), before, folder=OUT / "hosts"
            )
            for step in range(4):
                if a.last_obs.done:
                    break
                aa = env.infer(net, a.last_obs)
                bb = env.infer(net, b.last_obs)
                assert aa == bb, (point, step, aa, bb)
                a.obs({"op": "step", "action": aa})
                b.obs({"op": "step", "action": bb})
                x = a.json("strategic_checkpoint")
                y = b.json("strategic_checkpoint")
                assert canonical(x) == canonical(y), (point, step)
            records.append(
                {
                    "point": point,
                    "rpc": len(before["rpc"]),
                    "seconds": time.monotonic() - start,
                    "equal": True,
                }
            )
            b.close()
            b = None
            (OUT / "results.json").write_text(
                json.dumps(records, ensure_ascii=False, indent=2) + "\n"
            )
            print(records[-1], flush=True)
    finally:
        a.close()
        if b:
            b.close()


if __name__ == "__main__":
    main()
