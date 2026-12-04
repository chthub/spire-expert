"""重现当前局面商店净调用编译差异，保存逐字段审计。"""

from release_config import path as release_path

import json
from pathlib import Path

from teacher import ReplayHost, Teacher, current_observation, inference


def main():
    out = release_path('PROBE_SHOP_LOCAL_SHOP_PROBE', 'local/shop-probe')
    out.mkdir(parents=True, exist_ok=True)
    job = json.loads(
        release_path('PROBE_SHOP_LOCAL_PILOT_DEFECT_JSON', 'local/pilot-defect.json').read_text()
    )
    teacher = Teacher(job, out)
    host = ReplayHost("actual", folder=out / "hosts")
    try:
        host.obs(
            {
                "op": "reset",
                "mode": "run",
                "character": "DEFECT",
                "ascension": 0,
                "seed": job["seed"],
                "obs_format": 19,
                "labels": True,
                "snapshots": True,
                "route_summary": True,
                "loop_cut": True,
                "stall_turns": 20,
            }
        )
        game = teacher.game(host)
        for step in range(37):
            obs, mapping = current_observation(host)
            selected, _ = inference(teacher.net, obs)
            host.obs({"op": "step", "action": mapping[selected]})
            host.json("capture_poll")
        game.refresh()
        checkpoint = host.checkpoint()
        (out / "checkpoint.json").write_text(
            json.dumps(checkpoint, ensure_ascii=False, indent=2)
        )
        print("phase", game.surface().phase, "digest", checkpoint["digest"], flush=True)
        result = teacher.label(checkpoint, game.surface())
        (out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2)
        )
        print(result, flush=True)
    finally:
        host.close()
        teacher.close()


if __name__ == "__main__":
    main()
