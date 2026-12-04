"""比较缓存观察与重复编码观察的逐步原生动作及状态。"""

from release_config import path as release_path

import json
from pathlib import Path

import teacher as runtime
from automatic import automatic_native

out = release_path('PROBE_LOOP_LOCAL_LOOP_PROBE_NATIVE_MENU', 'local/loop-probe-native-menu')
out.mkdir(parents=True, exist_ok=True)
job = json.loads(
    Path(
        "local/self-DEFECT-A00-R800_900100.json"
    ).read_text()
)
teacher = runtime.Teacher(job, out, with_branches=False)
try:
    for cached in (False, True):
        host = runtime.ReplayHost("cached-" + str(cached), folder=out / "hosts")
        rows = []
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
            game = teacher.game(host, enable_tools=False)
            for step in range(60):
                if cached:
                    obs = host.last_obs
                    mapping = list(range(obs.num_actions))
                else:
                    obs, mapping = runtime.current_observation(host)
                if obs.done:
                    break
                a, p = runtime.inference(teacher.net, obs)
                forced = None
                if not obs.in_combat:
                    game.refresh()
                    forced = automatic_native(game.row, teacher.adapter, game)
                    if forced is not None:
                        a = mapping.index(forced)
                before = host.json("state")
                rows.append(
                    {
                        "step": step,
                        "combat": bool(obs.in_combat),
                        "decision": obs.decision.name,
                        "action": mapping[a],
                        "label": obs.labels[mapping[a]] if obs.labels else None,
                        "forced": forced,
                        "hp": before.get("player", {}).get("hp"),
                        "state": before,
                    }
                )
                host.obs({"op": "step", "action": mapping[a]})
                host.json("capture_poll")
                host.json("state")
                if step % 10 == 0:
                    print(
                        cached,
                        step,
                        rows[-1]["label"],
                        before.get("decision"),
                        flush=True,
                    )
            (out / f"{cached}.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2)
            )
        finally:
            host.close()
finally:
    teacher.close()
