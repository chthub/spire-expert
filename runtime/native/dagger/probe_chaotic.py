"""审判参赛编号来自全局Chaotic；从真实初态重建后，观察与后续动作须完全一致。"""

import json

import replay_checkpoint as bootstrap

ROOT = bootstrap.ROOT
from replay_checkpoint import canonical
from teacher import ReplayHost, Teacher, current_observation, inference

out = ROOT / "out/dagger/chaotic-regression"
out.mkdir(parents=True, exist_ok=True)
old = ROOT / "out/dagger/formal-v3/baseline/self/self-NECROBINDER-A00-R804_900100"
job = json.loads((old / "result.json").read_text())["job"]
actions = json.loads((old / "actions.json").read_text())
teacher = Teacher(job, out, with_branches=False)
a = ReplayHost("original", folder=out / "hosts")
b = ReplayHost("branch", folder=out / "hosts")
try:
    a.obs(
        {
            "op": "reset",
            "mode": "run",
            "character": job["character"],
            "ascension": job["ascension"],
            "seed": job["seed"],
            "obs_format": 28,
            "labels": True,
            "snapshots": True,
            "route_summary": True,
            "loop_cut": True,
            "stall_turns": 20,
        }
    )
    for action in actions[:597]:
        current_observation(a)
        a.obs({"op": "step", "action": action["a"]})
        a.json("capture_poll")
        a.json("state")
        a.json("dagger_rng")
    assert a.json("state")["choices"][0][1] == "TRIAL.pages.INITIAL.options.ACCEPT"
    checkpoint = a.checkpoint()
    checks = []
    for iteration in range(3):
        b.restore_into(checkpoint)
        x, _ = current_observation(a)
        y, _ = current_observation(b)
        assert (x.tok_ints == y.tok_ints).all() and (x.tok_feats == y.tok_feats).all()
        assert (x.cand_ints == y.cand_ints).all() and (
            x.cand_feats == y.cand_feats
        ).all()
        assert a.json("dagger_rng") == b.json("dagger_rng")
        checks.append(
            {"restore": iteration, "observation_equal": True, "global_rng_equal": True}
        )
    for step in range(8):
        x, mx = current_observation(a)
        y, my = current_observation(b)
        if x.done:
            break
        aa, _ = inference(teacher.net, x)
        bb, _ = inference(teacher.net, y)
        assert mx[aa] == my[bb]
        a.obs({"op": "step", "action": mx[aa]})
        b.obs({"op": "step", "action": my[bb]})
        assert a.json("state") == b.json("state")
        assert canonical(a.json("strategic_checkpoint")) == canonical(
            b.json("strategic_checkpoint")
        )
        assert a.json("dagger_rng") == b.json("dagger_rng")
        checks.append({"future_step": step, "equal": True})
    (out / "result.json").write_text(
        json.dumps(
            {
                "complete": True,
                "checks": checks,
                "initial_global_rng": a.initial_global_rng,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print("Chaotic恢复与审判观察、后续动作一致", len(checks), flush=True)
finally:
    a.close()
    b.close()
    teacher.close()
