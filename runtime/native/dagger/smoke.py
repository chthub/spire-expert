"""独立解包后检验原生宿主、网络载入、完整恢复与后续动作。"""

import argparse
import json
from pathlib import Path

import replay_checkpoint as bootstrap
from replay_checkpoint import ReplayHost, canonical
from teacher import Teacher, current_observation, inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", required=True, choices=["DEFECT", "NECROBINDER"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    actor = 800 if args.character == "DEFECT" else 804
    job = {
        "key": "deployment-" + args.character,
        "character": args.character,
        "ascension": 0,
        "seed": f"R{actor}_990010",
    }
    teacher = Teacher(job, out, with_branches=False)
    a = ReplayHost("actual", folder=out / "hosts")
    b = None
    try:
        a.obs(
            {
                "op": "reset",
                "mode": "run",
                "character": args.character,
                "ascension": 0,
                "seed": job["seed"],
                "obs_format": bootstrap.env.ROLES[args.character][1],
                "labels": True,
                "snapshots": True,
                "route_summary": True,
                "loop_cut": True,
                "stall_turns": 20,
            }
        )
        for _ in range(15):
            obs, mapping = current_observation(a)
            if obs.done:
                break
            action, _ = inference(teacher.net, obs)
            a.obs({"op": "step", "action": mapping[action]})
        checkpoint = a.checkpoint()
        b = ReplayHost.restore("restored", checkpoint, folder=out / "hosts")
        compared = 0
        for _ in range(5):
            x, mx = current_observation(a)
            y, my = current_observation(b)
            assert (x.tok_ints == y.tok_ints).all() and (
                x.tok_feats == y.tok_feats
            ).all()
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
            compared += 1
        result = {
            "complete": True,
            "root": str(bootstrap.ROOT),
            "character": args.character,
            "future_steps_equal": compared,
        }
        (out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        print(json.dumps(result), flush=True)
    finally:
        a.close()
        if b is not None:
            b.close()
        teacher.close()


if __name__ == "__main__":
    main()
