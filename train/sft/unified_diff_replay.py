"""CPU回放老师原动作，逐步审计药水；不调用策略网络，不使用GPU。"""

import collections
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from train.sft.unified_diff_extract import LIVE, OUT, ROOT, WORKERS, lines, load


def potions(host):
    row = host.json("state")
    ps = row.get("run", row.get("player", {})).get("potions", [])
    return collections.Counter(
        str(p["id"] if isinstance(p, dict) else p).removeprefix("POTION.")
        for p in ps
        if p
    )


def one(job):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(LIVE / "ours"))
    JsonHost = importlib.import_module("strategic_json_host").JsonHost

    expected = {}
    side = job["side"]
    if side == "teacher":
        records = iter(lines(LIVE / "out/baseline" / job["key"] / "replay.jsonl.gz"))
        header = next(records)
        records = list(records)
    else:
        pair = load(OUT / (job["key"] + ".json"))
        actions = {
            r["step"]: r["native_action"] for r in pair["sides"]["model"]["decisions"]
        }
        events = list(lines(ROOT / "eval/final/live" / job["key"] / "events.jsonl"))
        actions.update(
            {
                e["native_step"]: e["action"]
                for e in events
                if e["kind"] == "combat_action"
            }
        )
        expected = {
            e["native_step"]: e["label"] for e in events if e["kind"] == "combat_action"
        }
        n = pair["sides"]["model"]["result"]["native_steps"]
        assert set(actions) == set(range(n)), (job["key"], n, len(actions))
        header = {"reset": next(e["request"] for e in events if e["kind"] == "reset")}
        records = [{"a": actions[i]} for i in range(n)]
    folder = OUT / "replay-v2" / side / job["key"]
    folder.mkdir(parents=True, exist_ok=True)
    host = JsonHost(
        "audit-" + job["key"],
        dll=LIVE / f"out/strategic-host-v8/{job['profile']}/Sts2Headless.dll",
        root=OUT / "hosts" / side,
        capture=folder / "battles.jsonl",
    )
    counts = collections.Counter()
    removed = collections.Counter()
    try:
        host.obs(header["reset"])
        if side == "model":
            host.json("strategic_tools_enable")
            host.obs({"op": "strategic_observation"})
        before = potions(host)
        step = -1
        for step, row in enumerate(records):
            obs = host.last_obs
            combat = bool(obs.in_combat)
            if (
                row["a"] >= obs.num_actions
                or step in expected
                and obs.labels[row["a"]] != expected[step]
            ):
                (folder / "divergence.json").write_text(
                    json.dumps(
                        {
                            "step": step,
                            "requested": row,
                            "state": host.json("state"),
                            "labels": obs.labels,
                        },
                        ensure_ascii=False,
                    )
                )
                raise ValueError(f"{job['key']}/{side} 第{step}步候选不匹配")
            active = combat and int(obs.cand_ints[row["a"]][0]) == 3
            host.obs({"op": "step", "action": row["a"]})
            host.json("capture_poll")
            if side == "model" and combat and not host.last_obs.in_combat:
                host.json("strategic_tools_enable")
                host.obs({"op": "strategic_observation"})
            after = potions(host)
            gain = after - before
            loss = before - after
            counts["obtained"] += sum(gain.values())
            if active:
                counts["combat_used"] += 1
                # 同一步喝药并生成同种药时，以主动使用动作补记生成。
                if not loss:
                    counts["obtained"] += 1
            elif combat:
                counts["combat_automatic"] += sum(loss.values())
            else:
                counts["outside_loss"] += sum(loss.values())
            removed.update(loss)
            before = after
        original = load(
            (LIVE / "out/baseline" if side == "teacher" else ROOT / "eval/final/live")
            / job["key"]
            / "result.json"
        )
        assert (
            bool(host.last_obs.victory) == original["win"]
            and int(host.last_obs.floor) == original["floor"]
        )
        result = {
            "job": job,
            "counts": dict(counts),
            "removed": dict(removed),
            "replay_equal": True,
            "steps": step + 1,
        }
        (folder / "potion-audit.json").write_text(
            json.dumps(result, ensure_ascii=False) + "\n"
        )
        return job["key"]
    finally:
        host.close()


def main():
    jobs = [
        j | {"side": s}
        for j in load(ROOT / "live-jobs.json")
        for s in ("teacher", "model")
    ]
    jobs = [
        j
        for j in jobs
        if not (OUT / "replay-v2" / j["side"] / j["key"] / "potion-audit.json").exists()
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, key in enumerate(pool.map(one, jobs)):
            print(i + 1, key, flush=True)


if __name__ == "__main__":
    main()
