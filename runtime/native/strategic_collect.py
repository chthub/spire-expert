"""CPU 整局／既有轨迹重放；局外原生状态、全候选概率和价值逐局落盘。"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import selectors
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from combat_host import D, Host, W
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import ModelConfig, PolicyValueNet, load_state
from sts2rl.replay import describe

ROLES = {
    "DEFECT": ("student_e_v165018.pt", 19),
    "REGENT": ("regent_student_e8.pt", 20),
    "SILENT": ("silent_ema_v26428.pt", 23),
}
NETS = {}
BASE = Path(
    os.environ.get("AD_STRATEGIC_BASE", str(W / "out/strategic-pages/revision3"))
)
WORK = BASE / "work"
DLL = Path(
    os.environ.get(
        "AD_STRATEGIC_DLL", str(W / "out/strategic-host/releases/v5/Sts2Headless.dll")
    )
)


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


class StrategicHost(Host):
    def __init__(self, key, capture):
        profile = WORK / "profiles" / key
        profile.mkdir(parents=True, exist_ok=True)
        self.log = (profile / "host.log").open("a")
        self.timeout = 240
        env = dict(
            os.environ,
            HOME=str(profile),
            DOTNET_CLI_HOME=str(profile),
            DOTNET_ROOT=str(D.parent),
            DOTNET_PROCESSOR_COUNT="1",
            DOTNET_CLI_TELEMETRY_OPTOUT="1",
            DOTNET_NOLOGO="1",
            AD_CAPTURE_PATH=str(capture),
            AD_EXPORTER_DLL=str(W / "out/combat-host/serializer/Sts2Headless.dll"),
            STS2_LOCALIZATION_DIR=str(W / "out/game/res/localization/eng"),
        )
        self.p = subprocess.Popen(
            [str(D), str(DLL), "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=env,
            bufsize=0,
            start_new_session=True,
            cwd=W,
        )
        self.stdin, self.stdout = self.p.stdin, self.p.stdout
        assert self.stdin is not None and self.stdout is not None
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.stdout, selectors.EVENT_READ)


def preload():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    for role, (filename, _) in ROLES.items():
        blob = torch.load(
            W / "out/weights" / filename, map_location="cpu", weights_only=True
        )
        net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
        load_state(net, blob["state"])
        net.requires_grad_(False)
        NETS[role] = net


def inference(obs, role):
    assert not obs.tok_priv.any()
    assert not any(int(t[0]) in (17, 20) for t in obs.tok_ints)
    net = NETS[role]
    with torch.inference_mode():
        batch = collate_ragged(
            Ragged.from_obs([obs], np.array([1])), attend=net.cfg.macro_attend
        )
        logits, value = net(batch.to("cpu"))
        p = torch.softmax(logits[0, : obs.num_actions].float(), -1).tolist()
        action = int(logits.argmax(-1).item())
    return action, p, float(value.reshape(-1)[0])


def run_game(job):
    key = job["key"]
    folder = WORK / "games" / key
    shared = BASE / "raw" / key
    if (shared / "result.json").exists():
        return json.loads((shared / "result.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    capture = folder / "battles.jsonl"
    capture.write_text("")
    role = job["character"]
    request = {
        "op": "reset",
        "mode": "run",
        "character": role,
        "ascension": job["ascension"],
        "seed": job["seed"],
        "obs_format": ROLES[role][1],
        "snapshots": True,
        "labels": True,
        "route_summary": True,
        "loop_cut": job.get("loop_cut", False),
        "stall_turns": job.get("stall_turns", 0),
    }
    replay = None
    if job.get("replay"):
        with gzip.open(job["replay"], "rt") as f:
            next(f)
            replay = [json.loads(line) for line in f]
    started = time.monotonic()
    strategic, steps, battle_potions, last_map = 0, 0, {}, None
    checkpoint_step = None
    host = StrategicHost(key, capture)
    try:
        with (
            gzip.open(folder / "replay.jsonl.gz", "wt", encoding="utf-8") as trace,
            gzip.open(folder / "decisions.jsonl.gz", "wt", encoding="utf-8") as stream,
            gzip.open(
                folder / "pre-room-checkpoints.jsonl.gz", "wt", encoding="utf-8"
            ) as checkpoints,
        ):
            trace.write(json.dumps({"character": role, "seed": job["seed"], "ascension": job["ascension"]}) + "\n")
            obs = host.obs(request)
            while not obs.done and not obs.stuck and obs.num_actions:
                record = None
                if steps >= 6000:
                    raise RuntimeError("整局超过6000动作")
                action, probabilities, value = inference(obs, role)
                if replay is not None:
                    expected = replay[steps]
                    action = int(expected["a"])
                    actual = describe(obs, action, np.zeros(obs.num_actions))
                    for field, datum in expected.items():
                        if field != "pr" and actual.get(field) != datum:
                            raise AssertionError(
                                (steps, field, actual.get(field), datum)
                            )
                if not obs.in_combat:
                    if obs.decision.name == "MAP":
                        checkpoint_step = steps
                        checkpoints.write(
                            json.dumps(
                                {
                                    "before_step": steps,
                                    "run_save": host.json("strategic_checkpoint"),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    public_details = host.json("strategic_public")
                    state = host.json("state")
                    state.pop("rng_counters", None)
                    player = host.json("player")
                    player["snapshot"] = json.loads(player["snapshot"])
                    info = host.json("runinfo")
                    # 只留当前幕地图和本幕已公开的名称；不落盘未来遭遇、事件池及随机数游标。
                    act = info["act"]
                    current = info["acts"][act]
                    last_map = {
                        "act": act,
                        "name": current["id"],
                        "boss": current.get("boss"),
                        "nodes": info["map"],
                    }
                    raw = {
                        n: getattr(obs, n).tolist()
                        for n in (
                            "header",
                            "tok_ints",
                            "tok_feats",
                            "cand_ints",
                            "cand_feats",
                        )
                    }
                    raw["labels"] = obs.labels
                    raw["extra"] = {
                        k: v for k, v in (obs.extra or {}).items() if k == "shop"
                    }
                    record = {
                        "schema": "native-strategic-v5",
                        "automatic": obs.num_actions == 1,
                        "pre_room_checkpoint_step": checkpoint_step,
                        "key": key,
                        "step": steps,
                        "character": role,
                        "seed": job["seed"],
                        "ascension": job["ascension"],
                        "decision": obs.decision.name,
                        "in_combat": False,
                        "action": action,
                        "probabilities": probabilities,
                        "value": value,
                        "state": state,
                        "public_details": public_details,
                        "player": player,
                        "map": last_map,
                        "observation": raw,
                        "elapsed_seconds": time.monotonic() - started,
                    }
                    strategic += 1
                if obs.in_combat and int(obs.cand_ints[action, 0]) == 3:
                    poll = host.json("capture_poll")
                    index = str(poll["active_id"])
                    battle_potions[index] = battle_potions.get(index, 0) + 1
                trace.write(json.dumps({"a": action, "d": int(obs.header[1])}) + "\n")
                obs = host.obs({"op": "step", "action": action})
                if record is not None:
                    if record["automatic"]:
                        result_state = host.json("state")
                        result_state.pop("rng_counters", None)
                        record["execution_result"] = result_state
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                steps += 1
            host.json("capture_poll")
            terminal_public = host.json("strategic_public")
            store(folder / "terminal-public.json", terminal_public)
            assert not obs.stuck and obs.done
            if replay is not None:
                assert steps == len(replay)
                assert (bool(obs.victory), int(obs.floor)) == (
                    job["expected_win"],
                    job["expected_floor"],
                )
        result = {
            **job,
            "complete": True,
            "win": bool(obs.victory),
            "floor": int(obs.floor),
            "act": int(obs.act),
            "steps": steps,
            "strategic": strategic,
            "seconds": time.monotonic() - started,
            "active_potions": battle_potions,
        }
    except Exception as e:  # noqa: BLE001 -- 单局失败完整落盘，其他局继续。
        result = {
            **job,
            "complete": False,
            "error": repr(e),
            "steps": steps,
            "strategic": strategic,
            "seconds": time.monotonic() - started,
        }
    finally:
        host.close(force=True)
    store(folder / "result.json", result)
    if not result["complete"]:
        shared = BASE / "errors" / key
    shared.mkdir(parents=True, exist_ok=True)
    for filename in (
        "replay.jsonl.gz",
        "decisions.jsonl.gz",
        "pre-room-checkpoints.jsonl.gz",
        "battles.jsonl",
        "terminal-public.json",
        "result.json",
    ):
        if (folder / filename).exists():
            temp = shared / (filename + ".tmp")
            shutil.copyfile(folder / filename, temp)
            temp.replace(shared / filename)
    return result


def seed_manifest():
    # 外部仓库已固定提交；读取已核对的种子名单，避免每批重复扫描共享盘。
    cache = BASE / "seed-manifest.json"
    if cache.exists():
        return json.loads(cache.read_text())
    used = set()
    csvs = sorted((W / "upstream/results").rglob("*.csv"))
    for path in csvs:
        with path.open() as f:
            for row in csv.DictReader(f):
                if row.get("seed"):
                    used.add(row["seed"])
    for path in (W / "upstream/seeds").glob("*.json"):
        blob = json.loads(path.read_text())
        used.update(blob.get("eval", []))
    seeds = json.loads((W / "upstream/seeds/W1.json").read_text())["seeds"]
    reserved = {str(i) for i in range(20)} | {"913", "914"}
    available = [
        {"pool_index_1based": i + 1, "seed": seed}
        for i, seed in enumerate(seeds)
        if seed not in used | reserved and i >= 8400
    ]
    assert len(available) >= 70
    manifest = {
        "pool": "W1",
        "exclusion_csvs": len(csvs),
        "used_seeds": len(used),
        "selected": available[:70],
    }
    store(BASE / "seed-manifest.json", manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--panel",
        choices=("smoke", "source150", "low300", "production60", "custom"),
        required=True,
    )
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--character", choices=list(ROLES), default="DEFECT")
    p.add_argument("--seed-start", type=int)
    p.add_argument("--seed-end", type=int)
    p.add_argument("--ascension", type=int, default=10)
    args = p.parse_args()
    assert 1 <= args.workers <= 24
    manifest = seed_manifest()
    jobs = []
    if args.panel == "source150":
        for role in ROLES:
            src = W / ("out/eval" if role == "DEFECT" else "out/eval-paper") / role
            for line in (src / "runs_s0.jsonl").read_text().splitlines():
                summary = json.loads(line)
                replay = next(
                    (src / "A10/replays").glob(f"v*_{summary['seed']}.jsonl.gz")
                )
                jobs.append(
                    {
                        "key": f"source-{role}-{summary['seed']}",
                        "character": role,
                        "seed": summary["seed"],
                        "ascension": 10,
                        "replay": str(replay),
                        "expected_win": summary["win"],
                        "expected_floor": summary["floor"],
                    }
                )
    elif args.panel == "custom":
        assert args.seed_start and args.seed_end and args.seed_start <= args.seed_end
        seeds = json.loads((W / "upstream/seeds/W1.json").read_text())["seeds"]
        allowed = {x["seed"] for x in manifest["selected"]}
        for i in range(args.seed_start - 1, args.seed_end):
            assert seeds[i] in allowed, "种子必须在已排除公开评测的选定区间"
            jobs.append(
                {
                    "key": f"custom-{args.character}-A{args.ascension}-{seeds[i]}",
                    "character": args.character,
                    "seed": seeds[i],
                    "ascension": args.ascension,
                }
            )
    else:
        for role in ROLES:
            for asc in (0, 5) if args.panel == "low300" else (10,):
                rows = (
                    manifest["selected"][:50]
                    if args.panel == "low300"
                    else manifest["selected"][50:70]
                )
                for row in rows:
                    jobs.append(
                        {
                            "key": f"{args.panel}-{role}-A{asc}-{row['seed']}",
                            "character": role,
                            "seed": row["seed"],
                            "ascension": asc,
                            "pool_index_1based": row["pool_index_1based"],
                        }
                    )
        if args.panel == "smoke":
            jobs = [next(j for j in jobs if j["character"] == r) for r in ROLES]
    store(BASE / f"{args.panel}-panel.json", jobs)
    preload()
    started = time.monotonic()
    totals = {"complete": 0, "error": 0}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        futures = [pool.submit(run_game, job) for job in jobs]
        for n, future in enumerate(as_completed(futures), 1):
            r = future.result()
            totals["complete" if r["complete"] else "error"] += 1
            print(
                json.dumps(
                    {
                        "done": n,
                        "planned": len(jobs),
                        "totals": totals,
                        "last": r["key"],
                        "seconds": time.monotonic() - started,
                        "error": r.get("error"),
                    }
                ),
                flush=True,
            )
    store(
        BASE / f"{args.panel}-timing.json",
        {
            "seconds": time.monotonic() - started,
            "workers": args.workers,
            "jobs": len(jobs),
            **totals,
        },
    )
    return int(totals["error"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
