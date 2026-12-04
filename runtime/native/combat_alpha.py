"""CPU-only greedy AlphaDefect practice battles on the frozen native entries."""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from combat_common import ROOT, battle, sha
from combat_host import DLL, Host, W
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import ModelConfig, PolicyValueNet, load_state

WEIGHTS = {
    "DEFECT": "student_e_v165018.pt",
    "REGENT": "regent_student_e8.pt",
    "SILENT": "silent_ema_v26428.pt",
}
NETS = {}
METADATA = {}
HOST = None


class Alpha:
    def begin(self, row, world):
        self.net = NETS[row["character"]]
        self.calls = 0

    def opening(self, opening):
        pass

    def choose(self, host, obs, row):
        # The policy head already cannot see tok_priv; also zero the unused
        # critic input so no true future card order even enters this forward.
        obs.tok_priv = np.zeros_like(obs.tok_priv)
        with torch.inference_mode():
            inputs = collate_ragged(Ragged.from_obs([obs], np.array([0]))).to("cpu")
            logits, _ = self.net(inputs)
            action = int(logits.argmax(-1).item())
            logit = float(logits[0, action])
        assert np.isfinite(logit)
        self.calls += 1
        return action, {"executor": "AlphaDefect", "chosen_logit": logit}

    def stats(self):
        return {
            "calls": self.calls,
            "mode": 0,
            "device": "cpu",
            "privileged_critic_input_zeroed": True,
        }


def preload():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    for role, name in WEIGHTS.items():
        path = W / "out/weights" / name
        blob = torch.load(path, map_location="cpu", weights_only=True)
        net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval().to("cpu")
        load_state(net, blob["state"])
        net.requires_grad_(False)
        NETS[role] = net
        METADATA[role] = {
            "file": name,
            "version": int(blob["version"]),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        print(f"loaded {role} {METADATA[role]}", flush=True)


def close_host():
    global HOST
    if HOST is not None:
        HOST.close()
        HOST = None


def init_worker():
    atexit.register(close_host)


def run_entry(args):
    global HOST
    row, worlds, run_root, config = args
    counts = Counter()
    for world in worlds:
        if HOST is None:
            HOST = Host(f"alpha-worker-{os.getpid()}", timeout=240)
        status = battle(HOST, row, world, Alpha(), run_root, config)
        counts[status] += 1
        if status == "error":
            close_host()
    return row["key"], counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=8)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (ROOT / "selected-entries.jsonl").read_text().splitlines()
    ]
    if args.pilot:
        ordered = []
        for role in WEIGHTS:
            for room in ("monster", "elite", "boss", "event"):
                ordered += [
                    r for r in rows if r["character"] == role and r["room"] == room
                ][: args.pilot]
        rows = ordered
    for directory in (args.output, args.output / "metrics", args.output / "traces"):
        directory.mkdir(parents=True, exist_ok=True)
    preload()
    config = {
        "schema": 1,
        "backend": "native",
        "actor": "AlphaDefect",
        "greedy": True,
        "mode": 0,
        "host_sha256": hashlib.sha256(DLL.read_bytes()).hexdigest(),
        "weights": METADATA,
        "loop_cut": False,
        "stall_turns": 0,
        "max_actions": 3000,
        "max_rounds": 300,
        "code_sha256": {
            name: hashlib.sha256((W / "ours" / name).read_bytes()).hexdigest()
            for name in ("combat_alpha.py", "combat_common.py", "combat_host.py")
        },
    }
    config["id"] = sha(config)
    config_path = args.output / "config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config
    else:
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    started = time.monotonic()
    totals = Counter()
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("fork"), initializer=init_worker
    ) as pool:
        futures = [
            pool.submit(run_entry, (row, range(args.worlds), args.output, config))
            for row in rows
        ]
        for index, future in enumerate(as_completed(futures), 1):
            key, counts = future.result()
            totals.update(counts)
            print(
                json.dumps(
                    {
                        "entries_done": index,
                        "entries_planned": len(rows),
                        "totals": totals,
                        "last": key,
                        "seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    return int(bool(totals["error"]))


if __name__ == "__main__":
    raise SystemExit(main())
