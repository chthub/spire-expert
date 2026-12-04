"""CPU发布网络走完整局，保存战斗决策的真实执行前后状态供文本对拍。"""

# ruff: noqa: BLE001 — 协议边界逐项记录异常，战斗失败整场退回。
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dagger"))
import collect
from replay_checkpoint import ReplayHost


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--character", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--number", type=int, default=995000)
    args = parser.parse_args()
    role = args.character
    actor = 800 + ("DEFECT", "REGENT", "SILENT", "IRONCLAD", "NECROBINDER").index(role)
    number = args.number
    while int(hashlib.sha256(f"R{actor}_{number}".encode()).hexdigest(), 16) % 20 == 0:
        number += 1
    job = {
        "key": f"{role}-native-combat-check-{number}",
        "character": role,
        "ascension": 0,
        "seed": f"R{actor}_{number}",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out / f"{role}-{number}-points.jsonl.gz", "wt") as stream:

        class CaptureHost(ReplayHost):
            def obs(self, command):
                before = getattr(self, "last_observation", None)
                record = None
                if (
                    command["op"] == "step"
                    and before is not None
                    and before.in_combat
                    and not before.done
                ):
                    raw = self.json("native_board")
                    captures = [
                        json.loads(line)
                        for line in Path(self.capture).read_text().splitlines()
                        if line
                    ]
                    opening = next(
                        item for item in reversed(captures) if item["kind"] == "entry"
                    )
                    kind = opening["room"].lower()
                    context = {
                        "character": role.capitalize(),
                        "ascension": 0,
                        "act": raw.get("act", before.act),
                        "floor": before.floor,
                        "room_type": kind
                        if kind in {"monster", "elite", "boss", "event"}
                        else "monster",
                    }
                    record = {
                        "before": raw,
                        "context": context,
                        "native_action": command["action"],
                        "observation": {
                            k: getattr(before, k).tolist()
                            for k in (
                                "header",
                                "tok_ints",
                                "tok_feats",
                                "cand_ints",
                                "cand_feats",
                            )
                        },
                    }
                result = super().obs(command)
                if record is not None:
                    try:
                        record["after"] = self.json("native_board")
                    except Exception as error:
                        record["after_error"] = str(error)
                    record["terminal"] = bool(result.done or not result.in_combat)
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                return result

        collect.ReplayHost = CaptureHost
        collect.collect(job, args.out / "games", annotate=False, policy="teacher")


if __name__ == "__main__":
    main()
