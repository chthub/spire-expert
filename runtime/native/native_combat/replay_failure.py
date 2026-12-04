"""按既有模型工具与本体原子动作重放，只用于恢复失败点的CPU诊断。"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "local/ours")
import live_env as env
from eval.strategic_tool_harness import StrategicToolHarness
from live_native_game import RuntimeGame
from sim.native_strategic import NativeStrategicAdapter
from strategic_json_host import JsonHost


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    result = json.loads((a.source / "result.json").read_text())
    job = json.loads((a.source / "panel-result.json").read_text())["job"]
    role = job["character"]
    os.environ["STS2_GAME_DIR"] = str(env.W / "out/game")
    source = a.source / "events.jsonl"
    source = source if source.exists() else source.with_suffix(".jsonl.gz")
    with gzip.open(source, "rt") if source.suffix == ".gz" else source.open() as stream:
        records = [json.loads(line) for line in stream]
    host = JsonHost(
        "repair-replay-" + job["key"],
        dll=env.W / f"out/native-combat/hosts/{env.PROFILE}/release/Sts2Headless.dll",
        root=a.out / "hosts",
        capture=a.out / "battles.jsonl",
    )
    adapter = NativeStrategicAdapter(
        env.W / "out/game/res/localization/zhs",
        vocabulary=tuple(
            (env.W / f"out/strategic-host-v8/{env.PROFILE}/catalog/vocab.txt")
            .read_text()
            .splitlines()
        ),
    )

    def factory(step):
        return host.public_row(
            job["key"], role, job["ascension"], job["seed"], step, tool_mode=True
        )

    try:
        host.obs(next(r["request"] for r in records if r["kind"] == "reset"))
        game = RuntimeGame(host, adapter, factory)
        h = StrategicToolHarness(game, lambda *args: 0, 32768, 768)
        with gzip.open(a.out / "points.jsonl.gz", "wt") as output:
            for record in records:
                if record["kind"] == "tool":
                    h.request()
                    h.call(record["name"], record["arguments"])
                    if game.native_step != record["native_step"]:
                        raise RuntimeError(
                            f"战略步数偏离:{game.native_step}/{record['native_step']}:{record['name']}"
                        )
                elif record["kind"] == "combat_outcome":
                    host.json("strategic_tools_enable")
                    host.obs({"op": "strategic_observation"})
                    game.refresh()
                elif record["kind"] == "combat_action":
                    if game.native_step < record["native_step"]:
                        h.request()
                    before = host.json("native_board")
                    obs = host.last_observation
                    if game.native_step != record["native_step"]:
                        raise RuntimeError(
                            f"战斗步数偏离:{game.native_step}/{record['native_step']}"
                        )
                    after_obs = host.obs({"op": "step", "action": record["action"]})
                    after = host.json("native_board")
                    game.native_step += 1
                    game.refresh()
                    if int(after_obs.hp) != record["next_hp"]:
                        raise RuntimeError(
                            f"战斗HP偏离:{after_obs.hp}/{record['next_hp']}"
                        )
                    context = {
                        "character": role.capitalize(),
                        "ascension": job["ascension"],
                        "act": before["act"],
                        "floor": record.get("floor", obs.floor),
                        "room_type": before["context"]["room_type"].lower(),
                    }
                    row = {
                        "before": before,
                        "after": after,
                        "context": context,
                        "native_action": record["action"],
                        "native_step": record["native_step"],
                        "observation": {
                            key: getattr(obs, key).tolist()
                            for key in (
                                "header",
                                "tok_ints",
                                "tok_feats",
                                "cand_ints",
                                "cand_feats",
                            )
                        },
                        "terminal": bool(after_obs.done or not after_obs.in_combat),
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    if before.get("native_choice") or after.get("native_choice"):
                        print(
                            record["native_step"],
                            json.dumps(
                                {
                                    "before": before.get("native_choice"),
                                    "after": after.get("native_choice"),
                                },
                                ensure_ascii=False,
                            )[:1400],
                            flush=True,
                        )
        (a.out / "summary.json").write_text(
            json.dumps(
                {
                    "complete": True,
                    "native_steps": game.native_step,
                    "source_win": result["win"],
                }
            )
            + "\n"
        )
    finally:
        host.close()


if __name__ == "__main__":
    main()
