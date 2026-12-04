"""从已核验检查点补编不可用净调用；原动作及旧标签保留，不重打实际游戏。"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
from pathlib import Path

import replay_checkpoint as bootstrap

RUNTIME_ROOT = bootstrap.ROOT
from collect import write
from strategic_tool_trace import ToolTrace
from teacher import Teacher, current_observation, inference


def repair(folder, point=None):
    folder = Path(folder)
    result = json.loads((folder / "result.json").read_text())
    labels = json.loads((folder / "labels.json").read_text())
    selected = [
        tag
        for tag in labels
        if not tag["usable"]
        and "老师未到本幕结尾" not in str(tag.get("error"))
        and (point is None or tag["point"] == point)
    ]
    if not selected:
        return
    begin = time.monotonic()
    teacher = Teacher(result["job"], folder / "repair")
    before = folder / "labels.before-repair.json"
    if not before.exists():
        shutil.copy2(folder / "labels.json", before)
    fixed = []
    audit = []
    try:
        for old in selected:
            start = time.monotonic()
            with gzip.open(
                folder / "checkpoints" / f"{old['native_step']:05d}.json.gz", "rt"
            ) as f:
                checkpoint = json.load(f)
            target = teacher.pool[1].restore_into(checkpoint)
            page = teacher.game(target, enable_tools=False).surface()
            tag = teacher.label(checkpoint, page, full_route=old.get("route", False))
            same = [a["a"] for a in tag["source_actions"]] == [
                a["a"] for a in old["source_actions"]
            ]
            if not same:
                raise RuntimeError("补编老师原生动作与原标签不一致")
            entry = {
                "point": old["point"],
                "old_error": old.get("error"),
                "new_error": tag.get("error"),
                "fixed": False,
            }
            if tag["usable"]:
                target = teacher.pool[1].restore_into(checkpoint)
                game = teacher.game(target, old["native_step"])
                recorder = ToolTrace(
                    {
                        **result["job"],
                        "key": result["job"]["key"] + f"-point-{old['point']:04d}",
                    }
                )
                compiled = []

                def probability(owner, command, records=compiled):
                    obs, indices = current_observation(owner)
                    greedy, p = inference(teacher.net, obs)
                    action = command["action"]
                    records.append(
                        {
                            "action": action,
                            "probability": p[indices.index(action)]
                            if action in indices
                            else 0.0,
                            "greedy_action": indices[greedy],
                            "decision": obs.decision.name,
                        }
                    )

                target.step_hook = probability
                try:
                    response = recorder.call(
                        game, tag["label"]["name"], tag["label"]["arguments"]
                    )
                finally:
                    target.step_hook = None
                if response.reason == "invalid":
                    raise RuntimeError(response.text())
                doc = recorder.document(
                    {"win": None, "floor": target.last_obs.floor}, complete=True
                )
                for room in doc["rooms"]:
                    room.update(usable=True, training_usable=True, unusable_reasons=[])
                    for turn in room["turns"]:
                        if turn["role"] == "assistant":
                            turn.update(
                                training_usable=True,
                                selected_probabilities=[
                                    p["probability"] for p in compiled
                                ],
                                dagger_point=old["point"],
                            )
                doc["meta"].update(
                    dagger=True,
                    seed=result["job"]["seed"],
                    source_native_step=old["native_step"],
                    teacher="AlphaDefect greedy",
                    checkpoint_digest=checkpoint["digest"],
                )
                sample = folder / "samples" / f"{old['point']:04d}" / "viewer.json"
                if sample.exists():
                    backup = folder / "repair/old-samples" / f"{old['point']:04d}.json"
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sample, backup)
                write(sample, doc)
                replacement = {
                    **old,
                    **tag,
                    "point": old["point"],
                    "native_step": old["native_step"],
                    "compiled_probabilities": compiled,
                    "sample": str(sample),
                    "total_seconds": old["total_seconds"] + time.monotonic() - start,
                    "repair": True,
                }
                labels[old["point"]] = replacement
                fixed.append(old["point"])
                entry["fixed"] = True
            audit.append(entry)
            print(entry, flush=True)
    finally:
        teacher.close()
    elapsed = time.monotonic() - begin
    result["label_seconds"] += elapsed
    result["seconds"] += elapsed
    result["usable"] = sum(tag["usable"] for tag in labels)
    result["repair_seconds"] = result.get("repair_seconds", 0) + elapsed
    write(folder / "labels.json", labels)
    write(folder / "result.json", result)
    write(
        folder / "repair/audit.json",
        {"fixed": fixed, "seconds": elapsed, "details": audit},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("game", type=Path)
    p.add_argument("--point", type=int)
    a = p.parse_args()
    repair(a.game, a.point)
