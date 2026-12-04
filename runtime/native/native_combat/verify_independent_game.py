"""真实独立模型整局验收；不把该诊断局并入原300×2正式统计。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    root = a.runtime
    game = root / "out/independent-llm"
    result = json.loads((game / "result.json").read_text())
    if not result["complete"]:
        raise RuntimeError("独立局没有完整结算")
    actions = Counter()
    with (game / "events.jsonl").open() as stream:
        for record in map(json.loads, stream):
            if record["kind"] == "combat_action":
                actions[record["executor"]] += 1
    if actions["llm"] == 0:
        raise RuntimeError("独立局没有真实执行模型战斗动作")
    audit = root / "out/independent-audit"
    main_pid = (game / "main.pid").read_text().strip()
    main_marker = audit / f"{main_pid}.json"
    if not json.loads(main_marker.read_text())["final"]:
        raise RuntimeError("独立主进程尚未退出")
    # 审计截至本局主进程退出，后续单独进行的推演诊断另行验收。
    guards = [
        json.loads(path.read_text())
        for path in audit.glob("*.json")
        if path.stat().st_mtime_ns <= main_marker.stat().st_mtime_ns
    ]
    ignored_virtual = {}
    foreign = {}
    for record in guards:
        for name, path in record["foreign_modules"].items():
            if (
                name in {"torch.ops", "torch.classes"}
                and not Path(path).is_absolute()
                and not Path(path).is_file()
            ):
                ignored_virtual[name] = path
            else:
                foreign[name] = path
    if not guards or foreign or any(record["blocked"] for record in guards):
        raise RuntimeError("独立读取保护未通过")
    battles = result["combat_records"]
    fallback = sum(bool(record["fallback"]) for record in battles)
    report = {
        "complete": True,
        "job": {
            key: result[key]
            for key in ("key", "character", "seed", "ascension", "profile")
        },
        "native_terminal": True,
        "win": result["win"],
        "battles": len(battles),
        "fallback_battles": fallback,
        "executor_actions": dict(actions),
        "model_requests": sum(record["requests"] for record in battles),
        "audit_processes": len(guards),
        "audit_pids": sorted(record["pid"] for record in guards),
        "blocked_reads": 0,
        "foreign_source_modules": foreign,
        "ignored_virtual_module_files": ignored_virtual,
        "formal_inclusion": False,
        "runtime": str(root),
    }
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
