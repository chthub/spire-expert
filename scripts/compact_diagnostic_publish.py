"""把完整诊断局发布到现有只读浏览页；保留实际消息与紧凑快照，禁止入训。"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import re
from pathlib import Path
from typing import Any

from eval.viewer import read_records

LOG_ROOT = Path("log/compact_preview_runs_20261119")
SOURCE = release_path('COMPACT_DIAGNOSTIC_PUBLISH_DATA_EVAL_COMPACT_DIAGNOSTIC_GAMES', 'data/eval/compact_diagnostic_games')
# 浏览页用目录数字索引对局；多个角色或进阶可以共用真实种子。
RUNS = (
    "Ironclad-A10-35", "Silent-A10-35", "Defect-A10-32", "Regent-A10-32",
    "Necrobinder-A10-29", "Ironclad-A0-32-boots", "Ironclad-A10-32",
)


def viewer_row(row: dict[str, Any]) -> dict[str, Any]:
    """仅为浏览页展开紧凑摘要字段，原快照和 model messages 不改写。"""
    compact = row.get("公开局面")
    if not isinstance(compact, dict) or "概要" not in compact:
        return row
    player = re.fullmatch(r"(\d+)/(\d+)\|金币(\d+)\|.*", compact["玩家"])
    room = re.fullmatch(r"([^|]+)\|层数(\d+)(?:\|.*)?", compact["当前房间"])
    act = re.fullmatch(r"地图(\d+)", compact["概要"].split("|")[3])
    if not (player and room and act):
        raise ValueError("紧凑快照缺少浏览页所需的玩家、层数或幕数")
    public = {
        **compact,
        "玩家": {"生命": int(player[1]), "最大生命": int(player[2]), "金币": int(player[3]),
               "紧凑原文": compact["玩家"]},
        "当前房间": {"类型": room[1].split("(", 1)[0], "位置": room[1], "紧凑原文": compact["当前房间"]},
        "当前阶段": compact["当前决策"]["标题"],
        "层数": int(room[2]),
        "幕数": int(act[1]),
    }
    return {**row, "公开局面": public, "紧凑公开局面": compact}


def publish(source: Path = SOURCE, log_root: Path = LOG_ROOT) -> None:
    for index, name in enumerate(RUNS, 1):
        run = source / f"{name}-reviewed-quick"
        records = read_records(run / "requests.jsonl")
        if records[-1].get("status") not in {"death", "victory"}:
            raise ValueError(f"{name} 未打到终局")
        target = log_root / f"seed-{index:02d}"
        target.mkdir(parents=True, exist_ok=True)
        staged = target / "model.jsonl.tmp"
        with staged.open("w", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(viewer_row(row), ensure_ascii=False, allow_nan=False) + "\n")
        staged.replace(target / "model.jsonl")
    protocol = {"protocol": {"model": {"repository": "本地 PPO 老师与选路脚本（诊断，禁止入训）"}}}
    (log_root / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT)
    args = parser.parse_args()
    publish(args.source, args.log_root)
    print(f"已发布 {len(RUNS)} 局：{args.log_root}")


if __name__ == "__main__":
    main()
