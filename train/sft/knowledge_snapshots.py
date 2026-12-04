"""使用原生Trainer保存模型快照，完整落盘后发布供独立GPU评测的标记。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def publish_snapshot(
    checkpoint: Path,
    run_dir: Path,
    *,
    global_step: int,
    epoch: float,
    phase: str,
) -> dict[str, Any]:
    checkpoint = checkpoint.resolve()
    adapter = (checkpoint / "adapter_config.json").is_file()
    config = checkpoint / ("adapter_config.json" if adapter else "config.json")
    if not config.is_file():
        raise ValueError(f"模型配置尚未落盘：{config}")
    index = checkpoint / "model.safetensors.index.json"
    if adapter:
        weights = [checkpoint / "adapter_model.safetensors"]
    elif index.is_file():
        content = json.loads(index.read_text(encoding="utf-8"))
        weights = [
            checkpoint / name for name in sorted(set(content["weight_map"].values()))
        ]
    else:
        weights = [checkpoint / "model.safetensors"]
    if not weights or any(
        not path.is_file() or path.stat().st_size == 0 for path in weights
    ):
        raise ValueError(f"权重尚未完整落盘：{checkpoint}")
    payload = {
        "schema_version": 1,
        "run_dir": str(run_dir.resolve()),
        "checkpoint": str(checkpoint),
        "global_step": global_step,
        "epoch": epoch,
        "phase": phase,
        "kind": "adapter" if adapter else "full",
        "weights": [
            {"name": path.name, "bytes": path.stat().st_size} for path in weights
        ],
        "published_unix_seconds": time.time(),
        "optimizer_saved": False,
    }
    temporary = checkpoint / "snapshot-ready.json.tmp"
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(checkpoint / "snapshot-ready.json")
    return payload


def make_snapshot_callback() -> Any:
    from transformers import TrainerCallback

    class SnapshotCallback(TrainerCallback):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if state.is_world_process_zero:
                root = Path(args.output_dir)
                publish_snapshot(
                    root / f"checkpoint-{state.global_step}",
                    root,
                    global_step=state.global_step,
                    epoch=float(state.epoch or 0),
                    phase="periodic",
                )

    return SnapshotCallback()
