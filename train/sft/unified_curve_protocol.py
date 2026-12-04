"""两版存档曲线的固定评测清单；只引用已冻结的留出题。"""

import json
import os
import random
from pathlib import Path

from train.sft.combat_27b_data import digest
from train.sft.unified_data import lines
from train.sft.unified_v2_protocol import SOURCE as V1
from train.sft.unified_v2_protocol import dump, load

LOCAL = Path(
    os.environ.get("STS2_CURVE_ROOT", "local/unified-curves-v1")
)
PUBLISH = Path(
    os.environ.get("STS2_CURVE_PUBLISH", "outputs/training-27b/unified-curves-v1")
).resolve()
V2 = Path(os.environ.get("STS2_CURVE_V2", "local/unified-v2"))
REPO = Path(__file__).resolve().parents[2]


def checkpoint_steps(updates):
    if updates <= 0:
        raise ValueError("训练步数必须为正")
    return sorted({*range(1000, updates + 1, 1000), updates})


def freeze():
    LOCAL.mkdir(parents=True, exist_ok=True)
    target_file = LOCAL / "targets.jsonl"
    if (LOCAL / "protocol.json").exists():
        protocol = load(LOCAL / "protocol.json")
        if (
            digest(target_file) != protocol["targets_sha256"]
            or digest(LOCAL / "combat-100.json") != protocol["combat_sha256"]
        ):
            raise ValueError("冻结曲线清单变化")
        return
    original = list(lines(V1 / "eval-targets.jsonl"))
    rng = random.Random(20261130)
    chosen = [r for r in original if r["task"] == "teacher"]
    for task in ("page", "map", "knowledge"):
        pool = [r for r in original if r["task"] == task]
        chosen.extend(sorted(rng.sample(pool, 500), key=lambda r: r["id"]))
    if len(chosen) != 22988:
        raise ValueError("曲线清单规模不同")
    cases = rng.sample(load(V1 / "combat-300.json"), 100)
    dump(LOCAL / "combat-100.json", cases)
    with target_file.open("w") as f:
        for row in chosen:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    models = []
    updates = load(V2 / "planned.json")["updates"]
    v2_steps = checkpoint_steps(updates)
    for version, root, steps in [
        ("v1", V1, [500, 1000, 1500, 2000, 2500, 2744]),
        ("v2", V2, v2_steps),
    ]:
        shared = (
            REPO
            / "outputs/training-27b"
            / (
                "unified-v1-balanced"
                if version == "v1"
                else os.environ.get(
                    "STS2_UNIFIED_PUBLISH", "outputs/training-27b/unified-v2"
                )
                .rstrip("/")
                .split("/")[-1]
            )
            / "formal"
        )
        for step in steps:
            path = root / "formal" / f"step-{step:06d}"
            if not (path / 'adapter_model.safetensors').is_file():
                path = shared / path.name
            if not (path / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(path)
            reuse = str(root / "eval/final") if step == steps[-1] else None
            cached_v1 = os.environ.get("STS2_CURVE_REUSE_V1")
            if version == "v1" and cached_v1:
                reuse = str(Path(cached_v1) / f"v1-{step:06d}")
            models.append(
                {
                    "id": f"{version}-{step:06d}",
                    "version": version,
                    "step": step,
                    "source": str(path),
                    "reuse_full": reuse,
                }
            )
    dump(LOCAL / "models.json", models)
    dump(
        LOCAL / "protocol.json",
        {
            "targets_sha256": digest(target_file),
            "combat_sha256": digest(LOCAL / "combat-100.json"),
            "seed": 20261130,
            "teacher_calls": 21488,
            "page": 500,
            "map": 500,
            "knowledge": 500,
            "combat": 100,
            "plateau_tolerance_pp": 1.0,
            "plateau_definition": "后续所有存档距该版最高严格一致率不超过1个百分点的最早观测存档",
            "chronology": "两版均已训练完成，本次为训练后补测；不声称已经实施训练前预算调整",
            "process_limit": 96,
            "gpu_replicas": 8,
            "tensor_parallel": 1,
        },
    )


if __name__ == "__main__":
    freeze()
