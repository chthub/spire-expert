"""统一训练第二版的独立目录与冻结评测清单；不修改第一版。"""

from release_config import path as release_path

import json
import os
from collections import Counter
from pathlib import Path

from train.sft.combat_27b_data import digest
from train.sft.unified_protocol import STRATEGIC_SYSTEM

SOURCE = release_path('UNIFIED_V2_PROTOCOL__LOCAL_SHARE_STS2_TRAIN_UNIFIED_V1_BALANCED', 'local/sts2-train/unified-v1-balanced')
LOCAL = Path(
    os.environ.get("STS2_UNIFIED_ROOT", "local/unified-v2")
)
PUBLISH = Path(
    os.environ.get("STS2_UNIFIED_PUBLISH", "outputs/training-27b/unified-v2")
).resolve()
REPORT = Path(os.environ.get("STS2_UNIFIED_REPORT", "log/27B统一训练_第二版.md"))
SEED_POOL = release_path('UNIFIED_V2_PROTOCOL_LOCAL_W1_JSON', 'local/W1.json')
DIFF = release_path('UNIFIED_V2_PROTOCOL_OUTPUTS_COMBAT_27B_UNIFIED_V1_BALANCED_DECISION_DIFF', 'outputs/training-27b/unified-v1-balanced/decision-diff')
BUDGETS = {
    "局外": 240_000_000,
    "读图": 19_200_000,
    "局外读页": 9_600_000,
    "局内": 28_800_000,
    "规则知识": 22_400_000,
}


def load(path):
    return json.loads(Path(path).read_bytes())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def freeze_inputs():
    if LOCAL.name != "unified-v2-unfiltered":
        raise ValueError("修订版必须通过独立unified-v2-unfiltered目录运行，旧版只读")
    LOCAL.mkdir(parents=True, exist_ok=True)
    if LOCAL.resolve() == SOURCE.resolve():
        raise ValueError("第二版必须使用独立目录")
    for name in (
        "initial.json",
        "eval-targets.jsonl",
        "eval-target-counts.json",
        "combat-300.json",
        "split",
    ):
        path = LOCAL / name
        if not path.exists():
            path.symlink_to(SOURCE / name, target_is_directory=(SOURCE / name).is_dir())
    old = load(SOURCE / "live-jobs.json")
    pool = load(SEED_POOL)["seeds"]
    old_seeds = {j["seed"] for j in old}
    indices = [pool.index(s) for s in old_seeds]
    added = [s for s in pool[max(indices) + 1 :] if s not in old_seeds][:20]
    assert len(added) == 20 and len(old_seeds) == 20
    excluded = set(
        load("local/exclusions.json")[
            "excluded_seeds"
        ]
    )
    assert set(added) | old_seeds <= excluded
    templates = {}
    for j in old:
        templates.setdefault((j["character"], j["ascension"]), j)
    extra = [
        j | {"seed": s, "key": f"{role}-A{a:02d}-{s}"}
        for (role, a), j in templates.items()
        for s in added
    ]
    jobs = old + extra
    assert len(jobs) == 600 and len({j["key"] for j in jobs}) == 600
    assert set(Counter((j["character"], j["ascension"]) for j in jobs).values()) == {40}
    for name, value in [
        ("live-jobs.json", jobs),
        ("live-jobs-added.json", extra),
        ("live-jobs-original.json", old),
    ]:
        path = LOCAL / name
        if path.exists() and load(path) != value:
            raise ValueError(f"冻结清单变化：{path}")
        if not path.exists():
            dump(path, value)
    dump(
        LOCAL / "protocol.json",
        {
            "version": 2,
            "source": str(SOURCE),
            "root": str(LOCAL),
            "publish": str(PUBLISH),
            "budgets": BUDGETS,
            "probability_filter": "none",
            "confidence_usage": "evaluation_buckets_only",
            "report": str(REPORT),
            "strategic_system": STRATEGIC_SYSTEM,
            "seed_pool": str(SEED_POOL),
            "seed_pool_sha256": digest(SEED_POOL),
            "original_seed_indices_0based": sorted(indices),
            "added_seeds": added,
            "protected_entire_seed_pool": True,
            "evaluation_sha256": {
                n: digest(LOCAL / n)
                for n in ("eval-targets.jsonl", "combat-300.json", "live-jobs.json")
            },
        },
    )
    print(
        json.dumps(
            {"root": str(LOCAL), "jobs": len(jobs), "added_seeds": added},
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    freeze_inputs()
