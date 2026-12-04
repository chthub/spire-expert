"""弥合比例按同分母胜场差计算，拒绝无定义分母。"""

import json

import pytest

from train.sft.combat_27b_data import digest
from train.sft.unified_curve_finalize import gap, verify_subset_files
from train.sft.unified_curve_protocol import dump


def test_gap_original_paired_games():
    assert gap(83, 4, 98) == "79/94（84.0%）"
    assert gap(51, 0, 69) == "51/69（73.9%）"


def test_undefined_gap_rejected():
    with pytest.raises(ValueError):
        gap(10, 10, 10)


def mini_subset(root):
    rows = [{"task": "teacher", "id": "one"}, {"task": "page", "id": "two"}]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (root / "targets.jsonl").write_text(text)
    fields = (
        "entry",
        "world_seed",
        "sampling_seed",
        "max_tokens",
        "max_turns",
        "calls_per_turn",
        "temperature",
        "top_p",
        "thinking",
        "protocol",
        "life_schema",
    )
    job: dict[str, object] = {field: None for field in fields}
    job["id"] = "battle"
    dump(root / "combat-100.json", [job])
    dump(
        root / "protocol.json",
        {
            "targets_sha256": digest(root / "targets.jsonl"),
            "combat_sha256": digest(root / "combat-100.json"),
        },
    )
    for ident in ("initial", "point"):
        metrics = root / ident / "combat/metrics"
        metrics.mkdir(parents=True)
        (root / ident / "offline.jsonl").write_text(text)
        dump(root / ident / "combat/summary.json", [{"job": job}])
    return text


def test_subset_verification_rejects_duplicate_ids(tmp_path):
    text = mini_subset(tmp_path)
    models = [{"id": "point"}]
    assert verify_subset_files(tmp_path, models)["checked"]["point"]["offline_ids"] == 2
    (tmp_path / "point/offline.jsonl").write_text(text + text)
    with pytest.raises(ValueError, match="离线ID"):
        verify_subset_files(tmp_path, models)


def test_subset_verification_rejects_manifest_mutation(tmp_path):
    mini_subset(tmp_path)
    (tmp_path / "targets.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="SHA变化"):
        verify_subset_files(tmp_path, [{"id": "point"}])
