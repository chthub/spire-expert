"""全量汇总与数据卡的离线集成测试，原生重执行单独由正式抽查完成。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagen.knowledge.combo import SYSTEM
from datagen.knowledge.combo import full_report as report
from datagen.knowledge.combo.full_common import PREFIXES, Record, json_line, read_rows


def _row(layer: int, split: str, index: int = 0) -> Record:
    ids = {
        (1, "train"): "BASH",
        (1, "exam"): "ANGER",
        (2, "train"): "CLOAK_AND_DAGGER",
        (2, "exam"): "DAGGER_SPRAY",
        (3, "train"): "LEAP",
        (3, "exam"): "CLAW",
        (4, "train"): "GATHER_LIGHT",
        (4, "exam"): "ASTRAL_PULSE",
    }
    label = "训练" if split == "train" else "闭卷"
    question = f"第{layer}层{label}例{index}，会造成多少伤害？"
    text = "造成10点伤害，6＋力量4＝10。"
    return {
        "id": f"full.unit.{layer}.{split}.{index}",
        "layer": layer,
        "split": split,
        "question": question,
        "answer": {"伤害": 10},
        "answer_text": text,
        "metadata": {
            "preview_only": False,
            "game_version": "v0.111.0",
            "character": "Ironclad",
            "source_seed": 100000 if split == "train" else 200000,
            "hand_card_ids": [ids[layer, split]],
            "card_ids": [ids[layer, split]],
            "primary_card_id": ids[layer, split],
            "ascension": 0,
            "variation_group": f"group.{layer}",
            "numeric_parameters": {"力量": index},
        },
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
            {"role": "assistant", "content": text},
        ],
    }


def _corpus(root: Path, *, copies: int = 1) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for layer, prefix in PREFIXES.items():
        for split in ("train", "exam"):
            (root / f"{prefix}_{split}.jsonl").write_text(
                "".join(json_line(_row(layer, split, i)) for i in range(copies))
            )
    (root / "availability_reference.json").write_text(
        json.dumps(
            {
                "layers": {
                    str(i): {"usable_card_ids": ["BASH", "TAG_TEAM"]} for i in PREFIXES
                }
            }
        )
    )


def test_prepare_removes_exact_duplicates_preserves_physics_and_is_idempotent(tmp_path):
    _corpus(tmp_path)
    path = tmp_path / "turns_train.jsonl"
    duplicate = _row(2, "train")
    duplicate["id"] = "duplicate.id"
    with path.open("a") as sink:
        sink.write(json_line(duplicate))
    result = report.prepare_dataset(tmp_path)
    assert result["removed_duplicates"] == 1
    assert result["files"][path.name]["input"] == 2
    assert result["files"][path.name]["output"] == 1
    archive = tmp_path / result["files"][path.name]["duplicate_source_archive"]
    archived = list(read_rows(archive))
    assert archived[0]["record"]["id"] == "duplicate.id"
    assert archived[0]["record"]["metadata"] == duplicate["metadata"]
    assert archived[0]["kept_id"] == _row(2, "train")["id"]
    assert archive.stat().st_mode & 0o777 == 0o600
    row = next(read_rows(path))
    assert row["answer"] == {"伤害": 10}
    assert row["messages"][1]["content"] == row["question"]
    before = path.read_text()
    second = report.prepare_dataset(tmp_path)
    assert second["removed_duplicates"] == 0
    assert path.read_text() == before
    assert len(list(read_rows(archive))) == 1
    assert len(list(read_rows(tmp_path / "preparation_history.jsonl"))) == 2


def test_conflicting_identical_questions_are_not_silently_deduplicated(tmp_path):
    _corpus(tmp_path)
    path = tmp_path / "pairs_train.jsonl"
    bad = _row(1, "train")
    bad["id"] = "conflicting.id"
    bad["answer"] = {"伤害": 11}
    with path.open("a") as sink:
        sink.write(json_line(bad))
    original = path.read_text()
    with pytest.raises(ValueError, match="标签冲突"):
        report.prepare_dataset(tmp_path)
    assert path.read_text() == original
    assert json.loads((tmp_path / "deduplication.json").read_text())["label_conflicts"]


def test_equivalent_optimal_paths_are_not_label_conflicts(tmp_path):
    _corpus(tmp_path)
    path = tmp_path / "turns_train.jsonl"
    first, second = _row(2, "train"), _row(2, "train")
    first["answer"] = {"总伤害": 10, "格挡": 3, "最优顺序": ["防御", "打击"]}
    second["answer"] = {"总伤害": 10, "格挡": 5, "最优顺序": ["打击", "防御"]}
    second["id"] = "equivalent.plan"
    path.write_text(json_line(first) + json_line(second))
    assert report.prepare_dataset(tmp_path)["removed_duplicates"] == 1


def test_leakage_checks_combined_layers_base_identity_and_real_seed_ranges(tmp_path):
    _corpus(tmp_path)
    assert report.leakage_report(tmp_path)["hand_overlap_count"] == 0
    exam = _row(3, "exam")
    exam["metadata"].update(hand_card_ids=["BASH+1"], source_seed=7)
    (tmp_path / "real_exam.jsonl").write_text(json_line(exam))
    result = report.leakage_report(tmp_path)
    assert result["hand_overlap_count"] == 1
    assert result["hand_overlap_examples"][0]["train"][0] == 1
    assert result["forbidden_real_seeds"] == [{"id": exam["id"], "seed": 7}]


def test_stats_separate_native_support_protocol_limits_and_row_occurrences(
    tmp_path, monkeypatch
):
    _corpus(tmp_path, copies=3)
    (tmp_path / "reachability_audit.json").write_text(
        json.dumps(
            {
                "records": [
                    {
                        "card_id": "TAG_TEAM",
                        "status": "multiplayer_only",
                        "reason": "正常单人池排除",
                    }
                ],
                "summary": {"uncertain_count": 0},
            }
        )
    )
    deduplication = report.prepare_dataset(tmp_path)
    monkeypatch.setattr(report, "_token_lengths", lambda batch: [20] * len(batch))
    result = report.corpus_statistics(tmp_path)
    assert result["layers"]["2"]["splits"]["train"]["rows"] == 3
    assert result["layers"]["2"]["splits"]["train"]["tokens"]["total"] == 60
    coverage = result["layers"]["3"]["coverage"]
    assert coverage["reference_available"] == 2
    assert coverage["reference_protocol_eligible"] == 1
    assert coverage["reference_eligible_at_least_three"] == 0
    assert coverage["additional_observed_ids"] == ["CLAW", "LEAP"]
    assert result["layers"]["3"]["rarity_balance"]["available_denominator"] == 1
    assert coverage["protocol_excluded"][0]["card_id"] == "TAG_TEAM"
    assert any(
        r["card_id"] == "TAG_TEAM" and not r["protocol_eligible"]
        for r in coverage["under_three"]
    )
    assert all(r["card_id"] != "TAG_TEAM" for r in coverage["eligible_under_three"])
    assert coverage["per_card_training_questions"]["LEAP"] == 3
    result["quality_failures"] = ["小型测试，不作全量验收"]
    audit = {"method": "测试随机抽查", "matches": 200, "count": 200}
    markdown = report.data_card(
        result, deduplication, report.leakage_report(tmp_path), audit
    )
    assert markdown.index("TAG_TEAM") < markdown.index("### 类别比例配额")
    assert "单人协议不适用" in markdown
    assert "200/200" in markdown
    fragment = report.preview_fragment(result, audit)
    assert "原生基准2身份" in fragment and "1身份受单人" in fragment


def test_rarity_proportion_checks_use_available_identity_weights():
    good = report._rarity_balance(
        {"BASH", "WOUND"}, {"Basic": 150, "Status": 150}, "初始手牌槽"
    )
    assert good["passed"]
    bad = report._rarity_balance(
        {"BASH", "WOUND"}, {"Basic": 300, "Status": 0}, "初始手牌槽"
    )
    assert not bad["passed"]
    assert bad["details"]["Status"]["expected"] == 150


def test_reservoir_audit_is_stratified_random_and_calls_replay(tmp_path, monkeypatch):
    _corpus(tmp_path, copies=5)
    visited = []

    def replay(row):
        visited.append(row["id"])
        return {
            "id": row["id"],
            "layer": row["layer"],
            "split": row["split"],
            "ok": True,
        }

    monkeypatch.setattr(report, "_replay_task", replay)
    result = report.audit_sample(tmp_path, count=8, workers=1)
    assert result["count"] == result["matches"] == len(visited) == 8
    assert all(
        value["count"] == value["matches"] == 2 for value in result["by_layer"].values()
    )
    assert "每层2题" in result["method"]
    with pytest.raises(ValueError, match="能被4整除"):
        report.audit_sample(tmp_path, count=7, workers=1)


def test_append_statistics_is_idempotent_and_preserves_preview(tmp_path):
    path = tmp_path / "preview.md"
    path.write_text("# 已认可样例\n\n原始内容\n")
    fragment = report.FULL_START + "\n新统计\n" + report.FULL_END + "\n"
    report.append_preview(path, fragment)
    first = path.read_text()
    report.append_preview(path, fragment)
    assert path.read_text() == first
    assert path.read_text().startswith("# 已认可样例\n\n原始内容")
