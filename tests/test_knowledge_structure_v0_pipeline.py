"""独立六类预览的模式、来源、留出种子和兼容入口回归。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import structure as legacy
from datagen.knowledge.structure import characters
from datagen.knowledge.structure.preview import (
    CATEGORIES,
    ROOT,
    _estimate,
    export,
    generate,
    normalize,
)


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    path = tmp_path_factory.mktemp("structure-v0")
    report = generate(path, path / "preview.md")
    return path, report


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_package_preserves_legacy_api_without_relocating_files() -> None:
    assert legacy.ROOT == ROOT
    assert legacy.OUTPUT == ROOT / "data/knowledge/v0/preview/structure"
    assert callable(legacy.generate)
    assert legacy.CATEGORIES["character_basics"] == "角色基础"
    assert legacy.localizer({"nibbit": "小啃兽"})("Nibbit") == "小啃兽"


def test_direct_export_forces_preview_flags_without_mutating_raw_records(
    tmp_path: Path,
) -> None:
    rows = characters.build_records()
    before = json.dumps(rows, ensure_ascii=False)
    exported = export(rows, tmp_path)
    assert before == json.dumps(rows, ensure_ascii=False)
    for values in exported.values():
        for row in values:
            assert row["metadata"]["preview_only"] is True
            assert row["metadata"]["training_eligible"] is False


def test_full_estimate_distinguishes_catalog_size_and_document_plan() -> None:
    result = _estimate(
        "terms",
        {"terms": {"total_entities": 100, "full_estimate_documents": 25}},
        {"documents": 5, "qa": 15, "exam": 5},
    )
    assert result["documents"] == 25 and result["catalog_entities"] == 100
    assert result["qa"] == 75


def test_five_characters_all_ascensions_and_multiform_facts() -> None:
    inv = characters.inventory()
    rows = characters.build_records()
    assert len(rows) == 5
    assert inv["verification"]["initial_runs"] == 165
    assert inv["verification"]["seeds"] == [21, 37, 83]
    for states in inv["initial_states"].values():
        assert [s["ascension"] for s in states] == list(range(11))
        assert {s["gold"] for s in states} == {99}
    for record in rows:
        assert len(record["qa"]) >= 21
        assert len(record["exam"]) == 6
        answers = [q["answer"] for q in record["qa"]]
        assert all(answers.count(a) >= 3 for a in set(answers))
        assert all(not re.search(r"[A-Za-z_]", q["answer"]) for q in record["qa"])


def test_six_categories_exports_and_preview_budget(
    generated: tuple[Path, dict[str, Any]],
) -> None:
    path, report = generated
    assert set(report["counts"]) == set(CATEGORIES)
    assert len((path / "preview.md").read_text().splitlines()) <= 200
    for category, counts in report["counts"].items():
        assert counts["documents"] >= 2
        for name in ("documents", "qa", "exam"):
            assert len(_jsonl(path / f"{category}_{name}.jsonl")) == counts[name]
        assert report["full_estimates"][category]["documents"] >= counts["documents"]
    assert (path / "rules_inventory.json").exists()
    assert len(report["oral_checks"]) == 4


def test_all_prose_has_production_sources_and_no_internal_names(
    generated: tuple[Path, dict[str, Any]],
) -> None:
    path, _ = generated
    records = json.loads((path / "records.json").read_text())
    for record in records:
        metadata = record["metadata"]
        assert metadata["game_version"] == "v0.111.0"
        assert metadata["preview_only"] and not metadata["training_eligible"]
        assert metadata["sources"]
        for src in metadata["sources"]:
            assert src["quote"].strip()
            assert (
                src["source_sha256"]
                == hashlib.sha256((ROOT / src["path"]).read_bytes()).hexdigest()
            )
            assert "#[test]" not in src["quote"] and "#[cfg(test)]" not in src["quote"]
        prose = [record["title"], record["text"]]
        for q in record["qa"]:
            prose.extend([q["question"], q["answer"]])
        for q in record["exam"]:
            prose.append(q["question"])
            prose.extend(q.get("choices", {}).values())
        assert not any(re.search(r"[A-Za-z_]", text) for text in prose)


def test_train_exam_split_response_formats_and_unique_choices(
    generated: tuple[Path, dict[str, Any]],
) -> None:
    path, report = generated
    qa, exam = _jsonl(path / "qa.jsonl"), _jsonl(path / "exam.jsonl")
    assert len(qa) == report["qa"] and len(exam) == report["exam"]
    assert len({q["id"] for q in qa}) == len(qa)
    assert len({q["id"] for q in exam}) == len(exam)
    qa_questions = {q["prompt"][-1]["content"].split("\n请只输出")[0] for q in qa}
    assert not qa_questions & {q["question"] for q in exam}
    formatted = [q for q in qa if q["metadata"]["response_format"] == "json"]
    assert len(formatted) == round(len(qa) * 0.3)
    for q in formatted:
        assert set(json.loads(q["completion"][0]["content"])) == {"答案"}
    for q in exam:
        if "choices" in q:
            assert set(q["choices"]) == set("ABCD")
            assert len(set(q["choices"].values())) == 4
            assert q["answer"] in q["choices"]
        else:
            assert isinstance(q["answer"], (int, float))


def test_export_reproducible_and_nonmutating(
    generated: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    path, _ = generated
    records = json.loads((path / "records.json").read_text())
    before = json.dumps(records, ensure_ascii=False)
    normalized = normalize(records)
    export(normalized, tmp_path)
    assert before == json.dumps(records, ensure_ascii=False)
    # 重排采用固定记录编号种子；两次规范化结果相同。
    assert normalize(records) == normalized
    assert normalize(normalized) == normalized
    for filename in ("documents.jsonl", "qa.jsonl", "exam.jsonl"):
        assert (path / filename).read_bytes() == (tmp_path / filename).read_bytes()
    assert json.loads((path / "report.json").read_text())["training_eligible"] is False


def test_reject_internal_identifier_and_duplicate_exam_question() -> None:
    rows = characters.build_records()
    rows[0]["text"] += " MAX_HAND_SIZE"
    with pytest.raises(ValueError, match="内部名称"):
        normalize(rows)
    rows = characters.build_records()
    rows[0]["exam"][0]["question"] = rows[0]["qa"][0]["question"]
    with pytest.raises(ValueError, match="题面重复"):
        normalize(rows)


@pytest.mark.parametrize("seed", range(20))
def test_reject_evaluation_reserved_seeds(seed: int) -> None:
    rows = characters.build_records()
    rows[0]["metadata"]["engine_checks"]["seeds"] = [seed]
    with pytest.raises(ValueError, match="评测保留种子"):
        normalize(rows)


def test_reject_wrong_version_and_missing_evidence() -> None:
    rows = characters.build_records()
    rows[0]["metadata"]["game_version"] = "v0.107.1"
    with pytest.raises(ValueError, match="版本不符"):
        normalize(rows)
    rows = characters.build_records()
    rows[0]["metadata"]["sources"] = []
    with pytest.raises(ValueError, match="缺少生产来源"):
        normalize(rows)
