"""结构样例聚合、原实体覆盖与报告边界回归。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import structure as s
from datagen.knowledge.constraints import EXCLUDED_EVENT_IDS


@pytest.fixture(scope="module")
def bundles() -> list[dict[str, Any]]:
    return [
        s.load(s.OUTPUT / f"{name}.json") for name in ("characters", "terms", "world")
    ]


@pytest.fixture(scope="module")
def records(bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return s.normalized_records(bundles)


def test_counts_versions_and_source_pins(records: list[dict[str, Any]]) -> None:
    assert Counter(r["category"] for r in records) == {
        "character_basics": 5,
        "terms": 15,
        "enemy_locations": 10,
        "map_contents": 4,
        "encounter_rules": 2,
    }
    for record in records:
        meta = record["metadata"]
        assert meta["game_version"] == "v0.111.0"
        assert meta["preview_only"] is True and meta["training_eligible"] is False
        assert meta["sources"]
        for src in meta["sources"]:
            assert src["quote"].strip()
            assert (
                hashlib.sha256((s.ROOT / src["path"]).read_bytes()).hexdigest()
                == src["source_sha256"]
            )
            assert "#[test]" not in src["quote"] and "#[cfg(test)]" not in src["quote"]


def test_name_mapping_keeps_maps_and_distinguishes_event_variant(
    bundles: list[dict[str, Any]],
) -> None:
    translate = s.localizer(s.name_aliases(bundles[2]))
    for map_ in bundles[2]["inventory"]["maps"]:
        assert translate(map_["name"]) == map_["name"]
    assert translate("Dense Vegetation Wriggler") == "茂密的植被中的扭动虫"
    assert translate("This Or That") != "This Or That"
    assert translate("NIBBIT") == "小啃兽"


def test_export_uses_existing_training_and_exam_schema(
    records: list[dict[str, Any]], tmp_path: Path
) -> None:
    docs, qa, exams = s.export_records(records, tmp_path)
    assert (
        len(docs) == 36
        and len(qa) == sum(len(r["qa"]) for r in records)
        and len(exams) == 38
    )
    assert len(qa) >= 96
    for row in qa:
        assert set(row) == {
            "id",
            "sample_type",
            "loss_mode",
            "prompt",
            "completion",
            "metadata",
        }
        assert row["loss_mode"] == "completion_only"
        assert [m["role"] for m in row["prompt"]] == ["system", "user"]
        assert row["completion"][0]["role"] == "assistant"
    location_qa = [q for q in qa if q["metadata"]["category"] == "enemy_locations"]
    assert all(q["metadata"]["entity_id"] for q in location_qa)
    for row in exams:
        assert set(row["choices"]) == set("ABCD")
        assert len(set(row["choices"].values())) == 4
        assert row["answer"] in row["choices"]
        assert isinstance(row["character"], str)
        assert '"答案"' in row["system_prompt"]
    assert len({q["answer"] for q in exams}) > 1
    assert len({q["id"] for q in qa}) == len(qa)


def test_enemy_overlays_preserve_original_five_and_add_five(
    records: list[dict[str, Any]], tmp_path: Path
) -> None:
    before = (s.OUTPUT.parent / "entity_documents.jsonl").read_bytes()
    original = {
        r["metadata"]["entity_id"]: r
        for line in before.decode().splitlines()
        if (r := json.loads(line))["metadata"]["category"] == "monsters"
    }
    result = s.enemy_overlays(records, tmp_path)
    assert len(result) == 10
    kept = [r for r in result if r["metadata"]["base_document_preserved"]]
    assert len(kept) == 5
    for row in kept:
        old = original[row["metadata"]["entity_id"]]
        assert row["text"].startswith(old["text"] + "\n\n## 出现位置\n")
    assert (s.OUTPUT.parent / "entity_documents.jsonl").read_bytes() == before


def test_complete_world_scope_and_excluded_events(
    bundles: list[dict[str, Any]],
) -> None:
    world = bundles[2]["inventory"]
    assert len(world["combat_origin_graph"]["enemy_maps"]) == 107
    assert not world["combat_origin_graph"]["unresolved"]
    assert [len(m["exclusive_enemies"]) for m in world["maps"]] == [29, 21, 27, 28]
    assert [m["counts"]["events"] for m in world["maps"]] == [20, 13, 24, 15]
    for map_ in world["maps"]:
        assert not {e["id"] for e in map_["events"]} & EXCLUDED_EVENT_IDS


def test_normalization_is_reproducible_without_mutating_inputs(
    bundles: list[dict[str, Any]], records: list[dict[str, Any]]
) -> None:
    frozen = json.dumps(bundles, ensure_ascii=False)
    assert s.normalized_records(bundles) == records
    assert json.dumps(bundles, ensure_ascii=False) == frozen


def test_report_section_replacement_preserves_both_neighbors(tmp_path: Path) -> None:
    path = tmp_path / "preview.md"
    prefix, following = "已批准前文\n", "\n## 后续多样性\n\n保留。\n"
    path.write_text(prefix + s.HEADING + "旧结构\n" + following)
    s.replace_section(path, s.HEADING, "新结构\n")
    once = path.read_text()
    assert once.startswith(prefix) and once.endswith(following)
    s.replace_section(path, s.HEADING, "更新结构\n")
    assert path.read_text().startswith(prefix) and path.read_text().endswith(following)
    assert "\n旧结构\n" not in path.read_text() and "\n新结构\n" not in path.read_text()


def test_reject_wrong_output_scope(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="固定样例"):
        s.generate(output=tmp_path)
