"""full_v1只读源、显式计算和随机原文抽样的集成边界。"""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import full_v1 as v1


def row(identity: str, kind: str = "memory", **meta: Any) -> dict[str, Any]:
    return {
        "id": identity,
        "prompt": [
            {"role": "system", "content": "按题意回答。"},
            {"role": "user", "content": identity},
        ],
        "completion": [{"role": "assistant", "content": "11＋5×1＝16 点。\n16"}],
        "metadata": {
            "question_type": kind,
            "answer_format": "natural",
            "answer_value": 16,
            **meta,
        },
    }


def test_calculation_requires_real_native_case_and_valid_final_line() -> None:
    case = {"id": "native", "split": "train", "answer": 16}
    sample = row("qa", "application", case_id="native")
    result = v1.validate_calculations([sample], [case])
    assert result["answers_with_derivation"] == result["represented_train_cases"] == 1
    assert sample["completion"][0]["content"].endswith("\n16")


@pytest.mark.parametrize(
    "text", ["16", "11＋5＝16", "11＋5＝16\n最后结果可能16或17", "11＋5＝16\n15"]
)
def test_bad_derivation_or_final_result_is_rejected(text: str) -> None:
    sample = row("qa", "application", case_id="native")
    sample["completion"][0]["content"] = text
    with pytest.raises(ValueError):
        v1.validate_calculations(
            [sample], [{"id": "native", "split": "train", "answer": 16}]
        )


def test_fixed_value_rule_can_show_identity_equation() -> None:
    sample = row("rule", "common_rule", answer_policy=v1.CALCULATION_POLICY)
    sample["completion"][0]["content"] = "16＝16。固定值不受修正。\n16"
    assert v1.validate_calculations([sample], [])["answers_with_derivation"] == 1


def test_unrepresented_native_application_fails_closed() -> None:
    with pytest.raises(ValueError, match="未进入正文"):
        v1.validate_calculations([], [{"id": "native", "split": "train", "answer": 16}])


def test_application_must_not_become_json() -> None:
    sample = row("qa", "application", case_id="native", format="json")
    with pytest.raises(ValueError, match="短格式"):
        v1.validate_calculations(
            [sample], [{"id": "native", "split": "train", "answer": 16}]
        )


def test_pairing_ignores_only_derived_signed_damage() -> None:
    cases: list[dict[str, Any]] = [
        {
            "id": f"p{up}",
            "category": "cards",
            "entity_id": "PRECISE_CUT",
            "split": "train",
            "upgraded": up,
            "parameters": {
                "other_hand_cards": 8,
                "strength": 5,
                "signed_base": 0 if up else -3,
                "upgraded": up,
            },
        }
        for up in (False, True)
    ]
    assert v1.application_pairs(cases)["paired_groups"] == 1
    cases[1]["parameters"]["strength"] = 6
    with pytest.raises(ValueError, match="升级配对"):
        v1.application_pairs(cases)


def test_random_sampling_is_deterministic_without_rewriting_rows() -> None:
    rows = [
        row(f"b{i}", "application", parameters={"damage_before_block": 12})
        for i in range(5)
    ]
    rows += [row(f"a{i}", "application") for i in range(10)]
    rows += [row(f"u{i}", "upgrade") for i in range(5)]
    rows += [row(f"m{i}") for i in range(10)]
    original = deepcopy(rows)
    samples, receipt = v1.random_samples(rows)
    assert len(samples) == len({r["id"] for r in samples}) == 12
    assert v1.random_samples(rows)[0] == samples
    assert all(r in original for r in samples)
    assert rows == original
    assert receipt["strata"]["block_absorption"]["sampled"] == 3
    text = v1.sample_markdown(samples, receipt)
    assert samples[0]["completion"][0]["content"] in text


def test_hashes_do_not_modify_source(tmp_path: Path) -> None:
    (tmp_path / "qa.jsonl").write_text("only read\n")
    before = (tmp_path / "qa.jsonl").stat().st_mtime_ns
    assert v1.hashes(tmp_path) == v1.hashes(tmp_path)
    assert (tmp_path / "qa.jsonl").stat().st_mtime_ns == before


def test_generation_refuses_training_source_and_its_parent(tmp_path: Path) -> None:
    source = tmp_path / "full"
    source.mkdir()
    for target in (source, source / "v1", tmp_path):
        with pytest.raises(ValueError, match="分离"):
            v1.generate(target, source)


def test_generation_refuses_existing_destination(tmp_path: Path) -> None:
    source, target = tmp_path / "full", tmp_path / "full_v1"
    source.mkdir()
    target.mkdir()
    (target / "qa.jsonl").write_text("currently reading")
    with pytest.raises(FileExistsError):
        v1.generate(target, source)
    assert (target / "qa.jsonl").read_text() == "currently reading"
