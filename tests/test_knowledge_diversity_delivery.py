"""修订题审批只绑定同一题面新指纹，禁止历史审批跨版本沿用。"""

from pathlib import Path

import pytest

from datagen.knowledge import structure as s
from datagen.knowledge.diversity_report import (
    rows,
    seal_reviewed_exams,
    validate_player_text,
)


@pytest.mark.parametrize(
    "text", ["UNPOWERED", "ctx.props.is_powered()", "preview_precise_cut", "测试夹具"]
)
def test_player_text_rejects_internal_names(text: str) -> None:
    with pytest.raises(ValueError, match="内部实现"):
        validate_player_text(
            [
                {
                    "id": "bad",
                    "prompt": [{"content": "问题"}],
                    "completion": [{"content": text}],
                }
            ]
        )


def test_player_text_allows_math_and_json() -> None:
    validate_player_text(
        [
            {
                "id": "ok",
                "prompt": [{"content": "用JSON回答。"}],
                "completion": [{"content": '{"答案":13}；floor((6＋3)×1.5)=13'}],
            }
        ]
    )


def fixture(directory: Path, *, fingerprint: str = "new", leading: bool = True) -> None:
    s.jsonl(
        directory / "explanation_exam.jsonl",
        [
            {
                "id": "changed",
                "question": "新题",
                "metadata": {
                    "quality_revision": {"new_fingerprint": "new"},
                    "review": {"status": "pending_independent_review"},
                },
            },
            {
                "id": "unchanged",
                "question": "旧题保留",
                "metadata": {"review": {"status": "approved"}},
            },
        ],
    )
    s.save(
        directory / "independent_approvals.json",
        {
            "approvals": [
                {
                    "id": "changed",
                    "fingerprint": fingerprint,
                    "review_file": "raw.json",
                    "review": {
                        "id": "changed",
                        "verdict": "成立",
                        "answer_valid": True,
                        "not_leading": leading,
                        "unique_choice": True,
                    },
                }
            ]
        },
    )


def test_valid_exam_review_seals_only_changed_row(tmp_path: Path) -> None:
    fixture(tmp_path)
    before = rows(tmp_path / "explanation_exam.jsonl")[1]
    result = seal_reviewed_exams(tmp_path)
    after = rows(tmp_path / "explanation_exam.jsonl")
    assert result == {"ready": True, "revised": 1, "approved": 1, "pending": []}
    assert after[0]["metadata"]["review"]["status"] == "approved_exam_scope"
    assert after[1] == before


def test_fingerprint_mismatch_fails_closed(tmp_path: Path) -> None:
    fixture(tmp_path, fingerprint="old")
    result = seal_reviewed_exams(tmp_path)
    assert result["ready"] is False and result["approved"] == 0
    assert result["pending"] == ["changed"]


def test_leading_question_cannot_be_promoted(tmp_path: Path) -> None:
    fixture(tmp_path, leading=False)
    assert seal_reviewed_exams(tmp_path)["ready"] is False


def test_missing_exams_not_vacuously_approved(tmp_path: Path) -> None:
    result = seal_reviewed_exams(tmp_path)
    assert result["ready"] is False and result["approved"] == 0
