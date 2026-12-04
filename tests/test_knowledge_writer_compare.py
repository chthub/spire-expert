"""撰写对照的账单落盘、请求冻结和共同流程边界。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagen.knowledge import writer_compare as c


def session(path: Path, body: str = '{"documents": []}') -> None:
    path.write_text(
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "model": "gpt",
                    "provider": "test",
                    "usage": {
                        "input": 10,
                        "output": 5,
                        "cacheRead": 3,
                        "cacheWrite": 0,
                        "totalTokens": 18,
                    },
                    "content": [{"type": "text", "text": body}],
                },
            }
        )
        + "\n"
    )


def test_session_usage_includes_cache(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    session(path)
    text, usage, model = c.session_result(path)
    assert json.loads(text) == {"documents": []}
    assert usage["totalTokens"] == 18 and usage["cacheRead"] == 3
    assert model["model"] == "gpt"


def test_bad_json_is_still_charged_and_saved(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    session(path, "bad")
    with pytest.raises(json.JSONDecodeError):
        c.ingest_session(
            path,
            tmp_path / "out.json",
            stage="write",
            arm="gpt",
            entity_ids=["X"],
            directory=tmp_path,
        )
    assert (tmp_path / "out.raw.txt").read_text() == "bad"
    assert c.p.load(tmp_path / "gpt_ledger.json")[0]["usage"]["totalTokens"] == 18


def test_duplicate_session_cannot_be_billed_twice(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    session(path)
    c.ingest_session(
        path,
        tmp_path / "first.json",
        stage="write",
        arm="gpt",
        entity_ids=["X"],
        directory=tmp_path,
    )
    with pytest.raises(ValueError, match="重复计费"):
        c.ingest_session(
            path,
            tmp_path / "second.json",
            stage="write",
            arm="gpt",
            entity_ids=["X"],
            directory=tmp_path,
        )
    assert len(c.p.load(tmp_path / "gpt_ledger.json")) == 1


def test_missing_usage_rejected(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "{}"}],
                },
            }
        )
    )
    with pytest.raises(ValueError, match="usage"):
        c.session_result(path)


def test_both_stages_keep_same_question_quality_policy() -> None:
    packet = {"materials": []}
    for stage in ("draft", "review"):
        result = c.messages(packet, stage, {"documents": []})
        assert c.EXAM_RULE in result[0]["content"]
        assert len(result) == 2 and result[0]["role"] == "system"


def test_new_player_policy_does_not_rewrite_frozen_requests() -> None:
    old = c.p.prompt({"materials": []}, "draft")
    assert old[0]["content"] == c.p.WRITER_SYSTEM
    for stage in ("draft", "review"):
        updated = c.p.prompt(
            {"materials": [], "question_policy": "player_v2"}, stage, {}
        )
        assert c.p.PLAYER_QUESTION_POLICY in updated[0]["content"]


def dedup_fixture(root: Path) -> None:
    for arm, ids in (("gpt", ["c1", "c2"]), ("qwen27b", ["c1"])):
        c.p.dump(
            root / arm / "merged.json",
            {
                "documents": [
                    {
                        "entity_id": "X",
                        "summary": "",
                        "claims": [{"id": id_, "text": id_} for id_ in ids],
                    }
                ]
            },
        )


def test_semantic_dedup_keeps_first_original_variant(tmp_path: Path) -> None:
    dedup_fixture(tmp_path)
    c.p.dump(
        tmp_path / "dedup_response.json",
        {
            "groups": [
                {"arm": "gpt", "entity_id": "X", "claim_ids": ["c2", "c1"]},
                {"arm": "qwen27b", "entity_id": "X", "claim_ids": ["c1"]},
            ]
        },
    )
    c.apply_dedup(tmp_path)
    assert (
        c.p.load(tmp_path / "gpt/deduped.json")["documents"][0]["claims"][0]["id"]
        == "c1"
    )
    assert len(c.p.load(tmp_path / "gpt/merged.json")["documents"][0]["claims"]) == 2


def test_semantic_dedup_must_cover_every_original(tmp_path: Path) -> None:
    dedup_fixture(tmp_path)
    c.p.dump(
        tmp_path / "dedup_response.json",
        {"groups": [{"arm": "gpt", "entity_id": "X", "claim_ids": ["c1"]}]},
    )
    with pytest.raises(ValueError, match="遗漏"):
        c.apply_dedup(tmp_path)


def test_semantic_dedup_rejects_unknown_arm(tmp_path: Path) -> None:
    dedup_fixture(tmp_path)
    c.p.dump(
        tmp_path / "dedup_response.json",
        {"groups": [{"arm": "other", "entity_id": "X", "claim_ids": ["c1"]}]},
    )
    with pytest.raises(ValueError, match="未知"):
        c.apply_dedup(tmp_path)
