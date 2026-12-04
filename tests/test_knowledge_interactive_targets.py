"""牌组目标“交互式＝真实游戏”修订：源码节选取舍、文档自检与 v2 产物一致性。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import interactive_targets as it

FULL_V1 = Path("data/knowledge/v0/full_v1")
FULL_V2 = Path("data/knowledge/v0/full_v2")
B2 = Path("data/knowledge/v0/full_batch2")
B2_V2 = Path("data/knowledge/v0/full_batch2_v2")
VERIFY = Path("data/knowledge/v0/full_mechanism/engine_verification")


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_interactive_cut_drops_only_unreachable_parity_tail() -> None:
    code = (
        "fn f(rs: &mut RunState) {\n    if rs.interactive_card_upgrade {\n        rs.pending_deck_upgrades += 1;\n"
        "        return;\n    }\n    let i = rs.rng.next();\n}"
    )
    kept, removed = it.interactive_cut(code)
    assert "pending_deck_upgrades" in kept and "rng" not in kept
    assert "rng" in removed


@pytest.mark.parametrize("cond", ["!rs.interactive_card_upgrade", "rs.interactive_card_upgrade && x"])
def test_interactive_cut_keeps_negated_or_compound(cond: str) -> None:
    code = f"fn f() {{\n    if {cond} {{\n        return;\n    }}\n    tail();\n}}"
    assert it.interactive_cut(code) == (code, "")


def test_interactive_cut_drops_trailing_else() -> None:
    code = "fn f() {\n    if s.interactive_card_transform {\n        a();\n    } else {\n        b();\n    }\n}"
    kept, removed = it.interactive_cut(code)
    assert kept == "fn f() {\n    if s.interactive_card_transform {\n        a();"
    assert "b();" in removed


def test_interactive_cut_keeps_else_followed_by_shared_code() -> None:
    code = "fn f() {\n    if s.interactive_card_transform {\n        a();\n    } else {\n        b();\n    }\n    shared();\n}"
    assert it.interactive_cut(code) == (code, "")


def test_prose_check_flags_auto_pick_and_accepts_rules() -> None:
    assert it.prose_violations("效果：随机升级4张牌。")
    assert it.prose_violations("按牌组顺序给第一张附魔。")
    ok = "选择规则：拾起美味饼干时，目标由玩家选择：玩家从牌组中选择4张牌升级（不能跳过）。"
    assert not it.prose_violations(ok)
    assert not it.prose_violations("```rust\nupgrade_random_cards(4)\n```")


def test_code_note_explains_delegate() -> None:
    note = it.code_note("    rs.upgrade_random_cards(YUMMY_COOKIE_CARDS);")
    assert note.startswith("注：upgrade_random_cards") and it.TEXT_SNIPPET in note


def _need(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"{path} 尚未生成")


def test_full_v2_only_touches_listed_files() -> None:
    _need(FULL_V2)
    changes = json.loads((FULL_V2 / "v2_changes.json").read_text())
    for name in changes["unchanged_files"]:
        if name == "v2_changes.json":
            continue
        assert (FULL_V2 / name).read_bytes() == (FULL_V1 / name).read_bytes(), name
    for name, digest in changes["sha256"].items():
        if name != "v2_changes.json":
            assert hashlib.sha256((FULL_V2 / name).read_bytes()).hexdigest() == digest
    assert changes["self_check"] == {"prose_violations": {}, "excerpt_not_in_upstream": []}


def test_full_v2_documents_selfcheck() -> None:
    _need(FULL_V2)
    old = {r["id"]: r for r in _rows(FULL_V1 / "entity_documents.jsonl")}
    new = _rows(FULL_V2 / "entity_documents.jsonl")
    assert [r["id"] for r in new] == list(old)
    revised = [r for r in new if r["metadata"].get("v2_revision")]
    assert {r["metadata"]["entity_id"] for r in revised} == {s.entity for s in it.RELIC_SPECS} | set(it.AUTO_RELICS)
    for r in new:
        if not r["metadata"].get("v2_revision"):
            assert r == old[r["id"]]
            continue
        assert "选择规则：" in r["text"]
        assert "是一件遗物。" not in r["text"]
        for seg in r["metadata"]["sources"]:
            assert it.verify_excerpt(seg["path"], seg["code"]), (r["id"], seg["path"])
            assert "```rust\n" + seg["code"] + "\n```" in r["text"]
    cookie = next(r for r in revised if r["metadata"]["entity_id"] == "YUMMY_COOKIE")
    assert "if self.interactive_card_upgrade" in cookie["text"]
    assert "next_int" not in cookie["text"].split("pub fn upgrade_random_cards", 1)[1]


def test_full_v2_target_qa() -> None:
    _need(FULL_V2)
    qa = _rows(FULL_V2 / "qa.jsonl")
    base = _rows(FULL_V1 / "qa.jsonl")
    assert qa[: len(base)] == base
    added = qa[len(base):]
    assert len({r["id"] for r in added}) == len(added) == 3 * len(it.RELIC_SPECS) + 2 * len(it.AUTO_RELICS)
    assert all(r["metadata"]["question_type"] == "target_choice" for r in added)
    assert all(not it.prose_violations(r["completion"][0]["content"]) for r in added)


def test_full_batch2_v2_documents_and_qa() -> None:
    _need(B2_V2)
    changes = json.loads((B2_V2 / "v2_changes.json").read_text())
    assert changes["self_check"] == {}
    for name in ("entity_documents.jsonl", "entity_documents_train.jsonl", "events/entity_documents.jsonl"):
        old = {r["id"]: r for r in _rows(B2 / name)}
        for r in _rows(B2_V2 / name):
            if r["metadata"].get("v2_revision"):
                assert "选择规则：" in r["text"] and it.TEXT_SNIPPET in r["text"]
            else:
                assert r == old[r["id"]]
    for name, ids in changes["qa_added"].items():
        rows = _rows(B2_V2 / name)
        assert [r["id"] for r in rows[-len(ids):]] == ids
        assert len(rows) == len(_rows(B2 / name)) + len(ids)


def test_mechanism_revisions_merged() -> None:
    _need(VERIFY / "revised_assertions.jsonl")
    ids = (VERIFY / "trainable_ids.txt").read_text().split()
    revised = _rows(VERIFY / "revised_assertions.jsonl")
    assert len(revised) == 4 and all(r["修订断言实证"] == "实证通过" for r in revised)
    for r in revised:
        assert r["id"] + "r" in ids and r["id"] not in ids
    qa_ids = {r["id"] for r in _rows(VERIFY / "trainable_qa.jsonl")}
    exam_ids = {r["id"] for r in _rows(VERIFY / "trainable_exam.jsonl")}
    for r in revised:
        assert {f"{r['id']}r/qa/{i}" for i in range(5)} <= qa_ids
        assert f"{r['id']}r/exam" in exam_ids
    assert not (VERIFY / "revised_assertions_pending_review.jsonl").exists()


def test_interactive_fragments_split_shared_tail() -> None:
    code = "fn f() {\n    if s.interactive_card_removal {\n        a();\n    } else {\n        b();\n    }\n    shared();\n}"
    frags, removed = it.interactive_fragments(code)
    assert frags == ["fn f() {\n    if s.interactive_card_removal {\n        a();", "    shared();\n}"]
    assert "b();" in removed and "shared" not in removed
    assert it.has_parity_else(code)
    assert not it.has_parity_else("if !s.interactive_card_removal {\n x();\n} else {\n y();\n}")
