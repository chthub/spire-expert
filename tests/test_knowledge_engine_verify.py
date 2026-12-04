"""机制断言引擎实证：登记覆盖、夹具语义与代表性检查回归。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.engine_verify import run
from datagen.knowledge.engine_verify.harness import Fx, Result, cid, partial, verdict
from datagen.knowledge.engine_verify.registry import CHECKS, REASON_KINDS, SKIPS
from datagen.knowledge.engine_verify.report import final_status, write_outputs

DATA = Path(__file__).resolve().parents[1] / "data/knowledge/v0/full_mechanism"
needs_data = pytest.mark.skipif(not (DATA / "assertions.jsonl").exists(), reason="机制讲解数据未落盘")


@needs_data
def test_every_source_only_assertion_is_classified() -> None:
    rows = run.load_assertions()
    ids = {r["id"] for r in rows}
    src = {r["id"] for r in rows if r["metadata"]["verification"] == "仅源码"}
    assert len(src) == 484
    assert src <= set(CHECKS) | set(SKIPS)
    assert not (set(CHECKS) | set(SKIPS)) - ids
    assert not set(CHECKS) & set(SKIPS)
    assert all(r.reason_kind in REASON_KINDS for r in SKIPS.values() if r.verdict == "unverifiable")


def test_fixture_places_cards_and_normalizes_suffixed_ids() -> None:
    fx = Fx.new("Ironclad", hand=["CALAMITY", "STRIKE_IRONCLAD+"], draw=["DARK_EMBRACE", "BASH"], exhaust=["ANGER"], seed=1001)
    assert fx.ids() == ["CALAMITY", "STRIKE_IRONCLAD"]
    assert [c["upgraded"] for c in fx.cards()] == [False, True]
    assert fx.ids("draw_pile") == ["DARK_EMBRACE", "BASH"]
    assert fx.ids("exhaust_pile") == ["ANGER"]
    assert cid("ENVENOM_CARD") == "ENVENOM"


def test_reserved_seeds_rejected() -> None:
    with pytest.raises(Exception, match="0—19"):
        Fx.new("Ironclad", seed=5)


def test_choose_card_uses_option_position() -> None:
    fx = Fx.new("Silent", hand=["DEFEND_SILENT"], draw=["SURVIVOR", "DEFEND_SILENT"], potions=["DROPLET_OF_PRECOGNITION"],
                monsters=["BATTLE_FRIEND_V1"], seed=1001)
    fx.drink(0)
    fx.choose_card("SURVIVOR")
    assert "SURVIVOR" in fx.ids()


def test_partial_downgrades_only_passes() -> None:
    ok = verdict(True, "f", {}, "x")
    bad = verdict(False, "f", {}, "x")
    assert partial(ok, "缺分句").verdict == "unverifiable"
    assert partial(bad, "缺分句").verdict == "fail"
    assert final_status("部分实证", "pass") == "完整实证"
    assert final_status("仅源码", "fail") == "剔除"
    assert final_status("仅源码", "unverifiable") == "仅源码"


@pytest.mark.parametrize(
    "key",
    [
        "mechanism/cards/BREAK/1",
        "mechanism/cards/BAD_LUCK/1",
        "mechanism/cards/CRIMSON_MANTLE/c1",
        "mechanism/relics/MEAT_CLEAVER/1",
        "mechanism/potions/FAIRY_IN_A_BOTTLE/1",
        "mechanism/monsters/AXEBOT/1",
    ],
)
def test_representative_checks_pass(key: str) -> None:
    res = run.run_one(key)
    assert res["verdict"] == "pass", res


def test_mismatch_is_reported_as_fail() -> None:
    from datagen.knowledge.engine_verify.checks_cards import debuff_decays

    # 痛击施加的易伤若被错误期望为“跳过首次衰减”，检查应判不符：这里直接用 verdict 复核同一观测。
    res = debuff_decays("BASH", "VULNERABLE")
    assert res.verdict == "pass"
    wrong = verdict(res.observed["下一玩家回合开始"] == res.observed["施加后"], res.fixture, res.observed, "不符")
    assert wrong.verdict == "fail"


def test_write_outputs_links_qa_and_exam(tmp_path: Path) -> None:
    data = tmp_path / "full_mechanism"
    out = data / "engine_verification"
    data.mkdir()
    meta = {"category": "cards", "claim_id": "1", "entity_id": "X", "name_zh": "甲", "verification": "仅源码"}
    assertions: list[dict[str, Any]] = [{"id": f"mechanism/cards/{e}/1", "metadata": {**meta, "entity_id": e}, "text": "t"} for e in ("A", "B", "C")]
    assertions[2]["metadata"]["verification"] = "完整实证"
    qa = [{"id": f"{a['id']}/qa/{i}", "metadata": {**a["metadata"]}} for a in assertions for i in range(5)]
    exam = [{"id": f"{a['id']}/exam", "metadata": {**a["metadata"]}} for a in assertions]
    (data / "qa.jsonl").write_text("".join(json.dumps(x) + "\n" for x in qa))
    (data / "exam.jsonl").write_text("".join(json.dumps(x) + "\n" for x in exam))
    results = [
        {"id": assertions[0]["id"], "verdict": "pass", "结论": "实证通过", "reason_kind": "", "fixture": "", "observed": {1: 2}, "note": "", "command": ""},
        {"id": assertions[1]["id"], "verdict": "fail", "结论": "实证不符", "reason_kind": "", "fixture": "", "observed": {}, "note": "n", "command": ""},
    ]
    summary = write_outputs(results, assertions, out, {"build_git": "x"})
    assert summary["可入训(完整实证)"] == {"断言": 2, "问答": 10, "闭卷题": 2, "其中原有完整实证": 1, "其中本次补证": 1, "其中修订断言": 0}
    assert summary["实证不符条数"] == 1
    ids = (out / "trainable_ids.txt").read_text().split()
    assert ids == [assertions[0]["id"], assertions[2]["id"]]
    qa_out = [json.loads(x) for x in (out / "trainable_qa.jsonl").open()]
    assert all(q["metadata"]["verification"] == "完整实证" for q in qa_out)
    assert len((out / "mismatches.jsonl").read_text().splitlines()) == 1


def test_result_dataclass_defaults() -> None:
    r = Result("pass")
    assert r.observed == {} and r.note == ""


@pytest.mark.parametrize("key", ["mechanism/relics/YUMMY_COOKIE/1", "mechanism/relics/ROYAL_STAMP/1",
                                 "mechanism/relics/KIFUDA/1", "mechanism/relics/GNARLED_HAMMER/1"])
def test_parity_auto_pick_claims_are_mismatches(key: str) -> None:
    from datagen.knowledge.engine_verify.checks_relics import REVISIONS

    res = run.run_one(key)
    assert res["verdict"] == "fail" and res["reason_kind"] == "parity代选"
    rev = REVISIONS[key]
    assert rev["ok"](rev["check"]())
