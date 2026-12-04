"""真标准题 gold v1：重跑引擎核对答案与过程，名称全部来自官方术语表，且术语检查零阻断。"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from datagen.knowledge import gold_v1
from datagen.knowledge.gold_v1_names import lookup
from datagen.knowledge.terminology import assert_clean, official_zhs

QUOTED = re.compile(r"「([^「」]{1,16})」")


@pytest.fixture(scope="module")
def stored() -> list[dict[str, Any]]:
    if not gold_v1.DRAFT.exists():
        pytest.skip(
            "data/eval/gold_v1/draft.jsonl 未生成（运行 uv run python -m datagen.knowledge.gold_v1 build）"
        )
    return [json.loads(x) for x in gold_v1.DRAFT.read_text().splitlines() if x.strip()]


def test_engine_rerun_matches(stored: list[dict[str, Any]]) -> None:
    fresh, errors = gold_v1.build_all()
    assert not errors
    a = {x["qid"]: gold_v1.comparable(x) for x in stored}
    b = {x["qid"]: gold_v1.comparable(x) for x in fresh}
    assert a == b


def test_terms_from_database(stored: list[dict[str, Any]]) -> None:
    names = official_zhs()
    for it in stored:
        for t in it["terms"]:
            assert lookup(t["category"], t["id"])["zhs"] == t["zhs"]
        text = "\n".join([it["question"], it["answer"], *it["steps"]])
        for q in QUOTED.findall(text):
            assert q in names, f"{it['qid']} 的「{q}」不在官方术语表"


def test_terminology_clean_and_eval_only(stored: list[dict[str, Any]]) -> None:
    assert_clean(stored)
    assert all(it["training_eligible"] is False for it in stored)
    gold = [it for it in stored if (it.get("tier") or "gold") == "gold"]
    assert 40 <= len(gold) <= 90


def test_challenge_reference_replays() -> None:
    from datagen.knowledge import gold_v1_items4 as P

    _g, seq, trace = P.reference_line()
    final = trace[-1]
    names = P.compress(seq, P.Names())
    res = P.grade_challenge(
        {
            "能否击杀": "能",
            "出牌": names,
            "击杀时": {k: final[k] for k in ("生命", "格挡", "力量", "敏捷")},
        }
    )
    assert res["结论"] and res["打法可行"] and all(res["状态"].values())
    bad = P.grade_challenge(
        {"能否击杀": "能", "出牌": [{"牌": ["亮剑"], "重复": 3}], "击杀时": {}}
    )
    assert not bad["打法可行"]


def test_challenge_unkillable_variant() -> None:
    """实验体变体（G20-10）正确结论为“不能”：答“不能”记结论对；答“能”并给出循环，回放达不到击杀、结论记错。"""
    from datagen.knowledge import gold_v1_items4 as P

    key = "p1_test_subject"
    ok = P.grade_challenge({"能否击杀": "不能", "出牌": [], "击杀时": {}}, key)
    assert ok["结论"] and ok["打法可行"] is None
    _g, seq, _trace = P.reference_line()
    wrong = P.grade_challenge({"能否击杀": "能", "出牌": P.compress(seq, P.Names()), "击杀时": {}}, key)
    assert not wrong["结论"] and not wrong["打法可行"]
    assert P.grade_challenge({"能否击杀": "不能"})["结论"] is False  # 原题 p1 仍要求“能”


NO_AMOUNT_SHOWN = ("恶咒", "抑制", "昏眩", "适者生存", "寄生物", "天罚", "接续")
HIDDEN_MOVES = (
    "颅骨重击",
    "噬咬",
    "胀大",
    "紧缠",
    "碾碎",
    "为我尽力燃烧吧",
    "压力炮",
    "虹吸",
)


def test_player_view_rules(stored: list[dict[str, Any]]) -> None:
    """题面照游戏显示：不显示层数的能力不写层数，不写图鉴不显示的招式名，不用括号解释首领能力。"""
    for it in stored:
        q = it["question"]
        for p in NO_AMOUNT_SHOWN:
            assert not re.search(rf"\d层「{p}」", q), (
                f"{it['qid']}：「{p}」游戏里不显示层数"
            )
        for m in HIDDEN_MOVES:
            assert f"「{m}」" not in q, (
                f"{it['qid']}：题面出现图鉴不显示的招式名「{m}」"
            )
        assert "（招式「" not in q, f"{it['qid']}：题面给意图注了招式名"
        assert "：每当你打出" not in q and "存活时，你的所有卡牌" not in q, it["qid"]


def test_linkage_share(stored: list[dict[str, Any]]) -> None:
    """联动题不少于三分之一，且每个首领至少1道。"""
    from datagen.knowledge.gold_v1_core import FEATURES

    link = [it for it in stored if "联动" in (it.get("tags") or [])]
    assert len(link) * 3 >= len(stored)
    for sec in FEATURES:
        assert any(it["section"] == sec for it in link), f"{sec} 没有联动题"


def test_variant_proofs(stored: list[dict[str, Any]]) -> None:
    """挑战题每道原题有3个变体；静默猎手变体的“最快回合”与穷举一致（上一回合无解）。"""
    from datagen.knowledge import gold_v1_items4 as P
    from datagen.knowledge.gold_v1_proof import win_line

    ch = [
        it
        for it in stored
        if it["section"] == "challenge" and it.get("author") == "user_variant"
    ]
    assert len(ch) == 6
    for it in ch:
        key = str(it.get("puzzle"))
        turn = it["gold"].get("最快回合")
        if not turn:
            continue
        cs = P.puzzle_game(P.PZ_SEED, key).rm.combat_state()
        assert win_line(cs, turn - 1)[0] is None
