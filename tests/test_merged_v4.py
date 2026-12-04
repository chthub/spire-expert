"""merged_v4：关键词“无”、名称中→英、训练选择题、恢复答案为0与题库措辞修订。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import merged_v4 as v4
from eval import knowledge_exam as grader

OUT = Path(__file__).resolve().parents[1] / "data/knowledge/v0/merged_v4"


def _kw_row(
    value: str, question: str = "触媒未升级时具有哪些关键词？它们的名称是什么？"
) -> dict[str, Any]:
    return {
        "id": "qa/cards/ACCELERANT/x",
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": question},
        ],
        "completion": [{"role": "assistant", "content": "它没有关键词。"}],
        "metadata": {
            "question_type": "keywords",
            "answer_value": value,
            "entity_id": "ACCELERANT",
            "source_class": "base",
        },
    }


def test_keyword_rows_answer_none_and_differ_from_exam():
    rows = v4.keyword_rows([_kw_row("无")])
    assert len(rows) == 3
    for row in rows:
        q, a = row["prompt"][1]["content"], row["completion"][0]["content"]
        assert "列出" not in q and "没有则回答" not in q
        assert "触媒未升级时" in q
        assert a == "无" or "没有" in a


def test_name_rows_ask_english_from_chinese():
    row = {
        "id": "qa/cards/ABRASIVE/i",
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "静默猎手的卡牌“Abrasive”的中文名称是什么？"},
        ],
        "completion": [{"role": "assistant", "content": "它的中文名称是磨蚀。"}],
        "metadata": {
            "question_type": "identity",
            "category": "cards",
            "entity_id": "ABRASIVE",
            "answer_value": "磨蚀",
        },
    }
    rows = v4.name_rows([row])
    assert len(rows) == 3
    assert all(
        "磨蚀" in r["prompt"][1]["content"]
        and "Abrasive" in r["completion"][0]["content"]
        for r in rows
    )


def test_choice_row_matches_exam_format():
    row = v4._choice_row(
        "x",
        "磨蚀的类型是下面哪一个？",
        ["攻击牌", "能力牌", "技能牌", "状态牌"],
        "能力牌",
        {},
    )
    assert row["prompt"][0]["content"] == v4.CHOICE_SYSTEM
    obj = json.loads(row["prompt"][1]["content"])
    assert set(obj) == {"question", "choices"} and obj["choices"]["B"] == "能力牌"
    assert json.loads(row["completion"][0]["content"]) == {"答案": "B"}


def test_pick_options_avoids_exam_order():
    import random

    forbidden = {("甲", "乙", "丙", "丁")}
    for seed in range(20):
        opts = v4._pick_options(
            random.Random(seed), "甲", ["甲", "乙", "丙", "丁"], forbidden, set()
        )
        assert opts is not None and tuple(opts) not in forbidden and "甲" in opts


def test_revise_exam_upgrade_wording_and_text_instruction():
    item = {
        "id": 1,
        "question_type": "upgrade_effect",
        "question": "请分别写出磨蚀原本和升级后的效果。",
        "system_prompt": '回答…。只输出完整 JSON：{"答案":"……"}，答案写成一句完整的话。',
        "answer": "升级前：x。升级后：y。",
        "metadata": {},
    }
    new = v4.revise_exam(item)
    assert (
        "升级前和升级后" in new["question"] and "完整的话" not in new["system_prompt"]
    )
    assert new["answer"] == item["answer"]


@pytest.mark.parametrize(
    ("content", "expected", "ok"),
    [
        (
            '{"答案": "原本：获得1点敏捷。升级后：获得2点敏捷。"}',
            "升级前：获得1点敏捷。升级后：获得2点敏捷。",
            True,
        ),
        ("**无**。", "无", True),
        ("消耗", "无", False),
    ],
)
def test_equivalent_text_loose(content, expected, ok):
    assert (
        grader.grade_question_loose(content, {"answer": expected, "metadata": {}})[
            "correct"
        ]
        is ok
    )
    assert not grader.grade_answer(content, expected)["correct"] or content.startswith(
        "{"
    )


@pytest.mark.skipif(not (OUT / "build_report.json").exists(), reason="merged_v4 未生成")
def test_built_v4_selfcheck_and_trainer_format():
    from train.sft.knowledge_data import load_rows

    report = json.loads((OUT / "build_report.json").read_text())
    assert report["selfcheck"]["train_exam_verbatim"] == 0
    assert report["selfcheck"]["choice_question_options_overlap"] == 0
    assert all(v < 0.03 for v in report["skeleton_top_share"].values())
    rows, _ = load_rows(OUT, "qa_only")
    assert any(r["id"].startswith("merged_v4/name_zh_en/") for r in rows)
    items = grader.load_questions(OUT / "mid_exam.jsonl")
    assert len(items) == report["mid_size"]


@pytest.mark.skipif(not (OUT / "build_report.json").exists(), reason="merged_v4 未生成")
def test_built_v4_holdout_and_consequences():
    report = json.loads((OUT / "build_report.json").read_text())
    holdout = {
        c["id"] for c in json.loads((OUT / "holdout_cards.json").read_text())["cards"]
    }
    assert 20 <= len(holdout) <= 40
    full = json.loads((OUT / "mixtures/all_full__qa_entity_code.json").read_text())
    held = json.loads(
        (OUT / "mixtures/all_full__qa_entity_code_holdout_cards.json").read_text()
    )

    def flat(m: dict[str, Any]) -> set[str]:
        return {
            i for groups in m["ids"].values() for ids in groups.values() for i in ids
        }

    assert flat(held) < flat(full)
    assert len(flat(full) - flat(held)) == held["removed_rows"]
    assert report["keyword_consequence"]["exam_items"] > 0
    exam = [json.loads(line) for line in (OUT / "exam.jsonl").open()]
    kc = [e for e in exam if e["question_type"] == "keyword_consequence"]
    assert kc and all(e["metadata"]["source"] == "engine_execution" for e in kc)
    train_keys = set()
    for line in (OUT / "qa.jsonl").open():
        row = json.loads(line)
        m = row["metadata"]
        if m.get("question_type") == "keyword_consequence":
            train_keys.add((m["entity_id"], m["upgraded"], m["scenario"]))
    assert (
        not {
            (e["entity_id"], e["metadata"]["upgraded"], e["metadata"]["scenario"])
            for e in kc
        }
        & train_keys
    )
    assert report["overlap"]["engine_calc"]["entity_and_situation_in_train"] == 0


def test_keyword_fixture_native_build_keeps_v0111_keywords():
    from datagen.knowledge import keyword_consequences as kc

    assert kc.measure("EIDOLON", False, "play") == "exhaust_pile"
    assert kc.measure("SHATTER", False, "play") == "exhaust_pile"
    assert kc.measure("TIMES_UP", False, "play") == "discard_pile"
    assert kc.measure("DEFEND_SILENT", False, "innate") is False
    assert kc.measure("RESONANCE", False, "playable") is True


def test_turn_end_orb_passive_before_doom():
    from datagen.knowledge import turn_end_order as teo

    win = {
        "orbs": ["Lightning"],
        "focus": 0,
        "enemy": 3,
        "hp": 10,
        "doom": 12,
        "burn": 0,
    }
    lose = dict(win, enemy=4)
    assert (
        teo.measure(win) == teo.predict(win)
        and teo.predict(win)["outcome"] == "Victory"
    )
    assert (
        teo.measure(lose) == teo.predict(lose)
        and teo.predict(lose)["outcome"] == "Defeat"
    )


def test_structure_calc_formulas_match_exam_and_avoid_exam_params():
    from datagen.knowledge import structure_calc as sc

    rows, ok = sc.rows()
    assert all(ok.values())
    exam = {(r["id"], tuple(sorted(p.items()))) for r in sc.RULES for p in r["exam"]}
    assert (
        not {
            (
                r["metadata"]["record_id"],
                tuple(sorted(r["metadata"]["parameters"].items())),
            )
            for r in rows
        }
        & exam
    )
    assert all("\n所以" in r["completion"][0]["content"] for r in rows)


def test_multiplayer_drop_reason_uses_list_context():
    row: dict[str, Any] = {
        "prompt": [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": "只考虑放血、集结、融入暗影、狂宴。哪一个符合以下效果：x",
            },
        ],
        "completion": [{"role": "assistant", "content": "放血"}],
        "metadata": {"entity_id": "BLOODLETTING", "source_class": "base"},
    }
    assert v4.drop_reason(row) == "multiplayer"
    row["prompt"][1]["content"] = "请向刚接触游戏的玩家介绍鬼祟珊瑚群。"
    row["completion"][0]["content"] = "鬼祟珊瑚群是精英敌人，此遗物会休眠2回合。"
    assert v4.drop_reason(row) is None


def test_english_names_and_answer_key():
    from datagen.knowledge import english_qa as en

    assert en.name_en("cards", "DEFEND_IRONCLAD") == "Ironclad's Defend"
    item = {"answer": "B", "metadata": {"language": "en"}}
    assert grader.grade_question('{"answer": "B"}', item)["correct"]
    assert not grader.grade_question('{"答案": "B"}', item)["correct"]


@pytest.mark.skipif(not (OUT / "build_report.json").exists(), reason="merged_v4 未生成")
def test_built_v4_exclusions_and_en_ab():
    from datagen.knowledge.multiplayer_only import MULTIPLAYER_ENTITIES

    for name in ("qa.jsonl", "exam.jsonl", "entity_documents.jsonl"):
        for line in (OUT / name).open():
            row = json.loads(line)
            assert not (v4._ids(row) & MULTIPLAYER_ENTITIES), row["id"]
    a = json.loads((OUT / "mixtures/base_only_en_ab_A.json").read_text())
    b = json.loads((OUT / "mixtures/base_only_en_ab_B.json").read_text())
    assert b["ids"]["qa.jsonl"]["english"] and "english" not in a["ids"]["qa.jsonl"]
    full = json.loads((OUT / "mixtures/all_full__qa_entity_code.json").read_text())
    assert "english" not in full["ids"]["qa.jsonl"]
    exam_en = [json.loads(line) for line in (OUT / "exam_en.jsonl").open()]
    assert 900 <= len(exam_en) <= 1100
