"""merged_v5：多形式渲染与判分器一致、关键词题库分层、从源头排除、安全重建入口与生成后的自检。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge import merged_v5 as v5
from eval import knowledge_exam as grader

OUT = Path(__file__).resolve().parents[1] / "data/knowledge/v0/merged_v5"


@pytest.mark.parametrize(
    ("value", "form", "choices"),
    [
        ("弃牌堆", "text", None),
        (True, "yes_no", None),
        (7, "number", None),
        (-3, "calc", None),
        ({"掉血": 9, "剩余中毒": 8}, "json_object", None),
        ([40, 42], "list", None),
        ("B", "choice", {"A": "手牌", "B": "弃牌堆", "C": "抽牌堆"}),
    ],
)
def test_exam_forms_grade_with_strict_and_loose(value: Any, form: str, choices: Any):
    item = v5.exam_record(
        "t/1",
        "题面",
        value,
        form,
        {"source_class": "base", "exam_skill": "recall"},
        category="cards",
        entity="X",
        qtype="t",
        choices=choices,
    )
    item = json.loads(json.dumps(item, ensure_ascii=False))
    grader._answer_policy(item)  # pyright: ignore[reportPrivateUsage]
    reply = v5.gold_reply(item)
    assert grader.grade_question(reply, item)["correct"]
    assert grader.grade_question_loose(reply, item)["correct"]
    system = grader.build_messages(item)[0]["content"]
    if form == "json_object":
        assert "键为" in item["question"] and "键为" in system
    if form == "calc":
        assert v5.CALC_HINT in item["question"]


def test_protocol_row_matches_exam_system():
    row = v5.protocol_row("r", "问", 3, "number", {"source_class": "base"})
    assert row["prompt"][0]["content"] == v5.SYS["number"]
    assert json.loads(row["prompt"][1]["content"]) == {"question": "问"}
    assert json.loads(row["completion"][0]["content"]) == {"答案": 3}
    calc = v5.protocol_row(
        "r", "问", 9, "calc", {"source_class": "base"}, formula="6×1.5＝9"
    )
    assert calc["prompt"][0]["content"] == grader.CALCULATION_SYSTEM_PROMPT
    assert calc["completion"][0]["content"].splitlines()[-1] == "9"


def test_yes_no_equivalents_accept_hui_buhui():
    item = {"answer": False, "metadata": {"yes_no_equivalent": True}}
    assert grader.grade_question('{"答案":"不会"}', item)["correct"]
    assert grader.grade_question('{"答案":"不能"}', item)["correct"]
    assert not grader.grade_question('{"答案":"会"}', item)["correct"]


def test_choices_rotate_and_keep_gold():
    seen = set()
    for k in range(12):
        ch, letter = v5.choices_for("对", ["错1", "错2", "错3"], f"k{k}")
        assert ch[letter] == "对" and len(set(ch.values())) == 4
        seen.add(letter)
    assert len(seen) >= 3


def test_keyword_exam_balanced():
    exam = [
        {"id": f"n{i}", "question_type": "keywords", "answer": "无"} for i in range(10)
    ] + [{"id": f"h{i}", "question_type": "keywords", "answer": "消耗"} for i in range(3)]
    out, stats = v5.stratify_keyword_exam(exam)
    assert stats == {"has": 3, "none_before": 10, "none_kept": 3}
    assert sum(i["answer"] == "无" for i in out) == 3


def test_drop_reason_pet_hp_and_boss_exemption():
    pet = {
        "id": "x",
        "question": "进阶0时，异鸟宝宝初始生命最低可以是多少？",
        "answer": 9999,
        "entity_id": "BYRDPIP",
        "question_type": "hp_min",
        "metadata": {"source_class": "base"},
    }
    assert v5.drop_reason(pet)
    boss = {
        "id": "y",
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "三次知识的诅咒都选瓦解，瓦解一共多少层？"},
        ],
        "completion": [{"role": "assistant", "content": "21层。"}],
        "metadata": {"source_class": "boss", "entity_id": "KNOWLEDGE_DEMON_BOSS"},
    }
    assert v5.drop_reason(boss) is None


def test_safe_rebuild_rejects_lossy_entities():
    pytest.importorskip("sts2_rs")
    from datagen.knowledge.engine_verify import harness

    lossy = harness.lossy_entities()
    assert "SIC_EM" in lossy["cards"] and "MURDER" not in lossy["cards"]
    with pytest.raises(harness.NeedsNativeFixture):
        harness.Fx.new("Silent", hand=["SIC_EM"], monsters=["BigDummy"])
    harness.Fx.new("Silent", hand=["MURDER"], monsters=["BigDummy"])


def test_desc_reading_from_fits():
    assert v5.desc_reading("TWIN_STRIKE", "attack", False) == "每次造成5点伤害，共2次"
    assert v5.desc_reading("INFLAME", "power_gain", True) == "给自身3层力量"


@pytest.mark.skipif(not (OUT / "build_report.json").exists(), reason="merged_v5 未生成")
def test_built_v5_selfcheck_tags_and_mixtures():
    report = json.loads((OUT / "build_report.json").read_text())
    sc = report["selfcheck"]
    assert sc["train_exam_verbatim"] == 0
    assert sc["choice_question_options_overlap"] == 0
    assert sc["fact_situation_overlap"] == {}
    for part in report["gold_self_eval"].values():
        assert part["strict"] == part["loose"] == part["items"]
        assert part["format_mismatch_count"] == 0
    exam = grader.load_questions(OUT / "exam.jsonl")
    grader.load_questions(OUT / "exam_en.jsonl")
    grader.load_questions(OUT / "mid_exam.jsonl")
    tags = (
        "source_class",
        "exam_skill",
        "form",
        "template_seen",
        "situation_in_train",
        "holdout_card",
        "boss_mechanic",
        "handcrafted",
        "language",
    )
    assert all(all(t in i["metadata"] for t in tags) for i in exam)
    kw = [i for i in exam if i["question_type"] == "keywords"]
    has = sum(i["answer"] != "无" for i in kw)
    assert abs(has - (len(kw) - has)) <= 2
    boss = [i for i in exam if i["metadata"]["boss_mechanic"]]
    assert boss and all(
        not isinstance(i["answer"], str) or i.get("choices") for i in boss
    )
    for i in boss:
        asks = len(re.findall(r"多少|几(?!乎)", i["question"].split("\n")[0]))
        assert asks < 2 or isinstance(i["answer"], dict), i["question"]
    ident = [i for i in exam if i["question_type"] == "identifier"]
    assert ident and all(not i["metadata"]["main_metric"] for i in ident)
    mixes = {p.stem for p in (OUT / "mixtures").glob("*.json")}
    assert len(mixes) == 26
    default = json.loads((OUT / "mixtures/base_only__qa_entity_code.json").read_text())
    assert {"english", "boss"} <= set(default["class_weights"])
    a = json.loads((OUT / "mixtures/base_only_en_ab_A.json").read_text())
    assert "english" not in a["class_weights"]
