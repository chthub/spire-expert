"""merged_v6：取名规则、文字修正与构建产物的术语门禁。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from datagen.knowledge import merged_v6_fix as F
from datagen.knowledge import terminology as T

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/knowledge/v0/merged_v6"


def test_generator_sources_have_no_handwritten_names() -> None:
    assert T.scan_source([ROOT / "datagen/knowledge"]) == []
    assert not (ROOT / "datagen/knowledge/batch2/monster_names.json").exists()


def test_segment_and_test_subject_names_come_from_terms() -> None:
    assert T.segment_label("FRONT") == "残杀千足虫（左）"
    assert T.segment_label("BACK") == "残杀千足虫（右）"
    assert T.monster_name("DecimillipedeSegmentMiddle") == "残杀千足虫（中）"
    assert T.monster_name("TEST_SUBJECT") == "实验体"
    assert T.character_name("regent") == "储君"


def test_move_naming_rule() -> None:
    # 图鉴可见名照用；有标题但图鉴不显示作次选；无标题不起名，写意图与效果。
    assert T.move_label("MAGI_KNIGHT", "BOMB") == "魔法炸弹"
    assert T.move_info("QUEEN", "EXECUTION")["kind"] == "有标题但图鉴不显示"
    assert T.move_label("QUEEN", "EXECUTION") == "处决"
    assert T.move_label("AXE_RUBY_RAIDER", "SWING_1") == "无名称的行动（攻击5点并获得5点格挡）"
    assert T.move_label("AXE_RUBY_RAIDER", "SWING_1", 10) == "无名称的行动（攻击6点并获得5点格挡）"
    assert T.move_label("QUEEN", "ENRAGE", numbers=False) == "无名称的行动（给自己力量）"


def test_intent_aliases_use_game_titles() -> None:
    assert T.intent_title("ATTACK") == "攻势"
    assert {T.intent_title(T.SIM_INTENT_TO_GAME[k]) for k in ("Debuff", "DebuffStrong", "StatusCard")} == {"策略"}
    assert T.project_intent_label("Stun") != T.intent_title("STUN")


def test_rename_text_by_id() -> None:
    text = "你是君王，打出怒火和雷霆一击；君王之剑不变；残杀千足虫前节；实验体 #C14；通过准备丢弃"
    out = F.rename_text(text)
    assert out == "你是储君，打出愤怒和闪电霹雳；君王之剑不变；残杀千足虫（左）；实验体；通过早有准备丢弃"
    assert F.rename_text("临时力量降低（下砸）") == "能力「下砸」"
    assert F.drop_terms_in("开场第一招是第一轮挥砍") == ["第一轮挥砍"]


def test_stepwise_formula_matches_engine_rounding() -> None:
    stats: Counter[str] = Counter()
    s = F.stepwise("（10＋1）×0.75×1.5＝12.375，向下取整为12", stats)
    assert s == "10＋1＝11；11×0.75＝8.25；8.25×1.5＝12.375，最后向下取整为12"
    assert F.stepwise("（10＋1）×0.75×1.5＝12，向下取整为12", stats) == "（10＋1）×0.75×1.5＝12，向下取整为12"
    assert stats == {"formula_stepwise": 1, "formula_mismatch": 1}
    assert F.stepwise("10×0.75＝7.5，向下取整为7") == "10×0.75＝7.5，向下取整为7"


def test_style_text() -> None:
    assert F.style_text("3层力量进入消耗堆，不能打出，被眩晕，2张眩晕") == "3点力量进入消耗牌堆，不能被打出，被击晕，2张晕眩"


@pytest.mark.skipif(not (OUT / "build_report.json").exists(), reason="merged_v6 未构建")
def test_built_data_passes_term_gate() -> None:
    report = json.loads((OUT / "build_report.json").read_text())
    for name, gate in report["term_gate"].items():
        assert gate["blocking_records"] == 0, name
        assert not gate["placeholders"], name
    sc = report["selfcheck"]
    assert sc["train_exam_verbatim"] == 0
    assert not sc["fact_situation_overlap"]
    assert sc["robust_fact_overlap"] == 0
    for k in ("exam", "mid", "exam_en"):
        ev = report["gold_self_eval"][k]
        assert ev["strict"] == ev["loose"] == ev["items"]
