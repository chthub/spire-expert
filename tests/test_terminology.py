"""官方术语表与术语检查工具的回归。"""

from __future__ import annotations

import pytest

from datagen.knowledge import terminology as T


def test_glossary_has_official_names():
    ids = {(r["category"], r["id"]): r for r in T.terms()["terms"]}
    assert ids[("character", "REGENT")]["zhs"] == "储君"
    assert ids[("card", "ANGER")]["zhs"] == "愤怒"
    assert ids[("card", "THUNDERCLAP")]["zhs"] == "闪电霹雳"
    assert ids[("event", "TINKER_TIME")]["zhs"] == "打造时间"
    assert ids[("card", "DEATHS_DOOR")]["eng"] == "Death's Door"
    for r in T.terms()["terms"]:
        assert r["source"] and r["zhs"]


def test_official_name_resolves_engine_move_ids():
    assert T.official_name("MAGI_KNIGHT.BOMB") == "魔法炸弹"
    assert T.official_name("SPINY_TOAD.LASH") == "吐舌"
    assert T.official_name("LAGAVULIN_MATRIARCH.SLASH2") is None
    assert T.official_name("ANGER", "card") == "愤怒"


def test_scan_text_flags_known_aliases_only_outside_official_names():
    kinds = {(h["kind"], h["term"]) for h in T.scan_text("你是君王，打出一张怒火")}
    assert ("known_alias", "君王") in kinds and ("known_alias", "怒火") in kinds
    assert not [h for h in T.scan_text("铸造一把君王之剑，再打出愤怒") if h["kind"] == "known_alias"]


def test_style_terms_do_not_block():
    T.assert_clean([{"id": "x", "question": "第1幕里消耗堆有几张牌？", "answer": "2"}])
    assert not T.scan_text("第一幕的首领给了我3颗星星，实验体 #C575 与残杀千足虫（左）")
    with pytest.raises(ValueError):
        T.assert_clean([{"id": "x", "question": "打出一张雷霆一击", "answer": "1"}])


def test_pair_mismatch():
    hits = T.scan_text("打出怒火（Anger）")
    assert any(h["kind"] == "pair_mismatch" for h in hits)
    assert not [h for h in T.scan_text("打出愤怒（Anger）") if h["kind"] == "pair_mismatch"]


def test_scan_source_reports_hand_written_maps(tmp_path):
    f = tmp_path / "gen.py"
    f.write_text(
        'ZH = {"ANGER": "怒火", "INFLAME": "燃烧", "MAGI_KNIGHT/BOMB": "爆弹", "LAGAVULIN_MATRIARCH|SLASH2": "带格挡的斩击"}\n',
        encoding="utf-8",
    )
    rows = {(r["id"], r["kind"]) for r in T.scan_source([f])}
    assert ("ANGER", "mismatch") in rows
    assert ("MAGI_KNIGHT/BOMB", "mismatch") in rows
    assert ("LAGAVULIN_MATRIARCH|SLASH2", "coined_for_no_official") in rows
    assert not any(i == "INFLAME" for i, _ in rows)


@pytest.mark.parametrize(
    ("monster", "names"),
    [
        ("LAGAVULIN_MATRIARCH", {"沉睡", "醒来", "斩击", "灵魂汲取", "开膛破肚"}),
        ("MAGI_KNIGHT", {"强力护盾", "抑制", "撞击", "魔法炸弹"}),
        ("TORCH_HEAD_AMALGAM", {"强力冲撞", "光束"}),
    ],
)
def test_bestiary_action_names_match_player_report(monster, names):
    # 玩家在游戏图鉴里看到的行动名（2026-11-17 确认）应与本地化行动标题完全一致。
    got = {r["zhs"] for r in T.terms()["terms"] if r["category"] == "monster_move" and r["id"].startswith(monster + ".")}
    assert got == names


def test_queen_bestiary_names_include_player_report():
    got = {r["zhs"] for r in T.terms()["terms"] if r["id"].startswith("QUEEN.")}
    assert {"你是我的了", "将头砍下"} <= got


def test_move_map_follows_game_bestiary_visibility():
    mm = {m["monster"]: m for m in T.terms()["move_map"]}
    visible = {mv["bestiary_zhs"] for mv in mm["QUEEN"]["moves"] if mv["kind"] == "图鉴可见"}
    assert visible == {"你是我的了", "将头砍下"}
    kinds = {mv["engine_move"]: mv["kind"] for mv in mm["WRIGGLER"]["moves"]}
    assert kinds["NASTY_BITE"] == "有标题但图鉴不显示"
    seg = {mv["engine_move"]: mv["kind"] for mv in mm["DECIMILLIPEDE_SEGMENT_FRONT"]["moves"]}
    assert seg["WRITHE"] == "图鉴可见" and seg["BULK"] == "有标题但图鉴不显示"
    assert T.official_name("CUBEX_CONSTRUCT.REPEATER") == "重复轰击"
    assert T.official_name("QUEEN.YOURE_MINE_MOVE") == "你是我的了"
