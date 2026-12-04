"""玩家文本只消费CPU事实与中文名称，不调用模型或生成全量数据。"""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

import pytest

from datagen.knowledge import prose
from datagen.knowledge.facts import sample_facts


@pytest.fixture(scope="module")
def entities():
    return {entity["id"]: entity for entity in sample_facts()}


def test_multiline_sentences_keep_word_boundaries():
    assert prose._sentence("Deal 9 damage.\nDeals 4 additional damage.") == (
        "Deal 9 damage. Deals 4 additional damage."
    )
    assert prose._sentence("造成9点伤害。\n每弃一张牌增加4点伤害。") == (
        "造成9点伤害。 每弃一张牌增加4点伤害。"
    )


def test_name_defaults_to_chinese(entities):
    entity = entities["ANGER"]
    assert prose.name(entity) == "愤怒"
    assert prose.name(entity, bilingual=True) == "愤怒 / Anger"


@pytest.mark.parametrize(
    "identifier", ["MEMENTO_MORI", "PRECISE_CUT", "REAVE", "ANGER", "ECHO_FORM"]
)
def test_card_introductions_use_rendered_effects_and_chinese_classification(
    entities, identifier
):
    entity = entities[identifier]
    text = prose.introduction(entity)
    assert entity["name_zh"] in text
    assert prose.CHARACTERS[entity["character"]] in text
    assert prose.RARITIES[entity["rarity"].lower()] in text
    assert prose.TYPES[entity["type"].lower()] in text
    assert "升级后" in text
    assert "费用" in text
    assert prose.reverse_effect(entity) in text
    assert "目标为" in text
    assert text.endswith("。") and "\n" not in text
    assert not re.search(r"[A-Za-z_{}]", text)


def test_card_keyword_upgrade_not_lost_when_descriptions_are_equal(entities):
    text = prose.introduction(entities["ECHO_FORM"])
    assert "具有虚无" in text
    assert "升级后，移除虚无" in text
    assert "效果不变" not in text


def test_reave_upgrade_and_formula_cards_keep_fact_numbers(entities):
    assert "造成10点伤害" in prose.introduction(entities["REAVE"])
    assert "造成13点伤害" in prose.introduction(entities["REAVE"])
    assert "灵魂+" in prose.introduction(entities["REAVE"])
    assert "增加4点额外伤害" in prose.introduction(entities["MEMENTO_MORI"])
    assert "增加5点额外伤害" in prose.introduction(entities["MEMENTO_MORI"])
    assert "每张其他手牌使伤害减少2点" in prose.introduction(entities["PRECISE_CUT"])


def test_card_text_never_reads_database_description(entities, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("卡牌文本不得重新读取数据库成品描述")

    monkeypatch.setattr(Path, "read_text", forbidden)
    entity = entities["ANGER"]
    assert "造成6点伤害" in prose.introduction(entity)
    assert "升级：伤害6→8。" in prose.compact_document(entity, [])["text"]
    assert prose.single_points(entity)


def test_relic_and_potion_introductions_are_complete_and_localized(entities):
    for entity in entities.values():
        if entity["category"] not in ("relics", "potions"):
            continue
        text = prose.introduction(entity)
        assert ("遗物" if entity["category"] == "relics" else "药水") in text
        assert prose.RARITIES[entity["rarity"].lower()] in text
        assert entity["descriptions"]["zhs"] in text
        assert "v0.111" not in text
        assert not re.search(r"[A-Za-z_{}]", text)


def test_monster_series_preserve_raw_values_sources_and_inputs(entities):
    entity = entities["AEONGLASS"]
    original = deepcopy(entity)
    rows = prose.monster_series(entity)
    ebb = next(row for row in rows if row["key"] == "move.EBB_MOVE.damage_per_hit")
    assert "消退" in ebb["label"]
    assert "EBB" not in ebb["label"]
    expected = [
        next(
            f["value"]
            for f in entity["facts"]
            if f["key"] == ebb["key"] and f["ascension"] == a
        )
        for a in range(11)
    ]
    assert ebb["values"] == expected
    assert len(ebb["values"]) == 11
    assert ebb["sources"]
    for row in rows:
        assert {"key", "label", "values", "text", "sources"} <= row.keys()
        assert "_" not in row["text"]
    assert entity == original


def test_monsters_compress_actual_change_points_and_keep_constant_nonzero(entities):
    entity = entities["AEONGLASS"]
    rows = prose.monster_series(entity)
    hp = next(row for row in rows if row["key"] == "hp")
    assert "进阶0—7" in hp["text"]
    assert "进阶8起" in hp["text"]
    block = next(row for row in rows if row["key"] == "move.EBB_MOVE.block_gain")
    assert block["values"] == [33] * 11
    assert "33点" in block["text"]
    assert not any(row["key"] == "move.EYE_LASERS_MOVE.block_gain" for row in rows)
    table = prose.compact_document(entity, [])["text"]
    assert "| 数值 | 进阶0—7 | 进阶8 | 进阶9起 |" in table
    assert "| 进阶0 | 进阶1 |" not in table


def test_sleep_birth_and_turn_decrement_do_not_become_active_application(entities):
    rows = prose.monster_series(entities["LAGAVULIN_MATRIARCH"])
    born = next(row for row in rows if row["key"] == "initial_power.ASLEEP")
    sleep = next(
        row for row in rows if row["key"] == "move.SLEEP.self_power_changes.ASLEEP"
    )
    assert born["values"] == [3] * 11
    assert "入场" in born["text"]
    assert sleep["values"] == [-1] * 11
    assert (
        "首次" in sleep["text"]
        and "回合" in sleep["text"]
        and "净变化" in sleep["text"]
    )
    assert "-1层" in sleep["text"]
    assert "施加" not in sleep["text"]
    assert not any(row["key"] == "move.SLEEP.block_gain" for row in rows)


def test_missing_chinese_database_names_have_chinese_fallbacks(entities):
    for identifier, expected in (
        # 游戏里没有标题的招式不起名，写“无名称的行动（意图与效果）”
        ("NIBBIT", "无名称的行动（攻击并获得格挡）"),
        ("FUZZY_WURM_CRAWLER", "无名称的行动（攻击）"),
        ("LAGAVULIN_MATRIARCH", "无名称的行动（攻击并获得格挡）"),
    ):
        text = prose.introduction(entities[identifier])
        assert expected in text
        assert not re.search(r"[A-Za-z_{}]", text)


def test_monster_values_do_not_use_database_numeric_fields(entities, monkeypatch):
    # 数据库在此接口只提供名称；注入同名映射也不能改变facts中的伤害。
    monkeypatch.setattr(
        prose,
        "_move_names",
        lambda: {
            "AEONGLASS": {
                "EBB": "消退",
                "EYE_LASERS": "眼部激光",
                "INCREASING_INTENSITY": "加大力度",
            }
        },
    )
    entity = deepcopy(entities["AEONGLASS"])
    for fact in entity["facts"]:
        if fact["key"] == "move.EBB_MOVE.damage_per_hit":
            fact["value"] = 777
    row = next(
        row
        for row in prose.monster_series(entity)
        if row["key"] == "move.EBB_MOVE.damage_per_hit"
    )
    assert row["values"] == [777] * 11
    assert "777点" in row["text"]


def test_compact_document_has_path_without_line_numbers_or_audit_prose(entities):
    segment = {
        "path": "fixture/source.rs",
        "start_line": 12345,
        "end_line": 12349,
        "code": "fn play_card() { let base_damage = 9; }",
        "version_note": "PRIVATE_VERSION_NOTE",
    }
    document = prose.compact_document(entities["ANGER"], [segment])
    text = document["text"]
    assert document["loss_mode"] == "full_text"
    assert "效果：" in text and "升级：" in text and "English: " in text
    assert "## " not in text and "### " not in text
    assert "\n\n" not in text
    assert "fixture/source.rs" in text and segment["code"] in text
    assert "实现（v0.111.0）" in text
    assert (
        "12345" not in text
        and "12349" not in text
        and "PRIVATE_VERSION_NOTE" not in text
    )
    assert document["metadata"]["sources"] == [segment]
    prose_text = text.split("实现（")[0]
    for forbidden in (
        "已核验机制数值",
        "scope",
        "base_damage",
        "answer_sources",
        "去注释",
        "基础版基准条件",
    ):
        assert forbidden not in prose_text


def test_all_entities_have_four_to_six_useful_points_with_chinese_labels(entities):
    for entity in entities.values():
        points = prose.single_points(entity)
        assert 4 <= len(points) <= 6, (entity["id"], len(points))
        assert len({point["key"] for point in points}) == len(points)
        for point in points:
            assert {
                "key",
                "label",
                "context",
                "question",
                "answer",
                "answer_text",
                "sources",
            } <= point.keys()
            assert entity["name_zh"] in point["question"]
            assert point["sources"]
            assert point["answer_text"].endswith("。")
            for field in ("label", "context", "question", "answer_text"):
                assert not re.search(r"[A-Za-z_{}]", point[field]), (
                    entity["id"],
                    field,
                    point[field],
                )
                assert "v0.111" not in point[field]
                assert "独立战斗" not in point[field]
        if entity["category"] == "cards" and entity["id"] != "ECHO_FORM":
            assert any(
                point["context"] == "未升级时"
                and point["label"] in ("伤害", "基础伤害")
                for point in points
            )
            assert any(
                point["context"] == "升级后" and point["label"] in ("伤害", "基础伤害")
                for point in points
            )
            assert any(point["key"] == "upgrade" for point in points)


@pytest.mark.parametrize(
    "identifier,key,label,context,question,answer_text",
    [
        (
            "FLEX_POTION",
            "strength",
            "力量",
            "饮用时",
            "肌肉药水能增加多少力量？",
            "肌肉药水能增加5点力量。",
        ),
        (
            "ANCHOR",
            "block",
            "格挡",
            "战斗开始时",
            "锚在战斗开始时给多少格挡？",
            "锚在战斗开始时给予10点格挡。",
        ),
        (
            "BAG_OF_PREPARATION",
            "extra_draw",
            "额外抽牌数",
            "第一回合开始时",
            "准备背包让第一回合多抽几张牌？",
            "准备背包让第一回合多抽2张牌。",
        ),
        (
            "BURNING_BLOOD",
            "heal",
            "回复生命",
            "战斗胜利后",
            "燃烧之血在战斗胜利后能回复多少生命？",
            "燃烧之血在战斗胜利后回复6点生命。",
        ),
        (
            "VAJRA",
            "strength",
            "力量",
            "战斗开始时",
            "金刚杵在战斗开始时增加多少力量？",
            "金刚杵在战斗开始时增加1点力量。",
        ),
        (
            "FIRE_POTION",
            "damage",
            "伤害",
            "饮用时",
            "火焰药水能对敌人造成多少伤害？",
            "火焰药水能对敌人造成20点伤害。",
        ),
        (
            "BLOCK_POTION",
            "block",
            "格挡",
            "饮用时",
            "格挡药水能提供多少格挡？",
            "格挡药水能提供12点格挡。",
        ),
        (
            "DEXTERITY_POTION",
            "dexterity",
            "敏捷",
            "饮用时",
            "敏捷药水能增加多少敏捷？",
            "敏捷药水能增加2点敏捷。",
        ),
        (
            "STRENGTH_POTION",
            "strength",
            "力量",
            "饮用时",
            "力量药水能增加多少力量？",
            "力量药水能增加2点力量。",
        ),
    ],
)
def test_item_points_use_mechanic_questions_and_real_trigger_context(
    entities, identifier, key, label, context, question, answer_text
):
    point = next(
        point
        for point in prose.single_points(entities[identifier])
        if point["key"] == key
    )
    assert point["label"] == label
    assert point["context"] == context
    assert point["question"] == question
    assert point["answer_text"] == answer_text
    assert point["answer"] == next(
        f["value"] for f in entities[identifier]["facts"] if f["key"] == key
    )


def test_mummified_hand_mechanic_points_keep_power_trigger(entities):
    points = {
        point["key"]: point for point in prose.single_points(entities["MUMMIFIED_HAND"])
    }
    assert points["candidate_pools"]["context"] == "打出能力牌后"
    assert points["free_duration"]["context"] == "打出能力牌后"
    assert points["candidate_pools"]["label"] == "候选牌选择顺序"


def test_monster_introduction_combines_damage_hits_and_block(entities):
    text = prose.introduction(entities["NIBBIT"])
    assert "顶撞造成12点基础伤害，基础伤害在进阶9起变为13点。" in text
    assert "无名称的行动（攻击并获得格挡）造成6点基础伤害，并获得5点格挡" in text
    assert "格挡在进阶8起变为6点" in text
    assert "哈气使自身增加2点力量" in text
    assert "攻击段数" not in text and "每段基础伤害" not in text
    aeonglass = prose.introduction(entities["AEONGLASS"])
    assert "眼部激光造成2×11点基础伤害" in aeonglass
    assert "伤害在进阶9起变为2×12点" in aeonglass
    assert "消退造成22点基础伤害，并获得33点格挡" in aeonglass
    assert "首次使用加大力度生成1张凋萎，并使自身增加3点力量" in aeonglass
    assert "生成的凋萎数量在进阶9起变为2张" in aeonglass


def test_monster_intro_separates_birth_sleep_decay_and_active_buffs(entities):
    text = prose.introduction(entities["LAGAVULIN_MATRIARCH"])
    assert "入场有3层沉睡与12层覆甲。" in text
    assert "首次沉睡回合结束时，沉睡减少1层。" in text
    assert "开膛破肚造成2×9点基础伤害" in text
    assert "灵魂汲取使自身增加2点力量，并使玩家失去2点敏捷和2点力量。" in text
    assert "醒来时处于击晕。" in text
    assert "施加" not in text and "净变化" not in text
    assert "沉睡获得" not in text and "沉睡使" not in text
    shrinker = prose.introduction(entities["SHRINKER_BEETLE"])
    assert "缩小对玩家施加缩小。" in shrinker
    assert "缩小减少1层" not in shrinker
    marker = next(
        row
        for row in prose.monster_series(entities["SHRINKER_BEETLE"])
        if row["key"].endswith(".player_power_changes.SHRINK")
    )
    assert marker["values"] == [-1] * 11
    assert "施加缩小" in marker["text"] and "减少" not in marker["text"]
    point = next(
        point
        for point in prose.single_points(entities["SHRINKER_BEETLE"])
        if point["key"] == marker["key"]
    )
    assert isinstance(point["answer"], str) and "exam_value" not in point


def test_hit_count_change_is_preserved_in_combined_damage(entities):
    entity = deepcopy(entities["AEONGLASS"])
    for fact in entity["facts"]:
        if fact["key"] == "move.EYE_LASERS_MOVE.hits" and fact["ascension"] >= 8:
            fact["value"] = 3
    text = prose.introduction(entity)
    assert "眼部激光造成2×11点基础伤害" in text
    assert "伤害在进阶8变为3×11点" in text
    assert "伤害在进阶9起变为3×12点" in text


def test_hp_question_answer_uses_open_ended_final_range(entities):
    point = next(
        point
        for point in prose.single_points(entities["NIBBIT"])
        if point["key"] == "hp"
    )
    assert "进阶0—7为42—46点，在进阶8起为44—48点" in point["answer_text"]
    assert "—10" not in point["answer_text"]
    assert point["exam_value"] == 44 and point["exam_context"] == "在进阶8时"


def test_monster_range_points_offer_numeric_exam_value_and_context(entities):
    points = prose.single_points(entities["AEONGLASS"])
    hp = next(point for point in points if point["key"] == "hp")
    assert isinstance(hp["answer"], str)
    assert hp["exam_context"] == "在进阶8时"
    assert hp["exam_label"] == "初始生命下限"
    assert hp["exam_value"] == 535
    for point in points:
        assert type(point["exam_value"]) in (int, float)
        assert re.fullmatch(r"在进阶\d+时", point["exam_context"])
        assert not re.search(r"[A-Za-z_]", point["exam_label"])


@pytest.mark.parametrize(
    "identifier,base,upgraded,formula",
    [
        ("MEMENTO_MORI", 9, 11, "本回合每弃一张牌再增加"),
        ("PRECISE_CUT", 13, 16, "每张其他手牌使伤害减少2点"),
    ],
)
def test_calculated_card_points_ask_base_damage_and_explain_formula(
    entities, identifier, base, upgraded, formula
):
    points = prose.single_points(entities[identifier])
    for variant, value, suffix in (("base", base, ""), ("upgraded", upgraded, "+")):
        point = next(
            point for point in points if point["key"] == f"{variant}.base_damage"
        )
        assert (
            point["question"]
            == f"{entities[identifier]['name_zh']}{suffix}的基础伤害是多少？"
        )
        assert point["answer"] == value and point["label"] == "基础伤害"
        assert f"基础伤害为{value}点" in point["answer_text"]
        assert formula in point["answer_text"]
        assert len(point["sources"]) >= 2
    if identifier == "MEMENTO_MORI":
        assert any("再增加4点伤害" in point["answer_text"] for point in points)
        assert any("再增加5点伤害" in point["answer_text"] for point in points)


def test_precise_cut_player_text_excludes_itself_without_mutating_rendered_input(
    entities,
):
    entity = deepcopy(entities["PRECISE_CUT"])
    original = deepcopy(entity)
    for text in (
        prose.introduction(entity),
        prose.compact_document(entity, [])["text"],
        prose.reverse_effect(entity),
        prose.reverse_effect(entity, upgraded=True),
    ):
        assert "每张其他手牌使伤害减少2点" in text
        assert "你的手牌中每有一张牌" not in text
    assert entity == original


def test_reverse_effect_is_name_free_and_distinguishes_echo_keywords(entities):
    entity = entities["ECHO_FORM"]
    base = prose.reverse_effect(entity)
    upgraded = prose.reverse_effect(entity, upgraded=True)
    assert base.endswith("具有虚无。")
    assert upgraded.endswith("不再具有虚无。")
    assert base != upgraded
    for entity in entities.values():
        effect = prose.reverse_effect(entity)
        assert entity["name_zh"] not in effect and entity["name_en"] not in effect
        assert "facts" not in effect and "scope" not in effect and "{" not in effect


def test_compact_card_document_uses_single_metadata_line_and_upgrade_delta(entities):
    text = prose.compact_document(entities["MEMENTO_MORI"], [])["text"]
    lines = text.splitlines()
    assert lines[0] == "# 铭记死亡（Memento Mori）"
    assert lines[1] == "卡牌 · 静默猎手 · 攻击 · 罕见 · 费用 1 · 目标：单个敌人"
    assert lines[2].startswith("效果：造成9点伤害。")
    assert lines[3] == "升级：伤害9→11，本回合每弃一张牌增加的伤害4→5。"
    assert lines[4].startswith("English: ") and " (Upgraded: " in lines[4]
    assert text.count("造成11点伤害") == 0
    assert len(lines) == 6
    echo = prose.compact_document(entities["ECHO_FORM"], [])["text"]
    assert "升级：移除虚无。" in echo
    assert "(Upgraded: Removes Ethereal.)" in echo
    assert "目标：自身" in echo
    assert echo.count("你每回合打出的第一张牌会被打出两次") == 1
    changed_cost = deepcopy(entities["ECHO_FORM"])
    next(
        fact
        for fact in changed_cost["facts"]
        if fact["key"] == "base_cost" and fact["variant"] == "upgraded"
    )["value"] = 2
    assert (
        "升级：费用3→2，移除虚无。" in prose.compact_document(changed_cost, [])["text"]
    )


def test_compact_noncard_documents_do_not_duplicate_headings_or_introduction(entities):
    for identifier, kind in (("ANCHOR", "遗物"), ("FLEX_POTION", "药水")):
        lines = prose.compact_document(entities[identifier], [])["text"].splitlines()
        assert lines[1].startswith(kind + " · 所有角色 · 普通")
        assert lines[2].startswith("效果：") and lines[3].startswith("English: ")
        assert len(lines) == 5
    text = prose.compact_document(entities["AEONGLASS"], [])["text"]
    assert text.startswith("# 永世沙漏（Aeonglass） · 首领\n| 数值 |")
    assert "永世沙漏是首领" not in text and "English:" not in text
    assert "首次使用“加大力度”" in text
    assert "首次使用加大力度" in prose.introduction(entities["AEONGLASS"])
    assert "无名称的行动（攻击）造成4点基础伤害" in prose.introduction(
        entities["FUZZY_WURM_CRAWLER"]
    )
    assert (
        "| “缩小”对玩家的效果 | 施加缩小"
        in prose.compact_document(entities["SHRINKER_BEETLE"], [])["text"]
    )


@pytest.mark.parametrize(
    "path,short",
    [
        (
            "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards/silent/memento_mori.rs",
            "content/cards/silent/memento_mori.rs",
        ),
        (
            "third_party/spire-mentor/sts2-rs/crates/sts2-core/src/hooks.rs",
            "core/hooks.rs",
        ),
    ],
)
def test_compact_source_paths_are_short_and_rust_is_unchanged(entities, path, short):
    segment = {
        "path": path,
        "code": "fn example() { let value = 9; }",
        "start_line": 99999,
        "end_line": 99999,
    }
    text = prose.compact_document(entities["ANGER"], [segment])["text"]
    assert f"实现（v0.111.0）：\n{short}\n```rust\n{segment['code']}\n```" in text
    assert "third_party" not in text and "99999" not in text and "###" not in text


@pytest.mark.parametrize(
    "identifier,key,question,answer_text,value",
    [
        (
            "MEMENTO_MORI",
            "base.extra_damage",
            "未升级的铭记死亡，本回合每丢弃一张牌会多造成多少伤害？",
            "每丢弃一张牌多造成4点伤害。",
            4,
        ),
        (
            "MEMENTO_MORI",
            "upgraded.extra_damage",
            "升级后的铭记死亡，本回合每丢弃一张牌会多造成多少伤害？",
            "每丢弃一张牌多造成5点伤害。",
            5,
        ),
        (
            "PRECISE_CUT",
            "base.extra_damage",
            "精确切击每多一张其他手牌，伤害会降低多少？",
            "每张其他手牌使伤害降低2点。",
            2,
        ),
    ],
)
def test_extra_damage_points_use_natural_mechanic_phrasing(
    entities, identifier, key, question, answer_text, value
):
    point = next(
        point
        for point in prose.single_points(entities[identifier])
        if point["key"] == key
    )
    assert point["question"] == question
    assert point["answer_text"] == answer_text
    assert point["answer"] == value and point["sources"]


def test_monster_move_questions_remove_extra_possessive_without_changing_hp(entities):
    points = {point["key"]: point for point in prose.single_points(entities["NIBBIT"])}
    assert (
        points["move.BUTT.damage_per_hit"]["question"]
        == "小啃兽“顶撞”的每段基础伤害随进阶怎么变？"
    )
    assert points["hp"]["question"] == "小啃兽的初始生命随进阶怎样变化？"
    constant = next(
        point
        for point in prose.single_points(entities["AEONGLASS"])
        if point["key"] == "move.EBB_MOVE.block_gain"
    )
    assert constant["question"] == "永世沙漏“消退”的格挡增量是多少？"


def test_unknown_names_and_incomplete_series_fail_instead_of_leaking_enum(entities):
    entity = deepcopy(entities["ANGER"])
    entity["rarity"] = "UNKNOWN_RARITY"
    with pytest.raises(ValueError, match="缺少中文分类"):
        prose.introduction(entity)
    monster = deepcopy(entities["AEONGLASS"])
    monster["facts"] = [fact for fact in monster["facts"] if fact["ascension"] != 3]
    with pytest.raises(ValueError, match="必须覆盖进阶0—10"):
        prose.monster_series(monster)
