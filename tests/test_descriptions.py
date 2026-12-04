"""实体描述：实时值、诚实降级、改名歧义和中英文共用数值路径。"""

import copy
import json
import re
from pathlib import Path

import pytest
import sts2_rs

from sim.descriptions import Descriptions, _database
from sim.env import SpireEnv
from sim.render_audit import capture_fallbacks

DB = Path(__file__).resolve().parent.parent / "gamedb" / "v0.111.0"


@pytest.fixture
def fallbacks():
    with capture_fallbacks() as records:
        yield records


def assert_clean(text):
    assert not re.search(r"未核验|未校验|未解析|尚未|unverified|unresolved|text_status=", text, re.IGNORECASE), text


def recorded(records, category, entity="", detail=""):
    return any(row["category"] == category and (not entity or row["entity"] == entity)
               and detail in row["detail"] for row in records)


def rows(kind):
    return json.loads((DB / f"{kind}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_name_id_normalization_and_prefixes(lang):
    text = Descriptions(lang)
    assert text.name("cards", "CARD.Bash") == text.name("cards", "BASH")
    assert text.name("relics", "RELIC.BurningBlood") == text.name("relics", "BURNING_BLOOD")
    assert text.name("monsters", "FuzzyWurmCrawler") == text.name("monsters", "FUZZY_WURM_CRAWLER")
    assert text.name("powers", "StrengthPower") == text.name("powers", "STRENGTH")
    assert text.name("events", "EVENT.AbyssalBaths") == ("深渊浴场" if lang == "zhs" else "Abyssal Baths")
    assert text.name("encounters", "AeonglassBoss") == text.name("monsters", "Aeonglass")
    assert text.name("cards", "DOES_NOT_EXIST") == "DOES_NOT_EXIST"


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_all_real_engine_card_suffix_aliases_and_renaming(lang):
    d = Descriptions(lang)
    aliases = [id for id, _, _ in sts2_rs.card_kinds() if id.endswith("_CARD")]
    assert "COLOSSUS_CARD" in aliases and "INFERNO_CARD" in aliases
    for id in aliases:
        canonical = id[:-5]
        assert canonical in d._db["cards"], id
        assert d.name("cards", id) == d.name("cards", canonical), id
        assert d.card({"id": id}) == d.card({"id": canonical}), id
        assert d.card({"id": id, "upgraded": True}) == d.card({"id": canonical, "upgraded": True}), id
        renamed = Descriptions(lang, names={"CARD." + id: "别名甲"})
        assert renamed.name("cards", canonical) == renamed.name("cards", id) == "别名甲"
        assert renamed.card({"id": canonical}).startswith("别名甲；")
        assert "别名甲" in renamed.prose(d.name("cards", canonical))
    named_canonical = Descriptions(lang, names={"COLOSSUS": "别名乙"})
    assert named_canonical.name("cards", "CARD.ColossusCard") == "别名乙"
    assert named_canonical.card({"id": "COLOSSUS_CARD"}).startswith("别名乙；")


def test_card_suffix_only_removed_after_database_match(fallbacks):
    d = Descriptions()
    for id in ("PAIN", "PARASITE", "SCARE", "SLOTH_STATUS", "UNKNOWN_CARD"):
        assert d.name("cards", id) == id
        assert "效果未知" in d.card({"id": id})
        assert recorded(fallbacks, "missing_entity", f"cards:{id}")
    d._db = copy.deepcopy(d._db)
    d._db["cards"]["BASH_CARD"] = {**d._db["cards"]["BASH"], "name": {"zhs": "原ID优先", "eng": "Exact ID first"}}
    assert d.name("cards", "BASH_CARD") == "原ID优先"
    assert d.name("cards", "BASH") == "痛击"


def test_invalid_language_and_kind():
    with pytest.raises(ValueError):
        Descriptions("zh")
    with pytest.raises(ValueError):
        Descriptions().name("future", "BASH")
    with pytest.raises(ValueError):
        Descriptions().entity("events", "ABYSSAL_BATHS")


def test_shared_cache_is_not_modified():
    a, b = Descriptions(), Descriptions("eng")
    assert a._db is b._db is _database()
    before = copy.deepcopy(a._db["cards"]["BASH"])
    a.card({"id": "BASH", "upgraded": True, "base_damage": 100}, in_combat=True, damage={0: 123})
    assert a._db["cards"]["BASH"] == before


def test_card_minimal_choice_data_and_upgrade():
    text = Descriptions().card({"id": "BASH", "upgraded": True})
    assert text.startswith("痛击+；攻击")
    assert "牌面费用2" in text
    assert "造成10点伤害" in text and "3层易伤" in text
    assert "\n" not in text
    assert "牌面费用0" in Descriptions().card({"id": "BODY_SLAM", "upgraded": True})


def test_current_cost_keywords_stars_and_replay():
    d = Descriptions()
    text = d.card({"id": "CLOAK_OF_STARS", "cost_override": 0, "flags": ["innate", "ethereal", "retain_turn"],
                   "combat_vars": {"star_cost_free_this_turn": 1}, "base_replay_count": 2}, in_combat=True, block=9)
    assert "当前费用0" in text and "星星费用0" in text
    assert all(word in text for word in ("固有", "虚无", "本回合保留", "额外重放次数2"))
    assert "星星费用1" in d.card({"id": "CLOAK_OF_STARS"})
    assert "当前费用X" in d.card({"id": "WHIRLWIND", "cost_override": 3}, in_combat=True, damage={0: 5})


def test_no_double_modifiers_and_per_hit_per_target():
    text = Descriptions().card({"id": "POMMEL_STRIKE", "cost_override": 1, "base_damage": 9},
                               in_combat=True, damage={0: 15, 3: 22})
    assert "0→15" in text and "3→22" in text
    assert "各目标每击伤害" in text and "总伤" not in text
    assert "基础效果（伤害非最终值）" in text
    assert "抽1张牌" in text
    assert "基础伤害9（非最终预览）" not in text
    block = Descriptions().card({"id": "DEFEND_IRONCLAD", "base_block": 5, "cost_override": 1},
                                in_combat=True, block=12)
    assert "获得12点格挡" in block
    assert "当前格挡12（已含增益）" not in block
    assert block.count("12") == 1 and "基础格挡" not in block
    assert "获得17" not in block


def test_zero_previews_are_real_values():
    d = Descriptions()
    assert "造成0点伤害" in d.card({"id": "STRIKE_IRONCLAD"}, in_combat=True, damage={0: 0})
    assert "获得0点格挡" in d.card({"id": "DEFEND_IRONCLAD"}, in_combat=True, block=0)


def test_missing_preview_never_claims_base_is_final(fallbacks):
    d = Descriptions()
    text = d.card({"id": "BASH", "base_damage": 8, "cost_override": 2}, in_combat=True)
    assert_clean(text)
    assert recorded(fallbacks, "static_description", "cards:BASH", "Damage")
    assert "基础效果：造成8点伤害" in text
    assert "基础伤害8（非最终预览）" in text
    text = d.card({"id": "DEFEND_IRONCLAD", "base_block": 5}, in_combat=True)
    assert_clean(text)
    assert "基础效果：获得5点格挡" in text
    assert recorded(fallbacks, "static_description", "cards:DEFEND_IRONCLAD", "Block")
    assert recorded(fallbacks, "card_cost", "cards:DEFEND_IRONCLAD")


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_calculated_damage_ignores_base_damage_preview(lang, fallbacks):
    d = Descriptions(lang)
    text = d.card({"id": "ASHEN_STRIKE", "base_damage": 6, "calculated_value": 29, "cost_override": 1},
                  in_combat=True, damage={0: 9, 1: 13})
    assert "29" in text and "0→9" not in text and "1→13" not in text
    assert "造成29点伤害" in text if lang == "zhs" else "Deal 29 damage" in text
    assert "未悬停目标" in text if lang == "zhs" else "Untargeted face value" in text
    missing = d.card({"id": "ASHEN_STRIKE", "base_damage": 6}, in_combat=True, damage={0: 9})
    assert_clean(missing)
    assert "CalculatedDamage" not in missing
    assert recorded(fallbacks, "static_description", "cards:ASHEN_STRIKE", "CalculatedDamage")
    assert "基础效果" in missing if lang == "zhs" else "Base effect" in missing
    assert "0→9" not in missing


def test_calculated_block_and_hits_are_not_zero_filled(fallbacks):
    d = Descriptions()
    assert "获得38点格挡" in d.card({"id": "EXPECT_A_FIGHT", "calculated_value": 38}, in_combat=True)
    missing = d.card({"id": "EXPECT_A_FIGHT"}, in_combat=True)
    assert_clean(missing)
    assert "CalculatedBlock" not in missing and "基础效果" in missing
    assert recorded(fallbacks, "static_description", "cards:EXPECT_A_FIGHT", "CalculatedBlock")
    barrage = d.card({"id": "BARRAGE", "calculated_value": 3}, in_combat=True, damage={0: 8})
    assert "3次" in barrage and "造成8点伤害" in barrage
    missing = d.card({"id": "BARRAGE"}, in_combat=True, damage={0: 8})
    assert_clean(missing)
    assert "CalculatedHits" not in missing and "0次" not in missing
    assert recorded(fallbacks, "static_description", "cards:BARRAGE", "CalculatedHits")
    zero = d.card({"id": "BARRAGE", "calculated_value": 0}, in_combat=True, damage={0: 8})
    assert "0次" in zero


def test_unknown_variables_do_not_leak_internal_state(fallbacks):
    card = {"id": "STRIKE_IRONCLAD", "combat_vars": {"generic": 987654321, "secret_future_cards": 123456789,
                                                       "ethereal_this_combat": 1}}
    text = Descriptions().card(card, in_combat=True, damage={0: 8})
    assert "虚无" in text
    assert_clean(text)
    assert recorded(fallbacks, "card_instance", "cards:STRIKE_IRONCLAD")
    assert "987654321" not in json.dumps(fallbacks)
    assert all(word not in text for word in ("generic", "secret_future_cards", "987654321", "123456789"))


def test_unknown_template_variable_explicitly_marked(fallbacks):
    # 不修改缓存。用实例私有副本模拟未来版本增加了未知变量。
    d = Descriptions()
    d._db = copy.deepcopy(d._db)
    d._db["cards"]["BASH"]["template"]["zhs"] += "{UnknownFutureValue}"
    text = d.card({"id": "BASH"}, in_combat=True, damage={0: 11})
    assert_clean(text)
    assert "UnknownFutureValue" not in text and "基础效果" in text
    assert recorded(fallbacks, "static_description", "cards:BASH", "UnknownFutureValue")
    assert "0→11" in text


def test_enchantment_affliction_not_discarded_or_falsely_verified(fallbacks):
    text = Descriptions().card({"id": "BASH", "enchantment": "ENCHANTMENT.Sharp", "enchantment_amount": 3,
                                "affliction": "Bound", "affliction_stacks": 1, "affliction_applied_exhaust": True})
    assert "附魔：" in text and "×3" in text
    assert "侵蚀：魂缚×1" in text and "侵蚀已赋予消耗" in text
    assert_clean(text)
    assert recorded(fallbacks, "static_description", "enchantments:SHARP")
    assert recorded(fallbacks, "static_description", "afflictions:BOUND")


@pytest.mark.parametrize("id,label,word", [("STRENGTH", "力量", "攻击"), ("DEXTERITY", "敏捷", "格挡")])
def test_signed_strength_dexterity(id, label, word):
    d = Descriptions()
    positive = d.entity("powers", {"id": id, "amount": 4})
    negative = d.entity("powers", {"id": id, "amount": -4})
    assert positive.startswith(f"{label}×4") and "增加" in positive and "4点" in positive
    assert negative.startswith(f"{label}×-4") and "减少" in negative and "4点" in negative
    assert "值-4" not in negative
    assert word in positive and "未解析" not in positive
    assert "by 4" in Descriptions("eng").entity("powers", {"id": id, "amount": -4})


def test_common_powers_templates():
    d = Descriptions()
    weak = d.entity("powers", {"id": "WEAK", "amount": 2})
    vulnerable = d.entity("powers", {"id": "VULNERABLE", "amount": 3})
    poison = d.entity("powers", {"id": "POISON", "amount": 7}, owner="敌人", on_player=False)
    assert "2回合" in weak and "25%" in weak
    assert "3回合" in vulnerable and "50%" in vulnerable and "未解析" not in vulnerable
    assert "其回合" in poison and "7点生命" in poison and "减少1" in poison
    assert "你的回合" in d.entity("powers", {"id": "POISON", "stacks": 7}, on_player=True)


def test_status_and_missing_power_variable_not_silently_accepted(fallbacks):
    d = Descriptions()
    for row in rows("powers"):
        text = d.entity("powers", {"id": row["id"], "amount": 3})
        assert_clean(text)
        assert d._db["powers"][row["id"]]["text_status"] == row["text_status"]
    slow = d.entity("powers", {"id": "SLOW", "amount": 3})
    assert_clean(slow)
    assert "SlowAmount" not in slow
    assert recorded(fallbacks, "static_description", "powers:SLOW", "SlowAmount")
    assert_clean(d.entity("powers", "STRENGTH"))
    assert recorded(fallbacks, "static_description", "powers:STRENGTH", "Amount")


def test_regular_relics_potions(fallbacks):
    d = Descriptions()
    assert d.entity("relics", {"id": "BURNING_BLOOD"}) == "燃烧之血；在战斗结束时，回复6点生命。"
    assert d.entity("potions", "FIRE_POTION") == "火焰药水；造成20点伤害。"
    monster = d.entity("monsters", {"kind": "FuzzyWurmCrawler"})
    assert_clean(monster)
    assert "招式：" in monster
    assert "效果未知" in d.entity("powers", {"id": "UNKNOWN", "amount": 42})
    assert recorded(fallbacks, "missing_entity", "powers:UNKNOWN")


def test_rename_titles_effects_and_prose_without_cascades():
    d = Descriptions(names={"BASH": "实验甲", "STRENGTH": "实验乙", "POISON": "实验丙"})
    assert d.name("cards", "BASH") == "实验甲"
    assert "实验乙" in d.card({"id": "EXPECT_A_FIGHT"})
    assert "力量" not in d.card({"id": "EXPECT_A_FIGHT"})
    assert "实验丙" in d.entity("powers", {"id": "POISON", "amount": 3})
    assert "中毒" not in d.entity("powers", {"id": "POISON", "amount": 3})
    assert d.prose("[gold]力量[/gold]\n\t中毒") == "实验乙 实验丙"
    assert d.clean("力量") == d.prose("力量")
    english = Descriptions("eng", names={"STRENGTH": "Weak", "WEAK": "X"})
    assert english.prose("Strength. Weak. Strengthened.") == "Weak. X. Strengthened."


def test_ambiguous_basic_names_never_arbitrarily_choose_one_id():
    d = Descriptions(names={"STRIKE_IRONCLAD": "甲打", "STRIKE_SILENT": "乙打"})
    assert d.name("cards", "STRIKE_IRONCLAD") == "甲打"
    assert d.name("cards", "STRIKE_SILENT") == "乙打"
    text = d.prose("获得一张打击。")
    assert "名称歧义" in text
    assert "STRIKE_IRONCLAD=甲打" in text and "STRIKE_SILENT=乙打" in text
    assert "STRIKE_DEFECT=打击" in text
    # 长实体名要整体匹配，不能把其中的“打击”擅自改成基本牌。
    assert d.prose("完美打击") == "完美打击"
    assert d.card({"id": "STRIKE_IRONCLAD"}).startswith("甲打；")


def test_long_text_not_truncated_and_input_not_mutated():
    d = Descriptions()
    assert len(d.prose("长" * 10000)) == 10000
    card = {"id": "BASH", "combat_vars": {"ethereal_this_combat": 1}, "flags": ["innate"]}
    before = copy.deepcopy(card)
    d.card(card, in_combat=True, damage={0: 9})
    assert card == before


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_entire_database_renders_single_line_without_exceptions(lang):
    d = Descriptions(lang)
    for row in rows("cards"):
        for upgraded in (False, True):
            for in_combat in (False, True):
                text = d.card({"id": row["id"], "upgraded": upgraded}, in_combat=in_combat)
                assert text and "\n" not in text and "\r" not in text, row["id"]
                assert_clean(text)
    for kind in ("powers", "relics", "potions", "monsters"):
        for row in rows(kind):
            text = d.entity(kind, {"id": row["id"], "amount": 3}, owner="测试者", on_player=False)
            assert text and "\n" not in text and "\r" not in text, row["id"]
            assert_clean(text)


def test_reliable_previews_are_compact_but_keep_uncertainty(fallbacks):
    d = Descriptions()
    for damage in ({0: 13}, {0: 13, 1: 13}):
        text = d.card({"id": "STRIKE_IRONCLAD", "base_damage": 6, "cost_override": 1}, in_combat=True, damage=damage)
        assert text.count("13") == 1
        assert "各目标" not in text and "基础伤害" not in text
    text = d.card({"id": "STRIKE_IRONCLAD", "base_damage": 6, "cost_override": 1}, in_combat=True, damage={0: 13, 2: 19})
    assert "基础效果（伤害非最终值）：造成6点伤害" in text
    assert "0→13" in text and "2→19" in text and "每击" in text
    missing = d.card({"id": "STRIKE_IRONCLAD", "base_damage": 6}, in_combat=True)
    assert_clean(missing)
    assert "基础效果" in missing
    assert recorded(fallbacks, "static_description", "cards:STRIKE_IRONCLAD", "Damage")


def test_upgraded_keywords_and_random_card_reference(fallbacks):
    d = Descriptions()
    assert "关键词：固有" in d.card({"id": "AFTERIMAGE", "upgraded": True})
    royal = d.card({"id": "ROYAL_GAMBLE", "upgraded": True})
    assert "消耗、保留" in royal and "获得9★" in royal and "获得91★" not in royal
    assert "关键词：虚无" not in d.card({"id": "APPARITION", "upgraded": True})
    assert "关键词：消耗" not in d.card({"id": "HOLOGRAM", "upgraded": True})
    random = d.card({"id": "MAD_SCIENCE"})
    assert_clean(random)
    assert "基础效果" in random
    assert recorded(fallbacks, "static_description", "cards:MAD_SCIENCE")


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("type", ["Lightning", "Frost", "Dark", "Glass", "Plasma"])
def test_orbs_use_wire_values_in_full_effects_without_adding_focus(lang, type):
    d = Descriptions(lang)
    assert d.name("orbs", type) == d.name("orbs", type.upper() + "_ORB")
    text = d.entity("orbs", {"type": type, "passive": 17, "evoke": 29, "focus": 10})
    assert "17" in text and "29" in text
    assert "27" not in text and "39" not in text
    assert "{" not in text and "[gold]" not in text and "\n" not in text
    assert "被动" in text if lang == "zhs" else "Passive" in text
    assert "激发" in text if lang == "zhs" else "Evoke" in text
    if type == "Dark":
        assert "生命值最少" in text if lang == "zhs" else "lowest HP" in text
    if type == "Glass":
        assert "减少1" in text if lang == "zhs" else "reduce this orb's value by 1" in text
    if type == "Plasma":
        assert "不受集中影响" in text if lang == "zhs" else "unaffected by Focus" in text


def test_orb_missing_values_marked_no_zero_fabrication_and_rename(fallbacks):
    d = Descriptions(names={"LIGHTNING_ORB": "甲球", "SHARP": "甲附魔"})
    assert d.name("orbs", "Lightning") == "甲球"
    assert d.name("enchantments", "ENCHANTMENT.Sharp") == "甲附魔"
    assert d.entity("orbs", {"type": "Lightning", "passive": 7, "evoke": 12}).startswith("甲球；")
    missing = d.entity("orbs", {"type": "Lightning", "passive": 17})
    assert_clean(missing)
    assert "Evoke" not in missing and "基础效果" in missing and "可见被动17" in missing
    assert recorded(fallbacks, "static_description", "orbs:LIGHTNING_ORB", "Evoke")
    assert "可见激发0" not in missing
    unknown = d.entity("orbs", {"type": "NewOrb", "passive": 8, "evoke": 11})
    assert "效果未知" in unknown
    assert recorded(fallbacks, "missing_entity", "orbs:NEW_ORB")


def test_orb_icu_template_detection():
    d = Descriptions()
    d._db = copy.deepcopy(d._db)
    d._db["orbs"]["FROST_ORB"]["zhs"]["description_raw"] = "{Passive, plural, =1 {被动一次} other {被动{Passive}次}}，激发{Evoke}。"
    text = d.entity("orbs", {"type": "Frost", "passive": 3, "evoke": 7})
    assert "被动3次，激发7" in text and "{" not in text


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_wire_power_name_takes_priority_and_keeps_display_value(lang):
    d = Descriptions(lang)
    strength = d.entity("powers", {"name": "STRENGTH", "id": "WRONG_LEGACY_ID", "amount": 4,
                                    "display_amount": 4, "counter": 987654321})
    assert strength.startswith("力量×4" if lang == "zhs" else "Strength×4")
    assert "数据库缺少" not in strength and "987654321" not in strength
    assert "显示数值" not in strength and "display value" not in strength
    orbit = d.entity("powers", {"name": "ORBIT", "amount": 1, "display_amount": 2, "counter": 987654321})
    assert "×1" in orbit
    assert_clean(orbit)
    assert "显示数值2" in orbit if lang == "zhs" else "display value 2" in orbit
    assert "987654321" not in orbit
    slow = d.entity("powers", {"name": "SLOW", "amount": 1, "display_amount": 0, "counter": 987654321})
    assert "显示数值0" in slow if lang == "zhs" else "display value 0" in slow
    assert "987654321" not in slow


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_only_verified_visible_relic_counters_are_shown(lang, fallbacks):
    d = Descriptions(lang)
    for id in ("PEN_NIB", "HAPPY_FLOWER"):
        text = d.entity("relics", {"id": id, "counter": 2})
        assert "计数2" in text if lang == "zhs" else "counter 2" in text
        zero = d.entity("relics", {"id": id, "counter": 0})
        assert "计数0" in zero if lang == "zhs" else "counter 0" in zero
        missing = d.entity("relics", {"id": id})
        assert_clean(missing)
        assert recorded(fallbacks, "relic_state", f"relics:{id}", "missing")
        assert "计数0" not in missing and "counter 0" not in missing
    for id in ("VAMBRACE", "RUINED_HELMET", "PERMAFROST", "BURNING_BLOOD", "INK_BOTTLE"):
        # 包括已知 latch、未确认状态和不在同版本数据库中的遗物。
        text = d.entity("relics", {"id": id, "counter": 987654321})
        assert "987654321" not in text
        assert_clean(text)
        assert recorded(fallbacks, "relic_state", f"relics:{id}")


def test_real_engine_wire_powers_and_relic_state_round_trip(fallbacks):
    env = SpireEnv().reset(0, neow_start=False)
    env.step(env.legal_actions()[0])
    raw = sts2_rs.state_to_dict(env.combat_state())
    raw["player"]["powers"] = [
        {"name": "STRENGTH", "amount": 4, "display_amount": 4, "counter": 0},
        {"name": "ORBIT", "amount": 1, "display_amount": 2, "counter": 2},
    ]
    raw["encounter"][0]["powers"] = [{"name": "POISON", "amount": 7, "display_amount": 7, "counter": 0}]
    raw["player"]["relics"] += [{"id": "PEN_NIB", "counter": 9}, {"id": "HAPPY_FLOWER", "counter": 2},
                                {"id": "VAMBRACE", "counter": 1}]
    cs = sts2_rs.state_from_dict(raw)
    wire = sts2_rs.state_to_dict(cs)
    d = Descriptions()
    before = copy.deepcopy(wire)
    strength, orbit = [d.entity("powers", item) for item in wire["player"]["powers"]]
    assert "力量×4" in strength and "增加攻击牌造成的伤害值4点" in strength
    assert "环绕轨道×1（显示数值2）" in orbit
    poison = d.entity("powers", wire["encounter"][0]["powers"][0], on_player=False)
    assert "中毒×7" in poison and "其回合开始时失去7点生命" in poison
    texts = {item["id"]: d.entity("relics", item) for item in wire["player"]["relics"]}
    assert "计数9" in texts["PEN_NIB"] and "计数2" in texts["HAPPY_FLOWER"]
    assert_clean(texts["VAMBRACE"])
    assert "计数1" not in texts["VAMBRACE"]
    assert recorded(fallbacks, "relic_state", "relics:VAMBRACE")
    assert sts2_rs.state_to_dict(cs) == before


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_real_defect_wire_orbs_use_type_not_localization_title(lang):
    env = SpireEnv().reset(0, character="Defect", neow_start=False)
    env.step(env.legal_actions()[0])
    raw = sts2_rs.state_to_dict(env.combat_state())
    assert raw["player"]["orbs"]
    orb = raw["player"]["orbs"][0]
    assert orb["type"] == "Lightning" and orb["name"] == "LIGHTNING_ORB.title"
    d = Descriptions(lang, names={"LIGHTNING_ORB": "测试球"})
    text = d.entity("orbs", orb)
    assert text.startswith("测试球；") and "TITLE" not in text
    assert "数据库缺少" not in text and "absent from database" not in text
    assert "3" in text and "8" in text
    raw["player"]["powers"] = [{"name": "FOCUS", "amount": 4, "display_amount": 4, "counter": 0}]
    cs = sts2_rs.state_from_dict(raw)
    wire = sts2_rs.state_to_dict(cs)
    before = copy.deepcopy(wire)
    focused_orb = wire["player"]["orbs"][0]
    assert focused_orb["passive"] == 7 and focused_orb["evoke"] == 12
    text = d.entity("orbs", focused_orb)
    assert "7" in text and "12" in text and "11" not in text and "16" not in text
    assert "随机敌人" in text if lang == "zhs" else "random enemy" in text
    assert sts2_rs.state_to_dict(cs) == before


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_real_wire_wax_melted_relics_never_claim_active_original_effect(lang):
    env = SpireEnv().reset(0, character="Defect", neow_start=False)
    env.step(env.legal_actions()[0])
    raw = sts2_rs.state_to_dict(env.combat_state())
    raw["player"]["relics"] += [
        {"id": "BURNING_BLOOD", "is_wax": True, "is_melted": True},
        {"id": "PEN_NIB", "counter": 9, "is_wax": True},
        {"id": "HAPPY_FLOWER", "counter": 2, "is_wax": False, "is_melted": False},
    ]
    cs = sts2_rs.state_from_dict(raw)
    wire = sts2_rs.state_to_dict(cs)
    before = copy.deepcopy(wire)
    by_id = {item["id"]: item for item in wire["player"]["relics"]}
    assert by_id["BURNING_BLOOD"]["is_wax"] is True and by_id["BURNING_BLOOD"]["is_melted"] is True
    assert "is_wax" not in by_id["CRACKED_CORE"] and "is_melted" not in by_id["CRACKED_CORE"]
    d = Descriptions(lang)
    melted = d.entity("relics", by_id["BURNING_BLOOD"])
    assert "蜡制" in melted and "已熔化" in melted if lang == "zhs" else "Wax" in melted and "Melted" in melted
    assert "原效果不生效；静态参考" in melted if lang == "zhs" else "Original effect inactive; static reference" in melted
    wax = d.entity("relics", by_id["PEN_NIB"])
    assert "蜡制" in wax if lang == "zhs" else "Wax" in wax
    assert "已熔化" not in wax and "Melted" not in wax and "静态参考" not in wax and "inactive" not in wax
    for id in ("CRACKED_CORE", "HAPPY_FLOWER"):
        normal = d.entity("relics", by_id[id])
        assert "蜡制" not in normal and "已熔化" not in normal and "Wax" not in normal and "Melted" not in normal
    no_wax_inference = d.entity("relics", {"id": "BURNING_BLOOD", "is_melted": True})
    assert "蜡制" not in no_wax_inference and "Wax" not in no_wax_inference
    assert "不生效" in no_wax_inference if lang == "zhs" else "inactive" in no_wax_inference
    assert sts2_rs.state_to_dict(cs) == before


def test_card_data_metadata_cost_previews_and_pure_description(fallbacks):
    d = Descriptions()
    data = d.card_data({"id": "BASH", "upgraded": True, "cost_override": 1, "uid": 987654321,
                        "stable_idx": 987654321}, in_combat=True, damage={0: 13, 2: 21})
    assert data["name"] == "痛击" and data["upgraded"] is True
    assert data["type"] == "攻击" and data["rarity"] == "基础"
    assert data["cost"] == 1 and data["cost_kind"] == "current"
    assert data["per_target_damage"] == [{"target": 0, "damage": 13}, {"target": 2, "damage": 21}]
    assert "基础效果" in data["description"] and "痛击" not in data["description"]
    assert "当前费用" not in data["description"] and "各目标每击伤害" not in data["description"]
    assert "987654321" not in json.dumps(data)
    assert d.card_data({"id": "BODY_SLAM", "upgraded": True})["cost"] == 0
    assert d.card_data({"id": "BODY_SLAM"})["cost_kind"] == "printed"
    assert d.card_data({"id": "WHIRLWIND"})["cost"] == "X"
    unverified = d.card_data({"id": "BASH"}, in_combat=True)
    assert unverified["cost_kind"] == "unverified"  # 观察层消费后移除的内部枚举。
    assert_clean(unverified["description"])
    assert "Damage" not in unverified["description"] and "基础效果" in unverified["description"]
    assert recorded(fallbacks, "card_cost", "cards:BASH")
    assert recorded(fallbacks, "static_description", "cards:BASH", "Damage")
    block = d.card_data({"id": "DEFEND_IRONCLAD"}, in_combat=True, block=12)
    assert block["block"] == 12 and "获得12点格挡" in block["description"]
    assert "star_cost" not in data
    assert d.card_data({"id": "CLOAK_OF_STARS"})["star_cost"] == 1


def test_card_data_calculated_damage_never_exports_base_preview_as_final():
    d = Descriptions()
    data = d.card_data({"id": "ASHEN_STRIKE", "calculated_value": 29, "base_damage": 6},
                       in_combat=True, damage={0: 9, 1: 13})
    assert data["per_target_damage"] == [] and "29" in data["description"]
    assert "未悬停目标" in data["description"]
    assert d.card_data({"id": "EXPECT_A_FIGHT", "calculated_value": 38}, in_combat=True, block=5)["block"] == 38


def test_data_apis_do_not_parse_formatted_text(monkeypatch):
    d = Descriptions()
    def forbidden(*args, **kwargs):
        raise AssertionError("结构化接口不得调用文本接口后拆字符串")
    monkeypatch.setattr(d, "card", forbidden)
    monkeypatch.setattr(d, "entity", forbidden)
    assert d.card_data({"id": "BASH"})["name"] == "痛击"
    assert d.entity_data("powers", {"name": "STRENGTH", "amount": 4, "display_amount": 4})["amount"] == 4


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("id", ["STRENGTH", "DEXTERITY", "FOCUS"])
def test_power_data_negative_stats_are_debuffs_and_keep_visible_amounts(lang, id):
    d = Descriptions(lang)
    negative = d.entity_data("powers", {"name": id, "amount": -3, "display_amount": -3, "counter": 987654321,
                                         "source": "SECRET_SOURCE", "uid": 987654321})
    assert negative["type"] == ("减益" if lang == "zhs" else "Debuff")
    assert negative["category"] == "debuff" and negative["amount"] == -3 and negative["display_amount"] == -3
    assert "-3点" not in negative["description"]
    assert "987654321" not in json.dumps(negative) and "SECRET_SOURCE" not in json.dumps(negative)
    positive = d.entity_data("powers", {"name": id, "amount": 3, "display_amount": 3})
    assert positive["category"] == "buff" and positive["type"] == ("增益" if lang == "zhs" else "Buff")
    orbit = d.entity_data("powers", {"name": "ORBIT", "amount": 1, "display_amount": 2, "counter": 987654321})
    assert orbit["amount"] == 1 and orbit["display_amount"] == 2
    assert_clean(orbit["description"])


def test_data_unknown_entities_keep_explicit_numbers_but_no_raw_ids(fallbacks):
    d = Descriptions()
    unknown = d.entity_data("powers", {"name": "SECRET_UNKNOWN_POWER", "amount": 4, "display_amount": 7,
                                        "counter": 987654321, "uid": 987654321})
    assert unknown["category"] == "other" and unknown["amount"] == 4 and unknown["display_amount"] == 7
    assert unknown["description"] == "效果未知"
    assert recorded(fallbacks, "missing_entity", "powers:SECRET_UNKNOWN")
    assert "SECRET_UNKNOWN_POWER" not in json.dumps(unknown) and "987654321" not in json.dumps(unknown)
    card = d.card_data({"id": "SECRET_UNKNOWN_CARD", "cost_override": 3, "upgraded": True})
    assert card["cost"] == 3 and card["cost_kind"] == "current" and card["upgraded"] is True
    assert "SECRET_UNKNOWN_CARD" not in json.dumps(card)
    assert card["rarity"] == "未知" and card["type"] == "未知"
    assert recorded(fallbacks, "missing_entity", "cards:SECRET_UNKNOWN_CARD")


def test_entity_data_relic_rarity_flags_and_safe_counts(fallbacks):
    d = Descriptions()
    nib = d.entity_data("relics", {"id": "PEN_NIB", "counter": 9, "is_wax": True, "is_melted": True})
    assert nib["rarity"] == "罕见遗物" and nib["visible_count"] == 9
    assert nib["is_wax"] is True and nib["is_melted"] is True
    assert "原效果不生效；静态参考" in nib["description"]
    unknown_counter = d.entity_data("relics", {"id": "VAMBRACE", "counter": 987654321})
    assert "visible_count" not in unknown_counter and "987654321" not in json.dumps(unknown_counter)
    assert_clean(unknown_counter["description"])
    assert recorded(fallbacks, "relic_state", "relics:VAMBRACE")
    blood = d.entity_data("relics", "BURNING_BLOOD")
    assert "is_wax" not in blood and "is_melted" not in blood
    assert d.entity_data("potions", "FIRE_POTION")["rarity"] == "普通"


def test_data_renaming_ambiguity_contains_no_entity_ids_or_internal_flags(fallbacks):
    d = Descriptions(names={"STRIKE_IRONCLAD": "甲打", "STRIKE_SILENT": "乙打", "COLOSSUS_CARD": "丙牌"})
    assert d.card_data({"id": "COLOSSUS"})["name"] == "丙牌"
    card = d.card_data({"id": "BASH", "enchantment": "SECRET_ENCHANTMENT", "flags": ["SECRET_INTERNAL_FLAG"]})
    blob = json.dumps(card, ensure_ascii=False)
    assert "SECRET_ENCHANTMENT" not in blob and "SECRET_INTERNAL_FLAG" not in blob
    assert_clean(card["description"])
    assert recorded(fallbacks, "card_keywords", "cards:BASH")
    assert recorded(fallbacks, "static_description", "enchantments:SECRET_ENCHANTMENT")
    # 含基本牌名称的真实模板，改名后不能把歧义候选实体 ID 输出到 JSON。
    d._db = copy.deepcopy(d._db)
    d._db["cards"]["BASH"]["template"]["zhs"] = "获得一张打击。"
    effect = d.card_data({"id": "BASH"})["description"]
    assert "甲打" in effect and "乙打" in effect and "名称歧义" in effect
    assert "STRIKE_IRONCLAD" not in effect and "STRIKE_SILENT" not in effect


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_data_real_engine_wire_and_all_database_values_are_json_native(lang):
    d = Descriptions(lang)
    card_keys = {"name", "type", "rarity", "upgraded", "cost", "cost_kind", "star_cost", "description",
                 "per_target_damage", "block", "keywords"}
    entity_keys = {"name", "rarity", "type", "description", "category", "amount", "display_amount",
                   "visible_count", "is_wax", "is_melted", "passive", "evoke"}
    def check(data, keys):
        assert data.keys() <= keys
        assert json.loads(json.dumps(data, ensure_ascii=False, allow_nan=False)) == data
        # cost_kind 是观察层移除的内部枚举，其余所有公开字段均无开发信息。
        assert_clean(json.dumps({key: value for key, value in data.items() if key != "cost_kind"}, ensure_ascii=False))
    for row in rows("cards"):
        check(d.card_data({"id": row["id"]}, in_combat=True), card_keys)
    for kind in ("powers", "potions", "relics"):
        for row in rows(kind):
            check(d.entity_data(kind, {"name": row["id"], "id": row["id"], "amount": 3, "display_amount": 3,
                                        "counter": 987654321, "uid": 987654321}), entity_keys)
    env = SpireEnv().reset(0, character="Defect", neow_start=False)
    env.step(env.legal_actions()[0])
    cs = env.combat_state()
    wire = sts2_rs.state_to_dict(cs)
    for card, damage, block in zip(wire["deck"]["hand"], cs.card_damage_preview(), cs.card_block_preview(), strict=True):
        check(d.card_data(card, in_combat=True, damage=damage, block=block), card_keys)
    for orb in wire["player"]["orbs"]:
        rendered = d.entity_data("orbs", orb)
        assert rendered["passive"] == orb["passive"] and rendered["evoke"] == orb["evoke"]
        assert orb["name"] not in json.dumps(rendered)
        check(rendered, entity_keys)


def test_name_acts_and_renaming():
    d = Descriptions()
    assert [d.name("acts", id) for id in ("OVERGROWTH", "UNDERDOCKS", "HIVE", "GLORY")] == ["密林", "暗港", "巢穴", "荣耀"]
    assert Descriptions("eng").name("acts", "UNDERDOCKS") == "Underdocks"
    renamed = Descriptions(names={"UNDERDOCKS": "甲地图"})
    assert renamed.name("acts", "ACT.Underdocks") == "甲地图" and renamed.prose("进入暗港") == "进入甲地图"


def test_real_engine_hand_aligned_previews_and_bilingual_numbers():
    env = SpireEnv().reset(0, neow_start=False)
    env.step(env.legal_actions()[0])
    cs = env.combat_state()
    assert cs is not None
    wire = sts2_rs.state_to_dict(cs)
    damages, blocks = cs.card_damage_preview(), cs.card_block_preview()
    before = copy.deepcopy(wire)
    for card, damage, block in zip(wire["deck"]["hand"], damages, blocks, strict=True):
        zh = Descriptions().card(card, in_combat=True, damage=damage, block=block)
        en = Descriptions("eng").card(card, in_combat=True, damage=damage, block=block)
        assert re.findall(r"\d+", zh) == re.findall(r"\d+", en)
        assert "静态参考" not in zh
    assert sts2_rs.state_to_dict(cs) == before
