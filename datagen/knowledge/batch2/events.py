"""第二批事件机制样例：16个事件，全部标签由目标版本真实执行核对。

仅生成 CPU 样例；generate 无文件写入。普通中文问答交由主集成器加格式指令。
出现条件从目标版事件池和生产谓词审阅，选项数值／选牌顺序在真实引擎断言。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import sts2_rs as _engine

from datagen.knowledge.batch2.event_full import (
    build_source_entity,
    clean_prose,
    locations_for,
    pending_reason,
    render_document,
)
from datagen.knowledge.batch2.event_rules import as_records
from datagen.knowledge.batch2.event_support import (
    VERSION,
    added_cards,
    entity_sources,
    event_catalog,
    execute,
    function_source,
    internal_id,
    pool_locations,
)
from datagen.knowledge.source import CONTENT, CORE
from sim.descriptions import Descriptions
from sim.env import EXCLUDED_EVENT_IDS

engine: Any = _engine


@dataclass(frozen=True)
class Choice:
    path: tuple[str, ...]
    label: str
    effect: str
    metric: str
    delta: int = 0
    card: str = ""
    relic: str = ""
    upgrades: int = 0
    enchants: int = 0
    potion: str = ""


@dataclass(frozen=True)
class Event:
    ident: str
    act: int
    condition: str
    random_rule: str
    choices: tuple[Choice, ...]


EVENTS = (
    Event(
        "BRAIN_LEECH",
        1,
        "只在第一幕或第二幕出现，无额外资源门槛；两个选项均可用。",
        "分享知识从角色卡池随机提供5张牌，必须选1张；撕下提供3张随机无色牌，可选1张或跳过。没有其他遗物时，生成时不掷升级。",
        (
            Choice(
                ("share_knowledge",),
                "分享知识",
                "从5张随机角色牌中必须选1张加入牌组，不损失生命。",
                "deck",
                1,
            ),
            Choice(
                ("rip",),
                "撕下",
                "失去5点生命，再从3张随机无色牌中选1张；可以跳过选牌。",
                "hp",
                -5,
            ),
        ),
    ),
    Event(
        "ROOM_FULL_OF_CHEESE",
        1,
        "只在第一幕或第二幕出现，无额外资源门槛；两个选项均可用。",
        "狼吞虎咽从角色普通牌中随机提供8张，必须选2张；没有其他遗物时不掷升级。搜索的生命代价固定，没有随机范围。",
        (
            Choice(
                ("gorge",),
                "狼吞虎咽",
                "从8张随机角色普通牌中选2张加入牌组，不损失生命。",
                "deck",
                2,
            ),
            Choice(
                ("search",),
                "搜索",
                "失去14点生命，获得天选芝士。",
                "hp",
                -14,
                relic="CHOSEN_CHEESE",
            ),
        ),
    ),
    Event(
        "THE_LEGENDS_WERE_TRUE",
        1,
        "只在第一幕出现，当前生命至少10点；两个选项均可用。",
        "拿走地图没有随机性；寻找出口从角色与共享药水池随机产生1瓶药水，需有空药水栏才能保留。",
        (
            Choice(
                ("nab_map",),
                "拿走地图",
                "直接把1张藏宝图加入牌组，不经过选牌奖励。",
                "deck",
                1,
                card="SpoilsMap",
            ),
            Choice(
                ("find_exit",),
                "慢慢寻找出口",
                "失去8点生命，获得1瓶随机药水奖励。",
                "hp",
                -8,
                potion="random",
            ),
        ),
    ),
    Event(
        "TEA_MASTER",
        1,
        "只在第一幕或第二幕出现，进入事件要求至少150金币；骨茶需50金币，余烬茶需150金币，无礼之茶始终可选。",
        "三个选项的价格和遗物种类固定，没有随机范围。",
        (
            Choice(
                ("bone_tea",),
                "骨茶",
                "支付50金币，获得骨茶。",
                "gold",
                -50,
                relic="BONE_TEA",
            ),
            Choice(
                ("ember_tea",),
                "余烬茶",
                "支付150金币，获得余烬茶。",
                "gold",
                -150,
                relic="EMBER_TEA",
            ),
            Choice(
                ("discourtesy",),
                "无礼之茶",
                "不支付金币，获得无礼之茶。",
                "gold",
                0,
                relic="TEA_OF_DISCOURTESY",
            ),
        ),
    ),
    Event(
        "LOST_WISP",
        2,
        "第二幕巢穴的随机事件，无额外资源门槛；两个选项均可用。",
        "搜索获得45至75金币，含两端，进入事件时确定；索取的遗物和诅咒固定。",
        (
            Choice(
                ("claim",),
                "索取",
                "先把1张腐朽诅咒加入牌组，再获得迷失鬼火遗物。",
                "deck",
                1,
                card="Decay",
                relic="LOST_WISP",
            ),
            Choice(
                ("search",), "搜索", "获得45至75金币，不添加卡牌或失去生命。", "gold"
            ),
        ),
    ),
    Event(
        "BUGSLAYER",
        2,
        "第二幕巢穴的随机事件，无额外资源门槛；两个选项均可用。",
        "两个选项各自加入固定卡牌，没有随机选牌或随机范围。",
        (
            Choice(
                ("exterminate",),
                "杀灭",
                "直接把1张杀灭加入牌组。",
                "deck",
                1,
                card="Exterminate",
            ),
            Choice(
                ("squash",), "压扁", "直接把1张压扁加入牌组。", "deck", 1, card="Squash"
            ),
        ),
    ),
    Event(
        "BYRDONIS_NEST",
        1,
        "第一幕密林的随机事件；没有事件宠物才能出现：牌组没有多尼斯异鸟蛋，也没有提供事件宠物的遗物。两个选项均可用。",
        "生命增量和获得的蛋都固定，没有随机范围。",
        (
            Choice(
                ("eat",), "吃掉", "增加7点生命上限，同时恢复7点当前生命。", "max_hp", 7
            ),
            Choice(
                ("take",),
                "带走蛋",
                "直接把1张多尼斯异鸟蛋加入牌组。",
                "deck",
                1,
                card="ByrdonisEgg",
            ),
        ),
    ),
    Event(
        "COLOSSAL_FLOWER",
        2,
        "第二幕巢穴的随机事件，当前生命至少19点；各页面都能直接取走当前财宝或继续深入。",
        "没有随机范围。初始财宝为35金币；深入一次花费5点生命，财宝变75金币；再深入花费6点生命，财宝变135金币；最后再付7点生命获得花粉核心。",
        (
            Choice(
                ("extract",), "立刻取走财宝", "获得35金币，不损失生命。", "gold", 35
            ),
            Choice(
                ("reach_deeper", "extract"),
                "深入一次后取走财宝",
                "总共失去5点生命，获得75金币。",
                "gold",
                75,
            ),
            Choice(
                ("reach_deeper", "reach_deeper", "extract"),
                "深入两次后取走财宝",
                "总共失去11点生命，获得135金币。",
                "hp",
                -11,
            ),
            Choice(
                ("reach_deeper", "reach_deeper", "reach_deeper"),
                "继续深入取得花粉核心",
                "总共失去18点生命，获得花粉核心，不获得金币财宝。",
                "hp",
                -18,
                relic="POLLINOUS_CORE",
            ),
        ),
    ),
    Event(
        "DROWNING_BEACON",
        1,
        "第一幕暗港的随机事件，无额外资源门槛；两个选项均可用。",
        "装水固定给发光水，攀爬固定给菲涅耳透镜，没有随机范围；保留药水需要空栏位。",
        (
            Choice(
                ("bottle",),
                "把水装瓶",
                "获得1瓶发光水，不改变牌组数量。",
                "deck",
                0,
                potion="GlowwaterPotion",
            ),
            Choice(
                ("climb",),
                "攀爬",
                "失去13点生命上限，当前生命超过新上限时降至新上限；获得菲涅耳透镜。",
                "max_hp",
                -13,
                relic="FRESNEL_LENS",
            ),
        ),
    ),
    Event(
        "HUNGRY_FOR_MUSHROOMS",
        3,
        "第三幕荣耀的随机事件，无额外资源门槛；两个选项均可用。",
        "芳香蘑菇随机升级最多2张可升级牌，牌不足时只升级可升级的张数；生命变化固定。",
        (
            Choice(
                ("big",),
                "大蘑菇",
                "获得大蘑菇，获取时增加20点生命上限，同时恢复20点当前生命。",
                "max_hp",
                20,
                relic="BIG_MUSHROOM",
            ),
            Choice(
                ("fragrant",),
                "芳香蘑菇",
                "获得芳香蘑菇，获取时失去15点生命，并随机升级最多2张牌；生命代价只结算一次。",
                "hp",
                -15,
                relic="FRAGRANT_MUSHROOM",
                upgrades=2,
            ),
        ),
    ),
    Event(
        "INFESTED_AUTOMATON",
        2,
        "第二幕巢穴的随机事件，无额外资源门槛；两个选项均可用。",
        "研究从角色卡池随机生成1张能力牌；触碰核心随机生成1张基础费用为0且非变动费用的角色牌。均直接加入牌组，不提供三选一；没有其他遗物时不掷升级。",
        (
            Choice(("study",), "研究", "直接获得1张随机角色能力牌。", "deck", 1),
            Choice(
                ("touch_core",),
                "触碰核心",
                "直接获得1张随机角色零费牌，排除变动费用牌。",
                "deck",
                1,
            ),
        ),
    ),
    Event(
        "SAPPHIRE_SEED",
        1,
        "第一幕密林的随机事件，无额外资源门槛。吃掉只能升级可升级牌；种下只能选择可接受播种附魔的牌。",
        "没有随机数值。可附魔牌不能是状态、诅咒或任务牌，不能已有附魔，也不能无法打出；变动费用牌可以。多张合格牌由玩家选，只有1张时自动处理。",
        (
            Choice(
                ("eat",),
                "吃掉",
                "恢复9点生命，最多恢复至生命上限；选择1张牌升级。",
                "hp",
                9,
                upgrades=1,
            ),
            Choice(
                ("plant",),
                "种下种子",
                "选择1张合格牌添加1层播种附魔，不改变牌组数量。",
                "deck",
                0,
                enchants=1,
            ),
        ),
    ),
    Event(
        "SPIRIT_GRAFTER",
        2,
        "第二幕巢穴的随机事件，无额外资源门槛；两个选项均可用，拒绝的升级只作用于可升级牌。",
        "没有随机数值；接纳固定获得羽化，拒绝由玩家选择升级目标，不删除卡牌。",
        (
            Choice(
                ("let_it_in",),
                "接纳",
                "恢复25点生命，最多恢复至生命上限；直接把1张羽化加入牌组。",
                "hp",
                25,
                card="Metamorphosis",
            ),
            Choice(
                ("rejection",),
                "拒绝",
                "先选择1张牌升级，选牌结束后失去10点生命，不删除卡牌。",
                "hp",
                -10,
                upgrades=1,
            ),
        ),
    ),
    Event(
        "SUNKEN_STATUE",
        1,
        "第一幕密林和暗港都可出现，无额外资源门槛；两个选项均可用。",
        "潜水获得101至121金币，含两端，进入事件时确定；生命损失固定7点。拔剑固定获得石之剑。",
        (
            Choice(
                ("grab_sword",),
                "拔出剑",
                "获得石之剑，不损失生命，也不改变牌组数量。",
                "deck",
                0,
                relic="SWORD_OF_STONE",
            ),
            Choice(("dive",), "潜入水中", "获得101至121金币，并失去7点生命。", "gold"),
        ),
    ),
    Event(
        "UNREST_SITE",
        1,
        "第一幕密林的随机事件，当前生命不超过生命上限的70%，门槛向下取整；两个选项均可用。",
        "杀死获得的遗物随机：普通概率50%，罕见概率33%，稀有概率17%，随后从对应遗物袋取出；遗物获取效果另行生效。休息没有随机数值。",
        (
            Choice(
                ("rest",),
                "休息",
                "恢复至生命上限，并把1张睡眠不佳诅咒加入牌组。",
                "hp",
                card="PoorSleep",
            ),
            Choice(
                ("kill",),
                "杀死",
                "失去8点生命上限，当前生命不超过新上限；获得1件随机遗物，其获取效果另行生效。",
                "max_hp",
                -8,
                relic="random",
            ),
        ),
    ),
    Event(
        "WELLSPRING",
        1,
        "第一幕密林的随机事件，无额外资源门槛。沐浴删除目标必须可删除，取得的新愧疚不在本次删除候选中；保留药水需要空栏位。",
        "装瓶从角色与共享药水池随机获得1瓶药水，受禁止获取药水的遗物限制。沐浴由玩家选择删除目标，固定添加1张愧疚。",
        (
            Choice(
                ("bottle",),
                "装瓶",
                "获得1瓶随机药水，不改变牌组数量。",
                "deck",
                0,
                potion="random",
            ),
            Choice(
                ("bathe",),
                "沐浴",
                "先删除1张牌，再把1张愧疚诅咒加入牌组，牌组总张数不变。",
                "deck",
                0,
                card="Guilty",
            ),
        ),
    ),
)

METRIC_NAMES = {
    "hp": "当前生命",
    "max_hp": "生命上限",
    "gold": "金币",
    "deck": "牌组张数",
}


def validate_execution(event: Event, choice: Choice, record: dict[str, Any]) -> None:
    """独立效果断言：不把引擎预览或人工规则直接当作答案。"""
    before, after = record["before"], record["after"]
    ident, option = event.ident, choice.path[-1]
    hp, maximum, gold, size = (
        before["hp"],
        before["max_hp"],
        before["gold"],
        len(before["deck"]),
    )
    expected = {"hp": hp, "max_hp": maximum, "gold": gold, "deck": size}
    count = {
        "BRAIN_LEECH": 1,
        "ROOM_FULL_OF_CHEESE": 2 if option == "gorge" else 0,
        "THE_LEGENDS_WERE_TRUE": int(option == "nab_map"),
        "LOST_WISP": int(option == "claim"),
        "BUGSLAYER": 1,
        "BYRDONIS_NEST": int(option == "take"),
        "INFESTED_AUTOMATON": 1,
        "SPIRIT_GRAFTER": int(option == "let_it_in"),
        "UNREST_SITE": int(option == "rest"),
    }.get(ident, 0)
    expected["deck"] += count
    if choice.metric in {"hp", "max_hp", "gold"}:
        expected[choice.metric] += choice.delta
    if ident == "SAPPHIRE_SEED" and option == "eat":
        expected["hp"] = min(maximum, hp + 9)
    if ident == "SPIRIT_GRAFTER" and option == "let_it_in":
        expected["hp"] = min(maximum, hp + 25)
    if ident == "UNREST_SITE" and option == "rest":
        expected["hp"] = maximum
    if ident in {"BYRDONIS_NEST", "HUNGRY_FOR_MUSHROOMS"} and option in {"eat", "big"}:
        expected["hp"] += choice.delta
    if ident == "COLOSSAL_FLOWER":
        digs = choice.path.count("reach_deeper")
        expected["hp"] = hp - sum((5, 6, 7)[:digs])
        expected["gold"] = gold + ((35, 75, 135)[digs] if option == "extract" else 0)
    if ident in {"DROWNING_BEACON", "UNREST_SITE"}:
        expected["hp"] = min(expected["hp"], expected["max_hp"])
    if ident in {"LOST_WISP", "SUNKEN_STATUE"} and option in {"search", "dive"}:
        delta = after["gold"] - gold
        low, high = (45, 75) if ident == "LOST_WISP" else (101, 121)
        assert low <= delta <= high, record
        expected["gold"] = gold + delta
        shown = record["event_actions"][0]["vars"]["Gold"]
        assert shown == delta, "公开金币数值必须与真实执行相同"
        if ident == "SUNKEN_STATUE":
            expected["hp"] -= 7
    for field, value in expected.items():
        actual = len(after["deck"]) if field == "deck" else after[field]
        assert actual == value, (ident, choice.path, field, value, actual)
    additions = added_cards(record)
    if choice.card:
        assert additions[choice.card] == 1, (ident, additions)
    new_relics = set(after["relics"]) - set(before["relics"])
    if choice.relic:
        assert len(new_relics) == 1, (ident, new_relics)
        if choice.relic != "random":
            assert new_relics == {"RELIC." + choice.relic}, new_relics
    else:
        assert not new_relics, (ident, new_relics)
    if choice.potion:
        assert len(after["potions"]) == len(before["potions"]) + 1, record
        if choice.potion != "random":
            assert after["potions"][-1] == choice.potion, record
    upgraded = sum(c[1] for c in after["deck"]) - sum(c[1] for c in before["deck"])
    assert upgraded == choice.upgrades, (ident, upgraded)
    assert sum(bool(e) for e in after["enchants"]) == choice.enchants, (
        ident,
        after["enchants"],
    )
    if choice.enchants:
        enchant = next(e for e in after["enchants"] if e)
        assert enchant == ("SOWN", 1), enchant
    if ident == "SPIRIT_GRAFTER" and option == "rejection":
        assert record["immediate"]["hp"] == hp, "10点伤害必须在升级选牌后结算"
    if ident == "WELLSPRING" and option == "bathe":
        assert not any(c[0] == "Guilty" for c in record["immediate"]["deck"]), (
            "愧疚必须在删除后加入"
        )
    if ident == "BRAIN_LEECH":
        offered = record["followups"][0]["offered"]
        assert offered == (5 if option == "share_knowledge" else 4), record
    if ident == "ROOM_FULL_OF_CHEESE" and option == "gorge":
        assert [s["offered"] for s in record["followups"]] == [8, 7], record
    if ident == "INFESTED_AUTOMATON":
        card = next(iter(additions))
        kinds = {row[0]: row[1] for row in engine.card_kinds()}
        card_id = internal_id(card)
        if option == "study":
            assert kinds[card_id] == "POWER", (ident, card_id)
        else:
            state = engine.build_scenario_state(
                seed=120,
                character="Ironclad",
                deck=[card_id],
                hp=40,
                max_hp=80,
                relics=[],
                encounter="SHRINKER_BEETLE_WEAK",
                game_version=VERSION,
            )
            visible = engine.state_to_dict(state)["deck"]["hand"][0]
            assert visible["base_cost"] == 0, visible


def condition_guards(catalog: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """门槛生产源码复核；debug 放置绕过抽取门槛，不能拿它证明自然出现。"""
    checks = (
        (
            CONTENT + "events/act1_overgrowth.rs",
            "the_legends_is_allowed",
            ("state.act_index == 1", "state.current_hp >= THE_LEGENDS_HP_THRESHOLD"),
        ),
        (
            CONTENT + "events/act1_overgrowth.rs",
            "tea_master_is_allowed",
            ("state.act_index < 3", "state.gold >= TEA_MASTER_EMBER_COST"),
        ),
        (
            CONTENT + "events/shared.rs",
            "colossal_flower_allowed",
            ("state.current_hp >= COLOSSAL_FLOWER_HP_GATE",),
        ),
        (
            CONTENT + "events/shared_wave_b.rs",
            "unrest_site_allowed",
            ("state.current_hp <= state.max_hp * 70 / 100",),
        ),
        (CONTENT + "events/mod.rs", "allowed_act_1_or_2", ("state.act_index < 3",)),
        (
            CORE + "runstate.rs",
            "has_event_pet",
            ("RelicId::Byrdpip", "RelicId::PaelsLegion", "CardId::ByrdonisEgg"),
        ),
    )
    refs = []
    for path, function, needles in checks:
        ref = function_source(path, function)
        for needle in needles:
            assert needle in ref["code"], (function, needle)
        refs.append(ref)
    expected_predicates = {
        "BRAIN_LEECH": "allowed_act_1_or_2",
        "ROOM_FULL_OF_CHEESE": "allowed_act_1_or_2",
        "THE_LEGENDS_WERE_TRUE": "the_legends_is_allowed",
        "TEA_MASTER": "tea_master_is_allowed",
        "BYRDONIS_NEST": "byrdonis_nest_allowed",
        "COLOSSAL_FLOWER": "colossal_flower_allowed",
        "UNREST_SITE": "unrest_site_allowed",
    }
    for event in EVENTS:
        assert catalog[event.ident]["predicate"] == expected_predicates.get(
            event.ident, "always_allowed"
        ), event.ident
    return refs


def _calculation(
    event: Event, choice: Choice, rec: dict[str, Any], *, exam: bool
) -> tuple[str, int]:
    before, after = rec["before"], rec["after"]
    premise = {
        "hp": f"当前生命{before['hp']}/{before['max_hp']}",
        "max_hp": f"生命上限为{before['max_hp']}",
        "gold": f"现有{before['gold']}金币",
        "deck": f"牌组有{len(before['deck'])}张牌",
    }[choice.metric]
    if event.ident == "UNREST_SITE" and choice.path == ("kill",):
        premise += "，获得的遗物不会额外改变生命上限"
    if event.ident in {"LOST_WISP", "SUNKEN_STATUE"} and choice.metric == "gold":
        shown = rec["event_actions"][0]["vars"]["Gold"]
        premise += f"，选项显示可获得{shown}金币"
    metric = METRIC_NAMES[choice.metric]
    if exam:
        question = f"{event_name(event.ident)}中选择“{choice.label}”前，{premise}；完成选择后，{metric}是多少？"
    else:
        question = f"{premise}时，在{event_name(event.ident)}选择“{choice.label}”，结算后的{metric}是多少？"
    value = len(after["deck"]) if choice.metric == "deck" else after[choice.metric]
    return question, value


@lru_cache(maxsize=32)
def event_name(ident: str) -> str:
    return Descriptions().name("events", ident)


def _source_dependencies(event: Event) -> list[dict[str, Any]]:
    pairs = []
    if event.ident == "INFESTED_AUTOMATON":
        pairs = [
            ("cards/spec_index.rs", n)
            for n in ("roll_infested_study_card", "roll_infested_touch_core_card")
        ]
    if event.ident == "BRAIN_LEECH":
        pairs = [
            ("cards/spec_index.rs", n)
            for n in (
                "roll_character_reward_options_no_upgrade",
                "roll_colorless_reward_options_no_upgrade",
            )
        ]
    if event.ident == "ROOM_FULL_OF_CHEESE":
        pairs = [("cards/spec_index.rs", "roll_gorge_common_cards")]
    return [function_source(CONTENT + path, name) for path, name in pairs]


def _real_distractors(
    event: Event, correct: str, catalog: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    candidates = []
    seen = {correct}
    for other in EVENTS:
        if other.act != event.act:
            continue
        for choice in other.choices:
            effect = clean_prose(choice.effect)
            if effect not in seen:
                candidates.append(
                    {
                        "entity_id": other.ident,
                        "label": choice.label,
                        "effect": effect,
                        "act": event.act,
                    }
                )
                seen.add(effect)
    for ident, facts in as_records().items():
        places = locations_for(ident, catalog[ident]["python_name"], facts["condition"])
        prefix = {1: "第一幕", 2: "第二幕", 3: "第三幕"}[event.act]
        if not any(p.startswith(prefix) for p in places):
            continue
        for choice in facts["choices"]:
            effect = clean_prose(choice["effect"])
            if effect not in seen:
                candidates.append(
                    {
                        "entity_id": ident,
                        "label": choice["label"],
                        "effect": effect,
                        "act": event.act,
                    }
                )
                seen.add(effect)
    assert len(candidates) >= 3, (event.ident, correct)
    return candidates


def _sample_generate() -> dict[str, Any]:
    catalog = event_catalog()
    guard_refs = condition_guards(catalog)
    names = Descriptions()
    entities = []
    for event in EVENTS:
        assert event.ident not in EXCLUDED_EVENT_IDS
        name = names.name("events", event.ident)
        sources = entity_sources(event.ident, catalog) + _source_dependencies(event)
        locations = pool_locations(catalog[event.ident]["python_name"])
        # 共享事件池仍需按实际出现谓词筛幕。
        if event.ident in {"BRAIN_LEECH", "ROOM_FULL_OF_CHEESE", "TEA_MASTER"}:
            locations = [p for p in locations if not p.startswith("第三幕")]
        if event.ident == "THE_LEGENDS_WERE_TRUE":
            locations = [p for p in locations if p.startswith("第一幕")]
        required_constants = {
            "THE_LEGENDS_WERE_TRUE": ("THE_LEGENDS_HP_THRESHOLD: i32 = 10",),
            "TEA_MASTER": (
                "TEA_MASTER_BONE_COST: i32 = 50",
                "TEA_MASTER_EMBER_COST: i32 = 150",
            ),
            "COLOSSAL_FLOWER": ("COLOSSAL_FLOWER_HP_GATE: i32 = 19",),
        }
        for constant in required_constants.get(event.ident, ()):
            assert any(constant in s["code"] for s in sources), (event.ident, constant)
        assert locations, event.ident
        condition = clean_prose(event.condition)
        random_rule = clean_prose(event.random_rule)
        choices = [
            {"label": c.label, "effect": clean_prose(c.effect)} for c in event.choices
        ]
        overview = " ".join(
            filter(
                None,
                [
                    condition,
                    *(f"{c['label']}：{c['effect']}" for c in choices),
                    random_rule,
                ],
            )
        )
        document = render_document(
            name,
            "出现：" + "、".join(locations) + "。",
            condition,
            choices,
            random_rule,
            sources,
        )
        qa: list[dict[str, Any]] = []
        exams: list[dict[str, Any]] = []
        evidence: list[dict[str, Any]] = sources + guard_refs
        for question in (
            f"请介绍{name}的出现条件与各项选择。",
            f"{name}会提供哪些选择，分别会发生什么？",
            f"遇到{name}时，哪些规则和数值需要记住？",
        ):
            qa.append(
                {"question": question, "answer": overview, "fact_group": "overview"}
            )
        for question in (
            f"{name}可能在哪些地图出现，需要满足什么条件？",
            f"想在对局中遇到{name}，幕数、地图与资源有什么要求？",
        ):
            qa.append(
                {
                    "question": question,
                    "answer": "出现于" + "、".join(locations) + "。" + condition,
                    "fact_group": "eligibility",
                }
            )
        for question in (
            f"{name}的随机结果范围是什么？",
            f"{name}有哪些固定数值，哪些结果需要随机生成？",
        ):
            qa.append(
                {
                    "question": question,
                    "answer": random_rule or " ".join(c["effect"] for c in choices),
                    "fact_group": "randomness",
                }
            )
        execution_count = 0
        for choice_index, choice in enumerate(event.choices):
            group = f"{event.ident}:{choice_index}"
            for question in (
                f"{name}中选择“{choice.label}”的效果是什么？",
                f"在{name}采用“{choice.label}”，资源与牌组会怎样变化？",
                f"说明{name}的“{choice.label}”会得到什么、付出什么。",
            ):
                qa.append(
                    {
                        "question": question,
                        "answer": clean_prose(choice.effect),
                        "fact_group": group,
                    }
                )
            for variation, seed in enumerate(range(20, 25)):
                # 训练3组、闭卷2组：数值与句式都分开；全部种子避开0—19。
                params = {
                    "hp": 31 + variation * 7,
                    "max_hp": 81 + variation * 5,
                    "gold": 300 + variation * 37,
                    "deck_size": 8 + variation * 2,
                    "act": event.act,
                }
                if event.ident in {
                    "SAPPHIRE_SEED",
                    "SPIRIT_GRAFTER",
                    "DROWNING_BEACON",
                } and variation in {1, 4}:
                    params["hp"] = params["max_hp"] - (4 if variation == 1 else 2)
                rec = execute(event.ident, choice.path, seed, **params)
                validate_execution(event, choice, rec)
                evidence_index = len(evidence)
                evidence.append(rec)
                execution_count += 1
                question, value = _calculation(event, choice, rec, exam=variation >= 3)
                metadata = {
                    "fact_group": group,
                    "variation_group": group + ":calculation",
                    "seed": seed,
                    "evidence_index": evidence_index,
                }
                if (choice.metric == "deck" and choice.delta == 0) or (
                    event.ident == "TEA_MASTER" and choice.delta == 0
                ):
                    continue
                if variation < 3:
                    answer = f"最后的{METRIC_NAMES[choice.metric]}为{value}。"
                    qa.append(
                        {
                            "question": question,
                            "answer": answer,
                            "answer_value": value,
                            **metadata,
                        }
                    )
                    qa.append(
                        {
                            "question": "帮我核算这个事件结果：" + question,
                            "answer": answer,
                            "answer_value": value,
                            **metadata,
                        }
                    )
                else:
                    exams.append({"question": question, "answer": value, **metadata})
            # 独立闭卷选择题，随机旋转正确项位置。每项中文，不把内部标识放入题面。
            correct = clean_prose(choice.effect)
            candidates = _real_distractors(event, correct, catalog)
            options = [item["effect"] for item in candidates[:3]]
            correct_index = (choice_index + len(entities)) % 4
            options.insert(correct_index, correct)
            exams.append(
                {
                    "question": f"关于{name}的“{choice.label}”，哪项能准确描述实际执行结果？",
                    "answer": "ABCD"[correct_index],
                    "options": options,
                    "fact_group": group,
                    "distractor_sources": candidates[:3],
                }
            )
        entities.append(
            {
                "category": "events",
                "entity_id": event.ident,
                "name": name,
                "document": document,
                "qa": qa,
                "exams": exams,
                "evidence": evidence,
                "audit": {
                    "game_version": VERSION,
                    "support_level": "engine_verified_fixture_paths",
                    "check_summary": {
                        "engine_checks": execution_count,
                        "engine_passed": execution_count,
                        "source_checks": 1
                        + len(required_constants.get(event.ident, ())),
                        "source_passed": 1
                        + len(required_constants.get(event.ident, ())),
                    },
                    "engine_checked_paths": [list(c.path) for c in event.choices],
                    "path_checks": {
                        "passed": len(event.choices),
                        "total": len(event.choices),
                    },
                    "verification_unit": "执行分母为路径与数值夹具组合，每次均运行独立结果断言；源码分母为事件门槛及所列阈值断言",
                    "engine_executions": execution_count,
                    "terminal_paths": len(event.choices),
                    "fixture_seeds": list(range(20, 25)),
                    "train_seeds": [20, 21, 22],
                    "exam_seeds": [23, 24],
                    "source_units": len(sources),
                    "eligibility_check": "目标版本生产事件池与门槛谓词；debug事件放置绕过抽取，仅用于选项效果核验",
                    "scope": "无其他遗物获取加成、基本牌组、有空药水栏的事件夹具；不包含遗物后续战斗效果",
                    "database_event_count": 66,
                    "excluded_event_count": len(EXCLUDED_EVENT_IDS),
                    "inventory_count": len(catalog),
                    "fixture_characters": ["Ironclad"],
                    "fixture_ascension": 0,
                    "format_instructions_added": False,
                },
            }
        )
    return {
        "entities": entities,
        "inventory": sorted(catalog),
        "pending": [],
    }


def generate(full: bool = False) -> dict[str, Any]:
    """默认16个修订样例；full=True保留57事件全部文档与源码事实问答。"""
    domain = _sample_generate()
    catalog = event_catalog()
    selected = {entity["entity_id"] for entity in domain["entities"]}
    assert selected | set(as_records()) == set(catalog)
    for ident in sorted(set(catalog) - selected):
        if full:
            entity = build_source_entity(ident, catalog)
            facts = as_records()[ident]
            places = locations_for(
                ident, catalog[ident]["python_name"], facts["condition"]
            )
            acts = [
                act
                for act, prefix in ((1, "第一幕"), (2, "第二幕"), (3, "第三幕"))
                if any(place.startswith(prefix) for place in places)
            ]
            if acts:
                comparison = Event(ident, acts[0], "", "", ())
                for index, choice in enumerate(facts["choices"]):
                    correct = clean_prose(choice["effect"])
                    alternatives = _real_distractors(comparison, correct, catalog)[:3]
                    options = [candidate["effect"] for candidate in alternatives]
                    position = index % 4
                    options.insert(position, correct)
                    letter = "ABCD"[position]
                    entity["qa"].append(
                        {
                            "question": f"{entity['name']}里“{choice['label']}”应得到什么结果？",
                            "answer": f"选择{letter}：{correct}",
                            "answer_value": letter,
                            "options": options,
                            "support_level": "source",
                            "distractor_sources": alternatives,
                        }
                    )
                    entity["exams"].append(
                        {
                            "question": f"如果采用“{choice['label']}”，哪一项符合{entity['name']}的规则？",
                            "answer": letter,
                            "options": options,
                            "support_level": "source",
                            "distractor_sources": alternatives,
                        }
                    )
            domain["entities"].append(entity)
            category = entity["audit"]["pending_category"]
            reason = entity["audit"]["unverified_scope"]
        else:
            category, reason = pending_reason(ident)
        domain["pending"].append(
            {
                "entity_id": ident,
                "name": event_name(ident),
                "reason_category": category,
                "reason": reason,
                "status": "blocked" if full else "not_sampled",
            }
        )
    if full:
        domain["entities"].sort(key=lambda entity: entity["entity_id"])
    return domain
