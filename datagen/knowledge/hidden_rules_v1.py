"""独立知识增量：稀有牌保底、商店、房间收益、药水保底、问号房概率、偷窃草蜢（v0.111.0）。

重建：uv run python -m datagen.knowledge.hidden_rules_v1 --force
加 --verify 同时运行原生模拟器的抽样核对（样本不参与出题）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from typing import Any

from datagen.knowledge import merged_v5 as v5
from datagen.knowledge import terminology
from datagen.knowledge.merged_v3.build import write_jsonl
from datagen.knowledge.merged_v3.exam import normalized
from eval.knowledge_exam import grade_question
from sim.compact_view import format_compact_text, rarity_probability_text

Record = dict[str, Any]

VERSION = "v0.111.0"
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/knowledge/v0"
NAME = "hidden_rules_v1"
OUT = DATA / NAME
GROUPS = {"rare": "稀有牌保底", "shop": "商店规律", "room": "房间收益", "potion": "药水掉落保底", "unknown": "问号房各结果概率", "hopper": "偷窃草蜢"}
KINDS = {"recall": "单点记忆", "calc": "数值计算", "judge": "应用判断", "read": "读输入行", "pick": "应用选牌"}
HOLDOUT = range(20)
TRAIN_SEED = 20261123
HOPPER_EXAM_SEED = 49000
VERIFY_SEED = 20000

# 概率用万分数保存，精确保留 1.49%；写数字答案时换为百分数。
BASE_RARE = {"普通战": (300, 149), "精英": (1000, 500), "商店": (900, 450), "首领": (10000, 10000)}
BASE_UNCOMMON = {"普通战": 3700, "精英": 4000, "商店": 3700, "首领": 0}
RARE_SOURCES = tuple(BASE_RARE)[:3]
RESET, CAP = -500, 4000
PRICES = {
    "本角色牌": {"普通": 50, "罕见": 75, "稀有": 150},
    "无色牌": {"罕见": 75, "稀有": 150},
    "遗物": {"普通": 175, "罕见": 225, "稀有": 275, "商店专属": 200},
    "药水": {"普通": 50, "罕见": 75, "稀有": 100},
}
STOCK = {"本角色牌": 5, "无色牌": 2, "遗物": 3, "药水": 3, "删牌服务": 1}
GOLD = {"普通战": (10, 20), "精英": (35, 45), "首领": (100, 100), "宝箱": (42, 52)}
UNKNOWN_TYPES = ("普通战", "宝箱", "商店")
UNKNOWN_BASE = (10, 2, 3)
BLOCK_SHOP = frozenset({"商店"})

# 元数据只保留公开的出处定位，不携带源码、随机游标或模拟器隐藏状态。
SOURCES = {
    "hopper_pick": ("ThievingHopper.cs:31-65,195-220", "CombatManager.cs:1790-1811", "monsters/act2_hive.rs:592-686"),
    "hopper_moves": ("ThievingHopper.cs:87-89,147-177,242-286", "FlutterPower.cs:24-53", "EscapeArtistPower.cs:14-32", "monsters/act2_hive.rs:1178-1240", "ascension_scaling.rs:236-238", "monsters.rs:1030-1039", "hooks.rs:18548-18600"),
    "hopper_return": ("SwipePower.cs:47-76", "SpecialCardReward.cs:76-99", "combat_loop.rs:5887-5912", "run_bridge.rs:955-1000", "run_manager.rs:2876-2888"),
    "hopper_room": ("Hive.cs:84-100", "ThievingHopperWeak.cs:10-21", "encounters/act2_hive.rs:23-28"),
    "rarity": ("card_rewards.rs:97-137,326-405", "CardRarityOdds.cs:13-98", "CardFactory.cs:40-78,244-280"),
    "rarity_line": ("sim/compact_view.py:231-237,476-485", "card_rewards.rs:97-137,326-405", "CardRarityOdds.cs:13-98"),
    "stock": ("cards/spec_index.rs:3250-3496", "MerchantInventory.cs:16-150"),
    "price": ("shop.rs:497-599", "cards/spec_index.rs:3240-3248,3426-3496", "MerchantCardEntry.cs:38-50,112-129", "MerchantPotionEntry.cs:50-70", "MerchantRelicEntry.cs:37-45", "RelicModel.cs:304-315"),
    "remove": ("shop.rs:231-243,758-797", "MerchantCardRemovalEntry.cs:20-32,60-99"),
    "gold": ("runstate.rs:54-78,5476-5535", "run_manager.rs:2500-2509", "EncounterModel.cs:64-100", "OneOffSynchronizer.cs:127-145", "RewardsSet.cs:222-242"),
    "combat": ("run_manager.rs:2909-3140", "cards/spec_index.rs:2728-2826", "RewardsSet.cs:85-98,222-254", "CardFactory.cs:288-303"),
    "potion": ("card_rewards.rs:564-661", "runstate.rs:5294-5307", "PotionRewardOdds.cs:15-26,54-72"),
    "treasure": ("run_manager.rs:2473-2530", "OneOffSynchronizer.cs:127-145", "TreasureRoom.cs"),
    "rest": ("runstate.rs:3441-3451,3796-3812", "RestSiteOption.cs:57-75", "HealRestSiteOption.cs:90-111", "SmithRestSiteOption.cs:29-71", "Shovel.cs:18-25"),
    "unknown": ("unknown_room_odds.rs:45-55,116-211", "run_manager.rs:6233,6381-6421", "RunManager.cs:660-667,914-915", "UnknownMapPointOdds.cs:21-35,123-188"),
    "ascension": ("run_manager.rs:953-967,2909-2945", "runstate.rs:3389-3401", "map_generator.rs:519-610", "AscensionLevel.cs:3-16", "AncientEventModel.cs:172-187"),
}


def pct(points: int) -> int | float:
    return points // 100 if points % 100 == 0 else points / 100


def rarity_offset(asc: int, streak: int) -> int:
    return min(CAP, RESET + streak * (50 if asc >= 7 else 100))


def rarity_odds(asc: int, source: str, offset: int) -> tuple[int, int, int]:
    """返回稀有、罕见、普通的实际抽签概率（万分数）。"""
    if source == "首领":
        return 10000, 0, 0
    threshold = BASE_RARE[source][asc >= 7] + offset
    rare = max(0, threshold)
    boundary = max(0, threshold + BASE_UNCOMMON[source])
    return rare, boundary - rare, 10000 - boundary


def displayed_rare_odds(text: str) -> tuple[int, ...]:
    return tuple(int(field[1:-1]) for field in text.split("|"))


def any_rare(asc: int, source: str, offset: int, count: int) -> Fraction:
    """只沿着“一张稀有都没出”的分支乘概率。"""
    no_rare = Fraction(1)
    for _ in range(count):
        rare, _, _ = rarity_odds(asc, source, offset)
        no_rare *= Fraction(10000 - rare, 10000)
        if source != "商店":
            offset = min(CAP, offset + (50 if asc >= 7 else 100))
    return 1 - no_rare


def f32(n: float) -> float:
    return struct.unpack("f", struct.pack("f", n))[0]


def shop_price(kind: str, rarity: str, jitter: Fraction, sale: bool = False) -> int:
    base = PRICES[kind][rarity]
    if kind == "无色牌":
        base = round(f32(base * f32(1.15)))
    price = round(f32(base * f32(float(jitter))))
    return price // 2 if sale else price


def price_bounds(kind: str, rarity: str, sale: bool = False) -> tuple[int, int]:
    delta = 15 if kind == "遗物" else 5
    return (
        shop_price(kind, rarity, Fraction(100 - delta, 100), sale),
        shop_price(kind, rarity, Fraction(100 + delta, 100), sale),
    )


def removal(asc: int, used: int) -> int:
    return 100 + 50 * used if asc >= 6 else 75 + 25 * used


def gold_bounds(room: str, asc: int, proportion: Fraction = Fraction(1)) -> tuple[int, int]:
    lo, hi = GOLD[room]
    if asc >= 3:
        lo, hi = lo * 3 // 4, hi * 3 // 4
    if room == "普通战":
        lo, hi = round(lo * proportion), round(hi * proportion)
    return lo, hi


def gold_expectation(room: str, asc: int) -> Fraction:
    if room == "宝箱" and asc >= 3:
        lo, hi = GOLD[room]
        return Fraction(sum(n * 3 // 4 for n in range(lo, hi + 1)), hi - lo + 1)
    return Fraction(sum(gold_bounds(room, asc)), 2)


def potion_odds(room: str, hits: int, misses: int) -> int:
    return min(10000, max(0, 4000 + 1000 * (misses - hits) + (1250 if room == "精英" else 0)))


def rest_heal(hp: int, maximum: int) -> int:
    return min(maximum - hp, maximum * 3 // 10)


def unknown_odds(weights: tuple[int, ...], forbidden: frozenset[str] = frozenset()) -> dict[str, int]:
    """按普通战、宝箱、商店分配同一个 0–100 区间；事件取余。"""
    left = 100
    result = {}
    for room, weight in zip(UNKNOWN_TYPES, weights, strict=True):
        result[room] = 0 if room in forbidden else min(left, weight)
        left -= result[room]
    return {**result, "事件": left}


def unknown_update(weights: tuple[int, ...], actual: str, forbidden: frozenset[str]) -> tuple[int, ...]:
    if not unknown_odds(weights, forbidden)[actual]:
        raise ValueError(f"给定问号不能出{actual}")
    return tuple(base if room == actual else weight if room in forbidden else weight + base
                 for room, weight, base in zip(UNKNOWN_TYPES, weights, UNKNOWN_BASE, strict=True))


@dataclass(frozen=True)
class Fact:
    group: str
    key: str
    source: str
    prompts: tuple[str, str, str]  # 自然训练、协议训练、留出题库
    answer: int | float | str
    explain: str = ""
    wrong: tuple[str, ...] = ()


def facts() -> list[Fact]:
    result: list[Fact] = []

    def num(group, key, source, prompts, value, explanation=""):
        result.append(Fact(group, key, source, prompts, value, explanation))

    def choice(group, key, source, prompts, answer, *wrong):
        result.append(Fact(group, key, source, prompts, answer, wrong=wrong))

    num("rare", "initial", "rarity", (
        "刚开局时，稀有牌保底修正是多少个百分点？",
        "战斗还没生成过奖励牌，稀有保底的初始修正值是多少个百分点？",
        "新一局开始时，稀有抽签阈值加上的初值是多少个百分点？"), pct(RESET))
    num("rare", "cap", "rarity", (
        "稀有牌保底修正最多能涨到多少个百分点？",
        "连出非稀有牌也不能突破的修正上限是多少个百分点？",
        "稀有抽签阈值的加算修正封顶为多少个百分点？"), pct(CAP))
    for asc in (0, 7):
        num("rare", f"growth{asc}", "rarity", (
            f"进阶{asc}战斗奖励每生成一张非稀有牌，未封顶的保底修正加多少个百分点？",
            f"进阶{asc}未触顶时，一次战斗奖励的非稀有抽签使修正增加多少个百分点？",
            f"进阶{asc}的一次奖励牌抽签未中稀有。离上限足够远时，修正的步长是多少个百分点？"),
            pct(50 if asc >= 7 else 100))
        for i, room in enumerate(RARE_SOURCES):
            num("rare", f"base{i}_{asc}", "rarity", (
                f"进阶{asc}时，{room}的单次稀有抽签基础概率是多少（百分数）？",
                f"还没加保底修正，进阶{asc}的{room}稀有牌基础值是百分之多少？",
                f"忽略保底项，进阶{asc}在{room}抽一次稀有度的稀有阈值是百分之多少？"),
                pct(BASE_RARE[room][asc >= 7]), "这里问基础值，不是新开局时的实际概率。")
    for i, room in enumerate(RARE_SOURCES[:2]):
        num("rare", f"uncommon{i}", "rarity", (
            f"{room}奖励的罕见概率档宽，设计值是百分之多少？",
            f"{room}的罕见抽签上界比稀有阈值高多少个百分点？",
            f"如果{room}稀有阈值非负且未挤出罕见区间，罕见牌的单抽概率是百分之多少？"),
            pct(BASE_UNCOMMON[room]), "若稀有阈值为负，罕见区间会被零截短。")
    for key, prompts, answer, wrong in (
        ("reset", ("战斗奖励抽中稀有后，修正怎么处理？", "奖励牌刚出稀有，保底往哪儿调？", "战斗奖励生成稀有牌时，累计修正如何结算？"),
         "重置到−5个百分点", ("保持当前值", "重置到0个百分点", "加1个百分点")),
        ("shop_state", ("商店掷本角色牌稀有度会推进战斗的保底吗？请说明。", "商店抽卡对保底的读写规则是什么？", "店里为本角色牌抽稀有度时，怎样处理保底修正？"),
         "读取当前修正，但不改变它", ("读取当前修正，并按抽签结果改变它", "忽略当前修正，并重置它", "忽略当前修正，但累加它")),
        ("uncommon_state", ("罕见牌有单独的保底计数吗？", "罕见抽签跟随怎样的保底机制？", "罕见一直没出现时，会额外累加什么计数？"),
         "无独立保底，使用紧接稀有阈值的区间", ("罕见有独立的保底计数", "罕见总是固定概率且与稀有阈值完全无关", "罕见出现就把稀有修正归零")),
    ):
        choice("rare", key, "rarity", prompts, answer, *wrong)

    for i, (kind, count) in enumerate(STOCK.items()):
        num("shop", f"stock{i}", "stock", (
            f"标准商店刚开门时有几份{kind}？", f"未购买前，商店的{kind}占几个位置？", f"数一个标准商店的初始货位：{kind}有几个？"), count)
    choice("shop", "card_types", "stock", (
        "标准商店本角色牌按类型怎么分？", "商店本角色牌的攻击、技能和能力如何配货？", "哪项是标准商店本角色牌位的类型构成？"),
        "2张攻击、2张技能、1张能力", "3张攻击、1张技能、1张能力", "2张攻击、1张技能、2张能力", "5张类型完全随机")
    choice("shop", "colorless", "stock", (
        "商店两张无色牌是什么稀有度？", "无色牌货架按什么稀有度配两张？", "标准商店初始无色牌位的稀有度组合是哪种？"),
        "1张罕见、1张稀有", "1张普通、1张罕见", "2张罕见", "2张都随机抽稀有度")
    choice("shop", "relic_slot", "stock", (
        "正常商店的3个遗物位来自哪里？", "商店遗物位怎么分配普通抽签和专属货位？", "标准商店怎样为三个遗物位确定来源？"),
        "2个抽稀有度，1个来自商店专属池", "3个都来自商店专属池", "3个都抽稀有度", "1个抽稀有度，2个来自商店专属池")
    choice("shop", "sale_slot", "stock", (
        "标准商店刚开门时，哪一排能看到打折位？", "一次初始配货中，哪些牌能抽到半价位置？", "不计遗物改价，标准商店的打折位怎么分配？"),
        "只在本角色牌中随机选1张", "只在无色牌中随机选1张", "从全部商品随机选1件", "本角色牌和无色牌各有1张")
    for i, (kind, rarity) in enumerate((k, r) for k in PRICES if k != "无色牌" for r in PRICES[k]):
        name = rarity + kind if rarity != "商店专属" else "商店专属遗物"
        num("shop", f"base_price{i}", "price", (
            f"{name}的未浮动基础价是多少金币？", f"不计改价，{name}的标价从多少金币开始乘浮动倍率？", f"计算{name}价格前，先取多少金币作基础价？"),
            PRICES[kind][rarity])
    for key, name, val in (("card_jitter", "牌和药水", 5), ("relic_jitter", "遗物", 15), ("colorless_markup", "无色牌基础价", 15)):
        prompts = (f"商店{name}的随机浮动幅度是正负百分之多少？", f"商店为{name}抽取价格倍率，向上或向下最多偏离百分之多少？", f"从基准倍率1出发，{name}的价格浮动范围向任一侧延伸几个百分点？")
        if key == "colorless_markup":
            prompts = ("同稀有度的牌相比本角色牌，无色牌基础价上浮百分之多少？", "算无色牌底价时，浮动前需先在同稀有度卡牌基础价上加百分之多少？", "商店无色牌的额外基础价倍率比1多几个百分点？")
        num("shop", key, "price", prompts, val)
    for a in (0, 6):
        for kind, used in (("第一次删牌", 0), ("每次使用后的单次涨价", 1)):
            value = removal(a, 0) if used == 0 else removal(a, 1) - removal(a, 0)
            num("shop", f"remove{a}_{used}", "remove", (
                f"进阶{a}、无改价时，商店{kind}是多少金币？",
                f"算进阶{a}的商店删牌账，{kind}这一项填几金币？",
                f"进阶{a}商人的卡牌移除服务：{kind}的标准值是多少金币？"), value)

    for i, room in enumerate(GOLD):
        lo, hi = GOLD[room]
        correct = f"{lo}至{hi}金币" if lo != hi else f"固定{lo}金币"
        choice("room", f"gold{i}", "gold", (
            f"进阶0的{room}默认给多少金币？普通战按无逃跑、首领按前两幕算。",
            f"进阶0标准{room}的基础金币收入区间是什么？普通战无逃跑，首领指前两幕。",
            f"在无额外加成的进阶0，{room}默认掉落的金币是哪一档？普通战无人逃跑，首领限前两幕。"),
            correct, f"{lo + 3}至{hi + 8}金币", f"{max(0, lo - 6)}至{hi - 3}金币", "不掉金币")
    for key, src, prompts, answer, wrong in (
        ("monster", "combat", ("普通战的默认卡牌奖励是什么？", "打赢普通战出现的默认牌组候选有何规则？", "普通战的基础卡牌奖励怎样生成和领取？"),
         "用普通战稀有度档生成3张，至多选1张", ("用精英档生成3张，至多选1张", "固定生成3张稀有牌，全部领取", "只生成1张，必须领取")),
        ("elite", "combat", ("精英战默认比普通战多掉一件什么？", "精英战的奖励里，除了金币、牌和可能的药水还有什么？", "无额外效果时，哪项是精英结算有而普通战没有的基础奖励？"),
         "1件遗物", ("2件遗物", "固定1瓶药水", "3张可全拿的额外牌")),
        ("boss", "combat", ("前两幕首领的三张奖励牌是什么稀有度？", "在第一或第二幕击败首领，基本奖励牌用什么稀有度规则？", "哪项描述了非终幕首领的默认三张奖励牌？"),
         "三张都是稀有牌，至多选一张", ("只保底其中一张是稀有牌", "按精英档抽稀有度", "三张均可加入牌组")),
        ("final_boss", "combat", ("进阶10，终幕第一场首领后的基础战利品是什么？", "终幕连打两场首领时，中间的标准战斗奖励有什么？", "第三幕进阶10的第一场首领打完，无特殊效果时会领到什么？"),
         "没有标准金币、卡牌或药水奖励", ("只领金币", "固定选一张稀有牌", "和第一幕首领奖励相同")),
        ("treasure", "treasure", ("默认宝箱的收益组合是什么？", "没有特殊效果时，开标准宝箱会收获什么？", "标准宝箱房提供哪些基础战利品？"),
         "金币和1件遗物", ("金币和3张卡牌候选", "1件遗物和1瓶药水", "只有金币")),
        ("unknown", "unknown", ("普通问号房可以变成什么？", "非首次游戏、无特殊修正时，问号可能揭开什么房间？", "标准问号的房型候选有哪些？不计特殊修正和禁用。"),
         "事件、普通战、宝箱或商店", ("只能是事件", "事件、精英或篝火", "事件、普通战或首领")),
        ("rest", "rest", ("基础篝火给哪些选项？", "不计遗物和联机，篝火有哪些基本用途？", "有可升级牌且无特殊效果，标准篝火允许从哪两项中选一项？"),
         "休息或锻造", ("休息或删牌", "锻造或买药水", "锻造或挖掘")),
        ("shop", "stock", ("仅进入标准商店能自动领什么默认战利品？", "没买没卖也无特殊触发，进商店的默认收益是什么？", "标准商店的基础收益应如何计入路线？"),
         "提供购物和付费删牌机会，无免费战利品", ("自动获得1件遗物", "免费领3瓶药水中的一瓶", "自动得到3选1卡牌奖励")),
        ("potion_force", "potion", ("白兽雕像对战斗药水掉落有什么作用？", "白兽雕像如何改变正常战斗奖励中的药水？", "持有白兽雕像，奖励正常结算的战斗会怎样掉落药水？"),
         "必定有药水掉落", ("只提高12.5个百分点", "只在精英战必掉", "仅药水栏空时才掉")),
        ("belt", "ascension", ("进阶4的收紧腰带改动什么？", "进阶4如何影响容纳药水？", "收紧腰带对药水收益的限制来自哪里？"),
         "初始药水栏少1格", ("战斗掉落概率少10个百分点", "商店药水只卖两瓶", "药水必定降为普通")),
    ):
        choice("potion" if key == "potion_force" else "room", key, src, prompts, answer, *wrong)
    for key, src, prompts, value in (
        ("potion_start", "potion", ("普通战最初的药水掉落率是百分之多少？", "从未结算过战斗时，第一场普通战出药水的概率是百分之多少？", "普通战药水掉率的开局值是多少（百分数）？"), 40),
        ("potion_bonus", "potion", ("精英药水概率比同状态普通战高多少个百分点？", "精英战药水掉落的实际阈值额外加多少个百分点？", "不发生概率截断时，精英战相对普通战的药水掉落加成是多少个百分点？"), 12.5),
        ("potion_hit", "potion", ("正常战斗掷出药水后，基础掉落率下降几个百分点？", "药水掉了，下一次普通战的抽签阈值比原基础阈值低多少个百分点？", "无强制掉落效果时，一次药水抽签命中会让基础阈值下调多少个百分点？"), 10),
        ("potion_miss", "potion", ("战斗没出药水，基础掉落率加几个百分点？", "药水未掉落时，增加多少个百分点用于以后的战斗？", "药水抽签落空怎样提高基础阈值？回答增加的百分点。"), 10),
        ("rest_heal", "rest", ("标准篝火休息按最大生命的百分之多少计算？", "没有加成时，休息的基础治疗比例是多少（百分数）？", "篝火休息未受缺血量上限约束时，治疗以最大生命的百分之多少为基础？"), 30),
        ("poverty", "gold", ("进阶3贫穷会让战利品金币少百分之多少？", "贫穷对常规敌人与宝箱金币的减幅是多少（百分数）？", "算进阶3常规战斗金币区间或宝箱金币时，折减百分之多少？"), 25),
        ("upgrade0", "combat", ("进阶0第二幕的非稀有战斗奖励牌，自动升级几率是多少（百分数）？", "普通档第二幕，奖励抽到可升级非稀有牌时有百分之多少已经升级？", "无额外效果时，进阶0进入第二幕后非稀有可升级战斗奖励牌的升级概率是多少（百分数）？"), 25),
        ("upgrade7", "combat", ("进阶7第二幕的非稀有战斗奖励牌，自动升级几率是多少（百分数）？", "稀缺档第二幕，奖励抽到可升级非稀有牌时有百分之多少已经升级？", "无额外效果时，进阶7进入第二幕后非稀有可升级战斗奖励牌的升级概率是多少（百分数）？"), 12.5),
    ):
        num("potion" if src == "potion" else "room", key, src, prompts, value)

    choice("potion", "overflow", "potion", (
        "战斗奖励出现了药水，但药水栏已满且没拿。保底按什么结算？",
        "药水满栏时，你在奖励页放弃了一瓶。这瓶药水对掉落计数算什么？",
        "药水已掷出但最终未入栏，哪项描述了正常抽签后的更新？"),
        "按命中，基础阈值减10个百分点", "按落空，基础阈值加10个百分点", "按命中，基础阈值加10个百分点", "按未抽过，阈值不变")
    choice("rare", "generated", "rarity", (
        "略过整组卡牌奖励，会撤销这组牌对保底值的影响吗？请说明。",
        "战斗结束时三张牌都不要，保底按什么更新？",
        "一张牌都不拿时，稀有保底以哪项为依据？"),
        "按生成候选的逐张抽签结果更新", "没有拿牌就完全不改变", "只看是否把稀有牌加进牌组", "整组视为一次普通牌抽签")
    choice("rare", "boss_reset", "rarity", (
        "前两幕首领的固定稀有牌会把保底改成什么？",
        "首领的稀有牌不靠修正值，抽签后累计值怎么处理？",
        "一组固定稀有的首领奖励生成完毕，稀有修正保持原值还是回到初值？"),
        "忽略修正生成稀有，之后重置到−5个百分点", "保持修正，因为抽签时没使用它", "重置到0个百分点", "直接提高到40个百分点")
    for i, room in enumerate((*UNKNOWN_TYPES, "事件")):
        start = unknown_odds(UNKNOWN_BASE)[room]
        num("unknown", f"base{i}", "unknown", (
            f"标准已解锁对局，本幕首个问号没有禁入房型。出{room}的基础概率是百分之多少？",
            f"在新一幕首次踩问号且没有房型被禁入，{room}占多少百分比？",
            f"本幕问号概率回到初始档，所有标准房型均可判定。求{room}的实际初始概率（百分数）。"), start)
    for key, questions, correct, wrong in (
        ("blacklist", ("刚离开的房间是商店，下一个问号还能抽到商店吗？", "某问号后面有路且所有后继都是商店，该问号的商店档怎样处理？", "问号的上一房是店，或非空后继全是店。商店档遵守哪条规则？"),
         "本次不能抽中商店，商店权重冻结", ("商店禁入但权重照常增长", "商店照常抽，未中时权重冻结", "商店权重马上回到基础")),
        ("reset", ("跨幕时，问号累加的房型权重怎么处理？", "到下一幕还会继承上幕没抽中的问号权重吗？", "进入新的一幕时，普通战、宝箱、商店的问号权重如何初始化？"),
         "都恢复各自基础权重", ("原样继承", "全部清成0，首次必出事件", "只恢复普通战权重")),
        ("order", ("问号各随机房型按什么顺序占用同一个区间？", "问号累计权重超过100%时，按什么先后分配？", "事件取剩余区间之前，哪一项列对问号房型的分配次序？"),
         "普通战、宝箱、商店", ("商店、宝箱、普通战", "宝箱、普通战、商店", "三个档按权重比例一起缩小")),
        ("update", ("某问号抽到宝箱，下一次的房型权重怎么更新？", "普通战和商店本来都允许，这次问号结果是宝箱。分别怎么调权重？", "当问号中的宝箱档命中、其他两档均未禁入时，选出更新规则。"),
         "宝箱回到基础，普通战和商店分别加各自基础权重", ("三者都回到基础", "只有宝箱加权", "其他两档降低到一半")),
    ):
        choice("unknown", key, "unknown", questions, correct, *wrong)
    return result


@dataclass(frozen=True)
class Case:
    group: str
    kind: str
    family: str
    source: str
    state: tuple[Any, ...]  # 局面键不含问法或判断的正反措辞
    prompts: tuple[str, str]
    answer: int | float | bool | str
    explain: str
    choices: tuple[str, ...] = ()


def rare_cases():
    for asc, n, source in product((0, 6, 7, 10), range(111), RARE_SOURCES):
        offset = rarity_offset(asc, n)
        value = rarity_odds(asc, source, offset)[0]
        past = f"进阶{asc}，自上一次战斗奖励抽到稀有牌以来，战斗奖励连续生成了{n}张非稀有牌。"
        yield Case("rare", "calc", "streak", "rarity", (asc, n), (
            past + f"下一次在{source}抽稀有度时，稀有率是百分之多少？",
            f"进阶{asc}，稀有重置后的战斗奖励非稀有连出数为{n}。现在取{source}的下一次稀有度抽签，算稀有概率（百分数）。"),
            pct(value), f"累计修正为 min(40, −5 + {n} × {pct(50 if asc >= 7 else 100)}) = {pct(offset)} 个百分点。{source}基础值为{pct(BASE_RARE[source][asc >= 7])}%，相加后最低取0。")

    for asc, n, after in product((0, 5, 7, 9), range(30), range(3)):
        initial, final = rarity_offset(asc, n), rarity_offset(asc, after)
        gain = final - initial
        # 此处的第一张是已观察到的稀有，保证此前状态可发生。
        if rarity_odds(asc, "精英", initial)[0] == 0:
            continue
        room = ("精英", "商店")[(n + after) % 2]
        value = rarity_odds(asc, room, final)[0]
        p = f"进阶{asc}，进精英战前已连续生成{n}张非稀有战斗奖励牌。本场奖励第一张是稀有，随后又生成{after}张非稀有。"
        yield Case("rare", "calc", "reset", "rarity", (asc, n, after), (
            p + f"现在{room}下一抽的稀有率是百分之多少？",
            f"进阶{asc}，进入精英奖励前的非稀有连出数是{n}；本次已按顺序抽出1张稀有和{after}张非稀有。此刻按{room}档再抽一次，稀有率为百分之几？"),
            pct(value), f"第一张稀有把修正重置为−5个百分点，后面的{after}张使之变为{pct(final)}个百分点。用这个值与{room}基础值相加，最低取0。")
        claim = "高于" if (n + after) % 2 else "不高于"
        yield Case("rare", "judge", "reset", "rarity", (asc, n, after), (
            p + f"此时的保底修正{claim}生成这组牌之前。这个判断成立吗？",
            f"进阶{asc}的非稀有战斗奖励连出数原为{n}，现在精英战奖励依次出了稀有和{after}张非稀有。判断：修正{claim}精英奖励开始前的值。"),
            (gain > 0) == (claim == "高于"), f"新旧修正分别是{pct(final)}与{pct(initial)}个百分点；稀有牌清除了此前累计值。")

    for asc, offset in product((0, 5, 7, 10), range(0, CAP + 1, 100)):
        text = rarity_probability_text(offset / 10000, asc)
        line = format_compact_text({"公开局面": {"稀有牌概率": text}}).splitlines()[1]
        values = dict(zip(RARE_SOURCES, displayed_rare_odds(text), strict=True))
        state = (asc >= 7, offset)
        # 同一输入行的所有提问归同一份数据，避免仅更换提问即重复局面。
        if asc in (0, 7):
            room = RARE_SOURCES[offset // 100 % 3]
            label = dict(zip(RARE_SOURCES, ("战", "精", "店"), strict=True))[room]
            yield Case("rare", "read", "extract", "rarity_line", state, (
                line + f"\n准备去{room}，状态行显示的单抽稀有率是百分之多少？",
                line + f"\n用上面的状态行填写{room}栏显示的单抽稀有率（百分数）。"),
                values[room], f"「{label}」代表{room}，直接读取该栏显示的整数百分数。")
            elite, shop = values["精英"], values["商店"]
            if offset // 100 % 2:
                statement = "精英栏比商店栏高" if elite != shop else "精英栏和商店栏相同"
                answer = elite >= shop
            else:
                statement, answer = "商店栏比精英栏高", shop > elite
            yield Case("rare", "judge", "line_compare", "rarity_line", state, (
                line + f"\n只比较状态行显示的整数，{statement}。对吗？",
                line + f"\n判断：按上面显示的单抽概率，{statement}。"),
                answer, f"精英栏显示{elite}%，商店栏显示{shop}%。显示值相同并不保证取整前的概率相同。")
        # 同一格式再练习有条件地更新概率，而不是只会抄数字。
        if asc in (5, 10):
            n = 1 + offset // 100 % 6
            dest = RARE_SOURCES[(offset // 100 + 1) % 3]
            step = 50 if asc >= 7 else 100
            if asc >= 7:
                streak = (offset - RESET) // step
                history = f"从开局或上一次稀有重置算起，目前战斗奖励已连续生成{streak}张非稀有牌。"
                start = f"由此前{streak}张非稀有牌算得当前修正为−5＋{streak}×0.5＝{pct(offset)}个百分点。"
            else:
                candidates = [o for o in range(RESET, CAP + 1, step) if rarity_probability_text(o / 10000, asc) == text]
                if candidates != [offset]:
                    continue
                history = ""
                start = f"由精英栏{values['精英']}%减去基础10%，得当前修正{pct(offset)}个百分点。"
            upd = min(CAP, offset + n * step)
            updated = displayed_rare_odds(rarity_probability_text(upd / 10000, asc))
            yield Case("rare", "read", "line_update", "rarity_line", state, (
                f"进阶{asc}\n{line}\n{history}之后战斗奖励连续再出{n}张非稀有牌。现在{dest}栏会显示百分之多少？按状态行规则取整。",
                f"进阶{asc}\n{line}\n{history}从这行所示状态起，又生成{n}张非稀有战斗奖励牌。求更新后{dest}栏显示的整数百分数（半个百分点向上取整）。"),
                updated[RARE_SOURCES.index(dest)],
                start + f"再出{n}张后修正为{pct(upd)}个百分点（上限40）。加上{dest}的基础值，按状态行规则四舍五入到整数。")

    for asc, n, source in product((0, 7), range(1, 55), RARE_SOURCES):
        offset = rarity_offset(asc, n)
        count = 5 if source == "商店" else 3
        value = round(any_rare(asc, source, offset, count) * 100, 3)
        locus = f"连续抽{count}次{source}稀有度（只看本角色牌的稀有度抽签）"
        yield Case("rare", "calc", "bundle", "rarity", (asc, n), (
            f"进阶{asc}，已连续生成{n}张非稀有战斗奖励牌（从开局或上次稀有重置算起）。{locus}，至少抽中一次稀有的概率是百分之多少？四舍五入到小数点后三位。",
            f"进阶{asc}，非稀有战斗奖励的连出数是{n}。{locus}，求其中有稀有抽签的概率（百分数，四舍五入到小数点后三位）。"),
            float(value), f"起始修正{pct(offset)}个百分点。沿全不中的分支依次乘每抽的非稀有概率，再用1减。{'商店不更新修正' if source == '商店' else '战斗每抽不中稀有就增加修正'}。")

    for asc, offset in product((0, 7), range(RESET, 1, 50)):
        for source in RARE_SOURCES[:2]:
            threshold = BASE_RARE[source][asc >= 7] + offset
            value = rarity_odds(asc, source, offset)[1]
            yield Case("rare", "calc", "uncommon", "rarity", (asc, offset), (
                f"进阶{asc}，当前稀有修正{pct(offset)}个百分点。{source}下一张奖励牌是罕见的实际概率为百分之多少？",
                f"进阶{asc}的{source}要生成下一张奖励。若修正值为{pct(offset)}个百分点，算出罕见区间落在0%至100%内的实际长度（百分数）。"),
                pct(value), f"稀有阈值为{pct(threshold)}%，罕见上界是它再加{pct(BASE_UNCOMMON[source])}个百分点；将罕见区间限制在0%至100%内。")


def shop_cases():
    for kind, prices in PRICES.items():
        delta = 15 if kind == "遗物" else 5
        for rarity, jitter, sale in product(prices, range(100 - delta, 101 + delta), (False, True) if kind == "本角色牌" else (False,)):
            value = shop_price(kind, rarity, Fraction(jitter, 100), sale)
            label = rarity + kind
            status = "抽中了半价位" if sale else "未打折"
            yield Case("shop", "calc", "tag_price", "price", (kind, rarity, jitter, sale), (
                f"商店里一件{label}，抽到的价格倍率为{jitter}%，{status}。不计遗物改价，标价多少金币？",
                f"给{label}结算售价：浮动倍率{jitter}%，{status}，没有其他改价。最终整数金币价是多少？"),
                value, f"按{prices[rarity]}金币基础价计算。{'无色牌基础价先乘1.15取最近整数（半整数取偶数）。' if kind == '无色牌' else ''}乘{jitter}%后取最近整数（半整数取偶数）。{'再整数除以2，舍弃余数。' if sale else ''}")
        for rarity, sale in product(prices, (False, True) if kind == "本角色牌" else (False,)):
            lo, hi = price_bounds(kind, rarity, sale)
            label = rarity + kind
            status = "半价位" if sale else "非半价位"
            for budget in range(lo - 2, hi + 3):
                yield Case("shop", "judge", "guarantee", "price", (kind, rarity, sale, budget), (
                    f"你带{budget}金币去商店。一件{label}在{status}，没有其他改价。只要遇到它，无论价格怎么浮动，你都买得起。成立吗？",
                    f"钱包有{budget}金币，准备买商店里的{label}（{status}、无其他改价）。判断：不用看具体标价，预算一定够。"),
                    budget >= hi, f"该类货位的价格上界为{hi}金币，预算{budget}金币。")

    for asc, used, future in product((0, 2, 5, 6, 7, 10), range(9), (2, 3, 4)):
        costs = [removal(asc, used + i) for i in range(future)]
        yield Case("shop", "calc", "chain_remove", "remove", (asc, used, future), (
            f"进阶{asc}，本局已用商店删牌{used}次。接下来{future}次到不同商店，每店删1张，不计改价，共付多少金币？",
            f"预算题：进阶{asc}，付费删牌记录已有{used}次。再连续经过{future}间不同的商店，每间用一次删牌服务，合计支出是多少金币（无改价）？"),
            sum(costs), f"从第{used + 1}次付费删牌开始，依次花费{'、'.join(map(str, costs))}金币，相加。")

    for asc, used, rarity, change in product((5, 6, 7, 9), range(7), PRICES["本角色牌"], (-4, -1, 0, 6)):
        price = shop_price("本角色牌", rarity, Fraction(1), True)
        cost = removal(asc, used) + price
        budget = cost + change
        yield Case("shop", "judge", "buy_and_remove", "remove", (asc, used, rarity, budget), (
            f"进阶{asc}，已用过{used}次商店删牌。当前店里有一张{rarity}本角色牌在半价位，浮动倍率100%，没有其他改价。你有{budget}金币，可以买牌并删1张吗？",
            f"判断能否同时办成两件事：进阶{asc}，钱包{budget}金币，历史商店删牌{used}次。本店目标是一次删牌加一张{rarity}本角色牌（半价位、浮动倍率1、没有改价）。"),
            budget >= cost, f"半价牌{price}金币，删牌{removal(asc, used)}金币，两项共{cost}金币。")


def room_cases():
    for asc, normal, elite, chest in product((0, 2, 3, 10), range(4), range(3), range(3)):
        if normal + elite + chest < 2:
            continue
        # 只有宝箱在贫穷下先掷出原金额再折算，因此保留精确期望值。
        parts = [(room, count) for room, count in (("普通战", normal), ("精英", elite), ("宝箱", chest)) if count]
        route = "、".join(f"{count}个{room}" for room, count in parts)
        value = sum(gold_expectation(room, asc) * count for room, count in parts)
        yield Case("room", "calc", "income", "gold", (asc, normal, elite, chest), (
            f"进阶{asc}。路线剩余{route}。假定战斗全胜、无人逃跑、没有额外收益，这些房间基础金币总期望是多少？四舍五入到小数点后两位。",
            f"一条进阶{asc}路线依次覆盖以下已知房间：{route}。只算标准房间收入，战斗全胜且无逃跑。算平均合计金币（四舍五入到小数点后两位）。"),
            float(round(value, 2)), "各类房间的金币期望相加：" + "＋".join(f"{count}×({gold_expectation(room, asc)})" for room, count in parts) + "。贫穷下宝箱逐个原始金额折算后再取平均；战斗先折算区间端点。")

    for asc, enemies, fled in product((0, 3, 5, 8), range(2, 7), range(1, 6)):
        if fled >= enemies:
            continue
        lo, hi = gold_bounds("普通战", asc, Fraction(enemies - fled, enemies))
        yield Case("room", "calc", "escaped", "gold", (asc, enemies, fled), (
            f"进阶{asc}，一场标准普通战共{enemies}个敌人，有{fled}个逃跑。其余都被击败。按常规金币区间，最多会掉多少金币？",
            f"普通战胜利（进阶{asc}）。敌人原有{enemies}个，其中{fled}个逃离。忽略额外金币，掉落上限为多少？"),
            hi, f"先取无逃跑时的区间{gold_bounds('普通战', asc)}，端点乘({enemies}−{fled})÷{enemies}再取最近整数（半整数取偶数），得到{lo}至{hi}金币。")

    for asc, hp, missing in product((0, 2, 7, 10), range(60, 101, 3), (8, 16, 22, 30, 45)):
        current = hp - missing
        heal = rest_heal(current, hp)
        yield Case("room", "calc", "heal", "rest", (asc, hp, current), (
            f"进阶{asc}，篝火前生命{current}/{hp}。没有遗物修正，选择休息实际回复几点生命？",
            f"当前{current}点生命，最大{hp}点，进阶{asc}。若在标准篝火选休息且无额外效果，实际治疗量是多少？"),
            heal, f"休息为最大生命的30%向下取整，即{hp * 3 // 10}点；最多填满缺的{missing}点。")

    for hits, misses, room in product(range(6), range(6), ("普通战", "精英", "首领")):
        if not hits + misses:
            continue
        p = potion_odds(room, hits, misses)
        subject = "前两幕首领" if room == "首领" else room
        yield Case("room", "calc", "potion", "potion", (hits, misses), (
            f"从开局至今，正常药水抽签命中{hits}次、落空{misses}次。无强制掉落，下一场是{subject}，药水掉落率是百分之几？",
            f"当前还没有改变药水掉落的遗物。已结算的战斗出药水{hits}次、没出{misses}次，即将结算{subject}。求药水掉率（百分数）。"),
            pct(p), f"从40%开始，{misses}次落空各加10个百分点，{hits}次命中各减10个百分点。{'精英本次再加12.5个百分点。' if room == '精英' else '该房型没有精英加成。'}实际概率限制在0%至100%。")

    for asc, other, n, budget in product((0, 2, 3, 6, 7, 10), ("精英", "宝箱"), (1, 2, 3), range(8, 66, 7)):
        routes = ("普通战→商店", f"{other}→商店")
        cost = removal(asc, n)
        start = cost - budget
        lo = gold_bounds(other, asc)[0]
        if other == "精英" and budget <= gold_bounds("普通战", asc)[1]:
            continue
        yield Case("room", "judge", "path_budget", "gold", (asc, other, n, budget), (
            f"进阶{asc}，已有{start}金币且已在商店删过{n}次。两路线是{routes[0]}和{routes[1]}。战斗必胜、无逃跑、无额外改价或收入。走{routes[1]}能保证攒够下一次删牌费吗？",
            f"选路目标是进下一店就能删牌：进阶{asc}，带{start}金币，付费删牌用过{n}次。走{other}再到店（标准战利品，胜利且无逃跑），判断预算一定达标。"),
            start + lo >= cost, f"删牌要{cost}金币，差{budget}金币；{other}的基础最少收入是{lo}金币。")

    for asc, normals, elites, chests in product((0, 3, 7, 10), (1, 2, 3), (0, 1, 2), (1, 2, 3)):
        if elites + chests > normals + 1:
            continue
        room_a = f"{normals}个普通战和1个商店"
        room_b = f"{elites}个精英、{chests}个宝箱，其余节点是篝火"
        a = normals * gold_expectation("普通战", asc)
        b = elites * gold_expectation("精英", asc) + chests * gold_expectation("宝箱", asc)
        claim = "甲" if (normals + chests + elites) % 2 else "乙"
        yield Case("room", "judge", "path_income", "gold", (asc, normals, elites, chests), (
            f"进阶{asc}，路线甲剩余{room_a}；乙剩余{room_b}。假定都能打赢、没有逃跑、无加成，只比较基础金币毛收入。{claim}的期望严格更高吗？",
            f"只按标准房间的平均金币收入选路（进阶{asc}、战斗全胜且无逃跑）。甲走{room_a}；乙走{room_b}。判断：{claim}的期望收入更高。"),
            (a > b if claim == "甲" else b > a), f"甲的期望是{float(a):.2f}金币，乙是{float(b):.2f}金币；商店和篝火没有默认金币收入。")

    for hp, missing, needed in product(range(65, 101, 5), (9, 15, 22, 28, 36), (16, 24, 30)):
        heal = rest_heal(hp - missing, hp)
        yield Case("room", "judge", "path_heal", "rest", (hp, missing, needed), (
            f"你的生命是{hp - missing}/{hp}，接下来的分支可走篝火或宝箱。无额外效果，你想在这一个房间至少恢复{needed}点生命。选篝火休息能达标吗？",
            f"判断走篝火是否够用：生命{hp - missing}/{hp}，必须在下一房间回血至少{needed}点。另一条路是宝箱；没有回血加成。"),
            heal >= needed, f"缺{missing}点生命，休息按最大生命计算{hp * 3 // 10}点，实际只回复{heal}点。")


def unknown_cases():
    for m, t, s, value in product(range(10, 51, 10), range(2, 11, 2), range(3, 16, 3), (20, 32, 45, 60)):
        chance = 100 - m - t - s
        yield Case("unknown", "judge", "branch_metric", "unknown", (m, t, s, value), (
            f"一个问号房当前普通战、宝箱、商店概率分别为{m}%、{t}%、{s}%，没有其他特殊房型或禁用。你只想找事件。若选择另一个问号的事件概率为{value}%，前者的事件概率更高吗？",
            f"前方问号的房型概率：普通战{m}%、宝箱{t}%、商店{s}%，剩余分给事件。另一路问号出事件的概率是{value}%。判断前方这个问号是否有更高的事件率。"),
            chance > value, f"前者出事件的概率为100%−{m}%−{t}%−{s}%＝{chance}%。")

    options = tuple(product((*UNKNOWN_TYPES, "事件"), (False, True)))
    for events in product(options, repeat=3):
        weights: tuple[int, ...] = UNKNOWN_BASE
        observations = []
        for actual, blocked in events:
            forbidden = BLOCK_SHOP if blocked else frozenset()
            if unknown_odds(weights, forbidden)[actual] == 0:
                break
            weights = unknown_update(weights, actual, forbidden)
            observations.append(actual + ("（前一房是商店）" if blocked else "（无禁入）"))
        else:
            history = "、".join(observations)
            for room in (*UNKNOWN_TYPES, "事件"):
                yield Case("unknown", "calc", "history", "unknown", events, (
                    f"已解锁单人对局，某幕前三个问号依序开出{history}。无遗物改写；第四个问号没有禁入。它变成{room}的概率是百分之多少？",
                    f"从本幕基础权重起依次结算三个问号：{history}。下一个问号没有房型限制。算它成为{room}的概率（百分数）。"),
                    unknown_odds(weights)[room], f"命中档回基础，允许却未中者加基础，被禁档冻结。结算后三个权重（普通战、宝箱、商店）为{weights}；事件取剩余区间。")
            loose, tight = unknown_odds(weights)["事件"], unknown_odds(weights, BLOCK_SHOP)["事件"]
            claim = "甲" if sum(actual == "事件" for actual, _ in events) % 2 else "乙"
            yield Case("unknown", "judge", "choice", "unknown", events, (
                f"本幕三个已访问问号开出{history}。前方分支甲的问号后继全是商店，分支乙的问号无禁入。无遗物改写，只想遇到事件，走{claim}概率严格更高吗？",
                f"同一位置可进两个问号：甲的非空后继全是店，乙没有房型禁入。此前本幕三个问号依次开出{history}。判断：{claim}更有可能开出事件。"),
                (tight > loose if claim == "甲" else loose > tight), f"三个权重先按共同历史更新为{weights}。甲跳过商店档，事件率{tight}%；乙启用全部档，事件率{loose}%。")
            goal = 10 if (sum(weights) % 2) else 15
            yield Case("unknown", "judge", "new_act", "unknown", events, (
                f"上幕三个问号依序开出{history}。现在已换幕，首个问号刚好从商店走来，且无其他改写。它出非事件的概率至少有{goal}%吗？",
                f"上幕的问号结果为{history}。新幕第一个问号因上一房是店而禁入商店。判断：它变成非事件的概率不低于{goal}%。"),
                100 - unknown_odds(UNKNOWN_BASE, BLOCK_SHOP)["事件"] >= goal, "换幕恢复为10%、2%、3%的三个权重；商店被禁，本次只有普通战10%和宝箱2%占非事件区间。")

    for weights in product(range(60, 111, 10), range(4, 15, 2), range(6, 28, 3)):
        if sum(weights) <= 100:
            continue
        yield Case("unknown", "calc", "clipping", "unknown", weights, (
            f"某个标准问号的当前权重为普通战{weights[0]}、宝箱{weights[1]}、商店{weights[2]}，单位是百分点。没有禁入，商店的实际概率为百分之多少？",
            f"问号用同一次随机数判定。普通战、宝箱、商店的权重依次为{weights[0]}、{weights[1]}、{weights[2]}个百分点，三个都允许。商店实际能占百分之多少？"),
            unknown_odds(weights)["商店"], "普通战先占区间，宝箱接着占，商店最多拿到余量；累加到100即截断。")


def potion_cases():
    for drops, misses, full, upcoming in product(range(5), range(5), (False, True), ("普通战", "精英")):
        p = potion_odds(upcoming, drops + int(full), misses + int(not full))
        observation = "奖励里掉了药水，但因药水栏已满没有领取" if full else "奖励里没掉药水"
        yield Case("potion", "calc", "observed_drop", "potion", (drops, misses, full), (
            f"此前战斗已掉药水{drops}次、没掉{misses}次。刚结束的那场普通战{observation}。无特殊效果，下一场{upcoming}出药水的概率为百分之多少？",
            f"记录：本局药水原先命中{drops}次、落空{misses}次；最新一场另计，{observation}。计算接下来{upcoming}的药水概率（百分数，无强制掉落）。"),
            pct(p), f"最新一场按{'命中' if full else '落空'}更新；领取不改变掉落记录。{upcoming}这次的阈值由累计基础值再加本房型加成得到。")

    for hits, misses, target in product(range(6), range(6), (25, 40, 55, 70, 85)):
        p = potion_odds("精英", hits, misses)
        yield Case("potion", "judge", "path_potion", "potion", (hits, misses), (
            f"你的药水栏有空位。先前战斗出药水{hits}次、没出{misses}次，无强制掉落。眼前能走普通战或精英，假定都能打赢。选择精英能让本次掉率至少达到{target}%吗？",
            f"要补一瓶药水，有普通战和精英两条可胜路线，药水有空位。此前药水抽签已命中{hits}次、落空{misses}次。判断：无额外效果时，精英这次的药水概率不低于{target}%。"),
            p >= target * 100, f"从40%按此前结果每次增减10个百分点，再加精英的12.5个百分点，实际掉率为{pct(p)}%。")


def hopper_facts() -> list[Fact]:
    rows = [
        ("room", "hopper_room", ("偷窃草蜢在哪一幕的普通遭遇出现？", "标准单人路线第几幕可能遇到偷窃草蜢？", "偷窃草蜢所在的通常遭遇属于第几幕？"), 2, ()),
        ("opening", "hopper_moves", ("偷窃草蜢首回合用哪个招式偷牌？", "偷窃草蜢开场第一次行动叫什么？", "哪一招是偷窃草蜢行动链的起点并会选牌偷走？"), "偷盗", ("振翅", "帽子戏法", "抢夺")),
        ("piles", "hopper_pick", ("偷盗从哪些牌堆挑牌？", "偷窃草蜢锁定偷牌候选时会合并哪两个区域？", "偷盗时，哪两个战斗牌堆会提供候选？"), "抽牌堆与弃牌堆", ("手牌与抽牌堆", "弃牌堆与消耗堆", "整个主牌组")),
        ("first", "hopper_pick", ("偷窃草蜢最优先偷哪种牌？", "有真实牌组副本时，偷盗最高一档是什么？", "下列哪项是偷盗在合格候选中最先查找的一档？"), "未注能的罕见牌", ("未注能的稀有牌", "升级牌", "诅咒牌")),
        ("second", "hopper_pick", ("无未注能罕见牌时，偷盗的第二档是什么？", "偷窃草蜢把哪些未注能稀有度放在同一个第二档？", "偷盗选牌的第二档包括哪些未注能牌？"), "普通、稀有、事件", ("普通、基础、诅咒", "稀有、先古、事件", "只看稀有")),
        ("third", "hopper_pick", ("偷窃草蜢的第三档候选包括什么？", "在先古档之前、普通稀有事件档之后，偷盗优先什么？", "偷盗查到第三档时，哪些未注能牌满足该档？"), "基础牌、任务牌", ("诅咒牌、状态牌", "稀有牌、事件牌", "只有基础攻击")),
        ("fourth", "hopper_pick", ("偷盗第四档如何处理注能牌？", "偷窃草蜢查完未注能的基础与任务档，下一个档是什么？", "偷盗里排在基础与任务档之后、兜底之前的候选是哪类？"), "先古牌或带注能的牌", ("只有先古牌", "只有升级牌", "带注能的牌完全不能被偷")),
        ("fallback", "hopper_pick", ("四档都选不到牌，但抽牌堆或弃牌堆有源自牌组的诅咒，它能被偷吗？", "偷盗在四档全空但仍有合格来源的牌时如何兜底？", "如果候选只余来自牌组的诅咒，偷盗如何选？"), "从合格候选随机选一张，诅咒也可以被偷", ("不会偷任何牌", "改从手牌选", "改偷临时生成的牌")),
        ("ties", "hopper_pick", ("同一最高档里有多张牌，偷盗如何选？", "多个候选并列最高优先级时，偷窃草蜢按照什么顺序偷？", "偷盗在最高非空档内如何决定最终目标？"), "在该档的牌实例中随机选一张", ("总选牌堆最前一张", "按攻击、技能、能力排序", "优先升级牌")),
        ("generated", "hopper_pick", ("偷窃草蜢会偷战斗内新生成、没有原牌组版本的牌吗？", "临时造出的牌即使进了弃牌堆，会怎样参与偷盗？", "不关联原牌组的临时牌如何计入偷窃草蜢的候选？"), "不进入候选", ("总是优先", "只有升级过才进入候选", "只要在弃牌堆就能被偷")),
        ("escape", "hopper_moves", ("不打断偷窃草蜢时，它在哪个敌方回合逃跑？", "没被击晕的偷窃草蜢第几次行动会逃走？", "单只偷窃草蜢正常行动时，逃跑发生在第几回合的敌方行动？"), 5, ()),
        ("flutter", "hopper_moves", ("偷窃草蜢第2回合获得几层振翅？", "标准单人对局，振翅给偷窃草蜢多少层对应能力？", "单人时，第2次行动给自己叠几层振翅？"), 5, ()),
        ("kill", "hopper_return", ("杀了偷窃草蜢后，被偷走的牌会回到手牌吗？", "偷窃草蜢死亡触发顺走后，被偷的牌通过什么途径拿回？", "被偷的牌对应的战后返还与回到手牌有何区别？"), "可通过战后奖励取回原牌，不会回到本场手牌", ("立即回到手牌", "立即回到抽牌堆", "击杀无法取回")),
        ("fled", "hopper_return", ("偷窃草蜢带牌逃走后，这张牌还在以后的牌组吗？", "没阻止偷窃草蜢带着牌逃走，对主牌组的影响是什么？", "被偷后携牌逃跑，结算时这张原牌如何处理？"), "原牌从牌组永久失去", ("仅本场无法抽到", "返回主牌组", "洗到下场的弃牌堆")),
        ("hp7", "hopper_moves", ("进阶7偷窃草蜢有多少初始生命？", "强韧敌人未开启时，偷窃草蜢的生命值是多少？", "进阶7标准偷窃草蜢的固定最大生命是多少？"), 79, ()),
        ("hp8", "hopper_moves", ("进阶8偷窃草蜢有多少初始生命？", "强韧敌人开启后，偷窃草蜢的最大生命是多少？", "进阶8标准偷窃草蜢的固定生命是多少？"), 84, ()),
    ]
    return [Fact("hopper", key, src, prompts, answer, wrong=wrong) for key, src, prompts, answer, wrong in rows]


HOPPER_BANDS = (
    frozenset({"Uncommon"}), frozenset({"Common", "Rare", "Event"}),
    frozenset({"Basic", "Quest"}), frozenset({"Ancient"}),
)
HOPPER_CARD_IDS = (
    "BATTLE_TRANCE", "BLUDGEON", "DEMON_FORM", "ARMAMENTS", "DUAL_WIELD", "DEFEND_IRONCLAD",
    "DOWSING", "APOTHEOSIS", "CLUMSY", "DOUBT",
)


@dataclass(frozen=True)
class HopperCard:
    id: str
    pile: str = "抽牌堆"
    upgraded: bool = False
    imbued: bool = False
    generated: bool = False

    @property
    def name(self) -> str:
        official = terminology.official_name(self.id, "card")
        assert official, self.id
        return official + ("+" if self.upgraded else "") + ("（注能）" if self.imbued else "")

    @property
    def band(self) -> int:
        if self.imbued:
            return 3
        rarity = v5.gamedb("cards")[self.id]["rarity"]
        return next((i for i, kinds in enumerate(HOPPER_BANDS) if rarity in kinds), 4)


def hopper_candidates(cards: tuple[HopperCard, ...]) -> tuple[HopperCard, ...]:
    eligible = [c for c in cards if not c.generated and c.pile in {"抽牌堆", "弃牌堆"}]
    best = min((c.band for c in eligible), default=-1)
    return tuple(c for c in eligible if c.band == best)


def hopper_position(cards: tuple[HopperCard, ...]) -> str:
    return "；".join(f"{pile}：" + ("、".join(c.name + ("（本场临时生成）" if c.generated else "")
                  for c in cards if c.pile == pile) or "空") for pile in ("抽牌堆", "弃牌堆", "手牌", "消耗堆"))


def hopper_losses(asc: int, block: tuple[int, int, int], stop: int) -> int:
    hits = (19, 23, 16) if asc >= 9 else (17, 21, 14)
    return sum(max(0, damage - guard) for turn, damage, guard in zip((1, 3, 4), hits, block, strict=True) if turn <= stop)


def hopper_cases():
    for ids, setup in product(combinations(HOPPER_CARD_IDS, 3), range(9)):
        can_upgrade = v5.gamedb("cards")[ids[0]].get("upgraded_cost") is not None
        cards = (HopperCard(ids[0], ("抽牌堆", "手牌", "消耗堆")[setup % 3], upgraded=setup % 2 == 1 and can_upgrade),
                 HopperCard(ids[1], "弃牌堆", imbued=setup in {2, 5}, generated=setup in {3, 7}),
                 HopperCard(ids[2], "手牌" if setup >= 6 else "抽牌堆"))
        state = tuple((c.id, c.pile, c.upgraded, c.imbued, c.generated) for c in cards)
        possible = hopper_candidates(cards)
        # 只写挑选时的公开区域，顺序按名称归并，不给抽牌堆真实顺序。
        position = hopper_position(cards) + "。除标明临时生成的牌外，所列牌均有原牌组版本。"
        correct = "、".join(c.name for c in possible) or "不偷牌"
        options = tuple(dict.fromkeys((*(c.name for c in cards), "不偷牌", "、".join(c.name for c in cards))))
        yield Case("hopper", "pick", "card_pool", "hopper_pick", state, (
            f"偷窃草蜢第1回合正要结算偷盗，已处理完回合末弃牌。{position} 哪个选项列出所有可能被偷的牌？",
            f"偷窃草蜢的偷盗即将选牌。当前区域（在敌方行动时）：{position} 若有随机并列，请选完整候选集合。"),
            correct, "先筛来源和区域，再取最先非空的一档。", options)
        target = cards[setup % 3]
        guaranteed = possible == (target,)
        statement = f"想让它永久带走{target.name}，现在可以保证它偷这张，只需再让它逃跑。"
        yield Case("hopper", "judge", "card_pool", "hopper_pick", state, (
            f"偷窃草蜢刚要偷盗。{position}{statement}成立吗？",
            f"偷窃草蜢即将从牌堆选牌，此时{position}{statement}请判断。"),
            guaranteed, "保证删指定实例，需要它是唯一最高档候选，然后让草蜢携牌逃走。")
    for card_id, upgraded, keep, kill in product(HOPPER_CARD_IDS, (False, True), (False, True), (False, True)):
        if upgraded and v5.gamedb("cards")[card_id].get("upgraded_cost") is None:
            continue
        card = HopperCard(card_id, upgraded=upgraded).name
        goal = "保留" if keep else "永久删去"
        move = "击杀它并取回原牌" if kill else "放它带牌逃走"
        yield Case("hopper", "judge", "recover", "hopper_return", (card_id, upgraded, keep, kill), (
            f"偷窃草蜢已经偷了你的{card}。现在第5回合，你能安全击杀，也能让它逃走。你只想{goal}这张牌。选择{move}能达到目标吗？",
            f"目前偷窃草蜢持有{card}，正准备逃跑。牌组目标是{goal}{card}。假设两种做法都安全，判断：{move}能达成目标。"),
            keep == kill, "击杀并领取才能取回原牌；携牌逃跑等于永久移除。")
    for asc, b1, b3, b4 in product((0, 7, 8, 9, 10), (0, 5, 10, 15, 20), (0, 6, 12, 18, 24), (0, 4, 8, 12, 16)):
        block = (b1, b3, b4)
        yield Case("hopper", "calc", "damage", "hopper_moves", (asc, block), (
            f"进阶{asc}，单只偷窃草蜢不中断并按固定行动直到逃跑。你第1、3、4回合受击前分别有{b1}、{b3}、{b4}点格挡，血量足够，无其他效果。共损失多少生命？",
            f"进阶{asc}的偷窃草蜢完成普通行动链后逃走。它行动第1、3、4回合你分别有{b1}、{b3}、{b4}点格挡，其余无伤害改动或治疗。算累计掉血。"),
            hopper_losses(asc, block, 5), "分别计算偷盗、帽子戏法、抢夺的伤害减格挡，最低取0，再相加。")
    for asc, turn, kill in product(range(11), (3, 4, 5), (False, True)):
        interrupted = "把振翅最后一层打掉但没杀死它" if not kill else "直接击杀它"
        expected = turn if kill else 5 + int(turn == 5)
        yield Case("hopper", "calc", "rounds", "hopper_moves", (asc, turn, kill), (
            f"进阶{asc}，单只偷窃草蜢此前正常行动。玩家在第{turn}回合敌人尚未行动前{interrupted}。此后无干预，战斗在第几回合结束？",
            f"单只未受过击晕的偷窃草蜢（进阶{asc}）。你在第{turn}回合出牌时{interrupted}，之后不再干预。写出结束战斗的回合编号。"),
            expected, "击杀单只时当回合结束；振翅打空会用击晕占掉当前意图，随后接原意图的下一招。若被占掉的是逃跑，下一回合仍逃跑。")


def digest(key: object) -> str:
    return hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:16]


def scenario_key(case: Case) -> str:
    family = "line" if case.family in {"extract", "line_update", "line_compare"} else case.family
    if case.group == "unknown" and family in {"history", "choice", "new_act"}:
        family = "history"
    family = "potion" if family == "path_potion" else family
    # 房间收益与药水专项的同历史也按同一局面划分。
    group = "potion" if family == "potion" else case.group
    if family == "bundle":
        family = "streak"
    return digest((group, family, case.state))


def select_cases(make_cases=(rare_cases, shop_cases, room_cases, potion_cases, unknown_cases)) -> list[tuple[Case, str, int, str]]:
    """先按局面分池，再用各自种子抽题；同局面的两种问法不会跨池。"""
    buckets = defaultdict(list)
    hopper_prompts: set[str] = set()
    for factory in make_cases:
        for case in factory():
            key = scenario_key(case)
            split = "exam" if int(key, 16) % 4 == 0 else "train"
            if case.group == "hopper":
                question = normalized(case.prompts[split == "exam"])
                if question in hopper_prompts:
                    continue
                hopper_prompts.add(question)
            buckets[case.group, case.kind, case.family, split].append((case, key))
    selected = []
    for group, kind, family, split in sorted(buckets):
        seed = TRAIN_SEED if split == "train" else int(digest((group, kind, family)), 16) % len(HOLDOUT)
        if group == "hopper" and split == "exam":
            seed += HOPPER_EXAM_SEED
        rng = random.Random(f"{seed}:{group}:{kind}:{family}")
        pool = buckets[group, kind, family, split]
        count = 20 if split == "train" else (4 if family == "recover" else 8)
        if kind == "judge":
            sample = [
                pair for truth in (True, False)
                for pair in rng.sample([p for p in pool if p[0].answer is truth], count // 2)
            ]
            rng.shuffle(sample)
        else:
            sample = rng.sample(pool, count)
        selected.extend((case, split, seed, key) for case, key in sample)
    return selected


def metadata(group: str, kind: str, source: str, template: str, split: str) -> Record:
    qtype = {"recall": "rule", "calc": "calculation", "judge": "application", "read": "application", "pick": "application"}[kind]
    source_paths = SOURCES[source] + (SOURCES["remove"] if template == "path_budget" else ())
    return {
        "category": "hidden_rules", "entity_id": None, "character": None,
        "question_type": qtype, "origin": NAME, "source_class": "base",
        "rule_group": group, "rule_kind": kind, "template_id": f"{NAME}/{split}/{group}/{kind}/{template}",
        "answer_sources": [{"kind": "rule_reference", "path": path} for path in source_paths],
    }


def make_records(include_hopper: bool = True) -> tuple[list[Record], list[Record], list[tuple[Record, str]]]:
    old = render_records(facts(), select_cases())
    if not include_hopper:
        return old
    new = render_records(hopper_facts(), select_cases((hopper_cases,)))
    return old[0] + new[0], old[1] + new[1], old[2] + new[2]


def render_records(
    fact_rows: list[Fact], case_rows: list[tuple[Case, str, int, str]],
) -> tuple[list[Record], list[Record], list[tuple[Record, str]]]:
    train, exam, references = [], [], []
    for fact in fact_rows:
        group, key = fact.group, fact.key
        rid = f"{NAME}/{group}/recall/{key}"
        natural, protocol, held_out = fact.prompts
        form = "choice" if fact.wrong else "number"
        answer = f"{fact.answer}。" + fact.explain
        train.append(v5.natural_row(
            rid + "/natural", natural, answer,
            {**metadata(group, "recall", fact.source, key, "natural"), "answer_value": fact.answer},
        ))
        for split, question in (("train", protocol), ("exam", held_out)):
            meta = metadata(group, "recall", fact.source, key, split)
            choices, value = (v5.choices_for(fact.answer, list(fact.wrong), rid + split) if fact.wrong
                              else (None, fact.answer))
            sid = rid + "/" + split
            row = v5.protocol_row(sid, question, value, form, {**meta, "fact_answer": fact.answer}, choices=choices)
            item = v5.exam_record(sid, question, value, form, meta, category="hidden_rules", entity=None, qtype="rule", choices=choices)
            if split == "train":
                train.append(row)
            else:
                exam.append(item)
            references.append((item, row["completion"][0]["content"]))
    for case, split, seed, key in case_rows:
        group, kind, family = case.group, case.kind, case.family
        question = case.prompts[split == "exam"]
        sid = f"{NAME}/{group}/{kind}/{family}/{split}/{digest(question)}"
        meta = {**metadata(group, kind, case.source, family, split), "scenario_key": key, "seed": seed}
        entity = "THIEVING_HOPPER" if group == "hopper" else None
        if entity:
            meta["entity_id"] = entity
        if case.choices:
            form = "choice"
            choices, answer = v5.choices_for(case.answer, list(case.choices), sid)
        else:
            form = "yes_no" if kind == "judge" else "calc"
            choices, answer = None, case.answer
        item = v5.exam_record(sid, question, answer, form, meta, category="hidden_rules", entity=entity, qtype=str(meta["question_type"]), choices=choices)
        row = v5.protocol_row(sid, item["question"], answer, form, meta, formula=case.explain, choices=choices)
        (train if split == "train" else exam).append(row if split == "train" else item)
        references.append((item, row["completion"][0]["content"]))
    random.Random(TRAIN_SEED).shuffle(train)
    random.Random(0).shuffle(exam)
    return train, exam, references


def external_check(train_questions: set[str], exam_questions: set[str]) -> dict[str, Record]:
    files = {
        "现有训练集": DATA / "merged_v6_2/qa.jsonl",
        "现有题库": DATA / "merged_v6_2/exam.jsonl",
        "稳健性题库": DATA / "robust_v1/exam.jsonl",
        "真标准题库": ROOT / "data/eval/gold_v1/draft.jsonl",
        "通用回归集": ROOT / "data/eval/general_regression_v1/questions.jsonl",
    }
    result = {}
    for name, path in files.items():
        counts = {"scanned": 0, "train_overlap": 0, "exam_overlap": 0}
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                question = normalized(v5.train_question(row) if name == "现有训练集" else row["question"])
                counts["scanned"] += 1
                counts["train_overlap"] += question in train_questions
                counts["exam_overlap"] += question in exam_questions
        if counts["train_overlap"] or counts["exam_overlap"]:
            raise ValueError(f"与{name}题面重叠：{counts}")
        result[name] = counts
    return result


def summarize(train: list[Record], exam: list[Record]) -> dict[str, Record]:
    counts = defaultdict(Counter)
    for split, rows in (("train", train), ("exam", exam)):
        for row in rows:
            meta = row["metadata"]
            value = row.get("choices", {}).get(row.get("answer")) if row.get("choices") else None
            if value is None:
                value = row.get("answer", meta.get("fact_answer", meta.get("answer_value")))
            key = f"{split}/{meta['rule_group']}/{meta['rule_kind']}"
            counts[key][str(value)] += 1
    return {key: {"rows": sum(c.values()), "answers": dict(c)} for key, c in sorted(counts.items())}


def validate(train: list[Record], exam: list[Record], references: list[tuple[Record, str]]) -> Record:
    tq = {normalized(v5.train_question(row)) for row in train}
    eq = {normalized(row["question"]) for row in exam}
    ids = {row["id"] for row in train + exam}
    train_meta = [r["metadata"] for r in train if "scenario_key" in r["metadata"]]
    exam_meta = [r["metadata"] for r in exam if "scenario_key" in r["metadata"]]
    checks = {
        "duplicate_ids": len(train) + len(exam) - len(ids),
        "duplicate_train_questions": len(train) - len(tq),
        "duplicate_exam_questions": len(exam) - len(eq),
        "cross_questions": len(tq & eq),
        "cross_scenarios": len({m["scenario_key"] for m in train_meta} & {m["scenario_key"] for m in exam_meta}),
        "cross_templates": len({r["metadata"]["template_id"] for r in train} & {r["metadata"]["template_id"] for r in exam}),
        "train_holdout_seed": sum(m["seed"] in HOLDOUT for m in train_meta),
        "exam_non_holdout_seed": sum(
            m["seed"] not in (range(HOPPER_EXAM_SEED, HOPPER_EXAM_SEED + len(HOLDOUT)) if m["rule_group"] == "hopper" else HOLDOUT)
            for m in exam_meta
        ),
        "term_errors": terminology.scan_records(train + exam)["records_with_errors"],
    }
    failed = [item["id"] for item, answer in references if not grade_question(answer, item)["correct"]]
    if failed or any(checks.values()):
        raise ValueError(f"数据自检失败：{checks}；判分失败：{failed[:10]}")
    return {"checks": checks, "strict_passed": len(references), "external": external_check(tq, eq)}


def native_run(seed: int, asc: int):
    from sim.env import SpireEnv

    if seed in HOLDOUT:
        raise ValueError("抽样核对不使用留出种子")
    # 无涅奥遗物的独立夹具，避免改变奖励池或价格。
    run = SpireEnv().reset(seed, ascension=asc, game_version=VERSION, neow_start=False).rm
    assert run is not None
    return run


def canonical_id(s: str) -> str:
    return "".join(c for c in s.split(".")[-1].lower() if c.isalnum())


def db_rarities(kind: str) -> dict[str, str]:
    rows = json.loads((ROOT / f"gamedb/{VERSION}/{kind}.json").read_text())
    result = {canonical_id(row["id"]): row["rarity"] for row in rows}
    if kind == "cards":
        for key, rarity in list(result.items()):
            result.setdefault(key + "card", rarity)
    return result


def ratio_check(hits: int, total: int, target: int) -> Record:
    p = target / 10000
    rate = hits / total
    # 强制阈值单独精确检查；其余用固定五个标准差作可重跑的诊断门槛。
    allowed = 5 * math.sqrt(p * (1 - p) / total)
    if abs(rate - p) > allowed:
        raise ValueError(f"模拟器与概率公式偏差过大：{hits}/{total}，理论 {p:.4f}")
    return {"hits": hits, "total": total, "expected_pct": pct(target), "observed_pct": round(100 * rate, 3)}


def verify_rarity(seed_count: int) -> list[Record]:
    card_rarity = db_rarities("cards")
    result = []
    offsets = (-500, 0, 500, 1000, 1500)
    for asc in (0, 7):
        checks = {offset: {loc: Counter() for loc in RARE_SOURCES} for offset in offsets}
        for seed in range(VERIFY_SEED, VERIFY_SEED + seed_count):
            run = native_run(seed, asc)
            for n in range((offsets[-1] - RESET) // (50 if asc >= 7 else 100) + 1):
                offset = rarity_offset(asc, n)
                if offset in checks:
                    # 只检测店首个攻击位，避免跨牌型候选不足后的稀有度替补。
                    elite = run.clone().dump_card_reward(1, "Elite")[0]["id"]
                    shop = run.clone().dump_shop()["cards"][0]["id"]
                    checks[offset]["精英"][card_rarity[canonical_id(elite)]] += 1
                    checks[offset]["商店"][card_rarity[canonical_id(shop)]] += 1
                card = run.dump_card_reward(1, "Monster")[0]["id"]
                rarity = card_rarity[canonical_id(card)]
                if offset in checks:
                    checks[offset]["普通战"][rarity] += 1
                if rarity == "Rare":
                    break
        for offset, by_source in checks.items():
            for source, cnt in by_source.items():
                rare, uncommon, _ = rarity_odds(asc, source, offset)
                result.append({"asc": asc, "offset": pct(offset), "source": source,
                               "rare": ratio_check(cnt["Rare"], cnt.total(), rare),
                               "uncommon": ratio_check(cnt["Uncommon"], cnt.total(), uncommon)})
    return result


def verify_shops(seed_count: int) -> list[Record]:
    dbs = {key: db_rarities(key) for key in ("cards", "relics", "potions")}
    rarity = {"Common": "普通", "Uncommon": "罕见", "Rare": "稀有", "Shop": "商店专属"}
    rows = defaultdict(list)
    for asc, seed in product((0, 6, 7), range(VERIFY_SEED, VERIFY_SEED + seed_count)):
        inv = native_run(seed, asc).dump_shop()
        assert [len(inv[k]) for k in ("cards", "colorless", "relics", "potions")] == [5, 2, 3, 3]
        assert sum(c["on_sale"] for c in inv["cards"]) == 1
        assert [dbs["cards"][canonical_id(c["id"])] for c in inv["colorless"]] == ["Uncommon", "Rare"]
        assert dbs["relics"][canonical_id(inv["relics"][-1]["id"])] == "Shop"
        assert inv["removal_cost"] == removal(asc, 0)
        for label, key, table in (("本角色牌", "cards", "cards"), ("无色牌", "colorless", "cards"),
                                  ("遗物", "relics", "relics"), ("药水", "potions", "potions")):
            for entry in inv[key]:
                tier = rarity[dbs[table][canonical_id(entry["id"])]]
                sale = entry.get("on_sale", False)
                assert not sale or label == "本角色牌"
                rows[label, tier, sale].append(entry["price"])
    return [{"kind": label, "rarity": tier, "sale": sale, "total": len(values),
             "expected": price_bounds(label, tier, sale), "observed": (min(values), max(values))}
            for (label, tier, sale), values in sorted(rows.items())
            if checked_bounds(values, price_bounds(label, tier, sale))]


def checked_bounds(values: list[int], bounds: tuple[int, int]) -> bool:
    if min(values) < bounds[0] or max(values) > bounds[1]:
        raise ValueError(f"模拟器实测区间 {min(values)}–{max(values)} 超出理论区间 {bounds}")
    return True


def win_fixture(seed: int = VERIFY_SEED):
    import sts2_rs

    native: Any = sts2_rs  # 诊断接口未列入上游类型存根。
    cs = native.build_scenario_state(
        seed=seed, character="Ironclad", deck=["BLUDGEON"] * 5, encounter="SHRINKER_BEETLE_WEAK",
        hp=80, max_hp=80, relics=[], potions=[], ascension=0, game_version=VERSION,
    )
    state = native.state_to_dict(cs)
    state["encounter"][0]["hp"] = 1
    return native.state_from_dict(state)


def resolve_fixture(run, cs, room_type: str):
    run.debug_enter_combat(cs, room_type)
    run.take_action(next(a for a in run.available_actions() if a["action"] == "play_card"))
    assert run.phase() == "card_reward"
    return [canonical_id(x) for x in run.card_reward_option_ids()]


def enter_chest_fixture(run):
    nodes = run.act_map_for(1)
    chests = {(p["col"], p["row"]) for p in nodes if p["point_type"] == "treasure"}
    p, child = next((p, c) for p in nodes for c in p["children"] if c in chests)
    run.debug_place_on_map(1, p["col"], p["row"], [(p["col"], p["row"])], p["row"], p["row"])
    run.take_action({"action": "move", "col": child[0]})


def verify_rooms(seed_count: int) -> list[Record]:
    rarities = db_rarities("cards")
    result = []
    for asc, (room, tier) in product((0, 3), (("普通战", "monster"), ("精英", "elite"), ("首领", "boss"), ("宝箱", None))):
        prices = []
        potion_hits = 0
        for seed in range(VERIFY_SEED, VERIFY_SEED + seed_count):
            run = native_run(seed, asc)
            start, relics = run.gold, set(run.relics())
            if tier is None:
                enter_chest_fixture(run)
            else:
                # 战斗还原携带随机流，战斗与整局使用同一个样本种子。
                ids = resolve_fixture(run, win_fixture(seed), tier)
                assert len(set(ids)) == 3
                if tier == "boss":
                    assert all(rarities[i] == "Rare" for i in ids)
            gained = {canonical_id(x) for x in set(run.relics()) - relics}
            assert len(gained) == int(room in {"精英", "宝箱"})
            # 过滤拾取时额外产金币/药水的遗物，观察基础战利品。
            if gained & {"oldcoin", "phialholster"}:
                continue
            prices.append(run.gold - start)
            potion_hits += bool([p for p in run.potions() if p])
        expected = gold_bounds(room, asc)
        checked_bounds(prices, expected)
        p = None if tier is None else ratio_check(potion_hits, len(prices), potion_odds(room, 0, 0))
        result.append({"room": room, "asc": asc, "total": len(prices), "expected": expected,
                       "observed": (min(prices), max(prices)), "potion": p})
    return result


def unknown_fixture(run, act: int, blocked: bool) -> str:
    nodes = run.act_map_for(act)
    by_coord = {(n["col"], n["row"]): n for n in nodes}
    p, child = next(
        (p, c) for p in nodes for c in p["children"]
        if p["point_type"] != "shop" and by_coord[c]["point_type"] == "unknown"
        and any(by_coord[q]["point_type"] != "shop" for q in by_coord[c]["children"])
    )
    run.debug_place_on_map(act, p["col"], p["row"], [], p["row"], p["row"])
    if blocked:
        run.debug_set_room_type("shop")
    run.take_action({"action": "move", "col": child[0]})
    return {"monster": "普通战", "treasure": "宝箱", "shop": "商店", "event": "事件"}[run.current_room()["room_type"]]


def verify_unknown(seed_count: int) -> list[Record]:
    labels = ("本幕首次", "出事件后禁商店", "连续两个事件后解禁", "连续两个事件后换幕")
    counts = {label: Counter() for label in labels}
    once = unknown_update(UNKNOWN_BASE, "事件", frozenset())
    twice = unknown_update(once, "事件", BLOCK_SHOP)
    targets = (unknown_odds(UNKNOWN_BASE), unknown_odds(once, BLOCK_SHOP),
               unknown_odds(twice), unknown_odds(UNKNOWN_BASE))
    for seed in range(VERIFY_SEED, VERIFY_SEED + seed_count):
        run = native_run(seed, 0)
        first = unknown_fixture(run, 1, False)
        counts[labels[0]][first] += 1
        if first == "事件":
            second = unknown_fixture(run, 1, True)
            counts[labels[1]][second] += 1
            if second == "事件":
                counts[labels[2]][unknown_fixture(run.clone(), 1, False)] += 1
                # 通过正式首领结算换幕，调试地图定位不会重置问号权重。
                run.debug_set_room_type("boss")
                # 调试战斗结算恢复战斗的随机流；使用独立种子，避免按首次事件筛选后的同一个问号随机数被重复使用。
                resolve_fixture(run, win_fixture(seed + 1_000_000), "boss")
                run.take_action({"action": "pick_card_reward", "idx": None})
                for idx, relic in enumerate(run.boss_relic_options()):
                    if canonical_id(relic) not in {"goldencompass", "juzubracelet"}:
                        run.take_action({"action": "pick_boss_relic", "idx": idx})
                        break
                assert run.act_index == 2
                counts[labels[3]][unknown_fixture(run, 2, False)] += 1
    return [{"condition": label, "rooms": {room: ratio_check(counts[label][room], counts[label].total(), p * 100)
                                          for room, p in target.items()}}
            for label, target in zip(labels, targets, strict=True)]


HOPPER_PILES = {"抽牌堆": "draw_pile", "弃牌堆": "discard_pile", "手牌": "hand", "消耗堆": "exhaust_pile"}
HOPPER_VERIFY_SEED = 48000
HOPPER_FIXTURES = {
    "优先罕见、跨两个牌堆、忽略升级": (HopperCard("BATTLE_TRANCE", "弃牌堆"), HopperCard("BLUDGEON", upgraded=True), HopperCard("DEMON_FORM")),
    "普通、稀有、事件并列": (HopperCard("ARMAMENTS"), HopperCard("DEMON_FORM"), HopperCard("DUAL_WIELD", "弃牌堆")),
    "基础与任务并列": (HopperCard("DEFEND_IRONCLAD"), HopperCard("DOWSING", "弃牌堆"), HopperCard("APOTHEOSIS")),
    "先古与注能并列": (HopperCard("APOTHEOSIS"), HopperCard("BLUDGEON", "弃牌堆", imbued=True), HopperCard("DOUBT")),
    "诅咒兜底": (HopperCard("DOUBT"), HopperCard("CLUMSY", "弃牌堆")),
    "仅消耗堆有原牌": (HopperCard("BATTLE_TRANCE", "消耗堆"), HopperCard("BLUDGEON", generated=True), HopperCard("WOUND", "弃牌堆", generated=True)),
}


def hopper_fixture(seed: int, asc: int, cards: tuple[HopperCard, ...], *, hoppers: int = 1, hp: int | None = None):
    import sts2_rs

    native: Any = sts2_rs
    if seed in HOLDOUT:
        raise ValueError("实证不使用评测留出种子")
    cs = native.build_scenario_state(
        seed=seed, character="Ironclad", deck=[c.id + ("+1" if c.upgraded else "") for c in cards],
        encounter="THIEVING_HOPPER_WEAK", monsters=["THIEVING_HOPPER"] * hoppers,
        hp=180, max_hp=180, relics=[], potions=[], ascension=asc, game_version=VERSION,
    )
    raw = native.state_to_dict(cs)
    by_index = {c["stable_idx"]: c for pile in raw["deck"].values() for c in pile}
    raw["deck"] = {name: [] for name in HOPPER_PILES.values()}
    for i, card in enumerate(cards, 1):
        row = by_index[i]
        if card.imbued:
            row.update(enchantment="IMBUED", enchantment_amount=1)
        if card.generated:
            row.setdefault("combat_vars", {})["generated_in_combat"] = 1
        raw["deck"][HOPPER_PILES[card.pile]].append(row)
    if hp is not None:
        raw["encounter"][0]["hp"] = hp
    return native.state_from_dict(raw)


def hopper_native_state(cs) -> Record:
    import sts2_rs

    native: Any = sts2_rs
    return native.state_to_dict(cs)


def verify_hopper(seed_count: int = 240) -> Record:
    samples = []
    for label, cards in HOPPER_FIXTURES.items():
        wanted = hopper_candidates(cards)
        counts = Counter()
        names = {(c.id, c.upgraded): c.name for c in cards}
        for seed in range(HOPPER_VERIFY_SEED, HOPPER_VERIFY_SEED + seed_count):
            cs = hopper_fixture(seed, 0, cards)
            cs.apply_step({"action": "end_turn"})
            stolen = hopper_native_state(cs)["encounter"][0].get("stolen_cards", [])
            assert len(stolen) == bool(wanted)
            counts[names[stolen[0]["id"].removesuffix("_CARD"), stolen[0]["upgraded"]] if stolen else "没有偷牌"] += 1
        assert counts.keys() == ({c.name for c in wanted} or {"没有偷牌"})
        if len(wanted) > 1:
            for card in wanted:
                ratio_check(counts[card.name], seed_count, 10000 // len(wanted))
        samples.append({"setup": label, "position": hopper_position(cards), "counts": dict(counts)})

    # 预先置低敌人生命，保证第一回合之后可击杀；两条分支使用同一偷牌局面。
    cards = (HopperCard("BATTLE_TRANCE", upgraded=True),) + (HopperCard("STRIKE_IRONCLAD"),) * 5
    outcomes = Counter()
    for asc in (0, 8, 9, 10):
        seed = HOPPER_VERIFY_SEED + asc
        run = native_run(seed, asc)
        assert not run.debug_set_master_deck([{"id": c.id, "upgraded": c.upgraded} for c in cards])
        run.debug_enter_combat(hopper_fixture(seed, asc, cards, hp=1), "monster")
        before = run.master_deck_detailed()
        gold = run.gold
        run.take_action({"action": "end_turn"})
        assert len(run.master_deck_detailed()) == len(before) - 1
        kill = run.clone()
        kill.take_action(next(a for a in kill.available_actions() if a["action"] == "play_card" and a["target_index"] == 0))
        assert kill.phase() == "card_reward" and kill.master_deck_detailed() == before[1:] + before[:1]
        assert kill.gold > gold
        outcomes["击杀保留原牌与升级"] += 1
        for _ in range(4):
            run.take_action({"action": "end_turn"})
        assert run.phase() == "card_reward" and run.master_deck_detailed() == before[1:]
        assert run.gold == gold
        assert 180 - run.current_hp == hopper_losses(asc, (0, 0, 0), 5)
        outcomes["逃走永久少一张且无基础金币"] += 1
    stun_rows = []
    for turn, next_move in ((3, "NAB_MOVE"), (4, "ESCAPE_MOVE"), (5, "ESCAPE_MOVE")):
        cs = hopper_fixture(HOPPER_VERIFY_SEED, 9, (HopperCard("BATTLE_TRANCE"),) + (HopperCard("ANGER"),) * 10)
        for _ in range(turn - 1):
            cs.apply_step({"action": "end_turn"})
        for _ in range(5):
            cs.apply_step(next(a for a in cs.legal_actions() if a["action"] == "play"))
        assert hopper_native_state(cs)["encounter"][0]["move_state"] == "STUNNED_MOVE"
        cs.apply_step({"action": "end_turn"})
        assert hopper_native_state(cs)["encounter"][0]["move_state"] == next_move
        last = turn
        while not cs.terminal_value()[0] and last < 6:
            cs.apply_step({"action": "end_turn"})
            last += 1
        assert cs.terminal_value()[0] and last == 5 + int(turn == 5)
        stun_rows.append({"stun_turn": turn, "end_turn": last})
    twin = hopper_fixture(HOPPER_VERIFY_SEED, 0, (HopperCard("BATTLE_TRANCE"), HopperCard("BLUDGEON"), HopperCard("DEMON_FORM")), hoppers=2)
    twin.apply_step({"action": "end_turn"})
    holders = [enemy["stolen_cards"][0]["id"] for enemy in hopper_native_state(twin)["encounter"]]
    assert set(holders) == {"BATTLE_TRANCE", "BLUDGEON"}
    return {"seeds_per_layout": seed_count, "start_seed": HOPPER_VERIFY_SEED, "layouts": samples,
            "run_results": dict(outcomes), "stun": stun_rows,
            "two_hoppers": [HopperCard(cid).name for cid in holders]}


def verify() -> Record:
    import sts2_rs

    native: Any = sts2_rs
    return {"build": native.build_git(), "start_seed": VERIFY_SEED,
            "rarity_runs_per_ascension": 12000, "shop_runs_per_ascension": 3000, "room_runs_per_cell": 2000,
            "unknown_runs": 3000, "rarity": verify_rarity(12000), "shop": verify_shops(3000),
            "room": verify_rooms(2000), "unknown": verify_unknown(3000), "hopper": verify_hopper()}


def build(force: bool = False, run_verify: bool = False) -> Record:
    if OUT.exists() and any(OUT.iterdir()) and not force:
        raise SystemExit(f"{OUT} 非空；重建请加 --force")
    train, exam, references = make_records()
    result = validate(train, exam, references)
    result["distribution"] = summarize(train, exam)
    if run_verify:
        result["verification"] = verify()
    result["qa_rows"], result["exam_rows"] = len(train), len(exam)
    OUT.mkdir(parents=True, exist_ok=True)
    result["sha256"] = {
        "qa.jsonl": write_jsonl(OUT / "qa.jsonl", train),
        "exam.jsonl": write_jsonl(OUT / "exam.jsonl", exam),
    }
    (OUT / "build_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify", action="store_true", help="抽样核对原生模拟器")
    args = parser.parse_args(argv)
    result = build(force=args.force, run_verify=args.verify)
    print(json.dumps({k: v for k, v in result.items() if k not in {"distribution", "verification"}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

