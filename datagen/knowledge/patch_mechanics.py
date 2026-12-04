"""官方公告核对（v0.111.1）里“适合出成理解题”的 27 条 v0.111.0 机制，出成多种作答形式的理解题。

每条机制对应 ``log/公告核对_v0.111.1`` 的一个引擎实测函数（``sim_checks.SIM``，夹具为原生开局或只改敌我数值的建局，
不含状态重建失真实体）。构建时在当前引擎上重跑这些函数，``check`` 与题目金标一致才出题；不一致整条机制不出并报告。

每条机制拆成若干“侧面”（同一局面的不同可问事实，或不同局面）；训练与题库按侧面分开，题库侧面不在训练出现。
训练侧面出自然语言、题库作答协议（JSON）、选择题三种形式；题库侧面按金标类型出一种形式。
"""

from __future__ import annotations

import hashlib
import importlib
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
CHECK_DIR = ROOT / "log/公告核对_v0.111.1"
VERSION = "v0.111.0"


@dataclass
class Facet:
    facet: str
    split: str  # train / exam
    q: str
    a: str
    value: Any
    wrong: list[str] = field(default_factory=list)


@dataclass
class Fact:
    key: str
    sim: str
    title: str
    check: Callable[[Record], bool]
    facets: list[Facet]
    entities: tuple[str, ...] = ()


def _h(*k: object) -> int:
    return int(hashlib.sha256("|".join(map(str, k)).encode()).hexdigest()[:8], 16)


OUTCOMES = ["玩家获胜", "玩家死亡", "战斗继续，双方都存活"]
PILES = ["手牌", "抽牌堆", "弃牌堆", "消耗牌堆"]

FACTS: list[Fact] = [
    Fact(
        "orb_before_doom",
        "G1",
        "回合结束时充能球被动先于玩家自身灾厄结算",
        lambda r: (
            r["enemy3hp"]["phase"] == "Victory"
            and r["enemy3hp"]["player_hp"] == 10
            and r["enemy4hp"]["phase"] == "Defeat"
            and r["enemy4hp"]["enemy_hp"] == 1
        ),
        [
            Facet(
                "enemy3",
                "train",
                "你是故障机器人，生命10，身上有15层灾厄，充能球栏只有1个闪电球（没有集中），唯一的敌人剩3点生命、没有格挡。直接结束回合，结果如何？",
                "玩家获胜。回合结束时闪电球被动先结算，3点伤害打死最后一个敌人，战斗立即胜利；你身上的灾厄排在之后，来不及结算，生命仍是10。",
                "玩家获胜",
                [o for o in OUTCOMES if o != "玩家获胜"],
            ),
            Facet(
                "enemy4",
                "exam",
                "故障机器人生命10、自身灾厄15层，只有1个闪电球（无集中）。唯一的敌人还有4点生命、无格挡。玩家不再行动、直接结束回合，结算完回合结束阶段后结果是哪一项？",
                "玩家死亡。闪电球被动先打3点，敌人剩1点；随后灾厄15层不低于你的10点生命，你死亡。",
                "玩家死亡",
                [o for o in OUTCOMES if o != "玩家死亡"],
            ),
        ],
        ("NEUROSURGE", "ZAP"),
    ),
    Fact(
        "regen_before_doom",
        "P1",
        "再生的回复在回合结束早段结算，先于自身灾厄",
        lambda r: (
            r["hp10_doom12"]["player_hp"] == 15
            and r["hp10_doom12"]["phase"] == "PlayerPlayPhase"
            and r["hp10_doom20"]["phase"] == "Defeat"
        ),
        [
            Facet(
                "doom12",
                "train",
                "你生命10、身上有12层灾厄，喝下再生药水（5层再生）后直接结束回合。回合结束后你的生命是多少？",
                "15点，你活下来了。再生的回复在回合结束早段结算，先回复5点到15；之后灾厄12层低于15点生命，不会致死。",
                15,
            ),
            Facet(
                "doom20",
                "exam",
                "你生命10、自身灾厄20层，喝下再生药水（5层再生）后直接结束回合。结算完回合结束阶段，结果是哪一项？",
                "玩家死亡。再生先回复到15，但灾厄20层不低于15点生命，仍然致死。",
                "玩家死亡",
                [o for o in OUTCOMES if o != "玩家死亡"],
            ),
        ],
        ("REGEN_POTION",),
    ),
    Fact(
        "eidolon",
        "N1",
        "幻景从消耗牌堆打出全部虚无牌，不能打出的虚无牌不打",
        lambda r: (
            sorted(r["t2_piles_after"]["discard_pile"]) == ["DEFILE", "FEAR"]
            and "DAZED" in r["t2_piles_after"]["exhaust_pile"]
            and r["eidolon_pile"] == "exhaust_pile"
            and r["dmg"] == 26
            and r["cost"] == 2
            and r["cost_up"] == 1
        ),
        [
            Facet(
                "which",
                "train",
                "消耗牌堆里有恐惧、玷污、晕眩三张虚无牌，你打出幻景，哪些牌会被打出？",
                "恐惧和玷污。幻景打出消耗牌堆里所有能打出的虚无牌；晕眩不能被打出，留在消耗牌堆。",
                "恐惧和玷污",
                ["恐惧、玷污和晕眩", "只有恐惧", "一张都不打出"],
            ),
            Facet(
                "where",
                "train",
                "幻景把消耗牌堆里的恐惧和玷污打出后，这两张牌接下来在哪个牌堆？",
                "弃牌堆。被幻景打出的牌按正常打出处理，结算后进弃牌堆。",
                "弃牌堆",
                [p for p in PILES if p != "弃牌堆"],
            ),
            Facet(
                "cost_up",
                "train",
                "幻景升级后的耗能是多少？",
                "1点能量（未升级是2点）。",
                1,
            ),
            Facet(
                "dazed",
                "exam",
                "消耗牌堆里有恐惧、玷污和晕眩，打出幻景后，晕眩会被打出吗？",
                "不会。晕眩不能被打出，幻景只打出能打出的虚无牌。",
                False,
            ),
            Facet(
                "dmg",
                "exam",
                "消耗牌堆里有恐惧（7点伤害、1层易伤）、玷污（13点伤害）和晕眩，敌人原本没有易伤也没有格挡。打出幻景后敌人一共掉多少生命？",
                "26点：恐惧先打7点并给1层易伤，玷污再打13×1.5＝19.5，向下取整为19；7＋19＝26。晕眩不打出。",
                26,
            ),
        ],
        ("EIDOLON", "FEAR", "DEFILE", "DAZED"),
    ),
    Fact(
        "times_up",
        "N8",
        "大限已至不再消耗；升级版带保留",
        lambda r: (
            r["pile"] == "discard_pile"
            and r["pile_up"] == "discard_pile"
            and r["dmg"] == 20
            and r["up_retained_after_end_turn"]
        ),
        [
            Facet(
                "pile",
                "train",
                "打出未升级的大限已至后，它进哪个牌堆？",
                "弃牌堆。v0.111.0 的大限已至不再带消耗。",
                "弃牌堆",
                [p for p in PILES if p != "弃牌堆"],
            ),
            Facet(
                "dmg",
                "train",
                "敌人身上有20层灾厄、没有格挡，你没有力量，打出大限已至造成多少伤害？",
                "20点：伤害等于目标身上的灾厄层数。",
                20,
            ),
            Facet(
                "retain",
                "exam",
                "升级后的大限已至留在手里没打，结束回合后它会被弃掉吗？",
                "不会。升级后的大限已至带保留，回合结束留在手里。",
                False,
            ),
        ],
        ("TIMES_UP",),
    ),
    Fact(
        "shatter",
        "D12",
        "打碎带消耗；伤害与激发全部充能球两次不变",
        lambda r: (
            r["pile"] == "exhaust_pile"
            and r["pile_up"] == "exhaust_pile"
            and r["dmg"] == 23
            and r["dmg_up"] == 27
        ),
        [
            Facet(
                "pile",
                "train",
                "打碎打出后进哪个牌堆？",
                "消耗牌堆。v0.111.0 的打碎带消耗。",
                "消耗牌堆",
                [p for p in PILES if p != "消耗牌堆"],
            ),
            Facet(
                "dmg",
                "train",
                "你只有1个闪电球、没有集中，对唯一的无格挡敌人打出未升级的打碎，它一共掉多少生命？",
                "23点：打碎本身7点，再激发全部充能球两次，闪电球激发8点×2＝16；7＋16＝23。",
                23,
            ),
            Facet(
                "dmg_up",
                "exam",
                "你只有1个闪电球（无集中），对唯一的无格挡敌人打出升级后的打碎，敌人一共失去多少生命？",
                "27点：11＋8×2＝27。",
                27,
            ),
        ],
        ("SHATTER", "ZAP"),
    ),
    Fact(
        "synchronize",
        "D2",
        "同步：每种不同的充能球给1（升级2）点本回合集中，不再消耗",
        lambda r: (
            r["focus"] == 2 and r["focus_up"] == 4 and r["pile"] == "discard_pile"
        ),
        [
            Facet(
                "base",
                "train",
                "你有闪电球和冰霜球各一个，打出未升级的同步，本回合集中增加多少？",
                "2点：每有一种不同的充能球就获得1点本回合集中，两种共2点。",
                2,
            ),
            Facet(
                "pile",
                "train",
                "同步打出后进哪个牌堆？",
                "弃牌堆。v0.111.0 的同步不再带消耗。",
                "弃牌堆",
                [p for p in PILES if p != "弃牌堆"],
            ),
            Facet(
                "up",
                "exam",
                "充能球栏里有一个闪电球和一个冰霜球，打出升级后的同步，本回合获得几点集中？",
                "4点：每种不同的充能球2点，两种共4点。",
                4,
            ),
        ],
        ("SYNCHRONIZE",),
    ),
    Fact(
        "hyperbeam",
        "D1",
        "超能光束只失去本回合集中",
        lambda r: (
            r["focus_after_play"] == -3 and r["focus_next_turn"] == 0 and r["dmg"] == 24
        ),
        [
            Facet(
                "after",
                "train",
                "你原本没有集中，打出超能光束后，本回合集中是多少？",
                "−3：超能光束让你在本回合失去3点集中。",
                -3,
            ),
            Facet(
                "next",
                "exam",
                "原本0点集中，打出超能光束后结束回合，下个回合开始时你的集中是多少？",
                "0：超能光束只失去本回合的集中，下回合恢复。",
                0,
            ),
        ],
        ("HYPERBEAM",),
    ),
    Fact(
        "scrape",
        "D11",
        "刮削按含临时修正的实际费用判断是否丢弃",
        lambda r: r["hand_after"] == ["DEFEND_DEFECT"] * 4,
        [
            Facet(
                "pounce",
                "train",
                "先打出猛扑（你的下一张技能牌耗能变为0），再打出刮削抽到4张防御，这4张防御会被丢弃吗？",
                "不会，全部留在手里。刮削看抽到的牌当前的实际耗能，猛扑让下一张技能变0费，所以防御都算0费，不丢弃。",
                False,
            ),
        ],
        ("SCRAPE", "POUNCE"),
    ),
    Fact(
        "rocket_punch",
        "D5",
        "火箭飞拳：每生成一张状态牌费用减1，直到打出",
        lambda r: r["cost_before"] == 2 and r["cost_after_1_status"] == 1,
        [
            Facet(
                "one",
                "train",
                "手里有一张2费的火箭飞拳，你生成了1张状态牌，它现在耗能多少？",
                "1点：每生成一张状态牌，它的耗能减少1，直到打出为止。",
                1,
            ),
        ],
        ("ROCKET_PUNCH",),
    ),
    Fact(
        "fuel",
        "D3",
        "燃料不再抽牌，升级改为多1能量",
        lambda r: (
            r["fuel_energy"] == 1
            and r["fuel_hand_delta"] == -1
            and r["fuel_energy+"] == 2
            and r["fuel_hand_delta+"] == -1
        ),
        [
            Facet(
                "base",
                "train",
                "打出一张未升级的燃料会得到什么？会抽牌吗？",
                "获得1点能量，不抽牌。",
                "获得1点能量，不抽牌",
                ["获得1点能量并抽1张牌", "抽2张牌", "获得2点能量并抽1张牌"],
            ),
            Facet(
                "up",
                "exam",
                "打出一张燃料+（升级后的燃料）获得几点能量？",
                "2点能量，不抽牌。",
                2,
            ),
        ],
        ("FUEL", "COMPACT"),
    ),
    Fact(
        "expertise",
        "S1",
        "独门技术：抽2（升级3）张，这些牌本回合获得保留",
        lambda r: r["hand_after"] == 2 and r["hand_after+"] == 3,
        [
            Facet(
                "base",
                "train",
                "手里只有一张独门技术，打出它后手牌有几张？",
                "2张：独门技术抽2张牌，这些牌在本回合获得保留。",
                2,
            ),
            Facet(
                "up",
                "exam",
                "手里只有一张升级后的独门技术，打出后手里有几张牌？",
                "3张：升级后抽3张。",
                3,
            ),
        ],
        ("EXPERTISE",),
    ),
    Fact(
        "outbreak",
        "S2",
        "毒性爆发：施毒后中毒立即触发一次",
        lambda r: (
            r["dmg"] == 9
            and r["poison_left"] == 8
            and r["dmg+"] == 12
            and r["poison_left+"] == 11
        ),
        [
            Facet(
                "base",
                "train",
                "对没有中毒、没有格挡的敌人打出未升级的毒性爆发，敌人立刻掉多少生命？之后还剩几层中毒？",
                "立刻掉9点，剩8层中毒：给予9层中毒后立即触发一次中毒，触发后层数减1。",
                {"掉血": 9, "剩余中毒": 8},
            ),
            Facet(
                "up",
                "exam",
                "敌人原本没有中毒和格挡，你打出升级后的毒性爆发。敌人立刻失去多少生命、剩几层中毒？",
                "立刻失去12点，剩11层中毒。",
                {"掉血": 12, "剩余中毒": 11},
            ),
        ],
        ("OUTBREAK",),
    ),
    Fact(
        "well_laid_plans",
        "S3",
        "计划妥当：回合结束不弃手牌",
        lambda r: (
            r["strikes_kept_in_hand"] == 3 and r["cost"] == 2 and r["cost_up"] == 1
        ),
        [
            Facet(
                "keep",
                "train",
                "打出计划妥当后手里还有3张打击，结束回合时这3张会被弃掉吗？",
                "不会，3张都留到下回合：计划妥当让你回合结束时不再丢弃手牌。",
                False,
            ),
            Facet(
                "cost",
                "train",
                "未升级的计划妥当耗能多少？",
                "2点能量。",
                2,
            ),
            Facet(
                "cost_up",
                "exam",
                "升级后的计划妥当耗能多少？",
                "1点能量。",
                1,
            ),
        ],
        ("WELL_LAID_PLANS",),
    ),
    Fact(
        "tracking",
        "S7",
        "跟踪：虚弱敌人受到的攻击伤害增加50%",
        lambda r: r["strike6_vs_weak"] == 9,
        [
            Facet(
                "strike",
                "train",
                "打出跟踪后，对处于虚弱、没有格挡的敌人打出一张6点伤害的打击，造成多少伤害？",
                "9点：6×1.5＝9。",
                9,
            ),
            Facet(
                "percent",
                "exam",
                "跟踪生效时，处于虚弱的敌人受到的攻击伤害增加百分之多少？只写数字。",
                "50。",
                50,
            ),
        ],
        ("TRACKING",),
    ),
    Fact(
        "regalite",
        "R1",
        "君王矿石：每回合第一次生成牌才给4点格挡",
        lambda r: r["block_after_3_creates"] == 4,
        [
            Facet(
                "three",
                "train",
                "带着君王矿石，同一回合你生成了3次牌，共获得多少格挡？",
                "4点：只有每回合第一次生成牌时给4点格挡。",
                4,
            ),
            Facet(
                "second",
                "exam",
                "持有君王矿石，同一回合第二次生成牌时还会获得格挡吗？",
                "不会，只有每回合第一次生成牌才给格挡。",
                False,
            ),
        ],
        ("REGALITE", "COLLISION_COURSE"),
    ),
    Fact(
        "guiding_star",
        "R2",
        "引导之星：抽牌改到下回合",
        lambda r: (
            r["playable_with_1_star"]
            and r["hand_after_play"] == 0
            and r["hand_next_turn"] == 7
        ),
        [
            Facet(
                "now",
                "train",
                "手里只有一张引导之星，打出它的那一刻抽几张牌？",
                "0张：引导之星的抽牌在下个回合。",
                0,
            ),
            Facet(
                "next",
                "exam",
                "本回合打出未升级的引导之星，下个回合开始时你手里有几张牌（正常每回合抽5张）？",
                "7张：正常抽5张，再加引导之星的2张。",
                7,
            ),
        ],
        ("GUIDING_STAR",),
    ),
    Fact(
        "diamond_diadem",
        "A5",
        "钻石头冠：开局20格挡，第2回合开始不清格挡",
        lambda r: r["t1_block"] == 20 and r["t2_block"] == 8 and r["t3_block"] == 0,
        [
            Facet(
                "start",
                "train",
                "带着钻石头冠进入战斗，第1回合开始时你有多少格挡？",
                "20点。",
                20,
            ),
            Facet(
                "t3",
                "train",
                "钻石头冠留下的格挡，到第3回合开始时还在吗？",
                "不在了：它只让格挡在第2回合开始时不被移除，第3回合开始照常清零。",
                False,
            ),
            Facet(
                "t2",
                "exam",
                "持有钻石头冠，第1回合你没有出牌，结束回合后被敌人打了12点，第2回合开始时你还有多少格挡？",
                "8点：开局20点格挡挡掉12点，剩8点；第2回合开始时格挡不被移除。",
                8,
            ),
        ],
        ("DIAMOND_DIADEM",),
    ),
    Fact(
        "toasty_mittens",
        "A15",
        "烘焙手套：回合开始由玩家从手牌选1张消耗并获得1点力量",
        lambda r: (
            r["t1_pending_kind"] == "exhaust_from_hand"
            and r["t1_strength"] == 1
            and r["t2_strength"] == 2
        ),
        [
            Facet(
                "who",
                "train",
                "烘焙手套在回合开始时消耗哪张牌？",
                "由你自己从手牌里选1张消耗，然后获得1点力量。",
                "由玩家从手牌中选1张",
                [
                    "自动消耗抽牌堆顶的牌",
                    "随机消耗手牌中的1张",
                    "自动消耗手牌最左边的牌",
                ],
            ),
            Facet(
                "t1",
                "train",
                "带着烘焙手套，第1回合开始结算后你有几点力量？",
                "1点。",
                1,
            ),
            Facet(
                "t2",
                "exam",
                "持有烘焙手套、没有其他力量来源，第2回合开始结算完后你有几点力量？",
                "2点：每回合开始消耗1张手牌并获得1点力量，两回合共2点。",
                2,
            ),
        ],
        ("TOASTY_MITTENS",),
    ),
    Fact(
        "ambergris",
        "A1b",
        "龙涎香：回复50%最大生命并额外进行一个回合",
        lambda r: r["heal"] == 40 and r["round_after_end_turn"] == 1,
        [
            Facet(
                "heal",
                "train",
                "你生命30/80，在战斗中喝下龙涎香，回复多少生命？",
                "40点：回复最大生命的50%。",
                40,
            ),
            Facet(
                "turn",
                "exam",
                "战斗中喝下龙涎香后结束回合，敌人会先行动吗？",
                "不会：龙涎香让你额外进行一个回合，结束回合后仍轮到你。",
                False,
            ),
        ],
        ("AMBERGRIS",),
    ),
    Fact(
        "history_course",
        "V1",
        "历史课只重复上回合最后打出的攻击牌",
        lambda r: r["t2_enemy_dmg_taken"] == 6 and r["t2_block"] == 0,
        [
            Facet(
                "which",
                "train",
                "带着历史课，第1回合你先打出打击、再打出防御。第2回合开始时历史课打出哪张牌的复制品？",
                "打击：历史课只复制你上一回合最后打出的攻击牌，防御不是攻击牌。",
                "打击",
                ["防御", "不打出任何牌", "打击和防御各一张"],
            ),
            Facet(
                "dmg",
                "exam",
                "持有历史课，第1回合先打打击（6点）再打防御。第2回合开始时历史课的复制品对无格挡敌人造成多少伤害？",
                "6点：复制的是打击。",
                6,
            ),
        ],
        ("HISTORY_COURSE",),
    ),
    Fact(
        "emotion_chip_cables",
        "B36",
        "情感芯片触发的被动也吃镀金缆线加成",
        lambda r: (
            r["EMOTION_CHIP+GOLD_PLATED_CABLES"]["enemy_dmg_total"] == 12
            and r["EMOTION_CHIP"]["enemy_dmg_total"] == 6
        ),
        [
            Facet(
                "both",
                "train",
                "你只有1个闪电球（无集中），带着情感芯片和镀金缆线，这回合结束时被敌人打掉了生命。从这回合结束到下回合开始，闪电球被动共对敌人造成多少伤害？",
                "12点：回合结束被动3点，镀金缆线让最右侧的球多触发一次再3点；下回合开始情感芯片触发被动，同样吃镀金缆线加成，再3＋3。",
                12,
            ),
            Facet(
                "chip",
                "exam",
                "只有1个闪电球（无集中），只带情感芯片、没有镀金缆线，这回合结束时你被打掉了生命。从回合结束到下回合开始，闪电球被动共造成多少伤害？",
                "6点：回合结束3点，下回合开始情感芯片再触发一次3点。",
                6,
            ),
        ],
        ("EMOTION_CHIP", "GOLD_PLATED_CABLES"),
    ),
    Fact(
        "cruelty_osty",
        "B33",
        "残酷对奥斯提的攻击也生效",
        lambda r: (
            r["poke_vs_vuln_with_cruelty"] == 10 and r["poke_vs_vuln_without"] == 9
        ),
        [
            Facet(
                "with",
                "train",
                "敌人有易伤、没有格挡，你已经打出未升级的残酷，再打出戳击（奥斯提造成6点伤害），造成多少伤害？",
                "10点：易伤1.5倍再加残酷的25%，6×1.75＝10.5，向下取整为10；残酷对奥斯提的攻击同样生效。",
                10,
            ),
        ],
        ("CRUELTY", "POKE"),
    ),
    Fact(
        "lamp_artifact",
        "B22",
        "不安油灯被人工制品抵消时不算用掉",
        lambda r: r["after_first"] == {} and r["after_second"].get("WEAK") == 2,
        [
            Facet(
                "first",
                "train",
                "持有不安油灯，敌人有1层人工制品。你打出第一张中和（给予1层虚弱）被人工制品抵消，不安油灯的翻倍算用掉了吗？",
                "没有：效果被人工制品抵消时不算用掉，下一张给负面状态的牌仍会翻倍。",
                False,
            ),
            Facet(
                "second",
                "exam",
                "持有不安油灯，敌人有1层人工制品。你连续打出两张未升级的中和（各给予1层虚弱），第一张被人工制品抵消。第二张之后敌人身上有几层虚弱？",
                "2层：第一张被抵消，油灯没用掉；第二张的虚弱翻倍为2层。",
                2,
            ),
        ],
        ("UNSETTLING_LAMP", "NEUTRALIZE"),
    ),
    Fact(
        "juggling_uproar",
        "B26",
        "杂耍复制第3张攻击牌本身",
        lambda r: r["added_to_hand"] == ["UPROAR"],
        [
            Facet(
                "copy",
                "train",
                "杂耍生效时，你本回合打出的第3张攻击牌是骚动，它随机打出了抽牌堆里的痛击。杂耍加入手牌的是哪张牌的复制品？",
                "骚动：杂耍复制第3张攻击牌本身，不复制它打出的痛击。",
                "骚动",
                ["痛击", "骚动和痛击各一张", "不加入任何牌"],
            ),
        ],
        ("JUGGLING", "UPROAR", "BASH"),
    ),
    Fact(
        "expose_hand_drill",
        "B28",
        "暴露去除格挡也触发手钻",
        lambda r: r["ep_delta"].get("VULNERABLE") == 4 and r["enemy_block_after"] == 0,
        [
            Facet(
                "trigger",
                "train",
                "持有手钻，敌人有10点格挡，你打出暴露去除它的格挡，手钻会触发吗？",
                "会：暴露去掉格挡也算突破格挡，手钻再给2层易伤。",
                True,
            ),
            Facet(
                "vuln",
                "exam",
                "持有手钻，敌人原本有10点格挡、没有易伤。打出未升级的暴露后，敌人身上共有几层易伤？",
                "4层：暴露给2层，突破格挡触发手钻再给2层。",
                4,
            ),
        ],
        ("EXPOSE", "HAND_DRILL"),
    ),
    Fact(
        "enfeeble_misery",
        "B34",
        "弱化之触经苦难扩散到有人工制品的敌人，不再留下力量",
        lambda r: (
            r["after_misery"][1] == {} and r["next_turn"][1].get("STRENGTH", 0) <= 2
        ),
        [
            Facet(
                "artifact",
                "train",
                "两个敌人，第二个有1层人工制品。你对第一个打出弱化之触，再用苦难把负面效果扩散出去；人工制品抵消后，第二个敌人下回合会因此多出力量吗？",
                "不会：被人工制品抵消后不会留下额外力量。",
                False,
            ),
        ],
        ("ENFEEBLING_TOUCH", "MISERY"),
    ),
    Fact(
        "axebot",
        "E3b",
        "巨斧机器人每次重生最大生命＋10",
        lambda r: r["after_kill_1"][0][2] == 88 and r["after_kill_2"][0][2] == 93,
        [
            Facet(
                "first",
                "train",
                "进阶0，巨斧机器人（最大生命78）被打死后第一次重生，新的最大生命是多少？",
                "88点。",
                88,
            ),
            Facet(
                "second",
                "exam",
                "进阶0，巨斧机器人第二次重生后的最大生命是多少？",
                "93点。",
                93,
            ),
        ],
        ("AXEBOT",),
    ),
]


def _run(key: str) -> tuple[str, Any]:
    sys.path.insert(0, str(CHECK_DIR))
    try:
        sim_checks = importlib.import_module("sim_checks")
        return key, sim_checks.SIM[key](VERSION)
    except Exception as exc:  # noqa: BLE001 — 失败本身是要报告的结果
        return key, {"error": f"{type(exc).__name__}: {exc}"}


def verify(workers: int = 16) -> tuple[list[Fact], list[Record]]:
    """在当前引擎上重跑实测；返回通过的机制与不一致清单。"""
    keys = sorted({f.sim for f in FACTS})
    with Pool(min(workers, len(keys))) as pool:
        results = dict(pool.map(_run, keys))
    good, bad = [], []
    for f in FACTS:
        r = results.get(f.sim) or {}
        try:
            ok = "error" not in r and f.check(r)
        except (KeyError, IndexError, TypeError):
            ok = False
        if ok:
            good.append(f)
        else:
            bad.append({"key": f.key, "sim": f.sim, "observed": str(r)[:400]})
    return good, bad
