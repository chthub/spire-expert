"""v0.111.0 七种侵蚀与二十二种附魔；生产规则、中文目录及公开夹具。

不依赖 terms 的目录或生成入口。只有实际执行的案例标记 engine_checked；
源码定位与算术派生分别登记，不将本地化描述当作运行证据。
"""

from __future__ import annotations

import json
from copy import deepcopy
from functools import lru_cache
from typing import Any

import sts2_rs

from datagen.knowledge import source
from datagen.knowledge.lean_checks import VERSION, _action, _wire

Record = dict[str, Any]
CORE, CONTENT = source.CORE, source.CONTENT
HOOKS = CORE + "enchantment_hooks.rs"
ENCHANT = CONTENT + "enchantments.rs"
MONSTER = CORE + "monster_power_effects.rs"
COMBAT = CORE + "combat_loop.rs"
SEED = 228
ENGINE: Any = sts2_rs


@lru_cache(maxsize=128)
def _cite(path: str, start: int, end: int) -> Record:
    item = source._source(path, start, end)
    if not item["code"].strip():
        raise ValueError(f"生产来源为空：{path}:{start}-{end}")
    return {"path": path, "start_line": start, "end_line": end, "quote": item["code"]}


def _catalog(kind: str) -> list[Record]:
    path = source.ROOT / f"gamedb/raw/codex_entities/{VERSION}/zhs/{kind}.json"
    rows = json.loads(path.read_text())
    if len(rows) != (7 if kind == "afflictions" else 22):
        raise ValueError(f"目标版本修饰目录数量变化：{kind}")
    return rows


def _choice(question: str, correct: str, *wrong: str) -> Record:
    if len(wrong) != 3 or len({correct, *wrong}) != 4:
        raise ValueError("闭卷题必须有四个不同选项")
    return {
        "question": question,
        "choices": dict(zip("ABCD", (correct, *wrong), strict=True)),
        "answer": "A",
    }


def _specs() -> dict[str, Record]:
    """每个事实独立出三个训练问法；以下文字仅描述玩家规则。"""
    specs: dict[str, Record] = {}

    def add(
        kind: str,
        ident: str,
        facts: list[tuple[str, str]],
        spans: list[tuple[str, int, int]],
        exam: Record,
    ) -> None:
        specs[f"{kind}/{ident}"] = {
            "facts": facts,
            "sources": [_cite(*s) for s in spans],
            "exam": [exam],
        }

    add(
        "afflictions",
        "BOUND",
        [
            (
                "魂缚的打出限制",
                "魂缚锁链存在时，每回合最多开始打出1张魂缚牌；手动打出与自动打出都受此限制。其他没有魂缚的牌不受这项限制。",
            ),
            (
                "魂缚的施加和消失",
                "魂缚锁链使每回合抽到的、原本没有侵蚀的前若干张牌获得魂缚，数量等于魂缚锁链层数；已有其他侵蚀的牌跳过。魂缚锁链仍存在时，玩家回合结束会清除所有牌上的魂缚，下回合重新计算。魂缚牌标出的层数不增加每回合可打出的张数。",
            ),
        ],
        [
            (CORE + "lib.rs", 9558, 9588),
            (COMBAT, 3263, 3290),
            (COMBAT, 11679, 11690),
            (COMBAT, 11738, 11760),
        ],
        {
            "question": "魂缚锁链仍存在，本回合已经打出1张魂缚牌；没有其他限制，还能再打出几张魂缚牌？",
            "answer": 0,
        },
    )
    add(
        "afflictions",
        "ENTANGLED",
        [
            (
                "缠身的费用",
                "缠结存在时，带缠身的牌额外支付等于缠结层数的能量；通常1层缠结使费用增加1。额外费用取决于缠结层数，不取决于缠身牌标出的侵蚀层数。",
            ),
            (
                "缠身的范围和结束",
                "缠结会使没有其他侵蚀的攻击牌获得缠身，之后新加入战斗的同类攻击牌也会获得缠身。已有其他侵蚀的攻击牌不会被替换。缠结在玩家回合结束时移除，牌上的缠身随之清除，费用恢复。",
            ),
        ],
        [
            (MONSTER, 889, 944),
            (CORE + "hooks.rs", 6166, 6188),
            (CORE + "hooks.rs", 8222, 8245),
        ],
        {
            "question": "没有其他费用修正，原本1费的攻击牌带缠身，角色有2层缠结；现在打出需几点能量？",
            "answer": 3,
        },
    )
    add(
        "afflictions",
        "GALVANIZED",
        [
            (
                "流电侵蚀的触发和格挡",
                "带流电侵蚀的牌效果结算后，每个仍存活且持有流电能力的敌人分别对你造成等于其流电能力层数的伤害；这份伤害能被格挡吸收，不受力量、虚弱或易伤修正。伤害量取决于敌人的能力层数。",
            ),
            (
                "流电侵蚀的施加与持续",
                "电球头使能力牌获得流电侵蚀，之后新加入战斗且没有其他侵蚀的能力牌也会获得流电。同种流电侵蚀可以叠加；已有其他侵蚀时不会被流电替换。施加者死亡不会立即清除牌上的流电，但没有仍存活的流电施加者就不会再触发这份伤害。",
            ),
        ],
        [(MONSTER, 969, 984), (MONSTER, 1126, 1200), (CORE + "hooks.rs", 17369, 17403)],
        {
            "question": "只有1个仍存活的敌人持有6层流电能力，你有4格挡；打出带流电的能力牌且其自身不改变生命或格挡，无其他效果，损失多少生命？",
            "answer": 2,
        },
    )
    add(
        "afflictions",
        "HEXED",
        [
            (
                "邪咒与虚无",
                "恶咒仍存在时，带邪咒侵蚀的牌拥有虚无：玩家回合结束时仍留在手中的这些牌会被消耗；正常打出不会仅因虚无而消耗。邪咒上标出的数字不表示持续回合数。",
            ),
            (
                "邪咒的施加和解除",
                "恶咒使原本没有侵蚀的牌获得邪咒，新加入战斗且没有侵蚀的牌同样受影响。已有其他侵蚀的牌不被替换。施加恶咒的幽灵骑士死亡、恶咒被移除后，相应邪咒会清除，邪咒赋予的虚无也随之消失。",
            ),
        ],
        [
            (MONSTER, 1080, 1120),
            (COMBAT, 9390, 9406),
            (CONTENT + "monsters/act3_glory.rs", 385, 427),
        ],
        _choice(
            "恶咒仍存在，手中一张邪咒牌没有被打出，且无其他去向修正；玩家回合结束时它去哪里？",
            "消耗堆",
            "弃牌堆",
            "抽牌堆顶",
            "继续留在手牌",
        ),
    )
    add(
        "afflictions",
        "RINGING",
        [
            (
                "昏眩牌的打出限制",
                "昏眩状态存在时，如果本回合已经开始打出过任何1张牌，其他带昏眩侵蚀的牌就不能再打出；手动与自动打出都计数。这项限制只阻止带昏眩侵蚀的牌。",
            ),
            (
                "昏眩的范围和解除",
                "昏眩状态使没有其他侵蚀的牌获得昏眩，之后新加入战斗的无侵蚀牌也受影响。已有其他侵蚀的牌保留原侵蚀，所以可能仍可继续打出。昏眩状态在玩家回合结束时移除，并清除牌上的昏眩。",
            ),
        ],
        [
            (MONSTER, 1033, 1057),
            (COMBAT, 11785, 11818),
            (CORE + "hooks.rs", 8247, 8272),
        ],
        _choice(
            "昏眩状态存在，本回合已打出1张牌；剩下两张牌一张有昏眩，另一张因已有其他侵蚀而没有昏眩，资源充足且无其他限制，哪张还能打出？",
            "没有昏眩的那张牌",
            "只有昏眩牌",
            "两张都能打出",
            "两张都不能打出",
        ),
    )
    add(
        "afflictions",
        "SMOG",
        [
            (
                "烟雾的施加时机",
                "烟雾弥漫存在时，每次技能牌结算完，所有尚无侵蚀的技能牌获得烟雾；本回合已开始打出技能后，新加入战斗的无侵蚀技能牌也会获得烟雾。已经带有其他侵蚀的技能牌保留原侵蚀。",
            ),
            (
                "烟雾的限制和消失",
                "烟雾弥漫存在时，带烟雾的牌不能打出；没有烟雾的攻击牌、能力牌以及因其他侵蚀而未沾上烟雾的技能牌不受这一限制。玩家回合结束会清除所有牌上的烟雾，下回合可重新打出第一张无侵蚀技能牌。",
            ),
        ],
        [(MONSTER, 748, 758), (MONSTER, 778, 866), (COMBAT, 11764, 11776)],
        _choice(
            "烟雾弥漫存在，刚打出第一张技能；另一张技能此前已有污染侵蚀，没有烟雾，能量足够且无其他限制，能否打出？",
            "能，烟雾不会替换已有污染",
            "不能，所有技能都被直接禁止",
            "必须先打出攻击才可以",
            "只能在下场战斗打出",
        ),
    )
    add(
        "afflictions",
        "TAINTED",
        [
            (
                "污染侵蚀的范围和数量",
                "活力火花使技能牌获得污染侵蚀；新加入战斗的无侵蚀技能牌也会获得污染。污染侵蚀可以叠加，活力火花层数改变时，相关牌上的污染数量会同步变化。",
            ),
            (
                "污染侵蚀的触发与状态",
                "打出带污染侵蚀的技能牌后，每个仍存活且持有活力火花的敌人分别使你获得等于其活力火花层数的污染状态；牌上的污染侵蚀不会因打出而消失。污染状态使你每段受到的普通攻击伤害在其他乘法修正之前增加相应层数，格挡仍能吸收；敌方回合结束时移除污染状态。",
            ),
            (
                "污染侵蚀的解除",
                "活力火花被移除时会清除牌上的污染侵蚀；这和敌方回合结束时清除角色的污染状态是两件事。没有仍存活的活力火花施加者时，打出带污染的牌不会再靠该能力增加污染状态。",
            ),
        ],
        [
            (MONSTER, 570, 675),
            (MONSTER, 1210, 1234),
            (CORE + "hooks.rs", 16104, 16148),
            (CORE + "hooks.rs", 3840, 3855),
            (CORE + "hooks.rs", 8305, 8332),
        ],
        {
            "question": "只有1个敌人持有2层活力火花，且在全部技能结算期间持续存活；你原本无污染，连续打出3张污染技能且无其他效果，会得到几层污染状态？",
            "answer": 6,
        },
    )

    eligibility = {
        "SHARP": "只能选攻击牌。",
        "MOMENTUM": "只能选攻击牌。",
        "CORRUPTED": "只能选攻击牌。",
        "VIGOROUS": "只能选攻击牌。",
        "INSTINCT": "只能选攻击牌。",
        "ROYALLY_APPROVED": "只能选攻击牌或技能牌。",
        "IMBUED": "只能选技能牌。",
        "SPIRAL": "只能选基础稀有度、带打击或防御标签的牌。",
        "GOOPY": "只能选带防御标签的牌。",
        "NIMBLE": "只能选能够提供格挡的牌。",
        "SOULS_POWER": "只能选自身带消耗的牌。",
        "SLITHER": "不能选能量费用为任意值的牌。",
    }

    def enchant(
        ident: str,
        facts: list[tuple[str, str]],
        spans: list[tuple[str, int, int]],
        exam: Record,
    ) -> None:
        eligible = (
            "附魔通常只能赋予可打出的卡牌，不能选状态、诅咒或任务牌；已经带有附魔的牌不能再获得第二种或再次叠加相同附魔。"
            + eligibility.get(ident, "除此之外没有额外牌型限制。")
        )
        add(
            "enchantments",
            ident,
            [*facts, ("附魔目标与叠加", eligible)],
            [(ENCHANT, 57, 110), *spans],
            exam,
        )

    enchant(
        "ADROIT",
        [
            (
                "伶俐的触发和数值",
                "每次打出这张牌、牌自身效果结束后，伶俐再提供等于其层数的格挡。这次格挡也受敏捷、脆弱等格挡修正影响；它不会增加能量费用。",
            )
        ],
        [(HOOKS, 765, 773), (CORE + "card_effects.rs", 596, 599)],
        {
            "question": "伶俐层数4，打出的牌自身不提供格挡，没有敏捷、脆弱或其他修正，附魔额外提供几点格挡？",
            "answer": 4,
        },
    )
    enchant(
        "CLONE",
        [
            (
                "克隆的休息处效果",
                "持有佩尔的增生组织时，休息处会提供克隆选项。一次克隆会把牌组中每一张已有克隆附魔的牌各复制1张加入牌组；复制品保留升级和克隆附魔。这次新复制出的牌要等到下次休息处克隆时才会被复制。",
            )
        ],
        [
            (CORE + "runstate.rs", 3920, 3942),
            (CONTENT + "relics/shop_event.rs", 4262, 4270),
        ],
        {
            "question": "持有佩尔的增生组织，完整牌组原有3张带克隆附魔的牌，在休息处选择一次克隆，且无其他效果，操作后共有几张带克隆的牌？",
            "answer": 6,
        },
    )
    enchant(
        "CORRUPTED",
        [
            (
                "腐化的增伤",
                "腐化先将这张牌自身的攻击伤害增加50%，再加力量等外部加法，之后计算虚弱、易伤等乘法并在末尾取整；力量部分不会因此乘以1.5。倍率不随附魔层数增加。",
            ),
            (
                "腐化的代价和时机",
                "每次这张牌自身效果结束后，你受到2点无法被格挡抵消的伤害；这份自伤不受力量、虚弱、易伤或腐化自身的增伤影响，其他生命损失修正仍可影响它。",
            ),
        ],
        [(HOOKS, 161, 173), (CORE + "hooks.rs", 12561, 12588), (HOOKS, 749, 765)],
        {
            "question": "腐化攻击牌基础伤害10，无力量、虚弱、易伤或其他修正，目标无格挡，造成多少攻击伤害？",
            "answer": 15,
        },
    )
    enchant(
        "GLAM",
        [
            (
                "华彩的重放次数和恢复",
                "每场战斗第一次打出这张牌时额外重放1次，之后不再额外重放；下一场战斗恢复。额外次数固定为1，不随附魔层数增加。重放不再次支付手动出牌的能量费用，战斗结束时停止尚未执行的重放。",
            )
        ],
        [
            (HOOKS, 220, 235),
            (HOOKS, 848, 868),
            (COMBAT, 7663, 7665),
            (COMBAT, 10319, 10324),
        ],
        {
            "question": "同一场战斗先后手动打出同一张华彩牌2次，各次结算及所有重放期间战斗均持续，无其他重放效果，牌的效果总共执行几次？",
            "answer": 3,
        },
    )
    enchant(
        "GOOPY",
        [
            (
                "黏糊的消耗和初值",
                "黏糊使牌获得消耗。通常刚附魔时层数为1，此时不会额外增加格挡；若已有更高层数，额外格挡为层数减1。",
            ),
            (
                "黏糊的成长时机和持续",
                "这张牌每次效果全部结束后，黏糊层数增加1，因此本次打出先用原有格挡，下一次才享受新增的1点格挡。这份成长会保留到主牌组，之后的战斗仍有效；格挡加成会继续受其他格挡修正影响。",
            ),
        ],
        [
            (ENCHANT, 160, 164),
            (HOOKS, 193, 201),
            (HOOKS, 848, 876),
            (CONTENT + "run_bridge.rs", 1111, 1135),
        ],
        {
            "question": "基础5格挡的防御牌刚获得1层黏糊；本次打出被重放1次，两次结算期间战斗均持续，无其他格挡修正，两次合计获得几点格挡？",
            "answer": 11,
        },
    )
    enchant(
        "IMBUED",
        [
            (
                "注能的时间、费用和去向",
                "每场战斗第一个玩家回合，开始的抽牌和回合开始效果之后，注能牌会自动打出；已抽进手牌的注能牌同样会打出。此次自动打出不支付通常的能量费用，也不会仅因注能而消耗，最终仍按牌自身效果决定去向。后续回合不会再次靠注能自动打出；战斗已经结束时不继续自动打出。",
            )
        ],
        [(HOOKS, 391, 420), (HOOKS, 429, 445), (HOOKS, 462, 499), (COMBAT, 1433, 1461)],
        _choice(
            "注能防御在开战第一个玩家回合自动打出，牌本身无消耗且无其他去向效果，它结算后通常去哪？",
            "弃牌堆",
            "必定消耗",
            "主牌组永久移除",
            "不结算而留在抽牌堆",
        ),
    )
    enchant(
        "INKY",
        [
            (
                "墨影的虚弱与版本数值",
                "墨影小刀在攻击结束后使目标获得1层虚弱；对全体敌人攻击时，对攻击结束后仍可命中的每个敌人施加。虚弱仍会被人工制品等效果阻挡。本版本的墨影不额外增加小刀的伤害。",
            ),
            (
                "墨影的作用范围",
                "墨影通常随墨之刃生成的小刀出现。小刀会触发墨影的虚弱；其他牌即使带有墨影，也不会因此自动施加虚弱。",
            ),
        ],
        [
            (HOOKS, 103, 142),
            (ENCHANT, 288, 301),
            (CONTENT + "cards/status/shiv.rs", 16, 74),
        ],
        {
            "question": "未升级小刀带墨影，基础伤害4，攻击无格挡目标，无任何其他伤害修正，实际造成几点伤害？",
            "answer": 4,
        },
    )
    enchant(
        "INSTINCT",
        [
            (
                "本能的伤害倍率",
                "本能先把这张攻击牌自身的伤害翻倍，再加力量等外部加法，之后才计算虚弱、易伤等乘法并取整；力量部分不会因此翻倍。不降低能量费用，也不按附魔层数继续翻倍。",
            )
        ],
        [(HOOKS, 161, 173), (CORE + "hooks.rs", 12561, 12588), (ENCHANT, 152, 160)],
        {
            "question": "本能攻击牌基础伤害7，无其他修正且目标无格挡，造成几点伤害？",
            "answer": 14,
        },
    )
    enchant(
        "MOMENTUM",
        [
            (
                "动量的成长顺序和持续",
                "这张牌自身效果结束后，其后续攻击伤害增加等于动量层数的数值；增益只属于这张牌，在本场战斗内逐次累加。第一次打出不享受本次打出刚增加的伤害，下一场战斗重新从0开始累积。",
            )
        ],
        [(HOOKS, 112, 120), (HOOKS, 737, 747)],
        {
            "question": "基础伤害6、动量层数4的牌在同场战斗第二次打出，无其他修正，目标无格挡，造成几点伤害？",
            "answer": 10,
        },
    )
    enchant(
        "NIMBLE",
        [
            (
                "灵巧的格挡加成",
                "灵巧使这张牌提供的格挡增加等于附魔层数的数值，然后继续计算敏捷、脆弱等修正。它也能增加巩固这类以现有格挡为基础的格挡，不只影响防御牌。",
            )
        ],
        [(HOOKS, 193, 201), (CORE + "hooks.rs", 13283, 13305)],
        {
            "question": "基础5格挡的牌带4层灵巧，无敏捷、脆弱或其他修正，本次获得几点格挡？",
            "answer": 9,
        },
    )
    enchant(
        "PERFECT_FIT",
        [
            (
                "完美契合的洗牌顺序",
                "战斗中把牌洗入抽牌堆时，完美契合牌会移到抽牌堆顶；开战时的初始洗牌不执行这项移顶效果。若同次洗牌有多张完美契合牌，它们依次移顶，最后处理的那张在最上方；其余牌保持洗牌后的相对顺序。",
            )
        ],
        [(HOOKS, 570, 637)],
        _choice(
            "只有1张完美契合牌在弃牌堆，战斗中抽牌堆耗尽并把弃牌堆洗回，无其他排牌效果；接下来首先抽到哪张？",
            "那张完美契合牌",
            "必定先抽一张攻击牌",
            "必定先抽一张技能牌",
            "完美契合牌必须最后抽到",
        ),
    )
    enchant(
        "ROYALLY_APPROVED",
        [
            (
                "王室认证的关键词",
                "王室认证同时赋予固有和保留：开战时优先进入初始手牌，通常回合结束不因常规弃牌而离开手牌。它不提供重放，也不改变能量费用；固有仍受起手容量约束，保留不阻止虚无等额外去向效果。",
            )
        ],
        [
            (ENCHANT, 138, 143),
            (ENCHANT, 174, 181),
            (CORE + "card_effects.rs", 5473, 5505),
        ],
        _choice(
            "一张普通攻击牌得到王室认证后新增哪组关键词？",
            "固有和保留",
            "消耗和虚无",
            "重放和永恒",
            "固有和消耗",
        ),
    )
    enchant(
        "SHARP",
        [
            (
                "锋利的伤害加成",
                "锋利给这张牌每段普通攻击增加等于附魔层数的伤害加成；之后仍计算其他伤害修正和取整。它不会减少费用，也不额外增加攻击段数。",
            )
        ],
        [(HOOKS, 103, 112), (CORE + "hooks.rs", 12726, 12765)],
        {
            "question": "基础伤害6的单段攻击牌带4层锋利，没有其他修正，目标无格挡，造成几点伤害？",
            "answer": 10,
        },
    )
    enchant(
        "SLITHER",
        [
            (
                "蛇行的费用随机和持续",
                "每次抽到蛇行牌且它仍在手中时，将这张牌的能量费用随机设为0、1、2、3中的一个值；这次改动持续本场战斗，下次再抽到会重新随机。该范围不随附魔层数改变，其他费用修正另算。",
            )
        ],
        [(HOOKS, 306, 323)],
        {
            "question": "没有其他费用修正，抽到蛇行牌时费用在0至3之间随机；一共有几种可能的整数费用？",
            "answer": 4,
        },
    )
    enchant(
        "SLUMBERING_ESSENCE",
        [
            (
                "沉眠精华的降费时间和到期",
                "玩家回合结束、常规弃牌前，如果这张牌仍在手中，能量费用降低1，直到它下次打出为止；跨回合可反复累积，结算费用最低为0。打出后这些临时降费全部到期，不会永久降低费用；任意能量费用牌不享受这项降费。",
            )
        ],
        [(HOOKS, 533, 552)],
        {
            "question": "原本3费的沉眠精华牌连续两次在玩家回合结束时仍在手中，此后尚未打出，无其他修正，现在需几点能量？",
            "answer": 1,
        },
    )
    enchant(
        "SOULS_POWER",
        [
            (
                "灵魂之力与消耗",
                "灵魂之力移除这张牌自身的消耗，正常打出后便不再因为原本的消耗而进入消耗堆；牌效果或其他效果额外造成的消耗仍可生效。它不改变原有能量费用，也不增加重放。",
            )
        ],
        [
            (ENCHANT, 151, 153),
            (ENCHANT, 185, 191),
            (CORE + "card_effects.rs", 5417, 5457),
        ],
        _choice(
            "小刀原本打出后消耗，得到灵魂之力且无其他去向修正后，正常打出会去哪？",
            "弃牌堆",
            "仍必定消耗",
            "必定回手",
            "永久离开主牌组",
        ),
    )
    enchant(
        "SOWN",
        [
            (
                "播种的触发和重置",
                "每场战斗第一次打出这张牌时，先支付正常费用并结算牌自身效果；若此时战斗仍持续，再获得等于播种层数的能量；之后同场战斗再次打出不再获得这份能量，下一场战斗重新可触发。无法靠尚未触发的能量预先支付本次出牌费用。",
            )
        ],
        [(HOOKS, 785, 805), (CORE + "lib.rs", 5914, 5931)],
        {
            "question": "当前3能量，第一次打出1费且带4层播种的牌，牌自身不改变能量，牌本身结算后战斗仍持续且无其他效果，结算后有几点能量？",
            "answer": 6,
        },
    )
    enchant(
        "SPIRAL",
        [
            (
                "涡旋的重放",
                "每次打出涡旋牌，都会额外重放1次；额外次数固定为1，不随附魔层数增加，也不限定每场战斗首次。额外重放不再次支付手动出牌的能量费用，战斗结束时停止尚未执行的重放。",
            )
        ],
        [(HOOKS, 220, 235), (COMBAT, 7663, 7665), (COMBAT, 10319, 10324)],
        {
            "question": "同场战斗手动打出同一张涡旋牌3次，各次结算及所有重放期间战斗均持续，无其他重放效果，牌的效果共执行几次？",
            "answer": 6,
        },
    )
    enchant(
        "STEADY",
        [
            (
                "稳定的保留",
                "稳定使这张牌获得保留，玩家回合结束时不因常规弃牌而离开手牌。稳定不自动降低费用，不增加格挡，也不阻止虚无或其他效果使牌离开手牌。",
            )
        ],
        [
            (ENCHANT, 142, 144),
            (ENCHANT, 178, 181),
            (CORE + "card_effects.rs", 5494, 5505),
        ],
        _choice(
            "稳定牌没有虚无或其他离手效果，回合结束且不打出，通常去哪里？",
            "继续留在手牌",
            "必定进弃牌堆",
            "必定被消耗",
            "自动洗到抽牌堆底",
        ),
    )
    enchant(
        "SWIFT",
        [
            (
                "迅速的抽牌时机和次数",
                "每场战斗第一次打出这张牌，若牌自身效果结束后战斗仍持续，额外抽等于迅速层数的牌；同场战斗后续打出不再触发，下场战斗恢复。满手、无可抽取牌或不能抽牌的效果仍会限制实际抽牌数。",
            )
        ],
        [(HOOKS, 774, 787), (CORE + "lib.rs", 8478, 8484)],
        {
            "question": "迅速层数3，牌自身不抽牌；同场战斗将这张牌打出两次，牌自身结算后及额外抽牌期间战斗均持续，手牌空位、牌堆均充足且无其他修正，迅速合计抽几张？",
            "answer": 3,
        },
    )
    enchant(
        "TEZCATARAS_EMBER",
        [
            (
                "特兹卡塔拉的余烬的费用与伤害",
                "附魔时将这张牌的基础能量费用降为0，普通攻击额外增加3点伤害；固定加伤不随附魔层数增加，其他伤害和费用修正另算。任意能量费用牌仍按任意能量费用结算。",
            ),
            (
                "特兹卡塔拉的余烬的永恒",
                "这张牌获得永恒，不能从主牌组移除；永恒本身不表示打出后消耗，也不禁止升级。",
            ),
        ],
        [
            (ENCHANT, 144, 150),
            (HOOKS, 132, 150),
            (CORE + "energy_cost.rs", 471, 478),
            (CORE + "cards.rs", 1556, 1565),
        ],
        {
            "question": "基础6伤害的普通单段攻击带特兹卡塔拉的余烬，无其他修正，目标无格挡，造成几点伤害？",
            "answer": 9,
        },
    )
    enchant(
        "VIGOROUS",
        [
            (
                "活力的首次增伤",
                "每场战斗第一次打出这张牌时，攻击额外增加等于活力层数的伤害；第一次打出的多段攻击均能得到该加成，效果结束后用掉，之后同场战斗再打出不再增加。下一场战斗恢复这次首次加成。",
            )
        ],
        [(HOOKS, 119, 124), (HOOKS, 848, 868)],
        {
            "question": "基础6伤害、4层活力的单段攻击在同场战斗第二次打出，无其他修正，目标无格挡，造成几点伤害？",
            "answer": 6,
        },
    )
    expected = {
        f"{kind}/{r['id']}"
        for kind in ("afflictions", "enchantments")
        for r in _catalog(kind)
    }
    if set(specs) != expected:
        raise ValueError(f"修饰规则与版本目录不一致：{set(specs) ^ expected}")
    return specs


def inventory() -> Record:
    specs = _specs()
    directory = []
    for kind in ("afflictions", "enchantments"):
        for row in _catalog(kind):
            ident = f"{kind}/{row['id']}"
            directory.append(
                {
                    "id": ident,
                    "title": row["name"],
                    "kind": kind,
                    "complete": True,
                    "semantic_basis": "source_checked",
                    "sources": specs[ident]["sources"],
                    "name_source": f"gamedb/raw/codex_entities/{VERSION}/zhs/{kind}.json",
                }
            )
    return {
        "game_version": VERSION,
        "category": "terms",
        "complete": True,
        "total_entities": len(directory),
        "source_checked_records": len(directory),
        "by_kind": {
            kind: sum(r["kind"] == kind for r in directory)
            for kind in ("afflictions", "enchantments")
        },
        "directory": directory,
        "coverage_scope": "目标版本中文目录中的7种侵蚀、22种附魔；每项的触发、数量、持续及目标限制均有生产来源。源码核对不等同逐项执行。",
    }


def _play_uid(state: Any, uid: int) -> None:
    hand = _wire(state)["deck"]["hand"]
    index = next(i for i, card in enumerate(hand) if card["stable_idx"] == uid)
    actions = [
        a
        for a in state.legal_actions()
        if a["action"] == "play" and a["card_index"] == index
    ]
    if not actions:
        raise AssertionError(f"卡牌没有合法打出动作：{uid}")
    state.apply(actions[0])


def _tagged(wire: Record, enchantment: str, pile: str = "hand") -> Record:
    return next(c for c in wire["deck"][pile] if c.get("enchantment") == enchantment)


def _power(wire: Record, name: str) -> int:
    return sum(p["amount"] for p in wire["player"]["powers"] if p["name"] == name)


@lru_cache(maxsize=1)
def _sampling() -> Record:
    cases: list[Record] = []

    def save(ident: str, name: str, actual: Any, expected: Any, config: Record) -> None:
        if actual != expected:
            raise AssertionError(f"{ident}/{name}：{actual!r} != {expected!r}")
        cases.append(
            {
                "record_id": ident,
                "case": name,
                "status": "passed",
                "engine_checked": True,
                "actual": actual,
                "expected": expected,
                "seed": config["seed"],
                "game_version": VERSION,
                "scenario": config,
                "method": "公开build_scenario_state；后续只执行legal_actions中的动作，state_to_dict只读观测",
            }
        )

    def scenario(
        deck: list[str], monster: str = "NIBBIT", **kwargs: Any
    ) -> tuple[Any, Record]:
        config: Record = {
            "seed": SEED,
            "game_version": VERSION,
            "deck": deck,
            "monsters": [monster],
            "hp": 500,
            "max_hp": 500,
            **kwargs,
        }
        state = ENGINE.build_scenario_state(
            character="Ironclad", encounter="NIBBITS_WEAK", relics=[], **config
        )
        if state.game_version != VERSION or config["seed"] < 20:
            raise AssertionError("夹具版本或种子错误")
        return state, config

    # 定量附魔：初次与同一实体再次打出，避免把重抽另一张牌当成重置。
    damage_cases = (
        ("SHARP", "Sharp", 3, [9]),
        ("INSTINCT", "Instinct", 1, [12]),
        ("CORRUPTED", "Corrupted", 1, [9]),
        ("MOMENTUM", "Momentum", 3, [6, 9]),
        ("VIGOROUS", "Vigorous", 3, [9, 6]),
        ("GLAM", "Glam", 7, [12, 6]),
        ("SPIRAL", "Spiral", 7, [12, 12]),
    )
    for ident, name, amount, expected in damage_cases:
        state, config = scenario([f"STRIKE_IRONCLAD@{ident}:{amount}"])
        uid = _tagged(_wire(state), name)["stable_idx"]
        actual = []
        for turn in range(len(expected)):
            if turn:
                state.apply(_action(state, {"op": "end_turn"}))
            before = _wire(state)
            _play_uid(state, uid)
            actual.append(
                before["encounter"][0]["hp"] - _wire(state)["encounter"][0]["hp"]
            )
        save(f"enchantments/{ident}", "逐次实际伤害", actual, expected, config)
        if ident == "CORRUPTED":
            save(
                f"enchantments/{ident}",
                "腐化结算后自伤",
                _wire(state)["player"]["hp"],
                498,
                config,
            )

    for ident, expected in (("CORRUPTED", 11), ("INSTINCT", 14)):
        state, config = scenario(["INFLAME", f"STRIKE_IRONCLAD@{ident}"])
        state.apply(_action(state, {"op": "play", "card": "INFLAME"}))
        before = _wire(state)
        uid = next(
            c["stable_idx"] for c in before["deck"]["hand"] if "enchantment" in c
        )
        _play_uid(state, uid)
        save(
            f"enchantments/{ident}",
            "附魔倍率不乘力量部分",
            before["encounter"][0]["hp"] - _wire(state)["encounter"][0]["hp"],
            expected,
            config,
        )

    for ident, name, card, amount, expected in (
        ("NIMBLE", "Nimble", "DEFEND_IRONCLAD", 3, 8),
        ("ADROIT", "Adroit", "STRIKE_IRONCLAD", 3, 3),
    ):
        state, config = scenario([f"{card}@{ident}:{amount}"])
        _play_uid(state, _tagged(_wire(state), name)["stable_idx"])
        save(
            f"enchantments/{ident}",
            "附魔格挡",
            _wire(state)["player"]["block"],
            expected,
            config,
        )

    state, config = scenario(["DEFEND_IRONCLAD@GOOPY:1"])
    _play_uid(state, _tagged(_wire(state), "Goopy")["stable_idx"])
    first = _wire(state)
    save(
        "enchantments/GOOPY",
        "首次先给五格挡再成长",
        {
            "block": first["player"]["block"],
            "amount": _tagged(first, "Goopy", "exhaust_pile")["enchantment_amount"],
        },
        {"block": 5, "amount": 2},
        config,
    )
    state, config = scenario(["DEFEND_IRONCLAD@GOOPY:1", "BURST"])
    uid = _tagged(_wire(state), "Goopy")["stable_idx"]
    state.apply(_action(state, {"op": "play", "card": "BURST"}))
    _play_uid(state, uid)
    after = _wire(state)
    save(
        "enchantments/GOOPY",
        "先给格挡再成长且打出消耗",
        {
            "first_block": first["player"]["block"],
            "second_total_block": after["player"]["block"],
            "amount": _tagged(after, "Goopy", "exhaust_pile")["enchantment_amount"],
        },
        {"first_block": 5, "second_total_block": 11, "amount": 3},
        config,
    )

    for ident, name in (("ROYALLY_APPROVED", "Royally Approved"), ("STEADY", "Steady")):
        state, config = scenario([f"STRIKE_IRONCLAD@{ident}"])
        before = _wire(state)
        # wire名称有空格或无空格的版本均按实际卡牌上的附魔存在选取。
        uid = next(
            c["stable_idx"] for c in before["deck"]["hand"] if "enchantment" in c
        )
        state.apply(_action(state, {"op": "end_turn"}))
        save(
            f"enchantments/{ident}",
            "常规弃牌时保留同一张牌",
            any(c["stable_idx"] == uid for c in _wire(state)["deck"]["hand"]),
            True,
            config,
        )

    state, config = scenario(["DEFEND_IRONCLAD@IMBUED"])
    initial = _wire(state)
    state.apply(_action(state, {"op": "end_turn"}))
    later = _wire(state)
    save(
        "enchantments/IMBUED",
        "起手自动打出免费且不强制消耗，次回合不自动打出",
        {
            "first_block": initial["player"]["block"],
            "first_energy": initial["player"]["energy"],
            "first_discard": len(initial["deck"]["discard_pile"]),
            "second_block": later["player"]["block"],
            "second_hand": len(later["deck"]["hand"]),
        },
        {
            "first_block": 5,
            "first_energy": 3,
            "first_discard": 1,
            "second_block": 0,
            "second_hand": 1,
        },
        config,
    )

    state, config = scenario(["SHIV@INKY"])
    before = _wire(state)
    _play_uid(state, before["deck"]["hand"][0]["stable_idx"])
    after = _wire(state)
    save(
        "enchantments/INKY",
        "小刀不额外加伤但施加虚弱",
        {
            "damage": before["encounter"][0]["hp"] - after["encounter"][0]["hp"],
            "weak": sum(
                p["amount"]
                for p in after["encounter"][0]["powers"]
                if p["name"] == "WEAK"
            ),
        },
        {"damage": 4, "weak": 1},
        config,
    )
    state, config = scenario(["STRIKE_IRONCLAD@INKY"])
    _play_uid(state, _wire(state)["deck"]["hand"][0]["stable_idx"])
    save(
        "enchantments/INKY",
        "其他牌无小刀专属虚弱触发",
        sum(
            p["amount"]
            for p in _wire(state)["encounter"][0]["powers"]
            if p["name"] == "WEAK"
        ),
        0,
        config,
    )

    state, config = scenario(["SHIV@SOULS_POWER"])
    _play_uid(state, _wire(state)["deck"]["hand"][0]["stable_idx"])
    save(
        "enchantments/SOULS_POWER",
        "移除小刀自带消耗",
        {
            "discard": len(_wire(state)["deck"]["discard_pile"]),
            "exhaust": len(_wire(state)["deck"]["exhaust_pile"]),
        },
        {"discard": 1, "exhaust": 0},
        config,
    )

    state, config = scenario(["STRIKE_IRONCLAD@TEZCATARAS_EMBER"])
    before = _wire(state)
    _play_uid(state, before["deck"]["hand"][0]["stable_idx"])
    after = _wire(state)
    save(
        "enchantments/TEZCATARAS_EMBER",
        "零费并固定加三伤害",
        {
            "cost": before["deck"]["hand"][0]["cost_override"],
            "energy": after["player"]["energy"],
            "damage": before["encounter"][0]["hp"] - after["encounter"][0]["hp"],
        },
        {"cost": 0, "energy": 3, "damage": 9},
        config,
    )

    state, config = scenario(["STRIKE_IRONCLAD@SOWN:3"])
    uid = _wire(state)["deck"]["hand"][0]["stable_idx"]
    energies = []
    for turn in range(2):
        if turn:
            state.apply(_action(state, {"op": "end_turn"}))
        _play_uid(state, uid)
        energies.append(_wire(state)["player"]["energy"])
    save("enchantments/SOWN", "每场首次先付费后获能量", energies, [5, 2], config)

    state, config = scenario(["BASH@SLUMBERING_ESSENCE"])
    uid = _wire(state)["deck"]["hand"][0]["stable_idx"]
    state.apply(_action(state, {"op": "end_turn"}))
    cost = _wire(state)["deck"]["hand"][0]["cost_override"]
    _play_uid(state, uid)
    after = _wire(state)
    save(
        "enchantments/SLUMBERING_ESSENCE",
        "回合末降费直到下次打出",
        {
            "discounted_cost": cost,
            "energy_after_play": after["player"]["energy"],
            "cost_after_play": after["deck"]["discard_pile"][0]["cost_override"],
        },
        {"discounted_cost": 1, "energy_after_play": 2, "cost_after_play": 2},
        config,
    )

    state, config = scenario(["STRIKE_IRONCLAD@SLITHER"])
    costs = [_wire(state)["deck"]["hand"][0]["cost_override"]]
    for _ in range(7):
        state.apply(_action(state, {"op": "end_turn"}))
        costs.append(_wire(state)["deck"]["hand"][0]["cost_override"])
    save(
        "enchantments/SLITHER",
        "多次抽到均重新随机且限于零至三",
        {"in_range": all(0 <= n <= 3 for n in costs), "varied": len(set(costs)) > 1},
        {"in_range": True, "varied": True},
        config,
    )
    cases[-1]["observed_costs"] = costs

    # 找到带附魔牌在起手中的非保留种子；不改写牌堆或随机数游标。
    for ident in ("SWIFT", "PERFECT_FIT"):
        for seed in range(228, 248):
            state, config = scenario(
                [f"STRIKE_IRONCLAD@{ident}:2"] + ["DEFEND_IRONCLAD"] * 7, seed=seed
            )
            tagged = [c for c in _wire(state)["deck"]["hand"] if "enchantment" in c]
            if tagged:
                break
        else:
            raise AssertionError("公开夹具未抽到目标附魔牌")
        uid = tagged[0]["stable_idx"]
        if ident == "SWIFT":
            _play_uid(state, uid)
            first_count = len(_wire(state)["deck"]["hand"])
            for _ in range(5):
                state.apply(_action(state, {"op": "end_turn"}))
                if any(c["stable_idx"] == uid for c in _wire(state)["deck"]["hand"]):
                    break
            before = len(_wire(state)["deck"]["hand"])
            _play_uid(state, uid)
            save(
                "enchantments/SWIFT",
                "同一牌首次抽二再次不抽",
                {
                    "first_hand_count": first_count,
                    "second_drawn": len(_wire(state)["deck"]["hand"]) - before + 1,
                },
                {"first_hand_count": 6, "second_drawn": 0},
                config,
            )
        else:
            state.apply(_action(state, {"op": "end_turn"}))
            hand = _wire(state)["deck"]["hand"]
            save(
                "enchantments/PERFECT_FIT",
                "原抽牌堆耗尽后重洗的第一张为完美契合",
                hand[3]["stable_idx"] == uid,
                True,
                config,
            )

    # 敌人通过合法回合行动施加侵蚀；不指定或改写行动状态。
    configs = {
        "BOUND": ("QUEEN", "CHAINS_OF_BINDING", ["STRIKE_IRONCLAD"] * 10),
        "ENTANGLED": (
            "VINE_SHAMBLER",
            "TANGLED",
            ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"],
        ),
        "HEXED": ("SPECTRAL_KNIGHT", "HEX", ["DEFEND_IRONCLAD"] * 5),
        "RINGING": ("CEREMONIAL_BEAST", "RINGING", ["HEMOKINESIS"] * 5),
        "SMOG": ("LIVING_FOG", "SMOGGY", ["DEFEND_IRONCLAD"] * 5),
    }
    for ident, (monster, power, deck) in configs.items():
        state, config = scenario(deck, monster)
        for _ in range(15):
            current = _wire(state)
            if _power(current, power) > 0:
                break
            if ident == "RINGING" and current["encounter"][0]["move_state"] == "PLOW":
                for _ in range(3):
                    if _wire(state)["encounter"][0]["hp"] <= 150:
                        break
                    state.apply(_action(state, {"op": "play", "card": "HEMOKINESIS"}))
            state.apply(_action(state, {"op": "end_turn"}))
        else:
            raise AssertionError(f"合法动作未建立侵蚀前提：{ident}")
        before = _wire(state)
        if ident == "BOUND":
            cards = [
                c for c in before["deck"]["hand"] if c.get("affliction") == "Bound"
            ]
            _play_uid(state, cards[0]["stable_idx"])
            legal = {
                a["card_index"] for a in state.legal_actions() if a["action"] == "play"
            }
            hand = _wire(state)["deck"]["hand"]
            actual = {
                "bound_drawn": len(cards),
                "remaining_bound_playable": sum(
                    i in legal
                    for i, c in enumerate(hand)
                    if c.get("affliction") == "Bound"
                ),
            }
            save(
                f"afflictions/{ident}",
                "每回合前三张魂缚且第二张受限",
                actual,
                {"bound_drawn": 3, "remaining_bound_playable": 0},
                config,
            )
        elif ident == "ENTANGLED":
            strike = next(
                c for c in before["deck"]["hand"] if c["id"] == "STRIKE_IRONCLAD"
            )
            state.apply(_action(state, {"op": "end_turn"}))
            after = _wire(state)
            save(
                f"afflictions/{ident}",
                "攻击加费而技能不加费且回合末解除",
                {
                    "strike_cost": strike["cost_override"],
                    "defend_cost": next(
                        c["cost_override"]
                        for c in before["deck"]["hand"]
                        if c["id"] == "DEFEND_IRONCLAD"
                    ),
                    "tangled_after": _power(after, "TANGLED"),
                },
                {"strike_cost": 2, "defend_cost": 1, "tangled_after": 0},
                config,
            )
        elif ident == "HEXED":
            state.apply(_action(state, {"op": "end_turn"}))
            save(
                f"afflictions/{ident}",
                "未打出的邪咒牌因虚无消耗",
                len(_wire(state)["deck"]["exhaust_pile"]),
                5,
                config,
            )
        else:
            _play_uid(state, before["deck"]["hand"][0]["stable_idx"])
            save(
                f"afflictions/{ident}",
                "首次打出后其他同类牌被限制",
                sum(a["action"] == "play" for a in state.legal_actions()),
                0,
                config,
            )
            state.apply(_action(state, {"op": "end_turn"}))
            after = _wire(state)
            label = "Ringing" if ident == "RINGING" else "Smog"
            save(
                f"afflictions/{ident}",
                "玩家回合结束清除侵蚀",
                any(
                    c.get("affliction") == label
                    for pile in after["deck"].values()
                    for c in pile
                ),
                False,
                config,
            )

    state, config = scenario(["DEFEND_IRONCLAD", "INFLAME"], "GLOBE_HEAD")
    state.apply(_action(state, {"op": "play", "card": "DEFEND_IRONCLAD"}))
    before = _wire(state)
    amount = sum(
        p["amount"] for p in before["encounter"][0]["powers"] if p["name"] == "GALVANIC"
    )
    state.apply(_action(state, {"op": "play", "card": "INFLAME"}))
    after = _wire(state)
    save(
        "afflictions/GALVANIZED",
        "流电自伤允许格挡",
        {
            "amount": amount,
            "hp_loss": before["player"]["hp"] - after["player"]["hp"],
            "block_after": after["player"]["block"],
        },
        {"amount": 6, "hp_loss": 1, "block_after": 0},
        config,
    )

    state, config = scenario(["DEFEND_IRONCLAD"] * 3, "INFESTED_PRISM")
    amounts = []
    for _ in range(3):
        state.apply(_action(state, {"op": "play", "card": "DEFEND_IRONCLAD"}))
        amounts.append(_power(_wire(state), "TAINTED"))
    state.apply(_action(state, {"op": "end_turn"}))
    save(
        "afflictions/TAINTED",
        "每次污染技能叠加且敌方回合结束清状态",
        {"per_play": amounts, "after_enemy_turn": _power(_wire(state), "TAINTED")},
        {"per_play": [2, 4, 6], "after_enemy_turn": 0},
        config,
    )

    # 同样的首次出牌若击杀最后一个敌人，重放、回能和抽牌有各自的停止边界。
    for ident, suffix in (
        ("SOWN", "SOWN:4"),
        ("SWIFT", "SWIFT:3"),
        ("GLAM", "GLAM"),
        ("ADROIT", "ADROIT:4"),
    ):
        deck = [f"STRIKE_IRONCLAD@{suffix}"]
        if ident == "SWIFT":
            deck += ["DEFEND_IRONCLAD"] * 7
        state, config = scenario(deck, potions=["FIRE_POTION"] * 2)
        for _ in range(2):
            state.apply(_action(state, {"op": "drink", "slot": 0}))
        before = _wire(state)
        uid = next(
            c["stable_idx"] for c in before["deck"]["hand"] if "enchantment" in c
        )
        _play_uid(state, uid)
        after = _wire(state)
        save(
            f"enchantments/{ident}",
            "首次结算击杀最后敌人的后续效果",
            {
                "enemy_hp": after["encounter"][0]["hp"],
                "energy": after["player"]["energy"],
                "drawn": len(after["deck"]["hand"]) - len(before["deck"]["hand"]) + 1,
                "plays": sum(after["player"]["cards_played_this_turn"]),
                "block": after["player"]["block"],
            },
            {
                "enemy_hp": 0,
                "energy": 2,
                "drawn": 0,
                "plays": 1,
                "block": 4 if ident == "ADROIT" else 0,
            },
            config,
        )

    state, config = scenario(
        ["STRIKE_IRONCLAD@SPIRAL"], potions=["FIRE_POTION", "FLEX_POTION"]
    )
    uid = _wire(state)["deck"]["hand"][0]["stable_idx"]
    executions = []
    for turn in range(3):
        if turn:
            state.apply(_action(state, {"op": "end_turn"}))
        if turn == 2:
            for _ in range(2):
                state.apply(_action(state, {"op": "drink", "slot": 0}))
        before = _wire(state)
        _play_uid(state, uid)
        after = _wire(state)
        executions.append(
            sum(after["player"]["cards_played_this_turn"])
            - sum(before["player"].get("cards_played_this_turn", []))
        )
    save(
        "enchantments/SPIRAL",
        "第三次首次结算击杀最后敌人而停止重放",
        {
            "per_manual_play": executions,
            "total": sum(executions),
            "enemy_hp": after["encounter"][0]["hp"],
        },
        {"per_manual_play": [2, 2, 1], "total": 5, "enemy_hp": 0},
        config,
    )

    record_ids = sorted({c["record_id"] for c in cases})
    return {
        "status": "passed",
        "sampled_records": len(record_ids),
        "passed_records": len(record_ids),
        "checks": len(cases),
        "passed_checks": len(cases),
        "record_ids": record_ids,
        "cases": cases,
        "seeds": sorted({c["seed"] for c in cases}),
        "source_checked_records": 29,
        "count_scope": "sampled_records为实际执行至少一个机制案例的不同文档实体；checks为实际执行的观测断言，不声称穷举所有组合。",
        "source_only_record_ids": ["enchantments/CLONE"],
        "source_only_reason": "克隆依赖休息处与主牌组；战斗scenario无法建立休息处决策，本模块不改写运行状态来伪造执行。规则按runstate.rs休息处合法选项处理核对。",
        "by_kind": {
            kind: {
                "sampled_records": sum(r.startswith(kind + "/") for r in record_ids),
                "passed_records": sum(r.startswith(kind + "/") for r in record_ids),
                "checks": sum(c["record_id"].startswith(kind + "/") for c in cases),
                "passed_checks": sum(
                    c["record_id"].startswith(kind + "/") for c in cases
                ),
            }
            for kind in ("afflictions", "enchantments")
        },
    }


def audit_sampling() -> Record:
    """执行结果与源码核对分开计数；返回副本避免调用者污染缓存。"""
    return deepcopy(_sampling())


def _calculations(ident: str) -> list[Record]:
    """变数值算术来自已核对的同一规则，不能标作额外引擎执行。"""
    rows: list[Record] = []
    for n in (1, 2, 3):
        if ident == "enchantments/SHARP":
            question, answer = (
                f"基础6伤害的单段攻击带{n}层锋利，无其他修正且目标无格挡，伤害是多少？",
                6 + n,
            )
        elif ident == "enchantments/NIMBLE":
            question, answer = (
                f"基础5格挡的牌带{n}层灵巧，无其他格挡修正，获得多少格挡？",
                5 + n,
            )
        elif ident == "enchantments/ADROIT":
            question, answer = (
                f"带{n}层伶俐的牌自身不提供格挡，无其他格挡修正，结算后附魔提供多少格挡？",
                n,
            )
        elif ident == "enchantments/SOWN":
            question, answer = (
                f"当前3能量，首次打出带{n}层播种的1费牌，牌自身不改变能量，牌本身结算后战斗仍持续，无其他效果，结算后能量多少？",
                2 + n,
            )
        elif ident == "enchantments/MOMENTUM":
            question, answer = (
                f"基础6伤害的牌带{n}层动量，同一场战斗第二次打出，目标无格挡且无其他修正，伤害多少？",
                6 + n,
            )
        elif ident == "enchantments/VIGOROUS":
            question, answer = (
                f"基础6伤害的单段攻击带{n}层活力，本场战斗首次打出，目标无格挡且无其他修正，伤害多少？",
                6 + n,
            )
        elif ident == "enchantments/CORRUPTED":
            base = 2 + n * 2
            question, answer = (
                f"腐化攻击牌自身伤害{base}，无力量或其他伤害修正，目标无格挡，本次伤害多少？",
                base * 3 // 2,
            )
        elif ident == "enchantments/INSTINCT":
            base = 2 + n * 2
            question, answer = (
                f"本能攻击牌自身伤害{base}，无力量或其他伤害修正，目标无格挡，本次伤害多少？",
                base * 2,
            )
        elif ident == "enchantments/CLONE":
            count = (1, 2, 4)[n - 1]
            question, answer = (
                f"持有佩尔的增生组织，牌组已有{count}张克隆牌；休息处克隆一次且无其他效果，最后有几张克隆牌？",
                count * 2,
            )
        elif ident == "enchantments/GLAM":
            count = (1, 3, 4)[n - 1]
            question, answer = (
                f"同一场战斗将同一张华彩牌手动打出{count}次，各次结算及所有重放期间战斗均持续，没有其他重放，牌效果共执行几次？",
                count + 1,
            )
        elif ident == "enchantments/SPIRAL":
            count = (1, 2, 4)[n - 1]
            question, answer = (
                f"同一场战斗将同一张涡旋牌手动打出{count}次，各次结算及所有重放期间战斗均持续，没有其他重放，牌效果共执行几次？",
                count * 2,
            )
        elif ident == "enchantments/GOOPY":
            base = (3, 4, 6)[n - 1]
            question, answer = (
                f"基础{base}格挡、初始1层黏糊的防御牌打出并被重放一次，两次结算期间战斗均持续，无其他格挡修正，共获得多少格挡？",
                base * 2 + 1,
            )
        elif ident == "enchantments/SWIFT":
            count = (1, 2, 4)[n - 1]
            question, answer = (
                f"同一场战斗将{count}层迅速的同一张牌打出两次，牌本身不抽牌，牌自身结算后及额外抽牌期间战斗均持续，牌堆空位均充足且无其他修正，迅速合计抽几张？",
                count,
            )
        elif ident == "enchantments/SLUMBERING_ESSENCE":
            base = n + 3
            question, answer = (
                f"沉眠精华牌原本{base}费，连续两次回合结束仍在手中且尚未打出，无其他费用修正，现在费用多少？",
                base - 2,
            )
        elif ident == "afflictions/TAINTED":
            count = (1, 2, 4)[n - 1]
            question, answer = (
                f"只有一个敌人持有2层活力火花，且在全部技能结算期间持续存活；角色原无污染，连续打出{count}张污染技能，无其他效果，得到几层污染状态？",
                count * 2,
            )
        elif ident == "afflictions/GALVANIZED":
            block = (0, 1, 3)[n - 1]
            question, answer = (
                f"只有一个存活敌人持有6层流电，你有{block}格挡；打出自身不改生命或格挡的流电能力牌，无其他效果，损失多少生命？",
                6 - block,
            )
        else:
            continue
        rows.append(
            {"question": question, "answer": f"{answer}。", "answer_value": answer}
        )
    return rows


def build_records() -> list[Record]:
    specs = _specs()
    audit = audit_sampling()
    records = []
    for row in inventory()["directory"]:
        ident, title = row["id"], row["title"]
        spec = specs[ident]
        facts = spec["facts"]
        qa = [
            {"question": question, "answer": answer}
            for topic, answer in facts
            for question in (
                f"{title}：{topic}是什么？",
                f"请解释{title}的{topic}。",
                f"关于{title}，{topic}应当怎样理解？",
            )
        ]
        calculations = _calculations(ident)
        qa.extend(
            {"question": question, "answer": c["answer"]}
            for c in calculations
            for question in (
                c["question"],
                "请按题目条件计算：" + c["question"],
                "我想核对这个数值：" + c["question"],
            )
        )
        records.append(
            {
                "id": ident,
                "category": "terms",
                "title": title,
                "text": "\n".join(answer for _, answer in facts),
                "qa": qa,
                "exam": deepcopy(spec["exam"]),
                "metadata": {
                    "game_version": VERSION,
                    "modifier_kind": row["kind"],
                    "complete": True,
                    "sources": deepcopy(spec["sources"]),
                    "name_source": row["name_source"],
                    "semantic_basis": "source_checked",
                    "calculation_cases": calculations,
                    "calculation_basis": "source_derived_arithmetic；变数值问答未冒充独立引擎执行",
                    "engine_checks": [
                        deepcopy(c) for c in audit["cases"] if c["record_id"] == ident
                    ],
                    "facts": [
                        {
                            "topic": topic,
                            "answer": answer,
                            "qa_indices": list(range(3 * i, 3 * i + 3)),
                        }
                        for i, (topic, answer) in enumerate(facts)
                    ],
                },
            }
        )
    return records
