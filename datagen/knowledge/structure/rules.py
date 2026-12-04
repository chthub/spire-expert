"""通用规则预览、29主题全量与独立CPU抽查；文档生成只读生产证据。

统计口径为本模块明确列出的规则主题，并非所有实体钩子的穷举。
audit_sampling 显式运行游戏，和离线文档/问答生成分开。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from datagen.knowledge import source

Record = dict[str, Any]
VERSION = "v0.111.0"
CATEGORY = "general_rules"


@lru_cache(maxsize=32)
def _production(path: str) -> tuple[str, ...]:
    return tuple(source.production_rust((source.ROOT / path).read_text()).splitlines())


def _evidence(short: str, start: int, end: int) -> Record:
    prefix, name = short.split("/", 1)
    path = (source.CORE if prefix == "core" else source.CONTENT) + name
    lines = _production(path)
    if not 1 <= start <= end <= len(lines):
        raise ValueError(f"生产证据越界：{path}:{start}-{end}")
    quote = "\n".join(lines[start - 1 : end])
    if not quote.strip():
        raise ValueError(f"生产证据为空：{path}:{start}-{end}")
    return {"path": path, "start_line": start, "end_line": end, "quote": quote}


def _rule(
    ident: str,
    group: str,
    title: str,
    text: str,
    questions: tuple[str, str, str],
    spans: list[tuple[str, int, int]],
    exam: Record,
    *,
    selected: bool = True,
) -> Record:
    return {
        "id": ident,
        "group": group,
        "title": title,
        "text": text,
        "qa": [{"question": q, "answer": text} for q in questions],
        "exam": [exam],
        "selected": selected,
        "sources": [_evidence(*span) for span in spans],
    }


def _choice(question: str, values: tuple[str, str, str, str], answer: str) -> Record:
    return {
        "question": question,
        "choices": dict(zip("ABCD", values, strict=True)),
        "answer": answer,
    }


def _rules() -> list[Record]:
    """先整理完整的已审阅规则清单，再由 build_records 选择文档。"""
    rows = [
        _rule(
            "hand_limit",
            "hand",
            "手牌容量",
            "通常最多持有10张手牌；抽牌和向手牌添加卡牌都受这个上限限制。",
            (
                "通常最多能持有几张手牌？",
                "手牌容量限制是多少，哪些操作受它约束？",
                "没有改变上限的效果时，手牌的张数边界是什么？",
            ),
            [("core/cards.rs", 1968, 1968), ("core/cards.rs", 2032, 2035)],
            {"question": "正常手牌的容量上限是多少张？", "answer": 10},
        ),
        _rule(
            "full_draw",
            "hand",
            "满手抽牌",
            "手牌达到10张时立即停止抽牌；尚未抽取的牌留在抽牌堆。手牌已满时，也不会因为这次抽牌而洗牌。打出卡牌会先让它离开手牌，再结算抽牌效果：9张手牌中打出未升级的快速检索，先剩8张，再抽2张达到10张；直接要求抽3张则只能抽1张。以上均假定牌堆充足且无其他效果。",
            (
                "手牌已有10张时继续抽牌会怎样？",
                "满手抽牌时，尚未抽出的牌留在哪个牌堆？",
                "手牌9张，其中一张是未升级的快速检索，能量足够、牌堆充足且无其他效果，打出它能抽到几张？",
            ),
            [
                ("core/cards.rs", 3561, 3604),
                ("core/combat_loop.rs", 9063, 9064),
                ("content/cards/defect/skim.rs", 6, 12),
            ],
            {
                "question": "手牌10张含一张未升级的快速检索，能量足够、牌堆充足且无其他效果，打出它实际抽到几张？",
                "answer": 1,
            },
        ),
        _rule(
            "full_generate",
            "hand",
            "满手生成牌",
            "战斗持续时，向手牌生成的新牌依次加入手牌，超过10张的部分进入弃牌堆；满手抽牌则停止，未抽的牌仍在抽牌堆。",
            (
                "手牌已满时生成到手中的新牌去哪里？",
                "一次生成多张牌但空位不足，新增卡牌怎样分配？",
                "满手抽牌与满手生成牌的去向有什么区别？",
            ),
            [
                ("core/card_effects.rs", 4196, 4226),
                ("core/cards.rs", 3510, 3518),
                ("core/cards.rs", 3574, 3587),
            ],
            {
                "question": "手牌原有9张，直接向手中生成4张牌，没有其他效果，弃牌堆新增几张？",
                "answer": 3,
            },
        ),
        _rule(
            "turn_energy",
            "turn",
            "回合开始能量",
            "没有额外效果时，每个玩家回合开始将能量重置为3点；上回合剩余能量不自动累加。保留能量的效果会改为在已有能量上增加当回合的最大能量。",
            (
                "没有额外效果时，每回合开始有多少能量？",
                "上回合剩余能量会怎样影响下一回合的基础能量？",
                "普通能量重置与保留能量时的补充方式有何差别？",
            ),
            [("core/combat_loop.rs", 289, 289), ("core/combat_loop.rs", 987, 997)],
            {
                "question": "没有能量保留或其他修正，上回合剩2点能量，新玩家回合开始后有几点？",
                "answer": 3,
            },
        ),
        _rule(
            "turn_draw",
            "turn",
            "回合开始抽牌",
            "没有额外效果时，每个玩家回合开始基础抽5张牌；实际抽到的数量受手牌空位和可抽取卡牌数量限制。能量补充发生在这次常规抽牌之前。",
            (
                "每回合通常基础抽几张牌？",
                "抽牌堆足够时，玩家回合开始的常规抽牌数量是多少？",
                "回合开始抽牌是否先于能量补充，哪些条件会减少实际抽到的张数？",
            ),
            [
                ("core/combat_loop.rs", 282, 282),
                ("core/combat_loop.rs", 987, 997),
                ("core/combat_loop.rs", 1126, 1140),
                ("core/combat_loop.rs", 1492, 1502),
                ("core/cards.rs", 3561, 3604),
            ],
            {
                "question": "没有抽牌修正、手牌为空且牌堆足够，新玩家回合常规抽几张？",
                "answer": 5,
            },
        ),
        _rule(
            "reshuffle",
            "shuffle",
            "抽牌耗尽与洗牌",
            "需要抽牌而抽牌堆为空且手牌未满时，将整个弃牌堆移入抽牌堆并洗牌，再继续未完成的抽牌；抽牌堆与弃牌堆都为空就停止。消耗堆不参与这次自动洗牌。",
            (
                "抽牌途中抽牌堆耗尽会如何继续？",
                "弃牌堆什么时候会自动洗入抽牌堆？",
                "两个可抽取牌堆都空了还能抽牌吗，消耗堆会被洗回来吗？",
            ),
            [
                ("core/cards.rs", 3315, 3332),
                ("core/cards.rs", 3362, 3368),
                ("core/cards.rs", 3561, 3604),
            ],
            {
                "question": "手牌为空，抽牌堆1张、弃牌堆5张、消耗堆7张；要求抽9张且无其他效果，实际得到几张？",
                "answer": 6,
            },
        ),
        _rule(
            "damage_order",
            "damage",
            "伤害修正与格挡吸收",
            "只有力量、虚弱和易伤修正的普通攻击，先将基础伤害加上力量，再合乘虚弱的四分之三和目标易伤的二分之三，最后只向下取整一次；若结果小于0，则按0计算。之后由目标格挡吸收，剩余伤害在没有生命损失修正时扣除生命。",
            (
                "力量、虚弱、易伤与格挡按什么顺序结算？",
                "同时有虚弱与易伤，伤害应在哪一步向下取整？",
                "普通攻击的力量加成在乘法修正之前还是之后，格挡又何时扣除？",
            ),
            [
                ("core/hooks.rs", 103, 110),
                ("core/hooks.rs", 3685, 3693),
                ("core/hooks.rs", 3998, 4059),
                ("core/hooks.rs", 4119, 4146),
                ("core/hooks.rs", 12625, 12649),
                ("core/damage.rs", 827, 858),
            ],
            {
                "question": "基础6伤害、4力量，攻击者虚弱且目标易伤，目标有3格挡，无其他修正；目标损失多少生命？",
                "answer": 8,
            },
        ),
        _rule(
            "block_order",
            "block",
            "获得格挡的修正",
            "只有敏捷与脆弱修正时，普通卡牌格挡先加敏捷，再乘脆弱的四分之三，最后向下取整；若结果小于0，则获得0格挡。药水等不受这两种修正的格挡直接按原数值获得。",
            (
                "敏捷和脆弱怎样共同修改普通卡牌提供的格挡？",
                "获得格挡时，加敏捷与乘脆弱先做哪一步？",
                "敏捷和脆弱会修改所有来源的格挡吗，格挡如何取整？",
            ),
            [
                ("core/hooks.rs", 109, 110),
                ("core/hooks.rs", 4856, 4873),
                ("core/hooks.rs", 4953, 4960),
                ("core/hooks.rs", 13213, 13220),
                ("core/hooks.rs", 13305, 13319),
                ("content/potions/dispatch/block_potion.rs", 18, 26),
            ],
            {
                "question": "基础提供5格挡的普通卡牌，角色4敏捷且脆弱，无其他修正，实际获得几点格挡？",
                "answer": 6,
            },
        ),
        _rule(
            "block_clear",
            "turn",
            "格挡清除时机",
            "从自己的第二个回合起，玩家在回合开始、能量补充和常规抽牌之前清除原有格挡；格挡通常保留经过敌方行动，阻止清除的效果另行处理。第一个玩家回合不会执行这次清除。",
            (
                "玩家的普通格挡在什么时候清除？",
                "格挡是在玩家回合结束就消失，还是在下次自己的回合开始清除？",
                "回合初清格挡、补能量和抽牌三者的顺序是什么，首回合是否清除？",
            ),
            [
                ("core/combat_loop.rs", 909, 956),
                ("core/combat_loop.rs", 987, 997),
                ("core/combat_loop.rs", 1498, 1502),
            ],
            _choice(
                "没有保留格挡效果，敌人行动后还剩7格挡；进入第二个玩家回合且无新格挡来源，会怎样？",
                (
                    "先清为0，再补能量与常规抽牌",
                    "抽牌后才清为0",
                    "继续保留7点直到战斗结束",
                    "转化为7点能量",
                ),
                "A",
            ),
        ),
        _rule(
            "potion_belt",
            "potions",
            "药水栏容量",
            "初始药水栏通常有3格，进阶4及以上减少1格成为2格；高进阶沿用这一次减少，不逐档重复扣格。获得增加容量的效果可以扩展药水栏。新获得的药水装入最靠前的空位；没有空位时无法再装入，需要先腾出空位。",
            (
                "基础药水栏有几格，在哪个进阶减少？",
                "进阶4以后药水容量会不会继续逐档减少，容量还能增加吗？",
                "普通获取药水时怎样选空位，全部占满又会怎样？",
            ),
            [
                ("core/runstate.rs", 2212, 2212),
                ("core/run_manager.rs", 959, 961),
                ("core/runstate.rs", 2757, 2763),
                ("core/runstate.rs", 2773, 2795),
            ],
            {"question": "没有扩容效果，进阶10的初始药水栏最多装几瓶？", "answer": 2},
        ),
    ]
    ascensions: list[tuple[str, str, list[tuple[str, int, int]], Record]] = [
        (
            "进阶0",
            "进阶0是基础档，没有进阶1至10增加的难度变化；更高进阶会保留低进阶已经生效的难度变化。",
            [("core/run_manager.rs", 953, 993), ("core/ascension.rs", 44, 53)],
            {"question": "所有进阶修正均未启用的基础档是几阶？", "answer": 0},
        ),
        (
            "进阶1",
            "进阶1及以上，生成标准地图时用于安排精英房的数量从5增加到8，为原数量的1.6倍；受房间位置限制，实际地图或某条路线上的精英房数量可能更少。",
            [("core/map_generator.rs", 526, 532), ("core/map_generator.rs", 369, 377)],
            {
                "question": "标准地图的精英房安排数量在进阶1增加到多少个（房间放置仍受地图限制）？",
                "answer": 8,
            },
        ),
        (
            "进阶2",
            "进阶2及以上，先古入口只恢复已损失生命的80%，恢复量向下取整；铁甲战士初始80点生命上限时，在涅奥入口后的生命为64。",
            [
                ("core/runstate.rs", 83, 91),
                ("core/runstate.rs", 3389, 3400),
                ("core/run_manager.rs", 953, 957),
                ("core/characters.rs", 50, 56),
            ],
            {
                "question": "进阶2，先古入口前上限80、当前23点生命，无其他治疗修正，恢复后生命是多少？",
                "answer": 68,
            },
        ),
        (
            "进阶3",
            "进阶3及以上，普通战斗、精英与首领的常规金币奖励上下界各乘四分之三并截去小数，再抽取奖励；部分特殊遭遇采用自己的金币奖励范围。宝箱金币先抽数值再乘四分之三并截去小数。初始金币不受影响，仍为99。",
            [
                ("core/runstate.rs", 75, 78),
                ("core/runstate.rs", 5493, 5513),
                ("core/run_manager.rs", 2504, 2509),
                ("core/run_manager.rs", 934, 936),
                ("core/characters.rs", 50, 56),
            ],
            {"question": "进阶3时，按标准规则开局的初始金币有多少？", "answer": 99},
        ),
        (
            "进阶4",
            "进阶4及以上，初始药水栏减少1格，由3格变为2格；后续进阶累计保留该修正。",
            [
                ("core/runstate.rs", 87, 87),
                ("core/runstate.rs", 2212, 2212),
                ("core/run_manager.rs", 959, 961),
            ],
            {"question": "升到进阶4时，初始药水栏比进阶3少几格？", "answer": 1},
        ),
        (
            "进阶5",
            "进阶5及以上，初始牌组额外加入1张进阶之灾；更高进阶不会因每升一档再加1张。",
            [("core/run_manager.rs", 971, 979)],
            {"question": "从进阶4升到进阶5，初始牌组新增几张进阶之灾？", "answer": 1},
        ),
        (
            "进阶6",
            "进阶6及以上，无折扣时商店移除卡牌的首次价格从75金币变为100金币，每次购买后的涨价从25金币变为50金币；已购买次数按整局累计。",
            [("core/shop.rs", 100, 113), ("core/shop.rs", 231, 241)],
            {
                "question": "进阶6，本局此前已购买2次商店移除卡牌，无折扣，下次费用是多少金币？",
                "answer": 200,
            },
        ),
        (
            "进阶7",
            "进阶7及以上，稀有牌出现几率的基础值降低：普通战斗由3%变为1.49%，精英战斗由10%变为5%，商店由9%变为4.5%；实际几率还受连续未获得稀有牌带来的加成影响。未获得稀有牌时，这项加成每次提高的幅度由1个百分点降为0.5个百分点。非稀有奖励牌的升级几率随幕数增加，每幕的增加幅度由25%降为12.5%。",
            [
                ("core/card_rewards.rs", 102, 142),
                ("core/card_rewards.rs", 217, 277),
                ("core/card_rewards.rs", 522, 540),
                ("core/run_manager.rs", 988, 988),
            ],
            _choice(
                "进阶6升到7，非稀有奖励牌的按幕升级率增量怎样变化？",
                ("每幕12.5%变25%", "每幕25%变12.5%", "每幕25%变0%", "每幕25%保持不变"),
                "B",
            ),
        ),
        (
            "进阶8",
            "进阶8及以上，敌人通常拥有更多生命，部分敌人的攻击和格挡也会提高；具体增加多少取决于敌人和行动，无法用一个固定倍率概括。",
            [
                ("core/ascension.rs", 24, 31),
                ("core/ascension.rs", 44, 53),
                ("core/monsters.rs", 861, 882),
                ("content/ascension_scaling.rs", 554, 598),
            ],
            {"question": "敌人的生命通常从几阶开始提高？", "answer": 8},
        ),
        (
            "进阶9",
            "进阶9及以上，敌人的攻击伤害等行动效果进一步提高，也可能获得更多格挡、攻击次数或增益；具体变化取决于敌人和行动。",
            [
                ("core/ascension.rs", 24, 31),
                ("content/ascension_scaling.rs", 554, 648),
                ("content/monster_dispatch.rs", 567, 571),
            ],
            {
                "question": "敌人的攻击伤害通常从几阶开始进一步提高？",
                "answer": 9,
            },
        ),
        (
            "进阶10",
            "进阶10在最终幕安排连续两个首领；前面的各幕不因此变为双首领，并累计保留先前进阶修正。",
            [
                ("core/run_manager.rs", 993, 993),
                ("core/run_manager.rs", 4477, 4479),
                ("core/map.rs", 351, 363),
            ],
            _choice(
                "达到最高进阶时，哪一处增加第二场连续首领战？",
                ("每幕都增加", "仅第一幕增加", "仅第二幕增加", "最终幕增加"),
                "D",
            ),
        ),
    ]
    for level, (title, text, spans, exam) in enumerate(ascensions):
        rows.append(
            _rule(
                f"ascension_{level}",
                "ascension_low"
                if level < 4
                else "ascension_mid"
                if level < 8
                else "ascension_high",
                title,
                text,
                (
                    f"{title}新增什么通用规则？",
                    f"请说明{title}的全局修正及适用范围。",
                    f"处于{title}时，应怎样理解本档的难度变化？",
                ),
                spans,
                exam,
            )
        )
    # 扩展主题可按需出题；默认预览不纳入，不计作默认覆盖。
    extras = [
        (
            "explicit_shuffle",
            "主动洗牌",
            "主动洗牌可将弃牌堆合入尚未耗尽的抽牌堆，和自动空堆洗牌不同。",
            [("core/cards.rs", 3398, 3423)],
        ),
        (
            "cost_expiry",
            "临时费用的持续时间",
            "临时费用改变可以只持续到这张牌打出时、只在当回合有效，或持续整场战斗；到相应时机后结束。",
            [("core/energy_cost.rs", 300, 322)],
        ),
        (
            "generated_hooks",
            "满手生成牌与相关效果",
            "新生成的牌即使因手牌已满进入弃牌堆，也仍算本场生成过的牌。",
            [("core/card_effects.rs", 4196, 4281)],
        ),
    ]
    extra_questions = {
        "explicit_shuffle": (
            "主动洗牌时，弃牌堆会怎样处理？",
            "抽牌堆尚未用完时，主动洗牌能合入弃牌堆吗？",
            "主动洗牌与抽牌触发的自动洗牌有何区别？",
        ),
        "cost_expiry": (
            "临时费用改变能持续多久？",
            "费用变化可以只持续到打出，或持续整场战斗吗？",
            "应如何区分当回合、直到打出和整场战斗的费用修改？",
        ),
        "generated_hooks": (
            "生成牌进入弃牌堆后，还会计入本场生成数量吗？",
            "手牌已满时，新生成的牌还能引发生成牌时产生的效果吗？",
            "新生成的牌放入弃牌堆，会改变它属于本场生成牌这一点吗？",
        ),
    }
    extra_exams = {
        "explicit_shuffle": _choice(
            "抽牌堆仍有牌时，发动主动洗牌且无其他效果，应怎样处理弃牌堆？",
            (
                "弃牌堆保持不动",
                "弃牌堆合入抽牌堆并一起洗牌",
                "弃牌堆全部消耗",
                "弃牌堆全部加入手牌",
            ),
            "B",
        ),
        "cost_expiry": _choice(
            "下列哪项可以描述临时费用改变的持续范围？",
            ("仅下一次抽牌前", "仅下三次打出前", "仅下次受伤前", "整场战斗"),
            "D",
        ),
        "generated_hooks": {
            "question": "战斗持续、手牌已有10张，无其他效果，向手中生成3张新牌；本场生成数量应增加几张？",
            "answer": 3,
        },
    }
    for ident, title, text, spans in extras:
        if ident == "generated_hooks":
            text = "战斗持续时，新生成的牌即使因手牌已满进入弃牌堆，也仍算本场生成过的牌，还能引发生成牌时产生的效果；具体效果取决于相关卡牌、能力或遗物。"
        rows.append(
            _rule(
                ident,
                "deferred",
                title,
                text,
                extra_questions[ident],
                spans,
                extra_exams[ident],
                selected=False,
            )
        )
    rows.extend(
        [
            _rule(
                "turn_end_hand",
                "turn",
                "普通回合末手牌处理",
                "战斗持续且没有保留、虚无或其他改变手牌去向的效果时，玩家回合结束会将未打出的手牌移入弃牌堆；这些牌没有被消耗，也没有从主牌组永久删除，之后可随普通洗牌再次抽到。",
                (
                    "没有特殊效果，回合结束时未打出的普通手牌去哪里？",
                    "普通回合末弃牌会消耗手牌或永久删牌吗？",
                    "回合末弃掉的普通手牌，之后还能通过洗牌抽回来吗？",
                ),
                [
                    ("core/combat_loop.rs", 4192, 4243),
                    ("core/cards.rs", 3315, 3332),
                ],
                _choice(
                    "战斗继续、没有保留或其他相关效果，手中剩下一张普通打击，结束回合后应怎样处理？",
                    ("留在手中", "进入消耗牌堆", "进入弃牌堆", "从主牌组永久删除"),
                    "C",
                ),
                selected=False,
            ),
            _rule(
                "retain",
                "turn",
                "保留",
                "保留牌不会因回合结束时的普通弃牌而离开手牌；保留不抵消更早发生的虚无消耗。",
                (
                    "保留能阻止哪种弃牌，能阻止虚无吗？",
                    "说明保留在回合末的作用及与虚无的关系。",
                    "同时保留和虚无的牌，回合末还能留下吗？",
                ),
                [
                    ("core/cards.rs", 782, 782),
                    ("core/combat_loop.rs", 3623, 3698),
                    ("core/combat_loop.rs", 4160, 4190),
                    ("core/combat_loop.rs", 4228, 4243),
                ],
                _choice(
                    "战斗持续，一张手牌有保留、没有虚无，且没有其他离手效果；结束回合后它在哪里？",
                    ("消耗牌堆", "手牌", "抽牌堆", "弃牌堆"),
                    "B",
                ),
                selected=False,
            ),
            _rule(
                "ethereal",
                "turn",
                "虚无",
                "战斗持续时，虚无牌若在回合结束时仍在手中，就会被消耗；这项处理先于普通弃牌与保留处理。虚无本身不禁止打出。",
                (
                    "虚无在何时、什么条件下消耗牌，是否禁止打出？",
                    "手中虚无牌到回合末怎样处理，顺序如何？",
                    "请解释虚无的触发条件和与保留的先后关系。",
                ),
                [
                    ("core/cards.rs", 780, 780),
                    ("core/combat_loop.rs", 3623, 3698),
                    ("core/combat_loop.rs", 3919, 3945),
                    ("core/combat_loop.rs", 4228, 4243),
                ],
                _choice(
                    "战斗持续，手中一张牌同时有虚无和保留，未被打出且没有其他效果，结束回合后会怎样？",
                    ("靠保留留在手中", "进入弃牌堆", "自动打出", "进入消耗牌堆"),
                    "D",
                ),
                selected=False,
            ),
            _rule(
                "exhaust",
                "shuffle",
                "消耗",
                "没有改变打出后去向的其他效果时，带消耗的牌打出结算后进入消耗牌堆；普通抽牌和洗牌不会把它送回手牌。消耗只影响本场战斗中的牌堆去向，不会永久删掉主牌组中的牌。",
                (
                    "消耗牌打出后去哪里，会永久删牌吗？",
                    "说明消耗与普通弃牌、整局移除的区别。",
                    "一张消耗牌结算后如何处理，普通洗牌能抽回它吗？",
                ),
                [
                    ("core/cards.rs", 784, 784),
                    ("core/combat_loop.rs", 10645, 10661),
                    ("core/cards.rs", 2038, 2074),
                    ("core/cards.rs", 3315, 3332),
                ],
                _choice(
                    "一张主牌组中的消耗牌已在本场战斗打出并结算，无其他效果；随后普通洗牌，哪项正确？",
                    (
                        "仍在消耗牌堆，主牌组未因此少牌",
                        "洗回抽牌堆，主牌组未因此少牌",
                        "仍在消耗牌堆，主牌组已永久少牌",
                        "自动回到手牌，主牌组已永久少牌",
                    ),
                    "A",
                ),
                selected=False,
            ),
            _rule(
                "innate",
                "turn",
                "固有",
                "固有牌在战斗首次起手抽牌时优先进入手牌；固有不保证之后每回合再次抽到，也不改变打出后的消耗规则。",
                (
                    "固有作用于哪个抽牌时点，会改变消耗吗？",
                    "请说明固有与每回合抽牌、打出后去向的关系。",
                    "固有牌是否每回合自动回手，为什么？",
                ),
                [
                    ("core/cards.rs", 786, 786),
                    ("core/combat_loop.rs", 1430, 1506),
                    ("core/combat_loop.rs", 10645, 10661),
                ],
                _choice(
                    "一张同时有固有和消耗的牌起手入手后被打出，结算完成且无其他效果，下个玩家回合会怎样？",
                    (
                        "固有让它自动回手",
                        "固有使它进入弃牌堆",
                        "仍在消耗牌堆，固有不令它自动回手",
                        "固有使它从主牌组永久删除",
                    ),
                    "C",
                ),
                selected=False,
            ),
        ]
    )
    return rows


def inventory() -> Record:
    """完整的本轮已审阅规则清单；应先由调用方输出，再生成样例。"""
    rows = _rules()
    selected = [r for r in rows if r["selected"]]
    hand = next(r for r in rows if r["id"] == "hand_limit")
    actual = int(hand["sources"][0]["quote"].split("=")[1].strip().rstrip(";"))
    return {
        "category": CATEGORY,
        "game_version": VERSION,
        "scope": "通用单人规则及进阶0至10；计数单位为所列规则主题，不穷举所有实体特例。",
        "rules": [
            {k: v for k, v in row.items() if k not in {"qa", "exam"}} for row in rows
        ],
        "total_entities": len(rows),
        "selected_entities": len(selected),
        "preview_documents": len({r["group"] for r in selected}),
        "preview_document_unit": "相关规则分组归并成文：21个规则主题合并为9篇默认预览文档。",
        "full_document_unit": "每个规则主题单独成文：29个主题对应29篇独立文档，可用rule_record按主题生成。",
        "keyword_cross_sources": [
            {
                "rule_id": row["id"],
                "term_record_id": f"term/{row['id']}",
                "term_module": "datagen/knowledge/structure/terms.py",
                "sources": row["sources"],
                "note": "与术语类共享关键词语义及生产证据；通用规则类单独成文和闭卷，不重复计作新增关键词。",
            }
            for row in rows
            if row["id"] in {"retain", "ethereal", "exhaust", "innate"}
        ],
        "full_coverage": {
            "numerator": len(rows),
            "denominator": len(rows),
            "unit": "已列规则主题",
        },
        "full_uncovered": [],
        "full_estimate_documents": len(rows),
        "full_estimate_qa": len(rows) * 3
        + sum(len(v["qa"]) for v in _calculations().values()),
        "full_estimate_exam": len(rows),
        "estimate_basis": "每个规则主题独立成文、至少3种训练问法与1道闭卷题；全量问答估算包含当前6组各3题的18条计算问答，共29×3＋18＝105条。",
        "coverage": {
            "numerator": len(selected),
            "denominator": len(rows),
            "unit": "已列规则主题",
        },
        "uncovered": [
            {
                "id": r["id"],
                "title": r["title"],
                "reason": "未纳入默认9篇预览；可用rule_record按主题生成文档和问答",
            }
            for r in rows
            if not r["selected"]
        ],
        "outside_scope": [
            "各敌人逐行动的进阶数值全表",
            "所有遗物、能力、附魔与多人模式对基础规则的特例",
            "出牌费用优先级全组合",
            "状态施加、死亡、奖励与事件的完整触发顺序",
        ],
        "oral_checks": [
            {
                "claim": "手牌上限为10张",
                "result": "相符" if actual == 10 else "有差异",
                "actual": f"通常最多持有{actual}张手牌，满手时抽牌停止；向手牌生成的新牌进入弃牌堆。",
                "evidence": [
                    s
                    for r in rows
                    if r["id"] in {"hand_limit", "full_draw", "full_generate"}
                    for s in r["sources"]
                ],
            }
        ],
        "runtime_checks": "CPU独立检查显式使用版本与种子200以上；生成函数只读源码，不将算术对照冒充游戏执行。",
    }


def _calculations() -> dict[str, Record]:
    """同一机制至少三组不同条件；闭卷另用未出现的数值。"""
    result: dict[str, Record] = {}
    for group in (
        "hand",
        "shuffle",
        "damage",
        "block",
        "ascension_low",
        "ascension_mid",
    ):
        result[group] = {"qa": [], "cases": []}
    for held, requested in ((8, 4), (9, 3), (10, 2)):
        drawn = min(10 - held, requested)
        result["hand"]["qa"].append(
            {
                "question": f"手牌{held}张，牌堆充足，无其他效果，要求抽{requested}张，实际抽几张？若改为直接生成{requested}张，又有几张进入弃牌堆？",
                "answer": f"实际抽{drawn}张，未抽的牌留在抽牌堆；改为生成时，{requested - drawn}张进入弃牌堆。",
            }
        )
        result["hand"]["cases"].append(
            {
                "held": held,
                "requested": requested,
                "drawn": drawn,
                "overflow": requested - drawn,
            }
        )
    for draw, discard, requested in ((0, 3, 5), (2, 4, 8), (1, 7, 6)):
        answer = min(draw + discard, requested)
        result["shuffle"]["qa"].append(
            {
                "question": f"手牌为空，抽牌堆{draw}张、弃牌堆{discard}张、消耗堆5张；无其他效果要求抽{requested}张，最后抽到多少张？",
                "answer": f"共抽到{answer}张；抽牌堆耗尽时从弃牌堆洗牌，消耗堆不参加。",
            }
        )
        result["shuffle"]["cases"].append(
            {"draw": draw, "discard": discard, "requested": requested, "answer": answer}
        )
    for strength, block in ((1, 0), (3, 4), (5, 2)):
        damage = (6 + strength) * 9 // 8
        result["damage"]["qa"].append(
            {
                "question": f"基础伤害6、力量{strength}，攻击者虚弱且目标易伤，目标{block}格挡，无其他修正，伤害怎样计算？",
                "answer": f"先算6＋{strength}，乘四分之三再乘二分之三，统一向下取整为{damage}；格挡吸收{min(damage, block)}，损失生命{max(0, damage - block)}。",
            }
        )
        result["damage"]["cases"].append(
            {
                "strength": strength,
                "block": block,
                "damage": damage,
                "hp_loss": max(0, damage - block),
            }
        )
    for dexterity in (2, 3, 5):
        answer = (5 + dexterity) * 3 // 4
        result["block"]["qa"].append(
            {
                "question": f"卡牌基础格挡5，角色敏捷{dexterity}且脆弱，无其他修正，获得多少格挡？",
                "answer": f"先加敏捷得{5 + dexterity}，乘四分之三后向下取整，获得{answer}格挡。",
            }
        )
        result["block"]["cases"].append({"dexterity": dexterity, "answer": answer})
    for hp in (10, 30, 55):
        heal = (80 - hp) * 4 // 5
        result["ascension_low"]["qa"].append(
            {
                "question": f"进阶2，上限80、当前{hp}点生命，进入先古房间且无其他治疗效果，恢复多少，最后多少？",
                "answer": f"缺失{80 - hp}点，恢复其80%并向下取整得{heal}点，最后{hp + heal}点生命。",
            }
        )
        result["ascension_low"]["cases"].append(
            {"hp": hp, "healed": heal, "after": hp + heal}
        )
    for used in (0, 1, 3):
        normal, advanced = 75 + 25 * used, 100 + 50 * used
        result["ascension_mid"]["qa"].append(
            {
                "question": f"本局已经购买{used}次商店移除卡牌，无折扣，下一次在进阶5和进阶6各需多少金币？",
                "answer": f"进阶5为{normal}金币；进阶6为{advanced}金币。",
            }
        )
        result["ascension_mid"]["cases"].append(
            {"used": used, "normal": normal, "advanced": advanced}
        )
    return result


def rule_record(rule_id: str) -> Record:
    """按需生成一个独立规则文档，覆盖清单全部主题；不改变默认分组预览。"""
    rule = next((r for r in _rules() if r["id"] == rule_id), None)
    if rule is None:
        raise ValueError(f"未知通用规则主题：{rule_id}")
    return {
        "id": f"structure.rules.{rule_id}",
        "category": CATEGORY,
        "title": rule["title"],
        "text": rule["text"],
        "qa": rule["qa"],
        "exam": rule["exam"],
        "metadata": {
            "game_version": VERSION,
            "sources": rule["sources"],
            "facts": [
                {
                    "id": rule_id,
                    "qa_indices": list(range(len(rule["qa"]))),
                    "exam_indices": list(range(len(rule["exam"]))),
                    "sources": rule["sources"],
                }
            ],
            "evidence_kind": "production_source",
            "runtime_validation": "按需主题依生产证据出题；额外触发组合未作穷举运行核验",
        },
    }


def build_full_records() -> list[Record]:
    """全29主题各成一篇；18条计算问答关联到六个代表主题，离线生成。"""
    catalog = inventory()
    rows = {r["id"]: r for r in catalog["rules"]}
    records = [rule_record(ident) for ident in rows]
    associations = {
        "hand": ("full_draw", ("hand_limit", "full_draw", "full_generate")),
        "shuffle": ("reshuffle", ("reshuffle",)),
        "damage": ("damage_order", ("damage_order",)),
        "block": ("block_order", ("block_order",)),
        "ascension_low": ("ascension_2", ("ascension_2",)),
        "ascension_mid": ("ascension_6", ("ascension_6",)),
    }
    by_id = {r["metadata"]["facts"][0]["id"]: r for r in records}
    for record in records:
        record["metadata"].update(
            calculation_cases=[], calculation_qa_indices=[], calculation_sources=[]
        )
    for group, calculation in _calculations().items():
        ident, dependencies = associations[group]
        record = by_id[ident]
        start = len(record["qa"])
        record["qa"].extend(calculation["qa"])
        evidence = []
        for dependency in dependencies:
            for citation in rows[dependency]["sources"]:
                if citation not in evidence:
                    evidence.append(citation)
                if citation not in record["metadata"]["sources"]:
                    record["metadata"]["sources"].append(citation)
        record["metadata"].update(
            calculation_group=group,
            calculation_cases=calculation["cases"],
            calculation_qa_indices=list(range(start, len(record["qa"]))),
            calculation_rule_ids=list(dependencies),
            calculation_sources=evidence,
        )
    return records


def build_records() -> list[Record]:
    """选择代表性紧凑文档；每个规则事实有三问法，逐项保留证据关联。"""
    catalog = inventory()  # 规则清单先于任何出题/组文步骤。
    calculations = _calculations()
    groups: dict[str, list[Record]] = {}
    selected_ids = {r["id"] for r in catalog["rules"] if r["selected"]}
    for rule in _rules():
        if rule["id"] in selected_ids:
            groups.setdefault(rule["group"], []).append(rule)
    titles = {
        "hand": "手牌上限与爆满处理",
        "turn": "玩家回合开始的基础流程",
        "shuffle": "空堆抽牌与自动洗牌",
        "damage": "伤害的加法、乘法、取整和格挡",
        "block": "敏捷、脆弱与获得格挡",
        "potions": "药水栏容量与获取",
        "ascension_low": "进阶0至3的通用修正",
        "ascension_mid": "进阶4至7的通用修正",
        "ascension_high": "进阶8至10的通用修正",
    }
    records: list[Record] = []
    for group, rules in groups.items():
        calc = calculations.get(group, {"qa": [], "cases": []})
        qa, exam, sources, facts = [], [], [], []
        for rule in rules:
            start = len(qa)
            qa.extend(rule["qa"])
            exam_start = len(exam)
            exam.extend(rule["exam"])
            sources.extend(s for s in rule["sources"] if s not in sources)
            facts.append(
                {
                    "id": rule["id"],
                    "qa_indices": list(range(start, len(qa))),
                    "exam_indices": list(range(exam_start, len(exam))),
                    "sources": rule["sources"],
                }
            )
        qa.extend(calc["qa"])
        records.append(
            {
                "id": f"structure.rules.{group}",
                "category": CATEGORY,
                "title": titles[group],
                "text": "\n".join(f"{r['title']}：{r['text']}" for r in rules),
                "qa": qa,
                "exam": exam,
                "metadata": {
                    "game_version": VERSION,
                    "sources": sources,
                    "facts": facts,
                    "calculation_cases": calc["cases"],
                    "calculation_sources": sources if calc["cases"] else [],
                    "evidence_kind": "production_source",
                    "runtime_validation": "见独立CPU测试；文档生成不启动游戏",
                },
            }
        )
    return records


def boundary_check_specs() -> list[Record]:
    """复用 lean_checks 的合法动作场景；所有场景显式避开评测种子。"""

    def check(path: str, expected: int, **kw: Any) -> Record:
        return {
            "key": path,
            "path": path,
            "measure": "value",
            "expected": expected,
            **kw,
        }

    cases = [
        (
            "full_draw",
            "draw_count",
            {"deck": ["ANGER"] * 12, "potions": ["SWIFT_POTION"] * 3},
            [{"op": "drink", "slot": 0}] * 3,
            [
                check("hand_count", 8, after=1),
                check("hand_count", 10, after=2),
                check("hand_count", 10, after=3),
                check("card_count", 2, pile="draw_pile"),
                check("card_count", 0, pile="discard_pile"),
            ],
        ),
        (
            "full_generate",
            "generated_card",
            {"deck": ["BLADE_DANCE"] * 5},
            [{"op": "play", "card": "BLADE_DANCE"}] * 3,
            [
                check("hand_count", 7, after=1),
                check("hand_count", 9, after=2),
                check("hand_count", 10, after=3),
                check("card_count", 8, card="SHIV", pile="hand"),
                check("card_count", 1, card="SHIV", pile="discard_pile"),
            ],
        ),
        (
            "empty_draw",
            "draw_count",
            {"deck": ["ANGER"] * 5},
            [{"op": "end_turn"}],
            [
                check("hand_count", 5),
                check("card_count", 0, pile="draw_pile"),
                check("card_count", 0, pile="discard_pile"),
                check("energy", 3),
            ],
        ),
        (
            "both_empty",
            "draw_count",
            {"deck": ["ANGER"] * 2, "potions": ["SWIFT_POTION"]},
            [{"op": "drink", "slot": 0}],
            [check("hand_count", 2)],
        ),
        (
            "block_clear",
            "sequence",
            {"deck": ["DEFEND_IRONCLAD"] * 10},
            [{"op": "play", "card": "DEFEND_IRONCLAD"}] * 3 + [{"op": "end_turn"}],
            [
                check("block", 5, after=1),
                check("energy", 2, after=1),
                check("block", 15, after=3),
                check("energy", 0, after=3),
                check("block", 0, after=4),
                check("energy", 3, after=4),
                check("hand_count", 5, after=4),
            ],
        ),
    ]
    return [
        {
            "id": f"structure.rules.{ident}",
            "template": template,
            "scenario": {"seed": 220 + i, "game_version": VERSION, **scenario},
            "steps": steps,
            "checks": checks,
        }
        for i, (ident, template, scenario, steps, checks) in enumerate(cases)
    ]


def audit_sampling() -> Record:
    """真实执行与源码引用分开；原生夹具不恢复或修改牌实例。"""
    from datagen.knowledge.structure.general_audit import audit_sampling as audit

    return audit(
        inventory(), sum(len(group["qa"]) for group in _calculations().values())
    )
