"""仅从既有通用/遭遇规则记录改写玩家问答；不读预览、不运行引擎、不写产物。"""

from __future__ import annotations

import re
from typing import Any

from datagen.knowledge.structure import natural_terms

Record = dict[str, Any]


def _n(question: str, value: float, kind: str = "direct") -> Record:
    return {
        "question": question,
        "answer": str(value),
        "question_kind": kind,
        "answer_type": "number",
        "format_answer": value,
    }


def _b(question: str, yes: bool, detail: str = "") -> Record:
    value = "是" if yes else "否"
    return {
        "question": question,
        "answer": value + ("。" + detail if detail else "。"),
        "question_kind": "boolean",
        "answer_type": "boolean",
        "format_answer": value,
    }


def _e(question: str, answer: str, kind: str = "direct") -> Record:
    return {
        "question": question,
        "answer": answer,
        "question_kind": kind,
        "answer_type": "explanation",
    }


def _name(question: str, answer: str, kind: str = "direct") -> Record:
    return {
        "question": question,
        "answer": answer,
        "question_kind": kind,
        "answer_type": "name",
        "format_answer": answer,
    }


def _match(pattern: str, text: str) -> re.Match[str]:
    match = re.search(pattern, text)
    if match is None:
        raise ValueError(f"原问答缺少事实依据：{pattern}")
    return match


def _number(pattern: str, text: str) -> int:
    return int(_match(pattern, text)[1])


def _attach(
    record: Record, suffix: str, rows: list[Record], indices: list[int]
) -> list[Record]:
    if len(rows) < 10 or len({r["question"] for r in rows}) != len(rows):
        raise ValueError(f"问法数量或唯一性不合要求：{suffix}")
    if sum(r["question_kind"] != "direct" for r in rows) * 10 < len(rows) * 4:
        raise ValueError(f"情境、比较或正反问不足：{suffix}")
    for row in rows:
        row.update(fact_id=f"{record['id']}.{suffix}", source_qa_indices=list(indices))
    return rows


def _general(record: Record, ident: str, text: str) -> list[Record]:
    rows: list[Record]
    if ident in {"retain", "ethereal", "exhaust", "innate"}:
        # 仅适配传入事实，复用术语自然问法；_attach 恢复通用规则事实关联。
        indices = list(record["metadata"]["facts"][0]["qa_indices"])
        rows = natural_terms.rewrite(
            {
                "id": f"term/{ident}",
                "title": record["title"],
                "qa": record["qa"],
                "exam": record["exam"],
                "metadata": {
                    "fact_groups": [
                        {
                            "answer": text,
                            "questions": [record["qa"][i]["question"] for i in indices],
                            "source_indices": list(
                                range(len(record["metadata"]["sources"]))
                            ),
                        }
                    ]
                },
            }
        )
        # 术语短答带句号，规则协议要求名称原值、是非答以“是／否”开头。
        for row in rows:
            if row["answer_type"] in {"name", "number"}:
                row["answer"] = str(row["format_answer"])
            elif row["answer_type"] == "boolean" and not row["answer"].startswith(
                row["format_answer"]
            ):
                row["answer"] = row["format_answer"] + "。" + row["answer"]
    elif ident == "turn_end_hand":
        rows = [
            _name(
                "战斗继续，没有保留或其他相关效果，未打出的普通手牌在回合末去哪里？",
                "弃牌堆",
            ),
            _b("没有特殊效果，结束回合会把剩余普通手牌全部消耗吗？", False),
            _b("普通回合末弃牌会从主牌组永久删除这些牌吗？", False),
            _b("回合末弃掉的普通牌，之后能随正常洗牌再次抽到吗？", True),
            _n(
                "战斗继续，手中剩3张普通牌且无其他效果，结束回合时有几张移入弃牌堆？",
                3,
                "scenario",
            ),
            _e(
                "普通回合末弃牌与消耗，在之后正常洗牌时有什么差别？",
                "普通弃牌可洗回抽牌堆，消耗牌不参加普通洗牌。",
                "comparison",
            ),
            _b("没有保留或其他相关效果，未打出的普通手牌会自动留下等下回合吗？", False),
            _e(
                "结束回合后普通牌不在手里了，是否就代表整局失去了这些牌？",
                "没有；普通回合末弃牌只是移入弃牌堆。",
                "scenario",
            ),
            _name(
                "没有相关特殊效果，什么回合时点会把未打出的普通手牌送入弃牌堆？",
                "玩家回合结束时",
                "reverse",
            ),
            _n(
                "战斗继续，手中2张普通牌且没有特殊效果，回合末弃牌后还剩几张手牌？",
                0,
                "scenario",
            ),
        ]
    elif ident == "hand_limit":
        cap = _number(r"最多持有(\d+)张", text)
        rows = [
            _n("手里通常最多能留几张牌？", cap),
            _n(f"已有{cap - 2}张手牌，还能再放几张才满？", 2, "scenario"),
            _b(f"没有改变上限的效果，能同时拿着{cap + 1}张手牌吗？", False),
            _b(f"拿到第{cap}张牌时，手牌算满了吗？", True),
            _n("手上只有1张牌，离满手还差几张？", cap - 1, "scenario"),
            _b("抽进来的牌和生成到手里的牌，都受手牌容量限制吗？", True),
            _e(
                "抽牌和生成牌，哪一种能让正常手牌超过上限？",
                "两种都不能。",
                "comparison",
            ),
            _n("没有额外效果时，满手一共是多少张？", cap),
            _n("离满手只差1张时，现在手上有几张？", cap - 1, "reverse"),
            _b(f"手上有{cap - 1}张时，是否还留着一个空位？", True),
        ]
    elif ident == "full_draw":
        cap = _number(r"达到(\d+)张", text)
        rows = [
            _n(f"手牌已经{cap}张，再抽3张实际上能拿到几张？", 0, "scenario"),
            _b("手牌已满还要求抽牌，会把没抽成的牌丢掉吗？", False),
            _name("满手时没抽成的牌仍在哪个牌堆？", "抽牌堆"),
            _b("手牌已满、抽牌堆为空，这次抽牌还会洗弃牌堆吗？", False),
            _n(
                f"有{cap - 1}张手牌，抽牌堆足够，直接要求抽3张能抽几张？", 1, "scenario"
            ),
            _n(
                f"手牌{cap - 1}张含未升级的快速检索，能量和牌堆充足且无其他效果，打出它实际抽到几张？",
                2,
                "scenario",
            ),
            _n(
                f"手牌已满共{cap}张，含未升级的快速检索，能量和牌堆充足且无其他效果，打出它实际抽到几张？",
                1,
                "scenario",
            ),
            _e(
                f"同样有{cap - 1}张手牌且牌堆充足，直接抽3张与打出手中的未升级快速检索，实际抽到的数量为何不同？无其他效果且能量足够。",
                "直接抽只空1位，抽1张；打出快速检索先腾出1位，空2位，抽2张。",
                "comparison",
            ),
            _e(
                "抽牌时刚好把手牌填满，剩下的抽牌次数怎么办？",
                "停止抽牌，剩余牌留在抽牌堆。",
            ),
            _b("满手抽不到牌，会把抽牌堆顶的牌消耗掉吗？", False),
            _n(
                f"手上{cap - 2}张牌，牌堆足够，要求抽5张后有几张手牌？", cap, "scenario"
            ),
            _b(
                "满手时抽牌与生成牌，没进手的牌去向一样吗？",
                False,
                "没抽成的留在抽牌堆，新生成的进入弃牌堆。",
            ),
            _e(
                "为什么抽牌堆还有牌，抽牌却停了？题设是手牌已满且没有其他效果。",
                "因为手牌没有空位。",
                "reverse",
            ),
        ]
    elif ident == "full_generate":
        cap = _number(r"超过(\d+)张", text)
        rows = [
            _name("战斗持续，满手时直接生成到手里的新牌放到哪里？", "弃牌堆"),
            _n(
                f"战斗持续，手上{cap - 1}张，直接生成3张，几张进弃牌堆？", 2, "scenario"
            ),
            _b("战斗持续，满手时生成的新牌会直接消失吗？", False),
            _b("战斗持续，一次生成多张牌时，会先用掉手牌的空位吗？", True),
            _n(f"战斗持续，手上{cap - 2}张，生成4张后手牌有几张？", cap, "scenario"),
            _b(
                "战斗持续、无其他效果，满手时生成牌和抽牌，都会让原来的抽牌堆保持不动吗？",
                True,
                "直接生成到手里的新牌改放弃牌堆；没抽成的牌仍留在抽牌堆。",
            ),
            _n(f"战斗持续，手上{cap}张，直接生成2张，弃牌堆增加几张？", 2, "scenario"),
            _e("战斗持续，生成牌时空位用完了，后面的新牌怎么办？", "放入弃牌堆。"),
            _n(
                f"战斗持续，手上{cap - 3}张，直接生成2张后还剩几个手牌空位？",
                1,
                "scenario",
            ),
            _b(
                "战斗持续，没挤进手牌的新生成牌，是被抽牌上限阻止而根本没有生成吗？",
                False,
                "牌已生成，只是放入弃牌堆。",
            ),
        ]
    elif ident == "turn_energy":
        energy = _number(r"重置为(\d+)点", text)
        rows = [
            _n("没有额外效果，每个自己的回合开始有几点能量？", energy),
            _n("没有能量保留，上回合剩1点，新回合开始有几点？", energy, "scenario"),
            _b("没有能量保留，上回合没花完的能量会自动攒下来吗？", False),
            _b("普通情况下，回合开始是补到最大能量而非在剩余能量上再加一份吗？", True),
            _n(
                f"有保留能量效果，剩2点、当回合最大能量{energy}点，补充后共几点？",
                energy + 2,
                "scenario",
            ),
            _e(
                "能量保留效果改变的是回合开始的哪一步？",
                "在剩余能量上增加当回合最大能量，不再清掉剩余能量。",
            ),
            _b("有保留能量效果，补充后的当前能量可以超过当回合最大能量吗？", True),
            _e(
                f"上回合剩2点，有无能量保留时，新回合的能量有什么差别？最大能量为{energy}。",
                f"没有保留时为{energy}点；有保留时为{energy + 2}点。",
                "comparison",
            ),
            _n("没有额外效果，上回合把能量花到0，新回合补成几点？", energy, "scenario"),
            _e(
                "为什么留着的能量到下回合不见了？题设没有保留能量效果。",
                "普通回合开始会重置能量。",
                "reverse",
            ),
        ]
    elif ident == "turn_draw":
        count = _number(r"基础抽(\d+)张", text)
        rows = [
            _n("没有额外效果，自己的回合开始通常抽多少张？", count),
            _b("回合开始时，是先补能量再进行常规抽牌吗？", True),
            _b("常规抽牌一定能拿满基础张数，即使牌堆已经抽空吗？", False),
            _n(
                "手牌为空，抽牌堆与弃牌堆总共只有3张，常规回合抽到几张？",
                min(3, count),
                "scenario",
            ),
            _n(
                "只有2个手牌空位、牌堆足够，没有抽牌修正，回合开始最多抽几张？",
                min(2, count),
                "scenario",
            ),
            _e(
                "为什么回合开始只抽到2张？题设只剩2个空位且没有其他效果。",
                "手牌空位限制了实际抽牌张数。",
                "reverse",
            ),
            _b("增加最大能量，就一定会增加基础抽牌张数吗？", False),
            _e(
                "常规抽牌数量与实际抽到的张数有什么区别？",
                "实际张数还受手牌空位和可抽牌数量限制。",
                "comparison",
            ),
            _n(
                "手牌为空、抽牌堆足够、没有抽牌修正，第二个自己的回合抽几张？",
                count,
                "scenario",
            ),
            _b("常规抽牌之前的能量补充，需要等牌抽完才发生吗？", False),
        ]
    elif ident == "reshuffle":
        rows = [
            _name("手牌未满，需要继续抽牌但抽牌堆空了，从哪里补牌？", "弃牌堆"),
            _b("抽牌途中抽牌堆空了，弃牌堆还能洗回来继续抽吗？", True),
            _b("抽牌堆和弃牌堆都空了，会把消耗牌洗回来吗？", False),
            _n(
                "手牌为空，抽牌堆0张、弃牌堆4张，要求抽3张且无其他效果，能抽几张？",
                3,
                "scenario",
            ),
            _b("一轮抽牌还没结束，就能在中途洗牌吗？", True),
            _e(
                "自动洗牌后，刚才没有抽完的次数怎么处理？",
                "继续抽，直到次数用完、手牌满或没有可抽的牌。",
            ),
            _n(
                "手牌为空，抽牌堆和弃牌堆都空，消耗堆有6张，要求抽2张能抽几张？",
                0,
                "scenario",
            ),
            _e(
                "抽牌堆见底和两个可抽牌堆全空，对继续抽牌有什么差别？",
                "前者可洗弃牌堆续抽，后者只能停下。",
                "comparison",
            ),
            _b("每抽一张牌前，无论抽牌堆是否为空，都会洗一次牌吗？", False),
            _e(
                "抽牌堆空了却没有洗弃牌堆，题设手牌已经满了，这是为什么？",
                "满手会先停止抽牌。",
                "reverse",
            ),
        ]
    elif ident == "damage_order":
        rows = [
            _e(
                "普通攻击同时有力量、虚弱和易伤，先算哪一项？",
                "先把力量加到基础伤害上。",
            ),
            _b(
                "虚弱和易伤一起影响伤害时，应在每个乘法后都取整吗？",
                False,
                "两者合乘后只向下取整一次。",
            ),
            _e(
                "伤害的小数部分在哪一步舍去？仅有力量、虚弱和易伤。",
                "加力量并完成乘法修正后，统一向下取整。",
            ),
            _b("目标格挡是在力量与易伤等伤害修正之后吸收伤害吗？", True),
            _n(
                "目标生命足够，无格挡；基础伤害6、力量3、目标易伤，无其他修正，失去几点生命？",
                13,
                "scenario",
            ),
            _b("修正后伤害为负数，攻击会反过来治疗目标吗？", False),
            _n("伤害修正算出小于0的结果，最终伤害按多少点计算？", 0, "scenario"),
            _b(
                "先减目标格挡再乘易伤，和正常结算顺序一致吗？",
                False,
                "先完成伤害修正，再由格挡吸收。",
            ),
            _e(
                "为什么同时虚弱和易伤时，逐步取整会算错？",
                "中途舍去小数会改变最后结果。",
                "reverse",
            ),
            _n(
                "目标生命足够，修正后的伤害是8、目标有3格挡，没有其他效果，失去多少生命？",
                5,
                "scenario",
            ),
        ]
    elif ident == "block_order":
        rows = [
            _e("普通卡牌给格挡，敏捷和脆弱先算哪个？", "先加敏捷，再乘脆弱。"),
            _b("普通卡牌的格挡是在乘脆弱之后才加敏捷吗？", False),
            _b("敏捷与脆弱会改变格挡药水提供的格挡吗？", False),
            _n(
                "普通卡牌基础5格挡，角色2敏捷且脆弱，无其他修正，获得几格挡？",
                5,
                "scenario",
            ),
            _e("获得格挡算出小数时如何处理？", "最后向下取整。"),
            _n("普通卡牌的格挡修正后小于0，最终得到多少？", 0, "scenario"),
            _b("格挡修正的负结果会扣掉原有格挡吗？", False),
            _e(
                "卡牌格挡与格挡药水相比，敏捷和脆弱影响哪一类？",
                "普通卡牌格挡，格挡药水不受这两项影响。",
                "comparison",
            ),
            _e(
                "为什么有敏捷也没有让格挡药水多给格挡？",
                "这类药水格挡不受敏捷修改。",
                "reverse",
            ),
            _b(
                "算普通卡牌格挡时，需要先把基础值与敏捷相加，再统一取整吗？",
                True,
                "若有脆弱，先完成它的乘法再取整。",
            ),
        ]
    elif ident == "block_clear":
        rows = [
            _e("通常剩余格挡会在什么时候消失？", "下一个自己的回合开始时。"),
            _b("玩家一结束回合，原有格挡就会立刻消失吗？", False),
            _b("格挡一般能留到敌人行动时挡伤害吗？", True),
            _n(
                "没有保留格挡效果，敌方行动后剩4格挡，进入第二个自己的回合且无新格挡来源，旧格挡剩多少？",
                0,
                "scenario",
            ),
            _b("第一个自己的回合也会清除已有格挡吗？", False),
            _e("清除旧格挡、补能量和常规抽牌，先做哪件事？", "先清除旧格挡。"),
            _e(
                "有无保留格挡效果，对回合开始的剩余格挡有何差别？",
                "没有就清除；有则按保留效果处理。",
                "comparison",
            ),
            _e(
                "为什么敌人打完还剩格挡，轮到自己时却没了？题设没有保留效果。",
                "自己的回合开始会清除旧格挡。",
                "reverse",
            ),
            _b("清除旧格挡会等到常规抽牌结束后才发生吗？", False),
            _b("回合初清格挡，通常也发生在能量补充之前吗？", True),
        ]
    elif ident == "potion_belt":
        base = _number(r"通常有(\d+)格", text)
        high = _number(r"成为(\d+)格", text)
        rows = [
            _n("没有扩容效果，进阶0开局能装几瓶药水？", base),
            _n("没有扩容效果，进阶4开局能装几瓶药水？", high, "scenario"),
            _b("进阶4之后，每升一档都会再少一个药水格吗？", False),
            _b("药水栏已满，能直接再装进一瓶吗？", False),
            _e("新获得的药水会优先放入哪个空位？", "最靠前的空位。"),
            _b("减少初始药水格后，还能通过扩容效果增加容量吗？", True),
            _n("没有扩容效果，进阶3比进阶4多几个药水格？", base - high, "comparison"),
            _e(
                "为什么有药水奖励却装不进去？题设栏位已经满了。",
                "需要先腾出空位。",
                "reverse",
            ),
            _n("进阶0只有1个空药水格，再拿到2瓶，最多直接装入几瓶？", 1, "scenario"),
            _b("药水栏空出的前一个位置，会优先于后面的空位装入新药水吗？", True),
        ]
    elif ident == "explicit_shuffle":
        rows = [
            _b("主动洗牌必须等抽牌堆完全抽空才能生效吗？", False),
            _name("主动洗牌会把弃牌堆合并到哪个牌堆？", "抽牌堆"),
            _n(
                "抽牌堆3张、弃牌堆4张，主动洗牌且没有其他效果，洗完抽牌堆几张？",
                7,
                "scenario",
            ),
            _b("主动洗牌后，原本弃掉的牌有机会再被抽到吗？", True),
            _e(
                "主动洗牌和抽空后自动洗牌，在时机上有什么差别？",
                "主动洗牌不要求抽牌堆为空。",
                "comparison",
            ),
            _n(
                "抽牌堆2张、弃牌堆5张，主动洗牌且无其他效果，弃牌堆剩几张？",
                0,
                "scenario",
            ),
            _b("主动洗牌只打乱抽牌堆，不管弃牌堆吗？", False),
            _e(
                "为什么抽牌堆还有牌，弃牌堆也回来了？题设刚发动主动洗牌。",
                "主动洗牌会把弃牌堆一起合入。",
                "reverse",
            ),
            _b("主动洗牌时，原本抽牌堆里的牌仍参与洗牌吗？", True),
            _n(
                "抽牌堆6张、弃牌堆为空，主动洗牌且无其他效果，合并后总共几张？",
                6,
                "scenario",
            ),
        ]
    elif ident == "cost_expiry":
        rows = [
            _e("临时降费通常可能维持多久？", "可能只到打出、只限当回合，或整场战斗。"),
            _b("只限当回合的降费，会自动持续到下一回合吗？", False),
            _b("只到打出为止的费用变化，打出那张牌后还继续保留吗？", False),
            _b("整场战斗的费用变化，会仅因为回合结束就消失吗？", False),
            _e(
                "当回合降费与整场战斗降费，在跨回合时有什么区别？",
                "前者到回合结束就结束，后者还保留。",
                "comparison",
            ),
            _b("一张牌降费到打出为止，第一次打出后再抽回来，还保留这次降费吗？", False),
            _b("描述只说临时改费，就能认为一定整场战斗有效吗？", False),
            _e("费用改变只到打出时结束，最该确认哪个时机？", "这张牌何时被打出。"),
            _e(
                "为什么同一张牌下回合又恢复原价？题设只是当回合降费。",
                "降费已经到期。",
                "reverse",
            ),
            _b("整场战斗改费与只限当回合改费，是同一种持续时间吗？", False),
        ]
    elif ident == "generated_hooks":
        rows = [
            _b("战斗持续，满手时新生成的牌进弃牌堆，还算生成过一张牌吗？", True),
            _n(
                "战斗持续，满手直接生成2张新牌，都进弃牌堆，本场生成数量增加几张？",
                2,
                "scenario",
            ),
            _b("战斗持续，没挤进手里的新牌还能引发生成牌时的效果吗？", True),
            _b(
                "战斗持续，生成牌落在手里或弃牌堆，对它是否生成过有区别吗？",
                False,
                "都算本场生成过的牌。",
            ),
            _b("战斗持续，生成牌放进弃牌堆，就可以忽略相关的生成牌效果吗？", False),
            _e(
                "战斗持续，满手后新生成的牌不在手里，去了哪里？", "弃牌堆。", "scenario"
            ),
            _n(
                "战斗持续，生成4张新牌，其中1张进手、3张进弃牌堆，总共算生成几张？",
                4,
                "scenario",
            ),
            _e(
                "为什么满手也增加了本场生成牌数？战斗仍在继续。",
                "新牌已经生成，只是没有手牌空位。",
                "reverse",
            ),
            _b("战斗持续，生成牌算不算生成过，取决于手里是否有空位吗？", False),
            _e(
                "战斗持续，哪些东西决定生成牌时额外发生什么？",
                "相关卡牌、能力或遗物的效果。",
            ),
        ]
    elif ident.startswith("ascension_"):
        return _ascension(record, int(ident.rsplit("_", 1)[1]), text)
    else:
        raise ValueError(f"不支持的通用规则主题：{ident}")
    indices = list(record["metadata"]["facts"][0]["qa_indices"])
    return _attach(record, "rule", rows, indices)


def _ascension(record: Record, level: int, text: str) -> list[Record]:
    rows: list[Record]
    if level == 0:
        rows = [
            _n("不想带进阶惩罚开局，应该选进阶几？", 0),
            _b("进阶0已经包含更高进阶追加的惩罚吗？", False),
            _b("升一档以后，之前进阶的惩罚会消失吗？", False),
            _name("进阶0和进阶1相比，哪档没有额外进阶修正？", "进阶0", "comparison"),
            _b("打进阶5，前四档的惩罚也都还在吗？", True),
            _e(
                "为何升了一阶后，上一阶的惩罚还在？",
                "进阶难度变化会累计保留。",
                "reverse",
            ),
            _b("每升一档，只留下新加的惩罚吗？", False),
            _e("进阶的惩罚会一档档叠上去，还是升档就换一套？", "累计。"),
            _b("进阶0最终幕也要像进阶10一样连打两个首领吗？", False),
            _name("第一次开局不带进阶难度，应该选哪一档？", "进阶0", "scenario"),
        ]
    elif level == 1:
        old, new = (int(v) for v in _match(r"从(\d+)增加到(\d+)", text).groups())
        rows = [
            _e(
                "进阶1比0难在哪？",
                f"标准地图安排的精英房数量由{old}增为{new}，实际放置仍受地图限制。",
                "comparison",
            ),
            _n("进阶1的标准地图计划安排几个精英房？实际放置仍受地图限制。", new),
            _n("进阶1安排精英房的数量比基础档多几个？", new - old, "comparison"),
            _b(f"进阶1是否保证任意选路都能遇到{new}个精英？", False),
            _b("标准地图的精英房安排数量增加，实际放置还会受房间位置限制吗？", True),
            _n("进阶0的标准地图计划安排几个精英房？实际放置仍受地图限制。", old),
            _e(
                f"地图上没看到整整{new}个精英，是否一定违反进阶1规则？",
                "不一定，房间放置仍受地图限制。",
                "scenario",
            ),
            _b("进阶1增加的是精英房的安排数量吗？", True),
            _e(
                "为何精英安排数量增加，所走路线仍可能只遇到很少精英？",
                "实际数量受地图放置和选路影响。",
                "reverse",
            ),
            _b("进阶1以后，精英房的实际数量可以少于安排数量吗？", True),
        ]
    elif level == 2:
        percent = _number(r"已损失生命的(\d+)%", text)
        start = _number(r"生命为(\d+)", text)
        rows = [
            _e(
                "进阶2比1难在哪？",
                f"先古入口只恢复缺失生命的{percent}%，恢复量向下取整。",
                "comparison",
            ),
            _n("进阶2进先古房，能补回缺血的百分之几？", percent),
            _b("进阶2进入先古房间，还会无条件把生命补满吗？", False),
            _b("先古恢复量是按缺失生命计算，而非把当前生命乘八成吗？", True),
            _n("进阶2铁甲战士上限80，涅奥入口后开局生命是多少？", start, "scenario"),
            _e("进阶2先古治疗算出小数时怎么办？", "恢复量向下取整。"),
            _b("进阶2开始的先古治疗惩罚，只在第一幕出现吗？", False),
            _b(
                "进阶1和2进入先古房间，恢复缺血的比例一样吗？",
                False,
                "进阶2只恢复缺失生命的80%。",
            ),
            _e(
                "为什么进入先古房间后还没满血？题设进阶2且没有其他效果。",
                "只恢复缺失生命的80%。",
                "reverse",
            ),
            _b("进阶2已经满血时，先古入口还能治疗到超过生命上限吗？", False),
        ]
    elif level == 3:
        gold = _number(r"仍为(\d+)", text)
        rows = [
            _e(
                "进阶3比2难在哪？",
                "常规战斗和宝箱金币奖励减少到四分之三，开局金币不变。",
                "comparison",
            ),
            _n("进阶3开局有多少金币？", gold),
            _b("进阶3会把开局金币也减少四分之一吗？", False),
            _e(
                "进阶3的常规战斗金币，是先改上下界还是抽完金币后再统一打折？",
                "先将上下界各乘四分之三并舍去小数，再抽取奖励。",
            ),
            _e("宝箱金币在进阶3如何减量？", "先抽金币数，再乘四分之三并舍去小数。"),
            _b("进阶3的精英与首领常规金币奖励也会减少吗？", True),
            _b("特殊遭遇自带的金币范围，一定照搬常规战斗的减少规则吗？", False),
            _b(
                "进阶3中，宝箱与常规战斗的金币舍去小数发生在同一步吗？",
                False,
                "战斗先改范围，宝箱先抽数量。",
            ),
            _n("进阶3宝箱抽出44金币，无其他修正，实际拿到多少？", 33, "scenario"),
            _e(
                "为什么进阶3开局金币没有变少？",
                "减少的是相应奖励，不影响开局金币。",
                "reverse",
            ),
        ]
    elif level == 4:
        base = _number(r"由(\d+)格", text)
        high = _number(r"变为(\d+)格", text)
        rows = [
            _e("进阶4比3难在哪？", f"初始药水栏从{base}格减为{high}格。", "comparison"),
            _n("不带扩容效果，进阶4药水栏有几格？", high),
            _b("进阶4减少药水格后，进阶5还要再减一次吗？", False),
            _n("不带扩容效果，进阶3能带几瓶药水？", base, "scenario"),
            _n("进阶4的初始药水容量减少几格？", base - high),
            _b("进阶10仍然沿用进阶4这一次药水格减少吗？", True),
            _name("进阶3和4都没有扩容效果，谁能多装一瓶？", "进阶3", "comparison"),
            _b("进阶4是每进入一幕就再扣一个初始药水格吗？", False),
            _e(
                "为什么升到进阶5后，药水栏没有继续变少？",
                "这项减少只扣一次。",
                "reverse",
            ),
            _n("不带扩容效果，进阶9的初始药水栏最多能装几瓶？", high, "scenario"),
        ]
    elif level == 5:
        count = _number(r"加入(\d+)张", text)
        rows = [
            _e("进阶5比4难在哪？", f"初始牌组多{count}张进阶之灾。", "comparison"),
            _name("从哪个进阶起，开局牌组会额外带进阶之灾？", "进阶5"),
            _n("进阶5开局额外带几张进阶之灾？", count),
            _b("打进阶4，开局就会多一张进阶之灾吗？", False),
            _b("从进阶5升到6，会再多加一张进阶之灾吗？", False),
            _n("只算进阶额外加的牌，进阶10开局有几张进阶之灾？", count, "scenario"),
            _name("进阶5比4的初始牌组多带哪张牌？", "进阶之灾", "comparison"),
            _b("更高进阶会保留进阶5加入的那张进阶之灾吗？", True),
            _e(
                "为什么进阶8并没有因为升了三档而多带三张进阶之灾？",
                "这项规则只在达到门槛时加一次。",
                "reverse",
            ),
            _b("进阶5多出来的进阶之灾，是开局就在牌组里吗？", True),
        ]
    elif level == 6:
        base, high = (
            int(v) for v in _match(r"从(\d+)金币变为(\d+)金币", text).groups()
        )
        step, high_step = (
            int(v)
            for v in _match(
                r"从(\d+)金币变为(\d+)金币", text[text.index("涨价") :]
            ).groups()
        )
        rows = [
            _e(
                "不算折扣，进阶6比5的商店删牌贵在哪？",
                f"无折扣时，商店首次删牌从{base}涨到{high}金币，每次涨价从{step}变成{high_step}金币。",
                "comparison",
            ),
            _n("无折扣，进阶6第一次商店删牌多少钱？", high),
            _n("无折扣，进阶5第一次商店删牌多少钱？", base),
            _n("无折扣时，进阶6每买一次商店删牌，下一次贵多少金币？", high_step),
            _b("换一幕之后，商店删牌的已购买次数会清零吗？", False),
            _n("无折扣，进阶6首次删牌比进阶5贵多少？", high - base, "comparison"),
            _b("不算折扣，进阶6只是首次删牌更贵，之后每次涨价仍与进阶5一样吗？", False),
            _n(
                "无折扣，进阶6此前删过1次，下一次要多少钱？",
                high + high_step,
                "scenario",
            ),
            _e(
                "没有折扣且本局已经买过删牌，为什么换家商店还比首次贵？",
                "商店删牌次数按整局累计。",
                "reverse",
            ),
            _b("算进阶6实际要付多少删牌钱，也得把折扣算进去吗？", True),
        ]
    elif level == 7:
        return _scarcity(record, text)
    elif level in (8, 9):
        hp = level == 8
        focus = "生命" if hp else "攻击伤害等行动效果"
        stat = "血量" if hp else "攻击伤害"
        extra = "有些敌人的攻击和格挡" if hp else "有些敌人的格挡、攻击次数或增益"
        rows = [
            _e(
                f"进阶{level}比{level - 1}难在哪？",
                f"敌人的{focus}提高，具体幅度因敌人和行动而异。",
                "comparison",
            ),
            _b(f"到了进阶{level}，所有敌人的{stat}都按同一倍数增加吗？", False),
            _e(f"进阶{level}主要让敌人的哪方面变强？", focus),
            _b(f"进阶{level}除了{stat}，{extra}也可能变吗？", True),
            _b(
                f"只知道是进阶{level}，不看什么敌人，就能算出它加了多少{stat}吗？",
                False,
            ),
            _b(f"进阶{level}里，不同敌人的{stat}一定会增加一样多吗？", False),
            _e(
                f"为什么同样是进阶{level}，两个敌人增加的{stat}不一样？",
                "各敌人和各行动分别有自己的变化。",
                "reverse",
            ),
            _n(
                "敌人从进阶几开始有更多生命？"
                if hp
                else "敌人的攻击伤害从哪档进阶开始提高？",
                level,
            ),
            _b(f"到了进阶{level}，前几档的惩罚也都还在吗？", True),
            _e(
                f"打进阶{level}，想判断这个敌人有多难对付，除了进阶还得看什么？",
                "敌人种类和具体行动。",
                "scenario",
            ),
        ]
    elif level == 10:
        count = (
            _number(r"连续(两个|\d+个)首领", text) if "连续两个首领" not in text else 2
        )
        rows = [
            _e("进阶10比9难在哪？", f"最终幕需要连续打{count}个首领。", "comparison"),
            _n("进阶10最终幕要连续打几场首领战？", count),
            _b("进阶10会让第一幕也连续打两个首领吗？", False),
            _b("进阶10会让第二幕也变成双首领吗？", False),
            _name("进阶10的连续双首领安排在哪一幕？", "最终幕"),
            _b("进阶10增加首领后，前面进阶的惩罚还在吗？", True),
            _e(
                "进阶9和10的最终幕，首领战安排有什么区别？",
                "进阶10增加第二场连续首领战。",
                "comparison",
            ),
            _n(
                "进阶10已打完最终幕第一首领，还剩几场连续首领战？",
                count - 1,
                "scenario",
            ),
            _e(
                "为什么进阶10打赢最终幕第一首领还没结束？",
                "还要打第二首领。",
                "reverse",
            ),
            _b("达到进阶10，就表示每一幕都有两场首领战吗？", False),
        ]
    else:
        raise ValueError(f"不支持的进阶：{level}")
    return _attach(
        record, "rule", rows, list(record["metadata"]["facts"][0]["qa_indices"])
    )


def _scarcity(record: Record, text: str) -> list[Record]:
    percentages = re.findall(r"由(\d+(?:\.\d+)?)%变为(\d+(?:\.\d+)?)%", text)
    if len(percentages) != 3:
        raise ValueError("原问答缺少三类稀有牌基础几率")
    result = []
    indices = list(record["metadata"]["facts"][0]["qa_indices"])
    for where, (old, new) in zip(
        ("普通战斗", "精英战斗", "商店"), percentages, strict=True
    ):
        rows = [
            _e(
                f"进阶7比6，{where}的稀有牌基础几率怎么变？",
                f"由{old}%降到{new}%。",
                "comparison",
            ),
            _n(f"不计保底加成，进阶7的{where}稀有牌基础几率为百分之几？", float(new)),
            _n(f"不计保底加成，进阶6的{where}稀有牌基础几率为百分之几？", float(old)),
            _b(f"进阶7的{where}稀有牌基础几率，比进阶6高吗？", False),
            _b(f"进阶7的{where}实际稀有牌几率，还要考虑保底加成吗？", True),
            _name(
                f"进阶6和7不计保底时，哪档的{where}更容易出稀有牌？",
                "进阶6",
                "comparison",
            ),
            _b(f"知道{where}的稀有牌基础几率，就能完全忽略保底了吗？", False),
            _e(
                f"为什么进阶7的{where}不能直接沿用进阶6的稀有牌基础几率？",
                "这一档降低了相应基础几率。",
                "reverse",
            ),
            _b(f"进阶7会把{where}的稀有牌基础几率彻底降为0吗？", False),
            _n(
                f"进阶8沿用进阶7规则，不计保底，{where}稀有牌基础几率仍为百分之几？",
                float(new),
                "scenario",
            ),
        ]
        result.extend(_attach(record, f"rarity.{where}", rows, indices))
    pity = tuple(
        map(
            float,
            _match(
                r"由(\d+(?:\.\d+)?)个百分点降为(\d+(?:\.\d+)?)个百分点", text
            ).groups(),
        )
    )
    upgrade = tuple(
        map(float, _match(r"由(\d+(?:\.\d+)?)%降为(\d+(?:\.\d+)?)%", text).groups())
    )
    for suffix, what, (old, new) in (
        ("pity", "未获得稀有牌后的保底加成", pity),
        ("upgrade", "非稀有奖励牌随幕数增加的升级几率", upgrade),
    ):
        unit = "个百分点" if suffix == "pity" else "%"
        rows = [
            _e(
                f"进阶7比6，{what}的增幅有什么变化？",
                f"从每次{old:g}{unit}降为{new:g}{unit}。"
                if suffix == "pity"
                else f"从每幕{old:g}%降为{new:g}%。",
                "comparison",
            ),
            _n(
                f"进阶7的{what}，每{'次增加几个百分点' if suffix == 'pity' else '幕增加百分之几'}？",
                new,
            ),
            _n(
                f"进阶6的{what}，每{'次增加几个百分点' if suffix == 'pity' else '幕增加百分之几'}？",
                old,
            ),
            _b(f"进阶7会让{what}的增加幅度变大吗？", False),
            _b(f"进阶7会完全取消{what}吗？", False),
            _name(f"进阶6和7相比，{what}在哪档增加得更慢？", "进阶7", "comparison"),
            _b(f"从进阶6到7，{what}的增幅变为原来一半吗？", new * 2 == old),
            _e(
                f"为什么进阶7不能继续用旧的{what}增幅？",
                "对应的增加幅度已经降低。",
                "reverse",
            ),
            _n(
                f"进阶8仍沿用进阶7时，{what}每{'次增加几个百分点' if suffix == 'pity' else '幕增加百分之几'}？",
                new,
                "scenario",
            ),
            _b(f"{what}在进阶7变化后，更高进阶还保留这项规则吗？", True),
        ]
        result.extend(_attach(record, suffix, rows, indices))
    return result


def _calculations(record: Record) -> list[Record]:
    metadata = record["metadata"]
    cases = metadata.get("calculation_cases", [])
    indices = metadata.get("calculation_qa_indices", [])
    if len(cases) != len(indices):
        raise ValueError("计算条件与原问答索引数量不一致")
    result: list[Record] = []
    for i, (case, source_index) in enumerate(zip(cases, indices, strict=True)):
        group = metadata["calculation_group"]
        source_qa = record["qa"][source_index]
        rows: list[Record]
        if group == "hand":
            held, requested, drawn, overflow = (
                case[k] for k in ("held", "requested", "drawn", "overflow")
            )
            context = (
                f"战斗持续、没有其他效果，手牌{held}张、可抽牌充足，要求抽{requested}张"
            )
            rows = [
                _n(f"{context}，实际能抽几张？", drawn, "scenario"),
                _n(f"{context}，抽完共有几张手牌？", held + drawn, "scenario"),
                _n(
                    f"战斗持续且无其他效果，原有{held}张手牌，改为直接生成{requested}张，几张进入弃牌堆？",
                    overflow,
                    "scenario",
                ),
                _n(
                    f"战斗持续且无其他效果，原有{held}张手牌，直接生成{requested}张，几张新牌进手？",
                    requested - overflow,
                    "scenario",
                ),
                _b(f"{context}，能把要求的张数全部抽进来吗？", drawn == requested),
                _b(f"{context}，没抽到的牌会进入弃牌堆吗？", False),
                _name(f"{context}，没抽成的牌仍留在哪个牌堆？", "抽牌堆", "scenario"),
                _b(
                    f"战斗持续且无其他效果，原有{held}张手牌，抽{requested}张与生成{requested}张，对没能入手的牌处理一样吗？",
                    False,
                    "抽不到的留在抽牌堆，生成溢出的进入弃牌堆。",
                ),
                _n(
                    f"{context}，受容量限制而没抽成的有几张？",
                    requested - drawn,
                    "scenario",
                ),
                _b(
                    f"战斗持续且无其他效果，{held}张手牌时生成{requested}张，溢出的新牌会直接消失吗？",
                    False,
                ),
            ]
        elif group == "shuffle":
            draw, discard, requested, answer = (
                case[k] for k in ("draw", "discard", "requested", "answer")
            )
            context = f"手牌为空，抽牌堆{draw}张、弃牌堆{discard}张、消耗堆5张，没有其他效果，要求抽{requested}张"
            rows = [
                _n(f"{context}，实际抽到多少张？", answer, "scenario"),
                _n(f"{context}，最后手上有几张？", answer, "scenario"),
                _b(f"{context}，能抽满要求的数量吗？", answer == requested),
                _b(
                    f"{context}，这次需要洗弃牌堆吗？", requested > draw and discard > 0
                ),
                _n(f"{context}，有几次要求没能完成？", requested - answer, "scenario"),
                _b(f"{context}，消耗堆的牌也会参与这次洗牌吗？", False),
                _n(f"{context}，消耗堆最后仍有几张？", 5, "scenario"),
                _n(
                    f"{context}，两个可抽牌堆合计还剩几张？",
                    draw + discard - answer,
                    "scenario",
                ),
                _e(
                    f"{context}，只计算最初抽牌堆的张数，会漏掉哪部分可抽牌？",
                    "洗回来的弃牌堆。",
                    "comparison",
                ),
                _e(
                    f"{context}，抽牌堆见底后为什么还能继续？",
                    "弃牌堆会洗入抽牌堆，继续抽。",
                    "reverse",
                ),
            ]
        elif group == "damage":
            strength, block, damage, hp_loss = (
                case[k] for k in ("strength", "block", "damage", "hp_loss")
            )
            base = _number(r"基础伤害(\d+)", source_qa["question"])
            context = f"目标生命充足且战斗持续，基础伤害{base}、力量{strength}，攻击者虚弱、目标易伤并有{block}格挡，无其他修正"
            rows = [
                _n(f"{context}，扣格挡前的伤害是多少？", damage, "scenario"),
                _n(f"{context}，目标实际失去多少生命？", hp_loss, "scenario"),
                _n(f"{context}，格挡吸收多少伤害？", min(block, damage), "scenario"),
                _n(
                    f"{context}，攻击后目标剩几格挡？",
                    max(0, block - damage),
                    "scenario",
                ),
                _b(f"{context}，目标能靠格挡完全挡住吗？", block >= damage),
                _b(f"{context}，力量应在虚弱和易伤乘法之前加进去吗？", True),
                _n(
                    f"{context}，加完力量、尚未乘倍率时是多少？",
                    base + strength,
                    "scenario",
                ),
                _e(
                    f"{context}，格挡应在伤害乘法之前还是之后扣？",
                    "乘法与取整之后。",
                    "comparison",
                ),
                _b(f"{context}，要在虚弱之后先舍掉小数，再算易伤吗？", False),
                _e(
                    f"{context}，为何修正后伤害与实际失血{'相同' if block == 0 else '不同'}？",
                    "目标没有格挡。" if block == 0 else f"有{block}格挡吸收了伤害。",
                    "reverse",
                ),
            ]
        elif group == "block":
            dex, answer = case["dexterity"], case["answer"]
            base = _number(r"基础格挡(\d+)", source_qa["question"])
            context = f"卡牌基础格挡{base}，角色{dex}敏捷且脆弱，没有其他修正"
            rows = [
                _n(f"{context}，实际得到几点格挡？", answer, "scenario"),
                _n(f"{context}，加敏捷后、乘脆弱前是多少？", base + dex, "scenario"),
                _b(f"{context}，可以先乘脆弱再把敏捷原数加上吗？", False),
                _b(f"{context}，若最后得到小数，需要向下取整吗？", True),
                _n(
                    f"{context}，与只加敏捷不算脆弱相比少几格挡？",
                    base + dex - answer,
                    "comparison",
                ),
                _n(
                    f"{context}，相较没有敏捷时，多得到几格挡？",
                    answer - base * 3 // 4,
                    "comparison",
                ),
                _b(
                    f"{context}，拿{base + dex}直接当最终格挡对吗？",
                    answer == base + dex,
                ),
                _e(
                    f"{context}，为什么不能只看基础格挡？",
                    "还要先加敏捷，再算脆弱。",
                    "reverse",
                ),
                _n(
                    f"{context}，原有0格挡，这张牌结算后总格挡多少？",
                    answer,
                    "scenario",
                ),
                _b(f"{context}，这张普通卡牌的格挡会受脆弱影响吗？", True),
            ]
        elif group == "ascension_low":
            hp, healed, after = (case[k] for k in ("hp", "healed", "after"))
            maximum = _number(r"上限(\d+)", source_qa["question"])
            context = (
                f"进阶2，生命上限{maximum}、当前{hp}，进入先古房间且没有其他治疗效果"
            )
            rows = [
                _n(f"{context}，能恢复多少生命？", healed, "scenario"),
                _n(f"{context}，恢复后生命是多少？", after, "scenario"),
                _n(f"{context}，恢复前缺失多少生命？", maximum - hp, "scenario"),
                _n(f"{context}，恢复后还差多少满血？", maximum - after, "scenario"),
                _b(f"{context}，这次会直接满血吗？", after == maximum),
                _b(f"{context}，恢复量是把当前生命乘80%吗？", False),
                _b(f"{context}，恢复量应按缺失生命的80%计算吗？", True),
                _n(
                    f"{context}，与恢复全部缺血相比少治疗几点？",
                    maximum - hp - healed,
                    "comparison",
                ),
                _e(
                    f"{context}，为何治完还有缺血？",
                    "只恢复缺失生命的八成。",
                    "reverse",
                ),
                _b(f"{context}，恢复后的生命仍低于上限吗？", after < maximum),
            ]
        elif group == "ascension_mid":
            used, normal, advanced = (case[k] for k in ("used", "normal", "advanced"))
            context = f"本局已经购买{used}次商店删牌，没有折扣"
            rows = [
                _n(f"{context}，进阶5下一次删牌多少钱？", normal, "scenario"),
                _n(f"{context}，进阶6下一次删牌多少钱？", advanced, "scenario"),
                _n(
                    f"{context}，进阶6比5的下次删牌贵多少？",
                    advanced - normal,
                    "comparison",
                ),
                _b(f"{context}，进阶6的下次删牌比5贵吗？", advanced > normal),
                _b(f"{context}，换到下一幕会把已购买次数清零吗？", False),
                _b(f"{context}，在进阶6能直接套进阶5的价格吗？", normal == advanced),
                _e(
                    f"{context}，两个进阶的下一次删牌价格分别是多少？",
                    f"进阶5为{normal}金币，进阶6为{advanced}金币。",
                    "comparison",
                ),
                _e(
                    f"{context}，为什么同样删牌次数，进阶6更贵？",
                    "首次价格和每次加价都更高。",
                    "reverse",
                ),
                _n(
                    f"{context}，下一次是本局购买的第几次商店删牌？",
                    used + 1,
                    "scenario",
                ),
                _b(f"{context}，价格还需要依据整局已买次数计算吗？", True),
            ]
        else:
            raise ValueError(f"未知计算组：{group}")
        attached = _attach(record, f"calculation.{group}.{i}", rows, [source_index])
        for row in attached:
            row["calculation_case_index"] = i
            row["calculation_group"] = group
        result.extend(attached)
    return result


def _encounter(record: Record) -> list[Record]:
    if len(record["qa"]) != 12:
        raise ValueError("遭遇规则应保留四个原事实的12条问答")
    original = [record["qa"][i]["answer"] for i in (0, 3, 6, 9)]
    groups: list[tuple[str, int, list[Record]]] = []
    if record["id"].endswith("/distribution"):
        bands = re.findall(r"前(\d+)场普通弱小，第(\d+)场起强大", original[0])
        if len(bands) != 2:
            raise ValueError("缺少各幕强弱分段")
        early, later = int(bands[0][0]), int(bands[1][0])
        groups.append(
            (
                "bands",
                0,
                [
                    _n("第一幕密林，开头几场普通战斗属于弱小？", early),
                    _n("第一幕暗港，第几场普通战斗开始强大？", early + 1),
                    _name(
                        f"第一幕密林的第{early}场普通战斗，是弱小还是强大？",
                        "弱小",
                        "scenario",
                    ),
                    _name(
                        f"第一幕暗港的第{early + 1}场普通战斗，弱小还是强大？",
                        "强大",
                        "scenario",
                    ),
                    _n("第二幕巢穴，开头几场普通属于弱小？", later),
                    _n("第三幕荣耀，第几场普通开始强大？", later + 1),
                    _name(
                        f"第二幕巢穴的第{later + 1}场普通战斗，弱小还是强大？",
                        "强大",
                        "scenario",
                    ),
                    _name(
                        f"第三幕荣耀的第{later}场普通战斗，弱小还是强大？",
                        "弱小",
                        "scenario",
                    ),
                    _b("升高进阶会缩短开头弱小普通战斗的场数吗？", False),
                    _e(
                        "第一幕与第二幕，开头弱小普通战斗的数量差在哪？",
                        f"第一幕{early}场，第二幕{later}场。",
                        "comparison",
                    ),
                ],
            )
        )
        groups.append(
            (
                "counting",
                1,
                [
                    _b("本幕普通战斗是进入战斗就计数，不用等打赢吗？", True),
                    _b("打一场精英，会用掉一次开头弱小普通战斗的名额吗？", False),
                    _b("事件自带一场战斗，会推进普通战斗次数吗？", False),
                    _b("问号房变成普通战斗，会推进一次普通战斗次数吗？", True),
                    _b("首领战会占用本幕普通战斗次数吗？", False),
                    _n("一场普通战斗里有三只敌人，应计几场普通？", 1, "scenario"),
                    _name(
                        "第一幕只打过两场普通，中间插入精英和事件战，再进普通属于弱小还是强大？",
                        "弱小",
                        "scenario",
                    ),
                    _e(
                        "为何楼层已经很高，第一次普通仍是弱小？",
                        "普通次数按本幕进入普通战斗的次数计，不按楼层。",
                        "reverse",
                    ),
                    _b("换幕后，普通战斗次数和精英次数都会各自重头计吗？", True),
                    _b(
                        "问号变普通与事件自带战斗，对普通次数的影响一样吗？",
                        False,
                        "前者计一次，后者不计。",
                    ),
                    _name(
                        "第二幕巢穴打过1场普通，插入1场精英后，下一场普通是弱小还是强大？",
                        "弱小",
                        "scenario",
                    ),
                    _name(
                        "第三幕荣耀已经打过2场普通，中间插入事件自带战斗，再进普通是弱小还是强大？",
                        "强大",
                        "scenario",
                    ),
                    _name(
                        "第一幕已打3场普通，下个问号变成普通战斗，这场是弱小还是强大？",
                        "强大",
                        "scenario",
                    ),
                    _name(
                        "第一幕只进过1场普通，里面有3只敌人，下场普通是弱小还是强大？",
                        "弱小",
                        "scenario",
                    ),
                ],
            )
        )
        count_rows = []
        for total in (4, 5, 6):
            count_rows.append(
                _n(
                    f"第一幕前{total}场普通中，强大的有几场？",
                    total - early,
                    "scenario",
                )
            )
            count_rows.append(
                _n(
                    f"第二幕前{total}场普通中，强大的有几场？",
                    total - later,
                    "scenario",
                )
            )
        count_rows.extend(
            [
                _n("第一幕前6场普通中，弱小的有几场？", early, "scenario"),
                _n("第三幕前5场普通中，弱小的有几场？", later, "scenario"),
                _b(
                    "第二幕已经打完前4场普通，弱小和强大的场数相同吗？",
                    later == 4 - later,
                ),
                _e(
                    "前6场普通里，第一幕与第三幕谁的强大战斗更多？",
                    "第三幕多一场。",
                    "comparison",
                ),
            ]
        )
        groups.append(("prefix_counts", 2, count_rows))
        sizes_match = re.search(r"分别为(\d+)、(\d+)、(\d+)场", original[3])
        if sizes_match is None:
            raise ValueError("缺少三幕预定普通遭遇场数")
        a, b, c = map(int, sizes_match.groups())
        groups.append(
            (
                "repeating_order",
                3,
                [
                    _n("第一幕预先排好多少场普通遭遇？", a),
                    _n("第二幕预先排好多少场普通遭遇？", b),
                    _n("第三幕预先排好多少场普通遭遇？", c),
                    _b("本幕预排普通遭遇全取完后，就不能继续进普通战斗了吗？", False),
                    _e("普通遭遇的预排顺序取完后，下一场怎么取？", "从开头重新取。"),
                    _name(
                        f"第一幕进入第{a + 1}场普通战斗时，重新取到的开头属于弱小还是强大？",
                        "弱小",
                        "scenario",
                    ),
                    _name(
                        f"第二幕进入第{b + 1}场普通战斗时，弱小还是强大？",
                        "弱小",
                        "scenario",
                    ),
                    _name(
                        f"第三幕进入第{c + 1}场普通战斗时，弱小还是强大？",
                        "弱小",
                        "scenario",
                    ),
                    _b("预排普通遭遇重新从开头取时，开头弱小战斗会再次出现吗？", True),
                    _e(
                        "为什么本幕后面又遇到开头的弱小普通？题设预排普通顺序刚取完。",
                        "已经从预排顺序的开头重新取。",
                        "reverse",
                    ),
                ],
            )
        )
    elif record["id"].endswith("/draw"):
        elite = _number(r"预定遭遇场数为(\d+)场", original[2])
        bosses = _number(r"各有(\d+)种首领", original[3])
        groups.append(
            (
                "bags",
                0,
                [
                    _b(
                        "同一轮同类遭遇还没抽完，会重复抽中刚取走的同一个遭遇吗？",
                        False,
                    ),
                    _e("同类普通遭遇抽空后，怎么继续补充？", "补回该类的完整候选池。"),
                    _b("弱小和强大普通战斗共用一个抽取袋吗？", False),
                    _b("同一类遭遇的每项初始抽取权重相同吗？", True),
                    _b(
                        "弱小普通转强大普通时，会继续使用弱小袋里剩下的项吗？",
                        False,
                        "强大普通另用自己的袋。",
                    ),
                    _b("一轮抽完补满之后，上一轮出现过的遭遇还能再出现吗？", True),
                    _e(
                        "为什么之前打过的同类普通遭遇后来又出现？题设这一类已经抽完补满。",
                        "补满后又可以抽到它。",
                        "reverse",
                    ),
                    _b("弱小转强大后，还会参考上一遭遇来避免紧挨着重复吗？", True),
                    _e(
                        "同类袋里还有候选时，是放回抽还是取走被选中的一项？",
                        "取走选中的一项。",
                    ),
                    _b("同一轮不重复，是否等于整幕永远不会再遇到该遭遇？", False),
                ],
            )
        )
        groups.append(
            (
                "adjacency",
                1,
                [
                    _e(
                        "下一遭遇通常会避开上一场的哪些重复？",
                        "同名或共享敌人标签的遭遇。",
                    ),
                    _b("还有不重复的候选时，会优先避开与上一场同名的遭遇吗？", True),
                    _b("剩余候选全与上一场共享标签时，会彻底卡住不生成战斗吗？", False),
                    _e(
                        "同类袋内剩下的全不满足避重要求，下一场怎么办？",
                        "放宽相邻限制，从剩余项中选。",
                        "scenario",
                    ),
                    _b("因为相邻限制没被选中的项，会全部从袋里丢掉吗？", False),
                    _n(
                        "同类袋原本还有4项，这次最终取走1项，其他没有被取走，袋里还剩几项？",
                        3,
                        "scenario",
                    ),
                    _b("为避开共同标签，会优先保留仍符合要求的其他候选吗？", True),
                    _e(
                        "有合适候选和完全没合适候选时，相邻限制怎么变？",
                        "前者遵守，后者放宽。",
                        "comparison",
                    ),
                    _e(
                        "为什么两场遭遇共享标签却连续出现？题设剩余候选全有共同标签。",
                        "没有合适候选时会放宽相邻限制。",
                        "reverse",
                    ),
                    _b("这次选定一项后，其他剩余项还能留到后面选吗？", True),
                ],
            )
        )
        groups.append(
            (
                "elite_order",
                2,
                [
                    _n("每幕预先排好的精英遭遇有多少场？", elite),
                    _b("精英和普通遭遇是各自按单独顺序取的吗？", True),
                    _b("精英遭遇抽取也会在袋空后补满吗？", True),
                    _b("精英遭遇也会尽量避免相邻重复吗？", True),
                    _e("精英预排顺序用尽后，从哪里继续取？", "从开头重新取。"),
                    _n(
                        f"本幕已取完{elite}场预排精英，下一场对应预排顺序里的第几场？",
                        1,
                        "scenario",
                    ),
                    _b("进入普通战斗，会取走下一项预排精英遭遇吗？", False),
                    _b(
                        "精英顺序与普通顺序，能否当成一个共同序列来推进？",
                        False,
                        "二者单独推进。",
                    ),
                    _e(
                        "为什么后面又出现开头的精英遭遇？题设预排精英顺序已经全部用完。",
                        "精英顺序从开头重新取了。",
                        "reverse",
                    ),
                    _b("预排精英数量，是一条路线保证会走到的精英房数吗？", False),
                ],
            )
        )
        groups.append(
            (
                "boss_selection",
                2,
                [
                    _b("同一首领房间的敌人身份是提前选好的吗？", True),
                    _b("同一幕的首领候选，选择时权重相同吗？", True, "等概率选择。"),
                    _b("同一个首领房间每查看一次，就会重新选一次敌人吗？", False),
                    _e(
                        "首领战开始前，首领是临时重抽还是已经选定？",
                        "已经选定。",
                        "comparison",
                    ),
                    _b("首领候选等概率，是否表示进入该房间后会不断换敌人？", False),
                    _e(
                        "为什么再次查看同一个首领房间，敌人身份没变？",
                        "该房间的首领已经提前固定。",
                        "reverse",
                    ),
                    _b("首领是从本幕候选里选，而非从普通遭遇里取的吗？", True),
                    _b(
                        "本幕还没进入首领房，首领身份可以已经确定吗？",
                        True,
                        "已提前选择。",
                    ),
                    _b("等概率选定首领与固定该房间身份，这两件事矛盾吗？", False),
                    _e(
                        "不同首领候选在提前选择时，哪一个天生权重更高？",
                        "没有，候选等概率。",
                        "comparison",
                    ),
                ],
            )
        )
        groups.append(
            (
                "different_bosses",
                2,
                [
                    _b("进阶10第三幕的第二首领，会排除第一首领吗？", True),
                    _b("进阶10第三幕两场连续首领，可以抽到同一个首领两次吗？", False),
                    _e(
                        "最终幕已经选好第一首领，第二首领从什么范围选？题设进阶10。",
                        "排除第一首领后的候选。",
                        "scenario",
                    ),
                    _b("选进阶10第三幕第二首领时，第一首领仍留在可选名单吗？", False),
                    _e(
                        "进阶10最终幕第一和第二首领的候选范围有什么差别？",
                        "第二场的候选排除了第一场已选的首领。",
                        "comparison",
                    ),
                    _n(
                        "进阶10第三幕连续两场首领中，有几种不同的首领身份？",
                        2,
                        "scenario",
                    ),
                    _e(
                        "为什么第二首领没有复用第一首领？题设进阶10第三幕。",
                        "第二首领会从排除第一首领的候选中选择。",
                        "reverse",
                    ),
                    _b(
                        "排除第一首领，是只从普通遭遇候选里删除它吗？",
                        False,
                        "排除的是第二首领候选中的第一首领。",
                    ),
                    _b("进阶10第三幕第一首领已经确定，第二场还能考虑它吗？", False),
                    _b("连续两场不同首领，是进阶10第三幕的安排吗？", True),
                ],
            )
        )
        groups.append(
            (
                "boss_count",
                3,
                [
                    _n("密林的首领候选有几种？", bosses),
                    _n("暗港的首领候选有几种？", bosses),
                    _n("巢穴的首领候选有几种？", bosses),
                    _n("荣耀的首领候选有几种？", bosses),
                    _n(
                        "进阶10第三幕，第一首领选定后第二场还剩几种候选？",
                        bosses - 1,
                        "scenario",
                    ),
                    _n(
                        "选完进阶10第三幕第一首领，第二场候选比原来少几种？",
                        1,
                        "comparison",
                    ),
                    _b(
                        f"进阶10第三幕第二首领还能在完整的{bosses}种候选里任意选吗？",
                        False,
                    ),
                    _b("进阶10第三幕第二首领的候选数量，比第一场少吗？", True),
                    _e(
                        f"进阶10最终幕，为什么第二首领只剩{bosses - 1}种候选？",
                        f"原有{bosses}种，排除了第一首领。",
                        "reverse",
                    ),
                    _n(
                        "进阶10第三幕按先后区分两场不同首领，共有多少种有序配对？",
                        bosses * (bosses - 1),
                        "scenario",
                    ),
                ],
            )
        )
    else:
        raise ValueError(f"未知遭遇规则记录：{record['id']}")
    return [
        row
        for suffix, index, rows in groups
        for row in _attach(record, suffix, rows, [index * 3])
    ]


def rewrite(record: Record) -> list[Record]:
    """返回新QA，不修改原正文、问答、闭卷或来源。"""
    if record.get("category") == "general_rules":
        facts = record["metadata"]["facts"]
        if len(facts) != 1:
            raise ValueError("通用规则改写只接收每主题独立成文的全量记录")
        ident = facts[0]["id"]
        indices = facts[0]["qa_indices"]
        text = "\n".join(dict.fromkeys(record["qa"][i]["answer"] for i in indices))
        rows = _general(record, ident, text) + _calculations(record)
    elif record.get("category") == "encounter_rules":
        rows = _encounter(record)
    else:
        raise ValueError(f"仅支持通用与普通遭遇规则：{record.get('category')}")
    exam_questions = {q["question"] for q in record.get("exam", [])}
    if any(row["question"] in exam_questions for row in rows):
        raise ValueError("新问答与原闭卷题面重叠")
    if len({row["question"] for row in rows}) != len(rows):
        raise ValueError("同一记录生成了重复问句")
    return rows
