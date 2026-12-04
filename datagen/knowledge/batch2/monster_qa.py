"""敌人教材共用问法、动作数值与真实招式选择题。"""

from __future__ import annotations

import re
from typing import Any

from datagen.knowledge.batch2.monster_text import labels

Record = dict[str, Any]


def question_variants(question: str, fact: str) -> tuple[str, str, str]:
    """按已定义题型改写；完整捕获前情，未知题面显式报错，不退回前缀扩写。"""
    if fact == "transitions":
        match = re.fullmatch(r"(.+)的行动顺序和变招条件是什么？", question)
        if match:
            name = match[1]
            return (
                question,
                f"面对{name}时，它按什么顺序行动，又会在什么条件下换招？",
                f"哪些条件会改变{name}的招式？把它的行动流程也说明白。",
            )
    elif fact == "effects":
        match = re.fullmatch(r"(.+)各招式有什么效果，需要注意哪些隐藏机制？", question)
        if match:
            name = match[1]
            return (
                question,
                f"逐一讲讲{name}各招的作用，尤其是没有直接写出的机制。",
                f"和{name}交手时，各种行动分别产生哪些效果？还有哪些隐藏规则需要留意？",
            )
    elif fact.startswith("turn_"):
        match = re.fullmatch(
            r"进阶(\d+)的(.+)从开战起始终没有被攻击，玩家不出牌、仅结束回合。第(\d+)次敌方行动是哪招？",
            question,
        )
        if match:
            a, name, n = match.groups()
            return (
                question,
                f"玩家始终不出牌，只结束回合；从开战到现在，{name}一直未受攻击。进阶{a}下，它第{n}次敌方行动会用什么招式？",
                f"要推算{name}的第{n}次敌方行动：进阶{a}，从开战起它就没有挨过攻击，玩家也一直不出牌、只结束回合。届时会亮出哪招？",
            )
    elif fact == "next_intent":
        match = re.fullmatch(
            r"进阶(\d+)的(.+)开战后没受攻击，玩家一直空过。当前是第(\d+)次敌方行动，意图为(.+)；执行后下次意图是什么？",
            question,
        )
        if match:
            a, name, n, move = match.groups()
            return (
                question,
                f"玩家一直空过，{name}开战至今未受攻击；进阶{a}，目前第{n}次敌方行动准备{move}。完成这一招后，后续意图是哪招？",
                f"把{move}执行完以后，{name}的下一次意图会是什么？已知进阶{a}，当前为第{n}次敌方行动；自开战以来它未受攻击，玩家始终空过。",
            )
    elif fact == "hp_ascension":
        match = re.fullmatch(
            r"(.+)的生命范围在进阶(\d+)升到进阶(\d+)时怎样变化？", question
        )
        if match:
            name, old, new = match.groups()
            return (
                question,
                f"从进阶{old}提高到进阶{new}，{name}的初始生命上下限分别有什么改变？",
                f"比较{name}在进阶{old}与进阶{new}的生命区间：升阶以后范围会如何调整？",
            )
    elif fact.startswith("calculation_"):
        match = re.fullmatch(
            r"进阶(\d+)的(.+?)将使用(.+)，当前力量恰为(\d+)。玩家有(\d+)点格挡、无状态、所有牌堆为空。只结算这次攻击会损失多少生命？",
            question,
        )
        if match:
            a, name, move, strength, block = match.groups()
            return (
                question,
                f"玩家没有状态，所有牌堆都为空，只留有{block}点格挡。进阶{a}的{name}正要{move}，当前力量恰好{strength}点；仅这次攻击会扣掉多少生命？",
                f"只算这一次{move}：{name}在进阶{a}下当前力量恰为{strength}点，我方有{block}点格挡、没有状态，所有牌堆均为空。最终生命会减少几点？",
            )
    elif fact == "random_branches":
        match = re.fullmatch(
            r"只知道(.+)的名称和回合数，能否唯一确定下一步？随机分支概率怎样计算？",
            question,
        )
        if match:
            name = match[1]
            return (
                question,
                f"若给出的信息仅为{name}的名称及当前回合数，下一招能确定下来吗？各个随机分支的概率应如何求？",
                f"要推断{name}下一步会做什么，只提供名称与回合数是否足够？同时说明随机选招的概率计算规则。",
            )
    elif fact == "opener":
        match = re.fullmatch(r"刚进入战斗，(.+)第一回合可能选择什么？", question)
        if match:
            name = match[1]
            return (
                question,
                f"{name}刚刚登场，开局的首轮有哪些可能行动？",
                f"一场战斗才开始时，{name}会拿哪一招作为第一次行动？如果存在多种可能，请一并说明。",
            )
    elif fact == "random_next_given_history":
        match = re.fullmatch(r"(.+)刚使用(.+)后，下一次行动是什么？", question)
        if match:
            name, move = match.groups()
            return (
                question,
                f"刚完成{move}的{name}，后续会接哪次行动？",
                f"{name}下一次会使出哪招？上一招刚刚是{move}。",
            )
        match = re.fullmatch(r"(.+)第一回合使用(.+)后，第二回合选择什么？", question)
        if match:
            name, move = match.groups()
            return (
                question,
                f"{name}在开战的首回合用了{move}，紧接着的第二回合会做什么？",
                f"第二回合该轮到{name}哪一招？它第一回合刚使用了{move}。",
            )
        match = re.fullmatch(r"(.+)开场四次行动依次为(.+)，第五次是什么？", question)
        if match:
            name, history = match.groups()
            return (
                question,
                f"{name}的前四次行动按顺序是{history}。接下来的第五次将使用哪招？",
                f"推断{name}第五次敌方行动：从开场起，前四次依次用了{history}。这时会接什么招式？",
            )
    elif fact.startswith("special_"):
        match = re.fullmatch(
            r"同场有(\d+)只(.+)，刚开战且都存活。按从前到后的顺序，首回合各做什么？",
            question,
        )
        if match:
            count, name = match.groups()
            return (
                question,
                f"开战时{count}只{name}同场且都还活着。从前到后逐只说，第一轮分别用哪招？",
                f"首回合这些{name}会如何行动？同场共{count}只，刚进入战斗且全部存活，请按从前往后的站位顺序作答。",
            )
        match = re.fullmatch(
            r"仪式兽已使用跺地、正准备横冲直撞，生命为(\d+)、无格挡。用未升级愤怒造成(\d+)点实际生命损失后，会如何变招？",
            question,
        )
        if match:
            hp, damage = match.groups()
            return (
                question,
                f"无格挡、剩余{hp}生命的仪式兽已经跺地，当前意图是横冲直撞。接着未升级愤怒让它实际掉{damage}点生命，它的招式会怎样变化？",
                f"用未升级愤怒使仪式兽实际失去{damage}点生命，会打断还是维持它的招式？它已完成跺地、正准备横冲直撞，当前生命{hp}且无格挡。",
            )
        match = re.fullmatch(
            r"青蛙骑士最大生命(\d+)、当前生命(\d+)，本场没用过甲虫冲锋，当前正在为了女王。接下来是哪招？",
            question,
        )
        if match:
            maximum, hp = match.groups()
            return (
                question,
                f"青蛙骑士正在为了女王，本场尚未使用甲虫冲锋；它的生命上限为{maximum}，现在剩{hp}。下一次行动将选什么？",
                f"为了女王结束后，青蛙骑士会接哪招？已知它本场从未用过甲虫冲锋，当前生命{hp}、最大生命{maximum}。",
            )
        match = re.fullmatch(
            r"异蛙寄生虫仍有初始寄生、只剩(\d+)生命且无格挡，用(\d+)伤害的愤怒击杀后，战斗会立即结束吗？",
            question,
        )
        if match:
            hp, damage = match.groups()
            return (
                question,
                f"一张愤怒造成{damage}伤害，击杀了仍保有初始寄生的异蛙寄生虫；它挨打前剩{hp}生命、没有格挡。这场战斗会马上结束吗？",
                f"能否在击杀异蛙寄生虫的当下立刻结束战斗？前提是它仍有初始寄生、无格挡、余下{hp}生命，而击杀来自{damage}伤害的愤怒。",
            )
        match = re.fullmatch(
            r"(.+)刚开战，格挡为(\d+)。用未升级愤怒攻击，基础伤害(\d+)、无其他增减益，睡眠状态如何变化？",
            question,
        )
        if match:
            name, block, damage = match.groups()
            return (
                question,
                f"{name}开战时有{block}点格挡，受到未升级愤怒的攻击。这张牌基础伤害为{damage}，不存在其他增减益；它的睡眠会发生什么变化？",
                f"挨过这次攻击以后，{name}的睡眠状态会怎么改变？它刚刚开战、格挡为{block}，攻击来自基础伤害{damage}的未升级愤怒，且没有其他增减益。",
            )
        if (
            question
            == "熟睡甲虫有3层熟睡、无格挡，在同一个玩家回合被三次愤怒分别打出生命损失，接下来立刻出击吗？"
        ):
            return (
                question,
                "同一个玩家回合里，三次愤怒分别让熟睡甲虫损失了生命；受击前它有3层熟睡且无格挡。接下来的敌方行动就会立即出击吗？",
                "熟睡甲虫下一次行动会直接出击吗？它原有3层熟睡、没有格挡，在同一个玩家回合受到三次愤怒攻击，每次都实际失去了生命。",
            )
    raise ValueError(f"缺少独立问法模板：{fact}/{question}")


def add_qa(
    qa: list[Record], question: str, answer: str, fact: str, **metadata: Any
) -> None:
    for variant, phrasing in enumerate(question_variants(question, fact)):
        qa.append(
            {
                "question": phrasing,
                "answer": answer,
                "fact_id": fact,
                "question_variant": variant,
                **metadata,
            }
        )


def mcq(
    question: str,
    correct: str,
    wrong: list[str],
    position: int,
    *,
    ident: str = "NIBBIT",
) -> Record:
    from datagen.knowledge.batch2.monster_text import real_moves

    candidates = real_moves(ident)
    wrong = list(
        dict.fromkeys(x for x in wrong + candidates if x != correct and x in candidates)
    )
    if len(wrong) < 3:
        raise ValueError(f"真实招式干扰项不足：{ident}")
    options = wrong[:3]
    options.insert(position % 4, correct)
    return {"question": question, "answer": "ABCD"[position % 4], "options": options}


def action_numbers(step: Record) -> Record:
    """读取一次行动的公开实值；攻击数值与整轮损血完全分开。"""
    before, after = step["before"], step["after"]
    assert after is not None, "数值问答需要完整的行动前后观察"
    enemy = before["enemies"][0]
    end_enemy = after["enemies"][0]

    def changes(start: dict[str, int], end: dict[str, int]) -> list[Record]:
        return [
            {"power": power, "before": start.get(power, 0), "after": end.get(power, 0)}
            for power in sorted(start.keys() | end.keys())
            if start.get(power, 0) != end.get(power, 0)
        ]

    return {
        "strength": enemy["powers"].get("STRENGTH", 0),
        "attacks": [
            {"base_damage": intent["amount"], "hits": intent.get("times", 1)}
            for intent in enemy["intents"]
            if intent["kind"] == "Attack"
        ],
        "enemy_power_changes": changes(enemy["powers"], end_enemy["powers"]),
        "player_power_changes": changes(
            before["player_powers"], after["player_powers"]
        ),
        "new_cards": {
            card: count - before["cards"].get(card, 0)
            for card, count in after["cards"].items()
            if count > before["cards"].get(card, 0)
        },
        "enemy_block_after": end_enemy["block"],
    }


def action_detail(step: Record) -> str:
    """中文行动数值；回合末能力变化单列，不误称为招式的施加量。"""
    numbers = action_numbers(step)
    attacks = numbers["attacks"]
    damage = "；".join(
        f"每段基础伤害{attack['base_damage']}点，共{attack['hits']}段"
        for attack in attacks
    )
    parts = [damage] if damage else []
    if numbers["strength"]:
        parts.append(f"本次行动前力量为{numbers['strength']}点")

    def power_text(rows: list[Record]) -> str:
        parts = []
        for row in rows:
            name = labels()[row["power"]]
            unit = "点" if row["power"] in {"STRENGTH", "DEXTERITY"} else "层"
            parts.append(f"{name}从{row['before']}{unit}变为{row['after']}{unit}")
        return "、".join(parts)

    if numbers["enemy_power_changes"]:
        parts.append("行动后，敌方" + power_text(numbers["enemy_power_changes"]))
    if numbers["player_power_changes"]:
        parts.append("玩家" + power_text(numbers["player_power_changes"]))
    before_block = step["before"]["enemies"][0]["block"]
    after_block = numbers["enemy_block_after"]
    if after_block > 0:
        parts.append(f"敌人格挡为{after_block}点")
    elif before_block > after_block:
        parts.append(f"敌人格挡从{before_block}点变为{after_block}点")
    created = "、".join(
        f"{count}张{labels()[card]}" for card, count in numbers["new_cards"].items()
    )
    if created:
        parts.append(f"新增{created}")
    return "；".join(parts) + "。" if parts else ""
