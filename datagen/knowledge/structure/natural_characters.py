"""角色基础的玩家问法；按具体资源和专属机制出题，不拼接文档标题。"""

from __future__ import annotations

import re
from typing import Any

from datagen.knowledge import structure_characters as original
from sim.descriptions import Descriptions


def _q(
    question: str,
    answer: str,
    kind: str = "direct",
    answer_type: str = "explanation",
    value: Any = None,
) -> dict[str, Any]:
    row = {
        "question": question,
        "answer": answer,
        "question_kind": kind,
        "answer_type": answer_type,
    }
    if answer_type != "explanation":
        row["format_answer"] = value
    return row


def rewrite(record: dict[str, Any]) -> list[dict[str, Any]]:
    if record["category"] != "character_basics":
        raise ValueError("角色问法只接受角色记录")
    character = next(c for c in original.CHARACTERS if record["id"].endswith(c.lower()))
    index = original.CHARACTERS.index(character)
    name = original.TITLES[index]
    states = record["metadata"]["engine_checks"]["initial"]
    base = states[0]
    hp, reduced = base["max_hp"], states[2]["hp"]
    names = Descriptions()
    deck = [
        (names.name("cards", re.sub(r"(?<!^)(?=[A-Z])", "_", card).upper()), count)
        for card, count in base["deck"].items()
    ]
    total = sum(count for _, count in deck)
    deck_text = "、".join(f"{card}{count}张" for card, count in deck)
    relic = names.name("relics", base["relics"][0].removeprefix("RELIC."))
    qa: list[dict[str, Any]] = []

    def add(slug: str, refs: list[int], rows: list[dict[str, Any]]) -> None:
        if len(rows) < 10 or len({row["question"] for row in rows}) != len(rows):
            raise ValueError(f"角色事实问法不足或重复：{slug}")
        qa.extend(
            {**row, "fact_id": f"{record['id']}/{slug}", "source_qa_indices": refs}
            for row in rows
        )

    add(
        "deck",
        [0],
        [
            _q(f"{name}开局的牌组由哪些牌组成？", f"{deck_text}，共{total}张。"),
            _q(f"进阶0的{name}最初带着什么牌？", f"{deck_text}。"),
            _q(
                f"{name}不拿新牌时，最初能用到哪几种牌？",
                "、".join(c for c, _ in deck) + "。",
                "direct",
                "names",
                [c for c, _ in deck],
            ),
            _q(
                f"不算进阶之灾，{name}的初始牌组一共几张？",
                f"{total}张。",
                "direct",
                "number",
                total,
            ),
            _q(
                f"进阶0的{name}开局就有{total}张牌吗？",
                f"是，共{total}张。",
                "boolean",
                "boolean",
                "是",
            ),
            _q(
                f"{name}进阶0只有{total - 1}张起始牌吗？",
                f"否，起始牌组有{total}张。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"刚选{name}开始进阶0，没有增删牌，牌组应当有几张？",
                f"{total}张。",
                "scenario",
                "number",
                total,
            ),
            _q(
                f"{name}的初始牌组是不是全由打击和防御组成？",
                "否，还带有"
                + "、".join(c for c, _ in deck if c not in {"打击", "防御"})
                + "。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"开局有{deck_text}，这是哪个角色的初始牌组？",
                f"{name}。",
                "reverse",
                "name",
                name,
            ),
            _q(
                f"{name}刚开一局进阶0，牌组里有哪些不同的卡名？",
                "、".join(c for c, _ in deck) + "。",
                "direct",
                "names",
                [c for c, _ in deck],
            ),
        ],
    )
    for card, count in deck:
        add(
            "card_count/" + card,
            [0],
            [
                _q(
                    f"{name}最初有几张{card}？",
                    f"{count}张。",
                    "direct",
                    "number",
                    count,
                ),
                _q(
                    f"进阶0的{name}牌组里，{card}占几张？",
                    f"{count}张。",
                    "direct",
                    "number",
                    count,
                ),
                _q(
                    f"{card}在{name}的起始牌组中有多少张？",
                    f"{count}张。",
                    "direct",
                    "number",
                    count,
                ),
                _q(
                    f"刚开始一局{name}，能找到几张{card}？",
                    f"{count}张。",
                    "scenario",
                    "number",
                    count,
                ),
                _q(
                    f"{name}开局自带{count}张{card}，对吗？",
                    "对。",
                    "boolean",
                    "boolean",
                    "是",
                ),
                _q(
                    f"{name}初始就有{count + 1}张{card}吗？",
                    f"否，只有{count}张。",
                    "boolean",
                    "boolean",
                    "否",
                ),
                _q(
                    f"进阶5加进阶之灾时，{name}原有的{card}数量会变吗？",
                    f"不会，仍是{count}张。",
                    "comparison",
                    "boolean",
                    "否",
                ),
                _q(
                    f"没有删过牌的{name}刚开局，{card}的张数是不是{count}？",
                    "是。",
                    "boolean",
                    "boolean",
                    "是",
                ),
                _q(
                    f"从进阶0换到进阶10，{name}开局的{card}各有几张？",
                    f"两档都是{count}张。",
                    "comparison",
                ),
                _q(
                    f"要清点{name}的初始牌组，{card}这一项应该记多少张？",
                    f"{count}张。",
                    "direct",
                    "number",
                    count,
                ),
            ],
        )
    add(
        "base_hp",
        [3],
        [
            _q(f"{name}进阶0开局有多少生命？", f"当前生命和上限都是{hp}点。"),
            _q(f"{name}的初始生命上限是多少？", f"{hp}点。", "direct", "number", hp),
            _q(
                f"进阶1的{name}开始游戏时是满血吗？",
                f"是，{hp}点生命，上限也是{hp}。",
                "boolean",
                "boolean",
                "是",
            ),
            _q(
                f"进阶0的{name}会以{hp - 1}点生命开局吗？",
                f"否，开局是{hp}点。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"{name}从进阶0升到进阶1，开局生命变少了吗？",
                f"没有，两档都是{hp}点。",
                "comparison",
                "boolean",
                "否",
            ),
            _q(
                f"只记生命上限的话，{name}开局该记多少？",
                f"{hp}点。",
                "direct",
                "number",
                hp,
            ),
            _q(
                f"刚开始进阶1的{name}，当前生命是多少？",
                f"{hp}点。",
                "scenario",
                "number",
                hp,
            ),
            _q(
                f"{name}在进阶0的当前生命和最大生命相同吗？",
                "相同，开局满血。",
                "boolean",
                "boolean",
                "是",
            ),
            _q(
                f"{name}的初始血条最多能装多少点生命？",
                f"{hp}点。",
                "direct",
                "number",
                hp,
            ),
            _q(
                f"{name}进阶0刚出发，当前生命比上限少几点？",
                "0点，开局满血。",
                "scenario",
                "number",
                0,
            ),
        ],
    )
    add(
        "advanced_hp",
        [3],
        [
            _q(
                f"{name}到进阶2后，开局还剩多少生命？", f"{reduced}点，上限仍是{hp}点。"
            ),
            _q(
                f"进阶2的{name}生命上限也会降低吗？",
                f"不会，上限仍是{hp}点。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"{name}在进阶10开局也是满血的吗？",
                f"否，开局{reduced}点，上限{hp}点。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"{name}进阶2比进阶1少带多少生命出发？",
                f"少{hp - reduced}点。",
                "comparison",
                "number",
                hp - reduced,
            ),
            _q(
                f"进阶5的{name}刚开局缺多少生命？",
                f"缺{hp - reduced}点。",
                "scenario",
                "number",
                hp - reduced,
            ),
            _q(
                f"进阶2和进阶10的{name}初始生命一样吗？",
                f"一样，都是{reduced}点。",
                "comparison",
                "boolean",
                "是",
            ),
            _q(
                f"{name}进阶2开局的当前生命是多少点？",
                f"{reduced}点。",
                "direct",
                "number",
                reduced,
            ),
            _q(
                f"{name}进阶9开局的血量是多少？",
                f"{reduced}点。",
                "direct",
                "number",
                reduced,
            ),
            _q(
                f"进阶2的{name}当前生命为{reduced}，那最大生命是多少？",
                f"{hp}点。",
                "scenario",
                "number",
                hp,
            ),
            _q(
                f"{name}进阶3开局会比进阶2再少一些血吗？",
                f"不会，两档都从{reduced}点开始。",
                "comparison",
                "boolean",
                "否",
            ),
        ],
    )
    add(
        "gold",
        [6],
        [
            _q(f"{name}开局有多少金币？", "开局99金币。", "direct", "number", 99),
            _q(
                f"选{name}开始一局，最初能花的金币是多少？",
                "99金币。",
                "direct",
                "number",
                99,
            ),
            _q(
                f"{name}进阶3开始时就只有更少的金币吗？",
                "不会，开局仍是99金币。",
                "comparison",
                "boolean",
                "否",
            ),
            _q(
                f"{name}在进阶10也是99金币开局吗？",
                "是，仍有99金币。",
                "boolean",
                "boolean",
                "是",
            ),
            _q(
                f"{name}初始金币是100吗？", "否，是99金币。", "boolean", "boolean", "否"
            ),
            _q(
                f"进阶0和进阶5的{name}，开局金币相差多少？",
                "相差0，都是99金币。",
                "comparison",
                "number",
                0,
            ),
            _q(
                f"刚选{name}还没买卖过东西，初始金币应当是多少？",
                "99金币。",
                "scenario",
                "number",
                99,
            ),
            _q(f"{name}的起始钱袋里有几枚金币？", "99金币。", "direct", "number", 99),
            _q(
                f"{name}提高进阶后，初始99金币会被打折吗？",
                "不会，进阶0至10都是99金币。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"开始一局进阶2的{name}，初始金币数量是多少？",
                "99。",
                "scenario",
                "number",
                99,
            ),
        ],
    )
    effects = {
        "Ironclad": "战斗胜利后回复6点生命，最多回复到生命上限。",
        "Silent": "每场战斗第一回合多抽2张牌。",
        "Defect": "每场战斗开始时生成1颗闪电球。",
        "Necrobinder": "战斗开始时召唤1点奥斯提，此后每回合开始再召唤1点。",
        "Regent": "每场战斗第一回合获得3颗星星。",
    }
    effect = effects[character]
    other_relic = "蛇之戒指" if character != "Silent" else "燃烧之血"
    add(
        "starter_relic",
        [9],
        [
            _q(f"{name}的初始遗物叫什么？", f"{relic}。", "direct", "name", relic),
            _q(f"{name}开局自带的遗物有什么用？", effect),
            _q(f"{relic}的效果是什么？", effect),
            _q(f"哪个角色一开始就带{relic}？", f"{name}。", "reverse", "name", name),
            _q(
                f"{name}开局带的是{other_relic}吗？",
                f"否，带的是{relic}。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(f"{relic}是不是{name}的起始遗物？", "是。", "boolean", "boolean", "是"),
            _q(
                f"我想要开局自带{relic}，应该选哪个角色？",
                f"{name}。",
                "scenario",
                "name",
                name,
            ),
            _q(
                f"有个初始遗物会{effect.rstrip('。')}，它叫什么？",
                f"{relic}。",
                "reverse",
                "name",
                relic,
            ),
            _q(
                f"{name}刚开始游戏就已经持有{relic}了吗？",
                "是，开局就有。",
                "boolean",
                "boolean",
                "是",
            ),
            _q(
                f"{name}的起始遗物和{other_relic}是同一个吗？",
                f"不是同一个，起始遗物是{relic}。",
                "comparison",
                "boolean",
                "否",
            ),
        ],
    )
    add(
        "ascenders_bane",
        [12],
        [
            _q(f"{name}从进阶几开始带进阶之灾？", "进阶5。", "direct", "number", 5),
            _q(
                f"{name}进阶5的初始牌组共有几张？",
                f"{total + 1}张，比进阶4多1张进阶之灾。",
                "direct",
                "number",
                total + 1,
            ),
            _q(
                f"{name}进阶4开局就有进阶之灾吗？",
                "没有，从进阶5起才加入。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"{name}到进阶10，初始牌组还会带进阶之灾吗？",
                "会。",
                "boolean",
                "boolean",
                "是",
            ),
            _q(
                f"{name}从进阶4升到进阶5，初始牌组多了什么？",
                "进阶之灾。",
                "comparison",
                "name",
                "进阶之灾",
            ),
            _q(
                f"{name}进阶6的初始牌组比进阶0多几张？",
                "多1张。",
                "comparison",
                "number",
                1,
            ),
            _q(
                f"刚开始进阶5的{name}，进阶之灾有几张？",
                "1张。",
                "scenario",
                "number",
                1,
            ),
            _q(
                f"{name}每升一级进阶都会再加一张进阶之灾吗？",
                "不会，进阶5至10开局都只有1张。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"哪张诅咒会从进阶5起进入{name}的初始牌组？",
                "进阶之灾。",
                "reverse",
                "name",
                "进阶之灾",
            ),
            _q(f"{name}进阶7开局有几张进阶之灾？", "1张。", "direct", "number", 1),
        ],
    )
    add(
        "potion_slots",
        [15],
        [
            _q(f"{name}进阶0开局有几个药水槽？", "3个。", "direct", "number", 3),
            _q(f"{name}从哪档进阶开始少一个药水槽？", "进阶4。", "direct", "number", 4),
            _q(
                f"{name}进阶4开局还能同时放3瓶药水吗？",
                "不能，只有2个槽。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"{name}进阶3和进阶4，药水槽差几个？",
                "差1个，进阶4少一个。",
                "comparison",
                "number",
                1,
            ),
            _q(
                f"进阶5的{name}没有增加药水槽的效果，最多同时放几瓶？",
                "2瓶。",
                "scenario",
                "number",
                2,
            ),
            _q(
                f"{name}进阶2就已经少一个药水槽了吗？",
                "没有，进阶2仍有3个。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"{name}进阶4和进阶10的初始药水槽数量一样吗？",
                "一样，都是2个。",
                "comparison",
                "boolean",
                "是",
            ),
            _q(f"{name}进阶7刚开局有几个药水空位？", "2个。", "scenario", "number", 2),
            _q(
                f"{name}在进阶1开局也是3个药水槽吗？",
                "是。",
                "boolean",
                "boolean",
                "是",
            ),
            _q(f"{name}进阶6开局的药水容量是多少瓶？", "2瓶。", "direct", "number", 2),
        ],
    )
    add(
        "energy",
        [18],
        [
            _q(
                f"{name}没有额外效果时，每回合开始有几点能量？",
                "3点。",
                "direct",
                "number",
                3,
            ),
            _q(f"{name}通常一回合能用几能量？", "基础是3点。", "direct", "number", 3),
            _q(
                f"{name}会因为提高进阶而自动少1点基础能量吗？",
                "不会，基础仍是3点。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"{name}起手就有4点基础能量吗？",
                "没有，基础是3点。",
                "boolean",
                "boolean",
                "否",
            ),
            _q(
                f"{name}有3能量，打出实际费用1的牌，没有其他能量增减，剩几点？",
                "2点。",
                "scenario",
                "number",
                2,
            ),
            _q(
                f"{name}有3能量，打出实际费用2的牌，没有其他能量增减，剩几点？",
                "1点。",
                "scenario",
                "number",
                1,
            ),
            _q(
                f"{name}有3能量，打一张实际费用3的牌，没有其他能量增减，还剩能量吗？",
                "没有，剩0点。",
                "scenario",
                "boolean",
                "否",
            ),
            _q(
                f"进阶0和进阶10的{name}，基础回合能量相差多少？",
                "相差0点，两档都是3点。",
                "comparison",
                "number",
                0,
            ),
            _q(
                f"{name}的通常回合，是不是从3点能量开始？",
                "是，没有额外效果时是3点。",
                "boolean",
                "boolean",
                "是",
            ),
            _q(
                f"没有回能效果的{name}能用3点能量支付一张实际4费牌吗？",
                "不能，少1点能量。",
                "scenario",
                "boolean",
                "否",
            ),
        ],
    )
    extra = _special_questions(character)
    for slug, source_index, rows in extra:
        add(slug, [source_index], rows)
    return qa


def _special_questions(character: str) -> list[tuple[str, int, list[dict[str, Any]]]]:
    if character == "Ironclad":
        return []
    if character == "Silent":
        return [
            (
                "sly",
                21,
                [
                    _q("带奇巧的牌被主动丢弃时会怎样？", "会免费打出。"),
                    _q(
                        "用早有准备丢弃鬼祟，还需要付鬼祟的2点能量吗？",
                        "不需要，奇巧会免费打出鬼祟。",
                        "scenario",
                        "boolean",
                        "否",
                    ),
                    _q(
                        "鬼祟随手牌在回合末一起丢弃，会触发奇巧吗？",
                        "不会，回合末的常规弃牌不触发奇巧。",
                        "boolean",
                        "boolean",
                        "否",
                    ),
                    _q(
                        "主动丢弃鬼祟和让它在回合末弃掉，有什么区别？",
                        "主动丢弃会免费打出；回合末常规弃牌不会触发。",
                        "comparison",
                    ),
                    _q(
                        "哪种关键词能让牌在主动丢弃时免费打出？",
                        "奇巧。",
                        "reverse",
                        "name",
                        "奇巧",
                    ),
                    _q(
                        "带奇巧的牌只要抽到手里就会自己打出去吗？",
                        "不会，需要在回合结束前从手中丢弃。",
                        "boolean",
                        "boolean",
                        "否",
                    ),
                    _q(
                        "3能量时用0费早有准备丢弃鬼祟，没有其他回能耗能，剩几点能量？",
                        "3点，鬼祟免费打出。",
                        "scenario",
                        "number",
                        3,
                    ),
                    _q(
                        "鬼祟通常要2费，被早有准备丢弃后为什么不用付？",
                        "因为奇巧使它在主动丢弃时免费打出。",
                    ),
                    _q(
                        "奇巧触发时，是付费打出还是免费打出？",
                        "免费打出。",
                        "comparison",
                    ),
                    _q(
                        "早有准备和鬼祟是静默猎手的初始牌吗？",
                        "不是，这两张需要额外获得。",
                        "boolean",
                        "boolean",
                        "否",
                    ),
                ],
            )
        ]
    if character == "Defect":
        return [
            (
                "first_orbs",
                21,
                [
                    _q(
                        "故障机器人第一回合有几个充能球槽？",
                        "3个。",
                        "direct",
                        "number",
                        3,
                    ),
                    _q("破损核心让故障机器人开场带几颗球？", "1颗闪电球。"),
                    _q(
                        "故障机器人最初带进战斗的是哪种充能球？",
                        "闪电球。",
                        "direct",
                        "name",
                        "闪电球",
                    ),
                    _q(
                        "故障机器人开场三个球槽都填满了吗？",
                        "没有，只占1个，还空2个。",
                        "boolean",
                        "boolean",
                        "否",
                    ),
                    _q(
                        "没获得其他球槽效果，故障机器人首回合有几个空槽？",
                        "2个。",
                        "scenario",
                        "number",
                        2,
                    ),
                    _q(
                        "故障机器人开局自带的是冰霜球吗？",
                        "不是，自带闪电球。",
                        "boolean",
                        "boolean",
                        "否",
                    ),
                    _q(
                        "故障机器人开场的球槽数和球数分别是多少？",
                        "3个槽、1颗球。",
                        "comparison",
                    ),
                    _q(
                        "哪个角色靠起始遗物在战斗开始时生成闪电球？",
                        "故障机器人。",
                        "reverse",
                        "name",
                        "故障机器人",
                    ),
                    _q(
                        "故障机器人第一回合有两颗闪电球吗？",
                        "没有，通常只有1颗。",
                        "boolean",
                        "boolean",
                        "否",
                    ),
                    _q(
                        "没有其他效果时，故障机器人开场闪电球占了几个球槽？",
                        "1个。",
                        "direct",
                        "number",
                        1,
                    ),
                ],
            )
        ]
    if character == "Necrobinder":
        return [
            (
                "summon",
                21,
                [
                    _q(
                        "奥斯提还活着时，再召唤会怎样？",
                        "增加相应的生命上限，并回复同量生命。",
                    ),
                    _q(
                        "奥斯提死后再次召唤，会继承之前的生命上限吗？",
                        "不会，当前和最大生命都会以这次召唤量重建。",
                        "boolean",
                        "boolean",
                        "否",
                    ),
                    _q(
                        "亡灵契约师第一回合的奥斯提有几点生命？",
                        "1点，最大生命也是1点。",
                    ),
                    _q(
                        "第一回合奥斯提满血1点，使用未升级护卫后有几点生命？",
                        "6点，最大生命也是6点。",
                        "scenario",
                        "number",
                        6,
                    ),
                    _q(
                        "护卫召唤5点，奥斯提原有1点满血，会变成5点还是6点？",
                        "6点，活着时是在原来基础上增加。",
                        "comparison",
                        "number",
                        6,
                    ),
                    _q(
                        "奥斯提死亡后再召唤5点，会重新以5点满血出现吗？",
                        "会，当前和最大生命都是5点。",
                        "boolean",
                        "boolean",
                        "是",
                    ),
                    _q(
                        "奥斯提活着时召唤5点，只回血而不增加上限吗？",
                        "不是，上限也增加5点。",
                        "boolean",
                        "boolean",
                        "否",
                    ),
                    _q(
                        "召唤5点对活着的奥斯提和死去的奥斯提有什么不同？",
                        "活着时增加5点上限并回复5点；死后则重新得到5点当前和最大生命。",
                        "comparison",
                    ),
                    _q(
                        "亡灵契约师的初始护卫召唤多少点奥斯提？",
                        "5点。",
                        "direct",
                        "number",
                        5,
                    ),
                    _q(
                        "开场1点奥斯提加上护卫的5点召唤，最大生命增加了多少？",
                        "增加5点，达到6点。",
                        "scenario",
                        "number",
                        5,
                    ),
                ],
            )
        ]
    return [
        (
            "stars",
            21,
            [
                _q("储君首回合有几颗星星？", "3颗。", "direct", "number", 3),
                _q(
                    "储君打出一张未升级陨星要花几颗星星？",
                    "2颗。",
                    "direct",
                    "number",
                    2,
                ),
                _q(
                    "3颗星星打出一张陨星，没有其他星星变化，还剩几颗？",
                    "1颗。",
                    "scenario",
                    "number",
                    1,
                ),
                _q(
                    "储君剩1颗星星结束回合，下一回合会自动补回3颗吗？",
                    "不会，仍保留1颗。",
                    "boolean",
                    "boolean",
                    "否",
                ),
                _q(
                    "陨星除了2颗星星，还需要花能量吗？",
                    "不需要，它是0能量费用。",
                    "boolean",
                    "boolean",
                    "否",
                ),
                _q(
                    "储君的星星和能量能混着当同一种资源花吗？",
                    "不能，两种资源分别支付。",
                    "comparison",
                    "boolean",
                    "否",
                ),
                _q(
                    "回合开始恢复能量，会同时把星星恢复到初始数量吗？",
                    "不会，星星不会自动补回。",
                    "boolean",
                    "boolean",
                    "否",
                ),
                _q(
                    "储君未用完的星星能留到下回合吗？",
                    "能。",
                    "boolean",
                    "boolean",
                    "是",
                ),
                _q(
                    "用了陨星后剩1颗星星，不再增减，下一回合有几颗？",
                    "1颗。",
                    "scenario",
                    "number",
                    1,
                ),
                _q(
                    "哪个角色的起始遗物会在首回合给3颗星星？",
                    "储君。",
                    "reverse",
                    "name",
                    "储君",
                ),
            ],
        ),
        (
            "forge",
            24,
            [
                _q(
                    "这场战斗还没有君王之剑，首次打出未升级淬炼刀刃会生成什么牌？",
                    "君王之剑。",
                    "direct",
                    "name",
                    "君王之剑",
                ),
                _q(
                    "没有其他加成，淬炼刀刃首次生成的君王之剑基础伤害是多少？",
                    "18点，由10点基础伤害加8点铸造得到。",
                    "direct",
                    "number",
                    18,
                ),
                _q(
                    "首次铸造8点后，生成的剑要花几点能量打出？",
                    "2点。",
                    "scenario",
                    "number",
                    2,
                ),
                _q(
                    "淬炼刀刃和君王之剑在储君的初始牌组里吗？",
                    "不在，需要额外获得淬炼刀刃后才能作这组操作。",
                    "boolean",
                    "boolean",
                    "否",
                ),
                _q("淬炼刀刃本身消耗几点能量？", "1点。", "direct", "number", 1),
                _q(
                    "同一把君王之剑继续接受铸造，伤害会累加吗？",
                    "会，后续铸造继续增加它的基础伤害。",
                    "boolean",
                    "boolean",
                    "是",
                ),
                _q(
                    "首次铸造8点生成的君王之剑只有8点基础伤害吗？",
                    "不是，是18点。",
                    "boolean",
                    "boolean",
                    "否",
                ),
                _q(
                    "淬炼刀刃和它生成的君王之剑，能量费用一样吗？",
                    "不一样，前者1点，后者2点。",
                    "comparison",
                    "boolean",
                    "否",
                ),
                _q(
                    "战斗里已经有可用的君王之剑，再打淬炼刀刃会多造一把吗？",
                    "不会，会继续强化已有的君王之剑。",
                    "scenario",
                    "boolean",
                    "否",
                ),
                _q(
                    "储君可以靠哪张非初始牌，花1能量首次生成18伤害的君王之剑？",
                    "未升级的淬炼刀刃。",
                    "reverse",
                    "name",
                    "淬炼刀刃",
                ),
            ],
        ),
    ]
