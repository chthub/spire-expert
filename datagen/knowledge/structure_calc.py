"""结构知识计算问答（算式＋结论）：每条可计算规则补3—5组不同参数的例子，另补累计与组合计数专门例题。

规则与公式取自 ``data/knowledge/v0/full_structure/records.jsonl`` 的同名记录；每个公式先用题库同记录的
数值题复算，与金标一致才生成训练例（见 ``EXAM_CHECKS``）。训练参数避开题库所用参数组合。
答案先写算式与推导，最后一句给结论。
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable
from typing import Any

Record = dict[str, Any]
SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答。"
    "数值默认指没有其他加成时的牌面值；计算题按题目给出的条件回答。"
)


def _rng(*key: object) -> random.Random:
    return random.Random(
        int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16)
    )


def fl(x: float) -> int:
    return math.floor(x + 1e-9)


def fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def floor_text(x: float) -> str:
    """“＝x，向下取整为v”；x 为整数时只写“＝x”。"""
    return f"＝{fmt(x)}" if float(x).is_integer() else f"＝{fmt(x)}，向下取整为{fl(x)}"


# 每个规则：record_id、计算函数 (params)->(答案, 算式, 结论)、参数生成、题面模板、题库复核参数。
Rule = dict[str, Any]


def _vuln(p: Record) -> tuple[int, str, str]:
    v = fl(p["x"] * 1.5)
    return (
        v,
        f"{p['x']}×1.5{floor_text(p['x'] * 1.5)}",
        f"这次攻击伤害结算为{v}点",
    )


def _weak(p: Record) -> tuple[int, str, str]:
    v = fl(p["x"] * 0.75)
    return (
        v,
        f"{p['x']}×0.75{floor_text(p['x'] * 0.75)}",
        f"这次攻击伤害结算为{v}点",
    )


def _frail(p: Record) -> tuple[int, str, str]:
    v = fl(p["x"] * 0.75)
    return (
        v,
        f"{p['x']}×0.75{floor_text(p['x'] * 0.75)}",
        f"这次获得{v}点格挡",
    )


def _plus(word: str) -> Callable[[Record], tuple[int, str, str]]:
    def f(p: Record) -> tuple[int, str, str]:
        v = p["x"] + p["s"]
        return v, f"{p['x']}＋{p['s']}＝{v}", f"最后是{v}点{word}"

    return f


def _poison(p: Record) -> tuple[int, str, str]:
    seq = [max(p["n"] - i, 0) for i in range(p["k"])]
    v = sum(seq)
    return (
        v,
        "＋".join(map(str, seq)) + f"＝{v}（每次触发后中毒减少1层）",
        f"一共损失{v}点生命",
    )


def _lightning(p: Record) -> tuple[int, str, str]:
    v = 8 + p["f"]
    return v, f"激发基础8＋集中{p['f']}＝{v}", f"单次激发造成{v}点伤害"


def _frost(p: Record) -> tuple[int, str, str]:
    v = 5 + p["f"]
    return v, f"激发基础5＋集中{p['f']}＝{v}", f"获得{v}点格挡"


def _dark(p: Record) -> tuple[int, str, str]:
    step = 6 + p["f"]
    v = 6 + p["t"] * step
    return (
        v,
        f"初始6＋{p['t']}次增长×（6＋集中{p['f']}）＝6＋{p['t']}×{step}＝{v}；激发时不再额外加集中",
        f"激发伤害是{v}点",
    )


def _plasma(p: Record) -> tuple[int, str, str]:
    v = 2 * p["k"]
    return (
        v,
        f"每颗等离子球激发得2点能量，集中不影响：2×{p['k']}＝{v}",
        f"一共获得{v}点能量",
    )


def _glass(p: Record) -> tuple[int, str, str]:
    v = 2 * (4 + p["f"])
    return (
        v,
        f"激发伤害是集中修正后被动值的两倍：2×（4＋{p['f']}）＝{v}",
        f"对每名敌人造成{v}点伤害",
    )


def _intangible(p: Record) -> tuple[int, str, str]:
    v = p["k"] * 1
    return v, f"无实体时每段伤害降为1：{p['k']}×1＝{v}", f"累计失去{v}点生命"


def _buffer(p: Record) -> tuple[int, str, str]:
    hits = max(p["k"] - p["b"], 0)
    v = hits * p["d"]
    return (
        v,
        f"缓冲挡掉前{p['b']}次：（{p['k']}－{p['b']}）×{p['d']}＝{v}",
        f"累计失去{v}点生命",
    )


def _per_turn(word: str) -> Callable[[Record], tuple[int, str, str]]:
    def f(p: Record) -> tuple[int, str, str]:
        v = p["n"] * p["t"]
        return (
            v,
            f"每次触发获得{p['n']}点，共{p['t']}次：{p['n']}×{p['t']}＝{v}",
            f"最终有{v}点{word}",
        )

    return f


def _regen(p: Record) -> tuple[int, str, str]:
    seq = [max(p["n"] - i, 0) for i in range(p["t"])]
    v = sum(seq)
    return (
        v,
        "＋".join(map(str, seq)) + f"＝{v}（每次回复后再生减少1层）",
        f"一共回复{v}点生命",
    )


def _draw_next(p: Record) -> tuple[int, str, str]:
    v = 5 + p["n"]
    return v, f"常规抽5张＋下回合抽牌{p['n']}＝{v}", f"下回合起始抽{v}张"


def _blur(p: Record) -> tuple[int, str, str]:
    v = p["n"] - p["t"]
    return v, f"每次自己的回合开始减少1层：{p['n']}－{p['t']}＝{v}", f"剩{v}层残影"


def _heal_a2(p: Record) -> tuple[int, str, str]:
    lost = p["m"] - p["c"]
    gain = fl(lost * 0.8)
    v = p["c"] + gain
    return (
        v,
        f"缺失{p['m']}－{p['c']}＝{lost}，恢复{lost}×80%{floor_text(lost * 0.8)}；{p['c']}＋{gain}＝{v}",
        f"恢复后生命是{v}点",
    )


def _removal(p: Record) -> tuple[int, str, str]:
    first, step = (100, 50) if p["a"] >= 6 else (75, 25)
    v = first + step * p["k"]
    return (
        v,
        f"进阶{p['a']}首次{first}金币，每次购买后涨{step}：{first}＋{step}×{p['k']}＝{v}",
        f"下次移除要{v}金币",
    )


def _removal_total(p: Record) -> tuple[int, str, str]:
    first, step = (100, 50) if p["a"] >= 6 else (75, 25)
    prices = [first + step * i for i in range(p["k"])]
    v = sum(prices)
    return (
        v,
        "依次支付" + "＋".join(map(str, prices)) + f"＝{v}",
        f"这{p['k']}次移除一共花{v}金币",
    )


def _damage_order(p: Record) -> tuple[int, str, str]:
    raw = (p["b"] + p["s"]) * 0.75 * 1.5
    hit = fl(raw)
    v = max(hit - p["bl"], 0)
    return (
        v,
        f"先加力量再乘虚弱、易伤：（{p['b']}＋{p['s']}）×0.75×1.5{floor_text(raw)}；再减格挡{p['bl']}，得{v}",
        f"目标损失{v}点生命",
    )


def _block_order(p: Record) -> tuple[int, str, str]:
    raw = (p["b"] + p["d"]) * 0.75
    v = fl(raw)
    return (
        v,
        f"先加敏捷再乘脆弱：（{p['b']}＋{p['d']}）×0.75{floor_text(raw)}",
        f"实际获得{v}点格挡",
    )


def _reshuffle(p: Record) -> tuple[int, str, str]:
    v = min(p["n"], p["d"] + p["c"])
    return (
        v,
        f"抽牌堆{p['d']}张抽完后把弃牌堆{p['c']}张洗回，消耗堆不参与：min（{p['n']}，{p['d']}＋{p['c']}）＝{v}",
        f"实际得到{v}张",
    )


def _overflow(p: Record) -> tuple[int, str, str]:
    v = max(p["h"] + p["g"] - 10, 0)
    return (
        v,
        f"手牌上限10张：{p['h']}＋{p['g']}－10＝{p['h'] + p['g'] - 10}，多出的进弃牌堆，取不小于0：{v}",
        f"弃牌堆新增{v}张",
    )


def _scaled(word: str, factor: float) -> Callable[[Record], tuple[int, str, str]]:
    def f(p: Record) -> tuple[int, str, str]:
        v = fl(p["b"] * factor)
        return (
            v,
            f"{p['b']}×{fmt(factor)}＝{fmt(p['b'] * factor)}"
            + ("" if float(p["b"] * factor).is_integer() else f"，向下取整为{v}"),
            f"造成{v}点{word}",
        )

    return f


def _add_layers(word: str) -> Callable[[Record], tuple[int, str, str]]:
    def f(p: Record) -> tuple[int, str, str]:
        v = p["b"] + p["n"]
        return v, f"{p['b']}＋{p['n']}＝{v}", f"本次{word}{v}点"

    return f


def _momentum(p: Record) -> tuple[int, str, str]:
    v = p["b"] + p["n"] * (p["k"] - 1)
    return (
        v,
        f"第1次不享受刚增加的伤害，之后每次累加{p['n']}：{p['b']}＋{p['n']}×（{p['k']}－1）＝{v}",
        f"第{p['k']}次造成{v}点伤害",
    )


def _vigorous(p: Record) -> tuple[int, str, str]:
    v = p["b"] + (p["n"] if p["k"] == 1 else 0)
    expr = (
        f"{p['b']}＋{p['n']}＝{v}（本场首次打出）"
        if p["k"] == 1
        else f"活力只加成本场首次打出，第{p['k']}次为基础伤害{p['b']}"
    )
    return v, expr, f"造成{v}点伤害"


def _glam(p: Record) -> tuple[int, str, str]:
    v = p["k"] + 1
    return v, f"华彩只让本场首次打出额外重放1次：{p['k']}＋1＝{v}", f"效果共执行{v}次"


def _spiral(p: Record) -> tuple[int, str, str]:
    v = 2 * p["k"]
    return v, f"涡旋每次打出都重放1次：2×{p['k']}＝{v}", f"效果共执行{v}次"


def _clone(p: Record) -> tuple[int, str, str]:
    v = 2 * p["n"]
    return v, f"每张带克隆的牌各复制一张：{p['n']}×2＝{v}", f"共有{v}张带克隆的牌"


def _goopy(p: Record) -> tuple[int, str, str]:
    parts = [p["b"] + (p["l"] + i - 1) for i in range(p["k"])]
    v = sum(parts)
    return (
        v,
        "每次结算用当时层数减1作额外格挡，结算后层数加1："
        + "＋".join(map(str, parts))
        + f"＝{v}",
        f"合计获得{v}点格挡",
    )


def _sown(p: Record) -> tuple[int, str, str]:
    v = p["e"] - p["c"] + p["n"]
    return (
        v,
        f"先付费用再获得播种层数的能量：{p['e']}－{p['c']}＋{p['n']}＝{v}",
        f"结算后有{v}点能量",
    )


def _pairs(p: Record) -> tuple[int, str, str]:
    v = p["n"] * (p["n"] - 1)
    return (
        v,
        f"第一场有{p['n']}种选法，第二场排除第一场后剩{p['n'] - 1}种：{p['n']}×{p['n'] - 1}＝{v}",
        f"共有{v}种不同的有序配对",
    )


def _distribution(p: Record) -> tuple[int, str, str]:
    weak = 3 if p["act"] == 1 else 2
    w = min(weak, p["n"])
    v = p["n"] - w
    return (
        v,
        f"第{p['act']}幕前{weak}场普通为弱小：{p['n']}－{w}＝{v}",
        f"强大普通战斗有{v}场",
    )


RULES: list[Rule] = [
    {
        "id": "term/vulnerable",
        "f": _vuln,
        "grid": {"x": [8, 10, 11, 14, 17, 20, 23]},
        "exam": [{"x": 18}],
        "q": (
            "仅按易伤修正，原本{x}点的攻击伤害结算后是多少？",
            "目标有易伤，一次原值{x}点的攻击最终造成多少伤害？没有其他修正。",
            "对易伤目标打出原本{x}点的攻击，结算值是多少？",
        ),
    },
    {
        "id": "term/weak",
        "f": _weak,
        "grid": {"x": [7, 9, 11, 14, 17, 21, 25]},
        "exam": [{"x": 18}],
        "q": (
            "仅按虚弱修正，原本{x}点的攻击伤害结算后是多少？",
            "攻击者有虚弱，原值{x}点的攻击实际造成多少伤害？没有其他修正。",
            "你处于虚弱时，原本{x}点的攻击伤害会变成多少？",
        ),
    },
    {
        "id": "term/frail",
        "f": _frail,
        "grid": {"x": [5, 7, 9, 13, 17, 21]},
        "exam": [{"x": 15}],
        "q": (
            "仅按脆弱修正，原本{x}点的卡牌格挡结算后是多少？",
            "你处于脆弱，一张原本给{x}点格挡的牌实际给多少？没有其他修正。",
            "脆弱状态下打出原值{x}点格挡的牌，获得多少格挡？",
        ),
    },
    {
        "id": "term/strength",
        "f": _plus("伤害"),
        "grid": {"x": [6, 8, 9, 12, 14], "s": [1, 2, 3, 4, 6]},
        "exam": [{"x": 11, "s": 5}],
        "q": (
            "只计算力量：攻击伤害原值{x}点，力量为{s}点，最后是多少点？",
            "你有{s}点力量，一次原值{x}点的攻击造成多少伤害？没有其他修正。",
        ),
    },
    {
        "id": "term/dexterity",
        "f": _plus("格挡"),
        "grid": {"x": [5, 7, 8, 12, 13], "s": [1, 2, 3, 4, 6]},
        "exam": [{"x": 11, "s": 5}],
        "q": (
            "只计算敏捷：卡牌格挡原值{x}点，敏捷为{s}点，最后是多少点？",
            "你有{s}点敏捷，一张原值{x}点格挡的牌给多少格挡？没有其他修正。",
        ),
    },
    {
        "id": "term/poison",
        "f": _poison,
        "grid": {"n": [3, 5, 6, 7, 11, 12], "k": [1, 2, 3]},
        "exam": [{"n": 9, "k": 2}],
        "q": (
            "敌人有{n}层中毒且始终存活，无其他效果，经过{k}个中毒触发时点一共损失多少生命？",
            "{n}层中毒的敌人一直活着，连续触发{k}次中毒共掉多少血？",
        ),
    },
    {
        "id": "term/lightning",
        "f": _lightning,
        "grid": {"f": [0, 1, 2, 3, 5, 6]},
        "exam": [{"f": 4}],
        "q": (
            "有{f}点集中且无其他修正，闪电球单次激发造成多少伤害？",
            "集中为{f}时激发一颗闪电球，伤害是多少？",
        ),
    },
    {
        "id": "term/frost",
        "f": _frost,
        "grid": {"f": [0, 1, 2, 3, 5, 6]},
        "exam": [{"f": 4}],
        "q": (
            "有{f}点集中且无其他修正，冰霜球激发获得多少格挡？",
            "集中为{f}时激发一颗冰霜球，得多少格挡？",
        ),
    },
    {
        "id": "term/dark",
        "f": _dark,
        "grid": {"f": [0, 1, 2, 3, 5], "t": [1, 2, 3]},
        "exam": [{"f": 4, "t": 2}],
        "q": (
            "刚生成的黑暗球有{f}点集中，无其他效果，经过{t}个回合结束的增长后激发，伤害是多少？",
            "集中{f}，黑暗球增长{t}次后激发，造成多少伤害？",
        ),
    },
    {
        "id": "term/plasma",
        "f": _plasma,
        "grid": {"k": [1, 2, 4, 5]},
        "exam": [{"k": 3}],
        "q": (
            "不论集中多少、无其他效果，同时激发{k}颗等离子球会获得多少能量？",
            "一次激发{k}颗等离子球，共得几点能量？",
        ),
    },
    {
        "id": "term/glass",
        "f": _glass,
        "grid": {"f": [0, 1, 2, 5, 6]},
        "exam": [{"f": 4}, {"f": 3}],
        "q": (
            "新玻璃球只有{f}点集中、未触发过被动，单次激发对每名敌人造成多少伤害？",
            "集中为{f}的未衰减玻璃球激发，对每个敌人造成多少伤害？",
        ),
    },
    {
        "id": "term/intangible",
        "f": _intangible,
        "grid": {"k": [1, 2, 3, 5, 6]},
        "exam": [{"k": 4}],
        "q": (
            "无实体且没有格挡或其他修正，面对{k}段各12点的攻击，累计失去多少生命？",
            "你有无实体，敌人打{k}段每段15点，一共掉多少血？",
        ),
    },
    {
        "id": "term/buffer",
        "f": _buffer,
        "grid": {"b": [1, 2, 3], "k": [2, 3, 4], "d": [5, 8, 10]},
        "exam": [{"b": 2, "k": 3, "d": 7}],
        "q": (
            "{b}层缓冲、没有格挡，先后承受{k}次各{d}点的攻击，累计失去多少生命？",
            "有{b}层缓冲时连续挨{k}下每下{d}点，一共掉多少血？",
        ),
    },
    {
        "id": "term/demon_form",
        "f": _per_turn("力量"),
        "grid": {"n": [2, 4, 5], "t": [1, 3, 4]},
        "exam": [{"n": 3, "t": 2}],
        "q": (
            "原本0力量，恶魔形态为{n}层，之后连续{t}个自己的回合开始都正常触发，最终几力量？",
            "恶魔形态{n}层，从0力量开始经过{t}次回合开始触发，力量是多少？",
        ),
    },
    {
        "id": "term/ritual",
        "f": _per_turn("力量"),
        "grid": {"n": [1, 2, 3, 5], "t": [1, 3]},
        "exam": [{"n": 4, "t": 2}],
        "q": (
            "{n}层仪式已经度过首次跳过，当前0力量，之后{t}次自己的回合结束都正常触发，最后多少力量？",
            "仪式{n}层（已过首次跳过），再触发{t}次后力量是多少？",
        ),
    },
    {
        "id": "term/regen",
        "f": _regen,
        "grid": {"n": [2, 3, 4, 6, 7], "t": [1, 2, 3]},
        "exam": [{"n": 5, "t": 2}],
        "q": (
            "有{n}层再生，始终存活、缺失生命足够，连续{t}个自己的回合末一共回复多少生命？",
            "{n}层再生经过{t}个回合末，共回多少血？",
        ),
    },
    {
        "id": "term/draw_cards_next_turn",
        "f": _draw_next,
        "grid": {"n": [1, 2, 4, 5]},
        "exam": [{"n": 3}],
        "q": (
            "通常起手抽5张，玩家有{n}层下回合抽牌，牌足够、手牌未满，下个回合起始抽多少张？",
        ),
    },
    {
        "id": "term/blur",
        "f": _blur,
        "grid": {"n": [2, 4, 5], "t": [1, 2]},
        "exam": [{"n": 3, "t": 1}],
        "q": ("玩家有{n}层残影，无其他变化，经历{t}次自己的回合开始后剩几层？",),
    },
    {
        "id": "structure.rules.ascension_2",
        "f": _heal_a2,
        "grid": {"m": [70, 75, 80], "c": [12, 25, 37, 41, 50]},
        "exam": [{"m": 80, "c": 23}, {"m": 80, "c": 10}, {"m": 80, "c": 30}],
        "q": (
            "进阶2，生命上限{m}、当前{c}，进入先古房间且没有其他治疗效果，恢复后生命是多少？",
            "进阶2进先古入口前上限{m}、当前{c}点生命，恢复后是多少？",
        ),
    },
    {
        "id": "structure.rules.ascension_6",
        "f": _removal,
        "grid": {"a": [0, 3, 6, 9], "k": [0, 1, 3]},
        "exam": [{"a": 6, "k": 2}],
        "q": (
            "进阶{a}，本局此前已购买{k}次商店移除卡牌，无折扣，下次费用是多少金币？",
            "进阶{a}已经在商店删过{k}张牌，没有折扣，再删一张要多少金币？",
        ),
    },
    {
        "id": "structure.rules.ascension_6",
        "kind": "cumulative",
        "f": _removal_total,
        "grid": {"a": [0, 4, 6, 10], "k": [2, 3, 4]},
        "exam": [],
        "q": (
            "进阶{a}，一局里从未删过牌，之后在商店连续移除{k}次卡牌且无折扣，一共要付多少金币？",
            "进阶{a}从头开始在商店删{k}张牌，没有折扣，总花费是多少？",
        ),
    },
    {
        "id": "structure.rules.damage_order",
        "f": _damage_order,
        "grid": {"b": [5, 8, 9, 12], "s": [0, 2, 3], "bl": [0, 2, 5]},
        "exam": [{"b": 6, "s": 4, "bl": 3}],
        "q": (
            "基础{b}伤害、{s}力量，攻击者虚弱且目标易伤，目标有{bl}格挡，无其他修正；目标损失多少生命？",
        ),
    },
    {
        "id": "structure.rules.block_order",
        "f": _block_order,
        "grid": {"b": [5, 8, 11], "d": [1, 2, 3, 5]},
        "exam": [{"b": 5, "d": 4}],
        "q": (
            "基础提供{b}格挡的普通卡牌，角色{d}敏捷且脆弱，无其他修正，实际获得几点格挡？",
        ),
    },
    {
        "id": "structure.rules.reshuffle",
        "f": _reshuffle,
        "grid": {"d": [0, 2, 3], "c": [2, 4, 6], "n": [3, 5, 10]},
        "exam": [{"d": 1, "c": 5, "n": 9}],
        "q": (
            "手牌为空，抽牌堆{d}张、弃牌堆{c}张、消耗堆4张；要求抽{n}张且无其他效果，实际得到几张？",
        ),
    },
    {
        "id": "structure.rules.full_generate",
        "f": _overflow,
        "grid": {"h": [5, 7, 8, 10], "g": [1, 2, 3, 5]},
        "exam": [{"h": 9, "g": 4}],
        "q": ("手牌原有{h}张，直接向手中生成{g}张牌，没有其他效果，弃牌堆新增几张？",),
    },
    {
        "id": "enchantments/SHARP",
        "f": _add_layers("伤害"),
        "grid": {"b": [5, 7, 9], "n": [1, 2, 3, 5]},
        "exam": [{"b": 6, "n": 4}],
        "q": (
            "基础伤害{b}的单段攻击牌带{n}层锋利，没有其他修正，目标无格挡，造成几点伤害？",
        ),
    },
    {
        "id": "enchantments/NIMBLE",
        "f": _add_layers("格挡"),
        "grid": {"b": [4, 6, 8], "n": [1, 2, 3, 5]},
        "exam": [{"b": 5, "n": 4}],
        "q": (
            "基础{b}格挡的牌带{n}层灵巧，无敏捷、脆弱或其他修正，本次获得几点格挡？",
        ),
    },
    {
        "id": "enchantments/INSTINCT",
        "f": _scaled("伤害", 2),
        "grid": {"b": [4, 6, 9, 11]},
        "exam": [{"b": 7}],
        "q": ("本能攻击牌基础伤害{b}，无其他修正且目标无格挡，造成几点伤害？",),
    },
    {
        "id": "enchantments/CORRUPTED",
        "f": _scaled("攻击伤害", 1.5),
        "grid": {"b": [6, 7, 9, 13]},
        "exam": [{"b": 10}],
        "q": (
            "腐化攻击牌基础伤害{b}，无力量、虚弱、易伤或其他修正，目标无格挡，造成多少攻击伤害？",
        ),
    },
    {
        "id": "enchantments/TEZCATARAS_EMBER",
        "f": _scaled("伤害", 1.5),
        "grid": {"b": [5, 8, 9, 11]},
        "exam": [{"b": 6}],
        "q": (
            "基础{b}伤害的普通单段攻击带特兹卡塔拉的余烬，无其他修正，目标无格挡，造成几点伤害？",
        ),
    },
    {
        "id": "enchantments/MOMENTUM",
        "f": _momentum,
        "grid": {"b": [5, 7, 8], "n": [2, 3, 5], "k": [1, 3]},
        "exam": [{"b": 6, "n": 4, "k": 2}],
        "q": (
            "基础伤害{b}、动量层数{n}的牌在同场战斗第{k}次打出，无其他修正，目标无格挡，造成几点伤害？",
        ),
    },
    {
        "id": "enchantments/VIGOROUS",
        "f": _vigorous,
        "grid": {"b": [5, 7, 9], "n": [2, 3, 5], "k": [1, 3]},
        "exam": [{"b": 6, "n": 4, "k": 2}],
        "q": (
            "基础{b}伤害、{n}层活力的单段攻击在同场战斗第{k}次打出，无其他修正，目标无格挡，造成几点伤害？",
        ),
    },
    {
        "id": "enchantments/GLAM",
        "f": _glam,
        "grid": {"k": [1, 3, 4]},
        "exam": [{"k": 2}],
        "q": (
            "同一场战斗先后手动打出同一张华彩牌{k}次，战斗始终持续、无其他重放效果，牌的效果总共执行几次？",
        ),
    },
    {
        "id": "enchantments/SPIRAL",
        "f": _spiral,
        "grid": {"k": [1, 2, 4]},
        "exam": [{"k": 3}],
        "q": (
            "同场战斗手动打出同一张涡旋牌{k}次，战斗始终持续、无其他重放效果，牌的效果共执行几次？",
        ),
    },
    {
        "id": "enchantments/CLONE",
        "kind": "doubling",
        "f": _clone,
        "grid": {"n": [1, 2, 4, 5]},
        "exam": [{"n": 3}],
        "q": (
            "持有佩尔的增生组织，完整牌组原有{n}张带克隆附魔的牌，在休息处选择一次克隆，且无其他效果，操作后共有几张带克隆的牌？",
            "牌组里有{n}张克隆牌，休息处克隆一次后，带克隆的牌一共几张？",
        ),
    },
    {
        "id": "enchantments/GOOPY",
        "f": _goopy,
        "grid": {"b": [4, 6, 8], "l": [1, 2], "k": [3, 4]},
        "exam": [{"b": 5, "l": 1, "k": 2}],
        "q": (
            "基础{b}格挡的防御牌当前有{l}层黏糊，本次打出共结算{k}次（含重放），战斗始终持续，无其他格挡修正，合计获得几点格挡？",
        ),
    },
    {
        "id": "enchantments/SOWN",
        "f": _sown,
        "grid": {"e": [2, 4, 5], "c": [0, 1, 2], "n": [2, 3, 5]},
        "exam": [{"e": 3, "c": 1, "n": 4}],
        "q": (
            "当前{e}能量，第一次打出{c}费且带{n}层播种的牌，牌自身不改变能量，结算后有几点能量？",
        ),
    },
    {
        "id": "world/rule/draw",
        "kind": "combinatorial",
        "f": _pairs,
        "grid": {"n": [2, 4, 5, 6]},
        "exam": [{"n": 3}],
        "q": (
            "如果某幕首领候选有{n}种，进阶10要从中先后选出两场不同首领，有多少种不同的有序配对？",
            "从{n}种首领里依次抽两场且不重复，按先后顺序算有几种组合？",
        ),
    },
    {
        "id": "world/rule/distribution",
        "f": _distribution,
        "grid": {"act": [1, 2, 3], "n": [2, 4, 5, 6, 9]},
        "exam": [{"act": 2, "n": 7}, {"act": 1, "n": 8}],
        "q": (
            "第{act}幕共进入{n}场普通战斗，其中强大的有几场？",
            "本幕是第{act}幕，已经打了{n}场普通战斗，强大的占几场？",
        ),
    },
]
# 题库复核：record_id → [(参数, 金标)]；与公式不一致的规则不生成训练例。
EXAM_CHECKS = {
    "term/vulnerable": [({"x": 18}, 27)],
    "term/weak": [({"x": 18}, 13)],
    "term/frail": [({"x": 15}, 11)],
    "term/strength": [({"x": 11, "s": 5}, 16)],
    "term/dexterity": [({"x": 11, "s": 5}, 16)],
    "term/poison": [({"n": 9, "k": 2}, 17)],
    "term/lightning": [({"f": 4}, 12)],
    "term/frost": [({"f": 4}, 9)],
    "term/dark": [({"f": 4, "t": 2}, 26)],
    "term/plasma": [({"k": 3}, 6)],
    "term/glass": [({"f": 4}, 16), ({"f": 3}, 14)],
    "term/intangible": [({"k": 4}, 4)],
    "term/buffer": [({"b": 2, "k": 3, "d": 7}, 7)],
    "term/demon_form": [({"n": 3, "t": 2}, 6)],
    "term/ritual": [({"n": 4, "t": 2}, 8)],
    "term/regen": [({"n": 5, "t": 2}, 9)],
    "term/draw_cards_next_turn": [({"n": 3}, 8)],
    "term/blur": [({"n": 3, "t": 1}, 2)],
    "structure.rules.ascension_2": [({"m": 80, "c": 23}, 68), ({"m": 80, "c": 10}, 66)],
    "structure.rules.ascension_6": [({"a": 6, "k": 2}, 200)],
    "structure.rules.damage_order": [({"b": 6, "s": 4, "bl": 3}, 8)],
    "structure.rules.block_order": [({"b": 5, "d": 4}, 6)],
    "structure.rules.reshuffle": [({"d": 1, "c": 5, "n": 9}, 6)],
    "structure.rules.full_generate": [({"h": 9, "g": 4}, 3)],
    "enchantments/SHARP": [({"b": 6, "n": 4}, 10)],
    "enchantments/NIMBLE": [({"b": 5, "n": 4}, 9)],
    "enchantments/INSTINCT": [({"b": 7}, 14)],
    "enchantments/CORRUPTED": [({"b": 10}, 15)],
    "enchantments/TEZCATARAS_EMBER": [({"b": 6}, 9)],
    "enchantments/MOMENTUM": [({"b": 6, "n": 4, "k": 2}, 10)],
    "enchantments/VIGOROUS": [({"b": 6, "n": 4, "k": 2}, 6)],
    "enchantments/GLAM": [({"k": 2}, 3)],
    "enchantments/SPIRAL": [({"k": 3}, 6)],
    "enchantments/CLONE": [({"n": 3}, 6)],
    "enchantments/GOOPY": [({"b": 5, "l": 1, "k": 2}, 11)],
    "enchantments/SOWN": [({"e": 3, "c": 1, "n": 4}, 6)],
    "world/rule/draw": [({"n": 3}, 6)],
    "world/rule/distribution": [({"act": 2, "n": 7}, 5), ({"act": 1, "n": 8}, 5)],
}


def verify() -> dict[str, bool]:
    out = {}
    for rule in RULES:
        if rule.get("kind") == "cumulative":
            # 累计价格由单次价格逐次相加，单次公式已用题库复核。
            ok = all(
                rule["f"]({"a": a, "k": k})[0]
                == sum(_removal({"a": a, "k": i})[0] for i in range(k))
                for a in (0, 6)
                for k in (1, 2, 3)
            ) and all(
                _removal(p)[0] == gold
                for p, gold in EXAM_CHECKS["structure.rules.ascension_6"]
            )
        else:
            checks = EXAM_CHECKS.get(rule["id"], [])
            ok = bool(checks) and all(rule["f"](p)[0] == gold for p, gold in checks)
        out[rule["id"] + ("/" + rule["kind"] if rule.get("kind") else "")] = ok
    return out


def _combos(grid: dict[str, list[int]], rng: random.Random, n: int) -> list[Record]:
    keys = sorted(grid)
    seen: set[tuple[int, ...]] = set()
    out = []
    for _ in range(200):
        p = {k: rng.choice(grid[k]) for k in keys}
        t = tuple(p[k] for k in keys)
        if t not in seen:
            seen.add(t)
            out.append(p)
        if len(out) >= n:
            break
    return out


def rows() -> tuple[list[Record], dict[str, bool]]:
    ok = verify()
    out = []
    for rule in RULES:
        tag = rule["id"] + ("/" + rule["kind"] if rule.get("kind") else "")
        if not ok[tag]:
            continue
        rng = _rng("sc", tag)
        n = 5 if rule.get("kind") else rng.choice([3, 4, 5])
        exam = [tuple(sorted(p.items())) for p in rule["exam"]]
        made = 0
        for i, p in enumerate(_combos(rule["grid"], rng, 40)):
            if made >= n:
                break
            if tuple(sorted(p.items())) in exam:
                continue
            if rule["id"] == "term/blur" and p["t"] >= p["n"]:
                continue
            if rule["id"] == "structure.rules.ascension_2" and p["c"] >= p["m"]:
                continue
            made += 1
            value, expr, conclusion = rule["f"](p)
            question = rule["q"][i % len(rule["q"])].format(**p)
            out.append(
                {
                    "id": f"merged_v4/structure_calc/{tag}/{i}",
                    "sample_type": "qa",
                    "loss_mode": "completion_only",
                    "prompt": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": question},
                    ],
                    "completion": [
                        {
                            "role": "assistant",
                            "content": f"{expr}。\n所以{conclusion}。",
                        }
                    ],
                    "metadata": {
                        "game_version": "v0.111.0",
                        "template_split": "train",
                        "source_class": "structure",
                        "origin": "merged_v4/structure_calc",
                        "record_id": rule["id"],
                        "rule": tag,
                        "kind": rule.get("kind", "parametric"),
                        "parameters": p,
                        "answer_value": value,
                        "answer_format": "formula_conclusion",
                        "question_type": "structure_calc",
                    },
                }
            )
    return out, ok
