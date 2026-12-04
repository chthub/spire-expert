"""组合题第1、4层的自然语言重写：同一批引擎搭配记录，只改题面与答案措辞，不改数值。

只交代与问题有关的条件（角色、手牌、遗物、状态、能量、出牌顺序），不写夹具细节
（百万生命、99金币、统一生命起点、候选槽位、合法菜单）。被比较的量用玩家的话说；
答案先给结论与对照数值，再用一句话说原因（能量不足或与所问量直接相关的规则文字），写不出原因时不写。原记录的 ``answer`` 原样保留，渲染后逐条核对：
- 结果＝两项都有时的值，变化＝结果减去“没有被问因素”时的值（与原答案一致才收录）；
- 题面必须包含全部关键条件（实体名、张数、层数、非默认能量／格挡／充能球栏位／已知抽牌堆）；
- 同一题面对应不同答案视为丢信息，全部剔除。
无法用自然语言交代的夹具（弃牌覆盖、背景遗物、首回合后注入对象等）剔除并计数。
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/knowledge/v0"


def read_jsonl(path: Path) -> Iterator[Record]:
    """本模块自带读取，避免与 sources 互相导入。"""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答；未另行说明时没有其他加成。"
)
LABELS = ("A", "B", "C", "D")
DROP_TRIGGERS = frozenset({"coverage_discard", "coverage_handcap", "discard"})
ENEMY_STATUSES = frozenset({"易伤"})
ORB_ZH = {
    "Lightning": "闪电",
    "Frost": "冰霜",
    "Dark": "黑暗",
    "Plasma": "等离子",
    "Glass": "玻璃",
}


@cache
def _db(kind: str) -> dict[str, Record]:
    rows = json.loads((ROOT / f"gamedb/v0.111.0/{kind}.json").read_text())
    return {r["id"]: r for r in rows}


def _rng(*key: object) -> random.Random:
    return random.Random(
        int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16)
    )


def card_name(card: str, names: dict[str, str]) -> str:
    base, _, up = card.partition("+")
    for suffix in ("_CARD", "_STATUS", "_POWER"):
        if base not in _db("cards") and base.endswith(suffix):
            base = base.removesuffix(suffix)
    name = (
        names.get(base) or _db("cards").get(base, {}).get("name", {}).get("zhs") or base
    )
    return f"升级过的{name}" if up and up != "0" else name


def relic_name(relic: str) -> str:
    return _db("relics")[relic]["name"]["zhs"]


def power_name(power: str) -> str:
    row = _db("powers").get(power) or _db("powers").get(power.removesuffix("_POWER"))
    return row["name"]["zhs"] if row else power


def _count(n: int, name: str, unit: str = "张") -> str:
    return name if n == 1 else f"{n}{unit}{name}"


def _has_choice(cards: list[str]) -> bool:
    for card in cards:
        row = _db("cards").get(card.partition("+")[0])
        if row and "选择" in (row["desc"]["zhs"]["base"] or "") + (
            row["desc"]["zhs"].get("upgraded") or ""
        ):
            return True
    return False


# ---------------------------------------------------------------- 被问的量

UNITS = {
    "enemy_hp_loss": "点",
    "player_block": "点",
    "focus_block_gain": "点",
    "player_energy": "点",
    "hand_count": "张",
    "discard_count": "张",
    "exhaust_count": "张",
    "hand_cost_total": "点",
    "focus_playable": "张",
    "focus_player_power": "层",
    "player_power": "层",
    "enemy_power": "层",
    "player_hp_loss": "点",
    "orb_count": "个",
    "focus_known_drawn": "张",
    "card_count": "张",
}


NOUNS = {
    "enemy_hp_loss": "敌人掉的血",
    "player_hp_loss": "你的生命净损失",
    "player_block": "最终格挡",
    "focus_block_gain": "{t}获得的格挡",
    "player_energy": "剩余能量",
    "hand_count": "最后的手牌张数",
    "discard_count": "弃牌堆张数",
    "exhaust_count": "消耗堆张数",
    "hand_cost_total": "手牌费用合计",
    "focus_playable": "{t}能打出的张数",
    "focus_player_power": "{t}带来的{p}层数变化",
    "player_power": "你的{p}层数",
    "enemy_power": "敌人的{p}层数",
    "orb_count": "{o}充能球数量",
    "focus_known_drawn": "留在手里的新抽牌张数",
    "card_count": "{c}的总张数",
}


def noun(component: str, target: str) -> str:
    head, _, rest = component.partition(":")
    return NOUNS[head].format(
        t=target,
        p=power_name(rest) if rest else "",
        o=ORB_ZH.get(rest, rest),
        c=card_name(rest.split(":")[0], {}) if rest else "",
    )


def quantity(
    component: str, target: str, rng: random.Random
) -> tuple[str, str, str] | None:
    """返回（问句，结论模板{v}，单位）；不支持的量返回 None。"""
    head, _, rest = component.partition(":")
    if head not in UNITS:
        return None
    unit = UNITS[head]
    if head == "enemy_hp_loss":
        q = rng.choice(
            ("敌人一共掉多少血", "敌人总共失去多少生命", "这样能让敌人掉几点血")
        )
        return q, "敌人一共掉{v}点血", unit
    if head == "player_hp_loss":
        return (
            rng.choice(
                (
                    "你一共失去多少生命（回血记为负数）",
                    "你的生命净减少多少（回血记为负数）",
                )
            ),
            "你净失去{v}点生命",
            unit,
        )
    if head == "player_block":
        return (
            rng.choice(
                ("最后你有多少格挡", "结算完你身上有几点格挡", "最终格挡是多少")
            ),
            "最后有{v}点格挡",
            unit,
        )
    if head == "focus_block_gain":
        return (
            rng.choice((f"{target}这次获得多少格挡", f"{target}实际给了多少格挡")),
            f"{target}获得{{v}}点格挡",
            unit,
        )
    if head == "player_energy":
        return (
            rng.choice(("最后还剩多少能量", "打完还剩几点能量", "结算后能量还有多少")),
            "最后剩{v}点能量",
            unit,
        )
    if head == "hand_count":
        return (
            rng.choice(("最后手里有几张牌", "打完手里还剩几张牌", "最终手牌有几张")),
            "最后手里有{v}张牌",
            unit,
        )
    if head == "discard_count":
        return (
            rng.choice(("弃牌堆最后有几张牌", "结算完弃牌堆里有几张牌")),
            "弃牌堆有{v}张牌",
            unit,
        )
    if head == "exhaust_count":
        return (
            rng.choice(("消耗堆最后有几张牌", "一共有几张牌被消耗")),
            "消耗堆有{v}张牌",
            unit,
        )
    if head == "hand_cost_total":
        return (
            rng.choice(("手里剩下的牌费用加起来是多少", "最后手牌的费用总和是多少")),
            "手牌费用合计{v}点",
            unit,
        )
    if head == "focus_playable":
        return (
            rng.choice(
                (f"手里的{target}还有几张能打出", f"这时{target}有几张可以打出")
            ),
            f"{target}有{{v}}张能打出",
            unit,
        )
    if head == "focus_player_power":
        p = power_name(rest)
        return (
            rng.choice(
                (
                    f"{target}让你的{p}变化多少层（减少记负数）",
                    f"打出{target}后{p}增减了几层（减少记负数）",
                )
            ),
            f"{p}变化{{v}}层",
            unit,
        )
    if head == "player_power":
        p = power_name(rest)
        return f"你最后有几层{p}", f"你有{{v}}层{p}", unit
    if head == "enemy_power":
        p = power_name(rest)
        return (
            rng.choice((f"敌人最后有几层{p}", f"敌人身上叠了几层{p}")),
            f"敌人有{{v}}层{p}",
            unit,
        )
    if head == "orb_count":
        orb = ORB_ZH.get(rest, rest)
        return (
            rng.choice((f"最后有几个{orb}充能球", f"场上会有几个{orb}球")),
            f"有{{v}}个{orb}充能球",
            unit,
        )
    if head == "focus_known_drawn":
        return (
            f"{target}结算后，从抽牌堆抽上来并留在手里的牌有几张",
            "留在手里的新抽牌有{v}张",
            unit,
        )
    if head == "card_count":
        card = card_name(rest.split(":")[0], {})
        return (
            rng.choice((f"整场战斗里一共有几张{card}", f"所有牌堆加起来有几张{card}")),
            f"一共有{{v}}张{card}",
            unit,
        )
    return None


# ---------------------------------------------------------------- 场景

FACTOR = {
    "card_card": ("a", "A", "B"),
    "card_relic": ("b", "B", "A"),
    "card_status": ("b", "B", "A"),
    "relic_relic": ("a", "A", "B"),
}


def _signed(n: int) -> str:
    return f"＋{n}" if n >= 0 else f"－{-n}"


def _base_state(meta: Record) -> list[str]:
    """不含被问因素的起始局面中，与默认不同、可能影响结果的条件。"""
    base = meta["public_counterfactual_initials"]["0"]
    spec = meta["full_spec"]
    parts = []
    if base.get("energy", 3) != 3:
        parts.append(f"有{base['energy']}点能量")
    if spec["kind"] == "relic_relic" and "initial_block" in spec["numeric"]:
        if spec["numeric"]["initial_block"]:
            parts.append(f"原本有{spec['numeric']['initial_block']}点格挡")
    elif base.get("block"):
        parts.append(f"原本有{base['block']}点格挡")
    for power, amount in sorted((base.get("powers") or {}).items()):
        parts.append(f"身上有{amount}层{power_name(power)}")
    for power, amount in sorted((base.get("enemy_powers") or {}).items()):
        parts.append(f"敌人有{amount}层{power_name(power)}")
    if base.get("enemy_block"):
        parts.append(f"敌人有{base['enemy_block']}点格挡")
    slots = base.get("orb_slots") or 0
    if slots and not (meta["character"] == "Defect" and slots == 3):
        parts.append(f"有{slots}个充能球栏位")
    if base.get("stars"):
        parts.append(f"有{base['stars']}颗星星")
    if base.get("known_draw"):
        names = Counter(
            card_name(c, meta.get("card_display_names", {})) for c in base["known_draw"]
        )
        if len(names) == 1:
            ((name, n),) = names.items()
            parts.append(f"已知抽牌堆只有{n}张{name}")
        else:
            parts.append(
                "已知抽牌堆从上到下是"
                + "、".join(
                    card_name(c, meta.get("card_display_names", {}))
                    for c in base["known_draw"]
                )
            )
    return parts


def _scene(
    meta: Record, rng: random.Random, *, vary: str | None = None
) -> tuple[str, str, str, list[str]] | None:
    """返回（局面句，被比较的对照说法，目标牌名，必备关键词）。vary 为第4层被替换的一侧。"""
    spec = meta["full_spec"]
    kind, mode, trigger = spec["kind"], spec["mode"], spec["trigger"]
    names = meta.get("card_display_names", {})
    num = spec.get("numeric", {})
    who = meta.get("character_name") or ""
    required: list[str] = []
    extra = Counter(card_name(c, names) for c in spec.get("extra_hand") or [])
    extra_text = "、".join(_count(n, c) for c, n in extra.items())
    end = ""
    if spec.get("end_turn") or trigger in ("held_end_turn", "next_turn_start"):
        end = "，然后结束回合" + (
            "，到你下个回合开始时" if trigger == "next_turn_start" else ""
        )
        intents = meta["public_initial"].get("intents") or []
        if intents and intents[0].get("kind") == "Attack":
            end += f"（敌人这回合会攻击{intents[0]['amount']}点）"
    ca, cb = num.get("copies_a", 1), num.get("copies_b", 1)
    if kind == "card_card":
        a, b = card_name(spec["a"], names), card_name(spec["b"], names)
        target = b
        a_txt = "下面那张牌" if vary == "a" else _count(ca, a)
        if mode == "play":
            action = rng.choice(
                (
                    f"先打出{a_txt}，再打出{_count(cb, b)}",
                    f"打出{a_txt}之后接着打{_count(cb, b)}",
                    f"依次打出{a_txt}和{_count(cb, b)}",
                )
            )
            counter = f"不先打{a}"
        elif mode == "object":
            action = rng.choice(
                (
                    f"手里另外有{a_txt}，打出{_count(cb, b)}",
                    f"手里多了{a_txt}，这时打出{_count(cb, b)}",
                    f"手上还握着{a_txt}，打出{_count(cb, b)}",
                )
            )
            counter = f"手里没有{a}"
        else:
            return None
        if vary != "a":
            required.append(a)
        required.append(b)
    elif kind == "card_relic":
        a, r = card_name(spec["a"], names), relic_name(spec["b"])
        target = a
        relic_txt = "下面那件遗物" if vary == "b" else r
        if mode == "play":
            action = rng.choice(
                (
                    f"持有{relic_txt}，打出{_count(ca, a)}",
                    f"带着{relic_txt}打出{_count(ca, a)}",
                    f"有{relic_txt}的情况下打出{_count(ca, a)}",
                )
            )
        elif mode == "presence":
            action = f"持有{relic_txt}，手里留着{_count(ca, a)}不打出"
            end = end or "，然后结束回合"
        else:
            return None
        counter = f"没有{r}"
        if vary != "b":
            required.append(r)
        required.append(a)
    elif kind == "card_status":
        a, s = card_name(spec["a"], names), spec["b"]
        n = num.get("state_amount", 1)
        target = a
        owner = "敌人" if s in ENEMY_STATUSES else "你"
        status_txt = (
            f"带有下面那种状态（各{n}层）" if vary == "b" else f"{owner}有{n}层{s}"
        )
        if mode == "play":
            action = f"{status_txt}，打出{_count(ca, a)}"
        elif mode == "presence":
            action = f"{status_txt}，手里留着{_count(ca, a)}不打出"
            end = end or "，然后结束回合"
        else:
            return None
        counter = f"没有{s}"
        if vary != "b":
            required += [s, str(n)]
        required.append(a)
    elif kind == "relic_relic":
        x, y = relic_name(spec["a"]), relic_name(spec["b"])
        cards = [
            card_name(c, names)
            for c in (spec.get("fixed_hand") or spec.get("probe") or [])
        ]
        if not cards:
            return None
        target = cards[-1]
        x_txt = "下面那件遗物" if vary == "a" else x
        action = f"同时持有{x_txt}和{y}，按顺序打出{'、'.join(cards)}"
        counter = f"只持有{y}"
        if vary != "a":
            required.append(x)
        required += [y, *cards]
    else:
        return None
    if mode == "play" and trigger not in (
        "single_play",
        "power_play",
        "next_turn_start",
    ):
        return None
    if extra_text:
        action = f"手里还有{extra_text}；" + action
        required += list(extra)
    state = _base_state(meta)
    required += [p for p in state]
    lead = rng.choice((f"{who}", f"你是{who}，", f"{who}这回合")) if who else ""
    pieces = state + [action + end]
    scene = lead + (
        "，".join(pieces)
        if lead.endswith(("，", "回合")) or not lead
        else "，" + "，".join(pieces)
    )
    if lead.endswith("回合"):
        scene = lead + "，".join(pieces)
    hand = meta["public_counterfactual_initials"]["AB"]["hand"]
    hand_cards = [h["card"] for h in hand]
    if _has_choice(hand_cards + list(spec.get("extra_hand") or [])):
        played = {card_name(spec.get("a", ""), names), target}
        others = [card_name(h["card"], names) for h in hand]
        others = [n for n in others if n not in played]
        if len(set(others)) > 1:
            # 只有手里可选的牌不止一种时，选哪张才会影响结果。
            scene += f"。需要从手牌里选一张时，选的是{others[0]}"
    if ca > 1 and vary != "a" and kind == "card_card":
        required.append(str(ca))
    return scene, counter, target, required


def _cells(meta: Record) -> tuple[int, int, int, int]:
    c = meta["four_cells"]
    _, fkey, okey = FACTOR[meta["kind"]]
    return c["0"], c[fkey], c[okey], c["AB"]


def _pair_names(factor: str, other: str) -> tuple[str, str]:
    return (f"先打的{factor}", f"后打的{other}") if factor == other else (factor, other)


def _desc(entity: str, kind: str) -> str:
    """实体的游戏描述（首句，去换行）；取不到时返回空串。"""
    text = ""
    if kind == "relic":
        row = _db("relics").get(entity)
        text = row["desc"]["zhs"] if row else ""
    elif kind == "status":
        row = next(
            (r for r in _db("powers").values() if r["name"]["zhs"] == entity), None
        )
        text = (row["desc"]["zhs"] or "") if row else ""
    else:
        base, _, up = entity.partition("+")
        for suffix in ("_CARD", "_STATUS", "_POWER"):
            if base not in _db("cards") and base.endswith(suffix):
                base = base.removesuffix(suffix)
        row = _db("cards").get(base)
        if row:
            text = row["desc"]["zhs"]["upgraded" if up and up != "0" else "base"] or ""
    text = re.sub(r"\s+", "", text or "")
    first = re.split(r"(?<=[。！])", text)[0]
    return first if len(first) <= 60 else first[:58] + "…"


STRONG_KEYS = ("易伤", "虚弱", "力量", "敏捷", "脆弱")
COMPONENT_KEYS = {
    "enemy_hp_loss": ("伤害",),
    "player_block": ("格挡",),
    "focus_block_gain": ("格挡",),
    "player_energy": ("能量", "耗能", "费用"),
    "hand_count": ("抽", "手牌"),
    "focus_known_drawn": ("抽",),
    "discard_count": ("弃",),
    "exhaust_count": ("消耗",),
    "hand_cost_total": ("耗能", "费用"),
    "orb_count": ("充能球",),
    "player_hp_loss": ("生命",),
}
TRIGGER_WORDS = re.compile(
    r"每当|每次|翻倍|本回合|下一张|下一次|之后|如果|所有|手牌中|不能"
)
STRONG_BY_COMPONENT = {
    "enemy_hp_loss": ("易伤", "虚弱", "力量"),
    "player_block": ("敏捷", "脆弱"),
    "focus_block_gain": ("敏捷", "脆弱"),
}


def _energy_short(meta: Record) -> bool:
    """先打的牌花掉能量后，剩余能量不够打目标牌。"""
    spec = meta["full_spec"]
    if (
        meta["kind"] != "card_card"
        or spec["mode"] != "play"
        or not meta["component"].startswith("focus_playable")
    ):
        return False
    hand = meta["public_counterfactual_initials"]["AB"]["hand"]
    pre = [h["cost"] for h in hand if h.get("role") == "前置"]
    tgt = [h["cost"] for h in hand if h.get("role") == "目标"]
    energy = meta["public_counterfactual_initials"]["0"].get("energy", 3)
    if not pre or not tgt or any(type(c) is not int or c < 0 for c in pre + tgt):
        return False
    return energy - sum(pre) < tgt[0] <= energy


def _reason(
    meta: Record,
    f_entity: str,
    f_kind: str,
    f_name: str,
    o_name: str,
    change: int,
    inter: int,
    unit: str,
) -> str:
    """一句话说明为什么放在一起结果不同；只在原因可由能量或规则文字直接说明时给出，否则返回空串。"""
    if inter == 0:
        if change == 0:
            return ""
        return f"差别全部来自{f_name}自己的效果，它不改变{o_name}的结算。"
    if inter < 0 and _energy_short(meta):
        return f"因为先打{f_name}花掉了能量，剩下的能量不够再打{o_name}。"
    desc = _desc(f_entity, f_kind)
    if not desc:
        return ""
    head, _, rest = meta["component"].partition(":")
    strong = STRONG_BY_COMPONENT.get(head, ())
    if head in ("focus_player_power", "player_power", "enemy_power") and rest:
        strong = (power_name(rest),)
    persistent = f_kind in ("relic", "status") or (
        f_kind == "card"
        and _db("cards").get(f_entity.partition("+")[0], {}).get("type") == "Power"
    )
    keyed = any(k in desc for k in COMPONENT_KEYS.get(head, ()))
    if any(k in desc for k in strong) or (
        keyed and (persistent or TRIGGER_WORDS.search(desc))
    ):
        return f"因为{f_name}“{desc.rstrip('。')}”，{o_name}的结果因此{'多' if inter > 0 else '少'}了{abs(inter)}{unit}。"
    return ""


def _diff(change: int, counter: str, unit: str, base: int) -> str:
    if change == 0:
        return f"和{counter}时一样（也是{base}{unit}），没有区别"
    return (
        f"{counter}时是{base}{unit}，{'多' if change > 0 else '少'}{abs(change)}{unit}"
    )


def _json_instruction(keys: list[str], rng: random.Random) -> str:
    k = "、".join(keys)
    return rng.choice(
        (
            f"只输出JSON，键为：{k}。",
            f"用JSON回答，只包含{k}这几个键。",
            f"请只给一个JSON对象，字段为{k}。",
        )
    )


FACTOR_KIND = {
    "card_card": "card",
    "card_relic": "relic",
    "card_status": "status",
    "relic_relic": "relic",
}
EFFECTS = {
    "enemy_hp_loss": ("{t}多打出伤害", "{t}少打出伤害"),
    "player_block": ("{t}多给格挡", "{t}少给格挡"),
    "focus_block_gain": ("{t}多给格挡", "{t}少给格挡"),
    "player_energy": ("{t}结算后多剩能量", "{t}结算后少剩能量"),
    "hand_count": ("{t}结算后手牌更多", "{t}结算后手牌更少"),
    "discard_count": ("{t}结算后弃牌堆的牌更多", "{t}结算后弃牌堆的牌更少"),
    "exhaust_count": ("{t}多消耗牌", "{t}少消耗牌"),
    "hand_cost_total": ("{t}结算后手牌费用更高", "{t}结算后手牌费用更低"),
    "focus_playable": ("{t}能打出的张数更多", "{t}能打出的张数更少"),
    "focus_player_power": ("{t}多给{p}", "{t}少给{p}"),
    "player_power": ("{t}多给你{p}", "{t}少给你{p}"),
    "enemy_power": ("{t}给敌人多叠{p}", "{t}给敌人少叠{p}"),
    "orb_count": ("{t}多生成{o}充能球", "{t}少生成{o}充能球"),
    "player_hp_loss": ("{t}之后你掉的血更多", "{t}之后你掉的血更少"),
    "focus_known_drawn": ("{t}抽上来留在手里的牌更多", "{t}抽上来留在手里的牌更少"),
    "card_count": ("{t}之后{c}更多", "{t}之后{c}更少"),
}


def effect_phrase(component: str, target: str, inter: int, ab: int) -> str | None:
    head, _, rest = component.partition(":")
    if head not in EFFECTS or inter == 0:
        return None
    if head == "focus_playable" and inter < 0 and ab == 0:
        return f"{target}打不出来"
    text = EFFECTS[head][0 if inter > 0 else 1]
    return text.format(
        t=target,
        p=power_name(rest) if rest else "",
        o=ORB_ZH.get(rest, rest),
        c=card_name(rest.split(":")[0], {}) if rest else "",
    )


ASK_CHANGE = (
    "比{c}时多还是少，差多少？",
    "和{c}时相比差多少？",
    "比{c}时多多少（少了记负数）？",
)


def render(row: Record, layer: int, split: str) -> tuple[Record | None, str]:
    """返回（新行，失败原因）。新行保留原 id／answer／metadata，只替换 messages 与 response。"""
    meta = row["metadata"]
    spec = meta["full_spec"]
    if (
        spec.get("trigger") in DROP_TRIGGERS
        or "background_relics" in spec
        or "post_start_objects" in spec
    ):
        return (
            None,
            f"夹具含弃牌覆盖／背景遗物等无法自然交代的设定（{spec.get('trigger')}）",
        )
    rng = _rng(row["id"])
    names = meta.get("card_display_names", {})
    c0, cf, co, ab = _cells(meta)
    answer = row["answer"]
    is_json = meta.get("response_format") == "json" or split == "exam"
    mc = meta.get("mc_kind") if layer == 4 else None
    vary = meta.get("option_spec_field") if mc == "entity" else None
    scene_out = _scene(meta, rng, vary=vary)
    if scene_out is None:
        return None, f"出牌方式无法自然交代（{spec.get('mode')}/{spec.get('trigger')}）"
    scene, counter, target, required = scene_out
    q = quantity(meta["component"], target, rng)
    if q is None:
        return None, f"被问的量没有自然说法（{meta['component']}）"
    ask, conclusion, unit = q
    _, fkey, okey = FACTOR[meta["kind"]]
    factor_entity = spec[{"A": "a", "B": "b"}[fkey]]
    other_entity = spec[{"A": "a", "B": "b"}[okey]]

    def label(entity: str, kind_side: str) -> str:
        if meta["kind"] in ("card_relic", "relic_relic") and (
            kind_side == "b" or meta["kind"] == "relic_relic"
        ):
            return relic_name(entity) if entity in _db("relics") else entity
        if meta["kind"] == "card_status" and kind_side == "b":
            return entity
        return card_name(entity, names)

    f_name = label(factor_entity, {"A": "a", "B": "b"}[fkey])
    o_name = label(other_entity, {"A": "a", "B": "b"}[okey])
    f_name, o_name = _pair_names(f_name, o_name)
    inter = ab - cf - co + c0
    change = ab - co
    if mc != "numeric" and (answer.get("结果") != ab or answer.get("变化") != change):
        return None, "四格与原答案不一致"
    keys = list(answer)
    no_diff_no_reason = False
    if mc is None:
        reason = _reason(
            meta,
            factor_entity,
            FACTOR_KIND[meta["kind"]],
            f_name,
            o_name,
            change,
            inter,
            unit,
        )
        no_diff_no_reason = change == 0 and not reason
        question = f"{scene}。{ask}？" + rng.choice(ASK_CHANGE).format(c=counter)
        if is_json:
            question += "\n" + _json_instruction(keys, rng)
            response = json.dumps(answer, ensure_ascii=False)
        else:
            result = conclusion.format(v=ab)
            response = f"{result}；{_diff(change, counter, unit, co)}。" + reason
    elif mc == "entity":
        if change == 0:
            # 题面问“更多／更少”，前置牌自身作用正好抵消、总数不变：会教乱，剔除。
            return None, "问方向但总数与对照相同"
        opts = meta["options"]
        choices = []
        for o in opts:
            choices.append(f"{o['label']}：{label(o['entity'], vary or 'a')}")
        correct = next(o for o in opts if o["correct"])
        if correct["label"] != answer.get("选项"):
            return None, "选项与原答案不一致"
        effect = effect_phrase(meta["component"], target, inter, ab)
        if effect is None:
            return None, f"被问的量没有自然说法（{meta['component']}）"
        ask_entity = {
            "card_card": "下面哪张牌先打出去"
            if spec["mode"] == "play"
            else "手里多了下面哪张牌",
            "card_relic": "持有下面哪件遗物",
            "card_status": "带着下面哪种状态",
            "relic_relic": f"和{relic_name(spec['b'])}一起再持有下面哪件遗物"
            if meta["kind"] == "relic_relic"
            else "",
        }[meta["kind"]]
        question = (
            f"{scene}。{ask_entity}，会让{effect}？\n" + "；".join(choices) + "。"
        )
        question += "\n" + rng.choice(
            (
                "选出后说明这时的结果，以及比没有它时差多少。",
                "选好后给出这时的数值和与没有它时的差。",
            )
        )
        if is_json:
            question += "\n" + _json_instruction(keys, rng)
            response = json.dumps(answer, ensure_ascii=False)
        else:
            name = label(correct["entity"], vary or "a")
            counter_c = (
                counter
                if vary is None
                else (f"没有{name}" if meta["kind"] != "card_card" else f"不打{name}")
            )
            other = label(other_entity, okey.lower())
            n1, n2 = _pair_names(name, other)
            kind_side = (
                "card"
                if meta["kind"] == "card_card"
                else ("status" if meta["kind"] == "card_status" else "relic")
            )
            with_f, without_f = ab - cf, co - c0
            contribution = (
                ""
                if meta["component"].startswith("focus_")
                else f"有{name}时，{target}使{noun(meta['component'], target)}变化{_signed(with_f)}{unit}；没有它时是{_signed(without_f)}{unit}。"
            )
            result_text = conclusion.format(v=ab).removeprefix("最后")
            response = (
                f"选{correct['label']}，{name}。{contribution}最后{result_text}，{_diff(change, counter_c, unit, co)}。"
                + _reason(
                    meta, correct["entity"], kind_side, n1, n2, change, inter, unit
                )
                + f"其余三项不会改变{target}的这个结果。"
            )
        required += [label(o["entity"], vary or "a") for o in opts]
    else:
        return None, "交互量问法已去掉（原题没有可辨识的实体选项）"
    missing = [t for t in required if t not in question]
    if missing:
        return None, f"题面缺少关键条件：{missing[:3]}"
    new = dict(row)
    new["question"] = question
    new["response_answer"] = response if not is_json else answer
    new["answer_text"] = response
    new["messages"] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
        {"role": "assistant", "content": response},
    ]
    new_meta = dict(meta)
    new_meta["render"] = "merged_v3-natural-v2"
    new_meta["no_diff_no_reason"] = no_diff_no_reason
    new["metadata"] = new_meta
    return new, ""


NO_DIFF_SHARE = 0.05
SOURCES = {
    (1, "train"): "full_combo/train_selected/pairs_train.jsonl",
    (4, "train"): "full_combo/train_selected/identify_train.jsonl",
    (1, "exam"): "full_combo/pairs_exam.jsonl",
    (4, "exam"): "full_combo/identify_exam.jsonl",
}


@cache
def rendered(layer: int, split: str) -> tuple[tuple[Record, ...], Record]:
    """渲染整层；同题面不同答案的组全部剔除。返回（行，统计）。"""
    rows, reasons = [], Counter()
    for raw in read_jsonl(DATA / SOURCES[(layer, split)]):
        new, why = render(raw, layer, split)
        if new is None:
            reasons[why.split("（")[0].split("：")[0]] += 1
        else:
            rows.append(new)
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in rows:
        groups[r["question"]].append(r)
    kept = []
    for group in groups.values():
        answers = {
            json.dumps(r["answer"], sort_keys=True, ensure_ascii=False) for r in group
        }
        if len(answers) > 1:
            reasons["同一题面对应不同答案（信息不足）"] += len(group)
            continue
        kept.append(group[0])
        if len(group) > 1:
            reasons["渲染后题面重复（保留一条）"] += len(group) - 1
    order = {r["id"]: i for i, r in enumerate(rows)}
    kept.sort(key=lambda r: order[r["id"]])
    # 第1层“没有区别”且写不出原因的题最多保留该层的5%。
    flagged = [r for r in kept if r["metadata"].get("no_diff_no_reason")]
    limit = int((len(kept) - len(flagged)) * NO_DIFF_SHARE / (1 - NO_DIFF_SHARE))
    if len(flagged) > limit:
        keep_ids = {
            r["id"]
            for r in sorted(
                flagged, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest()
            )[:limit]
        }
        drop_ids = {r["id"] for r in flagged} - keep_ids
        reasons["“没有区别”且无原因说明（超过5%部分）"] += len(drop_ids)
        kept = [r for r in kept if r["id"] not in drop_ids]
    return tuple(kept), {
        "source": SOURCES[(layer, split)],
        "kept": len(kept),
        "dropped": dict(reasons),
    }
