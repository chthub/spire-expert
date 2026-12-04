"""merged_v6_1 的原生对局驱动：``build_scenario_state`` 建局（可传遭遇楼层，让遭遇生成的随机设定照常掷骰）→
装进 ``RunManager``（``debug_enter_combat``）→ 打开引擎战斗日志 → 只走合法动作。

在 ``gold_v1_engine.Game`` 之上加：遭遇楼层、选择（``combat_resolve_choice``）、玩家视角的局面描述
（敌人名、生命、显示的能力与层数、当前意图；你的能量、生命、格挡、能力、手牌、牌堆张数）、逐步日志叙述。
名称一律按 id 从术语表取（``gold_v1_names.Names``）。评测保留种子 0—19 不用。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from functools import cache
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.gold_v1_engine import ENGINE, VERSION, Game, GoldError, _reg  # pyright: ignore[reportPrivateUsage]
from datagen.knowledge.gold_v1_names import ROOT, Names, snake
from datagen.knowledge.gold_v1_names import card_text as _card_text
from datagen.knowledge.gold_v1_names import relic_text as _relic_text

DUP_PUNCT = re.compile(r"，[,，]|,，|。。|[,，]。|。[,，]|；[;；]|;；|：[:：]|:：|、、")


def tidy_punct(s: str) -> str:
    """牌面原文多行拼接时，原文行尾的逗号与拼接用的逗号会叠成“,，”：重复标点只留原文那一个（半角逗号是游戏原文，保留）。"""
    s = re.sub(r"([,，])[,，]+", r"\1", s)
    s = re.sub(r"([;；])[;；]+", r"\1", s)
    s = re.sub(r"[,，]*。+[,，]*", "。", s)
    s = re.sub(r"、{2,}", "、", s)
    return s


def card_text(tid: str) -> str:
    return tidy_punct(_card_text(tid))


def relic_text(tid: str) -> str:
    return tidy_punct(_relic_text(tid))

Record = dict[str, Any]
CHARS = {"Ironclad": "IRONCLAD", "Silent": "SILENT", "Defect": "DEFECT", "Regent": "REGENT", "Necrobinder": "NECROBINDER"}
NO_POWER_TEXT = {"MINION"}  # 显示但不影响本题的能力也照写；这里只放不显示的内部能力


@cache
def room_of(encounter: str) -> str:
    for r in json.loads((ROOT / f"gamedb/{VERSION}/encounters.json").read_text()):
        if r["id"] == encounter:
            return {"Boss": "boss", "Elite": "elite"}.get(r["zhs"]["room_type"], "monster")
    raise KeyError(encounter)


class Battle(Game):
    """``Game`` 加遭遇楼层与选择；``floor`` 给定时遭遇生成的随机设定按整局路径掷骰。"""

    def __init__(  # pyright: ignore[reportMissingSuperCall]  # 建局方式不同（可传遭遇楼层），属性与 Game 一致
        self,
        encounter: str,
        *,
        character: str,
        deck: Iterable[str],
        asc: int = 0,
        seed: int = 6101,
        relics: Iterable[str] = (),
        potions: Iterable[str] = (),
        hp: int = 80,
        max_hp: int | None = None,
        floor: int | None = None,
    ) -> None:
        if seed < 20:
            raise GoldError("评测保留种子0—19不得用于建局")
        room = room_of(encounter)
        self.params = {
            "encounter": encounter,
            "character": character,
            "deck": list(deck),
            "asc": asc,
            "seed": seed,
            "relics": list(relics),
            "potions": list(potions),
            "hp": hp,
            "max_hp": max_hp or hp,
            "room": room,
            "floor": floor,
        }
        kw: Record = {}
        if floor is not None:
            kw["encounter_floor"] = floor
        cs = ENGINE.build_scenario_state(
            seed=seed,
            character=character,
            deck=[_reg(c) for c in self.params["deck"]],
            hp=hp,
            max_hp=max_hp or hp,
            relics=list(relics),
            encounter=encounter,
            ascension=asc,
            potions=list(potions),
            game_version=VERSION,
            **kw,
        )
        self.rm = ENGINE.RunManager(seed=seed, character=character, ascension_level=asc, game_version=VERSION, neow_start=False)
        self.rm.debug_enter_combat(cs, room)
        self.rm.set_record_combat_log(True)
        if self.w["game_version"] != VERSION:
            raise GoldError("版本不是 v0.111.0")
        self.actions = []
        self.extra = {}

    def pending(self) -> Record | None:
        cs = self.rm.combat_state()
        return cs.pending_choice() if cs is not None else None

    def choose(self, card: str) -> list[Record]:
        pc = self.pending()
        if not pc:
            raise GoldError("没有待选项")
        ids = [Battle_cid(c["id"]) for c in pc.get("cards", [])]
        if card not in ids:
            raise GoldError(f"选项里没有{card}：{ids}")
        opt = ids.index(card)
        legal = [a for a in self.legal() if a.get("action") == "combat_resolve_choice" and a.get("option") == opt]
        if not legal:
            raise GoldError(f"不能选{card}")
        return self._take(legal[0], f"choose {card}")

    def potion(self, slot: int = 0, target: int | None = None) -> list[Record]:
        legal = [a for a in self.legal() if a.get("action") == "drink_potion" and a.get("potion_slot") == slot]
        if target is not None and any(a.get("target_index") == target for a in legal):
            legal = [a for a in legal if a.get("target_index") == target]
        if not legal:
            raise GoldError("药水不可用")
        return self._take(legal[0], f"potion {slot}")


def Battle_cid(wire: str) -> str:
    for suf in ("_CARD", "_STATUS"):
        if wire.endswith(suf):
            return wire[: -len(suf)]
    return wire


# ---------------------------------------------------------------- 叙述


class Narr(Names):
    """日志逐行写成中文；补上 Names 没写的几类行。"""

    def line(self, r: Record) -> str | None:
        k = r.get("kind")
        if k == "damage" and r.get("receiver") and self.who(r["receiver"]) == "你" and not r.get("dealer"):
            lost = r["hp_before"] - r["hp_after"]
            total = r["unblocked"] + r["blocked"]
            tail = f"（格挡挡掉{r['blocked']}点）" if r["blocked"] else ""
            return f"你受到{total}点{self.nodealer}伤害{tail}，" + (f"掉{lost}点生命" if lost else "没有掉血")
        return super().line(r)

    def mon_name(self, kind: str) -> str:
        return self.mon_engine(kind)

    def pw(self, pid: str) -> str:
        return self.power(pid)


def intent_text(n: Narr, intents: list[Record]) -> str:
    parts = []
    for i in intents:
        k = i.get("kind")
        if k == "Attack" or k == "DeathBlow":
            amt = i.get("effective_amount") if i.get("effective_amount") is not None else i.get("amount")
            t = i.get("times")
            parts.append(f"攻击{amt}点" + (f"×{t}次" if t and t > 1 else ""))
        else:
            g = T.SIM_INTENT_TO_GAME.get(str(k), "UNKNOWN")
            parts.append(f"「{T.intent_title(g)}」")
    return "、".join(parts) if parts else "无"


def unit(pid: str) -> str:
    return "点" if pid in ("STRENGTH", "DEXTERITY", "FOCUS", "VIGOR") else "层"


def powers_text(n: Narr, pw: dict[str, int]) -> str:
    out = []
    for p, a in pw.items():
        try:
            name = n.power(p)
        except KeyError:
            continue
        out.append(f"「{name}」{a}{unit(p)}" if a != 1 or p in ("STRENGTH", "DEXTERITY", "FOCUS", "VIGOR") else f"「{name}」1层")
    return "、".join(out)


def enemy_text(n: Narr, g: Game, *, with_hp: bool = True) -> str:
    ms = [m for m in g.mons() if not m["dead"]]
    out = []
    for m in ms:
        name = n.mon_engine(m["kind"])
        bits = []
        if m["max_hp"] > 100000:
            bits.append("已被打倒，正处于即将爆发")
        elif with_hp:
            bits.append(f"生命{m['hp']}/{m['max_hp']}")
        if m["block"]:
            bits.append(f"格挡{m['block']}")
        pt = powers_text(n, {k: v for k, v in m["powers"].items() if k not in NO_POWER_TEXT})
        if pt:
            bits.append(f"身上有{pt}")
        bits.append(f"意图：{intent_text(n, m['intents'])}")
        out.append(f"{name}（{'，'.join(bits)}）")
    return "；".join(out)


def card_label(n: Narr, wire: Record) -> str:
    name = n.card(Battle_cid(wire["id"]))
    return name + ("+" if wire.get("upgraded") else "")


def cur_cost(x: Record) -> int | None:
    v = x.get("cost_override")
    return int(v) if v is not None else (int(x["base_cost"]) if x.get("base_cost") is not None else None)


def hand_text(n: Narr, g: Game) -> str:
    w = g.w
    confused = any(p.get("name") == "CONFUSED" for p in w["player"].get("powers", []))
    if confused:  # 混乱下每张牌的耗能是随机的：题面写出每张牌当前显示的耗能
        c = Counter(f"{card_label(n, x)}（当前耗能{cur_cost(x)}）" for x in w["deck"]["hand"])
    else:
        c = Counter(card_label(n, x) for x in w["deck"]["hand"])
    return "、".join(f"{k}×{v}" if v > 1 else k for k, v in sorted(c.items())) or "（空）"


def pile_text(n: Narr, g: Game, pile: str, *, contents: bool = True) -> str:
    cards = g.w["deck"][pile]
    if not cards:
        return "空"
    if not contents:
        return f"{len(cards)}张"
    c = Counter(card_label(n, x) for x in cards)
    return f"{len(cards)}张（" + "、".join(f"{k}×{v}" if v > 1 else k for k, v in sorted(c.items())) + "）"


def player_text(n: Narr, g: Game, *, hand: bool = True, piles: bool = True) -> str:
    p = g.player()
    w = g.w
    bits = [f"第{g.round()}回合", f"你有{p['energy']}点能量", f"生命{p['hp']}/{w['player']['max_hp']}"]
    if p["block"]:
        bits.append(f"格挡{p['block']}")
    pt = powers_text(n, p["powers"])
    if pt:
        bits.append(f"身上有{pt}")
    s = "，".join(bits)
    if hand:
        s += f"；手牌：{hand_text(n, g)}"
    if piles:
        s += f"；抽牌堆{pile_text(n, g, 'draw_pile')}，弃牌堆{pile_text(n, g, 'discard_pile')}"
        if w["deck"]["exhaust_pile"]:
            s += f"，消耗牌堆{pile_text(n, g, 'exhaust_pile')}"
    return s


def face(n: Narr, card: str) -> str:
    """「牌名」（牌面原文）；升级牌写成“牌名+”。"""
    name = n.card(card) + ("+" if card.endswith("+") else "")
    return f"{name}（{card_text(card)}）"


def relic_face(n: Narr, rid: str) -> str:
    return f"{n.relic(rid)}（{relic_text(rid)}）"


def char_name(n: Narr, character: str) -> str:
    return n.char(CHARS[character])


__all__ = [
    "Battle",
    "GoldError",
    "Narr",
    "card_text",
    "char_name",
    "enemy_text",
    "face",
    "hand_text",
    "intent_text",
    "pile_text",
    "player_text",
    "relic_face",
    "relic_text",
    "snake",
]
