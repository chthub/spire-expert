"""真标准题的名称与日志叙述：一切专有名词按 id 从 gamedb/v0.111.0/terms.json 取官方中文名，并登记用到的名词。

日志叙述把引擎战斗日志（``Game.since`` 的行）逐行写成中文；数字全部取自日志字段。
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

from datagen.knowledge.terminology import ENGINE_MONSTER_KEYS, move_key

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
TERMS = ROOT / "gamedb/v0.111.0/terms.json"
PILE_ZH = {
    "hand": "手牌",
    "discard": "弃牌堆",
    "discard_pile": "弃牌堆",
    "draw": "抽牌堆",
    "draw_pile": "抽牌堆",
    "exhaust": "消耗牌堆",
    "exhaust_pile": "消耗牌堆",
}
PLAYERS = {"IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER"}


@cache
def _cards() -> dict[str, Record]:
    rows = json.loads((ROOT / "gamedb/v0.111.0/cards.json").read_text())
    return {r["id"]: r for r in rows}


def card_text(tid: str) -> str:
    """牌面原文（官方中文描述，未升级或升级后），换行并成一句。"""
    up = tid.endswith("+")
    row = _cards()[tid.rstrip("+")]
    txt = row["desc"]["zhs"]["upgraded" if up else "base"]
    parts = [x.strip().rstrip("。，") for x in (txt or "").splitlines() if x.strip()]
    body = "，".join(p.replace("。", "，") for p in parts)
    kws = list(row.get("keywords_zhs") or [])
    if up:  # 升级增删的关键词
        upg = row.get("upgrade") or {}
        for key, kw in (("add_innate", "固有"), ("add_retain", "保留")):
            if key in upg and kw not in kws:
                kws.append(kw)
        for key, kw in (("remove_exhaust", "消耗"), ("remove_ethereal", "虚无")):
            if key in upg and kw in kws:
                kws.remove(kw)
    pre = [k for k in kws if k in ("不能被打出", "固有", "虚无", "保留", "奇巧")]
    post = [k for k in kws if k not in pre]
    out = "，".join(x for x in [*pre, body, *post] if x)
    if not out:
        raise KeyError(f"{tid} 没有中文牌面")
    return out


def card_x_cost(tid: str) -> bool:
    row = _cards().get(tid.rstrip("+"))
    return bool(row and row.get("x_cost"))


@cache
def _relics() -> dict[str, Record]:
    rows = json.loads((ROOT / "gamedb/v0.111.0/relics.json").read_text())
    return {r["id"]: r for r in rows}


def relic_text(tid: str) -> str:
    d = _relics()[tid]["desc"]
    txt = d["zhs"] if isinstance(d["zhs"], str) else d["zhs"]["base"]
    return txt.strip().rstrip("。").replace("。", "，")


@cache
def _move_zhs() -> frozenset[str]:
    return frozenset(
        r["zhs"]
        for (cat, _), r in _table().items()
        if cat == "monster_move" and r.get("zhs")
    )


@cache
def _table() -> dict[tuple[str, str], Record]:
    rows = json.loads(TERMS.read_text())["terms"]
    return {(r["category"], r["id"]): r for r in rows}


def lookup(category: str, tid: str) -> Record:
    row = _table().get((category, tid))
    if row is None or not row.get("zhs"):
        raise KeyError(f"术语表没有 {category}:{tid} 的官方中文名")
    return row


def snake(engine_name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", engine_name).upper()


class Names:
    """取名并登记：每道题一个实例，``used`` 收集题面与解析里出现的全部专有名词。"""

    def __init__(self) -> None:
        self.used: dict[str, Record] = {}
        # 游戏没有官方中文名的招式：题面与过程用“意图与效果”指称，键为 (怪物id, 招式id)。
        self.move_desc: dict[tuple[str, str], str] = {}
        # 日志里没有伤害来源的行（中毒、状态牌、能力）：本题已知的来源说明，如“中毒”。
        self.nodealer: str = ""

    def _get(self, category: str, tid: str) -> str:
        row = lookup(category, tid)
        self.used[f"{category}:{tid}"] = {
            "zhs": row["zhs"],
            "eng": row["eng"],
            "category": category,
            "id": tid,
            "source": row["source"],
        }
        if category == "monster_move":
            self.used[f"{category}:{tid}"]["bestiary_visible"] = row.get(
                "bestiary_visible"
            )
        return row["zhs"]

    def card(self, tid: str) -> str:
        t = tid.rstrip("+")
        for suf in ("_STATUS", "_CARD"):
            t = t.removesuffix(suf)
        return self._get("card", t)

    def text(self, tid: str) -> str:
        """「牌名」（牌面原文）。"""
        return f"{self.card(tid)}（{card_text(tid)}）"

    def text_n(self, tid: str, k: int) -> str:
        """k 张同名牌：多于1张时写“每张：牌面”，避免把单张效果读成合计。"""
        if k > 1:
            return f"{self.card(tid)}（每张：{card_text(tid)}）"
        return self.text(tid)

    def text_relic(self, tid: str) -> str:
        """「遗物名」（遗物原文）。"""
        return f"{self.relic(tid)}（{relic_text(tid)}）"

    def power(self, tid: str) -> str:
        return self._get("power", tid)

    def relic(self, tid: str) -> str:
        return self._get("relic", tid)

    def potion(self, tid: str) -> str:
        return self._get("potion", tid)

    def char(self, tid: str) -> str:
        return self._get("character", tid.upper())

    def enc(self, tid: str) -> str:
        return self._get("encounter", tid)

    def mon(self, tid: str) -> str:
        if tid == "TEST_SUBJECT":  # 数据库怪物名带计数占位符，用遭遇名
            return self.enc("TEST_SUBJECT_BOSS")
        return self._get("monster", tid)

    def mon_engine(self, kind: str) -> str:
        s = snake(kind)
        base = self.mon(ENGINE_MONSTER_KEYS.get(s, s))
        side = {"FRONT": "（左）", "MIDDLE": "（中）", "BACK": "（右）"}
        if s.startswith("DECIMILLIPEDE_SEGMENT_"):
            return base + side[s.rsplit("_", 1)[1]]
        return base

    def move(self, mon: str, move: str) -> str:
        return self._get("monster_move", f"{mon}.{move}")

    def move_engine(self, kind: str, move_id: str) -> str | None:
        """引擎招式 → 官方招式名；游戏没有该招式标题时返回 None。"""
        s = snake(kind)
        key = move_key(ENGINE_MONSTER_KEYS.get(s, s), move_id)
        try:
            return self._get("monster_move", key)
        except KeyError:
            return None

    def kw(self, tid: str) -> str:
        return self._get("keyword", tid)

    def orb(self, tid: str) -> str:
        return self._get("orb", tid)

    def event(self, tid: str) -> str:
        return self._get("event", tid)

    def opt(self, tid: str) -> str:
        return self._get("event_option", tid)

    def intent(self, tid: str) -> str:
        return self._get("intent", tid)

    def affliction(self, tid: str) -> str:
        return self._get("affliction", tid)

    # ---------- 日志叙述 ----------
    def who(self, c: Record | None) -> str:
        if c is None:
            return "（无来源）"
        if c.get("kind") == "player" or c.get("id") in PLAYERS:
            return "你"
        return self.mon_engine(str(c["id"]))

    def line(self, r: Record) -> str | None:
        k = r.get("kind")
        if k == "card_play_started":
            return f"打出「{self.card(r['card'])}」"
        if k == "card_play_finished":
            return f"「{self.card(r['card'])}」结算完毕"
        if k == "card_generated":
            return f"生成1张「{self.card(r['card'])}」，进入{PILE_ZH.get(r['pile'], r['pile'])}"
        if k == "card_drawn":
            return f"抽到「{self.card(r['card'])}」"
        if k == "card_exhausted":
            return f"「{self.card(r['card'])}」进入消耗牌堆"
        if k == "card_discarded":
            return f"「{self.card(r['card'])}」进入弃牌堆"
        if k == "monster_move":
            m = r["monster"]["id"]
            who = self.mon_engine(m)
            name = self.move_engine(m, r["move_id"])
            if name is not None:
                return f"{who}使用招式「{name}」"
            desc = self.move_desc.get((snake(m), r["move_id"]))
            if desc is not None:
                return f"{who}{desc}"
            if r["move_id"] in ("STUN", "STUNNED"):
                return f"{who}被{self.intent('STUN')}，这个回合不行动"
            return f"{who}行动"
        if k == "damage":
            total = r["unblocked"] + r["blocked"]
            src = self.who(r.get("dealer")) if r.get("dealer") else None
            recv = self.who(r["receiver"])
            if src == "你" and recv == "你":
                src = None
            if src is not None and src == recv and r["hp_after"] == 0:
                return f"{recv}生命归零，死亡"
            lost = r["hp_before"] - r["hp_after"]
            if recv == "你":  # 玩家生命只写掉了多少，不写绝对值
                hp = f"你掉{lost}点生命" if lost else "你没有掉血"
            else:
                hp = f"生命{r['hp_before']}→{r['hp_after']}"
            head = (
                f"{src}对{recv}造成{total}点伤害"
                if src
                else f"{recv}受到{total}点{self.nodealer}伤害"
            )
            if r["blocked"] and not r["unblocked"]:
                return f"{head}，全部被格挡挡掉"
            tail = f"（格挡挡掉{r['blocked']}点）" if r["blocked"] else ""
            return f"{head}{tail}，{hp}"
        if k == "block":
            return f"{self.who(r['receiver'])}获得{r['amount']}点格挡"
        if k == "power":
            amt = r["amount"]
            unit = "点" if r["power"] in ("STRENGTH", "DEXTERITY", "FOCUS") else "层"
            verb = "获得" if amt >= 0 else "失去"
            name = self.power(r["power"])
            tag = "能力" if name in _move_zhs() else ""
            return f"{self.who(r['receiver'])}{verb}{abs(amt)}{unit}{tag}「{name}」"
        if k == "power_flash":
            return f"{self.who(r['creature'])}的能力「{self.power(r['power'])}」触发"
        if k == "potion_used":
            return f"使用{self.potion(snake(str(r['potion'])) if not str(r['potion']).isupper() else str(r['potion']))}"
        if k == "orb_channeled":
            return f"生成1个{self.orb(r['orb'].upper() + '_ORB')}充能球"
        if k == "orb_evoked":
            return f"激发{self.orb(r['orb'].upper() + '_ORB')}充能球"
        return None
