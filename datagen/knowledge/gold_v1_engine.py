"""真标准题（gold v1）的原生对局驱动：``build_scenario_state`` 建局后装进 ``RunManager``，只走合法动作，
并打开引擎自带的战斗日志（``set_record_combat_log``，游戏日志面板的移植），逐步读出每一步的结算记录。

不经 ``state_to_dict→state_from_dict`` 重建（见 log/状态重建失真审计.md）；``state_to_dict`` 只用来读当前状态。
评测保留种子 0—19 不用于建局。
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import sts2_rs

ENGINE: Any = sts2_rs
VERSION = "v0.111.0"
Record = dict[str, Any]
PILES = ("hand", "draw_pile", "discard_pile", "exhaust_pile")


class GoldError(RuntimeError):
    """局面达不到或动作不合法：这道题不能出。"""


def _reg(card: str) -> str:
    up = card.endswith("+")
    c = card.rstrip("+")
    names = set(ENGINE.list_registry_names("card"))
    if c not in names:
        for suf in ("_CARD", "_STATUS"):
            if c + suf in names:
                c += suf
                break
    return f"{c}+1" if up else c


def cid(wire_id: str) -> str:
    for suf in ("_CARD", "_STATUS"):
        if wire_id.endswith(suf):
            return wire_id[: -len(suf)]
    return wire_id


def powers(owner: Record) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in owner.get("powers", []):
        out[p["name"]] = out.get(p["name"], 0) + p["amount"]
    return out


class Game:
    """一场原生战斗（RunManager 内），带逐步战斗日志。"""

    def __init__(
        self,
        encounter: str,
        *,
        character: str,
        deck: Iterable[str],
        asc: int = 0,
        seed: int = 1001,
        relics: Iterable[str] = (),
        potions: Iterable[str] = (),
        hp: int = 80,
        max_hp: int | None = None,
        room: str = "boss",
    ) -> None:
        if seed < 20:
            raise GoldError("评测保留种子0—19不得用于建局")
        self.params: Record = {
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
        }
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
        )
        self.rm = ENGINE.RunManager(
            seed=seed,
            character=character,
            ascension_level=asc,
            game_version=VERSION,
            neow_start=False,
        )
        self.rm.debug_enter_combat(cs, room)
        self.rm.set_record_combat_log(True)
        if self.w["game_version"] != VERSION:
            raise GoldError("版本不是 v0.111.0")
        self.actions: list[Record] = []
        self.extra: Record = {}

    @classmethod
    def from_run(cls, rm: Any, params: Record) -> Game:
        """接管一局正常进行中的 RunManager（已在战斗中），打开战斗日志。"""
        g = object.__new__(cls)
        g.rm = rm
        g.params = params
        g.actions = []
        g.extra = {}
        rm.set_record_combat_log(True)
        return g

    def clone(self) -> Game:
        """同一局面的独立副本（RunManager.clone），用于比较不同打法；不改动原局面。"""
        g = object.__new__(Game)
        g.rm = self.rm.clone()
        g.params = dict(self.params)
        g.actions = list(self.actions)
        g.extra = dict(self.extra)
        g.rm.set_record_combat_log(True)
        return g

    # ---------- 观测 ----------
    @property
    def w(self) -> Record:
        cs = self.rm.combat_state()
        if cs is None:
            raise GoldError("已不在战斗中")
        return ENGINE.state_to_dict(cs)

    @property
    def over(self) -> bool:
        cs = self.rm.combat_state()
        return cs is None or self.w["phase"] in ("Victory", "Defeat")

    def outcome(self) -> str:
        cs = self.rm.combat_state()
        if cs is None:
            return "Victory" if self.rm.player_won() else "Defeat"
        return self.w["phase"]

    def log(self) -> list[Record]:
        return list(self.rm.combat_log())

    def mark(self) -> int:
        return len(self.rm.combat_log())

    def since(self, mark: int) -> list[Record]:
        return self.log()[mark:]

    def hand(self) -> list[str]:
        return [cid(c["id"]) for c in self.w["deck"]["hand"]]

    def pile(self, p: str) -> list[str]:
        return [cid(c["id"]) for c in self.w["deck"][p]]

    def piles(self) -> dict[str, list[str]]:
        w = self.w
        return {p: [cid(c["id"]) for c in w["deck"][p]] for p in PILES}

    def hand_ids(self) -> list[int]:
        return [int(c["stable_idx"]) for c in self.w["deck"]["hand"]]

    def locate(self, ids: Iterable[int]) -> dict[str, int]:
        """这些牌实例（stable_idx）现在各在哪个牌堆，按牌堆计数。"""
        want = set(ids)
        out: dict[str, int] = {}
        w = self.w
        for p in PILES:
            k = sum(1 for c in w["deck"][p] if int(c["stable_idx"]) in want)
            if k:
                out[p] = k
        return out

    def player(self) -> Record:
        p = self.w["player"]
        return {
            "hp": p["hp"],
            "block": p["block"],
            "energy": p["energy"],
            "powers": powers(p),
        }

    def mons(self) -> list[Record]:
        return [
            {
                "uid": m["uid"],
                "kind": m["kind"],
                "hp": m["hp"],
                "max_hp": m["max_hp"],
                "block": m["block"],
                "powers": powers(m),
                "move": m.get("move_state"),
                "dead": bool(m.get("is_dead")) or m["hp"] <= 0,
                "intents": [
                    {
                        k: i.get(k)
                        for k in ("kind", "amount", "times", "effective_amount")
                    }
                    for i in m.get("intents", [])
                ],
            }
            for m in self.w["encounter"]
        ]

    def mon(self, kind: str | int = 0, nth: int = 0) -> Record:
        ms = self.mons()
        if isinstance(kind, int):
            return ms[kind]
        hits = [m for m in ms if m["kind"] == kind]
        if len(hits) <= nth:
            raise GoldError(f"没有第{nth}个{kind}")
        return hits[nth]

    def mon_index(self, kind: str | int, nth: int = 0) -> int:
        if isinstance(kind, int):
            return kind
        uid = self.mon(kind, nth)["uid"]
        return [m["uid"] for m in self.mons()].index(uid)

    def round(self) -> int:
        return int(self.w["round"])

    # ---------- 动作 ----------
    def legal(self) -> list[Record]:
        return list(self.rm.available_actions())

    def _take(self, a: Record, label: str) -> list[Record]:
        m = self.mark()
        self.rm.take_action(a)
        self.actions.append({"label": label, "action": a})
        return self.since(m)

    def playable(self, card: str, target: str | int | None = None) -> bool:
        try:
            self._find_play(card, target)
        except GoldError:
            return False
        return True

    def _find_play(self, card: str, target: str | int | None) -> Record:
        c = card.rstrip("+")
        up = card.endswith("+")
        hand = self.w["deck"]["hand"]
        idxs = [
            i
            for i, x in enumerate(hand)
            if cid(x["id"]) == c and (not up or x.get("upgraded"))
        ]
        legal = [
            a
            for a in self.legal()
            if a.get("action") == "play_card" and a.get("hand_idx") in idxs
        ]
        if target is not None:
            ti = self.mon_index(target)
            legal = [a for a in legal if a.get("target_index") == ti]
        if not legal:
            raise GoldError(
                f"{card}不可打出；手牌={self.hand()} 能量={self.w['player']['energy']}"
            )
        return legal[0]

    def play(self, card: str, target: str | int | None = None) -> list[Record]:
        a = self._find_play(card, target)
        return self._take(a, f"play {card}")

    def end_turn(self) -> list[Record]:
        legal = [a for a in self.legal() if a.get("action") == "end_turn"]
        if not legal:
            raise GoldError(f"不能结束回合：{self.legal()[:3]}")
        return self._take(legal[0], "end_turn")

    def take(self, a: Record, label: str) -> list[Record]:
        return self._take(a, label)


def kinds(rows: list[Record], kind: str) -> list[Record]:
    return [r for r in rows if r.get("kind") == kind]
