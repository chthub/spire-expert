"""挑战题变体的穷举证明：在原生 CombatState 的副本上枚举全部合法出牌与结束回合（不用药水），
以完整状态哈希记忆化，求“在第 R 回合之内能否击杀”，能则给出一条出牌序列。

这是上帝视角的穷举（使用状态里真实的抽牌顺序），只用于证明“不能”与“最快第 N 回合”这类结论：
上帝视角都做不到的，玩家一定做不到；“能”的结论另用这条序列在多个种子上回放，确认不依赖洗牌运气。
"""

from __future__ import annotations

import copy
from typing import Any

import sts2_rs

_rs: Any = sts2_rs


def _card_name(card: dict[str, Any]) -> str:
    cid = str(card["id"]).removesuffix("_CARD").removesuffix("_STATUS")
    return cid + ("+" if card.get("upgraded") else "")


def win_line(
    cs: Any, max_round: int, node_limit: int = 6_000_000
) -> tuple[list[str] | None, int]:
    """返回（第 max_round 回合之内击杀的一条出牌序列——牌 id 与“END”，或 None, 展开节点数）。"""
    memo: set[int] = set()
    nodes = [0]

    def rec(state: Any) -> list[str] | None:
        over = bool(state.terminal_value()[0])
        d = _rs.state_to_dict(state)
        if over:
            return (
                []
                if d["player"]["hp"] > 0
                and all(m.get("is_dead") or m["hp"] <= 0 for m in d["encounter"])
                else None
            )
        if d["player"]["hp"] <= 0 or int(d["round"]) > max_round:
            return None
        h = state.ordered_hash()
        if h in memo:
            return None
        nodes[0] += 1
        if nodes[0] > node_limit:
            raise RuntimeError("穷举超过节点上限")
        hand = d.get("deck", {}).get("hand", [])
        seen: set[Any] = set()
        for action in state.legal_actions():
            kind = action["action"]
            if kind in ("drink_potion", "potion"):
                continue
            label = "END"
            if kind == "play":
                card = hand[action["card_index"]]
                key = (_card_name(card), action.get("target_index"))
                if key in seen:
                    continue
                seen.add(key)
                label = _card_name(card)
            elif kind != "end_turn":
                label = str(kind)
            child = copy.copy(state)
            child.apply_step(action)
            r = rec(child)
            if r is not None:
                return [label, *r]
        memo.add(h)
        return None

    return rec(copy.copy(cs)), nodes[0]


def replay(make: Any, line: list[str]) -> tuple[bool, int]:
    """按牌 id 序列在一局 Game 上回放（打击类指定第一个敌人）；返回（是否胜利, 结束时回合）。"""
    g = make()
    for c in line:
        if g.over:
            break
        if c == "END":
            g.end_turn()
            continue
        tgt = 0 if g.playable(c, 0) else None
        if not g.playable(c, tgt):
            return False, g.round()
        g.play(c, tgt)
    return (g.over and g.outcome() == "Victory"), g.round()
