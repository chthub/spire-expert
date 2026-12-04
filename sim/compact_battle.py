"""紧凑战略观察：只汇总真实执行过的、玩家可见的战斗记录。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BattleSummary:
    enemies: tuple[str, ...]
    turns: int | None
    hp_lost: int | None
    potions: tuple[str, ...]
    encounter: str | None = None
    potion_count: int | None = None


def summarize_battle(enemies: tuple[str, ...], terminal: dict[str, Any] | None, rows: list[dict[str, Any]] | None,
                     entry_hp: int | None = None) -> BattleSummary:
    """每次生命实际下降单独计入，治疗和格挡不抵消。缺失／截断的事件流不据此估计。"""
    turns = terminal.get("turn") if terminal else None
    exit_hp = terminal.get("player", {}).get("hp") if terminal else None
    loss = None
    potions = ()
    if rows is not None:
        damage = [row for row in rows if row.get("kind") == "damage" and row.get("receiver", {}).get("kind") == "player"]
        if all(type(r.get(k)) is int for r in damage for k in ("hp_before", "hp_after")):
            cursor = entry_hp
            loss = 0
            for row in damage:
                after = max(0, row["hp_after"])
                if cursor is not None and cursor > row["hp_before"]:
                    loss = None
                    break
                loss += max(0, row["hp_before"] - after)
                cursor = after
            if cursor is not None and exit_hp is not None and cursor > exit_hp:
                loss = None
            # 当前绑定的部分直接掉血效果跳过 damage 日志，可能被同一期间回血掩盖。
            if any(row.get("kind") == "power" and row.get("receiver", {}).get("kind") == "player"
                   and row.get("power", "").upper() in {"POISON", "CONSTRICT", "DOOM", "DEMISE"}
                   for row in rows):
                loss = None
        potions = tuple(row["potion"] for row in rows if row.get("kind") == "potion" and row.get("potion"))
    return BattleSummary(enemies, turns, loss, potions)


def battle_summary_fields(summary: BattleSummary, names: Any) -> list[str]:
    def named(kind: str, ids: tuple[str, ...]) -> str:
        counts = Counter(names.name(kind, key) for key in ids)
        return "、".join(f"{name}×{n}" if n > 1 else name for name, n in counts.items())

    fields = [named("monsters", summary.enemies)] if summary.enemies else []
    if not fields and summary.encounter:
        fields.append("遭遇：" + names.name("encounters", summary.encounter))
    for value, format_text in ((summary.turns, "{}回合"), (summary.hp_lost, "掉血{}")):
        if value is not None:
            fields.append(format_text.format(value))
    if summary.potions:
        fields.append("用药：" + named("potions", summary.potions))
    elif summary.potion_count is not None:
        fields.append(f"用药{summary.potion_count}瓶")
    return fields
