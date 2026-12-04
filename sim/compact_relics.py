"""紧凑战略页的遗物图标数值；只读取经核对会带入下一战的战斗计数。"""

from __future__ import annotations

from typing import Any

import sts2_rs

# 初值与周期；None 表示直接使用计数。其余计数可能在战斗快照写回后变更，不能从上一战补读。
_CARRIED: dict[str, tuple[int, int | None]] = {
    "HAPPY_FLOWER": (0, 3), "FAKE_HAPPY_FLOWER": (0, 5), "PEN_NIB": (0, 10),
    "NUNCHAKU": (0, 10), "PENDULUM": (0, 3), "POLLINOUS_CORE": (0, 4),
    "TUNING_FORK": (0, 10), "JOSS_PAPER": (0, None), "GALACTIC_DUST": (0, 10),
    "IRON_CLUB": (0, 4), "SWORD_OF_STONE": (0, None), "EMBER_TEA": (5, None),
}


def relic_id(raw: str) -> str:
    return raw.rsplit(".", 1)[-1]


def initial_counts(owned: set[str]) -> dict[str, int]:
    return {key: initial for key, (initial, _) in _CARRIED.items() if key in owned}


def finished_counts(rm: Any, owned: set[str]) -> dict[str, int]:
    """只在刚完成战斗时读留存快照，绝不把战斗状态整体带到战略页。"""
    if not owned.intersection(_CARRIED) or (cs := rm.combat_state()) is None:
        return {}
    result: dict[str, int] = {}
    state = sts2_rs.state_to_dict(cs)
    if state["phase"] != "Victory":
        return result
    for row in state["player"]["relics"]:
        key = relic_id(row["id"])
        if key not in owned or key not in _CARRIED or row.get("is_melted") or row.get("is_wax"):
            # 玩具盒可以在战斗快照写回之后融化蜡制遗物，需运行端的有效状态。
            continue
        raw = row.get("counter", 0)  # wire 对 0 不写字段
        if type(raw) is not int or raw < 0 or (key == "EMBER_TEA" and raw == 0):
            continue
        _, period = _CARRIED[key]
        if key == "SWORD_OF_STONE":
            # 引擎存剩余精英数，界面显示已击败数。
            if raw <= 5:
                result[key] = 5 - raw
        else:
            result[key] = raw % period if period is not None else raw
    return result
