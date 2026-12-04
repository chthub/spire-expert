"""从同一份公开输入汇总完整动作；供客户端、离线验证和只读浏览复用。

页面中的动作号与补充合法动作共享一个编号空间；本模块不导入游戏或模型。
"""
from __future__ import annotations

from typing import Any

OPTION_FIELDS = ("目标牌组", "选项", "卡牌", "遗物", "药水", "牌包",
                 "target_options", "options", "cards", "relics", "potions", "bundles")


def page_actions(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """只读取当前决策的顶层选项，不把牌组实体编号或嵌套牌面当作动作。"""
    decision = snapshot.get("当前决策", snapshot.get("decision", {}))
    if not isinstance(decision, dict):
        return []
    result = []
    for field in OPTION_FIELDS:
        rows = decision.get(field, [])
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            number = row.get("动作", row.get("action_number"))
            if type(number) is not int or number < 1:
                continue
            label = row.get("名称", row.get("name")) or row.get("说明", row.get("效果说明", row.get("description")))
            if not label and field in ("牌包", "bundles"):
                cards = row.get("卡牌", row.get("cards", []))
                label = "领取牌包：" + "、".join(card.get("名称", card.get("name", "")) for card in cards)
            result.append({"动作": number, "说明": label or "选择该项"})
    return result


def displayed_actions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """汇总页面和补充清单；旧格式重复号以完整清单说明为准，兼容历史日志。"""
    snapshot = payload.get("公开局面", payload.get("局面变化", payload))
    rows = page_actions(snapshot) if isinstance(snapshot, dict) else []
    by_number = {row["动作"]: row for row in rows}
    extras = payload.get("合法动作", [])
    for row in extras if isinstance(extras, list) else []:
        if isinstance(row, dict) and type(row.get("动作")) is int and row["动作"] > 0:
            by_number[row["动作"]] = dict(row)
    return [by_number[number] for number in sorted(by_number)]
