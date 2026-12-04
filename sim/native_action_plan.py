"""原生分步菜单到既有战略动作的绑定；目标引用根牌组编号。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NativeActionPlan:
    action: dict[str, Any]
    native_index: int
    target_deck_idx: int | None = None

    def execute(self, host):
        """先执行本次原生合法候选；需要选目标时重新取原生合法集合。"""
        observation = host.obs({"op": "step", "action": self.native_index})
        if self.target_deck_idx is None:
            return observation
        details = host.json("strategic_public")
        choices = details.get("choices", [])
        matches = [
            i
            for i, choice in enumerate(choices)
            if choice.get("deck_index") == self.target_deck_idx
        ]
        if len(matches) != 1:
            raise ValueError(
                f"移除目标在原生当前菜单中不能唯一绑定：{self.target_deck_idx} / {matches}"
            )
        return host.obs({"op": "step", "action": matches[0]})


def shop_removal_plans(row: dict[str, Any]) -> tuple[NativeActionPlan, ...]:
    """资格直接取原生CardModel.IsRemovable；不按名字猜牌能否移除。"""
    choices = row["state"]["choices"]
    service = next(
        (
            i
            for i, choice in enumerate(choices)
            if choice[0] == "buy" and choice[1] == "REMOVAL"
        ),
        None,
    )
    if service is None:
        return ()
    details = row["public_details"]["deck"]
    if any("IsRemovable" not in card for card in details):
        raise ValueError("原生牌组缺少IsRemovable，无法声明移除候选")
    return tuple(
        NativeActionPlan({"action": "shop_remove_card", "deck_idx": i}, service, i)
        for i, card in enumerate(details)
        if card["IsRemovable"]
    )


def bind_recorded_removal(
    shop: dict[str, Any], selection: dict[str, Any]
) -> NativeActionPlan | None:
    """实际分步轨迹合成一次付费移除。取消只记录查询，没有发生移除动作。"""
    native = selection["state"]["choices"][selection["action"]]
    if native[0] == "leave":
        return None
    if native[0] != "select":
        raise ValueError("购买移除服务后没有进入选牌或取消界面")
    root = selection["public_details"]["choices"][selection["action"]]["deck_index"]
    matches = [
        plan for plan in shop_removal_plans(shop) if plan.target_deck_idx == root
    ]
    if len(matches) != 1:
        raise ValueError("实际移除目标不在原生可移除根牌组候选内")
    return matches[0]
