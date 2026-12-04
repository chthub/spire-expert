"""中段页面导入能力预登记；不按对拍文本是否相等筛选样例。"""

import re

QUOTAS = {
    "MAP": 11,
    "CARD_REWARD": 10,
    "REWARDS": 10,
    "SHOP": 5,
    "REST_SITE": 5,
    "UPGRADE": 5,
    "REMOVE": 3,
    "TRANSFORM": 4,
    "ENCHANT": 4,
    "EVENT": 3,
}


def unsupported_reason(row):
    decision = row["decision"]
    if any(
        relic.get("IsWax") or relic.get("IsMelted")
        for relic in row["public_details"]["relics"]
    ):
        return "Rust调试导入尚不能恢复蜡制和已熔化遗物的实例状态"
    if any(
        relic["id"] == "GOLDEN_COMPASS" for relic in row["public_details"]["relics"]
    ):
        return "Rust调试导入尚不能恢复黄金罗盘修改后的地图行数和房型"
    if decision == "REWARDS":
        details=row['public_details']
        if not details.get('reward_items'):
            return '原生捕获缺少已生成奖励实例'
        if not details.get('reward_can_leave',True):
            return '不可跳过的奖励集合尚无独立恢复接口'
        if any(item.get('group',-1)>=0 for item in details['reward_items']):
            return '互斥奖励集合尚无独立恢复接口'
    if decision == "CARD_REWARD" and any(
        choice[0] == "card_alt" and choice[1] == "ALT:REROLL"
        for choice in row["state"]["choices"]
    ):
        return "Rust调试导入尚不能恢复本次奖励的重抽次数与重抽菜单"
    if decision == "CARD_SELECT":
        if re.search(r"已选\s*[1-9]", row["public_details"].get("context") or ""):
            return "Rust调试导入尚不能恢复选牌会话中已选而未提交的目标"
        info = row["public_details"].get("select_info") or {}
        if "removal" in (info.get("method") or "").lower():
            offered = {
                choice["deck_index"]
                for choice in row["public_details"]["choices"]
                if choice.get("kind") == "SelectCard"
            }
            removable = {
                i
                for i, card in enumerate(row["public_details"]["deck"])
                if card.get("IsRemovable")
            }
            if offered != removable:
                return "Rust调试导入尚不能恢复页面限定的移除候选集合"
        if info.get("cancelable"):
            return "Rust调试导入尚不能恢复可取消的选牌会话"
        if any(choice[0] == "confirm" for choice in row["state"]["choices"]):
            return "Rust调试导入尚不能恢复待统一确认的多选会话"
    if decision == "EVENT":
        if row["public_details"].get("context") == "SLIPPERY_BRIDGE":
            return "Rust调试导入尚不能恢复滑脚木桥预先抽定的具体卡牌实例及升级状态"
        if row["public_details"].get("context") in {"PAEL", "OROBAS"}:
            return "Rust先古事件选项模型尚未与原生实现对齐，不能恢复同一菜单"
        keys = [
            choice.get("label_key") or "" for choice in row["public_details"]["choices"]
        ]
        if any(".pages." in key and ".pages.INITIAL." not in key for key in keys):
            return "Rust调试导入尚不能恢复事件后续页面状态"
    if decision == "MAP":
        boots = next(
            (
                relic
                for relic in row["public_details"]["relics"]
                if relic["id"] == "WINGED_BOOTS"
            ),
            None,
        )
        if boots and boots.get("DisplayAmount", 0) > 0:
            return "导入尚未恢复紧凑地图的飞鞋追加轮状态"
    return None
