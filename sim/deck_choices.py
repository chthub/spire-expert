"""战略选牌的公开候选归组；局部选牌编号与 master deck 编号分别保存。"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from sim.env import Action, SpireEnv

TARGET_PURPOSES = {
    "smith_card": ("锻造升级目标", "Smith upgrade target"),
    "upgrade_deck_card": ("升级目标", "Upgrade target"),
    "remove_deck_card": ("移除目标", "Removal target"),
    "shop_remove_card": ("付费移除目标", "Paid removal target"),
    "transform_deck_card": ("变化目标", "Transform target"),
    "enchant_deck_card": ("附魔目标", "Enchantment target"),
    "copy_deck_card": ("复制目标", "Copy target"),
}


def card_specs(options: list[Any], enchantments: list[Any]) -> list[dict[str, Any]]:
    """保留已公开的实例字段，并按候选顺序附上公开附魔。"""
    cards = []
    for i, option in enumerate(options):
        card = (
            dict(option)
            if isinstance(option, dict)
            else {"id": option[0], "upgraded": option[1]}
        )
        if i < len(enchantments) and enchantments[i]:
            card["enchantment"], card["enchantment_amount"] = enchantments[i]
        cards.append(card)
    return cards


def visible_key(card: dict[str, Any]) -> str:
    """类型敏感地比较完整公开牌面，不按 ID／名称近似合并。"""
    return json.dumps(card, ensure_ascii=False, sort_keys=True)


def target_choices(
    env: SpireEnv,
    deck: list[dict[str, Any]],
    actions: list[Action],
    card_view: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    lang: str = "zhs",
) -> tuple[list[dict[str, Any]], tuple[tuple[Action, Action], ...]]:
    """仅对同种操作的合法目标归组，别名返回给调用方私有保存。

    smith/upgrade/transform/enchant 的 idx 都是过滤后的局部候选编号。
    removal 的 idx 是可移除牌按诅咒优先稳定排序后的编号；shop 的 deck_idx
    直接指向 master deck。候选顺序以绑定公开 API 为准，不从牌组下标猜测。
    """
    rm = env.rm
    if rm is None:
        raise RuntimeError("请先调用 SpireEnv.reset()")
    kinds = {a["action"] for a in actions}
    pools: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for kind, method in (
        ("smith_card", "upgrade_select_deck_indices"),
        ("upgrade_deck_card", "upgrade_select_deck_indices"),
        ("transform_deck_card", "transform_select_deck_indices"),
        ("enchant_deck_card", "enchant_select_deck_indices"),
    ):
        if kind in kinds:
            pools[kind] = [(i, deck[i]) for i in getattr(rm, method)()]
    if "shop_remove_card" in kinds:
        pools["shop_remove_card"] = list(enumerate(deck))
    if "remove_deck_card" in kinds:
        candidates = card_specs(
            rm.card_removal_options(), rm.card_removal_option_enchantments()
        )
        # 公开候选与公开 master deck 做稳定实例匹配；重复实例按原顺序消费。
        remaining = list(enumerate(deck))
        pool = []
        for card in candidates:
            match = next(
                (j for j, (_, original) in enumerate(remaining) if original == card),
                None,
            )
            if match is None:
                raise ValueError("移除候选无法对应公开牌组")
            pool.append(remaining.pop(match))
        pools["remove_deck_card"] = pool

    groups: dict[tuple[str, str], tuple[dict[str, Any], Action]] = {}
    aliases = []
    for action in actions:
        kind = action["action"]
        if kind not in pools:
            continue
        index = action["deck_idx"] if kind == "shop_remove_card" else action["idx"]
        master, card = pools[kind][index]
        visible = card_view(card)
        # 预览使用同一描述 API，保留实例附魔等属性；随机变化结果不计算。
        if kind in {"smith_card", "upgrade_deck_card"}:
            visible["after_upgrade"] = card_view({**card, "upgraded": True})
        key = kind, visible_key(visible)
        if key not in groups:
            entry = {
                "purpose": TARGET_PURPOSES[kind][0 if lang == "zhs" else 1],
                "index": [index],
                "representative_index": index,
                "deck_indices": [master],
                "count": 1,
                **visible,
            }
            groups[key] = entry, copy.deepcopy(action)
        else:
            entry, _ = groups[key]
            entry["index"].append(index)
            entry["deck_indices"].append(master)
            entry["count"] += 1
        aliases.append((copy.deepcopy(action), groups[key][1]))
    return [entry for entry, _ in groups.values()], tuple(aliases)
