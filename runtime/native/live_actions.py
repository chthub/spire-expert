"""脚本自检与兜底：从当前合法公开动作产生八工具调用。"""

from sim.mapfmt import room_label
from sim.strategic_card_refs import named_arguments
from sim.strategic_tool_view import shop_shelves


def as_call(game, index):
    s = game.surface()
    a = s.actions[index]
    kind = a["action"]
    if kind == "move":
        page = game.page
        native = game.row["state"]["choices"][page.native_indices[index]]
        point = (int(native[2]), int(native[1]))
        graph = game.graph()
        name, args = "前往", {"路线": [room_label(graph.nodes[point].kind, point)]}
    elif kind in {"use_potion", "discard_potion"}:
        name, args = (
            "药水",
            {
                "药水": a["potion_slot"] + 1,
                "动作": "使用" if kind == "use_potion" else "丢弃",
            },
        )
        if a.get("target_index") is not None:
            args["目标"] = a["target_index"] + 1
    elif kind == "claim_reward":
        item = a["slot"] + 1
        if a.get("idx") is not None:
            item = [item, a["idx"] + 1]
        name, args = "奖励", {"领取": [item]}
    elif kind == "leave_rewards":
        name, args = "奖励", {"离开": True}
    elif kind == "leave_shop":
        name, args = "购买", {"序列": [], "离开": True}
    elif kind.startswith("shop_buy_"):
        matches = [
            i + 1
            for i, (_, value) in enumerate(shop_shelves(s.inventory))
            if value == a
        ]
        if len(matches) != 1:
            raise ValueError("当前商品没有唯一货架编号")
        name, args = "购买", {"序列": matches}
    elif kind == "shop_remove_card":
        name, args = "购买", {"序列": [["移除", a["deck_idx"] + 1]]}
    elif kind in {"rest_option", "compact_smith"}:
        item = index + 1
        if kind == "compact_smith":
            item = [
                item,
                (a["deck_idx"] if "deck_idx" in a else s.target_roots[index][0]) + 1,
            ]
        name, args = "篝火", {"序列": [item]}
    else:
        pick = index + 1
        if s.phase == "selection" and s.target_roots and s.target_roots[index]:
            pick = s.target_roots[index][0] + 1
        if kind == "cancel_deck_selection" and any(s.target_roots):
            pick = s.deck_size + 1
        name, args = "选择", {"选项": [pick]}
    return name, named_arguments(s, name, args)


def safe_indices(surface):
    preferred = []
    other = []
    for i, a in enumerate(surface.actions):
        kind = a["action"]
        safe = (
            kind.startswith(("leave", "skip", "cancel"))
            or kind == "pick_card_reward"
            and a.get("idx") is None
            or kind == "confirm_selection"
        )
        (preferred if safe else other).append(i)
    return preferred + other
