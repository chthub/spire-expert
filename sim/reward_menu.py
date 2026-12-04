"""奖励编号稳定；模型动作号由各布局按当前合法动作生成。"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sim.observation import ObservationBuilder

COMPACT_REWARD_TITLES = frozenset({"自选奖励", "卡牌奖励（三选一）", "卡牌奖励（选一）", "药水奖励",
                                   "遗物奖励", "特殊牌奖", "移除卡牌奖励"})
REWARD_VERBS = {
    "claim_reward": "领取",
    "skip_reward": "放弃",
    "sacrifice_reward": "献祭",
    "leave_rewards": "离开（放弃剩余奖励）",
}


def reward_catalogue(builder: ObservationBuilder, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """工具奖励界面的完整项目；使用稳定奖品号，不受合法动作列表重排影响。"""
    rows = []
    for item in items:
        if item.get("selected"):
            continue
        kind = item["kind"]
        row: dict[str, Any] = {"奖励号": item["slot"] + 1, "类型": {"cards":"卡牌组","special":"指定牌","potion":"药水","relic":"遗物","remove":"移除卡牌"}.get(kind,kind)}
        if kind in {"cards","special"}:
            row["候选"] = [{"第几张":i, **builder._translate(builder._card(card))} for i,card in enumerate(item["cards"],1)]
        elif kind in {"potion","relic"}:
            row.update(builder._translate(builder._entity("potions" if kind=="potion" else "relics",item["id"])))
        elif kind == "remove":
            row["数量"] = item.get("count",1)
        if item.get("group",-1) >= 0:
            row["互斥组"] = item["group"] + 1
        rows.append(row)
    return rows


def pending_potion_rows(builder: ObservationBuilder, potions: list[dict[str, Any]]) -> list[dict[str, str]]:
    """满栏仍显示引擎已经生成的待领取药水，不增加非法领取动作。"""
    rows = []
    for potion in potions:
        face = builder._entity("potions", potion["id"])
        rows.append({"说明": "待领取药水：" + face["name"] + "（药栏已满）：" + face.get("description", "")})
    return rows


def reward_labels(action: dict[str, Any]) -> str:
    kind = action["action"]
    if kind == "leave_rewards":
        return REWARD_VERBS[kind]
    label = f"{REWARD_VERBS[kind]}奖励{action['slot'] + 1}"
    if action.get("idx") is not None:
        label += f"第{action['idx'] + 1}张"
    return label


def menu_lines(builder: ObservationBuilder, menu: list[dict[str, Any]], *, full_belt: bool,
               numbered: bool = True) -> list[str]:
    from sim.strategic import _card

    lines = []
    for item in menu:
        n, kind = item["slot"] + 1, item["kind"]
        prefix = builder.tr(f"奖励{n} ", f"Reward {n} ") if numbered else ""
        if kind in {"potion", "relic"}:
            face = builder._entity("potions" if kind == "potion" else "relics", item["id"])
            suffix = ""
            if kind == "potion" and full_belt:
                suffix = builder.tr("（药水栏已满；腾出空位后可领取）", " (belt full; free a slot to claim)")
            elif item.get("wax"):
                suffix = builder.tr("（蜡质）", " (wax)")
            lines.append(prefix + face["name"] + suffix + "：" + face.get("description", ""))
        elif kind in {"cards", "special"}:
            if kind == "cards":
                lines.append(prefix + builder.tr("卡牌（三选一或放弃）", "Cards (pick one or skip)")
                             if len(item["cards"]) == 3 else prefix + builder.tr("卡牌（选一或放弃）", "Cards (pick one or skip)"))
            else:
                lines.append(prefix + builder.tr("特殊牌奖", "Special card reward"))
            for i, card in enumerate(item["cards"], 1):
                face = builder._card(_card(card["id"], card["upgraded"], card["enchantment"]))
                name = face["name"] + ("+" if face["upgraded"] else "")
                costs = []
                if (cost := face.get("cost")) is not None:
                    costs.append(builder.tr(f"{cost}费", f"{cost} energy"))
                if (stars := face.get("star_cost")) is not None:
                    costs.append(builder.tr(f"{stars}星", f"{stars} stars"))
                index = builder.tr(f"{i}）", f"{i}) ")
                lines.append(index + name + ("（" + "、".join(costs) + "）" if costs else "")
                             + "：" + face.get("description", ""))
        else:
            lines.append(prefix + builder.tr(f"移除{item['count']}张牌", f"Remove {item['count']} cards"))
    return lines or [builder.tr("已无剩余奖励", "No rewards left")]


def compact_reward_page(builder: ObservationBuilder, items: list[dict[str, Any]], actions: Sequence[dict[str, Any]],
                        labels: list[str], slots: dict[int, str], *, full_belt: bool) -> dict[str, Any]:
    """奖励牌面直接跟在编号选项上，内部动作标签仍保留简短名称。"""
    from sim.strategic import _card

    by_slot = {item["slot"]: item for item in items}
    card_groups = {slot: n for n, slot in enumerate(
        (item["slot"] for item in items if item["kind"] in {"cards", "special"}), 1)}
    claim_slots = {a["slot"] for a in actions if a["action"] == "claim_reward"}
    single = len(items) == 1
    kind = items[0]["kind"] if single else ""
    title = {"potion": "药水奖励", "relic": "遗物奖励", "special": "特殊牌奖", "remove": "移除卡牌奖励"}.get(kind, "自选奖励")
    if kind == "cards":
        title = "卡牌奖励（三选一）" if len(items[0]["cards"]) == 3 else "卡牌奖励（选一）"
    repeats = Counter(slots.values())
    descriptions: dict[int, str] = {}
    annotations: dict[int, str] = {}

    def card_face(card: dict[str, Any]) -> tuple[str, str]:
        face = builder._card(_card(card["id"], card["upgraded"], card["enchantment"]))
        name = face["name"] + ("+" if face["upgraded"] else "")
        costs = [f"{face[key]}{unit}" for key, unit in (("cost", "费"), ("star_cost", "星")) if face.get(key) is not None]
        cost = "（" + "、".join(costs) + "）" if costs else ""
        return name, cost + "：" + " ".join(face["description"].split())

    for i, action in enumerate(actions):
        verb = action["action"]
        if verb == "leave_rewards":
            labels[i] = REWARD_VERBS[verb] if items else "离开"
        elif verb in {"discard_potion", "use_potion"}:
            slot = action["potion_slot"]
            name = slots[slot]
            labels[i] = ("弃" if verb == "discard_potion" else "用") + name + (f"#{slot + 1}" if repeats[name] > 1 else "")
        elif verb in REWARD_VERBS:
            item = by_slot[action["slot"]]
            reward_kind = item["kind"]
            if reward_kind in {"cards", "special"}:
                if verb == "claim_reward":
                    picked = [item["cards"][action["idx"]]] if action.get("idx") is not None else item["cards"]
                    faces = [card_face(card) for card in picked]
                    labels[i] = "选 " + "、".join(name for name, _ in faces)
                    if len(faces) == 1:
                        descriptions[i] = faces[0][1]
                    else:
                        descriptions[i] = "：" + "；".join(name + text for name, text in faces)
                elif verb == "skip_reward":
                    labels[i] = "跳过" if single else "跳过这组卡牌"
                else:
                    labels[i] = "献祭这组卡牌"
                if len(card_groups) > 1:
                    labels[i] = f"第{card_groups[item['slot']]}组 " + labels[i]
            else:
                name = f"移除{item['count']}张牌" if reward_kind == "remove" else ""
                if reward_kind in {"potion", "relic"}:
                    face = builder._entity("potions" if reward_kind == "potion" else "relics", item["id"])
                    name = face["name"]
                    if verb == "claim_reward" or item["slot"] not in claim_slots:
                        if reward_kind == "potion" and full_belt:
                            annotations[i] = "（药水栏已满；腾出空位后可领取）"
                        elif item.get("wax"):
                            annotations[i] = "（蜡质）"
                        descriptions[i] = "：" + " ".join(face["description"].split())
                labels[i] = ("跳过 " if verb == "skip_reward" else "领取 ") + name
    # 只有同名选项需要指出原奖励位置，避免要求逐项回看奖励编号。
    duplicate = Counter(labels)
    for i, action in enumerate(actions):
        if not single and duplicate[labels[i]] > 1 and "slot" in action:
            labels[i] += f"（奖励{action['slot'] + 1}）"
    return {"标题": title, "选项": [
        {"动作": i + 1, "说明": label + annotations.get(i, "") + descriptions.get(i, "")}
        for i, label in enumerate(labels)
    ]}
