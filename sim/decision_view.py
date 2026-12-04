"""战略页的公开信息去重与动作关联；生产和已保存观察共用的纯变换。

不读取环境、数据库或随机状态。actions 传已归并后的原始合法动作；也兼容
旧日志的公开菜单（动作／说明），无法唯一恢复的关联仅记录开发侧缺失。
"""
from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from sim.deck_choices import TARGET_PURPOSES, visible_key
from sim.env import Action
from sim.render_audit import note_fallback
from sim.route_text import normalize_route_scalars

_KEYS = {
    "decision": "当前决策", "page_text": "页面说明", "target_options": "目标牌组",
    "options": "选项", "index": "编号", "representative_index": "代表编号",
    "action_number": "动作", "purpose": "用途", "name": "名称", "description": "效果说明",
    "cards": "卡牌", "relics": "遗物", "potions": "药水", "bundles": "牌包",
    "player": "玩家", "deck": "牌组", "slot": "槽位", "offered_potion": "待获得药水", "phase": "当前阶段",
    "unavailable_options": "不可选选项", "available": "未售罄", "note": "说明",
    "can_skip": "可跳过", "can_leave": "可离开", "removable_indices": "可移除牌组编号",
    "removal_cost": "移除牌价格", "deck_indices": "牌组编号", "can_buy": "可购买",
    "after_upgrade": "升级后", "upgrade_changes": "升级变化", "removed_fields": "移除字段",
    "count": "数量",
}
# 官方文本：encounters / THIEVING_HOPPER_WEAK.customRewardDescription。
STOLEN_CARD_REWARD_ZH = "取回你被偷走的牌。"
STOLEN_CARD_REWARD_EN = "Take your stolen card back."
SKIP_STOLEN_CARD_ZH = "跳过取回（这张牌不再回到牌组）"

_VERBS = {
    "event_choice": "选择事件选项", "rest_option": "选择篝火选项",
    "pick_card_reward": "领取卡牌奖励", "pick_boss_relic": "领取遗物",
    "reclaim_stolen_card": STOLEN_CARD_REWARD_ZH, "skip_stolen_card": SKIP_STOLEN_CARD_ZH,
    "shop_buy_card": "购买卡牌", "shop_buy_relic": "购买遗物", "shop_buy_potion": "购买药水",
    "shop_remove_card": "付费移除牌", "remove_deck_card": "移除牌", "upgrade_deck_card": "升级牌",
    "transform_deck_card": "变化牌", "enchant_deck_card": "附魔牌", "copy_deck_card": "复制牌", "grant_deck_card": "获得牌",
    "smith_card": "锻造牌", "pick_relic_reward": "领取当前遗物奖励", "skip_relic": "跳过遗物奖励",
    "use_potion": "使用药水", "discard_potion": "丢弃药水",
    "confirm_deck_selection": "确认已选牌", "collect_treasure": "打开宝箱",
    "sacrifice_card_reward": "献祭本次卡牌奖励", "leave_shop": "离开当前商店或篝火",
}
_PAGE_ACTIONS = {"event_choice", "rest_option", *TARGET_PURPOSES, "grant_deck_card"}
_INDEXED = re.compile(r"^(\d+):\s*(.*)$", re.DOTALL)
_OLD_LOCATION = re.compile(r"（(?:选项编号|页面编号|牌组编号|代表原编号)\d+）$")


def _keyer(snapshot: dict[str, Any]) -> Callable[[str], str]:
    zh = "当前阶段" in snapshot or "当前决策" in snapshot
    return lambda key: _KEYS.get(key, key) if zh else key


def _contains(index: Any, value: Any) -> bool:
    return value is not None and (index == value or isinstance(index, list) and value in index)


def _target_kind(row: dict[str, Any], k, decision: dict[str, Any] | None = None) -> str | None:
    purpose = row.get(k("purpose"), (decision or {}).get(k("purpose")))
    return next((kind for kind, names in TARGET_PURPOSES.items() if purpose in names), None)


def _normalise_actions(snapshot: dict[str, Any], actions: Sequence[Action], labels: Sequence[str]) -> list[Action]:
    """旧公开菜单只恢复有证据的种类和 selector；不推测隐藏候选。"""
    k = _keyer(snapshot)
    decision = snapshot.get(k("decision"), {})
    result = []
    for action, label in zip(actions, labels, strict=True):
        if "action" in action:
            result.append(dict(action))
            continue
        kind = next((kind for kind, verb in _VERBS.items() if label.startswith(verb)), None)
        if label.startswith("领取遗物【") and snapshot.get("当前阶段", snapshot.get("phase")) in {"奖励", "Reward"}:
            kind = "pick_relic_reward"
        elif label.startswith("跳过遗物【"):
            kind = "skip_relic"
        if label.startswith("跳过本次卡牌奖励"):
            result.append({"action": "pick_card_reward", "idx": None})
            continue
        if label.startswith("领取牌包："):
            bundles = decision.get(k("bundles"), [])
            matches = []
            for i, bundle in enumerate(bundles):
                cards = bundle.get(k("cards"), []) if isinstance(bundle, dict) else bundle
                names = "、".join(card.get(k("name"), "") for card in cards)
                if label == "领取牌包：" + names:
                    matches.append(i)
            item = {"action": "pick_card_reward"}
            if len(matches) == 1:
                item["idx"] = matches[0]
            result.append(item)
            continue
        if kind is None:
            result.append({"action": "unresolved_public_menu"})
            continue
        candidates = []
        if kind in TARGET_PURPOSES:
            candidates = [row for row in decision.get(k("target_options"), [])
                          if _target_kind(row, k, decision) == kind and row.get(k("name"), "\0") in label]
        else:
            field = {"shop_buy_card": "cards", "shop_buy_relic": "relics", "shop_buy_potion": "potions"}.get(kind, "options")
            candidates = [row for row in decision.get(k(field), [])
                          if isinstance(row, dict) and row.get(k("name"), "\0") in label]
        index = None
        location = re.search(r"（(选项编号|页面编号|牌组编号|代表原编号)(\d+)）$", label)
        if location:
            old_index = int(location[2])
            if location[1] == "牌组编号":
                candidates = [row for row in candidates if _contains(row.get(k("deck_indices")), old_index)]
                if kind == "shop_remove_card":
                    index = old_index
            else:
                candidates = [row for row in candidates if _contains(row.get(k("index")), old_index)]
                index = old_index
        if index is None and len(candidates) == 1:
            row = candidates[0]
            index = row.get(k("representative_index"), row.get(k("index")))
            if isinstance(index, list):
                index = index[0]
        if index is None and kind in _PAGE_ACTIONS:
            matches = [_INDEXED.match(line) for line in decision.get(k("page_text"), [])]
            matches = [m for m in matches if m and m[2] in label]
            if len(matches) == 1:
                index = int(matches[0][1])
        item: Action = {"action": kind}
        if index is not None:
            item["deck_idx" if kind == "shop_remove_card" else "idx"] = index
        result.append(item)
    # 旧 ObservationBuilder 按合法动作原顺序保存此列表；仅在完整一一对应时恢复。
    removals = [action for action in result if action["action"] == "shop_remove_card"]
    masters = decision.get(k("removable_indices"), [])
    if (len(removals) == len(masters) and all(type(index) is int for index in masters)
            and all("deck_idx" not in action or action["deck_idx"] == index
                    for action, index in zip(removals, masters, strict=True))):
        for action, index in zip(removals, masters, strict=True):
            action["deck_idx"] = index
    return result


def decision_labels(snapshot: dict[str, Any], actions: Sequence[Action]) -> tuple[str, ...]:
    """从清理前公开观察生成中文标签；只引用结构化牌面的名称，保留事件／篝火实值。"""
    k = _keyer(snapshot)
    decision = snapshot.get(k("decision"), {})
    result = []
    for number, action in enumerate(actions, 1):
        kind = action["action"]
        verb = _VERBS.get(kind, "")
        index = action.get("deck_idx", action.get("idx"))
        if kind == "move":
            result.append("")  # 坐标／飞鞋由地图调用方处理。
            continue
        if kind in {"claim_reward", "skip_reward", "sacrifice_reward", "leave_rewards"}:
            from sim.reward_menu import reward_labels

            result.append(reward_labels(action))
            continue
        if kind == "pick_card_reward" and index is None:
            result.append("跳过本次卡牌奖励")
            continue
        if kind == "potion_swap":
            offered = decision.get(k("offered_potion"), {})
            name = offered.get(k("name"), "新药水")
            slot = action["discard_slot"]
            result.append(f"放弃药水【{name}】" if slot is None else f"用药水【{name}】替换槽位{slot}的药水")
            continue
        if kind in {"use_potion", "discard_potion"}:
            potions = snapshot.get(k("player"), {}).get(k("potions"), [])
            potion = next(row for row in potions if row[k("slot")] == action["potion_slot"])
            result.append(f"{verb} {potion[k('name')]}")
            continue
        groups = decision.get(k("target_options"), [])
        row = next((g for g in groups if _target_kind(g, k, decision) == kind
                    and (_contains(g.get(k("index")), index) or g.get(k("action_number")) == number)), None)
        field = {"shop_buy_card": "cards", "shop_buy_relic": "relics", "shop_buy_potion": "potions"}.get(kind, "options")
        pool = decision.get(k(field), [])
        if row is None and kind == "shop_remove_card":
            # master deck 的编号是实体索引，不能当作 options 的位置读取。
            row = next((card for card in snapshot.get(k("deck"), [])
                        if _contains(card.get(k("index")), index)), None)
        if row is None and kind != "shop_remove_card":
            row = next((g for i, g in enumerate(pool) if isinstance(g, dict)
                        and (_contains(g.get(k("index"), i), index) or g.get(k("action_number")) == number)), None)
        if kind in {"pick_relic_reward", "skip_relic"}:
            row = pool[0] if pool else {}
            name = row.get(k("name"), "遗物")
            if snapshot.get(k("phase")) in {"宝箱", "Treasure"}:
                result.append(f"{'拿取' if kind == 'pick_relic_reward' else '放弃'}【{name}】")
            else:
                result.append(f"{'领取' if kind == 'pick_relic_reward' else '跳过'}遗物【{name}】")
            continue
        if row is not None and row.get(k("name")):
            result.append(f"{verb}：{row[k('name')]}")
            continue
        if kind == "pick_card_reward" and isinstance(index, int) and k("bundles") in decision:
            bundle = decision[k("bundles")][index]
            cards = bundle.get(k("cards"), []) if isinstance(bundle, dict) else bundle
            result.append("领取牌包：" + "、".join(card[k("name")] for card in cards))
            continue
        line = next((m[2] for text in reversed(decision.get(k("page_text"), []))
                     if (m := _INDEXED.match(text)) and int(m[1]) == index), None)
        if kind == "grant_deck_card" and isinstance(index, int) and index >= len(pool):
            verb = "确认选牌"
        result.append(f"{verb}：{line}" if line is not None else verb)
    return tuple(result)


def _strip_resources(lines: list[str], snapshot: dict[str, Any], k) -> list[str]:
    """兼容旧 strategy_lines 的固定公共资源前缀；不按任意词删除独有剧情。"""
    result = list(lines)
    if result and re.match(r"^(?:生命 |HP )\d+/-?\d+[；;]", result[0]):
        result.pop(0)
    relic_header = next((i for i, line in enumerate(result) if line in {"遗物：", "Relics:", "Relics："}), None)
    potion_header = next((i for i, line in enumerate(result) if re.match(r"^(?:药水（容量\d+）|Potions \(\d+ slots\))[:：]$", line)), None)
    player = snapshot.get(k("player"), {})
    if relic_header is not None and potion_header is not None and potion_header > relic_header:
        end = potion_header + 1 + max(1, len(player.get(k("potions"), [])))
        del result[relic_header:end]
    return result


def shop_target_reference(row: dict[str, Any]) -> dict[str, Any]:
    """parity 的付费移除只引用根牌组；牌面属性在根牌组保留一次。"""
    fields = {"purpose", "index", "representative_index", "deck_indices", "name", "action_number"}
    allowed = fields | {_KEYS[key] for key in fields}
    return {key: copy.deepcopy(value) for key, value in row.items() if key in allowed}


def _restore_shop_targets(snapshot: dict[str, Any], actions: Sequence[Action], k) -> None:
    """旧 parity 商店没有目标牌面时，从已保存的 master deck 恢复逐实例关联。"""
    decision = snapshot[k("decision")]
    if any(_target_kind(row, k, decision) == "shop_remove_card" for row in decision.get(k("target_options"), [])):
        return
    removals = [(action.get("_public_number", number), action.get("deck_idx")) for number, action in enumerate(actions, 1)
                if action["action"] == "shop_remove_card"]
    if not removals:
        return
    linked = {master for _, master in removals if type(master) is int}
    rows = []
    for number, master in removals:
        if type(master) is not int:
            note_fallback("decision_action_link", entity="shop_remove_card", detail="saved menu has no recoverable master index")
            continue
        rows.append((number, master))
    rows.extend((None, master) for master in decision.get(k("removable_indices"), [])
                if type(master) is int and master not in linked)
    targets = decision.setdefault(k("target_options"), [])
    for number, master in rows:
        face = next((card for card in snapshot.get(k("deck"), [])
                     if _contains(card.get(k("index")), master)), None)
        row = copy.deepcopy(face) if face is not None else {}
        if face is None:
            note_fallback("legacy_shop_target_face", entity=str(master), detail="saved master deck face unavailable")
        row.pop(k("index"), None)
        row[k("purpose")] = "付费移除目标" if k("name") == "名称" else "Paid removal target"
        row[k("index")] = [master]  # 私有过渡关联，随后统一转成最终动作号。
        row[k("deck_indices")] = [master]
        if number is not None:
            row[k("action_number")] = number
        targets.append(shop_target_reference(row))


def _target_base(snapshot: dict[str, Any], row: dict[str, Any], k) -> dict[str, Any]:
    metadata = {k(field) for field in ("index", "representative_index", "action_number", "deck_indices",
                                       "purpose", "count", "after_upgrade", "upgrade_changes")}
    current = {key: value for key, value in row.items() if key not in metadata}
    masters = row.get(k("deck_indices"), [])
    masters = [masters] if type(masters) is int else masters
    faces = [card for master in masters for card in snapshot.get(k("deck"), [])
             if _contains(card.get(k("index")), master)]
    base = {key: value for key, value in faces[0].items() if key not in metadata} if faces else {}
    if (faces and all(visible_key({key: value for key, value in face.items() if key not in metadata}) == visible_key(base)
                      for face in faces)
            and all(key in base and visible_key(base[key]) == visible_key(value) for key, value in current.items())):
        return base
    # 旧保存数据不能在丢失根牌面后继续有损瘦化，也不能用数据库猜实例数值。
    if set(current) - {k("name")} or k("after_upgrade") in row:
        note_fallback("target_reference_base", entity=str(masters), detail="saved root face missing or inconsistent")
        raise ValueError(f"目标牌组缺少一致的根牌面：{masters}")
    return base


def _slim_targets(snapshot: dict[str, Any], k) -> None:
    decision = snapshot[k("decision")]
    rows = decision.get(k("target_options"), [])
    purposes = list(dict.fromkeys(row.get(k("purpose"), decision.get(k("purpose"))) for row in rows))
    purposes = [purpose for purpose in purposes if purpose]
    if len(purposes) == 1:
        decision[k("purpose")] = purposes[0]
    for index, row in enumerate(rows):
        base = _target_base(snapshot, row, k)
        slim = {key: row[key] for key in (k("name"), k("deck_indices"), k("action_number")) if key in row}
        masters = slim.get(k("deck_indices"))
        if isinstance(masters, list) and len(masters) == 1:
            slim[k("deck_indices")] = masters[0]
        if len(purposes) > 1 and k("purpose") in row:
            slim[k("purpose")] = row[k("purpose")]
        if k("upgrade_changes") in row:
            # 明确的 delta 格式：缺字段表示沿用根牌面，不能再次解释成删除。
            slim[k("upgrade_changes")] = row[k("upgrade_changes")]
        elif k("after_upgrade") in row:
            after = row[k("after_upgrade")]
            changes = {key: value for key, value in after.items()
                       if key not in base or visible_key(value) != visible_key(base[key])}
            removed = [key for key in base if key not in after]
            if removed:
                changes[k("removed_fields")] = removed
            slim[k("upgrade_changes")] = changes
        rows[index] = slim


def _finish_labels(labels: Sequence[str], numbers: Sequence[int] | None = None) -> tuple[str, ...]:
    counts = Counter(labels)
    numbers = numbers if numbers is not None else range(1, len(labels) + 1)
    return tuple(f"{label}（动作{number}）" if label and counts[label] > 1 else label
                 for number, label in zip(numbers, labels, strict=True))


def clean_decision(
    snapshot: dict[str, Any], actions: Sequence[Action], labels: Sequence[str],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """深拷贝后去重并关联最终1起始动作号；不修改输入，不执行游戏。

    labels 与 actions 同序。旧公开菜单可用 {动作, 说明}，label 传其说明。
    无法恢复旧 selector 时保留其公开说明并记录 decision_action_link 缺失，
    不制造编号。路线候选及根层牌组实体编号完全不动。
    """
    if len(actions) != len(labels):
        raise ValueError("actions 与 labels 长度不一致")
    out = normalize_route_scalars(snapshot)
    k = _keyer(out)
    decision = out.get(k("decision"))
    cleaned_labels = [_OLD_LOCATION.sub("", label) for label in labels]
    numbers = tuple(action.get("动作", ordinal) if "action" not in action else ordinal
                    for ordinal, action in enumerate(actions, 1))
    if any(type(number) is not int or number < 1 for number in numbers) or len(set(numbers)) != len(numbers):
        raise ValueError("公开动作号必须是互不相同的正整数")
    label_positions = {number: index for index, number in enumerate(numbers)}
    if not isinstance(decision, dict):
        return out, _finish_labels(cleaned_labels, numbers)
    raw = _normalise_actions(snapshot, actions, labels)
    for action, number in zip(raw, numbers, strict=True):
        action["_public_number"] = number
    _restore_shop_targets(out, raw, k)

    def position(kind: str | None, index: Any, *, allow_missing: bool = False) -> int | None:
        matches = [number for number, action in zip(numbers, raw, strict=True) if action.get("action") == kind
                   and (allow_missing or _contains(index, action.get("deck_idx", action.get("idx"))))]
        return matches[0] if len(matches) == 1 else None

    linked_rows: set[int] = set()
    for field, fixed_kind in (("target_options", None), ("options", None), ("cards", "shop_buy_card"),
                              ("relics", "shop_buy_relic"), ("potions", "shop_buy_potion")):
        rows = decision.get(k(field))
        if not isinstance(rows, list):
            continue
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            kind = fixed_kind
            if field == "target_options":
                kind = _target_kind(row, k, decision)
            elif field == "options":
                possible = {a["action"] for a in raw} & {
                    "pick_card_reward", "pick_boss_relic", "pick_relic_reward", "grant_deck_card", "reclaim_stolen_card",
                }
                kind = next(iter(possible)) if len(possible) == 1 else None
            index = row.get(k("representative_index"), row.get(k("index"), i))
            number = row.get(k("action_number")) or position(
                kind, index, allow_missing=kind in {"pick_relic_reward", "reclaim_stolen_card"},
            )
            row.pop(k("index"), None)
            row.pop(k("representative_index"), None)
            if number is not None:
                row[k("action_number")] = number
                linked_rows.add(number)
                name = row.get(k("name"))
                if name and kind in _VERBS and number in label_positions:
                    if kind == "pick_relic_reward":
                        label = (f"拿取【{name}】" if snapshot.get(k("phase")) in {"宝箱", "Treasure"}
                                 else f"领取遗物【{name}】")
                    elif kind == "reclaim_stolen_card":
                        label = f"{STOLEN_CARD_REWARD_ZH}【{name}】"
                    else:
                        label = f"{_VERBS[kind]}：{name}"
                    cleaned_labels[label_positions[number]] = label
            elif row.get(k("available"), True) and row.get(k("can_buy"), True):
                note_fallback("decision_action_link", entity=field, detail="no recoverable legal action for public row")
        rows.sort(key=lambda row: row.get(k("action_number"), len(raw) + 1) if isinstance(row, dict) else len(raw) + 1)
    bundles = decision.get(k("bundles"))
    if isinstance(bundles, list):
        for i, bundle in enumerate(bundles):
            if isinstance(bundle, list):
                bundle: dict[str, Any] = {k("cards"): bundle}
                bundles[i] = bundle
            number = bundle.get(k("action_number")) or position("pick_card_reward", i)
            if number is not None:
                bundle[k("action_number")] = number
                linked_rows.add(number)
            else:
                note_fallback("decision_action_link", entity="bundles", detail="no unique legal action for saved card bundle")
        bundles.sort(key=lambda bundle: bundle.get(k("action_number"), len(raw) + 1))

    original_lines = _strip_resources(decision.get(k("page_text"), []), out, k)
    page = []
    headings = {"事件：", "Event:", "篝火：", "Rest site:", "宝箱：", "Treasure:",
                "移除牌：", "Remove cards:", "升级牌：", "Upgrade cards:", "变化牌：", "Transform cards:",
                "附魔牌：", "Enchant cards:", "获得牌：", "Choose cards to gain:", "锻造选牌：", "Smith selection:",
                "药水交换：", "Potion swap:"}
    menu_only = {"可跳过", "May skip", "可离开篝火", "May leave the rest site", "确认已选牌", "Confirm selected cards"}
    for line in original_lines:
        if line.startswith(("待获得药水：", "Offered potion：", "Offered potion:")):
            if k("offered_potion") not in decision:
                detail = re.split("[:：]", line, maxsplit=1)[1]
                decision[k("offered_potion")] = {k("description"): detail}
                note_fallback("legacy_potion_details_text", detail="saved snapshot has no structured offered potion")
            continue
        replace = re.fullmatch(r"(?:替换药水槽|Replace potion slot )(\d+)", line)
        if replace and any(f"替换槽位{replace[1]}" in label for label in cleaned_labels):
            continue
        if line in {"放弃新药水", "Decline new potion"} and any("放弃" in label for label in cleaned_labels):
            continue
        if line in headings or line.removesuffix("：") + ":" in headings or line in menu_only:
            continue
        match = _INDEXED.match(line)
        if match:
            index, detail = int(match[1]), match[2]
            matches = [number for number, action in zip(numbers, raw, strict=True)
                       if action.get("action") in _PAGE_ACTIONS
                       and action.get("deck_idx", action.get("idx")) == index]
            if len(matches) == 1:
                number = matches[0]
                label_index = label_positions[number]
                kind = raw[label_index]["action"]
                if kind == "grant_deck_card" and detail in {"确认选牌", "Confirm selection"}:
                    cleaned_labels[label_index] = "确认选牌"
                    continue
                if kind in {"event_choice", "rest_option"}:
                    cleaned_labels[label_index] = f"{_VERBS[kind]}：{detail}"
                elif number not in linked_rows:
                    # 旧 parity 页面只有文本牌面，保留原文，不能伪造已丢失的类型化费用。
                    decision.setdefault(k("options"), []).append({k("action_number"): number, k("description"): detail})
                    name = detail.split("；", 1)[0]
                    cleaned_labels[label_index] = f"{_VERBS[kind]}：{name}"
                    note_fallback("legacy_card_details_text", detail="saved snapshot has no structured card face")
                continue
            unavailable = detail.endswith(("（不可选）", " (unavailable)"))
            field = "unavailable_options" if unavailable else "options"
            decision.setdefault(k(field), []).append({k("description"): detail})
            if not unavailable:
                note_fallback("decision_action_link", detail="saved option has no unique legal action")
            continue
        if line in cleaned_labels or any(label.endswith("：" + line) for label in cleaned_labels):
            continue
        if line and line not in page:
            page.append(line)
    if page:
        decision[k("page_text")] = page
    else:
        decision.pop(k("page_text"), None)
    if decision.get(k("note")) in page:
        decision.pop(k("note"), None)
    _slim_targets(out, k)
    for field in ("cards", "relics", "potions"):
        for row in decision.get(k(field), []):
            for flag in ("available", "can_buy"):
                if row.get(k(flag)) is True:
                    row.pop(k(flag))
    for field in ("can_skip", "can_leave", "removable_indices"):
        decision.pop(k(field), None)
    for key in list(decision):
        if decision[key] is None or decision[key] == [] or decision[key] == "":
            decision.pop(key)
    if not decision:
        out.pop(k("decision"), None)
    return out, _finish_labels(cleaned_labels, numbers)
