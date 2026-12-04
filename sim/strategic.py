"""非战斗玩家可见局面；只读取当前决策屏，不预测奖励或房间内容。"""
from __future__ import annotations

import json
import re
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Any

from release_config import path
from sim.decision_view import (
    SKIP_STOLEN_CARD_ZH,
    STOLEN_CARD_REWARD_EN,
    STOLEN_CARD_REWARD_ZH,
)
from sim.deck_choices import card_specs
from sim.render_audit import note_fallback
from sim.textfmt import render_icu, render_smart, strip_markup

if TYPE_CHECKING:
    from sim.display_context import DisplayContext as Renderer
    from sim.env import SpireEnv

_ROOT = path("CONTENT_DB", "gamedb/public/v0.111.0")
_EVENT_FIELDS = ("label", "description", "loc_key", "vars", "title_vars")


@cache
def _localization(lang: str, table: str) -> dict[str, Any]:
    directory = path("CONTENT_LOCALIZATION", "gamedb/public/v0.111.0/localization/zhs").parent / lang
    flat = json.loads((directory / f"{table}.json").read_text())
    result: dict[str, Any] = {}
    for key, value in flat.items():
        node = result
        parts = key.split(".")
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {} if child is None else {"!": child}
                node[part] = child
            node = child
        leaf = parts[-1]
        if isinstance(node.get(leaf), dict):
            node[leaf]["!"] = value
        else:
            node[leaf] = value
    return result


def _lookup(table: dict[str, Any], key: str) -> Any:
    value: Any = table
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _canonical(value: str) -> str:
    value = value.rsplit(".", 1)[-1]
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", value)
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    return value.upper()


@lru_cache(maxsize=1)
def _name_index() -> dict[str, tuple[str, str]]:
    """仅用于解析已展示变量里的实体名／本地化键，不查询游戏内部状态。"""
    result: dict[str, tuple[str, str]] = {}
    for kind in ("cards", "relics", "potions", "powers", "events", "encounters", "enchantments"):
        filename = "misc" if kind == "enchantments" else kind
        rows = json.loads((_ROOT / f"{filename}.json").read_text())
        if kind == "enchantments":
            rows = rows[kind]
        for row in rows:
            for alias in (row["id"], row.get("name", {}).get("zhs"), row.get("name", {}).get("eng"),
                          row.get("zhs", {}).get("name"), row.get("eng", {}).get("name")):
                if alias:
                    result[alias.casefold()] = (kind, row["id"])
    return result


@cache
def _known_ids(kind: str) -> frozenset[str]:
    filename = "misc" if kind == "enchantments" else kind
    rows = json.loads((_ROOT / f"{filename}.json").read_text())
    if kind == "enchantments":
        rows = rows[kind]
    return frozenset(row["id"] for row in rows)


def _public_name(kind: str, value: str | None, r: Renderer) -> str:
    key = _canonical(value or "")
    if key not in _known_ids(kind):
        note_fallback("entity_name", entity=value or "", detail=kind)
        return r.tr("名称未知", "Unknown name")
    return r.text.name(kind, key)


def _var(value: Any, r: Renderer) -> Any:
    if not isinstance(value, str):
        return value
    key = value.removesuffix(".title")
    index = _name_index()
    canonical = _canonical(key)
    found = index.get(key.casefold()) or index.get(canonical.casefold())
    if found is None and canonical.endswith("_CARD"):
        candidate = index.get(canonical.removesuffix("_CARD").casefold())
        if candidate and candidate[0] == "cards":
            found = candidate
    if found:
        return r.text.name(*found)
    # 这些不是实体名称，而是模板展示的枚举值。
    enums = {"Common": "普通", "Uncommon": "罕见", "Rare": "稀有", "Ancient": "远古",
             "Attack": "攻击", "Skill": "技能", "Power": "能力", "Colorless": "无色"}
    if value in enums:
        return r.tr(enums[value], value)
    if value.endswith(".title"):
        note_fallback("event_variable_name", entity=value)
        return r.tr("名称未知", "Unknown name")
    rendered = r.text.prose(value)
    if r.lang == "zhs" and re.fullmatch(r"[A-Za-z_. -]+", rendered):
        note_fallback("event_variable_name", entity=value)
        return "名称未知"
    return rendered


def _template(template: Any, variables: dict[str, Any], r: Renderer) -> str | None:
    if not isinstance(template, str):
        return None
    missing: list[str] = []
    try:
        renderer = render_icu if re.search(r"\{\w+,\s*(?:select|plural),", template) else render_smart
        result = renderer(template, variables, missing)
    except (ValueError, IndexError, TypeError):
        return None
    if missing or "{" in result or "}" in result:
        return None
    return r.text.prose(strip_markup(result, r.lang))


def _rest_description(option_id: str, template: Any, r: Renderer) -> str | None:
    """只渲染无缺失变量的静态选项，不猜测条件分支。"""
    rendered = _template(template, {}, r)
    if rendered is None:
        note_fallback("rest_option_description", entity=option_id, detail="missing public template variables")
    return rendered


def _rest_values(env: SpireEnv, idx: int, option_id: str) -> tuple[int, int | None]:
    """在克隆上取公开确定结果；不查询奖励、库存、未来页面或 RNG。"""
    rm = env.rm
    if rm is None:
        raise RuntimeError("请先调用 SpireEnv.reset()")
    clone = env.clone()
    assert clone.rm is not None
    before_hp = rm.current_hp
    before_deck = rm.master_deck_detailed() if option_id == "SMITH" else []
    clone.step({"action": "rest_option", "idx": idx})
    if option_id == "HEAL":
        # compute_rest_site_heal_amount 是核心只读 hook，当前 Python 没有绑定。
        # 只取执行后的生命差，包括截断与 after_rest_site_heal 的公开生命效果。
        note_fallback("rest_heal_clone", entity=option_id, detail="current_hp delta; no public read-only heal binding")
        return clone.rm.current_hp - before_hp, None
    targets = len(clone.rm.smith_options())
    if targets:
        count = 1  # core RunState::do_rest_site_action: request_card_choice(..., 1, 1).
    else:
        # 唯一目标自动升级，不再打开 smith_options。
        after_deck = clone.rm.master_deck_detailed()
        count = sum(not before[1] and after[1] for before, after in zip(before_deck, after_deck))
        targets = count
    note_fallback("smith_count_clone", entity=option_id, detail="public pending targets or automatic upgrade delta")
    return count, targets


def _card(card_id: str, upgraded: bool = False, enchantment: Any = None) -> dict[str, Any]:
    card: dict[str, Any] = {"id": card_id, "upgraded": upgraded}
    if enchantment:
        card["enchantment"], card["enchantment_amount"] = enchantment
    return card


def _cards(options: list[Any], enchantments: list[Any]) -> list[dict[str, Any]]:
    return card_specs(options, enchantments)


def _selection_context(env: SpireEnv, r: Renderer, actions: list[dict[str, Any]]) -> list[str]:
    """当前选牌的公开进度与附魔要求，不重复列出目标牌。"""
    rm = env.rm
    if rm is None:
        raise RuntimeError("环境尚未 reset，无法渲染战略局面")
    kinds = {a["action"] for a in actions}
    if "remove_deck_card" in kinds:
        return [r.tr(f"还需移除{rm.pending_deck_removals}张", f"Remaining removals: {rm.pending_deck_removals}")]
    if "upgrade_deck_card" in kinds:
        return [r.tr(f"还需升级{rm.pending_deck_upgrades}张", f"Remaining upgrades: {rm.pending_deck_upgrades}")]
    if kinds & {"transform_deck_card", "confirm_deck_selection"}:
        if rm.pending_claws_select:
            return [r.tr(f"最多{rm.claws_select_max}张；已选{rm.claws_select_picked}张",
                         f"Up to {rm.claws_select_max}; selected {rm.claws_select_picked}")]
        return [r.tr(f"还需变化{rm.pending_deck_transforms}张", f"Remaining transforms: {rm.pending_deck_transforms}")]
    if "grant_deck_card" in kinds:
        return [r.tr(f"还需至少{rm.pending_card_grant_min}张，最多{rm.pending_card_grants}张",
                     f"Remaining: at least {rm.pending_card_grant_min}, up to {rm.pending_card_grants}")]
    if "enchant_deck_card" in kinds:
        return [_public_name("enchantments", rm.pending_enchantment or "?", r), r.tr(
            f"剩余{rm.pending_deck_enchants}张；" + ("可提前结束" if rm.pending_enchant_optional else "必须选择"),
            f"Remaining: {rm.pending_deck_enchants}; " + ("optional" if rm.pending_enchant_optional else "mandatory"))]
    return []


def _selection(env: SpireEnv, r: Renderer, deck: list[dict[str, Any]], actions: list[dict[str, Any]]) -> list[str] | None:
    """抢占当前 phase 的交互选择，索引保持为模拟器的候选索引。"""
    rm = env.rm
    if rm is None:
        raise RuntimeError("环境尚未 reset，无法渲染战略局面")
    kinds = {a["action"] for a in actions}
    if env.mode == "agent":
        from sim.deck_choices import TARGET_PURPOSES, target_choices
        from sim.observation import ObservationBuilder

        if kinds & (TARGET_PURPOSES.keys() - {"shop_remove_card"}):
            builder = ObservationBuilder(r.lang, r.text.names)
            groups, _ = target_choices(env, deck, actions, builder._card, lang=r.lang)
            if kinds & {"smith_card", "upgrade_deck_card"}:
                note_fallback("upgrade_preview_static", detail="master deck exposes no permanent instance values or upgrade level")
            rows = _selection_context(env, r, actions)
            for group in groups:
                rows.append(
                    f"{group['purpose']} {group['index']}: {group['name']}；"
                    + r.tr(f"数量{group['count']}；代表编号{group['representative_index']}；",
                           f"Count {group['count']}; Representative index {group['representative_index']}; ")
                    + r.tr(f"牌组编号{group['deck_indices']}；费用{group['cost']}；",
                           f"Deck indices {group['deck_indices']}; Cost {group['cost']}; ")
                    + group["description"]
                )
                if "after_upgrade" in group:
                    after = group["after_upgrade"]
                    rows.append(r.tr("升级后：", "After upgrade: ") + after["name"] +
                                r.tr(f"；费用{after['cost']}；", f"; Cost {after['cost']}; ") + after["description"])
            if "confirm_deck_selection" in kinds:
                rows.append(r.tr("确认已选牌", "Confirm selected cards"))
            return r.section(r.tr("目标牌组", "Target groups"), rows)
    pool: list[dict[str, Any]]
    title: str
    kind: str
    extra = _selection_context(env, r, actions)
    if "remove_deck_card" in kinds:
        title, kind = r.tr("移除牌", "Remove cards"), "remove_deck_card"
        pool = _cards(rm.card_removal_options(), rm.card_removal_option_enchantments())
    elif "upgrade_deck_card" in kinds:
        title, kind = r.tr("升级牌", "Upgrade cards"), "upgrade_deck_card"
        pool = [deck[i] for i in rm.upgrade_select_deck_indices()]
    elif kinds & {"transform_deck_card", "confirm_deck_selection"}:
        title, kind = r.tr("变化牌", "Transform cards"), "transform_deck_card"
        pool = [deck[i] for i in rm.transform_select_deck_indices()]
    elif "enchant_deck_card" in kinds:
        title, kind = r.tr("附魔牌", "Enchant cards"), "enchant_deck_card"
        pool = [deck[i] for i in rm.enchant_select_deck_indices()]
    elif "grant_deck_card" in kinds:
        title, kind = r.tr("获得牌", "Choose cards to gain"), "grant_deck_card"
        pool = _cards(rm.card_grant_options(), rm.card_grant_option_enchantments())
        extra = [r.tr(f"还需至少{rm.pending_card_grant_min}张，最多{rm.pending_card_grants}张",
                      f"Remaining: at least {rm.pending_card_grant_min}, up to {rm.pending_card_grants}")]
    elif "potion_swap" in kinds:
        potion = r.text.entity("potions", rm.pending_potion_swap)
        options = [r.tr("待获得药水", "Offered potion") + "：" + potion]
        for action in actions:
            slot = action["discard_slot"]
            options.append(r.tr("放弃新药水", "Decline new potion") if slot is None else
                           r.tr(f"替换药水槽{slot}", f"Replace potion slot {slot}"))
        return r.section(r.tr("药水交换", "Potion swap"), options)
    elif "smith_card" in kinds:
        title, kind = r.tr("锻造选牌", "Smith selection"), "smith_card"
        pool = _cards([(cid, False) for cid in rm.smith_options()], rm.smith_option_enchantments())
    else:
        return None
    for action in actions:
        if action["action"] == "confirm_deck_selection":
            extra.append(r.tr("确认已选牌", "Confirm selected cards"))
        elif action["action"] == kind:
            idx = action["idx"]
            extra.append(f"{idx}: {r.text.card(pool[idx])}" if idx < len(pool) else
                         f"{idx}: " + r.tr("确认选牌", "Confirm selection"))
    return r.section(title, extra)


def _map(env: SpireEnv, r: Renderer) -> list[str]:
    rm = env.rm
    if rm is None:
        raise RuntimeError("环境尚未 reset，无法渲染战略局面")
    visible = env.visible_map()
    if not visible:
        return r.section(r.tr("地图", "Map"), [r.tr("当前地图不可用", "Current map unavailable")])
    types = {"Monster": ("普通战斗", "Monster"), "Elite": ("精英", "Elite"), "Boss": ("首领", "Boss"),
             "Shop": ("商店", "Shop"), "RestSite": ("篝火", "Rest site"), "Treasure": ("宝箱", "Treasure"),
             "Unknown": ("未知", "Unknown"), "Ancient": ("先古之民", "Ancient"), "Unassigned": ("未知", "Unknown")}
    rows = []
    coord = visible.get("current_coord")
    if coord:
        rows.append(r.tr("当前位置", "Current coordinate") + f"：({coord['col']},{coord['row']})")
    for row in visible["rows"]:
        for node in row:
            label = r.tr(*types.get(node["type"], ("未知节点", "Unknown node")))
            flags = []
            if node["current"]:
                flags.append(r.tr("当前", "current"))
            if node["visited"]:
                flags.append(r.tr("已访问", "visited"))
            children = ", ".join(f"({c['col']},{c['row']})" for c in node["children"])
            rows.append(f"({node['col']},{node['row']}) {label}" +
                        (f" [{', '.join(flags)}]" if flags else "") + f" → {children or '—'}")
    for key, zh, en in (("boss", "本幕首领", "Act boss"), ("second_boss", "本幕第二首领", "Second act boss")):
        boss = visible.get(key)
        if boss:
            label = _public_name("encounters", boss["id"], r) if boss.get("id") else r.tr("身份未知", "Identity unknown")
            rows.append(r.tr(zh, en) + f"：({boss['col']},{boss['row']}) {label}")
    return r.section(r.tr("当前幕地图（坐标为列、行）", "Current act map (column, row)"), rows)


def _event(env: SpireEnv, r: Renderer, actions: list[dict[str, Any]]) -> list[str]:
    rm = env.rm
    if rm is None:
        raise RuntimeError("环境尚未 reset，无法渲染战略局面")
    name = rm.current_event_name()
    title = _public_name("events", name, r) if name else r.tr("未知事件", "Unknown event")
    infos = rm.event_option_infos(masked=True) or []
    enabled = {a["idx"] for a in actions if a["action"] == "event_choice"}
    lines = [title]
    neow = rm.neow_offers() if name == "Neow" else None
    for idx, raw in enumerate(infos):
        # 不使用克隆执行得出的 *_delta、*_gained/lost 等预览结果。
        info = {field: raw.get(field) for field in _EVENT_FIELDS}
        if neow and idx < len(neow):
            text = r.text.entity("relics", neow[idx])
        else:
            base = info["loc_key"] or ""
            table = _localization(r.lang, "events")
            variables = {key: _var(value, r) for key, value in (info["vars"] or {}).items()}
            # SpireEnv 的 RunManager 是单人环境；这是公开模式常量，非缺失条件的猜测。
            variables["IsMultiplayer"] = False
            title_variables = {**variables, **{key: _var(value, r) for key, value in (info["title_vars"] or {}).items()}}
            label = _template(_lookup(table, base + ".title"), title_variables, r) if base else None
            description = _template(_lookup(table, base + ".description"), variables, r) if base else None
            if label is None:
                note_fallback("event_option_label", entity=base, detail="masked engine label")
                label = _template(info["label"], title_variables, r) or r.tr("选项", "Option")
            if description is None:
                note_fallback("event_option_description", entity=base, detail="masked engine static description")
                description = _template(info["description"], variables, r) or r.tr("效果未知", "Unknown effect")
            text = r.text.prose(label) + "：" + r.text.prose(description)
        lines.append(f"{idx}: {text}" + ("" if idx in enabled else r.tr("（不可选）", " (unavailable)")))
    if not infos:
        lines.append(r.tr("无可用事件选项", "No event options available"))
    return r.section(r.tr("事件", "Event"), lines)


def _rewards(env: SpireEnv, r: Renderer, actions: list[dict[str, Any]]) -> list[str]:
    rm = env.rm
    if rm is None:
        raise RuntimeError("环境尚未 reset，无法渲染战略局面")
    kinds = {a["action"] for a in actions}
    if "reclaim_stolen_card" in kinds:
        card_id, upgraded, enchantment = rm.stolen_card_reward()
        return r.section(r.tr(STOLEN_CARD_REWARD_ZH, STOLEN_CARD_REWARD_EN), [
            r.text.card(_card(card_id, upgraded, enchantment)),
            r.tr(SKIP_STOLEN_CARD_ZH, "Skip (the card stays out of your deck)"),
        ])
    if "pick_relic_reward" in kinds or "skip_relic" in kinds:
        ids = rm.relic_reward_ids()
        if not ids:
            note_fallback("relic_reward", detail="current relic identity unavailable")
        lines = [r.text.entity("relics", ids[0])] if ids else [r.tr("遗物身份未知", "Unknown relic")]
        if "skip_relic" in kinds:
            lines.append(r.tr("可跳过", "May skip"))
        return r.section(r.tr("当前遗物奖励", "Current relic reward"), lines)
    bundles = rm.card_reward_bundles()
    if bundles is not None:
        lines = []
        for i, bundle in enumerate(bundles):
            cards = [_card(cid) for cid in bundle]
            lines.append(f"{i}: " + r.pile(cards))
            lines.extend("  " + r.text.card(card) for card in {card["id"]: card for card in cards}.values())
        return r.section(r.tr("选择牌包", "Choose a card bundle"), lines)
    ids = rm.card_reward_option_ids()
    upgrades = rm.card_reward_option_upgraded()
    enchantments = rm.card_reward_option_enchantments()
    pool = [_card(cid, upgrades[i] if i < len(upgrades) else False,
                  enchantments[i] if i < len(enchantments) else None) for i, cid in enumerate(ids)]
    lines = [f"{i}: {r.text.card(card)}" for i, card in enumerate(pool)]
    if any(a["action"] == "pick_card_reward" and a["idx"] is None for a in actions):
        lines.append(r.tr("可跳过", "May skip"))
    if "sacrifice_card_reward" in kinds:
        lines.append(r.tr("可献祭本次卡牌奖励", "May sacrifice this card reward"))
    return r.section(r.tr("选牌" if rm.card_offer_choose_screen else "卡牌奖励",
                          "Choose a card" if rm.card_offer_choose_screen else "Card reward"), lines)


def _shop(env: SpireEnv, r: Renderer, actions: list[dict[str, Any]]) -> list[str]:
    rm = env.rm
    if rm is None:
        raise RuntimeError("环境尚未 reset，无法渲染战略局面")
    inventory = rm.shop_inventory()
    if not inventory:
        note_fallback("shop_inventory", detail="current inventory unavailable")
        return r.section(r.tr("商店", "Shop"), [r.tr("库存未知", "Unknown inventory")])
    legal = {(a["action"], a.get("idx")) for a in actions}
    lines = []
    for field, kind, action in (("cards", "cards", "shop_buy_card"), ("relics", "relics", "shop_buy_relic"),
                                ("potions", "potions", "shop_buy_potion")):
        for entry in inventory[field]:
            idx = entry["idx"]
            prefix = r.tr({"cards": "卡牌", "relics": "遗物", "potions": "药水"}[kind], kind)
            if not entry["available"]:
                lines.append(f"{prefix} {idx}: " + r.tr("已售罄", "Sold out"))
                continue
            text = r.text.card(_card(entry["id"], entry.get("upgraded", False))) if kind == "cards" else r.text.entity(kind, entry["id"])
            flags = []
            if entry.get("on_sale"):
                flags.append(r.tr("特价", "sale"))
            if (action, idx) not in legal:
                flags.append(r.tr("当前不可购买", "currently unavailable to buy"))
            lines.append(f"{prefix} {idx}: {text}；" + r.tr(f"价格{entry['price']}", f"Price {entry['price']}") +
                         (f" [{', '.join(flags)}]" if flags else ""))
    lines.append(r.tr(f"移除牌价格{inventory['removal_cost']}；", f"Card removal price {inventory['removal_cost']}; ") +
                 (r.tr("已使用", "used") if inventory["removal_used"] else r.tr("未使用", "unused")))
    removable = [str(a["deck_idx"]) for a in actions if a["action"] == "shop_remove_card"]
    if removable:
        lines.append(r.tr("可移除的牌组下标", "Removable deck indices") + "：" + ", ".join(removable))
    if any(a["action"] == "leave_shop" for a in actions):
        lines.append(r.tr("可离开商店", "May leave the shop"))
    return r.section(r.tr("商店", "Shop"), lines)


def strategy_lines(
    env: SpireEnv, r: Renderer, *, include_deck: bool = True, include_resources: bool = True,
) -> list[str]:
    """公共资源 + 当前决策屏；共享观察已有根层牌组时可省略完整牌组。"""
    rm = env.rm
    if rm is None:
        raise RuntimeError("环境尚未 reset，无法渲染战略局面")
    actions = env.legal_actions()  # 由环境负责把当前事件落地，不在渲染中另行采样。
    deck = _cards(rm.master_deck_detailed(), rm.master_deck_enchantments())
    lines = [r.tr(f"生命 {rm.current_hp}/{rm.max_hp}；金币 {rm.gold}",
                  f"HP {rm.current_hp}/{rm.max_hp}; Gold {rm.gold}")] if include_resources else []
    if include_deck:
        from sim.observation import ObservationBuilder

        deck_lines = []
        for entry in ObservationBuilder(r.lang, r.text.names)._deck(deck):
            indices = entry["index"]
            first = indices[0] if isinstance(indices, list) else indices
            count = r.tr(f"；数量{entry['count']}", f"; Count {entry['count']}") if "count" in entry else ""
            deck_lines.append(f"{indices}: {r.text.card(deck[first])}{count}")
        lines += r.section(r.tr("牌组（下标从0开始）", "Deck (zero-based indices)"), deck_lines)
    if include_resources:
        lines += r.section(r.tr("遗物", "Relics"), [r.text.entity("relics", relic) for relic in rm.relics()])
        lines += r.section(r.tr(f"药水（容量{rm.max_potion_slots()}）", f"Potions ({rm.max_potion_slots()} slots)"),
                           [f"{i}: {r.text.entity('potions', potion)}" for i, potion in enumerate(rm.potions())])
    selection = _selection(env, r, deck, actions)
    if selection is not None:
        return lines + selection
    phase = env.phase
    if phase == "map_choice":
        return lines + _map(env, r)
    if phase == "event":
        return lines + _event(env, r, actions)
    if phase == "card_reward":
        return lines + _rewards(env, r, actions)
    if phase == "boss_relic":
        return lines + r.section(r.tr("选择遗物", "Choose a relic"),
                                 [f"{i}: {r.text.entity('relics', relic)}" for i, relic in enumerate(rm.boss_relic_options())])
    if phase == "shop":
        return lines + _shop(env, r, actions)
    if phase == "rest_site":
        legal = {a["idx"] for a in actions if a["action"] == "rest_option"}
        options = []
        for idx, (option_id, enabled) in enumerate(rm.rest_site_options()):
            row = _localization(r.lang, "rest_site_ui").get(f"OPTION_{option_id}", {})
            name = row.get("name") or r.tr("未知选项", "Unknown option")
            if option_id == "HEAL" and enabled and idx in legal:
                hp_delta, _ = _rest_values(env, idx, option_id)
                description = r.tr(f"休息后生命增加{hp_delta}点。", f"HP increases by {hp_delta} after resting.")
            elif option_id == "SMITH":
                count, targets = _rest_values(env, idx, option_id) if enabled and idx in legal else (0, 0)
                from sim.strategic_tool_view import smith_description
                assert targets is not None
                description = smith_description(count,targets,r.lang)
            else:
                description = _rest_description(option_id, row.get("description" if enabled else "descriptionDisabled"), r)
            options.append(f"{idx}: {r.text.prose(name)}；" +
                           (description if description is not None else r.tr("效果未知", "Unknown effect")) +
                           ("" if enabled and idx in legal else r.tr("（不可选）", " (unavailable)")))
        if any(a["action"] == "leave_shop" for a in actions):
            options.append(r.tr("可离开篝火", "May leave the rest site"))
        return lines + r.section(r.tr("篝火", "Rest site"), options)
    if phase == "treasure":
        if any(a["action"] == "pick_relic_reward" for a in actions):
            return lines + r.section(r.tr("宝箱", "Treasure"), [r.text.entity("relics", rm.treasure_relic())])
        return lines + r.section(r.tr("宝箱", "Treasure"), [r.tr("打开宝箱", "Open the chest")]
                                 if any(a["action"] == "collect_treasure" for a in actions) else [])
    if phase == "run_over":
        return lines + [r.tr("本局胜利", "Run won") if rm.player_won else r.tr("本局结束：未获胜", "Run over: not won")]
    note_fallback("strategic_phase", entity=phase)
    return lines + [r.tr("当前阶段未知", "Unknown current phase")]
