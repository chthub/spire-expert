"""唯一的玩家可见状态层。JSON 和纯文本仅序列化这里生成的同一份数据。

只抽取白名单字段，不暴露原始状态、未来房间、实体 ID 或未知抽牌顺序。
本模块不负责排版，不因外部格式不同而改变字段、类型、精度或信息量。
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from sim.deck_choices import target_choices, visible_key
from sim.display_context import _CHARACTERS, DisplayContext
from sim.env import GAME_VERSION, POTION_SIDE_ACTIONS, Action, SpireEnv, _backend
from sim.map_forecast import forward_overview
from sim.map_view import map_presentation, public_map_from_visible, stable_map_encoding
from sim.mapfmt import Coord, PublicMap, room_label
from sim.route_text import normalize_route_scalars
from sim.routes import route_view
from sim.visible_context import visible_context

# 内部结构用固定字段，最后统一翻译；未知字段拒绝输出，防止内部状态混入 JSON。
_FIELDS = {
    "version": "游戏版本", "phase": "当前阶段", "act_number": "幕数", "act_name": "地图名称",
    "character": "角色", "map_changes": "地图变化", "map_scope": "地图范围",
    "forward_overview": "前方概况",
    "floor": "层数", "ascension": "进阶", "map": "地图", "bosses": "本幕最终Boss",
    "name": "名称", "position": "位置", "column": "列", "row": "行", "current_room": "当前房间",
    "second_boss": "第二Boss", "warnings": "核验提示", "player": "玩家", "hp": "生命",
    "max_hp": "最大生命", "gold": "金币", "block": "格挡", "energy": "能量",
    "energy_per_turn": "每回合能量", "stars": "星星", "potions": "药水", "slot": "槽位",
    "potion_slots": "药水容量", "relics": "遗物", "buffs": "增益", "debuffs": "减益",
    "other_effects": "其他状态", "note": "说明", "type": "类型", "rarity": "稀有度",
    "description": "效果说明", "amount": "层数", "display_amount": "图标数值", "visible_count": "可见计数",
    "keywords": "关键词", "is_wax": "蜡制", "is_melted": "已熔化", "passive": "被动数值", "evoke": "激发数值",
    "upgraded": "已升级", "cost": "费用", "cost_basis": "费用依据", "star_cost": "星星费用",
    "per_target_damage": "各目标每击伤害", "target": "敌人编号", "damage": "伤害",
    "index": "编号", "count": "数量", "hand": "手牌", "deck": "牌组", "draw_pile": "抽牌堆",
    "discard_pile": "弃牌堆", "exhaust_pile": "消耗堆", "known_top": "已知牌顶",
    "known_bottom": "已知牌底", "turn": "回合", "enemies": "敌人", "out_of_combat": "已离场",
    "intents": "意图", "hits": "次数", "per_hit": "每击伤害", "total_damage": "合计伤害",
    "total_intent_damage": "总意图伤害（未扣格挡）",
    "orbs": "充能球", "orb_slots": "充能球槽位", "osty": "奥斯提", "alive": "存活",
    "pending_choice": "待选择", "purpose": "用途", "min_select": "最少选择", "max_select": "最多选择",
    "picked": "已选编号（按选择顺序）",
    "can_skip": "可跳过", "options": "选项", "decision": "当前决策", "page_text": "页面说明",
    "target_options": "目标牌组", "representative_index": "代表编号",
    "deck_indices": "牌组编号", "after_upgrade": "升级后", "offered_potion": "待获得药水",
    "upgrade_changes": "升级变化", "removed_fields": "移除字段",
    "planned_route": "当前计划路线", "reachable_nodes": "可达路线", "flight_charges_left": "飞鞋剩余次数",
    "children": "后续节点", "visited": "已访问", "current": "是否当前位置",
    "native_routes": "原生路线", "route_candidates": "路线候选", "route_syntax": "路线语法",
    "stage": "阶段", "lines": "表达式行", "expression": "表达式", "room_counts": "房间计数",
    "path_count": "实际路径数", "flight_range": "飞行次数范围", "route_note": "路线说明",
    "campfires": "篝火", "elites": "精英", "shops": "商店", "unknowns": "问号", "combats": "普通战斗",
    "bundles": "牌包", "price": "价格", "available": "未售罄",
    "can_buy": "可购买", "on_sale": "特价", "cards": "卡牌", "stolen_cards": "被偷走的牌", "removal_cost": "移除牌价格",
    "removal_used": "已使用移除", "removable_indices": "可移除牌组编号", "can_leave": "可离开",
}
_PHASES = {
    "combat": ("战斗", "Combat"), "map_choice": ("地图选路", "Map choice"),
    "card_reward": ("奖励", "Reward"), "event": ("事件", "Event"), "shop": ("商店", "Shop"),
    "rest_site": ("篝火", "Rest site"), "boss_relic": ("遗物选择", "Relic choice"),
    "treasure": ("宝箱", "Treasure"), "run_over": ("本局结束", "Run over"),
}


MAP_LAYOUTS = ("full", "brief", "compact")


def _map_last(state: dict[str, Any], *, lang: str = "zhs") -> dict[str, Any]:
    """brief 的离线可比顺序：地图相关字段整体后置，不改内容。"""
    keys = ("路线语法", "地图", "地图变化") if lang == "zhs" else ("route_syntax", "map", "map_changes")
    return {key: value for key, value in state.items() if key not in keys} | {
        key: state[key] for key in keys if key in state
    }


def _representative_action(action: Action, aliases: tuple[tuple[Action, Action], ...]) -> Action:
    return next((representative for original, representative in aliases if original == action), action)


class ObservationBuilder(DisplayContext):
    """`observe(env)` / `observe_combat(cs)` 是两种格式共用的唯一状态抽取。"""

    _route_aliases: dict[Coord, str] | None = None  # 同次完整主体编码的执行元数据，不进入 snapshot。
    _action_aliases: tuple[tuple[Action, Action], ...] = ()  # 私有执行元数据。
    _action_labels: tuple[tuple[Action, str], ...] = ()  # 原始合法动作到完整中文说明，不进 snapshot。

    def _translate(self, value: Any) -> Any:
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                if key not in _FIELDS:
                    raise ValueError(f"JSON 输出包含未登记字段：{key}")
                label = _FIELDS[key] if self.lang == "zhs" else key
                out[label] = self._translate(item)
            return out
        if isinstance(value, list):
            return [self._translate(item) for item in value]
        return value

    def _card(self, card: dict, **kwargs: Any) -> dict:
        result = dict(self.text.card_data(card, **kwargs))
        # 场景约定已区分战斗实际费用／战斗外牌面费用，不逐牌输出调试标记。
        cost_kind = result.pop("cost_kind", "unverified")
        if cost_kind == "unverified" or result.get("cost") is None:
            result["cost"] = self.tr("未知", "Unknown")
        else:
            printed = self.text.card_data({"id": card.get("id", "?"), "upgraded": bool(card.get("upgraded"))})
            if printed["cost_kind"] == "printed" and printed["cost"] is not None and printed["cost"] != result["cost"]:
                value = printed["cost"]
                result["cost_basis"] = self.tr(f"牌面费用为{value}", f"Printed cost is {value}")
        if not result.get("per_target_damage"):
            result.pop("per_target_damage", None)
        return result

    def _deck(self, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """按完整可见牌面归并牌组，保留原始 master_deck 的全部索引。"""
        groups: dict[str, dict[str, Any]] = {}
        for index, card in enumerate(cards):
            visible = self._card(card)
            visible.pop("index", None)
            # JSON key 保留 bool / int / float 等类型差异，不依赖 dict equality。
            key = visible_key(visible)
            if key not in groups:
                groups[key] = {"index": index, **visible}
                continue
            entry = groups[key]
            if isinstance(entry["index"], int):
                entry["index"] = [entry["index"]]
            entry["index"].append(index)
            entry["count"] = len(entry["index"])
        return list(groups.values())

    def _entity(self, kind: str, item: str | dict, **kwargs: Any) -> dict:
        result = dict(self.text.entity_data(kind, item, **kwargs))
        result.pop("category", None)  # 只用于分组，不能让机器分类字段混进正文。
        if kind in ("relics", "potions", "orbs"):
            result.pop("type", None)  # 外层分组已经说明类别。
        return result

    def _effects(self, powers: list[dict], *, owner: str, on_player: bool) -> dict:
        groups: dict[str, list[dict]] = {"buffs": [], "debuffs": [], "other_effects": []}
        for power in powers:
            result = dict(self.text.entity_data("powers", power, owner=owner, on_player=on_player))
            category = result.pop("category", "other")
            result.pop("type", None)  # 增益／减益／其他状态分组就是类别。
            # 一般力量等图标值就是层数，不重复展示；轨道、缓慢等确有不同值时保留。
            if result.get("display_amount") is None or result.get("display_amount") == result.get("amount"):
                result.pop("display_amount", None)
            field = {"buff": "buffs", "debuff": "debuffs"}.get(category, "other_effects")
            groups[field].append(result)
        return groups

    def _pile(self, cards: list[dict]) -> list[dict]:
        # 不保留输入顺序，也不传递实例 ID、费用或未知堆顶信息。
        counts = Counter((self.text.name("cards", c["id"]), bool(c.get("upgraded"))) for c in cards)
        return [{"name": name, "upgraded": upgraded, "count": count}
                for (name, upgraded), count in sorted(counts.items())]

    def _combat(self, cs: Any) -> dict:
        if cs.game_version != GAME_VERSION:
            raise ValueError(f"JSON 数据库仅支持 {GAME_VERSION}")
        d = _backend().state_to_dict(cs)
        p = d["player"]
        player = {"name": self.tr(*_CHARACTERS[p["class"]]), "hp": p["hp"], "max_hp": p["max_hp"],
                  "gold": p["gold"], "block": p["block"], "energy": p["energy"],
                  "energy_per_turn": p["energy_regen_per_turn"],
                  **self._effects(p["powers"], owner=self.tr("你", "you"), on_player=True),
                  "relics": [self._entity("relics", item) for item in p["relics"]],
                  "potions": [{"slot": i, **self._entity("potions", item)} for i, item in enumerate(p["potions"]) if item]}
        if "potion_slots" in p:
            player["potion_slots"] = p["potion_slots"]
        if p["class"] == "regent" or "stars" in p:
            player["stars"] = p.get("stars", 0)
        if "osty" in p:
            o = p["osty"]
            player["osty"] = {key: o[key] for key in ("hp", "max_hp", "block", "alive")}
        if "orbs" in p:
            player["orb_slots"] = p["orb_slots"]
            player["orbs"] = [{"index": o["index"], **self._entity("orbs", o)} for o in p["orbs"]]
        damage, block = cs.card_damage_preview(), cs.card_block_preview()
        out = {"turn": d["turn"], "player": player, "hand": [
            {"index": i, **self._card(c, in_combat=True, damage=damage[i], block=block[i])}
            for i, c in enumerate(d["deck"]["hand"])
        ]}
        for field in ("draw_pile", "discard_pile", "exhaust_pile"):
            out[field] = self._pile(d["deck"][field])
        for wire, field in (("pinned_top", "known_top"), ("pinned_bottom", "known_bottom")):
            pins = d["deck"].get(wire, [])
            if wire == "pinned_bottom":
                pins = list(reversed(pins))
            if pins:
                draw = d["deck"]["draw_pile"]
                if any(not isinstance(i, int) or not 0 <= i < len(draw) for i in pins):
                    raise ValueError("模拟器提供了无效的已知牌堆位置")
                out[field] = [{"name": self.text.name("cards", draw[i]["id"]), "upgraded": bool(draw[i].get("upgraded"))} for i in pins]
        enemies, total, known = [], 0, True
        telegraphs = cs.telegraph()
        for i, e in enumerate(d["encounter"]):
            metadata = self._entity("monsters", e["kind"])
            name = metadata["name"]
            enemy = {"index": i, "name": name, "hp": e["hp"], "max_hp": e["max_hp"], "block": e["block"],
                     "out_of_combat": bool(e["is_dead"] or e["is_escaped"]),
                     **self._effects(e["powers"], owner=name, on_player=False)}
            if e.get("stolen_cards"):
                # 偷牌能力的悬浮提示是玩家可见信息；只复制名称和升级状态。
                enemy["stolen_cards"] = [{"name": self.text.card_data(c)["name"],
                                          "upgraded": bool(c.get("upgraded"))} for c in e["stolen_cards"]]
            intents = []
            if not enemy["out_of_combat"]:
                for intent in telegraphs[i]:
                    label, amount = self._intent(intent, cs.intent_damage_known)
                    item: dict[str, Any] = {"description": label}
                    if intent["kind"] in ("Attack", "DeathBlow") and amount is not None:
                        item.update(per_hit=intent["effective_amount"], hits=intent.get("times", 1), total_damage=amount)
                    if amount is None:
                        known = False
                    else:
                        total += amount
                    intents.append(item)
            enemy["intents"] = intents
            enemies.append(enemy)
        # 未知不是 0；用直观文字表示，字段名已注明没有扣格挡，不再重复带说明段落。
        out.update(enemies=enemies, total_intent_damage=total if known else self.tr("未知", "Unknown"))
        choice = cs.pending_choice()
        if choice:
            kind = choice["kind"]
            if kind in ("orb_slot", "enemy_target"):
                raise ValueError(f"尚未实现非卡牌选择屏：{kind}")
            purposes = {
                "entropy_transform": ("熵：变化手牌", "Entropy: transform cards in hand"),
                "discard_from_hand": ("弃掉手牌", "Discard from hand"),
                "exhaust_from_hand": ("消耗手牌", "Exhaust from hand"),
                "put_back": ("放回抽牌堆", "Put back into draw pile"),
                "upgrade_in_hand": ("升级手牌", "Upgrade in hand"),
                "add_from_discard_to_hand": ("从弃牌堆加入手牌", "Add from discard pile to hand"),
                "add_from_draw_to_hand": ("从抽牌堆加入手牌", "Add from draw pile to hand"),
            }
            options = []
            for i, option in enumerate(choice["cards"]):
                pile_key = {"hand": "hand", "draw": "draw_pile", "discard": "discard_pile",
                            "exhaust": "exhaust_pile", "play": "play_pile"}.get(option.get("pile", ""))
                pile = d["deck"].get(pile_key, [])
                index = option.get("index")
                if isinstance(index, int) and 0 <= index < len(pile):
                    preview = {"damage": damage[index], "block": block[index]} if pile_key == "hand" else {}
                    item = self._card(pile[index], in_combat=True, **preview)
                else:
                    item = self._card(option)
                options.append({"index": i, **item})
            out["pending_choice"] = {"purpose": self.tr(*purposes.get(kind, ("选择卡牌", "Choose cards"))),
                                     "min_select": choice["min_select"], "max_select": choice["max_select"],
                                     "can_skip": choice["can_skip"], "options": options}
            if "picked" in choice:
                out["pending_choice"]["picked"] = choice["picked"]
        return out

    def _strategy(self, env: SpireEnv, *, compact: bool = False) -> dict:
        from sim.decision_view import (
            STOLEN_CARD_REWARD_EN,
            STOLEN_CARD_REWARD_ZH,
            shop_target_reference,
        )
        from sim.deck_choices import TARGET_PURPOSES
        from sim.render_audit import note_fallback
        from sim.strategic import _card, _cards, _selection_context, strategy_lines

        rm = env.rm
        if rm is None:
            raise RuntimeError("请先调用 SpireEnv.reset()")
        actions = env.legal_actions()
        deck = _cards(rm.master_deck_detailed(), rm.master_deck_enchantments())
        owned = rm.relics()
        relics = [self._entity("relics", item) for item in owned]
        if compact:
            from sim.compact_relics import relic_id

            counts = env.compact_relic_counts(owned)
            for raw, relic in zip(owned, relics, strict=True):
                if (key := relic_id(raw)) in counts:
                    relic["visible_count"] = counts[key]
        player = {"name": self.tr(*_CHARACTERS[env.character.lower()]), "hp": rm.current_hp, "max_hp": rm.max_hp,
                  "gold": rm.gold, "relics": relics,
                  "potions": [{"slot": i, **self._entity("potions", item)} for i, item in enumerate(rm.potions())],
                  "potion_slots": rm.max_potion_slots()}
        out = {"player": player, "deck": self._deck(deck)}
        kinds = {a["action"] for a in actions}
        self._action_aliases = ()
        if env.mode == "agent":
            targets, self._action_aliases = target_choices(env, deck, actions, self._card, lang=self.lang)
        else:
            # parity 保留逐实例动作；只复用公开牌面抽取，不归并或改变合法动作。
            targets = []
            for action in actions:
                if action["action"] not in TARGET_PURPOSES:
                    continue
                groups = target_choices(env, deck, [action], self._card, lang=self.lang)[0]
                if action["action"] == "shop_remove_card":
                    groups = [shop_target_reference(group) for group in groups]
                targets.extend(groups)
        preempt = targets and any(a["action"] in TARGET_PURPOSES and a["action"] != "shop_remove_card" for a in actions)
        if preempt or "confirm_deck_selection" in kinds:
            purposes = list(dict.fromkeys(item["purpose"] for item in targets)) or [self.tr("变化牌", "Transform cards")]
            decision: dict[str, Any] = {"purpose": "／".join(purposes), "target_options": targets}
            context = _selection_context(env, self, actions)
            if context:
                decision["page_text"] = context
            if kinds & {"smith_card", "upgrade_deck_card"}:
                note_fallback("upgrade_preview_static", detail="master deck exposes no permanent instance values or upgrade level")
            out["decision"] = decision
        elif "grant_deck_card" in kinds:
            pool = _cards(rm.card_grant_options(), rm.card_grant_option_enchantments())
            out["decision"] = {
                "purpose": self.tr("获得牌", "Choose cards to gain"),
                "page_text": _selection_context(env, self, actions),
                "options": [{"index": i, **self._card(card)} for i, card in enumerate(pool)],
            }
        elif "potion_swap" in kinds:
            out["decision"] = {"offered_potion": self._entity("potions", rm.pending_potion_swap)}
        elif env.phase == "map_choice":
            pass
        elif env.phase == "treasure" and "pick_relic_reward" in kinds:
            out["decision"] = {"options": [self._entity("relics", rm.treasure_relic())]}
        elif "reclaim_stolen_card" in kinds:
            card_id, upgraded, enchantment = rm.stolen_card_reward()
            out["decision"] = {
                "purpose": self.tr(STOLEN_CARD_REWARD_ZH, STOLEN_CARD_REWARD_EN),
                "options": [self._card(_card(card_id, upgraded, enchantment))],
            }
        elif "leave_rewards" in kinds:
            from sim.reward_menu import menu_lines

            out["decision"] = {
                "purpose": self.tr("自选奖励", "Choose rewards"),
                "page_text": menu_lines(self, rm.reward_menu(), full_belt=len(player["potions"]) >= player["potion_slots"]),
            }
        elif env.phase == "card_reward" and kinds & {"pick_relic_reward", "skip_relic"}:
            ids = rm.relic_reward_ids()
            out["decision"] = {"options": [self._entity("relics", ids[0])] if ids else []}
        elif env.phase == "card_reward":
            bundles = rm.card_reward_bundles()
            if bundles is not None:
                out["decision"] = {"bundles": [[self._card(_card(cid)) for cid in bundle] for bundle in bundles]}
            else:
                ids, upgrades, enchants = rm.card_reward_option_ids(), rm.card_reward_option_upgraded(), rm.card_reward_option_enchantments()
                cards = [_card(cid, upgrades[i] if i < len(upgrades) else False, enchants[i] if i < len(enchants) else None) for i, cid in enumerate(ids)]
                out["decision"] = {"options": [{"index": i, **self._card(c)} for i, c in enumerate(cards)]}
        elif env.phase == "boss_relic":
            out["decision"] = {"options": [{"index": i, **self._entity("relics", item)} for i, item in enumerate(rm.boss_relic_options())]}
        elif env.phase == "shop":
            inventory = rm.shop_inventory() or {}
            legal = {(a["action"], a.get("idx")) for a in actions}
            decision = {}
            for field, kind, action in (("cards", "cards", "shop_buy_card"), ("relics", "relics", "shop_buy_relic"), ("potions", "potions", "shop_buy_potion")):
                items = []
                for item in inventory.get(field, []):
                    row = {"index": item["idx"], "available": item["available"]}
                    if item["available"]:
                        row.update(self._card(_card(item["id"], item.get("upgraded", False))) if kind == "cards" else self._entity(kind, item["id"]))
                        row.update(price=item["price"], can_buy=(action, item["idx"]) in legal)
                        if "on_sale" in item:
                            row["on_sale"] = item["on_sale"]
                    items.append(row)
                if items:
                    decision[field] = items
            for field in ("removal_cost", "removal_used"):
                if field in inventory:
                    decision[field] = inventory[field]
            if targets:
                decision["target_options"] = targets
            if decision:
                out["decision"] = decision
        else:
            lines = strategy_lines(env, self, include_deck=False, include_resources=False)
            if lines:
                out["decision"] = {"page_text": lines}
        return out

    def _current_room(self, env: SpireEnv, visible: dict, graph: PublicMap) -> dict:
        rm = env.rm
        if rm is None:
            raise RuntimeError("请先调用 SpireEnv.reset()")
        room = rm.current_room()
        # 空房间与 (0,0) 不能混淆；不从层数猜地图坐标。
        coord = visible.get("current_coord")
        pair = room.get("map_coord") if room else None
        if pair is not None:
            position = {"column": pair[0], "row": pair[1]}
        else:
            position = {"column": coord["col"], "row": coord["row"]} if coord else None
        types = {"monster": ("普通战斗", "Monster"), "elite": ("精英", "Elite"), "boss": ("首领", "Boss"),
                 "shop": ("商店", "Shop"), "rest_site": ("篝火", "Rest site"), "treasure": ("宝箱", "Treasure"),
                 "event": ("事件", "Event"), "ancient": ("古代之民", "Ancient")}
        label = self.tr(*types.get(room["room_type"], ("未知房间", "Unknown room"))) if room else self.tr("未进入房间", "No room entered")
        location = None
        if position is not None:
            point = (position["column"], position["row"])
            node = graph.nodes.get(point)
            kind = node.kind if node is not None else {
                "monster": "Monster", "elite": "Elite", "boss": "Boss", "shop": "Shop",
                "rest_site": "RestSite", "treasure": "Treasure", "ancient": "Ancient",
            }.get(room["room_type"] if room else "", "Unknown")
            if kind == "Ancient":
                label = self.tr("先古之民", "Ancient")
            location = room_label(kind, point)
        return {"position": location, "type": label}

    def _stable_order(self, state: dict[str, Any]) -> dict[str, Any]:
        """同一份观察的固定无损重排；身份/地图/遗物/牌组在动态状态之前。"""
        remaining = dict(state)
        player = dict(remaining.pop("player", {}))
        mapping = dict(remaining.pop("map", {}))
        ordered: dict[str, Any] = {}
        if "route_syntax" in mapping:
            ordered["route_syntax"] = mapping.pop("route_syntax")
        if "version" in remaining:
            ordered["version"] = remaining.pop("version")
        if "name" in player:
            ordered["character"] = player.pop("name")
        if "ascension" in remaining:
            ordered["ascension"] = remaining.pop("ascension")
        if "map" in state:
            ordered["map"] = {key: mapping.pop(key) for key in (
                "act_number", "act_name", "bosses", "native_routes", "map_scope"
            ) if key in mapping}
        if "relics" in player:
            ordered["relics"] = player.pop("relics")
        if "deck" in remaining:
            ordered["deck"] = remaining.pop("deck")
        if "player" in state:
            ordered["player"] = player
        for key in ("current_room", "planned_route"):
            if key in remaining:
                ordered[key] = remaining.pop(key)
        if mapping:
            ordered["map_changes"] = mapping
        for key in ("floor", "phase"):
            if key in remaining:
                ordered[key] = remaining.pop(key)
        ordered.update(remaining)
        return ordered

    def observe(
        self, env: SpireEnv, *, stable_order: bool = False,
        stable_map: bool = False, map_layout: str = "full", route_plan: Any = None,
        full_plan_map: bool = False, compact_cut: str = "two", compact_two_room: bool = True,
        compact_flight_page: bool = False,
    ) -> dict[str, Any]:
        if map_layout not in MAP_LAYOUTS:
            raise ValueError("map_layout 必须为 full、brief 或 compact")
        if env.rm is None:
            raise RuntimeError("请先调用 SpireEnv.reset()")
        if map_layout == "compact" and not env.in_combat:
            stable_order = True  # 紧凑布局按稳定顺序的中文字段重排。
        if env.game_version != GAME_VERSION:
            raise ValueError(f"JSON 数据库仅支持 {GAME_VERSION}")
        self._route_aliases = None
        self._action_aliases = ()
        self._action_labels = ()
        self._compact_actions = None
        self._compact_variants = {}
        self._compact_ancient_moves = ()
        self._compact_flights = ()
        self._compact_boot_prompt = False
        context = visible_context(env, self.text)
        bosses = []
        for boss in context["bosses"]:
            item = {"name": boss["name"]}
            if boss["slot"] == "second_boss":
                item["second_boss"] = True
            if boss.get("position") is not None:
                item["position"] = room_label("Boss", (boss["position"]["col"], boss["position"]["row"]))
            bosses.append(item)
        visible = env.visible_map() or {}
        graph = public_map_from_visible(visible, context, env.flight_charges_left)
        # 抢占式选牌可能仍处于 map_choice；只在可真实移动时展示选路图。
        route_page = env.phase == "map_choice" and any(a["action"] == "move" for a in env.legal_actions())
        show_routes = map_layout == "full" or route_page
        complete_map = (full_plan_map if map_layout == "compact" else
                        stable_map or map_layout == "brief" and show_routes)
        out: dict[str, Any] = {"version": GAME_VERSION, "phase": self.tr(*_PHASES.get(env.phase, ("未知阶段", "Unknown phase"))),
               "floor": env.floor, "ascension": env.ascension, "current_room": self._current_room(env, visible, graph),
               "map": {"act_number": context["act_number"], "act_name": context["act_name"], "bosses": bosses}}
        if show_routes and map_layout != "compact":
            routes = route_view(env, visible, self.text, public_graph=graph)
            # full 的旧字段顺序保持逐字一致。
            out = {key: value for key, value in out.items() if key != "map"} | {
                "planned_route": routes["planned_route"], "map": out["map"],
            }
        compact_candidates = None
        compact_moves = ()
        full_graph: PublicMap | None = None
        columns: frozenset[int] = frozenset()
        candidate_title = "路线候选"
        # 首次先古选择时，真实移动还未开放；只预览公开入口的普通后继。
        ancient_page = (map_layout == "compact" and full_plan_map and env.phase == "event"
                        and env.rm.map_coord() is None and graph.current in graph.nodes
                        and graph.nodes[graph.current].kind == "Ancient"
                        and any(a["action"] == "event_choice" for a in env.legal_actions()))
        if map_layout == "compact" and (route_page or ancient_page):
            from sim.compact_route_variants import (
                candidate_graph,
                candidate_variant_rows,
                complete_candidates,
                move_targets,
            )
            from sim.compact_view import (
                ACT_CANDIDATES,
                FLIGHT_CANDIDATES,
                REACHABLE_CANDIDATES,
            )
            from sim.mapfmt import terminal_campfire_labels

            full_graph = public_map_from_visible(visible, context, env.flight_charges_left, full=True)
            if ancient_page:
                assert full_graph.current is not None
                moves = tuple({"action": "move", "col": p[0]} for p in full_graph.nodes[full_graph.current].children)
            else:
                moves = tuple(a for a in env.legal_actions() if a["action"] == "move")
            columns = frozenset(a["col"] for a in moves)
            ordinary, flights = move_targets(full_graph, columns, can_fly=env.rm.map_coord() is not None)
            # 末火自动沿唯一普通连线，保留余量；其后唯一的首领连线也自动执行。
            fires = terminal_campfire_labels(full_graph) if full_graph.nodes else {}
            current = full_graph.current
            terminal = (len(ordinary) == 1 and (ordinary[0] in fires
                        or (current is not None and (current in fires or full_graph.nodes[current].kind == "Boss")
                            and full_graph.nodes[ordinary[0]].kind == "Boss")))
            self._compact_boot_prompt = bool(route_page and env.flight_charges_left and not terminal)
            self._compact_flights = tuple(a for a in moves if a["col"] in {p[0] for p in flights}) if not terminal else ()
            first = flights if compact_flight_page else ordinary
            display_graph = candidate_graph(full_graph, first)
            self._compact_variants = complete_candidates(display_graph, full_graph, frozenset(p[0] for p in first),
                                                         cut=compact_cut, two_room=compact_two_room)
            if self._compact_variants:
                compact_candidates = candidate_variant_rows(display_graph, full_graph, self._compact_variants)
                if ancient_page:
                    self._compact_ancient_moves = moves
                candidate_title = (FLIGHT_CANDIDATES if compact_flight_page else
                                   ACT_CANDIDATES if complete_map else REACHABLE_CANDIDATES)
            # 异常公开图若缺少一条完整路线，仍提供引擎的普通移动，不虚构候选。
            selected_cols = {p[0] for p in first}
            compact_moves = tuple(a for a in moves if a["col"] in selected_cols)
            if not compact_flight_page and not compact_moves:
                compact_moves = tuple(a for a in moves if a not in self._compact_flights)
        elif show_routes and (not env.in_combat or complete_map):
            full_graph = public_map_from_visible(visible, context, env.flight_charges_left, full=True) if complete_map else None
            native_encoding = stable_map_encoding(full_graph) if full_graph is not None and full_graph.nodes else None
            if native_encoding is not None:
                self._route_aliases = dict(native_encoding.aliases)
            out["map"].update(map_presentation(graph, lang=self.lang, full_graph=full_graph,
                                               stable_syntax=stable_order or complete_map,
                                               native_encoding=native_encoding))
            if any(r.rsplit(".", 1)[-1] == "WINGED_BOOTS" for r in env.rm.relics()):
                out["map"]["flight_charges_left"] = env.flight_charges_left
        out.update(self._combat(env.combat_state()) if env.in_combat else self._strategy(env, compact=map_layout == "compact"))
        snapshot = self._translate(self._stable_order(out) if stable_order else out)
        if not env.in_combat:
            from sim.decision_view import clean_decision, decision_labels

            raw_actions = env.legal_actions()
            actions = tuple(action for action in raw_actions
                            if _representative_action(action, self._action_aliases) == action)
            rewards = None
            if map_layout == "compact" and any(a["action"] == "leave_rewards" for a in actions):
                rewards = env.rm.reward_menu()
                if rewards == []:
                    actions = tuple(a for a in actions if a["action"] == "leave_rewards")
                elif rewards is not None:
                    if not (any(r["kind"] == "potion" for r in rewards)
                            and len(env.rm.potions()) >= env.rm.max_potion_slots()):
                        actions = tuple(a for a in actions if a["action"] != "discard_potion")
                    if len(rewards) == 1:
                        # 单项已有可跳过动作，与放弃剩余奖励等价。
                        actions = tuple(a for a in actions if a["action"] != "leave_rewards")
            labels = decision_labels(snapshot, actions)
            snapshot, labels = clean_decision(snapshot, actions, labels)
            if self.lang != "zhs":
                # 私有标签接口固定中文；英文公开观察仍使用同一份数值与字段。
                chinese = ObservationBuilder("zhs", self.text.names)
                raw_chinese = chinese._translate(chinese._strategy(env))
                _, labels = clean_decision(raw_chinese, actions, decision_labels(raw_chinese, actions))
            if map_layout == "compact":
                from sim.compact_view import compact_snapshot

                if route_page:
                    kept = compact_moves + tuple(a for a in actions if a["action"] in POTION_SIDE_ACTIONS)
                    actions, labels = kept, tuple(labels[actions.index(a)] for a in kept)
                snapshot, labels, self._compact_actions = compact_snapshot(
                    snapshot, env, self, actions=actions, labels=labels, route_plan=route_plan, reward_items=rewards,
                )
                if compact_candidates is not None:
                    snapshot[candidate_title] = compact_candidates
                    snapshot["当前决策"] = snapshot.pop("当前决策")
                if route_page and not compact_flight_page:
                    assert full_graph is not None
                    from sim.compact_flight_routes import flight_candidate_rows
                    from sim.compact_view import FLIGHT_CANDIDATES

                    if flight_rows := flight_candidate_rows(full_graph, columns):
                        snapshot[FLIGHT_CANDIDATES] = flight_rows
                        snapshot["当前决策"] = snapshot.pop("当前决策")
                self._action_labels = tuple(zip(self._compact_actions, labels, strict=True))
            else:
                self._action_labels = tuple((action, labels[actions.index(
                    _representative_action(action, self._action_aliases)
                )]) for action in raw_actions)
        if map_layout == "brief":
            if not show_routes:
                # helper 已本地化；直接接入同一 snapshot，不再递归翻译其内部字段。
                key = _FIELDS["forward_overview"] if self.lang == "zhs" else "forward_overview"
                snapshot[key] = forward_overview(env, lang=self.lang)
            if stable_order:
                snapshot = _map_last(snapshot, lang=self.lang)
        return normalize_route_scalars(snapshot)

    def observe_combat(self, cs: Any, *, stable_order: bool = False) -> dict[str, Any]:
        """独立战斗输入没有整局地图；不可凭角色或种子猜地图／Boss。"""
        self._route_aliases = None
        self._action_aliases = ()
        self._action_labels = ()
        out = self._combat(cs)
        return self._translate(self._stable_order(out) if stable_order else out)
