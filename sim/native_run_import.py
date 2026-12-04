"""原生公开状态导入真实Rust RunManager；用于独立页面对拍。"""

from __future__ import annotations

from importlib import import_module
from typing import Any, cast

from sim.env import SpireEnv
from sim.native_strategic import NativeStrategicAdapter


class NativeRunImportError(ValueError):
    pass


def import_native_run(
    row: dict[str, Any],
    adapter: NativeStrategicAdapter,
    *,
    visited: tuple[tuple[int, int], ...] = (),
    pre_room_checkpoint: dict[str, Any] | None = None,
) -> SpireEnv:
    occupied=[index for index,potion in enumerate(row['state']['run']['potions']) if potion is not None]
    if occupied != list(range(len(occupied))):
        raise NativeRunImportError('Rust药栏不保留中间空槽，不能无损恢复原生栏位引用')
    engine: Any = import_module("sts2_rs")
    role = {"DEFECT": "Defect", "REGENT": "Regent", "SILENT": "Silent"}[
        row["character"]
    ]
    player_choices = bool(row.get('tool_mode') or row['decision']=='REWARDS') or any(
        choice[0] in {"potion", "discard_potion"} for choice in row["state"]["choices"]
    )
    env = SpireEnv().reset(
        0, role, row["ascension"], mode="agent", player_choices=player_choices
    )
    rm = engine.RunManager(
        string_seed=row["seed"],
        character=role,
        ascension_level=row["ascension"],
        neow_start=False,
        game_version="v0.111.0",
        mode="agent",
        player_choices=player_choices,
    )
    env.rm = rm
    cast(Any,env).strategic_tool_mode=bool(row.get('tool_mode'))
    if pre_room_checkpoint is not None:
        saved = pre_room_checkpoint["run_save"]
        player = saved["players"][0]
        relics = [relic["id"].rsplit(".", 1)[-1] for relic in player["relics"]]
        cards = [
            {
                "id": card["id"].rsplit(".", 1)[-1],
                "upgraded": bool(
                    card.get("current_upgrade_level", card.get("upgrade_level", 0))
                ),
            }
            for card in player["deck"]
        ]
        rm.debug_set_loadout(relics=relics)
        missing = rm.debug_set_master_deck(cards)
        if missing:
            raise NativeRunImportError("进房前存档含Rust未知卡牌:" + str(missing))
        rm.set_player(
            hp=player["current_hp"], max_hp=player["max_hp"], gold=player["gold"]
        )
        rm.debug_restore_potion_capacity(player["max_potion_slot_count"])
        if (rm.current_hp, rm.max_hp, rm.gold) != (
            player["current_hp"],
            player["max_hp"],
            player["gold"],
        ):
            raise NativeRunImportError("进房前存档的玩家字段恢复不一致")
        # 从存档恢复入场后，用房间实际结束时的公开快照覆盖已发生的变化。
        # 不恢复私有随机流；这里核对战略页，不重放房间随机效果或战斗。
    run = row["state"]["run"]
    details = row["public_details"]
    rm.debug_set_loadout(relics=run["relics"])
    card_specs = [
        adapter.raw_card(card, details["deck"][i]) for i, card in enumerate(run["deck"])
    ]
    unknown = rm.debug_set_master_deck(card_specs)
    if unknown:
        raise NativeRunImportError("Rust不识别主牌组卡牌:" + str(unknown))
    rm.debug_clear_pending_choices()
    counters = {
        relic["id"]: relic["DisplayAmount"]
        for relic in details["relics"]
        if relic.get("ShowCounter")
        and not relic.get("IsMelted")
        and not relic.get("IsWax")
    }
    rm.debug_restore_visible_relic_counters(list(counters.items()))
    env._compact_relic_counts = counters
    env._offpath_flights_used = (
        3 - counters.get("WINGED_BOOTS", 0) if "WINGED_BOOTS" in run["relics"] else 0
    )
    rm.set_player(hp=run["hp"], max_hp=run["max_hp"], gold=run["gold"])
    rm.debug_restore_potion_capacity(run["potion_slots"])
    rm.debug_set_potion_state([p for p in run["potions"] if p])
    if rm.max_potion_slots() != run["potion_slots"]:
        raise NativeRunImportError("药水栏位数量无法还原")
    if not hasattr(rm, "debug_restore_card_rarity_offset"):
        raise NativeRunImportError("Rust绑定缺公开稀有牌修正值恢复接口")
    rm.debug_restore_card_rarity_offset(details["rare_card_offset"])
    if odds := details.get("potion_reward_odds"):
        if not hasattr(rm, "debug_restore_potion_reward_odds"):
            raise NativeRunImportError("Rust绑定缺公开药水概率恢复接口")
        rm.debug_restore_potion_reward_odds(odds[0])
    coordinate = run["coord"]
    if coordinate is None:
        raise NativeRunImportError("中段状态缺少当前位置")
    r, c = coordinate
    rm.debug_place_on_map(
        row["map"]["act"] + 1, c, r, list(visited), r + 1, run["floor"] - 1
    )
    room_type = {
        "Monster": "monster",
        "Elite": "elite",
        "Boss": "boss",
        "Merchant": "shop",
        "Event": "event",
        "RestSite": "rest_site",
        "Treasure": "treasure",
        "Ancient": "event",
    }.get(run["room"])
    if room_type:
        rm.debug_set_room_type(room_type)
    decision = row["decision"]
    choices = row["state"]["choices"]
    if decision == "MAP":
        pass
    elif decision=='REWARDS' or decision=='CARD_REWARD' and row.get('tool_mode') and details.get('reward_items'):
        from sim.native_reward_menu import KINDS, native_reward_rows
        if not hasattr(rm,'debug_restore_reward_menu'):
            raise NativeRunImportError('隔离Rust缺少已生成奖励页导入接口')
        if not details.get('reward_can_leave',True):
            raise NativeRunImportError('不可跳过的奖励集合尚无独立恢复接口')
        source=native_reward_rows(details,adapter.raw_card)
        if any(item['group']>=0 for item in source):
            raise NativeRunImportError('互斥奖励集合尚无独立恢复接口')
        kinds={kind:native for native,kind in KINDS.items()}
        rows: list[dict[str,Any] | None]=[None]*(1+max((item['slot'] for item in details.get('reward_items',[])),default=-1))
        for item in source:
            rows[item['slot']]={**item,'kind':kinds[item['kind']]}
        rm.debug_restore_reward_menu(rows)
        if decision=='CARD_REWARD':
            raise NativeRunImportError('Rust奖励目录只支持直接选牌，无法无损恢复已打开牌组的中间选择页')
    elif decision == "CARD_REWARD":
        cards = []
        for i, choice in enumerate(choices):
            if choice[0] == "card_reward":
                cards.append(
                    adapter.raw_card(
                        {"id": choice[1], "up": choice[2]},
                        details["choices"][i].get("a"),
                    )
                )
        rm.debug_open_card_offer(
            cards, can_skip=any(c[0] == "card_alt" and "SKIP" in c[1] for c in choices)
        )
    elif decision == "REST_SITE":
        rm.debug_enter_rest_site()
    elif decision == "SHOP":
        inventory = {"cards": [], "relics": [], "potions": []}
        fields = {"CARD": "cards", "RELIC": "relics", "POTION": "potions"}
        for item in row["observation"]["extra"]["shop"]["items"]:
            kind = item["k"]
            if kind == "REMOVAL":
                inventory["removal_cost"] = item["cost"]
                inventory["removal_used"] = item.get("used", False)
            else:
                target = {
                    "id": item["id"] if item["stock"] else None,
                    "price": item["cost"],
                }
                inventory[fields[kind]].append(target)
        failures = rm.debug_open_shop(inventory)
        if failures:
            raise NativeRunImportError("商店价格无法无损恢复:" + str(failures))
    elif decision == "CARD_SELECT":
        info = details.get("select_info") or {}
        method = (info.get("method") or "").lower()
        minimum, maximum = info.get("min", 1), info.get("max", 1)
        if "upgrade" in method:
            rm.debug_queue_deck_upgrades(maximum)
        elif "removal" in method:
            rm.debug_queue_deck_removals(maximum)
        elif "transform" in method:
            rm.debug_queue_deck_transforms(maximum)
        elif "enchant" in method:
            enchantment = info.get("enchantment") or {}
            if not enchantment:
                raise NativeRunImportError("附魔选择缺少附魔对象")
            kinds = {
                detail["a"]["Type"].lower()
                for detail in details["choices"]
                if detail.get("a") and detail["a"].get("Type")
            }
            card_type = (
                next(iter(kinds))
                if len(kinds) == 1 and kinds <= {"attack", "skill", "power"}
                else None
            )
            rm.debug_queue_deck_enchant(
                enchantment["id"],
                amount=enchantment.get("Amount", 1),
                optional=minimum == 0,
                count=maximum,
                card_type=card_type,
            )
        else:
            raise NativeRunImportError("选牌用途未恢复:" + method)
    elif decision == "EVENT":
        rm.debug_enter_event(details["context"])
    else:
        raise NativeRunImportError("界面导入接口尚未恢复:" + decision)
    # 放置到地图或切幕会重置飞鞋用量，最后恢复公开计数。
    rm.debug_restore_visible_relic_counters(list(counters.items()))
    env._ancient_entries = {}
    env._remember_ancient_entry()
    return env
