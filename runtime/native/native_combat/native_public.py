"""本体公开字段白名单；不调用Rust、不复制随机流或未知抽牌顺序。"""

from __future__ import annotations

import copy
import json

CARD = (
    "id",
    "name",
    "cost",
    "base_cost",
    "persistent_cost",
    "played_cost",
    "stable_cost",
    "type",
    "upgraded",
    "upgrade_level",
    "stats",
    "description",
    "keywords",
    "tinker_time_rider",
    "will_retain",
    "sly_this_turn",
    "can_play",
    "target_type",
    "star_cost",
    "has_star_cost_x",
    "enchantment",
    "affliction",
    "replay_count",
    "public_ref",
    "public_previews",
)
POWER = ("id", "name", "amount", "description")
RELIC = ("id", "name", "description", "counter", "is_wax", "is_melted")
POTION = ("index", "id", "name", "description", "target_type", "can_use")
INTENT = ("type", "damage", "hits", "amount", "description", "target")
UNIT = ("index", "id", "name", "hp", "max_hp", "block", "intends_attack")
PLAYER = (
    "name",
    "hp",
    "max_hp",
    "block",
    "gold",
    "potion_slots",
    "deck_size",
    "cards_played_this_turn",
    "cards_exhausted_this_turn",
    "card_block_gains_this_turn",
    "cards_drawn_this_combat",
    "card_plays_this_combat",
    "cards_exhausted_this_combat",
    "unblocked_hits_this_combat",
    "hp_lost_this_turn",
    "bound_card_played_this_turn",
)
CONTEXT = ("character", "ascension", "act", "floor", "room_type", "total_floor")


def select(value, keys):
    return {key: copy.deepcopy(value[key]) for key in keys if key in value}


def card(value, *, reference=False):
    result = select(value, CARD)
    # 苦痛与附魔只接受牌面字段，不将额外内部计数透传给页面。
    for key in ("enchantment", "affliction"):
        if isinstance(result.get(key), dict):
            result[key] = select(result[key], POWER)
    if reference and "index" in value:
        result["index"] = value["index"]
    if not reference:
        result.pop("public_ref", None)
    return result


def unit(value):
    result = select(value, UNIT)
    result["powers"] = [select(power, POWER) for power in value.get("powers") or []]
    if "intents" in value:
        result["intents"] = [
            select(intent, INTENT) for intent in value["intents"] or []
        ]
    return result


def snapshot(raw, context=None):
    """保留已有实值，缺字段保持缺失；不把缺失计数补成0。"""
    result = select(raw, ("act", "round", "energy", "max_energy", "stars", "orb_slots"))
    result["context"] = select(
        context if context is not None else raw.get("context", {}), CONTEXT
    )
    player = raw["player"]
    result["player"] = select(player, PLAYER)
    for key, fields in (("relics", RELIC), ("potions", POTION)):
        result["player"][key] = [
            select(value, fields) for value in player.get(key) or []
        ]
    result["player_powers"] = [
        select(value, POWER) for value in raw.get("player_powers") or []
    ]
    result["enemies"] = [unit(value) for value in raw.get("enemies") or []]
    if "dead_enemies" in raw:
        result["dead_enemies"] = [unit(value) for value in raw["dead_enemies"] or []]
    for key in (
        "hand",
        "draw_pile",
        "discard_pile",
        "exhaust_pile",
        "play_pile",
        "master_deck",
    ):
        if key not in raw:
            continue
        cards = [
            card(value, reference=key in {"hand", "master_deck"})
            for value in raw[key] or []
        ]
        if key == "draw_pile":
            cards.sort(
                key=lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True)
            )
        result[key] = cards
    # 只接受宿主显式给出的已知位置；不能由实际抽牌堆推断。
    for key in ("known_top", "known_bottom"):
        if key in raw:
            result[key] = [card(value) for value in raw[key]]
    if "orbs" in raw:
        result["orbs"] = [
            select(value, ("index", "id", "name", "passive", "evoke"))
            for value in raw["orbs"] or []
        ]
    if raw.get("osty") is not None:
        result["osty"] = unit(raw["osty"])
    if raw.get("native_choice") is not None:
        choice = raw["native_choice"]
        result["native_choice"] = select(
            choice,
            (
                "min_select",
                "max_select",
                "cancelable",
                "source",
                "prompt_key",
                "source_model",
            ),
        )
        # 所有选牌按公开牌面排，禁止由候选枚举次序泄露抽牌堆位置。
        # selected在此改为公开排序后的编号；执行绑定须另外保存宿主映射。
        selected = set(choice.get("selected") or [])
        candidates = [
            (card(value), index in selected)
            for index, value in enumerate(choice["cards"])
        ]
        candidates.sort(
            key=lambda item: (
                json.dumps(item[0], ensure_ascii=False, sort_keys=True),
                item[1],
            )
        )
        result["native_choice"]["cards"] = [value for value, _ in candidates]
        result["native_choice"]["selected"] = [
            index for index, (_, chosen) in enumerate(candidates) if chosen
        ]
    return result
