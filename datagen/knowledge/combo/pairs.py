"""v0.111.0 全数据库基础/升级形态的抽样四格筛查及第1/4层预览。"""

from __future__ import annotations

from release_config import path as release_path

import copy
import itertools
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_var] = "1"

import sts2_rs as _engine

ENGINE: Any = _engine
ROOT = Path(__file__).resolve().parents[3]
VERSION = "v0.111.0"
SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答；未另行说明时没有其他加成。"
)
SCREEN_SEED = 853001
TRAIN_SEED = 854001
EXAM_SEED = 855001
HP = 1000000
ENEMY_PADDING = 1000000
Record = dict[str, Any]
STATUS = {
    "力量": ("player", "STRENGTH", 2),
    "敏捷": ("player", "DEXTERITY", 2),
    "易伤": ("enemy", "VULNERABLE", 2),
    "虚弱": ("player", "WEAK", 2),
    "脆弱": ("player", "FRAIL", 2),
    "集中": ("player", "FOCUS", 2),
    "人工制品": ("player", "ARTIFACT", 2),
}
TOPICS = ("伤害", "格挡", "费用", "抽牌", "能量", "状态")
RELIC_SUBSET = (
    "VAJRA",
    "AKABEKO",
    "ANCHOR",
    "BAG_OF_MARBLES",
    "BURNING_BLOOD",
    "ORICHALCUM",
    "ODDLY_SMOOTH_STONE",
    "MUMMIFIED_HAND",
    "GAME_PIECE",
    "FIDDLE",
    "SPIKED_GAUNTLETS",
    "LANTERN",
    "BREAD",
    "SNECKO_SKULL",
    "UNSETTLING_LAMP",
    "MINIATURE_CANNON",
    "TOUGH_BANDAGES",
    "THE_BOOT",
    "PAPER_PHROG",
    "CHEMICAL_X",
    "PRISMATIC_GEM",
)
CHARACTERS = {
    "ironclad": "Ironclad",
    "silent": "Silent",
    "defect": "Defect",
    "necrobinder": "Necrobinder",
    "regent": "Regent",
}
BASE_LABELS = {
    "enemy_hp_loss": "敌人失去生命",
    "player_hp_loss": "玩家失去生命",
    "player_block": "玩家格挡",
    "energy_used": "净能量消耗",
    "player_energy": "剩余能量",
    "hand_count": "手牌张数",
    "draw_count": "抽牌堆张数",
    "discard_count": "弃牌堆张数",
    "exhaust_count": "消耗堆张数",
    "player_max_hp": "玩家最大生命",
    "enemy_max_hp": "敌人最大生命",
    "gold": "金币",
    "hand_cost_total": "剩余手牌费用合计",
    "play_energy_spent": "出牌净耗能",
    "known_drawn": "从已知抽牌堆实际补入手牌张数",
}


LEGACY_HIT_KEYS = frozenset(
    (
        ("card_card", "BASH", "TWIN_STRIKE", "Ironclad"),
        ("card_card", "CLAW", "CLAW", "Defect"),
        ("card_card", "DEFEND_IRONCLAD", "BODY_SLAM", "Ironclad"),
        ("card_card", "INFLAME", "BASH", "Ironclad"),
        ("card_card", "INFLAME", "BODY_SLAM", "Ironclad"),
        ("card_card", "INFLAME", "TWIN_STRIKE", "Ironclad"),
        ("card_relic", "BACKFLIP", "FIDDLE", "Silent"),
        ("card_relic", "BACKFLIP", "ODDLY_SMOOTH_STONE", "Silent"),
        ("card_relic", "BASH", "AKABEKO", "Ironclad"),
        ("card_relic", "BASH", "BAG_OF_MARBLES", "Ironclad"),
        ("card_relic", "BASH", "MINIATURE_CANNON", "Ironclad"),
        ("card_relic", "BASH", "UNSETTLING_LAMP", "Ironclad"),
        ("card_relic", "BASH", "VAJRA", "Ironclad"),
        ("card_relic", "BLIGHT_STRIKE", "AKABEKO", "Necrobinder"),
        ("card_relic", "BLIGHT_STRIKE", "BAG_OF_MARBLES", "Necrobinder"),
        ("card_relic", "BLIGHT_STRIKE", "UNSETTLING_LAMP", "Necrobinder"),
        ("card_relic", "BLIGHT_STRIKE", "VAJRA", "Necrobinder"),
        ("card_relic", "DEADLY_POISON", "SNECKO_SKULL", "Silent"),
        ("card_relic", "DEADLY_POISON", "UNSETTLING_LAMP", "Silent"),
        ("card_relic", "DEBILITATE", "BRIMSTONE", "Necrobinder"),
        ("card_relic", "DEFEND_IRONCLAD", "ODDLY_SMOOTH_STONE", "Ironclad"),
        ("card_relic", "DEFEND_NECROBINDER", "ODDLY_SMOOTH_STONE", "Necrobinder"),
        ("card_relic", "DEFEND_REGENT", "ANCHOR", "Regent"),
        ("card_relic", "DEFEND_REGENT", "ODDLY_SMOOTH_STONE", "Regent"),
        ("card_relic", "DEFEND_REGENT", "ORICHALCUM", "Regent"),
        ("card_relic", "DEFEND_SILENT", "ANCHOR", "Silent"),
        ("card_relic", "DEFEND_SILENT", "ODDLY_SMOOTH_STONE", "Silent"),
        ("card_relic", "DEFEND_SILENT", "ORICHALCUM", "Silent"),
        ("card_relic", "DEFRAGMENT", "SPIKED_GAUNTLETS", "Defect"),
        ("card_relic", "DOUBLE_ENERGY", "BREAD", "Defect"),
        ("card_relic", "DOUBLE_ENERGY", "LANTERN", "Defect"),
        ("card_relic", "DOUBLE_ENERGY", "PRISMATIC_GEM", "Defect"),
        ("card_relic", "DOUBLE_ENERGY", "SPIKED_GAUNTLETS", "Defect"),
        ("card_relic", "FINESSE", "FIDDLE", "Ironclad"),
        ("card_relic", "FINESSE", "ODDLY_SMOOTH_STONE", "Ironclad"),
        ("card_relic", "FLASH_OF_STEEL", "AKABEKO", "Ironclad"),
        ("card_relic", "FLASH_OF_STEEL", "BAG_OF_MARBLES", "Ironclad"),
        ("card_relic", "FLASH_OF_STEEL", "FIDDLE", "Ironclad"),
        ("card_relic", "FLASH_OF_STEEL", "VAJRA", "Ironclad"),
        ("card_relic", "FLECHETTES", "RAZOR_TOOTH", "Silent"),
        ("card_relic", "FOOTWORK", "SPIKED_GAUNTLETS", "Silent"),
        ("card_relic", "INFLAME", "GAME_PIECE", "Ironclad"),
        ("card_relic", "INFLAME", "MUMMIFIED_HAND", "Ironclad"),
        ("card_relic", "INFLAME", "SPIKED_GAUNTLETS", "Ironclad"),
        ("card_relic", "REAPER_FORM", "SPIKED_GAUNTLETS", "Necrobinder"),
        ("card_relic", "SHIV", "VAJRA", "Ironclad"),
        ("card_relic", "SLICE", "THROWING_AXE", "Silent"),
        ("card_relic", "STRIKE_IRONCLAD", "VAJRA", "Ironclad"),
        ("card_relic", "STRIKE_REGENT", "AKABEKO", "Regent"),
        ("card_relic", "STRIKE_REGENT", "BAG_OF_MARBLES", "Regent"),
        ("card_relic", "STRIKE_REGENT", "VAJRA", "Regent"),
        ("card_relic", "TWIN_STRIKE", "AKABEKO", "Ironclad"),
        ("card_relic", "TWIN_STRIKE", "BAG_OF_MARBLES", "Ironclad"),
        ("card_relic", "TWIN_STRIKE", "MINIATURE_CANNON", "Ironclad"),
        ("card_relic", "TWIN_STRIKE", "VAJRA", "Ironclad"),
        ("card_status", "CRASH_LANDING", "易伤", "Regent"),
        ("card_status", "DEBILITATE", "虚弱", "Necrobinder"),
        ("card_status", "DRAMATIC_ENTRANCE", "易伤", "Ironclad"),
        ("card_status", "IRON_WAVE", "敏捷", "Ironclad"),
        ("card_status", "I_AM_INVINCIBLE", "脆弱", "Regent"),
        ("card_status", "MINION_SACRIFICE", "脆弱", "Ironclad"),
        ("card_status", "SCULPTING_STRIKE", "易伤", "Necrobinder"),
        ("card_status", "SLICE", "虚弱", "Silent"),
        ("relic_relic", "ANCHOR", "ODDLY_SMOOTH_STONE", "Ironclad"),
        ("relic_relic", "VAJRA", "BAG_OF_MARBLES", "Ironclad"),
    )
)


def _db(kind: str) -> list[Record]:
    return json.loads((ROOT / "gamedb" / VERSION / f"{kind}.json").read_text())


def enumerate_pool() -> list[Record]:
    """595条数据库身份×基础/升级请求；实际upgraded位另由构造器核对。"""
    return [
        {
            "id": row["id"],
            "card": row["id"] + ("+1" if upgraded else ""),
            "requested_upgraded": upgraded,
            "category": row["character"],
            "character": CHARACTERS.get(row["character"], "Ironclad"),
        }
        for row in _db("cards")
        for upgraded in (False, True)
    ]


def _card_id(card: str) -> str:
    base, _, suffix = card.partition("+")
    return {"ECHO_FORM": "ECHO_FORM_CARD", "SLOTH": "SLOTH_STATUS"}.get(
        _canonical(base), base
    ) + (f"+{suffix}" if suffix else "")


def _matches(instance: Record, card: str) -> bool:
    base = _canonical(card)
    return _canonical(instance["id"]) == base and bool(instance["upgraded"]) == (
        "+1" in card
    )


def _checked_wire(cs: Any) -> Record:
    wire = ENGINE.state_to_dict(cs)
    if len(wire["deck"]["hand"]) > 10:
        raise ValueError("手牌超过10张")
    return wire


def _build(deck: list[str], relics: list[str], character: str, seed: int) -> Any:
    cs = ENGINE.build_scenario_state(
        seed=seed,
        character=character,
        deck=[_card_id(c) for c in deck],
        hp=HP,
        max_hp=HP,
        relics=relics,
        encounter="NIBBITS_WEAK",
        monsters=["NIBBIT"],
        ascension=0,
        game_version=VERSION,
    )
    if cs.game_version != VERSION:
        raise ValueError("场景版本错误")
    wire = _checked_wire(cs)
    actual_cards = [
        c
        for name in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
        for c in wire["deck"][name]
    ]
    requested_upgrades = Counter(_canonical(c) for c in deck if "+1" in c)
    actual_upgrades = Counter(
        _canonical(c["id"]) for c in actual_cards if c["upgraded"]
    )
    for name, n in requested_upgrades.items():
        if actual_upgrades[name] < n:
            raise ValueError(f"不可升级请求：{name}+1实际upgraded=False或不足请求张数")
    return cs


def _powers(owner: Record) -> Record:
    return {p["name"]: p["amount"] for p in owner.get("powers", [])}


def _vector(wire: Record, reference_hp: int) -> Record:
    p, enemy, deck = wire["player"], wire["encounter"][0], wire["deck"]
    result = {
        "enemy_hp_loss": reference_hp + ENEMY_PADDING - enemy["hp"],
        "player_hp_loss": HP - p["hp"],
        "player_block": p["block"],
        "energy_used": 3 - p["energy"],
        "player_energy": p["energy"],
        "hand_count": len(deck["hand"]),
        "draw_count": len(deck["draw_pile"]),
        "discard_count": len(deck["discard_pile"]),
        "exhaust_count": len(deck["exhaust_pile"]),
        "player_max_hp": p["max_hp"],
        "enemy_max_hp": enemy["max_hp"],
        "gold": p.get("gold", 0),
        "hand_cost_total": sum(
            c.get("cost_override", c["base_cost"]) for c in deck["hand"]
        ),
        "known_drawn": 0,
        "play_energy_spent": 0,
    }
    for who, owner in (("player", p), ("enemy", enemy)):
        result.update({f"{who}_power:{name}": n for name, n in _powers(owner).items()})
    counts = Counter((c["id"], c["upgraded"]) for pile in deck.values() for c in pile)
    result.update(
        {f"card_count:{name}:{int(up)}": n for (name, up), n in counts.items()}
    )
    for orb in wire.get("orbs", p.get("orbs", [])):
        if isinstance(orb, dict):
            name = orb.get("type", orb.get("kind", "unknown"))
            key = f"orb_count:{name}"
            result[key] = result.get(key, 0) + 1
    return result


def _card_fields(deck: Record) -> Record:
    return {
        pile: [{k: v for k, v in card.items() if k != "stable_idx"} for card in rows]
        for pile, rows in deck.items()
    }


def _patch(
    cs: Any, status: str | None, spec: Record | None = None
) -> tuple[Any, Record]:
    """只传递版本构造器完整牌实例；布局可移动完整实例，不填造牌默认值。"""
    wire = _checked_wire(cs)
    constructor_cards = copy.deepcopy(wire["deck"])
    enemy = wire["encounter"][0]
    enemy["hp"] += ENEMY_PADDING
    enemy["max_hp"] += ENEMY_PADDING
    if status:
        who, power, amount = STATUS[status]
        owner = wire["player"] if who == "player" else enemy
        owner["powers"] = [p for p in owner["powers"] if p["name"] != power]
        owner["powers"].append({"name": power, "amount": amount, "counter": 0})
    if spec and spec.get("hand") is not None:
        available = [
            copy.deepcopy(c) for pile in constructor_cards.values() for c in pile
        ]
        layout: Record = {
            "hand": [],
            "draw_pile": [],
            "discard_pile": [],
            "exhaust_pile": [],
        }
        for pile, names in (
            ("hand", spec["hand"]),
            ("draw_pile", spec.get("draw", [])),
        ):
            for name in names:
                index = next(
                    (i for i, c in enumerate(available) if _matches(c, name)), None
                )
                if index is None:
                    raise ValueError("固定手牌/补牌不在版本构造器实例中")
                layout[pile].append(available.pop(index))
        if available:
            raise ValueError("固定布局未保留全部原始牌实例")
        wire["deck"] = layout
    if spec and spec.get("object_factor") and spec.get("_object_active"):
        index = next(
            (
                i
                for i, c in enumerate(wire["deck"]["draw_pile"])
                if _matches(c, spec["a"])
            ),
            None,
        )
        if index is None:
            raise ValueError("占位对象不在原生抽牌堆")
        wire["deck"]["hand"].append(wire["deck"]["draw_pile"].pop(index))
    expected_cards = copy.deepcopy(wire["deck"])
    if len(expected_cards["hand"]) > 10:
        raise ValueError("固定手牌超过10张")
    patched = ENGINE.state_from_dict(wire)
    if _card_fields(_checked_wire(patched)["deck"]) != _card_fields(expected_cards):
        raise ValueError("除实例编号外的完整卡牌字段未能保留")
    return patched, constructor_cards


def _apply(cs: Any, action: Record) -> Record:
    before = _checked_wire(cs)
    cs.apply(action)
    after = _checked_wire(cs)
    draw_uids = {c["stable_idx"] for c in before["deck"]["draw_pile"]}
    hand_uids = {c["stable_idx"] for c in after["deck"]["hand"]}
    return {
        "known_drawn": len(draw_uids & hand_uids),
        "play_energy_spent": before["player"]["energy"] - after["player"]["energy"],
        "hand_before": len(before["deck"]["hand"]),
        "hand_after": len(after["deck"]["hand"]),
    }


def _play(cs: Any, card: str, actions: list[Record]) -> Record:
    wire = _checked_wire(cs)
    index = next(
        (i for i, c in enumerate(wire["deck"]["hand"]) if _matches(c, card)), None
    )
    action = next(
        (
            a
            for a in cs.legal_actions()
            if a["action"] == "play" and a["card_index"] == index
        ),
        None,
    )
    if action is None:
        raise ValueError(f"指定卡牌不在手牌或不可合法打出：{card}")
    total: Record = {"known_drawn": 0, "play_energy_spent": 0, "steps": []}
    for _ in range(33):
        observed = _apply(cs, action)
        actions.append(action)
        total["steps"].append(observed)
        for key in ("known_drawn", "play_energy_spent"):
            total[key] += observed[key]
        choices = [a for a in cs.legal_actions() if a["action"] == "choose"]
        if not choices:
            if cs.has_pending_play():
                raise ValueError("未解决的出牌选择")
            return total
        action = choices[0]
    raise ValueError("选择步骤超过32次")


def _cell(spec: Record, a: bool, b: bool, seed: int, reference_hp: int) -> Record:
    kind, relics, status, plays = spec["kind"], [], None, []
    if kind in {"card_relic", "card_status"}:
        plays = [spec["a"]] if a else []
        if b:
            if kind == "card_relic":
                relics = [spec["b"]]
            else:
                status = spec["b"]
    elif kind == "card_card":
        plays = (([] if spec.get("object_factor") else [spec["a"]]) if a else []) + (
            [spec["b"]] if b else []
        )
    elif kind == "relic_relic":
        relics = ([spec["a"]] if a else []) + ([spec["b"]] if b else [])
        plays = spec["probe"]
    else:
        raise ValueError(kind)
    cs, cards = _patch(
        _build(spec["deck"], relics, spec["character"], seed),
        status,
        {**spec, "_object_active": a} if spec.get("object_factor") else spec,
    )
    opening_wire = _checked_wire(cs)
    opening = _vector(opening_wire, reference_hp)
    actions: list[Record] = []
    audit: list[Record] = []
    totals = {"known_drawn": 0, "play_energy_spent": 0}
    focused: Record = {
        "focus_energy_spent": 0,
        "focus_known_drawn": 0,
        "focus_enemy_hp_loss": 0,
        "focus_player_hp_loss": 0,
        "focus_block_gain": 0,
        "focus_playable": 0,
    }
    legality_observations: list[Record] = []
    for index, card in enumerate(plays):
        before = _checked_wire(cs)
        if spec.get("legal_check_only"):
            hand_index = next(
                i for i, c in enumerate(before["deck"]["hand"]) if _matches(c, card)
            )
            legal = [
                action
                for action in cs.legal_actions()
                if action["action"] == "play" and action["card_index"] == hand_index
            ]
            focused["focus_playable"] = int(bool(legal))
            legality_observations.append(
                {
                    "card": card,
                    "legal_play_actions": legal,
                    "playable": bool(legal),
                    "executed": False,
                }
            )
            continue
        observed = _play(cs, card, actions)
        after = _checked_wire(cs)
        audit.extend(observed["steps"])
        for key in totals:
            totals[key] += observed[key]
        focus_present = (
            b
            if kind == "card_card"
            else (a if kind in {"card_relic", "card_status"} else True)
        )
        if focus_present and index == len(plays) - 1:
            focused.update(
                {
                    "focus_energy_spent": observed["play_energy_spent"],
                    "focus_known_drawn": observed["known_drawn"],
                    "focus_enemy_hp_loss": before["encounter"][0]["hp"]
                    - after["encounter"][0]["hp"],
                    "focus_player_hp_loss": before["player"]["hp"]
                    - after["player"]["hp"],
                    "focus_block_gain": after["player"]["block"]
                    - before["player"]["block"],
                }
            )
            for who, key in (("player", "player"), ("enemy", "encounter")):
                p0 = _powers(before[key] if who == "player" else before[key][0])
                p1 = _powers(after[key] if who == "player" else after[key][0])
                focused.update(
                    {
                        f"focus_{who}_power:{name}": p1.get(name, 0) - p0.get(name, 0)
                        for name in p0.keys() | p1.keys()
                    }
                )
    if spec.get("end_turn"):
        action = next(
            (a for a in cs.legal_actions() if a["action"] == "end_turn"), None
        )
        if action is None:
            raise ValueError("无法合法结束回合")
        audit.append(_apply(cs, action))
        actions.append(action)
    final = _checked_wire(cs)
    if final["encounter"][0]["hp"] <= 0 or final["player"]["hp"] <= 0:
        raise ValueError("生命截断或战斗结束")
    vector = _vector(final, reference_hp)
    vector.update(totals)
    vector.update(focused)
    return {
        "Y": vector,
        "opening": opening,
        "actions": actions,
        "action_audit": audit,
        "constructor_cards": cards,
        "fixture_cards": opening_wire["deck"],
        "final_cards": final["deck"],
        "legality_observations": legality_observations,
    }


def interaction(cells: Record) -> Record:
    keys = set().union(*(c["Y"] for c in cells.values()))
    return {
        k: cells["AB"]["Y"].get(k, 0)
        - cells["A"]["Y"].get(k, 0)
        - cells["B"]["Y"].get(k, 0)
        + cells["0"]["Y"].get(k, 0)
        for k in sorted(keys)
    }


def measure(spec: Record, seed: int = SCREEN_SEED) -> Record:
    start, cells = time.perf_counter(), {}
    try:
        reference_hp = _checked_wire(_build(spec["deck"], [], spec["character"], seed))[
            "encounter"
        ][0]["hp"]
        for label, a, b in (
            ("0", False, False),
            ("A", True, False),
            ("B", False, True),
            ("AB", True, True),
        ):
            cells[label] = _cell(spec, a, b, seed, reference_hp)
        vector = interaction(cells)
        result = {
            "status": "measured",
            "interaction": vector,
            "nonzero": {k: v for k, v in vector.items() if v},
        }
    except (ValueError, RuntimeError, StopIteration, TypeError) as exc:
        message = str(exc)
        reason = (
            "不可升级请求"
            if message.startswith("不可升级请求")
            else "不可合法出牌"
            if message.startswith("指定卡牌")
            else "绑定不支持实体"
            if message.startswith("unknown ")
            else "序列化字段变化"
            if "完整卡牌字段" in message
            else "夹具前提或选择不支持"
        )
        result = {
            "status": "illegal_or_unsupported",
            "error": message,
            "unmeasurable_reason": reason,
            "failed_cell": next(k for k in ("0", "A", "B", "AB") if k not in cells),
        }
    return {
        "spec": spec,
        "seed": seed,
        "cells": cells,
        **result,
        "elapsed_seconds": time.perf_counter() - start,
    }


def _spec(
    kind: str,
    a: str,
    b: str,
    *,
    character: str = "Ironclad",
    deck: list[str] | None = None,
    probe: list[str] | None = None,
    end_turn: bool = False,
    trigger: str = "single_play",
    hand: list[str] | None = None,
    draw: list[str] | None = None,
) -> Record:
    return {
        "kind": kind,
        "a": a,
        "b": b,
        "character": character,
        "deck": deck
        if deck is not None
        else (
            (hand or []) + (draw or [])
            if hand is not None
            else ([a, b] if kind == "card_card" else [a])
        ),
        "probe": probe or [],
        "end_turn": end_turn,
        "trigger": trigger,
        "hand": hand,
        "draw": draw or [],
    }


def _catalog() -> list[Record]:
    """30个不同组合；每角色4训练＋2闭卷，不以升级版本重复凑组。"""
    cases: list[Record] = []

    def add(
        split: str,
        role: str,
        kind: str,
        topic: str,
        a: str,
        b: str,
        component: str,
        *,
        candidates: list[str] | None = None,
        hand: list[str] | None = None,
        draw: int = 0,
        probe: list[str] | None = None,
        end: bool = False,
        object_factor: bool = False,
        participating_objects: list[str] | None = None,
    ) -> None:
        if candidates is None:
            candidates = list(RELIC_SUBSET) + [
                "CENTENNIAL_PUZZLE",
                "TUNGSTEN_ROD",
                "THROWING_AXE",
                "ICE_CREAM",
            ]
        if kind == "card_card":
            # 所有选项保留同一完整手牌，只有本次打出的前置牌不同。
            hand = [b] if object_factor else [*candidates, b]
        spec = _spec(
            kind,
            a,
            b,
            character=role,
            hand=hand,
            draw=candidates if object_factor else ["WOUND"] * draw,
            probe=probe,
            deck=probe if kind == "relic_relic" and hand is None else None,
            end_turn=end,
            trigger="known_draw"
            if draw
            else ("next_turn_start" if end else "single_play"),
        )
        if object_factor:
            spec.update(object_factor=True, legal_check_only=True)
        if participating_objects:
            spec["participating_objects"] = participating_objects
        cases.append(
            {
                "key": f"case{len(cases):02}",
                "split": split,
                "topic": topic,
                "component": component,
                "spec": spec,
                "candidates": candidates,
            }
        )

    add(
        "train",
        "Ironclad",
        "card_card",
        "费用",
        "CORRUPTION",
        "TRUE_GRIT",
        "focus_energy_spent",
        candidates=["CORRUPTION", "ACCURACY", "CAPACITOR", "ARSENAL"],
    )
    add(
        "train",
        "Ironclad",
        "card_status",
        "格挡",
        "FLAME_BARRIER",
        "脆弱",
        "focus_block_gain",
        candidates=["脆弱", "力量", "集中", "人工制品"],
    )
    add(
        "train",
        "Ironclad",
        "card_relic",
        "抽牌",
        "OFFERING",
        "CENTENNIAL_PUZZLE",
        "focus_known_drawn",
        hand=["OFFERING"],
        draw=8,
    )
    add(
        "train",
        "Ironclad",
        "card_relic",
        "伤害",
        "BLOODLETTING",
        "TUNGSTEN_ROD",
        "focus_player_hp_loss",
    )
    add(
        "exam",
        "Ironclad",
        "relic_relic",
        "格挡",
        "ANCHOR",
        "ODDLY_SMOOTH_STONE",
        "player_hp_loss",
        candidates=["ODDLY_SMOOTH_STONE", "AKABEKO", "SNECKO_SKULL", "MUMMIFIED_HAND"],
        hand=["SHRUG_IT_OFF"],
        draw=6,
        probe=["SHRUG_IT_OFF"],
        end=True,
    )
    add(
        "exam",
        "Ironclad",
        "card_relic",
        "伤害",
        "WHIRLWIND",
        "CHEMICAL_X",
        "focus_enemy_hp_loss",
    )

    add(
        "train",
        "Silent",
        "card_status",
        "伤害",
        "DAGGER_SPRAY",
        "虚弱",
        "focus_enemy_hp_loss",
        candidates=["虚弱", "敏捷", "集中", "人工制品"],
    )
    add(
        "train",
        "Silent",
        "relic_relic",
        "状态",
        "SNECKO_SKULL",
        "UNSETTLING_LAMP",
        "enemy_power:POISON",
        candidates=["UNSETTLING_LAMP", "ANCHOR", "AKABEKO", "ICE_CREAM"],
        probe=["DEADLY_POISON"],
    )
    add(
        "train",
        "Silent",
        "card_relic",
        "格挡",
        "CALCULATED_GAMBLE+1",
        "TOUGH_BANDAGES",
        "focus_block_gain",
        hand=["CALCULATED_GAMBLE+1", "DOUBT", "SOOT", "DEFEND_SILENT"],
        draw=6,
        participating_objects=["DOUBT", "SOOT", "DEFEND_SILENT"],
    )
    add(
        "train",
        "Silent",
        "card_relic",
        "费用",
        "FOOTWORK",
        "SPIKED_GAUNTLETS",
        "focus_energy_spent",
    )
    add(
        "exam",
        "Silent",
        "card_card",
        "抽牌",
        "BULLET_TIME",
        "SOUL",
        "focus_known_drawn",
        candidates=["BULLET_TIME", "ACCURACY", "CAPACITOR", "ARSENAL"],
        draw=8,
    )
    add(
        "exam",
        "Silent",
        "card_relic",
        "伤害",
        "SLICE+1",
        "THROWING_AXE",
        "focus_enemy_hp_loss",
    )

    add(
        "train",
        "Defect",
        "card_card",
        "伤害",
        "CLAW",
        "CLAW",
        "focus_enemy_hp_loss",
        candidates=["CLAW", "FOOTWORK", "CAPACITOR", "DARK_EMBRACE"],
    )
    add(
        "train",
        "Defect",
        "card_status",
        "格挡",
        "COLD_SNAP",
        "集中",
        "player_hp_loss",
        candidates=["集中", "敏捷", "脆弱", "人工制品"],
        end=True,
    )
    add(
        "train",
        "Defect",
        "card_relic",
        "抽牌",
        "COOLHEADED",
        "FIDDLE",
        "focus_known_drawn",
        hand=["COOLHEADED"],
        draw=6,
    )
    add(
        "train",
        "Defect",
        "card_relic",
        "能量",
        "DOUBLE_ENERGY",
        "BREAD",
        "player_energy",
    )
    add(
        "exam",
        "Defect",
        "relic_relic",
        "能量",
        "ICE_CREAM",
        "LANTERN",
        "player_energy",
        candidates=["LANTERN", "VAJRA", "SNECKO_SKULL", "AKABEKO"],
        probe=["DOUBLE_ENERGY"],
        end=True,
    )
    add(
        "exam",
        "Defect",
        "card_relic",
        "费用",
        "AUTOMATION",
        "MUMMIFIED_HAND",
        "hand_cost_total",
        hand=["AUTOMATION", "BALL_LIGHTNING"],
    )

    add(
        "train",
        "Necrobinder",
        "card_card",
        "伤害",
        "BYRDONIS_EGG",
        "CLASH",
        "focus_playable",
        candidates=["BYRDONIS_EGG", "SHIV", "BYRD_SWOOP", "GIANT_ROCK"],
        object_factor=True,
    )
    add(
        "train",
        "Necrobinder",
        "card_card",
        "格挡",
        "BLIGHT_STRIKE",
        "DEATHS_DOOR",
        "focus_block_gain",
        candidates=["BLIGHT_STRIKE", "INFLAME", "RAGE", "BLOODLETTING"],
    )
    add(
        "train",
        "Necrobinder",
        "card_relic",
        "费用",
        "REAPER_FORM",
        "SPIKED_GAUNTLETS",
        "focus_energy_spent",
    )
    add(
        "train",
        "Necrobinder",
        "card_relic",
        "抽牌",
        "DEVOUR_LIFE",
        "GAME_PIECE",
        "focus_known_drawn",
        hand=["DEVOUR_LIFE"],
        draw=6,
    )
    add(
        "exam",
        "Necrobinder",
        "card_relic",
        "状态",
        "DEATHBRINGER",
        "UNSETTLING_LAMP",
        "focus_enemy_power:DOOM",
    )
    add(
        "exam",
        "Necrobinder",
        "card_status",
        "伤害",
        "DEBILITATE",
        "虚弱",
        "focus_enemy_hp_loss",
        candidates=["虚弱", "敏捷", "集中", "脆弱"],
    )

    add(
        "train",
        "Regent",
        "card_card",
        "状态",
        "ARSENAL",
        "COLLISION_COURSE",
        "focus_player_power:STRENGTH",
        candidates=["ARSENAL", "FOOTWORK", "CAPACITOR", "DARK_EMBRACE"],
    )
    add(
        "train",
        "Regent",
        "card_status",
        "伤害",
        "CRASH_LANDING+1",
        "易伤",
        "focus_enemy_hp_loss",
        candidates=["易伤", "敏捷", "集中", "人工制品"],
    )
    add(
        "train",
        "Regent",
        "card_status",
        "格挡",
        "I_AM_INVINCIBLE+1",
        "脆弱",
        "focus_block_gain",
        candidates=["脆弱", "力量", "集中", "人工制品"],
    )
    add(
        "train",
        "Regent",
        "relic_relic",
        "伤害",
        "AKABEKO",
        "BAG_OF_MARBLES",
        "enemy_hp_loss",
        candidates=["BAG_OF_MARBLES", "ANCHOR", "SNECKO_SKULL", "MUMMIFIED_HAND"],
        probe=["CELESTIAL_MIGHT"],
    )
    add(
        "exam",
        "Regent",
        "card_relic",
        "伤害",
        "WROUGHT_IN_WAR+1",
        "MINIATURE_CANNON",
        "focus_enemy_hp_loss",
    )
    add(
        "exam",
        "Regent",
        "card_relic",
        "费用",
        "CHILD_OF_THE_STARS",
        "SPIKED_GAUNTLETS",
        "focus_energy_spent",
    )
    return cases


def _option_specs(case: Record) -> list[Record]:
    spec = case["spec"]
    field = "a" if spec["kind"] == "card_card" else "b"
    return [{**spec, field: candidate} for candidate in case["candidates"]]


def _spec_key(spec: Record) -> str:
    return json.dumps(spec, sort_keys=True)


def screen_specs() -> tuple[list[Record], Record]:
    pool, specs = enumerate_pool(), []
    rng = random.Random(SCREEN_SEED)
    strata: dict[tuple[str, bool], list[Record]] = {}
    for entry in pool:
        strata.setdefault((entry["category"], entry["requested_upgraded"]), []).append(
            entry
        )
    sampled = []
    for key in sorted(strata):
        sampled.extend(rng.sample(strata[key], min(2, len(strata[key]))))
    relics = [r["id"] for r in _db("relics")]
    # 每个抽中形态从全部298遗物中抽4件，额外指定五状态之一。
    for entry in sampled:
        for relic in rng.sample(relics, 4):
            specs.append(
                _spec("card_relic", entry["card"], relic, character=entry["character"])
            )
        specs.append(
            _spec(
                "card_status",
                entry["card"],
                rng.choice(list(STATUS)),
                character=entry["character"],
            )
        )
    sequence = (
        "INFLAME",
        "INFLAME+1",
        "BASH",
        "BASH+1",
        "TWIN_STRIKE",
        "DEFEND_IRONCLAD",
        "BODY_SLAM",
    )
    specs.extend(
        _spec("card_card", a, b) for a, b in itertools.product(sequence, repeat=2)
    )
    specs.extend(
        _spec("card_card", card, card, character="Defect")
        for card in ("CLAW", "CLAW+1")
    )
    for a, b in itertools.combinations(
        ("VAJRA", "BAG_OF_MARBLES", "ANCHOR", "ODDLY_SMOOTH_STONE"), 2
    ):
        for deck, probe, end, trigger in (
            (
                ["INFLAME", "TWIN_STRIKE"],
                ["INFLAME", "TWIN_STRIKE"],
                False,
                "power_play",
            ),
            (["SURVIVOR", "WOUND"], ["SURVIVOR"], False, "discard"),
            (["DEFEND_IRONCLAD"], ["DEFEND_IRONCLAD"], True, "next_turn_start"),
        ):
            specs.append(
                _spec(
                    "relic_relic",
                    a,
                    b,
                    deck=deck,
                    probe=probe,
                    end_turn=end,
                    trigger=trigger,
                )
            )
    for case in _catalog():
        specs.extend(_option_specs(case))
    # 明确核对升级请求静默无效与正常升级两种边界，均计入本轮尝试。
    specs.extend(
        _spec("card_relic", card, "VAJRA")
        for card in ("WOUND+1", "SHIV+1", "STRIKE_IRONCLAD+1")
    )
    # 上轮93个命中只取夹具重新测量，不复用旧标签或旧耗时。
    reference_path = ROOT / "data/knowledge/v0/preview_combo/pairs_round2_hits.json"
    reference = (
        json.loads(reference_path.read_text())["results"]
        if reference_path.exists()
        else []
    )
    specs.extend(row["spec"] for row in reference)
    previous_path = ROOT / "data/knowledge/v0/preview_combo/pairs_round3_hits.json"
    previous = (
        json.loads(previous_path.read_text())["results"]
        if previous_path.exists()
        else []
    )
    specs.extend(row["spec"] for row in previous)
    unique = {_spec_key(s): s for s in specs}
    requested_cards = sorted({c for spec in unique.values() for c in spec["deck"]})
    denominator = {
        "database_cards": len(pool) // 2,
        "card_forms": len(pool),
        "database_relics": len(relics),
        "database_cards_by_category": dict(
            Counter(e["category"] for e in pool if not e["requested_upgraded"])
        ),
        "stratified_sample_forms": len(sampled),
        "forms_per_category_variant": 2,
        "stratified_sample_by_category": dict(Counter(e["category"] for e in sampled)),
        "stratified_sample": sampled,
        "planned_attempts": len(unique),
        "attempted_request_forms": len(requested_cards),
        "attempted_card_identities": len({c.split("+", 1)[0] for c in requested_cards}),
        "attempted_requests": requested_cards,
        "stratified_raw_attempts": len(sampled) * 5,
        "directed_raw_attempts": sum(len(c["candidates"]) for c in _catalog()),
        "sequence_raw_attempts": len(sequence) ** 2 + 2,
        "relic_pair_raw_attempts": 18,
        "upgrade_validation_raw_attempts": 3,
        "directed_question_fixtures": len(_catalog()),
        "round2_replayed_reference_fixtures": len(reference),
        "round3_replayed_reference_fixtures": len(previous),
        "ascension": 0,
        "sampling": "每个数据库类别×基础/升级请求无放回抽2个形态，每形态随机4遗物及1状态；另加固定触发器。",
    }
    return list(unique.values()), denominator


def _summary(results: list[Record]) -> Record:
    measured = [r for r in results if r["status"] == "measured"]
    keys = set().union(*(r["interaction"] for r in measured))
    signs = {
        k: {
            "positive": sum(r["interaction"].get(k, 0) > 0 for r in measured),
            "negative": sum(r["interaction"].get(k, 0) < 0 for r in measured),
            "zero": sum(r["interaction"].get(k, 0) == 0 for r in measured),
            "denominator": len(measured),
        }
        for k in sorted(keys)
    }
    return {
        "attempted": len(results),
        "screened": len(measured),
        "eligible": len(measured),
        "hits": sum(bool(r["nonzero"]) for r in measured),
        "zero_vectors": sum(not r["nonzero"] for r in measured),
        "illegal_or_unsupported": len(results) - len(measured),
        "errors": dict(
            Counter(r["error"] for r in results if r["status"] != "measured")
        ),
        "unmeasurable_by_reason": dict(
            Counter(
                r["unmeasurable_reason"] for r in results if r["status"] != "measured"
            )
        ),
        "signs_by_component": signs,
        "elapsed_seconds": sum(r["elapsed_seconds"] for r in results),
    }


def _names() -> Record:
    names = {
        r["id"]: r["name"]["zhs"] for kind in ("cards", "relics") for r in _db(kind)
    }
    names.update({k: k for k in STATUS})
    return names


def _canonical(card: str) -> str:
    base = card.split("+", 1)[0].removesuffix("_CARD")
    return "SLOTH" if base == "SLOTH_STATUS" else base


def _name(card: str, names: Record) -> str:
    return names[_canonical(card)] + ("+" if "+1" in card else "")


def _direction(component: str) -> int:
    return (
        -1
        if component
        in {
            "player_hp_loss",
            "focus_player_hp_loss",
            "energy_used",
            "play_energy_spent",
            "focus_energy_spent",
            "hand_cost_total",
        }
        else 1
    )


def _pair_key(spec: Record) -> tuple[str, str, str, str]:
    return (
        spec["kind"],
        _canonical(spec["a"]),
        _canonical(spec["b"]),
        spec["character"],
    )


def _group_key(spec: Record) -> tuple[Any, ...]:
    return (*_pair_key(spec), tuple(_canonical(c) for c in spec["probe"]))


def _card_ids(spec: Record) -> list[str]:
    if spec["kind"] == "card_card":
        cards = [spec["a"], spec["b"]]
    elif spec["kind"] == "relic_relic":
        cards = list(spec["probe"])
    else:
        cards = [spec["a"]]
    if spec["kind"] == "card_relic" and spec["b"] == "MUMMIFIED_HAND":
        cards += [c for c in spec["hand"] or [] if c != spec["a"]]
    cards += list(spec.get("participating_objects", []))
    return sorted({_canonical(c) for c in cards})


def _sources(result: Record, component: str, names: Record) -> list[Record]:
    """只数对AB被问值有非零消融差的独立来源；遗物→能力是一条因果链。"""
    spec, cells = result["spec"], result["cells"]
    if spec["kind"] == "card_card":
        factors = [
            (
                "card",
                spec["a"],
                "B",
                "占位对象" if spec.get("object_factor") else "前置牌",
            )
        ]
    elif spec["kind"] == "card_status":
        factors = [("power", spec["b"], "A", "题面状态")]
    elif spec["kind"] == "card_relic":
        factors = [("relic", spec["b"], "A", "遗物")]
    else:
        factors = [
            ("relic", spec["a"], "B", "首件遗物"),
            ("relic", spec["b"], "A", "第二件遗物"),
        ]
    active = []
    value = cells["AB"]["Y"].get(component, 0)
    for kind, id_, baseline, role in factors:
        without = cells[baseline]["Y"].get(component, 0)
        if value != without:
            active.append(
                {
                    "kind": kind,
                    "id": STATUS[id_][1] if kind == "power" else _canonical(id_),
                    "name": _name(id_, names),
                    "role": role,
                    "component": component,
                    "value_with": value,
                    "value_without": without,
                    "delta": value - without,
                    "benefit_delta": (value - without) * _direction(component),
                    "without_cell": baseline,
                    "evidence": {"AB": value, baseline: without},
                }
            )
    return active


def _object_evidence(result: Record) -> list[Record]:
    spec, cell = result["spec"], result["cells"]["AB"]
    evidence = []
    for card in spec.get("participating_objects", []):
        before = next(c for c in cell["fixture_cards"]["hand"] if _matches(c, card))
        after = next(
            (
                c
                for c in cell["final_cards"]["discard_pile"]
                if c["stable_idx"] == before["stable_idx"] and _matches(c, card)
            ),
            None,
        )
        if after is None:
            raise ValueError(f"声明的弃牌对象没有实际进入弃牌堆：{card}")
        evidence.append(
            {
                "card_id": _canonical(card),
                "operation": "discard",
                "from": "hand",
                "to": "discard_pile",
                "stable_idx": after["stable_idx"],
            }
        )
    if spec.get("object_factor"):
        card = next(c for c in cell["fixture_cards"]["hand"] if _matches(c, spec["a"]))
        if any(action.get("action") == "play" for action in cell["actions"]):
            raise ValueError("占位合法性题不执行卡牌")
        evidence.append(
            {
                "card_id": _canonical(spec["a"]),
                "operation": "inert_in_hand",
                "stable_idx": card["stable_idx"],
                "forced_play": False,
                "target_playable": bool(cell["Y"]["focus_playable"]),
            }
        )
    return evidence


def _metadata(result: Record, case: Record, split: str) -> Record:
    component, spec = case["component"], result["spec"]
    benefit = result["interaction"].get(component, 0) * _direction(component)
    cells = result["cells"]
    values = {k: cells[k]["Y"].get(component, 0) for k in ("0", "A", "B", "AB")}
    ids = _card_ids(spec)
    db_cards = {r["id"]: r for r in _db("cards")}
    sources = _sources(result, component, _names())
    related_relics = (
        [spec["a"], spec["b"]]
        if spec["kind"] == "relic_relic"
        else [spec["b"]]
        if spec["kind"] == "card_relic"
        else []
    )
    if not result["interaction"].get(component, 0):
        related_relics = [s["id"] for s in sources if s["kind"] == "relic"]
    object_evidence = _object_evidence(result)
    evidence = None
    reason = None
    if benefit < 0:
        reason = (
            "非攻击牌占位阻止交锋合法打出，未提交非法动作"
            if spec.get("object_factor")
            else "额外格挡被已有防御覆盖，四格显示减伤收益重复"
            if spec["kind"] == "relic_relic" and component == "player_hp_loss"
            else "实际抽到数量被回合内不能抽牌阻止"
            if "known_drawn" in component
            else "实际耗能增加"
            if "energy_spent" in component
            else "实际获得的格挡减少"
            if "block" in component
            else "开局能量减少使翻倍的边际收益下降"
            if component == "player_energy"
            else "被问伤害按收益方向出现负交互"
        )
        evidence = {
            "component": component,
            "benefit_direction": _direction(component),
            "four_cells": values,
            "raw_interaction": result["interaction"][component],
            "benefit_interaction": benefit,
        }
    return {
        "preview_only": True,
        "game_version": VERSION,
        "build_info": ENGINE.build_info(),
        "split": split,
        "split_seed": result["seed"],
        "fixture": spec,
        "four_cells": cells,
        "interaction": result["interaction"],
        "asked_component": component,
        "interaction_type": case["topic"],
        "interaction_polarity": "协同"
        if benefit > 0
        else "拮抗"
        if benefit < 0
        else "独立",
        "negative_or_waste": benefit < 0,
        "negative_reason": reason,
        "negative_evidence": evidence,
        "benefit_direction": _direction(component),
        "asked_benefit_interaction": benefit,
        "character": spec["character"],
        "card_ids": ids,
        "relic_ids": sorted(related_relics),
        "card_pool_roles": {id_: db_cards[id_]["character"] for id_ in ids},
        "card_rarities": {id_: db_cards[id_]["rarity"] for id_ in ids},
        "object_evidence": object_evidence,
        "measurement_mode": "legal_actions合法性查询"
        if spec.get("legal_check_only")
        else "实际执行",
        "measurement_definition": "B启用时请求检查目标牌是否有合法出牌动作，允许为1、不允许为0；B关闭无请求记0，不执行非法动作，不把异常记零"
        if spec.get("legal_check_only")
        else "按实际执行状态差测量",
        "influence_sources": sources,
        "source_count": len(sources),
        "active_relic_ids": sorted(s["id"] for s in sources if s["kind"] == "relic"),
        "four_cell_calculation": f"{values['AB']}-({values['A']})-({values['B']})+({values['0']})={result['interaction'].get(component, 0)}",
        "effect_definition": "各效果相对Y_0，交互为Y_AB-Y_A-Y_B+Y_0；focus字段测目标牌结算，合法性题测请求出牌的引擎合法性结果",
        "constructor_defaults": {
            "game_version": VERSION,
            "hp": HP,
            "max_hp": HP,
            "encounter": "NIBBITS_WEAK",
            "monsters": ["NIBBIT"],
            "ascension": 0,
            "enemy_hp_padding": ENEMY_PADDING,
        },
        "legacy_pair_seen": _pair_key(spec) in LEGACY_HIT_KEYS,
    }


def _row(
    id_: str,
    layer: int,
    split: str,
    question: str,
    answer: Record,
    answer_text: str,
    metadata: Record,
) -> Record:
    return {
        "id": id_,
        "layer": layer,
        "split": split,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM
                + ("只输出题目要求的JSON。" if split == "exam" else ""),
            },
            {"role": "user", "content": question},
            {
                "role": "assistant",
                "content": json.dumps(answer, ensure_ascii=False)
                if split == "exam"
                else answer_text,
            },
        ],
        "question": question,
        "answer": answer,
        "answer_text": answer_text,
        "metadata": metadata,
    }


def _target(spec: Record) -> str:
    return (
        spec["b"]
        if spec["kind"] == "card_card"
        else spec["probe"][-1]
        if spec["kind"] == "relic_relic"
        else spec["a"]
    )


def _measure_label(case: Record) -> tuple[str, str]:
    key = case["component"]
    if key in {"enemy_hp_loss", "focus_enemy_hp_loss"}:
        return "让敌人失去多少生命", "点"
    if key in {"player_hp_loss", "focus_player_hp_loss"}:
        return "自己失去多少生命", "点"
    if "energy_spent" in key:
        return "这张牌实际耗多少能量", "点"
    if key == "player_energy":
        return "剩下多少能量", "点"
    if key == "hand_cost_total":
        return "剩余球状闪电本回合耗多少能量", "点"
    if key == "focus_playable":
        return "交锋能否合法打出", "个合法出牌选项"
    if "known_drawn" in key:
        return "这张牌实际抽到几张牌", "张"
    if "block" in key:
        return "这张牌实际获得多少格挡", "点"
    power = key.split(":")[-1]
    return {
        "POISON": "敌人共有几层中毒",
        "DOOM": "这张牌施加几层灾厄",
        "STRENGTH": "这张牌结算时自己获得几层力量",
    }[power], "层"


def _context(case: Record, names: Record) -> str:
    spec = case["spec"]
    text = "本场第一次出牌，敌人生命充足且没有格挡。"
    if spec.get("object_factor"):
        text += "手中有交锋，再放入一张候选牌；期间不出牌也不抽牌。"
    elif spec["hand"] is not None:
        counts = Counter(spec["hand"])
        text += (
            "当前手牌为"
            + "、".join(f"{n}张{_name(c, names)}" for c, n in counts.items())
            + "。"
        )
    if spec["draw"] and not spec.get("object_factor"):
        text += f"已知抽牌堆只有{len(spec['draw'])}张伤口。"
    if case["topic"] == "格挡":
        text += "自己当前没有格挡。"
    if spec["end_turn"]:
        text += "敌人本回合攻击12点；牌打完后结束回合，等待下一回合开始。"
    if case["topic"] == "能量":
        text += "基础开局能量3，计入遗物开局效果。"
    return text


def _explanation(case: Record, result: Record) -> str:
    """算式中的数值从实际四格读取，机制解释只对应逐组复核过的触发器。"""
    key = case["key"]
    comp = case["component"]
    cells = result["cells"]
    v = cells["AB"]["Y"].get(comp, 0)
    baseline = cells["B" if case["spec"]["kind"] == "card_card" else "A"]["Y"].get(
        comp, 0
    )
    texts = {
        "case00": f"腐化让技能本回合免费，坚毅从{baseline}费变为{v}费。",
        "case01": f"火焰屏障原格挡{baseline}，脆弱乘0.75向下取整，得到{v}。",
        "case02": f"祭品本身抽{baseline}张，失去生命触发百年积木再抽3张，共{v}张。",
        "case03": f"放血原本失去{baseline}点生命，钨合金棍减少1点，得到{v}点。",
        "case04": "耸肩无视原给8格挡，有锚时已有18格挡，足够挡住12点攻击；石头再加1也不再减少受伤，这部分格挡被浪费。",
        "case05": f"旋风斩每段5点，化学物X使3次攻击增加到5次，5×5＝{v}。",
        "case06": f"匕首雨每段4点，虚弱后每段3点，两段共{v}点。",
        "case07": f"异蛇头骨先加1层，再由不安油灯翻倍：（5＋1）×2＝{v}层中毒。",
        "case08": f"计算下注+丢弃疑虑、煤灰和防御三张牌，结实绷带每张给3格挡，3×3＝{v}。",
        "case09": f"灵动步法原耗{baseline}能量，带刺手甲加1，实际耗{v}。",
        "case10": "子弹时间使回合内不能抽牌，灵魂牌面上的抽2张落空，实际抽到0张。",
        "case11": f"切割+原伤害{baseline}，投斧对零费攻击加9，得到{v}。",
        "case12": f"第一张利爪让另一张利爪伤害加2，3＋2＝{v}。",
        "case13": f"寒流生成冰霜，2层集中让冰霜给2＋2＝4格挡，受到12－4＝{v}点伤害。",
        "case14": "小提琴使回合内不能抽牌，冷静头脑牌面上的抽1张落空，实际抽到0张。",
        "case15": f"面包让开局能量3－2＝1，双倍能量先付1后翻倍：（1－1）×2＝{v}。",
        "case16": f"灯笼让开局有4能量，先付1再翻倍得到6；冰淇淋保留6，下回合恢复3，共{v}。",
        "case17": "自动化是能力牌，干瘪之手让唯一剩余的球状闪电本回合免费，1费变0费。",
        "case18": "多尼斯异鸟蛋是任务牌，不是攻击牌；交锋要求手牌全是攻击牌，因此不能合法打出。",
        "case19": f"荒疫打击已施加灾厄，死亡之门获得三次6格挡，6×3＝{v}。",
        "case20": f"死神形态原耗{baseline}能量，带刺手甲加1，实际耗{v}。",
        "case21": f"吞噬生命是能力牌，棋子触发一次，实际抽到{v}张。",
        "case22": f"死亡使者原施加{baseline}层灾厄，不安油灯翻倍后为{v}层。",
        "case23": f"摧残原伤害{baseline}，虚弱乘0.75向下取整，得到{v}。",
        "case24": f"碰撞轨迹生成1张碎屑，武器库因此触发一次，获得{v}层力量。",
        "case25": f"迫降+原伤害{baseline}，易伤乘1.5向下取整，得到{v}。",
        "case26": f"原格挡{baseline}，脆弱乘0.75向下取整，得到{v}。",
        "case27": f"天穹之力每段（6＋8）×1.5＝21，三段21×3＝{v}。",
        "case28": f"战火铸就+受微型大炮加成，{baseline}＋3＝{v}。",
        "case29": f"群星之子原耗{baseline}能量，带刺手甲加1，实际耗{v}。",
    }
    return texts[key]


def _factor_name(spec: Record, names: Record) -> str:
    return _name(spec["a"] if spec["kind"] == "card_card" else spec["b"], names)


def _pair_question(
    result: Record, case: Record, split: str, index: int, names: Record
) -> Record:
    spec, comp = case["spec"], case["component"]
    baseline_cell = "B" if spec["kind"] == "card_card" else "A"
    v = result["cells"]["AB"]["Y"].get(comp, 0)
    baseline = result["cells"][baseline_cell]["Y"].get(comp, 0)
    delta = v - baseline
    word = "多" if delta > 0 else "少"
    factor = _factor_name(spec, names)
    if spec.get("object_factor"):
        setup = f"额外放入{_name(spec['a'], names)}，检查交锋的合法出牌选项。"
    elif spec["kind"] == "card_card":
        setup = f"先打出{_name(spec['a'], names)}，再打出{_name(spec['b'], names)}。"
    elif spec["kind"] == "card_status":
        owner, _, amount = STATUS[spec["b"]]
        setup = f"{'自己' if owner == 'player' else '敌人'}有{amount}层{spec['b']}，打出{_name(spec['a'], names)}。"
    elif spec["kind"] == "relic_relic":
        setup = (
            f"同时持有{names[spec['a']]}和{names[spec['b']]}，打出"
            + "、再打".join(_name(c, names) for c in spec["probe"])
            + "。"
        )
    else:
        setup = f"持有{names[spec['b']]}，打出{_name(spec['a'], names)}。"
    ask, unit = _measure_label(case)
    question = _context(case, names) + setup + f"{ask}？比没有{factor}时{word}多少？"
    if split == "exam":
        if comp == "focus_playable":
            question += "结果1表示能合法打出，0表示不能。"
        question += '输出JSON：{"结果":整数,"变化":整数}。'
    text = (
        _explanation(case, result)
        + f"没有{factor}时是{baseline}{unit}，{word}{abs(delta)}{unit}。"
    )
    meta = _metadata(result, case, split)
    meta["comparison_cell"] = baseline_cell
    return _row(
        f"combo.pairs.{split}.{index:03}",
        1,
        split,
        question,
        {"结果": v, "变化": delta},
        text,
        meta,
    )


def _identify_question(
    hit: Record,
    zeros: list[Record],
    case: Record,
    split: str,
    index: int,
    names: Record,
    seed: int,
) -> Record:
    options = [hit, *zeros]
    random.Random(seed).shuffle(options)
    labels = "甲乙丙丁"
    correct = next(label for label, r in zip(labels, options, strict=True) if r is hit)
    spec = case["spec"]
    operations = {
        "case00": "让坚毅免费",
        "case01": "使火焰屏障获得的格挡减少",
        "case02": "使祭品实际抽到的牌更多",
        "case03": "减少放血造成的生命损失",
        "case04": "提供额外格挡，但这部分格挡不再减少本回合受伤",
        "case05": "增加旋风斩攻击次数",
        "case06": "使匕首雨伤害减少",
        "case07": "进一步增加中毒",
        "case08": "在丢弃这三张牌时获得格挡",
        "case09": "使灵动步法耗能增加",
        "case10": "让灵魂的牌面抽牌落空",
        "case11": "使切割伤害增加",
        "case12": "使第二张利爪伤害增加",
        "case13": "让冰霜提供更多格挡，减少受伤",
        "case14": "让冷静头脑的牌面抽牌落空",
        "case15": "使能量翻倍的边际收益减少",
        "case16": "让下回合开始时的能量更多",
        "case17": "让球状闪电本回合免费",
        "case18": "让交锋不能合法打出",
        "case19": "让死亡之门额外获得两次格挡",
        "case20": "使死神形态耗能增加",
        "case21": "让吞噬生命实际抽到牌",
        "case22": "使死亡使者施加更多灾厄",
        "case23": "使摧残伤害减少",
        "case24": "让碰撞轨迹生成碎屑时获得力量",
        "case25": "使迫降伤害增加",
        "case26": "使获得的格挡减少",
        "case27": "进一步增加天穹之力伤害",
        "case28": "使升级的攻击牌额外造成伤害",
        "case29": "使群星之子耗能增加",
    }
    if spec.get("object_factor"):
        prompt = "在手中多放入下面哪张牌，会让交锋不能合法打出？"
    elif spec["kind"] == "card_card":
        prompt = f"先打下面哪张牌，再打{_name(spec['b'], names)}，会{operations[case['key']]}？"
    elif spec["kind"] == "card_status":
        prompt = f"哪项状态会{operations[case['key']]}？打出{_name(spec['a'], names)}。"
    elif spec["kind"] == "relic_relic":
        prompt = (
            f"已持有{names[spec['a']]}，再持有哪件遗物，打出"
            + "、再打".join(_name(c, names) for c in spec["probe"])
            + f"，会{operations[case['key']]}？"
        )
    else:
        prompt = (
            f"打出{_name(spec['a'], names)}时，哪件遗物会{operations[case['key']]}？"
        )

    def option_name(r: Record) -> str:
        s = r["spec"]
        if s["kind"] == "card_status":
            who, _, amount = STATUS[s["b"]]
            return f"{'自己' if who == 'player' else '敌人'}有{amount}层{s['b']}"
        return _name(s["a"] if s["kind"] == "card_card" else s["b"], names)

    question = _context(case, names) + prompt
    question += (
        "；".join(
            f"{label}：{option_name(r)}"
            for label, r in zip(labels, options, strict=True)
        )
        + "。"
    )
    if split == "exam":
        question += '输出JSON：{"选项":"甲或乙或丙或丁"}。'
    meta = _metadata(hit, case, split)
    meta["options"] = [
        {"label": label, **_metadata(r, case, split)}
        for label, r in zip(labels, options, strict=True)
    ]
    text = (
        f"选{correct}，{option_name(hit)}。"
        + _explanation(case, hit)
        + "其余三项在这个局面不改变被问效果。"
    )
    return _row(
        f"combo.identify.{split}.{index:03}",
        4,
        split,
        question,
        {"选项": correct},
        text,
        meta,
    )


def _coverage(records: list[Record]) -> Record:
    return {
        "count": len(records),
        "by_character": dict(Counter(r["metadata"]["character"] for r in records)),
        "by_kind": dict(Counter(r["metadata"]["fixture"]["kind"] for r in records)),
        "by_interaction_type": dict(
            Counter(r["metadata"]["interaction_type"] for r in records)
        ),
        "negative_or_waste": sum(r["metadata"]["negative_or_waste"] for r in records),
        "denominator": len(records),
        "distinct_card_count": len(
            {c for r in records for c in r["metadata"]["card_ids"]}
        ),
        "distinct_card_ids": sorted(
            {c for r in records for c in r["metadata"]["card_ids"]}
        ),
        "effective_relic_count": len(
            {c for r in records for c in r["metadata"]["active_relic_ids"]}
        ),
        "effective_relic_ids": sorted(
            {c for r in records for c in r["metadata"]["active_relic_ids"]}
        ),
        "multi_source_count": sum(r["metadata"]["source_count"] >= 2 for r in records),
        "rarity_counts": dict(
            Counter(
                {
                    card: rarity
                    for r in records
                    for card, rarity in r["metadata"]["card_rarities"].items()
                }.values()
            )
        ),
        "rarities_present": sorted(
            {
                rarity
                for r in records
                for rarity in r["metadata"]["card_rarities"].values()
            }
        ),
        "card_pool_roles": dict(
            Counter(
                {
                    card: role
                    for r in records
                    for card, role in r["metadata"]["card_pool_roles"].items()
                }.values()
            )
        ),
        "card_pool_role_occurrences": dict(
            Counter(
                pool
                for r in records
                for pool in r["metadata"]["card_pool_roles"].values()
            )
        ),
        "groups_by_character": {
            role: len(
                {
                    _group_key(r["metadata"]["fixture"])
                    for r in records
                    if r["metadata"]["character"] == role
                }
            )
            for role in CHARACTERS.values()
        },
    }


def _make_questions(results: list[Record]) -> tuple[Record, Record]:
    names, rows = _names(), {}
    lookup = {_spec_key(r["spec"]): r for r in results}
    for split, start in (("train", TRAIN_SEED), ("exam", EXAM_SEED)):
        pairs, identify = [], []
        for case in [c for c in _catalog() if c["split"] == split]:
            seed = start + len(pairs)
            screened = lookup.get(_spec_key(case["spec"]))
            if not screened or screened["status"] != "measured":
                raise ValueError(
                    f"题目筛查失败：{case['key']} {screened and screened.get('error')}"
                )
            hit = measure(case["spec"], seed)
            if hit["status"] != "measured" or not hit["interaction"].get(
                case["component"], 0
            ):
                raise ValueError(
                    f"被问分量不是非零交互：{case['key']} {hit.get('error')}"
                )
            candidates = _option_specs(case)
            random.Random(seed).shuffle(candidates)
            zeros = []
            for candidate in candidates:
                prior = lookup.get(_spec_key(candidate))
                if not prior or prior["status"] != "measured" or prior["nonzero"]:
                    continue
                zero = measure(candidate, seed)
                if zero["status"] == "measured" and not zero["nonzero"]:
                    zeros.append(zero)
                if len(zeros) == 3:
                    break
            if len(zeros) != 3:
                raise ValueError(
                    f"缺少三个同夹具全零干扰项：{case['key']} {len(zeros)}"
                )
            pairs.append(_pair_question(hit, case, split, len(pairs), names))
            identify.append(
                _identify_question(hit, zeros, case, split, len(identify), names, seed)
            )
        rows[f"pairs_{split}"] = pairs
        rows[f"identify_{split}"] = identify
    distribution = {name: _coverage(records) for name, records in rows.items()}
    layers = {
        str(layer): _coverage(
            [r for records in rows.values() for r in records if r["layer"] == layer]
        )
        for layer in (1, 4)
    }
    for name, d in distribution.items():
        if d["negative_or_waste"] * 4 < d["count"] or set(
            d["by_interaction_type"]
        ) != set(TOPICS):
            raise ValueError(f"负面比例或机制覆盖不足：{name}")
    for layer, d in layers.items():
        if set(d["card_pool_roles"]) != {r["character"] for r in _db("cards")}:
            raise ValueError(f"层{layer}没有覆盖全部数据库类别")
        if set(d["rarities_present"]) != {r["rarity"] for r in _db("cards")}:
            raise ValueError(f"层{layer}没有覆盖十种rarity")
        if (
            d["distinct_card_count"] < 20
            or d["effective_relic_count"] < 10
            or min(d["groups_by_character"].values()) < 4
        ):
            raise ValueError(f"角色或不同卡/生效遗物覆盖不足：层{layer} {d}")
        if (
            min(
                d["by_kind"].get(k, 0)
                for k in ("card_card", "card_status", "relic_relic")
            )
            < 4
        ):
            raise ValueError(f"四类夹具覆盖不足：层{layer}")
    rec1 = [
        "combo.pairs.train.000",
        "combo.pairs.train.010",
        "combo.pairs.train.005",
        "combo.pairs.exam.007",
    ]
    return rows, {
        "question_counts": {k: len(v) for k, v in rows.items()},
        "question_distribution": distribution,
        "layer_coverage": layers,
        "train_seed": TRAIN_SEED,
        "exam_seed": EXAM_SEED,
        "recommended_special_ids": {
            "layer1": [
                "combo.pairs.train.006",
                "combo.pairs.train.012",
                "combo.pairs.exam.002",
                "combo.pairs.exam.005",
            ],
            "layer4": [
                "combo.identify.train.006",
                "combo.identify.train.012",
                "combo.identify.exam.002",
                "combo.identify.exam.005",
            ],
        },
        "recommended_ids": {
            "layer1": rec1,
            "layer4": [s.replace("pairs", "identify") for s in rec1],
        },
    }


def _audit_try_play(cs: Any, card: str) -> Record | None:
    wire = _checked_wire(cs)
    index = next(
        (i for i, c in enumerate(wire["deck"]["hand"]) if _matches(c, card)), None
    )
    if index is None or not any(
        a["action"] == "play" and a["card_index"] == index for a in cs.legal_actions()
    ):
        return None
    actions: list[Record] = []
    observed = _play(cs.clone(), card, actions)
    return {"actions": actions, "action_audit": observed["steps"]}


def _audit_resources(cs: Any) -> Any:
    """审计的明确资源前提；牌字典完整传递，不以wire默认值造牌或取答案。"""
    wire = _checked_wire(cs)
    original_cards = copy.deepcopy(wire["deck"])
    wire["player"]["energy"] = 30
    wire["player"]["stars"] = 30
    wire["encounter"][0]["hp"] += ENEMY_PADDING
    wire["encounter"][0]["max_hp"] += ENEMY_PADDING
    assert wire["deck"] == original_cards
    result = ENGINE.state_from_dict(wire)
    _checked_wire(result)
    return result


def audit_availability() -> Record:
    """逐身份操作审计，与组合网格独立；inert表示本次仅验证占位/弃牌。"""
    start = time.perf_counter()
    usable: list[str] = []
    roles: dict[str, str] = {}
    unavailable: dict[str, str] = {}
    evidence: Record = {}
    failures: Counter[str] = Counter()
    variants = 0
    for row in _db("cards"):
        id_, character = row["id"], CHARACTERS.get(row["character"], "Ironclad")
        witness: Record | None = None
        success: Record | None = None
        last_reason = "未获得原生实例"
        for upgraded in (False, True):
            requested = id_ + ("+1" if upgraded else "")
            variants += 1
            try:
                cs = _build([requested], [], character, 856001)
                wire = _checked_wire(cs)
                native = next(
                    (
                        c
                        for pile in wire["deck"].values()
                        for c in pile
                        if _matches(c, requested)
                    ),
                    None,
                )
                if native is None:
                    raise ValueError("原生身份未出现")
                if any(_matches(c, requested) for c in wire["deck"]["hand"]):
                    witness = {
                        "requested_card": requested,
                        "actual_upgraded": bool(native["upgraded"]),
                        "character": character,
                        "seed": 856001,
                        "mode": "native_hand_occupancy",
                        "native_card": native,
                        "hand_size": len(wire["deck"]["hand"]),
                    }
                played = _audit_try_play(cs, requested)
                if played:
                    success = {**(witness or {}), "mode": "native_execution", **played}
                    break
                rich = _audit_resources(cs)
                played = _audit_try_play(rich, requested)
                if played:
                    success = {
                        **(witness or {}),
                        "mode": "resource_execution",
                        "resource_premises": {"energy": 30, "stars": 30},
                        **played,
                    }
                    break
                # 仅一个有限的明确夹具，给需要手牌/弃牌/充能球前提的卡准备原生对象。
                support = [requested, "DEFEND_IRONCLAD", "STRIKE_IRONCLAD", "ZAP"]
                ready = _audit_resources(_build(support, [], character, 856001))
                setup: list[Record] = []
                for prep in (None, "DEFEND_IRONCLAD", "STRIKE_IRONCLAD", "ZAP"):
                    if prep is not None and _audit_try_play(ready, prep):
                        _play(ready, prep, setup)
                    played = _audit_try_play(ready, requested)
                    if played:
                        success = {
                            **(witness or {}),
                            "mode": "supported_execution",
                            "deck": support,
                            "setup_actions": copy.deepcopy(setup),
                            "resource_premises": {"energy": 30, "stars": 30},
                            **played,
                        }
                        break
                if success:
                    break
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                if (
                    not isinstance(
                        exc, (ValueError, RuntimeError, StopIteration, TypeError)
                    )
                    and type(exc).__name__ != "PanicException"
                ):
                    raise
                text = str(exc)
                last_reason = (
                    "绑定不支持身份"
                    if text.startswith("unknown ")
                    else "不可升级请求"
                    if text.startswith("不可升级请求")
                    else "原生身份不一致"
                    if text == "原生身份未出现"
                    else "夹具执行条件未满足"
                )
                failures[last_reason] += 1
        if success:
            usable.append(id_)
            roles[id_] = "playable"
            evidence[id_] = success
        elif witness:
            # 不强行打出；优先再提交真实Survivor弃牌，失败仍保留已观察到的手牌占位。
            requested = witness["requested_card"]
            try:
                cs = _build(["SURVIVOR", requested], [], character, 856001)
                actions: list[Record] = []
                _play(cs, "SURVIVOR", actions)
                after = _checked_wire(cs)
                if any(_matches(c, requested) for c in after["deck"]["discard_pile"]):
                    witness = {
                        **witness,
                        "mode": "native_legal_discard",
                        "deck": ["SURVIVOR", requested],
                        "actions": actions,
                        "discard_verified": True,
                        "discarded_card": next(
                            c
                            for c in after["deck"]["discard_pile"]
                            if _matches(c, requested)
                        ),
                    }
            except (ValueError, RuntimeError, StopIteration, TypeError):
                pass
            usable.append(id_)
            roles[id_] = "inert"
            evidence[id_] = witness
        else:
            unavailable[id_] = last_reason
    all_ids = {r["id"] for r in _db("cards")}
    assert (
        set(usable).isdisjoint(unavailable)
        and set(usable) | set(unavailable) == all_ids
    )
    return {
        "usable_card_ids": sorted(usable),
        "unavailable_reasons": unavailable,
        "roles": roles,
        "evidence": evidence,
        "game_version": VERSION,
        "audit_stats": {
            "identities": len(all_ids),
            "variant_attempts": variants,
            "usable": len(usable),
            "unavailable": len(unavailable),
            "roles": dict(Counter(roles.values())),
            "witness_modes": dict(Counter(e["mode"] for e in evidence.values())),
            "attempt_failure_categories": dict(failures),
            "audit_wall_seconds": time.perf_counter() - start,
        },
        "audit_scope": "逐身份至少一种原生请求形态：playable有实际合法执行；inert只有原生占位或合法弃牌证据，表示本审计未验证其执行，不表示该牌全局不能打出；未执行组合网格",
    }


def _full_estimate(denominator: Record, seconds: float, attempted: int) -> Record:
    n, relics = denominator["card_forms"], denominator["database_relics"]
    by_kind = {
        "card_relic": n * relics,
        "card_status": n * len(STATUS),
        "card_card": n**2,
        "relic_relic": relics * (relics - 1) // 2 * 3,
    }
    rate = seconds / attempted
    return {
        "scope": "数据库全部595身份×基础/升级＝1190请求形态，A0，含事件/诅咒/任务/状态/衍生与跨角色组合；不可升级请求与不可打出单列",
        "cards": n // 2,
        "card_forms": n,
        "ascension": 0,
        "by_kind_attempts": by_kind,
        "status_conditions": {
            name: {"owner": owner, "power": power, "amount": amount}
            for name, (owner, power, amount) in STATUS.items()
        },
        "total_attempts": sum(by_kind.values()),
        "estimated_cpu_seconds": sum(by_kind.values()) * rate,
        "seconds_per_attempt_observed": rate,
        "card_pair_rule": "1190请求形态的有序对允许重复，即1190²；同形态自配对用构造器生成两张独立牌实例，不将同一个实例打两次",
        "trigger_multipliers_included": {
            "card_relic": 1,
            "card_status": 1,
            "card_card": 1,
            "relic_relic": 3,
        },
        "seed_repeats": 1,
        "upgrade_multiplier_already_included": True,
        "method": "按当前抽样与定向夹具尝试均值线性外推，新增触发器另行计时",
    }


def _legacy_comparison(results: list[Record]) -> Record:
    path = ROOT / "data/knowledge/v0/preview_combo/pairs_round2_hits.json"
    reference = json.loads(path.read_text())["results"] if path.exists() else []
    keys = {_spec_key(r["spec"]) for r in reference}
    hits = [r for r in results if r["status"] == "measured" and r["nonzero"]]
    new = [r for r in hits if _spec_key(r["spec"]) not in keys]
    new_pairs = [r for r in hits if _pair_key(r["spec"]) not in LEGACY_HIT_KEYS]
    return {
        "reference_hits": 93,
        "reference_unique_canonical_pairs": len(LEGACY_HIT_KEYS),
        "reference_fixtures_remeasured": sum(
            _spec_key(r["spec"]) in keys for r in results
        ),
        "reference_hits_reproduced": sum(_spec_key(r["spec"]) in keys for r in hits),
        "new_hit_fixtures": len(new),
        "new_canonical_pairs": len({_pair_key(r["spec"]) for r in new_pairs}),
        "new_pair_examples": [
            {
                "kind": c["spec"]["kind"],
                "a": c["spec"]["a"],
                "b": c["spec"]["b"],
                "character": c["spec"]["character"],
                "component": c["component"],
                "topic": c["topic"],
            }
            for c in _catalog()
            if _pair_key(c["spec"]) not in LEGACY_HIT_KEYS
        ],
        "new_hit_records": [
            {
                "fixture": r["spec"],
                "nonzero": r["nonzero"],
                "canonical_pair_previously_seen": _pair_key(r["spec"])
                in LEGACY_HIT_KEYS,
            }
            for r in new
        ],
    }


def _previous_preview_comparison(results: list[Record]) -> Record:
    path = ROOT / "data/knowledge/v0/preview_combo/pairs_round3_hits.json"
    reference = json.loads(path.read_text())["results"] if path.exists() else []
    keys = {_spec_key(r["spec"]) for r in reference}
    hits = [r for r in results if r["status"] == "measured" and r["nonzero"]]
    return {
        "reference_fixtures": len(reference),
        "reference_hits_reproduced": sum(_spec_key(r["spec"]) in keys for r in hits),
        "new_hit_fixtures": sum(_spec_key(r["spec"]) not in keys for r in hits),
        "reference_file": "pairs_round3_hits.json",
    }


def generate(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    specs, denominator = screen_specs()
    results = [measure(spec) for spec in specs]
    seconds = time.perf_counter() - start
    availability = audit_availability()
    rows, question_stats = _make_questions(results)
    stats = {
        **_summary(results),
        **question_stats,
        "preview_only": True,
        "game_version": VERSION,
        "build_info": ENGINE.build_info(),
        "availability": availability,
        "screen_seed": SCREEN_SEED,
        "screening_wall_seconds": seconds,
        "legacy_round2_comparison": _legacy_comparison(results),
        "previous_preview_comparison": _previous_preview_comparison(results),
        "source_count_rule": "仅计AB被问值有非零逐项消融差的前置牌/占位影响对象/状态/遗物；遗物到能力同因果链计1，被弃对象的多次同一遗物触发不重复计来源；目标牌本身与升级不计，边际贡献为0的来源不计",
        "metric_definitions": {
            "draw_count": "当前剩余抽牌堆张数，不是抽到数",
            "known_drawn": "逐动作核对：动作前抽牌堆中的实例，动作后实际进入手牌的数量；定向题补牌全部已知，且无重洗或生成混入",
            "play_energy_spent": "出牌及其选择过程实际能量减少量；能量生成时可为负，本批费用题均不生成能量",
            "player_energy": "最终实际剩余能量，保留开局遗物增减",
            "focus_metrics": "测目标牌动作及选择的实际结算；合法性题单独由legal_actions读取请求动作是否可用，未提交非法动作；B关闭无请求记0，不把前置牌自身伤害/耗能算入目标值",
            "interaction_polarity": "按被问分量的收益方向调整四格差；正为协同、负为拮抗、零为独立",
        },
        "denominators": denominator,
        "sampling_only": True,
        "cpu_workers": 1,
        "threads_per_worker": 1,
        "by_kind": {
            k: _summary([r for r in results if r["spec"]["kind"] == k])
            for k in ("card_relic", "card_status", "card_card", "relic_relic")
        },
        "by_trigger": {
            k: _summary([r for r in results if r["spec"]["trigger"] == k])
            for k in sorted({s["trigger"] for s in specs})
        },
        "full_estimate": _full_estimate(denominator, seconds, len(specs)),
        "legacy": {
            "included_in_current_counts": False,
            "description": "此前130基础牌×298遗物网格不计入本轮抽样、耗时与分母",
        },
        "hand_limit": 10,
        "hand_check": "构造后、布局后、每步动作前后均检查；抽牌上限由引擎处理",
    }
    for name, records in rows.items():
        (output_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        )
    (output_dir / "pairs_screen.json").write_text(
        json.dumps(
            {
                "preview_only": True,
                "game_version": VERSION,
                "build_info": ENGINE.build_info(),
                "pool": enumerate_pool(),
                "denominators": denominator,
                "results": results,
            },
            ensure_ascii=False,
        )
    )
    stats["total_wall_seconds"] = time.perf_counter() - start
    (output_dir / "pairs_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2)
    )
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=release_path('PAIRS_DATA_KNOWLEDGE_V0_PREVIEW_COMBO', 'data/knowledge/v0/preview_combo')
    )
    print(
        json.dumps(
            generate(parser.parse_args().output_dir), ensure_ascii=False, indent=2
        )
    )
