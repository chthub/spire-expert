"""层1/4全请求网格。32个低优先级单线程worker；命中/计数分片流式落盘。"""

from __future__ import annotations

from release_config import path as release_path

import copy
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

from datagen.knowledge import terminology as T

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[_var] = "1"

from datagen.knowledge.combo import pairs

Record = dict[str, Any]
VERSION = pairs.VERSION
ENGINE: Any = pairs.ENGINE
SCREEN_SEED = 873001
TRAIN_SEED = 884001
EXAM_SEED = 895001
CHUNK = 4000
STRATEGY = "full-pairs-belief-each-step-v1"
PLAN = {
    "card_relic": 1190 * 298,
    "card_status": 1190 * 7,
    "card_card": 1190**2,
    "relic_relic": 298 * 297 // 2 * 3,
}
TOTAL = sum(PLAN.values())
_POOL: list[Record] = []
_RELICS: list[str] = []
_ROLES: dict[str, str] = {}
_RR: list[tuple[str, str]] = []


def _dump(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:24]


def _init(roles: dict[str, str]) -> None:
    current = os.getpriority(os.PRIO_PROCESS, 0)
    if current < 10:
        os.nice(10 - current)
    _POOL[:] = pairs.enumerate_pool()
    _RELICS[:] = [r["id"] for r in pairs._db("relics")]
    _ROLES.clear()
    _ROLES.update(roles)
    _RR[:] = list(itertools.combinations(_RELICS, 2))


def _inert(card: str) -> bool:
    return _ROLES.get(pairs._canonical(card)) == "inert"


def grid_spec(kind: str, index: int) -> Record:
    if not _POOL:
        raise RuntimeError("worker未初始化")
    if kind == "card_relic":
        i, j = divmod(index, len(_RELICS))
        a, b, role = _POOL[i]["card"], _RELICS[j], _POOL[i]["character"]
        mode = "presence" if _inert(a) else "play"
    elif kind == "card_status":
        i, j = divmod(index, len(pairs.STATUS))
        a, b, role = _POOL[i]["card"], list(pairs.STATUS)[j], _POOL[i]["character"]
        mode = "presence" if _inert(a) else "play"
    elif kind == "card_card":
        i, j = divmod(index, len(_POOL))
        a, b, role = _POOL[i]["card"], _POOL[j]["card"], _POOL[j]["character"]
        mode = (
            "both_presence"
            if _inert(a) and _inert(b)
            else "object"
            if _inert(a)
            else "play"
        )
        if _inert(b) and not _inert(a):
            a, b, role = b, a, _POOL[i]["character"]
            mode = "object"
    elif kind == "relic_relic":
        i, trigger = divmod(index, 3)
        a, b = _RR[i]
        probe = (
            ["INFLAME", "TWIN_STRIKE"],
            ["SURVIVOR", "WOUND"],
            ["DEFEND_IRONCLAD"],
        )[trigger]
        return {
            "kind": kind,
            "a": a,
            "b": b,
            "character": "Ironclad",
            "mode": "play",
            "probe": [c for c in probe if c != "WOUND"],
            "fixed_hand": list(probe),
            "end_turn": trigger == 2,
            "trigger": ("power_play", "discard", "next_turn_start")[trigger],
            "numeric": {},
            "extra_hand": [],
            "draw_fillers": 0,
        }
    else:
        raise ValueError(kind)
    return {
        "kind": kind,
        "a": a,
        "b": b,
        "character": role,
        "mode": mode,
        "probe": [],
        "fixed_hand": None,
        "end_turn": mode in {"presence", "both_presence"},
        "trigger": "held_end_turn"
        if mode in {"presence", "both_presence"}
        else "single_play",
        "numeric": {},
        "extra_hand": [],
        "draw_fillers": 0,
    }


def _requested(spec: Record, a: bool, b: bool) -> list[str]:
    kind, mode = spec["kind"], spec["mode"]
    qa = int(spec.get("numeric", {}).get("copies_a", 1))
    qb = int(spec.get("numeric", {}).get("copies_b", 1))
    if kind == "relic_relic":
        cards = list(spec["fixed_hand"]) + [spec["probe"][-1]] * (qb - 1)
    elif mode == "presence":
        cards = [spec["a"]] * qa if a else []
    elif mode == "both_presence":
        cards = ([spec["a"]] * qa if a else []) + ([spec["b"]] * qb if b else [])
    elif kind == "card_card" and mode == "object":
        cards = ([spec["a"]] * qa if a else []) + [spec["b"]] * qb
    elif kind == "card_card":
        cards = [spec["a"]] * qa + [spec["b"]] * qb
    else:
        cards = [spec["a"]] * qa
    return cards + list(spec.get("extra_hand", []))


@cache
def _baseline(character: str, seed: int) -> tuple[Record, int, int]:
    state = pairs._build([], [], character, seed)
    wire = pairs._checked_wire(state)
    return wire["rng_counters"], state.rng_fingerprint()[-1], wire["encounter"][0]["hp"]


@cache
def _extra_card(card: str, character: str, seed: int) -> Record:
    native = pairs._build([card], [], character, seed)
    wire = pairs._checked_wire(native)
    baseline, legacy, _ = _baseline(character, seed)
    if (
        any(v != baseline[k] for k, v in wire["rng_counters"].items() if k != "shuffle")
        or native.rng_fingerprint()[-1] != legacy
    ):
        raise ValueError("随机分支未展开：额外牌实例的原生构造包含随机效果")
    found = next(
        (
            c
            for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
            for c in wire["deck"][p]
            if pairs._matches(c, card)
        ),
        None,
    )
    if found is None:
        raise ValueError("额外牌原生实例不存在")
    return found


def _ctor_observable(wire: Record) -> Record:
    comparable = copy.deepcopy(wire)
    for key in ("rng", "rng_counters", "combat_id"):
        comparable.pop(key, None)
    comparable["deck"]["hand"].sort(key=lambda c: c["stable_idx"])
    return comparable


def _fixed_single_layout(wire: Record) -> bool:
    deck = wire["deck"]
    return (
        sum(len(deck[p]) for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile"))
        <= 1
        and wire["rng_counters"]["shuffle"] == 0
        and len(set(deck.get("pinned_top", []) + deck.get("pinned_bottom", [])))
        == len(deck["draw_pile"])
    )


@lru_cache(maxsize=4096)
def _prove_initial_order(
    deck: tuple[str, ...], relics: tuple[str, ...], character: str, seed: int
) -> Record:
    state = pairs._build(list(deck), list(relics), character, seed)
    wire = pairs._checked_wire(state)
    held = wire["deck"]["hand"]
    n = len(held)
    if _fixed_single_layout(wire):
        return {"permutations": 1, "covered": 1}
    # 一次Fisher-Yates的整个有限空间：N个不同原生实例的N!种顺序。
    # 每种顺序都必须真实覆盖并给出相同的完整序列化状态（仅忽略手牌顺序和随机游标）。
    if any(wire["deck"][p] for p in ("draw_pile", "discard_pile", "exhaust_pile")):
        raise ValueError("未知牌序不可测：开局初抽/自动移动分支未展开")
    if {c["stable_idx"] for c in held} != set(range(1, n + 1)):
        raise ValueError("未知牌序不可测：开局实例流不能还原为一次完整抽取")
    if wire["rng_counters"]["shuffle"] != max(0, n - 1):
        raise ValueError("未知牌序不可测：开局洗牌次数超出一次排列，未展开")
    target = math.factorial(n)
    if target > 120:
        raise ValueError("未知牌序不可测：开局排列空间超过当前穷尽上限120")
    reference = _ctor_observable(wire)
    seen = {tuple(c["stable_idx"] for c in held)}
    baseline = wire["rng_counters"]
    legacy = state.rng_fingerprint()[-1]
    for offset in range(1, max(32, 8 * target)):
        if len(seen) == target:
            return {"permutations": target, "covered": len(seen)}
        candidate = ENGINE.build_scenario_state(
            seed=seed,
            run_seed=seed,
            rng_counters=[("shuffle", offset)],
            character=character,
            deck=[pairs._card_id(c) for c in deck],
            hp=pairs.HP,
            max_hp=pairs.HP,
            relics=list(relics),
            encounter="NIBBITS_WEAK",
            monsters=["NIBBIT"],
            ascension=0,
            game_version=VERSION,
        )
        current = pairs._checked_wire(candidate)
        if (
            any(
                current["rng_counters"][k] != v
                for k, v in baseline.items()
                if k != "shuffle"
            )
            or candidate.rng_fingerprint()[-1] != legacy
        ):
            raise ValueError("随机分支未展开：开局顺序改变了其他随机流")
        if current["rng_counters"]["shuffle"] - offset != max(0, n - 1):
            raise ValueError("未知牌序不可测：开局存在额外洗牌分支")
        if _ctor_observable(current) != reference:
            raise ValueError("未知牌序不可测：不同开局顺序改变了公开状态或牌实例")
        seen.add(tuple(c["stable_idx"] for c in current["deck"]["hand"]))
    raise ValueError(f"未知牌序不可测：开局排列只覆盖{len(seen)}种，尚未穷尽{target}种")


def _prepare(spec: Record, a: bool, b: bool, seed: int) -> tuple[Any, Record]:
    kind = spec["kind"]
    relics = list(spec.get("background_relics", []))
    if kind == "card_relic" and b:
        relics.append(spec["b"])
    if kind == "relic_relic":
        relics += ([spec["a"]] if a else []) + ([spec["b"]] if b else [])
    hand_names = _requested(spec, a, b)
    extras = list(spec.get("extra_hand", []))
    core_names = hand_names[: len(hand_names) - len(extras)] if extras else hand_names
    if spec.get("post_start_objects") and spec["mode"] == "object" and a:
        count = int(spec.get("numeric", {}).get("copies_a", 1))
        extras = list(core_names[:count]) + extras
        core_names = core_names[count:]
    post_targets = int(spec.get("numeric", {}).get("post_start_target_copies", 0))
    if post_targets and len(core_names) > post_targets:
        extras = core_names[-post_targets:] + extras
        core_names = core_names[:-post_targets]
    draw_names = list(spec.get("draw_cards", [])) + ["WOUND"] * int(
        spec.get("draw_fillers", 0)
    )
    cs = pairs._build(core_names, relics, spec["character"], seed)
    wire = pairs._checked_wire(cs)
    baseline, legacy, _ = _baseline(spec["character"], seed)
    if any(v != baseline[k] for k, v in wire["rng_counters"].items() if k != "shuffle"):
        raise ValueError(
            "随机分支未展开：开局构造消耗非洗牌随机流，不能把一次开局抽样当确定命中"
        )
    if len(wire["deck"]["draw_pile"]) > 0 and not _fixed_single_layout(wire):
        raise ValueError("未知牌序不可测：开局仍有随机首抽子集，未展开该分支")
    if cs.rng_fingerprint()[-1] != legacy:
        raise ValueError("随机分支未展开：开局构造消耗不透明随机流")
    _prove_initial_order(tuple(core_names), tuple(relics), spec["character"], seed)
    # 额外上下文不是随机首抽子集：每张都来自v0.111.0原生实例，完整字段加入固定手牌/补牌。
    for card in extras:
        wire["deck"]["hand"].append(
            copy.deepcopy(_extra_card(card, spec["character"], seed))
        )
    for card in draw_names:
        wire["deck"]["draw_pile"].append(
            copy.deepcopy(_extra_card(card, spec["character"], seed))
        )
    constructor_cards = {
        key: value
        for key, value in wire["deck"].items()
        if key in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
    }
    native_cards = [c for pile in constructor_cards.values() for c in pile]
    num = spec.get("numeric", {})
    wire["encounter"][0]["hp"] += pairs.ENEMY_PADDING
    wire["encounter"][0]["max_hp"] += pairs.ENEMY_PADDING
    wire["player"]["energy"] += int(num.get("energy", 3)) - 3
    wire["player"]["block"] += int(num.get("initial_block", 0))
    wire["encounter"][0]["block"] += int(num.get("enemy_block", 0))
    if "orb_slots" in num:
        wire["player"].setdefault("orbs", [])
        wire["player"]["orb_slots"] = int(num["orb_slots"])
    for name, amount in (
        ("STRENGTH", num.get("strength", 0)),
        ("DEXTERITY", num.get("dexterity", 0)),
        ("FOCUS", num.get("focus", 0)),
        ("BORROWED_TIME", num.get("surcharge", 0)),
    ):
        if amount:
            old = next((p for p in wire["player"]["powers"] if p["name"] == name), None)
            if old:
                old["amount"] += int(amount)
            else:
                wire["player"]["powers"].append(
                    {"name": name, "amount": int(amount), "counter": 0}
                )
    if num.get("existing_power"):
        entry = num["existing_power"]
        target = wire["player"] if entry["owner"] == "player" else wire["encounter"][0]
        old = next((p for p in target["powers"] if p["name"] == entry["name"]), None)
        if old:
            old["amount"] += entry["amount"]
        elif entry["amount"]:
            target["powers"].append(
                {"name": entry["name"], "amount": entry["amount"], "counter": 0}
            )
    if kind == "card_status" and b:
        owner, power, amount = pairs.STATUS[spec["b"]]
        amount = int(num.get("state_amount", amount))
        target = wire["player"] if owner == "player" else wire["encounter"][0]
        old = next((p for p in target["powers"] if p["name"] == power), None)
        if old:
            old["amount"] += amount
        else:
            target["powers"].append({"name": power, "amount": amount, "counter": 0})
    if spec.get("layout"):
        available = list(native_cards)
        held = []
        for requested in hand_names:
            i = next(
                (i for i, c in enumerate(available) if pairs._matches(c, requested)),
                None,
            )
            if i is None:
                i = next(
                    (i for i, c in enumerate(available) if _actor_match(c, requested)),
                    None,
                )
            if i is None:
                raise ValueError("固定手牌缺少原生实例")
            held.append(available.pop(i))
        if len(held) > 10:
            raise ValueError("固定手牌超过10张")
        wire["deck"] = {
            "hand": held,
            "draw_pile": available,
            "discard_pile": [],
            "exhaust_pile": [],
        }
    else:
        wire["deck"]["hand"].sort(
            key=lambda c: (c["id"], c["upgraded"], c["stable_idx"])
        )
    for card in num.get("exhaust_stock", []):
        wire["deck"]["exhaust_pile"].append(
            copy.deepcopy(_extra_card(card, spec["character"], seed))
        )
    # 已知补牌是明确的夹具前提：排序后设置原生pinned_top，绝不公布未知随机顺序。
    draw = wire["deck"]["draw_pile"]
    if spec.get("known_draw", True):
        draw.sort(key=lambda c: (c["id"], c["upgraded"], c["stable_idx"]))
        wire["deck"]["pinned_top"] = list(range(len(draw)))
        wire["deck"].pop("pinned_bottom", None)
    else:
        wire["deck"].pop("pinned_top", None)
        wire["deck"].pop("pinned_bottom", None)
    restored = ENGINE.state_from_dict(wire)
    if restored.game_version != VERSION:
        raise ValueError("重建节点版本不符")
    restored = restored.belief_view(0)
    before = pairs._checked_wire(restored)
    if len(before["deck"]["hand"]) > 10:
        raise ValueError("手牌上限错误")
    # 传入完整原始牌字段；读取器可能重编号或补充冗余ethereal标记，不造新牌数值。
    return restored, before


def _playable_count(cs: Any, card: str, uids: list[Any] | None = None) -> int:
    hand = pairs._checked_wire(cs)["deck"]["hand"]
    indices = {
        i
        for i, c in enumerate(hand)
        if (c["stable_idx"] in uids if uids is not None else _actor_match(c, card))
    }
    return len(
        {
            a["card_index"]
            for a in cs.legal_actions()
            if a["action"] == "play" and a["card_index"] in indices
        }
    )


def _can_play(cs: Any, card: str) -> bool:
    return _playable_count(cs, card) > 0


def _actor_match(card: Record, requested: str) -> bool:
    # 先古/遗物/前置牌可合法升级目标；跟踪基础身份，不把升级后的同一牌误判为消失。
    return pairs._canonical(card["id"]) == pairs._canonical(requested)


# 数值来自各生产处理器的实际if-upgraded分支，不引用反编译注释。
DRAW_PLATFORM_RULES: Record = {
    "REBOOT": (4, 6, "defect/reboot.rs"),
    "OVERCLOCK": (2, 3, "defect/overclock.rs"),
    "COOLHEADED": (1, 2, "defect/coolheaded.rs"),
    "BATTLE_TRANCE": (3, 4, "ironclad/battle_trance.rs"),
    "POMMEL_STRIKE": (1, 2, "ironclad/pommel_strike.rs"),
}


def _draw_limit_trace(before: Record, after: Record, card: Record) -> Record | None:
    identity = pairs._canonical(card["id"])
    if identity not in DRAW_PLATFORM_RULES:
        return None
    base, upgraded, source = DRAW_PLATFORM_RULES[identity]
    requested = upgraded if card["upgraded"] else base
    uid = card["stable_idx"]
    old_hand = {
        c["stable_idx"] for c in before["deck"]["hand"] if c["stable_idx"] != uid
    }
    supply = {
        c["stable_idx"]
        for pile in ("draw_pile", "discard_pile")
        for c in before["deck"][pile]
    }
    if identity == "REBOOT":
        supply |= old_hand
        retained: set[int] = set()
    else:
        retained = old_hand
    held = {c["stable_idx"] for c in after["deck"]["hand"]}
    slots = 10 - len(retained)
    obtained = held - retained
    # NoDraw、抽后自动打出/移牌、额外生成/嵌套抽牌等若破坏该模型便不给证据。
    blocked = pairs._powers(before["player"]).get("NO_DRAW", 0) > 0 or any(
        r["id"] == "FIDDLE" for r in before["player"]["relics"]
    )
    valid = (
        not blocked
        and retained <= held
        and obtained <= supply
        and len(obtained) == min(requested, len(supply), slots)
    )
    return {
        "card": identity,
        "native_upgraded": bool(card["upgraded"]),
        "requested": requested,
        "available": len(supply),
        "slots": slots,
        "obtained": len(obtained),
        "model_matches_native": valid,
        "source": "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards/"
        + source,
        "draw_loop_source": "third_party/spire-mentor/sts2-rs/crates/sts2-core/src/cards.rs::draw_for",
    }


def _play_full(
    cs: Any, requested: str, actions: list[Record], uid: int | None = None
) -> Record:
    hand = pairs._checked_wire(cs)["deck"]["hand"]
    native = (
        next((c for c in hand if c["stable_idx"] == uid), None)
        if uid is not None
        else next((c for c in hand if pairs._matches(c, requested)), None)
    )
    if native is None and uid is None:
        native = next((c for c in hand if _actor_match(c, requested)), None)
    if native is None:
        raise ValueError(f"当前没有可打出的{requested}")
    index = next(
        i for i, c in enumerate(hand) if c["stable_idx"] == native["stable_idx"]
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
        raise ValueError(f"指定卡牌不可合法打出：{requested}")
    entry = pairs._checked_wire(cs)
    total: Record = {
        "known_drawn": 0,
        "play_energy_spent": 0,
        "steps": [],
        "draw_limit_trace": [],
    }
    for _ in range(33):
        observed = _apply_checked(cs, action)
        actions.append(action)
        total["steps"].append(observed)
        for key in ("known_drawn", "play_energy_spent"):
            total[key] += observed[key]
        choices = [a for a in cs.legal_actions() if a["action"] == "choose"]
        if not choices:
            if cs.has_pending_play():
                raise ValueError("未解决的出牌选择")
            trace = _draw_limit_trace(entry, pairs._checked_wire(cs), native)
            if trace is not None:
                total["draw_limit_trace"].append(trace)
            return total
        action = choices[0]
    raise ValueError("选择步骤超过32次")


def _unknown_cards(wire: Record) -> int:
    deck = wire["deck"]
    known = set(deck.get("pinned_top", [])) | set(deck.get("pinned_bottom", []))
    return len(deck["draw_pile"]) - len(known)


def _apply_checked(cs: Any, action: Record) -> Record:
    before = pairs._checked_wire(cs)
    if _unknown_cards(before) > 1:
        raise ValueError("未知牌序不可测：当前未知抽牌段至少两张，未证明本步与顺序无关")
    # 仅接受belief视图；指纹与所有命名流均逐步核对，绝不以复现seed冒充确定性。
    fingerprint = cs.rng_fingerprint()
    counters = before["rng_counters"]
    cs.apply(action)
    after = pairs._checked_wire(cs)
    if after["rng_counters"] != counters or cs.rng_fingerprint() != fingerprint:
        changed = {k for k in counters if counters[k] != after["rng_counters"][k]}
        reason = "未知牌序不可测" if changed == {"shuffle"} else "随机分支未展开"
        raise ValueError(reason + "：本步消耗随机流，尚无对所问分量不变的穷尽证明")
    if _unknown_cards(after) > 1:
        raise ValueError("未知牌序不可测：本步产生了未公开的多张抽牌次序")
    old = {c["stable_idx"] for c in before["deck"]["draw_pile"]}
    held = {c["stable_idx"] for c in after["deck"]["hand"]}
    return {
        "known_drawn": len(old & held),
        "play_energy_spent": before["player"]["energy"] - after["player"]["energy"],
    }


def _bind_actors(
    spec: Record, wire: Record, a: bool, b: bool
) -> tuple[list[Any], list[Any]]:
    available = list(wire["deck"]["hand"])

    def take(names: list[str]) -> list[Any]:
        result = []
        for name in names:
            card = next((c for c in available if pairs._matches(c, name)), None)
            if card is None:
                card = next((c for c in available if _actor_match(c, name)), None)
            result.append(card["stable_idx"] if card else None)
            if card:
                available.remove(card)
        return result

    num, kind, mode = spec.get("numeric", {}), spec["kind"], spec["mode"]
    qa, qb = int(num.get("copies_a", 1)), int(num.get("copies_b", 1))
    if kind == "relic_relic":
        prefix = take(spec["probe"][:-1])
        return prefix, take([spec["probe"][-1]] * qb)
    if kind == "card_card":
        prefix = take([spec["a"]] * qa if mode == "play" or a else [])
        primary = take([spec["b"]] * qb if mode != "both_presence" or b else [])
        return prefix, primary
    return [], take([spec["a"]] * qa if mode == "play" or a else [])


def _vector(w: Record, reference_hp: int) -> Record:
    clean = dict(w)
    clean["deck"] = {
        p: w["deck"].get(p, [])
        for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
    }
    return pairs._vector(clean, reference_hp)


def _public(w: Record) -> Record:
    p, enemy = w["player"], w["encounter"][0]
    return {
        "hand": [
            {
                "card": pairs._canonical(c["id"]) + ("+1" if c["upgraded"] else ""),
                "cost": c["cost_override"],
                "damage": c["base_damage"],
                "block": c["base_block"],
                "role": c.get("_actor_role", "背景"),
            }
            for c in w["deck"]["hand"]
        ],
        "energy": p["energy"],
        "block": p["block"],
        "powers": pairs._powers(p),
        "hp": p["hp"],
        "max_hp": p["max_hp"],
        "gold": p["gold"],
        "enemy_hp": enemy["hp"],
        "enemy_max_hp": enemy["max_hp"],
        "stars": p.get("stars", 0),
        "orbs": p.get("orbs", []),
        "orb_slots": p.get("orb_slots", 0),
        "relics": p["relics"],
        "intents": enemy["intents"],
        "discard": [
            pairs._canonical(c["id"]) + ("+1" if c["upgraded"] else "")
            for c in w["deck"]["discard_pile"]
        ],
        "exhaust": [
            pairs._canonical(c["id"]) + ("+1" if c["upgraded"] else "")
            for c in w["deck"]["exhaust_pile"]
        ],
        "power_counters": {
            v["name"]: v.get("counter", 0) for v in p["powers"] if v.get("counter")
        },
        "enemy_power_counters": {
            v["name"]: v.get("counter", 0) for v in enemy["powers"] if v.get("counter")
        },
        "enemy_name": enemy["kind"],
        "enemy_block": enemy["block"],
        "enemy_powers": pairs._powers(enemy),
        "known_draw": [
            pairs._canonical(w["deck"]["draw_pile"][i]["id"])
            + ("+1" if w["deck"]["draw_pile"][i]["upgraded"] else "")
            for i in w["deck"].get("pinned_top", [])
        ],
        "known_bottom": [
            pairs._canonical(w["deck"]["draw_pile"][i]["id"])
            + ("+1" if w["deck"]["draw_pile"][i]["upgraded"] else "")
            for i in w["deck"].get("pinned_bottom", [])
        ],
        "unknown_draw": [
            {"card": name, "count": amount}
            for name, amount in sorted(
                Counter(
                    pairs._canonical(c["id"]) + ("+1" if c["upgraded"] else "")
                    for i, c in enumerate(w["deck"]["draw_pile"])
                    if i
                    not in set(
                        w["deck"].get("pinned_top", [])
                        + w["deck"].get("pinned_bottom", [])
                    )
                ).items()
            )
        ],
    }


def measure_full(spec: Record, seed: int = SCREEN_SEED) -> Record:
    cells: Record = {}
    prepared: Record = {}
    draw_traces: Record = {}
    try:
        ref = _baseline(spec["character"], seed)[2]
        kind, mode = spec["kind"], spec["mode"]
        primary = (
            spec["b"] if kind == "card_card" and mode != "both_presence" else spec["a"]
        )
        if kind == "relic_relic":
            primary = spec["probe"][-1]
        for label, a, b in (
            ("0", False, False),
            ("A", True, False),
            ("B", False, True),
            ("AB", True, True),
        ):
            cs, initial = _prepare(spec, a, b, seed)
            actions: list[Record] = []
            prefix_uids, primary_uids = _bind_actors(spec, initial, a, b)
            draw_traces[label] = []
            for card in initial["deck"]["hand"]:
                card["_actor_role"] = (
                    "目标"
                    if card["stable_idx"] in primary_uids
                    else ("前置" if mode == "play" else "影响对象")
                    if card["stable_idx"] in prefix_uids
                    else "背景"
                )
            if kind == "card_card" and mode == "play" and a:
                for uid in prefix_uids:
                    if uid is None:
                        raise ValueError("前置卡实例不存在，无法合法执行")
                    prefix_observation = _play_full(cs, spec["a"], actions, uid)
                    draw_traces[label].extend(prefix_observation["draw_limit_trace"])
            if kind == "relic_relic":
                for card, uid in zip(spec["probe"][:-1], prefix_uids, strict=True):
                    if uid is None:
                        raise ValueError("前置卡实例不存在，无法合法执行")
                    prefix_observation = _play_full(cs, card, actions, uid)
                    draw_traces[label].extend(prefix_observation["draw_limit_trace"])
            enabled = (
                b
                if kind == "card_card" and mode != "both_presence"
                else a
                if kind in {"card_relic", "card_status"} and mode == "play"
                else kind == "relic_relic"
            )
            prepared[label] = (cs, initial, actions, enabled, primary_uids)
        presence_query = False
        if mode == "presence" and kind in {"card_relic", "card_status"}:
            presence_query = any(
                _playable_count(prepared[k][0], primary, prepared[k][4]) > 0
                for k in ("A", "AB")
            )
            if presence_query:
                for k in ("A", "AB"):
                    entry = prepared[k]
                    prepared[k] = (*entry[:3], True, entry[4])
        active = [entry for entry in prepared.values() if entry[3]]
        legal_flags = [_playable_count(e[0], primary, e[4]) > 0 for e in active]
        legality = (
            presence_query
            or bool(spec.get("force_legality"))
            or (bool(legal_flags) and not all(legal_flags))
        )
        if legality and not any(legal_flags) and not spec.get("force_legality"):
            raise ValueError("目标牌在全部对照条件下均不可合法执行")
        for label, (cs, initial, actions, enabled, primary_uids) in prepared.items():
            opening = _public(initial)
            attack_basis: list[Record] = []
            focused = {
                "focus_energy_spent": 0,
                "focus_known_drawn": 0,
                "focus_enemy_hp_loss": 0,
                "focus_player_hp_loss": 0,
                "focus_block_gain": 0,
                "focus_playable": 0,
            }
            if enabled:
                if legality:
                    count = _playable_count(cs, primary, primary_uids)
                    focused["focus_playable"] = (
                        count if spec.get("query_instance_count") else int(count > 0)
                    )
                else:
                    before = pairs._checked_wire(cs)
                    observations = []
                    for uid in primary_uids:
                        if uid is None:
                            raise ValueError("目标卡实例不存在，无法合法执行")
                        current = pairs._checked_wire(cs)
                        actual_card = next(
                            (
                                c
                                for c in current["deck"]["hand"]
                                if c["stable_idx"] == uid
                            ),
                            None,
                        )
                        if actual_card:
                            attack_basis.append(
                                {
                                    "card": pairs._canonical(actual_card["id"]),
                                    "base": actual_card["base_damage"],
                                    "player": pairs._powers(current["player"]),
                                    "enemy": pairs._powers(current["encounter"][0]),
                                    "enemy_block": current["encounter"][0]["block"],
                                    "relics": [
                                        r["id"] for r in current["player"]["relics"]
                                    ],
                                }
                            )
                        observation = _play_full(cs, primary, actions, uid)
                        observations.append(observation)
                        draw_traces[label].extend(observation["draw_limit_trace"])
                    observation = {
                        k: sum(o[k] for o in observations)
                        for k in ("play_energy_spent", "known_drawn")
                    }
                    after = pairs._checked_wire(cs)
                    focused.update(
                        {
                            "focus_energy_spent": observation["play_energy_spent"],
                            "focus_known_drawn": observation["known_drawn"],
                            "focus_enemy_hp_loss": before["encounter"][0]["hp"]
                            - after["encounter"][0]["hp"],
                            "focus_player_hp_loss": before["player"]["hp"]
                            - after["player"]["hp"],
                            "focus_block_gain": after["player"]["block"]
                            - before["player"]["block"],
                        }
                    )
                    old_uids = {
                        c["stable_idx"]
                        for pile in (
                            "hand",
                            "draw_pile",
                            "discard_pile",
                            "exhaust_pile",
                        )
                        for c in before["deck"][pile]
                    }
                    created = Counter(
                        (c["id"], int(c["upgraded"]))
                        for c in after["deck"]["hand"]
                        if c["stable_idx"] not in old_uids
                    )
                    focused.update(
                        {
                            f"focus_new_hand:{name}:{up}": amount
                            for (name, up), amount in created.items()
                        }
                    )
                    for who in ("player", "enemy"):
                        old = pairs._powers(
                            before["player"]
                            if who == "player"
                            else before["encounter"][0]
                        )
                        new = pairs._powers(
                            after["player"]
                            if who == "player"
                            else after["encounter"][0]
                        )
                        focused.update(
                            {
                                f"focus_{who}_power:{k}": new.get(k, 0) - old.get(k, 0)
                                for k in old.keys() | new.keys()
                            }
                        )
            if spec["end_turn"] and not legality:
                act = next(
                    (a for a in cs.legal_actions() if a["action"] == "end_turn"), None
                )
                if act is None:
                    raise ValueError("无法合法结束回合")
                _apply_checked(cs, act)
                actions.append(act)
            final = pairs._checked_wire(cs)
            if final["player"]["hp"] <= 0 or final["encounter"][0]["hp"] <= 0:
                raise ValueError("生命截断，不作为测量")
            vector = _vector(final, ref)
            vector.update(focused)
            cells[label] = {
                "Y": vector,
                "opening": opening,
                "actions": actions,
                "attack_basis": attack_basis,
                "draw_limit_trace": draw_traces[label],
            }
        delta = pairs.interaction(cells)
        return {
            "ok": True,
            "spec": spec,
            "seed": seed,
            "cells": cells,
            "nonzero": {k: v for k, v in delta.items() if v},
            "legality": legality,
            "reference_enemy_hp": ref + pairs.ENEMY_PADDING,
            "strategy": STRATEGY,
            "determinacy": "四格各步belief视图无随机流消耗；初始抽牌明确固定并原生pinned_top公开",
        }
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        if (
            not isinstance(exc, (ValueError, RuntimeError, TypeError, StopIteration))
            and type(exc).__name__ != "PanicException"
        ):
            raise
        message = str(exc)
        reason = (
            "随机分支未展开"
            if message.startswith("随机分支未展开")
            else "未知牌序不可测"
            if message.startswith("未知牌序不可测")
            else "不可升级请求"
            if message.startswith("不可升级请求")
            else "绑定不支持身份"
            if message.startswith("unknown ")
            else "不可合法执行"
            if "合法" in message or "出牌" in message
            else "生命截断"
            if "生命截断" in message
            else "夹具或选择不支持"
        )
        return {"ok": False, "reason": reason, "detail": message}


def _group(spec: Record) -> str:
    identity = {k: spec[k] for k in ("kind", "a", "b", "character", "mode", "trigger")}
    if spec["kind"] != "relic_relic":
        identity["a"] = pairs._canonical(spec["a"])
    if spec["kind"] == "card_card":
        identity["b"] = pairs._canonical(spec["b"])
    return _digest(identity)


def _scan_shard(job: tuple[str, int, int, str]) -> Record:
    kind, start, stop, directory = job
    root = Path(directory)
    tag = f"{kind}_{start:08}_{stop:08}"
    counts: Record = {
        "strategy": STRATEGY,
        "kind": kind,
        "start": start,
        "stop": stop,
        "attempted": 0,
        "screened": 0,
        "hits": 0,
        "zero": 0,
        "failure_reasons": {},
        "samples": {},
    }
    failures: Counter[str] = Counter()
    clock = time.perf_counter()
    with (root / f"{tag}.hits.jsonl").open("w", buffering=1024 * 1024) as out:
        for index in range(start, stop):
            spec = grid_spec(kind, index)
            result = measure_full(spec)
            counts["attempted"] += 1
            if result["ok"]:
                counts["screened"] += 1
                if result["nonzero"]:
                    counts["hits"] += 1
                    # 保存命中的完整数值向量及公开前提，不保存整套before/after wire。
                    result.update(
                        grid_kind=kind, grid_index=index, mechanism_group=_group(spec)
                    )
                    out.write(
                        json.dumps(result, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                else:
                    counts["zero"] += 1
            else:
                failures[result["reason"]] += 1
                counts["samples"].setdefault(
                    result["reason"], {"spec": spec, "detail": result["detail"]}
                )
            if counts["attempted"] % 1000 == 0:
                _dump(
                    root / f"{tag}.progress.json",
                    {**counts, "failure_reasons": dict(failures)},
                )
    counts["failure_reasons"] = dict(failures)
    counts["cpu_seconds"] = time.perf_counter() - clock
    _dump(root / f"{tag}.counts.json", counts)
    return counts


def scan_grid(output_dir: Path, workers: int = 32, pilot: int | None = None) -> Record:
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir / "_pairs_shards"
    root.mkdir(exist_ok=True)
    availability = pairs.audit_availability()
    roles = availability["roles"]
    _init(roles)
    jobs = []
    totals = dict(PLAN)
    if pilot is not None:
        totals = {k: min(n, pilot) for k, n in PLAN.items()}
    completed: list[Record] = []
    for kind, total in totals.items():
        for start in range(0, total, CHUNK):
            stop = min(start + CHUNK, total)
            path = root / f"{kind}_{start:08}_{stop:08}.counts.json"
            if path.exists():
                cached = json.loads(path.read_text())
                if cached.get("strategy") != STRATEGY:
                    raise ValueError(f"筛查缓存策略失效，禁止复用：{path}")
                completed.append(cached)
            else:
                jobs.append((kind, start, stop, str(root)))
    clock = time.perf_counter()

    def progress() -> Record:
        attempts = sum(c["attempted"] for c in completed)
        stats = {
            "strategy": STRATEGY,
            "stage": "screen",
            "complete": attempts == sum(totals.values()),
            "coverage": "pilot" if pilot is not None else "complete_grid",
            "expected_by_kind": totals,
            "expected_attempts": sum(totals.values()),
            "attempted": attempts,
            "screened": sum(c["screened"] for c in completed),
            "hits": sum(c["hits"] for c in completed),
            "completed_shards": len(completed),
            "pending_shards": len(jobs) - (len(completed) - restored),
            "wall_seconds_this_session": time.perf_counter() - clock,
            "workers": workers,
            "threads_per_worker": 1,
            "nice": os.getpriority(os.PRIO_PROCESS, 0),
        }
        _dump(output_dir / "pairs_progress.json", stats)
        return stats

    restored = len(completed)
    progress()
    if jobs:
        with ProcessPoolExecutor(
            max_workers=max(1, min(32, workers)),
            mp_context=mp.get_context("spawn"),
            initializer=_init,
            initargs=(roles,),
        ) as executor:
            futures = [executor.submit(_scan_shard, j) for j in jobs]
            for future in as_completed(futures):
                completed.append(future.result())
                current = progress()
                print(
                    json.dumps(
                        {
                            k: current[k]
                            for k in (
                                "attempted",
                                "expected_attempts",
                                "hits",
                                "completed_shards",
                            )
                        }
                    ),
                    flush=True,
                )
                if time.perf_counter() - clock > 1800:
                    handoff = (
                        pairs.ROOT / "datagen/knowledge/combo/FULL_PAIRS_HANDOFF.md"
                    )
                    handoff.write_text(
                        f"# 层1/4全量任务仍在运行\n\n输出：{output_dir}\n\n已完成{current['attempted']}／{current['expected_attempts']}，命中{current['hits']}。\n\n进度与可恢复分片：pairs_progress.json、_pairs_shards/。\n"
                    )
    summary = progress()
    reasons: Counter[str] = Counter()
    for c in completed:
        reasons.update(c["failure_reasons"])
    summary.update(
        failure_reasons=dict(reasons),
        availability=availability,
        cpu_seconds=sum(c["cpu_seconds"] for c in completed),
        by_kind={
            k: {
                field: sum(c[field] for c in completed if c["kind"] == k)
                for field in ("attempted", "screened", "hits", "zero")
            }
            for k in PLAN
        },
    )
    _dump(output_dir / "pairs_screen_stats.json", summary)
    return summary


# 题库阶段在完整筛查分片之上执行，支持重启后跳过已完成网格。
def generate(output_dir: Path, workers: int = 32) -> dict[str, Any]:
    cached = output_dir / "pairs_screen_stats.json"
    screen = json.loads(cached.read_text()) if cached.exists() else None
    if (
        not screen
        or screen.get("strategy") != STRATEGY
        or screen.get("attempted") != TOTAL
    ):
        screen = scan_grid(output_dir, min(32, workers))
    return generate_rows(output_dir, workers, screen)


_NAMES: Record = {}
_PREVIEW_HANDS: set[str] = set()
_PREVIEW_SCENES: set[str] = set()
ROW_STRATEGY = "entity-preferred-render-v5-visible-identities"
_MARKERS = ["DOUBT", "DOUBT", "SOOT", "SOOT", "BYRDONIS_EGG", "BYRDONIS_EGG"]


def hand_key(cards: list[str]) -> str:
    return json.dumps(
        sorted(Counter(pairs._canonical(c) for c in cards).items()),
        separators=(",", ":"),
    )


def _public_scene(public: Record) -> str:
    return _digest(
        {
            "hand": sorted(
                (c["card"], c["cost"], c["damage"], c["block"]) for c in public["hand"]
            ),
            "energy": public["energy"],
            "block": public["block"],
            "powers": public["powers"],
            "enemy_powers": public["enemy_powers"],
            "enemy_block": public["enemy_block"],
            "relics": sorted(r["id"] for r in public["relics"]),
            "draw": sorted(
                public["known_draw"]
                + public.get("known_bottom", [])
                + [
                    c["card"]
                    for c in public.get("unknown_draw", [])
                    for _ in range(c["count"])
                ]
            ),
            "discard": sorted(public["discard"]),
            "exhaust": sorted(public["exhaust"]),
        }
    )


def _is_preview(result: Record) -> bool:
    return _public_scene(result["cells"]["AB"]["opening"]) in _PREVIEW_SCENES


def _text_init() -> None:
    if _NAMES:
        return
    _NAMES.update(pairs._names())
    for row in [*pairs._db("powers"), *pairs._db("monsters")]:
        _NAMES.setdefault(row["id"], row.get("name", {}).get("zhs", row["id"]))
    root = pairs.ROOT / "data/knowledge/v0/preview_combo"
    for stem in ("pairs_train", "pairs_exam"):
        path = root / f"{stem}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            for cell in row["metadata"]["four_cells"].values():
                cards = cell.get("fixture_cards", {}).get("hand", [])
                _PREVIEW_HANDS.add(hand_key([c["id"] for c in cards]))
                opening = cell["opening"]

                def names(pile: str, context: Record = cell) -> list[str]:
                    return [
                        pairs._canonical(c["id"]) + ("+1" if c["upgraded"] else "")
                        for c in context["fixture_cards"][pile]
                    ]

                public = {
                    "hand": [
                        {
                            "card": pairs._canonical(c["id"])
                            + ("+1" if c["upgraded"] else ""),
                            "cost": c["cost_override"],
                            "damage": c["base_damage"],
                            "block": c["base_block"],
                        }
                        for c in cards
                    ],
                    "energy": opening["player_energy"],
                    "block": opening["player_block"],
                    "powers": {
                        k.split(":", 1)[1]: v
                        for k, v in opening.items()
                        if k.startswith("player_power:") and v
                    },
                    "enemy_powers": {
                        k.split(":", 1)[1]: v
                        for k, v in opening.items()
                        if k.startswith("enemy_power:") and v
                    },
                    "enemy_block": 0,
                    "relics": [{"id": r} for r in row["metadata"]["relic_ids"]],
                    "known_draw": names("draw_pile"),
                    "discard": names("discard_pile"),
                    "exhaust": names("exhaust_pile"),
                }
                _PREVIEW_SCENES.add(_public_scene(public))


POWER_NAME_TRANSLATIONS = {
    "MANGLE_POWER": T.power_name("MANGLE"),
    "Temporary Strength Down": "临时力量降低",
    "Temporary Dexterity Down": "临时敏捷降低",
    "Temporary Focus Down": "临时集中降低",
    "Temporary Strength": "临时力量",
    "Temporary Dexterity": "临时敏捷",
    "Temporary Focus": "临时集中",
}


CHARACTER_NAMES = {c: T.character_name(c) for c in ("Ironclad", "Silent", "Regent", "Necrobinder", "Defect")}
IDENTITY_RENDER_VERSION = "current-role-shared-card-owner-v1"


@cache
def _shared_card_owners() -> Record:
    by_name: Record = {}
    for card in pairs._db("cards"):
        by_name.setdefault(card["name"]["zhs"], []).append(card)
    owners = {}
    for cards in by_name.values():
        if len(cards) > 1:
            for card in cards:
                owner = pairs.CHARACTERS.get(card["character"])
                if owner not in CHARACTER_NAMES:
                    raise ValueError(f"共享牌名缺少可读所属角色：{card['id']}")
                owners[card["id"]] = CHARACTER_NAMES[owner]
    return owners


def _plain_name(card: str) -> str:
    value = str(_NAMES.get(pairs._canonical(card), pairs._canonical(card)))
    return POWER_NAME_TRANSLATIONS.get(value, value) + ("+" if "+1" in card else "")


def _name(card: str) -> str:
    plain = _plain_name(card)
    owner = _shared_card_owners().get(pairs._canonical(card))
    return f"{owner}的{plain}" if owner else plain


def _question_card_ids(spec: Record, hand: list[str]) -> list[str]:
    actors = (
        [spec["a"], spec["b"]]
        if spec["kind"] == "card_card"
        else spec["probe"]
        if spec["kind"] == "relic_relic"
        else [spec["a"]]
    )
    return sorted({pairs._canonical(c) for c in [*hand, *actors]})


def repair_visible_compatibility(row: Record) -> bool:
    """只修已证实的中文名称与题意实体登记，保留物理标签。"""
    changed = False
    for field in ("question", "answer_text"):
        text = row[field]
        for english, chinese in POWER_NAME_TRANSLATIONS.items():
            text = text.replace(english, chinese)
        text = re.sub(r'计数\{\s*"counter"\s*:\s*(-?\d+)\s*\}', r"计数\1", text)
        changed |= text != row[field]
        row[field] = text
    row["messages"][1]["content"] = row["question"]
    if (
        row["metadata"].get(
            "response_format", "json" if row["split"] == "exam" else "natural"
        )
        == "natural"
    ):
        row["messages"][-1]["content"] = row["answer_text"]
    if isinstance(row.get("response_answer"), str):
        row["response_answer"] = row["answer_text"]
    meta = row["metadata"]
    cards = sorted(
        set(meta.get("card_ids", []))
        | set(_question_card_ids(meta["full_spec"], meta["hand_card_ids"]))
    )
    changed |= cards != meta.get("card_ids", [])
    meta["card_ids"] = cards
    return changed


def _component(result: Record) -> str:
    nonzero = result["nonzero"]
    if result["legality"] and nonzero.get("focus_playable"):
        return "focus_playable"
    order = [
        "enemy_hp_loss",
        "player_block",
        "player_energy",
        "player_hp_loss",
        "focus_energy_spent",
        "focus_known_drawn",
        "hand_count",
        "exhaust_count",
        "discard_count",
        "draw_count",
        "hand_cost_total",
    ]
    for key in order:
        if nonzero.get(key):
            return key
    return next(iter(sorted(nonzero)))


def _scalar(result: Record, component: str) -> Record:
    values = {k: v["Y"].get(component, 0) for k, v in result["cells"].items()}
    spec = result["spec"]
    baseline = "A" if spec["kind"] in {"card_relic", "card_status"} else "B"
    return {
        "values": values,
        "answer": {"结果": values["AB"], "变化": values["AB"] - values[baseline]},
        "interaction": values["AB"] - values["A"] - values["B"] + values["0"],
    }


def _metric(component: str) -> tuple[str, str]:
    table = {
        "enemy_hp_loss": ("敌人相对统一生命起点的净减少量", "点"),
        "player_block": ("最终格挡", "点"),
        "player_energy": ("最终剩余能量", "点"),
        "player_hp_loss": ("生命净损失（负数表示净恢复）", "点"),
        "focus_energy_spent": ("目标牌实际净耗能（负数表示净产能）", "点"),
        "focus_known_drawn": ("目标牌结算后留在手里的原抽牌堆新牌数量", "张"),
        "focus_enemy_hp_loss": ("目标牌造成的伤害", "点"),
        "focus_block_gain": ("目标牌的格挡增量", "点"),
        "focus_playable": ("当前可合法选择打出的目标牌实例数", "张"),
        "hand_count": ("最终手牌数量", "张"),
        "exhaust_count": ("最终消耗堆数量", "张"),
        "discard_count": ("最终弃牌堆数量", "张"),
        "draw_count": ("最终抽牌堆数量", "张"),
        "hand_cost_total": ("最终手牌实例费用之和", "点"),
        "energy_used": ("能量净减少量", "点"),
    }
    if component in table:
        return table[component]
    if "power:" in component:
        name = component.split(":", 1)[1]
        actor = "敌人" if "enemy" in component else "自己"
        verb = (
            "本次目标牌带来的层数变化" if component.startswith("focus_") else "最终层数"
        )
        return f"{actor}的{_name(name)}{verb}", "层"
    if component.startswith(("card_count:", "focus_new_hand:")):
        card, upgraded = component.split(":", 1)[1].rsplit(":", 1)
        card += "+1" if upgraded == "1" else ""
        return (
            f"目标牌本次生成并成功留在手里的新{_name(card)}数量"
            if component.startswith("focus_new_hand:")
            else f"战斗全部牌堆中{_name(card)}的数量"
        ), "张"
    if component.startswith("orb_count:"):
        return f"最终{_orb_name(component.split(':', 1)[1])}数量", "个"
    return {
        "orbs": "充能球数量",
        "stars": "最终星星",
        "gold": "最终金币",
        "player_max_hp": "最终最大生命",
        "enemy_max_hp": "敌人最终最大生命",
    }.get(component, component), "点"


def _powers_text(values: Record) -> str:
    return "、".join(f"{_name(k)}{v}层" for k, v in values.items() if v) or "无"


def _relation(spec: Record) -> tuple[str, str]:
    kind, mode = spec["kind"], spec["mode"]
    a, b = _name(spec["a"]), _name(spec["b"])
    qa = spec.get("numeric", {}).get("copies_a", 1)
    qb = spec.get("numeric", {}).get("copies_b", 1)
    if kind == "card_relic":
        return f"持有{b}；" + (
            f"保留{qa}张{a}并结束回合" if mode == "presence" else f"依次打出{qa}张{a}"
        ), f"没有{b}"
    if kind == "card_status":
        return f"已有{spec.get('numeric', {}).get('state_amount', 2)}层{b}；" + (
            f"保留{qa}张{a}并结束回合" if mode == "presence" else f"依次打出{qa}张{a}"
        ), f"没有{b}"
    if kind == "card_card":
        if mode == "both_presence":
            return f"手中保留{qa}张{a}与{qb}张{b}，结束回合", f"手里没有额外的{a}"
        if mode == "object":
            return f"手里额外持有{qa}张{a}；依次打出{qb}张{b}", f"手里没有额外的{a}"
        return f"先依次打出{qa}张{a}，再依次打出{qb}张{b}", f"不打出前面的{a}"
    actions = "、".join(_name(c) for c in spec["probe"])
    return f"同时持有{a}与{b}；按顺序打出{actions}" + (
        "，随后结束回合" if spec["end_turn"] else ""
    ), f"只持有{b}，没有{a}"


def _orb_name(kind: str) -> str:
    return {
        "Lightning": "闪电充能球",
        "Frost": "冰霜充能球",
        "Dark": "黑暗充能球",
        "Plasma": "等离子充能球",
        "Glass": "玻璃充能球",
    }.get(kind, f"{kind}充能球")


def _show(field: str, value: Any) -> str:
    if field == "enemy_name":
        return _name(str(value).upper())
    if field == "hand":
        return (
            "、".join(
                f"{i + 1}.{_name(c['card'])}（{c['role']}，费用{c['cost']}）"
                for i, c in enumerate(value)
            )
            or "空"
        )
    if field in {"known_draw", "known_bottom", "discard", "exhaust"}:
        return "、".join(_name(c) for c in value) or "空"
    if field in {"powers", "enemy_powers", "power_counters", "enemy_power_counters"}:
        return _powers_text(value)
    if field == "orbs":
        return (
            "、".join(
                f"{_orb_name(o['type'])}（被动{o['passive']}，激发{o['evoke']}）"
                for o in value
            )
            or "无"
        )
    if field == "relics":
        return (
            "、".join(
                _name(r["id"])
                + (
                    "（计数"
                    + (
                        str(r["counter"])
                        if set(r) == {"id", "counter"}
                        else json.dumps(
                            {k: v for k, v in r.items() if k != "id"},
                            ensure_ascii=False,
                        )
                    )
                    + "）"
                    if len(r) > 1
                    else "（计数0）"
                )
                for r in value
            )
            or "无"
        )
    if field == "intents":
        return (
            "、".join(
                (
                    "攻击"
                    + str(a.get("effective_amount", a["amount"]))
                    + (f"×{a['times']}" if a.get("times", 1) > 1 else "")
                )
                if a["kind"] == "Attack"
                else str(T.project_intent_label(a["kind"]))
                for a in value
            )
            or "无"
        )
    if field == "unknown_draw":
        return (
            "、".join(
                f"{_name(c['card'])}×{c['count']}"
                if c["count"] > 1
                else _name(c["card"])
                for c in value
            )
            or "空"
        )
    return str(value)


_PUBLIC_LABELS = {
    "enemy_name": "敌人",
    "hand": "初始手牌各槽",
    "energy": "能量",
    "block": "格挡",
    "powers": "自身能力",
    "hp": "生命",
    "max_hp": "最大生命",
    "gold": "金币",
    "enemy_hp": "敌人生命",
    "enemy_max_hp": "敌人最大生命",
    "stars": "星星",
    "orbs": "充能球",
    "orb_slots": "充能球栏位",
    "relics": "遗物",
    "intents": "敌人当前意图",
    "discard": "弃牌堆",
    "exhaust": "消耗堆",
    "power_counters": "自身能力计数",
    "enemy_power_counters": "敌人能力计数",
    "enemy_block": "敌人格挡",
    "enemy_powers": "敌人能力",
    "known_draw": "已知抽牌堆顶顺序",
    "known_bottom": "已知抽牌堆底顺序",
    "unknown_draw": "抽牌堆未知中段（仅牌种数量，无顺序）",
}


def _situation(spec: Record, label: str) -> str:
    if spec["kind"] == "relic_relic":
        return {
            "0": "两件遗物都没有",
            "A": f"只有{_name(spec['a'])}",
            "B": f"只有{_name(spec['b'])}",
        }[label]
    if spec["kind"] in {"card_relic", "card_status"}:
        return {
            "0": f"没有{_name(spec['b'])}，不执行目标步骤",
            "A": f"没有{_name(spec['b'])}，执行目标步骤",
            "B": f"有{_name(spec['b'])}，不执行目标步骤",
        }[label]
    return {
        "0": "两项安排均省略",
        "A": f"只进行{_name(spec['a'])}的安排",
        "B": f"只进行{_name(spec['b'])}的安排",
    }[label]


def _question(result: Record, component: str) -> tuple[str, str]:
    spec = result["spec"]
    opening = result["cells"]["AB"]["opening"]
    metric, unit = _metric(component)
    action, without = _relation(spec)
    if result["legality"]:
        a, b = _name(spec["a"]), _name(spec["b"])
        qa = spec.get("numeric", {}).get("copies_a", 1)
        if spec["kind"] == "card_card":
            action = (
                f"先打出{qa}张标为前置的{a}"
                if spec["mode"] == "play"
                else f"手中额外持有{qa}张标为影响对象的{a}"
            ) + f"，然后准备打出标为目标的{b}"
        elif spec["kind"] == "relic_relic":
            prefix = "、".join(_name(c) for c in spec["probe"][:-1])
            action = (
                f"持有{a}与{b}；"
                + (f"先打出{prefix}，" if prefix else "")
                + f"准备打出目标牌{_name(spec['probe'][-1])}"
            )
        else:
            action = (
                f"持有{b}"
                if spec["kind"] == "card_relic"
                else f"已有{spec.get('numeric', {}).get('state_amount', 2)}层{b}"
            ) + f"，准备打出标为目标的{a}"
    lines = [
        "v0.111.0，单敌人的新战斗第1回合，尚未主动出牌。各对照在进入后续步骤之前的公开局面如下：",
        f"当前角色：{CHARACTER_NAMES[spec['character']]}。",
    ]
    for field, value in opening.items():
        if (
            field
            in {
                "stars",
                "power_counters",
                "enemy_power_counters",
                "discard",
                "exhaust",
                "orbs",
                "known_draw",
                "known_bottom",
                "unknown_draw",
            }
            and not value
        ):
            continue
        lines.append(_PUBLIC_LABELS[field] + "：" + _show(field, value) + "。")
    if spec["kind"] in {"card_relic", "relic_relic"}:
        original = _requested(spec, True, True)
        post = int(spec.get("numeric", {}).get("post_start_target_copies", 0))
        if post:
            background = len(spec.get("extra_hand", []))
            original = (
                original[: len(original) - background] if background else original
            )
            original = original[:-post]
        lines.append(
            "各对照从相同的原始卡牌配置开始，遗物开局效果照常结算。原始卡牌："
            + "、".join(_name(c) for c in original)
            + "。"
        )
    grouped: dict[str, list[str]] = {}
    for label in ("0", "A", "B"):
        changes = {
            k: v
            for k, v in result["cells"][label]["opening"].items()
            if v != opening[k]
        }
        if changes:
            grouped.setdefault(
                json.dumps(changes, ensure_ascii=False, sort_keys=True), []
            ).append(label)
    for encoded, labels in grouped.items():
        changes = json.loads(encoded)
        lines.append(
            "／".join(_situation(spec, l) for l in labels)
            + "时的初始差异（未列字段相同）："
            + "；".join(
                _PUBLIC_LABELS[k] + "为" + _show(k, v) for k, v in changes.items()
            )
            + "。"
        )
    lines.append("本次安排：" + action + "。")
    if spec["mode"] in {"presence", "both_presence"} and not result["legality"]:
        lines.append("所有有牌、无牌对照都同样结束回合；无额外牌的对照只移除相应对象。")
    if spec.get("extra_hand") or spec.get("post_start_objects"):
        lines.append(
            "额外手牌已直接加入当前手中，不另行触发抽牌；所列当前资源与实例费用为准。"
        )
    if spec.get("numeric", {}).get("post_start_target_copies"):
        lines.append(
            f"另有{spec['numeric']['post_start_target_copies']}张同版本目标牌在开局效果之后直接加入手牌，不触发抽牌，也一起标为目标。"
        )
    if result["legality"]:
        lines.append(
            "先完成前置操作，到了打出目标牌之前停止；只统计初始标为目标的这些实例目前有几个可以合法选择打出。升级后的同一实例仍算目标。"
        )
    else:
        lines.append(
            "若出现手动选牌，选择当前合法菜单第一项；同名牌按初始目标标记执行。"
        )
    if component == "player_hp_loss":
        lines.append(
            f"生命净损失统一从装配遗物前的{pairs.HP}生命起算，负数表示净恢复。"
        )
    if component == "enemy_hp_loss":
        lines.append(
            f"敌人的生命净减少量统一从{result['reference_enemy_hp']}生命起算，包含开局效果；负数表示净增加。"
        )
    lines.append(
        f"{metric}是多少{unit}？与{without}的同条件对照相比，多或少多少{unit}？"
    )
    return "\n".join(lines), without


def _decomposition(values: Record) -> str:
    parts = [
        values["0"],
        values["A"] - values["0"],
        values["B"] - values["0"],
        values["AB"] - values["A"] - values["B"] + values["0"],
    ]
    nonzero = [n for n in parts if n]
    expression = ""
    for n in nonzero:
        expression += (
            str(n)
            if not expression
            else ("＋" + str(n) if n > 0 else "－" + str(abs(n)))
        )
    return expression + "＝" + str(values["AB"]) if len(nonzero) > 1 else ""


def _entity_field(spec: Record) -> str:
    return "a" if spec["kind"] in {"card_card", "relic_relic"} else "b"


def _candidate_spec(result: Record, candidate: str) -> Record:
    spec = copy.deepcopy(result["spec"])
    spec[_entity_field(spec)] = candidate
    if result["legality"]:
        spec["force_legality"] = True
        spec["query_instance_count"] = bool(spec.get("query_instance_count"))
    return spec


@lru_cache(maxsize=50000)
def _mc_cached(serialized: str, seed: int) -> Record:
    result = measure_full(json.loads(serialized), seed)
    if not result["ok"]:
        return result
    return {
        "ok": True,
        "cells": {k: {"Y": v["Y"]} for k, v in result["cells"].items()},
        "opening": result["cells"]["AB"]["opening"],
        "legality": result["legality"],
    }


def _entity_options(
    result: Record, component: str, shuffle_key: str
) -> tuple[list[Record], str]:
    scalar = _scalar(result, component)
    if not scalar["interaction"]:
        return [], "当前参数平台交互为0，无法构成唯一非零实体项"
    spec = result["spec"]
    kind = spec["kind"]
    candidates = (
        [
            "ANCHOR",
            "ODDLY_SMOOTH_STONE",
            "LANTERN",
            "ORICHALCUM",
            "VAJRA",
            "TUNGSTEN_ROD",
            "TOUGH_BANDAGES",
            "STRIKE_DUMMY",
        ]
        if kind in {"card_relic", "relic_relic"}
        else list(pairs.STATUS)
        if kind == "card_status"
        else [
            "ANGER",
            "SHIV",
            "FLURRY_OF_BLOWS",
            "ACCURACY",
            "CAPACITOR",
            "DEFRAGMENT",
            "FOOTWORK",
            "CLOAK_AND_DAGGER",
        ]
    )
    field = _entity_field(spec)
    options = [
        {
            "entity": spec[field],
            "four_cells": scalar["values"],
            "interaction": scalar["interaction"],
            "correct": True,
            "verified": True,
            "opening": result["cells"]["AB"]["opening"],
        }
    ]
    failures = Counter()
    for candidate in candidates:
        if candidate == spec[field] or kind == "relic_relic" and candidate == spec["b"]:
            continue
        other_spec = _candidate_spec(result, candidate)
        observed = _mc_cached(
            json.dumps(other_spec, ensure_ascii=False, sort_keys=True), result["seed"]
        )
        if not observed["ok"]:
            failures[observed.get("reason", "不可测")] += 1
            continue
        if observed["legality"] != result["legality"]:
            failures["候选改变测量窗口"] += 1
            continue
        values = {k: v["Y"].get(component, 0) for k, v in observed["cells"].items()}
        delta = values["AB"] - values["A"] - values["B"] + values["0"]
        if delta:
            failures["所问分量交互非零"] += 1
            continue
        options.append(
            {
                "entity": candidate,
                "four_cells": values,
                "interaction": 0,
                "correct": False,
                "verified": True,
                "opening": observed["opening"],
            }
        )
        if len(options) == 4:
            break
    if len(options) < 4:
        return [], "常见候选未找到3个实际零交互项：" + json.dumps(
            dict(failures), ensure_ascii=False, sort_keys=True
        )
    random.Random(shuffle_key).shuffle(options)
    for i, opt in enumerate(options):
        opt["label"] = chr(65 + i)
    return options, ""


def _entity_question(result: Record, component: str, options: list[Record]) -> str:
    spec = result["spec"]
    baseline = "A" if spec["kind"] in {"card_relic", "card_status"} else "B"
    initial = copy.deepcopy(result["cells"][baseline]["opening"])
    if spec["kind"] == "card_card":
        initial["hand"] = [
            c for c in initial["hand"] if c["role"] not in {"前置", "影响对象"}
        ]
    lines = [
        "v0.111.0。以下为没有候选因素时的初始公开局面；每个选项使用同一其余背景。",
        f"当前角色：{CHARACTER_NAMES[spec['character']]}。",
    ]
    for name, value in initial.items():
        if (
            name
            in {
                "stars",
                "power_counters",
                "enemy_power_counters",
                "discard",
                "exhaust",
                "orbs",
                "known_draw",
                "known_bottom",
                "unknown_draw",
            }
            and not value
        ):
            continue
        lines.append(_PUBLIC_LABELS[name] + "：" + _show(name, value) + "。")
    primary = (
        spec["b"]
        if spec["kind"] == "card_card"
        else spec["probe"][-1]
        if spec["kind"] == "relic_relic"
        else spec["a"]
    )
    qa = spec.get("numeric", {}).get("copies_a", 1)
    qb = spec.get("numeric", {}).get("copies_b", 1)
    if spec["kind"] == "card_relic":
        lines.append(
            f"选择一件候选遗物，从相同原始牌配置开始结算其开局效果，再执行{qa}张目标牌{_name(primary)}的步骤。"
        )
    elif spec["kind"] == "card_status":
        lines.append(
            f"选择一种候选状态，层数均为{spec.get('numeric', {}).get('state_amount', 2)}；力量、敏捷、虚弱、脆弱、集中、人工制品在自身，易伤在敌人。随后执行{qa}张{_name(primary)}的目标步骤。"
        )
    elif spec["kind"] == "card_card":
        verb = "打出前置牌" if spec["mode"] == "play" else "只把影响对象留在手里"
        lines.append(
            f"在{qa}个额外槽位分别放入所选候选牌；有候选安排时{verb}，没有该安排时不执行此前置操作（留手对象则不加入）。再执行{qb}张目标牌{_name(primary)}的步骤。"
        )
    else:
        lines.append(
            "固定持有"
            + _name(spec["b"])
            + "，候选为额外遗物；原始手牌配置及固定出牌顺序为"
            + "、".join(_name(c) for c in spec["probe"])
            + "。"
        )
    if result["legality"]:
        lines.append(
            "到目标牌时只查询初始标为目标的实例有几个可合法选择，不执行目标牌；前置动作照常。"
        )
    elif spec["end_turn"]:
        lines.append("所有候选及各自有、无对照均同样结束回合。")
    else:
        lines.append("手动选牌按当前合法菜单第一项。")
    if spec.get("extra_hand") or spec.get("post_start_objects"):
        lines.append("额外背景牌直接加入当前手牌，不触发抽牌。")
    if spec.get("numeric", {}).get("post_start_target_copies"):
        lines.append(
            f"每个候选都在开局效果之后额外直接加入{spec['numeric']['post_start_target_copies']}张同版本目标牌，一并计入目标实例；不触发抽牌。"
        )
    metric, _unit = _metric(component)
    lines.append(
        f"哪项会使「{metric}」产生非零交互，包括协同、互斥或浪费？交互量＝两项一起－仅第一项－仅第二项＋两项均无；只按这个分量判断，独立的开局增益不算交互。选择后给出正确项的实际结果和相对无候选时的变化。"
    )
    if component == "player_hp_loss":
        lines.append(f"生命净损失统一相对{pairs.HP}生命起算。")
    if component == "enemy_hp_loss":
        lines.append(f"敌人的生命净减少量统一相对{result['reference_enemy_hp']}起算。")
    for option in options:
        if "cached_identity_description" in option:
            desc = option["cached_identity_description"]
        else:
            opening = option["opening"]
            diff = {k: v for k, v in opening.items() if v != initial[k]}
            desc = "；".join(
                _PUBLIC_LABELS[k] + "为" + _show(k, v) for k, v in diff.items()
            )
        lines.append(
            option["label"]
            + ". "
            + _name(option["entity"])
            + ("。该候选的初始差异：" + desc if desc else "")
            + "。"
        )
    return "\n".join(lines)


def _cached_identity_description(row: Record, option: Record) -> str:
    """复用已测选项的数值差异，只根据已有实体/槽位角色重写名称。"""
    meta = row["metadata"]
    spec = meta["full_spec"]
    line = next(
        line
        for line in row["question"].splitlines()
        if line.startswith(option["label"] + ". ")
    )
    marker = "。该候选的初始差异："
    if marker not in line:
        return ""
    description = line.split(marker, 1)[1].removesuffix("。")
    primary = (
        spec["b"]
        if spec["kind"] == "card_card"
        else spec["probe"][-1]
        if spec["kind"] == "relic_relic"
        else spec["a"]
    )
    openings = meta["public_counterfactual_initials"]

    def qualify_slot(match: re.Match[str]) -> str:
        number, name, role = match.groups()
        if name not in {_plain_name(c) for c in _shared_card_owners()} | {
            _plain_name(c + "+1") for c in _shared_card_owners()
        }:
            return match.group(0)
        if role in {"前置", "影响对象"} and spec["kind"] == "card_card":
            candidates = [option["entity"]]
        elif role == "目标":
            candidates = [primary]
        else:
            candidates = [
                c["card"]
                for op in openings.values()
                for c in op["hand"]
                if c["role"] == role and _plain_name(c["card"]) == name
            ]
        candidates = {
            pairs._canonical(c)
            for c in candidates
            if _plain_name(c).removesuffix("+") == name.removesuffix("+")
        }
        if len(candidates) != 1:
            raise ValueError(
                f"缓存选项槽位身份未唯一还原：{row['id']} {number}{name} {role}"
            )
        card = next(iter(candidates)) + ("+1" if name.endswith("+") else "")
        return number + _name(card) + "（" + role + "，"

    description = re.sub(
        r"(\d+\.)([^（；]+)（(前置|影响对象|目标|背景)，", qualify_slot, description
    )
    # 候选的堆序仍使用原有公开缓存；不重新构造引擎。
    for field in ("known_draw", "known_bottom", "discard", "exhaust"):
        prefix = _PUBLIC_LABELS[field] + "为"
        pattern = re.escape(prefix) + r"([^；。]+)"

        def qualify_pile(
            match: re.Match[str], field: str = field, prefix: str = prefix
        ) -> str:
            old = match.group(1)
            matches = {
                _show(field, op[field])
                for op in openings.values()
                if ("、".join(_plain_name(c) for c in op[field]) or "空") == old
            }
            if len(matches) == 1:
                return prefix + next(iter(matches))
            shared_tokens = {_plain_name(c) for c in _shared_card_owners()} | {
                _plain_name(c + "+1") for c in _shared_card_owners()
            }
            if any(token in shared_tokens for token in old.split("、")):
                raise ValueError(f"缓存选项堆序身份未唯一还原：{row['id']} {field}")
            return match.group(0)

        description = re.sub(pattern, qualify_pile, description)
    return description


def rerender_cached_identity(row: Record) -> Record:
    """纯文本/身份元数据重渲染；不调用measure、原生引擎或MC搜索。"""
    _text_init()
    row = copy.deepcopy(row)
    meta = row["metadata"]
    spec = meta["full_spec"]
    if (
        meta.get("identity_render_version") == IDENTITY_RENDER_VERSION
        and f"当前角色：{CHARACTER_NAMES[spec['character']]}。" in row["question"]
    ):
        return row
    component = meta["component"]
    reference = re.search(r"统一(?:从|相对)(\d+)(?:生命)?起算", row["question"])
    result = {
        "spec": spec,
        "seed": meta["seed"],
        "legality": meta["measurement_mode"] == "原生合法目标牌槽位计数",
        "reference_enemy_hp": int(reference.group(1))
        if reference
        else meta["public_initial"]["enemy_max_hp"],
        "cells": {
            label: {
                "Y": {component: value},
                "opening": meta["public_counterfactual_initials"][label],
            }
            for label, value in meta["four_cells"].items()
        },
    }
    question, without = _question(result, component)
    metric, unit = _metric(component)
    old_without = without
    old_metric = metric
    for card in _shared_card_owners():
        for form in (card, card + "+1"):
            old_without = old_without.replace(_name(form), _plain_name(form))
            old_metric = old_metric.replace(_name(form), _plain_name(form))
    explanation = (
        row["answer_text"].replace(old_without, without).replace(old_metric, metric)
    )
    if row["layer"] == 4:
        if meta["mc_kind"] == "entity":
            options = [
                {
                    **o,
                    "cached_identity_description": _cached_identity_description(row, o),
                }
                for o in meta["options"]
            ]
            question = _entity_question(result, component, options)
        else:
            question = (
                question.rsplit("\n", 1)[0]
                + f"\n扣除各自独立作用后，哪项是「{metric}」的额外交互量？同时给出本次实际结果及与{without}相比的变化。\n"
                + "\n".join(
                    f"{o['label']}. {o['value']}{unit}" for o in meta["options"]
                )
            )
    if row["split"] == "exam":
        question += "\n只输出JSON，键为：" + "、".join(row["answer"]) + "。"
    row["question"] = question
    row["answer_text"] = explanation
    row["messages"][1]["content"] = question
    row["messages"][-1]["content"] = (
        json.dumps(row["answer"], ensure_ascii=False)
        if row["split"] == "exam"
        else explanation
    )
    meta["character_name"] = CHARACTER_NAMES[spec["character"]]
    meta["identity_render_version"] = IDENTITY_RENDER_VERSION
    meta["row_strategy"] = ROW_STRATEGY
    meta["card_display_names"] = {card: _name(card) for card in meta["card_ids"]}
    # 缓存原生局面保持原样；身份说明不改变scene_signature或任何物理字段。
    return row


def _simple_damage(result: Record, component: str) -> str | None:
    if component not in {"enemy_hp_loss", "focus_enemy_hp_loss"} or result["legality"]:
        return None
    bases = result["cells"]["AB"].get("attack_basis", [])
    safe_relics = {
        "VAJRA",
        "ODDLY_SMOOTH_STONE",
        "ANCHOR",
        "LANTERN",
        "TUNGSTEN_ROD",
        "ORICHALCUM",
        "TOUGH_BANDAGES",
        "BAG_OF_MARBLES",
        "ICE_CREAM",
    }
    safe_player = {"STRENGTH", "WEAK", "DEXTERITY", "FOCUS", "FRAIL", "ARTIFACT"}
    safe_enemy = {
        "VULNERABLE",
        "STRENGTH",
        "WEAK",
        "DEXTERITY",
        "FOCUS",
        "FRAIL",
        "ARTIFACT",
    }
    pieces = []
    total = 0
    for basis in bases:
        card = basis["card"]
        if card not in {
            "TWIN_STRIKE",
            "STRIKE_IRONCLAD",
            "STRIKE_SILENT",
            "STRIKE_DEFECT",
            "STRIKE_NECROBINDER",
            "STRIKE_REGENT",
        }:
            return None
        if (
            basis["enemy_block"]
            or set(basis["relics"]) - safe_relics
            or {k for k, v in basis["player"].items() if v} - safe_player
            or {k for k, v in basis["enemy"].items() if v} - safe_enemy
        ):
            return None
        base = basis["base"]
        strength = basis["player"].get("STRENGTH", 0)
        additive = max(0, base + strength)
        exact = Fraction(additive)
        expression = str(additive)
        if strength:
            expression = f"({base}{'＋' if strength > 0 else '－'}{abs(strength)})"
            if base + strength < 0:
                expression = "max(0," + expression + ")"
        if basis["player"].get("WEAK", 0) > 0:
            exact *= Fraction(3, 4)
            expression += "×3/4"
        if basis["enemy"].get("VULNERABLE", 0) > 0:
            exact *= Fraction(3, 2)
            expression += "×3/2"
        damage = exact.numerator // exact.denominator
        hits = 2 if card == "TWIN_STRIKE" else 1
        total += damage * hits
        text = f"目标步骤开始时，该实例基础伤害为{base}"
        if strength:
            text += f"，力量为{strength}"
        if exact.denominator != 1:
            text += f"；每段{expression}＝{exact.numerator}/{exact.denominator}，向下取整为{damage}"
        elif expression != str(damage):
            text += f"；每段{expression}＝{damage}"
        else:
            text += f"，每段实际结算{damage}点"
        if hits > 1:
            text += f"；共{hits}段，{damage}×{hits}＝{damage * hits}点"
        pieces.append(text + "。")
    if not bases:
        return None
    scalar = _scalar(result, component)
    offset = (
        0
        if component.startswith("focus_")
        else result["reference_enemy_hp"] - result["cells"]["AB"]["opening"]["enemy_hp"]
    )
    if (
        result["spec"]["kind"] == "card_card"
        and component == "enemy_hp_loss"
        and result["cells"]["A"]["Y"][component] != result["cells"]["0"]["Y"][component]
    ):
        return None
    if total + offset != scalar["answer"]["结果"]:
        return None
    if offset:
        pieces.append(f"另计开局生命净变化{offset}点。")
    return "".join(pieces)


@cache
def _uncapped_blades(character: str, seed: int) -> int:
    spec = {
        "kind": "card_relic",
        "a": "BLADE_DANCE+1",
        "b": "LANTERN",
        "character": character,
        "mode": "play",
        "probe": [],
        "fixed_hand": None,
        "end_turn": False,
        "trigger": "single_play",
        "numeric": {},
        "extra_hand": [],
        "draw_fillers": 0,
    }
    result = measure_full(spec, seed)
    if not result["ok"]:
        raise ValueError("空位充足的生成数校准失败")
    amount = result["cells"]["AB"]["Y"].get("focus_new_hand:SHIV:0", 0)
    if not 0 < amount < 10:
        raise ValueError("生成数校准触及手牌上限")
    return amount


def _make_row(
    result: Record, component: str, group: str, config: int, split: str, layer: int
) -> Record:
    _text_init()
    spec = result["spec"]
    scalar = _scalar(result, component)
    answer = scalar["answer"]
    metric, unit = _metric(component)
    question, without = _question(result, component)
    baseline = answer["结果"] - answer["变化"]
    diff = answer["变化"]
    comparison = (
        f"比{without}时{'多' if diff > 0 else '少'}{abs(diff)}{unit}"
        if diff
        else f"与{without}时相同"
    )
    equation = _decomposition(scalar["values"])
    arithmetic = _simple_damage(result, component)
    explanation_mode = (
        "public_damage_formula"
        if arithmetic
        else "four_cell_decomposition"
        if equation
        else "direct_result"
    )
    if (
        spec["trigger"] == "coverage_handcap"
        and component == "focus_new_hand:SHIV:0"
        and not result["legality"]
    ):
        amount = _uncapped_blades(spec["character"], result["seed"])
        initial_count = len(result["cells"]["AB"]["opening"]["hand"])
        slots = 10 - (initial_count - 1)
        if min(amount, slots) == answer["结果"]:
            arithmetic = f"空位充足的单独对照中，目标牌生成{amount}张小刀。打出目标牌后手牌为{initial_count}－1＝{initial_count - 1}张，剩余空位10－{initial_count - 1}＝{slots}；本次新小刀成功入手min({amount},{slots})＝{answer['结果']}张。"
            explanation_mode = "hand_capacity_formula"
    if not arithmetic:
        arithmetic = (
            f"共同起点、两项单独增量与额外联动量相加：{equation}。" if equation else ""
        )
    explanation = (
        arithmetic
        + f"{metric}为{answer['结果']}{unit}；{without}时为{baseline}{unit}，{comparison}。"
    )
    if result.get("platform_evidence"):
        proof = result["platform_evidence"]
        steps = []
        for item in proof["cells"]:
            steps.append(
                f"{item['cell']}对照中{_name(item['card'])}原生抽牌请求{item['base_request']}→{item['candidate_request']}，可抽{item['available']}张、空位{item['slots']}个；min({item['base_request']},{item['available']},{item['slots']})与min({item['candidate_request']},{item['available']},{item['slots']})都为{item['obtained']}"
            )
        explanation = "抽牌步骤的平台证据：" + "；".join(steps) + "。" + explanation
        explanation_mode = "draw_request_resource_plateau"
    # 受伤/耗能增多属于负向效果；不把交互的正号统一称为协同。
    if scalar["interaction"]:
        explanation += f"扣除两项各自的作用后，额外{'增加' if scalar['interaction'] > 0 else '减少'}{abs(scalar['interaction'])}{unit}。"
    hand = [c["card"] for c in result["cells"]["AB"]["opening"]["hand"]]
    primary = (
        spec["b"]
        if spec["kind"] == "card_card"
        else spec["probe"][-1]
        if spec["kind"] == "relic_relic"
        else spec["a"]
    )
    metadata = {
        "preview_only": False,
        "row_strategy": ROW_STRATEGY,
        "game_version": VERSION,
        "kind": spec["kind"],
        "character": spec["character"],
        "character_name": CHARACTER_NAMES[spec["character"]],
        "identity_render_version": IDENTITY_RENDER_VERSION,
        "mechanism_group": group,
        "variation_group": group,
        "numeric_parameters": spec["numeric"],
        "explanation_mode": explanation_mode,
        "numeric_configuration": config,
        "hand_card_ids": hand,
        "primary_card_id": pairs._canonical(primary),
        "card_ids": _question_card_ids(spec, hand),
        "full_spec": spec,
        "seed": result["seed"],
        "component": component,
        "four_cells": scalar["values"],
        "interaction": scalar["interaction"],
        "measurement_mode": "原生合法目标牌槽位计数"
        if result["legality"]
        else "原生动作实际结算",
        "public_initial": result["cells"]["AB"]["opening"],
        "public_counterfactual_initials": {
            k: v["opening"] for k, v in result["cells"].items()
        },
        "scene_signature": _digest(
            {"initial": result["cells"]["AB"]["opening"], "spec": spec}
        ),
        "strategy": STRATEGY,
        "determinacy": "四格逐步belief随机指纹及全部命名流无变化；未知多张抽牌序拒绝",
    }
    if result.get("platform_evidence"):
        metadata["platform_evidence"] = result["platform_evidence"]
        metadata["numeric_parameters"] = {
            **spec["numeric"],
            "native_draw_requests": [
                c["candidate_request"] for c in result["platform_evidence"]["cells"]
            ],
        }
    identity = (
        f"full.combo.{'pairs' if layer == 1 else 'identify'}.{split}.{group}.{config}"
    )
    if layer == 4:
        options, fallback = _entity_options(
            result, component, group + str(config) + split
        )
        if options:
            letter = next(o["label"] for o in options if o["correct"])
            question = _entity_question(result, component, options)
            metadata.update(
                mc_kind="entity",
                options=[
                    {k: v for k, v in o.items() if k != "opening"} for o in options
                ],
                option_spec_field=_entity_field(spec),
                mc_fallback_reason="",
                option_validation="同一所问分量：1个原生非零交互，3个原生零交互；随机/非法分支不当0",
            )
            explanation += (
                "各实体选项在所问分量的交互分别为"
                + "、".join(f"{o['label']}项{o['interaction']}{unit}" for o in options)
                + "。"
            )
            answer = {"选项": letter, **answer}
        else:
            value = scalar["interaction"]
            values = [value, value - 1, value + 1, value + 2]
            random.Random(group + str(config) + split).shuffle(values)
            options = [
                {
                    "label": chr(65 + i),
                    "value": v,
                    "verified": True,
                    "correct": v == value,
                }
                for i, v in enumerate(values)
            ]
            letter = next(o["label"] for o in options if o["correct"])
            question = (
                question.rsplit("\n", 1)[0]
                + f"\n扣除各自独立作用后，哪项是「{metric}」的额外交互量？同时给出本次实际结果及与{without}相比的变化。\n"
                + "\n".join(f"{o['label']}. {o['value']}{unit}" for o in options)
            )
            metadata.update(
                mc_kind="numeric",
                mc_numeric_target="interaction",
                options=options,
                mc_fallback_reason=fallback,
                option_validation="四个不同数值分别核对同一原生四格交互，仅一项相等",
            )
            answer = {"选项": letter, **answer, "交互量": value}
        assert sum(bool(o["correct"]) for o in options) == 1
        explanation += f"因此选择{letter}。"
    if split == "exam":
        question += "\n只输出JSON，键为：" + "、".join(answer) + "。"
        assistant = json.dumps(answer, ensure_ascii=False)
    else:
        assistant = explanation
    from datagen.knowledge.combo import SYSTEM

    system = SYSTEM
    return {
        "id": identity,
        "layer": layer,
        "split": split,
        "question": question,
        "answer": answer,
        "answer_text": explanation,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": metadata,
    }


def replay_record(row: dict[str, Any]) -> dict[str, Any]:
    meta = row["metadata"]
    result = measure_full(meta["full_spec"], meta["seed"])
    expected = {
        "answer": row["answer"],
        "four_cells": meta["four_cells"],
        "interaction": meta["interaction"],
    }
    if not result["ok"]:
        return {
            "ok": False,
            "expected": expected,
            "actual": result,
            "reason": result.get("reason", "重放失败"),
        }
    scalar = _scalar(result, meta["component"])
    answer = scalar["answer"]
    option_truth = []
    if row["layer"] == 4:
        if meta["mc_kind"] == "entity":
            expected["options"] = [
                {k: o[k] for k in ("label", "four_cells", "interaction")}
                for o in meta["options"]
            ]
            for option in meta["options"]:
                native = measure_full(
                    _candidate_spec(result, option["entity"]), meta["seed"]
                )
                if not native["ok"] or native["legality"] != result["legality"]:
                    return {
                        "ok": False,
                        "expected": expected,
                        "actual": native,
                        "reason": "实体选项无法在同一确定测量窗口重放",
                    }
                value = _scalar(native, meta["component"])
                option_truth.append(
                    {
                        "label": option["label"],
                        "four_cells": value["values"],
                        "interaction": value["interaction"],
                    }
                )
            correct = [o["label"] for o in option_truth if o["interaction"] != 0]
        else:
            correct = [
                o["label"]
                for o in meta["options"]
                if o["value"] == scalar["interaction"]
            ]
            answer = {**answer, "交互量": scalar["interaction"]}
        if len(correct) != 1:
            return {
                "ok": False,
                "expected": expected,
                "actual": scalar,
                "reason": "选项不唯一",
            }
        answer = {"选项": correct[0], **answer}
    actual = {
        "answer": answer,
        "four_cells": scalar["values"],
        "interaction": scalar["interaction"],
    }
    if meta.get("platform_evidence"):
        proof = meta["platform_evidence"]
        baseline = measure_full(proof["original_spec"], proof["original_seed"])
        expected["platform_evidence"] = proof
        actual["platform_evidence"] = (
            _draw_request_platform(baseline, result, meta["component"])
            if baseline["ok"]
            else None
        )
    if row["layer"] == 4 and meta["mc_kind"] == "entity":
        actual["options"] = option_truth
    return {
        "ok": expected == actual,
        "expected": expected,
        "actual": actual,
        **({"reason": "原生结果与标签不一致"} if expected != actual else {}),
    }


def _draw_request_platform(
    original: Record, candidate: Record, component: str
) -> Record | None:
    if (
        component not in {"hand_count", "draw_count", "focus_known_drawn"}
        or original["legality"]
        or candidate["legality"]
    ):
        return None
    if (
        _scalar(original, component)["values"]
        != _scalar(candidate, component)["values"]
    ):
        return None
    evidence = []
    for label in ("0", "A", "B", "AB"):
        old = original["cells"][label].get("draw_limit_trace", [])
        new = candidate["cells"][label].get("draw_limit_trace", [])
        if len(old) != len(new):
            return None
        for a, b in zip(old, new, strict=True):
            if a["requested"] == b["requested"]:
                continue
            if (
                a["card"] != b["card"]
                or not a["model_matches_native"]
                or not b["model_matches_native"]
            ):
                return None
            if (
                a["native_upgraded"] == b["native_upgraded"]
                or a["available"] != b["available"]
                or a["slots"] != b["slots"]
                or a["obtained"] != b["obtained"]
            ):
                return None
            if min(a["requested"], a["available"], a["slots"]) != min(
                b["requested"], b["available"], b["slots"]
            ):
                return None
            evidence.append(
                {
                    "cell": label,
                    "card": a["card"],
                    "base_request": a["requested"],
                    "candidate_request": b["requested"],
                    "available": a["available"],
                    "slots": a["slots"],
                    "obtained": a["obtained"],
                    "native_upgraded": [a["native_upgraded"], b["native_upgraded"]],
                    "source": a["source"],
                    "source_sha256": hashlib.sha256(
                        Path(a["source"]).read_bytes()
                    ).hexdigest(),
                    "draw_loop_source": a["draw_loop_source"],
                }
            )
    if not evidence:
        return None
    return {
        "kind": "draw_request_resource_plateau",
        "formula": "min(抽牌请求数,可抽牌数,手牌空位)",
        "component": component,
        "original_spec": original["spec"],
        "original_seed": original["seed"],
        "cells": evidence,
        "both_native_deterministic": True,
        "original_four_cells": _scalar(original, component)["values"],
    }


def supplement_draw_platform(row: Record) -> tuple[list[Record], list[Record]]:
    """仅给已有不足组追加有源码及原生trace证据的配置，不覆盖旧题。"""
    _text_init()
    meta = row["metadata"]
    original = measure_full(meta["full_spec"], meta["seed"])
    if not original["ok"]:
        return [], [{"reason": "旧配置无法原生重放", "detail": original}]
    if _scalar(original, meta["component"])["values"] != meta["four_cells"]:
        return [], [{"reason": "旧配置原生四格与冻结记录不同，停止补题"}]
    additions = []
    failures = []
    fields = (
        ["a", "b"]
        if original["spec"]["kind"] == "card_card"
        else ["a"]
        if original["spec"]["kind"] != "relic_relic"
        else []
    )
    for field in fields:
        spec = copy.deepcopy(original["spec"])
        card = spec[field]
        if pairs._canonical(card) not in DRAW_PLATFORM_RULES:
            continue
        spec[field] = pairs._canonical(card) + ("" if "+1" in card else "+1")
        candidate = measure_full(spec, meta["seed"])
        if not candidate["ok"]:
            failures.append(
                {
                    "field": field,
                    "reason": candidate["reason"],
                    "detail": candidate.get("detail"),
                }
            )
            continue
        evidence = _draw_request_platform(original, candidate, meta["component"])
        if evidence is None:
            failures.append(
                {
                    "field": field,
                    "reason": "原生升级已测，但抽牌请求差异或资源上限平台未证，不计配置",
                }
            )
            continue
        if _is_preview(candidate) or hand_key(
            [c["card"] for c in candidate["cells"]["AB"]["opening"]["hand"]]
        ) != hand_key(meta["hand_card_ids"]):
            failures.append(
                {"field": field, "reason": "平台配置改变初始手牌组合或撞人工验收局面"}
            )
            continue
        candidate["platform_evidence"] = evidence
        additions.append(candidate)
    if not additions and not failures:
        failures.append(
            {"reason": "本里程碑未找到已核验生产抽牌分支；保留原不足，不以无关升级补数"}
        )
    return additions, failures


def _variants(
    hit: Record, exam: bool = False
) -> tuple[list[tuple[Record, str]], list[Record]]:
    _text_init()
    base = hit["spec"]
    component = _component(hit)
    variants: list[tuple[Record, str]] = []
    failures: list[Record] = []

    def attempt(spec: Record, index: Any, seed: int | None = None) -> None:
        if exam:
            spec["extra_hand"] = list(spec.get("extra_hand", [])) + _MARKERS
        result = measure_full(
            spec, seed if seed is not None else EXAM_SEED if exam else TRAIN_SEED
        )
        if not result["ok"]:
            failures.append(
                {
                    "configuration": index,
                    "reason": result.get("reason"),
                    "detail": result.get("detail"),
                }
            )
            return
        if result["legality"] != hit["legality"]:
            failures.append(
                {"configuration": index, "reason": "变体改变了执行/合法性测量窗口"}
            )
            return
        if _is_preview(result):
            failures.append(
                {"configuration": index, "reason": "与人工验收的物理局面重合"}
            )
            return
        signature = _digest(
            {
                "numeric": spec["numeric"],
                "a": spec["a"],
                "b": spec["b"],
                "probe": spec["probe"],
                "draw": spec.get("draw_fillers", 0),
            }
        )
        if any(
            _digest(
                {
                    "numeric": r["spec"]["numeric"],
                    "a": r["spec"]["a"],
                    "b": r["spec"]["b"],
                    "probe": r["spec"]["probe"],
                    "draw": r["spec"].get("draw_fillers", 0),
                }
            )
            == signature
            for r, _ in variants
        ):
            return
        variants.append((result, component))

    for n in (1, 2, 3):
        spec = copy.deepcopy(base)
        numeric = spec["numeric"]
        if hit["legality"]:
            spec.update(force_legality=True, query_instance_count=True)
            numeric[
                "copies_b"
                if base["kind"] in {"card_card", "relic_relic"}
                else "copies_a"
            ] = n
        elif base["kind"] == "card_status":
            numeric["state_amount"] = n
        elif base["kind"] == "relic_relic":
            if component in {"player_hp_loss", "player_block"}:
                numeric["initial_block"] = n - 1
            elif component == "player_energy":
                numeric["energy"] = n + 2
            elif (
                component in {"enemy_hp_loss", "focus_enemy_hp_loss"}
                and not base["end_turn"]
            ):
                numeric.update(copies_b=n, energy=12)
            elif "power:" in component and not component.startswith("focus_"):
                numeric["existing_power"] = {
                    "owner": "enemy" if "enemy_power:" in component else "player",
                    "name": component.split(":", 1)[1],
                    "amount": n - 1,
                }
            elif component.startswith("card_count:"):
                card, up = component.split(":", 1)[1].rsplit(":", 1)
                numeric["exhaust_stock"] = [
                    pairs._canonical(card) + ("+1" if up == "1" else "")
                ] * (n - 1)
            elif component == "hand_count":
                spec["draw_fillers"] = n + 4
                numeric["known_draw_count"] = n + 4
            else:
                numeric.update(copies_b=n, energy=12)
        else:
            numeric["copies_a"] = n
            if base["mode"] == "play":
                numeric["energy"] = 12
        attempt(spec, n)
    if base["kind"] == "relic_relic" and not hit["legality"] and len(variants) > 1:
        # 相同输出的阈值平台可接受；但完全相同的四格读数且无直接数量轴证明时不冒充数值配置。
        fingerprints = {
            json.dumps(_scalar(r, component)["values"], sort_keys=True)
            for r, _ in variants
        }
        if len(fingerprints) == 1 and not any(
            r["spec"]["numeric"].get("known_draw_count") for r, _ in variants
        ):
            failures.append(
                {"reason": "所试参数在全部四格均未改变被问数值，尚缺阈值或相关性证明"}
            )
            variants = variants[:1]
    if not exam and (
        not variants or not any(r["nonzero"].get(component) for r, _ in variants)
    ):
        old = len(variants)
        attempt(copy.deepcopy(base), "原网格基线", hit["seed"])
        if len(variants) > old:
            variants = [variants[-1], *variants[:-1]][:3]
    if hit["legality"] and len(variants) < 3:
        target_key = (
            "copies_b" if base["kind"] in {"card_card", "relic_relic"} else "copies_a"
        )
        for count in (1, 2, 3):
            if any(
                r["spec"]["numeric"].get(target_key, 1) == count for r, _ in variants
            ):
                continue
            spec = copy.deepcopy(base)
            spec.update(force_legality=True, query_instance_count=True)
            spec["numeric"].update(
                {target_key: count, "post_start_target_copies": count - 1}
            )
            attempt(spec, f"直接加入目标实例，总数{count}")
    if (
        not exam
        and len(variants) < 2
        and component
        in {
            "hand_count",
            "exhaust_count",
            "discard_count",
            "focus_known_drawn",
            "draw_count",
            "hand_cost_total",
        }
    ):
        anchor = copy.deepcopy(variants[0][0]["spec"] if variants else base)
        observed = {
            json.dumps(_scalar(r, component)["values"], sort_keys=True)
            for r, _ in variants
        }
        values = (
            (1, 2)
            if component
            in {"hand_count", "exhaust_count", "discard_count", "hand_cost_total"}
            else (1, 2, 3, 5, 8)
        )
        for number in values:
            spec = copy.deepcopy(anchor)
            if component in {"focus_known_drawn", "draw_count"}:
                spec["draw_fillers"] = number
                spec["numeric"]["known_draw_count"] = number
            else:
                background = (
                    "DEFEND_IRONCLAD" if component == "hand_cost_total" else "WOUND"
                )
                spec["extra_hand"] = (
                    list(spec.get("extra_hand", [])) + [background] * number
                )
                spec["numeric"]["extra_visible_hand_count"] = number
            old = len(variants)
            attempt(spec, f"公开背景数量{number}")
            if len(variants) > old:
                fingerprint = json.dumps(
                    _scalar(variants[-1][0], component)["values"], sort_keys=True
                )
                if fingerprint in observed:
                    variants.pop()
                else:
                    observed.add(fingerprint)
            if len(variants) >= 3:
                break
    if not exam and len(variants) < 2 and component.startswith("orb_count:"):
        for number in (2, 3):
            spec = copy.deepcopy(base)
            spec["numeric"].update(copies_a=number, orb_slots=10, energy=12)
            old = len(variants)
            attempt(spec, f"充足球槽内执行{number}张前置牌")
            if len(variants) > old and not any(
                _scalar(variants[-1][0], component)["values"]
                != _scalar(r, component)["values"]
                for r, _ in variants[:-1]
            ):
                variants.pop()
    if not exam and len(variants) < 2:
        # 升级本身不自动算相关配置：还需证明被问四格量发生变化。
        for field in (
            ["a", "b"]
            if base["kind"] == "card_card"
            else ["a"]
            if base["kind"] != "relic_relic"
            else ["probe"]
        ):
            if len(variants) >= 2:
                break
            spec = copy.deepcopy(base)
            if field == "probe":
                card = spec["probe"][-1]
                upgraded = pairs._canonical(card) + ("" if "+1" in card else "+1")
                spec["probe"][-1] = upgraded
                spec["fixed_hand"] = [
                    upgraded if c == card else c for c in spec["fixed_hand"]
                ]
            else:
                card = spec[field]
                spec[field] = pairs._canonical(card) + ("" if "+1" in card else "+1")
            spec["numeric"]["native_upgrade_configuration"] = 1
            known = {
                json.dumps(_scalar(r, component)["values"], sort_keys=True)
                for r, _ in variants
            }
            before = len(variants)
            attempt(spec, "原生升级配置")
            if (
                len(variants) > before
                and json.dumps(
                    _scalar(variants[-1][0], component)["values"], sort_keys=True
                )
                in known
            ):
                evidence = next(
                    (
                        proof
                        for r, _ in variants[:-1]
                        if (
                            proof := _draw_request_platform(
                                r, variants[-1][0], component
                            )
                        )
                        is not None
                    ),
                    None,
                )
                if evidence is not None:
                    variants[-1][0]["platform_evidence"] = evidence
                else:
                    variants.pop()
                    failures.append(
                        {
                            "reason": "升级未改变被问四格量，尚无平台依赖证明，不计相关数值配置"
                        }
                    )
    if not exam and len(variants) < 2:
        axes = (
            ["strength", "enemy_block"]
            if component in {"enemy_hp_loss", "focus_enemy_hp_loss"}
            else ["dexterity", "initial_block"]
            if component in {"player_block", "focus_block_gain"}
            else ["initial_block"]
            if component == "player_hp_loss"
            else ["energy"]
            if "energy" in component
            else []
        )
        if any(
            c["cost"] < 0
            for c in hit["cells"]["AB"]["opening"]["hand"]
            if c["role"] in {"目标", "前置"}
        ):
            axes.append("energy")
        reference = {
            json.dumps(_scalar(r, component)["values"], sort_keys=True)
            for r, _ in variants
        } or {json.dumps(_scalar(hit, component)["values"], sort_keys=True)}
        for axis in dict.fromkeys(axes):
            for value in [2, 4, 5] if axis == "energy" else [1, 2]:
                spec = copy.deepcopy(base)
                spec["numeric"][axis] = value
                old = len(variants)
                attempt(spec, f"相关参数{axis}={value}")
                if len(variants) > old:
                    fingerprint = json.dumps(
                        _scalar(variants[-1][0], component)["values"], sort_keys=True
                    )
                    if fingerprint in reference:
                        variants.pop()
                    else:
                        reference.add(fingerprint)
                if len(variants) >= 3:
                    break
            if len(variants) >= 3:
                break
    if len(variants) < 2:
        failures.append(
            {
                "reason": "当前未找到两个不同的相关数值配置；完整确定命中仍保存在原分片及分组清单",
                "available": len(variants),
            }
        )
    return variants[:3], failures


def _groups(output_dir: Path, screen: Record) -> Record:
    root = output_dir / "_pairs_groups"
    root.mkdir(exist_ok=True)
    ready = root / "ready.json"
    if ready.exists():
        cached = json.loads(ready.read_text())
        if cached.get("strategy") != STRATEGY:
            raise ValueError("分组缓存策略失效")
        return cached
    outputs = [
        (root / f"groups_{i:03}.jsonl").open("w", buffering=1024 * 1024)
        for i in range(64)
    ]
    seen = set()
    duplicates = 0
    raw = 0
    try:
        for path in sorted((output_dir / "_pairs_shards").glob("*.hits.jsonl")):
            with path.open() as stream:
                for line in stream:
                    hit = json.loads(line)
                    raw += 1
                    group = hit["mechanism_group"]
                    if group in seen:
                        duplicates += 1
                        continue
                    seen.add(group)
                    outputs[int(group[:8], 16) % 64].write(line)
    finally:
        for stream in outputs:
            stream.close()
    stats = {
        "strategy": STRATEGY,
        "raw_hits_retained": raw,
        "deduplicated_groups": len(seen),
        "duplicate_grid_coordinates": duplicates,
    }
    assert raw == screen["hits"]
    _dump(ready, stats)
    return stats


def _gen_shard(job: tuple[str, str]) -> Record:
    source, directory = job
    output_dir = Path(directory)
    root = output_dir / "_pairs_rows"
    root.mkdir(exist_ok=True)
    tag = Path(source).stem
    counts: Record = {
        "strategy": STRATEGY,
        "row_strategy": ROW_STRATEGY,
        "configuration_histogram": {},
        "mc_kind": {},
        "fallback_reasons": {},
        "explanation_modes": {},
        "groups": 0,
        "pairs_train": 0,
        "identify_train": 0,
        "numeric_configurations": 0,
        "groups_under_two_configurations": 0,
        "groups_without_train_row": 0,
        "card_coverage": {},
    }
    coverage: Counter[str] = Counter()
    with (  # noqa: SIM117
        (root / f"{tag}.pairs.jsonl").open("w", buffering=1024 * 1024) as pairs_out,
        (root / f"{tag}.identify.jsonl").open(
            "w", buffering=1024 * 1024
        ) as identify_out,
        (root / f"{tag}.deficits.jsonl").open("w") as deficit_out,
    ):
        with Path(source).open() as stream:
            for line in stream:
                hit = json.loads(line)
                group = hit["mechanism_group"]
                counts["groups"] += 1
                variants, failures = _variants(hit)
                counts["numeric_configurations"] += len(variants)
                histogram = counts["configuration_histogram"]
                histogram[str(len(variants))] = histogram.get(str(len(variants)), 0) + 1
                if len(variants) < 2:
                    counts["groups_under_two_configurations"] += 1
                    counts["groups_without_train_row"] += int(not variants)
                    deficit_out.write(
                        json.dumps(
                            {
                                "mechanism_group": group,
                                "full_spec": hit["spec"],
                                "seed": hit["seed"],
                                "available_configurations": len(variants),
                                "reasons": failures,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                for config, (result, component) in enumerate(variants):
                    one = _make_row(result, component, group, config, "train", 1)
                    four = _make_row(result, component, group, config, "train", 4)
                    pairs_out.write(
                        json.dumps(one, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                    identify_out.write(
                        json.dumps(four, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                    counts["pairs_train"] += 1
                    counts["identify_train"] += 1
                    for key, value in (
                        ("mc_kind", four["metadata"]["mc_kind"]),
                        ("explanation_modes", one["metadata"]["explanation_mode"]),
                    ):
                        counts[key][value] = counts[key].get(value, 0) + 1
                    reason = (
                        four["metadata"].get("mc_fallback_reason", "").split("：", 1)[0]
                    )
                    if reason:
                        counts["fallback_reasons"][reason] = (
                            counts["fallback_reasons"].get(reason, 0) + 1
                        )
                    coverage.update(
                        {pairs._canonical(c) for c in one["metadata"]["hand_card_ids"]}
                    )
    counts["card_coverage"] = dict(coverage)
    _dump(root / f"{tag}.counts.json", counts)
    return counts


def _coverage_rows(output_dir: Path) -> Record:
    root = output_dir / "_pairs_rows"
    counts: Counter[str] = Counter()
    mc: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    failures = []
    with (
        (root / "coverage.pairs.jsonl").open("w") as one_out,
        (root / "coverage.identify.jsonl").open("w") as four_out,
        (root / "coverage.deficits.jsonl").open("w") as deficits,
    ):
        for card in pairs._db("cards"):
            identity = card["id"]
            role = next(p["character"] for p in _POOL if p["card"] == identity)
            for strategy in ("discard", "handcap"):
                if counts[identity] >= 3:
                    break
                spec = {
                    "kind": "card_card",
                    "a": identity,
                    "b": "CALCULATED_GAMBLE+1"
                    if strategy == "discard"
                    else "BLADE_DANCE+1",
                    "character": role,
                    "mode": "object",
                    "probe": [],
                    "fixed_hand": None,
                    "end_turn": False,
                    "trigger": "coverage_" + strategy,
                    "numeric": {},
                    "extra_hand": [] if strategy == "discard" else ["WOUND"] * 6,
                    "draw_fillers": 6 if strategy == "discard" else 0,
                    "background_relics": ["TOUGH_BANDAGES"]
                    if strategy == "discard"
                    else ["LANTERN"],
                    "post_start_objects": True,
                }
                initial = measure_full(spec, TRAIN_SEED)
                component = (
                    "focus_playable"
                    if initial.get("legality")
                    else "focus_block_gain"
                    if strategy == "discard"
                    else "focus_new_hand:SHIV:0"
                )
                if not initial["ok"] or not initial.get("nonzero", {}).get(component):
                    failures.append(
                        {
                            "card": identity,
                            "strategy": strategy,
                            "reason": initial.get("reason", "被问分量没有交互"),
                        }
                    )
                    continue
                group = _group(spec)
                variants, why = _variants(
                    {**initial, "nonzero": {component: initial["nonzero"][component]}}
                )
                if len(variants) < 2:
                    deficits.write(
                        json.dumps(
                            {
                                "mechanism_group": group,
                                "full_spec": spec,
                                "available_configurations": len(variants),
                                "reasons": why,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                for i, (native, _) in enumerate(variants):
                    one = _make_row(native, component, group, i, "train", 1)
                    four = _make_row(native, component, group, i, "train", 4)
                    one["metadata"]["coverage_card_id"] = identity
                    four["metadata"]["coverage_card_id"] = identity
                    one_out.write(
                        json.dumps(one, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                    four_out.write(
                        json.dumps(four, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                    counts[identity] += 1
                    mc[four["metadata"]["mc_kind"]] += 1
                    if four["metadata"].get("mc_fallback_reason"):
                        reasons[four["metadata"]["mc_fallback_reason"]] += 1
                    modes[one["metadata"]["explanation_mode"]] += 1
            if counts[identity] < 3:
                failures.append(
                    {
                        "card": identity,
                        "rows": counts[identity],
                        "reason": "原生弃牌和手牌上限两种真实参与上下文仍不足3，详见前述确定性/合法性原因",
                    }
                )
    return {
        "rows": sum(counts.values()),
        "per_card": dict(counts),
        "failures": failures,
        "mc_kind": dict(mc),
        "fallback_reasons": dict(reasons),
        "explanation_modes": dict(modes),
    }


def _exam_rows(output_dir: Path, wanted: int = 300, reserves: int = 100) -> Record:
    root = output_dir / "_pairs_rows"
    per_kind = {kind: [] for kind in PLAN}
    seen = set()
    goal = (wanted + reserves + 3) // 4
    for path in sorted((output_dir / "_pairs_groups").glob("groups_*.jsonl")):
        if all(len(rows) >= goal for rows in per_kind.values()):
            break
        with path.open() as stream:
            for line in stream:
                hit = json.loads(line)
                kind = hit["spec"]["kind"]
                group = hit["mechanism_group"]
                if len(per_kind[kind]) >= goal or group in seen:
                    continue
                variants, _ = _variants(hit, exam=True)
                valid = [(r, c) for r, c in variants if r["nonzero"].get(c)]
                if not valid:
                    continue
                per_kind[kind].append((group, *valid[0]))
                seen.add(group)
    chosen = []
    for i in range(goal):
        for kind in PLAN:
            if i < len(per_kind[kind]):
                chosen.append(per_kind[kind][i])
    if len(chosen) < wanted:
        raise RuntimeError(f"真实额外手牌闭卷候选仅{len(chosen)}，不足{wanted}")
    chosen = chosen[: wanted + reserves]
    mc = Counter()
    fallback = Counter()
    modes = Counter()
    kinds = Counter()
    hand_keys = set()
    with (
        (root / "exam.pairs.jsonl").open("w") as one_out,
        (root / "exam.identify.jsonl").open("w") as four_out,
        (output_dir / "pairs_exam_candidates.jsonl").open("w") as one_extra,
        (output_dir / "identify_exam_candidates.jsonl").open("w") as four_extra,
    ):
        for i, (group, result, component) in enumerate(chosen):
            one = _make_row(result, component, group, 1000 + i, "exam", 1)
            four = _make_row(result, component, group, 1000 + i, "exam", 4)
            dst1, dst4 = (one_out, four_out) if i < wanted else (one_extra, four_extra)
            dst1.write(
                json.dumps(one, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            dst4.write(
                json.dumps(four, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            hand_keys.add(hand_key(one["metadata"]["hand_card_ids"]))
            if i < wanted:
                mc[four["metadata"]["mc_kind"]] += 1
                reason = (
                    four["metadata"].get("mc_fallback_reason", "").split("：", 1)[0]
                )
                if reason:
                    fallback[reason] += 1
                modes[one["metadata"]["explanation_mode"]] += 1
                kinds[result["spec"]["kind"]] += 1
    return {
        "exam_per_layer": wanted,
        "reserve_per_layer": len(chosen) - wanted,
        "exam_hand_keys": sorted(hand_keys),
        "mc_kind": dict(mc),
        "fallback_reasons": dict(fallback),
        "explanation_modes": dict(modes),
        "by_kind": dict(kinds),
    }


def generate_rows(output_dir: Path, workers: int, screen: Record) -> dict[str, Any]:
    assert screen["attempted"] == screen["expected_attempts"]
    _init(screen["availability"]["roles"])
    _text_init()
    group_stats = _groups(output_dir, screen)
    root = output_dir / "_pairs_rows"
    root.mkdir(exist_ok=True)
    jobs = []
    summaries = []
    for source in sorted((output_dir / "_pairs_groups").glob("groups_*.jsonl")):
        cache = root / f"{source.stem}.counts.json"
        if cache.exists():
            cached = json.loads(cache.read_text())
            if (
                cached.get("strategy") != STRATEGY
                or cached.get("row_strategy") != ROW_STRATEGY
            ):
                raise ValueError("题库分片策略失效")
            summaries.append(cached)
        else:
            jobs.append((str(source), str(output_dir)))
    _dump(
        output_dir / "pairs_progress.json",
        {
            "stage": "rows",
            "completed_shards": len(summaries),
            "expected_shards": 64,
            "workers": max(1, min(64, workers)),
        },
    )
    with ProcessPoolExecutor(
        max_workers=max(1, min(64, workers)),
        mp_context=mp.get_context("spawn"),
        initializer=_init,
        initargs=(screen["availability"]["roles"],),
    ) as executor:
        for future in as_completed([executor.submit(_gen_shard, job) for job in jobs]):
            summaries.append(future.result())
            progress = {
                "stage": "rows",
                "completed_shards": len(summaries),
                "expected_shards": 64,
                "pairs_train": sum(s["pairs_train"] for s in summaries),
            }
            _dump(output_dir / "pairs_progress.json", progress)
            print(json.dumps(progress), flush=True)
    coverage = _coverage_rows(output_dir)
    exam = _exam_rows(output_dir)
    forbidden_hands = set(exam["exam_hand_keys"])
    if forbidden_hands & _PREVIEW_HANDS:
        raise RuntimeError("闭卷与人工预览初手相撞")
    totals = {}
    card_counts: Counter[str] = Counter()
    train_hands: set[str] = set()
    for layer, prefix in ((1, "pairs"), (4, "identify")):
        count = 0
        with (output_dir / f"{prefix}_train.jsonl").open(
            "w", buffering=1024 * 1024
        ) as target:
            for path in [
                *sorted(root.glob(f"groups_*.{prefix}.jsonl")),
                root / f"coverage.{prefix}.jsonl",
            ]:
                with path.open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        key = hand_key(row["metadata"]["hand_card_ids"])
                        if key in forbidden_hands:
                            raise RuntimeError("训练初手与正式/候补闭卷重合")
                        if (
                            _public_scene(row["metadata"]["public_initial"])
                            in _PREVIEW_SCENES
                        ):
                            raise RuntimeError("训练局面与人工验收预览重合")
                        if row["question"] != row["messages"][1]["content"]:
                            raise RuntimeError("question/messages不同步")
                        if layer == 1:
                            card_counts.update(
                                {
                                    pairs._canonical(c)
                                    for c in row["metadata"]["hand_card_ids"]
                                }
                            )
                            train_hands.add(key)
                        target.write(line)
                        count += 1
        totals[f"{prefix}_train"] = count
        # 闭卷已经独立重测，严格300行；与另一层共用同一局面划分。
        source = root / f"exam.{prefix}.jsonl"
        with (
            source.open() as src,
            (output_dir / f"{prefix}_exam.jsonl").open("w") as dst,
        ):
            for line in src:
                dst.write(line)
        totals[f"{prefix}_exam"] = exam["exam_per_layer"]
    under = {
        c: {
            "count": card_counts[c],
            "reason": "完整网格与真实弃牌补充夹具仍不足3，见coverage.failures",
        }
        for c in screen["availability"]["usable_card_ids"]
        if card_counts[c] < 3
    }
    stats = {
        "preview_only": False,
        "game_version": VERSION,
        "scope": "完整四格请求网格；基础/升级请求分别构造，不可升级请求逐次记失败",
        "grid": {k: v for k, v in screen.items() if k != "availability"},
        "availability": screen["availability"],
        **group_stats,
        "question_counts": totals,
        "full_grid": {
            "expected": TOTAL,
            "attempted": screen["attempted"],
            "completed": screen["screened"],
            "failed_by_reason": screen["failure_reasons"],
            "hits": screen["hits"],
            "unique_pair_groups": group_stats["deduplicated_groups"],
        },
        "configuration_group_counts": {
            str(n): sum(s["configuration_histogram"].get(str(n), 0) for s in summaries)
            for n in range(4)
        },
        "numeric_configurations": sum(s["numeric_configurations"] for s in summaries),
        "groups_under_two_configurations": sum(
            s["groups_under_two_configurations"] for s in summaries
        ),
        "groups_without_train_row": sum(
            s["groups_without_train_row"] for s in summaries
        ),
        "numeric_deficits_file": "_pairs_rows/groups_*.deficits.jsonl",
        "coverage": coverage,
        "usable_cards_under_three": under,
        "card_row_counts": dict(card_counts),
        "train_unique_hand_combinations": len(train_hands),
        "train_exam_hand_intersection": 0,
        "exam": {k: v for k, v in exam.items() if k != "exam_hand_keys"},
        "mc_kind": {
            kind: sum(s["mc_kind"].get(kind, 0) for s in summaries)
            + coverage["mc_kind"].get(kind, 0)
            + exam["mc_kind"].get(kind, 0)
            for kind in ("entity", "numeric", "statement")
        },
        "mc_fallback_reasons": dict(
            sum((Counter(s["fallback_reasons"]) for s in summaries), Counter())
            + Counter(coverage["fallback_reasons"])
            + Counter(exam["fallback_reasons"])
        ),
        "explanation_modes": dict(
            sum((Counter(s["explanation_modes"]) for s in summaries), Counter())
            + Counter(coverage["explanation_modes"])
            + Counter(exam["explanation_modes"])
        ),
        "row_strategy": ROW_STRATEGY,
        "workers": max(1, min(64, workers)),
        "threads_per_worker": 1,
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
    }
    _dump(output_dir / "pairs_stats.json", stats)
    _dump(
        output_dir / "pairs_progress.json",
        {"stage": "complete", "question_counts": totals},
    )
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=release_path('FULL_PAIRS_DATA_KNOWLEDGE_V0_FULL_COMBO', 'data/knowledge/v0/full_combo')
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--pilot", type=int)
    args = parser.parse_args()
    if args.pilot is not None or args.scan_only:
        print(
            json.dumps(
                scan_grid(args.output_dir, args.workers, args.pilot), ensure_ascii=False
            )
        )
    else:
        print(json.dumps(generate(args.output_dir, args.workers), ensure_ascii=False))
