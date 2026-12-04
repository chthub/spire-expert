"""全部卡牌／药水／敌人招式的计算应用题：答案由引擎执行得到，正文先写算式再给结果。

夹具复用 ``engine_verify.harness.Fx``：v0.111.0 原生战斗，开局只注入力量、敏捷、
易伤、虚弱、脆弱层数与敌人生命（同机制实证的注入方式），之后只执行合法动作；
观测读 ``state_to_dict`` 的生命／格挡差。每个实体先在条件网格上核对“基础值＋
力量／敏捷，合乘倍率，最后向下取整，再乘段数”的模型，模型与引擎全部一致才出题，
题目答案仍取该条件下的实测值。种子从 1000 起，避开评测保留种子 0—19。
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import cache
from math import floor
from pathlib import Path
from typing import Any

from datagen.knowledge.engine_verify.harness import TERMINAL, FixtureError, Fx

Record = dict[Any, Any]  # 拟合规格以升级布尔／进阶整数为键
VERSION = "v0.111.0"
ROOT = Path(__file__).resolve().parents[3]
SEED = 1000
TRAIN_SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答。"
    "数值默认指没有其他加成时的牌面值；计算题按题目给出的条件回答。"
)
CHARACTERS = {
    "ironclad": "Ironclad",
    "silent": "Silent",
    "defect": "Defect",
    "regent": "Regent",
    "necrobinder": "Necrobinder",
}
# 已有逐卡手工成组应用题（full_v2 applications），不重复生成通用题。
BESPOKE = frozenset({"MEMENTO_MORI", "PRECISE_CUT", "REAVE", "ANGER", "ECHO_FORM"})
SKIP_TYPES = frozenset({"Curse", "Status", "Quest"})
# 引力不入训；只在本模块的状态名称映射中排除。
EXCLUDED_POWERS = frozenset({"GRAVITY"})


@dataclass(frozen=True)
class Cond:
    """一次计算的条件；卡牌／药水的力量、虚弱属于玩家，易伤属于目标敌人。"""

    strength: int = 0
    vulnerable: bool = False
    weak: bool = False
    dexterity: int = 0
    frail: bool = False
    ascension: int = 0
    energy: int = 10
    stack_owner: str = ""
    stack_power: str = ""
    stack: int = 0

    def multiplier(self) -> Fraction:
        m = Fraction(1)
        if self.weak:
            m *= Fraction(3, 4)
        if self.vulnerable:
            m *= Fraction(3, 2)
        return m

    def block_multiplier(self) -> Fraction:
        return Fraction(3, 4) if self.frail else Fraction(1)


@cache
def gamedb(kind: str) -> dict[str, Record]:
    rows = json.loads((ROOT / f"gamedb/{VERSION}/{kind}.json").read_text())
    return {row["id"]: row for row in rows}


def _powers(
    cond: Cond, *, monster: bool = False
) -> tuple[dict[str, int], dict[str, int]]:
    player: dict[str, int] = {}
    enemy: dict[str, int] = {}
    if cond.strength:
        (enemy if monster else player)["STRENGTH"] = cond.strength
    if cond.dexterity:
        player["DEXTERITY"] = cond.dexterity
    if cond.frail:
        player["FRAIL"] = 2
    if cond.weak:
        (enemy if monster else player)["WEAK"] = 2
    if cond.vulnerable:
        (player if monster else enemy)["VULNERABLE"] = 2
    if cond.stack:
        target = player if cond.stack_owner == "player" else enemy
        target[cond.stack_power] = target.get(cond.stack_power, 0) + cond.stack
    return player, enemy


def _fixture_card(card: str, upgraded: bool, cond: Cond, seed: int = SEED) -> Fx:
    character = CHARACTERS.get(gamedb("cards")[card]["character"], "Ironclad")
    player, enemy = _powers(cond)
    return Fx.new(
        character,
        hand=[card + ("+" if upgraded else "")],
        monsters=["NIBBIT"],
        hp=999,
        max_hp=999,
        enemy_hp=[9999],
        energy=cond.energy,
        seed=seed,
        player_powers=player or None,
        enemy_powers=[enemy] if enemy else None,
    )


def measure_card(
    card: str, upgraded: bool, cond: Cond, seed: int = SEED
) -> Record | None:
    """打出一张牌；返回实际生命损失与格挡增量，不可执行时返回 None。"""
    try:
        f = _fixture_card(card, upgraded, cond, seed)
        held = f.w["deck"]["hand"][0]
        if bool(held.get("upgraded")) != upgraded:
            return None
        hp0, block0 = f.ehp(), f.player["block"]
        before = {"player": f.powers("player"), "enemy": f.powers(0)}
        f.play(card)
    except (FixtureError, KeyError, IndexError):
        return None
    if f.pending() or f.phase in TERMINAL:
        return None
    return {
        "damage": hp0 - f.ehp(),
        "block": f.player["block"] - block0,
        "base_damage": int(held.get("base_damage") or 0),
        "base_block": int(held.get("base_block") or 0),
        "cost": held.get("cost_override"),
        "energy": f.player["energy"],
        "powers_before": before,
        "powers_after": {"player": f.powers("player"), "enemy": f.powers(0)},
    }


def measure_potion(potion: str, cond: Cond, seed: int = SEED) -> Record | None:
    player, enemy = _powers(cond)
    try:
        f = Fx.new(
            "Ironclad",
            hand=["DEFEND_IRONCLAD"],
            monsters=["NIBBIT"],
            hp=999,
            max_hp=999,
            enemy_hp=[9999],
            potions=[potion],
            potion_slots=3,
            seed=seed,
            player_powers=player or None,
            enemy_powers=[enemy] if enemy else None,
        )
        hp0, block0 = f.ehp(), f.player["block"]
        before = {"player": f.powers("player"), "enemy": f.powers(0)}
        try:
            f.drink(0, target=0)
        except FixtureError:
            f.drink(0)
    except (FixtureError, KeyError, IndexError):
        return None
    if f.pending() or f.phase in TERMINAL:
        return None
    return {
        "damage": hp0 - f.ehp(),
        "block": f.player["block"] - block0,
        "powers_before": before,
        "powers_after": {"player": f.powers("player"), "enemy": f.powers(0)},
    }


def measure_monster(monster: str, cond: Cond, seed: int = SEED + 1) -> Record | None:
    """敌人第一回合的攻击：读当前意图后结束回合，测玩家实际生命损失（玩家无格挡）。"""
    player, enemy = _powers(cond, monster=True)
    try:
        f = Fx.new(
            "Ironclad",
            hand=["DEFEND_IRONCLAD"],
            monsters=[monster],
            hp=999,
            max_hp=999,
            seed=seed,
            ascension=cond.ascension,
            player_powers=player or None,
            enemy_powers=[enemy] if enemy else None,
        )
        wire = f.w
        if len(wire["encounter"]) != 1:
            return None
        intents = wire["encounter"][0]["intents"]
        move = wire["encounter"][0]["move_state"]
        hp0 = f.player["hp"]
        f.end_turn()
    except (FixtureError, KeyError, IndexError):
        return None
    if f.phase in TERMINAL or f.pending():
        return None
    attacks = [i for i in intents if i.get("kind") == "Attack"]
    if len(attacks) != 1 or len(intents) != 1:
        return None
    return {
        "damage": hp0 - f.player["hp"],
        "amount": int(attacks[0]["amount"]),
        "move": move,
    }


def attack_value(base: int, hits: int, cond: Cond) -> int:
    return hits * max(0, floor((base + cond.strength) * cond.multiplier()))


def block_value(base: int, times: int, cond: Cond) -> int:
    return times * max(0, floor((base + cond.dexterity) * cond.block_multiplier()))


ATTACK_GRID = tuple(
    Cond(strength=s, vulnerable=v, weak=w)
    for s in (0, 2, 3)
    for v in (False, True)
    for w in (False, True)
)
BLOCK_GRID = tuple(
    Cond(dexterity=d, frail=fr) for d in (0, 2, 3) for fr in (False, True)
)
# 训练条件（每实体选3组）与闭卷条件（力量／敏捷取训练不用的4、5）分开。
ATTACK_TRAIN = (
    Cond(strength=1, vulnerable=True),
    Cond(strength=2, vulnerable=True),
    Cond(strength=3, vulnerable=True),
    Cond(weak=True),
    Cond(strength=2, weak=True),
    Cond(strength=1, vulnerable=True, weak=True),
    Cond(strength=3, vulnerable=True, weak=True),
    Cond(vulnerable=True, weak=True),
)
ATTACK_EXAM = (
    Cond(strength=4, vulnerable=True, weak=True),
    Cond(strength=5, vulnerable=True),
    Cond(strength=4, weak=True),
)
BLOCK_TRAIN = (
    Cond(dexterity=1),
    Cond(dexterity=2),
    Cond(dexterity=3),
    Cond(frail=True),
    Cond(dexterity=1, frail=True),
    Cond(dexterity=2, frail=True),
    Cond(dexterity=3, frail=True),
)
BLOCK_EXAM = (
    Cond(dexterity=4, frail=True),
    Cond(dexterity=5),
    Cond(dexterity=5, frail=True),
)
MONSTER_TRAIN = (
    Cond(ascension=0, vulnerable=True),
    Cond(ascension=0, weak=True),
    Cond(ascension=10, vulnerable=True),
    Cond(ascension=10, vulnerable=True, weak=True),
)
MONSTER_EXAM = (
    Cond(ascension=10, weak=True),
    Cond(ascension=0, vulnerable=True, weak=True),
)


def _rng(*key: object) -> random.Random:
    digest = hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def fit_card(card: str) -> Record:
    """在网格上核对模型；返回可出题的分量（attack/block）及基础值、段数。"""
    out: Record = {"entity_id": card, "kinds": {}, "reason": ""}
    row = gamedb("cards")[card]
    if row["type"] in SKIP_TYPES:
        out["reason"] = f"{row['type']}牌无伤害或格挡数值"
        return out
    plain: dict[bool, Record] = {}
    for upgraded in (False, True):
        m = measure_card(card, upgraded, Cond())
        if m is None:
            if upgraded:
                continue
            out["reason"] = "无法在单牌夹具中直接打出或打出后需要选择"
            return out
        plain[upgraded] = m
    for kind, grid, base_key, measure_key, value in (
        ("attack", ATTACK_GRID, "base_damage", "damage", attack_value),
        ("block", BLOCK_GRID, "base_block", "block", block_value),
    ):
        spec: Record = {}
        for upgraded, m in plain.items():
            base, observed = m[base_key], m[measure_key]
            if base <= 0 or observed <= 0 or observed % base:
                break
            times = observed // base
            ok = True
            for cond in grid:
                got = measure_card(card, upgraded, cond)
                if got is None or got[measure_key] != value(base, times, cond):
                    ok = False
                    break
            if not ok:
                break
            spec[upgraded] = {"base": base, "times": times}
        else:
            if spec:
                out["kinds"][kind] = spec
    if len(plain) == 2:
        power = _fit_power_gain(card, plain)
        if power:
            out["kinds"]["power_gain"] = power
        energy = _fit_energy(card)
        if energy and (not out["kinds"] or any(v["gain"] for v in energy.values())):
            out["kinds"]["energy"] = energy
    if not out["kinds"]:
        out["reason"] = (
            "伤害／格挡／状态层数／剩余能量均不符合固定增量模型，或数值依赖其他局面因素"
        )
    return out


def power_name(power: str) -> str | None:
    row = gamedb("powers").get(power)
    if not row or power in EXCLUDED_POWERS:
        return None
    name = row["name"]["zhs"]
    return (
        name
        if re.search(r"[\u4e00-\u9fff]", name) and not re.search(r"[A-Za-z]", name)
        else None
    )


def _fit_power_gain(card: str, plain: dict[bool, Record]) -> Record:
    """打出后某状态层数的固定增量：已有层数取0与3时增量一致才接受。"""
    candidates = []
    for owner in ("player", "enemy"):
        before, after = (
            plain[False]["powers_before"][owner],
            plain[False]["powers_after"][owner],
        )
        for power, amount in sorted(after.items()):
            if amount - before.get(power, 0) > 0 and power_name(power):
                candidates.append((owner, power))
    for owner, power in candidates:
        spec: Record = {}
        for upgraded in (False, True):
            m = plain[upgraded]
            delta = m["powers_after"][owner].get(power, 0) - m["powers_before"][
                owner
            ].get(power, 0)
            if delta <= 0:
                break
            ok = True
            for stack in (2, 5):
                got = measure_card(
                    card,
                    upgraded,
                    Cond(stack_owner=owner, stack_power=power, stack=stack),
                )
                if (
                    got is None
                    or got["powers_after"][owner].get(power, 0) != stack + delta
                ):
                    ok = False
                    break
            if not ok:
                break
            spec[upgraded] = {"owner": owner, "power": power, "delta": delta}
        else:
            return spec
    return {}


def _fit_energy(card: str) -> Record:
    """打出后剩余能量＝当前能量－费用＋返还；当前能量取4、6、9时返还一致才接受。"""
    spec: Record = {}
    for upgraded in (False, True):
        gains = set()
        cost = None
        for energy in (4, 6, 9):
            got = measure_card(card, upgraded, Cond(energy=energy))
            if got is None or type(got["cost"]) is not int or got["cost"] < 0:
                return {}
            cost = got["cost"]
            gains.add(got["energy"] - (energy - cost))
        if len(gains) != 1 or cost is None:
            return {}
        spec[upgraded] = {"cost": cost, "gain": gains.pop()}
    if all(v["cost"] == 0 and v["gain"] == 0 for v in spec.values()):
        return {}  # 零费且不回能：剩余能量恒等于当前能量，没有信息量
    return spec


ATTACK_MODS = ("strength", "weak", "vulnerable")
BLOCK_MODS = ("dexterity", "frail")
MOD_ZH = {
    "strength": "力量",
    "weak": "虚弱",
    "vulnerable": "易伤",
    "dexterity": "敏捷",
    "frail": "脆弱",
}


def effective(cond: Cond, applies: tuple[str, ...]) -> Cond:
    """只保留对该药水生效的修正。"""
    return Cond(
        strength=cond.strength if "strength" in applies else 0,
        weak=cond.weak and "weak" in applies,
        vulnerable=cond.vulnerable and "vulnerable" in applies,
        dexterity=cond.dexterity if "dexterity" in applies else 0,
        frail=cond.frail and "frail" in applies,
    )


def fit_potion(potion: str) -> Record:
    out: Record = {"entity_id": potion, "kinds": {}, "reason": ""}
    plain = measure_potion(potion, Cond())
    if plain is None:
        out["reason"] = "无法在单敌人战斗夹具中直接使用"
        return out
    for kind, grid, key, mods in (
        ("attack", ATTACK_GRID, "damage", ATTACK_MODS),
        ("block", BLOCK_GRID, "block", BLOCK_MODS),
    ):
        base = plain[key]
        if base <= 0:
            continue
        measured = [measure_potion(potion, cond) for cond in grid]
        if any(m is None for m in measured):
            continue
        # 逐一尝试哪些修正对药水生效，按生效项最多者优先；全部网格一致才接受。
        subsets = sorted(
            (
                tuple(m for i, m in enumerate(mods) if mask >> i & 1)
                for mask in range(1 << len(mods))
            ),
            key=len,
            reverse=True,
        )
        for applies in subsets:
            value = block_value if kind == "block" else attack_value
            if all(
                got is not None and got[key] == value(base, 1, effective(cond, applies))
                for cond, got in zip(grid, measured, strict=True)
            ):
                out["kinds"][kind] = {"base": base, "applies": list(applies)}
                break
    power = _fit_potion_power(potion, plain)
    if power:
        out["kinds"]["power_gain"] = power
    if not out["kinds"]:
        out["reason"] = "不造成直接伤害、格挡或固定状态层数，或数值不符合固定增量模型"
    return out


def _fit_potion_power(potion: str, plain: Record) -> Record:
    for owner in ("player", "enemy"):
        before, after = plain["powers_before"][owner], plain["powers_after"][owner]
        for power, amount in sorted(after.items()):
            delta = amount - before.get(power, 0)
            if delta <= 0 or not power_name(power):
                continue
            if all(
                (
                    got := measure_potion(
                        potion, Cond(stack_owner=owner, stack_power=power, stack=x)
                    )
                )
                is not None
                and got["powers_after"][owner].get(power, 0) == x + delta
                for x in (2, 5)
            ):
                return {"owner": owner, "power": power, "delta": delta}
    return {}


def fit_monster(monster: str) -> Record:
    out: Record = {"entity_id": monster, "kinds": {}, "reason": ""}
    spec: Record = {}
    for ascension in (0, 10):
        plain = measure_monster(monster, Cond(ascension=ascension))
        if plain is None or plain["damage"] <= 0 or plain["damage"] % plain["amount"]:
            out["reason"] = "第一回合不是单一攻击意图，或单独出场无法构造"
            return out
        hits = plain["damage"] // plain["amount"]
        for v in (False, True):
            for w in (False, True):
                cond = Cond(ascension=ascension, vulnerable=v, weak=w)
                got = measure_monster(monster, cond)
                if (
                    got is None
                    or got["move"] != plain["move"]
                    or got["damage"] != attack_value(plain["amount"], hits, cond)
                ):
                    out["reason"] = "首回合攻击在易伤／虚弱下不符合固定基础值模型"
                    return out
        spec[ascension] = {
            "base": plain["amount"],
            "times": hits,
            "move": plain["move"],
        }
    if spec[0]["move"] != spec[10]["move"]:
        out["reason"] = "进阶0与进阶10首回合招式不同"
        return out
    out["kinds"]["monster_attack"] = spec
    return out


# ---------------------------------------------------------------- 文本


def _num(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    return f"{float(x):g}"


def _mult_text(cond: Cond, block: bool = False) -> str:
    parts = []
    if block:
        if cond.frail:
            parts.append("0.75")
    else:
        if cond.weak:
            parts.append("0.75")
        if cond.vulnerable:
            parts.append("1.5")
    return "×".join(parts)


def formula(
    base: int, times: int, cond: Cond, *, add: int, block: bool = False
) -> tuple[str, int]:
    """返回“算式＝结果”与最终数值；add 为力量或敏捷（不吃加成时为0）。"""
    mult = cond.block_multiplier() if block else cond.multiplier()
    mtext = _mult_text(cond, block)
    head = f"{base}＋{add}" if add else str(base)
    exact = (base + add) * mult
    single = max(0, floor(exact))
    if mtext:
        head = f"（{head}）×{mtext}" if add else f"{head}×{mtext}"
        text = f"{head}＝{_num(exact)}"
        if exact.denominator != 1:
            text += f"，向下取整为{single}"
    elif add:
        text = f"{head}＝{single}"
    else:
        text = f"{single}"
    total = single * times
    if times > 1:
        text += f"；共{times}段，{single}×{times}＝{total}"
    return text, total


UPGRADE_WORDS = {
    False: ("未升级的", "原版", "没升级的", "普通版"),
    True: ("升级后的", "升级过的", "已升级的", "强化后的"),
}


def _attack_conds(cond: Cond, rng: random.Random, *, potion: bool = False) -> str:
    parts = []
    if cond.strength:
        parts.append(
            rng.choice(
                (
                    f"你有{cond.strength}点力量",
                    f"你身上有{cond.strength}层力量",
                    f"自身力量为{cond.strength}",
                )
            )
        )
    if cond.weak:
        parts.append(rng.choice(("你处于虚弱", "你身上有虚弱", "你被施加了虚弱")))
    if cond.vulnerable:
        parts.append(rng.choice(("目标有易伤", "敌人处于易伤", "敌人身上有易伤")))
    if not parts:
        parts.append("没有其他加成")
    rng.shuffle(parts)
    return "、".join(parts)


def _block_conds(cond: Cond, rng: random.Random) -> str:
    parts = []
    if cond.dexterity:
        parts.append(
            rng.choice(
                (
                    f"你有{cond.dexterity}点敏捷",
                    f"自身敏捷为{cond.dexterity}",
                    f"你身上有{cond.dexterity}层敏捷",
                )
            )
        )
    if cond.frail:
        parts.append(rng.choice(("你处于脆弱", "你身上有脆弱", "你被施加了脆弱")))
    if not parts:
        parts.append("没有其他加成")
    rng.shuffle(parts)
    return "、".join(parts)


ATTACK_TEMPLATES = (
    "{u}{c}，{k}。敌人没有格挡，这一下会让它失去多少生命？",
    "{k}，此时用{u}{c}攻击一个没有格挡的敌人，会造成多少伤害？",
    "{k}的情况下，{u}{c}对无格挡敌人的实际伤害是多少？",
    "敌人没有格挡。{k}，打出{u}{c}后敌人生命会减少多少？",
    "{u}{c}在{k}时打出，目标无格挡，总共打掉多少生命？",
    "现在{k}，手里有一张{u}{c}。打向没有格挡的敌人能打掉多少血？",
    "如果{k}，一张{u}{c}能对没有格挡的敌人造成多少点伤害？",
    "目标无格挡，{k}。{u}{c}结算完，目标少了多少生命？",
)
BLOCK_TEMPLATES = (
    "{k}，打出{u}{c}能获得多少格挡？",
    "{u}{c}在{k}时打出，这次一共加多少格挡？",
    "眼下{k}，用{u}{c}能叠出多少点格挡？",
    "{k}的情况下，{u}{c}提供的格挡是多少？",
    "如果{k}，打出一张{u}{c}，格挡会增加多少？",
    "{u}{c}，{k}，这张牌实际给你多少格挡？",
)
POTION_ATTACK_TEMPLATES = (
    "{k}，对没有格挡的敌人使用{c}，它会失去多少生命？",
    "{c}扔向一个无格挡的敌人，{k}，实际伤害是多少？",
    "如果{k}，对一个没有格挡的敌人使用{c}，能打掉多少血？",
    "目标没有格挡，{k}。用{c}能让目标少多少生命？",
    "{k}的时候用{c}攻击无格挡敌人，造成多少伤害？",
)
POTION_BLOCK_TEMPLATES = (
    "{k}，使用{c}能获得多少格挡？",
    "如果{k}，喝下{c}后格挡会增加多少？",
    "{c}在{k}时使用，实际给你多少格挡？",
    "眼下{k}，这时用{c}能得到多少点格挡？",
)
MONSTER_TEMPLATES = (
    "进阶{a}，{m}第一回合用{mv}攻击你。{k}，你没有格挡，会失去多少生命？",
    "{k}。进阶{a}的{m}开场使出{mv}，你身上没有格挡，掉多少血？",
    "你没有格挡，{k}；进阶{a}下{m}首回合的{mv}会让你失去多少生命？",
    "在进阶{a}遇到{m}，它第一回合的{mv}打过来。{k}、你没有格挡时，实际受到多少伤害？",
    "进阶{a}时，{m}开场的{mv}在{k}的条件下对没有格挡的你造成多少伤害？",
)
ATTACK_EXAM_TEMPLATES = (
    "{c}（{us}）命中一个无格挡的单个敌人；{k}。敌人失去的生命是多少？",
    "战斗里{k}，对没有格挡的单个敌人打出{us}的{c}，其生命下降多少？",
)
BLOCK_EXAM_TEMPLATES = (
    "{k}；{c}（{us}）结算后，你新增的格挡是多少？",
    "战斗里{k}，打出{us}的{c}，格挡数值增加多少？",
)
POTION_EXAM_TEMPLATES = (
    "单个敌人没有格挡；{k}。{c}使用后敌人的生命下降多少？",
    "战斗里{k}，使用{c}，结算后你的格挡增加多少？",
)
MONSTER_EXAM_TEMPLATES = (
    "{m}（进阶{a}）第一个回合的{mv}命中没有格挡的你；{k}。你的生命下降多少？",
)
POWER_PLAYER_TEMPLATES = (
    "你身上已有{x}{n}{p}，打出{u}{c}后{p}一共是多少{n}？",
    "已经有{x}{n}{p}的情况下再打出{u}{c}，{p}会变成多少？",
    "{u}{c}打出前你有{x}{n}{p}，打出后变为多少{n}？",
    "当前{p}为{x}{n}，用掉一张{u}{c}之后{p}是多少？",
    "手里有{u}{c}，自身{p}已经是{x}{n}。打出它后{p}有几{n}？",
)
POWER_ENEMY_TEMPLATES = (
    "目标敌人已有{x}{n}{p}，对它打出{u}{c}后，它的{p}变为多少{n}？",
    "敌人身上原有{x}{n}{p}，打出{u}{c}后叠到多少{n}？",
    "对已有{x}{n}{p}的敌人打出{u}{c}，敌人的{p}一共多少{n}？",
    "{u}{c}打在身上已有{x}{n}{p}的敌人上，结算后{p}是多少？",
    "一个敌人已经有{x}{n}{p}，这时打出{u}{c}，它身上的{p}变成几{n}？",
)
POWER_EXAM_TEMPLATES = {
    "player": ("{c}（{us}）打出前你身上有{x}{n}{p}；结算后{p}共有多少{n}？",),
    "enemy": (
        "单个敌人身上原有{x}{n}{p}；你对它打出{us}的{c}，结算后它的{p}共有多少{n}？",
    ),
}
POTION_POWER_TEMPLATES = {
    "player": (
        "你已有{x}{n}{p}，使用{c}后{p}一共是多少{n}？",
        "身上原有{x}{n}{p}，喝下{c}后变成多少{n}？",
        "当前{p}为{x}{n}，用掉一瓶{c}之后{p}是多少？",
        "已经有{x}{n}{p}时再使用{c}，{p}会变成多少？",
    ),
    "enemy": (
        "敌人已有{x}{n}{p}，对它使用{c}后它的{p}是多少{n}？",
        "对身上原有{x}{n}{p}的敌人使用{c}，结算后{p}变成多少？",
        "一个敌人已经有{x}{n}{p}，这时对它用{c}，它的{p}一共多少{n}？",
        "目标原本有{x}{n}{p}，用{c}之后叠到多少{n}？",
    ),
}
POTION_POWER_EXAM_TEMPLATES = {
    "player": ("战斗里你身上原有{x}{n}{p}；使用{c}后{p}共有多少{n}？",),
    "enemy": ("单个敌人原有{x}{n}{p}；对它使用{c}后，它的{p}共有多少{n}？",),
}
ENERGY_TEMPLATES = (
    "你当前有{e}点能量，打出{u}{c}后还剩多少能量？",
    "能量为{e}时打出一张{u}{c}，结算完剩几点能量？",
    "手上{e}点能量，用掉{u}{c}以后能量是多少？",
    "{u}{c}在你有{e}点能量时打出，之后能量剩多少？",
    "没有其他费用修正，用{e}点能量打出{u}{c}，剩余能量多少？",
)
ENERGY_EXAM_TEMPLATES = (
    "{c}（{us}）在你有{e}点能量时打出，没有费用修正；结算后能量为多少？",
)
FORMAT_INSTRUCTIONS = (
    "先写一行算式，最后一行只写结果数字。",
    "请先列算式，再在最后一行单独写出数字答案。",
    "第一行写计算过程，最后一行只给一个数字。",
)
EXAM_SUFFIX = "可以先写一行算式，最后一行只写结果数字。"


def _monster_conds(cond: Cond, rng: random.Random) -> str:
    parts = []
    if cond.vulnerable:
        parts.append(rng.choice(("你处于易伤", "你身上有易伤", "你被施加了易伤")))
    if cond.weak:
        parts.append(rng.choice(("它处于虚弱", "它身上有虚弱", "这个敌人被施加了虚弱")))
    if not parts:
        parts.append("双方没有其他修正")
    rng.shuffle(parts)
    return "、".join(parts)


def move_name(monster: str, move_state: str) -> str | None:
    moves = {
        m["id"]: m["name"]["zhs"]
        for m in gamedb("monsters")[monster].get("moves") or []
    }
    key = move_state.removesuffix("_MOVE")
    return moves.get(key)


@dataclass(frozen=True)
class Fact:
    """一个可执行事实：实体、分量、升级、条件及实测答案。"""

    category: str
    entity_id: str
    kind: str
    upgraded: bool | None
    cond: Cond
    answer: int
    explanation: str
    split: str
    steps: int

    @property
    def key(self) -> str:
        u = "" if self.upgraded is None else f".u{int(self.upgraded)}"
        c = self.cond
        return (
            f"{self.category}.{self.entity_id}.{self.kind}{u}.s{c.strength}v{int(c.vulnerable)}w{int(c.weak)}"
            f"d{c.dexterity}f{int(c.frail)}a{c.ascension}e{c.energy}"
            + (f".{c.stack_owner}.{c.stack_power}.{c.stack}" if c.stack else "")
        )


def _steps(cond: Cond, add: int, times: int) -> int:
    n = (
        int(bool(add))
        + int(cond.weak or cond.frail)
        + int(cond.vulnerable)
        + int(times > 1)
    )
    return max(1, n)


STACK_TRAIN = (1, 2, 3, 4)
STACK_EXAM = (6, 7)
ENERGY_TRAIN = (3, 4, 5, 6)
ENERGY_EXAM = (7, 9)
KIND_ORDER = ("attack", "block", "power_gain", "energy")


def _kind_conds(
    kind: str, spec: Record, rng: random.Random, n: int
) -> tuple[list[Cond], Cond]:
    if kind == "attack":
        return rng.sample(ATTACK_TRAIN, n), rng.choice(ATTACK_EXAM)
    if kind == "block":
        return rng.sample(BLOCK_TRAIN, n), rng.choice(BLOCK_EXAM)
    if kind == "power_gain":
        owner, power = spec[False]["owner"], spec[False]["power"]
        make = lambda x: Cond(stack_owner=owner, stack_power=power, stack=x)
        return [make(x) for x in rng.sample(STACK_TRAIN, n)], make(
            rng.choice(STACK_EXAM)
        )
    return [Cond(energy=e) for e in rng.sample(ENERGY_TRAIN, n)], Cond(
        energy=rng.choice(ENERGY_EXAM)
    )


def _card_value(
    kind: str, spec: Record, cond: Cond, got: Record
) -> tuple[str, int, int, int]:
    """返回（算式，模型值，实测值，步数）。"""
    if kind in ("attack", "block"):
        block = kind == "block"
        add = cond.dexterity if block else cond.strength
        text, total = formula(spec["base"], spec["times"], cond, add=add, block=block)
        return (
            text,
            total,
            got["block" if block else "damage"],
            _steps(cond, add, spec["times"]),
        )
    if kind == "power_gain":
        total = cond.stack + spec["delta"]
        measured = got["powers_after"][spec["owner"]].get(spec["power"], 0)
        return f"{cond.stack}＋{spec['delta']}＝{total}", total, measured, 1
    total = cond.energy - spec["cost"] + spec["gain"]
    text = f"{cond.energy}－{spec['cost']}"
    if spec["gain"]:
        text += f"＋{spec['gain']}"
    return text + f"＝{total}", total, got["energy"], 1 + int(bool(spec["gain"]))


def card_facts(fit: Record) -> list[Fact]:
    """每张牌3组条件×升级前后＝6个事实；闭卷另取训练不用的条件×升级前后。"""
    card = fit["entity_id"]
    kinds = [k for k in KIND_ORDER if k in fit["kinds"]]
    rng = _rng("conds", card)
    slots = {k: 0 for k in kinds}
    for i in range(3):
        slots[kinds[i % len(kinds)]] += 1
    plan: list[tuple[str, Cond, str]] = []
    for kind in kinds:
        train, exam = _kind_conds(kind, fit["kinds"][kind], rng, slots[kind])
        plan += [(kind, c, "train") for c in train]
        if kind == kinds[0]:
            plan.append((kind, exam, "exam"))
    facts: list[Fact] = []
    for kind, cond, split in plan:
        for upgraded in (False, True):
            spec = fit["kinds"][kind].get(upgraded)
            if spec is None:
                continue
            got = measure_card(card, upgraded, cond)
            if got is None:
                continue
            text, total, measured, steps = _card_value(kind, spec, cond, got)
            if measured != total:
                raise AssertionError(
                    f"{card}/{kind}/{cond}: 引擎{measured}≠模型{total}"
                )
            facts.append(
                Fact("cards", card, kind, upgraded, cond, measured, text, split, steps)
            )
    return facts


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else "、".join(items[:-1]) + "和" + items[-1]


def potion_facts(fit: Record) -> list[Fact]:
    potion = fit["entity_id"]
    rng = _rng("conds", potion)
    facts: list[Fact] = []
    for kind, spec in fit["kinds"].items():
        n_train = 4 if len(fit["kinds"]) == 1 else 2
        if kind == "power_gain":
            train_c, exam_c = _kind_conds(kind, {False: spec}, rng, n_train)
            for cond, split in [(c, "train") for c in train_c] + [(exam_c, "exam")]:
                got = measure_potion(potion, cond)
                if got is None:
                    continue
                text, total, measured, steps = _card_value(kind, spec, cond, got)
                if measured != total:
                    raise AssertionError(
                        f"{potion}/{kind}/{cond}: 引擎{measured}≠模型{total}"
                    )
                facts.append(
                    Fact(
                        "potions",
                        potion,
                        kind,
                        None,
                        cond,
                        measured,
                        text,
                        split,
                        steps,
                    )
                )
            continue
        train_pool, exam_pool = (
            (ATTACK_TRAIN, ATTACK_EXAM)
            if kind == "attack"
            else (BLOCK_TRAIN, BLOCK_EXAM)
        )
        plan = [(c, "train") for c in rng.sample(train_pool, n_train)] + [
            (rng.choice(exam_pool), "exam")
        ]
        block = kind == "block"
        applies = tuple(spec["applies"])
        for cond, split in plan:
            got = measure_potion(potion, cond)
            if got is None:
                continue
            eff = effective(cond, applies)
            add = eff.dexterity if block else eff.strength
            text, total = formula(spec["base"], 1, eff, add=add, block=block)
            present = [
                m
                for m in (BLOCK_MODS if block else ATTACK_MODS)
                if m not in applies and getattr(cond, m)
            ]
            if present:
                text += f"（{_join([MOD_ZH[m] for m in present])}不影响药水的这项数值）"
            measured = got["block" if block else "damage"]
            if measured != total:
                raise AssertionError(
                    f"{potion}/{kind}/{cond}: 引擎{measured}≠模型{total}"
                )
            facts.append(
                Fact(
                    "potions",
                    potion,
                    kind,
                    None,
                    cond,
                    measured,
                    text,
                    split,
                    _steps(eff, add, 1),
                )
            )
    return facts


def monster_facts(fit: Record) -> list[Fact]:
    monster = fit["entity_id"]
    spec = fit["kinds"]["monster_attack"]
    rng = _rng("conds", monster)
    facts: list[Fact] = []
    plan = [(c, "train") for c in MONSTER_TRAIN] + [(rng.choice(MONSTER_EXAM), "exam")]
    for cond, split in plan:
        got = measure_monster(monster, cond)
        s = spec[cond.ascension]
        if got is None or got["move"] != s["move"]:
            continue
        text, total = formula(s["base"], s["times"], cond, add=0)
        if got["damage"] != total:
            raise AssertionError(f"{monster}/{cond}: 引擎{got['damage']}≠模型{total}")
        facts.append(
            Fact(
                "monsters",
                monster,
                "monster_attack",
                None,
                cond,
                total,
                text,
                split,
                _steps(cond, 0, s["times"]),
            )
        )
    return facts


CHARACTER_ZH = {
    "ironclad": "铁甲战士",
    "silent": "静默猎手",
    "defect": "故障机器人",
    "regent": "储君",
    "necrobinder": "亡灵契约师",
}


@cache
def _shared_card_names() -> frozenset[str]:
    names = Counter(row["name"]["zhs"] for row in gamedb("cards").values())
    return frozenset(name for name, n in names.items() if n > 1)


def card_name(card: str) -> str:
    """同名卡牌（各角色的打击、防御等）附上角色，避免不同实体出现相同题面。"""
    row = gamedb("cards")[card]
    name = row["name"]["zhs"]
    if name in _shared_card_names():
        return f"{CHARACTER_ZH.get(row['character'], row['character'])}的{name}"
    return name


def _subject(fact: Fact) -> tuple[str, str]:
    if fact.category == "cards":
        return card_name(fact.entity_id), ""
    if fact.category == "potions":
        return gamedb("potions")[fact.entity_id]["name"]["zhs"], ""
    return gamedb("monsters")[fact.entity_id]["name"]["zhs"], ""


def _unit(power: str) -> str:
    return "点" if power in ("STRENGTH", "DEXTERITY", "FOCUS") else "层"


def _conclusion(fact: Fact, rng: random.Random) -> str:
    if fact.kind == "power_gain":
        p, n = power_name(fact.cond.stack_power), _unit(fact.cond.stack_power)
        return rng.choice(
            (
                f"所以{p}变为{fact.answer}{n}。",
                f"一共{fact.answer}{n}{p}。",
                f"结果是{fact.answer}{n}。",
            )
        )
    if fact.kind == "energy":
        return rng.choice(
            (
                f"所以还剩{fact.answer}点能量。",
                f"剩余能量为{fact.answer}点。",
                f"结算后有{fact.answer}点能量。",
            )
        )
    if fact.kind == "block":
        return rng.choice(
            (
                f"所以获得{fact.answer}点格挡。",
                f"这次增加{fact.answer}点格挡。",
                f"结果是{fact.answer}点格挡。",
            )
        )
    if fact.kind == "monster_attack":
        return rng.choice(
            (
                f"所以你失去{fact.answer}点生命。",
                f"你会掉{fact.answer}点血。",
                f"结果是失去{fact.answer}点生命。",
            )
        )
    return rng.choice(
        (
            f"所以目标失去{fact.answer}点生命。",
            f"敌人会掉{fact.answer}点血。",
            f"结果是{fact.answer}点伤害。",
        )
    )


def _question(
    fact: Fact, template: str, rng: random.Random, *, exam: bool = False
) -> str:
    name, _ = _subject(fact)
    if fact.kind == "monster_attack":
        mv = move_name(fact.entity_id, measure_move(fact)) or "攻击"
        return template.format(
            a=fact.cond.ascension, m=name, mv=mv, k=_monster_conds(fact.cond, rng)
        )
    u = "" if fact.upgraded is None else rng.choice(UPGRADE_WORDS[fact.upgraded])
    us = "" if fact.upgraded is None else ("已升级" if fact.upgraded else "未升级")
    if fact.kind == "power_gain":
        c = fact.cond
        return template.format(
            u=u,
            us=us,
            c=name,
            x=c.stack,
            n=_unit(c.stack_power),
            p=power_name(c.stack_power),
        )
    if fact.kind == "energy":
        return template.format(u=u, us=us, c=name, e=fact.cond.energy)
    k = (
        _block_conds(fact.cond, rng)
        if fact.kind == "block"
        else _attack_conds(fact.cond, rng)
    )
    return template.format(u=u, us=us, c=name, k=k)


@cache
def _monster_move(monster: str, ascension: int) -> str:
    got = measure_monster(monster, Cond(ascension=ascension))
    return got["move"] if got else ""


def measure_move(fact: Fact) -> str:
    return _monster_move(fact.entity_id, fact.cond.ascension)


def _templates(fact: Fact, exam: bool) -> tuple[str, ...]:
    if fact.category == "monsters":
        return MONSTER_EXAM_TEMPLATES if exam else MONSTER_TEMPLATES
    if fact.category == "potions" and fact.kind == "power_gain":
        owner = fact.cond.stack_owner
        return (POTION_POWER_EXAM_TEMPLATES if exam else POTION_POWER_TEMPLATES)[owner]
    if fact.category == "potions":
        if exam:
            return (
                POTION_EXAM_TEMPLATES[:1]
                if fact.kind == "attack"
                else POTION_EXAM_TEMPLATES[1:]
            )
        return (
            POTION_ATTACK_TEMPLATES if fact.kind == "attack" else POTION_BLOCK_TEMPLATES
        )
    if fact.kind == "power_gain":
        owner = fact.cond.stack_owner
        if exam:
            return POWER_EXAM_TEMPLATES[owner]
        return POWER_PLAYER_TEMPLATES if owner == "player" else POWER_ENEMY_TEMPLATES
    if fact.kind == "energy":
        return ENERGY_EXAM_TEMPLATES if exam else ENERGY_TEMPLATES
    if fact.kind == "block":
        return BLOCK_EXAM_TEMPLATES if exam else BLOCK_TEMPLATES
    return ATTACK_EXAM_TEMPLATES if exam else ATTACK_TEMPLATES


PHRASINGS_PER_FACT = 4


def qa_rows(fact: Fact) -> list[Record]:
    """每个事实4种问法；约三成带“算式＋末行数字”的短格式指令。"""
    rng = _rng("qa", fact.key)
    templates = list(_templates(fact, exam=False))
    rng.shuffle(templates)
    rows = []
    for i, template in enumerate(templates[:PHRASINGS_PER_FACT]):
        question = _question(fact, template, rng)
        short = _rng("fmt", fact.key, i).random() < 0.3
        if short:
            question += "\n" + rng.choice(FORMAT_INSTRUCTIONS)
            answer = f"{fact.explanation}\n{fact.answer}"
        else:
            answer = f"{fact.explanation}。{_conclusion(fact, rng)}"
        rows.append(
            {
                "id": f"merged_v3/calc/{fact.key}/{i}",
                "sample_type": "qa",
                "loss_mode": "completion_only",
                "prompt": [
                    {"role": "system", "content": TRAIN_SYSTEM},
                    {"role": "user", "content": question},
                ],
                "completion": [{"role": "assistant", "content": answer}],
                "metadata": {
                    "game_version": VERSION,
                    "template_split": "train",
                    "category": fact.category,
                    "entity_id": fact.entity_id,
                    "question_type": "calculation",
                    "calc_kind": fact.kind,
                    "upgraded": fact.upgraded,
                    "condition": asdict(fact.cond),
                    "answer_value": fact.answer,
                    "answer_format": "calculation_last_line" if short else "natural",
                    "steps": fact.steps,
                    "fact_key": fact.key,
                    "source": "engine_execution",
                },
            }
        )
    return rows


def exam_item(fact: Fact) -> Record:
    rng = _rng("exam", fact.key)
    template = rng.choice(_templates(fact, exam=True))
    question = _question(fact, template, rng, exam=True) + "\n" + EXAM_SUFFIX
    character = None
    if fact.category == "cards":
        character = gamedb("cards")[fact.entity_id]["character"]
    return {
        "id": f"merged_v3/exam/calc/{fact.key}",
        "category": fact.category,
        "question_type": "calculation",
        "character": character,
        "entity_id": fact.entity_id,
        "question": question,
        "answer": fact.answer,
        "answer_type": "number",
        "metadata": {
            "game_version": VERSION,
            "template_split": "exam",
            "answer_policy": "calculation_last_line",
            "calc_kind": fact.kind,
            "upgraded": fact.upgraded,
            "condition": asdict(fact.cond),
            "steps": fact.steps,
            "fact_key": fact.key,
            "explanation": fact.explanation,
            "source": "engine_execution",
        },
    }


def replay(fact_meta: Record) -> int | None:
    """按元数据重新执行一次，返回实测值（自检用）。"""
    cond = Cond(**fact_meta["condition"])
    category, entity, kind = (
        fact_meta["category"],
        fact_meta["entity_id"],
        fact_meta["calc_kind"],
    )
    if category == "cards":
        got = measure_card(entity, bool(fact_meta["upgraded"]), cond)
    elif category == "potions":
        got = measure_potion(entity, cond)
    else:
        got = measure_monster(entity, cond)
    if got is None:
        return None
    if kind == "power_gain":
        return got["powers_after"][cond.stack_owner].get(cond.stack_power, 0)
    if kind == "energy":
        return got["energy"]
    return got["block"] if kind == "block" else got["damage"]


def fit_entity(task: tuple[str, str]) -> Record:
    category, entity = task
    fit = {"cards": fit_card, "potions": fit_potion, "monsters": fit_monster}[category](
        entity
    )
    fit["category"] = category
    facts: list[Fact] = []
    if fit["kinds"]:
        try:
            facts = {
                "cards": card_facts,
                "potions": potion_facts,
                "monsters": monster_facts,
            }[category](fit)
        except AssertionError as exc:
            fit["reason"] = f"条件题与模型不一致：{exc}"
            fit["kinds"] = {}
            facts = []
    fit["facts"] = [{**asdict(f), "cond": asdict(f.cond), "key": f.key} for f in facts]
    return fit


def fact_from_record(row: Record) -> Fact:
    return Fact(
        row["category"],
        row["entity_id"],
        row["kind"],
        row["upgraded"],
        Cond(**row["cond"]),
        row["answer"],
        row["explanation"],
        row["split"],
        row["steps"],
    )


def tasks() -> list[tuple[str, str]]:
    out = [("cards", c) for c in sorted(gamedb("cards")) if c not in BESPOKE]
    out += [("potions", p) for p in sorted(gamedb("potions"))]
    # 商人？？？只由默认排除的假商人事件生成，不出题。
    out += [
        ("monsters", m)
        for m in sorted(gamedb("monsters"))
        if m != "FAKE_MERCHANT_MONSTER"
    ]
    return out


def build_fits(workers: int = 32) -> list[Record]:
    """并行在全部实体上核对模型并生成事实；每个进程独立建局。"""
    from multiprocessing import Pool

    with Pool(workers) as pool:
        return pool.map(fit_entity, tasks(), chunksize=4)
