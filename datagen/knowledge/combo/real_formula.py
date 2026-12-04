"""真实实例的基础公式与伤害分段复核；不读取目标伤害预览或DB数值示例。"""

from __future__ import annotations

import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

from datagen.knowledge.combo.turn_support import database

Record = dict[str, Any]
CORE = "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards/"
SPECIAL = {
    "BULLY",
    "FINISHER",
    "FLECHETTES",
    "PRECISE_CUT",
    "MEMENTO_MORI",
    "HELIX_DRILL",
    "CRESCENT_SPEAR",
    "SOUL_STORM",
    "UNLEASH",
    "BODY_SLAM",
    "PERFECTED_STRIKE",
    "SKEWER",
    "SQUEEZE",
    "TIMES_UP",
    "MIRAGE",
    "LUNAR_BLAST",
}
FOCUS = SPECIAL | {
    "FIGHT_ME",
    "TWIN_STRIKE",
    "HEAVY_BLADE",
    "DAGGER_SPRAY",
    "CELESTIAL_MIGHT",
    "CLAW",
    "SOVEREIGN_BLADE",
    "SOW",
    "FLATTEN",
    "GLASSWORK",
    "GLITTERSTREAM",
    "NEGATIVE_PULSE",
    "DEATHS_DOOR",
}
BASIC = {id_ for id_, row in database().items() if row["rarity"] == "Basic"}


@lru_cache(maxsize=1)
def star_card_ids() -> frozenset[str]:
    path = Path(__file__).resolve().parents[3] / (CORE + "regent/helpers.rs")
    body = path.read_text().split("pub fn card_star_cost", 1)[1].split("\n}\n", 1)[0]
    body = re.sub(r"//[^\n]*", "", body)
    names = re.findall(r"CardId::([A-Za-z0-9]+)", body)
    return frozenset(
        re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper() for name in names
    ) | {"STARDUST"}


def star_card_count(wire: Record) -> int:
    return sum(
        c["id"] in star_card_ids()
        for pile in wire["deck"].values()
        if isinstance(pile, list)
        for c in pile
        if isinstance(c, dict)
    )


def powers(creature: Record) -> dict[str, int]:
    return {p["name"]: p["amount"] for p in creature.get("powers", [])}


def base_rule(
    wire: Record, card: Record, target: int | None, text: Any
) -> tuple[int, str, int, list[Record]]:
    """返回未受修正的单段值、公式、段数及历史/牌堆条件证据。"""
    id_, base, upgraded = card["id"], card["base_damage"], bool(card["upgraded"])
    expr, hits, evidence = str(base), 1, []
    player = wire["player"]
    enemy = wire["encounter"][target] if target is not None else {}
    ep = powers(enemy)
    cards = [
        c
        for pile in wire["deck"].values()
        if isinstance(pile, list)
        for c in pile
        if isinstance(c, dict)
    ]

    def source(name: str, amount: int, path: str, detail: str) -> None:
        if amount:
            evidence.append(
                {
                    "kind": "先前出牌" if "回合" in name else "自身状态",
                    "id": name,
                    "name": name,
                    "owner": "玩家",
                    "evidence": {
                        "kind": "engine_source",
                        "path": CORE + path,
                        "value": amount,
                        "detail": detail,
                    },
                }
            )

    if id_ == "BULLY":
        per, count = (3 if upgraded else 2), ep.get("VULNERABLE", 0)
        base += per * count
        expr = (
            f"{card['base_damage']}＋{per}×易伤层数{count}"
            if count
            else str(card["base_damage"])
        )
    elif id_ == "FINISHER":
        hits = player.get("cards_played_this_turn", [0])[0]
        source(
            "本回合已打出的攻击",
            hits,
            "silent/finisher.rs",
            "每个先前完成的攻击对应一段",
        )
    elif id_ == "FLECHETTES":
        hits = sum(
            text.card_data(c, in_combat=False)["type"] == "技能"
            for c in wire["deck"]["hand"]
        )
        source("手牌技能数量", hits, "silent/flechettes.rs", "按当前手牌技能计段数")
    elif id_ == "PRECISE_CUT":
        count = len(wire["deck"]["hand"]) - 1
        base -= 2 * count
        expr = (
            f"{card['base_damage']}－2×其余手牌{count}"
            if count
            else str(card["base_damage"])
        )
        source(
            "其余手牌数量",
            count,
            "silent/precise_cut.rs",
            "先扣手牌项，再计力量，最后下限0",
        )
    elif id_ == "MEMENTO_MORI":
        count = player.get("cards_discarded_this_turn", 0)
        if count is None:
            raise ValueError("弃牌历史未显式提供")
        per = 5 if upgraded else 4
        base += per * count
        expr = (
            f"{card['base_damage']}＋{per}×本回合弃牌{count}"
            if count
            else str(card["base_damage"])
        )
        source(
            "本回合弃牌数量",
            count,
            "silent/memento_mori.rs",
            "v0.111.0读取本回合弃牌，不读取消耗堆",
        )
    elif id_ == "HELIX_DRILL":
        hits = player.get("energy_spent_this_turn", card.get("calculated_value"))
        if hits is None:
            raise ValueError("能量消耗历史未显式提供")
        source(
            "本回合此前消耗的能量",
            hits,
            "defect/helix_drill.rs",
            "不含本次螺旋钻的费用",
        )
    elif id_ == "CRESCENT_SPEAR":
        count = star_card_count(wire)
        per = 3 if upgraded else 2
        base += per * count
        expr = (
            f"{card['base_damage']}＋{per}×星星费用牌{count}"
            if count
            else str(card["base_damage"])
        )
        source(
            "带星星费用的牌",
            count,
            "regent/crescent_spear.rs",
            "计所有战斗牌堆，无序计数",
        )
    elif id_ == "SOUL_STORM":
        count = sum(c["id"] == "SOUL" for c in wire["deck"]["exhaust_pile"])
        per = 6 if upgraded else 4
        base = 9 + per * count
        expr = f"9＋{per}×已消耗灵魂{count}" if count else "9"
        source(
            "已消耗的灵魂", count, "necrobinder/soul_storm.rs", "v0.111.0每灵魂4/升级6"
        )
    elif id_ == "UNLEASH":
        osty = player.get("osty", {})
        hp = osty.get("hp", 0) if osty.get("alive") else 0
        base = (9 if upgraded else 6) + hp
        expr = (
            f"{9 if upgraded else 6}＋奥斯提生命{hp}"
            if hp
            else str(9 if upgraded else 6)
        )
        hits = int(hp > 0)
        source(
            "奥斯提当前生命",
            hp,
            "necrobinder/unleash.rs",
            "由奥斯提攻击，玩家力量不自动归给奥斯提",
        )
    elif id_ == "BODY_SLAM":
        base = player["block"]
        expr = f"当前格挡{base}"
        source("当前格挡", base, "ironclad/body_slam.rs", "当前格挡作为攻击基础值")
    elif id_ == "PERFECTED_STRIKE":
        count = sum("STRIKE" in c["id"] for c in cards)
        per = 3 if upgraded else 2
        base += per * count
        expr = (
            f"{card['base_damage']}＋{per}×打击牌{count}"
            if count
            else str(card["base_damage"])
        )
        source(
            "牌组打击牌数量",
            count,
            "ironclad/perfected_strike.rs",
            "计战斗所有牌堆；入选时还核验实际执行",
        )
    elif id_ == "SKEWER":
        hits = max(0, player["energy"])
    elif id_ in {"FIGHT_ME", "TWIN_STRIKE", "DAGGER_SPRAY", "MAUL"}:
        hits = 2
    elif id_ == "CELESTIAL_MIGHT":
        hits = 4 if upgraded else 3
    elif id_ == "HEAVY_BLADE":
        # 力量系数在通用加法步骤处理。
        pass
    elif id_ == "FLATTEN":
        base = 16 if upgraded else 12
        expr = str(base)
    elif id_ == "LUNAR_BLAST":
        hits = player.get("cards_played_this_turn", [0, 0])[1]
        source(
            "本回合已打出的技能",
            hits,
            "regent/lunar_blast.rs",
            "每张此前完成的技能对应一段",
        )
    elif id_ == "TIMES_UP":
        base = ep.get("DOOM", 0)
        expr = f"目标灾厄{base}"
    elif id_ == "SQUEEZE":
        osty_ids = {
            "BONE_SHARDS",
            "FETCH",
            "FLATTEN",
            "HIGH_FIVE",
            "POKE",
            "PROTECTOR",
            "RATTLE",
            "RIGHT_HAND_HAND",
            "SIC_EM",
            "SNAP",
            "SQUEEZE",
            "SWEEPING_GAZE",
            "UNLEASH",
        }
        count = sum(
            c["id"] in osty_ids and c.get("stable_idx") != card.get("stable_idx")
            for c in cards
        )
        per, initial = (6, 30) if upgraded else (5, 25)
        base = initial + per * count
        expr = f"{initial}＋{per}×其他奥斯提攻击牌{count}" if count else str(initial)
        source(
            "其他奥斯提攻击牌数量",
            count,
            "necrobinder/squeeze.rs",
            "不包含当前榨取，按执行排除自身",
        )
    elif id_ in SPECIAL:
        raise ValueError(f"条件公式尚未审计：{id_}")
    else:
        row = text._db["cards"].get(text._key("cards", id_), {})
        if "{Calculated" in row.get("template", {}).get("zhs", ""):
            raise ValueError(f"条件公式尚未审计：{id_}")
    return base, expr.removeprefix("0＋"), hits, evidence


def printed_description(card: Record) -> str | None:
    """Calculated牌写已审计规则，而不把其受增益预览当基础数值。"""
    id_, up, b = card["id"], card["upgraded"], card["base_damage"]
    return {
        "SOVEREIGN_BLADE": f"造成{b}点伤害。",
        "KNIFE_TRAP": "将消耗牌堆中的所有小刀对一名敌人打出。"
        if not up
        else "将消耗牌堆中的所有小刀升级，然后对一名敌人打出。",
        "MURDER": "造成1点伤害，本场战斗每抽过一张牌，额外增加1点伤害。",
        "SACRIFICE": "如果奥斯提存活，他死去，你获得等于其最大生命值三倍的格挡。",
        "TEAR_ASUNDER": f"造成{b}点伤害，本场战斗每失去过一次生命，额外造成一次伤害。",
        "BULLY": f"造成{b}点伤害，目标每有1层易伤，额外增加{3 if up else 2}点伤害。",
        "FINISHER": f"本回合此前每打出一张攻击牌，造成{b}点伤害一次。",
        "FLECHETTES": f"手牌中每有一张技能牌，造成{b}点伤害一次。",
        "PRECISE_CUT": f"造成{b}点伤害；其余每张手牌使伤害减少2。",
        "MEMENTO_MORI": f"造成{b}点伤害，本回合每弃一张牌额外增加{5 if up else 4}点。",
        "HELIX_DRILL": f"本回合此前每消耗1点能量，造成{b}点伤害一次。",
        "CRESCENT_SPEAR": f"造成{b}点伤害，每张带星星费用的牌额外增加{3 if up else 2}点。",
        "SOUL_STORM": f"造成9点伤害，每张已消耗的灵魂额外增加{6 if up else 4}点。",
        "UNLEASH": f"奥斯提造成{9 if up else 6}加上其当前生命值的伤害；奥斯提不在时无效。",
        "BODY_SLAM": "造成等于你当前格挡的伤害。",
        "PERFECTED_STRIKE": f"造成{b}点伤害，每张打击牌额外增加{3 if up else 2}点。",
        "SKEWER": f"消耗全部能量，每点能量造成{b}点伤害一次。",
        "LUNAR_BLAST": f"本回合此前每打出一张技能牌，造成{b}点伤害一次。",
        "RADIATE": f"本回合每获得1颗星星，对所有敌人造成{b}点伤害一次。",
        "MIRAGE": "获得等于所有存活敌人中毒层数总和的格挡。消耗。",
        "TIMES_UP": "造成等于目标灾厄层数的伤害。消耗。",
        "SQUEEZE": f"奥斯提造成{30 if up else 25}点伤害，每张其他奥斯提攻击牌额外增加{6 if up else 5}点。",
        "BEAT_INTO_SHAPE": f"造成{b}点伤害，锻造{7 if up else 5}；本回合此前每击中该敌人一次，额外锻造{7 if up else 5}。",
        "RADIATE_CARD": f"本回合每获得1颗星星，对所有敌人造成{b}点伤害一次。",
    }.get(id_)


def attack_formula(
    before: Record, after: Record, action: Record, trace: list[Record], text: Any
) -> Record:
    """逐段算出final_damage，吸收/生命上限最后单独扣，所有段须与trace吻合。"""
    card = before["deck"]["hand"][action["card_index"]]
    name = text.name("cards", card["id"]) + ("+" if card["upgraded"] else "")
    enemy_uids = {e["uid"]: i for i, e in enumerate(before["encounter"])}
    damage = [t for t in trace if t["target_uid"] in enemy_uids]
    if not damage:
        raise ValueError("没有可计算的攻击伤害段")
    rel = {r["id"]: r for r in before["player"]["relics"] if not r.get("is_melted")}
    pp = powers(before["player"])
    expressions, rule_sources, resolved = [], [], []
    for hit in damage:
        target = enemy_uids[hit["target_uid"]]
        ep = powers(before["encounter"][target])
        base, expr, hits, intrinsic = base_rule(before, card, target, text)
        if hits < 1:
            raise ValueError("公式段数为零却出现攻击")
        rule_sources.extend(intrinsic)
        strength = pp.get("STRENGTH", 0) if hit["dealer"] == "player" else 0
        coefficient = (
            (5 if card["upgraded"] else 3) if card["id"] == "HEAVY_BLADE" else 1
        )
        additions = [
            ("力量", strength * coefficient),
            ("活力", pp.get("VIGOR", 0) if hit["dealer"] == "player" else 0),
            ("钙化", pp.get("CALCIFY", 0) if hit["dealer"] != "player" else 0),
            ("微型大炮", 3 if card["upgraded"] and "MINIATURE_CANNON" in rel else 0),
            ("打击木偶", 3 if "STRIKE" in card["id"] and "STRIKE_DUMMY" in rel else 0),
        ]
        value = Fraction(base)
        for label, amount in additions:
            if amount:
                value += amount
                expr += f"＋{label}{amount}"
        expr = "（" + expr.removeprefix("0＋") + "）"
        if hit["dealer"] == "player" and pp.get("WEAK", 0) > 0:
            value *= Fraction(3, 4)
            expr += "×虚弱0.75"
        if ep.get("VULNERABLE", 0) > 0:
            paper = "PAPER_PHROG" in rel
            value *= Fraction(7, 4) if paper else Fraction(3, 2)
            expr += "×纸蛙易伤1.75" if paper else "×易伤1.5"
        if rel.get("PEN_NIB", {}).get("counter", 0) % 10 == 9:
            value *= 2
            expr += "×钢笔尖2"
        if (
            pp.get("LETHALITY", 0) > 0
            and before["player"].get("cards_played_this_turn", [0])[0] == 0
        ):
            multiplier = Fraction(100 + pp["LETHALITY"], 100)
            value *= multiplier
            expr += f"×致死性{float(multiplier):g}"
        expected = max(0, value.numerator // value.denominator)
        if expected != hit["final_damage"]:
            raise ValueError(
                f"未覆盖的伤害修正：{card['id']} 公式{expected}/执行{hit['final_damage']}"
            )
        unblocked = max(0, expected - hit["blocked"])
        numeric = (
            f"＝{expected}"
            if value.denominator == 1
            else f"＝{float(value):g}，向下取整为{expected}"
        )
        if "THE_BOOT" in rel and hit["dealer"] == "player" and 0 < unblocked < 5:
            if hit["blocked"]:
                raise ValueError("有格挡时发条靴的结算说明尚未覆盖")
            expr += numeric + "，发条靴将未格挡伤害补至5"
            unblocked = 5
        else:
            expr += numeric
        if min(hit["hp_before"], unblocked) != hit["hp_loss"]:
            raise ValueError("还有未覆盖的生命损失修正")
        resolved.append(unblocked + hit["blocked"])
        expressions.append(expr)
    # trace提供分段结算证据，段数来源仍须由已审计卡牌规则解释。
    target = action.get("target_index")
    _, _, hits, _ = base_rule(before, card, target, text)
    living = sum(e["hp"] > 0 and not e["is_escaped"] for e in before["encounter"])
    expected_count = hits if target is not None else hits * living
    if card.get("base_replay_count", 0):
        expected_count *= 1 + card["base_replay_count"]
    if len(damage) != expected_count:
        raise ValueError("实际段数与已审计牌规则不符")
    unique = list(dict.fromkeys(expressions))
    final = sum(resolved)
    blocked = sum(t["blocked"] for t in damage)
    loss = sum(t["hp_loss"] for t in damage)
    text_expr = (
        (
            unique[0]
            + (
                f"，共{len(damage)}段，{resolved[0]}×{len(damage)}＝{final}"
                if len(damage) > 1
                else ""
            )
        )
        if len(unique) == 1
        else "；".join(expressions) + f"，合计{final}"
    )
    condition = {
        "FINISHER": f"此前打出{hits}张攻击牌",
        "FLECHETTES": f"手牌中有{hits}张技能",
        "HELIX_DRILL": f"本回合此前消耗{hits}点能量",
        "LUNAR_BLAST": f"此前打出{hits}张技能",
    }.get(card["id"])
    if condition:
        text_expr = condition + "，" + text_expr
    if blocked:
        text_expr += f"，格挡吸收{blocked}点"
    if final - blocked != loss:
        text_expr += f"，目标剩余生命不足，实际共失去{loss}点"
    return {
        "text": f"{name}：{text_expr}",
        "damage": loss,
        "card_id": card["id"],
        "trace": damage,
        "intrinsic_sources": list({s["id"]: s for s in rule_sources}.values()),
    }
