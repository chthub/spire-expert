"""遗物×卡牌×敌人机制的联动题（merged_v6）：每组联动在原生对局里实测（gold_v1_engine），答案附引擎逐步过程。

每组：规则讲解（训练）、应用题（自变量取多个值；训练与题库取不同的值或进阶）、对照题（去掉其中一个效果）。
名称一律按 id 取（Names）；题面按玩家视角写明局面，不写出本该推出的联动。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from datagen.knowledge.gold_v1_engine import Game
from datagen.knowledge.gold_v1_names import Names

Record = dict[str, Any]
SEED = 6001


def _lines(n: Names, rows: list[Record]) -> list[str]:
    return [x for x in (n.line(r) for r in rows) if x]


@dataclass(frozen=True)
class Case:
    group: str
    variant: str  # 自变量取值的标识
    asc: int
    split: str  # train／exam
    contrast: bool  # True＝去掉一个效果的对照局面


def _effigy(c: Case) -> Record:
    """缓慢（旧日雕像）× 本回合已打出的牌数 × 多段攻击。"""
    k = int(c.variant)
    deck = ["ANGER"] * k + ["TWIN_STRIKE"]
    g = Game("BYGONE_EFFIGY_ELITE", character="Ironclad", deck=deck, relics=["SOZU"], seed=SEED, room="elite", asc=c.asc)
    n = Names()
    steps: list[str] = []
    for _ in range(k):
        steps += _lines(n, g.play("ANGER", 0))
    hp0 = g.mon(0)["hp"]
    rows = g.play("TWIN_STRIKE", 0)
    steps += _lines(n, rows)
    dmg = hp0 - g.mon(0)["hp"]
    effigy, anger, twin = n.mon("BYGONE_EFFIGY"), n.text("ANGER"), n.text("TWIN_STRIKE")
    first = f"第1回合你先打出{k}张{anger}，再打出{twin}" if k else f"第1回合你直接打出{twin}（这回合之前没打过牌）"
    q = (
        f"进阶{c.asc}，铁甲战士打{effigy}（它身上有能力「{n.power('SLOW')}」）。{first}。"
        f"{n.card('TWIN_STRIKE')}一共让它掉多少生命？"
    )
    rule = f"「{n.power('SLOW')}」：本回合你每打出一张牌，它这回合受到的攻击伤害增加10%；多段攻击的每一段都吃到这个加成，最后按段向下取整。"
    return {"q": q, "value": dmg, "steps": steps, "rule": rule, "ids": ["BYGONE_EFFIGY", "SLOW", "ANGER", "TWIN_STRIKE"], "names": n.used}


def _inklet(c: Case) -> Record:
    """滑溜（墨宝）× 多段小伤害 vs 单次大伤害。"""
    k = int(c.variant)
    if c.contrast:
        deck = ["STRIKE_SILENT", "STRIKE_SILENT"]
    else:
        deck = ["BLADE_DANCE", "STRIKE_SILENT"]
    g = Game("INKLETS_NORMAL", character="Silent", deck=deck, relics=["SOZU"], seed=SEED, room="monster", asc=c.asc)
    n = Names()
    steps: list[str] = []
    hp0 = g.mon(0)["hp"]
    if c.contrast:
        for _ in range(min(k, 2)):
            steps += _lines(n, g.play("STRIKE_SILENT", 0))
        what = f"{min(k, 2)}张{n.text('STRIKE_SILENT')}"
    else:
        steps += _lines(n, g.play("BLADE_DANCE"))
        for _ in range(k):
            steps += _lines(n, g.play("SHIV", 0))
        what = f"{n.text('BLADE_DANCE')}，再把其中{k}张{n.text('SHIV')}" + (f"都打向同一只{n.mon('INKLET')}" if k > 1 else f"打向一只{n.mon('INKLET')}")
    dmg = hp0 - g.mon(0)["hp"]
    q = (
        f"进阶{c.asc}，静默猎手遇到一群{n.mon('INKLET')}（每只身上有1层能力「{n.power('SLIPPERY')}」）。第1回合你先打出{what}。"
        f"这只{n.mon('INKLET')}一共掉多少生命？"
    )
    rule = f"「{n.power('SLIPPERY')}」：下一次要失去生命时只失去1点，每层只挡一次；先用伤害低的一段去吃掉它，后面的段就不受影响。"
    return {"q": q, "value": dmg, "steps": steps, "rule": rule, "ids": ["INKLET", "SLIPPERY", "BLADE_DANCE", "SHIV", "STRIKE_SILENT"], "names": n.used}


def _kunai(c: Case) -> Record:
    """苦无×手里剑×小刀：按本回合攻击牌张数计数的遗物与 0 费攻击牌，再接技能／攻击。"""
    k = int(c.variant)
    relics = ["SOZU", "SHURIKEN"] + ([] if c.contrast else ["KUNAI"])
    g = Game("INKLETS_NORMAL", character="Silent", deck=["BLADE_DANCE", "DEFEND_SILENT", "STRIKE_SILENT"], relics=relics, seed=SEED, room="monster", asc=c.asc)
    n = Names()
    steps = _lines(n, g.play("BLADE_DANCE"))
    for _ in range(k):
        steps += _lines(n, g.play("SHIV", 1))
    steps += _lines(n, g.play("DEFEND_SILENT"))
    block = g.player()["block"]
    have = "、".join(n.text_relic(r) for r in relics if r != "SOZU")
    q = (
        f"进阶{c.asc}，静默猎手带着{have}。第1回合你打出{n.text('BLADE_DANCE')}，把{k}张{n.card('SHIV')}打向同一只敌人，"
        f"然后打出{n.text('DEFEND_SILENT')}。你现在有多少格挡？"
    )
    rule = f"{n.relic('SHURIKEN')}、{n.relic('KUNAI')}按本回合打出的攻击牌张数计数，每满3张触发一次；{n.card('SHIV')}是0费攻击牌，能很快凑满张数；敏捷加到之后每张给格挡的牌上。"
    return {"q": q, "value": block, "steps": steps + [f"你现在有{block}点格挡"], "rule": rule, "ids": ["KUNAI", "SHURIKEN", "BLADE_DANCE", "SHIV", "DEFEND_SILENT"], "names": n.used}


def _fan(c: Case) -> Record:
    """精致折扇 × 攻击牌张数 × 敌人这回合的攻击。"""
    k = int(c.variant)
    relics = ["SOZU", "ECTOPLASM"] + ([] if c.contrast else ["ORNAMENTAL_FAN"])
    g = Game("NIBBITS_WEAK", character="Ironclad", deck=["STRIKE_IRONCLAD"] * 5, relics=relics, seed=SEED, room="monster", asc=c.asc)
    n = Names()
    intent = g.mon(0)["intents"]
    steps: list[str] = []
    for _ in range(k):
        steps += _lines(n, g.play("STRIKE_IRONCLAD", 0))
    block = g.player()["block"]
    steps.append(f"你现在有{block}点格挡")
    hp0 = g.player()["hp"]
    steps += _lines(n, g.end_turn())
    lost = hp0 - g.player()["hp"]
    have = "、".join(n.text_relic(r) for r in relics if r == "ORNAMENTAL_FAN")
    have = f"带着{have}" if have else "没有其他遗物"
    atk = intent[0].get("effective_amount") if intent else None
    q = (
        f"进阶{c.asc}，铁甲战士{have}，打一只{n.mon('NIBBIT')}，它这回合的意图是攻击{atk}点。"
        f"第1回合你打出{k}张{n.text('STRIKE_IRONCLAD')}后结束回合。这个敌人回合你掉多少生命？"
    )
    rule = f"{n.relic('ORNAMENTAL_FAN')}：本回合每打出3张攻击牌获得4点格挡；格挡先吸收敌人的攻击，剩下的才掉生命。"
    return {"q": q, "value": lost, "steps": steps, "rule": rule, "ids": ["ORNAMENTAL_FAN", "STRIKE_IRONCLAD", "NIBBIT"], "names": n.used}


GROUPS: dict[str, tuple[Callable[[Case], Record], str, str]] = {
    # 组 → (实测函数, 涉及首领／敌人, 对照说明)
    "effigy_slow_multihit": (_effigy, "BYGONE_EFFIGY", "先打的牌数为0"),
    "inklet_slippery_shiv": (_inklet, "INKLET", "改用两张打击"),
    "kunai_shuriken_shiv": (_kunai, "", "去掉苦无"),
    "fan_attack_count": (_fan, "NIBBIT", "去掉精致折扇"),
}
CASES: tuple[Case, ...] = (
    Case("effigy_slow_multihit", "1", 0, "train", False),
    Case("effigy_slow_multihit", "3", 10, "train", False),
    Case("effigy_slow_multihit", "0", 10, "train", True),
    Case("effigy_slow_multihit", "2", 10, "exam", False),
    Case("inklet_slippery_shiv", "2", 0, "train", False),
    Case("inklet_slippery_shiv", "3", 10, "train", False),
    Case("inklet_slippery_shiv", "2", 0, "train", True),
    Case("inklet_slippery_shiv", "2", 10, "exam", False),
    Case("inklet_slippery_shiv", "2", 10, "exam", True),
    Case("kunai_shuriken_shiv", "2", 10, "train", False),
    Case("kunai_shuriken_shiv", "3", 0, "train", False),
    Case("kunai_shuriken_shiv", "3", 0, "train", True),
    Case("kunai_shuriken_shiv", "3", 10, "exam", False),
    Case("fan_attack_count", "2", 0, "train", False),
    Case("fan_attack_count", "3", 0, "train", False),
    Case("fan_attack_count", "3", 0, "train", True),
    Case("fan_attack_count", "4", 10, "exam", False),
    Case("fan_attack_count", "4", 10, "exam", True),
)


def measure_all() -> list[Record]:
    out = []
    for c in CASES:
        fn, boss, contrast_note = GROUPS[c.group]
        r = fn(c)
        r.update(group=c.group, variant=c.variant, asc=c.asc, split=c.split, contrast=c.contrast, boss=boss, contrast_note=contrast_note)
        r.pop("names", None)
        out.append(r)
    return out


def synergy_rows(measured: list[Record]) -> tuple[list[Record], list[Record], Record]:
    from datagen.knowledge.merged_v5 import exam_record, natural_row, protocol_row

    rows: list[Record] = []
    items: list[Record] = []
    table: dict[str, Record] = {}
    for r in measured:
        key = f"{r['group']}/{r['variant']}/{r['asc']}/{int(r['contrast'])}"
        fact = f"synergy/{key}"
        meta = {
            "source_class": "mechanism",
            "origin": "merged_v6/synergy",
            "category": "rules",
            "entity_id": r["ids"][0],
            "question_type": "synergy",
            "card_ids": r["ids"],
            "boss": r["boss"] or None,
            "synergy_group": r["group"],
            "contrast": r["contrast"],
            "fact_key": fact,
            "source": "engine_execution",
        }
        table.setdefault(r["group"], {"ids": r["ids"], "boss": r["boss"], "rule": r["rule"], "train": 0, "exam": 0})
        steps = "；".join(f"{i}. {s}" for i, s in enumerate(r["steps"], 1))
        ans = f"规则：{r['rule']}\n应用：{steps}。\n结论：{r['value']}。"
        if r["split"] == "train":
            rows.append(natural_row(f"merged_v6/synergy/{key}/natural", r["q"], ans, meta | {"answer_value": r["value"]}))
            rows.append(protocol_row(f"merged_v6/synergy/{key}/number", r["q"], r["value"], "number", meta))
            table[r["group"]]["train"] += 2
        else:
            em = {k: v for k, v in meta.items() if k not in ("category", "entity_id", "question_type")} | {
                "exam_skill": "synergy",
                "steps_reference": r["steps"],
            }
            item = exam_record(f"merged_v6/exam/synergy/{key}", r["q"], r["value"], "calc", em, category="rules", entity=r["ids"][0], qtype="synergy")
            items.append(item)
            table[r["group"]]["exam"] += 1
    for g, t in table.items():
        m = {
            "source_class": "mechanism",
            "origin": "merged_v6/synergy",
            "category": "rules",
            "entity_id": t["ids"][0],
            "question_type": "synergy",
            "card_ids": t["ids"],
            "fact_key": f"synergy/{g}/rule",
        }
        rows.append(natural_row(f"merged_v6/synergy/{g}/rule", f"{t['rule'].split('：')[0]}和别的效果叠在一起时，结算上要注意什么？", f"规则：{t['rule']}\n应用：按实际出牌顺序逐张结算，计数类效果在满足张数的那张牌结算完后触发。\n结论：先满足计数或先消耗掉一次性的保护，后面的牌才会受益。", m | {"answer_value": None}))
    return rows, items, {"groups": table}
