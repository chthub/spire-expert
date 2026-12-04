"""第二层全量确定性整回合题；原生实例、完整搜索、分组检查点与独立重放。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from fractions import Fraction
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.combo import turn_explain as explanation
from datagen.knowledge.combo import turn_support as support
from datagen.knowledge.combo import turns

Record = dict[str, Any]
VERSION = "v0.111.0"
MAX_NODES = 12_000
MAX_SECONDS = 4.0
VARIATIONS = 3
DEFAULT_OUTPUT = support.ROOT / "data/knowledge/v0/full_combo"
CHARACTER_NAMES = dict(
    zip(
        support.CHARACTERS,
        ("铁甲战士", "静默猎手", "故障机器人", "亡灵契约师", "储君"),
        strict=True,
    )
)
POWER_NAMES = {k: r["name"]["zhs"] for k, r in support.database("powers").items()}
CLEAN_PLAYER = frozenset({"STRENGTH", "VIGOR", "WEAK", "DOUBLE_DAMAGE"})
CLEAN_ENEMY = frozenset({"VULNERABLE", "CONQUEROR"})


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def hand_key(hand: list[str]) -> str:
    """不计顺序，基础身份归并升级，保留数量。"""
    return _json(
        sorted(Counter(support.canonical(k.split("+", 1)[0]) for k in hand).items())
    )


@lru_cache(maxsize=1)
def catalog() -> Record:
    report = json.loads(
        (
            support.ROOT / "data/knowledge/v0/preview_combo/turns_support.json"
        ).read_text()
    )
    if report["build_info"] != turns.ENGINE.build_info():
        raise ValueError("支持清单与当前引擎不一致")
    available = report["availability"]
    shapes: dict[str, list[bool]] = {}
    native: dict[str, Record] = {}
    for variant in report["variants"]:
        if variant["supported"]:
            shapes.setdefault(variant["card_id"], []).append(
                variant["upgraded_request"]
            )
            if not variant["upgraded_request"] or variant["card_id"] not in native:
                native[variant["card_id"]] = variant["native_card"]
    return {
        "availability": available,
        "shapes": shapes,
        "native": native,
        "rarities": dict(
            Counter(
                support.database()[k]["rarity"] for k in available["usable_card_ids"]
            )
        ),
    }


def _tokens(hand: list[str], variation: int) -> list[str]:
    return [
        k
        + (
            "+1"
            if (variation == 2 and True in catalog()["shapes"][k])
            or False not in catalog()["shapes"][k]
            else ""
        )
        for k in hand
    ]


def _card_signature(wire: Record) -> list[str]:
    return sorted(
        _json(support.preserved_card(c)) for c in explanation.cards(wire).values()
    )


def build_state(spec: Record, variation: int) -> tuple[Any, Record, Record]:
    """所有牌只由v0.111原生工厂生成；后续仅重排完整实例、补公开资源／状态。"""
    if len(spec["hand"]) != 5 or any(
        not support.allowed_for_character(c, spec["character"]) for c in spec["hand"]
    ):
        raise ValueError("初手须为5张且不能包含其他角色专属牌")
    hand = _tokens(spec["hand"], variation)
    draw = [] if "GRAND_FINALE" in spec["hand"] else ["WOUND"] * 16
    relics = ["BOUND_PHYLACTERY"] if spec["character"] == "Necrobinder" else []
    native, fixture = support.native_state(
        hand + draw, spec["character"], spec["seed"], relics
    )
    parameter = spec["parameters"][variation]
    state = support.reorder_native(
        native,
        hand,
        draw,
        energy=parameter["energy"],
        stars=parameter["stars"],
        enemy_hp=5000,
        enemy_block=parameter["enemy_block"],
        powers=parameter["player_powers"],
    )
    wire = turns.ENGINE.state_to_dict(state)
    original = _card_signature(wire)
    wire["player"]["hp"] = parameter["player_hp"]
    wire["player"]["max_hp"] = parameter["player_max_hp"]
    wire["encounter"][0]["powers"] = [
        {"name": k, "amount": v, "counter": 0}
        for k, v in parameter["enemy_powers"].items()
        if v
    ]
    if spec["character"] == "Defect" and parameter["frost_orbs"]:
        focus = parameter["player_powers"].get("FOCUS", 0)
        wire["player"]["orbs"] = [
            {"type": "Frost", "passive": 2 + focus, "evoke": 5 + focus}
            for _ in range(parameter["frost_orbs"])
        ]
        wire["player"]["orb_slots"] = 3
    result = turns.ENGINE.state_from_dict(wire)
    if _card_signature(turns.ENGINE.state_to_dict(result)) != original:
        raise ValueError("资源补写后完整原生牌字段改变")
    return result, fixture, turns._snapshot(result, bool(draw))


def _mechanism(card_id: str) -> str:
    row = support.database()[card_id]
    if catalog()["availability"]["roles"][card_id] == "inert":
        return "不可打占位"
    if row.get("x_cost"):
        return "X费"
    text = row["desc"]["zhs"]["base"]
    for word, label in (
        ("奥斯提", "奥斯提"),
        ("充能球", "充能球"),
        ("抽", "抽牌"),
        ("弃", "弃牌"),
        ("消耗", "消耗"),
        ("升级", "升级"),
        ("变化", "变化"),
        ("添加", "生成牌"),
        ("★", "星星"),
        ("中毒", "中毒"),
        ("灾厄", "灾厄"),
        ("格挡", "格挡"),
    ):
        if word in text:
            return label
    return "能力" if row["type"] == "Power" else "攻击与状态"


KNOWLEDGE_DEMON_CHOICES = frozenset(
    {"DISINTEGRATION", "MIND_ROT", "SLOTH", "WASTE_AWAY"}
)


def _full_card_face(card: Record) -> str:
    text = turns._card_face(card)
    if support.canonical(card["id"]) in KNOWLEDGE_DEMON_CHOICES:
        # core::knowledge_demon_curse_power只在MonsterCurseSelect的OnChosen施加状态。
        title, _, effect = text.partition("：")
        return (
            title
            + "：在知识恶魔的诅咒选择中选中此项后，"
            + effect.rstrip("。")
            + "；单纯持在手牌中不会施加该状态。"
        )
    return text


def _prefix(initial: Record) -> str:
    p = initial["player"]
    character = p["class"].title()
    text = f"这是战斗第{initial['turn']}回合，所有历史计数均从0开始。你是{CHARACTER_NAMES[character]}，本回合尚未出牌，有{p['energy']}点能量、{p['block']}点格挡，生命{p['hp']}/{p['max_hp']}，金币{p['gold']}，基础能量{p['max_energy']}。"
    labels = []
    for power in p.get("powers", []):
        if power["amount"]:
            labels.append(f"{POWER_NAMES.get(power['name'], '能力')}{power['amount']}")
    if labels:
        text += "当前" + "、".join(labels) + "。"
    if character == "Regent":
        text += f"当前星星{p.get('stars', 0)}。"
    if character == "Necrobinder":
        osty = p.get("osty", {})
        text += (
            f"奥斯提生命{osty.get('hp', 0)}/{osty.get('max_hp', 0)}、格挡{osty.get('block', 0)}。"
            if osty.get("alive")
            else "奥斯提不在场。"
        )
    if p.get("orbs"):
        names = {
            "Frost": "冰霜",
            "Dark": "黑暗",
            "Lightning": "闪电",
            "Plasma": "等离子",
        }
        text += (
            "已有充能球："
            + "、".join(
                f"{names[o['type']]}（被动{o['passive']}、激发{o['evoke']}）"
                for o in p["orbs"]
            )
            + "。"
        )
    if p.get("relics"):
        text += (
            "持有"
            + "、".join(turns.RELIC_NAMES[r["id"]] for r in p["relics"])
            + "，开局效果已计入。"
        )
    enemy = initial["encounter"][0]
    text += f"敌人为小啃兽，生命{enemy['hp']}/{enemy['max_hp']}、格挡{enemy['block']}。"
    intents = [
        T.project_intent_label(i["kind"])
        + (
            str(i.get("effective_amount", i.get("amount")))
            if i.get("amount") is not None
            else ""
        )
        for i in enemy.get("intents", [])
    ]
    if intents:
        text += "敌人当前公开意图：" + "、".join(intents) + "。"
    if enemy.get("powers"):
        text += (
            "敌人当前"
            + "、".join(
                f"{POWER_NAMES.get(v['name'], '能力')}{v['amount']}"
                for v in enemy["powers"]
                if v["amount"]
            )
            + "。"
        )
    text += "本回合攻击牌、技能牌、弃牌次数均为0，尚未施加灾厄，奥斯提尚未攻击，取回尚未打出，尚未命中过敌人。手牌：\n"
    text += "\n".join(_full_card_face(c) for c in initial["deck"]["hand"])
    draw = initial["deck"]["draw_pile"]
    if draw:
        if len({support.canonical(c["id"]) for c in draw}) == 1:
            text += f"\n抽牌堆全部已知：从上到下{len(draw)}张{turns._name(draw[0])}。"
        else:
            text += (
                "\n已知抽牌堆从上到下："
                + "、".join(turns._name(c) for c in draw)
                + "。"
            )
    else:
        text += "\n抽牌堆为空。"
    text += "弃牌堆和消耗牌堆均为空。牌组由上述手牌与抽牌堆组成。本题不使用药水，不结束回合。"
    return text


def _native_base_hits(step: Record) -> tuple[list[Record], Record]:
    wire = json.loads(json.dumps(step["before"]))
    signature = _card_signature(wire)
    wire["player"]["powers"] = [
        p for p in wire["player"]["powers"] if p["name"] not in CLEAN_PLAYER
    ]
    for enemy in wire["encounter"]:
        enemy["powers"] = [
            p for p in enemy.get("powers", []) if p["name"] not in CLEAN_ENEMY
        ]
    child = turns.ENGINE.state_from_dict(wire)
    if _card_signature(turns.ENGINE.state_to_dict(child)) != signature:
        raise ValueError("基础伤害反事实未保留完整实例字段")
    if step["action"] not in child.legal_actions():
        raise ValueError("基础伤害反事实改变合法性")
    turns.ENGINE.set_damage_trace(True)
    turns.ENGINE.take_damage_trace()
    try:
        verdict = child.apply_step(step["action"])
        hits = turns.ENGINE.take_damage_trace()
        dropped = turns.ENGINE.damage_trace_dropped()
    finally:
        turns.ENGINE.set_damage_trace(False)
    if dropped or verdict not in {"advanced", "combat_won", "pending_choice"}:
        raise ValueError("基础伤害反事实trace不完整")
    targets = {e["uid"] for e in wire["encounter"]}
    return [h for h in hits if h["target_uid"] in targets], {
        "removed_player_powers": sorted(CLEAN_PLAYER),
        "removed_enemy_powers": sorted(CLEAN_ENEMY),
        "hits": hits,
    }


def explain_trace(trace: list[Record]) -> tuple[str, list[Record]]:
    """优先沿用已验证牌面算式；其它牌以去修饰状态的原生重放验证基础值。"""
    try:
        return explanation.explain(trace)
    except (ValueError, KeyError, IndexError):
        pass
    texts: list[str] = []
    proofs: list[Record] = []
    for step in trace:
        before, after = step["before"], step["after"]
        actor = (
            before["deck"]["hand"][step["action"]["card_index"]]
            if step["action"]["action"] == "play"
            else None
        )
        cid = support.canonical(actor["id"]) if actor else ""
        if actor and cid not in {"MEMENTO_MORI", "UNRELENTING", "DEATHS_DOOR"}:
            try:
                step_text, step_proofs = explanation.explain([step])
            except (ValueError, KeyError, IndexError):
                pass
            else:
                texts.append(step_text)
                proofs.extend(step_proofs)
                continue
        targets = {e["uid"] for e in before["encounter"]}
        hits = [h for h in step["damage_trace"] if h["target_uid"] in targets]
        damage = sum(e["hp"] for e in before["encounter"]) - sum(
            e["hp"] for e in after["encounter"]
        )
        if sum(h["hp_loss"] for h in hits) != damage:
            raise ValueError("真实生命损失缺少完整hit证据")
        sentences = []
        proof: Record = {
            "damage": damage,
            "verified": True,
            "block": after["player"]["block"],
            "basis": "原生无外部修饰重放与逐hit校验",
        }
        if hits:
            bases, counterfactual = _native_base_hits(step)
            if len(bases) != len(hits):
                raise ValueError("基础伤害反事实改变攻击段数")
            proof["counterfactual"] = counterfactual
            formulas = []
            actor = (
                before["deck"]["hand"][step["action"]["card_index"]]
                if step["action"]["action"] == "play"
                else None
            )
            cid = support.canonical(actor["id"]) if actor else ""
            row = support.database().get(cid, {})
            p, ep = (
                turns._powers(before["player"]),
                turns._powers(before["encounter"][0]),
            )
            for hit, base in zip(hits, bases, strict=True):
                if hit["source"] != base["source"]:
                    raise ValueError("基础伤害反事实改变来源")
                amount = base["final_damage"]
                powered = (
                    row.get("type") == "Attack"
                    and hit["source"].startswith("card:")
                    and hit["dealer"] == "player"
                )
                strength = p.get("STRENGTH", 0) if powered else 0
                vigor = p.get("VIGOR", 0) if powered else 0
                basic_expression = str(amount)
                if cid == "PROTECTOR" and actor:
                    osty_max = before["player"].get("osty", {}).get("max_hp", 0)
                    if amount == actor["base_damage"] + osty_max:
                        basic_expression = (
                            f"{actor['base_damage']}＋奥斯提最大生命{osty_max}"
                        )
                terms = [basic_expression]
                if strength:
                    terms.append(f"力量{strength}")
                if vigor:
                    terms.append(f"活力{vigor}")
                factors: list[tuple[str, Fraction]] = []
                if powered and p.get("WEAK", 0):
                    factors.append(("0.75", Fraction(3, 4)))
                if powered and ep.get("VULNERABLE", 0):
                    factors.append(("1.5", Fraction(3, 2)))
                if powered and p.get("DOUBLE_DAMAGE", 0):
                    factors.append(("2", Fraction(2)))
                if cid == "SOVEREIGN_BLADE" and ep.get("CONQUEROR", 0):
                    factors.append(("征服者2", Fraction(2)))
                expression = "＋".join(terms)
                if len(terms) > 1:
                    expression = f"（{expression}）"
                calculated, expression = explanation.damage_math(
                    amount + strength + vigor, expression, factors
                )
                if calculated != hit["final_damage"]:
                    raise ValueError(
                        f"未建模的伤害修饰:{cid}:{amount}/{calculated}/{hit['final_damage']}"
                    )
                if hit["blocked"]:
                    expression += f"，敌人格挡抵消{hit['blocked']}，实际造成{hit['hp_loss']}点伤害"
                else:
                    expression += "点伤害"
                if hit["hp_loss"] + hit["blocked"] != hit["final_damage"]:
                    raise ValueError("出现未建模击杀截断或伤害下限")
                formulas.append(expression)
            if len(formulas) > 1 and len(set(formulas)) == 1:
                sentences.append(
                    f"本次基础伤害{bases[0]['final_damage']}，每击{formulas[0]}，共{len(hits)}击，实际伤害{hits[0]['hp_loss']}×{len(hits)}＝{damage}"
                )
            elif len(formulas) == 1:
                sentences.append(formulas[0])
            else:
                sentences.append(
                    "各段依次为" + "；".join(formulas) + f"，合计造成{damage}点伤害"
                )
        oldp, newp = before["player"], after["player"]
        delta = newp["block"] - oldp["block"]
        if delta:
            dexterity = turns._powers(oldp).get("DEXTERITY", 0)
            osty_max = oldp.get("osty", {}).get("max_hp", 0)
            if cid == "SACRIFICE" and osty_max and delta == osty_max * 3 + dexterity:
                formula = f"奥斯提最大生命{osty_max}×3" + (
                    f"＋敏捷{dexterity}" if dexterity else ""
                )
                sentences.append(f"获得格挡{formula}＝{delta}")
            else:
                sentences.append(
                    explanation._change("格挡", oldp["block"], newp["block"])
                )
        for key in (
            "STRENGTH",
            "DEXTERITY",
            "FOCUS",
            "ARSENAL",
            "ACCURACY",
            "SHROUD",
            "CORROSIVE_WAVE",
        ):
            a, b = turns._powers(oldp).get(key, 0), turns._powers(newp).get(key, 0)
            if a != b:
                sentences.append(
                    explanation._change(POWER_NAMES.get(key, "能力"), a, b)
                )
        for key in ("POISON", "DOOM", "VULNERABLE", "WEAK"):
            a, b = (
                turns._powers(before["encounter"][0]).get(key, 0),
                turns._powers(after["encounter"][0]).get(key, 0),
            )
            if a != b:
                sentences.append(
                    explanation._change("敌人" + POWER_NAMES.get(key, "能力"), a, b)
                )
        n = len(explanation.cards(before, "draw_pile")) - len(
            explanation.cards(after, "draw_pile")
        )
        if n > 0:
            sentences.append(f"抽{n}张牌")
        if not sentences:
            sentences.append("完成牌面效果")
        proof["sentences"] = sentences
        proofs.append(proof)
        texts.append(step["label"] + "：" + "；".join(sentences) + "。")
    return "".join(texts), proofs


def _solution_digest(solutions: list[Record]) -> str:
    return _digest(
        sorted(
            _json({k: s[k] for k in ("actions", "damage", "block")}) for s in solutions
        )
    )


def _constrain(search: Record, requested: bool) -> Record:
    if not requested:
        return search
    maximum = search["maximum_damage"]
    candidates = []
    for block in sorted({o["block"] for o in search["outcomes"] if o["block"] > 0}):
        feasible = [o for o in search["outcomes"] if o["block"] >= block]
        damage = max(o["damage"] for o in feasible)
        if 0 < damage < maximum:
            candidates.append((block, damage, feasible))
    if not candidates:
        raise ValueError("格挡条件未严格降低最大伤害")
    block, damage, feasible = candidates[len(candidates) // 2]
    optimal = [o for o in feasible if o["damage"] == damage]
    best = min(optimal, key=lambda o: (len(o["actions"]), o["sequence"]))
    return {
        **search,
        "minimum_block": block,
        "maximum_damage": damage,
        "best_damage_seen": damage,
        "optimal": best,
        "all_optimal_solutions": optimal,
        "optimal_solution_count": len(optimal),
        "feasible_stopping_positions": len(feasible),
    }


def _topic_cards(trace: list[Record], *, include_material: bool = True) -> list[str]:
    ids = set()
    for step in trace:
        action = step["action"]
        if action["action"] == "play":
            ids.add(
                support.canonical(
                    step["before"]["deck"]["hand"][action["card_index"]]["id"]
                )
            )
        else:
            for i in action.get("selection", []):
                ids.add(support.canonical(step["choice_before"]["cards"][i]["id"]))
        for pile in ("discard_pile", "exhaust_pile") if include_material else ():
            old, new = (
                explanation.cards(step["before"], pile),
                explanation.cards(step["after"], pile),
            )
            ids.update(support.canonical(new[k]["id"]) for k in new.keys() - old.keys())
    return sorted(ids)


def _make_variant(spec: Record, variation: int) -> tuple[Record, Record]:
    state, fixture, initial = build_state(spec, variation)
    known = bool(initial["deck"]["draw_pile"])
    search = turns.enumerate_turn(
        state, max_nodes=MAX_NODES, max_seconds=MAX_SECONDS, known_draw=known
    )
    if not search["global_complete"] or not search["optimal"]:
        raise ValueError("整树不完整:" + str(search["stop_reason"] or "20play保护"))
    unconstrained = search["maximum_damage"]
    search = _constrain(search, spec["constraint"])
    chosen = search["optimal"]
    if chosen["damage"] <= 0:
        raise ValueError("缺少有效正伤害比较")
    actual = turns.describe_actions(state, chosen["actions"], known_draw=known)
    calculation, proofs = explain_trace(actual["trace"])
    minimum = search["minimum_block"]
    prefix = _prefix(initial)
    target = (
        f"停止出牌时至少保有{minimum}点格挡，" if minimum else ""
    ) + "在结束回合前，最多能打掉敌人多少生命？"
    number_question = prefix + target + "只回答一个整数，不要解释或添加其他内容。"
    question = (
        prefix
        + target
        + (
            "给出一种最优出牌顺序、最终格挡和计算依据。"
            if spec["split"] == "train"
            else "只输出JSON，键为“总伤害”，值为整数。"
        )
    )
    answer = {"总伤害": actual["damage"]}
    if spec["split"] == "train":
        answer.update({"最优顺序": chosen["sequence"], "格挡": actual["block"]})
    text = (
        f"最大总伤害为{actual['damage']}点，最终格挡{actual['block']}点。最优顺序可以是"
        + "→".join(chosen["sequence"])
        + "。"
        + calculation
    )
    if minimum:
        text += f"最终格挡{actual['block']}≥{minimum}，满足条件。"
    system = turns.SYSTEM if spec["split"] == "train" else turns.EXAM_SYSTEM
    content = (
        text if spec["split"] == "train" else json.dumps(answer, ensure_ascii=False)
    )
    row: Record = {
        "id": f"combo_full_turns_{spec['split']}_{spec['group_id']:06d}_{variation}",
        "layer": 2,
        "split": "exam" if spec["split"] == "exam_candidates" else spec["split"],
        "question": question,
        "answer": answer,
        "answer_text": text,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
            {"role": "assistant", "content": content},
        ],
        "format_options": {
            "number": {"question": number_question, "answer": actual["damage"]}
        },
        "metadata": {
            "preview_only": False,
            "game_version": VERSION,
            "build_info": turns.ENGINE.build_info(),
            "character": spec["character"],
            "card_ids": _topic_cards(actual["trace"]),
            "coverage_card_ids": _topic_cards(actual["trace"], include_material=False),
            "hand_card_ids": [
                support.canonical(c["id"]) + ("+1" if c["upgraded"] else "")
                for c in initial["deck"]["hand"]
            ],
            "primary_card_id": spec["primary"],
            "mechanism_group": spec["mechanism"],
            "variation_group": spec["variation_group"],
            "numeric_parameters": {
                **spec["parameters"][variation],
                "minimum_block": minimum,
                "upgrade_variant": variation == 2,
            },
            "mechanics": turns._actual_mechanics(actual["trace"], minimum),
            "fixture": fixture,
            "split_seed": spec["seed"],
            "case_spec": spec,
            "variation_index": variation,
            "known_draw": known,
            "initial_state": initial,
            "native_card_fields_preserved": True,
            "minimum_block": minimum,
            "task": "constrained_maximum_damage" if minimum else "maximum_damage",
            "damage_definition": turns.DAMAGE_DEFINITION,
            "unconstrained_maximum_damage": unconstrained,
            "constraint_damage_cost": unconstrained - actual["damage"],
            "actions": chosen["actions"],
            "sequence": chosen["sequence"],
            "optimal_solution_count": search["optimal_solution_count"],
            "optimal_solutions_sha256": _solution_digest(
                search["all_optimal_solutions"]
            ),
            "calculation_proofs": proofs,
            "relic_ids": [],
            "fixture_relic_ids": fixture["relics"],
            "search": {
                k: v
                for k, v in search.items()
                if k not in {"optimal", "outcomes", "all_optimal_solutions"}
            },
            "engine_result": {"damage": actual["damage"], "block": actual["block"]},
            "hand_combination_key": hand_key(spec["hand"]),
        },
    }
    _refresh_question(row)
    evidence = {
        "all_optimal_solutions": search["all_optimal_solutions"],
        "engine_trace": actual["trace"],
        "final_state": actual["final_state"],
    }
    return row, evidence


def _refresh_question(row: Record) -> None:
    """只补公开前提与输出要求，不改任何局面、动作或标签。"""
    m = row["metadata"]
    minimum = m["minimum_block"]
    prefix = _prefix(m["initial_state"])
    target = (
        f"停止出牌时至少保有{minimum}点格挡，" if minimum else ""
    ) + "在结束回合前，最多能打掉敌人多少生命？"
    row["question"] = (
        prefix
        + target
        + (
            "给出一种最优出牌顺序、最终格挡和计算依据。"
            if row["split"] == "train"
            else "只输出JSON，键为“总伤害”，值为整数。"
        )
    )
    row["messages"][1]["content"] = row["question"]
    row["format_options"]["number"] = {
        "question": prefix + target + "只回答一个整数，不要解释或添加其他内容。",
        "answer": m["engine_result"]["damage"],
    }
    m["input_layout_version"] = 2


def refresh_questions(output_dir: Path) -> None:
    """更新已有完整检查点和三个JSONL的题面；不用重搜、无需修改标签。"""
    for path in sorted((output_dir / "turns_evidence").glob("*/*.json.gz")):
        result = _read_group(path)
        for row in result["rows"]:
            _refresh_question(row)
        _save_group(output_dir, result)
    for name in (
        "turns_train.jsonl",
        "turns_exam.jsonl",
        "turns_exam_candidates.jsonl",
    ):
        path = output_dir / name
        temporary = path.with_suffix(".tmp")
        with path.open() as source, temporary.open("w") as target:
            for line in source:
                row = json.loads(line)
                _refresh_question(row)
                target.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
        temporary.replace(path)
    stats_path = output_dir / "turns_stats.json"
    stats = json.loads(stats_path.read_text())
    stats["input_layout_version"] = 2
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")


def _display_names(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("（升级）", "+").replace("(升级)", "+")
    if isinstance(value, list):
        return [_display_names(v) for v in value]
    if isinstance(value, dict):
        return {k: _display_names(v) for k, v in value.items()}
    return value


def _physical_record(row: Record) -> Record:
    m = row["metadata"]
    keys = (
        "initial_state",
        "actions",
        "engine_result",
        "fixture",
        "split_seed",
        "case_spec",
        "numeric_parameters",
        "minimum_block",
        "unconstrained_maximum_damage",
        "constraint_damage_cost",
        "search",
        "optimal_solution_count",
        "optimal_solutions_sha256",
        "hand_card_ids",
        "hand_combination_key",
        "response_format",
        "canonical_question_hash",
    )
    return {
        "id": row["id"],
        "answer_numbers": {k: v for k, v in row["answer"].items() if type(v) is int},
        "metadata": {k: m[k] for k in keys if k in m},
    }


def _rewrite_frozen_row(row: Record, calculation: str, proofs: list[Record]) -> Record:
    """保留父分配的格式及结构式目标；只改同义展示名称和真实算式。"""
    before = _physical_record(row)
    rewritten = _display_names(row)
    m = rewritten["metadata"]
    damage, block = m["engine_result"]["damage"], m["engine_result"]["block"]
    text = (
        f"最大总伤害为{damage}点，最终格挡{block}点。最优顺序可以是"
        + "→".join(m["sequence"])
        + "。"
        + calculation
    )
    if m["minimum_block"]:
        text += f"最终格挡{block}≥{m['minimum_block']}，满足条件。"
    rewritten["answer_text"] = text
    m["calculation_proofs"] = proofs
    rewritten["messages"][0] = dict(row["messages"][0])
    rewritten["messages"][1]["content"] = rewritten["question"]
    style = m.get("response_format", "natural" if row["split"] == "train" else "json")
    if style == "natural":
        rewritten["messages"][2]["content"] = text
        if "response_answer" in row:
            rewritten["response_answer"] = text
    else:
        rewritten["messages"][2] = dict(row["messages"][2])
        if "response_answer" in row:
            rewritten["response_answer"] = row["response_answer"]
    if _physical_record(rewritten) != before:
        raise ValueError("文本返修改变了物理标签或父格式划分")
    return rewritten


def _refresh_frozen_group(path: Path) -> list[tuple[str, str, list[Record]]]:
    data = _read_group(path)
    updates = []
    for index, evidence in enumerate(data["evidence"]):
        evidence = _display_names(evidence)
        calculation, proofs = explain_trace(evidence["engine_trace"])
        original = data["rows"][index]
        data["rows"][index] = _rewrite_frozen_row(original, calculation, proofs)
        data["evidence"][index] = evidence
        updates.append((original["id"], calculation, proofs))
    # 这里只更新已存在的完整证据；未调用enumerate_turn或重建动作树。
    _save_group(path.parents[2], data)
    return updates


def refresh_frozen_texts(output_dir: Path, workers: int = 24) -> Record:
    if not 1 <= workers <= 32:
        raise ValueError("worker须为1—32")
    names = ("turns_train.jsonl", "turns_exam.jsonl", "turns_exam_candidates.jsonl")
    originals = {
        name: [
            json.loads(line) for line in (output_dir / name).read_text().splitlines()
        ]
        for name in names
        if (output_dir / name).exists()
    }
    before = {
        row["id"]: _physical_record(row) for rows in originals.values() for row in rows
    }
    formats = Counter(
        row["metadata"].get("response_format", "unformatted")
        for row in originals["turns_train.jsonl"]
    )
    structured = {
        row["id"]: (row.get("response_answer"), row["messages"][2])
        for rows in originals.values()
        for row in rows
        if row["metadata"].get("response_format") in {"number", "json"}
    }
    paths = sorted((output_dir / "turns_evidence").glob("*/*.json.gz"))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"), initializer=_worker_init
    ) as pool:
        groups = list(pool.map(_refresh_frozen_group, paths, chunksize=3))
    updates = {
        identity: (text, proofs) for group in groups for identity, text, proofs in group
    }
    changed_questions = changed_answers = 0
    rewritten = {}
    for name, rows in originals.items():
        rewritten[name] = []
        for original in rows:
            calculation, proofs = updates[original["id"]]
            row = _rewrite_frozen_row(original, calculation, proofs)
            changed_questions += row["question"] != original["question"]
            changed_answers += row["answer_text"] != original["answer_text"]
            if (
                row["id"] in structured
                and (row.get("response_answer"), row["messages"][2])
                != structured[row["id"]]
            ):
                raise ValueError("结构式格式的目标被改变")
            rewritten[name].append(row)
    after = {
        row["id"]: _physical_record(row) for rows in rewritten.values() for row in rows
    }
    if after != before:
        raise ValueError("全量物理标签核对失败")
    for name, rows in rewritten.items():
        path = output_dir / name
        temporary = path.with_suffix(".text-revision.tmp")
        temporary.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                for row in rows
            )
        )
        temporary.replace(path)
    report = {
        "rows": len(before),
        "changed_questions": changed_questions,
        "changed_answer_texts": changed_answers,
        "train_response_formats": dict(formats),
        "physical_labels_unchanged": True,
        "structured_targets_byte_identical": True,
        "enumerate_turn_calls": 0,
        "rounding": "乘区先合成，末端一次向下取整；未逐层取整",
        "physical_digest_before": _digest(before),
        "physical_digest_after": _digest(after),
    }
    (output_dir / "turns_text_revision_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    return report


def _worker_init() -> None:
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.setpriority(os.PRIO_PROCESS, 0, 19)


def _generate_group(spec: Record) -> Record:
    try:
        pairs = [_make_variant(spec, i) for i in range(VARIATIONS)]
        rows = [p[0] for p in pairs]
        if (
            len(
                {
                    (
                        r["metadata"]["engine_result"]["damage"],
                        r["metadata"]["engine_result"]["block"],
                    )
                    for r in rows
                }
            )
            < 2
        ):
            raise ValueError("数值变化未改变最优伤害或最终格挡")
        return {
            "ok": True,
            "spec": spec,
            "rows": rows,
            "evidence": [p[1] for p in pairs],
        }
    except (
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
    ) as exc:
        return {
            "ok": False,
            "spec": spec,
            "reason": type(exc).__name__ + ":" + str(exc),
        }


def replay_record(row: Record) -> Record:
    """从原生工厂重新建局，重新完整枚举；不信任缓存标签、缓存动作或预览值。"""
    m = row["metadata"]
    expected = m["engine_result"]["damage"]
    try:
        state, _, initial = build_state(m["case_spec"], m["variation_index"])
        hand = [
            support.canonical(c["id"]) + ("+1" if c["upgraded"] else "")
            for c in initial["deck"]["hand"]
        ]
        if hand != m["hand_card_ids"]:
            raise ValueError("重建初始手牌不同")
        result = turns.enumerate_turn(
            state,
            max_nodes=MAX_NODES,
            max_seconds=max(10.0, MAX_SECONDS),
            known_draw=m["known_draw"],
            minimum_block=m["minimum_block"],
        )
        if not result["global_complete"]:
            return {
                "ok": False,
                "expected": expected,
                "actual": None,
                "reason": "重放整树不完整:" + str(result["stop_reason"]),
            }
        actual = result["maximum_damage"]
        ok = (
            actual == expected
            and result["optimal_solution_count"] == m["optimal_solution_count"]
            and _solution_digest(result["all_optimal_solutions"])
            == m["optimal_solutions_sha256"]
        )
        if not ok:
            return {
                "ok": False,
                "expected": expected,
                "actual": actual,
                "reason": "最优数值、全部最优路径或数量不同",
            }
        path = turns.describe_actions(state, m["actions"], known_draw=m["known_draw"])
        if path["damage"] != expected or path["block"] != m["engine_result"]["block"]:
            raise ValueError("所示顺序的原生重放不同")
        return {"ok": True, "expected": expected, "actual": actual}
    except (
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
    ) as exc:
        return {"ok": False, "expected": expected, "actual": None, "reason": str(exc)}


def _targets(slots: int) -> dict[str, int]:
    counts = catalog()["rarities"]
    total = sum(counts.values())
    target = {r: slots * n // total for r, n in counts.items()}
    missing = slots - sum(target.values())
    for r in sorted(counts, key=lambda k: (-(slots * counts[k] % total), k))[:missing]:
        target[r] += 1
    return target


def _preview_hands() -> set[str]:
    values = set()
    for split in ("train", "exam"):
        path = support.ROOT / f"data/knowledge/v0/preview_combo/turns_{split}.jsonl"
        for line in path.read_text().splitlines():
            values.add(hand_key(json.loads(line)["metadata"]["hand_card_ids"]))
    return values


class _Planner:
    def __init__(
        self, split: str, count: int, forbidden: set[str], start_id: int
    ) -> None:
        self.split, self.count, self.start_id = split, count, start_id
        self.quota = count // len(support.CHARACTERS) // VARIATIONS
        self.accepted: Counter[str] = Counter()
        self.inflight: Counter[str] = Counter()
        self.reserved: Counter[str] = Counter()
        self.coverage: Counter[str] = Counter()
        self.accepted_slots: Counter[str] = Counter()
        self.target = _targets(count // VARIATIONS * 5)
        self.forbidden = forbidden
        self.attempts: Counter[str] = Counter()
        self.rejections: Counter[str] = Counter()
        self.rejected_cards: dict[str, Counter[str]] = {}
        self.eligible = {
            ch: [
                k
                for k in catalog()["availability"]["usable_card_ids"]
                if support.allowed_for_character(k, ch)
            ]
            for ch in support.CHARACTERS
        }
        self.index = start_id
        self.rng = random.Random(411071 if split == "train" else 791013)

    def _pick(self, pool: list[str]) -> str:
        if not pool:
            raise ValueError("候选池为空")
        by_rarity: dict[str, list[str]] = {}
        for cid in pool:
            by_rarity.setdefault(support.database()[cid]["rarity"], []).append(cid)
        remaining = {r: max(0, self.target[r] - self.reserved[r]) for r in by_rarity}
        positive = [r for r in by_rarity if remaining[r]]
        rarity = (
            self.rng.choices(positive, weights=[remaining[r] for r in positive], k=1)[0]
            if positive
            else min(by_rarity, key=lambda r: self.reserved[r] - self.target[r])
        )
        candidates = by_rarity[rarity]
        weights = [1 / (1 + self.coverage[c]) for c in candidates]
        return self.rng.choices(candidates, weights=weights, k=1)[0]

    def propose(self) -> Record | None:
        roles = [
            ch
            for ch in support.CHARACTERS
            if self.accepted[ch] + self.inflight[ch] < self.quota
        ]
        if not roles:
            return None
        ch = min(
            roles,
            key=lambda c: (self.accepted[c] + self.inflight[c], self.rng.random()),
        )
        pool = self.eligible[ch]
        missing = (
            [c for c in pool if self.coverage[c] < 3 and self.attempts[c] < 30]
            if self.split == "train" and self.count >= 1605
            else []
        )
        primary = (
            min(missing, key=lambda c: (self.attempts[c], self.rng.random()))
            if missing
            else self._pick(pool)
        )
        self.attempts[primary] += 1
        hand = [primary]
        self.reserved[support.database()[primary]["rarity"]] += 1
        native = catalog()["native"]
        attacks = [
            c
            for c in pool
            if support.database()[c]["type"] == "Attack"
            and native[c]["base_damage"] > 0
            and 0 <= native[c]["cost_override"] <= 2
            and c not in {"CLASH", "GRAND_FINALE"}
        ]
        constrained = (self.index % 7 == 0) and primary not in {"CLASH", "GRAND_FINALE"}
        for slot in range(1, 5):
            candidates = [c for c in pool if c not in hand]
            if primary == "CLASH":
                candidates = [
                    c for c in candidates if support.database()[c]["type"] == "Attack"
                ]
            elif primary == "GRAND_FINALE":
                candidates = [
                    c
                    for c in candidates
                    if not support.card_policy(c).get("requires_known_draw", False)
                ]
            if slot == 1:
                candidates = [c for c in attacks if c not in hand]
            elif slot == 2 and constrained:
                candidates = [
                    c
                    for c in candidates
                    if native[c]["base_block"] > 0 and native[c]["cost_override"] > 0
                ]
            cid = self._pick(candidates)
            hand.append(cid)
            self.reserved[support.database()[cid]["rarity"]] += 1
        key = hand_key(hand)
        if key in self.forbidden:
            self.release_hand(hand)
            return self.propose()
        self.forbidden.add(key)
        self.index += 1
        energy = max(3, max(max(0, int(support.database()[c]["cost"])) for c in hand))
        parameters = []
        for v in range(VARIATIONS):
            pp = {"STRENGTH": 2 * v, "DEXTERITY": v}
            if ch == "Defect":
                pp["FOCUS"] = v
            parameters.append(
                {
                    "energy": energy,
                    "stars": max(
                        3,
                        max(
                            int(support.database()[c].get("star_cost") or 0)
                            for c in hand
                        ),
                    )
                    + 2 * v
                    if ch == "Regent"
                    else 0,
                    "enemy_block": self.index % 4,
                    "player_powers": pp,
                    "enemy_powers": {},
                    "player_hp": 55 - 5 * v,
                    "player_max_hp": 80,
                    "frost_orbs": 1 if ch == "Defect" else 0,
                }
            )
        self.inflight[ch] += 1
        return {
            "split": self.split,
            "group_id": self.index,
            "character": ch,
            "hand": hand,
            "primary": primary,
            "mechanism": _mechanism(primary),
            "variation_group": f"full_turns_{self.split}_{_digest(key)[:18]}",
            "seed": 1_900_000 + self.index,
            "parameters": parameters,
            "constraint": constrained,
        }

    def release_hand(self, hand: list[str]) -> None:
        self.reserved.subtract(Counter(support.database()[c]["rarity"] for c in hand))

    def finish(self, result: Record) -> None:
        spec = result["spec"]
        self.inflight[spec["character"]] -= 1
        if result["ok"]:
            self.accepted[spec["character"]] += 1
            for row in result["rows"]:
                self.accepted_slots.update(
                    support.database()[support.canonical(c.split("+", 1)[0])]["rarity"]
                    for c in row["metadata"]["hand_card_ids"]
                )
                self.coverage.update(
                    {
                        support.canonical(c.split("+", 1)[0])
                        for c in row["metadata"]["hand_card_ids"]
                    }
                    | set(row["metadata"].get("coverage_card_ids", []))
                )
        else:
            self.release_hand(spec["hand"])
            self.rejections[result["reason"]] += 1
            self.rejected_cards.setdefault(spec["primary"], Counter())[
                result["reason"]
            ] += 1


def _save_group(output_dir: Path, result: Record) -> Path:
    spec = result["spec"]
    relative = (
        Path("turns_evidence") / spec["split"] / f"{spec['group_id']:06d}.json.gz"
    )
    path = output_dir / relative
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    (output_dir / "turns_evidence").chmod(0o700)
    path.parent.chmod(0o700)
    for i, row in enumerate(result["rows"]):
        ref = {"path": str(relative), "variation_index": i}
        row["metadata"].update(
            {
                "all_optimal_solutions_ref": ref,
                "engine_trace_ref": ref,
                "final_state_ref": ref,
            }
        )
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(",", ":"))
    temp.chmod(0o600)
    temp.replace(path)
    return path


def _read_group(path: Path) -> Record:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _checkpoint_stats(
    output_dir: Path, planners: list[_Planner], started: float
) -> None:
    value = {
        "elapsed_seconds": time.monotonic() - started,
        "accepted_groups": {p.split: dict(p.accepted) for p in planners},
        "rejected_groups": {p.split: sum(p.rejections.values()) for p in planners},
        "coverage_ge3": sum(n >= 3 for n in planners[0].coverage.values()),
        "initial_hand_slots": {p.split: dict(p.accepted_slots) for p in planners},
        "target_initial_hand_slots": {
            p.split: {r: 3 * n for r, n in p.target.items()} for p in planners
        },
        "hand_split_disjoint": True,
        "complete": False,
    }
    (output_dir / "turns_progress.json").write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    )
    if time.monotonic() - started > 1800:
        (output_dir / "FULL_TURNS_HANDOFF.md").write_text(
            "# 第二层全量生成检查点\n\n"
            + f"已运行{value['elapsed_seconds']:.0f}秒。原生v0.111，最多32个nice19单线程worker，无GPU/LLM。\n\n"
            + "当前计数见`turns_progress.json`；每个完整三变体组保存于`turns_evidence/`，重跑同一generate命令可恢复。\n"
        )


def generate(
    output_dir: Path, workers: int = 32, train_count: int = 6000, exam_count: int = 300
) -> Record:
    if (
        not 1 <= workers <= 32
        or train_count <= 0
        or exam_count <= 0
        or train_count % 15
        or exam_count % 15
    ):
        raise ValueError(
            "worker为1—32；两集合题数须为15的正倍数，以保证五角色等量且每组3变体"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    forbidden = _preview_hands()
    for path in output_dir.glob("*.jsonl"):
        if path.name.startswith("turns_"):
            continue
        if "train" in path.name or "exam" in path.name:
            with path.open() as stream:
                for line in stream:
                    other = (
                        json.loads(line).get("metadata", {}).get("hand_card_ids", [])
                    )
                    if other:
                        forbidden.add(hand_key(other))
    planners = [
        _Planner("train", train_count, forbidden, 0),
        _Planner("exam", exam_count, forbidden, 1_000_000),
    ]
    paths: dict[str, list[Path]] = {"train": [], "exam": []}
    # 检查点只接受同配置、已完整生成的三变体组；不把失败或部分结果算作样本。
    for planner in planners:
        directory = output_dir / "turns_evidence" / planner.split
        for path in sorted(directory.glob("*.json.gz")):
            result = _read_group(path)
            spec = result["spec"]
            if planner.accepted[spec["character"]] >= planner.quota:
                continue
            key = hand_key(spec["hand"])
            if key in forbidden:
                raise ValueError("恢复检查点时发现跨集合或预览手牌重叠")
            forbidden.add(key)
            planner.index = max(planner.index, spec["group_id"])
            planner.reserved.update(
                Counter(support.database()[c]["rarity"] for c in spec["hand"])
            )
            planner.inflight[spec["character"]] += 1
            planner.finish(result)
            paths[planner.split].append(path)
    for planner in planners:
        _run_planner(
            planner, output_dir, workers, paths[planner.split], planners, started
        )
    reserve = _Planner(
        "exam_candidates", max(15, exam_count // 2 // 15 * 15), forbidden, 2_000_000
    )
    reserve_paths: list[Path] = []
    for path in sorted(
        (output_dir / "turns_evidence" / "exam_candidates").glob("*.json.gz")
    ):
        result = _read_group(path)
        spec = result["spec"]
        if reserve.accepted[spec["character"]] >= reserve.quota:
            continue
        key = hand_key(spec["hand"])
        if key in forbidden:
            raise ValueError("额外闭卷检查点与正式集碰撞")
        forbidden.add(key)
        reserve.index = max(reserve.index, spec["group_id"])
        reserve.reserved.update(
            Counter(support.database()[c]["rarity"] for c in spec["hand"])
        )
        reserve.inflight[spec["character"]] += 1
        reserve.finish(result)
        reserve_paths.append(path)
    _run_planner(
        reserve, output_dir, workers, reserve_paths, [planners[0], reserve], started
    )
    with (output_dir / "turns_exam_candidates.jsonl").open("w") as stream:
        for path in sorted(reserve_paths):
            for row in _read_group(path)["rows"]:
                stream.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
    stats: Record = _finalize(
        output_dir, planners, paths, workers, train_count, exam_count, started
    )
    stats["extra_exam_candidates"] = len(reserve_paths) * 3
    stats["elapsed_seconds"] = time.monotonic() - started
    progress = json.loads((output_dir / "turns_progress.json").read_text())
    progress["complete"] = stats["complete"]
    (output_dir / "turns_progress.json").write_text(
        json.dumps(progress, ensure_ascii=False, indent=2) + "\n"
    )
    (output_dir / "turns_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    return stats


def _run_planner(
    planner: _Planner,
    output_dir: Path,
    workers: int,
    paths: list[Path],
    planners: list[_Planner],
    started: float,
) -> None:
    progress_at = 0.0
    with (
        (output_dir / "turns_rejections.jsonl").open("a") as rejected,
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=_worker_init,
        ) as pool,
    ):
        futures: dict[Any, Record] = {}
        while sum(planner.accepted.values()) < planner.count // VARIATIONS or futures:
            while len(futures) < workers * 2:
                spec = planner.propose()
                if spec is None:
                    break
                futures[pool.submit(_generate_group, spec)] = spec
            if not futures:
                raise RuntimeError("未达目标且没有可调度工作")
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                futures.pop(future)
                result = future.result()
                planner.finish(result)
                if result["ok"]:
                    paths.append(_save_group(output_dir, result))
                else:
                    rejected.write(json.dumps(result, ensure_ascii=False) + "\n")
                    rejected.flush()
            if time.monotonic() - progress_at > 20:
                _checkpoint_stats(output_dir, planners, started)
                progress_at = time.monotonic()
                print(
                    _json(
                        {
                            "split": planner.split,
                            "accepted": sum(planner.accepted.values()) * 3,
                            "target": planner.count,
                            "rejected": sum(planner.rejections.values()),
                            "coverage_ge3": sum(
                                n >= 3 for n in planners[0].coverage.values()
                            ),
                        }
                    ),
                    flush=True,
                )
            if sum(planner.rejections.values()) > max(2000, planner.count * 8):
                _checkpoint_stats(output_dir, planners, started)
                raise RuntimeError("拒绝数量过多，已保留完整检查点和原因")


def _finalize(
    output_dir: Path,
    planners: list[_Planner],
    paths: dict[str, list[Path]],
    workers: int,
    train_count: int,
    exam_count: int,
    started: float,
) -> Record:
    stats: Record = {
        "preview_only": False,
        "game_version": VERSION,
        "workers": workers,
        "threads_per_worker": 1,
        "nice": 19,
        "train": 0,
        "exam": 0,
        "global_complete": 0,
        "nodes": 0,
        "optimal_solution_count": 0,
        "characters": {},
        "rarities": {},
        "available_card_ids": catalog()["availability"]["usable_card_ids"],
        "availability": catalog()["availability"],
        "coverage_minimum": 3,
        "rarity_target_identity_counts": catalog()["rarities"],
        "hand_split_disjoint": True,
        "preview_hand_overlap": 0,
        "all_optimal_solutions_storage": "turns_evidence/{split}/{group_id}.json.gz",
        "card_ids_definition": "真实最优路径出牌、选择或消耗／弃牌材料身份",
        "hand_card_ids_definition": "真实初手5槽原顺序，保留升级；去升级并按数量归并后用于跨集合去重",
        "elapsed_seconds": time.monotonic() - started,
    }
    for planner in planners:
        rarity: Counter[str] = Counter()
        chars: Counter[str] = Counter()
        mechanisms: Counter[str] = Counter()
        constrained = 0
        with (output_dir / f"turns_{planner.split}.jsonl").open("w") as stream:
            for path in sorted(paths[planner.split]):
                result = _read_group(path)
                for row in result["rows"]:
                    _refresh_question(row)
                    m = row["metadata"]
                    stream.write(
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                    stats[planner.split] += 1
                    stats["global_complete"] += int(m["search"]["global_complete"])
                    stats["nodes"] += m["search"]["nodes"]
                    stats["optimal_solution_count"] += m["optimal_solution_count"]
                    chars[m["character"]] += 1
                    mechanisms[m["mechanism_group"]] += 1
                    constrained += int(m["minimum_block"] > 0)
                    rarity.update(
                        support.database()[support.canonical(c.split("+", 1)[0])][
                            "rarity"
                        ]
                        for c in m["hand_card_ids"]
                    )
        stats["characters"][planner.split] = dict(chars)
        stats["rarities"][planner.split] = {
            "actual_slots": dict(rarity),
            "target_slots": {r: n * 3 for r, n in planner.target.items()},
            "slots": sum(rarity.values()),
            "target_slots_definition": "以3题变体组量化的整数初手槽配额",
            "identity_proportional_expected_slots": {
                r: sum(rarity.values()) * n / 535
                for r, n in catalog()["rarities"].items()
            },
            "deviation_from_identity_proportions": {
                r: rarity[r] - sum(rarity.values()) * n / 535
                for r, n in catalog()["rarities"].items()
            },
            "max_abs_deviation_from_identity_proportions": max(
                abs(rarity[r] - sum(rarity.values()) * n / 535)
                for r, n in catalog()["rarities"].items()
            ),
            "maximum_absolute_slot_deviation": max(
                abs(rarity[r] - 3 * planner.target[r]) for r in planner.target
            ),
        }
        stats.setdefault("mechanism_groups", {})[planner.split] = dict(mechanisms)
        stats.setdefault("constrained_questions", {})[planner.split] = constrained
        stats.setdefault("rejections", {})[planner.split] = dict(planner.rejections)
    train = planners[0]
    stats["train_card_appearances"] = {
        c: train.coverage[c] for c in catalog()["availability"]["usable_card_ids"]
    }
    stats["coverage_below_3"] = {
        c: {
            "appearances": train.coverage[c],
            "directed_attempts": train.attempts[c],
            "reasons": dict(train.rejected_cards.get(c, {})),
        }
        for c in catalog()["availability"]["usable_card_ids"]
        if train.coverage[c] < 3
    }
    stats["coverage_shortfalls"] = [
        {
            "card_id": c,
            "count": train.coverage[c],
            "reason": (
                "; ".join(
                    f"{k}（{n}组）"
                    for k, n in sorted(
                        train.rejected_cards.get(c, Counter()).items(),
                        key=lambda p: -p[1],
                    )[:5]
                )
                or (
                    "小规模验收未启用535身份定向覆盖"
                    if train_count < 1605
                    else "未在已接受完整三变体组中达到3题"
                )
            ),
        }
        for c in stats["coverage_below_3"]
    ]
    stats["covered_ge3"] = len(catalog()["availability"]["usable_card_ids"]) - len(
        stats["coverage_below_3"]
    )
    stats["complete"] = stats["global_complete"] == train_count + exam_count
    (output_dir / "turns_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    _checkpoint_stats(output_dir, planners, started)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--train-count", type=int, default=6000)
    parser.add_argument("--exam-count", type=int, default=300)
    parser.add_argument("--refresh-frozen-texts", action="store_true")
    args = parser.parse_args()
    if args.refresh_frozen_texts:
        print(_json(refresh_frozen_texts(args.output_dir, args.workers)), flush=True)
        raise SystemExit(0)
    summary = generate(args.output_dir, args.workers, args.train_count, args.exam_count)
    print(
        _json(
            {
                k: summary[k]
                for k in (
                    "train",
                    "exam",
                    "global_complete",
                    "covered_ge3",
                    "coverage_below_3",
                    "rarities",
                    "elapsed_seconds",
                )
            }
        ),
        flush=True,
    )
