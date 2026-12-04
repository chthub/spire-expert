"""仅为入选题的实际执行补中文算式；每条伤害/格挡算式都与原生trace核对。"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any

from datagen.knowledge.combo import turn_support as support

Record = dict[str, Any]


def powers(owner: Record) -> dict[str, int]:
    return {p["name"]: p["amount"] for p in owner.get("powers", [])}


def cards(wire: Record, pile: str | None = None) -> dict[int, Record]:
    return {
        c["stable_idx"]: c
        for name, rows in wire["deck"].items()
        if (pile is None or pile == name) and isinstance(rows, list)
        for c in rows
        if isinstance(c, dict)
    }


def _change(title: str, old: int, new: int) -> str:
    if not old:
        return f"{title}变为{new}"
    delta = new - old
    return f"{title}{old}{'＋' if delta >= 0 else '−'}{abs(delta)}＝{new}"


def damage_math(
    raw: int, expression: str, factors: list[tuple[str, Fraction]]
) -> tuple[int, str]:
    """与core::hooks::modify_damage一致：合成乘区，末端一次floor，再归零。"""
    product = Fraction(raw)
    if (
        factors
        and ("＋" in expression or "−" in expression)
        and not (expression.startswith("（") and expression.endswith("）"))
    ):
        expression = f"（{expression}）"
    for label, factor in factors:
        product *= factor
        expression += "×" + label
    floored = product.numerator // product.denominator
    value = max(0, floored)
    if product.denominator != 1:
        # 此处的乘区为3/4、3/2和整数，有限十进制可精确展示，避免错误等式13.5＝13。
        with localcontext() as context:
            context.prec = 64
            exact = (
                format(Decimal(product.numerator) / Decimal(product.denominator), "f")
                .rstrip("0")
                .rstrip(".")
            )
        expression += f"＝{exact}，最后统一向下取整为{floored}"
    elif expression != str(floored):
        expression += f"＝{floored}"
    if floored < 0:
        expression += "，伤害下限为0"
    return value, expression


def explain(trace: list[Record]) -> tuple[str, list[Record]]:
    texts: list[str] = []
    proofs: list[Record] = []
    discarded = 0
    for step in trace:
        before, after, action = step["before"], step["after"], step["action"]
        old, new = before["player"], after["player"]
        p, q = powers(old), powers(new)
        enemy = before["encounter"][0]
        ep, eq = powers(enemy), powers(after["encounter"][0])
        damage = sum(e["hp"] for e in before["encounter"]) - sum(
            e["hp"] for e in after["encounter"]
        )
        gained = new["block"] - old["block"]
        old_hand, new_hand = cards(before, "hand"), cards(after, "hand")
        removed_draw = len(
            cards(before, "draw_pile").keys() - cards(after, "draw_pile").keys()
        )
        added_exhaust = len(
            cards(after, "exhaust_pile").keys() - cards(before, "exhaust_pile").keys()
        )
        hits = [
            h
            for h in step["damage_trace"]
            if h["target_uid"] in {e["uid"] for e in before["encounter"]}
        ]
        if any(h["final_damage"] != h["blocked"] + h["hp_loss"] for h in hits):
            raise ValueError("入选题出现伤害截断或无法分解的原生hit")
        if sum(h["hp_loss"] for h in hits) != damage:
            raise ValueError("入选题伤害没有完整逐hit证据")
        label = step["label"]
        sentences: list[str] = []
        expected_damage: int | None = None
        expected_block: int | None = None
        if action["action"] == "choose":
            n = len(old_hand.keys() - new_hand.keys())
            if n and len(cards(after, "discard_pile")) > len(
                cards(before, "discard_pile")
            ):
                discarded += n
                sentences.append(f"{label}，本回合累计丢弃{discarded}张牌")
                if "TOUGH_BANDAGES" in {r["id"] for r in old["relics"]}:
                    expected_block = n * 3
                    sentences.append(f"结实绷带提供{n}×3＝{expected_block}点格挡")
            else:
                sentences.append(label)
            born = cards(after).keys() - cards(before).keys()
            if born:
                sentences.append(
                    "所选牌变化后生成"
                    + "、".join(
                        support.database()
                        .get(support.canonical(cards(after)[k]["id"]), {})
                        .get("name", {})
                        .get("zhs", "衍生牌")
                        for k in born
                    )
                )
                strength_gain = q.get("STRENGTH", 0) - p.get("STRENGTH", 0)
                if p.get("ARSENAL", 0) and strength_gain == p["ARSENAL"] * len(born):
                    sentences.append(
                        f"武器库因生成{len(born)}张牌给予{strength_gain}点力量，"
                        + _change("力量", p.get("STRENGTH", 0), q.get("STRENGTH", 0))
                    )
                if any(r["id"] == "REGALITE" for r in old["relics"]) and gained == 4:
                    expected_block = 4
                    sentences.append("君王矿石首次生成牌，获得4点格挡")
        else:
            card = before["deck"]["hand"][action["card_index"]]
            cid, upgraded = support.canonical(card["id"]), card["upgraded"]
            row = support.database().get(cid, {})
            relics = {r["id"] for r in old["relics"]}
            block_extras = 0
            if p.get("RAGE", 0) and row.get("type") == "Attack" and gained:
                block_extras += p["RAGE"]
                sentences.append(f"狂怒因打出攻击牌给予{p['RAGE']}点格挡")
            if (
                "ORNAMENTAL_FAN" in relics
                and row.get("type") == "Attack"
                and (old.get("cards_played_this_turn", [0])[0] + 1) % 3 == 0
            ):
                block_extras += 4
                sentences.append("精致折扇因本回合第三张攻击牌给予4点格挡")
            born_now = cards(after).keys() - cards(before).keys()
            if "REGALITE" in relics and born_now:
                old_counter = next(
                    r.get("counter", 0) for r in old["relics"] if r["id"] == "REGALITE"
                )
                new_counter = next(
                    r.get("counter", 0) for r in new["relics"] if r["id"] == "REGALITE"
                )
                if old_counter != new_counter and gained >= 4:
                    block_extras += 4
                    sentences.append("君王矿石因本回合首次生成牌给予4点格挡")
            if cid == "SCOURGE" and p.get("SHROUD", 0):
                block_extras += p["SHROUD"]
                sentences.append(
                    f"给予一次灾厄，厄运之衣提供{p['SHROUD']}×1＝{p['SHROUD']}点格挡"
                )
            if cid == "STORM_OF_STEEL":
                n = len(old_hand) - 1
                discarded += n
                sentences.append(f"钢铁风暴丢弃剩余{n}张手牌，并生成{n}张小刀")
                if "TOUGH_BANDAGES" in relics:
                    block_extras += n * 3
                    sentences.append(f"结实绷带给予{n}×3＝{n * 3}点格挡")
            strength = p.get("STRENGTH", 0)
            base = card["base_damage"]
            base_expression = str(base)
            pet_attack = cid in {
                "UNLEASH",
                "BONE_SHARDS",
                "FLATTEN",
                "FETCH",
                "SIC_EM",
                "SQUEEZE",
            }
            if cid == "BODY_SLAM":
                base = old["block"]
                base_expression = f"当前格挡{base}"
            elif cid == "MEMENTO_MORI":
                extra = 5 if upgraded else 4
                base = card["base_damage"] + extra * discarded
                base_expression = str(card["base_damage"]) + (
                    f"＋{extra}×累计弃牌{discarded}" if discarded else ""
                )
            elif cid == "CLAW":
                bonus = sum(
                    3
                    if t["before"]["deck"]["hand"][t["action"]["card_index"]][
                        "upgraded"
                    ]
                    else 2
                    for t in trace[: len(proofs)]
                    if t["action"]["action"] == "play"
                    and support.canonical(
                        t["before"]["deck"]["hand"][t["action"]["card_index"]]["id"]
                    )
                    == "CLAW"
                )
                if bonus:
                    base_expression = f"{base - bonus}＋此前爪击强化{bonus}"
            elif cid == "TIMES_UP":
                base = ep.get("DOOM", 0)
                base_expression = f"当前灾厄{base}"
            elif cid == "UNLEASH":
                hp = old.get("osty", {}).get("hp", 0)
                value = 9 if upgraded else 6
                base = value + hp
                base_expression = str(value) + (f"＋奥斯提现有生命{hp}" if hp else "")
            elif cid == "BONE_SHARDS":
                base = 12 if upgraded else 9
                base_expression = "9＋升级3" if upgraded else "9"
            elif cid == "SHIV":
                base += p.get("ACCURACY", 0)
                base_expression = str(card["base_damage"]) + (
                    f"＋精准{p['ACCURACY']}" if p.get("ACCURACY", 0) else ""
                )
            if pet_attack:
                strength = old.get("osty", {}).get("strength", 0)
            vigor = p.get("VIGOR", 0) if not pet_attack else 0
            additive = strength + vigor
            raw = base + additive
            terms = [base_expression]
            if strength:
                terms.append(f"力量{strength}")
            if vigor:
                terms.append(f"活力{vigor}")
            expression = "＋".join(terms)
            if len(terms) > 1:
                expression = f"（{expression}）"
            factors: list[tuple[str, Fraction]] = []
            if p.get("WEAK", 0) > 0 and not pet_attack:
                factors.append(("0.75", Fraction(3, 4)))
            if ep.get("VULNERABLE", 0) > 0:
                factors.append(("1.5", Fraction(3, 2)))
            if cid == "SOVEREIGN_BLADE" and ep.get("CONQUEROR", 0):
                factors.append(("征服者2", Fraction(2)))
            each, per_hit = damage_math(raw, expression, factors)
            if cid == "FIEND_FIRE":
                n = len(old_hand) - 1
                ashes = 3 * added_exhaust if "CHARONS_ASHES" in relics else 0
                expected_damage = each * n + ashes
                sentences.append(
                    f"{label}消耗另外{n}张手牌，"
                    + (
                        f"攻击{n}次，每次{per_hit}点伤害，共{each}×{n}＝{each * n}点伤害"
                        if n != 1
                        else f"{per_hit}点伤害"
                    )
                )
                if ashes:
                    sentences.append(
                        f"连同恶魔之焰自身共消耗{added_exhaust}张牌，卡戎之灰再造成3×{added_exhaust}＝{ashes}点伤害"
                    )
                if sum(h["final_damage"] for h in hits) != expected_damage:
                    raise ValueError("恶魔之焰／卡戎之灰算式与真实hit不一致")
            elif cid == "OUTBREAK":
                amount = 12 if upgraded else 9
                skull = int("SNECKO_SKULL" in relics)
                total = ep.get("POISON", 0) + amount + skull
                expected_damage = total
                poison_terms = (
                    ([f"原有中毒{ep['POISON']}"] if ep.get("POISON", 0) else [])
                    + [f"毒性爆发{amount}"]
                    + ([f"异蛇头骨{skull}"] if skull else [])
                )
                sentences.append(
                    "＋".join(poison_terms)
                    + f"＝{total}层中毒；立即触发，造成{total}点伤害，中毒降为{eq.get('POISON', 0)}层"
                )
            elif cid in {"DUALCAST", "QUADCAST", "MULTI_CAST"} and old.get("orbs"):
                orb = old["orbs"][-1]
                times = (
                    2
                    if cid == "DUALCAST"
                    else 4
                    if cid == "QUADCAST"
                    else old["energy"] + (2 if "CHEMICAL_X" in relics else 0)
                )
                if cid == "MULTI_CAST":
                    sentences.append(
                        f"X＝当前{old['energy']}点能量"
                        + ("＋化学物X的2" if "CHEMICAL_X" in relics else "")
                        + f"＝{times}"
                    )
                if orb["type"] == "Dark":
                    expected_damage = orb["evoke"] * times
                    sentences.append(
                        f"激发黑暗球{times}次，蓄能{orb['evoke']}×{times}＝{expected_damage}点伤害"
                    )
                elif orb["type"] == "Frost":
                    expected_block = orb["evoke"] * times
                    sentences.append(
                        "冰霜球每次激发格挡5"
                        + (
                            f"＋集中{p['FOCUS']}＝{orb['evoke']}"
                            if p.get("FOCUS", 0)
                            else ""
                        )
                        + f"，激发{times}次共{orb['evoke']}×{times}＝{expected_block}点格挡"
                    )
            elif hits and row.get("type") == "Attack":
                count = len(hits)
                if cid in {"WHIRLWIND", "ERADICATE", "HEAVENLY_DRILL"}:
                    x = old["energy"] + (2 if "CHEMICAL_X" in relics else 0)
                    expected_count = x * 2 if cid == "HEAVENLY_DRILL" and x >= 4 else x
                    if count != expected_count:
                        raise ValueError("X费攻击次数与真实hit不一致")
                    sentences.append(
                        f"X＝{old['energy']}"
                        + ("＋化学物X的2" if "CHEMICAL_X" in relics else "")
                        + f"＝{x}"
                        + (
                            f"，因X≥4翻倍为{count}次"
                            if count != x
                            else f"，攻击{count}次"
                        )
                    )
                elif cid == "FINISHER":
                    if count != old.get("cards_played_this_turn", [0])[0]:
                        raise ValueError("终结技攻击次数不符")
                    sentences.append(f"此前已打出{count}张攻击牌，终结技攻击{count}次")
                elif cid == "BARRAGE":
                    if count != len(old.get("orbs", [])):
                        raise ValueError("弹幕齐射球数不符")
                    sentences.append(f"已有{count}个充能球，弹幕齐射攻击{count}次")
                elif cid == "LUNAR_BLAST":
                    if count != old.get("cards_played_this_turn", [0, 0])[1]:
                        raise ValueError("月面射击技能数不符")
                    sentences.append(f"此前打出{count}张技能牌，月面射击攻击{count}次")
                if any(h["final_damage"] != each for h in hits):
                    raise ValueError(
                        f"{cid}的基础／加成／乘区算式与真实hit不一致：预期{each}，实际{[h['final_damage'] for h in hits]}"
                    )
                blocked = sum(h["blocked"] for h in hits)
                expected_damage = each * count - blocked
                detail = (
                    f"{label}：{per_hit}点伤害"
                    if count == 1
                    else f"{label}每击{per_hit}，{count}击共{each}×{count}＝{each * count}点伤害"
                )
                sentences.append(
                    detail
                    + (
                        f"，敌人格挡抵消{blocked}，实际伤害{expected_damage}"
                        if blocked
                        else ""
                    )
                )
            elif hits and "LETTER_OPENER" in relics and row.get("type") == "Skill":
                expected_damage = 5
                sentences.append("本回合第三张技能牌触发开信刀，造成5点伤害")
            if cid in {"GLACIER", "COLD_SNAP", "SHADOW_SHIELD"}:
                generated_orbs = len(new.get("orbs", [])) - len(old.get("orbs", []))
                if generated_orbs > 0:
                    kind = {"Frost": "冰霜", "Dark": "黑暗"}.get(
                        new["orbs"][-1]["type"], ""
                    )
                    sentences.append(f"生成{generated_orbs}个{kind}充能球")
            if cid == "DARKNESS":
                orb = new["orbs"][-1]
                focus = p.get("FOCUS", 0)
                ticks = 2 if upgraded else 1
                expected = 6 + (6 + focus) * ticks
                if orb["evoke"] != expected:
                    raise ValueError("黑暗球蓄能算式不符")
                sentences.append(
                    f"漆黑生成黑暗球，初始蓄能6，再触发{ticks}次被动，6＋"
                    + (f"（6＋集中{focus}）" if focus else "6")
                    + f"×{ticks}＝{expected}"
                )
            if cid == "MIRAGE":
                expected_block = sum(
                    powers(e).get("POISON", 0) for e in before["encounter"]
                ) + p.get("DEXTERITY", 0)
                sentences.append(
                    f"蜃景把敌人合计{expected_block - p.get('DEXTERITY', 0)}层中毒转为格挡"
                    + (f"，加敏捷{p['DEXTERITY']}" if p.get("DEXTERITY", 0) else "")
                    + f"，获得{expected_block}点"
                )
            elif cid == "DEATHS_DOOR":
                times = (
                    3
                    if any(
                        powers(t["after"]["encounter"][0]).get("DOOM", 0)
                        > powers(t["before"]["encounter"][0]).get("DOOM", 0)
                        for t in trace[: len(proofs)]
                    )
                    else 1
                )
                expected_block = (card["base_block"] + p.get("DEXTERITY", 0)) * times
                sentences.append(
                    f"本回合已给予灾厄，死亡之门结算{times}次格挡，"
                    + (
                        f"（{card['base_block']}＋敏捷{p['DEXTERITY']}）"
                        if p.get("DEXTERITY", 0)
                        else str(card["base_block"])
                    )
                    + f"×{times}＝{expected_block}"
                )
            elif card["base_block"] and gained and expected_block is None:
                dexterity = p.get("DEXTERITY", 0)
                block_base = (
                    (12 if upgraded else 9)
                    if cid == "BONE_SHARDS"
                    else card["base_block"]
                )
                basic = block_base + dexterity
                sentences.append(
                    f"{label}获得"
                    + (
                        f"牌面格挡{block_base}＋敏捷{dexterity}＝{basic}"
                        if dexterity
                        else str(basic)
                    )
                    + (
                        f"，加上上述额外格挡{block_extras}，共{basic}＋{block_extras}＝{gained}点格挡"
                        if block_extras
                        else "点格挡"
                    )
                )
                expected_block = basic + block_extras
            if expected_block is None and block_extras:
                expected_block = block_extras
            if cid == "DOUBLE_ENERGY":
                value = old["energy"] - card["cost_override"]
                if new["energy"] != value * 2:
                    raise ValueError("双倍能量算式不符")
                sentences.append(
                    f"先支付{card['cost_override']}点能量，剩余{old['energy']}−{card['cost_override']}＝{value}，再翻倍为{value}×2＝{new['energy']}"
                )
            if cid == "BODYGUARD":
                old_hp, new_hp = (
                    old.get("osty", {}).get("hp", 0),
                    new.get("osty", {}).get("hp", 0),
                )
                sentences.append(
                    f"召唤{new_hp - old_hp}，" + _change("奥斯提生命", old_hp, new_hp)
                )
            if cid == "CONQUEROR":
                swords = [
                    cards(after)[k]
                    for k in born_now
                    if support.canonical(cards(after)[k]["id"]) == "SOVEREIGN_BLADE"
                ]
                if swords:
                    forge = 5 if upgraded else 3
                    if swords[0]["base_damage"] != 10 + forge:
                        raise ValueError("铸造与君王之剑基础伤害不符")
                    sentences.append(
                        f"铸造{forge}生成君王之剑，伤害10＋{forge}＝{10 + forge}，征服者使它本回合造成双倍伤害"
                    )
            if cid == "ENLIGHTENMENT":
                changed = [
                    (c, cards(after)[k])
                    for k, c in cards(before).items()
                    if k in cards(after)
                    and c["cost_override"] != cards(after)[k]["cost_override"]
                ]
                sentences.append(
                    "开悟把"
                    + "、".join(
                        f"{support.database().get(support.canonical(a['id']), {}).get('name', {}).get('zhs', '牌')}费用{a['cost_override']}→{b['cost_override']}"
                        for a, b in changed
                    )
                )
            if cid == "BEGONE":
                sentences.append("下去！选择一张手牌，将它变化为0费的仆从打击")
            if cid == "CHILL":
                count = len(new.get("orbs", [])) - len(old.get("orbs", []))
                sentences.append(
                    f"当前1名敌人，生成{count}个冰霜球，每个激发格挡5"
                    + (
                        f"＋集中{p['FOCUS']}＝{5 + p['FOCUS']}"
                        if p.get("FOCUS", 0)
                        else ""
                    )
                )
            if cid == "BATTLE_TRANCE" and q.get("NO_DRAW", 0):
                sentences.append("本回合后续不能抽牌")
            if removed_draw:
                sentences.append(f"抽{removed_draw}张牌，手牌补充{removed_draw}张")
                poison_increase = eq.get("POISON", 0) - ep.get("POISON", 0)
                if (
                    cid != "OUTBREAK"
                    and poison_increase > 0
                    and p.get("CORROSIVE_WAVE", 0)
                ):
                    wave = p["CORROSIVE_WAVE"]
                    skull = int("SNECKO_SKULL" in relics)
                    if poison_increase != (wave + skull) * removed_draw:
                        raise ValueError("抽牌施毒算式不符")
                    sentences.append(
                        f"腐蚀波动每张施加{wave}层中毒"
                        + (
                            f"，异蛇头骨再加{skull}，共（{wave}＋{skull}）"
                            if skull
                            else f"，共{wave}"
                        )
                        + f"×{removed_draw}＝{poison_increase}层"
                    )
            for key, title in (
                ("STRENGTH", "力量"),
                ("DEXTERITY", "敏捷"),
                ("FOCUS", "集中"),
                ("SHROUD", "厄运之衣"),
                ("ACCURACY", "精准"),
                ("CORROSIVE_WAVE", "腐蚀波动"),
                ("ARSENAL", "武器库"),
                ("RAGE", "狂怒"),
            ):
                if q.get(key, 0) != p.get(key, 0):
                    sentences.append(_change(title, p.get(key, 0), q.get(key, 0)))
            if new.get("stars", 0) != old.get("stars", 0):
                sentences.append(
                    _change("星星", old.get("stars", 0), new.get("stars", 0))
                )
            if new["energy"] > old["energy"] and cid != "DOUBLE_ENERGY":
                sentences.append(_change("能量", old["energy"], new["energy"]))
            new_ids = cards(after).keys() - cards(before).keys()
            if new_ids:
                names = [
                    support.database()
                    .get(support.canonical(cards(after)[k]["id"]), {})
                    .get("name", {})
                    .get("zhs", "衍生牌")
                    for k in new_ids
                ]
                sentences.append("生成" + "、".join(names))
            for key, title in (
                ("DOOM", "灾厄"),
                ("POISON", "中毒"),
                ("VULNERABLE", "易伤"),
                ("WEAK", "虚弱"),
            ):
                if eq.get(key, 0) > ep.get(key, 0):
                    sentences.append(
                        _change("敌人" + title, ep.get(key, 0), eq.get(key, 0))
                    )
        if expected_damage is not None and expected_damage != damage:
            raise ValueError(f"伤害算式未通过：{label} {expected_damage}!={damage}")
        if damage and expected_damage is None:
            raise ValueError(f"入选动作尚无伤害算式：{label}")
        if expected_block is not None and expected_block != gained:
            raise ValueError(f"格挡算式未通过：{label} {expected_block}!={gained}")
        if not sentences:
            raise ValueError(f"入选动作尚无具体解释：{label}")
        if gained and expected_block is None:
            raise ValueError(f"入选动作尚无格挡算式：{label}")
        proofs.append(
            {
                "label": label,
                "damage": damage,
                "block_gained": gained,
                "damage_formula_verified": expected_damage is not None or damage == 0,
                "block_formula_verified": expected_block is not None or gained == 0,
                "text": "；".join(sentences),
            }
        )
        texts.append("；".join(sentences) + "。")
    return "".join(texts), proofs
