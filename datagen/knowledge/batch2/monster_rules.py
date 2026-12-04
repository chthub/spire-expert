"""按生产状态表展开中文行为规则；能力只复用已核对源码教材。"""

from __future__ import annotations

import re
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.batch2 import monster_source as src
from datagen.knowledge.batch2 import monster_support as s
from datagen.knowledge.batch2 import monster_text as text

Record = dict[str, Any]
CONDITIONS = {
    "bowlbug_rock_is_off_balance": ("已失去平衡", ("counter != 0",)),
    "fabricator_can_fabricate": (
        "敌方存活总数少于4，包含组装师自己",
        ("alive_side < 4",),
    ),
    "frog_knight_should_charge": (
        "本场从未甲虫冲锋，且当前生命严格小于最大生命整数除以2",
        ("counter != 0", "creature.current_hp < creature.max_hp / 2"),
    ),
    "knowledge_demon_curse_counter_lt_three": (
        "知识诅咒的使用次数少于3次",
        ("counter < 3",),
    ),
    "lagavulin_asleep": ("仍有沉睡能力", ("p.kind == PowerKind::Asleep",)),
    "living_shield_alone": (
        "没有其他存活同伴",
        ("living_shield_alive_enemy_count(combat) <= 1",),
    ),
    "living_shield_has_allies": (
        "至少还有一名存活同伴",
        ("living_shield_alive_enemy_count(combat) > 1",),
    ),
    "ovicopter_can_lay": (
        "敌方存活总数不超过3，包含直飞产卵虫自己",
        ("alive_side <= 3",),
    ),
    "queen_has_amalgam_died": ("火炬头聚合体已经死亡", ("counter > 0",)),
    "test_subject_respawns_lt_two": ("此前复活次数少于2次", ("counter < 2",)),
    "two_tailed_rat_can_summon": (
        "召唤等待结束、累计召出的增援未达到3只、敌方存活数少于5，且没有其他双尾鼠正准备呼叫增援",
        (
            "turns_until_summonable > 0",
            "TWO_TAILED_RAT_CALL_LIMIT",
            "TWO_TAILED_RAT_SLOTS",
            "!teammate_summoning",
        ),
    ),
}
SLOT_RULES = {
    "INKLET": "第二个站位从旋风开始，其余站位从戳刺开始。",
    "KIN_FOLLOWER": "第三个站位从力量之舞开始，其余从快速斩击开始。",
    "EXOSKELETON": f"前四个站位依次从疾行、{T.move_label('EXOSKELETON', 'MANDIBLE')}、激怒、随机选招开始。",
    "CHOMPER": "根据出场配置，开场为尖啸或钳夹；之后两招交替。",
    "MYTE": "第一只从毒性喷吐开始，第二只从吸取开始。",
    "DECIMILLIPEDE_SEGMENT": "开场编号0、1、2分别从扭动、增厚、绞缠开始。",
    "SCROLL_OF_BITING": "开场编号除以3取余，0从啃咬开始、1从咀嚼开始、2从更多牙齿开始。",
    "TOADPOLE": "第一个站位从增刺开始，第二个及其余站位从旋转开始。",
    "TWO_TAILED_RAT": "初始三只的开场动作错开，抓挠、染病撕咬和尖啸各一只，整组可轮换起始动作；增援从条件随机选招开始。每只入场后需等待2个敌方回合才允许召唤。",
    "CORPSE_SLUG": "同场开场编号错开，编号0、1、2依次从鞭打、扑咬、黏液开始。",
    "PUNCH_CONSTRUCT": "根据出场配置，开场为准备或快速拳击。",
    "AXEBOT": "复活后可从启动开始，通常开场直接上勾锤击。",
    "DENSE_VEGETATION_WRIGGLER": f"四个站位中，第一和第三只从{T.move_label('WRIGGLER', 'NASTY_BITE')}开始，第二和第四只从扭动开始。",
}
# 这些是逐段生产实现核对后的额外联动，条件正文不借用未核验DB描述。
EXTRAS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "FABRICATOR": (
        "fabricator_spawn_bot",
        "制造一次召唤一只防御机器人和一只攻击机器人；制造打击召唤一只攻击机器人。攻击机器人从电击与戳刺机器人中选，防御机器人从守护与噪音机器人中选，同一只组装师不连续召唤上次选中的同种机器人。",
        ("fabricator_bot_code(k) != last_code",),
    ),
    "GUARDBOT": (
        "guardbot_guard_effect",
        "守护把15点格挡给予所有存活的组装师；没有组装师时不会凭空给自己格挡。",
        ("MonsterKind::Fabricator", "15"),
    ),
    "PHROG_PARASITE": (
        "infested_after_death_spawn",
        "死亡时生成四只扭动虫。若在玩家回合被击杀，四只新敌人先眩晕一次，再开始各自的咬击与扭动循环。",
        (
            "state.spawn_enemy(MonsterKind::Wriggler)",
            "DenseVegetationWrigglerSlot::Fourth",
        ),
    ),
    "ENTOMANCER": (
        "entomancer_spit_strength_for_hive",
        "私人蜂巢少于3层时，喷射信息素使蜂巢与力量各增加1；蜂巢已满3层或缺失时，只增加2点力量。",
        ("hive == 0", "return 2", "hive < 3"),
    ),
    "FROG_KNIGHT": (
        "frog_knight_beetle_charge_effect",
        "甲虫冲锋本场最多触发一次；奇数生命上限同样先做整数除法，再比较严格小于。",
        ("ai.set_counter(1)",),
    ),
    "BYRDONIS": (
        "create_byrdonis_ai",
        "每次敌方回合结束，自身力量＋1。",
        ('"SWOOP"', '"PECK"'),
    ),
}


def _target(ident: str, key: str | None, graph: Record) -> str:
    if key is None:
        return "结束本次行动"
    node = graph["nodes"].get(key)
    if node is None:
        raise ValueError(f"状态表引用未定义后继：{ident}/{key}")
    if node["type"] == "move":
        return text.move_name(ident, key)
    return "重新随机选招" if node["type"] == "random" else "根据条件选择下一招"


def source_rules(ident: str) -> Record:
    graph = src.graph(ident)
    assert graph["nodes"], f"状态表尚未展开：{ident}"
    facts = []
    checks = []
    parse_checks = []
    sources = list(src.bundle(ident))
    for key, node in graph["nodes"].items():
        if node["type"] == "move":
            destination = node.get("next")
            assert destination in graph["nodes"], (ident, key, destination)
            parse_checks.append(
                {
                    "assertion": "招式的生产后继在同一状态表中可解析",
                    "state": key,
                    "next": destination,
                    "passed": True,
                }
            )
            if destination == key:
                facts.append(text.move_name(ident, key) + "之后继续使用同一招。")
            else:
                facts.append(
                    text.move_name(ident, key)
                    + "之后"
                    + _target(ident, destination, graph)
                    + "。"
                )
        elif node["type"] == "random":
            branches = node["branches"]
            assert branches and all(
                b["weight"] >= 0 and b["target"] in graph["nodes"] for b in branches
            )
            total = sum(b["weight"] for b in branches)
            assert total > 0
            parse_checks.append(
                {
                    "assertion": "随机表的非负权重及目标可解析，概率按源码权重归一化",
                    "state": key,
                    "weights": branches,
                    "passed": True,
                }
            )
            choices = []
            for b in branches:
                choice = (
                    _target(ident, b["target"], graph)
                    + "为"
                    + text.probability(b["weight"] / total)
                )
                limits = []
                if b["repeat"] == "CannotRepeat":
                    limits.append("通常不连续使用")
                elif b["repeat"] == "CanRepeatXTimes":
                    limits.append(f"通常最多连续{b['max_times']}次")
                elif b["repeat"] == "UseOnlyOnce":
                    limits.append("本场最多使用一次")
                if b["cooldown"]:
                    limits.append(f"使用后的{b['cooldown']}次选招通常不再选它")
                choices.append(
                    choice + ("（" + "，".join(limits) + "）" if limits else "")
                )
            prefix = (
                "可召唤增援时"
                if key == "RAND_SUMMON"
                else "不可召唤增援时"
                if key == "RAND_NORMAL"
                else "各招均满足选择条件时"
            )
            facts.append(
                prefix
                + "，"
                + "；".join(choices)
                + "。排除暂不可选的行动后，按剩余权重重新计算概率。"
            )
        elif node["type"] == "conditional":
            for b in node["branches"]:
                condition = b["condition"]
                if condition in {"always_true", "|_| true"}:
                    facts.append(
                        "以上条件均不满足时，"
                        + _target(ident, b["target"], graph)
                        + "。"
                    )
                    continue
                phrase, needles = CONDITIONS[condition]
                path = src.locations()[condition][0]
                record = src.definition(path, condition)
                assert all(needle in record["code"] for needle in needles), (
                    ident,
                    condition,
                )
                sources.append(record)
                checks.append(
                    {"assertion": phrase, "symbol": condition, "passed": True}
                )
                facts.append(
                    "如果" + phrase + "，则" + _target(ident, b["target"], graph) + "。"
                )
        else:
            raise ValueError(f"尚未理解生产状态语法：{ident}/{key}")
    slot_moves = {
        "INKLET": ["WHIRLWIND", "JAB"],
        "KIN_FOLLOWER": ["POWER_DANCE", "QUICK_SLASH"],
        "EXOSKELETON": ["SKITTER", "MANDIBLE", "ENRAGE"],
        "CHOMPER": ["SCREECH", "CLAMP"],
        "MYTE": ["TOXIC_MOVE", "SUCK_MOVE"],
        "DECIMILLIPEDE_SEGMENT": ["WRITHE", "BULK", "CONSTRICT"],
        "SCROLL_OF_BITING": ["CHOMP", "CHEW", "MORE_TEETH"],
        "TOADPOLE": ["SPIKEN_MOVE", "WHIRL_MOVE"],
        "TWO_TAILED_RAT": ["SCRATCH", "DISEASE_BITE", "SCREECH"],
        "CORPSE_SLUG": ["WHIP_SLAP", "GLOMP", "GOOP"],
        "PUNCH_CONSTRUCT": ["READY", "FAST_PUNCH"],
        "AXEBOT": ["BOOT_UP", "HAMMER_UPPERCUT"],
        "DENSE_VEGETATION_WRIGGLER": ["NASTY_BITE", "WRIGGLE"],
    }
    if ident in SLOT_RULES:
        # 数字站位与条件逐段审阅，招式名统一走同一份中文映射。
        current = SLOT_RULES[ident]
        canonical = [text.move_name(ident, move) for move in slot_moves[ident]]
        replacements = {
            "INKLET": ["旋风", "戳刺"],
            "KIN_FOLLOWER": ["力量之舞", "快速斩击"],
            "EXOSKELETON": ["疾行", T.move_label("EXOSKELETON", "MANDIBLE"), "激怒"],
            "CHOMPER": ["尖啸", "钳夹"],
            "MYTE": ["毒性喷吐", "吸取"],
            "DECIMILLIPEDE_SEGMENT": ["扭动", "增厚", "绞缠"],
            "SCROLL_OF_BITING": ["啃咬", "咀嚼", "更多牙齿"],
            "TOADPOLE": ["增刺", "旋转"],
            "TWO_TAILED_RAT": ["抓挠", "染病撕咬", "尖啸"],
            "CORPSE_SLUG": ["鞭打", "扑咬", "黏液"],
            "PUNCH_CONSTRUCT": ["准备", "快速拳击"],
            "AXEBOT": ["启动", "上勾锤击"],
            "DENSE_VEGETATION_WRIGGLER": [T.move_label("WRIGGLER", "NASTY_BITE"), "扭动"],
        }[ident]
        # 同时替换，避免前一个新名称成为后一个待替换子串。
        current = re.sub(
            "|".join(map(re.escape, replacements)),
            lambda m: canonical[replacements.index(m[0])],
            current,
        )
        facts.insert(0, current)
        checks.append(
            {
                "assertion": current,
                "kind": "manual_source_review",
                "symbol": src.graph(ident)["factory"],
                "passed": True,
            }
        )
    if ident.startswith("DECIMILLIPEDE_SEGMENT_"):
        names = "、".join(text.move_name("DECIMILLIPEDE_SEGMENT", m) for m in slot_moves["DECIMILLIPEDE_SEGMENT"])
        facts.insert(0, f"开场编号0、1、2分别从{names}开始。")
        facts.insert(1, "遭遇开始时随机抽起点，三段的开场编号依次错开一位。")
    if any(n["type"] == "random" for n in graph["nodes"].values()):
        facts.append(
            "若所有行动都暂不可选，仍会回到该随机表列出的第一项；极少数情况下，第一项也可能连续出现或在冷却期内重现。"
        )
    if ident in EXTRAS:
        symbol, phrase, needles = EXTRAS[ident]
        record = src.definition(src.locations()[symbol][0], symbol)
        assert all(needle in record["code"] for needle in needles), (ident, symbol)
        if ident == "BYRDONIS":
            # 专门读取生产回合末Territorial分支，不能拿AI招式存在代替此行为证明。
            hooks = source_power_fragment("Territorial")
            assert (
                "AfterTurnEnd" in hooks["code"]
                or "amount: power.amount" in hooks["code"]
            )
            sources.append(hooks)
        facts.append(phrase)
        checks.append({"assertion": phrase, "symbol": symbol, "passed": True})
        sources.append(record)
    return {
        "facts": list(dict.fromkeys(facts)),
        "sources": sources,
        "source_checks": len(checks),
        "source_passed": len(checks),
        "checks": checks,
        "parse_checks": parse_checks,
    }


def source_power_fragment(variant: str) -> Record:
    from datagen.knowledge import source

    code = source._file(s.CORE + "hooks.rs")
    # 回合结束监听器分支有多个同名匹配，明确取注册在after_turn_end中的支路。
    marker = "PowerKind::" + variant + " =>"
    start = code.index(marker, code.index("fn after_turn_end"))
    opening = code.index("{", start)
    depth = 1
    stop = opening + 1
    while depth:
        depth += int(code[stop] == "{") - int(code[stop] == "}")
        stop += 1
    return dict(
        source._source(
            s.CORE + "hooks.rs",
            code.count("\n", 0, start) + 1,
            code.count("\n", 0, stop) + 1,
        )
    )


def innate_rules(ident: str, data: Record) -> Record:
    from datagen.knowledge.batch2.powers import verified_rule_sources, verified_rules

    facts = []
    sources = []
    missing = []
    by_power = {}
    amounts: dict[str, set[int]] = {}
    for row in data["records"]:
        for power, amount in row["opening"]["subject"]["powers"].items():
            amounts.setdefault(power, set()).add(amount)
    for power in amounts:
        rules = verified_rules(power)
        if rules:
            by_power[power] = list(rules)
            facts.extend(rules)
            sources.extend(verified_rule_sources(power))
        else:
            missing.append(power)
    return {
        "facts": list(dict.fromkeys(facts)),
        "by_power": by_power,
        "sources": sources,
        "missing_powers": missing,
        "amounts": {p: sorted(v) for p, v in amounts.items()},
    }
