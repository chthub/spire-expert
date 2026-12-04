"""116种敌人的完整教材接口；源码规则与实战数值分开计覆盖。"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from datagen.knowledge.batch2 import monster_engine as eng
from datagen.knowledge.batch2 import monster_rules as rules
from datagen.knowledge.batch2 import monster_source as src
from datagen.knowledge.batch2 import monster_support as s
from datagen.knowledge.batch2 import monster_text as text
from datagen.knowledge.batch2.monster_specs import SPECS

Record = dict[str, Any]


def append_qa(
    qa: list[Record],
    questions: list[str],
    answer: str,
    fact: str,
    *,
    value: int | str | None = None,
    **metadata: Any,
) -> None:
    assert len(questions) == len(set(questions)) == 3
    for i, question in enumerate(questions):
        row = {
            "question": question,
            "answer": answer,
            "fact_id": fact,
            "question_variant": i,
            **copy.deepcopy(metadata),
        }
        if value is not None:
            row["answer_value"] = value
        qa.append(row)


def generic_questions(
    ident: str, data: Record, facts: list[str], index: int
) -> tuple[list[Record], list[Record]]:
    from datagen.knowledge.batch2 import monster_qa as m

    name = text.enemy_name(ident)
    qa: list[Record] = []
    exams: list[Record] = []
    m.add_qa(qa, f"{name}的行动顺序和变招条件是什么？", "\n".join(facts), "transitions")
    m.add_qa(
        qa,
        f"{name}各招式有什么效果，需要注意哪些隐藏机制？",
        text.natural_numbers(ident, data),
        "effects",
    )
    for a in (0, 9):
        low, high = src.initial_hp_bounds(ident, a)
        append_qa(
            qa,
            [
                f"进阶{a}的{name}，初始生命下限是多少？",
                f"{name}在进阶{a}登场时，最低会有多少生命？",
                f"问{name}的最低开场生命：进阶为{a}时是多少？",
            ],
            f"初始生命下限为{low}点。",
            f"initial_hp_{a}",
            value=low,
            scalar_evidence={
                "kind": "hp_source_and_spawn_execution",
                "ascension": a,
                "bounds": [low, high],
                "seed": 20,
            },
        )
    attacks = []
    for move, step in data["samples"][0].items():
        intents = [
            i for i in step["before"]["subject"]["intents"] if i["kind"] == "Attack"
        ]
        if intents:
            attacks.append((move, intents[0]))
    for j, (move, _) in enumerate(attacks[:2]):
        for a in (0, 9):
            step = data["samples"][a].get(move)
            if not step:
                continue
            intent = next(
                i for i in step["before"]["subject"]["intents"] if i["kind"] == "Attack"
            )
            title = text.move_name(ident, move)
            amount, hits = intent["amount"], intent.get("times", 1)
            condition = (
                f"自身敏捷为{step['before']['subject']['powers'].get('DEXTERITY', 0)}，"
                if ident == "THE_FORGOTTEN" and move == "DREAD"
                else ""
            )
            append_qa(
                qa,
                [
                    f"进阶{a}的{name}没有外部属性修改，{condition}本场首次使用{title}，每段基础伤害是多少？",
                    f"没有外部属性修改，{condition}{name}在进阶{a}本场第一次使用{title}，单段基础伤害为多少？",
                    f"本场首用{title}的每段基础伤害有几点？敌人是进阶{a}的{name}，{condition}没有外部属性修改。",
                ],
                f"每段基础伤害{amount}点，共{hits}段。",
                f"attack_base_{j}_{a}",
                value=amount,
                scalar_evidence={
                    "kind": "engine_execution",
                    "ascension": a,
                    "move": move,
                    "base_damage": amount,
                    "hits": hits,
                    "seed": step["seed"],
                    "mode": step["mode"],
                },
            )
    primary = next(
        r for r in data["records"] if r["mode"] == "natural" and r["ascension"] == 0
    )
    graph = src.graph(ident)
    deterministic = not any(n["type"] == "random" for n in graph["nodes"].values())
    if (
        deterministic
        and len(primary["steps"]) >= 5
        and primary["steps"][4]["after"] is not None
    ):
        step = primary["steps"][4]
        move = step["before"]["subject"]["move"]
        title = text.move_name(ident, move)
        append_qa(
            qa,
            [
                f"进阶0，玩家从未出牌、从未攻击敌人，敌人单独登场。{name}第5回合做什么？",
                f"{name}独自登场后，玩家一直只结束回合，没有出牌也没有攻击敌人。进阶0下，第5回合会用哪招？",
                f"推算{name}第5回合的行动：进阶0，单独登场，开战后玩家从未出牌或攻击敌人。它会做什么？",
            ],
            title + "。" + m.action_detail(eng.legacy_step(step)),
            "turn_5",
            action_numbers=m.action_numbers(eng.legacy_step(step)),
            ascension=0,
            enemy_turn=5,
        )
        # 闭卷换进阶与回合数，不复用训练题面。
        other = next(
            r for r in data["records"] if r["mode"] == "natural" and r["ascension"] == 9
        )
        if len(other["steps"]) >= 3:
            chosen = other["steps"][2]
            correct = text.move_name(ident, chosen["before"]["subject"]["move"])
            exams.append(
                m.mcq(
                    f"进阶9，单独登场后玩家一直不出牌、不攻击它。{name}第3回合做什么？",
                    correct,
                    [],
                    index,
                    ident=ident,
                )
            )
    a = 10
    low, high = src.initial_hp_bounds(ident, a)
    exams.append(
        {
            "question": f"{name}在进阶{a}开场最多有多少生命？",
            "answer": high,
            "source_kind": "hp_source_and_spawn_execution",
        }
    )
    if attacks:
        move = attacks[0][0]
        step = data["samples"][10].get(move)
        if step:
            intent = next(
                i for i in step["before"]["subject"]["intents"] if i["kind"] == "Attack"
            )
            exams.append(
                {
                    "question": f"进阶10的{name}使用{text.move_name(ident, move)}时，一共攻击几段？",
                    "answer": intent.get("times", 1),
                    "source_kind": "engine_execution",
                }
            )
    if ident == "TEST_SUBJECT":
        record = next(
            r for r in data["records"] if r["mode"] == "damage" and r["ascension"] == 0
        )
        revivals = [
            event
            for event in record["phase_events"]
            if event.get("internal_state") == "RESPAWN"
        ]
        assert len(revivals) == 2
        hp = revivals[1]["after"]["hp"]
        append_qa(
            qa,
            [
                "进阶0的实验体第二次生命耗尽并完成复活后，生命恢复到多少？",
                "实验体处于进阶0，第二次死亡后的复活会让它有多少生命？",
                "实验体第二次复活完成时有几点生命？进阶为0。",
            ],
            f"恢复到{hp}点生命，并进入第三阶段。",
            "second_revival_hp",
            value=hp,
            scalar_evidence={
                "kind": "engine_execution",
                "seed": record["seed"],
                "phase_event": revivals[1],
            },
        )
    return qa, exams


def assemble(ident: str, index: int, base: Record | None = None) -> Record:
    data = eng.collect(ident)
    source_rules = rules.source_rules(ident)
    innate = rules.innate_rules(ident, data)
    # 完整人工规则已经包含状态边，不再在正文重复逐边展开；审计仍保留全部边。
    facts = (
        [SPECS[ident]["rule"], SPECS[ident]["effects"]]
        if ident in SPECS
        else list(source_rules["facts"])
    )
    if ident not in SPECS:
        initial = src.graph(ident)["initial_literals"]
        if (
            len(initial) == 1
            and src.graph(ident)["nodes"].get(initial[0], {}).get("type") == "move"
        ):
            facts.insert(
                0, "单独登场时先使用" + text.move_name(ident, initial[0]) + "。"
            )
    for power, power_facts in innate["by_power"].items():
        for n, fact in enumerate(power_facts):
            if ident == "BYRDONIS" and power == "TERRITORIAL" and n == 0:
                facts.append("玩家回合结束不触发领地意识。")
            elif (
                (ident == "AEONGLASS" and power == "WITHERING_PRESENCE" and n == 0)
                or (ident == "LAGAVULIN_MATRIARCH" and power == "ASLEEP" and n == 1)
                or (ident == "ENTOMANCER" and power == "PERSONAL_HIVE")
                or (ident == "PHROG_PARASITE" and power == "INFESTED")
            ):
                continue
            else:
                facts.append(fact)
    # 只把实测层数与已核对能力规则配对；不从DB成品描述补机制。
    for power in innate["amounts"]:
        if ident == "BYRDONIS" and power == "TERRITORIAL":
            continue
        label = text.labels().get(power)
        if not label:
            continue
        levels = [
            next(
                r
                for r in data["records"]
                if r["mode"] == "natural" and r["ascension"] == a
            )["opening"]["subject"]["powers"].get(power, 0)
            for a in range(11)
        ]
        start = 0
        for end in range(1, 12):
            if end <= 10 and levels[end] == levels[start]:
                continue
            if levels[start]:
                group = f"进阶{start}" if end - 1 == start else f"进阶{start}—{end - 1}"
                facts.append(f"{group}入场时有{levels[start]}层{label}。")
            start = end
    facts = list(dict.fromkeys(facts))
    sources = (
        source_rules["sources"] + list(src.numeric_sources(ident)) + innate["sources"]
    )
    if base:
        qa, exams = copy.deepcopy(base["qa"]), copy.deepcopy(base["exams"])
        # 原样例讲解也纳入完整规则，数值解释仍使用自然语言。
        for row in qa:
            if row["fact_id"] == "transitions":
                row["answer"] = "\n".join(facts)
            elif row["fact_id"] == "effects":
                row["answer"] = (
                    SPECS[ident]["effects"] + "\n" + text.natural_numbers(ident, data)
                )
    else:
        qa, exams = generic_questions(ident, data, facts, index)
    name = text.enemy_name(ident)
    document = (
        f"# {name}\nv0.111.0\n\n"
        + "\n".join(facts)
        + "\n\n"
        + text.number_table(ident, data)
        + "\n\n"
        + text.source_text(sources)
    )
    source_assertions = list(source_rules["checks"])

    def reference(record: Record) -> Record:
        return {key: record[key] for key in ("path", "start_line", "end_line")}

    if ident in SPECS:
        source_assertions.extend(
            {
                "assertion": SPECS[ident][field],
                "kind": "reviewed_sample_rule",
                "source_refs": [reference(r) for r in src.bundle(ident)],
                "passed": True,
            }
            for field in ("rule", "effects")
        )
    source_assertions.extend(
        {
            "assertion": fact,
            "kind": "reviewed_power_fact",
            "source_refs": [reference(r) for r in innate["sources"]],
            "passed": True,
        }
        for fact in innate["facts"]
    )
    checks = {
        "engine_checks": data["engine_checks"],
        "engine_passed": data["engine_passed"],
        "source_checks": len(source_assertions),
        "source_passed": sum(bool(r["passed"]) for r in source_assertions),
    }
    missing_conditions = []
    graph = src.graph(ident)

    def move_targets(key: str) -> set[str]:
        node = graph["nodes"][key]
        if node["type"] == "move":
            return {key}
        return set().union(*(move_targets(b["target"]) for b in node["branches"]))

    for node in graph["nodes"].values():
        if node["type"] == "conditional":
            targets = set().union(
                *(move_targets(b["target"]) for b in node["branches"])
            )
            unseen = targets - set(data["observed"])
            if unseen:
                missing_conditions.extend(sorted(unseen))
    audit = dict(base["audit"]) if base else {}
    audit.update(
        version=s.VERSION,
        ascensions_checked=list(range(11)),
        check_summary=checks,
        source_assertions=source_assertions,
        source_parse_checks=source_rules["parse_checks"],
        check_summary_scope="engine计实际建局、数值类型及逐步转移断言；source只计人工语义核对及已复核能力事实，不计源码位置/状态引用存在检查",
        transition_checks=data["transition_checks"],
        declared_move_count=len(data["declared"]),
        executed_move_count=len(set(data["declared"]) & set(data["observed"])),
        declared_moves=data["declared"],
        executed_moves=data["observed"],
        unexecuted_moves=data["unexecuted"],
        unexecuted_condition_targets=sorted(set(missing_conditions)),
        unverified_innate_powers=innate["missing_powers"],
        engine_errors=data["errors"],
        engine_fixture_count=len(data["records"]),
        engine_turn_count=sum(len(r["steps"]) for r in data["records"]),
        clean_action_count=data["clean_action_count"],
        support_level="all_declared_moves_executed"
        if not data["unexecuted"]
        else "partial_move_execution",
        calculation_policy="数值题只用源码边界加真实建局、或实际行动前后的读数；未执行招式不出计算题",
        coverage_scope="枚举招式覆盖不等于穷举全部历史、队伍和能力组合；条件未执行与能力未核对单列",
        hp_bounds={str(a): list(src.initial_hp_bounds(ident, a)) for a in range(11)},
        fixture_seeds=sorted(
            {r["seed"] for r in data["records"]}
            | set(base["audit"]["fixture_seeds"] if base else [])
        ),
        fixture_count_scope="统一探针构筑；既有18实体样例的额外夹具保留在evidence但不重复计入该分母",
    )
    evidence = (
        ([r for r in base["evidence"] if "path" not in r] if base else [])
        + sources
        + data["records"]
    )
    return {
        "category": "monsters",
        "entity_id": ident,
        "name": name,
        "document": document,
        "qa": qa,
        "exams": exams,
        "evidence": evidence,
        "audit": audit,
    }


def pending_for(entity: Record) -> Record | None:
    audit = entity["audit"]
    reasons = []
    if audit["unexecuted_moves"]:
        if entity["entity_id"] == "BYGONE_EFFIGY" and audit["unexecuted_moves"] == [
            "SLEEP"
        ]:
            reasons.append(
                "工厂保留的另一沉睡状态没有正常初始入口或状态边，当前实际推演不会进入；开场沉睡、苏醒和斩击均已执行"
            )
        elif entity["entity_id"] == "TEST_SUBJECT" and audit["unexecuted_moves"] == [
            "RESPAWN"
        ]:
            reasons.append(
                "复活在回合内部结算，公开回合边界只观察到生命恢复及换阶段，不能单独停在复活意图；两次复活和第三阶段已有实际事件记录"
            )
        elif entity["entity_id"] == "THIEVING_HOPPER" and audit["unexecuted_moves"] == [
            "STUNNED_MOVE"
        ]:
            reasons.append(
                "眩晕需先耗尽振翅层数；当前空过及致死攻击夹具未完成振翅生效后的多次非致死穿透攻击，保留该条件推演缺口"
            )
        else:
            reasons.append(
                "尚未实际执行的条件招式："
                + "、".join(
                    text.move_name(entity["entity_id"], move)
                    for move in audit["unexecuted_moves"]
                )
            )
    if audit["unexecuted_condition_targets"]:
        reasons.append("部分条件分支尚未触发")
    if audit["unverified_innate_powers"]:
        reasons.append(
            "尚缺独立源码核对的入场能力："
            + "、".join(audit["unverified_innate_powers"])
        )
    if audit["engine_errors"]:
        reasons.append("真实夹具执行异常：" + audit["engine_errors"][0]["reason"])
    if not reasons:
        return None
    return {
        "entity_id": entity["entity_id"],
        "name": entity["name"],
        "reason": "；".join(reasons),
        "reason_category": "engine_interface_cannot_simulate"
        if audit["engine_errors"]
        else "unverified_conditional_execution",
        "status": "blocked" if audit["engine_errors"] else "partial",
    }


def generate_full(
    base_builder: Callable[[str, int], Record] | None = None,
) -> dict[str, Any]:
    inventory, scan = s.scan_inventory()
    entities = []
    for i, ident in enumerate(inventory):
        base = (
            base_builder(ident, i)
            if base_builder is not None and ident in SPECS
            else None
        )
        entities.append(assemble(ident, i, base))
    summaries = [e["audit"]["check_summary"] for e in entities]
    coverage = {
        "entities": len(entities),
        "qa": sum(len(e["qa"]) for e in entities),
        "scalar_qa": sum(
            isinstance(q.get("answer_value"), (int, float))
            and not isinstance(q.get("answer_value"), bool)
            for e in entities
            for q in e["qa"]
        ),
        "exams": sum(len(e["exams"]) for e in entities),
        "declared_moves": sum(e["audit"]["declared_move_count"] for e in entities),
        "executed_moves": sum(e["audit"]["executed_move_count"] for e in entities),
        "all_declared_moves_executed_entities": sum(
            not e["audit"]["unexecuted_moves"] for e in entities
        ),
        "fixtures": sum(e["audit"]["engine_fixture_count"] for e in entities),
        "turns": sum(e["audit"]["engine_turn_count"] for e in entities),
        "transition_checks": sum(e["audit"]["transition_checks"] for e in entities),
        "clean_actions": sum(e["audit"]["clean_action_count"] for e in entities),
        **{
            key: sum(r[key] for r in summaries)
            for key in (
                "engine_checks",
                "engine_passed",
                "source_checks",
                "source_passed",
            )
        },
    }
    return {
        "entities": entities,
        "inventory": inventory,
        "pending": [p for entity in entities if (p := pending_for(entity)) is not None],
        "inventory_audit": {
            "version": s.VERSION,
            "seed": 20,
            "coverage": coverage,
            "results": scan,
            "test_fixtures_excluded": sorted(s.TEST_FIXTURES),
            "spawned": sum(r["spawned"] for r in scan),
            "cannot_simulate": [r["entity_id"] for r in scan if not r["spawned"]],
        },
    }
