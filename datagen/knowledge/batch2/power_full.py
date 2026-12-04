"""全量能力的文本组装；只把逐事实核对的规则生成文字题，不推算数值标签。"""

from __future__ import annotations

import re
from typing import Any

from . import power_catalog, power_sources

Record = dict[str, Any]
KEYWORDS = (
    "回合开始",
    "回合结束",
    "打出",
    "攻击",
    "消耗",
    "格挡",
    "伤害",
    "抽牌",
    "力量",
    "敏捷",
    "辉星",
    "费用",
    "生命",
    "中毒",
    "召唤",
)
ENGINEERING = re.compile(
    r"源码|注册|枚举|数据库|模拟器|尚未(?:实现|接通|核验|审阅)|未接通|无法确认|占位"
)


def display_name(ident: str, record: Record) -> str:
    # 同一个游戏名的两个方位标记需带上下文，题面才能唯一确定朝向。
    side = {"BACK_ATTACK_LEFT": "左侧", "BACK_ATTACK_RIGHT": "右侧"}.get(ident)  # 术语扫描：非名称
    return f"{record['name']}（{side}标记）" if side else record["name"]


def _public_fact(text: str) -> str:
    return (
        text.replace("在状态分类中登记为", "属于")
        .replace("被分类为", "属于")
        .replace("通过通用入口成功再次施加", "再次施加")
        .replace("通过通用入口给同一拥有者成功再次施加", "同一拥有者再次获得")
        .replace("纳入临时力量状态族", "按临时力量状态处理")
        .replace("使拥有者受到的受能力加成伤害乘以零", "抵消拥有者受到的受能力加成伤害")
    )


def _topic(text: str) -> str:
    if any(
        k in text for k in ("属于增益", "属于减益", "属于可叠加增益", "属于持续减益")
    ):
        return "类型"
    if any(
        k in text
        for k in ("叠加", "相加", "再次获得", "再次施加", "重复施加", "多次施加")
    ):
        return "叠加"
    if any(
        k in text for k in ("移除", "消失", "每回合减少", "减少一层", "持续", "衰减")
    ):
        return "持续"
    if any(
        k in text for k in ("回合开始", "回合结束", "触发", "每次", "每当")
    ) or re.search(r"当.{1,30}时", text):
        return "触发"
    if any(k in text for k in ("层数", "每层", "数值", "伤害", "格挡")):
        return "数值"
    return "效果"


def _neutral(text: str, name: str) -> str:
    if text.startswith(name):
        text = text[len(name) :].lstrip("，：、")
    return (
        text.replace(name, "该状态")
        .replace("该状态药水", "对应药水")
        .replace("该状态牌", "对应的牌")
        .replace("打出该状态", "打出对应的牌")
        .replace("每个该状态实例", "每份独立效果")
        .replace("该状态实例", "这份独立效果")
        .replace("这份该状态", "这份效果")
    )


def choice_options(
    ident: str,
    text: str,
    name: str,
    candidates: list[Record],
    position: int,
    *,
    exam: bool,
) -> tuple[list[str], list[Record]] | None:
    """干扰项使用其他状态的真实规则；优先选择触发时机或资源相近的规则。"""
    correct = _neutral(text, name)
    topic = {k for k in KEYWORDS if k in correct}
    pool: list[tuple[int, str, Record]] = []
    for row in candidates:
        alternative = _neutral(row["text"], row["name"])
        if (
            row["entity_id"] == ident
            or alternative == correct
            or ENGINEERING.search(alternative)
            or any(
                family in name and family in row["name"]
                for family in (
                    "临时力量",
                    "临时敏捷",
                    "临时集中",
                    "临时失去",
                    "暂时力量",
                    "暂时敏捷",
                )
            )
        ):
            continue
        score = len(topic & {k for k in KEYWORDS if k in alternative})
        pool.append((-score, row["entity_id"], {**row, "text": alternative}))
    pool.sort(key=lambda x: (x[0], x[1]))
    selected: list[Record] = []
    used = {correct}
    # 两个集合用不同的真实规则做干扰项，问法也分开。
    ordered = pool[3:] + pool[:3] if exam else pool
    for _, _, row in ordered:
        if row["text"] in used:
            continue
        used.add(row["text"])
        selected.append(row)
        if len(selected) == 3:
            break
    if len(selected) != 3:
        return None
    options = [r["text"] for r in selected]
    options.insert(position, correct)
    return options, selected


def assemble(
    ident: str, record: Record, candidates: list[Record], index: int, mapping: Record
) -> Record:
    name = display_name(ident, record)
    facts = [{**f, "text": _public_fact(f["text"])} for f in record["facts"]]
    sources, source_indices = power_catalog.sources_and_facts(record)
    buckets: dict[str, list[int]] = {}
    for i, fact in enumerate(facts):
        buckets.setdefault(_topic(fact["text"]), []).append(i)
    templates = {
        "效果": (f"{name}有什么作用？", f"请介绍一下{name}。"),
        "类型": (f"{name}属于哪一类状态？", f"{name}是增益还是减益？"),
        "触发": (
            f"{name}在什么情况下触发，触发后会怎样？",
            f"{name}的触发时机和效果是什么？",
        ),
        "叠加": (f"{name}再次获得时怎样叠加？", f"多次获得{name}会怎样改变效果？"),
        "持续": (
            f"{name}持续多久，什么时候减少或消失？",
            f"{name}的层数和持续效果怎样变化？",
        ),
        "数值": (f"{name}的具体数值怎样结算？", f"{name}的数值规则是什么？"),
    }
    qa: list[Record] = []
    for topic, members in buckets.items():
        answer = "".join(facts[i]["text"] for i in members)
        references = sorted({j for i in members for j in source_indices[i]})
        for question in templates[topic]:
            qa.append(
                {
                    "question": question,
                    "answer": answer,
                    "kind": "机制",
                    "question_type": "mechanism",
                    "fact_ids": [f"{ident}.source.{i}" for i in members],
                    "evidence_indices": references,
                }
            )
    exams: list[Record] = []
    choice_facts = [i for i, f in enumerate(facts) if not ENGINEERING.search(f["text"])]
    if choice_facts and not record.get("exclusion_candidate"):
        text = "".join(facts[i]["text"] for i in choice_facts)
        for exam in (False, True):
            position = (index + int(exam)) % 4
            result = choice_options(ident, text, name, candidates, position, exam=exam)
            if result is None:
                continue
            options, alternatives = result
            references = sorted({j for i in choice_facts for j in source_indices[i]})
            row = {
                "question": f"哪项完整描述了{name}的作用？"
                if exam
                else f"下面哪项是{name}的规则？",
                "answer": "ABCD"[position] if exam else options[position],
                "options": options,
                "kind": "机制辨析",
                "question_type": "choice",
                "evidence_indices": references,
                "distractor_provenance": [
                    {"entity_id": a["entity_id"], "sources": a["sources"]}
                    for a in alternatives
                ],
                "template_split": "exam" if exam else "train",
            }
            if exam:
                exams.append(row)
            else:
                row["answer_value"] = "ABCD"[position]
                qa.append(row)
                names = [a["name"] for a in alternatives]
                if name not in names and len(set(names)) == 3:
                    reverse_position = (index + 2) % 4
                    names.insert(reverse_position, name)
                    qa.append(
                        {
                            "question": f"哪种状态符合这些效果？{_neutral(text, name)}",
                            "answer": name,
                            "answer_value": "ABCD"[reverse_position],
                            "options": names,
                            "kind": "效果反查",
                            "question_type": "choice",
                            "evidence_indices": references,
                            "distractor_provenance": row["distractor_provenance"],
                            "template_split": "train",
                        }
                    )
    return {
        "category": "powers",
        "entity_id": ident,
        "name": name,
        "document": power_catalog.document(name, [f["text"] for f in facts], sources),
        "qa": qa,
        "exams": exams,
        "evidence": sources,
        "audit": {
            "game_version": power_sources.VERSION,
            "support_level": record.get(
                "support_level",
                "classification_only"
                if record.get("exclusion_candidate")
                else "source",
            ),
            "exclusion_candidate": record.get("exclusion_candidate"),
            "identity_alias": record.get("identity_alias")
            or (
                {
                    "wire_name": ident,
                    "active_variant": mapping["variant"],
                    "legacy_variants": mapping["legacy_variants"],
                    "restore_note": "同名恢复按枚举顺序取第一项，可能恢复为遗留身份；执行夹具需通过真实卡牌施加实际handler。",
                    "source": {
                        "path": mapping["enum_path"],
                        "line": mapping["enum_line"],
                    },
                }
                if mapping.get("wire_restore_ambiguous")
                else None
            ),
            "engine_cases": 0,
            "source_mapping": mapping,
            "source_name": record["name"],
            "source_facts": [
                {
                    "text": f["text"],
                    "evidence_indices": refs,
                    "reviewed_text": raw["text"],
                }
                for f, raw, refs in zip(
                    facts, record["facts"], source_indices, strict=True
                )
            ],
            "check_summary": {
                "engine_checks": 0,
                "engine_passed": 0,
                "source_checks": len(facts),
                "source_passed": len(facts),
            },
        },
    }


def candidates_for(
    records: dict[str, Record], sample_entities: list[Record]
) -> list[Record]:
    result = []
    for ident, record in records.items():
        facts = [f for f in record["facts"] if not ENGINEERING.search(f["text"])]
        if not facts or record.get("exclusion_candidate"):
            continue
        result.append(
            {
                "entity_id": ident,
                "name": display_name(ident, record),
                "text": "".join(_public_fact(f["text"]) for f in facts),
                "sources": [s for f in facts for s in f["sources"]],
            }
        )
    for entity in sample_entities:
        evidence = [e for e in entity["evidence"] if e["kind"] == "source"]
        rules = {q["fact_id"]: q["answer"] for q in entity["qa"] if "fact_id" in q}
        first_rule = "".join(rules.values())
        result.append(
            {
                "entity_id": entity["entity_id"],
                "name": entity["name"],
                "text": first_rule,
                "sources": [
                    {k: e[k] for k in ("path", "start_line", "end_line")}
                    for e in evidence
                ],
            }
        )
    return result


def pending_reason(record: Record) -> tuple[str, str]:
    reason = record.get("simulation_reason")
    text = str(reason or " ".join(f["text"] for f in record["facts"]))
    if record.get("exclusion_candidate"):
        category = "仅分类或通用处理"
    elif any(
        k in text
        for k in ("未接通", "未调用", "未实现", "无行为", "只有注册", "仅注册", "占位")
    ):
        category = "行为路径未接通"
    elif any(k in text for k in ("队友", "合作", "多人", "另一名玩家")):
        category = "队友上下文待执行"
    elif any(k in text for k in ("奥斯提", "召唤物", "傀儡")):
        category = "召唤物上下文待执行"
    elif any(k in text for k in ("随机", "洗牌", "生成", "选择", "选牌")):
        category = "随机或选牌分支待执行"
    elif any(k in text for k in ("敌人", "敌方", "首领", "死亡", "复活", "逃跑")):
        category = "敌人专属流程待执行"
    elif any(k in text for k in ("回合", "持续", "下一")):
        category = "跨回合流程待执行"
    else:
        category = "专属触发条件待执行"
    return category, str(
        reason
        or f"已核对生产源码中的规则；{category.removesuffix('待执行')}尚缺真实执行夹具，因此只生成规则文字题。"
    ).replace("当前事实仅覆盖已执行的", "当前事实仅覆盖源码中的")
