"""从已核对状态图组织敌人行为叙述；不建局，不改表格、Rust或实体事实。"""

from __future__ import annotations

import re
from typing import Any

from datagen.knowledge.batch2 import monster_rules as rules
from datagen.knowledge.batch2 import monster_source as source
from datagen.knowledge.batch2 import monster_text as text

Record = dict[str, Any]
_TRUE = {"always_true", "|_| true"}
_CHECKS = {
    "bowlbug_rock_is_off_balance": "检查是否已失去平衡",
    "fabricator_can_fabricate": "检查是否还能制造机器人",
    "frog_knight_should_charge": "检查是否改用甲虫冲锋",
    "knowledge_demon_curse_counter_lt_three": "检查知识诅咒的已用次数",
    "lagavulin_asleep": "检查是否仍在沉睡",
    "living_shield_alone": "检查是否还有存活同伴",
    "living_shield_has_allies": "检查是否还有存活同伴",
    "ovicopter_can_lay": "检查是否还能产卵",
    "queen_has_amalgam_died": "检查火炬头聚合体是否已经死亡",
    "test_subject_respawns_lt_two": "检查此前的复活次数",
    "two_tailed_rat_can_summon": "检查是否符合召唤增援的条件",
}


def _names(ident: str, graph: Record) -> dict[str, str]:
    names = {
        key: text.move_name(ident, key)
        for key, node in graph["nodes"].items()
        if node["type"] == "move"
    }
    if ident == "WATERFALL_GIANT":
        names.update(PRESSURIZE="增压（开场）", PRESSURE_UP="增压（循环）")
    return names


def _target(key: str, graph: Record, names: dict[str, str]) -> str:
    kind = graph["nodes"][key]["type"]
    return (
        names[key]
        if kind == "move"
        else "重新随机选招"
        if kind == "random"
        else "根据条件选择下一招"
    )


def _random_fact(key: str, graph: Record, names: dict[str, str]) -> str:
    branches = graph["nodes"][key]["branches"]
    total = sum(b["weight"] for b in branches)
    choices = []
    for branch in branches:  # 源顺序决定零权重兜底，不能排序。
        limits = []
        if branch["repeat"] == "CannotRepeat":
            limits.append("通常不连续使用")
        elif branch["repeat"] == "CanRepeatXTimes":
            limits.append(f"通常最多连续{branch['max_times']}次")
        elif branch["repeat"] == "UseOnlyOnce":
            limits.append("本场最多使用一次")
        if branch["cooldown"]:
            limits.append(f"使用后的{branch['cooldown']}次选招通常不再选它")
        choice = (
            _target(branch["target"], graph, names)
            + "为"
            + text.probability(branch["weight"] / total)
        )
        choices.append(choice + ("（" + "，".join(limits) + "）" if limits else ""))
    prefix = (
        "可召唤增援时"
        if key == "RAND_SUMMON"
        else "不可召唤增援时"
        if key == "RAND_NORMAL"
        else "各招均满足选择条件时"
    )
    return (
        prefix
        + "，"
        + "；".join(choices)
        + "。排除暂不可选的行动后，按剩余权重重新计算概率。"
    )


def _flow_lines(ident: str, graph: Record, verified: Record) -> set[str]:
    """只允许替换由旧渲染器生成的转移句，不碰能力或动作效果说明。"""
    raw_names = {
        key: text.move_name(ident, key)
        for key, node in graph["nodes"].items()
        if node["type"] == "move"
    }
    lines = set()
    for key, node in graph["nodes"].items():
        if node["type"] == "move":
            lines.add(
                raw_names[key]
                + "之后"
                + (
                    "继续使用同一招"
                    if node["next"] == key
                    else _target(node["next"], graph, raw_names)
                )
                + "。"
            )
        elif node["type"] == "random":
            fact = _random_fact(key, graph, raw_names)
            if fact not in verified["facts"]:
                raise ValueError(f"随机叙述与已有核对记录不一致：{ident}/{key}")
            lines.add(fact)
    lines.update(
        fact
        for fact in verified["facts"]
        if fact.startswith(("如果", "以上条件均不满足时"))
    )
    for key in graph["initial_literals"]:
        if key in raw_names:
            lines.add("单独登场时先使用" + raw_names[key] + "。")
    if ident == "WATERFALL_GIANT":
        lines.update(
            {
                "单独登场时先使用增压（开场）。",
                "增压（开场）和增压（循环）之后都使用践踏。",
                "压力炮之后使用增压（循环）。",
            }
        )
    return lines


def _opening(
    ident: str, graph: Record, original_lines: list[str], names: dict[str, str]
) -> tuple[list[str], str]:
    if graph["initial_literals"]:
        return list(graph["initial_literals"]), "开场"
    from datagen.knowledge.merged_v6_fix import rename_text

    facts = rules.source_rules(ident)["facts"]
    opening = next(
        (
            line
            for line in original_lines
            if (line in facts or rename_text(line, ident) in facts)
            and any(word in line for word in ("开场", "站位", "第一只"))
        ),
        "",
    )
    if opening:
        # 冻结事实里旧生成器写的招式名先按 id 改成官方名，再与招式名比对。
        opening = rename_text(opening, ident)
        # 通常开场优先于仅在复活时启用的起点；其余配置的原句原样保留。
        scope = opening.split("通常开场", 1)[-1] if "通常开场" in opening else opening
        candidates = [key for key in names if names[key] in scope]
        candidates.sort(
            key=lambda key: scope.index(names[key])
        )  # 文中出场顺序，非状态枚举排序。
        if "随机" in scope:
            candidates.extend(
                key for key, node in graph["nodes"].items() if node["type"] == "random"
            )
        if candidates:
            return candidates, "按上述出场配置，从对应动作开始"
    factory = source.bundle(ident)[0]["code"]
    # graph现有接口未收录三参数构造器的起点；只读取原生产代码中的字面值。
    for args in source.calls(factory, "new_with_combat"):
        if len(args) >= 2 and args[1].startswith('"'):
            initial = source.quoted(args[1])
            if ident == "FABRICATOR" and "CombatState::default()" in factory:
                # 工厂在空战斗上解析首次分支：0个存活敌人，开场进入制造随机表。
                branch = graph["nodes"][initial]["branches"][0]
                assert branch["condition"] == "fabricator_can_fabricate"
                return [branch["target"]], "开场"
            return [initial], "开场"
    # 花园幽灵鳗等工厂的出场配置仍完整保存在原实体Rust中；不以节点插入顺序猜首招。
    match = re.search(r"let initial = match slot\s*\{(.*?)\};", factory, re.DOTALL)
    if match:
        arms = re.findall(
            r'\w+::(First|Second|Third|Fourth)\s*=>\s*"([^"]+)"', match[1]
        )
        slots = {"First": "第1", "Second": "第2", "Third": "第3", "Fourth": "第4"}
        if arms:
            sentence = (
                "按出场配置，"
                + "；".join(
                    slots[slot] + "个位置从" + names[key] + "开始" for slot, key in arms
                )
                + "。"
            )
            return [key for _, key in arms], sentence
    raise ValueError(f"缺少可追溯的开场，不能按状态枚举猜测：{ident}")


def _narrative(
    graph: Record, names: dict[str, str], starts: list[str], opening: str
) -> str:
    """按开场深度优先叙述，只在实际分叉处分支，并明确循环回到哪里。"""
    nodes = graph["nodes"]
    expanded: set[str] = set()

    def checkpoint(key: str) -> str:
        node = nodes[key]
        if node["type"] == "conditional":
            return _CHECKS[
                next(
                    b["condition"]
                    for b in node["branches"]
                    if b["condition"] not in _TRUE
                )
            ]
        if key == "RAND_SUMMON":
            return "进行可召唤增援时的随机选择"
        if key == "RAND_NORMAL":
            return "进行不可召唤增援时的随机选择"
        return (
            "在"
            + "、".join(_target(b["target"], graph, names) for b in node["branches"])
            + "之间随机选择"
        )

    def walk(key: str, active: tuple[str, ...] = ()) -> list[str]:
        chain = []
        while nodes[key]["type"] == "move" and key not in expanded:
            expanded.add(key)
            chain.append(key)
            active += (key,)
            key = nodes[key]["next"]
        lead = ("使用" + "→".join(names[k] for k in chain)) if chain else ""
        if nodes[key]["type"] == "move":
            if key in active:
                if len(chain) == 1 and chain[0] == key:
                    return [lead + "，之后继续使用同一招。"]
                return [
                    lead
                    + ("，随后" if lead else "")
                    + "回到"
                    + names[key]
                    + "，继续这一循环。"
                ]
            return [
                lead
                + ("，随后" if lead else "")
                + "接回"
                + names[key]
                + "及其后续流程。"
            ]
        if key in expanded:
            return [
                lead
                + ("，随后" if lead else "")
                + "重新"
                + checkpoint(key)
                + "，按前述规则继续。"
            ]
        expanded.add(key)
        node = nodes[key]
        if node["type"] == "conditional":
            result = [
                lead
                + ("；" + names[chain[-1]] + "之后，" if chain else "")
                + "按以下优先级检查："
            ]
            for index, branch in enumerate(node["branches"]):
                condition = branch["condition"]
                if condition in _TRUE:
                    assert index == len(node["branches"]) - 1, (
                        "无条件回退不能越过源优先级"
                    )
                    prefix = "否则，"
                else:
                    phrase = rules.CONDITIONS[condition][0]
                    prefix = ("若" if index == 0 else "否则若") + phrase + "，则"
                child = walk(branch["target"], active)
                result.append("  " + prefix + child[0])
                result.extend("  " + line for line in child[1:])
            return result
        if node["type"] != "random":
            raise ValueError(f"未识别的状态类型：{node['type']}")
        result = [
            lead
            + ("；" + names[chain[-1]] + "之后，" if chain else "")
            + "进行随机选择：",
            "  " + _random_fact(key, graph, names),
        ]
        for branch in node["branches"]:
            child = walk(branch["target"], active)
            result.append("  选中该分支时，" + child[0])
            result.extend("  " + line for line in child[1:])
        return result

    paragraphs = []
    for key in starts:
        if key not in expanded:
            lines = walk(key)
            if not paragraphs and len(starts) == 1:
                prefix = opening + "："
            else:
                prefix = "以" + _target(key, graph, names) + "为起点，其后续为："
                if not paragraphs and opening.endswith("。"):
                    prefix = opening + "\n" + prefix
            paragraphs.append(prefix + "\n".join(lines))
    # 由死亡/受伤等能力切入的状态不能冒充开场；只描述其已有后继。
    for key, node in nodes.items():
        if key not in expanded:
            if node["type"] == "move":
                prefix = "若进入" + names[key] + "状态，其后续为："
            else:
                prefix = "若进入另一选招流程，其后续为："
            lines = walk(key)
            paragraphs.append(prefix + "\n".join(lines))
    return "\n".join(paragraphs)


def rewrite_document(entity: Record) -> str:
    """仅替换原散列行动转移段，其余中文说明、数字表及Rust逐字保持。"""
    ident = entity["entity_id"]
    document = entity["document"]
    marker = "\n\n| 生命／招式"
    if marker not in document:
        raise ValueError("敌人文档缺少冻结数值表边界")
    top, table = document.split(marker, 1)
    header, body = top.split("\n\n", 1)
    graph = source.graph(ident)
    verified = rules.source_rules(ident)
    removable = _flow_lines(ident, graph, verified)
    original = body.splitlines(keepends=True)
    positions = [i for i, line in enumerate(original) if line.rstrip("\n") in removable]
    if not positions:
        # 已完整人工叙述的18实体不追加等价逐边规则，避免重复或拆开既有触发说明。
        return document
    names = _names(ident, graph)
    starts, opening = _opening(ident, graph, body.splitlines(), names)
    replacement = _narrative(graph, names, starts, opening)
    output = []
    removed = set(positions)
    for i, line in enumerate(original):
        if i == positions[0]:
            output.append(replacement + "\n")
        if i not in removed:
            output.append(line)
    return header + "\n\n" + "".join(output).rstrip("\n") + marker + table
