"""从既有敌人位置／地图记录重写玩家问答；不改正文、闭卷题或数据产物。"""

from __future__ import annotations

import re
from collections import Counter
from functools import cache
from typing import Any

from datagen.knowledge.structure import world

_CN = {1: "一", 2: "二", 3: "三"}
_KINDS = {
    "weak": "弱小普通战斗",
    "strong": "强大普通战斗",
    "elite": "精英战斗",
    "boss": "首领战斗",
    "event": "事件战斗",
}


@cache
def _translate() -> Any:
    # 这里只复用实体中文映射，事实全部取自输入记录的编组、生成路径和原问答。
    return world._translator(world._catalog())


def _name(value: str) -> str:
    return world._zh(value, _translate())


def _item(
    question: str,
    answer: str,
    kind: str = "direct",
    answer_type: str = "explanation",
    value: Any = None,
) -> dict[str, Any]:
    qa = {
        "question": question,
        "answer": answer,
        "question_kind": kind,
        "answer_type": answer_type,
    }
    if value is not None:
        qa["format_answer"] = value
    return qa


def _number(
    question: str, value: float, kind: str = "direct", unit: str = ""
) -> dict[str, Any]:
    return _item(question, f"{value:g}{unit}。", kind, "number", value)


def _check_name_prompt(question: str, values: list[str]) -> None:
    if "还是" not in question and any(value in question for value in values):
        raise ValueError(f"短名称答案已写在题面，应换一个未给出的维度：{question}")


def _names(question: str, values: list[str], kind: str = "direct") -> dict[str, Any]:
    if not values:
        return _item(question, "没有。", kind)
    if len(values) > 40 or any(len(value) > 32 for value in values):
        return _item(question, "、".join(values) + "。", kind)
    _check_name_prompt(question, values)
    return _item(question, "、".join(values) + "。", kind, "names", values)


def _one(question: str, value: str, kind: str = "direct") -> dict[str, Any]:
    _check_name_prompt(question, [value])
    return _item(question, value + "。", kind, "name", value)


def _boolean(
    question: str, value: bool, kind: str = "boolean", detail: str = ""
) -> dict[str, Any]:
    short = "是" if value else "否"
    return _item(
        question,
        short + ("，" + detail if detail else "") + "。",
        kind,
        "boolean",
        short,
    )


def _groups(record: dict[str, Any]) -> list[tuple[str, list[int]]]:
    groups: list[tuple[str, list[int]]] = []
    for index, qa in enumerate(record["qa"]):
        if groups and groups[-1][0] == qa["answer"]:
            groups[-1][1].append(index)
        else:
            groups.append((qa["answer"], [index]))
    if len(groups) != record["metadata"]["facts"]:
        raise ValueError("原问答的事实分组与记录元数据不一致")
    return groups


def _attach(
    record: dict[str, Any],
    group: tuple[str, list[int]],
    suffix: str,
    qas: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len({q["question"] for q in qas}) != len(qas) or len(qas) < 10:
        raise ValueError(f"事实组问法不足或重复：{record['id']}/{suffix}")
    if sum(q["question_kind"] != "direct" for q in qas) * 10 < len(qas) * 4:
        raise ValueError(f"事实组缺少反查、比较或场景问题：{suffix}")
    for qa in qas:
        qa["fact_id"] = record["id"] + "/" + suffix
        qa["source_qa_indices"] = group[1].copy()
    return qas


def _roster_text(rosters: list[list[str]]) -> str:
    variants = {tuple(sorted(Counter(r).items())) for r in rosters}
    return "；或".join(
        "、".join(f"{_name(enemy)}×{count}" for enemy, count in variant)
        for variant in sorted(variants)
    )


def _chain(path: list[dict[str, Any]]) -> str:
    phrases = []
    for edge in path:
        parent, child = _name(edge["parent"]), _name(edge["child"])
        mechanism = edge["mechanism"]
        if mechanism == "summon":
            phrases.append(parent + "召唤" + child)
        elif mechanism == "death_spawn":
            phrases.append(parent + "死亡后出现" + child)
        elif mechanism == "death_respawn":
            phrases.append(parent + "死亡后重新出现")
        elif mechanism == "hatch_same_species":
            phrases.append(parent + "孵化")
        elif mechanism == "revive_same_species":
            phrases.append(parent + "复活")
        else:
            raise ValueError(f"未知生成行为：{mechanism}")
    return "，随后".join(phrases)


def _location(record: dict[str, Any], name: str) -> list[dict[str, Any]]:
    details = record["metadata"]["encounter_details"]
    acts = sorted({d["act"] for d in details})
    maps = list(dict.fromkeys(d["map_name"] for d in details))
    categories = list(dict.fromkeys(d["category_name"] for d in details))
    locations = list(
        dict.fromkeys(
            f"第{_CN[d['act']]}幕{d['map_name']}的{d['category_name']}" for d in details
        )
    )
    correction = "只在" + "、".join(locations) + "中出现"

    def check(question: str, value: bool, kind: str = "boolean") -> dict[str, Any]:
        return _boolean(question, value, kind, "" if value else correction)

    result = [
        _names(f"{name}会在哪几幕出现？", [f"第{_CN[a]}幕" for a in acts]),
        _names(f"想碰到{name}，可以去哪些地图？", maps),
        _names(f"哪些类型的战斗里可能遇到{name}？", categories),
        _names(f"为了避开{name}，需要留意哪些地图？", maps, "reverse"),
        check(f"{name}只在{maps[0]}出现吗？", len(maps) == 1),
        check(f"{name}都是首领吗？", all(d["category"] == "boss" for d in details)),
        check(
            f"普通战斗里也可能碰到{name}吗？",
            any(d["category"] in {"weak", "strong"} for d in details),
        ),
        check(
            f"如果这局没有进入精英房，就一定遇不到{name}吗？",
            all(d["category"] == "elite" for d in details),
            "scenario",
        ),
        check(f"{name}只属于一种战斗级别吗？", len(categories) == 1, "comparison"),
    ]
    result.extend(
        check(f"第{_CN[act]}幕能遇到{name}吗？", act in acts) for act in (1, 2, 3)
    )
    return result


def _detail(
    detail: dict[str, Any], enemy: str, name: str, peers: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    role = "“" + detail["encounter_name"] + "”遭遇"
    path = detail["generation_path"]
    action = _chain(path)
    participant_names = {
        name,
        *(_name(edge[key]) for edge in path for key in ("parent", "child")),
    }
    same_action_sources = {
        (d["map"], d["encounter"], d["category"])
        for d in peers
        if d["generation_path"] and _chain(d["generation_path"]) == action
    }
    omit_role = (
        bool(path)
        and detail["encounter_name"] in participant_names
        and len(same_action_sources) == 1
    )
    if path:
        ref = action + "时" if omit_role else f"在{role}中，{action}时"
        map_question = (
            f"第{_CN[detail['act']]}幕里，{action}时所在的战斗在哪张地图？"
            if omit_role
            else f"第{_CN[detail['act']]}幕里，想在{role}看到{action}，应该去哪张地图？"
        )
        act_question = (
            f"在{detail['map_name']}，{action}时所在的战斗属于第几幕？"
            if omit_role
            else f"在{detail['map_name']}的{role}中，{action}，这是第几幕？"
        )
        timing_question = (
            f"{action}发生在开战前，还是战斗中？"
            if omit_role
            else f"{role}里的{action}发生在开战前，还是战斗中？"
        )
        if detail["encounter_name"] in action:
            reverse_question = f"{ref}，在{detail['map_name']}应当留意哪种级别的战斗？"
            reverse_answer = detail["category_name"]
        else:
            reverse_question = (
                f"{action}这种情况会在{detail['map_name']}的哪场战斗中发生？"
            )
            reverse_answer = detail["encounter_name"]
    else:
        named_role = name in detail["encounter_name"]
        ref = f"在{role}中" if named_role else f"在有{name}的{role}中"
        map_question = (
            f"第{_CN[detail['act']]}幕的哪张地图会遇到{role}？"
            if named_role
            else f"第{_CN[detail['act']]}幕里，想在{role}看到{name}，应该去哪张地图？"
        )
        act_question = (
            f"在{detail['map_name']}遇到{role}，这是第几幕？"
            if named_role
            else f"在{detail['map_name']}的{role}中遇到{name}，这是第几幕？"
        )
        timing_question = (
            f"{role}的敌人属于开战编组，还是后来才出现？"
            if named_role
            else f"{role}里的{name}属于开战编组，还是后来才出现？"
        )
        target = role if named_role else role + "里的" + name
        reverse_question = f"想在{detail['map_name']}碰到{target}，应该留意哪类战斗？"
        reverse_answer = detail["category_name"]
    counts = [len(r) for r in detail["rosters"]]
    target_at_start = all(enemy in r for r in detail["rosters"])
    map_qa: dict[str, Any]
    if detail["map_name"] in map_question:
        roster_key = tuple(sorted(detail["rosters"][0]))
        matching_maps = list(
            dict.fromkeys(
                d["map_name"]
                for d in peers
                if d["act"] == detail["act"]
                and d["category"] == detail["category"]
                and d["generation_path"] == path
                and any(tuple(sorted(roster)) == roster_key for roster in d["rosters"])
            )
        )
        roster = _roster_text([detail["rosters"][0]])
        map_question = f"第{_CN[detail['act']]}幕里，开战编组为{roster}的{detail['category_name']}在哪张地图出现？"
        if path:
            map_question = f"开战编组为{roster}，随后{action}的{detail['category_name']}属于哪张地图？"
        map_qa = (
            _one(map_question, matching_maps[0])
            if len(matching_maps) == 1
            else _names(map_question, matching_maps)
        )
    else:
        map_qa = _one(map_question, detail["map_name"])
    return [
        _item(
            f"{ref}，开战时完整的敌人编组是什么？",
            _roster_text(detail["rosters"]) + "。",
        ),
        _one(f"{ref}，这场战斗属于哪一种级别？", detail["category_name"]),
        map_qa,
        _number(act_question, detail["act"]),
        _boolean(f"{ref}，这算一场精英战斗吗？", detail["category"] == "elite"),
        _boolean(f"{ref}，这是首领房里的战斗吗？", detail["category"] == "boss"),
        _boolean(
            f"{ref}，开战编组里就有{name}这种敌人吗？", target_at_start, "scenario"
        ),
        _boolean(
            f"{ref}，开战时一定只有一只敌人吗？",
            all(c == 1 for c in counts),
            "comparison",
        ),
        _number(f"{ref}，开战时的敌人最多有几只？", max(counts), "scenario", "只"),
        _number(f"{ref}，开战时的敌人最少有几只？", min(counts), "comparison", "只"),
        _one(
            reverse_question,
            reverse_answer,
            "reverse",
        ),
        _item(
            timing_question,
            "属于战斗中的行为。" if path else "属于开战编组。",
            "scenario",
        ),
    ]


def _generation(record: dict[str, Any], name: str) -> list[dict[str, Any]]:
    enemy = record["metadata"]["enemy_id"]
    details = record["metadata"]["encounter_details"]
    generated = [d for d in details if d["generation_path"]]
    incoming = {
        (d["generation_path"][-1]["parent"], d["generation_path"][-1]["mechanism"])
        for d in generated
    }
    parents = sorted({_name(parent) for parent, _ in incoming})
    methods = sorted(
        {world.MECHANISMS[mechanism].removeprefix("同种") for _, mechanism in incoming}
    )
    roots = sorted({_name(d["origin_enemy"]) for d in generated})
    has = bool(generated)
    without_initial = any(
        enemy not in roster for d in generated for roster in d["rosters"]
    )
    mechanism_text = (
        "；".join(
            _chain([{"parent": parent, "child": enemy, "mechanism": mechanism}])
            for parent, mechanism in sorted(incoming)
        )
        if has
        else "没有战斗内生成途径"
    )
    return [
        _names(f"{name}在战斗中重新出现，涉及哪些行为？", methods)
        if name in parents
        else _names(f"战斗中有哪些敌人能产生{name}？", parents),
        _names(f"{name}可以通过哪些战斗内行为出现？", methods),
        _item(f"{name}中途出现时，直接由谁通过什么行为产生？", mechanism_text + "。"),
        _boolean(f"{name}也能在战斗已经开始后出现吗？", has),
        _boolean(f"{name}完全没有战斗内生成、复活或孵化的途径吗？", not has),
        _boolean(
            f"其他种类的敌人能在战斗中产生{name}吗？",
            any(parent != enemy for parent, _ in incoming),
        ),
        _boolean(
            f"开战时没有{name}，以后还有可能靠敌人的行为出现吗？",
            without_initial,
            "scenario",
        ),
        _boolean(
            f"{name}是否存在通过召唤出现的途径？",
            any(
                e["mechanism"] == "summon"
                for d in generated
                for e in d["generation_path"]
            ),
        ),
        _item(
            f"{name}只能在开战时出现，还是也有中途生成或重新出现的情况？",
            "也会在中途生成或重新出现。" if has else "只能在开战时出现。",
            "comparison",
        ),
        _names(f"想防备{name}在战斗中再次出现，应留意哪些行为？", methods, "reverse")
        if name in roots
        else _names(
            f"想防备{name}在战斗中出现，应该留意哪些初始敌人？", roots, "reverse"
        ),
        _item(
            f"面对{name}，只看开战编组就够了，还是还要留意敌人的生成行为？",
            "还要留意生成行为。" if has else "看开战编组即可判断它是否在场。",
            "comparison",
        ),
    ]


def _quantity(
    details: list[dict[str, Any]], enemy: str, name: str
) -> list[dict[str, Any]]:
    weak = {
        r.count(enemy) for d in details if d["category"] == "weak" for r in d["rosters"]
    }
    strong = {
        r.count(enemy)
        for d in details
        if d["category"] == "strong"
        for r in d["rosters"]
    }
    if len(weak) != 1 or len(strong) != 1:
        raise ValueError("数量比较需要唯一的弱小与强大数量")
    a, b = next(iter(weak)), next(iter(strong))
    return [
        _number(f"弱小遭遇开战时有几只{name}？", a, unit="只"),
        _number(f"强大遭遇开战时有几只{name}？", b, unit="只"),
        _number(f"从弱小遭遇换成强大遭遇，{name}增加几只？", b - a, "comparison", "只"),
        _number(f"强大遭遇的{name}数量是弱小遭遇的多少倍？", b / a, "comparison", "倍"),
        _boolean(f"{name}会成群出现吗？", b > 1),
        _boolean(f"{name}只会单独出现吗？", a == b == 1),
        _boolean(f"看到两只{name}，这场一定是精英战斗吗？", False),
        _boolean(f"把两只{name}的遭遇当成弱小战斗，判断对吗？", a == 2),
        _number(
            f"先后打两场弱小遭遇，开战时合计有多少只{name}？", a * 2, "scenario", "只"
        ),
        _number(
            f"连打两场强大遭遇，开战时合计有多少只{name}？", b * 2, "scenario", "只"
        ),
        _one(
            f"哪一种普通战斗会让{name}两只一起出现？",
            "强大普通战斗" if b == 2 else "弱小普通战斗",
            "reverse",
        ),
    ]


def _enemy(
    record: dict[str, Any], groups: list[tuple[str, list[int]]]
) -> list[dict[str, Any]]:
    name = record["title"].removesuffix("的出现位置")
    metadata = record["metadata"]
    details = metadata["encounter_details"]
    expected = len(details) + 2 + (metadata["enemy_id"] == "Nibbit")
    if len(groups) != expected:
        raise ValueError("敌人原事实与逐条遭遇不一致")
    result = _attach(record, groups[0], "location", _location(record, name))
    for index, detail in enumerate(details, 1):
        path_key = (
            "/".join(
                e["parent"] + "." + e["mechanism"] + "." + e["child"]
                for e in detail["generation_path"]
            )
            or "initial"
        )
        suffix = "/".join(
            (
                "encounter",
                detail["map"],
                detail["category"],
                detail["encounter"],
                detail["origin_enemy"],
                path_key,
            )
        )
        result.extend(
            _attach(
                record,
                groups[index],
                suffix,
                _detail(detail, metadata["enemy_id"], name, details),
            )
        )
    result.extend(
        _attach(
            record, groups[len(details) + 1], "generation", _generation(record, name)
        )
    )
    if metadata["enemy_id"] == "Nibbit":
        result.extend(
            _attach(
                record,
                groups[-1],
                "quantity",
                _quantity(details, metadata["enemy_id"], name),
            )
        )
    return result


def _split(text: str, separator: str) -> list[str]:
    depth, start = 0, 0
    parts = []
    for index, char in enumerate(text):
        if char in "（(":
            depth += 1
        elif char in "）)":
            depth -= 1
        elif char == separator and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return [p for p in parts if p]


def _entries(text: str) -> list[dict[str, Any]]:
    entries = []
    for part in _split(text, "；"):
        depth, opening = 0, -1
        for index, char in enumerate(part):
            if char in "（(":
                if depth == 0:
                    opening = index
                depth += 1
            elif char in "）)":
                depth -= 1
        if opening < 0 or not part.endswith("）"):
            raise ValueError(f"遭遇编组无法解析：{part}")
        variants = []
        for variant in _split(part[opening + 1 : -1], "；"):
            monsters = []
            for value in _split(variant.removeprefix("或"), "、"):
                match = re.fullmatch(r"(.+)×(\d+)", value)
                if not match:
                    raise ValueError(f"敌人数目无法解析：{value}")
                monsters.append((match[1], int(match[2])))
            variants.append(monsters)
        entries.append(
            {
                "name": part[:opening],
                "variants": variants,
                "rosters": part[opening + 1 : -1],
            }
        )
    return entries


def _monster_names(entries: list[dict[str, Any]]) -> list[str]:
    return sorted(
        {
            name
            for entry in entries
            for variant in entry["variants"]
            for name, _ in variant
        }
    )


def _sizes(entry: dict[str, Any]) -> list[int]:
    return [sum(n for _, n in variant) for variant in entry["variants"]]


def _events(map_name: str, answer: str) -> list[dict[str, Any]]:
    names = answer.split("：", 1)[1].split("；", 1)[0].split("、")
    first, second = names[0], names[min(1, len(names) - 1)]
    return [
        _names(f"{map_name}可能出现哪些随机事件？", names),
        _number(f"{map_name}有多少种随机事件候选？", len(names), unit="种"),
        _boolean(f"在{map_name}有机会碰到“{first}”吗？", True),
        _one(
            f"{map_name}里的“{second}”属于随机事件还是普通遭遇？", "随机事件", "reverse"
        ),
        _boolean(f"{map_name}名单上的随机事件，每局都会全部出现吗？", False),
        _boolean(f"在{map_name}遇到随机事件，还会受到生命或金币条件影响吗？", True),
        _boolean(
            f"只要事件名字在{map_name}的候选里，就不用管它的牌组条件了吗？",
            False,
            "scenario",
        ),
        _boolean(
            f"{map_name}的事件候选数和一条路线必经的事件数相同吗？", False, "comparison"
        ),
        _boolean(f"在{map_name}，药水条件也可能影响事件能否出现吗？", True),
        _names(f"如果想在{map_name}找随机事件，应当认哪些事件名字？", names, "reverse"),
    ]


def _pool(
    map_name: str, kind: str, answer: str, pools: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    label = _KINDS[kind]
    entries = _entries(answer.split("：", 1)[1].removesuffix("。"))
    names = _monster_names(entries)
    sizes = [n for e in entries for n in _sizes(e)]
    first = entries[0]
    result = [
        _names(f"{map_name}的{label}里有哪些敌人？", names),
        _number(f"{map_name}有几种{label}遭遇？", len(entries), unit="种"),
        _number(f"{map_name}的{label}开战时最多有几只敌人？", max(sizes), unit="只"),
        _number(f"{map_name}的{label}开战时最少有几只敌人？", min(sizes), unit="只"),
        _boolean(
            f"{map_name}的{label}一定只有一只敌人吗？", all(n == 1 for n in sizes)
        ),
        _boolean(f"“{first['name']}”算{map_name}的{label}吗？", True),
        _boolean(f"在{map_name}遇到{names[0]}，有可能来自{label}吗？", True, "reverse"),
        _boolean(
            f"{map_name}的{label}中，各个遭遇开战时的敌人数量都相同吗？",
            len(set(sizes)) == 1,
            "comparison",
        ),
        _boolean(
            f"假如开战有{max(sizes) + 1}只敌人，还可能是{map_name}的{label}吗？",
            False,
            "scenario",
        ),
        _boolean(
            f"{map_name}的{label}开战时，敌人数量可能变化吗？", len(set(sizes)) > 1
        ),
    ]
    previous_variants: dict[tuple[tuple[str, int], ...], str] = {}
    for entry in entries:
        result.append(
            _item(
                f"{map_name}的“{entry['name']}”开战时可能有哪些完整敌人组合？",
                entry["rosters"] + "。",
            )
        )
        combination = "、".join(
            f"{name}×{count}" for name, count in entry["variants"][0]
        )
        roster_key = tuple(sorted(entry["variants"][0]))
        if roster_key in previous_variants:
            previous = previous_variants[roster_key]
            result.append(
                _boolean(
                    f"在{map_name}，“{entry['name']}”和“{previous}”都可能以{combination}开战吗？",
                    True,
                    "comparison",
                )
            )
            continue
        previous_variants[roster_key] = entry["name"]
        possible_names = list(
            dict.fromkeys(
                candidate["name"]
                for candidate in entries
                if any(
                    tuple(sorted(variant)) == roster_key
                    for variant in candidate["variants"]
                )
            )
        )
        copyable_name = any(candidate in combination for candidate in possible_names)
        if len(entry["variants"][0]) == 1:
            monster = entry["variants"][0][0][0]
            copyable_name |= any(monster in candidate for candidate in possible_names)
        if copyable_name:
            matching_kinds = [
                k
                for k, candidates in pools.items()
                if any(
                    tuple(sorted(variant)) == roster_key
                    for candidate in candidates
                    for variant in candidate["variants"]
                )
            ]
            human_combination = "、".join(
                ("一只" if count == 1 else f"{count}只") + name
                for name, count in entry["variants"][0]
            )
            if len(matching_kinds) == 1:
                result.append(
                    _one(
                        f"在{map_name}，开战编组只有{human_combination}的战斗是什么级别？",
                        _KINDS[matching_kinds[0]],
                        "reverse",
                    )
                )
            else:
                others = [_KINDS[k] for k in matching_kinds if k != kind]
                result.append(
                    _names(
                        f"在{map_name}的{label}里看到{human_combination}，其他哪些级别也有同样的开战编组？",
                        others,
                        "reverse",
                    )
                )
        else:
            ending = (
                "可能是哪场遭遇？" if len(possible_names) == 1 else "可能是哪些遭遇？"
            )
            question = f"在{map_name}的{label}中，开战编组为{combination}时{ending}"
            result.append(
                _one(question, possible_names[0], "reverse")
                if len(possible_names) == 1
                else _names(question, possible_names, "reverse")
            )
    return result


def _event_fights(map_name: str, answer: str) -> list[dict[str, Any]]:
    content = answer.split("：", 1)[1].split("。", 1)[0]
    entries = [] if content == "无" else _entries(content)
    names = [e["name"] for e in entries]
    result = [
        _names(f"{map_name}有哪些事件会自带战斗？", names),
        _number(f"{map_name}列出的事件自带战斗有几种？", len(entries), unit="种"),
        _names(f"{map_name}的事件战斗中可能有哪些敌人？", _monster_names(entries)),
        _boolean(f"{map_name}有事件自带的战斗吗？", bool(entries)),
        _boolean(f"{map_name}的事件战斗会占用普通遭遇池的名额吗？", False),
        _boolean(
            f"在{map_name}的事件里打了一仗，应该把它算成普通战斗吗？", False, "scenario"
        ),
        _boolean(
            f"{map_name}的事件自带战斗和精英遭遇是合在一起统计的吗？",
            False,
            "comparison",
        ),
        _item(
            f"想找{map_name}由事件引发的战斗，应看事件内容还是普通遭遇清单？",
            "看事件内容。",
            "reverse",
        ),
        _boolean(
            f"{map_name}随机事件的候选数量就是事件战斗数量吗？", False, "comparison"
        ),
        _boolean(
            f"如果{map_name}的事件触发了战斗，它就自动变成首领遭遇了吗？",
            False,
            "scenario",
        ),
    ]
    for entry in entries:
        result.append(
            _item(
                f"{map_name}的“{entry['name']}”事件开战时，敌人完整编组是什么？",
                entry["rosters"] + "。",
            )
        )
        result.append(
            _boolean(
                f"“{entry['name']}”在{map_name}触发的战斗会消耗普通遭遇吗？", False
            )
        )
    return result


def _exclusive(map_name: str, answer: str) -> list[dict[str, Any]]:
    names = answer.split("：", 1)[1].split("。", 1)[0].split("、")
    first = names[0]
    return [
        _names(f"哪些敌人只在{map_name}出现？", names),
        _number(f"{map_name}独有的敌人共有几种？", len(names), unit="种"),
        _boolean(f"{first}只在{map_name}出现吗？", True),
        _boolean(f"为了避开{map_name}的专属敌人，换张地图有用吗？", True, "scenario"),
        _boolean(f"{map_name}的专属敌人也会出现在别的地图吗？", False),
        _boolean(
            f"只在{map_name}出现、但要靠召唤才登场的敌人，也能算本图专属吗？", True
        ),
        _boolean(
            f"敌人只在{map_name}出现，却是死亡后生成的，会因此不算专属吗？",
            False,
            "scenario",
        ),
        _one(
            f"只在{map_name}遇得到的敌人，可以称为这张图的什么敌人？",
            "专属敌人",
            "reverse",
        ),
        _boolean(
            f"{map_name}的专属名单是否只允许开战时就已在场的敌人？", False, "comparison"
        ),
        _boolean(
            f"在{map_name}见到{first}后，能据此推断别的地图也有它吗？",
            False,
            "scenario",
        ),
    ]


def _ancients(map_name: str, answer: str) -> list[dict[str, Any]]:
    own = answer.split("：", 1)[1].split("；", 1)[0].split("。", 1)[0].split("、")
    shared = "达弗在第二、三幕之间只分配一次" in answer
    candidates = own + (["达弗"] if shared else [])
    first = own[0]
    result = [
        _names(f"在{map_name}可能见到哪些先古？", candidates),
        _names(f"{map_name}自身的先古候选是谁？", own),
        _number(f"不算跨幕分来的先古，{map_name}自身有几位候选？", len(own), unit="位"),
        _boolean(f"{map_name}的先古候选里有{first}吗？", True),
        _boolean(f"{map_name}一定能见到{first}吗？", len(candidates) == 1, "scenario"),
        _boolean(f"{map_name}会固定获得达弗这个先古候选吗？", False),
        _boolean(f"{map_name}的先古和随机事件是一起计数的吗？", False, "comparison"),
        _one(
            f"想在{map_name}找{first}，该看先古候选还是普通遭遇？",
            "先古候选",
            "reverse",
        ),
        _boolean(
            f"在{map_name}见到先古，就算走过一次随机事件了吗？", False, "scenario"
        ),
        _boolean(
            f"{map_name}的先古候选数量能直接当成随机事件数量吗？", False, "comparison"
        ),
    ]
    if shared:
        result.extend(
            [
                _boolean(f"{map_name}可能分到达弗吗？", True),
                _boolean("达弗在第二幕和第三幕会各分配一次吗？", False),
                _boolean(
                    "第二幕已经分到达弗，第三幕还能再分到他吗？", False, "scenario"
                ),
            ]
        )
    return result


def _count(map_name: str, counts: dict[str, int]) -> list[dict[str, Any]]:
    a, b = counts["weak"], counts["strong"]
    return [
        _number(f"{map_name}把弱小和强大普通遭遇加在一起有几种？", a + b, unit="种"),
        _number(f"{map_name}的强大普通遭遇比弱小多几种？", b - a, "comparison", "种"),
        _item(f"{map_name}的弱小与强大普通遭遇各有几种？", f"弱小{a}种，强大{b}种。"),
        _number(
            f"{map_name}强大普通遭遇的种类数是弱小的几倍？", b / a, "comparison", "倍"
        ),
        _boolean(f"{map_name}强大普通遭遇的候选比弱小多吗？", b > a),
        _boolean(f"{map_name}把弱小与强大普通遭遇合计时，也算进精英吗？", False),
        _boolean(
            f"只记下{b}种强大普通遭遇，会漏掉{map_name}的弱小遭遇吗？",
            a > 0,
            "scenario",
        ),
        _number(
            f"在{map_name}先数完{a}种弱小普通，再数{b}种强大普通，总计几种？",
            a + b,
            "scenario",
            "种",
        ),
        _one(f"{map_name}哪档普通战斗的候选有{b}种？", "强大普通战斗", "reverse"),
        _number(
            f"从{map_name}全部普通遭遇中去掉弱小部分，还剩几种？", b, "scenario", "种"
        ),
        _number(
            f"从{map_name}全部普通遭遇中去掉强大部分，还剩几种？", a, "scenario", "种"
        ),
    ]


def _map(
    record: dict[str, Any], groups: list[tuple[str, list[int]]]
) -> list[dict[str, Any]]:
    match = re.fullmatch(r"第(\d)幕(.+)的内容", record["title"])
    if not match or len(groups) != 9:
        raise ValueError("地图记录的九组原事实不完整")
    map_name = "第" + _CN[int(match[1])] + "幕" + match[2]
    result = _attach(record, groups[0], "events", _events(map_name, groups[0][0]))
    pools = {
        kind: _entries(groups[index][0].split("：", 1)[1].removesuffix("。"))
        for index, kind in enumerate(("weak", "strong", "elite", "boss"), 1)
    }
    for index, kind in enumerate(("weak", "strong", "elite", "boss"), 1):
        result.extend(
            _attach(
                record,
                groups[index],
                "pool/" + kind,
                _pool(map_name, kind, groups[index][0], pools),
            )
        )
    result.extend(
        _attach(
            record, groups[5], "event_fights", _event_fights(map_name, groups[5][0])
        )
    )
    result.extend(
        _attach(record, groups[6], "exclusive", _exclusive(map_name, groups[6][0]))
    )
    result.extend(
        _attach(record, groups[7], "ancients", _ancients(map_name, groups[7][0]))
    )
    result.extend(
        _attach(
            record, groups[8], "counts", _count(map_name, record["metadata"]["counts"])
        )
    )
    return result


def rewrite(record: dict[str, Any]) -> list[dict[str, Any]]:
    """只重写敌人位置和地图内容；fact_id和原问答索引作为导出元数据使用。"""
    category = record["category"]
    if category not in {"enemy_locations", "map_contents"}:
        raise ValueError(f"不支持的自然问答类别：{category}")
    groups = _groups(record)
    qas = (
        _enemy(record, groups)
        if category == "enemy_locations"
        else _map(record, groups)
    )
    exam_questions = {q["question"] for q in record["exam"]}
    if any(q["question"] in exam_questions for q in qas):
        raise ValueError("自然训练问法与闭卷题面重复")
    if len({q["question"] for q in qas}) != len(qas):
        raise ValueError(f"记录中的训练问法重复：{record['id']}")
    return qas
