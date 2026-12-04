"""第一批基础知识全量出题；只消费带来源的事实，不读取数据库或启动游戏。

``fact_indices`` 精确指向输入 facts：介绍、分类和效果复述不会把未问到的数值
算成覆盖。未知 key、不完整生命范围及未核实事实均可在 coverage_report 中追踪。
未识别变量不补值；描述仍有占位符时仅回退到身份和分类。输入无需覆盖全部进阶。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from collections import Counter
from typing import Any

from datagen.knowledge.generate import _choice_row, qa_row
from datagen.knowledge.prose import CHARACTERS, KEYWORDS, RARITIES, TYPES

Record = dict[str, Any]

# 两套措辞独立维护；模板名只进 metadata，不进入玩家题面。
TRAIN_TEMPLATES = {
    "introduction": "请向刚接触游戏的玩家介绍{name}。",
    "effect": "{name}{version}有什么效果？请用自己的话说明。",
    "identity": "{english}的中文名称是什么？",
    "attribute": "{name}的{attribute}是什么？",
    "number": "{context}{name}{version}{query}？",
    "keywords": "{name}{version}具有哪些关键词？它们的名称是什么？",
    "upgrade": "{context}{name}升级前后的{attribute}如何变化？",
    "upgrade_effect": "把{name}升级后，效果与原来有什么不同？",
    "hp_range": "在进阶{ascension}，{name}初次出现时的生命在什么范围内？",
    "hp_boundary": "进阶{ascension}的{name}初始生命可能是{candidate}吗？",
    "hp_values": "进阶{ascension}的{name}初始生命有哪些可能的数值？请完整列出。",
    "hp_change": "从进阶{before}升到进阶{after}，{name}的初始生命范围如何变化？",
    "reverse": "只考虑{candidates}。哪一个符合以下效果：{effect}",
    "unplayable": "{name}{version}能像普通卡牌一样主动打出吗？",
    "rule": "{name}{version}{query}吗？",
}
EXAM_TEMPLATES = {
    "introduction": "关于{name}，哪一项介绍符合游戏中的设定？",
    "effect": "不考虑其他加成，{name}{version}的完整效果是什么？",
    "identity": "游戏里中文称作{name}的{kind}，英文名称是什么？",
    "attribute": "关于{name}，它的{attribute}是哪一项？",
    "number": "{context}{name}{version}的{query}是多少？",
    "keywords": "列出{name}{version}的全部关键词名称；没有则回答“无”。",
    "upgrade": "{context}对比{name}的两个版本，升级后的{attribute}变化了多少？增加记正数，减少记负数。",
    "upgrade_effect": "请分别写出{name}原本和升级后的效果。",
    "hp_min": "进阶{ascension}时，{name}初始生命最低可以是多少？",
    "hp_max": "进阶{ascension}时，{name}初始生命最高可以是多少？",
    "hp_boundary": "判断下述说法是否成立：进阶{ascension}的{name}能以{candidate}点生命初次出现。",
    "hp_values": "请按从小到大的顺序写出{name}在进阶{ascension}时初始生命的全部可取值。",
    "hp_change": "{name}在进阶{after}的初始生命上限，比进阶{before}增加了多少？",
    "reverse": "以下选项中，哪个{kind}具有这段效果？{effect}",
    "unplayable": "判断正误：{name}{version}允许玩家主动打出。",
    "rule": "判断下述说法是否成立：{name}{version}{query}。",
}

KINDS = {"cards": "卡牌", "relics": "遗物", "potions": "药水", "monsters": "敌人"}
TARGETS = {
    "anyenemy": "单个敌人",
    "allenemies": "所有敌人",
    "self": "自身",
    "none": "无目标",
    "anyally": "单个友方",
    "randomenemy": "随机敌人",
}
# 明确登记语义；绝不把任意 fact.label 拼成问题。
NUMBERS = {
    "base_cost": ("能量费用", "需要多少点能量", "能量费用", "点能量"),
    "star_cost": ("星星费用", "需要多少颗星星", "星星费用", "颗星星"),
    "base_damage": ("伤害基础值", "伤害的基础值是多少", "伤害基础值", "点"),
    "calculated_damage": ("牌面伤害", "显示的伤害是多少", "显示伤害", "点"),
    "executed_damage": ("实际伤害", "实际造成多少点伤害", "实际伤害", "点"),
    "base_block": ("格挡基础值", "格挡的基础值是多少", "格挡基础值", "点"),
    "initial_block": ("初始格挡", "初次出现时拥有多少点格挡", "初始格挡", "点"),
    "block": ("格挡", "提供多少点格挡", "提供的格挡", "点"),
    "damage": ("伤害", "造成多少点伤害", "造成的伤害", "点"),
    "heal": ("治疗量", "基础治疗量是多少", "基础治疗量", "点"),
    "strength": ("力量", "提供多少点力量", "提供的力量", "点"),
    "dexterity": ("敏捷", "提供多少点敏捷", "提供的敏捷", "点"),
    "extra_draw": ("额外抽牌数", "额外抽几张牌", "额外抽牌张数", "张"),
    "generated_copies": ("复制数量", "生成几张自身的复制", "生成自身复制的张数", "张"),
    "echo_form": ("回响形态层数", "提供几层回响形态", "提供的回响形态层数", "层"),
    "strength_after_turn": (
        "回合结束后的力量",
        "在回合结束后还剩多少点力量",
        "回合结束后剩余力量",
        "点",
    ),
}
ATTRIBUTE_MAPS = {
    "character": ("所属角色", CHARACTERS),
    "rarity": ("稀有度", {**RARITIES, "quest": "任务"}),
    "type": ("类型", {**TYPES, "quest": "任务牌"}),
    "target": ("目标", TARGETS),
}
FACT_ATTRIBUTES = {"card_type": "type", "target_type": "target"}
KNOWN_FACT_KEYS = (
    set(NUMBERS)
    | set(FACT_ATTRIBUTES)
    | {
        "flags",
        "hp_min",
        "hp_max",
        "hp_values",
        "is_x_cost",
        "is_playable",
        "unplayable",
        "upgradable",
    }
)
# descriptions 只接受已经渲染的玩家文本，不展示 enum、变量或引擎源码。
_INTERNAL = re.compile(
    r"[{}]|\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b|\b(?:AnyEnemy|AllEnemies|base_damage|base_cost)\b"
)


def _rng(seed: int, value: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}/{value}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _identity(entity: Record) -> tuple[str, str, str]:
    return entity["category"], entity["id"], str(entity.get("character") or "shared")


def _entity_names(
    entities: list[Record],
) -> tuple[dict[tuple[str, str, str], str], list[Record]]:
    """按类别、角色、原生英文名依次消歧；无法区分时保留完整元数据报告。"""
    categories: dict[str, set[str]] = {}
    same_category = Counter((e["category"], e["name_zh"]) for e in entities)
    for entity in entities:
        categories.setdefault(entity["name_zh"], set()).add(entity["category"])
    names = {}
    for entity in entities:
        name = entity["name_zh"]
        if len(categories[name]) > 1:
            name += f"（{KINDS.get(entity['category'], '游戏实体')}）"
        if same_category[entity["category"], entity["name_zh"]] > 1:
            character = _translated(entity.get("character", "shared"), CHARACTERS)
            if character:
                name = f"{character}的{name}"
        names[_identity(entity)] = name
    counts = Counter(names.values())
    base_names = dict(names)
    missing_english: set[str] = set()
    for entity in entities:
        identity = _identity(entity)
        english = entity.get("name_en")
        if counts[names[identity]] <= 1:
            continue
        if (
            isinstance(english, str)
            and english.strip()
            and not _INTERNAL.search(english)
        ):
            names[identity] += f"（{english.strip()}）"
        else:
            missing_english.add(base_names[identity])
    counts = Counter(names.values())
    ambiguous = [
        {
            "category": e["category"],
            "entity_id": e["id"],
            "character": e.get("character", "shared"),
            "name_zh": e["name_zh"],
            "name_en": e.get("name_en"),
            "display_name": names[_identity(e)],
        }
        for e in entities
        if counts[names[_identity(e)]] > 1
        or base_names[_identity(e)] in missing_english
    ]
    return names, ambiguous


def _english_name(entity: Record) -> str:
    english = entity.get("name_en") or ""
    kind = KINDS.get(entity["category"], "游戏实体")
    character = _translated(entity.get("character", "shared"), CHARACTERS)
    prefix = f"{character}的" if character and character != "所有角色" else ""
    return f"{prefix}{kind}“{english}”"


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _has_number(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_number(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_number(item) for item in value)
    return _number(value)


def _verified(fact: Record) -> bool:
    return (
        bool(fact.get("source"))
        and fact.get("verified") is not False
        and fact.get("status") not in {"unverified", "pending", "unresolved"}
    )


def _translated(value: Any, mapping: dict[str, str]) -> str | None:
    if not isinstance(value, str):
        return None
    if value in mapping.values():
        return value
    return mapping.get(value.lower())


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or _INTERNAL.search(value):
        return ""
    return " ".join(value.split()).rstrip("。") + "。"


def _description(entity: Record, variant: str = "base") -> str:
    if entity.get("description_kind") == "scope_summary":
        return ""
    # 已知该卡战斗预览与实值不同，不将描述中的预览数字写成教学答案。
    if entity["id"] == "SQUEEZE":
        return ""
    metadata = entity.get("metadata", {})
    if any(
        item.get("lang") == "zhs" and item.get("variant", "base") == variant
        for item in metadata.get("description_omissions", [])
    ):
        return ""
    descriptions = entity.get("descriptions", {}).get("zhs", {})
    return (
        _text(descriptions.get(variant))
        if isinstance(descriptions, dict)
        else _text(descriptions)
    )


def _keyword(entity: Record, value: Any) -> str | None:
    mapping = dict(KEYWORDS)
    for key, name in entity.get("metadata", {}).get("keyword_names_zh", {}).items():
        if isinstance(name, str) and re.fullmatch(r"[\u4e00-\u9fff]+", name):
            mapping[key.lower()] = name
    return _translated(value, mapping)


def _bool_field(entity: Record, key: str, variant: str) -> bool | None:
    for fact in entity.get("facts", []):
        if (
            fact["key"] == key
            and fact.get("variant", "base") == variant
            and _verified(fact)
            and type(fact.get("value")) is bool
        ):
            return fact["value"]
    value = entity.get(key)
    if isinstance(value, dict):
        value = value.get(variant)
    return value if type(value) is bool else None


def _can_upgrade(entity: Record) -> bool:
    explicit = entity.get("can_upgrade")
    if type(explicit) is bool:
        return explicit
    upgradable = _bool_field(entity, "upgradable", "base")
    if upgradable is not None:
        return upgradable
    if str(entity.get("type", "")).lower() in {"curse", "status", "quest"}:
        return False
    metadata = entity.get("metadata", {})
    native = metadata.get("native_pod", {}).get("base", {}).get("upgradable")
    if type(native) is bool:
        return native
    legal = metadata.get("legal_variants")
    if isinstance(legal, list):
        return "base" in legal and "upgraded" in legal
    # 工厂能构造 upgraded 数值或两态描述不同均不证明游戏允许升级。
    return False


def _cost_rule(entity: Record, fact: Record) -> str | None:
    variant = fact.get("variant", "base")
    flags = [
        flag
        for item in entity.get("facts", [])
        if item["key"] == "flags"
        and item.get("variant", "base") == variant
        and _verified(item)
        for flag in item.get("value", [])
    ]
    if (
        any(str(flag).lower() == "unplayable" for flag in flags)
        or _bool_field(entity, "unplayable", variant) is True
        or _bool_field(entity, "is_playable", variant) is False
    ):
        return "不能主动打出"
    if _bool_field(entity, "is_x_cost", variant) is True:
        return "X费"
    return None


def _version(entity: Record, fact: Record) -> str:
    if entity["category"] != "cards":
        return ""
    return "升级后" if fact.get("variant") == "upgraded" else "未升级时"


def _context(fact: Record) -> str:
    """保留可读条件；来源/实现说明不能变成题目条件。"""
    scope = fact.get("question_scope", fact.get("scope"))
    source = fact.get("source", {})
    if (
        scope
        == "v0.111.0生效Rust生产定义；不作为执行观测。具体语义及版本依据见source。"
        and source.get("evidence_kind") == "production_definition"
        and source.get("game_version") == "v0.111.0"
        and source.get("sources")
    ):
        return "按卡牌基础效果，"
    if not scope:
        return "没有其他加成时，"
    if not isinstance(scope, str) or _INTERNAL.search(scope):
        return ""
    # facts.py 的固定基准场景转换成玩家语言；其他场景原样保留其条件。
    if "无其他手牌" in scope and "本回合未弃牌" in scope:
        return "没有其他加成、手中没有其他牌且本回合尚未弃牌时，"
    if re.search(
        r"Rust|probe|dispatch|POD|源码|分派|夹具|原生观测|生产代码",
        scope,
        re.IGNORECASE,
    ):
        return ""
    return f"在以下条件下：{scope.rstrip('。')}。"


def _condition_key(fact: Record) -> str:
    """比较全部条件维度；来源、值与版本不属于场景条件。"""
    excluded = {"key", "label", "value", "variant", "source", "verified", "status"}
    return json.dumps(
        {key: value for key, value in fact.items() if key not in excluded},
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )


def _semantic_families(text: str) -> set[str]:
    patterns = {
        "strength": r"strength|力量",
        "block": r"block|格挡",
        "heal": r"heal|治疗|(?:恢复|回复).{0,6}生命",
        "damage": r"damage|enemy_hp_delta|伤害",
    }
    return {
        key
        for key, pattern in patterns.items()
        if re.search(pattern, text, re.IGNORECASE)
    }


def _fact_semantic_conflicts(fact: Record) -> list[Record]:
    expected = _semantic_families(str(fact["key"]))
    if not expected:
        return []
    issues = []
    for field, text in (
        ("label", fact.get("label", "")),
        ("source.field", fact.get("source", {}).get("field", "")),
    ):
        actual = _semantic_families(str(text))
        if actual and not actual.intersection(expected):
            issues.append(
                {"field": field, "expected": sorted(expected), "actual": sorted(actual)}
            )
    return issues


def _fact_reason(entity: Record, fact: Record) -> str | None:
    if not _verified(fact):
        return "unverified_or_missing_source"
    key, value = fact["key"], fact["value"]
    if _fact_semantic_conflicts(fact):
        return "semantic_field_mismatch"
    if (
        key in NUMBERS
        and _number(value)
        and any(
            other is not fact
            and _number(other.get("value"))
            and other["key"] == key
            and other.get("variant", "base") == fact.get("variant", "base")
            and _condition_key(other) == _condition_key(fact)
            and _verified(other)
            and other["value"] != value
            for other in entity.get("facts", [])
        )
    ):
        return "conflicting_values"
    if entity["id"] == "DOWSING" and (
        key in NUMBERS or key in {"flags", "is_playable", "unplayable", "is_x_cost"}
    ):
        return "dowsing_not_a_playable_attack"
    if (
        fact.get("variant") == "upgraded"
        and entity["category"] == "cards"
        and not _can_upgrade(entity)
    ):
        return "not_upgradable"
    if entity["id"] == "SQUEEZE" and key in {
        "base_damage",
        "calculated_damage",
        "damage",
    }:
        return "squeeze_preview_not_execution"
    if key in NUMBERS:
        if not _number(value):
            return "non_numeric_value"
        # 原生 POD 的默认零不证明该牌有对应效果，也不代表动态计算的牌面值。
        # 保守跳过这两个零字段；0费、效果数值0和生命边界不受此规则影响。
        if key in {"base_damage", "base_block"} and value == 0:
            return "non_display_pod_zero"
        if key == "initial_block" and (
            type(fact.get("ascension")) is not int or not 0 <= fact["ascension"] <= 10
        ):
            return "invalid_ascension"
        if key == "base_cost":
            rule = _cost_rule(entity, fact)
            if value < 0 and not rule:
                return "unknown_cost_semantics"
            if value >= 0 and rule == "不能主动打出":
                return "unplayable_cost_not_actionable"
        if key in {"executed_damage", "strength_after_turn"} and not (
            fact.get("question_scope") or fact.get("scope")
        ):
            return "missing_action_scope"
        if (fact.get("scope") or fact.get("question_scope")) and not _context(fact):
            return "unreadable_scope"
        return None
    if key in {"is_x_cost", "is_playable", "unplayable", "upgradable"}:
        return None if type(value) is bool else "non_boolean_value"
    if key == "hp_values":
        if (
            not isinstance(value, list)
            or not value
            or any(type(item) is not int or item < 0 for item in value)
            or len(set(value)) != len(value)
            or type(fact.get("ascension")) is not int
            or not 0 <= fact["ascension"] <= 10
        ):
            return "invalid_hp_values"
        return None
    if key in {"hp_min", "hp_max"}:
        if (
            type(value) is not int
            or value < 0
            or type(fact.get("ascension")) is not int
            or not 0 <= fact["ascension"] <= 10
        ):
            return "invalid_hp_bound"
        return None
    if key in FACT_ATTRIBUTES:
        mapping = ATTRIBUTE_MAPS[FACT_ATTRIBUTES[key]][1]
        return None if _translated(value, mapping) else "unknown_attribute_value"
    if key == "flags":
        if not isinstance(value, list) or any(
            _keyword(entity, flag) is None for flag in value
        ):
            return "unknown_keyword"
        return None
    return "unknown_key"


class _Builder:
    def __init__(self, seed: int):
        self.seed = seed
        self.qa: list[Record] = []
        self.exam: list[Record] = []

    def add(
        self,
        entity: Record,
        split: str,
        template: str,
        *,
        name: str,
        answer: Any,
        explanation: str = "",
        facts: tuple[int, ...] = (),
        short: str | None = None,
        options: list[str] | None = None,
        suffix: str = "",
        **values: Any,
    ) -> None:
        patterns = TRAIN_TEMPLATES if split == "train" else EXAM_TEMPLATES
        question = patterns[template].format(name=name, **values)
        identity = "/".join(_identity(entity))
        key = f"full/{template}/{suffix}"
        sources = [entity["facts"][i]["source"] for i in facts]
        if not sources:
            sources = [
                entity.get("metadata_source")
                or {"kind": "entity_record", "entity_id": entity["id"]}
            ]
        row: Record
        if split == "train":
            row = qa_row(
                f"qa/{identity}/{key}",
                entity,
                question,
                explanation or str(answer),
                sources,
                template,
                answer,
            )
            row["metadata"].update(short_eligible=short, answer_format="natural")
            self.qa.append(row)
        else:
            if options and len(set(options) - {str(answer)}) >= 3:
                row = _choice_row(
                    entity,
                    key + f"/{self.seed}",
                    question,
                    str(answer),
                    options,
                    template,
                    sources,
                )
                row["id"] = f"exam/{identity}/{key}"
            else:
                row = {
                    "id": f"exam/{identity}/{key}",
                    "category": entity["category"],
                    "entity_id": entity["id"],
                    "character": entity.get("character", "shared"),
                    "question_type": template,
                    "question": question,
                    "answer": answer,
                    "metadata": {"answer_sources": sources, "template_split": "exam"},
                }
            self.exam.append(row)
        if split == "train" and short == "name" and len(str(answer)) > 32:
            row["metadata"]["short_eligible"] = None
        if template in {"upgrade", "hp_change"} and "choices" not in row:
            row["metadata"]["answer_policy"] = "calculation_last_line"
            if split == "train":
                row["metadata"].update(short_eligible=None, answer_format="natural")
            if split == "exam":
                row["answer_type"] = "number"
                row["question"] += "\n请先写算式与推导，最后一行只写数字结果。"
            elif template == "hp_change":
                old, new = [
                    entity["facts"][i]["value"]
                    for i in facts
                    if entity["facts"][i]["key"] == "hp_max"
                ]
                row["completion"][0]["content"] = (
                    f"生命上限差值 = {new} - {old} = {answer}。\n{explanation}\n{answer}"
                )
        row["metadata"].update(
            game_version=entity.get("game_version", "v0.111.0"),
            category=entity["category"],
            entity_id=entity["id"],
            character=entity.get("character", "shared"),
            template_id=f"full/{split}/{template}",
            fact_indices=list(facts),
        )

    def short_formats(self) -> None:
        eligible = [row for row in self.qa if row["metadata"]["short_eligible"]]
        rng = _rng(self.seed, "short_formats")
        rng.shuffle(eligible)
        for row in eligible[: round(len(self.qa) * 0.3)]:
            metadata = row["metadata"]
            value, kind = metadata["answer_value"], metadata["short_eligible"]
            # JSON 只包装一个真正短的标量，不包装解释、关键词列表或介绍段落。
            formats = [kind, "json"]
            if kind == "boolean":
                formats.append("choice")
            chosen = rng.choice(formats)
            if chosen == "json":
                instruction = "只输出一个 JSON 对象，唯一字段为“答案”。"
                completion = json.dumps(
                    {"答案": value}, ensure_ascii=False, allow_nan=False
                )
            elif chosen == "boolean":
                instruction, completion = "只回答“是”或“否”。", "是" if value else "否"
            elif chosen == "choice":
                instruction = "只回答选项字母：A. 是；B. 否。"
                completion = "A" if value else "B"
            elif chosen == "number":
                instruction, completion = "只回答数字，不加单位。", str(value)
            else:
                instruction, completion = "只回答名称。", str(value)
            row["prompt"][1]["content"] += "\n" + instruction
            row["completion"][0]["content"] = completion
            metadata["answer_format"] = chosen


def _attributes(entity: Record) -> dict[str, str]:
    result = {}
    for field, (_, mapping) in ATTRIBUTE_MAPS.items():
        value = _translated(entity.get(field), mapping)
        if value:
            result[field] = value
    return result


def _basic(
    builder: _Builder, entity: Record, name: str, *, identity_train: bool = True
) -> None:
    attrs = _attributes(entity)
    kind = KINDS.get(entity["category"], "游戏实体")
    intro = f"{name}是{attrs.get('type', kind)}。"
    if "character" in attrs:
        intro += f"适用角色为{attrs['character']}。"
    if "rarity" in attrs:
        intro += f"稀有度为{attrs['rarity']}。"
    effect = _description(entity)
    intro += effect
    builder.add(entity, "train", "introduction", name=name, answer=intro)
    # 至少一条闭卷；中英文名称均来自输入，缺英文时问已知分类或类别。
    english = entity.get("name_en")
    if english and isinstance(english, str) and not _INTERNAL.search(english):
        if identity_train:
            builder.add(
                entity,
                "train",
                "identity",
                name=name,
                english=_english_name(entity),
                answer=name,
                explanation=f"它的中文名称是{name}。",
                short="name",
            )
        builder.add(entity, "exam", "identity", name=name, kind=kind, answer=english)
    else:
        builder.add(
            entity, "exam", "attribute", name=name, attribute="类别", answer=kind
        )
    for field, value in attrs.items():
        label, mapping = ATTRIBUTE_MAPS[field]
        for split in ("train", "exam"):
            builder.add(
                entity,
                split,
                "attribute",
                name=name,
                attribute=label,
                answer=value,
                explanation=f"{name}的{label}是{value}。",
                short="name",
                options=list(dict.fromkeys(mapping.values())),
                suffix=field,
            )
    for variant in (
        ("base", "upgraded")
        if entity["category"] == "cards" and _can_upgrade(entity)
        else ("base",)
    ):
        desc = _description(entity, variant)
        if desc:
            for split in ("train", "exam"):
                builder.add(
                    entity,
                    split,
                    "effect",
                    name=name,
                    version=_version(entity, {"variant": variant}),
                    answer=desc,
                    suffix=variant,
                )
    upgraded = (
        _description(entity, "upgraded")
        if entity["category"] == "cards" and _can_upgrade(entity)
        else ""
    )
    if effect and upgraded:
        for split in ("train", "exam"):
            builder.add(
                entity,
                split,
                "upgrade_effect",
                name=name,
                answer=f"升级前：{effect}升级后：{upgraded}",
            )


def _numeric_terms(entity: Record, fact: Record) -> tuple[str, str, str, str]:
    label, train, exam, unit = NUMBERS[fact["key"]]
    if fact["source"].get("evidence_kind") != "production_definition":
        return label, train, exam, unit
    # 生产参数的接受者与触发时点不可被通用“提供”问法抹掉。
    labels = {
        ("BLAZE", "strength"): "给予另一名玩家的力量",
        ("COORDINATE", "strength"): "本回合给予其他玩家的力量",
        ("DEMON_FORM", "strength"): "每次在自己回合开始时获得的力量",
        ("RUPTURE", "strength"): "每次在自己回合失去生命时获得的力量",
        ("FADE", "dexterity"): "本回合给予另一名玩家的敏捷",
        ("SPUR", "heal"): "对奥斯提的基础治疗量",
        ("CACOPHONY", "damage"): "每次抽牌计数触发时对随机敌人造成的基础伤害",
    }
    label = labels.get((entity["id"], fact["key"]), label + "效果参数")
    return label, label + "是多少", label, unit


def _question_context(fact: Record) -> str:
    context = _context(fact)
    if type(fact.get("ascension")) is int:
        context = f"在进阶{fact['ascension']}，" + context
    return context


def _numeric(
    builder: _Builder, entity: Record, name: str, index: int, fact: Record
) -> None:
    key, value = fact["key"], fact["value"]
    label, train_query, exam_query, unit = _numeric_terms(entity, fact)
    version = _version(entity, fact)
    context = _question_context(fact)
    common: Record = {
        "name": name,
        "version": version,
        "context": context,
        "facts": (index,),
        "suffix": str(index),
    }
    if key == "base_cost" and value < 0:
        answer = _cost_rule(entity, fact)
        builder.add(
            entity,
            "train",
            "number",
            query="采用什么费用规则",
            answer=answer,
            explanation=f"{name}{version}{'采用X费' if answer == 'X费' else '不能主动打出'}。",
            **common,
        )
        builder.add(
            entity,
            "exam",
            "attribute",
            name=name,
            attribute="费用规则",
            answer=answer,
            facts=(index,),
            suffix=str(index),
            options=["X费", "不能主动打出", "固定1费", "固定2费"],
        )
        return
    builder.add(
        entity,
        "train",
        "number",
        query=train_query,
        answer=value,
        explanation=f"{name}{version}的{label}为{value}{unit}。",
        short="number",
        **common,
    )
    builder.add(entity, "exam", "number", query=exam_query, answer=value, **common)


def _facts(builder: _Builder, entity: Record, name: str) -> None:
    accepted: dict[tuple[str, str], dict[str, tuple[int, Record]]] = {}
    for index, fact in enumerate(entity["facts"]):
        if _fact_reason(entity, fact):
            continue
        key, value = fact["key"], fact["value"]
        variant = fact.get("variant", "base")
        if key in NUMBERS:
            _numeric(builder, entity, name, index, fact)
            accepted.setdefault((key, _condition_key(fact)), {})[variant] = index, fact
        elif key in FACT_ATTRIBUTES:
            field = FACT_ATTRIBUTES[key]
            label, mapping = ATTRIBUTE_MAPS[field]
            for split in ("train", "exam"):
                builder.add(
                    entity,
                    split,
                    "attribute",
                    name=name + _version(entity, fact),
                    attribute=label,
                    answer=_translated(value, mapping),
                    explanation=f"它属于{_translated(value, mapping)}。",
                    short="name",
                    facts=(index,),
                    options=list(dict.fromkeys(mapping.values())),
                    suffix=str(index),
                )
        elif key in {"is_x_cost", "is_playable", "unplayable", "upgradable"}:
            query = {
                "is_x_cost": "采用X费用",
                "is_playable": "可以主动打出",
                "unplayable": "具有不能主动打出的限制",
                "upgradable": "可以升级",
            }[key]
            for split in ("train", "exam"):
                builder.add(
                    entity,
                    split,
                    "rule",
                    name=name,
                    version=_version(entity, fact) if key != "upgradable" else "",
                    query=query,
                    answer=value,
                    explanation=f"{'是' if value else '否'}，它{'符合' if value else '不符合'}“{query}”这一说法。",
                    short="boolean",
                    facts=(index,),
                    suffix=str(index),
                )
        elif key == "flags":
            keywords = [_keyword(entity, flag) for flag in value]
            answer = "、".join(str(flag) for flag in keywords) or "无"
            for split in ("train", "exam"):
                builder.add(
                    entity,
                    split,
                    "keywords",
                    name=name,
                    version=_version(entity, fact),
                    answer=answer,
                    explanation=f"它的关键词有{answer}。"
                    if keywords
                    else "它没有关键词。",
                    facts=(index,),
                    suffix=str(index),
                )
            if any(str(flag).lower() == "unplayable" for flag in value):
                for split in ("train", "exam"):
                    builder.add(
                        entity,
                        split,
                        "unplayable",
                        name=name,
                        version=_version(entity, fact),
                        answer=False,
                        explanation="不能。它具有不能打出的限制。",
                        short="boolean",
                        facts=(index,),
                        suffix=str(index),
                    )
    if entity["category"] != "cards" or not _can_upgrade(entity):
        return
    for (key, condition), pair in accepted.items():
        before, after = pair.get("base"), pair.get("upgraded")
        if not before or not after:
            continue
        label, _, _, unit = _numeric_terms(entity, before[1])
        old, new = before[1]["value"], after[1]["value"]
        if old < 0 or new < 0:
            continue
        indices = (before[0], after[0])
        suffix = key + "/" + hashlib.sha256(condition.encode()).hexdigest()[:12]
        builder.add(
            entity,
            "train",
            "upgrade",
            name=name,
            attribute=label,
            context=_question_context(before[1]),
            answer=new - old,
            explanation=f"升级差值 = {new} - {old} = {new - old}。\n升级前为{old}{unit}，升级后为{new}{unit}。\n{new - old}",
            facts=indices,
            suffix=suffix,
        )
        builder.add(
            entity,
            "exam",
            "upgrade",
            name=name,
            attribute=label,
            context=_question_context(before[1]),
            answer=new - old,
            facts=indices,
            suffix=suffix,
        )


def _hp(builder: _Builder, entity: Record, name: str) -> None:
    bounds: dict[int, dict[str, tuple[int, Record]]] = {}
    for index, fact in enumerate(entity["facts"]):
        if fact["key"] in {"hp_min", "hp_max"} and not _fact_reason(entity, fact):
            bounds.setdefault(fact["ascension"], {})[fact["key"]] = index, fact
    # 只要存在 hp_values，就不从 min/max 推断中间整数可取；未核实集合亦如此。
    discrete = {
        fact.get("ascension") for fact in entity["facts"] if fact["key"] == "hp_values"
    }
    for index, fact in enumerate(entity["facts"]):
        if fact["key"] != "hp_values" or _fact_reason(entity, fact):
            continue
        values = sorted(fact["value"])
        pair = bounds.get(fact["ascension"], {})
        if ("hp_min" in pair and pair["hp_min"][1]["value"] != values[0]) or (
            "hp_max" in pair and pair["hp_max"][1]["value"] != values[-1]
        ):
            continue
        for split in ("train", "exam"):
            builder.add(
                entity,
                split,
                "hp_values",
                name=name,
                ascension=fact["ascension"],
                answer=values,
                explanation="初始生命的可取值为"
                + "、".join(map(str, values))
                + "点；仅这些数值可以出现。",
                facts=(index,),
                suffix=str(index),
            )
    complete: dict[int, tuple[int, int, tuple[int, ...]]] = {}
    for ascension, pair in sorted(bounds.items()):
        lo, hi = pair.get("hp_min"), pair.get("hp_max")
        if lo and hi and lo[1]["value"] > hi[1]["value"]:
            continue
        for key, (index, fact) in pair.items():
            label = "初始生命下限" if key == "hp_min" else "初始生命上限"
            builder.add(
                entity,
                "train",
                "number",
                name=name,
                version="",
                context=f"在进阶{ascension}，",
                query=f"{label}是多少",
                answer=fact["value"],
                explanation=f"{label}为{fact['value']}点。",
                facts=(index,),
                short="number",
                suffix=str(index),
            )
            builder.add(
                entity,
                "exam",
                key,
                name=name,
                ascension=ascension,
                answer=fact["value"],
                facts=(index,),
                suffix=str(index),
            )
        if not lo or not hi or ascension in discrete:
            continue
        low, high, indices = lo[1]["value"], hi[1]["value"], (lo[0], hi[0])
        complete[ascension] = low, high, indices
        builder.add(
            entity,
            "train",
            "hp_range",
            name=name,
            ascension=ascension,
            answer=f"{low}—{high}",
            explanation=f"初始生命可以在{low}至{high}点之间，包含两个端点。",
            facts=indices,
            suffix=str(ascension),
        )
        # 范围内端点与紧邻范围外的整数各一题，答案不过度偏向“否”。
        for candidate in (low, high + 1):
            valid = low <= candidate <= high
            for split in ("train", "exam"):
                builder.add(
                    entity,
                    split,
                    "hp_boundary",
                    name=name,
                    ascension=ascension,
                    candidate=candidate,
                    answer=valid,
                    explanation=f"{'可以' if valid else '不可以'}。其初始生命范围为{low}至{high}点，包含端点。",
                    facts=indices,
                    short="boolean",
                    suffix=f"{ascension}/{candidate}",
                )
    previous: int | None = None
    for ascension, (low, high, indices) in sorted(complete.items()):
        if previous is not None:
            old_low, old_high, old_indices = complete[previous]
            if (low, high) != (old_low, old_high):
                for split in ("train", "exam"):
                    builder.add(
                        entity,
                        split,
                        "hp_change",
                        name=name,
                        before=previous,
                        after=ascension,
                        answer=high - old_high,
                        explanation=f"初始生命范围由{old_low}至{old_high}点变为{low}至{high}点。",
                        facts=old_indices + indices,
                        suffix=str(ascension),
                    )
        previous = ascension


def _reverse(
    builder: _Builder, entities: list[Record], names: dict[tuple[str, str, str], str]
) -> None:
    name_counts = Counter(
        (entity["category"], names[_identity(entity)]) for entity in entities
    )
    for entity in entities:
        effect = _description(entity)
        if (
            not effect
            or entity["name_zh"] in effect
            or (entity.get("name_en") and entity["name_en"] in effect)
            or name_counts[entity["category"], names[_identity(entity)]] != 1
        ):
            continue
        name = names[_identity(entity)]
        pool = [
            other
            for other in entities
            if other["category"] == entity["category"]
            and names[_identity(other)] != name
            and name_counts[other["category"], names[_identity(other)]] == 1
            and _description(other)
            and _description(other) != effect
        ]
        rng = _rng(builder.seed, "/".join(_identity(entity)) + "/reverse")
        rng.shuffle(pool)
        # 候选名字必须唯一，正确效果在完整候选范围内只出现一次。
        alternatives = list(dict.fromkeys(names[_identity(other)] for other in pool))[
            :3
        ]
        if len(alternatives) < 3:
            continue
        candidates = [name, *alternatives]
        rng.shuffle(candidates)
        builder.add(
            entity,
            "train",
            "reverse",
            name=name,
            candidates="、".join(candidates),
            effect=effect,
            answer=name,
            explanation=f"应选{name}。它的效果是：{effect}",
            short="name",
        )
        builder.add(
            entity,
            "exam",
            "reverse",
            name=name,
            kind=KINDS[entity["category"]],
            effect=effect,
            answer=name,
            options=alternatives,
        )
        # 对称选项均为实体名称，推导放训练解释里，不放闭卷正确选项里。


def make_questions(
    entities: list[Record], *, seed: int = 20261117
) -> tuple[list[Record], list[Record]]:
    """返回离线训练 QA 与独立措辞闭卷题；不修改输入，也不读写产物。"""
    builder = _Builder(seed)
    identities = [_identity(entity) for entity in entities]
    if len(set(identities)) != len(identities):
        raise ValueError("实体的 category/id/character 必须唯一")
    names, ambiguous = _entity_names(entities)
    if ambiguous:
        raise ValueError(
            "无法用类别、角色及原生英文名自然区分实体："
            + json.dumps(ambiguous, ensure_ascii=False)
        )
    english_counts = Counter(_english_name(entity) for entity in entities)
    for entity in entities:
        name = names[_identity(entity)]
        _basic(
            builder,
            entity,
            name,
            identity_train=english_counts[_english_name(entity)] == 1,
        )
        _facts(builder, entity, name)
        if entity["category"] == "monsters":
            _hp(builder, entity, name)
    _reverse(builder, entities, names)
    builder.short_formats()
    train_questions = {row["prompt"][1]["content"] for row in builder.qa}
    if train_questions.intersection(row["question"] for row in builder.exam):
        raise ValueError("训练与闭卷实际题面发生重叠")
    return builder.qa, builder.exam


def coverage_report(
    entities: list[Record], qa: list[Record], exam: list[Record]
) -> Record:
    """按实体、原始事实索引和 split 统计；介绍/分类不冒称覆盖数字。

    ``numeric_facts`` 计 value 含有限数值的事实（包括嵌套值），不含 bool。
    ``uncovered_numeric`` 给出原始索引，调用方可进一步查 source/variant/ascension。
    """
    names, ambiguous = _entity_names(entities)
    covered: dict[str, dict[tuple[str, str, str], set[int]]] = {"train": {}, "exam": {}}
    questions: dict[str, Counter[tuple[str, str, str]]] = {
        "train": Counter(),
        "exam": Counter(),
    }
    for split, rows in (("train", qa), ("exam", exam)):
        for row in rows:
            metadata = row["metadata"]
            identity = (
                metadata.get("category", row.get("category")),
                metadata.get("entity_id", row.get("entity_id")),
                str(metadata.get("character", row.get("character")) or "shared"),
            )
            covered[split].setdefault(identity, set()).update(
                metadata.get("fact_indices", [])
            )
            questions[split][identity] += 1
    reports = []
    unknown: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for entity in entities:
        identity = _identity(entity)
        by_split = {split: covered[split].get(identity, set()) for split in covered}
        facts = []
        for index, fact in enumerate(entity["facts"]):
            reason = _fact_reason(entity, fact)
            hits = {split: index in indices for split, indices in by_split.items()}
            if not any(hits.values()):
                reason = reason or "no_question_generated"
                reasons[reason] += 1
            if fact["key"] not in KNOWN_FACT_KEYS:
                unknown[fact["key"]] += 1
            facts.append(
                {
                    "index": index,
                    "key": fact["key"],
                    "variant": fact.get("variant"),
                    "ascension": fact.get("ascension"),
                    "numeric": _has_number(fact.get("value")),
                    "covered": hits,
                    "reason": reason,
                }
            )
        numeric = [fact for fact in facts if fact["numeric"]]
        reports.append(
            {
                "category": entity["category"],
                "entity_id": entity["id"],
                "character": entity.get("character", "shared"),
                "name_zh": entity["name_zh"],
                "display_name": names[identity],
                "unavailable_variables": entity.get("metadata", {}).get(
                    "unavailable_variables", []
                ),
                "unverified_variables": entity.get("metadata", {}).get(
                    "unverified_variables", []
                ),
                "description_omissions": entity.get("metadata", {}).get(
                    "description_omissions", []
                ),
                "facts_total": len(facts),
                "questions": {split: questions[split][identity] for split in covered},
                "numeric_facts": len(numeric),
                "covered_facts": {
                    split: sum(fact["covered"][split] for fact in facts)
                    for split in covered
                },
                "uncovered_numeric": {
                    split: [
                        fact["index"] for fact in numeric if not fact["covered"][split]
                    ]
                    for split in covered
                },
                "facts": facts,
            }
        )
    return {
        "numeric_upgrade_pairs": audit_numeric_upgrade_pairs(entities, qa, exam),
        "question_semantics": audit_question_semantics(entities, qa, exam),
        "entities_total": len(entities),
        "ambiguous_entities": ambiguous,
        "questions": {"train": len(qa), "exam": len(exam)},
        "answer_formats": dict(
            Counter(row["metadata"].get("answer_format", "natural") for row in qa)
        ),
        "unavailable_variables_total": sum(
            len(report["unavailable_variables"]) for report in reports
        ),
        "unverified_variables_total": sum(
            len(report["unverified_variables"]) for report in reports
        ),
        "entities_with_questions": {split: len(questions[split]) for split in covered},
        "facts_total": sum(len(entity["facts"]) for entity in entities),
        "numeric_facts": sum(report["numeric_facts"] for report in reports),
        "covered_facts": {
            split: sum(report["covered_facts"][split] for report in reports)
            for split in covered
        },
        "unknown_keys": dict(sorted(unknown.items())),
        "uncovered_reasons": dict(sorted(reasons.items())),
        "entities": reports,
    }


def complete_numeric_upgrade_evidence(
    entities: list[Record],
) -> tuple[list[Record], Record]:
    """返回副本与补证报告；调用方必须把返回的 entities 同时用于 facts/QA/exam。

    只从已有原生 POD 或显式跨版本适用的来源补证。没有 getter、候选值、
    两态描述相同、DB 模板数字均不构成证据；不从未显示 POD 零补伤害/格挡。
    本函数不读文件、不启动引擎、不修改输入，原 fact_indices 保持稳定。
    """
    result = copy.deepcopy(entities)
    additions = []
    pod_fields = {
        "base_cost": "cost",
        "star_cost": "star_cost",
        "base_damage": "damage",
        "base_block": "block",
    }
    for entity in result:
        if entity["category"] != "cards" or not _can_upgrade(entity):
            continue
        existing = {
            (f["key"], _condition_key(f), f.get("variant", "base"))
            for f in entity["facts"]
        }
        for fact in list(entity["facts"]):
            if not _number(fact.get("value")) or not _verified(fact):
                continue
            variant = fact.get("variant", "base")
            if variant not in {"base", "upgraded"}:
                continue
            other = "upgraded" if variant == "base" else "base"
            key = fact["key"]
            identity = key, _condition_key(fact), other
            if identity in existing:
                continue
            value, evidence = None, None
            source = fact["source"]
            # POD 是无额外条件的基础属性；不能移用它证明条件执行结果。
            pod = entity.get("metadata", {}).get("native_pod", {}).get(other, {})
            if (
                key in pod_fields
                and _condition_key(fact) == "{}"
                and source.get("observation_path")
            ):
                field = pod_fields[key]
                candidate = pod.get(field)
                if _number(candidate) and not (
                    key in {"base_damage", "base_block"} and candidate == 0
                ):
                    value = candidate
                    evidence = {
                        **source,
                        "kind": "stored_engine_observation",
                        "field": field,
                        "metadata_path": f"metadata.native_pod.{other}.{field}",
                    }
            definition = (
                entity.get("metadata", {})
                .get("card_production_definitions", {})
                .get(other, {})
                .get(source.get("field"), {})
            )
            if (
                evidence is None
                and source.get("evidence_kind") == "production_definition"
                and definition.get("evidence_kind") == "production_definition"
                and definition.get("game_version") == "v0.111.0"
                and definition.get("sources")
                and definition.get("value_kind") == "numeric"
                and definition.get("verified") is not False
                and definition.get("status")
                not in {"pending", "unverified", "unresolved"}
                and _number(definition.get("value"))
                and _condition_key(fact)
                in {
                    "{}",
                    json.dumps(
                        {
                            "scope": "v0.111.0生效Rust生产定义；不作为执行观测。具体语义及版本依据见source。"
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            ):
                value = definition["value"]
                evidence = {
                    **source,
                    "sources": definition["sources"],
                    "detail": definition.get("validation_note", "已有生产定义参数"),
                    "metadata_path": f"metadata.card_production_definitions.{other}.{source['field']}",
                }
            variants = source.get("applies_to_variants", [])
            if (
                evidence is None
                and source.get("variant_independent") is True
                and other in variants
            ):
                value = fact["value"]
                evidence = {**source, "derived_from_variant": variant}
            if evidence is None or (
                key in {"base_damage", "base_block"} and value == 0
            ):
                continue
            added = {**fact, "variant": other, "value": value, "source": evidence}
            if _fact_reason(entity, added):
                continue
            index = len(entity["facts"])
            entity["facts"].append(added)
            existing.add(identity)
            additions.append(
                {
                    "category": "cards",
                    "entity_id": entity["id"],
                    "character": entity.get("character", "shared"),
                    "key": key,
                    "variant": other,
                    "value": value,
                    "fact_index": index,
                    "source": evidence,
                }
            )
    return result, {"added_facts": len(additions), "additions": additions}


def _row_identity(row: Record) -> tuple[str, str, str]:
    metadata = row.get("metadata", {})
    return (
        metadata.get("category", row.get("category")),
        metadata.get("entity_id", row.get("entity_id")),
        str(metadata.get("character", row.get("character")) or "shared"),
    )


def audit_numeric_upgrade_pairs(
    entities: list[Record], qa: list[Record], exam: list[Record]
) -> Record:
    """全量卡牌数值按 key＋完整条件审计。单点两态均命中才计覆盖。

    分母包含同值；非显示 POD 零单列排除。缺证据、未支持语义、非正常执行
    夹具和真正未取得变量分别报告，绝不把比较题或介绍当成两条单点覆盖。
    """
    hits: dict[str, dict[tuple[str, str, str], set[int]]] = {"train": {}, "exam": {}}
    for split, rows in (("train", qa), ("exam", exam)):
        for row in rows:
            indices = row.get("metadata", {}).get("fact_indices", [])
            if len(indices) == 1:
                hits[split].setdefault(_row_identity(row), set()).update(indices)
    groups, excluded, missing, unavailable, illegal = [], [], [], [], []
    cards = [entity for entity in entities if entity["category"] == "cards"]
    legal_cards = [entity for entity in cards if _can_upgrade(entity)]
    for entity in cards:
        if not _can_upgrade(entity):
            upgraded = [
                i
                for i, fact in enumerate(entity["facts"])
                if fact.get("variant") == "upgraded"
            ]
            if upgraded:
                illegal.append(
                    {
                        "entity_id": entity["id"],
                        "fact_indices": upgraded,
                        "reason": "not_legally_upgradable_or_missing_legality_evidence",
                    }
                )
            continue
        common = {
            "entity_id": entity["id"],
            "character": entity.get("character", "shared"),
        }
        for item in entity.get("metadata", {}).get("unavailable_variables", []):
            if item.get("legal_variant", True):
                unavailable.append({**common, **item})
        grouped: dict[tuple[str, str], dict[str, list[tuple[int, Record]]]] = {}
        for index, fact in enumerate(entity["facts"]):
            if not _has_number(fact.get("value")):
                continue
            variant = fact.get("variant", "base")
            if variant not in {"base", "upgraded"}:
                continue
            grouped.setdefault((fact["key"], _condition_key(fact)), {}).setdefault(
                variant, []
            ).append((index, fact))
        for (key, condition), pair in grouped.items():
            info = {
                **common,
                "key": key,
                "conditions": json.loads(condition),
                "fact_indices": {v: [i for i, _ in items] for v, items in pair.items()},
                "variant_reasons": {
                    v: sorted({_fact_reason(entity, f) or "accepted" for _, f in items})
                    for v, items in pair.items()
                },
            }
            # 两态都是 POD 默认零时没有可教学的伤害/格挡事实。
            flat = [fact for items in pair.values() for _, fact in items]
            if all(
                _fact_reason(entity, fact) == "non_display_pod_zero" for fact in flat
            ):
                excluded.append({**info, "reason": "non_display_pod_zero"})
                continue
            verified = {
                v for v, items in pair.items() if any(_verified(f) for _, f in items)
            }
            absent = sorted({"base", "upgraded"} - verified)
            if absent:
                missing.append(
                    {
                        **info,
                        "missing_variants": absent,
                        "reason": "missing_verified_evidence_in_same_conditions",
                    }
                )
            reasons = sorted({_fact_reason(entity, f) or "accepted" for f in flat})
            conflicts = any(
                len({json.dumps(f["value"], sort_keys=True) for _, f in items}) > 1
                for items in pair.values()
            )
            if reasons != ["accepted"] or conflicts or absent:
                excluded.append(
                    {
                        **info,
                        "reason": "conflicting_values"
                        if conflicts
                        else "/".join(reasons),
                        "evidence_pair": not absent,
                    }
                )
                continue
            covered = {
                split: all(
                    any(
                        i in hits[split].get(_identity(entity), set())
                        for i, _ in pair[v]
                    )
                    for v in ("base", "upgraded")
                )
                for split in hits
            }
            groups.append(
                {
                    **info,
                    "equal_value": pair["base"][0][1]["value"]
                    == pair["upgraded"][0][1]["value"],
                    "covered": covered,
                }
            )
    eligible_cards = {(item["entity_id"], item["character"]) for item in groups}
    return {
        "cards_total": len(cards),
        "legally_upgradable_cards": len(legal_cards),
        "cards_with_teachable_pairs": len(eligible_cards),
        "numeric_condition_groups": len(groups) + len(excluded),
        "teachable_pairs": len(groups),
        "one_state_unteachable": [
            item for item in excluded if "accepted" in item["reason"]
        ],
        "equal_value_pairs": sum(item["equal_value"] for item in groups),
        "covered_pairs": {
            split: sum(item["covered"][split] for item in groups) for split in hits
        },
        "fully_paired_cards": {
            split: sum(
                all(
                    item["covered"][split]
                    for item in groups
                    if (item["entity_id"], item["character"]) == identity
                )
                for identity in eligible_cards
            )
            for split in hits
        },
        "missing_evidence_groups": len(missing),
        "missing_evidence": missing,
        "excluded_groups": dict(Counter(item["reason"] for item in excluded)),
        "excluded": excluded,
        "unavailable_variables_total": len(unavailable),
        "unavailable_variables": unavailable,
        "illegal_factory_upgrades": illegal,
        "pairs": groups,
    }


def audit_question_semantics(
    entities: list[Record], qa: list[Record], exam: list[Record]
) -> Record:
    """审查事实 key/label/source.field 与所问属性、标量答案；不读写文件。

    仅用 fact_indices 精确关联 full 题；仅有 metadata.fact_key 的 diversity
    题明确跳过，交给 diversity.audit_field_semantics。跳过原因与行号单列；
    全部跳过时 mislabeled_rows 为 None，不能把未检查冒称零错。
    """
    lookup = {_identity(entity): entity for entity in entities}
    fact_issues = []
    for entity in entities:
        for index, fact in enumerate(entity["facts"]):
            for issue in _fact_semantic_conflicts(fact):
                fact_issues.append(
                    {
                        "entity_id": entity["id"],
                        "category": entity["category"],
                        "character": entity.get("character", "shared"),
                        "fact_index": index,
                        "key": fact["key"],
                        **issue,
                    }
                )
    issues, skipped, counts = [], [], {}
    for split, rows in (("train", qa), ("exam", exam)):
        linked, attribute_checked, scalar_checked = 0, 0, 0
        skip_reasons: Counter[str] = Counter()
        for row in rows:
            metadata = row.get("metadata", {})
            entity = lookup.get(_row_identity(row))
            indices = metadata.get("fact_indices", [])
            reason = None
            if not indices:
                reason = (
                    "diversity_fact_key_without_fact_indices"
                    if metadata.get("fact_key")
                    else "no_fact_indices"
                )
            elif entity is None:
                reason = "entity_not_found"
            elif not isinstance(indices, list) or any(
                type(i) is not int or not 0 <= i < len(entity["facts"]) for i in indices
            ):
                reason = "invalid_fact_indices"
            if reason:
                skip_reasons[reason] += 1
                skipped.append({"split": split, "row_id": row["id"], "reason": reason})
                continue
            assert entity is not None
            facts = [entity["facts"][i] for i in indices]
            keys = [fact["key"] for fact in facts]
            linked += 1
            expected = set().union(*(_semantic_families(key) for key in keys))
            question = (
                str(row.get("question", ""))
                if split == "exam"
                else row["prompt"][1]["content"]
            )
            question = question.split("？")[0].split("?")[0]
            if entity:
                question = question.replace(entity["name_zh"], "该实体")
            # 最后一个中文逗号前通常为力量/敌人格挡等条件；只审所问的属性。
            target = re.split("[，。；]", question)[-1]
            target = re.sub(r"^.*?(?:药水|该实体)", "", target)
            actual = _semantic_families(target)
            if expected and actual:
                attribute_checked += 1
            if expected and actual and not expected.intersection(actual):
                issues.append(
                    {
                        "split": split,
                        "row_id": row["id"],
                        "reason": "question_attribute_mismatch",
                        "fact_keys": keys,
                        "expected": sorted(expected),
                        "actual": sorted(actual),
                        "question": row.get(
                            "question", row.get("prompt", [{}, {}])[1].get("content")
                        ),
                    }
                )
            qtype = metadata.get("question_type", row.get("question_type"))
            if (
                split == "train"
                and qtype in {"number", "upgrade"}
                and metadata.get("answer_format", "natural") == "natural"
            ):
                completion = "\n".join(
                    part.get("content", "") for part in row.get("completion", [])
                )
                if entity:
                    completion = completion.replace(entity["name_zh"], "该实体")
                actual_completion = _semantic_families(completion)
                if (
                    expected
                    and actual_completion
                    and not expected.intersection(actual_completion)
                ):
                    issues.append(
                        {
                            "split": split,
                            "row_id": row["id"],
                            "reason": "completion_attribute_mismatch",
                            "fact_keys": keys,
                            "expected": sorted(expected),
                            "actual": sorted(actual_completion),
                        }
                    )
            answer = (
                metadata.get("answer_value") if split == "train" else row.get("answer")
            )
            if split == "exam" and row.get("choices"):
                answer = row["choices"].get(answer)
            gold = None
            if qtype == "number" and len(facts) == 1 and _number(facts[0]["value"]):
                gold = facts[0]["value"]
                if facts[0]["key"] == "base_cost" and gold < 0 and entity:
                    gold = _cost_rule(entity, facts[0])
            elif (
                qtype == "upgrade"
                and len(facts) == 2
                and all(_number(f["value"]) for f in facts)
            ):
                gold = facts[1]["value"] - facts[0]["value"]
                if _condition_key(facts[0]) != _condition_key(facts[1]):
                    issues.append(
                        {
                            "split": split,
                            "row_id": row["id"],
                            "reason": "upgrade_conditions_mismatch",
                            "fact_keys": keys,
                        }
                    )
            elif qtype == "hp_change":
                bounds = [fact["value"] for fact in facts if fact["key"] == "hp_max"]
                if len(bounds) == 2 and all(_number(value) for value in bounds):
                    gold = bounds[1] - bounds[0]
            if gold is not None:
                scalar_checked += 1
            if gold is not None and answer != gold:
                issues.append(
                    {
                        "split": split,
                        "row_id": row["id"],
                        "reason": "answer_value_mismatch",
                        "fact_keys": keys,
                        "expected": gold,
                        "actual": answer,
                    }
                )
        bad_ids = {item["row_id"] for item in issues if item["split"] == split}
        counts[split] = {
            "rows_total": len(rows),
            "linked_rows": linked,
            "unlinked_rows": len(rows) - linked,
            "checked_rows": linked,
            "skipped_rows": len(rows) - linked,
            "skip_reasons": dict(skip_reasons),
            "status": "not_checked"
            if linked == 0
            else "partial"
            if skip_reasons
            else "checked",
            "attribute_checked_rows": attribute_checked,
            "scalar_answers_checked_rows": scalar_checked,
            "mislabeled_rows": len(bad_ids) if linked else None,
        }
    return {
        "counts": counts,
        "fact_field_mismatches": len(fact_issues),
        "fact_issues": fact_issues,
        "issues": issues,
        "skipped": skipped,
    }


def audit_json_answer_types(qa: list[Record]) -> Record:
    """只读审计全部 JSON 监督原文，复用考试的 strict_json/answers_equal。

    full 的 answer_format=json 使用 answer_value；diversity 的 format=json
    必须使用 format_answer_value（可能为选择字母），缺金标即失败，不回退猜值。
    无 JSON 行返回 not_checked；本函数不修复或改写任何原文。
    """
    from eval.knowledge_exam import answers_equal, strict_json

    selected, passed, bool_rows, bool_strings, missing = 0, 0, 0, 0, 0
    styles: Counter[str] = Counter()
    issues = []
    for row in qa:
        metadata = row.get("metadata", {})
        if metadata.get("format") == "json":
            style, gold_field = "diversity", "format_answer_value"
        elif metadata.get("answer_format") == "json":
            style, gold_field = "full", "answer_value"
        else:
            continue
        selected += 1
        styles[style] += 1
        common = {"row_id": row["id"], "style": style, "gold_field": gold_field}
        if gold_field not in metadata:
            missing += 1
            issues.append({**common, "reason": "missing_gold"})
            continue
        expected = metadata[gold_field]
        bool_rows += type(expected) is bool
        completion = "\n".join(
            part.get("content", "") for part in row.get("completion", [])
        )
        try:
            parsed = strict_json(completion)
        except (ValueError, TypeError) as error:
            issues.append({**common, "reason": "invalid_json", "detail": str(error)})
            continue
        if not isinstance(parsed, dict) or set(parsed) != {"答案"}:
            issues.append({**common, "reason": "invalid_answer_object"})
            continue
        actual = parsed["答案"]
        bool_strings += type(expected) is bool and type(actual) is str
        if not answers_equal(actual, expected):
            issues.append(
                {
                    **common,
                    "reason": "answer_type_or_value_mismatch",
                    "expected": expected,
                    "actual": actual,
                    "expected_type": type(expected).__name__,
                    "actual_type": type(actual).__name__,
                }
            )
            continue
        passed += 1
    return {
        "status": "failed" if issues else "passed" if selected else "not_checked",
        "rows_total": len(qa),
        "json_rows": selected,
        "checked_rows": selected - missing,
        "passed_rows": passed,
        "failed_rows": len(issues),
        "bool_rows": bool_rows,
        "bool_as_string_rows": bool_strings,
        "missing_gold_rows": missing,
        "by_style": dict(styles),
        "issues": issues,
    }
