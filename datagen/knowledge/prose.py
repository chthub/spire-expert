"""把机制事实写成玩家可读文本；数据库只用于招式名称，不读取数据库数值或描述。"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from datagen.knowledge import terminology as T

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
CHARACTERS = {
    "ironclad": "铁甲战士",
    "silent": "静默猎手",
    "defect": "故障机器人",
    "regent": "储君",
    "necrobinder": "亡灵契约师",
    "shared": "所有角色",
    "colorless": "所有角色",
    "neutral": "所有角色",
}
RARITIES = {
    "common": "普通",
    "uncommon": "罕见",
    "rare": "稀有",
    "starter": "初始",
    "basic": "基础",
    "special": "特殊",
    "event": "事件",
    "shop": "商店",
    "ancient": "先古",
    "boss": "首领",
    "deprecated": "已停用",
}
TYPES = {
    "attack": "攻击牌",
    "skill": "技能牌",
    "power": "能力牌",
    "status": "状态牌",
    "curse": "诅咒牌",
    "normal": "普通敌人",
    "elite": "精英敌人",
    "boss": "首领",
}
KEYWORDS = {k: T.official_name(k.upper(), "keyword") or k for k in ("ethereal", "exhaust", "innate", "retain", "unplayable", "sly")}
POWERS = {p: T.power_name(p) for p in ("STRENGTH", "DEXTERITY", "SHRINK", "ASLEEP", "PLATING", "ARTIFACT", "WITHERING_PRESENCE")}
def name(entity: Mapping[str, Any], bilingual: bool = False) -> str:
    chinese = entity["name_zh"]
    return f"{chinese} / {entity['name_en']}" if bilingual else chinese


def _translate(value: Any, mapping: Mapping[str, str]) -> str:
    key = str(value).lower()
    if key not in mapping:
        raise ValueError(f"缺少中文分类：{value}")
    return mapping[key]


def _facts(entity: Mapping[str, Any], variant: str | None = None) -> dict[str, Record]:
    return {
        fact["key"]: fact for fact in entity["facts"] if fact.get("variant") == variant
    }


def _sources(facts: Sequence[Mapping[str, Any]]) -> list[Record]:
    result = []
    for fact in facts:
        source = fact["source"]
        if source not in result:
            result.append(source)
    return result


def _sentence(text: str) -> str:
    text = " ".join(line.strip() for line in text.splitlines() if line.strip()).strip()
    return text if text.endswith(("。", "！", "？", ".", "!", "?")) else text + "。"


def _description(
    entity: Mapping[str, Any], lang: str = "zhs", variant: str | None = None
) -> str:
    # entity.descriptions 由 facts.py 使用引擎变量重渲染，绝不回退到 DB desc。
    if entity.get("id") == "PRECISE_CUT" and lang == "zhs" and variant:
        facts = _facts(entity, variant)
        return (
            f"造成{facts['base_damage']['value']}点伤害。"
            f"每张其他手牌使伤害减少{facts['extra_damage']['value']}点。"
        )
    text = entity["descriptions"][lang]
    return _sentence(text[variant] if variant else text)


def _keywords(facts: Mapping[str, Record]) -> list[str]:
    return [
        _translate(flag, KEYWORDS) for flag in facts.get("flags", {}).get("value", [])
    ]


def _cost(value: int) -> str:
    if value == -1:
        return "X点能量"
    if value == -2:
        return "不能主动打出"
    if value < 0:
        raise ValueError("未知费用")
    return f"{value}点能量"


def _card_effect(entity: Mapping[str, Any], variant: str) -> str:
    text = _description(entity, variant=variant)
    for keyword in _keywords(_facts(entity, variant)):
        if keyword not in text:
            text += f"具有{keyword}。"
    return text


def reverse_effect(entity: Mapping[str, Any], upgraded: bool = False) -> str:
    """反查只给紧凑效果，绝不包含实体名称；升级明确指出已移除的关键词。"""
    if entity["category"] == "cards":
        text = _card_effect(entity, "upgraded" if upgraded else "base")
        if upgraded:
            old, new = (
                _keywords(_facts(entity, "base")),
                _keywords(_facts(entity, "upgraded")),
            )
            for keyword in old:
                if keyword not in new:
                    text += f"不再具有{keyword}。"
        return text
    if entity["category"] in ("relics", "potions"):
        return _description(entity)
    rows = monster_series(entity)
    hp = next(row["text"] for row in rows if row["key"] == "hp")
    moves: dict[str, dict[str, Record]] = {}
    for row in rows:
        if row["key"].startswith("move."):
            _, move, field = row["key"].split(".", 2)
            moves.setdefault(move, {})[field] = row
    attacks = [
        (move, fields) for move, fields in moves.items() if "damage_per_hit" in fields
    ]
    return hp + "".join(
        _move_summary(entity, move, fields) for move, fields in attacks[:2]
    )


def _target(entity: Mapping[str, Any]) -> str:
    value = entity.get("target") or _facts(entity, "base").get("target_type", {}).get(
        "value"
    )
    return _translate(
        value,
        {
            "anyenemy": "单个敌人",
            "allenemies": "所有敌人",
            "self": "自身",
            "none": "无",
            "anyally": "单个友方",
            "randomenemy": "随机敌人",
        },
    )


def _upgrade(entity: Mapping[str, Any]) -> str:
    before, after = _facts(entity, "base"), _facts(entity, "upgraded")
    parts = []
    if before["base_cost"]["value"] != after["base_cost"]["value"]:
        parts.append(f"费用变为{_cost(after['base_cost']['value'])}。")
    if _description(entity, variant="base") != _description(entity, variant="upgraded"):
        parts.append(_description(entity, variant="upgraded"))
    old, new = _keywords(before), _keywords(after)
    removed, added = [k for k in old if k not in new], [k for k in new if k not in old]
    if removed:
        parts.append("移除" + "、".join(removed) + "。")
    if added:
        parts.append("获得" + "、".join(added) + "。")
    return "升级后，" + "".join(parts) if parts else "升级后费用和效果不变。"


@lru_cache(maxsize=1)
def _move_names() -> dict[str, dict[str, str]]:
    rows = json.loads(
        (ROOT / "gamedb/v0.111.0/monsters.json").read_text(encoding="utf-8")
    )
    return {
        row["id"]: {move["id"]: move["name"]["zhs"] for move in row.get("moves", [])}
        for row in rows
    }


def _move_name(entity: Mapping[str, Any], move: str) -> str:
    """招式按命名规则取名（terminology.move_label）。"""
    key = {"SHRINK": "SHRINKER"}.get(move, move)
    return T.move_label(str(entity["id"]), key, numbers=False)


def _ranges(values: Sequence[Any]) -> list[tuple[int, int, Any]]:
    result: list[tuple[int, int, Any]] = []
    for index, value in enumerate(values):
        if result and result[-1][2] == value:
            start, _, previous = result[-1]
            result[-1] = start, index, previous
        else:
            result.append((index, index, value))
    return result


def _ascension(start: int, end: int) -> str:
    if start == end:
        return f"进阶{start}"
    return f"进阶{start}起" if end == 10 else f"进阶{start}—{end}"


def _value_text(key: str, value: Any) -> str:
    if key == "hp":
        lo, hi = value
        return f"{lo}点" if lo == hi else f"{lo}—{hi}点"
    if key.endswith(".intent"):
        return _translate(value, {"stun": T.intent_title("STUN"), "sleep": T.intent_title("SLEEP")})
    if key.endswith(".player_power_changes.SHRINK") and value == -1:
        return "施加缩小"
    if "power_changes." in key:
        return f"{value:+}层" if value else "不变"
    if key.startswith("initial_power."):
        return f"{value}层"
    if key.endswith(".hits"):
        return f"{value}段"
    if key.endswith(".generated_wither"):
        return f"{value}张"
    return f"{value}点"


def _series_text(key: str, label: str, values: list[Any]) -> str:
    ranges = _ranges(values)
    if len(ranges) == 1:
        return f"{label}为{_value_text(key, values[0])}。"
    return (
        label
        + "在"
        + "，在".join(
            f"{_ascension(start, end)}为{_value_text(key, value)}"
            for start, end, value in ranges
        )
        + "。"
    )


def monster_series(entity: Mapping[str, Any]) -> list[Record]:
    """按事实 key 合并连续相同进阶；保留11档原值与依据，不把回合净变化说成施加值。"""
    if entity["category"] != "monsters":
        return []
    grouped: dict[str, dict[int, Record]] = {}
    for fact in entity["facts"]:
        group = grouped.setdefault(fact["key"], {})
        ascension = fact["ascension"]
        if type(ascension) is not int or not 0 <= ascension <= 10 or ascension in group:
            raise ValueError("敌人事实存在无效或重复进阶")
        group[ascension] = fact
    if not {"hp_min", "hp_max"} <= grouped.keys():
        raise ValueError("敌人缺少生命范围")
    for group in grouped.values():
        if set(group) != set(range(11)):
            raise ValueError("敌人事实必须覆盖进阶0—10")
    result = []
    for key, group in grouped.items():
        if key == "hp_max":
            continue
        facts = [group[a] for a in range(11)]
        values = [fact["value"] for fact in facts]
        if key == "hp_min":
            key, label = "hp", "初始生命"
            values = [
                [group[a]["value"], grouped["hp_max"][a]["value"]] for a in range(11)
            ]
            facts += list(grouped["hp_max"].values())
        elif key.startswith("initial_power."):
            label = "入场时的" + POWERS[key.split(".")[1]] + "层数"
        elif key.startswith("move."):
            _, move, field, *tail = key.split(".")
            title = "“" + _move_name(entity, move) + "”"
            if move == "INCREASING_INTENSITY_MOVE":
                title = "首次使用" + title
            labels = {
                "damage_per_hit": "每段基础伤害",
                "hits": "攻击段数",
                "block_gain": "格挡增量",
                "generated_wither": "凋萎生成数量",
                "intent": "行动意图",
            }
            if field in ("self_power_changes", "player_power_changes"):
                owner = "自身" if field == "self_power_changes" else "玩家"
                first = "" if title.startswith("首次") else "首次"
                label = f"{first}{title}所在回合{owner}{POWERS[tail[0]]}层数的净变化"
                if (
                    field == "player_power_changes"
                    and tail[0] == "SHRINK"
                    and all(value == -1 for value in values)
                ):
                    label = title + "对玩家的效果"
            else:
                label = title + "的" + labels[field]
        else:
            raise ValueError(f"不支持的敌人数值：{key}")
        if all(value == 0 for value in values):
            continue
        result.append(
            {
                "key": key,
                "label": label,
                "values": values,
                "text": "“缩小”会对玩家施加缩小。"
                if key.endswith(".player_power_changes.SHRINK")
                and all(value == -1 for value in values)
                else _series_text(key, label, values),
                "sources": _sources(facts),
            }
        )
    return result


def _changes(
    values: Sequence[Any], label: str, render: Callable[[Any], str]
) -> list[str]:
    return [
        f"{label}在{_ascension(start, end)}变为{render(value)}"
        for start, end, value in _ranges(values)[1:]
    ]


def _attack(value: tuple[Any, Any]) -> str:
    damage, hits = value
    return f"{hits}×{damage}点" if hits > 1 else f"{damage}点"


def _move_summary(
    entity: Mapping[str, Any], move: str, fields: Mapping[str, Record]
) -> str:
    title = _move_name(entity, move)
    if move == "INCREASING_INTENSITY_MOVE":
        title = "首次使用" + title
    actions, changes = [], []
    damage = fields.get("damage_per_hit")
    if damage:
        hits = fields.get("hits")
        if not hits:
            raise ValueError("攻击伤害缺少段数")
        values = list(zip(damage["values"], hits["values"], strict=True))
        actions.append("造成" + _attack(values[0]) + "基础伤害")
        changes += _changes(values, "基础伤害", lambda v: _attack(v))
    if block := fields.get("block_gain"):
        actions.append(f"获得{block['values'][0]}点格挡")
        changes += _changes(block["values"], "格挡", lambda v: f"{v}点")
    if wither := fields.get("generated_wither"):
        actions.append(f"生成{wither['values'][0]}张凋萎")
        changes += _changes(wither["values"], "生成的凋萎数量", lambda v: f"{v}张")
    powers: dict[tuple[str, str], list[str]] = {}
    passive_sentences = []
    for field, row in fields.items():
        if not field.startswith(("self_power_changes.", "player_power_changes.")):
            continue
        owner_field, power = field.split(".")
        owner = "自身" if owner_field == "self_power_changes" else "玩家"
        power_name = POWERS[power]
        value = row["values"][0]
        if (
            power == "SHRINK"
            and owner == "玩家"
            and all(value == -1 for value in row["values"])
        ):
            # -1 是没有固定层数的缩小标记，绝不能解读成减少一层。
            actions.append("对玩家施加缩小")
        elif power in ("ASLEEP", "SHRINK"):
            # 睡眠包含回合固有递减，只描述观测到的净变化。
            change = "减少" if value < 0 else "增加"
            subject = "" if owner == "自身" else "玩家的"
            sentence = (
                f"首次{title}回合结束时，{subject}{power_name}{change}{abs(value)}层"
            )
            adjustments = _changes(
                row["values"], f"{owner}{power_name}的层数变化", lambda v: f"{v:+}层"
            )
            passive_sentences.append(
                sentence + ("，" + "，".join(adjustments) if adjustments else "") + "。"
            )
        else:
            verb = "增加" if value >= 0 else "失去"
            powers.setdefault((owner, verb), []).append(f"{abs(value)}点{power_name}")
            # 变化后可能跨过零，逐档保留增减方向。
            for start, end, delta in _ranges(row["values"])[1:]:
                changes.append(
                    f"在{_ascension(start, end)}改为使{owner}{'增加' if delta >= 0 else '失去'}{abs(delta)}点{power_name}"
                )
    actions += [
        f"使{owner}{verb}" + "和".join(values)
        for (owner, verb), values in powers.items()
    ]
    if intent := fields.get("intent"):
        actions.append("处于" + _value_text(intent["key"], intent["values"][0]))
    body = "，并".join(actions)
    if changes:
        body += "，" + "，".join(changes)
    prefix = title + ("时" if "intent" in fields and len(actions) == 1 else "")
    active_sentence = prefix + body + "。" if actions else ""
    return active_sentence + "".join(passive_sentences)


def _monster_introduction(entity: Mapping[str, Any]) -> str:
    rows = monster_series(entity)
    hp = next(row for row in rows if row["key"] == "hp")
    sentences = [f"{name(entity)}是{_translate(entity['type'], TYPES)}。", hp["text"]]
    initial, initial_changes = [], []
    moves: dict[str, dict[str, Record]] = {}
    for row in rows:
        key = row["key"]
        if key.startswith("initial_power."):
            power = POWERS[key.split(".")[1]]
            initial.append(f"{row['values'][0]}层{power}")
            initial_changes += _changes(
                row["values"], f"入场时的{power}", lambda v: f"{v}层"
            )
        elif key.startswith("move."):
            _, move, field = key.split(".", 2)
            moves.setdefault(move, {})[field] = row
    if initial:
        sentences.append(
            "入场有"
            + "与".join(initial)
            + ("，" + "，".join(initial_changes) if initial_changes else "")
            + "。"
        )
    sentences += [_move_summary(entity, move, fields) for move, fields in moves.items()]
    return "".join(sentences)


def introduction(entity: Mapping[str, Any]) -> str:
    """同一份自然介绍供文档和多种问法共用；不重复版本与夹具口径。"""
    title = name(entity)
    category = entity["category"]
    if category == "cards":
        facts = _facts(entity, "base")
        character = _translate(entity["character"], CHARACTERS)
        rarity, kind = (
            _translate(entity["rarity"], RARITIES),
            _translate(entity["type"], TYPES),
        )
        return (
            f"{title}是{character}的{rarity}{kind}，费用为{_cost(facts['base_cost']['value'])}，目标为{_target(entity)}。"
            + _card_effect(entity, "base")
            + _upgrade(entity)
        )
    if category in ("relics", "potions"):
        kind = "遗物" if category == "relics" else "药水"
        rarity = _translate(entity["rarity"], RARITIES)
        return (
            f"{title}是一件{rarity}遗物。" + _description(entity)
            if kind == "遗物"
            else (f"{title}是一瓶{rarity}药水。" + _description(entity))
        )
    if category == "monsters":
        return _monster_introduction(entity)
    raise ValueError(f"不支持的类别：{category}")


def _monster_table(entity: Mapping[str, Any]) -> str:
    series = monster_series(entity)
    signatures = [tuple(row["values"][a] for row in series) for a in range(11)]
    ranges = _ranges(signatures)
    header = (
        "| 数值 | "
        + " | ".join(_ascension(start, end) for start, end, _ in ranges)
        + " |"
    )
    lines = [header, "| --- | " + " | ".join("---" for _ in ranges) + " |"]
    for row in series:
        lines.append(
            "| "
            + row["label"]
            + " | "
            + " | ".join(
                _value_text(row["key"], row["values"][start]) for start, _, _ in ranges
            )
            + " |"
        )
    return "\n".join(lines)


def _compact_upgrade(entity: Mapping[str, Any]) -> str:
    before, after = _facts(entity, "base"), _facts(entity, "upgraded")
    changes = []
    damage_key = "calculated_damage" if "calculated_damage" in before else "base_damage"
    labels = {
        "base_cost": "费用",
        damage_key: "伤害",
        "extra_damage": before.get("extra_damage", {}).get("label", "额外伤害"),
        "generated_copies": "生成的自身复制品数量",
        "echo_form": "回响形态层数",
    }
    for key, label in labels.items():
        if (
            key in before
            and key in after
            and before[key]["value"] != after[key]["value"]
        ):
            changes.append(f"{label}{before[key]['value']}→{after[key]['value']}")
    if "generated_souls" in before and "generated_souls" in after:
        old, new = before["generated_souls"]["value"], after["generated_souls"]["value"]
        if old["count"] != new["count"]:
            changes.append(f"生成的灵魂数量{old['count']}→{new['count']}")
        if old["upgraded"] != new["upgraded"]:
            count = sum(new["upgraded"])
            changes.append(
                "生成的灵魂变为升级版"
                if count == new["count"]
                else f"生成的灵魂中有{count}张升级版"
            )
    old_keywords, new_keywords = _keywords(before), _keywords(after)
    removed = [keyword for keyword in old_keywords if keyword not in new_keywords]
    added = [keyword for keyword in new_keywords if keyword not in old_keywords]
    if removed:
        changes.append("移除" + "、".join(removed))
    if added:
        changes.append("获得" + "、".join(added))
    if changes:
        return "，".join(changes) + "。"
    if _description(entity, variant="base") != _description(entity, variant="upgraded"):
        raise ValueError("升级描述有变化，但缺少可用于升级摘要的事实")
    return "费用和效果不变。"


def _english_card_effect(entity: Mapping[str, Any], variant: str) -> str:
    text = _description(entity, "eng", variant)
    # 关键词可能未包含在渲染器的正文模板中（例如回响形态的虚无）。
    for flag in _facts(entity, variant).get("flags", {}).get("value", []):
        keyword = str(flag).replace("_", " ").capitalize()
        if keyword.lower() not in text.lower():
            text += " " + keyword + "."
    return text


def _source_path(path: str) -> str:
    prefix = "third_party/spire-mentor/sts2-rs/crates/"
    path = path.removeprefix(prefix)
    for crate, short in (
        ("sts2-content/src/", "content/"),
        ("sts2-core/src/", "core/"),
    ):
        if path.startswith(crate):
            return short + path.removeprefix(crate)
    return path


def compact_document(
    entity: Mapping[str, Any], segments: Sequence[Mapping[str, Any]]
) -> Record:
    category = entity["category"]
    lines = [f"# {name(entity)}（{entity['name_en']}）"]
    if category == "cards":
        before = _facts(entity, "base")
        target_name = _target(entity)
        lines.append(
            " · ".join(
                [
                    "卡牌",
                    _translate(entity["character"], CHARACTERS),
                    _translate(entity["type"], TYPES).removesuffix("牌"),
                    _translate(entity["rarity"], RARITIES),
                    "费用 "
                    + _cost(before["base_cost"]["value"]).removesuffix("点能量"),
                    "目标：" + target_name,
                ]
            )
        )
        english, upgraded_english = (
            _english_card_effect(entity, "base"),
            _english_card_effect(entity, "upgraded"),
        )
        if _description(entity, "eng", "base") == _description(
            entity, "eng", "upgraded"
        ):
            after = _facts(entity, "upgraded")
            english_changes = []
            if before["base_cost"]["value"] != after["base_cost"]["value"]:
                english_changes.append(
                    f"Cost {before['base_cost']['value']}→{after['base_cost']['value']}."
                )
            old_flags, new_flags = (
                before.get("flags", {}).get("value", []),
                after.get("flags", {}).get("value", []),
            )
            english_changes += [
                "Removes " + str(flag).capitalize() + "."
                for flag in old_flags
                if flag not in new_flags
            ]
            english_changes += [
                "Gains " + str(flag).capitalize() + "."
                for flag in new_flags
                if flag not in old_flags
            ]
            upgraded_english = " ".join(english_changes) if english_changes else english
        lines += [
            "效果：" + _card_effect(entity, "base"),
            "升级：" + _compact_upgrade(entity),
            "English: "
            + english
            + (
                " (Upgraded: " + upgraded_english + ")"
                if upgraded_english != english
                else ""
            ),
        ]
    elif category == "monsters":
        lines[0] += " · " + _translate(entity["type"], TYPES)
        lines.append(_monster_table(entity))
    elif category in ("relics", "potions"):
        lines += [
            " · ".join(
                [
                    "遗物" if category == "relics" else "药水",
                    _translate(entity["character"], CHARACTERS),
                    _translate(entity["rarity"], RARITIES),
                ]
            ),
            "效果：" + _description(entity),
            "English: " + _description(entity, "eng"),
        ]
    else:
        raise ValueError(f"不支持的类别：{category}")
    lines.append("实现（v0.111.0）：")
    for segment in segments:
        lines += [
            _source_path(segment["path"]),
            "```rust\n" + segment["code"] + "\n```",
        ]
    return {
        "id": f"entity/{category}/{entity['id']}",
        "sample_type": "entity_document",
        "loss_mode": "full_text",
        "text": "\n".join(lines),
        "metadata": {
            "category": category,
            "entity_id": entity["id"],
            "game_version": entity.get("game_version", "v0.111.0"),
            "character": entity.get("character", "shared"),
            "sources": list(segments),
            "answer_sources": _sources(entity["facts"]),
        },
    }


def _item_point(
    entity: Mapping[str, Any], key: str, value: Any
) -> tuple[str, str, str, str]:
    """逐机制写问法、回答与触发时点，避免把事实字段标签拼成句子。"""
    title = name(entity)
    if entity["category"] == "relics":
        patterns = {
            "heal": (
                "回复生命",
                "战斗胜利后",
                f"{title}在战斗胜利后能回复多少生命？",
                f"{title}在战斗胜利后回复{value}点生命",
            ),
            "block": (
                "格挡",
                "战斗开始时",
                f"{title}在战斗开始时给多少格挡？",
                f"{title}在战斗开始时给予{value}点格挡",
            ),
            "strength": (
                "力量",
                "战斗开始时",
                f"{title}在战斗开始时增加多少力量？",
                f"{title}在战斗开始时增加{value}点力量",
            ),
            "extra_draw": (
                "额外抽牌数",
                "第一回合开始时",
                f"{title}让第一回合多抽几张牌？",
                f"{title}让第一回合多抽{value}张牌",
            ),
        }
    else:
        patterns = {
            "strength": (
                "力量",
                "饮用时",
                f"{title}能增加多少力量？",
                f"{title}能增加{value}点力量",
            ),
            "dexterity": (
                "敏捷",
                "饮用时",
                f"{title}能增加多少敏捷？",
                f"{title}能增加{value}点敏捷",
            ),
            "block": (
                "格挡",
                "饮用时",
                f"{title}能提供多少格挡？",
                f"{title}能提供{value}点格挡",
            ),
            "damage": (
                "伤害",
                "饮用时",
                f"{title}能对敌人造成多少伤害？",
                f"{title}能对敌人造成{value}点伤害",
            ),
            "strength_after_turn": (
                "剩余力量",
                "饮用后的回合结束时",
                f"饮用{title}后，回合结束时还剩多少力量？",
                f"饮用{title}后，回合结束时还剩{value}点力量",
            ),
        }
    if key not in patterns:
        raise ValueError(f"缺少机制自然问法：{entity['id']} {key}")
    return patterns[key]


def single_points(entity: Mapping[str, Any]) -> list[Record]:
    """每个实体挑4—6个单点；中文答案可直接交给严格字符串判分。"""
    result: list[Record] = []
    title, category = name(entity), entity["category"]

    def add(
        key: str,
        question: str,
        answer: Any,
        answer_text: str,
        sources: list[Record],
        *,
        label: str,
        context: str = "",
    ) -> None:
        result.append(
            {
                "key": key,
                "label": label,
                "context": context,
                "question": question,
                "answer": answer,
                "answer_text": _sentence(answer_text),
                "sources": sources,
            }
        )

    if category == "monsters":
        series = monster_series(entity)

        def priority(row: Record) -> tuple[int, int]:
            key = row["key"]
            return (
                0
                if key == "hp"
                else 1
                if key.endswith("damage_per_hit")
                else 2
                if key.endswith("block_gain")
                else 3
                if "power_changes" in key and not key.endswith(".ASLEEP")
                else 4
                if key.endswith("generated_wither") or key.startswith("initial_power.")
                else 5,
                0 if len(_ranges(row["values"])) > 1 else 1,
            )

        for row in sorted(series, key=priority)[:6]:
            values = row["values"]
            constant = len(_ranges(values)) == 1
            infinite_shrink = row["key"].endswith(
                ".player_power_changes.SHRINK"
            ) and all(value == -1 for value in values)
            answer = (
                values[0]
                if constant and type(values[0]) in (int, float) and not infinite_shrink
                else row["text"]
            )
            subject = (
                title + ("" if row["key"].startswith("move.") else "的") + row["label"]
            )
            question = (
                f"{subject}是多少？"
                if constant
                else (
                    f"{subject}随进阶怎么变？"
                    if row["key"].startswith("move.")
                    else f"{subject}随进阶怎样变化？"
                )
            )
            add(
                row["key"],
                question,
                answer,
                row["text"],
                row["sources"],
                label=row["label"],
            )
            ranges = _ranges(values)
            ascension = ranges[1][0] if len(ranges) > 1 else 0
            numeric = values[ascension]
            exam_label = row["label"]
            if row["key"] == "hp":
                numeric, exam_label = numeric[0], "初始生命下限"
            if type(numeric) in (int, float) and not infinite_shrink:
                result[-1].update(
                    exam_value=numeric,
                    exam_context=f"在进阶{ascension}时",
                    exam_label=exam_label,
                )
        return result

    if category == "cards":
        base, upgraded = _facts(entity, "base"), _facts(entity, "upgraded")
        damage_key = "base_damage" if "base_damage" in base else "calculated_damage"
        for variant, facts, label in (
            ("base", base, "基础版"),
            ("upgraded", upgraded, "升级版"),
        ):
            if damage_key in facts and facts[damage_key]["value"]:
                value = facts[damage_key]["value"]
                display = title + ("+" if variant == "upgraded" else "")
                point_label = "基础伤害" if "calculated_damage" in facts else "伤害"
                answer_text = f"{display}的{point_label}为{value}点"
                sources = [facts[damage_key]]
                if "extra_damage" in facts:
                    extra = facts["extra_damage"]["value"]
                    sources.append(facts["extra_damage"])
                    answer_text += (
                        f"，每张其他手牌使伤害减少{extra}点"
                        if entity["id"] == "PRECISE_CUT"
                        else f"，本回合每弃一张牌再增加{extra}点伤害"
                    )
                add(
                    f"{variant}.{damage_key}",
                    f"{display}的{point_label}是多少？",
                    value,
                    answer_text,
                    _sources(sources),
                    label=point_label,
                    context="未升级时" if variant == "base" else "升级后",
                )
        if _upgrade(entity) != "升级后费用和效果不变。":
            add(
                "upgrade",
                f"{title}升级后有什么变化？",
                _upgrade(entity),
                _upgrade(entity),
                _sources(entity["facts"]),
                label="升级变化",
                context="升级后",
            )
        for variant, facts, label in (
            ("base", base, "基础版"),
            ("upgraded", upgraded, "升级版"),
        ):
            if variant == "upgraded" and facts.get("extra_damage", {}).get(
                "value"
            ) == base.get("extra_damage", {}).get("value"):
                continue
            fact = facts.get("extra_damage")
            if fact and fact["value"]:
                if entity["id"] == "PRECISE_CUT":
                    display = title + ("+" if variant == "upgraded" else "")
                    question = f"{display}每多一张其他手牌，伤害会降低多少？"
                    answer_text = f"每张其他手牌使伤害降低{fact['value']}点。"
                else:
                    display = ("未升级的" if variant == "base" else "升级后的") + title
                    question = f"{display}，本回合每丢弃一张牌会多造成多少伤害？"
                    answer_text = f"每丢弃一张牌多造成{fact['value']}点伤害。"
                add(
                    f"{variant}.extra_damage",
                    question,
                    fact["value"],
                    answer_text,
                    _sources([fact]),
                    label=fact["label"],
                    context="未升级时" if variant == "base" else "升级后",
                )
        if _keywords(base):
            answer = "、".join(_keywords(base))
            add(
                "keywords",
                f"{title}基础版有什么关键词？",
                answer,
                f"{title}基础版具有{answer}",
                _sources([base["flags"]]),
                label="关键词",
                context="未升级时",
            )
        for key in ("generated_copies", "generated_souls", "echo_form", "base_cost"):
            fact = base.get(key)
            if not fact or not fact["value"]:
                continue
            value = fact["value"]
            if key == "generated_souls":
                value = value["count"]
            labels = {
                "generated_copies": ("生成多少张自身复制品", "张自身复制品"),
                "generated_souls": ("生成多少张灵魂", "张灵魂"),
                "echo_form": ("获得多少层回响形态", "层回响形态"),
                "base_cost": ("消耗多少能量", "点能量"),
            }
            question, unit = labels[key]
            verb = (
                "消耗"
                if key == "base_cost"
                else "获得"
                if key == "echo_form"
                else "生成"
            )
            add(
                f"base.{key}",
                f"{title}基础版{question}？",
                value,
                f"{title}基础版{verb}{value}{unit}",
                _sources([fact]),
                label={
                    "generated_copies": "生成的自身复制品数量",
                    "generated_souls": "生成的灵魂数量",
                    "echo_form": "获得的回响形态层数",
                    "base_cost": "能量费用",
                }[key],
                context="未升级时",
            )
    else:
        for key, fact in _facts(entity).items():
            value = fact["value"]
            if not value or type(value) not in (int, float):
                continue
            label, context, question, answer_text = _item_point(entity, key, value)
            add(
                key,
                question,
                value,
                answer_text,
                _sources([fact]),
                label=label,
                context=context,
            )
        facts = _facts(entity)
        if "candidate_pools" in facts:
            fact = facts["candidate_pools"]
            answer = (
                "依次检查"
                + "、".join(fact["value"])
                + "，从第一个非空候选池中随机选牌。"
            )
            add(
                "candidate_pools",
                f"{title}按什么顺序选择随机候选牌？",
                answer,
                answer,
                _sources([fact]),
                label="候选牌选择顺序",
                context="打出能力牌后",
            )
        if "free_duration" in facts:
            fact = facts["free_duration"]
            answer = _sentence("免费效果持续到" + fact["value"])
            add(
                "free_duration",
                f"{title}的免费效果持续多久？",
                answer,
                answer,
                _sources([fact]),
                label="免费持续时间",
                context="打出能力牌后",
            )
        effect = _description(entity)
        add(
            "effect",
            f"{title}有什么效果？",
            effect,
            effect,
            _sources(entity["facts"]),
            label="效果",
        )
    metadata_sources = (
        [entity["metadata_source"]]
        if entity.get("metadata_source")
        else _sources(entity["facts"])
    )
    rarity = _translate(entity["rarity"], RARITIES)
    kind = (
        _translate(entity["type"], TYPES)
        if category == "cards"
        else "遗物"
        if category == "relics"
        else "药水"
    )
    add(
        "rarity",
        f"{title}是什么稀有度的{kind}？",
        rarity,
        f"{title}是{rarity}{kind}",
        metadata_sources,
        label="稀有度",
    )
    character = _translate(entity["character"], CHARACTERS)
    add(
        "character",
        f"{title}的角色归属是什么？",
        character,
        f"{title}属于{character}"
        if character != "所有角色"
        else f"所有角色都可以获得{title}",
        metadata_sources,
        label="所属角色",
    )
    return result[:6]
