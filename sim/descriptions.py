"""v0.111.0 实体描述；只消费可见字段，不读取局面、随机数或未来信息。

运行时预览由调用者按手牌下标对齐后传入。Damage/Block 预览已经过引擎
修正；calculated_value 是未悬停目标时的牌面值，不能再叠力量/敏捷。
未知变量使用基础效果文本；回退原因仅写开发侧审计，不补零或伪造最终值。
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from typing import Any

from release_config import path
from sim.render_audit import note_fallback
from sim.textfmt import render_icu, render_smart, strip_markup

_DB = path("CONTENT_DB", "gamedb/public/v0.111.0")
_KINDS = ("cards", "relics", "potions", "powers", "monsters")
_NAME_KINDS = (*_KINDS, "events", "encounters", "enchantments", "orbs", "acts")
# 只允许有公开计数证据的遗物；counter 不是通用 UI 字段，许多遗物用它
# 存私有 latch（见 RunSimulator.cs 的 RelicLatchFields / SafeRelicCounter）。
# 钢笔尖：uncommon.rs::listener_pen_nib_before_card_played 的 AttacksPlayed；
# 开心小花：relic_effects/happy_flower.rs 的跨战斗回合计数。不推算内部公式。
_VISIBLE_RELIC_COUNTERS = frozenset({"PEN_NIB", "HAPPY_FLOWER"})


@lru_cache(maxsize=1)
def _database() -> dict[str, dict[str, dict[str, Any]]]:
    """各实例共享只读索引；渲染时不修改缓存中的行。"""
    data = {}
    for kind in (*_KINDS, "events", "encounters", "misc"):
        rows = json.loads((_DB / f"{kind}.json").read_text(encoding="utf-8"))
        if kind == "misc":
            for subkind, entries in rows.items():
                data[subkind] = {r["id"]: {**r, "name": {lang: r[lang].get("name", r["id"]) for lang in ("zhs", "eng")}} for r in entries}
        elif kind in ("events", "encounters"):
            # 只索引公开名称，不导出事件正文、后续页面或未来选项。
            data[kind] = {r["id"]: {"id": r["id"], "name": {lang: r[lang]["name"] for lang in ("zhs", "eng")}} for r in rows}
        else:
            data[kind] = {r["id"]: r for r in rows}
    return data


def _id(value: str) -> str:
    """接受引擎 CamelCase、数据库 SNAKE_CASE 和带命名空间的 ID。"""
    value = value.rsplit(".", 1)[-1]
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", value)
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    return value.upper()


def _single(text: Any) -> str:
    return " ".join(str(text).split())


class Descriptions:
    """中文（zhs）/英文（eng）描述，以及按实体 ID 的一致改名。

    不认识的 ID 使用未知描述；不支持的 kind/lang 抛 ValueError。
    同名实体无法从自然语言唯一反推 ID 时，明确列出歧义候选，不武断替换。
    """

    def __init__(self, lang: str = "zhs", names: dict[str, str] | None = None):
        if lang not in ("zhs", "eng"):
            raise ValueError(f"不支持的语言: {lang}")
        self.lang = lang
        self._db = _database()
        self.names = {self._key("cards", k): _single(v) for k, v in (names or {}).items()}
        # 不递归替换别名；避免别名恰好又是另一个实体的原名。
        by_name: dict[str, set[str]] = {}
        for kind in _NAME_KINDS:
            for key, row in self._db[kind].items():
                by_name.setdefault(row["name"][lang], set()).add(key)
        self._replacements = {}
        self._data_replacements = {}
        for original, ids in by_name.items():
            if not any(key in self.names for key in ids):
                continue
            aliases = {self.names.get(key, original) for key in ids}
            label = self._t("名称歧义", "ambiguous name")
            if len(aliases) == 1:
                replacement = next(iter(aliases))
            else:
                options = " / ".join(f"{key}={self.names.get(key, original)}" for key in sorted(ids))
                replacement = f"〔{label}: {options}〕"
            self._replacements[original] = replacement
            # JSON 描述中的歧义只保留候选名称，不暴露数据库实体 ID。
            self._data_replacements[original] = replacement if len(aliases) == 1 else f"〔{label}: {' / '.join(sorted(aliases))}〕"
        # 英文按单词边界匹配；中文长名优先，防止“打击”吞掉“完美打击”。
        all_names = sorted(by_name, key=len, reverse=True)
        pattern = "|".join(re.escape(n) for n in all_names if n)
        if lang == "eng":
            pattern = rf"(?<!\w)(?:{pattern})(?!\w)"
        self._name_pattern = re.compile(pattern)

    def _t(self, zhs: str, eng: str) -> str:
        return zhs if self.lang == "zhs" else eng

    def _text(self, value: str) -> str:
        text = strip_markup(value, self.lang)
        text = self._name_pattern.sub(lambda m: self._replacements.get(m[0], m[0]), text)
        return _single(text)

    def _data_text(self, value: str) -> str:
        text = strip_markup(value, self.lang)
        return _single(self._name_pattern.sub(lambda m: self._data_replacements.get(m[0], m[0]), text))

    def _data_name(self, kind: str, key: str) -> str:
        if key in self.names or key in self._db[kind]:
            return self.name(kind, key)
        return self._t("未知实体", "Unknown entity")

    @staticmethod
    def _number(value: Any) -> int | float | None:
        # 只复制有限数值；不把内部对象、任意字典或 bool 当数值序列化。
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None

    def prose(self, text: str) -> str:
        """公开文本清理：去标记、实体改名、合并成单行，不截断信息。"""
        return self._text(text)

    def clean(self, text: str) -> str:
        """prose 的同义接口。"""
        return self.prose(text)

    def _kind(self, kind: str) -> None:
        if kind not in _NAME_KINDS:
            raise ValueError(f"不支持的实体种类: {kind}")

    def _key(self, kind: str, value: str) -> str:
        key = _id(value)
        # RunManager / card_kinds 的部分 CardId 带 _CARD，但图鉴不带。
        # 只在原 ID 不存在、去后缀确实命中同版本数据库时接受这个别名。
        if kind == "cards" and key not in self._db["cards"] and key.endswith("_CARD") and key[:-5] in self._db["cards"]:
            key = key[:-5]
        if kind == "powers" and key.endswith("_POWER"):
            key = key[:-6]
        if kind == "orbs" and not key.endswith("_ORB"):
            key += "_ORB"
        return key

    def name(self, kind: str, id: str) -> str:
        """实体名称；已知同名基本牌也按 ID 精确改名。"""
        self._kind(kind)
        key = self._key(kind, id)
        if key in self.names:
            return self.names[key]
        row = self._db[kind].get(key)
        return _single(row["name"][self.lang]) if row else _single(id)

    def _reference(self, text: str, reasons: list[str], *, entity: str) -> str:
        # text_status 保留在只读数据库中供开发诊断，不影响公开效果文本。
        note_fallback("static_description", entity=entity, detail=", ".join(dict.fromkeys(reasons)))
        return self._t("基础效果：", "Base effect: ") + text

    def card(self, card: dict, *, in_combat: bool = False,
             damage: dict[int, int] | None = None, block: int | None = None) -> str:
        """兼容文本牌面；与 card_data 共用模板计算，不解析已排版字符串。"""
        return self._card_render(card, in_combat=in_combat, damage=damage, block=block)[0]

    def card_data(self, card: dict, *, in_combat: bool = False,
                  damage: dict[int, int] | None = None, block: int | None = None) -> dict:
        """JSON 白名单牌面；每目标伤害始终为每击，费用类型用英文枚举。"""
        return self._card_render(card, in_combat=in_combat, damage=damage, block=block)[1]

    def _card_render(self, card: dict, *, in_combat: bool = False,
                     damage: dict[int, int] | None = None, block: int | None = None) -> tuple[str, dict]:
        """完整单行牌面。damage 是各目标每击伤害，而非总伤害。

        非战斗场景只称费用为牌面费用；缺少战斗 cost_override 时不假装知道
        全局费用修正。CalculatedDamage 无目标预览，始终注明未悬停目标。
        """
        key = self._key("cards", str(card.get("id", "?")))
        row = self._db["cards"].get(key)
        upgraded = bool(card.get("upgraded", False))
        title = self.name("cards", key) + ("+" if upgraded else "")
        result: dict[str, Any] = {"name": self._data_name("cards", key), "upgraded": upgraded,
                                  "type": self._t("未知", "Unknown"), "rarity": self._t("未知", "Unknown"),
                                  "cost": None, "cost_kind": "unverified", "per_target_damage": []}
        if row is None:
            note_fallback("missing_entity", entity=f"cards:{key}", detail="card description unavailable")
            result["description"] = self._t("效果未知", "Unknown effect")
            if self._number(card.get("cost_override")) is not None:
                result["cost"] = "X" if card["cost_override"] == -1 else card["cost_override"]
                result["cost_kind"] = "current"
            elif self._number(card.get("base_cost")) is not None:
                result["cost"] = "X" if card["base_cost"] == -1 else card["base_cost"]
                result["cost_kind"] = "unverified" if in_combat else "printed"
            return title + "；" + result["description"], result
        result["type"] = row.get("type_zhs" if self.lang == "zhs" else "type") or result["type"]
        result["rarity"] = row.get("rarity_zhs" if self.lang == "zhs" else "rarity") or result["rarity"]
        parts = [title, row.get("type_zhs" if self.lang == "zhs" else "type") or "?"]
        cost = card.get("cost_override")
        cost_label = self._t("当前费用", "Current cost")
        if cost is None:
            cost = card.get("base_cost", row.get("upgraded_cost") if upgraded else None)
            if cost is None:
                cost = row.get("cost")
            cost_label = self._t("牌面费用", "Printed cost")
            if in_combat:
                note_fallback("card_cost", entity=f"cards:{key}", detail="current cost unavailable; printed cost used")
        if row.get("x_cost") or cost == -1:
            cost_text = "X"
        elif cost == -2:
            cost_text = self._t("不可打出", "Unplayable")
        else:
            cost_text = str(cost) if cost is not None else self._t("未知", "unknown")
            if cost is None:
                note_fallback("card_cost", entity=f"cards:{key}", detail="printed cost unavailable")
        parts.append(f"{cost_label}{cost_text}")
        result["cost"] = cost_text if cost in (-1, -2) or row.get("x_cost") else self._number(cost)
        result["cost_kind"] = "current" if card.get("cost_override") is not None else ("unverified" if in_combat or cost is None else "printed")
        cv = card.get("combat_vars") or {}
        stars = card.get("star_cost", row.get("star_cost"))
        if cv.get("star_cost_free_this_combat") or cv.get("star_cost_free_this_turn"):
            stars = 0
        if stars is not None:
            parts.append(self._t(f"星星费用{stars}", f"Star cost {stars}"))
            result["star_cost"] = self._number(stars)
        elif card.get("star_cost_x"):
            parts.append(self._t("星星费用X", "Star cost X"))
            result["star_cost"] = "X"
        keywords = list(row.get("keywords") or [])
        if upgraded:
            for change, enabled in (row.get("upgrade") or {}).items():
                if not enabled or not change.startswith(("add_", "remove_")):
                    continue
                keyword = change.split("_", 1)[1].title()
                if change.startswith("add_") and keyword not in keywords:
                    keywords.append(keyword)
                elif change.startswith("remove_") and keyword in keywords:
                    keywords.remove(keyword)
        for flag in card.get("flags") or []:
            keyword = {"ethereal": "Ethereal", "innate": "Innate", "unplayable": "Unplayable",
                       "sly": "Sly", "retain": "Retain", "exhaust": "Exhaust", "eternal": "Eternal"}.get(flag)
            if keyword and keyword not in keywords:
                keywords.append(keyword)
            elif keyword is None:
                # flags 是可见关键词的专用字段，不接受 combat_vars 的任意键。
                visible = {"sly_turn": self._t("本回合奇巧", "Sly this turn"),
                           "retain_turn": self._t("本回合保留", "Retain this turn")}.get(flag)
                if visible:
                    keywords.append(visible)
                else:
                    note_fallback("card_keywords", entity=f"cards:{key}", detail="unknown keyword omitted")
        if cv.get("ethereal_this_combat") and "Ethereal" not in keywords:
            keywords.append("Ethereal")
        if cv.get("exhaust_on_next_play"):
            keywords.append(self._t("下次打出消耗", "Exhaust on next play"))
        extra_keywords = {self._t("本回合奇巧", "Sly this turn"), self._t("本回合保留", "Retain this turn"), self._t("下次打出消耗", "Exhaust on next play")}
        if keywords:
            labels = []
            for word in keywords:
                entry = self._db["keywords"].get(_id(word))
                if entry or word in extra_keywords:
                    labels.append(entry[self.lang]["name"] if entry else word)
                else:
                    note_fallback("card_keywords", entity=f"cards:{key}", detail="unknown keyword omitted")
            if labels:
                parts.append(self._t("关键词：", "Keywords: ") + "、".join(dict.fromkeys(labels)))
            result["keywords"] = list(dict.fromkeys(self._data_text(label) for label in labels))
        static = row["desc"][self.lang].get("upgraded" if upgraded else "base") or row["desc"][self.lang]["base"]
        template = row["template"][self.lang]
        base_vars = (row.get("vars_upgraded") if upgraded else row.get("vars")) or row.get("vars") or {}
        variables = dict(base_vars)
        variables.update(IfUpgraded=upgraded, InCombat=in_combat, singleStarIcon="[star]", energyPrefix="")
        calculated = sorted(set(re.findall(r"\{(Calculated\w+)", template)))
        reasons: list[str] = []
        multiple_damage = bool(in_combat and damage and len(set(damage.values())) > 1 and "CalculatedDamage" not in calculated)
        if in_combat:
            # 绝不把 codex 的示例 CalculatedDamage=0 当当前牌面数值。
            for var in calculated:
                variables.pop(var, None)
            if calculated and card.get("calculated_value") is not None and len(calculated) == 1:
                variables[calculated[0]] = card["calculated_value"]
            # Damage/Block 只有手牌对齐的引擎预览可作为当前最终值。
            if "Damage" in variables or "{Damage" in template:
                variables.pop("Damage", None)
                if damage and not "CalculatedDamage" in calculated:
                    values = set(damage.values())
                    if len(values) == 1:
                        variables["Damage"] = next(iter(values))
                    else:
                        variables["Damage"] = card.get("base_damage", base_vars.get("Damage"))
                        if variables["Damage"] is None:
                            variables.pop("Damage")
            if "Block" in variables or "{Block" in template:
                variables.pop("Block", None)
                if block is not None:
                    variables["Block"] = block
        else:
            # 战斗外的基础实例值也可能包含永久成长；仍明确是基础值。
            if card.get("base_damage") is not None and "Damage" in variables:
                variables["Damage"] = card["base_damage"]
            if card.get("base_block") is not None and "Block" in variables:
                variables["Block"] = card["base_block"]
        missing: list[str] = []
        try:
            effect = render_smart(template, variables, missing)
        except (ValueError, TypeError, KeyError, IndexError):
            missing.append(self._t("模板格式", "template format"))
            effect = ""
        reasons.extend(missing)
        if re.fullmatch(r"[?？\s]+", template):
            reasons.append(self._t("随机效果模板未解析", "random effect template unresolved"))
        if reasons:
            effect = self._reference(static, reasons, entity=f"cards:{key}")
        elif multiple_damage:
            note_fallback("card_damage", entity=f"cards:{key}", detail="target-dependent damage; base effect used with per-target previews")
            effect = self._t("基础效果（伤害非最终值）：", "Base effect (damage not final): ") + effect
        parts.append(effect)
        description_parts = [effect]
        if in_combat and damage and "CalculatedDamage" not in calculated:
            result["per_target_damage"] = [{"target": target, "damage": self._number(value)} for target, value in sorted(damage.items())
                                           if isinstance(target, int) and not isinstance(target, bool) and self._number(value) is not None]
        if in_combat and self._number(block) is not None and "CalculatedBlock" not in calculated:
            result["block"] = self._number(block)
        if in_combat and "CalculatedBlock" in calculated and self._number(card.get("calculated_value")) is not None:
            result["block"] = self._number(card["calculated_value"])
        if in_combat and damage and "CalculatedDamage" not in calculated and (multiple_damage or reasons or "{Damage" not in template):
            targets = ", ".join(f"{i}→{v}" for i, v in sorted(damage.items()))
            parts.append(self._t(f"各目标每击伤害：{targets}", f"Per-target per-hit damage: {targets}"))
        if in_combat and block is not None and (reasons or "{Block" not in template) and "CalculatedBlock" not in calculated:
            parts.append(self._t(f"当前格挡{block}（已含增益）", f"Current Block {block} (modifiers included)"))
        # JSON 中伤害/格挡预览有独立字段，不重复写进纯效果描述。
        preview_end = len(parts)
        if in_combat and card.get("calculated_value") is not None:
            if calculated and not reasons:
                parts.append(self._t("未悬停目标牌面值；已含适用增益，目标相关值可能不同", "Untargeted face value; applicable modifiers included, target-dependent values may differ"))
            else:
                note_fallback("card_calculated", entity=f"cards:{key}", detail="calculated value variable mapping unavailable")
                parts.append(self._t(f"未悬停目标牌面值{card['calculated_value']}", f"Untargeted face value {card['calculated_value']}"))
        for field, var, has_preview, label in (
            ("base_damage", "Damage", bool(in_combat and (damage or "CalculatedDamage" in calculated and card.get("calculated_value") is not None)), self._t("基础伤害", "Base damage")),
            ("base_block", "Block", bool(in_combat and (block is not None or "CalculatedBlock" in calculated and card.get("calculated_value") is not None)), self._t("基础格挡", "Base Block")),
        ):
            if card.get(field) and not has_preview and (in_combat or var not in variables):
                parts.append(f"{label}{card[field]}" + self._t("（非最终预览）", " (not final preview)"))
        description_parts.extend(parts[preview_end:])
        # 不猜 Rampage/Claw/Generic 等内部状态的公式，更不把任意 scratch 值泄露到文本。
        safe = {"star_cost_free_this_combat", "star_cost_free_this_turn", "ethereal_this_combat", "exhaust_on_next_play"}
        if any(k not in safe for k in cv):
            note_fallback("card_instance", entity=f"cards:{key}", detail="instance effect mapping unavailable; internal variables omitted")
        for field, kind, amount_field, label in (
            ("enchantment", "enchantments", "enchantment_amount", self._t("附魔", "Enchantment")),
            ("affliction", "afflictions", "affliction_stacks", self._t("侵蚀", "Affliction")),
        ):
            if card.get(field):
                value = card[field]
                amount = card.get(amount_field)
                if isinstance(value, (list, tuple)):
                    value, amount = value
                elif isinstance(value, dict):
                    amount = value.get("amount", value.get("stacks", amount))
                    value = value.get("id", value.get("kind", "?"))
                entry = self._db[kind].get(_id(str(value)))
                localized = entry[self.lang] if entry else {}
                note_fallback("static_description", entity=f"{kind}:{_id(str(value))}",
                              detail="static effect used" if entry else "effect description unavailable")
                text = f"{label}：{localized.get('name', self._t('未知效果', 'Unknown effect'))}"
                if amount is not None:
                    text += f"×{amount}"
                reference = localized.get("description")
                if reference:
                    text += "；" + reference
                parts.append(text)
                description_parts.append(text)
        tail_start = len(parts)
        if card.get("affliction_applied_exhaust"):
            parts.append(self._t("侵蚀已赋予消耗", "Affliction granted Exhaust"))
        if card.get("base_replay_count") is not None:
            parts.append(self._t(f"额外重放次数{card['base_replay_count']}", f"Extra replays {card['base_replay_count']}"))
        description_parts.extend(parts[tail_start:])
        result["description"] = self._data_text("；".join(description_parts))
        # title 是精确的 ID 改名，不能再经过自然语言歧义替换。
        return title + "；" + self._text("；".join(str(p) for p in parts[1:] if p)), result

    def entity(self, kind: str, item: str | dict, *, owner: str = "", on_player: bool = True) -> str:
        """兼容文本实体；与 entity_data 共用模板计算。"""
        return self._entity_render(kind, item, owner=owner, on_player=on_player)[0]

    def entity_data(self, kind: str, item: str | dict, *, owner: str = "", on_player: bool = True) -> dict:
        """JSON 白名单实体；不复制来源、uid、内部计数或任意输入字段。"""
        return self._entity_render(kind, item, owner=owner, on_player=on_player)[1]

    def _entity_render(self, kind: str, item: str | dict, *, owner: str = "", on_player: bool = True) -> tuple[str, dict]:
        """遗物/药水/能力/敌人/充能球描述；球的 passive/evoke 已含集中。"""
        if kind not in (*_KINDS, "orbs"):
            raise ValueError(f"不支持的描述种类: {kind}")
        data: dict[str, Any] = {"id": item} if isinstance(item, str) else item
        # 真正的 powers wire 用 name，而不是 id；保留旧调用者的 id 兼容。
        if kind == "orbs":
            # 球的 name 是 LIGHTNING_ORB.title 等本地化键，不是实体 ID。
            fields = ("type", "id", "kind", "name")
        elif kind == "powers":
            fields = ("name", "id", "kind", "type")
        else:
            fields = ("id", "name", "kind", "type")
        identifier = next((data[field] for field in fields if data.get(field) is not None), "?")
        key = self._key(kind, str(identifier))
        if kind == "cards":
            return self._card_render(data)
        result: dict[str, Any] = {"name": self._data_name(kind, key)}
        if kind == "powers":
            result["amount"] = self._number(data.get("amount", data.get("stacks")))
            result["display_amount"] = self._number(data.get("display_amount"))
            result["category"] = "other"
        if kind == "relics":
            for flag in ("is_wax", "is_melted"):
                if isinstance(data.get(flag), bool):
                    result[flag] = data[flag]
        title = self.name(kind, key)
        if kind == "relics":
            flags = []
            if data.get("is_wax") is True:
                flags.append(self._t("蜡制", "Wax"))
            if data.get("is_melted") is True:
                flags.append(self._t("已熔化", "Melted"))
            if flags:
                title += "（" + "、".join(flags) + "）"
        row = self._db[kind].get(key)
        if row is None:
            note_fallback("missing_entity", entity=f"{kind}:{key}", detail="entity description unavailable")
            unknown = self._t("效果未知", "Unknown effect")
            if kind == "relics" and data.get("counter") is not None:
                note_fallback("relic_state", entity=f"relics:{key}", detail="visible counter mapping unavailable")
            result["description"] = unknown
            result["type"] = self._t("未知", "Unknown")
            return title + "；" + unknown, result
        if row.get("rarity"):
            result["rarity"] = row.get("rarity_zhs" if self.lang == "zhs" else "rarity") or self._t("未知", "Unknown")
        if kind == "powers":
            power_type = str(row.get("type") or "")
            if key in ("STRENGTH", "DEXTERITY", "FOCUS") and result["amount"] is not None and result["amount"] < 0:
                power_type = "Debuff"
            result["category"] = {"Buff": "buff", "Debuff": "debuff"}.get(power_type, "other")
            result["type"] = ({"Buff": "增益", "Debuff": "减益"}.get(power_type, "未知") if self.lang == "zhs" else power_type or "Unknown")
        else:
            result["type"] = {"relics": self._t("遗物", "Relic"), "potions": self._t("药水", "Potion"),
                              "orbs": self._t("充能球", "Orb"), "monsters": self._t("敌人", "Monster")}[kind]
        if kind == "orbs":
            localized = row[self.lang]
            template = localized.get("description_raw")
            ctx = {name: data[field] for name, field in (("Passive", "passive"), ("Evoke", "evoke")) if data.get(field) is not None}
            missing: list[str] = []
            if template:
                # Plasma 的原模板以固定能量图标写被动/激发，绑定 wire 的对应
                # 可见值，不从集中推导，也不重复加成。
                if key == "PLASMA_ORB":
                    template = template.replace("{energyPrefix:energyIcons(1)}", "{Passive:energyIcons()}")
                    template = template.replace("{energyPrefix:energyIcons(2)}", "{Evoke:energyIcons()}")
                renderer = render_icu if re.search(r"\{\w+,\s*(?:select|plural),", template) else render_smart
                try:
                    effect = renderer(template, ctx, missing)
                except (ValueError, TypeError, KeyError, IndexError):
                    missing.append(self._t("模板格式", "template format"))
                    effect = ""
            else:
                missing.append(self._t("无动态模板", "no dynamic template"))
                effect = ""
            if missing:
                effect = self._reference(localized.get("description", ""), missing, entity=f"orbs:{key}")
                known = [self._t("可见被动", "Visible passive") + str(ctx["Passive"])] if "Passive" in ctx else []
                if "Evoke" in ctx:
                    known.append(self._t("可见激发", "Visible evoke") + str(ctx["Evoke"]))
                if known:
                    effect += "；" + " / ".join(known)
            result["description"] = self._data_text(effect)
            for field in ("passive", "evoke"):
                if self._number(data.get(field)) is not None:
                    result[field] = self._number(data[field])
            return title + "；" + self._text(effect), result
        amount = data.get("amount", data.get("stacks"))
        if amount is not None:
            title += f"×{amount}"
        if kind == "powers":
            display_amount = data.get("display_amount")
            if display_amount is not None and display_amount != amount:
                # Orbit 的 amount 是能量收益，display_amount 才是可见进度；
                # 二者不能互相覆盖，更不能把私有 counter 当成显示进度。
                title += self._t(f"（显示数值{display_amount}）", f" (display value {display_amount})")
        if kind == "relics":
            counter = data.get("counter")
            if key in _VISIBLE_RELIC_COUNTERS:
                if counter is not None:
                    title += self._t(f"（计数{counter}）", f" (counter {counter})")
                    if self._number(counter) is not None:
                        result["visible_count"] = self._number(counter)
                else:
                    note_fallback("relic_state", entity=f"relics:{key}", detail="visible counter missing")
            elif counter is not None:
                note_fallback("relic_state", entity=f"relics:{key}", detail="visible counter mapping unavailable")
        if kind == "monsters":
            # 招式是公开图鉴资料，不推测 move_state/AI 的下一步。
            moves = " / ".join(m["name"][self.lang] for m in row.get("moves", []))
            effect = self._t("招式：", "Moves: ") + moves
            if not moves:
                note_fallback("monster_moves", entity=f"monsters:{key}", detail="move descriptions unavailable")
        else:
            effect = row["desc"][self.lang]
        if kind == "powers":
            template = row.get("smart_template", {}).get(self.lang)
            if template:
                ctx: dict[str, Any] = {"OnPlayer": on_player, "IsMultiplayer": False, "PlayerCount": 1,
                                       "singleStarIcon": "[star]", "energyPrefix": ""}
                if owner:
                    ctx["OwnerName"] = owner
                if amount is not None:
                    ctx["Amount"] = amount
                    ctx["Amount_cond"] = amount < 0
                    if key in ("STRENGTH", "DEXTERITY", "FOCUS"):
                        # 同版本引擎 powers.json 的 Amount:abs()；ICU 迁移遗漏了 abs。
                        ctx["Amount"] = abs(amount)
                if key == "VULNERABLE":
                    # 同版本 codex/引擎基础描述均为 50%；不推算遗物等全局修正。
                    ctx["DamageIncrease"] = 50
                missing = []
                try:
                    renderer = render_icu if re.search(r"\{\w+,\s*(?:select|plural),", template) else render_smart
                    dynamic = renderer(template, ctx, missing)
                except (ValueError, TypeError, KeyError, IndexError):
                    missing.append(self._t("模板格式", "template format"))
                    dynamic = ""
                if missing:
                    effect = self._reference(effect, missing, entity=f"powers:{key}")
                else:
                    effect = dynamic
            elif amount is not None:
                effect = self._reference(effect, ["no dynamic template"], entity=f"powers:{key}")
            if key in ("WEAK", "VULNERABLE"):
                # entity 没有完整战场，无法知道 Paper Krane / Paper Phrog 等
                # 对倍率的额外修正；标准倍率不是逐目标最终伤害预览。
                effect += self._t("（标准倍率）", " (standard multiplier)")
                note_fallback("power_multiplier", entity=f"powers:{key}", detail="standard multiplier used; battlefield modifiers unavailable")
        if kind == "relics" and data.get("is_melted") is True:
            # 熔化遗物被引擎的 !is_melted 守卫排除，不再把图鉴原效果
            # 当作当前有效增益。没有字段时不反推它是否蜡制或已经熔化。
            effect = self._t("原效果不生效；静态参考：", "Original effect inactive; static reference: ") + effect
        if self.lang == "zhs":
            # 本地化中的机制名 Boss 统一用中文；英文版本保持原文。
            effect = effect.replace("Boss", "首领")
        result["description"] = self._data_text(effect)
        return title + "；" + self._text(effect), result
