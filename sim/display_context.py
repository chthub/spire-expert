"""共享展示上下文：本地化、实体名称和格式化，不抽取游戏状态。"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

from sim.descriptions import Descriptions
from sim.render_audit import note_fallback

_CHARACTERS = {
    "ironclad": ("铁甲战士", "Ironclad"), "silent": ("静默猎手", "Silent"),
    "defect": ("故障机器人", "Defect"), "regent": ("储君", "Regent"),
    "necrobinder": ("亡灵契约师", "Necrobinder"),
}


class RenderTooLong(ValueError):
    """超过调用方指定的 tokenizer 预算；不得静默截掉决策信息。"""


class DisplayContext:
    """供观察构建器与序列化器共用的纯展示工具。"""

    def __init__(
        self, lang: str = "zhs", names: dict[str, str] | None = None, *,
        token_count: Callable[[str], int] | None = None, max_combat_tokens: int = 1500,
    ) -> None:
        self.text = Descriptions(lang, names)
        self.lang = lang
        self.token_count = token_count
        self.max_combat_tokens = max_combat_tokens

    def tr(self, zh: str, en: str) -> str:
        return zh if self.lang == "zhs" else en

    def section(self, label: str, lines: list[str]) -> list[str]:
        return [label + "：", *(lines or [self.tr("无", "None")])]

    def card_name(self, card: Mapping[str, Any]) -> str:
        return self.text.name("cards", card["id"]) + ("+" if card.get("upgraded") else "")

    def pile(self, cards: list[dict[str, Any]]) -> str:
        # 只使用名字和升级标记；忽略顺序、stable_idx、实例 uid 及内部变量。
        counts = Counter(self.card_name(c) for c in cards)
        return "、".join(f"{name} ×{n}" for name, n in sorted(counts.items())) or self.tr("无", "None")

    def _intent(self, intent: dict[str, Any], damage_known: bool) -> tuple[str, int | None]:
        kind = intent["kind"]
        if kind in ("Attack", "DeathBlow"):
            damage = intent.get("effective_amount")
            hits = intent.get("times", 1)
            prefix = self.tr("濒死一击", "Death blow") if kind == "DeathBlow" else self.tr("攻击", "Attack")
            if damage is None or not damage_known:
                note_fallback("intent_damage", entity=kind, detail="effective damage unavailable")
                return prefix + self.tr("（伤害未知）", " (damage unknown)"), None
            total = damage * hits
            return f"{prefix} {damage} × {hits} = {total}", total
        labels = {
            "Defend": ("防御", "Defend"), "Buff": ("强化", "Buff"),
            "Debuff": ("施加负面效果", "Debuff"), "DebuffStrong": ("强力负面效果", "Strong debuff"),
            "Sleep": ("睡眠", "Sleep"), "Stun": ("眩晕", "Stun"),
            "StatusCard": ("塞入状态牌", "Add status cards"), "Summon": ("召唤", "Summon"),
            "Heal": ("治疗", "Heal"), "Escape": ("逃跑", "Escape"), "Unknown": ("未知", "Unknown"),
        }
        if kind not in labels:
            note_fallback("intent_kind", entity=kind, detail="intent label unavailable")
        return self.tr(*labels.get(kind, ("未知意图", "Unknown intent"))), 0 if kind in labels and kind != "Unknown" else None
