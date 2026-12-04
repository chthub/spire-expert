"""merged_v4 追加排除清单：答案来自“状态重建”且局面含重建失真实体的条目（不改 merged_v4 本身）。

失真实体来自 ``audit_roundtrip``（原生建局 vs state_to_dict→state_from_dict 重建后，同一动作序列的行为差分）。
merged_v4 构建时已去掉版本关键词丢失的牌（幻景、打碎、同步、大限已至、蜃景）与谋杀、疯狂科学、毒性爆发的组合题和伤害计算题；
这里补上审计新发现、且只能用重建状态复现的条目：
- 战斗内实例状态丢失：黄金斧（本场已打出牌数）、追踪之刃（君王之剑全体目标）、吞噬生命（能力实例重复）、
  紧追不放（本回合标记不过期）——组合题以它们为手牌／成员的条目；
- 敌人：直飞产卵虫、胧光怪、雾菇、组装师召唤后，重建会把召唤物排到召唤者前面（目标序号与行动顺序改变）；
  偷窃草蜢重建后丢失已偷走的牌——组合题局面含这些敌人或其召唤物的条目。
单次打出、开局行动、属性数值等经核对与原生一致的条目不列入。

另并入三类用户确认的事实：
- 瓦解、心灵腐化、懒惰、衰朽是二层首领知识恶魔“知识的诅咒”二选一的选项（选后给玩家上同名能力，不进牌组），
  不是可打出的牌：把它们当普通卡牌出的关键词、能否打出、费用、去向题，以及把“知识的诅咒”写成固定“瓦解＋6”的题；
- 疯狂科学由事件“打造时间”（TINKER_TIME）按所选类型与附加效果生成，牌面不固定：把它当单一固定牌出的题（名称题除外）；
- 能力“领袖气质”（LEADERSHIP）在上游没有任何施加来源，单人遇不到：涉及它的题。

运行：``uv run python -m datagen.knowledge.merged_v4_exclusions``，输出 ``data/knowledge/v0/merged_v4_exclusions.jsonl``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/knowledge/v0/merged_v4"
OUT = ROOT / "data/knowledge/v0/merged_v4_exclusions.jsonl"
STATE_CARDS = {
    "GOLD_AXE": "黄金斧的本场已打出牌数计数在重建时清零",
    "SEEKING_EDGE": "追踪之刃给君王之剑的全体目标状态在重建后丢失",
    "DEVOUR_LIFE": "吞噬生命的能力实例在重建后重复",
    "SIC_EM": "紧追不放的本回合标记在重建后不再过期",
}
MONSTERS = {
    "直飞产卵虫": "召唤物站位顺序",
    "结实的卵": "召唤物站位顺序",
    "胧光怪": "召唤物站位顺序",
    "寄生惧魔": "召唤物站位顺序",
    "雾菇": "召唤物站位顺序",
    "利齿之眼": "召唤物站位顺序",
    "组装师": "召唤物站位顺序",
    "守护机器人": "召唤物站位顺序",
    "噪音机器人": "召唤物站位顺序",
    "戳刺机器人": "召唤物站位顺序",
    "电击机器人": "召唤物站位顺序",
    "偷窃草蜢": "已偷走的牌",
}


def _ids(row: Record) -> set[str]:
    meta = row.get("metadata", {})
    ids = {meta.get("entity_id"), row.get("entity_id"), meta.get("primary_card_id")}
    ids |= set(meta.get("card_ids") or []) | {
        str(c).split("+")[0] for c in meta.get("hand_card_ids") or []
    }
    return {str(i) for i in ids if i}


def _text(row: Record) -> str:
    if "prompt" in row:
        return row["prompt"][1]["content"]
    if "question" in row:
        return (
            row["question"]
            + json.dumps(row.get("choices"), ensure_ascii=False)
            + str(row.get("answer"))
        )
    return str(row.get("text", ""))


CURSE_TOKENS = {"DISINTEGRATION", "MIND_ROT", "SLOTH", "WASTE_AWAY"}
CARD_RULE_TYPES = {
    "keywords",
    "rule",
    "unplayable",
    "cost_rule",
    "number",
    "upgrade",
    "keyword_consequence",
    "calculation",
}
NAME_TYPES = {"identity", "identity_zh_en", "identifier"}


def special_reason(row: Record) -> str | None:
    meta = row.get("metadata", {})
    entity = meta.get("entity_id") or row.get("entity_id")
    qtype = meta.get("question_type") or row.get("question_type")
    text = _text(row) + ("" if "prompt" not in row else row["completion"][0]["content"])
    if entity in CURSE_TOKENS and qtype in CARD_RULE_TYPES:
        return "知识恶魔诅咒选项不是可打出的牌：关键词／能否打出／费用类题目不适用"
    if (
        "知识的诅咒" in text
        and "瓦解" in text
        and not any(n in text for n in ("心灵腐化", "懒惰", "衰朽"))
    ):
        return "把知识的诅咒写成固定施加瓦解；实为瓦解与另一负面效果二选一，最多3次，瓦解依次为6／7／8"
    if entity == "MAD_SCIENCE" and qtype not in NAME_TYPES:
        return "疯狂科学由事件打造时间按所选类型与附加效果生成，牌面不固定"
    if entity == "LEADERSHIP" or "领袖气质" in text or "LEADERSHIP" in text:
        return "领袖气质在上游没有任何施加来源，单人遇不到"
    return None


def reason(row: Record) -> str | None:
    special = special_reason(row)
    if special:
        return special
    meta = row.get("metadata", {})
    if not str(meta.get("source_class", "")).startswith("combo_"):
        return None
    hit = sorted(_ids(row) & set(STATE_CARDS))
    if hit:
        return "状态重建失真：" + "；".join(STATE_CARDS[h] for h in hit)
    text = _text(row)
    mons = sorted({n for n in MONSTERS if n in text})
    if mons:
        return (
            "状态重建失真：局面含"
            + "、".join(mons)
            + "，重建后"
            + "、".join(sorted({MONSTERS[m] for m in mons}))
            + "改变"
        )
    return None


def build() -> list[Record]:
    out = []
    for name in ("qa.jsonl", "exam.jsonl", "entity_documents.jsonl"):
        for line in (SRC / name).open():
            row = json.loads(line)
            if name == "entity_documents.jsonl":
                why = (
                    special_reason(row)
                    if (row.get("metadata", {}).get("entity_id") == "LEADERSHIP")
                    else None
                )
            else:
                why = reason(row)
            if why:
                out.append(
                    {
                        "id": row["id"],
                        "file": name,
                        "source_class": row["metadata"].get("source_class"),
                        "reason": why,
                    }
                )
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    return out


if __name__ == "__main__":
    from collections import Counter

    rows = build()
    print(len(rows), Counter((r["file"], r["source_class"]) for r in rows))
