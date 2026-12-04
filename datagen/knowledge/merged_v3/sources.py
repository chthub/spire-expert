"""五类既有知识数据的只读加载与字段统一。

只读 ``data/knowledge/v0/`` 下的冻结目录，不写回。统一后的训练行沿用
``train/sft/knowledge_data.py`` 的格式：问答 ``prompt``／``completion``、
``completion_only``；文档 ``text``、``full_text``。每行 ``metadata.source_class``
标来源类别：base（第一批）、structure（结构）、batch2（第二批）、mechanism（机制）、
combo_l1—combo_l4（组合各层）。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/knowledge/v0"
VERSION = "v0.111.0"
SOURCE_CLASSES = (
    "base",
    "structure",
    "batch2",
    "mechanism",
    "combo_l1",
    "combo_l2",
    "combo_l3",
    "combo_l4",
)
CLASS_ZH = {
    "base": "第一批基础",
    "structure": "结构知识",
    "batch2": "第二批（行为树／事件／能力）",
    "mechanism": "机制讲解",
    "combo_l1": "组合第1层（两两原生夹具）",
    "combo_l2": "组合第2层（整回合出牌）",
    "combo_l3": "组合第3层（实战局面）",
    "combo_l4": "组合第4层（选项识别）",
}
COMBO_FILES = {1: "pairs", 2: "turns", 3: "real", 4: "identify"}
# 组合题训练行只保留可追溯的少量元数据；原始快照与证据留在 full_combo/。
COMBO_META_KEYS = (
    "kind",
    "character",
    "seed",
    "split_seed",
    "question_type",
    "task",
    "hand_card_ids",
    "card_ids",
    "relic_ids",
    "primary_card_id",
    "mechanism_group",
    "response_format",
    "canonical_question_hash",
    "ascension",
    "act",
)


def read_jsonl(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


# ---------------------------------------------------------------- 是非统一

_YES_NO_JSON = re.compile(r'("答案"\s*:\s*)"(是|否)"')
_YES_NO_INSTRUCTIONS = (
    ("值写“是”或“否”", "值写布尔值true或false"),
    ("值为“是”或“否”", "值为布尔值true或false"),
)


def unify_yes_no(row: Record) -> bool:
    """JSON 回答中的“是/否”字符串改为布尔，并同步改写格式指令；返回是否修改。"""
    completion = row["completion"][0]["content"]
    if not _YES_NO_JSON.search(completion):
        return False
    try:
        parsed = json.loads(completion)
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, dict) or parsed.get("答案") not in ("是", "否"):
        return False
    parsed["答案"] = parsed["答案"] == "是"
    row["completion"][0]["content"] = json.dumps(parsed, ensure_ascii=False)
    user = row["prompt"][1]["content"]
    for old, new in _YES_NO_INSTRUCTIONS:
        user = user.replace(old, new)
    row["prompt"][1]["content"] = user
    row["metadata"]["yes_no_unified"] = True
    return True


# ---------------------------------------------------------------- 训练行


def _tag(row: Record, source_class: str, origin: str) -> Record:
    meta = row.setdefault("metadata", {})
    meta["source_class"] = source_class
    meta["origin"] = origin
    return row


def is_zero_delta_calc(row_meta: Record, answer: Any) -> bool:
    """旧形态“升级差／生命差为0”的计算题：无信息量，从训练与题库移除。"""
    return (
        row_meta.get("question_type") in ("upgrade", "hp_change")
        and answer == 0
        and type(answer) is int
    )


def base_qa() -> tuple[list[Record], dict[str, int]]:
    rows, stats = [], {"loaded": 0, "removed_zero_delta": 0}
    for row in read_jsonl(DATA / "full_v2/qa.jsonl"):
        stats["loaded"] += 1
        meta = row["metadata"]
        if is_zero_delta_calc(meta, meta.get("answer_value")):
            stats["removed_zero_delta"] += 1
            continue
        rows.append(_tag(row, "base", "full_v2/qa.jsonl"))
    return rows, stats


def structure_qa() -> list[Record]:
    return [
        _tag(r, "structure", "full_structure/qa.jsonl")
        for r in read_jsonl(DATA / "full_structure/qa.jsonl")
    ]


def batch2_qa() -> list[Record]:
    return [
        _tag(r, "batch2", "full_batch2_v2/qa_train.jsonl")
        for r in read_jsonl(DATA / "full_batch2_v2/qa_train.jsonl")
    ]


def mechanism_qa() -> list[Record]:
    path = DATA / "full_mechanism/engine_verification/trainable_qa.jsonl"
    return [
        _tag(r, "mechanism", "full_mechanism/engine_verification/trainable_qa.jsonl")
        for r in read_jsonl(path)
    ]


def _combo_row(raw: Record, layer: int) -> Record:
    messages = raw["messages"]
    if [m["role"] for m in messages] != ["system", "user", "assistant"]:
        raise ValueError(f"{raw['id']}: 组合题消息角色不是 system/user/assistant")
    meta = {k: raw["metadata"][k] for k in COMBO_META_KEYS if k in raw["metadata"]}
    meta.update(
        render=raw["metadata"].get("render", "original"),
        game_version=raw["metadata"].get("game_version", VERSION),
        template_split="train",
        layer=layer,
        question_type=f"combo_{COMBO_FILES[layer]}",
        answer_value=raw.get("answer"),
    )
    return _tag(
        {
            "id": raw["id"],
            "sample_type": "qa",
            "loss_mode": "completion_only",
            "prompt": [
                {"role": "system", "content": messages[0]["content"]},
                {"role": "user", "content": messages[1]["content"]},
            ],
            "completion": [{"role": "assistant", "content": messages[2]["content"]}],
            "metadata": meta,
        },
        f"combo_l{layer}",
        f"full_combo/train_selected/{COMBO_FILES[layer]}_train.jsonl",
    )


NATURAL_LAYERS = (1, 4)


def _combo_source(layer: int, split: str) -> list[Record]:
    """第1、4层用自然语言重写后的同一批记录；第2、3层原样。"""
    if layer in NATURAL_LAYERS:
        from datagen.knowledge.merged_v3.combo_render import rendered

        return list(rendered(layer, split)[0])
    name = COMBO_FILES[layer]
    path = (
        f"full_combo/train_selected/{name}_train.jsonl"
        if split == "train"
        else f"full_combo/{name}_exam.jsonl"
    )
    return list(read_jsonl(DATA / path))


def combo_qa() -> list[Record]:
    rows = []
    for layer in COMBO_FILES:
        for raw in _combo_source(layer, "train"):
            rows.append(_combo_row(raw, layer))
    return rows


def documents() -> tuple[list[Record], list[Record]]:
    """返回（实体文档，公共引擎文档）。结构文档是生产规则的中文原文，并入实体文档。"""
    entity: list[Record] = []
    for cls, rel in (
        ("base", "full_v2/entity_documents.jsonl"),
        ("structure", "full_structure/entity_documents.jsonl"),
        ("batch2", "full_batch2_v2/entity_documents_train.jsonl"),
    ):
        entity += [_tag(r, cls, rel) for r in read_jsonl(DATA / rel)]
    engine = [
        _tag(r, "base", "full_v2/engine_documents.jsonl")
        for r in read_jsonl(DATA / "full_v2/engine_documents.jsonl")
    ]
    for row in entity:
        row["sample_type"] = "entity_document"
    return entity, engine


# ---------------------------------------------------------------- 闭卷


def _exam(item: Record, source_class: str, origin: str) -> Record:
    meta = item.setdefault("metadata", {})
    meta["source_class"] = source_class
    meta["origin"] = origin
    return item


def base_exam() -> tuple[list[Record], dict[str, int]]:
    items, stats = [], {"loaded": 0, "removed_zero_delta": 0}
    for item in read_jsonl(DATA / "full_v2/exam.jsonl"):
        stats["loaded"] += 1
        if is_zero_delta_calc(item, item["answer"]):
            stats["removed_zero_delta"] += 1
            continue
        items.append(_exam(item, "base", "full_v2/exam.jsonl"))
    return items, stats


def structure_exam() -> list[Record]:
    return [
        _exam(i, "structure", "full_structure/exam.jsonl")
        for i in read_jsonl(DATA / "full_structure/exam.jsonl")
    ]


def batch2_exam() -> list[Record]:
    out = []
    for item in read_jsonl(DATA / "full_batch2_v2/exam.jsonl"):
        item.setdefault("question_type", f"batch2_{item['category']}")
        item.setdefault("character", None)
        out.append(_exam(item, "batch2", "full_batch2_v2/exam.jsonl"))
    return out


def mechanism_exam() -> list[Record]:
    path = DATA / "full_mechanism/engine_verification/trainable_exam.jsonl"
    return [
        _exam(i, "mechanism", "full_mechanism/engine_verification/trainable_exam.jsonl")
        for i in read_jsonl(path)
    ]


def combo_exam() -> list[Record]:
    out = []
    for layer, name in COMBO_FILES.items():
        for raw in _combo_source(layer, "exam"):
            messages = raw["messages"]
            meta = {
                k: raw["metadata"][k] for k in COMBO_META_KEYS if k in raw["metadata"]
            }
            meta.update(
                game_version=raw["metadata"].get("game_version", VERSION),
                template_split="exam",
                layer=layer,
                answer_policy="json_object",
                answer_text=raw.get("answer_text"),
            )
            character = raw["metadata"].get("character")
            out.append(
                _exam(
                    {
                        "id": raw["id"],
                        "category": f"combo_l{layer}",
                        "question_type": f"combo_{name}",
                        "character": character.lower()
                        if isinstance(character, str)
                        else None,
                        "question": messages[1]["content"],
                        "answer": raw["answer"],
                        "system_prompt": messages[0]["content"],
                        "metadata": meta,
                    },
                    f"combo_l{layer}",
                    f"full_combo/{name}_exam.jsonl",
                )
            )
    return out


@cache
def entity_names() -> tuple[str, ...]:
    """全部中文实体名（卡牌、遗物、药水、敌人及招式、状态、事件、角色），长名优先。"""
    db = ROOT / f"gamedb/{VERSION}"
    names: set[str] = set()
    for kind in ("cards", "relics", "potions", "monsters", "powers"):
        for row in json.loads((db / f"{kind}.json").read_text()):
            names.add(row["name"]["zhs"])
            for move in row.get("moves") or []:
                names.add(move["name"]["zhs"])
    for row in json.loads((db / "events.json").read_text()):
        names.add(row["zhs"]["name"])
    misc = json.loads((db / "misc.json").read_text())
    for row in misc.get("characters", []):
        names.add(row["zhs"]["name"])
    return tuple(sorted((n for n in names if n and len(n) >= 2), key=len, reverse=True))
