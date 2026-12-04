"""闭卷题库清理与标注：题型分项、问法模板是否见过、训练泄漏与中途评测集。

题型分项（``metadata.exam_skill``）：
- ``recall``：单点记忆；``metadata.template_seen`` 区分问法模板在训练中见过（单点记忆）
  与未见过（换问法）。模板＝题面去掉格式指令后，把实体中文名换成〈E〉、数字换成〈N〉。
- ``calc_simple``／``calc_multi``：1—2 步与多步计算；
- ``combo_l1``—``combo_l4``：组合题各层；
- ``yes_no``：是非题（金标为 JSON 布尔）。
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from functools import cache
from typing import Any

from datagen.knowledge.merged_v3.sources import entity_names

Record = dict[str, Any]
MID_SEED = 20261117
MID_SIZE = 3000
_INSTRUCTION = re.compile(
    r"只输出|请输出|只回答|只答|答案只写|只写(?:数字|结果|一个|“|字母|选项)|只给(?:一个数字|数字|出)"
    r"|用JSON|JSON作答|JSON对象|先写|先列|请先|第一行|最后一行|可以先写|请用自然中文回答|不要附带|只保留“答案”"
)
_DIGITS = re.compile(r"\d+(?:\.\d+)?")


_SENTENCE = re.compile(r"(?<=[。？！?!；;])")


def instruction_free(text: str) -> str:
    """逐句去掉格式指令，保留题意；用于泄漏与模板比较。"""
    lines = []
    for line in text.splitlines():
        kept = "".join(
            part
            for part in _SENTENCE.split(line)
            if part.strip() and not _INSTRUCTION.search(part)
        )
        if kept.strip():
            lines.append(kept)
    return "\n".join(lines).strip()


def normalized(text: str) -> str:
    return re.sub(r"\s+", "", instruction_free(text))


@cache
def _name_index() -> dict[str, tuple[str, ...]]:
    index: dict[str, list[str]] = defaultdict(list)
    for name in entity_names():
        index[name[0]].append(name)
    return {k: tuple(sorted(v, key=len, reverse=True)) for k, v in index.items()}


def skeleton(text: str) -> str:
    """实体名→〈E〉，数字→〈N〉，去掉格式指令与空白。"""
    text = normalized(text)
    index = _name_index()
    out: list[str] = []
    i = 0
    while i < len(text):
        for name in index.get(text[i], ()):
            if text.startswith(name, i):
                out.append("〈E〉")
                i += len(name)
                break
        else:
            out.append(text[i])
            i += 1
    return _DIGITS.sub("〈N〉", "".join(out))


def skeleton_parts(text: str) -> tuple[str, list[str], list[str]]:
    """同 skeleton，另按出现顺序返回被替换的实体名与数字（用于按骨架改写题面）。"""
    text = normalized(text)
    index = _name_index()
    out: list[str] = []
    entities: list[str] = []
    i = 0
    while i < len(text):
        for name in index.get(text[i], ()):
            if text.startswith(name, i):
                out.append("〈E〉")
                entities.append(name)
                i += len(name)
                break
        else:
            out.append(text[i])
            i += 1
    joined = "".join(out)
    return _DIGITS.sub("〈N〉", joined), entities, _DIGITS.findall(joined)


_PARAM_SKIP = {
    "upgraded",
    "ascension",
    "direction",
    "hp_before",
    "hp_loss",
    "lantern",
    "energy_potions",
    "signed_base",
}


def _steps(item: Record) -> int:
    meta = item.get("metadata", {})
    if isinstance(meta.get("steps"), int):
        return meta["steps"]
    if item.get("question_type") in ("upgrade", "hp_change"):
        return 1
    params = meta.get("parameters")
    if isinstance(params, dict):
        return max(
            1,
            sum(
                1
                for k, v in params.items()
                if k not in _PARAM_SKIP and v not in (0, False, None, [], "")
            ),
        )
    return max(1, len(_DIGITS.findall(instruction_free(item["question"]))) - 1)


def exam_skill(item: Record) -> str:
    meta = item["metadata"]
    source = meta["source_class"]
    answer = item["answer"]
    if source.startswith("combo_"):
        return source
    if type(answer) is bool:
        return "yes_no"
    calc = meta.get("answer_policy") == "calculation_last_line" or item.get(
        "question_type"
    ) in (
        "upgrade",
        "hp_change",
        "application",
        "calculation",
    )
    if (
        not calc
        and source == "structure"
        and type(answer) is int
        and item.get("category")
        in (
            "terms",
            "general_rules",
            "encounter_rules",
        )
    ):
        calc = not re.search(r"几阶|容量上限|开局的初始金币", item["question"])
    if calc:
        return "calc_simple" if _steps(item) <= 2 else "calc_multi"
    return "recall"


def low_information(item: Record) -> bool:
    """答案恒为0的记忆题：非储君牌的星星费用、敌人初始格挡。保留在全库，排除出中途集。"""
    if (
        item["metadata"]["source_class"] != "base"
        or item["answer"] != 0
        or type(item["answer"]) is not int
    ):
        return False
    question = item["question"]
    if "星星" in question and item.get("character") != "regent":
        return True
    return "初始格挡" in question


def _bigrams(text: str) -> frozenset[str]:
    return frozenset(text[i : i + 2] for i in range(len(text) - 1))


TEMPLATE_NEAR = 0.7


def template_label(
    skel: str,
    source_class: str,
    index: dict[str, list[frozenset[str]]],
    exact: set[str],
) -> tuple[str, float]:
    """exact：训练里有完全相同的模板；near：同来源类别最相近训练模板的字二元组 Jaccard≥0.7；否则 unseen。"""
    if skel in exact:
        return "seen_exact", 1.0
    grams = _bigrams(skel)
    best = 0.0
    size = len(grams)
    for other in index.get(source_class, ()):
        if not size * 0.5 <= len(other) <= size * 2:
            continue  # Jaccard 不超过两集合大小之比，差距过大的模板不可能接近
        union = len(grams | other)
        if union:
            best = max(best, len(grams & other) / union)
    return ("seen_near" if best >= TEMPLATE_NEAR else "unseen"), round(best, 3)


def annotate(
    exam: list[Record], train_rows: list[Record]
) -> tuple[list[Record], Record]:
    """标注题型分项与模板；删去与训练题面相同或题库内部重复的题。"""
    train_questions = {
        normalized(r["prompt"][1]["content"])
        for r in train_rows
        if r["sample_type"] == "qa"
    }
    train_skeletons: dict[str, set[str]] = defaultdict(set)
    class_skeletons: dict[str, set[str]] = defaultdict(set)
    for r in train_rows:
        if r["sample_type"] != "qa":
            continue
        skel = skeleton(r["prompt"][1]["content"])
        train_skeletons[skel].add(str(r["metadata"].get("entity_id", "")))
        class_skeletons[r["metadata"]["source_class"]].add(skel)
    # 组合题题面是整段局面，模板只判完全相同，不做相似度。
    gram_index = {
        cls: [_bigrams(s) for s in skels]
        for cls, skels in class_skeletons.items()
        if not cls.startswith("combo_")
    }
    exact = set(train_skeletons)
    label_cache: dict[tuple[str, str], tuple[str, float]] = {}
    kept: list[Record] = []
    leaks: list[Record] = []
    seen: dict[tuple[str, str], Record] = {}
    duplicates: list[Record] = []
    same_entity_template = 0
    for item in exam:
        key = (
            normalized(item["question"]),
            repr(sorted((item.get("choices") or {}).items())),
        )
        if key[0] in train_questions:
            leaks.append(
                {
                    "id": item["id"],
                    "source_class": item["metadata"]["source_class"],
                    "question": item["question"],
                }
            )
            continue
        if key in seen:
            duplicates.append(
                {
                    "id": item["id"],
                    "duplicate_of": seen[key]["id"],
                    "same_answer": seen[key]["answer"] == item["answer"],
                }
            )
            continue
        seen[key] = item
        meta = item["metadata"]
        skel = skeleton(item["question"])
        label_key = (skel, meta["source_class"])
        if label_key not in label_cache:
            label_cache[label_key] = template_label(
                skel, meta["source_class"], gram_index, exact
            )
        meta["template_seen"], meta["template_similarity"] = label_cache[label_key]
        entity = str(item.get("entity_id") or meta.get("entity_id") or "")
        if entity and entity in train_skeletons.get(skel, ()):
            same_entity_template += 1
        meta["exam_skill"] = exam_skill(item)
        if low_information(item):
            meta["low_information"] = True
        kept.append(item)
    report = {
        "removed_train_leaks": len(leaks),
        "removed_exam_duplicates": len(duplicates),
        "duplicate_answer_conflicts": sum(
            1 for d in duplicates if not d["same_answer"]
        ),
        "same_entity_same_template": same_entity_template,
        "leak_examples": leaks[:20],
        "duplicate_examples": duplicates[:20],
        "leaks_by_class": dict(Counter(x["source_class"] for x in leaks)),
    }
    return kept, report


def mid_set(
    exam: list[Record], size: int = MID_SIZE, seed: int = MID_SEED
) -> tuple[list[Record], Record]:
    """按（来源类别，题型分项）分层；层配额按规模平方根分配、每层至少30题（不足全取）。"""
    strata: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for item in exam:
        meta = item["metadata"]
        if meta.get("low_information"):
            continue
        strata[(meta["source_class"], meta["exam_skill"])].append(item)
    keys = sorted(strata)
    floor_quota = {k: min(len(strata[k]), 30) for k in keys}
    remaining = size - sum(floor_quota.values())
    weights = {
        k: math.sqrt(len(strata[k])) for k in keys if len(strata[k]) > floor_quota[k]
    }
    total_weight = sum(weights.values())
    extra = (
        {k: remaining * w / total_weight for k, w in weights.items()}
        if total_weight
        else {}
    )
    quota = dict(floor_quota)
    for k, value in extra.items():
        quota[k] = min(len(strata[k]), floor_quota[k] + int(value))
    # 余数按小数部分依次补足，不超过层大小。
    order = sorted(extra, key=lambda k: extra[k] - int(extra[k]), reverse=True)
    while sum(quota.values()) < size and order:
        progressed = False
        for k in order:
            if sum(quota.values()) >= size:
                break
            if quota[k] < len(strata[k]):
                quota[k] += 1
                progressed = True
        if not progressed:
            break
    rng = random.Random(seed)
    chosen: list[Record] = []
    for k in keys:
        pool = sorted(strata[k], key=lambda x: str(x["id"]))
        chosen += rng.sample(pool, quota[k])
    chosen.sort(key=lambda x: str(x["id"]))
    report = {
        "seed": seed,
        "size": len(chosen),
        "strata": [
            {
                "source_class": k[0],
                "exam_skill": k[1],
                "pool": len(strata[k]),
                "chosen": quota[k],
            }
            for k in keys
        ],
    }
    return chosen, report
