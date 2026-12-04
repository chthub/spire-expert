"""merged_v3 的三项清理与两项补充：

1. 只能从9个排除事件获得的实体（假商人的仿冒遗物、旺购徽章与神秘券、木雕事件的两张牌及其状态、
   “商人？？？”）连同引力，按实体编号或唯一中文名从训练集与题库剔除；
2. “值为0且本就不该有”的低信息条目：非储君牌的星星费用0、敌人初始／出场格挡0，训练与题库都删；
3. 问法骨架集中度：绕口骨架整体改写，单骨架超过该类3%的分散到等价问法，仍超出的下采样；
4. 闭卷补题：状态在闭卷中少于2题的，用已有事实（第二批状态记录的源码事实原句）补判断题。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any

from datagen.knowledge.merged_v3.exam import normalized, skeleton, skeleton_parts
from datagen.knowledge.merged_v3.sources import DATA, read_jsonl

Record = dict[str, Any]
SKELETON_CAP = 0.03

# 编号 → （中文名或 None 表示只按编号剔除，原因）
EXCLUDED_ONLY: dict[str, tuple[str | None, str]] = {
    "FAKE_MERCHANT_MONSTER": ("商人？？？", "敌人：只由假商人事件的战斗生成"),
    "FAKE_MERCHANT": ("商人？？？", "事件：默认排除"),
    "GRAVITY": (None, "状态：引力不入训"),
    "FAKE_ANCHOR": ("锚？？？", "遗物：假商人出售的仿冒品"),
    "FAKE_BLOOD_VIAL": ("小血瓶？？？", "遗物：假商人出售的仿冒品"),
    "FAKE_HAPPY_FLOWER": ("开心小花？？？", "遗物：假商人出售的仿冒品"),
    "FAKE_LEES_WAFFLE": ("李家华夫饼？？？", "遗物：假商人出售的仿冒品"),
    "FAKE_MANGO": ("芒果？？？", "遗物：假商人出售的仿冒品"),
    "FAKE_ORICHALCUM": ("奥利哈钢？？？", "遗物：假商人出售的仿冒品"),
    "FAKE_SNECKO_EYE": ("异蛇之眼？？？", "遗物：假商人出售的仿冒品"),
    "FAKE_STRIKE_DUMMY": ("打击木偶？？？", "遗物：假商人出售的仿冒品"),
    "FAKE_MERCHANTS_RUG": ("商人的地毯？？？", "遗物：假商人事件"),
    "FAKE_VENERABLE_TEA_SET": ("古茶具套装？？？", "遗物：假商人出售的仿冒品"),
    "WONGO_CUSTOMER_APPRECIATION_BADGE": (
        "旺购客户感恩徽章",
        "遗物：欢迎来到旺购百货事件",
    ),
    "WONGOS_MYSTERY_TICKET": ("旺购神秘券", "遗物：欢迎来到旺购百货事件"),
    "PECK": (None, "卡牌：只由木雕事件变化得到（“啄击”同名敌人招式保留）"),
    "TORIC_TOUGHNESS": ("坚韧之环", "卡牌及同名状态：只由木雕事件变化得到"),
}
EXCLUDED_NAMES = tuple(
    sorted({name for name, _ in EXCLUDED_ONLY.values() if name}, key=len, reverse=True)
)


def entity_of(row: Record) -> str | None:
    meta = row.get("metadata", {})
    return row.get("entity_id") or meta.get("entity_id") or meta.get("primary_card_id")


def mentions_excluded(row: Record, text: str) -> bool:
    meta = row.get("metadata", {})
    ids = {
        entity_of(row),
        *(meta.get("card_ids") or []),
        *(meta.get("relic_ids") or []),
    }
    return bool(ids & EXCLUDED_ONLY.keys()) or any(
        name in text for name in EXCLUDED_NAMES
    )


def drop(
    rows: list[Record], predicate: Callable[[Record], bool]
) -> tuple[list[Record], dict[str, int]]:
    out, removed = [], Counter()
    for row in rows:
        if predicate(row):
            removed[row.get("metadata", {}).get("source_class", "?")] += 1
        else:
            out.append(row)
    return out, dict(removed)


# ---------------------------------------------------------------- 低信息

_BLOCK_ZERO = re.compile(r"初始格挡|初次出现时拥有多少点格挡|出生格挡|出场格挡")


def low_info_question(question: str, answer: Any, character: str | None) -> bool:
    if answer not in (0, "0") or type(answer) is bool:
        return False
    if "星星" in question and character != "regent":
        return True
    return bool(_BLOCK_ZERO.search(question))


def low_info_train(row: Record) -> bool:
    meta = row["metadata"]
    if meta.get("source_class") != "base":
        return False
    return low_info_question(
        row["prompt"][1]["content"], meta.get("answer_value"), meta.get("character")
    )


def low_info_exam(item: Record) -> bool:
    if item["metadata"].get("source_class") != "base":
        return False
    return low_info_question(item["question"], item["answer"], item.get("character"))


# ---------------------------------------------------------------- 骨架改写

AnswerFix = Callable[[str], str] | None


def _strip_lead(prefix: str) -> Callable[[str], str]:
    return lambda answer: re.sub(rf"^{prefix}[。，,]?", "", answer, count=1)


# 骨架 → （改写模板列表，答案修正，是否整体改写）。{E0}{N0}… 按原题中实体名与数字出现顺序回填。
REWRITES: dict[str, tuple[tuple[str, ...], AnswerFix, bool]] = {
    "进阶〈N〉的〈E〉初始生命可能是〈N〉吗？": (
        (
            "在进阶{N0}遇到{E0}，它的开场生命有没有可能是{N1}？",
            "进阶{N0}时，{E0}刚出场的生命能是{N1}点吗？",
            "{E0}在进阶{N0}开局的生命会不会正好是{N1}？",
        ),
        None,
        False,
    ),
    "在进阶〈N〉，〈E〉初始生命下限是多少？": (
        (
            "进阶{N0}的{E0}，开场生命最低可能是多少？",
            "在进阶{N0}碰到{E0}，它出场时生命最少有多少？",
        ),
        None,
        False,
    ),
    "在进阶〈N〉，〈E〉初始生命上限是多少？": (
        (
            "进阶{N0}的{E0}，开场生命最高可能是多少？",
            "在进阶{N0}碰到{E0}，它出场时生命最多有多少？",
        ),
        None,
        False,
    ),
    "在进阶〈N〉，〈E〉初次出现时的生命在什么范围内？": (
        (
            "进阶{N0}的{E0}刚出场时生命在什么区间？",
            "在进阶{N0}遇到{E0}，它的开场生命范围是多少？",
        ),
        None,
        False,
    ),
    "在进阶〈N〉，没有其他加成时，〈E〉初次出现时拥有多少点格挡？": (
        (
            "进阶{N0}的{E0}刚出场时带多少格挡？",
            "在进阶{N0}遇到{E0}，它开场有几点格挡？",
        ),
        None,
        False,
    ),
    "如果这局没有进入精英房，就一定遇不到〈E〉吗？": (
        ("{E0}是不是只在精英战里出现？", "{E0}只会出现在精英房里吗？"),
        None,
        True,
    ),
    "面对〈E〉，只看开战编组就够了，还是还要留意敌人的〈E〉行为？": (
        ("{E0}除了开场就在，战斗中途还会被别的敌人{E1}出来吗？",),
        None,
        True,
    ),
    "〈E〉在进阶〈N〉—〈N〉〈E〉〈E〉了；只看这招本身，我需要留意什么？": (
        ("进阶{N0}—{N1}的{E0}要用{E2}了，这招会带来什么效果？",),
        None,
        True,
    ),
    "〈E〉在进阶〈N〉〈E〉〈E〉了；只看这招本身，我需要留意什么？": (
        ("进阶{N0}的{E0}要用{E2}了，这招会带来什么效果？",),
        None,
        True,
    ),
    "进阶〈N〉—〈N〉的〈E〉这次选〈E〉，能只看招式名称就忽略它的具体数值和附加效果吗？": (
        ("进阶{N0}—{N1}的{E0}用{E1}时，具体打多少、附带什么？",),
        _strip_lead("不能"),
        True,
    ),
    "进阶〈N〉的〈E〉这次选〈E〉，能只看招式名称就忽略它的具体数值和附加效果吗？": (
        ("进阶{N0}的{E0}用{E1}时，具体打多少、附带什么？",),
        _strip_lead("不能"),
        True,
    ),
    "进阶〈N〉—〈N〉的〈E〉的〈E〉是怎样起作用的？把这次行动的实质效果说清楚。": (
        ("进阶{N0}—{N1}的{E0}的{E1}具体是什么效果？",),
        None,
        True,
    ),
    "进阶〈N〉的〈E〉的〈E〉是怎样起作用的？把这次行动的实质效果说清楚。": (
        ("进阶{N0}的{E0}的{E1}具体是什么效果？",),
        None,
        True,
    ),
    "我要处理进阶〈N〉—〈N〉的〈E〉这次〈E〉，应该按什么伤害或其他效果做〈E〉？": (
        ("进阶{N0}—{N1}的{E0}这回合用{E1}，要防多少伤害、还有什么附加效果？",),
        None,
        True,
    ),
    "我要处理进阶〈N〉的〈E〉这次〈E〉，应该按什么伤害或其他效果做〈E〉？": (
        ("进阶{N0}的{E0}这回合用{E1}，要防多少伤害、还有什么附加效果？",),
        None,
        True,
    ),
}


def class_group(row: Record) -> str:
    cls = row["metadata"]["source_class"]
    return "combo" if cls.startswith("combo_") else cls


def row_skeleton(row: Record) -> str:
    return skeleton(row["prompt"][1]["content"])


def _pick(key: str, n: int) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % n


def rewrite_skeletons(
    qa: list[Record], *, cap: bool = True
) -> tuple[list[Record], Record]:
    """绕口骨架整体改写；高频骨架在原问法与改写之间均匀分散；之后仍超3%的骨架下采样。"""
    rewritten = Counter()
    for row in qa:
        user = row["prompt"][1]["content"]
        head, sep, tail = user.partition("\n")
        skel, entities, numbers = skeleton_parts(head)
        spec = REWRITES.get(skel)
        if spec is None:
            continue
        templates, fix, replace_all = spec
        options = templates if replace_all else (None, *templates)
        choice = options[_pick(row["id"], len(options))]
        if choice is None:
            continue
        values = {f"E{i}": v for i, v in enumerate(entities)} | {
            f"N{i}": v for i, v in enumerate(numbers)
        }
        try:
            new_head = choice.format(**values)
        except (KeyError, IndexError):
            continue
        row["prompt"][1]["content"] = new_head + (sep + tail if sep else "")
        if fix is not None:
            row["completion"][0]["content"] = fix(row["completion"][0]["content"])
        row["metadata"]["question_rewrite"] = skel
        rewritten[class_group(row)] += 1
    kept, dropped = cap_skeletons(qa) if cap else (qa, {})
    return kept, {"rewritten": dict(rewritten), "downsampled": dropped}


def cap_skeletons(
    qa: list[Record], cap: float = SKELETON_CAP
) -> tuple[list[Record], dict[str, int]]:
    totals = Counter(class_group(r) for r in qa)
    by_skel: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for row in qa:
        by_skel[(class_group(row), row_skeleton(row))].append(row)
    drop_ids: set[str] = set()
    dropped = Counter()
    for (group, _), rows in by_skel.items():
        limit = max(int(totals[group] * cap), 1)
        if len(rows) > limit:
            ordered = sorted(
                rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest()
            )
            for r in ordered[limit:]:
                drop_ids.add(r["id"])
                dropped[group] += 1
    return [r for r in qa if r["id"] not in drop_ids], dict(dropped)


def skeleton_stats(qa: list[Record], top: int = 20) -> Record:
    out: Record = {}
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for row in qa:
        groups[class_group(row)][row_skeleton(row)] += 1
    for group, counter in groups.items():
        total = sum(counter.values())
        out[group] = {
            "rows": total,
            "distinct": len(counter),
            "top": [
                {"skeleton": k, "count": v, "share": round(v / total, 4)}
                for k, v in counter.most_common(top)
            ],
        }
    return out


# ---------------------------------------------------------------- 闭卷补题

EXAM_SYSTEM = '你熟悉《杀戮尖塔2》v0.111.0。判断题只输出完整 JSON：{"答案":true} 或 {"答案":false}。'


def supplement_power_exam(exam: list[Record], minimum: int = 2) -> list[Record]:
    """状态在闭卷中不足2题时，用第二批状态记录里的源码事实原句补“说法是否成立”判断题。"""
    have = Counter(
        (i.get("category"), i.get("entity_id") or i["metadata"].get("entity_id"))
        for i in exam
    )
    out = []
    for record in read_jsonl(DATA / "full_batch2_v2/powers/entities.jsonl"):
        entity = record["entity_id"]
        if entity in EXCLUDED_ONLY:
            continue
        need = minimum - have[("powers", entity)]
        if need <= 0:
            continue
        facts = []
        for qa in record["qa"]:
            text = qa.get("basis_fact_text")
            if text and text not in facts:
                facts.append(text)
        for k, fact in enumerate(facts[:need]):
            out.append(
                {
                    "id": f"merged_v3/exam/powers/{entity}/supplement/{k}",
                    "category": "powers",
                    "question_type": "rule",
                    "character": None,
                    "entity_id": entity,
                    "question": f"判断下面关于“{record['name']}”的说法是否成立：{fact}",
                    "answer": True,
                    "system_prompt": EXAM_SYSTEM,
                    "metadata": {
                        "game_version": "v0.111.0",
                        "template_split": "exam",
                        "source_class": "batch2",
                        "origin": "full_batch2_v2/powers/entities.jsonl#basis_fact_text",
                        "entity_id": entity,
                        "basis_fact_text": fact,
                        "supplement": "闭卷不足2题的状态，用已有源码事实原句补判断题",
                    },
                }
            )
    return out


def normalized_question(row: Record) -> str:
    return normalized(row["prompt"][1]["content"])


def excluded_manifest() -> list[Record]:
    return [{"id": k, "name": n, "reason": r} for k, (n, r) in EXCLUDED_ONLY.items()]


def dumps(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False)
