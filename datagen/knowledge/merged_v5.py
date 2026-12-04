"""知识数据 merged_v5：按第三轮训练结果补齐作答形式、修题库、并入首领专题与新增引擎实证内容。

``uv run python -m datagen.knowledge.merged_v5 [--force] [--reuse-work]`` 生成 ``data/knowledge/v0/merged_v5/``。
merged_v3、merged_v3_1、merged_v4、merged_v4_exclusions.jsonl、merged_v5_boss 只读。引擎部分（首领专题重跑、
往返补丁后的组合题重放、回合结束结算顺序、相近牌、疯狂科学、公告机制）的中间结果放
``data/knowledge/v0/merged_v5_work/``，``--reuse-work`` 时复用。

相对 merged_v4 的改动见 ``log/知识数据_merged_v5.md``。要点：
1. 作答形式：关键词后果、结算顺序、相近牌辨析、升级对比等类别每个事实同时有自然语言、选择／是非、只答数值、
   JSON 作答多种训练形式；各类别约三成训练问答改写成题库的作答协议（题库 system＋JSON 题面＋JSON 作答）。
   题库同样混合多种形式；训练与题库“事实×局面”不重叠、题面不逐字重复。
2. 关键词：补带完整牌面的关键词判断、逐个关键词是非题与选择题；题库按“有关键词／金标为无”分层到大致均衡。
3. 从牌面描述出发推导的计算题（取自描述的数值→算式→结果），留出牌名单沿用 merged_v4。
4. 机制反推自由作答改为因果推断（给现象问原因、两种情形问区别、纠正错误说法），保留四选一。
5. 首领专题重跑并入，手工题与程序化题的金标改为可判分的形式。
6. 英文问答进默认清单，A/B 对照保留；exam_en 补 character。
7. 补丁0002后重放此前因状态重建失真去掉的组合题，仍失真的继续排除；夹具重建统一走安全入口。
8. 新增：疯狂科学（打造时间事件选项→牌面）、公告核对的27条机制理解题。
9. merged_v4 追加排除改为在构建时从源头判定；宠物／结构体的9999占位生命题去掉；标识符题不进主指标。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Any

from datagen.knowledge.merged_v3 import sources
from datagen.knowledge.merged_v3.build import (
    DOC_VARIANTS,
    canonical_qa_sha,
    count_tokens,
    write_jsonl,
)
from datagen.knowledge.merged_v3.exam import instruction_free, normalized
from eval.knowledge_exam import CALCULATION_SYSTEM_PROMPT

Record = dict[str, Any]
DATA = sources.DATA
ROOT = sources.ROOT
SRC = DATA / "merged_v4"
SRC_V3 = DATA / "merged_v3"
SRC_V31 = DATA / "merged_v3_1"
OUT = DATA / "merged_v5"
WORK = DATA / "merged_v5_work"
VERSION = "v0.111.0"
TRAIN_SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答。"
    "数值默认指没有其他加成时的牌面值；计算题按题目给出的条件回答。"
)
EXAM_BASE = "回答《杀戮尖塔2》v0.111.0 的闭卷题。数值默认指没有其他加成的牌面值。"
SYS = {
    "choice": EXAM_BASE + '只输出完整 JSON：{"答案":"选项字母"}，不要写解释。',
    "yes_no": EXAM_BASE
    + '只输出完整 JSON：{"答案":true} 或 {"答案":false}，不要写解释。',
    "number": EXAM_BASE + '只输出完整 JSON：{"答案":数字}，数字不加引号，不要写解释。',
    "text": EXAM_BASE
    + '只输出完整 JSON：{"答案":"……"}，答案只写题目所问的内容，不要写解释。',
    "list": EXAM_BASE + '只输出完整 JSON：{"答案":[...]}，不要写解释。',
    "calc": CALCULATION_SYSTEM_PROMPT,
}
EN_BASE = "Closed-book question about Slay the Spire 2 v0.111.0. "
EN_SYS = {
    "number": EN_BASE
    + 'Numbers mean the printed value with no other modifiers. Output only a complete JSON object: {"answer": number}. No explanation.',
    "yes_no": EN_BASE
    + 'Output only a complete JSON object: {"answer": true} or {"answer": false}. No explanation.',
    "text": EN_BASE
    + 'Output only a complete JSON object: {"answer": "..."} containing only what is asked. No explanation.',
}
CALC_HINT = "可以先写一行算式，最后一行只写结果数字。"
FORMS = ("natural", "choice", "yes_no", "number", "calc", "text", "list", "json_object")


def json_object_system(keys: list[str]) -> str:
    return EXAM_BASE + f"只输出 JSON 对象，键为：{'、'.join(keys)}，不要写解释。"


def _h(*key: object) -> int:
    return int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:12], 16)


def _rng(*key: object) -> random.Random:
    return random.Random(_h(*key))


@cache
def gamedb(kind: str) -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / f"gamedb/{VERSION}/{kind}.json").read_text())
    }


def read(path: Path) -> list[Record]:
    return list(sources.read_jsonl(path))


# ---------------------------------------------------------------- 形式渲染


def natural_row(rid: str, q: str, a: str, meta: Record) -> Record:
    return {
        "id": rid,
        "sample_type": "qa",
        "loss_mode": "completion_only",
        "prompt": [
            {"role": "system", "content": TRAIN_SYSTEM},
            {"role": "user", "content": q},
        ],
        "completion": [{"role": "assistant", "content": a}],
        "metadata": {
            "game_version": VERSION,
            "template_split": "train",
            **meta,
            "answer_format": "natural",
        },
    }


def num_options(v: int, key: str) -> list[int]:
    cands = [v + 1, v - 1, v + 2, v - 2, v + 3, v * 2, v // 2, v + 5, v - 3]
    cands = [c for c in dict.fromkeys(cands) if c != v]
    if v >= 0:
        cands = [c for c in cands if c >= 0] or [v + 4, v + 6, v + 7]
    picks = _rng("numopt", key).sample(cands, 3)
    return sorted([v, *picks])


def choices_for(value: Any, wrong: list[Any], key: str) -> tuple[dict[str, str], str]:
    """四选一（干扰项不足时三选一）；正确项位置按 key 轮换。"""
    opts = [str(w) for w in dict.fromkeys(str(x) for x in wrong) if w != str(value)][:3]
    if len(opts) < 2:
        raise ValueError(f"干扰项不足：{value} {wrong}")
    pos = _h("pos", key) % (len(opts) + 1)
    opts = opts[:pos] + [str(value)] + opts[pos:]
    letters = "ABCD"
    choices = {letters[i]: o for i, o in enumerate(opts)}
    return choices, letters[pos]


def protocol_row(
    rid: str,
    q: str,
    value: Any,
    form: str,
    meta: Record,
    *,
    choices: dict[str, str] | None = None,
    formula: str | None = None,
    language: str = "zh",
) -> Record:
    """题库作答协议的训练样本：system 与题库同一句，user 为 {"question":…}（选择题带 choices）。"""
    user: Record = {"question": q}
    if form == "choice":
        assert choices is not None
        user["choices"] = choices
    if form == "json_object":
        system = json_object_system(list(value))
        answer = json.dumps(value, ensure_ascii=False)
    elif form == "calc":
        system = SYS["calc"]
        answer = (formula + "\n" if formula else "") + str(value)
    elif language == "en":
        system = EN_SYS[form]
        answer = json.dumps({"answer": value}, ensure_ascii=False)
    else:
        system = SYS[form]
        answer = json.dumps({"答案": value}, ensure_ascii=False)
    return {
        "id": rid,
        "sample_type": "qa",
        "loss_mode": "completion_only",
        "prompt": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(user, ensure_ascii=False, allow_nan=False),
            },
        ],
        "completion": [{"role": "assistant", "content": answer}],
        "metadata": {
            "game_version": VERSION,
            "template_split": "train",
            **meta,
            "answer_value": value,
            "answer_format": form,
            "exam_protocol": True,
            **({"choices": choices} if choices else {}),
        },
    }


def exam_record(
    eid: str,
    q: str,
    value: Any,
    form: str,
    meta: Record,
    *,
    category: str,
    entity: str | None,
    qtype: str,
    character: str | None = None,
    choices: dict[str, str] | None = None,
) -> Record:
    item: Record = {
        "id": eid,
        "category": category,
        "question_type": qtype,
        "character": character,
        "entity_id": entity,
        "question": q,
        "answer": value,
        "metadata": {
            "game_version": VERSION,
            "template_split": "exam",
            "template_seen": "unseen",
            **meta,
            "form": form,
        },
    }
    if form == "choice":
        item["choices"] = choices
        item["system_prompt"] = SYS["choice"]
    elif form == "calc":
        item["question"] = q + "\n" + CALC_HINT
        item["answer_type"] = "number"
        item["metadata"]["answer_policy"] = "calculation_last_line"
    elif form == "json_object":
        item["question"] = q + f"\n只输出 JSON 对象，键为：{'、'.join(value)}。"
        item["system_prompt"] = json_object_system(list(value))
        item["metadata"]["answer_policy"] = "json_object"
    else:
        item["system_prompt"] = SYS[form]
        if form == "yes_no":
            item["metadata"]["yes_no_equivalent"] = True
    return item


def value_forms(value: Any) -> list[str]:
    if isinstance(value, bool):
        return ["yes_no"]
    if isinstance(value, int):
        return ["number", "choice"]
    if isinstance(value, dict):
        return ["json_object"]
    if isinstance(value, list):
        return ["list"]
    return ["text", "choice"]


# ---------------------------------------------------------------- 排除（从源头判定）

PET_HP_ENTITIES = frozenset({"ARCHITECT", "BYRDPIP", "PAELS_LEGION"})
HP_TYPES = frozenset({"hp_min", "hp_max", "hp_boundary", "hp_values", "hp_range"})
# 敌人生命“9999”只是宠物／结构体的占位值（上游 monsters.rs:1301 固定 9999，不可被选为目标）：
# 把它当真实生命的题目去掉，名称与身份题保留。
PET_TEXT = re.compile(r"9999")


@cache
def lossy() -> dict[str, frozenset[str]]:
    from datagen.knowledge.engine_verify.harness import lossy_entities

    return lossy_entities()


def lossy_monster_names() -> dict[str, str]:
    """失真敌人（召唤者及其召唤物、偷窃草蜢）的中文名 → 原因；来自补丁后重跑的 audit_roundtrip。"""
    from datagen.knowledge.merged_v4_exclusions import MONSTERS

    return MONSTERS


def drop_reason(row: Record) -> str | None:
    """merged_v4 之后的排除，在构建时按当前引擎状态判定（不再读外挂清单）。"""
    from datagen.knowledge import merged_v4_exclusions as x4
    from datagen.knowledge.merged_v4 import _ids
    from datagen.knowledge.merged_v4 import drop_reason as v4_drop

    if v4_drop(row) == "multiplayer":
        return "联机专属"
    meta = row.get("metadata", {})
    # 首领专题与本版新增（疯狂科学按变体出题、知识的诅咒按二选一出题）本身就是这些规则的正确写法。
    native = meta.get("source_class") == "boss" or str(
        meta.get("origin", "")
    ).startswith("merged_v5/")
    special = None if native else x4.special_reason(row)
    if special:
        return special
    entity = meta.get("entity_id") or row.get("entity_id")
    qtype = meta.get("question_type") or row.get("question_type")
    text = x4._text(row) + (row["completion"][0]["content"] if "prompt" in row else "")  # pyright: ignore[reportPrivateUsage]
    if (
        entity in PET_HP_ENTITIES
        and (qtype in HP_TYPES or qtype in ("effect", "introduction", "hp_change"))
        and (PET_TEXT.search(text) or qtype in HP_TYPES)
    ):
        return "宠物／结构体的9999是占位生命，不是可打的敌人生命"
    cls = str(meta.get("source_class", ""))
    if cls.startswith("combo_"):
        ids = _ids(row)
        hit = sorted(ids & lossy()["cards"])
        if hit:
            return "状态重建失真：" + "、".join(hit)
        mons = sorted({n for n in lossy_monster_names() if n in x4._text(row)})  # pyright: ignore[reportPrivateUsage]
        if mons:
            return "状态重建失真：局面含" + "、".join(mons)
    return None


# ---------------------------------------------------------------- 往返补丁后的重放


def restored_rows(
    reuse: bool, workers: int
) -> tuple[list[Record], list[Record], Record]:
    from datagen.knowledge import v5_reverify

    pool = v5_reverify.reverify_pool()
    cand = [
        r
        for r in v5_reverify.candidates(pool, set(lossy()["cards"]))
        if not drop_reason(r)
    ]
    cache_path = WORK / "reverify.json"
    if reuse and cache_path.exists():
        res = json.loads(cache_path.read_text())
    else:
        res = v5_reverify.run(cand, workers)
        WORK.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(res, ensure_ascii=False) + "\n")
    ok = {k for k, v in res.items() if v["ok"]}
    failed = {r["id"] for r in cand} - ok
    qa = [r for r in cand if "prompt" in r and r["id"] in ok]
    exam = [r for r in cand if "prompt" not in r and r["id"] in ok]
    for r in qa:
        r["metadata"]["restored_after_patch"] = "0002"
    for r in exam:
        r["metadata"]["restored_after_patch"] = "0002"
    report: Record = {
        "candidates": len(cand),
        "pool": len(pool),
        "replayed": dict(
            Counter(f"{v['kind']}/{'ok' if v['ok'] else 'fail'}" for v in res.values())
        ),
        "restored_qa": len(qa),
        "restored_exam": len(exam),
        "failed_reasons": dict(
            Counter(v["reason"][:40] for v in res.values() if not v["ok"]).most_common(
                8
            )
        ),
    }
    report["failed_ids"] = sorted(failed)
    return qa, exam, report


# ---------------------------------------------------------------- 关键词后果（多形式）

KC_TRAIN_CHOICE = {
    "play": "{n}打出并结算后，这张牌在哪个牌堆？",
    "hold": "{n}在手里没打，回合结束结算完后它在哪？",
    "play_end": "打出{n}、再结束回合，到下回合开始时它在哪个牌堆？",
}
KC_TRAIN_YN = {
    "play": "{n}打出后会进入{p}吗？",
    "hold": "{n}留在手里结束回合后，会在{p}里吗？",
    "play_end": "打出{n}后结束回合，下回合开始时它在{p}吗？",
    "playable": "{n}能被主动打出吗？",
    "innate": "15张牌组里只有一张{n}，开局一定会在手里吗？",
}
KC_EXAM_YN = {
    "play": "判断：{n}打出并结算完毕后位于{p}。这个说法成立吗？",
    "hold": "判断：回合结束时{n}仍在手中且未被打出，结算后它位于{p}。成立吗？",
    "play_end": "判断：本回合打出{n}再结束回合，下个回合开始时它位于{p}。成立吗？",
}
KC_EXAM_TEXT = {
    "play": "{n}打出并结算完毕，这张牌最终位于哪个牌堆？答案只写牌堆名称。",
    "hold": "回合结束时{n}仍在手中且未被打出，回合结束结算后它位于哪里？答案只写牌堆名称。",
    "play_end": "本回合打出了{n}，随后结束回合；下个回合开始时这张牌位于哪里？答案只写牌堆名称。",
}


def kc_facts_from_v4(
    qa: list[Record], exam: list[Record]
) -> tuple[list[Record], list[Record]]:
    from datagen.knowledge import keyword_consequences as kc

    train: dict[tuple[str, bool, str], Record] = {}
    for r in qa:
        m = r["metadata"]
        if m.get("origin") != "merged_v4/keyword_consequence":
            continue
        key = (m["entity_id"], bool(m["upgraded"]), m["scenario"])
        f = train.setdefault(
            key,
            {
                "card": key[0],
                "upgraded": key[1],
                "scenario": key[2],
                "value": m["answer_value"],
                "keywords": m["keywords"],
                "reason": None,
            },
        )
        if m["answer_format"] == "natural":
            f["reason"] = r["completion"][0]["content"].split("。", 1)[1]
    ex = []
    for i in exam:
        if i.get("question_type") != "keyword_consequence":
            continue
        m = i["metadata"]
        card = i["entity_id"]
        value: Any = (
            i["answer"]
            if isinstance(i["answer"], bool)
            else {v: k for k, v in kc.PILE_ZH.items()}[i["choices"][i["answer"]]]
        )
        ex.append(
            {
                "card": card,
                "upgraded": bool(m["upgraded"]),
                "scenario": m["scenario"],
                "value": value,
                "keywords": m["keywords"],
                "exam_id": i["id"],
            }
        )
    return list(train.values()), ex


def kc_rows(
    train: list[Record], exam: list[Record]
) -> tuple[list[Record], list[Record]]:
    from datagen.knowledge import keyword_consequences as kc

    rows: list[Record] = []
    piles = list(kc.PILE_ZH.values())
    for f in train:
        name = kc.card_name(f["card"]) + ("（升级后）" if f["upgraded"] else "")
        key = f"{f['card']}/{int(f['upgraded'])}/{f['scenario']}"
        meta = {
            "source_class": "base",
            "origin": "merged_v5/keyword_consequence_forms",
            "category": "cards",
            "entity_id": f["card"],
            "question_type": "keyword_consequence",
            "scenario": f["scenario"],
            "upgraded": f["upgraded"],
            "keywords": f["keywords"],
            "fact_key": f"kc/{key}",
            "source": "engine_execution",
        }
        v = f["value"]
        if isinstance(v, bool):
            rows.append(
                protocol_row(
                    f"merged_v5/kc/{key}/yes_no",
                    KC_TRAIN_YN[f["scenario"]].format(n=name),
                    v,
                    "yes_no",
                    meta,
                )
            )
            continue
        gold = kc.PILE_ZH[v]
        ch, letter = choices_for(gold, [p for p in piles if p != gold], key)
        rows.append(
            protocol_row(
                f"merged_v5/kc/{key}/choice",
                KC_TRAIN_CHOICE[f["scenario"]].format(n=name),
                letter,
                "choice",
                meta,
                choices=ch,
            )
        )
        rows.append(
            protocol_row(
                f"merged_v5/kc/{key}/text",
                KC_TRAIN_CHOICE[f["scenario"]].format(n=name) + "只写牌堆名称。",
                gold,
                "text",
                meta,
            )
        )
        probe = (
            gold
            if _h("kcyn", key) % 2
            else _rng("kcp", key).choice([p for p in piles if p != gold])
        )
        rows.append(
            protocol_row(
                f"merged_v5/kc/{key}/yes_no",
                KC_TRAIN_YN[f["scenario"]].format(n=name, p=probe),
                probe == gold,
                "yes_no",
                meta,
            )
        )
    items: list[Record] = []
    for f in exam:
        name = kc.card_name(f["card"]) + ("（升级后）" if f["upgraded"] else "")
        key = f"{f['card']}/{int(f['upgraded'])}/{f['scenario']}"
        meta = {
            "source_class": "base",
            "origin": "merged_v5/keyword_consequence",
            "exam_skill": "consequence",
            "scenario": f["scenario"],
            "upgraded": f["upgraded"],
            "keywords": f["keywords"],
            "fact_key": f"kc/{key}",
            "source": "engine_execution",
        }
        common: Record = {
            "category": "cards",
            "entity": f["card"],
            "qtype": "keyword_consequence",
            "character": kc.cards_db()[f["card"]]["character"],
        }
        v = f["value"]
        if isinstance(v, bool):
            items.append(
                exam_record(
                    f["exam_id"],
                    kc.EXAM_TEMPLATES[f["scenario"]].format(n=name),
                    v,
                    "yes_no",
                    meta,
                    **common,
                )
            )
            continue
        gold = kc.PILE_ZH[v]
        form = ("choice", "yes_no", "text")[_h("kcform", key) % 3]
        if form == "choice":
            ch, letter = choices_for(gold, [p for p in piles if p != gold], "x" + key)
            items.append(
                exam_record(
                    f["exam_id"],
                    kc.EXAM_TEMPLATES[f["scenario"]].format(n=name),
                    letter,
                    "choice",
                    meta,
                    choices=ch,
                    **common,
                )
            )
        elif form == "yes_no":
            probe = (
                gold
                if _h("kcexyn", key) % 2
                else _rng("kcexp", key).choice([p for p in piles if p != gold])
            )
            items.append(
                exam_record(
                    f["exam_id"],
                    KC_EXAM_YN[f["scenario"]].format(n=name, p=probe),
                    probe == gold,
                    "yes_no",
                    meta,
                    **common,
                )
            )
        else:
            items.append(
                exam_record(
                    f["exam_id"],
                    KC_EXAM_TEXT[f["scenario"]].format(n=name),
                    gold,
                    "text",
                    meta,
                    **common,
                )
            )
    return rows, items


# ---------------------------------------------------------------- 回合结束结算顺序（扩题＋多形式）

TEO_OUTCOMES = ("玩家获胜", "玩家死亡", "战斗继续，双方都存活")


def teo_grid() -> list[Record]:
    out = []
    for orbs in (
        ("Lightning",),
        ("Lightning", "Lightning"),
        ("Lightning", "Lightning", "Lightning"),
        ("Frost",),
        ("Frost", "Lightning"),
        (),
    ):
        for focus in (0, 1, 2):
            if focus and not orbs:
                continue
            dmg = sum(3 + focus for t in orbs if t == "Lightning")
            for enemy in sorted({max(1, dmg), dmg + 1, dmg + 2, 3, 5, 8}):
                for hp, doom, burn in (
                    (10, 12, 0),
                    (10, 10, 0),
                    (10, 6, 0),
                    (12, 9, 0),
                    (2, 0, 1),
                    (4, 0, 1),
                    (6, 5, 1),
                    (3, 0, 1),
                ):
                    out.append(
                        {
                            "orbs": list(orbs),
                            "focus": focus,
                            "enemy": enemy,
                            "hp": hp,
                            "doom": doom,
                            "burn": burn,
                        }
                    )
    return out


def _teo_measure(p: Record) -> Record:
    from datagen.knowledge import turn_end_order as teo

    r = teo.measure(p)
    return {"params": p, "engine": r, "predicted": teo.predict(p)}


def teo_facts(reuse: bool, workers: int) -> list[Record]:
    path = WORK / "turn_end_order.json"
    if reuse and path.exists():
        return json.loads(path.read_text())
    from multiprocessing import Pool

    with Pool(min(workers, 48)) as pool:
        rows = pool.map(_teo_measure, teo_grid(), chunksize=4)
    WORK.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False) + "\n")
    return rows


def teo_rows(facts: list[Record]) -> tuple[list[Record], list[Record], Record]:
    from datagen.knowledge import turn_end_order as teo

    good = [
        f for f in facts if f["engine"] is not None and f["engine"] == f["predicted"]
    ]
    bad = [
        f for f in facts if f["engine"] is not None and f["engine"] != f["predicted"]
    ]
    by_out: dict[str, list[Record]] = defaultdict(list)
    for f in good:
        by_out[f["engine"]["outcome"]].append(f)
    exam_n = min(len(v) for v in by_out.values()) // 3
    exam, train = [], []
    for outcome, fs in sorted(by_out.items()):
        fs = sorted(
            fs, key=lambda f: _h("teo", json.dumps(f["params"], sort_keys=True))
        )
        exam += fs[:exam_n]
        train += fs[exam_n:]
    rows: list[Record] = []
    for f in train:
        p, r = f["params"], f["engine"]
        key = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]
        meta = {
            "source_class": "mechanism",
            "origin": "merged_v5/turn_end_order",
            "category": "rules",
            "entity_id": "TURN_END_ORDER",
            "question_type": "turn_end_order",
            "parameters": p,
            "fact_key": f"teo/{key}",
            "source": "engine_execution",
        }
        s = teo.describe(p)
        gold = teo.OUTCOME_ZH[r["outcome"]]
        for i, tmpl in enumerate(teo.QUESTIONS):
            rows.append(
                natural_row(
                    f"merged_v5/turn_end_order/{key}/{i}",
                    tmpl.format(s=s),
                    teo.explain(p, r),
                    {**meta, "answer_value": r},
                )
            )
        ch, letter = choices_for(gold, [o for o in TEO_OUTCOMES if o != gold], key)
        rows.append(
            protocol_row(
                f"merged_v5/turn_end_order/{key}/choice",
                s + "。不再行动、直接结束回合，结果是哪一项？",
                letter,
                "choice",
                meta,
                choices=ch,
            )
        )
        rows.append(
            protocol_row(
                f"merged_v5/turn_end_order/{key}/text",
                s
                + "。直接结束回合后结果如何？只写“玩家获胜”“玩家死亡”或“战斗继续，双方都存活”。",
                gold,
                "text",
                meta,
            )
        )
        rows.append(
            protocol_row(
                f"merged_v5/turn_end_order/{key}/yes_no",
                s + "。直接结束回合，你会赢下这场战斗吗？",
                r["outcome"] == "Victory",
                "yes_no",
                meta,
            )
        )
    items: list[Record] = []
    for f in exam:
        p, r = f["params"], f["engine"]
        key = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]
        gold = teo.OUTCOME_ZH[r["outcome"]]
        meta = {
            "source_class": "mechanism",
            "origin": "merged_v5/turn_end_order",
            "exam_skill": "consequence",
            "parameters": p,
            "fact_key": f"teo/{key}",
            "source": "engine_execution",
        }
        common: Record = {
            "category": "rules",
            "entity": "TURN_END_ORDER",
            "qtype": "turn_end_order",
            "character": "defect",
        }
        s = teo.describe(p)
        form = ("choice", "yes_no", "text")[_h("teoform", key) % 3]
        eid = f"merged_v5/exam/turn_end_order/{key}"
        if form == "choice":
            ch, letter = choices_for(
                gold, [o for o in TEO_OUTCOMES if o != gold], "x" + key
            )
            items.append(
                exam_record(
                    eid,
                    s
                    + "。玩家在本回合不再行动，直接结束回合；结算完回合结束阶段后，结果是哪一项？",
                    letter,
                    "choice",
                    meta,
                    choices=ch,
                    **common,
                )
            )
        elif form == "yes_no":
            probe = (
                gold
                if _h("teoyn", key) % 2
                else _rng("teop", key).choice([o for o in TEO_OUTCOMES if o != gold])
            )
            items.append(
                exam_record(
                    eid,
                    s
                    + f"。玩家不再行动、直接结束回合。判断：结算完回合结束阶段后的结果是“{probe}”。成立吗？",
                    probe == gold,
                    "yes_no",
                    meta,
                    **common,
                )
            )
        else:
            items.append(
                exam_record(
                    eid,
                    s
                    + "。玩家不再行动、直接结束回合，结算完回合结束阶段后结果如何？答案只写“玩家获胜”“玩家死亡”或“战斗继续，双方都存活”之一。",
                    gold,
                    "text",
                    meta,
                    **common,
                )
            )
    report = {
        "facts": len(good),
        "engine_mismatch": len(bad),
        "train_facts": len(train),
        "exam_items": len(items),
        "train_outcomes": dict(Counter(f["engine"]["outcome"] for f in train)),
        "exam_outcomes": dict(Counter(f["engine"]["outcome"] for f in exam)),
    }
    return rows, items, report


# ---------------------------------------------------------------- 相近牌辨析（多形式）


def _similar_one(task: tuple[str, str]) -> list[Record]:
    from datagen.knowledge.merged_v3 import calc

    a, b = task
    fits = _fits()
    rng = _rng("sim5", a, b)
    out = []
    conds = [("train", c) for c in rng.sample(list(calc.ATTACK_TRAIN), 2)] + [
        ("exam", rng.choice(list(calc.ATTACK_EXAM)))
    ]
    for split, cond in conds:
        vals = []
        for card in (a, b):
            spec = {
                str(k).lower(): v for k, v in fits[card]["kinds"]["attack"].items()
            }.get("false")
            got = calc.measure_card(card, False, cond)
            if spec is None or got is None:
                break
            text, total = calc.formula(
                spec["base"], spec["times"], cond, add=cond.strength
            )
            if total != got["damage"]:
                break
            vals.append((text, total))
        if len(vals) != 2:
            continue
        out.append(
            {
                "a": a,
                "b": b,
                "split": split,
                "cond": asdict(cond),
                "k": calc._attack_conds(cond, _rng("simk", a, b, split)),  # pyright: ignore[reportPrivateUsage]
                "va": vals[0],
                "vb": vals[1],
            }
        )
    return out


@cache
def _fits() -> dict[str, Record]:
    return {
        f["entity_id"]: f
        for f in (json.loads(line) for line in (SRC_V3 / "calc/fits.jsonl").open())
    }


def similar_facts(reuse: bool, workers: int) -> list[Record]:
    path = WORK / "similar.json"
    if reuse and path.exists():
        return json.loads(path.read_text())
    from multiprocessing import Pool

    from datagen.knowledge.merged_v3 import cleanup
    from datagen.knowledge.merged_v4 import similar_pairs

    pairs = similar_pairs(frozenset(cleanup.EXCLUDED_ONLY))
    with Pool(min(workers, 48)) as pool:
        rows = [x for xs in pool.map(_similar_one, pairs, chunksize=2) for x in xs]
    WORK.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False) + "\n")
    return rows


def similar_rows(facts: list[Record]) -> tuple[list[Record], list[Record]]:
    from datagen.knowledge.merged_v3 import calc

    rows: list[Record] = []
    items: list[Record] = []
    for f in facts:
        a, b = f["a"], f["b"]
        na, nb = calc.card_name(a), calc.card_name(b)
        (fa, va), (fb, vb) = f["va"], f["vb"]
        diff = va - vb
        ck = json.dumps(f["cond"], sort_keys=True)
        key = f"{a}/{b}/{hashlib.sha256(ck.encode()).hexdigest()[:8]}"
        meta = {
            "source_class": "base",
            "origin": "merged_v5/similar",
            "category": "cards",
            "entity_id": a,
            "pair_entity_id": b,
            "card_ids": [a, b],
            "question_type": "similar_pair",
            "condition": f["cond"],
            "fact_key": f"similar/{key}",
            "source": "engine_execution",
        }
        k = f["k"]
        A, B = f"未升级的{na}", f"未升级的{nb}"
        if f["split"] == "train":
            verdict = (
                "两张一样" if diff == 0 else f"{na if diff > 0 else nb}多{abs(diff)}点"
            )
            rows.append(
                natural_row(
                    f"merged_v5/similar/{key}/natural",
                    f"{k}，对没有格挡的敌人分别打出{A}和{B}，各让它掉多少血？哪张多、多多少？",
                    f"{na}：{fa}，打掉{va}点；{nb}：{fb}，打掉{vb}点；{verdict}。",
                    {**meta, "answer_value": diff},
                )
            )
            rows.append(
                protocol_row(
                    f"merged_v5/similar/{key}/calc",
                    f"{k}；对没有格挡的单个敌人分别打出{A}和{B}，前一张比后一张多打多少（少则写负数）？",
                    diff,
                    "calc",
                    meta,
                    formula=f"{na}{va}，{nb}{vb}，{va}－{vb}＝{diff}",
                )
            )
            rows.append(
                protocol_row(
                    f"merged_v5/similar/{key}/json",
                    f"{k}，{A}和{B}分别对没有格挡的敌人造成多少伤害？",
                    {f"{na}伤害": va, f"{nb}伤害": vb},
                    "json_object",
                    meta,
                )
            )
            opts = num_options(diff, key)
            ch, letter = choices_for(diff, [o for o in opts if o != diff], "s" + key)
            rows.append(
                protocol_row(
                    f"merged_v5/similar/{key}/choice",
                    f"{k}，{A}比{B}多造成多少伤害（少则为负数）？",
                    letter,
                    "choice",
                    meta,
                    choices=ch,
                )
            )
            continue
        emeta = {**meta, "exam_skill": "calc_multi", "steps": 3}
        for drop in ("question_type", "category", "entity_id"):
            emeta.pop(drop)
        common: Record = {"category": "cards", "entity": a, "qtype": "similar_pair"}
        eid = f"merged_v5/exam/similar/{key}"
        form = ("calc", "json_object", "choice", "number")[_h("simform", key) % 4]
        stem = f"{k}；分别对没有格挡的单个敌人打出{A}和{B}。"
        if form == "calc":
            items.append(
                exam_record(
                    eid,
                    stem + "前者比后者多造成多少伤害（少则为负数）？",
                    diff,
                    "calc",
                    emeta,
                    **common,
                )
            )
        elif form == "json_object":
            items.append(
                exam_record(
                    eid,
                    stem + "两张牌各造成多少伤害？",
                    {f"{na}伤害": va, f"{nb}伤害": vb},
                    "json_object",
                    emeta,
                    **common,
                )
            )
        elif form == "choice":
            opts = num_options(diff, "e" + key)
            ch, letter = choices_for(diff, [o for o in opts if o != diff], "e" + key)
            items.append(
                exam_record(
                    eid,
                    stem + "前者比后者多造成多少伤害（少则为负数）？",
                    letter,
                    "choice",
                    emeta,
                    choices=ch,
                    **common,
                )
            )
        else:
            items.append(
                exam_record(
                    eid,
                    stem + "两者伤害相差多少？写前者减后者的差（可为负数）。",
                    diff,
                    "number",
                    emeta,
                    **common,
                )
            )
    return rows, items


# ---------------------------------------------------------------- 关键词（牌面与逐词判断）

KW_ALL = ("消耗", "虚无", "保留", "固有", "不能打出", "奇巧", "重放", "永恒")


def keyword_facts(qa: list[Record]) -> list[Record]:
    seen: dict[tuple[str, str], Record] = {}
    for r in qa:
        m = r["metadata"]
        if m.get("origin") != "merged_v4/keywords":
            continue
        seen.setdefault(
            (m["entity_id"], m["variant"]),
            {
                "card": m["entity_id"],
                "variant": m["variant"],
                "value": m["answer_value"],
            },
        )
    return list(seen.values())


def keyword_rows(facts: list[Record]) -> list[Record]:
    rows = []
    db = gamedb("cards")
    for f in facts:
        card, variant, value = f["card"], f["variant"], f["value"]
        if card not in db:
            continue
        name = db[card]["name"]["zhs"]
        vz = {"base": "未升级时", "upgraded": "升级后", "plain": ""}[variant]
        desc = (
            db[card]["desc"]["zhs"].get("upgraded" if variant == "upgraded" else "base")
            or ""
        ).strip()
        kws = [] if value == "无" else value.split("、")
        key = f"{card}/{variant}"
        meta = {
            "source_class": "base",
            "origin": "merged_v5/keywords",
            "category": "cards",
            "entity_id": card,
            "question_type": "keywords",
            "variant": variant,
            "answer_value": value,
        }
        face = desc.replace("\n", " ") + (" " + "。".join(kws) + "。" if kws else "")
        if face.strip():
            rows.append(
                natural_row(
                    f"merged_v5/keywords/{key}/face",
                    f"{name}{vz}的完整牌面是：“{face.strip()}”。它带有哪些关键词？",
                    f"关键词是{value}。" if kws else "没有关键词（无）。",
                    meta,
                )
            )
        # 逐个关键词是非：有关键词的牌问其关键词（是）与一个它没有的关键词（否）；无关键词的牌抽一个问（否）。
        rng = _rng("kwyn", key)
        probes = [(k, True) for k in kws] + [
            (rng.choice([k for k in KW_ALL[:5] if k not in kws]), False)
        ]
        for i, (k, ans) in enumerate(probes[:3]):
            if not kws and _h("kwnone", key) % 3:
                break
            rows.append(
                protocol_row(
                    f"merged_v5/keywords/{key}/yn{i}",
                    f"{name}{vz}带有关键词“{k}”吗？",
                    ans,
                    "yes_no",
                    meta,
                )
            )
        if kws:
            gold = kws[0]
            wrong = [k for k in KW_ALL if k not in kws]
            ch, letter = choices_for(gold, _rng("kwc", key).sample(wrong, 3), key)
            rows.append(
                protocol_row(
                    f"merged_v5/keywords/{key}/choice",
                    f"下面哪一个是{name}{vz}带有的关键词？",
                    letter,
                    "choice",
                    meta,
                    choices=ch,
                )
            )
    return rows


def stratify_keyword_exam(exam: list[Record]) -> tuple[list[Record], Record]:
    kw = [i for i in exam if i.get("question_type") == "keywords"]
    has = [i for i in kw if i["answer"] != "无"]
    none = sorted(
        (i for i in kw if i["answer"] == "无"), key=lambda i: _h("kwex", i["id"])
    )
    keep_none = {i["id"] for i in none[: len(has)]}
    out = [
        i
        for i in exam
        if i.get("question_type") != "keywords"
        or i["answer"] != "无"
        or i["id"] in keep_none
    ]
    return out, {"has": len(has), "none_before": len(none), "none_kept": len(keep_none)}


# ---------------------------------------------------------------- 升级对比（JSON 作答）

UPGRADE_FORMAT = (
    "答案按“升级前：……升级后：……”的格式写在一个答案字段里，升级前、升级后两半都要写。"
)


def upgrade_effect_rows(qa: list[Record]) -> list[Record]:
    rows = []
    for r in qa:
        m = r["metadata"]
        if m.get("question_type") != "upgrade_effect" or m["source_class"] != "base":
            continue
        value = str(m["answer_value"])
        if not value.startswith("升级前：") or "升级后：" not in value:
            continue
        name = r["prompt"][1]["content"].split("升级后")[0].removeprefix("把")
        meta = {
            "source_class": "base",
            "origin": "merged_v5/upgrade_effect_json",
            "category": m.get("category"),
            "entity_id": m.get("entity_id"),
            "question_type": "upgrade_effect",
        }
        rows.append(
            protocol_row(
                f"merged_v5/upgrade_effect/{m.get('entity_id')}/json",
                f"对比{name}升级前后的效果。{UPGRADE_FORMAT}",
                value,
                "text",
                meta,
            )
        )
    return rows


def revise_upgrade_exam(item: Record) -> None:
    if (
        item.get("question_type") == "upgrade_effect"
        and UPGRADE_FORMAT not in item["question"]
    ):
        item["question"] = item["question"].rstrip() + UPGRADE_FORMAT


# ---------------------------------------------------------------- 从牌面描述推导的计算题


def _power_zh(power: str) -> str:
    from datagen.knowledge.merged_v3 import calc

    return calc.power_name(power) or power


def desc_reading(card: str, kind: str, upgraded: bool) -> str | None:
    spec = {
        str(k).lower(): v
        for k, v in _fits().get(card, {}).get("kinds", {}).get(kind, {}).items()
    }.get("true" if upgraded else "false")
    if not spec:
        return None
    if kind == "attack":
        return f"每次造成{spec['base']}点伤害" + (
            f"，共{spec['times']}次" if spec["times"] > 1 else ""
        )
    if kind == "block":
        return f"获得{spec['base']}点格挡" + (
            f"，共{spec['times']}次" if spec["times"] > 1 else ""
        )
    if kind == "power_gain":
        who = "自身" if spec["owner"] == "player" else "目标"
        return f"给{who}{spec['delta']}层{_power_zh(spec['power'])}"
    if kind == "energy":
        return f"耗能{spec['cost']}" + (
            f"，获得{spec['gain']}点能量" if spec["gain"] else ""
        )
    return None


def _formula_of(answer: str) -> str | None:
    head = answer.split("\n")[0].split("。")[0].strip()
    return head if "＝" in head else None


def desc_calc(
    qa: list[Record], exam: list[Record], holdout: set[str]
) -> tuple[list[Record], list[Record]]:
    db = gamedb("cards")
    rows: list[Record] = []
    seen: set[str] = set()
    for r in qa:
        m = r["metadata"]
        if m.get("origin") != "merged_v3/calc" or m.get("category") != "cards":
            continue
        if m["fact_key"] in seen:
            continue
        card, up, kind = m["entity_id"], bool(m["upgraded"]), m["calc_kind"]
        if db.get(card, {}).get("x_cost"):
            continue  # X费牌的段数取决于题面没写明的能量，不出推导题
        reading = desc_reading(card, kind, up)
        formula = _formula_of(r["completion"][0]["content"])
        desc = (
            db.get(card, {})
            .get("desc", {})
            .get("zhs", {})
            .get("upgraded" if up else "base")
            or ""
        ).strip()
        if not reading or not formula or not desc:
            continue
        seen.add(m["fact_key"])
        q0 = instruction_free(r["prompt"][1]["content"])
        name = db[card]["name"]["zhs"] + ("（升级后）" if up else "（未升级）")
        rows.append(
            natural_row(
                f"merged_v5/desc_calc/{m['fact_key']}",
                f"{name}的牌面是：“{desc.replace(chr(10), ' ')}”。\n{q0}\n先写出从牌面读到的数值，再列算式，最后一行只写结果数字。",
                f"牌面数值：{reading}。\n算式：{formula}\n{m['answer_value']}",
                {
                    "source_class": "base",
                    "origin": "merged_v5/desc_calc",
                    "category": "cards",
                    "entity_id": card,
                    "question_type": "calculation",
                    "calc_kind": kind,
                    "upgraded": up,
                    "condition": m["condition"],
                    "fact_key": m["fact_key"],
                    "answer_value": m["answer_value"],
                    "desc_given": True,
                    "source": "engine_execution",
                },
            )
        )
    items: list[Record] = []
    calc_exam = [
        i
        for i in exam
        if i["metadata"].get("origin") == "merged_v3/calc" and i["category"] == "cards"
    ]
    picked = [i for i in calc_exam if i["entity_id"] in holdout]
    rest = sorted(
        (i for i in calc_exam if i["entity_id"] not in holdout),
        key=lambda i: _h("dce", i["id"]),
    )
    picked += rest[:150]
    for i in picked:
        m = i["metadata"]
        card, up = i["entity_id"], bool(m["upgraded"])
        if db.get(card, {}).get("x_cost"):
            continue
        desc = (
            db.get(card, {})
            .get("desc", {})
            .get("zhs", {})
            .get("upgraded" if up else "base")
            or ""
        ).strip()
        if not desc:
            continue
        name = db[card]["name"]["zhs"] + ("（升级后）" if up else "（未升级）")
        q0 = instruction_free(i["question"])
        new = json.loads(json.dumps(i, ensure_ascii=False))
        new["id"] = i["id"].replace("merged_v3/exam/calc/", "merged_v5/exam/desc_calc/")
        new["question"] = (
            f"{name}的牌面是：“{desc.replace(chr(10), ' ')}”。\n{q0}\n{CALC_HINT}"
        )
        new["metadata"].update(
            origin="merged_v5/desc_calc",
            desc_given=True,
            form="calc",
            template_seen="unseen",
        )
        items.append(new)
    return rows, items


# ---------------------------------------------------------------- 机制讲解：因果推断


def mechanism_causal_rows(qa: list[Record]) -> tuple[list[Record], Record]:
    """每条断言：给现象问原因、两种情形问区别、纠正错误说法；答案以已实证的正向问答为据。"""
    assertions = {a["id"]: a for a in read(DATA / "full_mechanism/assertions.jsonl")}
    mech = [
        r
        for r in qa
        if r["metadata"].get("source_class") == "mechanism"
        and r["metadata"].get("question_type") == "hidden_mechanism"
        and "claim_id" in r["metadata"]
    ]
    by_claim: dict[tuple[str, str, str], list[Record]] = defaultdict(list)
    for r in mech:
        m = r["metadata"]
        by_claim[(m["category"], m["entity_id"], str(m["claim_id"]))].append(r)
    rows: list[Record] = []
    kinds: Counter[str] = Counter()
    for key, rs in sorted(by_claim.items()):
        category, entity, claim = key
        a = assertions.get(f"mechanism/{category}/{entity}/{claim}")
        if not a:
            continue
        rule = a["text"].rstrip("。")
        name = rs[0]["metadata"].get("name_zh") or entity
        base = {
            "source_class": "mechanism",
            "origin": "merged_v5/mechanism_causal",
            "category": category,
            "entity_id": entity,
            "claim_id": claim,
            "name_zh": name,
            "question_type": "mechanism_causal",
            "verification": rs[0]["metadata"].get("verification"),
        }
        rng = _rng("mc", *key)
        pairs = [
            (
                r["prompt"][1]["content"].split("\n")[0].strip(),
                r["completion"][0]["content"].strip(),
            )
            for r in rs
        ]
        informative = [p for p in pairs if 6 <= len(p[1]) <= 120]
        numeric = [p for p in pairs if re.fullmatch(r"-?\d+", p[1])]
        # 1) 给现象问原因
        if informative:
            q, ans = rng.choice(informative)
            rows.append(
                natural_row(
                    f"merged_v5/mechanism_causal/{category}/{entity}/{claim}/why",
                    f"关于{name}：{q.rstrip('？?')}——答案是“{ans.rstrip('。')}”。为什么会是这样？",
                    f"因为{rule}。所以{ans.rstrip('。')}。",
                    base | {"causal_kind": "why"},
                )
            )
            kinds["why"] += 1
        # 2) 两种情形问区别
        distinct = [p for p in pairs if p[1].rstrip("。") != pairs[0][1].rstrip("。")]
        if len(pairs) >= 2 and distinct:
            (q1, a1), (q2, a2) = pairs[0], rng.choice(distinct)
            rows.append(
                natural_row(
                    f"merged_v5/mechanism_causal/{category}/{entity}/{claim}/contrast",
                    f"关于{name}，比较两种情形：\n情形一：{q1}\n情形二：{q2}\n两者结果有什么不同？依据是什么？",
                    f"情形一：{a1.rstrip('。')}。情形二：{a2.rstrip('。')}。依据：{rule}。",
                    base | {"causal_kind": "contrast"},
                )
            )
            kinds["contrast"] += 1
        # 3) 纠正错误说法（数值答案按引擎实证值改动一处作错误说法）
        if numeric:
            q, ans = rng.choice(numeric)
            wrong = int(ans) + rng.choice([-2, -1, 1, 2, 3])
            rows.append(
                natural_row(
                    f"merged_v5/mechanism_causal/{category}/{entity}/{claim}/correct",
                    f"有人说：“{q.rstrip('？?')}——结果是{wrong}。”这个说法对吗？如果不对请改正。",
                    f"不对，应为{ans}。{rule}。",
                    base | {"causal_kind": "correct"},
                )
            )
            kinds["correct"] += 1
        elif informative:
            yes_no = [
                p
                for p in pairs
                if p[0].rstrip().endswith(("吗？", "吗?"))
                and "哪" not in p[0]
                and "什么" not in p[0]
                and p[1].startswith(("不", "是", "会", "能", "没有", "可以"))
            ]
            if yes_no:
                q, ans = rng.choice(yes_no)
                flipped = ans.startswith(("不", "没有"))
                claim_text = (
                    q.rstrip().removesuffix("？").removesuffix("?").removesuffix("吗")
                )
                rows.append(
                    natural_row(
                        f"merged_v5/mechanism_causal/{category}/{entity}/{claim}/correct",
                        f"有人认为：关于{name}，“{claim_text}”{'成立' if flipped else '不成立'}。请判断这个看法并改正。",
                        f"这个看法不对。{ans.rstrip('。')}。依据：{rule}。",
                        base | {"causal_kind": "correct"},
                    )
                )
                kinds["correct"] += 1
    return rows, dict(kinds)


# ---------------------------------------------------------------- 题库作答协议改写（各类别约三成）

PROTOCOL_SHARE = 0.3
TEXT_TYPES = frozenset(
    {
        "attribute",
        "keywords",
        "identity",
        "identity_zh_en",
        "effect",
        "upgrade_effect",
        "reverse",
        "cost_rule",
        "target_choice",
        "single_point",
        "keyword_consequence",
        "mechanism",
    }
)
CALC_TYPES = frozenset(
    {
        "calculation",
        "upgrade",
        "hp_change",
        "similar_pair",
        "application",
        "common_rule",
        "structure_calc",
    }
)


def _parse_short(text: str) -> Any:
    t = text.strip()
    if t.startswith("{"):
        try:
            v = json.loads(t)
        except ValueError:
            return None
        if isinstance(v, dict) and len(v) == 1:
            return next(iter(v.values()))
        return None
    if re.fullmatch(r"-?\d+", t):
        return int(t)
    if t.rstrip("。") in ("是", "否"):
        return t.rstrip("。") == "是"
    return None


def protocol_candidate(r: Record) -> Record | None:
    """把一条训练问答改写成题库作答协议；取不出可判分的金标时返回 None。"""
    m = r["metadata"]
    if m.get("exam_protocol") or m.get("choices"):
        return None
    if m["source_class"] == "english":
        return _english_protocol(r)
    user = r["prompt"][1]["content"]
    if user.startswith("{"):
        return None
    q = instruction_free(user)
    if not q or len(q) > 600:
        return None
    ans = r["completion"][0]["content"]
    qtype = m.get("question_type")
    av = m.get("answer_value")
    meta = {
        k: v
        for k, v in m.items()
        if k not in ("answer_format", "answer_value", "template_split", "game_version")
    }
    meta["protocol_from"] = r["id"]
    if str(m["source_class"]).startswith("combo_") and isinstance(av, dict):
        if not all(isinstance(v, (int, bool, str)) for v in av.values()):
            return None
        return protocol_row(r["id"] + "#protocol", q, av, "json_object", meta)
    if qtype in CALC_TYPES and isinstance(av, int) and not isinstance(av, bool):
        formula = _formula_of(ans)
        if formula is None:
            return None
        return protocol_row(
            r["id"] + "#protocol",
            q + "\n" + CALC_HINT,
            av,
            "calc",
            meta,
            formula=formula,
        )
    if qtype == "keyword_consequence" and isinstance(av, str):
        from datagen.knowledge.keyword_consequences import PILE_ZH

        av = PILE_ZH.get(av, av)
    short = _parse_short(ans)
    value = short if short is not None else None
    if (
        value is None
        and av is not None
        and qtype
        in TEXT_TYPES | {"number", "hp_boundary", "rule", "unplayable", "hp_values"}
    ):
        value = av
    if value is None:
        return None
    inline = [
        re.match(r"^([A-D])[.．、:：]\s*(.+)$", line.strip()) for line in q.splitlines()
    ]
    options = {m[1]: m[2] for m in inline if m}
    if len(options) >= 2:
        # 题面内嵌“A. …”选项：改成题库的 choices 形式，选项从题面移出。
        if not (isinstance(value, str) and value in options):
            return None
        stem = "\n".join(
            line for line, m in zip(q.splitlines(), inline, strict=True) if not m
        ).strip()
        return protocol_row(
            r["id"] + "#protocol", stem, value, "choice", meta, choices=options
        )
    if isinstance(value, bool):
        form = "yes_no"
    elif isinstance(value, int):
        form = "number"
    elif isinstance(value, list):
        form = "list"
    elif isinstance(value, str) and value and value != "None":
        form = "text"
    else:
        return None
    return protocol_row(r["id"] + "#protocol", q, value, form, meta)


def _english_protocol(r: Record) -> Record | None:
    """英文问答：已是短答（数字、布尔、短名称）的改写成英文题库的作答协议（JSON 字段 answer）。"""
    user = r["prompt"][1]["content"]
    if user.startswith("{") or re.search(r"(?i)\bA\. .*\bB\. |letter", user):
        return None  # 文字内嵌选项的题不改写（选项会随格式指令一并丢失）
    q = "\n".join(
        line
        for line in user.splitlines()
        if not re.search(r"(?i)reply with|answer with|output only|json", line)
    ).strip()
    ans = r["completion"][0]["content"].strip()
    value: Any = None
    if ans.startswith("{"):
        try:
            obj = json.loads(ans)
        except ValueError:
            return None
        if isinstance(obj, dict) and len(obj) == 1:
            value = next(iter(obj.values()))
    elif re.fullmatch(r"-?\d+", ans):
        value = int(ans)
    elif ans.lower().rstrip(".") in ("yes", "no", "true", "false"):
        value = ans.lower().rstrip(".") in ("yes", "true")
    elif (
        0 < len(ans) <= 40
        and "." not in ans.rstrip(".")
        and "\n" not in ans
        and len(ans.split()) <= 4
        and not re.search(r"(?i)\b(is|are|can|the|yes|no|has|does)\b", ans)
    ):
        value = ans.rstrip(".")
    if value is None or not q:
        return None
    form = (
        "yes_no"
        if isinstance(value, bool)
        else "number"
        if isinstance(value, int)
        else "text"
        if isinstance(value, str)
        else None
    )
    if form is None:
        return None
    meta = {
        k: v
        for k, v in r["metadata"].items()
        if k not in ("answer_format", "answer_value", "template_split", "game_version")
    }
    meta["protocol_from"] = r["id"]
    return protocol_row(r["id"] + "#protocol", q, value, form, meta, language="en")


def hp_bound_rows(qa: list[Record]) -> list[Record]:
    """生命区间：补“下限／上限只答数值”的作答协议样本（题库 hp_min／hp_max 的作答形式，问法不同）。"""
    rows = []
    seen: set[tuple[str, str]] = set()
    mons = gamedb("monsters")
    for r in qa:
        m = r["metadata"]
        if m.get("question_type") != "hp_range" or m["source_class"] != "base":
            continue
        asc = re.search(r"进阶(\d+)", r["prompt"][1]["content"])
        val = re.fullmatch(r"(\d+)—(\d+)", str(m.get("answer_value")))
        ent = m.get("entity_id")
        if not asc or not val or ent not in mons or (ent, asc[1]) in seen:
            continue
        seen.add((ent, asc[1]))
        name = mons[ent]["name"]["zhs"]
        meta = {
            "source_class": "base",
            "origin": "merged_v5/hp_bounds",
            "category": "monsters",
            "entity_id": ent,
            "question_type": "hp_range",
        }
        for label, v in (
            ("下限（最小可能值）", int(val[1])),
            ("上限（最大可能值）", int(val[2])),
        ):
            rows.append(
                protocol_row(
                    f"merged_v5/hp_bounds/{ent}/{asc[1]}/{'min' if '下限' in label else 'max'}",
                    f"{name}在进阶{asc[1]}刚出场时，生命的{label}是多少？",
                    v,
                    "number",
                    meta,
                )
            )
    return rows


def protocol_rewrite(qa: list[Record]) -> tuple[list[Record], Record]:
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    cands: dict[int, Record] = {}
    for idx, r in enumerate(qa):
        new = protocol_candidate(r)
        if new is None:
            continue
        cands[idx] = new
        groups[
            (r["metadata"]["source_class"], str(r["metadata"].get("question_type")))
        ].append(idx)
    out = list(qa)
    stats: dict[str, Record] = {}
    for g, idxs in groups.items():
        total = sum(
            1
            for r in qa
            if (r["metadata"]["source_class"], str(r["metadata"].get("question_type")))
            == g
        )
        want = round(total * PROTOCOL_SHARE)
        chosen = sorted(idxs, key=lambda i: _h("proto", qa[i]["id"]))[:want]
        for i in chosen:
            out[i] = cands[i]
        stats["/".join(g)] = {
            "rows": total,
            "eligible": len(idxs),
            "rewritten": len(chosen),
        }
    return out, stats


# ---------------------------------------------------------------- 首领专题


def boss_dir(reuse: bool, workers: int) -> Path:
    d = WORK / "boss"
    if not (reuse and (d / "exam.jsonl").exists()):
        from datagen.knowledge import boss_mechanics

        d.mkdir(parents=True, exist_ok=True)
        boss_mechanics.main(["--out", str(d), "--workers", str(min(workers, 32))])
    return d


def boss_data(d: Path) -> tuple[list[Record], list[Record]]:
    qa = read(d / "qa.jsonl")
    for r in qa:
        r["metadata"]["source_class"] = "boss"
    extra: list[Record] = []
    seen: set[str] = set()
    for r in qa:
        m = r["metadata"]
        v = m.get("answer_value")
        sit = f"{m['boss_mechanic']}/{m['situation']}"
        if v is None or sit in seen:
            continue
        seen.add(sit)
        q = r["prompt"][1]["content"]
        asks = len(re.findall(r"多少|几(?!乎)|哪(?:些|个|张|一)|什么", q))
        if asks >= 2 and not isinstance(v, dict):
            continue  # 一题问多项但金标只有一项：不改写成单值作答
        meta = {
            k: x for k, x in m.items() if k not in ("answer_format", "answer_value")
        }
        if isinstance(v, list) and v and v[0] == "choice":
            ch, letter = choices_for(v[1], list(v[2]), r["id"])
            extra.append(
                protocol_row(r["id"] + "#choice", q, letter, "choice", meta, choices=ch)
            )
        elif isinstance(v, dict):
            extra.append(protocol_row(r["id"] + "#json", q, v, "json_object", meta))
        elif isinstance(v, bool):
            extra.append(protocol_row(r["id"] + "#yn", q, v, "yes_no", meta))
        elif isinstance(v, str) and re.fullmatch(r"-?\d+", v):
            extra.append(protocol_row(r["id"] + "#num", q, int(v), "number", meta))
    exam = read(d / "exam.jsonl")
    for i in exam:
        i["metadata"]["source_class"] = "boss"
    return qa + extra, exam


# ---------------------------------------------------------------- 疯狂科学、公告机制


def facet_rows(
    facets: list[Record],
    prefix: str,
    base_meta: Record,
    qtype: str,
    category: str,
    entity_of: Any,
) -> tuple[list[Record], list[Record]]:
    rows, items = [], []
    for f in facets:
        key = f"{f['fact']}/{f['facet']}"
        meta = {**base_meta, "fact_key": f"{prefix}/{key}", "entity_id": entity_of(f)}
        v = f["value"]
        if f["split"] == "train":
            rows.append(
                natural_row(
                    f"merged_v5/{prefix}/{key}/natural",
                    f["q"],
                    f["a"],
                    {
                        **meta,
                        "question_type": qtype,
                        "category": category,
                        "answer_value": v,
                    },
                )
            )
            for form in value_forms(v):
                if form == "choice":
                    if isinstance(v, int) and not isinstance(v, bool):
                        opts = num_options(v, key)
                        wrong = [o for o in opts if o != v]
                    else:
                        wrong = f.get("wrong") or []
                    if len(wrong) < 2:
                        continue
                    ch, letter = choices_for(v, wrong, key)
                    rows.append(
                        protocol_row(
                            f"merged_v5/{prefix}/{key}/choice",
                            f["q"],
                            letter,
                            "choice",
                            {**meta, "question_type": qtype, "category": category},
                            choices=ch,
                        )
                    )
                else:
                    rows.append(
                        protocol_row(
                            f"merged_v5/{prefix}/{key}/{form}",
                            f["q"],
                            v,
                            form,
                            {**meta, "question_type": qtype, "category": category},
                        )
                    )
            continue
        forms = value_forms(v)
        if isinstance(v, str) and f.get("wrong"):
            forms = ["choice"]
        form = forms[_h("ff", key) % len(forms)]
        emeta = {**meta, "exam_skill": base_meta["exam_skill"]}
        emeta.pop("entity_id")
        common: Record = {"category": category, "entity": entity_of(f), "qtype": qtype}
        eid = f"merged_v5/exam/{prefix}/{key}"
        if form == "choice":
            if isinstance(v, int) and not isinstance(v, bool):
                opts = num_options(v, "e" + key)
                wrong = [o for o in opts if o != v]
            else:
                wrong = f["wrong"]
            ch, letter = choices_for(v, wrong, "e" + key)
            items.append(
                exam_record(eid, f["q"], letter, "choice", emeta, choices=ch, **common)
            )
        else:
            items.append(exam_record(eid, f["q"], v, form, emeta, **common))
    return rows, items


def mad_science_rows(reuse: bool) -> tuple[list[Record], list[Record], Record]:
    from datagen.knowledge import mad_science

    path = WORK / "mad_science.json"
    if reuse and path.exists():
        obs = json.loads(path.read_text())
    else:
        obs = mad_science.observe()
        WORK.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obs, ensure_ascii=False) + "\n")
    bad = mad_science.check(obs)
    if bad:
        raise RuntimeError(f"疯狂科学引擎结果与源码不一致：{bad}")
    rows, items = facet_rows(
        mad_science.facets(obs),
        "mad_science",
        {
            "source_class": "mechanism",
            "origin": "merged_v5/mad_science",
            "exam_skill": "event_variant",
            "source": "engine_execution",
        },
        "mad_science",
        "cards",
        lambda f: "MAD_SCIENCE" if f["fact"] != "event" else "TINKER_TIME",
    )
    return (
        rows,
        items,
        {"variants": len(obs["variants"]), "train": len(rows), "exam": len(items)},
    )


def patch_rows() -> tuple[list[Record], list[Record], Record]:
    from datagen.knowledge import patch_mechanics as pm

    good, bad = pm.verify()
    facets = []
    ents = {}
    for f in good:
        ents[f.key] = f.entities
        for x in f.facets:
            facets.append(
                {
                    "fact": f.key,
                    "facet": x.facet,
                    "split": x.split,
                    "q": x.q,
                    "a": x.a,
                    "value": x.value,
                    "wrong": x.wrong,
                }
            )
    rows, items = facet_rows(
        facets,
        "patch_mechanic",
        {
            "source_class": "mechanism",
            "origin": "merged_v5/patch_mechanics",
            "exam_skill": "patch_mechanic",
            "source": "engine_execution",
        },
        "patch_mechanic",
        "rules",
        lambda f: f["fact"],
    )
    for r in rows:
        r["metadata"]["card_ids"] = list(ents[r["metadata"]["fact_key"].split("/")[1]])
    for i in items:
        i["metadata"]["card_ids"] = list(ents[i["metadata"]["fact_key"].split("/")[1]])
    return (
        rows,
        items,
        {"facts": len(good), "mismatch": bad, "train": len(rows), "exam": len(items)},
    )


# ---------------------------------------------------------------- 题库标签


def infer_form(item: Record) -> str:
    m = item["metadata"]
    if m.get("form"):
        return m["form"]
    if item.get("choices"):
        return "choice"
    if m.get("answer_policy") == "calculation_last_line":
        return "calc"
    if m.get("answer_policy") == "json_object":
        return "json_object"
    a = item["answer"]
    if isinstance(a, bool):
        return "yes_no"
    if isinstance(a, (int, float)):
        return "number"
    if isinstance(a, list):
        return "list"
    return "text"


HOLDOUT_TYPES = frozenset(
    {
        "calculation",
        "application",
        "common_rule",
        "keyword_consequence",
        "similar_pair",
        "patch_mechanic",
    }
)


def is_application(row: Record) -> bool:
    meta = row.get("metadata", {})
    if str(meta.get("source_class", "")).startswith("combo_"):
        return True
    return (row.get("question_type") or meta.get("question_type")) in HOLDOUT_TYPES


def tag_exam(item: Record, holdout: set[str], train_situations: set[str]) -> None:
    from datagen.knowledge.merged_v4 import involves

    m = item["metadata"]
    m["form"] = infer_form(item)
    m.setdefault("template_seen", "unseen")
    m["situation_in_train"] = bool(m.get("situation_in_train")) or (
        m.get("fact_key") in train_situations
    )
    m["holdout_card"] = bool(
        involves(item, holdout)
        and (
            is_application(item)
            or str(m.get("exam_skill", "")).startswith(("calc", "combo", "consequence"))
        )
    )
    m["boss_mechanic"] = m.get("boss_mechanic") or None
    m["handcrafted"] = bool(m.get("handcrafted")) or (
        item.get("question_type") == "application"
        and "full_v2" in str(m.get("origin", ""))
    )
    m.setdefault("language", "zh")
    if item.get("question_type") == "identifier":
        m["exam_skill"] = "identifier"
        m["main_metric"] = False
    else:
        m["main_metric"] = True


# ---------------------------------------------------------------- 训练形式统计


def train_form(row: Record) -> str:
    m = row["metadata"]
    if m.get("exam_protocol"):
        return m["answer_format"]
    user = row["prompt"][1]["content"]
    if user.startswith("{") and '"choices"' in user:
        return "choice"
    ans = row["completion"][0]["content"].strip()
    if ans.startswith("{"):
        try:
            v = json.loads(ans)
        except ValueError:
            return "natural"
        if isinstance(v, dict) and len(v) == 1:
            x = next(iter(v.values()))
            return (
                "yes_no"
                if isinstance(x, bool)
                else "number"
                if isinstance(x, (int, float))
                else "list"
                if isinstance(x, list)
                else "text"
            )
        return "json_object"
    lines = ans.splitlines()
    if len(lines) >= 2 and re.fullmatch(r"-?\d+(?:\.\d+)?", lines[-1].strip()):
        return "calc"
    if re.fullmatch(r"-?\d+", ans):
        return "number"
    if ans.rstrip("。") in ("是", "否", "true", "false"):
        return "yes_no"
    return "natural"


def category_of(row: Record) -> str:
    m = row["metadata"]
    return f"{m['source_class']}/{m.get('question_type') or '-'}"


# ---------------------------------------------------------------- 混合清单

SOURCE_CLASSES = (
    "base",
    "structure",
    "batch2",
    "mechanism",
    "combo_l1",
    "combo_l2",
    "combo_l3",
    "combo_l4",
    "english",
    "boss",
)
MIXTURES = {
    "base_only": ("base", "english", "boss"),
    "all_no_combo": ("base", "structure", "batch2", "mechanism", "english", "boss"),
    "all_balanced": SOURCE_CLASSES,
    "all_full": SOURCE_CLASSES,
}
COMBO_TOKEN_SHARE = 0.25


def mixture(
    name: str,
    variant: str,
    rows_by_file: dict[str, list[Record]],
    tokens: dict[str, int],
    classes: tuple[str, ...] | None = None,
) -> Record:
    classes = classes or MIXTURES[name]
    ids: dict[str, dict[str, list[str]]] = {}
    class_tokens: Counter[str] = Counter()
    class_rows: Counter[str] = Counter()
    for filename in DOC_VARIANTS[variant]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for row in rows_by_file[filename]:
            cls = row["metadata"]["source_class"]
            if cls in classes:
                grouped[cls].append(row["id"])
                class_tokens[cls] += tokens[row["id"]]
                class_rows[cls] += 1
        ids[filename] = dict(grouped)
    weights = {cls: 1.0 for cls in classes}
    if name == "all_balanced":
        combo = sum(v for k, v in class_tokens.items() if k.startswith("combo_"))
        rest = sum(v for k, v in class_tokens.items() if not k.startswith("combo_"))
        w = COMBO_TOKEN_SHARE * rest / ((1 - COMBO_TOKEN_SHARE) * combo)
        for cls in classes:
            if cls.startswith("combo_"):
                weights[cls] = round(w, 6)
    weighted = {cls: class_tokens[cls] * weights[cls] for cls in classes}
    total_weighted = sum(weighted.values())
    return {
        "name": f"{name}__{variant}",
        "mixture": name,
        "doc_variant": variant,
        "files": list(DOC_VARIANTS[variant]),
        "weight_semantics": "每个样本每轮期望被采样的次数；1为全量一次，小于1为按该比例随机抽取（每轮重新抽）。",
        "class_weights": weights,
        "stats": {
            "rows": sum(class_rows.values()),
            "tokens": sum(class_tokens.values()),
            "weighted_rows": round(sum(class_rows[c] * weights[c] for c in classes), 1),
            "weighted_tokens": round(total_weighted),
            "by_class": {
                cls: {
                    "rows": class_rows[cls],
                    "tokens": class_tokens[cls],
                    "weight": weights[cls],
                    "weighted_tokens": round(weighted[cls]),
                }
                for cls in classes
            },
        },
        "ids": ids,
    }


# ---------------------------------------------------------------- 自检


def gold_reply(item: Record) -> str:
    """按题面／system 要求的格式写出金标回复。"""
    m = item["metadata"]
    key = "answer" if m.get("language") == "en" else "答案"
    if m.get("answer_policy") == "calculation_last_line":
        return f"算式略\n{item['answer']}"
    if m.get("answer_policy") == "json_object":
        return json.dumps(item["answer"], ensure_ascii=False)
    return json.dumps({key: item["answer"]}, ensure_ascii=False)


def gold_self_eval(items: list[Record]) -> Record:
    from eval.knowledge_exam import (
        build_messages,
        grade_question,
        grade_question_loose,
    )

    strict = loose = 0
    bad: list[str] = []
    fmt_bad: list[str] = []
    for item in items:
        reply = gold_reply(item)
        s = grade_question(reply, item)["correct"]
        lo = grade_question_loose(reply, item)["correct"]
        strict += s
        loose += lo
        if not (s and lo):
            bad.append(item["id"])
        system = build_messages(item)[0]["content"]
        form = item["metadata"].get("form") or infer_form(item)
        want = {
            "choice": "选项字母",
            "yes_no": "true",
            "number": "数字",
            "text": "答案只写题目所问的内容",
            "list": "[...]",
            "calc": "最后一行",
            "json_object": "键为",
        }.get(form)
        if item["metadata"].get("language") == "en":
            want = None
        if (
            want
            and want not in system
            and not (form == "number" and "有限数值" in system)
        ) and not (form == "text" and "……" in system):
            fmt_bad.append(f"{item['id']}:{form}")
    return {
        "items": len(items),
        "strict": strict,
        "loose": loose,
        "failed": bad[:20],
        "format_mismatch": fmt_bad[:20],
        "format_mismatch_count": len(fmt_bad),
    }


def train_question(row: Record) -> str:
    user = row["prompt"][1]["content"]
    if user.startswith("{"):
        try:
            return json.loads(user)["question"]
        except (ValueError, KeyError):
            return user
    return user


def selfcheck(qa: list[Record], exam: list[Record]) -> Record:
    exam_q = {normalized(i["question"]) for i in exam}
    pairs = {
        (normalized(i["question"]), frozenset(map(str, i["choices"].values())))
        for i in exam
        if i.get("choices")
    }
    verbatim = choice_overlap = 0
    for r in qa:
        q = train_question(r)
        nq = normalized(q)
        if nq and nq in exam_q:
            verbatim += 1
        ch = r["metadata"].get("choices")
        if ch and (nq, frozenset(map(str, ch.values()))) in pairs:
            choice_overlap += 1
    train_keys = {
        r["metadata"]["fact_key"] for r in qa if r["metadata"].get("fact_key")
    }
    train_keys |= {
        f"boss/{r['metadata']['boss_mechanic']}/{r['metadata']['situation']}"
        for r in qa
        if r["metadata"].get("source_class") == "boss"
    }
    exam_keys = Counter()
    overlap = Counter()
    for i in exam:
        m = i["metadata"]
        k = m.get("fact_key")
        if m.get("source_class") == "boss":
            k = f"boss/{m['boss_mechanic']}/{m['situation']}"
        if not k or m.get("situation_in_train_by_design"):
            continue
        group = k.split("/")[0] if "/" in k else "calc"
        exam_keys[group] += 1
        if k in train_keys:
            overlap[group] += 1
    return {
        "train_exam_verbatim": verbatim,
        "choice_question_options_overlap": choice_overlap,
        "fact_situation_checked": dict(exam_keys),
        "fact_situation_overlap": dict(overlap),
    }


def form_table(qa: list[Record], exam: list[Record]) -> Record:
    train: dict[str, Counter[str]] = defaultdict(Counter)
    for r in qa:
        train[category_of(r)][train_form(r)] += 1
    ex: dict[str, Counter[str]] = defaultdict(Counter)
    for i in exam:
        m = i["metadata"]
        ex[f"{m.get('source_class')}/{i['question_type']}"][m["form"]] += 1
    return {
        "train": {k: dict(v) for k, v in sorted(train.items())},
        "exam": {k: dict(v) for k, v in sorted(ex.items())},
    }


def samples(rows: list[Record], n: int = 20, seed: str = "s") -> list[tuple[str, str]]:
    rng = random.Random(_h(seed))
    pick = rng.sample(rows, min(n, len(rows)))
    return [(train_question(r), r["completion"][0]["content"]) for r in pick]


# ---------------------------------------------------------------- 主流程


def build(force: bool = False, reuse: bool = False, workers: int = 40) -> Record:
    if OUT.exists() and any(OUT.iterdir()):
        if not force:
            raise SystemExit(f"{OUT} 非空；重建请加 --force")
        assert str(OUT).endswith("data/knowledge/v0/merged_v5"), OUT
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    workers = min(workers, 48)
    report: Record = {}
    qa = read(SRC / "qa.jsonl")
    entity_docs = read(SRC / "entity_documents.jsonl")
    engine_docs = read(SRC / "engine_documents.jsonl")
    exam = read(SRC / "exam.jsonl")
    v4_mid = [i["id"] for i in read(SRC / "mid_exam.jsonl")]
    holdout = {
        c["id"] for c in json.loads((SRC / "holdout_cards.json").read_text())["cards"]
    }

    # 1. 从源头排除（替代 merged_v4_exclusions.jsonl）
    drops: Counter[tuple[str, str]] = Counter()

    def keep(rows: list[Record], where: str) -> list[Record]:
        out = []
        for r in rows:
            why = drop_reason(r)
            if why:
                drops[(where, why.split("：")[0][:40])] += 1
            else:
                out.append(r)
        return out

    qa, exam = keep(qa, "qa"), keep(exam, "exam")
    entity_docs = [
        d for d in entity_docs if d.get("metadata", {}).get("entity_id") != "LEADERSHIP"
    ]
    # 2. 补丁0002后重放放回
    restored_qa, restored_exam, report["restored"] = restored_rows(reuse, workers)
    # 候选里重放不一致的（含 merged_v4 里仍在的黄金斧组合题）去掉；重放通过的以重放版本为准。
    replaced = set(report["restored"]["failed_ids"]) | {
        r["id"] for r in restored_qa + restored_exam
    }
    drops[("qa", "补丁后重放不一致")] += sum(
        1 for r in qa if r["id"] in set(report["restored"]["failed_ids"])
    )
    drops[("exam", "补丁后重放不一致")] += sum(
        1 for i in exam if i["id"] in set(report["restored"]["failed_ids"])
    )
    qa = [r for r in qa if r["id"] not in replaced] + restored_qa
    exam = [i for i in exam if i["id"] not in replaced] + restored_exam

    # 3. 关键词后果：沿用 merged_v4 的训练／题库事实分配，补多种形式
    kc_train, kc_exam = kc_facts_from_v4(qa, exam)
    kc_new, kc_items = kc_rows(kc_train, kc_exam)
    exam = [
        i for i in exam if i.get("question_type") != "keyword_consequence"
    ] + kc_items
    report["keyword_consequence"] = {
        "train_facts": len(kc_train),
        "new_rows": len(kc_new),
        "exam": len(kc_items),
        "exam_forms": dict(Counter(i["metadata"]["form"] for i in kc_items)),
    }

    # 4. 回合结束结算顺序：扩题、按结局均衡、多形式
    teo_new, teo_items, report["turn_end_order"] = teo_rows(teo_facts(reuse, workers))
    qa = [r for r in qa if r["metadata"].get("origin") != "merged_v4/turn_end_order"]
    exam = [i for i in exam if i.get("question_type") != "turn_end_order"] + teo_items

    # 5. 相近牌辨析：每对两组训练局面×多形式，题库局面另取
    sim_new, sim_items = similar_rows(similar_facts(reuse, workers))
    qa = [r for r in qa if r["metadata"].get("origin") != "merged_v4/similar"]
    exam = [i for i in exam if i.get("question_type") != "similar_pair"] + sim_items
    report["similar_pair"] = {
        "train_rows": len(sim_new),
        "exam": len(sim_items),
        "exam_forms": dict(Counter(i["metadata"]["form"] for i in sim_items)),
    }

    # 6. 关键词：牌面判断与逐词题；题库分层
    kw_new = keyword_rows(keyword_facts(qa))
    exam, report["keywords_exam"] = stratify_keyword_exam(exam)

    # 7. 升级对比：JSON 作答训练；题库写明格式
    up_new = upgrade_effect_rows(qa)
    for i in exam:
        revise_upgrade_exam(i)

    hp_new = hp_bound_rows(qa)

    # 8. 从牌面描述推导
    dc_new, dc_items = desc_calc(qa, exam, holdout)
    exam += dc_items

    # 9. 机制：因果推断替换死板的反推自由作答，保留四选一
    mc_new, report["mechanism_causal"] = mechanism_causal_rows(qa)
    qa = [r for r in qa if r["metadata"].get("question_type") != "mechanism_inverse"]

    # 10. 首领专题
    b_dir = boss_dir(reuse, workers)
    boss_qa, boss_exam = boss_data(b_dir)
    exam += boss_exam

    # 11. 疯狂科学与公告机制
    ms_new, ms_items, report["mad_science"] = mad_science_rows(reuse)
    pm_new, pm_items, report["patch_mechanics"] = patch_rows()
    exam += ms_items + pm_items

    added = {
        "keyword_consequence_forms": kc_new,
        "turn_end_order": teo_new,
        "similar_pair": sim_new,
        "keywords_face": kw_new,
        "upgrade_effect_json": up_new,
        "hp_bounds": hp_new,
        "desc_calc": dc_new,
        "mechanism_causal": mc_new,
        "boss": boss_qa,
        "mad_science": ms_new,
        "patch_mechanics": pm_new,
        "restored_after_patch": restored_qa,
    }
    for rows in added.values():
        for r in rows:
            r["metadata"].setdefault("game_version", VERSION)
    new_ids = {r["id"] for rows in added.values() for r in rows}
    qa = (
        [r for r in qa if r["id"] not in new_ids]
        + [r for k, rows in added.items() if k != "restored_after_patch" for r in rows]
        + restored_qa
    )

    # 12. 题库作答协议改写（各类别约三成）
    qa, report["protocol_rewrite"] = protocol_rewrite(qa)

    # 训练内部去重与泄漏过滤
    exam_q = {normalized(i["question"]) for i in exam}
    leak = Counter()
    kept, seen = [], set()
    for r in qa:
        nq = normalized(train_question(r))
        if nq in exam_q:
            leak[category_of(r)] += 1
            continue
        k = (r["prompt"][1]["content"], r["completion"][0]["content"])
        if k in seen:
            continue
        seen.add(k)
        kept.append(r)
    report["dropped_as_exam_overlap"] = dict(leak)
    report["duplicates_removed"] = len(qa) - len(kept) - sum(leak.values())
    qa = kept
    if len({r["id"] for r in qa}) != len(qa):
        dup = [k for k, v in Counter(r["id"] for r in qa).items() if v > 1][:5]
        raise ValueError(f"训练样本 id 重复：{dup}")

    # 题库标签
    train_situations = {
        r["metadata"]["fact_key"] for r in qa if r["metadata"].get("fact_key")
    }
    exam = [i for i in exam if not drop_reason(i)]
    if len({i["id"] for i in exam}) != len(exam):
        dup = [k for k, v in Counter(i["id"] for i in exam).items() if v > 1][:5]
        raise ValueError(f"题库 id 重复：{dup}")
    for item in exam:
        if item.get("system_prompt") is None:
            item.pop("system_prompt", None)
        item["character"] = item.get("character")
        tag_exam(item, holdout, set())
    report["situation_in_train_by_fact_key"] = sum(
        1 for i in exam if i["metadata"].get("fact_key") in train_situations
    )

    # 写训练文件与清单
    all_rows = qa + entity_docs + engine_docs
    tokens = count_tokens(all_rows)
    rows_by_file = {
        "qa.jsonl": qa,
        "entity_documents.jsonl": entity_docs,
        "engine_documents.jsonl": engine_docs,
    }
    for name, rows in rows_by_file.items():
        write_jsonl(OUT / name, rows)
    qa_sha = canonical_qa_sha(qa)
    manifests = {
        variant: {
            "files": list(files),
            "samples": sum(len(rows_by_file[f]) for f in files),
            "tokens": sum(tokens[r["id"]] for f in files for r in rows_by_file[f]),
            "qa_sha256": qa_sha,
            "stage": "merged_v5/all_full",
            "trainer_ready": True,
        }
        for variant, files in DOC_VARIANTS.items()
    }
    (OUT / "config_manifests.json").write_text(
        json.dumps(manifests, ensure_ascii=False, indent=2) + "\n"
    )
    shutil.copy(SRC / "holdout_cards.json", OUT / "holdout_cards.json")
    (OUT / "mixtures").mkdir()
    mixture_stats: Record = {}

    def save(m: Record) -> None:
        (OUT / "mixtures" / f"{m['name']}.json").write_text(
            json.dumps(m, ensure_ascii=False) + "\n"
        )
        mixture_stats[m["name"]] = {k: v for k, v in m.items() if k != "ids"}

    filtered = {
        f: [r for r in rows if not (is_application(r) and _involves(r, holdout))]
        for f, rows in rows_by_file.items()
    }
    for name in MIXTURES:
        for variant in DOC_VARIANTS:
            m = mixture(name, variant, rows_by_file, tokens)
            save(m)
            h = mixture(name, variant, filtered, tokens)
            h["name"] = f"{m['name']}_holdout_cards"
            h["holdout_cards_file"] = "holdout_cards.json"
            h["removed_rows"] = m["stats"]["rows"] - h["stats"]["rows"]
            save(h)
    a_mix = mixture(
        "base_only", "qa_entity_code", rows_by_file, tokens, ("base", "boss")
    )
    a_mix["name"] = "base_only_en_ab_A"
    b_mix = mixture("base_only", "qa_entity_code", rows_by_file, tokens)
    b_mix["name"] = "base_only_en_ab_B"
    for m in (a_mix, b_mix):
        m["comparison"] = (
            "中英文对照：A＝第一批中文＋首领（不含英文），B＝A＋纯英文问答（与默认 base_only__qa_entity_code 相同）"
        )
        save(m)

    # 题库、中途集、英文题库
    exam_sha = write_jsonl(OUT / "exam.jsonl", exam)
    lookup = {i["id"]: i for i in exam}
    mid = [lookup[i] for i in v4_mid if i in lookup]
    v4_exam_ids = {i["id"] for i in read(SRC / "exam.jsonl")}
    new_items = [i for i in exam if i["id"] not in v4_exam_ids]
    mid += sorted(
        random.Random(20261127).sample(new_items, min(240, len(new_items))),
        key=lambda i: i["id"],
    )
    mid = list({i["id"]: i for i in mid}.values())
    mid_sha = write_jsonl(OUT / "mid_exam.jsonl", mid)
    (OUT / "mid_exam_manifest.json").write_text(
        json.dumps(
            {
                "size": len(mid),
                "mid_sha256": mid_sha,
                "exam_sha256": exam_sha,
                "revision": "merged_v5",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    exam_en = read(SRC / "exam_en.jsonl")
    for i in exam_en:
        i.setdefault("character", None)
        i["metadata"]["language"] = "en"
        tag_exam(i, holdout, set())
        i["metadata"]["language"] = "en"
    write_jsonl(OUT / "exam_en.jsonl", exam_en)

    # 报告
    report["qa_rows"] = len(qa)
    report["qa_by_class"] = dict(Counter(r["metadata"]["source_class"] for r in qa))
    report["qa_canonical_sha256"] = qa_sha
    origin_of: dict[str, str] = {r["id"]: k for k, rows in added.items() for r in rows}
    final_rows: dict[str, list[Record]] = defaultdict(list)
    for r in qa:
        k = origin_of.get(r["id"]) or origin_of.get(
            r["metadata"].get("protocol_from", "")
        )
        if k:
            final_rows[k].append(r)
    report["added"] = {
        k: {
            "rows": len(final_rows[k]),
            "tokens": sum(tokens[r["id"]] for r in final_rows[k]),
            "protocol_rows": sum(
                1 for r in final_rows[k] if r["metadata"].get("exam_protocol")
            ),
        }
        for k in added
    }
    kw_marks = ("消耗。", "保留。", "虚无。", "固有。", "不能被打出", "奇巧。")
    combo_rows = [r for r in qa if r["metadata"]["source_class"].startswith("combo_")]
    report["keyword_combo_signal"] = {
        "combo_rows": len(combo_rows),
        "with_keyword_text": sum(
            1
            for r in combo_rows
            if any(k in r["prompt"][1]["content"] for k in kw_marks)
        ),
        "occurrences": sum(
            r["prompt"][1]["content"].count(k) for r in combo_rows for k in kw_marks
        ),
    }
    report["train_tokens_total"] = sum(tokens[r["id"]] for r in qa)
    report["max_row_tokens"] = max(tokens[r["id"]] for r in qa)
    report["exam"] = {
        "items": len(exam),
        "sha256": exam_sha,
        "mid": len(mid),
        "mid_sha256": mid_sha,
        "exam_en": len(exam_en),
        "by_skill": dict(Counter(i["metadata"].get("exam_skill") for i in exam)),
        "by_form": dict(Counter(i["metadata"]["form"] for i in exam)),
        "holdout_card": sum(i["metadata"]["holdout_card"] for i in exam),
        "boss": sum(1 for i in exam if i["metadata"]["boss_mechanic"]),
        "handcrafted": sum(i["metadata"]["handcrafted"] for i in exam),
        "main_metric_false": sum(not i["metadata"]["main_metric"] for i in exam),
        "new_vs_v4": len(new_items),
    }
    report["drops"] = [
        {"where": w, "reason": r, "count": n} for (w, r), n in sorted(drops.items())
    ]
    report["manifests"] = manifests
    report["mixtures"] = mixture_stats
    report["selfcheck"] = selfcheck(qa, exam)
    report["gold_self_eval"] = {
        "exam": gold_self_eval(exam),
        "mid": gold_self_eval(mid),
        "exam_en": gold_self_eval(exam_en),
    }
    report["forms"] = form_table(qa, exam)
    report["forms_v4"] = form_table(read(SRC / "qa.jsonl"), [])["train"]
    report["samples"] = {k: samples(v, 20, k) for k, v in added.items()}
    report["samples"]["protocol_rewrite"] = samples(
        [r for r in qa if r["metadata"].get("protocol_from")], 20, "proto"
    )
    report["exam_samples"] = {
        k: [
            (i["question"], i.get("choices"), i["answer"])
            for i in random.Random(_h("ex", k)).sample(v, min(20, len(v)))
        ]
        for k, v in {
            "keyword_consequence": kc_items,
            "turn_end_order": teo_items,
            "similar_pair": sim_items,
            "desc_calc": dc_items,
            "boss": boss_exam,
            "mad_science": ms_items,
            "patch_mechanics": pm_items,
            "restored": restored_exam,
        }.items()
    }
    (OUT / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    return report


def _involves(row: Record, cards: set[str]) -> bool:
    from datagen.knowledge.merged_v4 import involves

    return involves(row, cards)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.knowledge.merged_v5")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--reuse-work", action="store_true", help="复用 merged_v5_work 里的引擎中间结果"
    )
    parser.add_argument("--workers", type=int, default=40)
    args = parser.parse_args(argv)
    report = build(force=args.force, reuse=args.reuse_work, workers=args.workers)
    from datagen.knowledge import merged_v5_docs

    merged_v5_docs.write(report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "qa_rows",
                    "qa_by_class",
                    "exam",
                    "selfcheck",
                    "gold_self_eval",
                )
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
