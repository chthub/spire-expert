"""知识数据 merged_v4：按第二轮训练结果补齐训练与题库不对口的部分。

``uv run python -m datagen.knowledge.merged_v4 [--force]`` 生成 ``data/knowledge/v0/merged_v4/``。
merged_v3／merged_v3_1 定稿只读。相对 merged_v3 训练集的改动：

1. 关键词问答：每张牌未升级／升级后的关键词事实补3种新问法（含“无”），约三成短格式只写名称或“无”；
2. 名称中→英：每个实体补3种中文名问英文名的问答（英文取游戏自带英文名），英→中原问答保留；
3. 选择题：属性（所属角色／稀有度／类型／目标／费用规则）与反查，形式与 merged_v3_1 题库一致
   （system 写明 ``{"答案":"选项字母"}``，user 为题面与选项的 JSON），干扰项重采样、题面与题库不同；
4. 恢复 merged_v3 删除的答案为0的问答（升级差／生命差为0、非储君牌星星费用0、敌人初始格挡0）。

题库：在 merged_v3_1 基础上把升级效果题的“原本”改为与金标、训练一致的“升级前”，文字题的作答指令
去掉“写成一句完整的话”（与名称、关键词等短金标冲突）。题号与金标不变。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from functools import cache
from typing import Any

from datagen.knowledge.merged_v3 import cleanup, sources
from datagen.knowledge.merged_v3.build import (
    DOC_VARIANTS,
    MIXTURES,
    canonical_qa_sha,
    count_tokens,
    mixture,
    write_jsonl,
)
from datagen.knowledge.merged_v3.exam import normalized

Record = dict[str, Any]
DATA = sources.DATA
ROOT = sources.ROOT
SRC = DATA / "merged_v3"
SRC_EXAM = DATA / "merged_v3_1"
OUT = DATA / "merged_v4"
VERSION = "v0.111.0"
TRAIN_SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答。"
    "数值默认指没有其他加成时的牌面值；计算题按题目给出的条件回答。"
)
CHOICE_SYSTEM = (
    "回答《杀戮尖塔2》v0.111.0 的闭卷题。数值默认指没有其他加成的牌面值。"
    '只输出完整 JSON：{"答案":"选项字母"}，不要写解释。'
)
TEXT_INSTRUCTION_OLD = "答案写成一句完整的话。"
TEXT_INSTRUCTION_NEW = "答案只写题目所问的内容，不要写解释。"
KIND_ZH = {"cards": "卡牌", "relics": "遗物", "potions": "药水", "monsters": "敌人"}


def _rng(*key: object) -> random.Random:
    return random.Random(
        int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16)
    )


@cache
def gamedb(kind: str) -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / f"gamedb/{VERSION}/{kind}.json").read_text())
    }


def _qa(
    rid: str, user: str, answer: str, meta: Record, *, system: str = TRAIN_SYSTEM
) -> Record:
    return {
        "id": rid,
        "sample_type": "qa",
        "loss_mode": "completion_only",
        "prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "completion": [{"role": "assistant", "content": answer}],
        "metadata": {
            "game_version": VERSION,
            "template_split": "train",
            "source_class": "base",
            **meta,
        },
    }


def _variant(question: str) -> str:
    if "未升级" in question:
        return "base"
    if "升级后" in question:
        return "upgraded"
    return "plain"


VARIANT_ZH = {"base": "未升级时", "upgraded": "升级后", "plain": ""}


# ---------------------------------------------------------------- 1. 关键词

KEYWORD_TEMPLATES = (
    "{n}{v}带有什么关键词？",
    "{n}{v}有没有关键词？有的话是哪些？",
    "说一说{n}{v}的关键词。",
    "{n}{v}这张牌标着哪些关键词？",
    "看{n}{v}的牌面，它有哪些关键词？",
)
KEYWORD_SHORT = (
    "只写关键词名称，多个用顿号隔开；没有关键词就写“无”。",
    "只回答关键词名称；如果一个都没有，就只写“无”。",
)


def keyword_rows(base_qa: list[Record]) -> list[Record]:
    rows = []
    for row in base_qa:
        meta = row["metadata"]
        if meta.get("question_type") != "keywords":
            continue
        value = str(meta.get("answer_value"))
        variant = _variant(row["prompt"][1]["content"])
        name = (
            row["prompt"][1]["content"]
            .split("未升级时")[0]
            .split("升级后")[0]
            .split("具有")[0]
        )
        rng = _rng("kw", row["id"])
        templates = rng.sample(KEYWORD_TEMPLATES, 3)
        for i, tmpl in enumerate(templates):
            question = tmpl.format(n=name, v=VARIANT_ZH[variant])
            if _rng("kwfmt", row["id"], i).random() < 0.3:
                question += "\n" + rng.choice(KEYWORD_SHORT)
                answer = value
                fmt = "names"
            elif value == "无":
                answer = rng.choice(
                    (
                        f"{name}{VARIANT_ZH[variant]}没有任何关键词。",
                        f"没有，{name}{VARIANT_ZH[variant]}不带关键词。",
                        "无，这张牌没有关键词。",
                    )
                )
                fmt = "natural"
            else:
                answer = rng.choice(
                    (
                        f"{name}{VARIANT_ZH[variant]}的关键词是{value}。",
                        f"有，关键词是{value}。",
                    )
                )
                fmt = "natural"
            rows.append(
                _qa(
                    f"merged_v4/keywords/{meta['entity_id']}/{variant}/{i}",
                    question,
                    answer,
                    {
                        "category": "cards",
                        "entity_id": meta["entity_id"],
                        "question_type": "keywords",
                        "answer_value": value,
                        "answer_format": fmt,
                        "origin": "merged_v4/keywords",
                        "variant": variant,
                    },
                )
            )
    return rows


# ---------------------------------------------------------------- 2. 中文名问英文名

NAME_TEMPLATES = (
    "{zh}这个{k}的英文名叫什么？",
    "{k}“{zh}”在英文版里叫什么？",
    "英文版游戏里，{zh}的名字是什么？",
    "{zh}对应的英文名称是什么？",
    "如果看英文版，{zh}这个{k}写作什么？",
)
NAME_SHORT = ("只写英文名。", "只回答英文名称，不要加引号。")


def _english(category: str, entity: str) -> str | None:
    row = gamedb(category).get(entity)
    return row["name"]["eng"] if row else None


def name_rows(base_qa: list[Record]) -> list[Record]:
    rows = []
    for row in base_qa:
        meta = row["metadata"]
        if meta.get("question_type") != "identity":
            continue
        category, entity, zh = (
            meta["category"],
            meta["entity_id"],
            str(meta.get("answer_value")),
        )
        english = _english(category, entity)
        if not english:
            continue
        question0 = row["prompt"][1]["content"]
        prefix = (
            question0.split("的")[0]
            if question0.split("的")[0]
            in ("铁甲战士", "静默猎手", "故障机器人", "储君", "亡灵契约师")
            else ""
        )
        label = f"{prefix}的{zh}" if prefix and _shared_name(category, zh) else zh
        rng = _rng("name", row["id"])
        for i, tmpl in enumerate(rng.sample(NAME_TEMPLATES, 3)):
            question = tmpl.format(zh=label, k=KIND_ZH[category])
            if _rng("namefmt", row["id"], i).random() < 0.3:
                question += "\n" + rng.choice(NAME_SHORT)
                answer, fmt = english, "name"
            else:
                answer, fmt = (
                    rng.choice(
                        (f"{label}的英文名是 {english}。", f"英文名是 {english}。")
                    ),
                    "natural",
                )
            rows.append(
                _qa(
                    f"merged_v4/name_zh_en/{category}/{entity}/{i}",
                    question,
                    answer,
                    {
                        "category": category,
                        "entity_id": entity,
                        "question_type": "identity_zh_en",
                        "answer_value": english,
                        "answer_format": fmt,
                        "origin": "merged_v4/name_zh_en",
                    },
                )
            )
    return rows


@cache
def _shared_names() -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for category in ("cards", "relics", "potions", "monsters"):
        names = Counter(r["name"]["zhs"] for r in gamedb(category).values())
        out[category] = {n for n, c in names.items() if c > 1}
    return out


def _shared_name(category: str, zh: str) -> bool:
    return zh in _shared_names()[category]


# ---------------------------------------------------------------- 3. 选择题

ATTR_RE = re.compile(
    r"^(?P<name>.+?)(?P<variant>未升级时|升级后)?的(?P<attr>所属角色|稀有度|类型|目标)是什么？"
)
ATTR_TEMPLATES = (
    "{n}{v}的{a}是下面哪一个？",
    "下列哪一项是{n}{v}的{a}？",
    "从下面选出{n}{v}的{a}。",
)
REVERSE_TEMPLATES = (
    "下面哪一个{k}的效果是：{e}",
    "效果为“{e}”的{k}是下列哪一个？",
)
COST_RULE_TEMPLATES = (
    "{n}{v}的费用规则是下面哪一个？",
    "下列哪一项描述了{n}{v}的费用规则？",
)


def _choice_row(
    rid: str, question: str, options: list[str], correct: str, meta: Record
) -> Record:
    choices = dict(zip("ABCD"[: len(options)], options, strict=True))
    letter = next(k for k, v in choices.items() if v == correct)
    user = json.dumps(
        {"question": question, "choices": choices}, ensure_ascii=False, allow_nan=False
    )
    row = _qa(
        rid,
        user,
        json.dumps({"答案": letter}, ensure_ascii=False),
        {
            **meta,
            "answer_value": letter,
            "answer_format": "json_choice_letter",
            "choice_text": correct,
        },
        system=CHOICE_SYSTEM,
    )
    row["metadata"]["choices"] = choices
    return row


def _pick_options(
    rng: random.Random,
    correct: str,
    pool: list[str],
    forbidden: set[tuple[str, ...]],
    forbidden_orders: set[tuple[str, ...]],
) -> list[str] | None:
    candidates = sorted({p for p in pool if p != correct})
    if len(candidates) < 3:
        return None
    for _ in range(30):
        opts = [correct, *rng.sample(candidates, 3)]
        rng.shuffle(opts)
        # 与题库同一实体同类题的选项排列完全相同则重抽（集合可同，顺序必须不同）。
        if tuple(opts) in forbidden:
            continue
        return opts
    return None


def _exam_choice_index(
    exam: list[Record],
) -> tuple[
    dict[tuple[str, str], set[tuple[str, ...]]],
    set[tuple[str, ...]],
    set[tuple[str, frozenset[str]]],
]:
    by_entity: dict[tuple[str, str], set[tuple[str, ...]]] = defaultdict(set)
    orders: set[tuple[str, ...]] = set()
    pairs: set[tuple[str, frozenset[str]]] = set()
    for item in exam:
        if not item.get("choices"):
            continue
        opts = tuple(str(v) for v in item["choices"].values())
        key = (
            str(item.get("entity_id") or item["metadata"].get("entity_id")),
            item.get("question_type", ""),
        )
        by_entity[key].add(opts)
        orders.add(opts)
        pairs.add((normalized(item["question"]), frozenset(opts)))
    return by_entity, orders, pairs


def choice_rows(base_qa: list[Record], exam: list[Record]) -> list[Record]:
    by_entity, orders, _ = _exam_choice_index(exam)
    rows: list[Record] = []
    pools: dict[tuple[str, str], set[str]] = defaultdict(set)
    attrs = []
    for row in base_qa:
        meta = row["metadata"]
        if meta.get("question_type") != "attribute":
            continue
        q = row["prompt"][1]["content"].split("\n")[0]
        m = ATTR_RE.match(q)
        if not m:
            continue
        value = str(meta.get("answer_value"))
        pools[(meta["category"], m["attr"])].add(value)
        attrs.append((row, m, value))
    for item in exam:
        m = re.match(
            r"^关于.+?，它的(所属角色|稀有度|类型|目标)是哪一项？", item["question"]
        )
        if m and item.get("choices"):
            pools[(item["category"], m.group(1))].update(
                str(v) for v in item["choices"].values()
            )
    seen_attr: set[tuple[str, str, str]] = set()
    for row, m, value in attrs:
        meta = row["metadata"]
        # 选择题只为适应题型：每个实体每种属性一道（不分升级前后），数量从紧。
        attr_key = (meta["category"], meta["entity_id"], m["attr"])
        if attr_key in seen_attr:
            continue
        seen_attr.add(attr_key)
        rng = _rng("attr", row["id"])
        if meta["category"] == "monsters" and m["attr"] == "类型":
            # 敌人类型只有三种：三选一，排列与题库同实体同类题不同。
            opts = None
            for _ in range(10):
                cand: list[str] = list(MONSTER_TYPES)
                rng.shuffle(cand)
                if tuple(cand) not in by_entity[(meta["entity_id"], "attribute")]:
                    opts = cand
                    break
        else:
            opts = _pick_options(
                rng,
                value,
                sorted(pools[(meta["category"], m["attr"])]),
                by_entity[(meta["entity_id"], "attribute")],
                orders,
            )
        if opts is None:
            continue
        variant = {"未升级时": "未升级时", "升级后": "升级后"}.get(
            m["variant"] or "", ""
        )
        question = rng.choice(ATTR_TEMPLATES).format(
            n=m["name"], v=variant, a=m["attr"]
        )
        rows.append(
            _choice_row(
                f"merged_v4/choice/attribute/{row['id']}",
                question,
                opts,
                value,
                {
                    "category": meta["category"],
                    "entity_id": meta["entity_id"],
                    "question_type": "attribute_choice",
                    "origin": "merged_v4/choice",
                },
            )
        )
    # 反查：效果原文 → 名称
    names_by_category: dict[str, list[str]] = defaultdict(list)
    for row in base_qa:
        if row["metadata"].get("question_type") == "reverse":
            names_by_category[row["metadata"]["category"]].append(
                str(row["metadata"]["answer_value"])
            )
    for row in base_qa:
        meta = row["metadata"]
        if meta.get("question_type") != "reverse":
            continue
        q = row["prompt"][1]["content"].split("\n")[0]
        effect = q.split("哪一个符合以下效果：", 1)[-1].strip()
        name = str(meta["answer_value"])
        rng = _rng("rev", row["id"])
        opts = _pick_options(
            rng,
            name,
            names_by_category[meta["category"]],
            by_entity[(meta["entity_id"], "reverse")],
            orders,
        )
        if opts is None:
            continue
        question = rng.choice(REVERSE_TEMPLATES).format(
            k=KIND_ZH[meta["category"]], e=effect
        )
        rows.append(
            _choice_row(
                f"merged_v4/choice/reverse/{row['id']}",
                question,
                opts,
                name,
                {
                    "category": meta["category"],
                    "entity_id": meta["entity_id"],
                    "question_type": "reverse_choice",
                    "origin": "merged_v4/choice",
                },
            )
        )
    rows += cost_rule_rows(by_entity, orders)
    return rows


def _cost_rule(cost: int) -> str:
    if cost == -1:
        return "X费"
    if cost == -2:
        return "不能主动打出"
    return f"固定{cost}费"


def cost_rule_rows(
    by_entity: dict[tuple[str, str], set[tuple[str, ...]]], orders: set[tuple[str, ...]]
) -> list[Record]:
    """费用规则：X费与不能主动打出的牌（题库只问这两类），未升级与升级后各一道选择题和一条自由问答。"""
    rows = []
    pool = ["X费", "不能主动打出", "固定0费", "固定1费", "固定2费", "固定3费"]
    for record in sources.read_jsonl(DATA / "full_v2/facts.jsonl"):
        if record.get("category") != "cards":
            continue
        entity = record["id"].split("/")[-1]
        name = record.get("name_zh") or gamedb("cards").get(entity, {}).get(
            "name", {}
        ).get("zhs")
        for fact in record["facts"]:
            if (
                fact["key"] != "base_cost"
                or fact.get("variant") not in ("base", "upgraded")
                or fact["value"] not in (-1, -2)
            ):
                continue
            if entity in cleanup.EXCLUDED_ONLY:
                continue
            value = _cost_rule(int(fact["value"]))
            variant = "未升级时" if fact["variant"] == "base" else "升级后"
            rng = _rng("cost", entity, fact["variant"])
            opts = _pick_options(
                rng, value, pool, by_entity[(entity, "attribute")], orders
            )
            if opts:
                rows.append(
                    _choice_row(
                        f"merged_v4/choice/cost_rule/{entity}/{fact['variant']}",
                        rng.choice(COST_RULE_TEMPLATES).format(n=name, v=variant),
                        opts,
                        value,
                        {
                            "category": "cards",
                            "entity_id": entity,
                            "question_type": "attribute_choice",
                            "origin": "merged_v4/choice",
                        },
                    )
                )
            rows.append(
                _qa(
                    f"merged_v4/cost_rule/{entity}/{fact['variant']}",
                    f"{name}{variant}的费用规则是什么？",
                    f"{name}{variant}{'是X费牌，打出时花掉当前全部能量' if value == 'X费' else '不能主动打出'}。",
                    {
                        "category": "cards",
                        "entity_id": entity,
                        "question_type": "cost_rule",
                        "answer_value": value,
                        "answer_format": "natural",
                        "origin": "merged_v4/cost_rule",
                    },
                )
            )
    return rows


# ---------------------------------------------------------------- 4. 恢复答案为0的问答


def restored_zero_rows() -> tuple[list[Record], Counter[str]]:
    rows, kinds = [], Counter()
    for row in sources.read_jsonl(DATA / "full_v2/qa.jsonl"):
        meta = row["metadata"]
        zero_delta = sources.is_zero_delta_calc(meta, meta.get("answer_value"))
        low = cleanup.low_info_question(
            row["prompt"][1]["content"], meta.get("answer_value"), meta.get("character")
        )
        if not (zero_delta or low):
            continue
        row["metadata"]["source_class"] = "base"
        row["metadata"]["origin"] = "full_v2/qa.jsonl#restored_zero"
        if cleanup.mentions_excluded(
            row, row["prompt"][1]["content"] + row["completion"][0]["content"]
        ):
            continue
        kind = (
            "升级差／生命差为0"
            if zero_delta
            else (
                "星星费用0"
                if "星星" in row["prompt"][1]["content"]
                else "敌人初始格挡0"
            )
        )
        kinds[kind] += 1
        rows.append(row)
    return rows, kinds


# ---------------------------------------------------------------- 题库


def revise_exam(item: Record) -> Record:
    new = json.loads(json.dumps(item, ensure_ascii=False))
    if new.get("question_type") == "upgrade_effect":
        new["question"] = new["question"].replace("原本和升级后", "升级前和升级后")
    if TEXT_INSTRUCTION_OLD in (new.get("system_prompt") or ""):
        new["system_prompt"] = new["system_prompt"].replace(
            TEXT_INSTRUCTION_OLD, TEXT_INSTRUCTION_NEW
        )
    new.setdefault("metadata", {})["prompt_revision"] = "merged_v4"
    return new


# ---------------------------------------------------------------- 相近牌辨析

SIMILAR_TEMPLATES = (
    "{k}，对没有格挡的敌人分别打出{a}和{b}，各让它掉多少血？哪张多、多多少？",
    "{a}和{b}的描述很像。{k}时，两张牌各打掉无格挡敌人多少生命？",
    "比较一下：{k}，{a}与{b}分别对无格挡的敌人造成多少伤害？",
)
SIMILAR_EXAM = "{k}；分别对没有格挡的单个敌人打出{a}和{b}。前者比后者多造成多少伤害（少则为负数）？"


def similar_pairs(excluded: frozenset[str]) -> list[tuple[str, str]]:
    from itertools import combinations

    fits = [json.loads(line) for line in (SRC / "calc/fits.jsonl").open()]
    attack = sorted(
        f["entity_id"]
        for f in fits
        if f["category"] == "cards"
        and "attack" in f["kinds"]
        and f["entity_id"] not in excluded
    )
    db = gamedb("cards")

    def grams(text: str) -> set[str]:
        return {text[i : i + 2] for i in range(len(text) - 1)}

    pairs = []
    for a, b in combinations(attack, 2):
        x, y = (
            grams(db[a]["desc"]["zhs"]["base"] or ""),
            grams(db[b]["desc"]["zhs"]["base"] or ""),
        )
        if (
            len(x & y) / max(1, len(x | y)) >= 0.5
            and db[a]["name"]["zhs"] != db[b]["name"]["zhs"]
        ):
            pairs.append((a, b))
    return pairs


def similar_rows(excluded: frozenset[str]) -> tuple[list[Record], list[Record], int]:
    """描述相近的两张攻击牌在同一局面下的伤害对比；答案由引擎分别执行得到。训练与题库用不同局面。"""
    from datagen.knowledge.merged_v3 import calc

    fits = {
        f["entity_id"]: f
        for f in (json.loads(line) for line in (SRC / "calc/fits.jsonl").open())
    }
    pairs = similar_pairs(excluded)
    train, exam = [], []

    def value(card: str, cond: Any) -> tuple[str, int] | None:
        spec = {
            str(k).lower(): v for k, v in fits[card]["kinds"]["attack"].items()
        }.get("false")
        got = calc.measure_card(card, False, cond)
        if spec is None or got is None:
            return None
        text, total = calc.formula(spec["base"], spec["times"], cond, add=cond.strength)
        return (text, total) if total == got["damage"] else None

    for a, b in pairs:
        rng = _rng("sim", a, b)
        na, nb = calc.card_name(a), calc.card_name(b)
        for split, cond in (
            ("train", rng.choice(calc.ATTACK_TRAIN)),
            ("exam", rng.choice(calc.ATTACK_EXAM)),
        ):
            va, vb = value(a, cond), value(b, cond)
            if va is None or vb is None:
                continue
            k = calc._attack_conds(cond, rng)
            diff = va[1] - vb[1]
            if split == "train":
                for i, tmpl in enumerate(rng.sample(SIMILAR_TEMPLATES, 2)):
                    verdict = (
                        "两张一样"
                        if diff == 0
                        else f"{na if diff > 0 else nb}多{abs(diff)}点"
                    )
                    train.append(
                        _qa(
                            f"merged_v4/similar/{a}/{b}/{i}",
                            tmpl.format(k=k, a=f"未升级的{na}", b=f"未升级的{nb}"),
                            f"{na}：{va[0]}，打掉{va[1]}点；{nb}：{vb[0]}，打掉{vb[1]}点；{verdict}。",
                            {
                                "category": "cards",
                                "entity_id": a,
                                "pair_entity_id": b,
                                "card_ids": [a, b],
                                "question_type": "similar_pair",
                                "answer_value": diff,
                                "answer_format": "natural",
                                "origin": "merged_v4/similar",
                                "source": "engine_execution",
                            },
                        )
                    )
            elif rng.random() < 0.35:
                exam.append(
                    {
                        "id": f"merged_v4/exam/similar/{a}/{b}",
                        "category": "cards",
                        "question_type": "similar_pair",
                        "character": None,
                        "entity_id": a,
                        "question": SIMILAR_EXAM.format(
                            k=k, a=f"未升级的{na}", b=f"未升级的{nb}"
                        )
                        + "\n可以先写一行算式，最后一行只写结果数字。",
                        "answer": diff,
                        "answer_type": "number",
                        "metadata": {
                            "game_version": VERSION,
                            "template_split": "exam",
                            "source_class": "base",
                            "origin": "merged_v4/similar",
                            "answer_policy": "calculation_last_line",
                            "exam_skill": "calc_multi",
                            "template_seen": "unseen",
                            "card_ids": [a, b],
                            "steps": 3,
                        },
                    }
                )
    return train, exam, len(pairs)


# ---------------------------------------------------------------- 留出牌（实验清单）

HOLDOUT_SEED = 20261122
HOLDOUT_SHARE = 0.05
APPLICATION_TYPES = frozenset(
    {"calculation", "application", "common_rule", "keyword_consequence", "similar_pair"}
)


def holdout_cards(excluded: frozenset[str]) -> list[str]:
    """按（角色，类型，稀有度）分层、固定种子抽约5%的牌。"""
    db = gamedb("cards")
    strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for card, row in sorted(db.items()):
        if card in excluded:
            continue
        strata[(row["character"], row["type"], row["rarity"])].append(card)
    rng = random.Random(HOLDOUT_SEED)
    chosen = []
    remainder = []
    for key in sorted(strata):
        cards = strata[key]
        quota = len(cards) * HOLDOUT_SHARE
        n = int(quota)
        chosen += rng.sample(cards, n)
        remainder.append((quota - n, key))
    target = round(sum(len(v) for v in strata.values()) * HOLDOUT_SHARE)
    for _, key in sorted(remainder, reverse=True):
        if len(chosen) >= target:
            break
        left = [c for c in strata[key] if c not in chosen]
        if left:
            chosen.append(rng.choice(left))
    return sorted(chosen)


def involves(row: Record, cards: set[str]) -> bool:
    meta = row.get("metadata", {})
    ids = {
        meta.get("entity_id"),
        meta.get("pair_entity_id"),
        meta.get("primary_card_id"),
        row.get("entity_id"),
    }
    ids |= set(meta.get("card_ids") or []) | {
        str(c).split("+")[0] for c in meta.get("hand_card_ids") or []
    }
    return bool(ids & cards)


def is_application(row: Record) -> bool:
    meta = row.get("metadata", {})
    if str(meta.get("source_class", "")).startswith("combo_"):
        return True
    return (row.get("question_type") or meta.get("question_type")) in APPLICATION_TYPES


def overlap_stats(qa: list[Record], exam: list[Record]) -> Record:
    """A：引擎计算题在“实体”“局面”两个层面的训练—题库重合。"""

    def key(meta: Record) -> tuple[Any, ...]:
        return (
            meta["calc_kind"],
            meta.get("upgraded"),
            tuple(sorted(meta["condition"].items())),
        )

    entities: set[tuple[str, str]] = set()
    situations: set[tuple[Any, ...]] = set()
    both: set[tuple[Any, ...]] = set()
    for row in qa:
        m = row["metadata"]
        if m.get("origin") == "merged_v3/calc":
            entities.add((m["category"], m["entity_id"]))
            situations.add(key(m))
            both.add((m["entity_id"], *key(m)))
    calc = Counter()
    for item in exam:
        m = item["metadata"]
        if m.get("origin") != "merged_v3/calc":
            continue
        calc["exam_items"] += 1
        calc["entity_in_train"] += (item["category"], item["entity_id"]) in entities
        calc["situation_in_train"] += key(m) in situations
        calc["entity_and_situation_in_train"] += (item["entity_id"], *key(m)) in both

    def fact(entity: Any, qtype: str, question: str, meta: Record) -> tuple[Any, ...]:
        fields = tuple(
            sorted({s.get("field", "?") for s in meta.get("answer_sources", [])})
        )
        return (qtype, entity, fields, tuple(re.findall(r"进阶(\d+)", question)))

    old_train = {
        fact(
            r["metadata"].get("entity_id"),
            r["metadata"]["question_type"],
            r["prompt"][1]["content"],
            r["metadata"],
        )
        for r in qa
        if r["metadata"]["source_class"] == "base"
        and r["metadata"].get("question_type") in ("upgrade", "hp_change")
    }
    old = Counter()
    for item in exam:
        if item["metadata"].get("source_class") == "base" and item.get(
            "question_type"
        ) in ("upgrade", "hp_change"):
            old["exam_items"] += 1
            old["entity_and_situation_in_train"] += (
                fact(
                    item.get("entity_id"),
                    item["question_type"],
                    item["question"],
                    item["metadata"],
                )
                in old_train
            )
    apps = [i for i in exam if i.get("question_type") == "application"]
    from datagen.knowledge.merged_v3.exam import skeleton

    app_skeletons = {
        skeleton(r["prompt"][1]["content"])
        for r in qa
        if r["metadata"].get("question_type") in ("application", "common_rule")
    }
    return {
        "engine_calc": dict(calc),
        "old_upgrade_hp_diff": dict(old),
        "bespoke_applications": {
            "exam_items": len(apps),
            "entity_and_situation_in_train": 0,
            "same_template_different_values": sum(
                skeleton(i["question"]) in app_skeletons for i in apps
            ),
        },
    }


# ---------------------------------------------------------------- 联机专属与往返失真排除

# state_to_dict→state_from_dict 往返后行为与原生 v0.111.0 不同的牌（版本关键词、战斗计数或配置丢失）。
# 组合题、引擎计算题由往返夹具生成，凡以这些牌为成员的条目一律去掉；能量费用类计算不受影响，保留。
ROUNDTRIP_COMBO = frozenset(
    {
        "EIDOLON",
        "SHATTER",
        "SYNCHRONIZE",
        "TIMES_UP",
        "MIRAGE",
        "MURDER",
        "MAD_SCIENCE",
        "OUTBREAK",
    }
)
ROUNDTRIP_CALC = frozenset({"MURDER", "MAD_SCIENCE"})
# 与普通词语或其他实体名重叠的两字名称：只在名单／选项语境中匹配。
AMBIGUOUS_MP_NAMES = frozenset(
    {
        "鬼祟",
        "休眠",
        "拦截",
        "击倒",
        "指导",
        "集结",
        "调制",
        "托举",
        "拟态",
        "夹击",
        "消影",
        "炽焰",
        "抱团",
        "引火",
        "午夜",
        "筹划",
        "魔球",
        "掩护",
        "肉盾",
    }
)


@cache
def mp_names() -> dict[str, str]:
    from datagen.knowledge.multiplayer_only import (
        MULTIPLAYER_CARDS,
        MULTIPLAYER_POWERS,
        MULTIPLAYER_RELICS,
    )

    out = {gamedb("cards")[c]["name"]["zhs"]: c for c in MULTIPLAYER_CARDS}
    out.update({gamedb("relics")[c]["name"]["zhs"]: c for c in MULTIPLAYER_RELICS})
    powers = gamedb("powers")
    out.update(
        {
            powers[c]["name"]["zhs"]: c
            for c in MULTIPLAYER_POWERS
            if not powers[c]["name"]["zhs"].isascii()
        }
    )
    return out


@cache
def _mp_pattern() -> re.Pattern[str]:
    strict = sorted(
        (n for n in mp_names() if n not in AMBIGUOUS_MP_NAMES), key=len, reverse=True
    )
    ambiguous = sorted(
        (n for n in mp_names() if n in AMBIGUOUS_MP_NAMES), key=len, reverse=True
    )
    lead, tail = (
        r"(?:(?<=考虑)|(?<=、)|(?<=\")|(?<=“)|(?<=：)|^)",
        r"(?=、|。|\"|”|（|\(|$|\n)",
    )
    parts = [re.escape(n) for n in strict] + [
        lead + re.escape(n) + tail for n in ambiguous
    ]
    return re.compile("|".join(parts), re.MULTILINE)


def _ids(row: Record) -> set[str]:
    meta = row.get("metadata", {})
    ids = {
        meta.get("entity_id"),
        row.get("entity_id"),
        meta.get("pair_entity_id"),
        meta.get("primary_card_id"),
    }
    ids |= set(meta.get("card_ids") or []) | set(meta.get("relic_ids") or [])
    ids |= {str(c).split("+")[0] for c in meta.get("hand_card_ids") or []}
    return {str(i) for i in ids if i}


def _text(row: Record) -> str:
    if "prompt" in row:
        return row["prompt"][1]["content"] + "\n" + row["completion"][0]["content"]
    if "text" in row:
        return str(row.get("text", ""))
    return (
        row["question"]
        + "\n"
        + json.dumps(row.get("choices"), ensure_ascii=False)
        + "\n"
        + str(row.get("answer"))
    )


def drop_reason(row: Record) -> str | None:
    from datagen.knowledge.multiplayer_only import MULTIPLAYER_ENTITIES

    meta = row.get("metadata", {})
    ids = _ids(row)
    if ids & MULTIPLAYER_ENTITIES or _mp_pattern().search(_text(row)):
        return "multiplayer"
    cls = str(meta.get("source_class", ""))
    if cls.startswith("combo_") and ids & ROUNDTRIP_COMBO:
        return "roundtrip"
    if (
        meta.get("origin") in ("merged_v3/calc", "merged_v4/similar")
        and ids & ROUNDTRIP_CALC
    ):
        return "roundtrip"
    return None


# ---------------------------------------------------------------- 题库修补

MONSTER_TYPES = ("首领", "精英敌人", "普通敌人")


def fix_monster_type(item: Record) -> bool:
    """敌人“类型”四选一的干扰项混入了卡牌类型：改为三项敌人类型（顺序按题号固定打乱）。"""
    if (
        item.get("category") != "monsters"
        or not item.get("choices")
        or "类型" not in item["question"]
    ):
        return False
    gold = item["choices"][item["answer"]]
    if gold not in MONSTER_TYPES:
        return False
    opts = list(MONSTER_TYPES)
    _rng("mtype", item["id"]).shuffle(opts)
    item["choices"] = dict(zip("ABC", opts, strict=True))
    item["answer"] = next(k for k, v in item["choices"].items() if v == gold)
    item["metadata"]["monster_type_choices_fixed"] = True
    return True


IDENT_SYSTEM = (
    "回答《杀戮尖塔2》v0.111.0 的闭卷题。"
    '只输出完整 JSON：{"答案":"选项字母"}，不要写解释。'
)


def identifier_exam(excluded: frozenset[str], n: int = 300) -> list[Record]:
    """引擎标识符 → 中文名四选一（题库专用；训练里没有同题）。"""
    rng = random.Random(20261126)
    items = []
    quota = {"cards": 180, "relics": 90, "potions": 30}
    for cat, k in quota.items():
        db = gamedb(cat)
        ents = sorted(e for e in db if e not in excluded)
        names = sorted({db[e]["name"]["zhs"] for e in ents})
        for e in rng.sample(ents, min(k, len(ents))):
            gold = db[e]["name"]["zhs"]
            others = [x for x in names if x != gold]
            opts = [gold, *rng.sample(others, 3)]
            rng.shuffle(opts)
            choices = dict(zip("ABCD", opts, strict=True))
            items.append(
                {
                    "id": f"merged_v4/exam/identifier/{cat}/{e}",
                    "category": cat,
                    "question_type": "identifier",
                    "character": None,
                    "entity_id": e,
                    "question": f"源码中的{KIND_ZH[cat]}标识符 {e} 对应游戏里的哪一个{KIND_ZH[cat]}？",
                    "choices": choices,
                    "answer": next(x for x, v in choices.items() if v == gold),
                    "system_prompt": IDENT_SYSTEM,
                    "metadata": {
                        "game_version": VERSION,
                        "template_split": "exam",
                        "source_class": "base",
                        "origin": "merged_v4/identifier",
                        "exam_skill": "recall",
                        "template_seen": "unseen",
                        "identifier_question": True,
                    },
                }
            )
    return items[:n]


# ---------------------------------------------------------------- 主流程


def build(force: bool = False) -> Record:
    if OUT.exists() and any(OUT.iterdir()):
        if not force:
            raise SystemExit(f"{OUT} 非空；重建请加 --force")
        assert str(OUT).endswith("data/knowledge/v0/merged_v4"), OUT
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    qa_v3 = list(sources.read_jsonl(SRC / "qa.jsonl"))
    entity_docs = list(sources.read_jsonl(SRC / "entity_documents.jsonl"))
    engine_docs = list(sources.read_jsonl(SRC / "engine_documents.jsonl"))
    exam = [revise_exam(i) for i in sources.read_jsonl(SRC_EXAM / "exam.jsonl")]
    monster_type_fixed = sum(fix_monster_type(i) for i in exam)
    base_v3 = [r for r in qa_v3 if r["metadata"]["source_class"] == "base"]

    added = {
        "keywords": keyword_rows(base_v3),
        "name_zh_en": name_rows(base_v3),
        "choice": choice_rows(base_v3, exam),
    }
    restored, restored_kinds = restored_zero_rows()
    restored, rewrite_report = cleanup.rewrite_skeletons(restored, cap=False)
    added["restored_zero"] = restored

    excluded = frozenset(cleanup.EXCLUDED_ONLY)
    from datagen.knowledge import keyword_consequences as kc

    kc_facts = kc.facts(excluded)
    kc_train, kc_exam = kc.split(kc_facts)
    added["keyword_consequence"] = [r for f in kc_train for r in kc.train_rows(f)]
    sim_train, sim_exam, n_pairs = similar_rows(excluded)
    added["similar_pair"] = sim_train
    from datagen.knowledge import (
        english_qa,
        mechanism_inverse,
        structure_calc,
        turn_end_order,
    )
    from datagen.knowledge.multiplayer_only import MULTIPLAYER_ENTITIES

    sc_rows, sc_verify = structure_calc.rows()
    added["structure_calc"] = sc_rows
    teo_good, teo_bad = turn_end_order.facts()
    teo_train, teo_exam = turn_end_order.split(teo_good)
    added["turn_end_order"] = turn_end_order.train_rows(teo_train)
    _, _, exam_pairs0 = _exam_choice_index(exam)
    added["mechanism_inverse"] = mechanism_inverse.inverse_rows(
        qa_v3, exam_pairs0, normalized
    )
    ident_exam = identifier_exam(excluded | MULTIPLAYER_ENTITIES)
    en_name_given = 0
    for item in exam:
        if item.get("question_type") == "identity" and re.search(
            r"[A-Za-z]", item["question"]
        ):
            item["metadata"]["en_name_given"] = True
            en_name_given += 1
    new_exam = (
        [kc.exam_item(f) for f in kc_exam]
        + sim_exam
        + turn_end_order.exam_items(teo_exam)
        + ident_exam
    )
    for item in new_exam:
        if item.get("system_prompt") is None:
            item["system_prompt"] = None
            del item["system_prompt"]
    # 题库：旧差值题的“实体＋局面”在训练里以别的问法出现过，单独标注。
    seen_situation = 0
    for item in exam:
        if item["metadata"].get("source_class") == "base" and item.get(
            "question_type"
        ) in ("upgrade", "hp_change"):
            item["metadata"]["situation_in_train"] = True
            seen_situation += 1

    exam_questions = {normalized(i["question"]) for i in exam}
    _, _, exam_pairs = _exam_choice_index(exam)
    leak_drop = Counter()
    final_added: dict[str, list[Record]] = {}
    for key, rows in added.items():
        kept = []
        for row in rows:
            user = row["prompt"][1]["content"]
            if row["metadata"].get("choices"):
                q = json.loads(user)["question"]
                if (
                    normalized(q),
                    frozenset(row["metadata"]["choices"].values()),
                ) in exam_pairs or normalized(q) in exam_questions:
                    leak_drop[key] += 1
                    continue
            elif normalized(user) in exam_questions:
                leak_drop[key] += 1
                continue
            kept.append(row)
        final_added[key] = kept
    english = english_qa.english_rows(qa_v3)
    final_added["english"] = english
    qa = qa_v3 + [r for rows in final_added.values() for r in rows]
    exam = exam + new_exam
    # 联机专属与往返失真条目整体去掉（训练、实体源码、题库、中途集同步）。
    drop_counts: Counter[tuple[str, str, str]] = Counter()

    def keep(rows: list[Record], where: str) -> list[Record]:
        out = []
        for r in rows:
            why = drop_reason(r)
            if why:
                drop_counts[
                    (where, why, str(r.get("metadata", {}).get("source_class", "")))
                ] += 1
            else:
                out.append(r)
        return out

    qa = keep(qa, "qa")
    kept_ids = {r["id"] for r in qa}
    paired_drop = [
        r
        for r in qa
        if r["metadata"].get("source_class") == "english"
        and r["metadata"]["zh_pair_id"] not in kept_ids
    ]
    if paired_drop:
        drop_counts[("qa", "multiplayer", "english")] += len(paired_drop)
        gone = {r["id"] for r in paired_drop}
        qa = [r for r in qa if r["id"] not in gone]
        final_added["english"] = [
            r for r in final_added["english"] if r["id"] not in gone
        ]
    entity_docs = keep(entity_docs, "entity_documents")
    exam = keep(exam, "exam")
    new_exam = [i for i in new_exam if not drop_reason(i)]
    for key in list(final_added):
        final_added[key] = [r for r in final_added[key] if not drop_reason(r)]
    en_exam = english_qa.exam_en(excluded | MULTIPLAYER_ENTITIES)
    write_jsonl(OUT / "exam_en.jsonl", en_exam)
    holdout = holdout_cards(excluded)
    holdout_set = set(holdout)
    (OUT / "holdout_cards.json").write_text(
        json.dumps(
            {
                "seed": HOLDOUT_SEED,
                "share": HOLDOUT_SHARE,
                "strata": "角色×类型×稀有度",
                "cards": [
                    {"id": c, "name": gamedb("cards")[c]["name"]["zhs"]}
                    for c in holdout
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    holdout_exam = 0
    for item in exam:
        if involves(item, holdout_set) and (
            is_application(item)
            or item["metadata"]
            .get("exam_skill", "")
            .startswith(("calc", "combo", "consequence"))
        ):
            item["metadata"]["holdout_card"] = True
            holdout_exam += 1
    seen: set[tuple[str, str]] = set()
    deduped = []
    for row in qa:
        k = (row["prompt"][1]["content"], row["completion"][0]["content"])
        if k in seen:
            continue
        seen.add(k)
        deduped.append(row)
    dup_removed = len(qa) - len(deduped)
    qa = deduped
    ids = Counter(r["id"] for r in qa)
    if any(v > 1 for v in ids.values()):
        raise ValueError("训练样本 id 重复")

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
            "stage": "merged_v4/all_full",
            "trainer_ready": True,
        }
        for variant, files in DOC_VARIANTS.items()
    }
    (OUT / "config_manifests.json").write_text(
        json.dumps(manifests, ensure_ascii=False, indent=2) + "\n"
    )
    (OUT / "mixtures").mkdir()
    mixture_stats = {}
    for name in MIXTURES:
        for variant in DOC_VARIANTS:
            m = mixture(name, variant, rows_by_file, tokens)
            (OUT / "mixtures" / f"{m['name']}.json").write_text(
                json.dumps(m, ensure_ascii=False) + "\n"
            )
            mixture_stats[m["name"]] = {k: v for k, v in m.items() if k != "ids"}
            filtered_rows = {
                f: [
                    r
                    for r in rows
                    if not (is_application(r) and involves(r, holdout_set))
                ]
                for f, rows in rows_by_file.items()
            }
            h = mixture(name, variant, filtered_rows, tokens)
            h["name"] = f"{m['name']}_holdout_cards"
            h["holdout_cards_file"] = "holdout_cards.json"
            h["removed_rows"] = m["stats"]["rows"] - h["stats"]["rows"]
            (OUT / "mixtures" / f"{h['name']}.json").write_text(
                json.dumps(h, ensure_ascii=False) + "\n"
            )
            mixture_stats[h["name"]] = {k: v for k, v in h.items() if k != "ids"}
    a_mix = mixture("base_only", "qa_entity_code", rows_by_file, tokens)
    a_mix["name"] = "base_only_en_ab_A"
    b_mix = json.loads(json.dumps(a_mix))
    b_mix["name"] = "base_only_en_ab_B"
    en_ids = [r["id"] for r in qa if r["metadata"]["source_class"] == "english"]
    b_mix["ids"]["qa.jsonl"]["english"] = en_ids
    b_mix["class_weights"]["english"] = 1.0
    en_tokens = sum(tokens[i] for i in en_ids)
    b_mix["stats"]["rows"] += len(en_ids)
    b_mix["stats"]["tokens"] += en_tokens
    b_mix["stats"]["weighted_rows"] = round(
        b_mix["stats"]["weighted_rows"] + len(en_ids), 1
    )
    b_mix["stats"]["weighted_tokens"] += en_tokens
    b_mix["stats"]["by_class"]["english"] = {
        "rows": len(en_ids),
        "tokens": en_tokens,
        "weight": 1.0,
        "weighted_tokens": en_tokens,
    }
    for m in (a_mix, b_mix):
        m["comparison"] = (
            "中英文对照：A＝第一批中文（base_only×qa_entity_code），B＝A＋纯英文问答"
        )
        (OUT / "mixtures" / f"{m['name']}.json").write_text(
            json.dumps(m, ensure_ascii=False) + "\n"
        )
        mixture_stats[m["name"]] = {k: v for k, v in m.items() if k != "ids"}
    exam_sha = write_jsonl(OUT / "exam.jsonl", exam)
    lookup = {str(i["id"]): i for i in exam}
    mid = [
        lookup[str(i["id"])]
        for i in sources.read_jsonl(SRC_EXAM / "mid_exam.jsonl")
        if str(i["id"]) in lookup
    ]
    mid_dropped = 3000 - len(mid)
    extra_mid = random.Random(20261123).sample(new_exam, min(len(new_exam), 120))
    mid += sorted(extra_mid, key=lambda i: str(i["id"]))
    mid_sha = write_jsonl(OUT / "mid_exam.jsonl", mid)
    manifest = json.loads((SRC_EXAM / "mid_exam_manifest.json").read_text())
    manifest.update(mid_sha256=mid_sha, exam_sha256=exam_sha, revision="merged_v4")
    (OUT / "mid_exam_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )

    stats = {
        key: {
            "rows": len(rows),
            "tokens": sum(tokens[r["id"]] for r in rows if r["id"] in tokens),
        }
        for key, rows in final_added.items()
    }
    report: Record = {
        "added": stats,
        "restored_zero_kinds": dict(restored_kinds),
        "restored_rewrite": rewrite_report,
        "dropped_as_exam_overlap": dict(leak_drop),
        "duplicates_removed": dup_removed,
        "qa_by_class": dict(Counter(r["metadata"]["source_class"] for r in qa)),
        "qa_rows": len(qa),
        "qa_canonical_sha256": qa_sha,
        "exam": {
            "items": len(exam),
            "upgrade_effect_reworded": sum(
                1 for i in exam if i.get("question_type") == "upgrade_effect"
            ),
            "text_instruction_revised": sum(
                1
                for i in exam
                if TEXT_INSTRUCTION_NEW in (i.get("system_prompt") or "")
            ),
            "sha256": exam_sha,
            "mid_sha256": mid_sha,
        },
        "manifests": manifests,
        "mixtures": mixture_stats,
    }
    report["selfcheck"] = selfcheck(qa, exam, final_added)
    report["keyword_consequence"] = {
        "facts": len(kc_facts),
        "engine_mismatch_dropped": [
            {k: f[k] for k in ("card", "upgraded", "scenario", "value")}
            for f in kc_facts
            if f["mismatch"]
        ],
        "train_facts": len(kc_train),
        "exam_items": len(kc_exam),
        "scenarios": dict(
            Counter(f["scenario"] for f in kc_facts if not f["mismatch"])
        ),
    }
    report["similar_pairs"] = {
        "pairs": n_pairs,
        "train_rows": len(sim_train),
        "exam_items": len(sim_exam),
    }
    report["holdout"] = {
        "cards": len(holdout),
        "exam_items_tagged": holdout_exam,
        "removed_rows_by_mixture": {
            k: v.get("removed_rows")
            for k, v in mixture_stats.items()
            if k.endswith("_holdout_cards")
        },
    }
    report["situation_in_train_exam"] = seen_situation
    report["overlap"] = overlap_stats(qa, exam)
    report["mid_size"] = len(mid)
    report["mid_dropped_multiplayer"] = mid_dropped
    report["drops"] = [
        {"where": w, "reason": r, "class": c, "count": n}
        for (w, r, c), n in sorted(drop_counts.items())
    ]
    report["structure_calc"] = {
        "rows": len(final_added["structure_calc"]),
        "rules_verified": sc_verify,
        "kinds": dict(
            Counter(r["metadata"]["kind"] for r in final_added["structure_calc"])
        ),
    }
    report["turn_end_order"] = {
        "facts": len(teo_good),
        "engine_mismatch": teo_bad,
        "train_facts": len(teo_train),
        "exam_items": len(
            [i for i in exam if i.get("question_type") == "turn_end_order"]
        ),
    }
    report["mechanism_inverse"] = dict(
        Counter(
            r["metadata"]["question_type"] for r in final_added["mechanism_inverse"]
        )
    )
    report["monster_type_fixed"] = monster_type_fixed
    report["identifier_exam"] = len(
        [i for i in exam if i.get("question_type") == "identifier"]
    )
    report["en_name_given_identity"] = en_name_given
    report["exam_en"] = {
        "items": len(en_exam),
        "by_type": dict(Counter(i["question_type"] for i in en_exam)),
    }
    en_train_q = {
        normalized(r["prompt"][1]["content"].split("\n")[0])
        for r in final_added["english"]
    }
    report["exam_en"]["verbatim_with_train"] = sum(
        1 for i in en_exam if normalized(i["question"]) in en_train_q
    )
    skel = cleanup.skeleton_stats(qa, top=5)
    report["skeleton_top_share"] = {g: v["top"][0]["share"] for g, v in skel.items()}
    (OUT / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    write_docs(report)
    return report


def selfcheck(
    qa: list[Record], exam: list[Record], added: dict[str, list[Record]]
) -> Record:
    exam_q = {normalized(i["question"]) for i in exam}
    _, _, pairs = _exam_choice_index(exam)
    verbatim = 0
    choice_overlap = 0
    for row in qa:
        user = row["prompt"][1]["content"]
        if user.startswith("{") and '"choices"' in user:
            obj = json.loads(user)
            if (
                normalized(obj["question"]),
                frozenset(obj["choices"].values()),
            ) in pairs:
                choice_overlap += 1
            if normalized(obj["question"]) in exam_q:
                verbatim += 1
        elif normalized(user) in exam_q:
            verbatim += 1
    rng = random.Random(20261120)
    samples = {
        k: [
            (r["prompt"][1]["content"], r["completion"][0]["content"])
            for r in rng.sample(v, min(20, len(v)))
        ]
        for k, v in added.items()
    }
    return {
        "train_exam_verbatim": verbatim,
        "choice_question_options_overlap": choice_overlap,
        "samples": samples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.knowledge.merged_v4")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    report = build(force=args.force)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "added",
                    "restored_zero_kinds",
                    "dropped_as_exam_overlap",
                    "duplicates_removed",
                    "qa_rows",
                    "exam",
                )
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    print(
        json.dumps(
            {k: v for k, v in report["selfcheck"].items() if k != "samples"},
            ensure_ascii=False,
        )
    )
    return 0


# ---------------------------------------------------------------- 文档

ATTRIBUTION = {
    "mechanism": (
        "机制讲解40道错题：39道是“给出结果，选出能产生它的前提或场景”的反推型四选一（如“爆炸后剩2层荆棘，结算前有几层”“哪种牌堆分布会要求选牌”），"
        "1道是正向描述题；40道对应的断言在训练里都有5条问答，但全部是正向问法（给条件问结果）。金标抽查10道未见问题，截断0道，格式错1道（答“2”而非字母）。"
        "结论：主要原因是训练问答与考题方向不对应，且考题需要一步反推；不是训练量不够（每条断言5问，正向事实已基本记住）。"
        "建议：每条断言补1—2条反推问答（给结果问前提，答案用一句话写出推理），并加入与考题同形式、选项重采样的四选一训练题；先在机制子集上做小样验证再全量。"
    ),
    "structure": (
        "结构知识计算30道错题：21道规则和相近数例训练里都有，但考题换了数值或多一步组合后算错（如玻璃球3集中激发、无实体四段攻击、重放附魔次数）；"
        "4道原值就在训练问答里，换问法后答错或与相邻事实混淆（如进阶1精英房“8个”答成差值“3”、墨影小刀伤害）；"
        "5道需要组合推理而训练没有同类例题（有序配对数、商店移除累计价格、克隆翻倍等）。未发现金标问题。"
        "另外，结构问答的计算类答案多为裸数字，没有像第一批计算题那样先写算式。"
        "建议：把结构计算问答改成“算式＋结论”，每条规则补3—5组不同参数的计算例（数值覆盖题库所用范围但不与题库相同），并为累计价格、组合计数这类规则补专门例题。"
    ),
}


FIXTURE_AUDIT = {
    "classification": [
        (
            "EIDOLON×4、SHATTER×4、TIMES_UP×2",
            "夹具问题",
            (
                "夹具经 state_to_dict→state_from_dict 重建状态，v0.111.0 挂在牌实例上的关键词（幻景、打碎获得消耗，大限已至失去消耗）在往返中丢失，"
                "重建后按 v0.107.1 静态表结算；夹具声明的版本本身是 v0.111.0。改为原生建局后：幻景、打碎进消耗牌堆，大限已至进弃牌堆，与真实游戏一致，已补回出题。"
            ),
        ),
        (
            "RESONANCE",
            "夹具问题",
            "共鸣需要2颗星星，夹具没给星星；补星星后可以打出，已补回。",
        ),
        (
            "DEFEND_SILENT",
            "夹具问题",
            "“开局是否必在手”的牌组用静默猎手的防御当填充牌，与目标同名；改用不同名填充牌后为“否”，已补回。",
        ),
        (
            "BOLAS（升级后）",
            "牌自身效果",
            "流星锤没有消耗，打出后进弃牌堆；其效果在下个回合开始时把它从弃牌堆返回手牌。照实出题，答案写明“下回合开始时回到手牌”。",
        ),
        (
            "BLAZE、CONSTELLATION",
            "联机专属",
            "效果以另一名玩家为目标，单人游戏遇不到；按联机专属名单整批排除，不出题。",
        ),
    ],
    "simulator_defects": "未发现模拟器 v0.111.0 实现与真实游戏不一致的牌：三张牌的上游 v0.111.0 分支（sts2-content/src/cards/v0111.rs 的关键词改动）均正确，问题在 Python 绑定的状态往返不携带牌实例关键词（sts2-wire 的 combat emit 不输出 exhaust，parse 不按版本重建 keyword_override）。",
    "roundtrip_cards": "全卡牌×升级比对原生建局与往返重建后的单次打出（伤害、格挡、能量、去向）：17个版本不同——EIDOLON、SHATTER、LEGION_OF_BONE、SYNCHRONIZE、TIMES_UP 各2、MIRAGE（升级后）关键词丢失；MURDER 的本场抽牌计数归零（2）；MAD_SCIENCE 的配置丢失（2）；OUTBREAK 去向不同（2）；TRASH_TO_TREASURE（升级后）多出固有。",
    "keyword_drift": "全量关键词审计（全部卡牌×升级前后×打出／留手／能否打出／开局在手，原生建局）：除联机牌外只有两类不一致——CLASH、GRAND_FINALE、HIGH_FIVE 有打出条件（非关键词），不出“能否打出”；DISINTEGRATION、MIND_ROT、SLOTH、WASTE_AWAY 引擎不可打出但数据库关键词未标不能打出（费用为-1的状态牌），疑为数据库关键词缺项，未出题。PARTICLE_WALL、SHINING_STRIKE 的去向由自身效果决定，照实出题。",
}


def write_docs(report: Record) -> None:
    a = report["added"]
    names = {
        "keywords": "关键词问答（含“无”）",
        "name_zh_en": "名称中→英",
        "choice": "选择题（属性、反查、费用规则）",
        "restored_zero": "恢复答案为0的问答",
        "keyword_consequence": "关键词后果题（引擎）",
        "similar_pair": "相近牌辨析（引擎）",
        "structure_calc": "结构计算（算式＋结论）",
        "turn_end_order": "回合结束结算顺序（引擎，机制类）",
        "mechanism_inverse": "机制反推问答与四选一",
        "english": "纯英文问答（对照实验，不进默认清单）",
    }
    rows = "\n".join(
        f"| {names[k]} | {v['rows']} | {v['tokens'] / 10000:.1f}万 |"
        for k, v in a.items()
    )
    mixes = "\n".join(
        f"| {k} | {v['stats']['rows']} | {v['stats']['tokens'] / 10000:.1f}万 | {v['stats']['weighted_tokens'] / 10000:.1f}万 |"
        for k, v in report["mixtures"].items()
        if k.endswith(("qa_entity_code", "qa_entity_code_holdout_cards"))
        or "en_ab" in k
    )
    rz, kc, sp, ho, ov = (
        report["restored_zero_kinds"],
        report["keyword_consequence"],
        report["similar_pairs"],
        report["holdout"],
        report["overlap"],
    )
    sc, teo, mi, en = (
        report["structure_calc"],
        report["turn_end_order"],
        report["mechanism_inverse"],
        report["exam_en"],
    )
    drops: dict[tuple[str, str], int] = {}
    for d in report["drops"]:
        drops[(d["where"], d["reason"])] = (
            drops.get((d["where"], d["reason"]), 0) + d["count"]
        )
    drop_text = "；".join(
        f"{w}·{'联机专属' if r == 'multiplayer' else '往返失真'} {n}"
        for (w, r), n in sorted(drops.items())
    )
    overlap_text = (
        f"新引擎计算题 {ov['engine_calc']['exam_items']} 道：实体全部在训练出现过，局面（升级与否×力量／虚弱／易伤／敏捷／脆弱／层数／能量组合）在训练中都没出现过，实体＋局面重合 {ov['engine_calc']['entity_and_situation_in_train']}。"
        f"旧升级差／生命差题 {ov['old_upgrade_hp_diff']['exam_items']} 道中 {ov['old_upgrade_hp_diff']['entity_and_situation_in_train']} 道的“实体＋局面”在训练里以别的问法出现过（全部已标 `situation_in_train`）。"
        f"full_v2 手工应用题 {ov['bespoke_applications']['exam_items']} 道：实体＋局面重合 0，其中{ov['bespoke_applications']['same_template_different_values']}道与训练同模板、仅数值不同。"
    )
    audit = "\n".join(f"- {k}：{c}。{t}" for k, c, t in FIXTURE_AUDIT["classification"])
    card = f"""# 知识数据 merged_v4 数据卡

在 merged_v3 训练集基础上补齐第二轮训练暴露的训练—题库不对口，加入引擎实证的关键词后果、相近牌辨析、回合结束结算顺序、机制反推与结构计算（算式＋结论），排除联机专属内容与往返夹具失真的条目，并做两层留出与中英文对照清单；题库以 merged_v3_1 为底。merged_v3、merged_v3_1 未改动。重建：`uv run python -m datagen.knowledge.merged_v4 --force`。

## 训练集新增

| 项 | 条数 | token |
| --- | ---: | ---: |
{rows}

- 关键词问答：每个“牌×升级状态”关键词事实补3种新问法（多数答“无”），约三成短格式；原“它没有关键词。”保留。
- 名称：每个实体3种“中文名问英文名”，英文取游戏自带英文；英→中原问答保留。
- 选择题（只为适应题型，从紧）：每个实体每种属性一道、反查每实体一道、X费与不能打出的牌补费用规则；形式与题库一致，干扰项按同类取值重采样，与题库同实体同类题的选项排列不同。敌人“类型”为三选一（首领／精英敌人／普通敌人）。
- 恢复答案为0：升级差／生命差为0 {rz.get("升级差／生命差为0", 0)}、星星费用0 {rz.get("星星费用0", 0)}、敌人初始格挡0 {rz.get("敌人初始格挡0", 0)}（排除事件专属实体与联机专属实体后）。题库这三类恒0题不收回（送分题）。
- 关键词后果题：消耗、虚无、保留、固有、不能打出，用具体牌与具体局面出题，另抽无关键词的牌作对照；夹具原生建局（不经状态往返），答案由引擎执行。共 {kc["facts"]} 个事实，训练 {kc["train_facts"]} 个×3问法，题库 {kc["exam_items"]} 道；同一张牌在训练里见过别的局面。由牌自身效果决定去向的（流星锤下回合开始时回到手牌、闪耀打击放到抽牌堆顶、粒子墙返回手牌）照实出题并写明机制。
- 相近牌辨析：描述相近的攻击牌 {sp["pairs"]} 对（现有训练81对被同一问答同时提到，但没有同局面对比），每对2条训练题，题库 {sp["exam_items"]} 道。
- 结构计算：{len(sc["rules_verified"])} 条可计算规则（易伤／虚弱／脆弱、力量／敏捷、中毒、各充能球、无实体、缓冲、恶魔形态、仪式、再生、残影、进阶2先古治疗、进阶6删牌价格、伤害与格挡结算顺序、洗牌、手牌溢出、各附魔、首领有序配对、弱小／强大场数）每条3—5组参数，另含删牌累计价格、克隆翻倍、有序配对专门例题，共 {sc["rows"]} 条；答案先写算式再给结论。每条公式先用题库同记录的金标复算一致才生成，训练参数避开题库参数。
- 回合结束结算顺序（机制类）：闪电球／冰霜球的回合结束被动先于手牌灼伤伤害与玩家灾厄结算；闪电球被动打死最后一个敌人时玩家获胜，冰霜球先给的格挡能吸收灼伤伤害。{teo["facts"]} 个局面全部由引擎实际结束回合得到，与按顺序推算的结果一致；训练 {teo["train_facts"]} 个×2问法，题库 {teo["exam_items"]} 道（三选一，局面不在训练里）。
- 机制反推：每条断言1条反推问答（给结论问情境），{mi.get("mechanism_inverse_choice", 0)} 条断言另有同形式四选一（干扰项取同一实体其他断言的情境）；答案复用已实证的正向问答。
- 纯英文问答 {a["english"]["rows"]} 条：与第一批中文问答一一对应（卡牌、遗物、药水、敌人数值），名称、效果、关键词取游戏自带英文，数值与中文同源；手写应用题、隐藏机制、单点题、目标选择无官方英文来源，不生成。只进对照清单 `base_only_en_ab_B`。

训练问答共 {report["qa_rows"]} 条；各类别：{json.dumps(report["qa_by_class"], ensure_ascii=False)}。各类问法骨架最高占比：{json.dumps(report["skeleton_top_share"], ensure_ascii=False)}。

## 排除

- 联机专属：名单在 `datagen/knowledge/multiplayer_only.py`（单点维护），卡牌37张取上游 `spec_index.rs::is_multiplayer_only`（对应 C# `CardMultiplayerConstraint.MultiplayerOnly`），遗物巨大卷轴（单人涅奥选项移除），能力状态为只由联机牌施加的18个。以这些实体为主体或作为选项／干扰项／组合成员的条目全部去掉；公共引擎代码文档不动。待确认：能力“领导力”（LEADERSHIP）来源不明，暂未排除。模拟器单人局抽样300局（5角色）未在战斗奖励、商店、事件、卡牌获得与牌组变化中见到联机牌。
- 往返失真：{FIXTURE_AUDIT["roundtrip_cards"]}组合题以这些牌为成员、引擎伤害计算题含谋杀／疯狂科学的条目全部去掉。
- 各处去掉条数：{drop_text}。

## 留出

- 局面层留出（默认生效）：所有可执行的牌都生成应用题，题库用的“牌×局面”组合不出现在训练里。{overlap_text}
- 留出牌实验：按（角色，类型，稀有度）分层、种子 20261122 抽 {ho["cards"]} 张牌（约5%），名单在 `holdout_cards.json`。`mixtures/` 每份清单另有 `*_holdout_cards` 版本，只去掉这批牌的应用题／计算题／后果题／相近牌题／组合题（描述、属性问答与实体源码保留）。题库这批牌的应用类题打 `holdout_card=true`，共 {ho["exam_items_tagged"]} 道。正式训练用不带过滤的清单。

## 中英文对照

- `mixtures/base_only_en_ab_A.json`：第一批中文（与 base_only__qa_entity_code 相同）；`base_only_en_ab_B.json`：A＋纯英文问答。英文问答 `source_class=english`，不在其他任何清单里。
- `exam_en.jsonl`：英文小题库 {en["items"]} 题（{json.dumps(en["by_type"], ensure_ascii=False)}），作答 JSON 字段为 `answer`（评分器按 `metadata.language=en` 识别），问法与英文训练问答逐字重复 {en["verbatim_with_train"]}。

## 题库修订

- 升级效果题题面“原本和升级后”改为“升级前和升级后”；宽松评分把“原本／升级前”视为同义，并忽略空白、加粗、标点。文字题作答指令改为“答案只写题目所问的内容”。
- 敌人“类型”{report["monster_type_fixed"]} 道：干扰项原混入卡牌类型，改为首领／精英敌人／普通敌人三选一。
- 英文标识符题：原题库给出英文名问中文名的身份题 {report["en_name_given_identity"]} 道，已标 `en_name_given`；新增源码标识符→中文名四选一 {report["identifier_exam"]} 道（`identifier_question=true`），训练里没有同题。
- 新增关键词后果题、相近牌辨析、结算顺序题与标识符题；全库 {report["exam"]["items"]} 题。中途集为 merged_v3_1 的3000题去掉联机专属 {report["mid_dropped_multiplayer"]} 道，再加新增题中固定抽取的120题，共 {report["mid_size"]} 题。

## 混合配置（含实体源码的清单与中英对照）

| 配置 | 条数 | token | 加权token |
| --- | ---: | ---: | ---: |
{mixes}

## 自检

- 训练问答与题库题面逐字重复（去格式指令后）：{report["selfcheck"]["train_exam_verbatim"]}；训练选择题与题库“题面＋选项集合”重复：{report["selfcheck"]["choice_question_options_overlap"]}；新增条目与已有问答完全重复去掉 {report["duplicates_removed"]} 条（均为新增条目）。
- 每项随机抽20条原文已通读（`build_report.json` 的 `selfcheck.samples`）。

## 关键词后果题夹具核查

{audit}
- 模拟器：{FIXTURE_AUDIT["simulator_defects"]}
- {FIXTURE_AUDIT["keyword_drift"]}

## 归因（第二轮错题）

- 机制讲解：{ATTRIBUTION["mechanism"]}
- 结构计算：{ATTRIBUTION["structure"]}
"""
    (OUT / "DATA_CARD.md").write_text(card)
    samples = report["selfcheck"]["samples"]
    lines = [
        "# 知识数据 merged_v4",
        "",
        "按第二轮训练结果补齐训练—题库不对口，加入引擎实证的关键词后果、相近牌辨析、回合结束结算顺序、机制反推与结构计算（算式＋结论），排除联机专属与往返夹具失真条目，并做两层留出与中英文对照清单。数据在 `data/knowledge/v0/merged_v4/`（不入 Git），重建 `uv run python -m datagen.knowledge.merged_v4 --force`；详见其 `DATA_CARD.md`。",
        "",
        "## 新增",
        "",
        "| 项 | 条数 | token |",
        "| --- | ---: | ---: |",
        rows,
        "",
        f"训练问答共 {report['qa_rows']} 条，题库 {report['exam']['items']} 题，中途集 {report['mid_size']} 题，英文题库 {en['items']} 题。训练与题库逐字重复 0，选择题“题面＋选项集合”重复 0。",
        "",
        "## 排除与核查",
        "",
        "- 联机专属名单：`datagen/knowledge/multiplayer_only.py`（卡牌37张依上游 `is_multiplayer_only`，另有巨大卷轴与18个联机能力）；单人局抽样300局未见联机牌。",
        f"- 去掉条数：{drop_text}。",
        "- 关键词后果题夹具改为原生建局；原15个不一致事实中12个为夹具问题（状态往返丢失 v0.111.0 牌实例关键词、缺星星、填充牌同名），已补回；流星锤为牌自身效果，照实出题；炽焰、群星荟萃为联机牌，排除。未发现模拟器 v0.111.0 实现错误。",
        f"- {FIXTURE_AUDIT['roundtrip_cards']}",
        f"- {FIXTURE_AUDIT['keyword_drift']}",
        "",
        "## 留出与重合",
        "",
        f"- {overlap_text}",
        f"- 留出牌：{ho['cards']} 张，名单 `data/knowledge/v0/merged_v4/holdout_cards.json`；`mixtures/*_holdout_cards.json` 去掉这批牌的应用类训练题，题库 {ho['exam_items_tagged']} 道标 `holdout_card=true`。",
        "- 中英文对照清单：`mixtures/base_only_en_ab_A.json`（第一批中文）与 `base_only_en_ab_B.json`（A＋纯英文问答）；英文小题库 `exam_en.jsonl`。",
        "",
        "## 样例",
        "",
    ]
    for key, label in names.items():
        for q, ans in samples.get(key, [])[:3]:
            lines.append(
                f"- 【{label}】问：{q.replace(chr(10), '⏎')} 答：{ans.replace(chr(10), '⏎')}"
            )
    lines += [
        "",
        "## 归因",
        "",
        f"- 机制讲解：{ATTRIBUTION['mechanism']}",
        f"- 结构计算：{ATTRIBUTION['structure']}",
        "",
    ]
    (ROOT / "log/知识数据_merged_v4.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
