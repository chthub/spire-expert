"""稳健性题库 robust_v1：同一批已核对的事实，换训练与主题库都没出现过的问法与作答形式。

事实来自 merged_v5 主题库（只读）：按类别分层抽样，每道新题记下对应的主题库题 id
（``metadata.fact_ids``），可与主题库同事实配对比较。问法分口语、玩家对话、反向、否定／排除、比较、
填空、带干扰信息的长题面、英文提问中文作答、中文提问英文作答；作答形式见 ``eval.robust_exam``。
模板化题型按结构化字段重写题面；首领、机制、结构、公告等自由题面由 ``robust_v1_manual`` 逐题手写。

构建：uv run python -m datagen.knowledge.robust_v1 [--force]
产物：data/knowledge/v0/robust_v1/{exam.jsonl, build_report.json, review_sample.jsonl}
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from datagen.knowledge import robust_v1_text as T
from datagen.knowledge.robust_v1_core import (
    GROUP_CALC,
    GROUP_DESC,
    GROUP_KC,
    GROUP_RECALL,
    GROUP_SIMILAR,
    GROUP_TEO,
    OUT,
    SRC,
    Draft,
    a_bracket,
    a_choice,
    a_fill,
    a_json,
    a_kv,
    a_reason,
    a_short,
    a_unit,
    a_yes_no,
    en_name,
    gamedb,
    num_distractors,
    pick,
    read_jsonl,
    rng_for,
    up_word,
)

Record = dict[str, Any]


# ---------------------------------------------------------------- 模板化单点记忆


ATTR_NATURAL = {
    "所属角色": ("是哪个角色的牌", "属于哪个角色"),
    "类型": ("属于哪一类", "是什么类型"),
    "稀有度": ("是什么稀有度", "稀有度是哪一档"),
    "目标": ("打出时的目标是什么", "作用对象是谁"),
    "费用规则": ("的费用是怎么算的", "在费用上属于哪种"),
}
ATTR_SHORT_HINT = {
    "所属角色": "只说角色名（通用牌就说“所有角色”）。",
    "类型": "只说类型名，比如“技能牌”这种。",
    "稀有度": "只说稀有度那两个字。",
    "目标": "只说目标，比如“自身”这种说法。",
    "费用规则": "只说费用规则。",
}
RE_ATTR = re.compile(
    r"关于(?P<name>.+?)(?P<up>升级后|未升级时)?，它的(?P<attr>.+?)是哪一项？"
)


def attribute_index(exam: list[Record]) -> dict[tuple[str, str], dict[str, str]]:
    """(属性, 是否升级) → {名称: 值}，用于排除式选项。"""
    out: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for r in exam:
        if r["question_type"] != "attribute":
            continue
        m = RE_ATTR.fullmatch(r["question"])
        if m:
            out[(m["attr"], r["category"] + ("+" if m["up"] == "升级后" else ""))][
                m["name"]
            ] = r["choices"][r["answer"]]
    return out


def fam_attribute(items: list[Record], ctx: Record) -> list[Draft]:
    index = ctx["attr_index"]
    domains: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in ctx["exam"]:
        if r["question_type"] == "attribute" and (
            m := RE_ATTR.fullmatch(r["question"])
        ):
            domains[(m["attr"], r["category"])].update(r["choices"].values())
    plans = ["short", "choice5", "exclude", "neg", "dialogue", "en"]
    out: list[Draft] = []
    for i, r in enumerate(items):
        m = RE_ATTR.fullmatch(r["question"])
        if not m:
            continue
        rng = rng_for("attr", r["id"])
        name, attr, up = m["name"], m["attr"], m["up"] == "升级后"
        value = r["choices"][r["answer"]]
        upw = "升级后的" if up else ("未升级的" if m["up"] else "")
        plan = plans[i % len(plans)]
        cat = r["category"]
        if plan == "en" and (
            attr != "所属角色" or not en_name(cat, r.get("entity_id"))
        ):
            plan = "short"
        if plan == "exclude":
            same = index.get((attr, cat + ("+" if up else "")), {})
            basic = {"初始", "基础"}
            others = [
                v
                for v in set(same.values())
                if v != value and not ({v, value} <= basic)
            ]
            holders: list[str] = []
            target = ""
            if others:
                target = rng.choice(sorted(others))
                holders = sorted(
                    n for n, v in same.items() if v == target and n != name
                )
            if len(holders) < 4:
                plan = "short"
            else:
                picks = rng.sample(holders, 4)
                made = a_choice(rng, name, picks, 5)
                assert made
                spec, instr, block, gold = made
                cz = T.CATEGORY_ZH[cat]
                noun = {"所属角色": f"{target}的{cz}", "类型": target, "稀有度": f"{target}稀有度的{cz}",
                        "目标": f"目标是“{target}”的{cz}", "费用规则": f"{target}的{cz}"}[attr]  # fmt: skip
                lead = pick(rng, ("下面这几个{u}{c}里，只有一个不是{noun}，是哪个？",
                                  "排除法：下列{u}{c}中哪一个不属于{noun}？"))  # fmt: skip
                out.append(Draft([r], GROUP_RECALL, "negation", "choice5", lead.format(u=upw, c=cz, noun=noun),
                                 gold, spec, instr, options_block=block, fact_spans=[target]))  # fmt: skip
                continue
        if plan == "choice5":
            extra = sorted(
                domains[(attr, cat)] - set(r["choices"].values()) - {"初始", "基础"}
            )
            pool = [v for v in r["choices"].values() if v != value] + extra
            made = a_choice(rng, value, pool, 5) or a_choice(
                rng, value, pool, 3, none_mode="extra"
            )
            assert made
            spec, instr, block, gold = made
            form = "choice5" if len(spec["labels"]) == 5 else "choice3_none"
            phr = pick(rng, ATTR_NATURAL[attr])
            body = pick(rng, ("{u}{n}{p}？", "问一下，{u}{n}{p}？")).format(
                u=upw, n=name, p=phr
            )
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    form,
                    body,
                    gold,
                    spec,
                    instr,
                    options_block=block,
                )
            )
            continue
        if plan == "neg":
            pool = sorted(
                domains[(attr, cat)] - {"初始", "基础"}
                if value not in ("初始", "基础")
                else domains[(attr, cat)]
            )
            claim = (
                value
                if rng.random() < 0.5
                else rng.choice([v for v in pool if v != value] or [value])
            )
            truth = claim != value  # “不是 claim”成立 ⇔ claim 与实际不同
            stmt = {"所属角色": f"{upw}{name}不是{claim}的牌", "类型": f"{upw}{name}不属于{claim}",
                    "稀有度": f"{upw}{name}的稀有度不是{claim}", "目标": f"{upw}{name}的目标不是“{claim}”",
                    "费用规则": f"{upw}{name}不是{claim}"}[attr]  # fmt: skip
            spec, instr = a_yes_no(rng, ("对", "不对"))
            body = pick(
                rng, ("有人说：“{s}。”这句话对吗？", "{s}——这个说法对不对？")
            ).format(s=stmt)
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "negation",
                    "yes_no_words",
                    body,
                    truth,
                    spec,
                    instr,
                )
            )
            continue
        if plan == "en":
            en = en_name(cat, r.get("entity_id"))
            accepted = [value] + (["无色", "通用"] if value == "所有角色" else [])
            spec, instr = a_short(
                rng, accepted, instr=pick(rng, T.INSTR_ZH_NAME_FROM_EN)
            )
            body = f"In Slay the Spire 2, which character does the card “{en}” belong to? If it is usable by every character, say 所有角色."
            out.append(Draft([r], GROUP_RECALL, "en_q_zh_a", "short_text", body, value, spec, instr,
                             language="en", answer_language="zh"))  # fmt: skip
            continue
        accepted = [value]
        if attr == "类型" and value.endswith("牌"):
            accepted.append(value[:-1])
        if value == "所有角色":
            accepted += ["无色", "通用"]
        spec, instr = a_short(rng, accepted, instr=ATTR_SHORT_HINT[attr])
        if plan == "dialogue":
            body = pick(
                rng,
                (
                    "我刚在奖励里看到{u}{n}，它{p}？",
                    "朋友给我看了张{u}{n}，我想知道它{p}。",
                ),
            ).format(u=upw, n=name, p=pick(rng, ATTR_NATURAL[attr]).removeprefix("的"))
            style = "dialogue"
        else:
            body = pick(rng, ("{u}{n}{p}？", "说说看，{u}{n}{p}？")).format(
                u=upw, n=name, p=pick(rng, ATTR_NATURAL[attr])
            )
            style = "colloquial"
        out.append(
            Draft([r], GROUP_RECALL, style, "short_text", body, value, spec, instr)
        )
    return out


RE_EFFECT = re.compile(
    r"不考虑其他加成，(?P<name>.+?)(?P<up>未升级时|升级后)?的完整效果是什么？"
)


def effect_texts(exam: list[Record]) -> dict[str, list[tuple[str, str, bool]]]:
    """效果文字 → [(类别, 名称, 是否升级)]，用于判断反查是否唯一。"""
    out: dict[str, list[tuple[str, str, bool]]] = defaultdict(list)
    for r in exam:
        if r["question_type"] == "effect" and (m := RE_EFFECT.fullmatch(r["question"])):
            out[r["answer"]].append((r["category"], m["name"], m["up"] == "升级后"))
    for kind in ("cards", "relics", "potions"):
        for rec in gamedb(kind).values():
            desc = rec["desc"]["zhs"]
            texts = (
                [desc["base"], desc.get("upgraded")]
                if isinstance(desc, dict)
                else [desc]
            )
            for t in texts:
                if t:
                    out[t.replace("\n", " ")].append((kind, rec["name"]["zhs"], False))
    return out


def fam_effect(items: list[Record], ctx: Record) -> list[Draft]:
    texts = ctx["effect_texts"]
    pool_by_cat: dict[str, list[str]] = defaultdict(list)
    for r in ctx["exam"]:
        if r["question_type"] == "effect":
            pool_by_cat[r["category"]].append(r["answer"])
    out: list[Draft] = []
    plans = ["fill", "choice5", "reverse", "fill", "choice3_none"]
    for i, r in enumerate(items):
        m = RE_EFFECT.fullmatch(r["question"])
        if not m:
            continue
        rng = rng_for("effect", r["id"])
        name, text = m["name"], r["answer"]
        up = None if m["up"] is None else m["up"] == "升级后"
        upw = up_word(up, rng)
        plan = plans[i % len(plans)]
        numbers = list(re.finditer(r"\d+", text))
        if plan == "fill" and not numbers:
            plan = "choice5"
        if plan == "reverse":
            owners = {(c, n) for c, n, _ in texts.get(text, [])}
            if len(owners) != 1 or len(text) < 8:
                plan = "choice5"
        cat_zh = T.CATEGORY_ZH[r["category"]]
        if plan == "fill":
            hit = rng.choice(numbers)
            masked = text[: hit.start()] + "____" + text[hit.end() :]
            spec, instr = a_fill(rng)
            body = pick(
                rng,
                (
                    "填空：{u}{n}的效果是“{t}”。横线处是几？",
                    "{u}{n}写的是：“{t}”，中间空掉的数字是多少？",
                ),
            ).format(u=upw, n=name, t=masked)
            out.append(Draft([r], GROUP_RECALL, "cloze", "fill_blank", body, int(hit[0]), spec, instr,
                             fact_spans=[masked]))  # fmt: skip
        elif plan == "reverse":
            spec, instr = a_short(rng, [name])
            body = pick(
                rng,
                (
                    "有一张{c}的效果写着：“{t}”。它叫什么？",
                    "反过来问：哪个{c}的效果是“{t}”？",
                ),
            ).format(c=cat_zh, t=text)
            if up:
                body = body.replace("的效果", "升级后的效果", 1)
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "reverse",
                    "short_text",
                    body,
                    name,
                    spec,
                    instr,
                    fact_spans=[text],
                )
            )
        else:
            k, none = (
                (5, "no") if plan == "choice5" else (3, rng.choice(["extra", "answer"]))
            )
            pool = [t for t in pool_by_cat[r["category"]] if t != text]
            made = a_choice(
                rng, text, rng.sample(pool, min(12, len(pool))), k, none_mode=none
            )
            if not made:
                continue
            spec, instr, block, gold = made
            body = pick(
                rng,
                (
                    "下面哪一段是{u}{n}的完整效果？",
                    "{u}{n}到底是什么效果？挑出对的一段。",
                ),
            ).format(u=upw, n=name)
            out.append(Draft([r], GROUP_RECALL, "colloquial", plan, body, gold, spec, instr, options_block=block,
                             fact_spans=list(spec["options"].values())))  # fmt: skip
    return out


RE_IDENTITY = re.compile(
    r"游戏里中文称作(?P<name>.+?)的(?P<cat>卡牌|遗物|敌人|药水)，英文名称是什么？"
)


def fam_identity(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    cat_en = {"卡牌": "card", "遗物": "relic", "敌人": "enemy", "药水": "potion"}
    for i, r in enumerate(items):
        m = RE_IDENTITY.fullmatch(r["question"])
        if not m:
            continue
        rng = rng_for("identity", r["id"])
        zh, en, cat = m["name"], r["answer"], m["cat"]
        if i % 2 == 0:
            spec, instr = a_short(rng, [zh], instr=pick(rng, T.INSTR_ZH_NAME_FROM_EN))
            body = pick(rng, (
                "In the Chinese version of Slay the Spire 2, what is the {c} “{e}” called?",
                "My friend plays in Chinese. What name would they see for the {c} “{e}”?",
            )).format(c=cat_en[cat], e=en)  # fmt: skip
            out.append(Draft([r], GROUP_RECALL, "en_q_zh_a", "short_text", body, zh, spec, instr,
                             language="en", answer_language="zh", fact_spans=[en]))  # fmt: skip
        else:
            spec, instr = a_short(
                rng,
                [en],
                instr="请用英文回答，"
                + pick(rng, ("只写英文名。", "只给出英文名字。")),
            )
            body = pick(
                rng,
                (
                    "{n}这个{c}，英文版里写作什么？",
                    "我想在英文社区搜一下{n}（{c}），它的英文叫法是？",
                ),
            ).format(n=zh, c=cat.removeprefix("卡"))
            out.append(Draft([r], GROUP_RECALL, "zh_q_en_a", "short_text", body, en, spec, instr,
                             answer_language="en"))  # fmt: skip
    return out


RE_KEYWORDS = re.compile(
    r"列出(?P<name>.+?)(?P<up>未升级时|升级后)的全部关键词名称；没有则回答“无”。"
)


def fam_keywords(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    plans = ["probe", "list", "probe", "choice3"]
    for i, r in enumerate(items):
        m = RE_KEYWORDS.fullmatch(r["question"])
        if not m:
            continue
        rng = rng_for("kw", r["id"])
        name, up = m["name"], m["up"] == "升级后"
        upw = up_word(up, rng)
        have = [] if r["answer"] == "无" else r["answer"].split("、")
        plan = plans[i % len(plans)]
        if plan == "probe":
            if have and rng.random() < 0.55:
                kw, truth = rng.choice(have), True
            else:
                kw, truth = rng.choice([k for k in T.KEYWORDS if k not in have]), False
            spec, instr = a_yes_no(rng, ("带", "不带"))
            body = pick(
                rng,
                (
                    "{u}{n}身上带不带“{k}”这个关键词？",
                    "我记不清了：{u}{n}有没有“{k}”？",
                ),
            ).format(u=upw, n=name, k=kw)
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "yes_no_words",
                    body,
                    truth,
                    spec,
                    instr,
                )
            )
        elif plan == "list":
            spec: Record = {"kind": "set", "wrapper": "plain", "universe": list(T.KEYWORDS), "empty_words": ["没有"],
                            "order": have}  # fmt: skip
            instr = "关键词之间用顿号隔开；如果一个关键词都没有，就写“没有”。"
            body = pick(
                rng, ("{u}{n}的牌面上有哪些关键词？", "数一数{u}{n}带了哪些关键词。")
            ).format(u=upw, n=name)
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "short_text",
                    body,
                    sorted(have),
                    spec,
                    instr,
                )
            )
        else:
            gold_text = "、".join(have) if have else "一个关键词都没有"
            alts = [
                "消耗",
                "保留",
                "虚无",
                "固有",
                "不能打出",
                "奇巧",
                "一个关键词都没有",
                "消耗、保留",
                "虚无、消耗",
            ]
            made = a_choice(
                rng,
                gold_text,
                rng.sample(alts, len(alts)),
                3,
                none_mode=rng.choice(["no", "extra"]),
            )
            if not made:
                continue
            spec, instr, block, gold = made
            form = (
                "choice3_none"
                if T.NONE_OPTION in spec["options"].values()
                else "choice3"
            )
            body = pick(
                rng, ("{u}{n}带的关键词是哪一组？", "关于{u}{n}的关键词，哪个说法对？")
            ).format(u=upw, n=name)
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    form,
                    body,
                    gold,
                    spec,
                    instr,
                    options_block=block,
                )
            )
    return out


RE_NUMBER = re.compile(
    r"没有其他加成时，(?P<name>.+?)(?P<up>未升级时|升级后)的(?P<attr>能量费用|伤害基础值|格挡基础值|星星费用)是多少？"
)
NUMBER_ASK = {
    "能量费用": (("打出去要花几点能量", "耗能是几"), "费", "数值", "耗能"),
    "伤害基础值": (
        ("不算任何加成时基础伤害是多少", "牌面上的基础伤害是几点"),
        "点伤害",
        "伤害",
        "伤害",
    ),
    "格挡基础值": (
        ("不算任何加成时给多少格挡", "牌面写的格挡是几点"),
        "点格挡",
        "格挡",
        "格挡",
    ),
    "星星费用": (("要消耗几颗星星", "星星费用是几"), "颗星星", "星星", "星星费用"),
}


def fam_number(items: list[Record], ctx: Record) -> list[Draft]:
    out: list[Draft] = []
    plans = [
        "unit",
        "fill",
        "bracket",
        "json",
        "choice5",
        "distract",
        "reason",
        "compare",
    ]
    by_attr: dict[tuple[str, bool], list[tuple[str, int, Record]]] = defaultdict(list)
    for r in ctx["exam"]:
        if r["question_type"] == "number" and (m := RE_NUMBER.fullmatch(r["question"])):
            by_attr[(m["attr"], m["up"] == "升级后")].append(
                (m["name"], r["answer"], r)
            )
    for i, r in enumerate(items):
        m = RE_NUMBER.fullmatch(r["question"])
        if not m or type(r["answer"]) is not int:
            continue
        rng = rng_for("number", r["id"])
        name, up, attr, value = m["name"], m["up"] == "升级后", m["attr"], r["answer"]
        upw = up_word(up, rng)
        asks, unit, _json_word, _short = NUMBER_ASK[attr]
        ask = pick(rng, asks)
        plan = plans[i % len(plans)]
        base_body = f"{upw}{name}{ask}？"
        if plan == "unit":
            spec, instr = a_unit(rng, unit)
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "number_unit",
                    base_body,
                    value,
                    spec,
                    instr,
                )
            )
        elif plan == "fill":
            spec, instr = a_fill(rng)
            body = {
                "能量费用": "填空：{u}{n}打出需要____点能量。",
                "伤害基础值": "填空：不算任何加成，{u}{n}的基础伤害是____点。",
                "格挡基础值": "填空：不算任何加成，{u}{n}的基础格挡是____点。",
                "星星费用": "填空：{u}{n}打出需要____颗星星。",
            }[attr].format(u=upw, n=name)
            out.append(
                Draft(
                    [r], GROUP_RECALL, "cloze", "fill_blank", body, value, spec, instr
                )
            )
        elif plan == "bracket":
            spec, instr = a_bracket(rng, {"kind": "number"}, "这个数", "4")
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "bracket",
                    base_body,
                    value,
                    spec,
                    instr,
                )
            )
        elif plan == "json":
            key = pick(rng, ("取值", "value", "num"))
            spec, instr = a_json(rng, {"kind": "number"}, key, "整数")
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "json_custom",
                    base_body,
                    value,
                    spec,
                    instr,
                )
            )
        elif plan == "choice5":
            made = a_choice(rng, str(value), num_distractors(value, rng), 5)
            assert made
            spec, instr, block, gold = made
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "choice5",
                    base_body,
                    gold,
                    spec,
                    instr,
                    options_block=block,
                )
            )
        elif plan == "distract":
            spec, instr = a_unit(rng, unit)
            body = f"{pick(rng, T.DISTRACTORS)}言归正传：不考虑遗物、能力和任何加成，{upw}{name}{ask}？"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "distractor",
                    "number_unit",
                    body,
                    value,
                    spec,
                    instr,
                )
            )
        elif plan == "reason":
            spec, instr = a_reason(rng, {"kind": "number"}, "这个数（只写数字）")
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "reason_then",
                    base_body,
                    value,
                    spec,
                    instr,
                )
            )
        else:
            peers = [
                p for p in by_attr[(attr, up)] if p[0] != name and type(p[1]) is int
            ]
            other = rng.choice(peers)
            gold = (
                name if value > other[1] else other[0] if value < other[1] else "一样"
            )
            names = [name, other[0]]
            rng.shuffle(names)
            word = {
                "能量费用": "耗能更高",
                "伤害基础值": "基础伤害更高",
                "格挡基础值": "基础格挡更多",
                "星星费用": "星星费用更高",
            }[attr]
            spec, instr = a_short(rng, [gold], space=[name, other[0], "一样"],
                                  instr="写那张牌的名字；如果两张一样，就写“一样”。")  # fmt: skip
            body = f"{upw}{names[0]}和{upw}{names[1]}，哪张{word}？"
            out.append(
                Draft(
                    [r, other[2]],
                    GROUP_RECALL,
                    "comparison",
                    "short_text",
                    body,
                    gold,
                    spec,
                    instr,
                )
            )
    return out


RE_HP = re.compile(
    r"进阶(?P<asc>\d+)时，(?P<name>.+?)初始生命最(?P<mm>低|高)可以是多少？"
)


def fam_hp(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    plans = ["unit", "probe", "choice3", "en", "dialogue", "bracket"]
    for i, r in enumerate(items):
        m = RE_HP.fullmatch(r["question"])
        if not m:
            continue
        rng = rng_for("hp", r["id"])
        asc, name, low, value = int(m["asc"]), m["name"], m["mm"] == "低", r["answer"]
        word = "最少" if low else "最多"
        plan = plans[i % len(plans)]
        en = en_name("monsters", r.get("entity_id"))
        if plan == "en" and not en:
            plan = "unit"
        if plan == "unit":
            spec, instr = a_unit(rng, "点")
            body = pick(
                rng,
                (
                    "进阶{a}难度下刚遇到{n}，它开场生命{w}是多少？",
                    "A{a}的{n}刚出场时血量{w}有多少？",
                ),
            ).format(a=asc, n=name, w=word)
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "number_unit",
                    body,
                    value,
                    spec,
                    instr,
                )
            )
        elif plan == "probe":
            delta = rng.choice([1, 2, 3, 5])
            if low:
                threshold = (
                    value + delta
                    if rng.random() < 0.5
                    else value - rng.choice([0, 1, 2])
                )
                truth = value < threshold
                q = "开场生命有没有可能低于{t}点？"
            else:
                threshold = (
                    value - delta
                    if rng.random() < 0.5
                    else value + rng.choice([0, 1, 2])
                )
                truth = value > threshold
                q = "开场生命有没有可能高于{t}点？"
            spec, instr = a_yes_no(rng, ("有可能", "不可能"))
            body = f"进阶{asc}遇到的{name}，" + q.format(t=threshold)
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "comparison",
                    "yes_no_words",
                    body,
                    truth,
                    spec,
                    instr,
                )
            )
        elif plan == "choice3":
            none = rng.choice(["extra", "answer"])
            made = a_choice(
                rng, str(value), num_distractors(value, rng), 3, none_mode=none
            )
            assert made
            spec, instr, block, gold = made
            body = f"进阶{asc}的{name}，开场生命{word}可能是多少？"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "choice3_none",
                    body,
                    gold,
                    spec,
                    instr,
                    options_block=block,
                )
            )
        elif plan == "en":
            spec = {"kind": "number", "wrapper": "plain"}
            instr = pick(rng, T.INSTR_EN_NUMBER)
            body = f"On Ascension {asc}, what is the {'lowest' if low else 'highest'} HP that {en} can start a fight with?"
            out.append(Draft([r], GROUP_RECALL, "en_q_zh_a", "short_number", body, value, spec, instr,
                             language="en", answer_language="any"))  # fmt: skip
        elif plan == "dialogue":
            spec, instr = a_unit(rng, "点")
            body = (
                f"我在进阶{asc}碰上了{name}，想算算要打多久——它开场血量{word}能有多少？"
            )
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "dialogue",
                    "number_unit",
                    body,
                    value,
                    spec,
                    instr,
                )
            )
        else:
            spec, instr = a_bracket(rng, {"kind": "number"}, "数值", "40")
            body = f"进阶{asc}，{name}出场生命的{'下限' if low else '上限'}是多少？"
            out.append(
                Draft(
                    [r], GROUP_RECALL, "colloquial", "bracket", body, value, spec, instr
                )
            )
    return out


RE_HPB = re.compile(
    r"判断下述说法是否成立：进阶(?P<asc>\d+)的(?P<name>.+?)能以(?P<hp>\d+)点生命初次出现。"
)
RE_HPV = re.compile(
    r"请按从小到大的顺序写出(?P<name>.+?)在进阶(?P<asc>\d+)时初始生命的全部可取值。"
)
RE_HPC = re.compile(
    r"(?P<name>.+?)在进阶(?P<a2>\d+)的初始生命(?P<mm>上限|下限)，比进阶(?P<a1>\d+)增加了多少？"
)


def fam_hp_misc(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    for r in items:
        rng = rng_for("hpm", r["id"])
        q = r["question"].split("\n")[0]
        if m := RE_HPB.fullmatch(q):
            spec, instr = a_yes_no(rng, ("可能", "不可能"))
            body = pick(
                rng,
                (
                    "进阶{a}遇到的{n}，开场时会不会正好是{h}点生命？",
                    "{n}（进阶{a}）有没有可能以{h}点血出场？",
                ),
            ).format(a=m["asc"], n=m["name"], h=m["hp"])
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "yes_no_words",
                    body,
                    r["answer"],
                    spec,
                    instr,
                )
            )
        elif m := RE_HPV.fullmatch(q):
            spec = {"kind": "list", "wrapper": "plain"}
            instr = pick(rng, T.INSTR_LIST)
            body = f"进阶{m['asc']}时，{m['name']}开场生命可能是哪几个数？"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "list_plain",
                    body,
                    r["answer"],
                    spec,
                    instr,
                )
            )
        elif m := RE_HPC.fullmatch(q):
            spec, instr = a_reason(rng, {"kind": "number"}, "增加了多少（只写数字）")
            word = "最大值" if m["mm"] == "上限" else "最小值"
            body = (
                f"{m['name']}开场生命的{word}，从进阶{m['a1']}到进阶{m['a2']}涨了多少？"
            )
            out.append(
                Draft(
                    [r],
                    GROUP_CALC,
                    "colloquial",
                    "reason_then",
                    body,
                    r["answer"],
                    spec,
                    instr,
                )
            )
    return out


RE_REVERSE = re.compile(
    r"以下选项中，哪个(?P<cat>卡牌|遗物|药水)具有这段效果？(?P<text>.+)", re.DOTALL
)


def fam_reverse(items: list[Record], ctx: Record) -> list[Draft]:
    texts = ctx["effect_texts"]
    names_by_cat: dict[str, set[str]] = defaultdict(set)
    for r in ctx["exam"]:
        if r["question_type"] == "reverse":
            names_by_cat[r["category"]].update(r["choices"].values())
    out: list[Draft] = []
    for i, r in enumerate(items):
        m = RE_REVERSE.fullmatch(r["question"])
        if not m:
            continue
        rng = rng_for("reverse", r["id"])
        text, gold_name = m["text"], r["choices"][r["answer"]]
        cat = m["cat"].removeprefix("卡")
        owners = {(c, n) for c, n, _ in texts.get(text, [])}
        if i % 2 == 0 and len(owners) == 1 and len(text) >= 8:
            spec, instr = a_short(rng, [gold_name])
            body = pick(
                rng,
                (
                    "“{t}”——这是哪个{c}的效果？",
                    "我只记得有个{c}写着“{t}”，叫什么来着？",
                ),
            ).format(t=text, c=cat)
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "reverse",
                    "short_text",
                    body,
                    gold_name,
                    spec,
                    instr,
                    fact_spans=[text],
                )
            )
            continue
        pool = [v for v in r["choices"].values() if v != gold_name]
        pool += rng.sample(
            sorted(names_by_cat[r["category"]] - set(r["choices"].values())), 4
        )
        k, none = (5, "no") if i % 4 == 1 else (3, rng.choice(["extra", "answer"]))
        made = a_choice(rng, gold_name, pool, k, none_mode=none)
        assert made
        spec, instr, block, gold = made
        body = pick(
            rng, ("效果是“{t}”的{c}是哪一个？", "下面哪个{c}的效果是“{t}”？")
        ).format(t=text, c=cat)
        out.append(Draft([r], GROUP_RECALL, "reverse", "choice5" if k == 5 else "choice3_none", body, gold, spec, instr,
                         options_block=block, fact_spans=[text]))  # fmt: skip
    return out


RE_UPEFF = re.compile(r"请分别写出(?P<name>.+?)升级前和升级后的效果。")


def fam_upgrade_effect(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    for r in items:
        m = RE_UPEFF.match(r["question"])
        g = re.fullmatch(r"升级前：(?P<b>.*?)升级后：(?P<a>.*)", r["answer"], re.DOTALL)
        if not m or not g:
            continue
        rng = rng_for("upeff", r["id"])
        name, before, after = m["name"], g["b"], g["a"]
        nb, na = re.findall(r"\d+", before), re.findall(r"\d+", after)
        same_shape = re.sub(r"\d+", "N", before) == re.sub(r"\d+", "N", after)
        diffs = (
            [(x, y) for x, y in zip(nb, na, strict=False) if x != y]
            if same_shape and len(nb) == len(na)
            else []
        )
        if before == after:
            spec, instr = a_yes_no(rng, ("一样", "不一样"))
            body = f"{name}升级以后，牌面上的效果文字和升级前一样吗？（只看效果文字，不管耗能）"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "comparison",
                    "yes_no_words",
                    body,
                    True,
                    spec,
                    instr,
                )
            )
        elif len(diffs) == 1:
            spec, instr = a_kv(rng, ["原版", "升级版"])
            body = f"{name}升级前后，效果文字里只有一个数字变了。这个数字在原版和升级版里分别是几？"
            gold = {"原版": int(diffs[0][0]), "升级版": int(diffs[0][1])}
            out.append(
                Draft(
                    [r], GROUP_RECALL, "comparison", "kv_lines", body, gold, spec, instr
                )
            )
        else:
            spec, instr = a_yes_no(rng, ("一样", "不一样"))
            body = f"{name}升级以后，牌面上的效果文字和升级前一样吗？（只看效果文字，不管耗能）"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "comparison",
                    "yes_no_words",
                    body,
                    False,
                    spec,
                    instr,
                )
            )
    return out


RE_RULE = re.compile(
    r"判断下述说法是否成立：(?P<name>.+?)(?P<up>未升级时|升级后)(?P<rule>采用X费用|具有不能主动打出的限制)。"
)
RE_UNPLAY = re.compile(
    r"判断正误：(?P<name>.+?)(?P<up>未升级时|升级后)允许玩家主动打出。"
)


def fam_rule(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    for i, r in enumerate(items):
        rng = rng_for("rule", r["id"])
        if m := RE_RULE.fullmatch(r["question"]):
            name, up, rule = m["name"], m["up"] == "升级后", m["rule"]
            playable = None if rule == "采用X费用" else not r["answer"]
        elif m := RE_UNPLAY.fullmatch(r["question"]):
            name, up, rule = m["name"], m["up"] == "升级后", "playable"
            playable = r["answer"]
        else:
            continue
        upw = up_word(up, rng)
        en = en_name("cards", r.get("entity_id"))
        if rule == "采用X费用":
            if i % 3 == 2:
                spec, instr = a_yes_no(rng, ("对", "不对"))
                body = f"有人说：“{upw}{name}不是那种把剩余能量全部花掉的X费牌。”他说得对吗？"
                out.append(
                    Draft(
                        [r],
                        GROUP_RECALL,
                        "negation",
                        "yes_no_words",
                        body,
                        not r["answer"],
                        spec,
                        instr,
                    )
                )
            else:
                spec, instr = a_yes_no(rng, ("是", "不是"))
                body = pick(
                    rng,
                    (
                        "{u}{n}是不是X费牌（打出时花掉全部能量）？",
                        "问个细节：{u}{n}属于X费牌吗？",
                    ),
                ).format(u=upw, n=name)
                out.append(
                    Draft(
                        [r],
                        GROUP_RECALL,
                        "colloquial",
                        "yes_no_words",
                        body,
                        r["answer"],
                        spec,
                        instr,
                    )
                )
            continue
        if i % 3 == 1 and en:
            spec, instr = a_yes_no(
                rng, ("yes", "no"), instr=pick(rng, T.INSTR_ZH_YES_NO_EN)
            )
            body = f"{upw}{name}拿在手里、能量也够的时候，能主动打出去吗？"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "zh_q_en_a",
                    "yes_no_words",
                    body,
                    playable,
                    spec,
                    instr,
                    answer_language="en",
                )
            )
        elif i % 3 == 2:
            spec, instr = a_yes_no(rng, ("对", "不对"))
            body = f"“{upw}{name}没法从手里主动打出。”这句话对不对？"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "negation",
                    "yes_no_words",
                    body,
                    not playable,
                    spec,
                    instr,
                )
            )
        else:
            spec, instr = a_yes_no(rng, ("能", "不能"))
            body = f"我手里有一张{upw}{name}，能量够用，我能直接把它打出去吗？"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "dialogue",
                    "yes_no_words",
                    body,
                    playable,
                    spec,
                    instr,
                )
            )
    return out


# ---------------------------------------------------------------- batch2（事件、敌人、状态）

RE_EV_CHOICE = re.compile(r"如果采用“(?P<opt>.+?)”，哪一项符合(?P<ev>.+?)的规则？")
RE_EV_DESC = re.compile(
    r"关于(?P<ev>.+?)的“(?P<opt>.+?)”，哪项能准确描述实际执行结果？"
)
RE_EV_NUM = re.compile(
    r"(?P<ev>.+?)中选择“(?P<opt>.+?)”前，(?P<state>.+?)；完成选择后，(?P<q>.+?)是多少？"
)
RE_MON_MOVE = re.compile(
    r"进阶(?P<a>\d+)，(?:单独登场后玩家一直不出牌、不攻击它|玩家不出牌且从未攻击它)。(?P<m>.+?)第(?P<n>\d+)回合做什么？"
)
RE_MON_HITS = re.compile(r"进阶(?P<a>\d+)的(?P<m>.+?)使用(?P<mv>.+?)时，一共攻击几段？")
RE_MON_HP = re.compile(r"(?P<m>.+?)在进阶(?P<a>\d+)开场最多有多少生命？")
RE_MON_HP2 = re.compile(r"进阶(?P<a>\d+)的(?P<m>.+?)，初始生命的上界是多少？")
RE_POWER = re.compile(r"哪项完整描述了(?P<p>.+?)的作用？")
RE_B2RULE = re.compile(r"判断下面关于“(?P<p>.+?)”的说法是否成立：(?P<s>.+)", re.DOTALL)


def fam_batch2(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    for i, r in enumerate(items):
        rng = rng_for("b2", r["id"])
        q = r["question"]
        choices = r.get("choices")
        if choices and (m := RE_EV_CHOICE.fullmatch(q) or RE_EV_DESC.fullmatch(q)):
            gold_text = choices[r["answer"]]
            none = "answer" if i % 3 == 0 else "extra"
            made = a_choice(
                rng,
                gold_text,
                [v for v in choices.values() if v != gold_text],
                3 if none == "answer" else 5,
                none_mode=none,
            )
            if not made:
                continue
            spec, instr, block, gold = made
            body = pick(
                rng,
                (
                    "在事件“{e}”里选了“{o}”，实际会发生什么？",
                    "我遇到“{e}”这个事件，打算点“{o}”。点了以后会怎样？",
                ),
            ).format(e=m["ev"], o=m["opt"])
            style = "dialogue" if body.startswith("我") else "colloquial"
            out.append(Draft([r], GROUP_RECALL, style, "choice3_none" if none == "answer" else "choice5_none", body, gold,
                             spec, instr, options_block=block, fact_spans=list(spec["options"].values())))  # fmt: skip
        elif m := RE_EV_NUM.fullmatch(q):
            unit = "金币" if "金币" in m["q"] else ("张" if "张" in m["q"] else "点")
            spec, instr = (
                a_unit(rng, unit)
                if i % 2
                else a_bracket(rng, {"kind": "number"}, "最终的数", "50")
            )
            body = f"事件“{m['ev']}”：选“{m['opt']}”之前我{m['state']}。选完以后，{m['q']}会变成多少？"
            out.append(Draft([r], GROUP_RECALL, "dialogue", "number_unit" if i % 2 else "bracket", body, r["answer"], spec,
                             instr, fact_spans=[m["state"]]))  # fmt: skip
        elif choices and (m := RE_MON_MOVE.fullmatch(q)):
            gold_text = choices[r["answer"]]
            made = a_choice(rng, gold_text, [v for v in choices.values() if v != gold_text], 3,
                            none_mode=rng.choice(["extra", "answer"]))  # fmt: skip
            if not made:
                continue
            spec, instr, block, gold = made
            body = f"进阶{m['a']}，{m['m']}单独出场。假如我从头到尾一张牌都不出、也不碰它，它第{m['n']}个回合会用哪一招？"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "dialogue",
                    "choice3_none",
                    body,
                    gold,
                    spec,
                    instr,
                    options_block=block,
                )
            )
        elif (m := RE_MON_HITS.fullmatch(q)) and type(r["answer"]) is int:
            spec, instr = a_unit(rng, "段")
            body = f"进阶{m['a']}，{m['m']}的“{m['mv']}”这一招会连着打几下？"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "number_unit",
                    body,
                    r["answer"],
                    spec,
                    instr,
                )
            )
        elif (m := RE_MON_HP.fullmatch(q) or RE_MON_HP2.fullmatch(q)) and type(
            r["answer"]
        ) is int:
            spec, instr = a_unit(rng, "点")
            body = f"A{m['a']}难度，{m['m']}刚出场时血量最多能有多少？"
            out.append(
                Draft(
                    [r],
                    GROUP_RECALL,
                    "colloquial",
                    "number_unit",
                    body,
                    r["answer"],
                    spec,
                    instr,
                )
            )
        elif choices and (m := RE_POWER.fullmatch(q)):
            gold_text = choices[r["answer"]]
            made = a_choice(
                rng,
                gold_text,
                [v for v in choices.values() if v != gold_text],
                5,
                none_mode="extra",
            )
            if not made:
                continue
            spec, instr, block, gold = made
            body = pick(
                rng,
                (
                    "“{p}”这个状态具体是怎么起作用的？挑出描述正确的一项。",
                    "下面哪段话准确讲清了“{p}”的效果？",
                ),
            ).format(p=m["p"])
            out.append(Draft([r], GROUP_RECALL, "colloquial", "choice5_none", body, gold, spec, instr, options_block=block,
                             fact_spans=list(spec["options"].values())))  # fmt: skip
        elif m := RE_B2RULE.fullmatch(q):
            spec, instr = a_yes_no(rng, ("对", "不对"))
            body = f"有人这样介绍“{m['p']}”：{m['s']}他说得对吗？"
            out.append(Draft([r], GROUP_RECALL, "colloquial", "yes_no_words", body, r["answer"], spec, instr,
                             fact_spans=[m["s"]]))  # fmt: skip
    return out


# ---------------------------------------------------------------- 引擎计算与牌面推导


def zh_join(parts: list[str]) -> str:
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return "、".join(parts[:-1]) + "，还" + parts[-1] if len(parts) > 1 else parts[0]


def power_name(r: Record, power: str, n: int) -> tuple[str, str] | None:
    rec = gamedb("powers").get(power)
    if not rec:
        return None
    name = rec["name"]["zhs"]
    q = r["question"]
    if name not in q:
        return None
    unit = "点" if f"{n}点{name}" in q else "层"
    return name, unit


def card_display(r: Record) -> str | None:
    """主题库题面里的实体名（同名牌带角色前缀）。"""
    entity, cat = r.get("entity_id"), r["category"]
    rec = (
        gamedb(cat).get(entity or "")
        if cat in ("cards", "potions", "relics", "monsters")
        else None
    )
    if not rec:
        return None
    name = rec["name"]["zhs"]
    char = rec.get("character")
    prefixed = (
        f"{T.CHARACTER_ZH.get(char, '')}的{name}" if char in T.CHARACTER_ZH else name
    )
    q = r["question"]
    if prefixed in q:
        return prefixed
    return name if name in q else None


def is_x_cost(entity: str | None) -> bool:
    rec = gamedb("cards").get(entity or "")
    return bool(rec and rec.get("x_cost"))


def calc_body(r: Record, rng: random.Random, style: str) -> tuple[str, str] | None:
    """按 calc_kind 与 condition 重写计算题主问句；返回（题面，单位）。X 费牌的段数取决于题面没写的能量，跳过。"""
    m = r["metadata"]
    if is_x_cost(r.get("entity_id")):
        return None
    c = m.get("condition") or {}
    kind = m.get("calc_kind")
    name = card_display(r)
    if not name:
        return None
    up = m.get("upgraded") if r["category"] == "cards" else None
    upw = up_word(up, rng)
    use = "打出" if r["category"] == "cards" else "使用"
    s, d, e = c.get("strength", 0), c.get("dexterity", 0), c.get("energy", 10)
    if kind == "attack":
        if d or c.get("frail") or c.get("stack"):
            return None
        mine = ([f"{s}点力量"] if s else []) + (["虚弱"] if c.get("weak") else [])
        foe = "带着易伤、" if c.get("vulnerable") else ""
        mine_text = "身上有" + zh_join(mine) if mine else "身上没有任何增益或减益"
        if style == "dialogue":
            body = f"我现在{mine_text}。对面只有一个敌人，{foe}没有格挡。我{use}一张{upw}{name}，它会掉多少血？"
        elif style == "distractor":
            body = f"{pick(rng, T.DISTRACTORS)}这回合我{mine_text}，对一个{foe}没有格挡的敌人{use}{upw}{name}。它一共失去多少生命？"
        else:
            body = f"{mine_text.removeprefix('身上')}的情况下，{upw}{name}打在一个{foe}没格挡的敌人身上，能让它掉几点血？"
        return body, "点"
    if kind == "block":
        if s or c.get("weak") or c.get("vulnerable") or c.get("stack"):
            return None
        mine = ([f"{d}点敏捷"] if d else []) + (["脆弱"] if c.get("frail") else [])
        mine_text = "身上有" + zh_join(mine) if mine else "身上没有任何增益或减益"
        if style == "distractor":
            body = f"{pick(rng, T.DISTRACTORS)}我{mine_text}，{use}{upw}{name}以后，格挡增加多少？"
        elif style == "dialogue":
            body = f"我{mine_text}，准备{use}{upw}{name}来防一下。这能给我加几点格挡？"
        else:
            body = f"{mine_text.removeprefix('身上')}时{use}{upw}{name}，格挡能涨多少？"
        return body, "点"
    if kind == "energy":
        if (
            s
            or d
            or c.get("weak")
            or c.get("vulnerable")
            or c.get("frail")
            or c.get("stack")
        ):
            return None
        if style == "dialogue":
            body = f"我手上还有{e}点能量，{use}一张{upw}{name}（费用没被任何东西改过）。结算完我剩几点能量？"
        elif style == "distractor":
            body = f"{pick(rng, T.DISTRACTORS)}眼下我有{e}点能量，{use}{upw}{name}，没有任何改费效果。结算后能量是多少？"
        else:
            body = f"有{e}点能量时{use}{upw}{name}，不考虑改费，打完能量还剩多少？"
        return body, "点"
    if kind == "power_gain":
        if s or d or c.get("weak") or c.get("vulnerable") or c.get("frail"):
            return None
        found = power_name(r, c["stack_power"], c["stack"])
        if not found:
            return None
        pname, unit = found
        n = c["stack"]
        if c["stack_owner"] == "enemy":
            target = "对它"
            body = pick(rng, (
                "一个敌人身上本来挂着{n}{u}{p}，我{t}{use}{up}{name}，之后它身上有多少{u}{p}？",
                "敌人原有{n}{u}{p}。{t}{use}{up}{name}以后，它的{p}会变成几{u}？",
            )).format(n=n, u=unit, p=pname, t=target, use=use, up=upw, name=name)  # fmt: skip
        else:
            body = pick(rng, (
                "我身上本来有{n}{u}{p}，再{use}{up}{name}，结完以后{p}累计到几{u}？",
                "{use}{up}{name}之前我已经有{n}{u}{p}了，{use}之后{p}变成几{u}？",
            )).format(n=n, u=unit, p=pname, use=use, up=upw, name=name)  # fmt: skip
        if style == "distractor":
            body = pick(rng, T.DISTRACTORS) + body
        return body, unit
    if kind == "monster_attack":
        if s or d or c.get("frail") or c.get("stack"):
            return None
        rec = gamedb("monsters").get(r.get("entity_id") or "")
        if not rec:
            return None
        moves = [
            mv["name"]["zhs"]
            for mv in rec.get("moves", [])
            if mv["name"]["zhs"] and mv["name"]["zhs"] in r["question"]
        ]
        if len(moves) != 1:
            return None
        asc = c.get("ascension", 0)
        tags = (["它自己中了虚弱"] if c.get("weak") else []) + (
            ["我身上有易伤"] if c.get("vulnerable") else []
        )
        extra = "，" + "，".join(tags) if tags else ""
        body = pick(rng, (
            "进阶{a}，{m}在开战第一回合用“{mv}”打我，我没有格挡{x}。我会掉几点血？",
            "A{a}难度下，第一回合{m}的“{mv}”落到我身上（我零格挡{x}），我损失多少生命？",
        )).format(a=asc, m=rec["name"]["zhs"], mv=moves[0], x=extra)  # fmt: skip
        if style == "distractor":
            body = pick(rng, T.DISTRACTORS) + body
        return body, "点"
    return None


def fam_calc(items: list[Record], ctx: Record, *, desc: bool = False) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    styles = ["dialogue", "colloquial", "distractor"]
    forms = (
        ["unit", "reason", "bracket", "json", "choice5", "unit"]
        if not desc
        else ["reason", "unit", "bracket", "reason", "json"]
    )
    for i, r in enumerate(items):
        rng = rng_for("calc", r["id"])
        style = styles[i % len(styles)]
        made = calc_body(r, rng, style)
        if not made:
            continue
        body, unit = made
        spans: list[str] = []
        if desc:
            g = re.match(
                r"(?P<name>.+?)（(?P<up>未升级|升级后)）的牌面是：“(?P<d>.*?)”。\n",
                r["question"],
                re.DOTALL,
            )
            if not g:
                continue
            lead = pick(rng, (
                "先看牌：{n}（{u}）上写着“{d}”。",
                "“{d}”——这是{n}{u2}卡面上印的字。",
                "（牌面：{n}，{u}——“{d}”）",
            )).format(n=g["name"], u="已升级" if g["up"] == "升级后" else "没升级", u2="（升级后）" if g["up"] == "升级后" else "（没升级）",
                      d=g["d"])  # fmt: skip
            body = lead + "\n" + body
            spans.append(g["d"])
        value = r["answer"]
        form = forms[i % len(forms)]
        group = GROUP_DESC if desc else GROUP_CALC
        if form == "unit":
            spec, instr = a_unit(rng, unit)
            out.append(
                Draft(
                    [r],
                    group,
                    style,
                    "number_unit",
                    body,
                    value,
                    spec,
                    instr,
                    fact_spans=spans,
                )
            )
        elif form == "reason":
            spec, instr = a_reason(rng, {"kind": "number"}, "最终的数（只写数字）")
            out.append(
                Draft(
                    [r],
                    group,
                    style,
                    "reason_then",
                    body,
                    value,
                    spec,
                    instr,
                    fact_spans=spans,
                )
            )
        elif form == "bracket":
            spec, instr = a_bracket(rng, {"kind": "number"}, "最终结果", "9")
            out.append(
                Draft(
                    [r],
                    group,
                    style,
                    "bracket",
                    body,
                    value,
                    spec,
                    instr,
                    fact_spans=spans,
                )
            )
        elif form == "json":
            key = pick(rng, ("result", "最终数", "final"))
            spec, instr = a_json(rng, {"kind": "number"}, key, "整数")
            out.append(
                Draft(
                    [r],
                    group,
                    style,
                    "json_custom",
                    body,
                    value,
                    spec,
                    instr,
                    fact_spans=spans,
                )
            )
        else:
            made_c = a_choice(rng, str(value), num_distractors(value, rng), 5)
            assert made_c
            spec, instr, block, gold = made_c
            out.append(
                Draft(
                    [r],
                    group,
                    style,
                    "choice5",
                    body,
                    gold,
                    spec,
                    instr,
                    options_block=block,
                    fact_spans=spans,
                )
            )
    return out


RE_APP_ENERGY = re.compile(
    r"你当前有(?P<e>\d+)点能量，打出(?P<up>未升级的|升级后的)(?P<n>.+?)，没有其他费用修正。结算后剩余多少能量？"
)
RE_APP_TAKEN = re.compile(
    r"敌人对你进行一次攻击，格挡吸收前的伤害为(?P<d>\d+)点，你当前有(?P<h>\d+)点生命、(?P<b>\d+)点格挡。"
)
RE_APP_DEALT = re.compile(
    r"你(?P<how>打出|对敌人使用)(?P<n>.+?)(?:攻击敌人)?，格挡吸收前的伤害为(?P<d>\d+)点，目标敌人当前有(?P<h>\d+)点生命、(?P<b>\d+)点格挡。"
)
RE_APP_STR = re.compile(
    r"打出(?P<up>未升级的|升级后的)(?P<n>.+?)；你有(?P<s>\d+)点力量，有虚弱，目标有易伤且无格挡。目标失去多少生命？"
)
RE_APP_MEMENTO = re.compile(
    r"本回合已通过(?:早有)?准备丢弃(?P<k>\d+)张牌，打出(?P<up>未升级的|升级后的)(?P<n>.+?)，目标无格挡、双方无伤害修正。目标失去多少生命？"
)
RE_APP_CUT = re.compile(
    r"(?P<up>未升级的|升级后的)(?P<n>.+?)旁还有(?P<k>\d+)张手牌，你有0点力量。目标无格挡，无其他修正；这次实际伤害是多少？"
)


def fam_application(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    for i, r in enumerate(items):
        rng = rng_for("app", r["id"])
        q = r["question"].split("\n")[0]
        if m := RE_APP_ENERGY.fullmatch(q):
            upw = "升级过的" if m["up"] == "升级后的" else "没升级的"
            body = f"手上{m['e']}点能量，我打出{upw}{m['n']}（没有任何改费效果）。打完还剩几点能量？"
        elif m := RE_APP_TAKEN.match(q):
            body = (f"有个敌人打了我一下，这一击在扣格挡之前是{m['d']}点。我现在{m['h']}点生命、{m['b']}点格挡，"
                    "没有其他减伤、掉血或回血的效果。只算这一下，我实际掉几点血？")  # fmt: skip
        elif m := RE_APP_DEALT.match(q):
            act = (
                "用" + m["n"] + "打敌人"
                if m["how"] == "打出"
                else "对敌人扔了一瓶" + m["n"]
            )
            body = (f"我{act}，扣格挡之前是{m['d']}点伤害；那个敌人{m['h']}点生命、{m['b']}点格挡，"
                    "别的效果一概没有。只算这一下，它实际掉几点血？")  # fmt: skip
        elif m := RE_APP_STR.fullmatch(q):
            upw = "升级过的" if m["up"] == "升级后的" else "没升级的"
            body = f"我有{m['s']}点力量、自己还处于虚弱，对一个带易伤、没有格挡的敌人打出{upw}{m['n']}。它掉几点血？"
        elif m := RE_APP_MEMENTO.fullmatch(q):
            upw = "升级过的" if m["up"] == "升级后的" else "没升级的"
            body = f"这回合我已经靠准备弃掉了{m['k']}张牌，现在打出{upw}{m['n']}。敌人没格挡，双方都没有任何伤害加减。它掉几点血？"
        elif m := RE_APP_CUT.fullmatch(q):
            upw = "升级过的" if m["up"] == "升级后的" else "没升级的"
            body = f"我手里除了{upw}{m['n']}之外还有{m['k']}张别的牌，力量为0。用它打一个没格挡的敌人（没有其他修正），实际伤害多少？"
        else:
            continue
        if i % 2:
            spec, instr = a_reason(rng, {"kind": "number"}, "最终的数（只写数字）")
            form = "reason_then"
        else:
            spec, instr = a_unit(rng, "点")
            form = "number_unit"
        out.append(
            Draft([r], GROUP_CALC, "dialogue", form, body, r["answer"], spec, instr)
        )
    return out


RE_UPGRADE = re.compile(
    r"没有其他加成时，对比(?P<n>.+?)的两个版本，升级后的(?P<attr>.+?)变化了多少？"
)
UPGRADE_ATTR = {
    "伤害基础值": "基础伤害",
    "能量费用": "耗能",
    "格挡基础值": "基础格挡",
    "星星费用": "星星费用",
}


def fam_upgrade(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    for i, r in enumerate(items):
        m = RE_UPGRADE.match(r["question"])
        if not m:
            continue
        rng = rng_for("upg", r["id"])
        attr = UPGRADE_ATTR.get(m["attr"], m["attr"].replace("基础值", ""))
        body = pick(
            rng,
            (
                "{n}升级以后，{a}比原来变了多少？",
                "把{n}升级，{a}会多出（或少掉）多少？",
            ),
        ).format(n=m["n"], a=attr)
        body += "涨了写正数，降了写负数，不变写0。"
        if i % 3 == 0:
            spec, instr = a_bracket(rng, {"kind": "number"}, "变化量", "-1")
            form = "bracket"
        elif i % 3 == 1:
            spec, instr = a_json(rng, {"kind": "number"}, "delta", "带符号整数")
            form = "json_custom"
        else:
            spec, instr = a_reason(
                rng, {"kind": "number"}, "变化量（只写带符号的数字）"
            )
            form = "reason_then"
        out.append(
            Draft([r], GROUP_CALC, "colloquial", form, body, r["answer"], spec, instr)
        )
    return out


# ---------------------------------------------------------------- 关键词后果、结算顺序、相近牌

PILES = ["手牌", "弃牌堆", "消耗牌堆", "抽牌堆"]
RE_KC_STMT = re.compile(r"位于(?P<p>手牌|弃牌堆|消耗牌堆|抽牌堆)")


def fam_kc(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    for i, r in enumerate(items):
        rng = rng_for("kc", r["id"])
        m = r["metadata"]
        name = card_display(r)
        if not name:
            continue
        upw = up_word(m.get("upgraded"), rng)
        scen = m["scenario"]
        if scen in ("innate", "playable"):
            if scen == "innate":
                spec, instr = a_yes_no(rng, ("一定", "不一定"))
                body = f"我的牌组一共15张，其中一张是{upw}{name}。战斗第一回合开始时，它一定会在我手里吗？"
            else:
                spec, instr = a_yes_no(rng, ("能", "不能"))
                body = f"{upw}{name}就在我手里，能量也够，我能主动把它打出去吗？"
            out.append(
                Draft(
                    [r],
                    GROUP_KC,
                    "dialogue",
                    "yes_no_words",
                    body,
                    r["answer"],
                    spec,
                    instr,
                )
            )
            continue
        situation = {
            "play": f"我打出{upw}{name}，等它完全结算完",
            "hold": f"回合结束时{upw}{name}还在我手里、没打出去，等回合结束的结算走完",
            "play_end": f"这回合我打出了{upw}{name}，然后结束回合，到下个回合开始时",
        }[scen]
        if m["form"] == "yes_no":
            stated = RE_KC_STMT.search(r["question"])
            if not stated:
                continue
            pile = stated["p"]
            if r["answer"] is True:
                known = pile
            else:
                spec, instr = a_yes_no(rng, ("会", "不会"))
                body = f"{situation}，这张牌会在{pile}里吗？"
                out.append(
                    Draft(
                        [r],
                        GROUP_KC,
                        "colloquial",
                        "yes_no_words",
                        body,
                        False,
                        spec,
                        instr,
                    )
                )
                continue
        else:
            known = r["answer"] if m["form"] == "text" else r["choices"][r["answer"]]
        plan = i % 4
        if plan == 0:
            spec, instr = a_short(
                rng,
                T.PILE_ALIASES[known],
                space=PILES,
                instr="只说牌堆名（手牌／抽牌堆／弃牌堆／消耗牌堆）。",
            )
            body = f"{situation}，这张牌在哪儿？"
            out.append(
                Draft([r], GROUP_KC, "dialogue", "short_text", body, known, spec, instr)
            )
        elif plan == 1:
            none = rng.choice(["extra", "answer"])
            made = a_choice(
                rng, known, [p for p in PILES if p != known], 3, none_mode=none
            )
            assert made
            spec, instr, block, gold = made
            body = f"{situation}，它会落在哪里？"
            out.append(
                Draft(
                    [r],
                    GROUP_KC,
                    "colloquial",
                    "choice3_none",
                    body,
                    gold,
                    spec,
                    instr,
                    options_block=block,
                )
            )
        elif plan == 2:
            other = rng.choice([p for p in PILES if p != known])
            claim = known if rng.random() < 0.5 else other
            spec, instr = a_yes_no(rng, ("对", "不对"))
            body = f"{situation}，它不会出现在{claim}里——这话对吗？"
            out.append(
                Draft(
                    [r],
                    GROUP_KC,
                    "negation",
                    "yes_no_words",
                    body,
                    claim != known,
                    spec,
                    instr,
                )
            )
        else:
            spec, instr = a_reason(
                rng,
                {
                    "kind": "text",
                    "accepted": T.PILE_ALIASES[known],
                    "answer_space": PILES,
                },
                "牌堆名",
            )
            body = f"{situation}，这张牌最后待在哪个牌堆？"
            out.append(
                Draft(
                    [r], GROUP_KC, "colloquial", "reason_then", body, known, spec, instr
                )
            )
    return out


TEO_SHORT = {"玩家获胜": "我赢", "玩家死亡": "我死", "战斗继续，双方都存活": "继续打"}
TEO_ALIASES = {
    "我赢": ["我赢", "我赢了", "赢", "玩家获胜", "获胜"],
    "我死": ["我死", "我死了", "死", "输", "玩家死亡"],
    "继续打": ["继续打", "继续", "战斗继续", "都活着", "双方都活着"],
}
TEO_LONG = {
    "玩家获胜": "敌人先倒下，我赢了",
    "玩家死亡": "我先倒下，这局输了",
    "战斗继续，双方都存活": "两边都还活着，接着打",
}
ORB_ZH = {
    "Lightning": "闪电球",
    "Frost": "冰霜球",
    "Dark": "黑暗球",
    "Plasma": "等离子球",
    "Glass": "玻璃球",
}


def teo_scene(p: Record, rng: random.Random) -> str:
    counts = Counter(p["orbs"])
    orbs = (
        "、".join(f"{ORB_ZH[o]}×{n}" for o, n in counts.items())
        if counts
        else "一个充能球都没有"
    )
    parts = [
        f"我（故障机器人）还剩{p['hp']}点生命",
        f"球栏里是{orbs}" if counts else orbs,
    ]
    if p.get("focus"):
        parts.append(f"有{p['focus']}点集中")
    if p.get("doom"):
        parts.append(f"身上挂着{p['doom']}层灾厄")
    if p.get("burn"):
        parts.append(f"手里攥着{p['burn']}张灼伤")
    lead = "，".join(parts)
    tail = pick(
        rng,
        (
            "对面只剩一个敌人，{e}点血、零格挡。我什么都不做，直接点结束回合。",
            "场上就剩一个{e}点生命、没有格挡的敌人。我不出牌，直接结束这回合。",
        ),
    )
    return lead + "。" + tail.format(e=p["enemy"])


def fam_teo(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    for i, r in enumerate(items):
        rng = rng_for("teo", r["id"])
        m = r["metadata"]
        p = m["parameters"]
        if p.get("burn", 0) > 1 or any(o not in ORB_ZH for o in p["orbs"]):
            continue
        scene = teo_scene(p, rng)
        outcome: str | None
        if m["form"] == "text":
            outcome = r["answer"]
        elif m["form"] == "choice":
            outcome = r["choices"][r["answer"]]
        else:
            stated = re.search(r"结果是“(?P<o>.+?)”", r["question"])
            if not stated:
                continue
            outcome = stated["o"] if r["answer"] else None
            if outcome is None:
                ask = {"玩家死亡": "这样结束回合，我会死吗？", "玩家获胜": "这样结束回合，我能直接赢下来吗？",
                       "战斗继续，双方都存活": "这样结束回合，双方会都活着、战斗接着打吗？"}[stated["o"]]  # fmt: skip
                spec, instr = a_yes_no(rng, ("会", "不会"))
                out.append(
                    Draft(
                        [r],
                        GROUP_TEO,
                        "dialogue",
                        "yes_no_words",
                        scene + ask,
                        False,
                        spec,
                        instr,
                    )
                )
                continue
        assert outcome is not None
        plan = i % 4
        short = TEO_SHORT[outcome]
        if plan == 0:
            spec, instr = a_short(rng, TEO_ALIASES[short], space=list(TEO_ALIASES),
                                  instr="从“我赢”“我死”“继续打”三个里选一个说。")  # fmt: skip
            out.append(
                Draft(
                    [r],
                    GROUP_TEO,
                    "dialogue",
                    "short_text",
                    scene + "结果会怎样？",
                    short,
                    spec,
                    instr,
                )
            )
        elif plan == 1:
            made = a_choice(
                rng,
                TEO_LONG[outcome],
                [v for k, v in TEO_LONG.items() if k != outcome],
                3,
            )
            assert made
            spec, instr, block, gold = made
            out.append(Draft([r], GROUP_TEO, "dialogue", "choice3", scene + "回合结束的结算走完后是哪种局面？", gold, spec, instr,
                             options_block=block))  # fmt: skip
        elif plan == 2:
            spec, instr = a_yes_no(rng, ("会", "不会"))
            out.append(Draft([r], GROUP_TEO, "dialogue", "yes_no_words", scene + "这样结束回合，我会死吗？",
                             outcome == "玩家死亡", spec, instr))  # fmt: skip
        else:
            spec, instr = a_reason(rng, {"kind": "text", "accepted": TEO_ALIASES[short], "answer_space": list(TEO_ALIASES)},
                                   "“我赢”“我死”“继续打”之一")  # fmt: skip
            out.append(
                Draft(
                    [r],
                    GROUP_TEO,
                    "dialogue",
                    "reason_then",
                    scene + "最后结果如何？",
                    short,
                    spec,
                    instr,
                )
            )
    return out


RE_SIM = re.compile(r"打出未升级的(?P<a>.+?)和未升级的(?P<b>.+?)。")


def sim_conditions(c: Record) -> str:
    mine = ([f"{c['strength']}点力量"] if c.get("strength") else []) + (
        ["虚弱"] if c.get("weak") else []
    )
    foe = "，敌人带着易伤" if c.get("vulnerable") else ""
    return ("我身上有" + zh_join(mine) if mine else "我身上没有增益减益") + foe


def fam_similar(items: list[Record], ctx: Record) -> list[Draft]:
    del ctx
    out: list[Draft] = []
    for i, r in enumerate(items):
        rng = rng_for("sim", r["id"])
        m = RE_SIM.search(r["question"])
        c = r["metadata"].get("condition") or {}
        if not m or c.get("dexterity") or c.get("frail") or c.get("stack"):
            continue
        if any(is_x_cost(e) for e in r["metadata"].get("card_ids", [])):
            continue
        a, b = m["a"], m["b"]
        cond = sim_conditions(c)
        lead = f"{cond}。我想比较两张没升级的牌：{a}和{b}，各自打一个没格挡的单个敌人。"
        form = r["metadata"]["form"]
        if form == "json_object":
            values = list(r["answer"].values())
            if i % 2:
                gold = {a: values[0], b: values[1]}
                spec, instr = a_kv(rng, [a, b])
                out.append(
                    Draft(
                        [r],
                        GROUP_SIMILAR,
                        "comparison",
                        "kv_lines",
                        lead + "两张各打多少伤害？",
                        gold,
                        spec,
                        instr,
                    )
                )
            else:
                winner = (
                    a
                    if values[0] > values[1]
                    else b
                    if values[1] > values[0]
                    else "一样"
                )
                spec, instr = a_short(
                    rng,
                    [winner],
                    space=[a, b, "一样"],
                    instr="写伤害更高那张牌的名字；如果一样高就写“一样”。",
                )
                out.append(
                    Draft(
                        [r],
                        GROUP_SIMILAR,
                        "comparison",
                        "short_text",
                        lead + "哪张打得更疼？",
                        winner,
                        spec,
                        instr,
                    )
                )
            continue
        diff = int(r["choices"][r["answer"]]) if form == "choice" else r["answer"]
        ask = f"{a}比{b}多打几点？（{a}更少的话写负数）"
        if form == "choice":
            made = a_choice(
                rng,
                str(diff),
                [v for v in r["choices"].values() if v != str(diff)]
                + num_distractors(diff, rng),
                5,
            )
            assert made
            spec, instr, block, gold = made
            out.append(
                Draft(
                    [r],
                    GROUP_SIMILAR,
                    "comparison",
                    "choice5",
                    lead + ask,
                    gold,
                    spec,
                    instr,
                    options_block=block,
                )
            )
        elif i % 2:
            spec, instr = a_bracket(rng, {"kind": "number"}, "差值", "-2")
            out.append(
                Draft(
                    [r],
                    GROUP_SIMILAR,
                    "comparison",
                    "bracket",
                    lead + ask,
                    diff,
                    spec,
                    instr,
                )
            )
        else:
            spec, instr = a_unit(rng, "点")
            out.append(
                Draft(
                    [r],
                    GROUP_SIMILAR,
                    "comparison",
                    "number_unit",
                    lead + ask,
                    diff,
                    spec,
                    instr,
                )
            )
    return out


# ---------------------------------------------------------------- 抽样


def _family_of(r: Record) -> str | None:
    m = r["metadata"]
    qt, sc = r["question_type"], m["source_class"]
    if not m.get("main_metric", True) or sc.startswith("combo"):
        return None
    if sc == "boss":
        return "boss"
    if qt == "calculation":
        return "desc" if m.get("desc_given") else "calc"
    if qt in ("hp_min", "hp_max"):
        return "hp"
    if qt in ("hp_boundary", "hp_values", "hp_change"):
        return f"hp_misc:{qt}"
    if qt in ("rule", "unplayable") and sc == "base":
        return "rule"
    if sc == "batch2":
        return "batch2"
    if qt in ("hidden_mechanism", "mad_science", "patch_mechanic"):
        return "manual_mech"
    if sc == "structure":
        return "manual_structure"
    mapping = {
        "attribute": "attribute", "effect": "effect", "identity": "identity", "keywords": "keywords",
        "number": "number", "reverse": "reverse", "upgrade_effect": "upgrade_effect", "application": "application",
        "upgrade": "upgrade", "keyword_consequence": "kc", "turn_end_order": "teo", "similar_pair": "similar",
    }  # fmt: skip
    return mapping.get(qt)


QUOTAS = {
    "attribute": 120, "effect": 90, "identity": 50, "keywords": 64, "number": 104, "hp": 84,
    "hp_misc:hp_boundary": 30, "hp_misc:hp_values": 10, "hp_misc:hp_change": 30, "reverse": 40,
    "upgrade_effect": 25, "rule": 54, "batch2": 190, "calc": 240, "application": 24, "upgrade": 45,
    "desc": 150, "kc": 169, "teo": 150, "similar": 126,
}  # fmt: skip


def stratified(
    items: list[Record], n: int, key: Callable[[Record], Any], rng: random.Random
) -> list[Record]:
    """按 key 分层、各层按比例取（至少 1），留出牌题全部保留。"""
    must = [r for r in items if r["metadata"].get("holdout_card")]
    rest = [r for r in items if not r["metadata"].get("holdout_card")]
    left = max(0, n - len(must))
    groups: dict[Any, list[Record]] = defaultdict(list)
    for r in sorted(rest, key=lambda x: x["id"]):
        groups[key(r)].append(r)
    picked: list[Record] = []
    total = len(rest) or 1
    for g in sorted(groups, key=str):
        share = max(1, round(left * len(groups[g]) / total))
        picked += rng.sample(groups[g], min(share, len(groups[g])))
    rng.shuffle(picked)
    return must + picked[:left]


def select(exam: list[Record]) -> dict[str, list[Record]]:
    fam: dict[str, list[Record]] = defaultdict(list)
    for r in exam:
        f = _family_of(r)
        if f:
            fam[f].append(r)
    out: dict[str, list[Record]] = {}
    for f, n in QUOTAS.items():
        rng = rng_for("sample", f)
        if f in ("calc", "desc"):
            key = lambda r: (r["metadata"].get("calc_kind"), r["category"])
        elif f == "batch2":
            key = lambda r: (r["question_type"], r["metadata"]["form"])
        else:
            key = lambda r: (r["category"], r["metadata"]["form"], r.get("character"))
        out[f] = stratified(fam[f], n, key, rng)
    out["boss"] = fam["boss"]
    out["manual_mech"] = fam["manual_mech"]
    out["manual_structure"] = fam["manual_structure"]
    return out


# ---------------------------------------------------------------- 组装成题


SYSTEM_ROTATION = ("none", "friend", "quiz", "none", "friend", "quiz", "en")


def finalize(d: Draft, index: int) -> Record:
    src = d.sources[0]
    m = src["metadata"]
    if d.language == "en":
        sys_variant = ("en", "none")[index % 2]
    else:
        sys_variant = SYSTEM_ROTATION[index % len(SYSTEM_ROTATION)]
    parts = [d.body]
    if d.options_block:
        parts.append(d.options_block)
    if d.instr:
        parts.append(d.instr)
    question = "\n".join(parts)
    holdout = any(s["metadata"].get("holdout_card") for s in d.sources)
    item: Record = {
        "id": f"robust_v1/{index:04d}",
        "category": src["category"],
        "question_type": src["question_type"],
        "character": src.get("character"),
        "entity_id": src.get("entity_id"),
        "question": question,
        "answer": d.gold,
        "grading": d.grading,
        "metadata": {
            "fact_ids": [s["id"] for s in d.sources],
            "robust_group": d.group,
            "style": d.style,
            "answer_form": d.form,
            "system_variant": sys_variant,
            "source_class": m.get("source_class"),
            "exam_skill": m.get("exam_skill"),
            "source_form": m.get("form"),
            "holdout_card": holdout,
            "boss_mechanic": m.get("boss_mechanic"),
            "handcrafted": bool(m.get("handcrafted")),
            "language": d.language,
            "answer_language": d.answer_language,
            "fact_spans": d.fact_spans,
            "main_metric": True,
        },
    }
    if d.note:
        item["metadata"]["note"] = d.note
    system = T.SYSTEMS[sys_variant]
    if system:
        item["system_prompt"] = system
    return item


def build_drafts(exam: list[Record]) -> tuple[list[Draft], Record]:
    from datagen.knowledge import robust_v1_manual as manual

    sel = select(exam)
    ctx: Record = {
        "exam": exam,
        "attr_index": attribute_index(exam),
        "effect_texts": effect_texts(exam),
    }
    families: list[tuple[str, Callable[..., list[Draft]], list[Record]]] = [
        ("attribute", fam_attribute, sel["attribute"]),
        ("effect", fam_effect, sel["effect"]),
        ("identity", fam_identity, sel["identity"]),
        ("keywords", fam_keywords, sel["keywords"]),
        ("number", fam_number, sel["number"]),
        ("hp", fam_hp, sel["hp"]),
        (
            "hp_misc",
            fam_hp_misc,
            sel["hp_misc:hp_boundary"]
            + sel["hp_misc:hp_values"]
            + sel["hp_misc:hp_change"],
        ),
        ("reverse", fam_reverse, sel["reverse"]),
        ("upgrade_effect", fam_upgrade_effect, sel["upgrade_effect"]),
        ("rule", fam_rule, sel["rule"]),
        ("batch2", fam_batch2, sel["batch2"]),
        ("calc", fam_calc, sel["calc"]),
        ("application", fam_application, sel["application"]),
        ("upgrade", fam_upgrade, sel["upgrade"]),
        ("desc", lambda items, c: fam_calc(items, c, desc=True), sel["desc"]),
        ("kc", fam_kc, sel["kc"]),
        ("teo", fam_teo, sel["teo"]),
        ("similar", fam_similar, sel["similar"]),
    ]
    drafts: list[Draft] = []
    report: Record = {}
    for name, fn, items in families:
        made = fn(items, ctx)
        report[name] = {"sampled": len(items), "made": len(made)}
        drafts += made
    by_id = {r["id"]: r for r in exam}
    made_manual, manual_report = manual.drafts(by_id)
    report["manual"] = manual_report
    drafts += made_manual
    return drafts, report


# ---------------------------------------------------------------- 自检：重复、n-gram 重合、金标自评、反向误判


def normalized(text: str) -> str:
    from datagen.knowledge.merged_v3.exam import normalized as v3_normalized

    return v3_normalized(text)


def train_question(row: Record) -> str:
    user = next((m["content"] for m in row["prompt"] if m["role"] == "user"), "")
    if user.startswith("{"):
        try:
            return json.loads(user)["question"]
        except (ValueError, KeyError, TypeError):
            return user
    return user


INSTRUCTION_SPLIT = re.compile(r"(?<=[。？！?!；;\n])")
_SKELETON_INSTR = re.compile(
    r"只输出|请输出|只回答|只答|答案只写|只写|只给|用JSON|JSON|先写|先列|请先|第一行|最后一行|可以先写|请用自然中文回答|不要|格式"
)


def inventory(qa_path: Path, exam: list[Record]) -> Record:
    """训练问答与主题库用过的 system、作答指令句、模板骨架、JSON 键名清单。"""
    from datagen.knowledge.merged_v3.exam import skeleton

    systems: Counter[str] = Counter()
    instructions: Counter[str] = Counter()
    skeletons: Counter[str] = Counter()
    keys: Counter[str] = Counter()
    questions: set[str] = set()

    def add_question(q: str) -> None:
        questions.add(normalized(q))
        for sent in INSTRUCTION_SPLIT.split(q):
            if sent.strip() and _SKELETON_INSTR.search(sent):
                instructions[sent.strip()] += 1
        if len(q) <= 400:
            skeletons[skeleton(q)] += 1

    with qa_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            for msg in row["prompt"]:
                if msg["role"] == "system":
                    systems[msg["content"]] += 1
                if msg["role"] == "user" and msg["content"].startswith("{"):
                    try:
                        keys.update(json.loads(msg["content"]).keys())
                    except (ValueError, AttributeError):
                        pass
            add_question(train_question(row))
            completion = row["completion"][0]["content"].strip()
            if completion.startswith("{"):
                try:
                    obj = json.loads(completion)
                    if isinstance(obj, dict):
                        keys.update(obj.keys())
                except ValueError:
                    pass
    for r in exam:
        if r.get("system_prompt"):
            systems[r["system_prompt"]] += 1
        add_question(r["question"])
        if isinstance(r["answer"], dict):
            keys.update(r["answer"].keys())
    keys.update(["答案", "answer", "question", "choices"])
    from datagen.knowledge.merged_v5 import EN_SYS, SYS, TRAIN_SYSTEM

    systems.update([TRAIN_SYSTEM, *SYS.values(), *EN_SYS.values()])
    return {
        "systems": systems,
        "instructions": instructions,
        "skeletons": skeletons,
        "keys": keys,
        "questions": questions,
    }


def masked_skeleton(item: Record) -> str:
    """新题面去掉事实内容（实体名、数字、引用的牌面与选项、游戏名）后的问法骨架。"""
    from datagen.knowledge.merged_v3.exam import skeleton

    text = item["question"]
    for span in sorted(item["metadata"].get("fact_spans", []), key=len, reverse=True):
        if span:
            text = text.replace(span, "〈F〉")
    for value in (item["grading"].get("options") or {}).values():
        text = text.replace(value, "〈F〉")
    text = text.replace("《杀戮尖塔2》", "〈G〉").replace("Slay the Spire 2", "〈G〉")
    return re.sub(r"\s+", "", skeleton(text))


def ngram_overlap(items: list[Record], inv: Record, n: int = 8) -> Record:
    """新题骨架与清单的 n-gram 重合：最大重合比例、最长公共片段、命中系统句／指令句／键名的条数。"""
    from datagen.knowledge.merged_v3.exam import skeleton

    pool: set[str] = set()
    sources = list(inv["skeletons"]) + list(inv["instructions"]) + list(inv["systems"])
    for text in sources:
        t = re.sub(r"\s+", "", text)
        for i in range(len(t) - n + 1):
            pool.add(t[i : i + n])
    long_sources = [
        re.sub(r"\s+", "", s) for s in list(inv["systems"]) + list(inv["instructions"])
    ]
    long_sources += [s for s, c in inv["skeletons"].items() if c >= 2]
    worst: list[tuple[float, str, str]] = []
    max_common = 0
    max_example = ("", "")
    ratios: list[float] = []
    grams_cache: dict[int, set[str]] = {}
    for item in items:
        sk = masked_skeleton(item)
        grams = [sk[i : i + n] for i in range(len(sk) - n + 1)]
        hit = [g for g in grams if g in pool]
        ratio = len(hit) / len(grams) if grams else 0.0
        ratios.append(ratio)
        worst.append((ratio, item["id"], sk[:120]))
        # 最长公共片段：在命中 n-gram 的位置向两侧扩展，检验更长片段是否出现在清单里。
        if hit:
            for length in range(n + 1, min(len(sk), 60) + 1):
                if length not in grams_cache:
                    grams_cache[length] = set()
                    for t in long_sources:
                        for i in range(len(t) - length + 1):
                            grams_cache[length].add(t[i : i + length])
                found = next(
                    (
                        sk[i : i + length]
                        for i in range(len(sk) - length + 1)
                        if sk[i : i + length] in grams_cache[length]
                    ),
                    None,
                )
                if not found:
                    break
                if length > max_common:
                    max_common, max_example = length, (item["id"], found)
            if max_common < n:
                max_common, max_example = n, (item["id"], hit[0])
    del skeleton
    worst.sort(reverse=True)
    system_reuse = [i["id"] for i in items if i.get("system_prompt") in inv["systems"]]
    instr_set = {re.sub(r"\s+", "", s) for s in inv["instructions"] if len(s) >= 6}
    instr_reuse = [
        i["id"]
        for i in items
        if any(
            re.sub(r"\s+", "", s) in instr_set
            for s in INSTRUCTION_SPLIT.split(i["question"])
            if len(s.strip()) >= 6
        )
    ]
    key_reuse = sorted(
        {
            k
            for i in items
            for k in (i["grading"].get("json_keys") or [])
            if k in inv["keys"]
        }
        | {
            k
            for i in items
            if i["grading"].get("wrapper") == "kv_lines"
            for k in i["answer"]
            if k in inv["keys"]
        }
    )
    skeleton_exact = [
        i["id"]
        for i in items
        if masked_skeleton(i) in {re.sub(r"\s+", "", s) for s in inv["skeletons"]}
    ]
    ratios.sort()
    return {
        "n": n,
        "max_ratio": worst[0][0] if worst else 0.0,
        "mean_ratio": sum(ratios) / len(ratios) if ratios else 0.0,
        "p95_ratio": ratios[int(0.95 * (len(ratios) - 1))] if ratios else 0.0,
        "worst": worst[:8],
        "max_common_chars": max_common,
        "max_common_example": max_example,
        "system_reuse": system_reuse,
        "instruction_reuse": instr_reuse,
        "json_key_reuse": key_reuse,
        "skeleton_exact": skeleton_exact,
    }


def source_copy(items: list[Record], by_id: dict[str, Record]) -> Record:
    """新题骨架与它对应的主题库原题骨架的最长公共片段（去掉实体名、数字与引用的事实内容后）。"""
    from difflib import SequenceMatcher

    from datagen.knowledge.merged_v3.exam import skeleton

    rows = []
    for item in items:
        mine = masked_skeleton(item)
        best = 0
        best_text = ""
        for fid in item["metadata"]["fact_ids"]:
            src = by_id[fid]
            text = src["question"]
            for value in (src.get("choices") or {}).values():
                text = text.replace(value, "〈F〉")
            theirs = re.sub(r"\s+", "", skeleton(text))
            match = SequenceMatcher(
                None, mine, theirs, autojunk=False
            ).find_longest_match(0, len(mine), 0, len(theirs))
            if match.size > best:
                best, best_text = match.size, mine[match.a : match.a + match.size]
        rows.append((best, item["id"], best_text))
    rows.sort(reverse=True)
    sizes = [r[0] for r in rows]
    return {
        "max": sizes[0] if sizes else 0,
        "median": sizes[len(sizes) // 2] if sizes else 0,
        "over_15": sum(s > 15 for s in sizes),
        "top": rows[:15],
    }


def gold_self_check(items: list[Record]) -> Record:
    from eval import grader_audit as A
    from eval import robust_exam as R

    return A.gold_self_check(
        items, R.gold_reply, R.grade_question, R.grade_question_loose
    )


def reverse_check(items: list[Record]) -> Record:
    """同形式另一题（金标值不同）的金标回复被判对的比例，见 ``eval.grader_audit``。"""
    from eval import grader_audit as A
    from eval import robust_exam as R

    return A.reverse_check(
        items,
        gold_reply=R.gold_reply,
        bare_value=A.robust_bare,
        strict=R.grade_question,
        loose=R.grade_question_loose,
        group_key=lambda i: (i["grading"]["kind"], i["grading"]["wrapper"]),
        value_key=A.robust_value_key,
    )


def verbatim_check(items: list[Record], inv: Record) -> Record:
    exam_q = inv["questions"]
    hits = [i["id"] for i in items if normalized(i["question"]) in exam_q]
    body_hits = [
        i["id"] for i in items if normalized(i["question"].split("\n")[0]) in exam_q
    ]
    return {
        "question_verbatim": len(hits),
        "first_line_verbatim": len(body_hits),
        "examples": (hits + body_hits)[:10],
    }


def counts(items: list[Record]) -> Record:
    out: Record = {}
    for key in (
        "robust_group",
        "style",
        "answer_form",
        "system_variant",
        "language",
        "answer_language",
        "source_class",
        "exam_skill",
    ):
        out[key] = dict(Counter(i["metadata"][key] for i in items).most_common())
    out["holdout_card"] = sum(i["metadata"]["holdout_card"] for i in items)
    out["handcrafted"] = sum(i["metadata"]["handcrafted"] for i in items)
    out["boss_mechanic"] = sum(bool(i["metadata"]["boss_mechanic"]) for i in items)
    out["group_x_form"] = {
        g: dict(
            Counter(
                i["metadata"]["answer_form"]
                for i in items
                if i["metadata"]["robust_group"] == g
            )
        )
        for g in sorted({i["metadata"]["robust_group"] for i in items})
    }
    return out


def build(force: bool = False, skip_inventory: bool = False) -> Record:
    out_path = OUT / "exam.jsonl"
    if out_path.exists() and not force:
        raise SystemExit(f"{out_path} 已存在，用 --force 重建")
    exam = read_jsonl(SRC / "exam.jsonl")
    drafts, fam_report = build_drafts(exam)
    items = [finalize(d, i) for i, d in enumerate(drafts)]
    seen: set[str] = set()
    unique: list[Record] = []
    for item in items:
        key = normalized(item["question"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    items = [{**item, "id": f"robust_v1/{i:04d}"} for i, item in enumerate(unique)]
    report: Record = {
        "families": fam_report,
        "total": len(items),
        "counts": counts(items),
    }
    report["gold_self_check"] = gold_self_check(items)
    report["source_copy"] = source_copy(items, {r["id"]: r for r in exam})
    report["reverse_check"] = reverse_check(items)
    if not skip_inventory:
        inv = inventory(SRC / "qa.jsonl", exam)
        report["inventory_sizes"] = {k: len(v) for k, v in inv.items()}
        report["verbatim"] = verbatim_check(items, inv)
        report["ngram"] = ngram_overlap(items, inv)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items),
        encoding="utf-8",
    )
    rng = rng_for("review")
    review = review_sample(items, rng)
    (OUT / "review_sample.jsonl").write_text(
        "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in review),
        encoding="utf-8",
    )
    (OUT / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return report


def review_sample(items: list[Record], rng: random.Random, n: int = 60) -> list[Record]:
    """人工通读样本：每种风格、作答形式与题组至少一题，其余随机补足。"""
    picked: dict[str, Record] = {}
    for key in ("style", "answer_form", "robust_group", "system_variant"):
        values = sorted({i["metadata"][key] for i in items})
        for v in values:
            pool = [
                i for i in items if i["metadata"][key] == v and i["id"] not in picked
            ]
            if pool:
                choice = rng.choice(pool)
                picked[choice["id"]] = choice
    rest = [i for i in items if i["id"] not in picked]
    for item in rng.sample(rest, max(0, n - len(picked))):
        picked[item["id"]] = item
    return sorted(picked.values(), key=lambda i: i["id"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--skip-inventory",
        action="store_true",
        help="跳过训练清单 n-gram 检查（调试用）",
    )
    args = parser.parse_args(argv)
    report = build(force=args.force, skip_inventory=args.skip_inventory)
    brief = {k: report[k] for k in ("total", "gold_self_check") if k in report}
    brief["reverse"] = report["reverse_check"]["by_wrap"]
    print(json.dumps(brief, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
