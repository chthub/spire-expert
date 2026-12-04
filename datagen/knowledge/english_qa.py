"""第一批（卡牌、遗物、药水、敌人数值）中文问答的纯英文对照与英文小题库。

- 英文文本只取模拟器自带的官方英文：名称、效果描述取 ``gamedb/v0.111.0`` 的 ``name.eng``／``desc.eng``，
  关键词取引擎关键词名（Exhaust、Ethereal、Innate、Retain、Sly、Eternal、Unplayable），
  分类取数据库枚举（角色、稀有度、类型、目标）；数值与中文问答同源（``full_v2/facts.jsonl`` 的同一事实）。
  敌人的“效果／介绍”取 facts 里与中文同源的英文数值描述。不做机器翻译。
- 训练问答与中文第一批问答一一对应：每条中文问答（``origin=full_v2/qa.jsonl``，支持的题型）生成一条
  英文问答，实体、版本、事实、进阶、答案格式相同，问法用英文模板轮换。无官方英文来源的题型
  （手写应用题、隐藏机制、单点题、目标选择）不生成。
- 英文题库 ``exam_en.jsonl`` 约1000题：属性与反查四选一、数值、关键词四选一，问法与训练模板不重复。
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from functools import cache
from pathlib import Path
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.111.0"
FACTS = ROOT / "data/knowledge/v0/full_v2/facts.jsonl"
SYSTEM = (
    "You know Slay the Spire 2 v0.111.0 well. Answer concisely in English. "
    "Numbers mean the printed value with no other modifiers unless the question gives conditions."
)
EXAM_SYSTEM = {
    "choice": 'Closed-book question about Slay the Spire 2 v0.111.0. Output only a complete JSON object: {"answer": "option letter"}. No explanation.',
    "number": 'Closed-book question about Slay the Spire 2 v0.111.0. Numbers mean the printed value with no other modifiers. Output only a complete JSON object: {"answer": number}. No explanation.',
}
CHARACTER_EN = {
    "ironclad": "Ironclad",
    "silent": "Silent",
    "defect": "Defect",
    "regent": "Regent",
    "necrobinder": "Necrobinder",
    "colorless": "Colorless",
    "shared": "Shared",
    "event": "Event",
    "curse": "Curse",
    "status": "Status",
    "token": "Token",
    "quest": "Quest",
}
KEYWORD_ORDER = (
    "Exhaust",
    "Ethereal",
    "Innate",
    "Retain",
    "Sly",
    "Eternal",
    "Unplayable",
)


def _rng(*key: object) -> random.Random:
    return random.Random(
        int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16)
    )


@cache
def facts() -> dict[tuple[str, str], Record]:
    out = {}
    with FACTS.open() as handle:
        for line in handle:
            r = json.loads(line)
            out[(r["category"], r["id"].split("/")[-1])] = r
    return out


@cache
def gamedb(kind: str) -> dict[str, Record]:
    rows = json.loads((ROOT / f"gamedb/{VERSION}/{kind}.json").read_text())
    return {r["id"]: r for r in rows}


@cache
def _name_counts(category: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in gamedb(category).values():
        out[row["name"]["eng"]] = out.get(row["name"]["eng"], 0) + 1
    return out


def name_en(category: str, entity: str) -> str:
    """同名实体（如各角色的 Defend）加角色前缀，与中文“铁甲战士的防御”对应。"""
    row = gamedb(category)[entity]
    name = str(row["name"]["eng"])
    if _name_counts(category)[name] > 1 and row.get("character"):
        who = CHARACTER_EN.get(str(row["character"]), str(row["character"]).title())
        return f"{who}'s {name}"
    return name


@cache
def zh_to_en(category: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for entity, row in gamedb(category).items():
        out.setdefault(row["name"]["zhs"], entity)
    return out


def clean(text: str) -> str:
    text = re.sub(r"\[/?[a-z_]+\]", "", text)
    return re.sub(r"\s*\n\s*", " ", text).strip()


def desc_en(category: str, entity: str, upgraded: bool = False) -> str | None:
    if category == "monsters":
        rec = facts().get((category, entity))
        return clean(rec["descriptions"]["eng"]["base"]) if rec else None
    desc = gamedb(category)[entity].get("desc", {}).get("eng")
    if isinstance(desc, dict):
        desc = desc.get("upgraded" if upgraded else "base")
    return clean(desc) if desc else None


def target_en(value: str | None) -> str:
    if not value or value == "None":
        return "No target"
    return re.sub(r"(?<!^)(?=[A-Z])", " ", value)


def attr_value(category: str, entity: str, attr: str) -> str | None:
    row = gamedb(category)[entity]
    if attr == "character":
        if category == "monsters":
            return "Any character"
        key = row.get("character") or row.get("pool")
        return CHARACTER_EN.get(str(key), str(key).title()) if key else None
    if attr == "rarity":
        return row.get("rarity")
    if attr == "type":
        if category == "monsters":
            return {"Boss": "Boss", "Elite": "Elite enemy", "Normal": "Normal enemy"}[
                row["type"]
            ]
        return row.get("type")
    if attr == "target":
        return target_en(row.get("target"))
    return None


ATTR_ZH = {
    "所属角色": "character",
    "稀有度": "rarity",
    "类型": "type",
    "目标": "target",
}
KIND_EN = {"cards": "card", "relics": "relic", "potions": "potion", "monsters": "enemy"}


def _a(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def identity_sentence(category: str, entity: str) -> str:
    n = name_en(category, entity)
    row = gamedb(category)[entity]
    if category == "cards":
        who = attr_value(category, entity, "character")
        owner = (
            ""
            if who in (None, "Colorless", "Curse", "Status", "Event", "Token", "Quest")
            else f" for the {who}"
        )
        return f"{n} is {_a(row['rarity'])} {row['rarity']} {row['type']} card{owner}."
    if category == "monsters":
        return f"{n} is a{'n' if attr_value(category, entity, 'type') == 'Elite enemy' else ''} {attr_value(category, entity, 'type')}."
    return f"{n} is {_a(row['rarity'])} {row['rarity']} {KIND_EN[category]}."


# ---------------------------------------------------------------- 答案格式

FORMAT_SUFFIX = {
    "number": "Answer with the number only.",
    "json": 'Reply with a JSON object whose only key is "answer".',
    "boolean": "Answer Yes or No only.",
    "choice": "Answer with the letter only: A. Yes; B. No.",
    "name": "Answer with the name only.",
}


def shaped(question: str, natural: str, value: Any, fmt: str | None) -> tuple[str, str]:
    """按中文条目的答案格式给出英文问法与答案。"""
    if fmt in (None, "natural") or fmt not in FORMAT_SUFFIX:
        return question, natural
    if fmt == "boolean":
        return f"{question}\n{FORMAT_SUFFIX[fmt]}", "Yes" if value else "No"
    if fmt == "choice":
        return f"{question}\n{FORMAT_SUFFIX[fmt]}", "A" if value else "B"
    if fmt == "json":
        return f"{question}\n{FORMAT_SUFFIX[fmt]}", json.dumps(
            {"answer": value}, ensure_ascii=False
        )
    return f"{question}\n{FORMAT_SUFFIX[fmt]}", str(value)


def pick(key: str, templates: tuple[str, ...], **kw: Any) -> str:
    return _rng("en", key).choice(templates).format(**kw)


def variant_of(question: str, fact_variants: list[str | None]) -> bool:
    if "upgraded" in fact_variants:
        return True
    if "base" in fact_variants:
        return False
    return "升级后" in question or "升级过" in question or "强化后" in question


def up_text(upgraded: bool) -> str:
    return " (upgraded)" if upgraded else ""


NUMBER_LABEL = {
    "base_cost": (
        "energy cost",
        "Without other modifiers, how much Energy does {n}{u} cost?",
        "{n}{u} costs {v} Energy.",
    ),
    "star_cost": (
        "star cost",
        "Without other modifiers, how many Stars does {n}{u} cost?",
        "{n}{u} costs {v} Stars.",
    ),
    "base_damage": (
        "base damage",
        "What is the base damage value of {n}{u}?",
        "The base damage of {n}{u} is {v}.",
    ),
    "base_block": (
        "base Block",
        "What is the base Block value of {n}{u}?",
        "The base Block of {n}{u} is {v}.",
    ),
}


def english_row(row: Record) -> Record | None:
    m = row["metadata"]
    if m.get("origin") != "full_v2/qa.jsonl":
        return None
    category, entity, qtype = (
        m.get("category"),
        m.get("entity_id"),
        m.get("question_type"),
    )
    if category not in KIND_EN or not entity or entity not in gamedb(category):
        return None
    rec = facts().get((category, entity))
    question_zh = row["prompt"][1]["content"]
    idx = m.get("fact_indices") or []
    fs = [rec["facts"][i] for i in idx] if rec else []
    variants = [f.get("variant") for f in fs]
    n = name_en(category, entity)
    key = row["id"]
    fmt = m.get("answer_format")
    value = m.get("answer_value")
    q = a = None
    if qtype == "attribute":
        hit = re.search(r"(所属角色|稀有度|类型|目标)", question_zh)
        if not hit:
            return None
        attr = ATTR_ZH[hit.group(1)]
        v = attr_value(category, entity, attr)
        if v is None:
            return None
        q = pick(
            key,
            {
                "character": (
                    "Which character does {n} belong to?",
                    "{n} is part of which character's pool?",
                    "Whose {k} is {n}?",
                ),
                "rarity": (
                    "What is the rarity of {n}?",
                    "How rare is {n}?",
                    "Which rarity tier is {n}?",
                ),
                "type": (
                    "What type is {n}?",
                    "What kind of {k} is {n}?",
                    "Classify {n}: what type is it?",
                ),
                "target": (
                    "What does {n} target?",
                    "Who or what can {n} be aimed at?",
                    "What is the target type of {n}?",
                ),
            }[attr],
            n=n
            + (
                up_text(True)
                if "升级后" in question_zh
                else " (unupgraded)"
                if "未升级" in question_zh
                else ""
            ),
            k=KIND_EN[category],
        )
        q, a = shaped(q, f"The {attr} of {n} is {v}.", v, fmt)
    elif qtype == "identity":
        q = pick(
            key,
            (
                "What is {n} in Slay the Spire 2?",
                "Tell me what {n} is.",
                "What kind of game object is {n}?",
            ),
            n=n,
        )
        q, a = shaped(q, identity_sentence(category, entity), n, None)
    elif qtype == "introduction":
        d = desc_en(category, entity)
        if not d:
            return None
        q = pick(
            key,
            (
                "Introduce {n} to a new player.",
                "Give a newcomer a short overview of {n}.",
                "Describe {n} for someone who just started playing.",
            ),
            n=n,
        )
        a = f"{identity_sentence(category, entity)} {d}"
    elif qtype == "effect":
        up = variant_of(question_zh, variants)
        d = desc_en(category, entity, up)
        if not d:
            return None
        q = pick(
            key,
            (
                "What does {n}{u} do?",
                "Explain the effect of {n}{u}.",
                "What is the effect text of {n}{u}?",
            ),
            n=n,
            u=up_text(up),
        )
        a = d
    elif qtype == "upgrade_effect":
        b, u = desc_en(category, entity, False), desc_en(category, entity, True)
        if not b or not u:
            return None
        q = pick(
            key,
            (
                "What changes when {n} is upgraded?",
                "Compare {n} before and after upgrading.",
                "How does upgrading {n} change its effect?",
            ),
            n=n,
        )
        a = f"Before upgrade: {b} After upgrade: {u}"
    elif qtype == "keywords":
        up = variant_of(question_zh, variants)
        flags = [k for k in KEYWORD_ORDER if k in (fs[0]["value"] if fs else [])]
        q = pick(
            key,
            (
                "What keywords does {n}{u} have?",
                "List the keywords on {n}{u}.",
                "Which keywords are printed on {n}{u}?",
            ),
            n=n,
            u=up_text(up),
        )
        a = ", ".join(flags) if flags else "None. It has no keywords."
    elif qtype in ("rule", "unplayable"):
        if not fs:
            return None
        f0 = fs[0]
        up = f0.get("variant") == "upgraded"
        if f0["key"] == "is_x_cost":
            val = bool(f0["value"])
            q = pick(
                key,
                (
                    "Is {n}{u} an X-cost card?",
                    "Does {n}{u} use X cost?",
                    "Is the cost of {n}{u} X?",
                ),
                n=n,
                u=up_text(up),
            )
            nat = f"{'Yes' if val else 'No'}, {n}{up_text(up)} {'is' if val else 'is not'} an X-cost card."
        elif f0["key"] == "unplayable":
            val = bool(f0["value"])
            q = pick(
                key,
                (
                    "Is {n}{u} Unplayable?",
                    "Does {n}{u} have the Unplayable restriction?",
                    "Is {n}{u} a card you cannot play?",
                ),
                n=n,
                u=up_text(up),
            )
            nat = f"{'Yes' if val else 'No'}, {n}{up_text(up)} {'is' if val else 'is not'} Unplayable."
        elif f0["key"] == "flags":
            val = "Unplayable" not in f0["value"]
            q = pick(
                key,
                (
                    "Can {n}{u} be played like a normal card?",
                    "Is it possible to play {n}{u}?",
                    "Can you play {n}{u} from your hand?",
                ),
                n=n,
                u=up_text(up),
            )
            nat = f"{'Yes' if val else 'No'}. " + (
                "It has no Unplayable restriction." if val else "It is Unplayable."
            )
        else:
            return None
        q, a = shaped(q, nat, val, fmt)
    elif qtype == "number":
        if not fs:
            return None
        f0 = fs[0]
        if category == "monsters":
            asc = f0.get("ascension")
            label = {
                "hp_min": "minimum starting HP",
                "hp_max": "maximum starting HP",
                "initial_block": "starting Block",
            }.get(f0["key"])
            if label is None:
                return None
            q = pick(
                key,
                (
                    "At Ascension {a}, what is the {l} of {n}?",
                    "What is {n}'s {l} at Ascension {a}?",
                    "On Ascension {a}, how much is the {l} of {n}?",
                ),
                a=asc,
                l=label,
                n=n,
            )
            q, a = shaped(
                q,
                f"At Ascension {asc}, the {label} of {n} is {f0['value']}.",
                f0["value"],
                fmt,
            )
        else:
            spec = NUMBER_LABEL.get(f0["key"])
            if spec is None or not isinstance(f0["value"], int):
                return None
            up = f0.get("variant") == "upgraded"
            v = f0["value"]
            if f0["key"] == "base_cost" and v < 0:
                return None
            q = spec[1].format(n=n, u=up_text(up))
            q = _rng("en-num", key).choice(
                (q, q.replace("Without other modifiers, ", ""), q)
            )
            q, a = shaped(q, spec[2].format(n=n, u=up_text(up), v=v), v, fmt)
    elif qtype == "upgrade":
        if len(fs) != 2:
            return None
        base, upg = fs[0], fs[1]
        spec = NUMBER_LABEL.get(base["key"])
        if spec is None:
            return None
        d = upg["value"] - base["value"]
        q = pick(
            key,
            (
                "How does the {l} of {n} change when upgraded?",
                "Upgrading {n}: what happens to its {l}?",
                "By how much does {n}'s {l} change after an upgrade?",
            ),
            l=spec[0],
            n=n,
        )
        a = f"Upgrade difference = {upg['value']} - {base['value']} = {d}.\nBefore upgrade: {base['value']}; after upgrade: {upg['value']}.\n{d}"
    elif qtype == "reverse":
        names = re.findall(r"只考虑(.+?)。", question_zh)
        if not names:
            return None
        options = [zh_to_en(category).get(x) for x in re.split(r"、", names[0])]
        if any(o is None for o in options) or entity not in options:
            return None
        d = desc_en(str(category), str(entity))
        if not d:
            return None
        listed = ", ".join(name_en(category, o) for o in options if o)
        q = pick(
            key,
            (
                "Considering only {o}: which one has this effect? {d}",
                "Among {o}, which {k} reads: {d}",
                "Out of {o}, pick the {k} whose effect is: {d}",
            ),
            o=listed,
            d=d,
            k=KIND_EN[category],
        )
        q, a = shaped(q, f"{n}. Its effect is: {d}", n, fmt)
    elif qtype in ("hp_range", "hp_values", "hp_boundary", "hp_change"):
        by_asc: dict[int, dict[str, Any]] = {}
        for f in fs:
            by_asc.setdefault(f.get("ascension"), {})[f["key"]] = f["value"]
        ascs = sorted(by_asc)
        if qtype == "hp_range":
            asc = ascs[0]
            lo, hi = by_asc[asc]["hp_min"], by_asc[asc]["hp_max"]
            q = pick(
                key,
                (
                    "At Ascension {a}, what range is {n}'s starting HP in?",
                    "What starting HP range does {n} have at Ascension {a}?",
                    "When {n} appears at Ascension {a}, between which values is its HP?",
                ),
                a=asc,
                n=n,
            )
            a = f"Its starting HP is between {lo} and {hi}, inclusive."
        elif qtype == "hp_values":
            asc = ascs[0]
            vals = by_asc[asc]["hp_values"]
            q = pick(
                key,
                (
                    "List every possible starting HP of {n} at Ascension {a}.",
                    "At Ascension {a}, which starting HP values can {n} have?",
                    "Give all starting HP values {n} can roll at Ascension {a}.",
                ),
                a=asc,
                n=n,
            )
            a = "Possible starting HP values: " + ", ".join(map(str, vals)) + "."
        elif qtype == "hp_boundary":
            asc = ascs[0]
            nums = [int(x) for x in re.findall(r"\d+", question_zh.split("\n")[0])]
            cands = [x for x in nums if x != asc]
            if not cands:
                return None
            cand = cands[-1]
            lo, hi = by_asc[asc]["hp_min"], by_asc[asc]["hp_max"]
            val = lo <= cand <= hi
            if bool(value) != val:
                return None
            q = pick(
                key,
                (
                    "At Ascension {a}, can {n} start a fight with exactly {c} HP?",
                    "Is {c} a possible starting HP for {n} at Ascension {a}?",
                    "Could {n} spawn with {c} HP on Ascension {a}?",
                ),
                a=asc,
                n=n,
                c=cand,
            )
            q, a = shaped(
                q,
                f"{'Yes' if val else 'No'}. At Ascension {asc} its starting HP ranges from {lo} to {hi}.",
                val,
                fmt,
            )
        else:
            if len(ascs) != 2:
                return None
            a0, a1 = ascs
            h0, h1 = by_asc[a0], by_asc[a1]
            d = h1["hp_max"] - h0["hp_max"]
            q = pick(
                key,
                (
                    "How does {n}'s starting HP range change from Ascension {a} to Ascension {b}?",
                    "Going from Ascension {a} to {b}, what happens to {n}'s starting HP range?",
                    "Compare {n}'s starting HP range at Ascension {a} and Ascension {b}.",
                ),
                a=a0,
                b=a1,
                n=n,
            )
            a = f"Max HP difference = {h1['hp_max']} - {h0['hp_max']} = {d}.\nThe range goes from {h0['hp_min']}–{h0['hp_max']} to {h1['hp_min']}–{h1['hp_max']}.\n{d}"
    else:
        return None
    if q is None or a is None:
        return None
    return {
        "id": "merged_v4/en/" + row["id"],
        "sample_type": "qa",
        "loss_mode": "completion_only",
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": q},
        ],
        "completion": [{"role": "assistant", "content": a}],
        "metadata": {
            "game_version": VERSION,
            "template_split": "train",
            "source_class": "english",
            "origin": "merged_v4/english",
            "language": "en",
            "zh_pair_id": row["id"],
            "category": category,
            "entity_id": entity,
            "question_type": qtype,
            "answer_format": fmt,
        },
    }


def english_rows(qa: list[Record]) -> list[Record]:
    return [r for r in (english_row(row) for row in qa) if r is not None]


# ---------------------------------------------------------------- 英文题库

EXAM_ATTR_TEMPLATES = {
    "character": "In Slay the Spire 2, {n} belongs to which character?",
    "rarity": "Pick the rarity of {n}.",
    "type": "{n} falls under which type?",
    "target": "Which target type does {n} use?",
}


def _choice_item(
    item_id: str, question: str, correct: str, pool: list[str], meta: Record, seed: str
) -> Record | None:
    others = sorted({p for p in pool if p != correct})
    if len(others) < 3:
        return None
    rng = _rng(seed)
    opts = [correct, *rng.sample(others, 3)]
    rng.shuffle(opts)
    choices = dict(zip("ABCD", opts, strict=True))
    return {
        "id": item_id,
        "question": question,
        "choices": choices,
        "answer": next(k for k, v in choices.items() if v == correct),
        "system_prompt": EXAM_SYSTEM["choice"],
        "metadata": {
            "game_version": VERSION,
            "template_split": "exam",
            "language": "en",
            "exam_skill": "recall",
            **meta,
        },
    }


def exam_en(excluded: frozenset[str], target: int = 1000) -> list[Record]:
    """属性、反查、关键词四选一与数值题；问法与训练模板不重复。"""
    items: list[Record] = []
    rng = random.Random(20261124)
    cats = ("cards", "relics", "potions", "monsters")
    entities = {
        c: sorted(e for e in gamedb(c) if e not in excluded and (c, e) in facts())
        for c in cats
    }
    # 属性
    for c in cats:
        for attr in ("character", "rarity", "type", "target"):
            if c != "cards" and attr == "target":
                continue
            if c == "monsters" and attr == "character":
                continue
            pool = [v for e in entities[c] if (v := attr_value(c, e, attr))]
            for e in rng.sample(
                entities[c],
                min(
                    len(entities[c]),
                    {"cards": 80, "relics": 45, "potions": 25, "monsters": 45}[c],
                ),
            ):
                v = attr_value(c, e, attr)
                if not v:
                    continue
                it = _choice_item(
                    f"en/exam/attribute/{c}/{e}/{attr}",
                    EXAM_ATTR_TEMPLATES[attr].format(n=name_en(c, e)),
                    v,
                    pool,
                    {"category": c, "entity_id": e, "question_type": "attribute"},
                    f"att{c}{e}{attr}",
                )
                if it:
                    items.append(it)
    # 反查
    for c in ("cards", "relics", "potions"):
        names = [name_en(c, e) for e in entities[c]]
        for e in rng.sample(
            entities[c],
            min(len(entities[c]), {"cards": 90, "relics": 60, "potions": 30}[c]),
        ):
            d = desc_en(c, e)
            if not d:
                continue
            it = _choice_item(
                f"en/exam/reverse/{c}/{e}",
                f'This text appears on which {KIND_EN[c]}? "{d}"',
                name_en(c, e),
                names,
                {"category": c, "entity_id": e, "question_type": "reverse"},
                f"rev{c}{e}",
            )
            if it:
                items.append(it)
    # 关键词（单个或无）
    kw_pool = ["None", *KEYWORD_ORDER]
    for e in rng.sample(entities["cards"], 120):
        flags = [k for k in KEYWORD_ORDER if k in gamedb("cards")[e]["keywords"]]
        if len(flags) > 1:
            continue
        v = flags[0] if flags else "None"
        it = _choice_item(
            f"en/exam/keywords/cards/{e}",
            f"Unupgraded {name_en('cards', e)} carries which keyword (or None)?",
            v,
            kw_pool,
            {"category": "cards", "entity_id": e, "question_type": "keywords"},
            f"kw{e}",
        )
        if it:
            items.append(it)
    # 数值
    for e in rng.sample(entities["cards"], 180):
        row = gamedb("cards")[e]
        cost = row.get("cost")
        if not isinstance(cost, int) or cost < 0 or row.get("x_cost"):
            continue
        items.append(
            {
                "id": f"en/exam/number/cards/{e}/cost",
                "question": f"Unupgraded {name_en('cards', e)}: what is its printed Energy cost?",
                "answer": cost,
                "system_prompt": EXAM_SYSTEM["number"],
                "metadata": {
                    "game_version": VERSION,
                    "template_split": "exam",
                    "language": "en",
                    "exam_skill": "recall",
                    "category": "cards",
                    "entity_id": e,
                    "question_type": "number",
                },
            }
        )
    for e in rng.sample(entities["monsters"], min(100, len(entities["monsters"]))):
        rec = facts()[("monsters", e)]
        asc = rng.choice([0, 5, 10])
        lows = [
            f["value"]
            for f in rec["facts"]
            if f["key"] == "hp_min" and f.get("ascension") == asc
        ]
        if not lows:
            continue
        items.append(
            {
                "id": f"en/exam/number/monsters/{e}/hp_min/{asc}",
                "question": f"Lowest HP {name_en('monsters', e)} can spawn with on Ascension {asc}?",
                "answer": lows[0],
                "system_prompt": EXAM_SYSTEM["number"],
                "metadata": {
                    "game_version": VERSION,
                    "template_split": "exam",
                    "language": "en",
                    "exam_skill": "recall",
                    "category": "monsters",
                    "entity_id": e,
                    "question_type": "number",
                },
            }
        )
    rng.shuffle(items)
    items = sorted(items[:target], key=lambda i: i["id"])
    for item in items:
        item["category"] = item["metadata"]["category"]
        item["entity_id"] = item["metadata"]["entity_id"]
        item["question_type"] = item["metadata"]["question_type"]
    return items
