"""robust_v1 的公共部件：路径与常量、题组名、草稿结构与各种作答形式的构造函数。"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from datagen.knowledge import robust_v1_text as T

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/knowledge/v0"
SRC = DATA / "merged_v5"
OUT = DATA / "robust_v1"
GAMEDB = ROOT / "gamedb/v0.111.0"
SEED = 20261117
GROUP_RECALL = "单点记忆"
GROUP_CALC = "会用:引擎计算"
GROUP_KC = "会用:关键词后果"
GROUP_TEO = "会用:结算顺序"
GROUP_SIMILAR = "会用:相近牌"
GROUP_DESC = "会用:牌面推导"
GROUP_MECH = "机制"
GROUP_BOSS = "首领"


def _h(*key: object) -> int:
    return int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:12], 16)


def rng_for(*key: object) -> random.Random:
    return random.Random(_h(SEED, *key))


def read_jsonl(path: Path) -> list[Record]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@cache
def gamedb(kind: str) -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((GAMEDB / f"{kind}.json").read_text(encoding="utf-8"))
    }


def en_name(category: str, entity: str | None) -> str | None:
    if not entity:
        return None
    record = (
        gamedb(category).get(entity)
        if category in ("cards", "relics", "potions", "monsters")
        else None
    )
    return record["name"]["eng"] if record else None


# ---------------------------------------------------------------- 草稿与作答形式


@dataclass
class Draft:
    sources: list[Record]
    group: str
    style: str
    form: str
    body: str
    gold: Any
    grading: Record
    instr: str
    language: str = "zh"
    answer_language: str = "zh"
    fact_spans: list[str] = field(default_factory=list)
    options_block: str = ""
    note: str = ""


def pick(rng: random.Random, seq: tuple[str, ...] | list[str]) -> str:
    return seq[rng.randrange(len(seq))]


def a_short(rng: random.Random, accepted: list[str], space: list[str] | None = None,
            instr: str | None = None) -> tuple[Record, str]:  # fmt: skip
    spec: Record = {"kind": "text", "wrapper": "plain", "accepted": accepted}
    if space:
        spec["answer_space"] = space
    return spec, instr or pick(rng, T.INSTR_SHORT)


def a_unit(rng: random.Random, unit: str) -> tuple[Record, str]:
    return {"kind": "number", "wrapper": "unit", "unit": unit}, pick(
        rng, T.INSTR_UNIT
    ).format(unit=unit)


def a_fill(
    rng: random.Random, kind: str = "number", accepted: list[str] | None = None
) -> tuple[Record, str]:
    spec: Record = {"kind": kind, "wrapper": "plain"}
    if accepted:
        spec["accepted"] = accepted
    return spec, pick(rng, T.INSTR_FILL)


def a_yes_no(
    rng: random.Random, words: tuple[str, str], instr: str | None = None
) -> tuple[Record, str]:
    spec = {"kind": "yes_no", "wrapper": "plain", "words": list(words)}
    return spec, instr or pick(rng, T.INSTR_YES_NO).format(yes=words[0], no=words[1])


def a_reason(rng: random.Random, spec: Record, what: str) -> tuple[Record, str]:
    return {**spec, "wrapper": "reason"}, pick(rng, T.INSTR_REASON).format(what=what)


def a_bracket(
    rng: random.Random, spec: Record, what: str, example: str
) -> tuple[Record, str]:
    return {**spec, "wrapper": "bracket"}, pick(rng, T.INSTR_BRACKET).format(
        what=what, example=example
    )


def a_json(
    rng: random.Random, spec: Record, key: str, placeholder: str
) -> tuple[Record, str]:
    return (
        {**spec, "wrapper": "json", "json_keys": [key]},
        pick(rng, T.INSTR_JSON).format(key=key, placeholder=placeholder),
    )


def a_kv(
    rng: random.Random, names: list[str], unit: str | None = None
) -> tuple[Record, str]:
    spec: Record = {"kind": "multi", "wrapper": "kv_lines"}
    if unit:
        spec["unit"] = unit
    return spec, pick(rng, T.INSTR_KV).format(names="、".join(f"“{n}”" for n in names))


def a_choice(
    rng: random.Random,
    gold_text: str,
    distractors: list[str],
    k: int,
    *,
    none_mode: str = "no",
) -> tuple[Record, str, str, str] | None:
    """乱序 k 选 1。none_mode：no＝不加“以上都不对”；extra＝加但不是答案；answer＝它就是答案。"""
    pool = [
        d for d in dict.fromkeys(distractors) if d != gold_text and d != T.NONE_OPTION
    ]
    if none_mode == "answer":
        need = k - 1
        if len(pool) < need:
            return None
        opts = rng.sample(pool, need)
        rng.shuffle(opts)
        opts.append(T.NONE_OPTION)
        gold_index = k - 1
    else:
        need = k - 1 - (1 if none_mode == "extra" else 0)
        if len(pool) < need:
            return None
        opts = [*rng.sample(pool, need), gold_text]
        rng.shuffle(opts)
        gold_index = opts.index(gold_text)
        if none_mode == "extra":
            opts.append(T.NONE_OPTION)
    label_sets = T.LABEL_SETS_5 if k == 5 else T.LABEL_SETS_3
    if any(re.fullmatch(r"[-+]?\d+", o) for o in opts):
        label_sets = tuple(x for x in label_sets if not x.startswith("①"))
    labels_src = pick(rng, label_sets)
    labels = list(labels_src[:k])
    layout = pick(rng, T.LAYOUTS)
    block = "\n".join(
        layout.format(label=lab, text=txt)
        for lab, txt in zip(labels, opts, strict=True)
    )
    spec: Record = {
        "kind": "choice",
        "wrapper": "plain",
        "labels": labels,
        "options": dict(zip(labels, opts, strict=True)),
    }
    instr = pick(rng, T.INSTR_CHOICE).format(labels="、".join(labels))
    return spec, instr, block, labels[gold_index]


def num_distractors(
    value: int, rng: random.Random, extra: list[int] | None = None
) -> list[str]:
    cands = [
        value + 1,
        value - 1,
        value + 2,
        value - 2,
        value + 3,
        value * 2,
        value // 2,
        value + 5,
        value - 4,
        value + 4,
    ]
    cands += extra or []
    cands = [c for c in dict.fromkeys(cands) if c != value and (value < 0 or c >= 0)]
    rng.shuffle(cands)
    return [str(c) for c in cands]


# ---------------------------------------------------------------- 名称与措辞


def up_word(up: bool | None, rng: random.Random, *, place: str = "pre") -> str:
    if up is None:
        return ""
    if place == "pre":
        return pick(
            rng,
            ("升级过的", "升级后的", "已经升级的")
            if up
            else ("没升级的", "未升级的", "原版的"),
        )
    return pick(
        rng, ("（升级后）", "（已升级）", "+") if up else ("（未升级）", "（没升级）")
    )


def up_en(up: bool | None) -> str:
    return "an upgraded " if up else ("an unupgraded " if up is False else "")


def up_of(text: str) -> bool | None:
    if re.search(r"升级后|已升级|升级过", text):
        return True
    if re.search(r"未升级|没升级|原版", text):
        return False
    return None
