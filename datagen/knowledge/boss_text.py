"""首领／精英机制专题的文字层：名称、招式效果自动描述、核对行，以及每个遭遇的机制讲解、问答与题库。

所有数值取自 ``boss_cases`` 的原生对局实测（``o["0"]``／``o["10"]`` 为进阶0／10）；
``Check`` 记录“源码依据的预期值”与“引擎实测值”，不一致的进入一览的“请确认”与报告。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from datagen.knowledge import terminology as T

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.111.0"
SRC = "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/monsters/"
CORE = "third_party/spire-mentor/sts2-rs/crates/sts2-core/src/"


@cache
def _db(kind: str) -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / f"gamedb/{VERSION}/{kind}.json").read_text())
    }


def snake(kind: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", kind).upper()


def mname(kind: str) -> str:
    """敌人名按 id 从术语表取（残杀千足虫各段、实验体的称呼见 terminology）。"""
    try:
        return T.monster_name(kind)
    except KeyError:
        row = _db("monsters").get(snake(kind))
        return row["name"]["zhs"] if row else kind


MOVE_ALIAS = {
    "THRASH_1": "THRASH",
    "THRASH_2": "THRASH_MOVE_2",
    "ZOOM_MOVE": "ZOOM",
    "FIRST_POWER_SHIELD": "POWER_SHIELD",
    "BOMB": "MAGIC_BOMB",
    "INITIAL_SLEEP": "SLEEP",
    "ThrashMove": "THRASH",
    "YOURE_MINE_MOVE": "YOU_ARE_MINE",
    "TACKLE_1": "STRONG_TACKLE",
}
# 引擎里“本回合不行动”的状态（游戏里没有招式标题），按意图写。
NOT_ACTING = {"STUN", "WAKE_UP_MOVE", "SPAWNED_MOVE"}


def db_move_id(move: str) -> str:
    m = MOVE_ALIAS.get(move, move)
    m = MOVE_ALIAS.get(m, m)
    return (
        m[: -len("_MOVE")]
        if m.endswith("_MOVE") and m not in ("WAKE_UP_MOVE", "SPAWNED_MOVE")
        else m
    )


def mv(kind: str, move: str | None) -> str:
    """招式称呼：有标题用标题（terminology.move_label），无标题写“无名称的行动（意图与效果）”。"""
    if not move:
        return "（无）"
    mid = db_move_id(move)
    if mid in NOT_ACTING:
        return "不行动（" + {"STUN": "被击晕", "WAKE_UP_MOVE": "苏醒", "SPAWNED_MOVE": "刚生成"}[mid] + "）"  # 术语扫描：非名称
    return T.move_label(snake(kind), move)


def mvq(kind: str, move: str | None) -> str:
    """嵌在句子里的招式：有标题加书名号「」，无标题直接写描述。"""
    name = mv(kind, move)
    return name if name.startswith(("无名称的行动", "不行动", "（")) else f"「{name}」"


def db_move(kind: str, move: str) -> Record | None:
    row = _db("monsters").get(snake(kind)) or {}
    mid = db_move_id(move)
    return next((x for x in row.get("moves", []) if x["id"] == mid), None)


def pw(pid: str) -> str:
    row = _db("powers").get(pid)
    return row["name"]["zhs"] if row else pid


def cd(card: str) -> str:
    row = _db("cards").get(re.sub(r"_(CARD|STATUS)$", "", card))
    return row["name"]["zhs"] if row else card


def asc_pair(a: Any, b: Any, unit: str = "") -> str:
    """进阶0与10的值：相同只写一个，不同写“x（进阶10为y）”。"""
    return f"{a}{unit}" if a == b else f"{a}{unit}（进阶10为{b}{unit}）"


# ---------------------------------------------------------------- 结构


@dataclass
class Check:
    item: str
    source: str
    expected: Any
    observed: Any

    @property
    def ok(self) -> bool:
        return self.expected == self.observed


@dataclass
class Feature:
    text: str
    origin: str  # 用户指出／源码发现
    verdict: str  # 一致／不一致／未能触发


@dataclass
class Sec:
    enc: str
    title: str
    act: str
    room: str
    summary: str = ""
    features: list[Feature] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    moves: list[str] = field(default_factory=list)
    cycle: list[str] = field(default_factory=list)
    confirm: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    qa: list[Record] = field(default_factory=list)
    exam: list[Record] = field(default_factory=list)
    samples: list[tuple[str, str]] = field(default_factory=list)
    handpicked: list[tuple[str, str, str]] = field(default_factory=list)

    def check(self, item: str, source: str, expected: Any, observed: Any) -> bool:
        c = Check(item, source, expected, observed)
        self.checks.append(c)
        return c.ok

    def feat(self, text: str, origin: str, ok: bool | None) -> None:
        self.features.append(
            Feature(
                text, origin, "未能触发" if ok is None else ("一致" if ok else "不一致")
            )
        )

    def q(
        self,
        sit: str,
        questions: Iterable[str],
        answer: str,
        qtype: str,
        sample: bool = False,
        short: Any = None,
    ) -> None:
        for i, qq in enumerate(questions):
            row = {"sit": sit, "q": qq, "a": answer, "qtype": qtype, "n": i}
            if short is not None:
                row["short"] = short
            self.qa.append(row)
        if sample:
            self.samples.append(
                (
                    next(iter(questions))
                    if not isinstance(questions, list)
                    else questions[0],
                    answer,
                )
            )

    def x(
        self,
        sit: str,
        question: str,
        answer: Any,
        qtype: str,
        choices: dict[str, str] | None = None,
    ) -> None:
        self.exam.append(
            {"sit": sit, "q": question, "a": answer, "qtype": qtype, "choices": choices}
        )


def A(o: Record, asc: int) -> Record:
    return o[str(asc)]


def choice4(correct: str, wrong: Iterable[str], key: int) -> tuple[dict[str, str], str]:
    """四选一：正确项位置按 key 轮换，干扰项去重。"""
    ws = [w for w in dict.fromkeys(wrong) if w != correct][:3]
    if len(ws) < 3:
        raise ValueError(f"干扰项不足：{correct} {ws}")
    pos = key % 4
    opts = ws[:pos] + [correct] + ws[pos:]
    letters = "ABCD"
    return {letters[i]: t for i, t in enumerate(opts)}, letters[pos]


# ---------------------------------------------------------------- 招式自动描述与数据库核对

CARD_PILE = {
    ("Vantom", "DISMEMBER"): "弃牌堆",
    ("SoulFysh", "BECKON"): "抽牌堆（随机位置）和弃牌堆各1张",
    ("SoulFysh", "GAZE"): "弃牌堆",
    ("TheInsatiable", "LIQUIFY_GROUND"): "抽牌堆（随机位置）3张、弃牌堆3张",
    ("Aeonglass", "INCREASING_INTENSITY_MOVE"): "弃牌堆",
    ("PhrogParasite", "INFECT"): "弃牌堆",
    ("MechaKnight", "FLAMETHROWER"): "手牌",
    ("TestSubject", "BURNING_GROWL"): "弃牌堆",
    ("Wriggler", "WRIGGLE"): "弃牌堆",
}
SKIP_SELF = {
    "SANDPIT",
    "ASLEEP",
    "PLATING",
    "INTANGIBLE",
    "VIGOR",
    "SLIPPERY",
    "PERSONAL_HIVE",
}


def _attack(tele: list[Record]) -> tuple[int, int] | None:
    for i in tele:
        if i.get("kind") in ("Attack", "DeathBlow") and i.get("amount") is not None:
            return int(i["amount"]), int(i.get("times") or 1)
    return None


def describe(
    kind: str, move: str, m0: Record | None, m10: Record | None, extra: str = ""
) -> str:
    """一个招式的完整效果（进阶0，括注进阶10差异）。"""
    m10 = m10 or m0
    m0 = m0 or m10
    if m0 is None or m10 is None:
        return f"{mvq(kind, move)}：{extra or '（未观测到）'}"
    parts: list[str] = []
    a0, a10 = _attack(m0["tele"]), _attack(m10["tele"])
    if a0 and a10:
        if a0[1] > 1 or a10[1] > 1:
            parts.append(
                f"攻击{asc_pair(a0[0], a10[0], '点')}×{asc_pair(a0[1], a10[1], '段')}"
            )
        else:
            parts.append(f"攻击{asc_pair(a0[0], a10[0], '点')}")
    b0, b10 = m0.get("self_block") or 0, m10.get("self_block") or 0
    if (b0 or b10) and (kind, move) not in (("LagavulinMatriarch", "SLEEP"),):
        parts.append(f"自身获得{asc_pair(b0, b10, '点')}格挡")
    pp0, pp10 = m0.get("player_powers") or {}, m10.get("player_powers") or {}
    for p in sorted(set(pp0) | set(pp10)):
        x0, x10 = pp0.get(p, (0, 0)), pp10.get(p, (0, 0))
        d0, d10 = x0[1] - x0[0], x10[1] - x10[0]
        if p in ("STRENGTH", "DEXTERITY") and d0 < 0:
            parts.append(f"你失去{asc_pair(-d0, -d10, '点')}{pw(p)}")
        elif d0 > 0 or d10 > 0:
            parts.append(f"给你{asc_pair(d0, d10, '层')}{pw(p)}")
    sp0, sp10 = m0.get("self_powers") or {}, m10.get("self_powers") or {}
    for p in sorted(set(sp0) | set(sp10)):
        if p in SKIP_SELF:
            continue
        x0, x10 = sp0.get(p, (0, 0)), sp10.get(p, (0, 0))
        d0, d10 = x0[1] - x0[0], x10[1] - x10[0]
        if d0 > 0 or d10 > 0:
            parts.append(
                f"自身获得{asc_pair(d0, d10, '层' if p != 'STRENGTH' else '点')}{pw(p)}"
            )
    c0, c10 = m0.get("cards_total") or {}, m10.get("cards_total") or {}
    for c in sorted(set(c0) | set(c10)):
        where = CARD_PILE.get((kind, move), "")
        parts.append(
            f"塞入{asc_pair(c0.get(c, 0), c10.get(c, 0), '张')}「{cd(c)}」"
            + (f"（{where}）" if where else "")
        )
    if extra:
        parts.append(extra)
    if not parts:
        parts.append("不攻击，无其他效果")
    return f"{mvq(kind, move)}：" + "；".join(parts)


def db_checks(sec: Sec, o: Record, kind: str, skip: Iterable[str] = ()) -> None:
    """招式伤害、段数、格挡与数据库定义逐项核对（引擎意图值为准）。"""
    for asc in (0, 10):
        moves = A(o, asc)["moves"]
        for key, m in moves.items():
            k, move = key.split("|")
            if k != kind or move in skip:
                continue
            d = db_move(kind, move)
            if d is None:
                continue
            a = _attack(m["tele"])
            dmg = d.get("damage") or None
            if dmg and a:
                want = (
                    dmg["normal"]
                    if asc == 0 or dmg.get("ascension") is None
                    else dmg["ascension"]
                )
                sec.check(
                    f"{mname(kind)}{mvq(kind, move)}进阶{asc}伤害",
                    "gamedb monsters.json 招式定义",
                    want,
                    a[0],
                )
                hc = (
                    dmg.get("hit_count_ascension")
                    if asc == 10 and dmg.get("hit_count_ascension")
                    else dmg.get("hit_count")
                )
                if hc and (asc == 0 or dmg.get("hit_count_ascension")):
                    sec.check(
                        f"{mname(kind)}{mvq(kind, move)}进阶{asc}段数",
                        "gamedb monsters.json 招式定义",
                        hc,
                        a[1],
                    )
            if d.get("block") and asc == 0:
                sec.check(
                    f"{mname(kind)}{mvq(kind, move)}格挡",
                    "gamedb monsters.json 招式定义",
                    d["block"],
                    m.get("self_block"),
                )


def cycle_names(kind: str, seq: list[str]) -> str:
    return " → ".join(mv(kind, x) for x in seq)


def seq_of(o: Record, asc: int, idx: int) -> list[list[str]]:
    s = A(o, asc)["seqs"]
    key = next(k for k in s if k.startswith(f"{idx}:"))
    return s[key]


def all_same(seqs: list[list[str]]) -> bool:
    return all(x == seqs[0] for x in seqs)
