"""牌组目标选择（升级／移除／变化／附魔／复制）的交互式规则与文档修订。

真实游戏中这些目标由玩家选择；模拟器 `parity` 模式的自动代选只是简化，交互式
（`mode="agent"`）才对应真实游戏。本模块：

1. 在交互式模式下对受影响遗物与事件选项实测：待选数量、候选范围、能否少选，
   以及候选不多于所需数量时是否直接全部自动处理；
2. 由实测结果生成中文“选择规则”说明与2—3组问答；
3. 对源码节选做取舍：删去只在 parity 下执行的自动代选分支（交互分支内必定返回之后的
   代码），把名字带“random”而交互逻辑在函数内部的调用（`upgrade_random_cards` 等）
   的交互分支紧随附上；节选仍逐行来自上游源文件。

不改写代码逻辑；不读取或调用任何模型服务。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import sts2_rs as _engine

from datagen.knowledge import full_source as fs

ENGINE: Any = _engine
ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.111.0"
Record = dict[str, Any]
UPSTREAM = "third_party/spire-mentor/sts2-rs/crates/"
RUNSTATE = UPSTREAM + "sts2-core/src/runstate.rs"
FLAGS = (
    "interactive_card_removal",
    "interactive_card_upgrade",
    "interactive_card_transform",
    "direct_event_relic_grant",
    "interactive_potion_swap",
)
FLAG_RE = re.compile(r"interactive_card_(?:removal|upgrade|transform)")
# RunState 上名字可能误导（带 random／按牌组顺序）而交互逻辑在函数内部的委托
DELEGATES = {
    "upgrade_random_cards": "升级",
    "remove_cards_from_deck": "移除",
    "offer_transform_cards_reward": "变化",
}
OP_ZH = {
    "upgrade": "升级",
    "remove": "移除",
    "transform": "变化",
    "enchant": "附魔",
    "grant": "复制",
    "claws": "变化",
}
SMALL_DECK = [
    "STRIKE_IRONCLAD",
    "STRIKE_IRONCLAD+1",
    "DEFEND_IRONCLAD",
    "BASH",
    "INFLAME",
    "ASCENDERS_BANE",
    "INJURY",
]
BIG_DECK = ["STRIKE_IRONCLAD"] * 3 + [
    "STRIKE_IRONCLAD+1",
    "DEFEND_IRONCLAD",
    "DEFEND_IRONCLAD",
    "SHRUG_IT_OFF",
    "ARMAMENTS",
    "BASH",
    "ANGER",
    "IRON_WAVE",
    "POMMEL_STRIKE",
    "INFLAME",
    "ASCENDERS_BANE",
    "INJURY",
]
TEXT_SNIPPET = "目标由玩家选择"


def snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper()


@cache
def _cards_db() -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / f"gamedb/{VERSION}/cards.json").read_text())
    }


@cache
def _relics_db() -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / f"gamedb/{VERSION}/relics.json").read_text())
    }


@cache
def _events_db() -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / f"gamedb/{VERSION}/events.json").read_text())
    }


def _card_key(name: str) -> str:
    c = snake(name) if not name.isupper() else name
    for suf in ("_CARD", "_STATUS"):
        c = c.removesuffix(suf)
    return c


# ----------------------------------------------------------------------------
# 交互式实测
# ----------------------------------------------------------------------------


@dataclass
class Spec:
    """一个受影响的选择点：遗物拾取或事件选项路径。"""

    category: str  # relics / events
    entity: str
    engine_name: str = ""  # 事件的引擎类名
    path: tuple[int, ...] = ()
    deck: tuple[str, ...] = tuple(BIG_DECK)
    subject: str = ""  # 中文主语，如“拾起星盘时”“选择“放任自流”时”
    candidate_text: str = ""  # 覆盖自动生成的候选说明
    after: str = ""  # 选择之后的附加流程
    note: str = ""


@dataclass
class Probe:
    kind: str
    count: int
    optional: bool
    candidates: list[tuple[str, bool]]
    excluded: list[tuple[str, bool]]
    actions: list[str]
    auto_when_few: bool | None = None
    raw: Record = field(default_factory=dict)


def _rm(deck: Iterable[str], seed: int = 1001, mode: str = "agent") -> Any:
    rm = ENGINE.RunManager(
        seed=seed,
        character="Ironclad",
        ascension_level=0,
        game_version=VERSION,
        neow_start=False,
        mode=mode,
    )
    missing = rm.debug_set_master_deck(
        [c[:-1] + "+1" if c.endswith("+") else c for c in deck]
    )
    if missing:
        raise RuntimeError(f"牌组构造失败：{missing}")
    return rm


def _enter(spec: Spec, deck: Iterable[str]) -> Any:
    rm = _rm(deck)
    if spec.category == "relics":
        rm.force_add_relic(spec.entity)
        return rm
    rm.debug_enter_event(spec.engine_name)
    for idx in spec.path:
        acts = [a for a in rm.available_actions() if "event" in a["action"]]
        rm.take_action(next(a for a in acts if a.get("index", a.get("idx")) == idx))
    return rm


def _deck(rm: Any) -> list[tuple[str, bool]]:
    return [(_card_key(n), bool(u)) for n, u in rm.master_deck_detailed()]


def _pending(rm: Any) -> tuple[str, int, list[tuple[str, bool]]]:
    d = _deck(rm)
    if rm.pending_claws_select:
        return (
            "claws",
            int(rm.claws_select_max),
            [d[i] for i in rm.transform_select_deck_indices()],
        )
    if rm.pending_deck_upgrades:
        return (
            "upgrade",
            int(rm.pending_deck_upgrades),
            [d[i] for i in rm.upgrade_select_deck_indices()],
        )
    if rm.pending_deck_enchants:
        return (
            "enchant",
            int(rm.pending_deck_enchants),
            [d[i] for i in rm.enchant_select_deck_indices()],
        )
    transforms = rm.pending_deck_transforms
    n = transforms if isinstance(transforms, int) else len(transforms)
    if n:
        return "transform", int(n), [d[i] for i in rm.transform_select_deck_indices()]
    if rm.pending_deck_removals:
        return (
            "remove",
            int(rm.pending_deck_removals),
            [(_card_key(a), bool(b)) for a, b in rm.card_removal_options()],
        )
    if rm.pending_card_grants:
        return "grant", int(rm.pending_card_grants), list(d)
    return "", 0, []


def probe(spec: Spec) -> Probe:
    rm = _enter(spec, spec.deck)
    deck = _deck(rm)
    kind, count, cands = _pending(rm)
    if not kind:
        raise RuntimeError(f"交互式模式未进入选牌：{spec.entity}{spec.path}")
    left = list(cands)
    excluded = []
    for c in deck:
        if c in left:
            left.remove(c)
        else:
            excluded.append(c)
    optional = (
        bool(rm.pending_enchant_optional) if kind == "enchant" else kind == "claws"
    )
    actions = sorted({a["action"] for a in rm.available_actions()})
    # 候选恰好不多于所需数量时：只保留候选里的前 count 张，其余合格牌移出牌组
    auto: bool | None = None
    if kind != "claws" and not optional and count:
        keep = [c[0] + ("+" if c[1] else "") for c in cands[:count]]
        others = [c[0] + ("+" if c[1] else "") for c in deck if c not in cands]
        rm2 = _enter(spec, keep + others)
        k2, _, _ = _pending(rm2)
        auto = not k2
    return Probe(
        kind,
        count,
        optional,
        list(cands),
        excluded,
        actions,
        auto,
        {
            "deck": deck,
            "candidates": cands,
            "excluded": excluded,
            "kind": kind,
            "count": count,
            "optional": optional,
            "actions": actions,
            "auto_when_few": auto,
        },
    )


def _excluded_text(p: Probe) -> str:
    db = _cards_db()
    labels: list[str] = []
    ex = {c for c in p.excluded}
    curses = {c for c in ex if db.get(c[0], {}).get("type") == "Curse"}
    if curses and {"ASCENDERS_BANE", "INJURY"} <= {c[0] for c in curses}:
        labels.append("诅咒")
    elif ("ASCENDERS_BANE", False) in ex:
        labels.append("不可移除的牌（如进阶之灾）")
    if any(u for _, u in ex) and not any(u for _, u in p.candidates):
        labels.append("已升级的牌")
    kinds = {
        db.get(c, {}).get("type") for c, _ in ex if db.get(c, {}).get("type") != "Curse"
    }
    cand_kinds = {db.get(c, {}).get("type") for c, _ in p.candidates}
    for k, zh in (("Attack", "攻击牌"), ("Skill", "技能牌"), ("Power", "能力牌")):
        if k in kinds and k not in cand_kinds:
            labels.append(zh)
    return "、".join(labels)


@dataclass
class Rule:
    spec: Spec
    probe: Probe
    title: str

    @property
    def op(self) -> str:
        return OP_ZH[self.probe.kind]

    def candidates(self) -> str:
        if self.spec.candidate_text:
            return self.spec.candidate_text
        ex = _excluded_text(self.probe)
        return f"{ex}不在候选中" if ex else "牌组中的任意牌都可以选，诅咒也在候选中"

    def count_text(self) -> str:
        n = self.probe.count
        if self.probe.optional:
            return f"至多{n}张，可以少选，也可以一张都不选"
        return f"{n}张，不能跳过"

    def pick_text(self) -> str:
        n = self.probe.count
        if self.probe.optional:
            return f"至多{n}张牌{self.op}（可以少选，也可以一张都不选）"
        return f"{n}张牌{self.op}（不能跳过）"

    def sentence(self) -> str:
        p = self.probe
        parts = [
            f"{self.spec.subject}，{TEXT_SNIPPET}：玩家从牌组中选择{self.pick_text()}",
            self.candidates(),
        ]
        if p.auto_when_few:
            parts.append(
                f"合格候选多于{p.count}张时由玩家选择，不多于{p.count}张时不弹选牌，直接全部处理"
            )
        if self.spec.after:
            parts.append(self.spec.after)
        return "；".join(parts) + "。"


def relic_name(rid: str) -> str:
    n = _relics_db()[rid]["name"]
    return n["zhs"] if isinstance(n, dict) else n


RELIC_SPECS: list[Spec] = [
    Spec("relics", "ASTROLABE", after="被选的3张牌变化后再升级"),
    Spec("relics", "BIIIG_HUG"),
    Spec("relics", "CLAWS", after="选完后确认；原牌已升级则撕咬也升级"),
    Spec("relics", "DOLLYS_MIRROR", after="被选的牌复制一张加入牌组"),
    Spec(
        "relics",
        "ELECTRIC_SHRYMP",
        candidate_text="只有尚无附魔的技能牌在候选中，攻击牌、能力牌和诅咒不在候选中",
    ),
    Spec("relics", "EMPTY_CAGE"),
    Spec(
        "relics",
        "GNARLED_HAMMER",
        candidate_text="只有攻击牌在候选中，技能牌、能力牌和诅咒不在候选中",
    ),
    Spec("relics", "KIFUDA"),
    Spec("relics", "NEW_LEAF"),
    Spec("relics", "PAELS_GROWTH", after="被选的牌附魔克隆"),
    Spec(
        "relics",
        "PAELS_TOOTH",
        candidate_text="只有既能升级又能移除的牌在候选中，已升级的牌和诅咒不在候选中",
        after="被移除的牌在每场战斗结束时随机返还一张并升级（这一步本身随机）",
    ),
    Spec("relics", "POMANDER"),
    Spec("relics", "PRECARIOUS_SHEARS", after="移牌全部完成后才失去16点生命"),
    Spec("relics", "PRECISE_SCISSORS"),
    Spec(
        "relics",
        "PRESERVED_FOG",
        after="移牌完成后才把愚行加入牌组，愚行不在这次移牌的候选中",
    ),
    Spec(
        "relics",
        "PUNCH_DAGGER",
        candidate_text="只有攻击牌在候选中，技能牌、能力牌和诅咒不在候选中",
    ),
    Spec(
        "relics",
        "ROYAL_STAMP",
        candidate_text="只有攻击牌和技能牌在候选中，能力牌和诅咒不在候选中",
    ),
    Spec(
        "relics",
        "TRI_BOOMERANG",
        candidate_text="只有攻击牌在候选中，技能牌、能力牌和诅咒不在候选中",
    ),
    Spec("relics", "YUMMY_COOKIE"),
]

# 真实游戏中由系统自动处理、玩家不选择目标的遗物（用户已确认），说明以引擎行为为准。
AUTO_RELICS: dict[str, str] = {
    "ARCHAIC_TOOTH": "自动处理，玩家不选择目标：只变化牌组顺序中第一张符合替换条件的初始牌，后面的匹配牌不处理。",
    "NEOWS_TALISMAN": "自动处理，玩家不选择目标：升级牌组顺序中最后一张基础打击和最后一张基础防御；已升级的也照样选中，不会再往前找未升级的副本。",
    "LEAFY_POULTICE": "自动处理，玩家不选择目标：变化牌组顺序中第一张基础打击和第一张基础防御（不论是否已升级），变化结果随机。",
}

# 事件选项：引擎类名、选项路径与中文选项名
EVENT_SPECS: list[Spec] = [
    Spec(
        "events",
        "AMALGAMATOR",
        "Amalgamator",
        (0,),
        deck=tuple(BIG_DECK + ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"]),
        candidate_text="只有基础打击在候选中（融合防御时为基础防御）",
        after="移除完成后再加入究极牌",
        subject="融合打击",
    ),
    Spec("events", "AROMA_OF_CHAOS", "AromaOfChaos", (0,), subject="放任自流"),
    Spec("events", "AROMA_OF_CHAOS", "AromaOfChaos", (1,), subject="维持理智"),
    Spec(
        "events",
        "DOORS_OF_LIGHT_AND_DARK",
        "DoorsOfLightAndDark",
        (1,),
        subject="暗之门",
    ),
    Spec(
        "events",
        "ENDLESS_CONVEYOR",
        "EndlessConveyor",
        (0, 0),
        subject="从传送带上拿份果冻肝",
    ),
    Spec(
        "events",
        "FIELD_OF_MAN_SIZED_HOLES",
        "FieldOfManSizedHoles",
        (0,),
        after="移除完成后再加入凡庸",
        subject="抵抗诱惑",
    ),
    Spec(
        "events",
        "FIELD_OF_MAN_SIZED_HOLES",
        "FieldOfManSizedHoles",
        (1,),
        subject="进入你的洞",
    ),
    Spec(
        "events",
        "LUMINOUS_CHOIR",
        "LuminousChoir",
        (0,),
        after="移除完成后再加入孢子心灵",
        subject="探入菌肉",
    ),
    Spec(
        "events",
        "MORPHIC_GROVE",
        "MorphicGrove",
        (0,),
        after="替代牌随机产生",
        subject="大群变形灵",
    ),
    Spec("events", "SAPPHIRE_SEED", "SapphireSeed", (0,), subject="吃下"),
    Spec("events", "SAPPHIRE_SEED", "SapphireSeed", (1,), subject="种植培育"),
    Spec(
        "events",
        "SELF_HELP_BOOK",
        "SelfHelpBook",
        (0,),
        deck=tuple(BIG_DECK + ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"]),
        candidate_text="只有攻击牌在候选中（另两个选项分别只限技能牌、能力牌）",
        subject="读下封底",
    ),
    Spec("events", "SPIRIT_GRAFTER", "SpiritGrafter", (1,), subject="拒绝"),
    Spec(
        "events",
        "STONE_OF_ALL_TIME",
        "StoneOfAllTime",
        (1,),
        candidate_text="只有攻击牌在候选中",
        subject="用力去推",
    ),
    Spec(
        "events",
        "SYMBIOTE",
        "Symbiote",
        (0,),
        candidate_text="只有攻击牌在候选中",
        subject="靠近",
    ),
    Spec("events", "SYMBIOTE", "Symbiote", (1,), subject="用火烧杀"),
    Spec("events", "TEZCATARA", "Tezcatara", (1,), subject="大～抱抱"),
    Spec("events", "VAKUU", "Vakuu", (1,), subject="腌制活雾"),
    Spec(
        "events",
        "WELLSPRING",
        "Wellspring",
        (1,),
        after="移除完成后固定加入1张愧疚",
        subject="沐浴",
    ),
    Spec(
        "events",
        "WHISPERING_HOLLOW",
        "WhisperingHollow",
        (1,),
        after="变化完成后失去9点生命",
        subject="拥抱树木",
    ),
    Spec(
        "events",
        "WOOD_CARVINGS",
        "WoodCarvings",
        (0,),
        candidate_text="只有初始牌在候选中",
        subject="鸟",
    ),
    Spec("events", "WOOD_CARVINGS", "WoodCarvings", (1,), subject="蛇"),
    Spec(
        "events",
        "WOOD_CARVINGS",
        "WoodCarvings",
        (2,),
        candidate_text="只有初始牌在候选中",
        subject="圆环",
    ),
    Spec("events", "NEOWS_BLESSING", "NeowsBlessing", (3,), subject="移除一张牌"),
    Spec("events", "NEOWS_BLESSING", "NeowsBlessing", (4,), subject="变化一张牌"),
]


def _event_option_title(spec: Spec) -> str:
    """选项的中文标题：按引擎 option_id 对应 gamedb 中文选项。"""
    rm = _rm(SMALL_DECK)
    rm.debug_enter_event(spec.engine_name)
    oid = ""
    for idx in spec.path:
        infos = rm.event_option_infos() or []
        oid = str(infos[idx].get("option_id", "")) if idx < len(infos) else ""
        acts = [a for a in rm.available_actions() if "event" in a["action"]]
        rm.take_action(next(a for a in acts if a.get("index", a.get("idx")) == idx))
    ev = _events_db().get(spec.entity)
    if ev:
        opts = list(ev["zhs"].get("options") or []) + [
            o for p in ev["zhs"].get("pages") or [] for o in p.get("options") or []
        ]
        for o in opts:
            if o["id"].lower() == oid.lower():
                return o["title"]
    raise KeyError(f"找不到事件选项中文标题：{spec.entity}/{oid}")


@cache
def rules() -> tuple[Rule, ...]:
    out = []
    for spec in RELIC_SPECS:
        spec.subject = spec.subject or f"拾起{relic_name(spec.entity)}时"
        out.append(Rule(spec, probe(spec), relic_name(spec.entity)))
    for spec in EVENT_SPECS:
        title = spec.subject
        spec.subject = f"选择“{title}”时"
        out.append(Rule(spec, probe(spec), title))
    return tuple(out)


def rules_for(category: str, entity: str) -> list[Rule]:
    return [
        r for r in rules() if r.spec.category == category and r.spec.entity == entity
    ]


def explanation(category: str, entity: str) -> str:
    return "选择规则：" + "".join(r.sentence() for r in rules_for(category, entity))


def entity_name(category: str, entity: str) -> str:
    if category == "relics":
        return relic_name(entity)
    ev = _events_db().get(entity)
    return ev["zhs"]["name"] if ev else entity


def qa_pairs(category: str, entity: str) -> list[tuple[str, str]]:
    """每个实体3组：由谁选、候选有哪些、能否少选或跳过。"""
    rs = rules_for(category, entity)
    name = entity_name(category, entity)
    first = rs[0]
    where = f"拾起{name}时" if category == "relics" else f"在{name}{first.spec.subject}"
    q1 = f"{where}，{first.op}哪些牌是我自己挑，还是系统随机决定？"
    a1 = (
        f"由玩家自己挑选，不是随机，也不会按牌组顺序自动决定：选择{first.pick_text()}。"
    )
    if first.probe.auto_when_few:
        a1 += f"只有合格候选不多于{first.probe.count}张时才不弹选牌，直接全部处理。"
    q2 = f"{name}的{'、'.join(dict.fromkeys(r.op for r in rs))}能选哪些牌？有没有选不了的牌？"
    a2 = "".join(
        (f"选择“{r.title}”时：" if category == "events" and len(rs) > 1 else "")
        + r.candidates()
        + "。"
        for r in rs
    )
    q3 = f"{where}能少选几张，或者干脆跳过不选吗？"
    if first.probe.optional:
        a3 = f"可以。最多选{first.probe.count}张，少选或一张不选都行。"
    else:
        a3 = f"不能跳过，要选{first.probe.count}张来{first.op}。"
    return [(q1, a1), (q2, a2), (q3, a3)]


# ----------------------------------------------------------------------------
# 源码节选取舍
# ----------------------------------------------------------------------------


def _block_end(lines: list[str], i: int) -> int:
    depth, started = 0, False
    for j in range(i, len(lines)):
        for ch in lines[j]:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
                if started and depth == 0:
                    return j
    return len(lines) - 1


def _block_end_from(lines: list[str], j: int) -> int:
    """从 `} else {` 行的 else 起算，返回 else 块结束行。"""
    depth = 0
    first = lines[j][lines[j].index("else") :]
    for k, text in enumerate([first, *lines[j + 1 :]]):
        for ch in text:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return j + k
    return len(lines) - 1


def _flag_ifs(lines: list[str]):
    """逐个给出条件只是“开关为真”的 if：(if 行, 块结束行, 块顶层是否无条件返回, 是否接 else)。"""
    for i, line in enumerate(lines):
        m = re.match(r"\s*if\s+(.*)", line)
        if not m or m.group(1).lstrip().startswith("!"):
            continue
        cond = " ".join(lines[i : i + 6]).split("{", 1)[0]
        if not (FLAG_RE.search(cond) and "&&" not in cond and "||" not in cond):
            continue
        j = _block_end(lines, i)
        indent = len(line) - len(line.lstrip()) + 4
        top_return = any(
            (len(b) - len(b.lstrip())) == indent and b.lstrip().startswith("return")
            for b in lines[i + 1 : j]
        )
        has_else = (
            j + 1 < len(lines)
            and lines[j].strip().startswith("}")
            and "else" in lines[j]
        )
        yield i, j, top_return, has_else


def interactive_fragments(code: str) -> tuple[list[str], str]:
    """去掉只在 parity 下执行的代码，返回 (保留的真实片段列表, 删去部分)。

    - `if 开关 { …; return …; }`：块后代码只在 parity 下执行，保留到块结束；
    - `if 开关 { 交互 } else { parity }`：删去 else 块，块后共用代码另起一个片段。
    """
    lines = code.split("\n")
    for i, j, top_return, has_else in _flag_ifs(lines):
        if has_else:
            k = _block_end_from(lines, j)
            tail = "\n".join(lines[k + 1 :])
            rest = (
                [tail]
                if tail.strip()
                and not all(
                    set(x.strip()) <= {"}", ")", ";"}
                    for x in lines[k + 1 :]
                    if x.strip()
                )
                else []
            )
            return ["\n".join(lines[:j]), *rest], "\n".join(lines[j : k + 1])
        if top_return and j + 1 < len(lines):
            return ["\n".join(lines[: j + 1])], "\n".join(lines[j + 1 :])
    return [code], ""


def interactive_cut(code: str) -> tuple[str, str]:
    """单片段版本：只在删去部分之后没有共用代码时截断（用于遗物文档的源码记录）。"""
    frags, removed = interactive_fragments(code)
    if len(frags) == 1:
        return frags[0], removed
    return code, ""


def has_parity_else(code: str) -> bool:
    return any(has_else for *_, has_else in _flag_ifs(code.split("\n")))


def _function_span(path: str, name: str) -> tuple[int, int]:
    lines = (ROOT / path).read_text().split("\n")
    pat = re.compile(rf"^\s*(pub(\([^)]*\))?\s+)?fn\s+{re.escape(name)}\s*[<(]")
    hits = [i for i, line in enumerate(lines) if pat.search(line)]
    if len(hits) != 1:
        raise ValueError(f"定义不唯一：{path}:{name}（{len(hits)}）")
    end = _block_end(lines, hits[0])
    return hits[0] + 1, end + 1


def _line_of(path: str, text: str, start: int) -> int:
    lines = (ROOT / path).read_text().split("\n")
    target = text.strip()
    for k in range(start - 1, len(lines)):
        if lines[k].strip() == target:
            return k + 1
    raise ValueError(f"源文件中找不到：{path}:{target}")


def _last_line(path: str, code: str, start: int) -> int:
    """按顺序把节选的非空行对齐到源文件，返回最后一行在源文件中的行号。"""
    src = [x.strip() for x in (ROOT / path).read_text().split("\n")]
    k = start - 1
    last = k
    for line in code.split("\n"):
        t = line.strip()
        if not t:
            continue
        while k < len(src) and src[k] != t:
            k += 1
        if k >= len(src):
            raise ValueError(f"源文件中找不到：{path}:{t}")
        last = k
        k += 1
    return last + 1


def verify_excerpt(path: str, code: str) -> bool:
    """节选每个非空行（去首尾空白）都按顺序出现在上游源文件中。"""
    src = [x.strip() for x in (ROOT / path).read_text().split("\n")]
    k = 0
    for line in code.split("\n"):
        t = line.strip()
        if not t:
            continue
        while k < len(src) and src[k] != t:
            k += 1
        if k >= len(src):
            return False
        k += 1
    return True


def cut_record(row: Record) -> tuple[Record, str]:
    """对 full_v1 的一个源码记录做交互分支取舍，返回(新记录, 删去部分)。"""
    kept, removed = interactive_cut(row["code"])
    if not removed:
        return row, ""
    end = _last_line(row["path"], kept, row["start_line"])
    new = fs._record(
        row["path"],
        row["start_line"],
        end,
        kind="interactive_prefix",
        parent=row.get("parent_signature", ""),
        note="只保留到交互分支（真实游戏规则）返回为止；其后为模拟器 parity 自动代选分支，已略去。",
    )
    if new["code"].strip() != kept.strip():
        raise ValueError(f"节选与重取不一致：{row['path']}:{row['start_line']}")
    return new, removed


def delegate_record(name: str) -> Record:
    a, b = _function_span(RUNSTATE, name)
    row = fs._record(RUNSTATE, a, b, kind="definition", parent="impl RunState")
    new, _ = cut_record(row)
    return new


def _fn_name(code: str) -> str:
    m = re.search(r"\bfn\s+(\w+)", code.split("\n", 1)[0] if code else "")
    return m.group(1) if m else ""


def revise_sources(sources: list[Record]) -> tuple[list[Record], list[str], list[str]]:
    """返回(新源码列表, 删去的辅助函数名, 追加的委托函数名)。"""
    kept_rows, removed_text = [], []
    for row in sources:
        new, removed = cut_record(row)
        kept_rows.append(new)
        if removed:
            removed_text.append(removed)
    kept_text = "\n".join(r["code"] for r in kept_rows)
    dropped = []
    out = []
    for row in kept_rows:
        name = _fn_name(row["code"])
        others = "\n".join(r["code"] for r in kept_rows if r is not row)
        if (
            name
            and any(re.search(rf"\b{name}\s*\(", t) for t in removed_text)
            and not re.search(rf"\b{name}\s*\(", others)
        ):
            dropped.append(name)
            continue
        out.append(row)
    added = []
    for name in DELEGATES:
        if re.search(rf"\.{name}\s*\(", kept_text) and not any(
            _fn_name(r["code"]) == name for r in out
        ):
            at = next(
                i for i, r in enumerate(out) if re.search(rf"\.{name}\s*\(", r["code"])
            )
            out.insert(at + 1, delegate_record(name))  # 紧跟在调用处之后
            added.append(name)
    return out, dropped, added


def code_note(code: str) -> str:
    """源码块前的一行中文注明（多条情形合并为一行）。"""
    notes = []
    names = [n for n in DELEGATES if re.search(rf"\.{n}\s*\(", code)]
    if names:
        notes.append(
            f"{'、'.join(names)} 名字含 random／按序处理，但真实游戏（交互式）下{TEXT_SNIPPET}，见下方 RunState 中该函数的交互分支"
        )
    if (
        "try_queue_interactive_enchant" in code
        and _fn_name(code) != "try_queue_interactive_enchant"
    ):
        notes.append(
            "try_queue_interactive_enchant 为真实游戏（交互式）分支，候选多于所需数量时打开选牌、"
            f"{TEXT_SNIPPET}；它返回 false 后的代码只在候选不多于所需数量（全部自动处理）或候选为空时执行，不代表按牌组顺序替玩家选择"
        )
    if FLAG_RE.search(code):
        msg = f"interactive_card_* 为真的分支对应真实游戏规则（{TEXT_SNIPPET}）"
        m = re.search(r"interactive_card_\w+\s*&&\s*eligible\s*>\s*(\d+)", code)
        if m:
            msg += f"；条件中的 eligible > {m.group(1)} 表示合格候选多于{m.group(1)}张时由玩家选择，else 分支只在候选不多于{m.group(1)}张时执行（全部直接处理）"
        elif re.search(r"if\s+eligible\s*>\s*\w+\s*\{", code):
            msg += "；其中 eligible > 所需张数时由玩家选择，否则执行后面的代码，把全部合格牌直接处理"
        if has_parity_else(code):
            msg += "；与之对应的 else 分支是模拟器 parity 的自动代选简化，真实游戏不走"
        notes.append(msg)
    return "注：" + "；".join(notes) + "。" if notes else ""


ENGINE_FLAG_NOTE = (
    "说明：RunState 的 interactive_card_removal、interactive_card_upgrade、interactive_card_transform、"
    "direct_event_relic_grant、interactive_potion_swap 为真（交互式）对应真实游戏规则：移除、升级、变化、附魔等牌组目标由玩家选择，"
    "事件遗物直接给予，药水满栏时由玩家决定替换；为假是模拟器自动结算的简化。"
)


# ----------------------------------------------------------------------------
# 文档自检
# ----------------------------------------------------------------------------

BAD_PROSE = re.compile(
    r"(随机|自动|系统)(地)?[^，。；\n]{0,4}(选择|挑选|决定)?[^，。；\n]{0,4}(升级|移除|删除|变化|附魔|复制)"
    r"|按牌组顺序(?!自动决定)|不由玩家"
)


def prose_violations(text: str, allowed: Iterable[str] = ()) -> list[str]:
    """去掉代码块后，找出把交互式目标说成随机／自动的句子；allowed 为游戏描述本身写明随机的句子片段。"""
    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    bad = []
    for sent in re.split(r"(?<=[。；\n])", prose):
        if not BAD_PROSE.search(sent):
            continue
        if any(a in sent for a in allowed):
            continue
        if re.search(
            r"不是随机|不会按牌组顺序自动|不弹选牌，直接全部处理|自动处理，玩家不选择目标|名字含 random|替代牌随机|变化结果随机|本身随机|返回 false 后|模拟器",
            sent,
        ):
            continue
        bad.append(sent.strip())
    return bad
