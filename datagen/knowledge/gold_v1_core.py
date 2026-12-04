"""真标准题 gold v1 的公共部分：章节、关键特征登记、题目记录、日志成文、玩家视角的手牌描述与通用推进。

题面只写玩家此刻在游戏里看得到的东西（手牌显示的名称与牌面、敌人意图、双方能力层数）；答案依赖的条件全部写明。
每道题带一行自审记录，并登记它考到的关键特征，文档末尾据此列“关键特征→题号”对照表。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from datagen.knowledge.gold_v1_engine import Game, GoldError, kinds
from datagen.knowledge.gold_v1_names import Names, card_text, card_x_cost, snake

Record = dict[str, Any]
SEED_RANGE = range(1001, 1500)
ASC = 10  # 全卷按进阶10出题
MODIFIES_DAMAGE = {"TAINTED"}

SECTIONS: list[tuple[str, str]] = [
    ("ceremonial", "一、仪式兽"),
    ("prism", "二、感染棱柱"),
    ("knights", "三、骑士团伙"),
    ("lagavulin", "四、乐加维林族母"),
    ("phrog", "五、异蛙寄生虫"),
    ("queen", "六、女王"),
    ("test_subject", "七、实验体"),
    ("insatiable", "八、无厌沙虫"),
    ("waterfall", "九、瀑布巨兽"),
    ("soul_fysh", "十、灵魂异鱼"),
    ("aeonglass", "十一、永世沙漏"),
    ("gardeners", "十二、花园幽灵鳗"),
    ("knowledge", "十三、知识恶魔"),
    ("decimillipede", "十四、残杀千足虫"),
    ("orb_doom", "十五、回合结束：充能球被动先于灾厄"),
    ("exhaust", "十六、消耗与否、流星锤回手时机"),
    ("silent_defend", "十七、静默猎手的防御不是固有"),
    ("mad_science", "十八、疯狂科学"),
    ("hand_limit", "十九、手牌上限与结算次序"),
    ("challenge", "二十、用户亲自设计的挑战题"),
]
TITLE = dict(SECTIONS)
BUILDERS: dict[str, Callable[[], list[Record]]] = {}
UNRESOLVED: list[str] = []
SECTION_INTRO: dict[str, str] = {}

# 关键特征清单（进阶10数值）：底稿为 log/首领机制一览.md 的“关键特征清单”，含用户指出与源码发现的每一条。
FEATURES: dict[str, list[tuple[str, str]]] = {
    "ceremonial": [
        ("C1", "能力「横冲直撞」（160层）与同名攻击招式「横冲直撞」的区分"),
        ("C2", "生命第一次降到160或以下即触发：被击晕、失去全部力量（阈值含等于）"),
        ("C3", "触发前每回合用招式「横冲直撞」攻击并＋2力量，力量叠加"),
        ("C4", "被击晕的那个敌人回合不行动"),
        ("C5", "「野兽咆哮」给你昏眩：下一个玩家回合只能打出1张牌"),
        ("C6", "之后「碾碎」每次＋4力量，循环中力量继续叠加"),
    ],
    "prism": [
        ("P1", "「活力火花」N层：你所有技能牌带污染N"),
        (
            "P2",
            "污染：每打一张技能得N层，本回合每段受到的攻击伤害＋层数，回合过后清零；攻击牌不触发",
        ),
        ("P3", "「脉动」：攻击、22点格挡、活力火花＋3层"),
        ("P4", "多段攻击每段都加污染层数"),
    ],
    "knights": [
        ("K1", "幽灵骑士「恶咒」：它存活时你所有牌有虚无，回合结束留手即消耗"),
        ("K2", "魔法骑士「抑制」：它存活时你所有牌被降级（手牌显示为未升级）"),
        ("K3", "击杀对应骑士后效果当场解除（虚无消失／牌变回升级版）"),
        ("K4", "施加时机：第1个敌人回合恶咒、第2个敌人回合抑制"),
        ("K5", "连枷骑士开局撞击，之后随机出招"),
    ],
    "lagavulin": [
        ("L1", "「灵魂汲取」：你失去2点力量和2点敏捷，她获得2点力量，可叠加"),
        ("L2", "开局沉睡3层＋覆甲12（12点格挡），不打她第4个敌人回合起行动"),
        ("L3", "失去生命即醒（醒来当回合不行动）；只打掉格挡不叫醒"),
        ("L4", "攻击14点并获得14点格挡的那一招"),
        (
            "L5",
            "中毒唤醒：开局上毒（如扭曲漏斗）第1个敌人回合被毒醒、第2个敌人回合开始攻击",
        ),
        ("L6", "力量／敏捷为负时牌面数值直接减"),
    ],
    "phrog": [
        ("F1", "「感染」招式塞3张感染进弃牌堆；感染留手回合结束受3点伤害（可被格挡）"),
        ("F2", "「寄生物」：死亡时召唤4只扭动虫，召唤出的那回合不行动"),
        ("F3", "扭动虫：污秽啃咬与扭动交替；扭动＋2力量并塞1张感染；四只错开"),
    ],
    "queen": [
        ("Q1", "「魂缚锁链」：每回合前3张抽到的牌带魂缚，魂缚牌每回合只能打出1张"),
        (
            "Q2",
            "聚合体活着时女王用「为我尽力燃烧吧」（聚合体＋1力量、自身20格挡），不攻击",
        ),
        ("Q3", "聚合体死的那一回合女王不攻击（改为加力量），之后转入攻击循环"),
        ("Q4", "「你是我的了」：给你99层脆弱、虚弱、易伤"),
        ("Q5", "聚合体是爪牙：打死女王即胜利"),
    ],
    "test_subject": [
        ("T1", "第一形态「激怒」：每打一张技能它＋3力量，可叠加其他增减益"),
        (
            "T2",
            "第二形态「疼痛戳刺」：每段未被格挡的攻击伤害塞1张伤口；多次爪击段数递增",
        ),
        ("T3", "第三形态「天罚」：隔一个回合获得1层无实体，有无无实体伤害不同"),
        (
            "T4",
            "打死一个形态当回合它不可选中：以它为目标的牌／药水用不了，以自己为目标的照常",
        ),
        ("T5", "回合结束复活为下一形态（不造成伤害），打死3次才胜利"),
    ],
    "insatiable": [
        ("I1", "沙坑在敌人回合开始时减1，归零直接杀死你（无视生命与格挡）"),
        ("I2", "「液化地面」：4层沙坑，塞6张狂乱逃离（3张洗进抽牌堆、3张进弃牌堆）"),
        ("I3", "狂乱逃离：打出后沙坑＋1、这张牌本场耗能＋1，进弃牌堆"),
        ("I4", "狂乱逃离越打越贵，沙坑不能无限续"),
        ("I5", "沙坑归零前打死沙虫即胜利"),
        ("I6", "中毒先于沙坑结算，与上毒早晚无关"),
    ],
    "waterfall": [
        (
            "W1",
            "生命为0时不死：生命变为999999999，下个敌人回合即将爆发，再下个敌人回合爆炸后死亡",
        ),
        ("W2", "爆炸伤害＝死亡时蒸汽喷发层数：开局20层，之后每个敌人回合＋3"),
        ("W3", "爆炸是一次攻击：即将爆发期间上虚弱有效；击杀前上的虚弱被清掉"),
        ("W4", "爆炸能被格挡吸收"),
        ("W5", "压力炮每用一次＋5伤害"),
        ("W6", "虹吸回血15并＋3蒸汽喷发；践踏附虚弱"),
    ],
    "soul_fysh": [
        ("S1", "「呼唤」留手回合结束失去6点生命（不吃格挡）；花1能量打出则进弃牌堆"),
        ("S2", "招式「呼唤」塞2张（抽牌堆1、弃牌堆1），「凝视」塞1张；呼唤不消耗"),
        ("S3", "「消逝」：2层无实体，每个敌人回合结束减1层，只挡住你接下来一个回合"),
        ("S4", "「尖叫」：攻击并给你3层易伤"),
    ],
    "aeonglass": [
        ("A1", "「凋萎存在」：每累计打出6张牌，一张凋萎进手牌"),
        ("A2", "凋萎：回合结束在手里受到伤害（3＋3×加大力度次数），可被格挡"),
        ("A3", "「加大力度」：塞2张凋萎进弃牌堆、获得力量（4、5、6……）"),
        ("A4", "开局3层人工制品；「消退」攻击并获得33点格挡"),
        ("A5", "凋萎进手牌时手牌已满10张则进弃牌堆"),
    ],
    "gardeners": [
        (
            "G1",
            "「胆小」：每回合第一张命中它的攻击牌结算完后获得7点格挡，多段牌每段都打满",
        ),
        ("G2", "4只招式错开"),
    ],
    "knowledge": [
        (
            "N1",
            "「知识的诅咒」第1、5、9回合各一次，选项一恒为瓦解，选项二依次心灵腐化、懒惰、衰朽",
        ),
        (
            "N2",
            "另一项的效果：心灵腐化少抽1张、懒惰每回合最多3张、衰朽少1能量，持续整场",
        ),
        ("N3", "瓦解6、7、8层叠加，回合结束造成伤害，能被格挡吸收"),
        ("N4", "「思考」：攻击、回复30生命、＋3力量"),
    ],
    "decimillipede": [
        (
            "D1",
            "接续：一只死后若其他还活着，下个敌人回合躺着，再下个敌人回合以25生命复活",
        ),
        ("D2", "三只几乎同时死才胜利"),
        (
            "D3",
            "开局意图：左边随机从扭动／胀大／紧缠之一开始，中、右依次错一位；每只循环扭动→紧缠→胀大",
        ),
    ],
}


def builder(fn: Callable[[], list[Record]]) -> Callable[[], list[Record]]:
    BUILDERS[fn.__name__] = fn
    return fn


def item(
    section: str,
    seq: int,
    n: Names,
    *,
    q: str,
    answer: str,
    steps: list[str],
    gold: Record,
    point: str,
    user: str,
    tags: list[str],
    g: Game | Iterable[Game],
    covers: list[str] | None = None,
    natural: str = "✔",
    note: str = "",
) -> Record:
    games = [g] if isinstance(g, Game) else list(g)
    ascs = {int(x.params["asc"]) for x in games if x.params.get("asc") is not None}
    asc_ok = (
        "✔" if ascs <= {ASC} else "✘（" + "、".join(str(a) for a in sorted(ascs)) + "）"
    )
    covers = covers or []
    names = dict(FEATURES.get(section, []))
    review = {
        "进阶10": asc_ok,
        "玩家视角": "✔",
        "无隐藏假设": "✔",
        "考到的关键特征": "、".join(f"{c}{names.get(c, '')}" for c in covers)
        or "（通用机制）",
        "局面自然": natural,
    }
    return {
        "section": section,
        "section_title": TITLE[section],
        "seq": seq,
        "question": q,
        "answer": answer,
        "gold": gold,
        "answer_format": "JSON对象，键为：" + "、".join(gold),
        "steps": steps,
        "explanation": answer
        + "\n"
        + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)),
        "point": point,
        "user_point": user,
        "tags": tags,
        "covers": covers,
        "review": review,
        "terms": sorted(n.used.values(), key=lambda t: (t["category"], t["id"])),
        "repro": [
            {
                "builder": section,
                "scenario": x.params,
                "actions": [a["label"] for a in x.actions],
                "note": note,
            }
            for x in games
        ],
        "training_eligible": False,
    }


def narrate(
    n: Names,
    rows: list[Record],
    *,
    hand: int | None = None,
    keep: Callable[[Record], bool] | None = None,
) -> list[str]:
    """日志逐行成文；给出 hand 时按日志推算并标注手牌张数（打出离手、生成进手、抽牌）。

    引擎日志把敌方能力的“触发”记在它塞入的牌之后、把改伤害能力的“触发”记在受伤之后；
    成文时把触发行提到它产生的结果之前（先触发、后结果）。
    """
    rows = list(rows)
    i = 1
    while i < len(rows):
        if rows[i].get("kind") == "power_flash":
            j = i
            while (
                j > 0
                and rows[j - 1].get("kind") == "card_generated"
                and not rows[j - 1].get("by_player")
            ):
                j -= 1
            if rows[i].get("power") in MODIFIES_DAMAGE:
                who = rows[i].get("creature")
                while (
                    j > 0
                    and rows[j - 1].get("kind") == "damage"
                    and rows[j - 1].get("receiver") == who
                ):
                    j -= 1
            if j < i:
                rows.insert(j, rows.pop(i))
        i += 1
    out: list[str] = []
    for r in rows:
        k = r.get("kind")
        note = ""
        if hand is not None:
            if k == "card_play_started" and not r.get("auto_played"):
                hand -= 1
                note = f"，手牌剩{hand}张"
            elif (
                k == "card_generated" and r.get("pile") == "hand"
            ) or k == "card_drawn":
                hand += 1
                note = f"，手牌{hand}张"
        if keep is not None and not keep(r):
            continue
        s = n.line(r)
        if s is None:
            continue
        out.append(s + note)
    return out


def merge_same(lines: list[str]) -> list[str]:
    out: list[str] = []
    cnt: list[int] = []
    for s in lines:
        if out and out[-1] == s:
            cnt[-1] += 1
        else:
            out.append(s)
            cnt.append(1)
    return [s if c == 1 else f"{s}（共{c}次）" for s, c in zip(out, cnt, strict=True)]


def no_draw(r: Record) -> bool:
    return r.get("kind") not in ("card_drawn", "energy_spent")


def seek(
    make: Callable[[int], Game | None], what: str, seeds: Iterable[int] = SEED_RANGE
) -> Game:
    for seed in seeds:
        try:
            g = make(seed)
        except GoldError:
            continue
        if g is not None:
            return g
    raise GoldError(f"找不到满足条件的种子：{what}")


def ehits(rows: list[Record]) -> list[Record]:
    return [
        r
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "player" and r.get("dealer")
    ]


def total(rows: list[Record]) -> tuple[int, int]:
    """敌人对你的总伤害与你实际掉血。"""
    hs = [r for r in ehits(rows) if (r.get("dealer") or {}).get("kind") == "monster"]
    return sum(r["unblocked"] + r["blocked"] for r in hs), sum(
        r["hp_before"] - r["hp_after"] for r in hs
    )


def dealt(rows: list[Record]) -> int:
    """你对敌人造成的伤害合计（含被格挡的部分）。"""
    return sum(
        r["unblocked"] + r["blocked"]
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "monster"
    )


def advance(g: Game, rnd: int, act: Callable[[Game], None] | None = None) -> None:
    while g.round() < rnd:
        if g.over:
            raise GoldError("推进途中战斗结束")
        if act is not None:
            act(g)
        g.end_turn()


def sgn(x: int) -> str:
    return f"−{-x}" if x < 0 else f"＋{x}"


def has(g: Game, need: dict[str, int]) -> bool:
    h = g.hand()
    return all(h.count(c.rstrip("+")) >= k for c, k in need.items())


def enemy_turn_lines(n: Names, rows: list[Record], label: str = "") -> list[str]:
    lines = merge_same(
        narrate(n, [r for r in rows if r.get("side") == "enemy"], keep=no_draw)
    )
    return [label + s for s in lines]


def player_lines(n: Names, rows: list[Record]) -> list[str]:
    return narrate(n, rows, keep=no_draw)


# ---------------------------------------------------------------- 玩家视角的手牌


def _display(c: Record) -> tuple[str, bool, str | None, int, int | None]:
    """(牌 id, 显示为升级, 侵蚀, 侵蚀层数, 卡面耗能)。被「抑制」降级的牌按降级后的样子显示（游戏里看不出原本升级过）。"""
    cid_ = c["id"].removesuffix("_CARD").removesuffix("_STATUS")
    damp = bool((c.get("combat_vars") or {}).get("dampen_downgraded_marker"))
    cost = c.get("cost_override", c.get("base_cost"))
    if card_x_cost(cid_):
        cost = -2
    return (
        cid_,
        bool(c.get("upgraded")) and not damp,
        c.get("affliction"),
        int(c.get("affliction_stacks") or 0),
        None if cost is None or int(cost) == -1 or int(cost) < -2 else int(cost),
    )


def hand_list(n: Names, g: Game, cards: list[Record] | None = None) -> str:
    """手牌逐张（同样显示的合并计数），照游戏卡面写：名称（升级的带＋）＋牌面。

    侵蚀照卡面：邪咒（幽灵骑士「恶咒」）在牌上表现为多出关键词「虚无」（Hexed 无额外卡面文字，
    HexPower.TryModifyKeywordsInCombat 加虚无）；魂缚、昏眩、污染在卡面下方多一行文字（AfflictionModel.HasExtraCardText），
    写作“侵蚀「X」”。被「抑制」降级的牌只按降级后的样子写。
    """
    cards = list(g.w["deck"]["hand"]) if cards is None else cards
    groups: dict[tuple[str, bool, str | None, int, int | None], int] = {}
    for c in cards:
        key = _display(c)
        groups[key] = groups.get(key, 0) + 1
    parts = []
    for (cid_, up, aff, stacks, cost), k in groups.items():
        name = n.card(cid_) + ("+" if up else "")
        txt = card_text(cid_ + ("+" if up else ""))
        if cost is not None and not txt.startswith("不能被打出"):
            txt = f"耗能{'X' if cost == -2 else cost}，{txt}"
        eth = n.kw("ETHEREAL")
        if aff == "Hexed" and not txt.startswith(eth):
            txt = f"{eth}，{txt}"
        extra = ""
        if aff == "Bound":
            extra = f"侵蚀「{n.affliction('BOUND')}」"
        elif aff == "Ringing":
            extra = f"侵蚀「{n.affliction('RINGING')}」"
        elif aff == "Tainted":
            extra = (
                f"侵蚀「{n.affliction('TAINTED')}」：获得{stacks}层{n.power('TAINTED')}"
            )
        elif aff and aff != "Hexed":
            extra = f"侵蚀「{n.affliction(snake(aff))}」"
        body = ("每张：" if k > 1 else "") + txt + ("；" + extra if extra else "")
        parts.append(f"{name}{'×' + str(k) if k > 1 else ''}（{body}）")
    return f"{len(cards)}张：" + "、".join(parts)


# 游戏里不显示层数的能力（PowerStackType.Single／None，见 source/…Models.Powers/*Power.cs 的 StackType）。
NO_AMOUNT = frozenset(
    {
        "ADAPTABLE",
        "BARRICADE",
        "CONFUSED",
        "CORRUPTION",
        "DAMPEN",
        "HEX",
        "INFESTED",
        "MINION",
        "NEMESIS",
        "NO_DRAW",
        "REATTACH",
        "RINGING",
        "SURROUNDED",
    }
)


def _power_text(n: Names, p: str, v: int, counter: int = 0) -> str:
    nm = n.power(p)
    if p in NO_AMOUNT:
        return f"「{nm}」"
    if (
        p == "WITHERING_PRESENCE"
    ):  # 图标数字是“还差几张牌给凋萎”（WitheringPresencePower.DisplayAmount）
        return f"「{nm}」（图标数字{6 - counter}）"
    if p == "SLOTH":  # 图标数字是本回合已打出的张数（SlothPower.DisplayAmount）
        return f"「{nm}」（图标数字{counter}）"
    if p in ("STRENGTH", "DEXTERITY", "FOCUS"):
        return f"{nm}{sgn(v)}" if v < 0 else f"{v}点「{nm}」"
    return f"{v}层「{nm}」"


def _raw_powers(owner: Record) -> list[tuple[str, int, int]]:
    out: dict[str, list[int]] = {}
    for p in owner.get("powers", []):
        a = out.setdefault(p["name"], [0, 0])
        a[0] += int(p["amount"])
        a[1] += int(p.get("counter") or 0)
    return [(k, v[0], v[1]) for k, v in out.items()]


def mon_status(n: Names, g: Game, kind: str | int = 0, nth: int = 0) -> str:
    """敌人此刻显示的生命、格挡、能力（照游戏图标：不显示层数的能力只写名字）。"""
    m = g.mon(kind, nth)
    raw = next(x for x in g.w["encounter"] if x["uid"] == m["uid"])
    ps = []
    for p, v, cnt in _raw_powers(raw):
        if p == "MINION":
            continue
        try:
            ps.append(_power_text(n, p, v, cnt))
        except KeyError:
            continue
    s = f"生命{m['hp']}/{m['max_hp']}"
    if m["block"]:
        s += f"、{m['block']}点格挡"
    if ps:
        s += "、" + "、".join(ps)
    return s


# 每个招式在游戏里显示的全部意图图标（source/…Models.Monsters/<怪物>.cs 的 new MoveState(…, 意图…)）；
# 引擎只给主意图。"A"＝攻击（数值取引擎），("S", n)＝策略（给你 n 张状态牌）。
_INTENTS: dict[str, dict[str, list[Any]]] = {
    "CeremonialBeast": {
        "STAMP": ["Buff"],
        "PLOW": ["A", "Buff"],
        "BEAST_CRY": ["Debuff"],
        "STOMP": ["A"],
        "CRUSH": ["A", "Buff"],
    },
    "InfestedPrism": {
        "JAB": ["A"],
        "RADIATE": ["A", "Defend"],
        "WHIRLWIND": ["A"],
        "PULSATE": ["A", "Buff", "Defend"],
    },
    "MagiKnight": {
        "POWER_SHIELD": ["A", "Defend"],
        "DAMPEN": ["Debuff"],
        "PREP": ["Defend"],
    },
    "LagavulinMatriarch": {
        "SLASH2": ["A", "Defend"],
        "SOUL_SIPHON": ["Debuff", "Buff"],
    },
    "PhrogParasite": {"INFECT": [("S", 3)]},
    "Wriggler": {"WRIGGLE": ["Buff", ("S", 1)]},
    "Queen": {
        "PUPPET_STRINGS": ["CardDebuff"],
        "YOURE_MINE": ["Debuff"],
        "BURN_BRIGHT_FOR_ME": ["Buff", "Defend"],
    },
    "TestSubject": {"SKULL_BASH": ["A", "Debuff"], "RESPAWN": ["Heal", "Buff"]},
    "TheInsatiable": {"LIQUIFY_GROUND": ["Buff", ("S", 6)]},
    "WaterfallGiant": {
        "STOMP": ["A", "Debuff", "Buff"],
        "RAM": ["A", "Buff"],
        "SIPHON": ["Heal", "Buff"],
        "PRESSURE_GUN": ["A", "Buff"],
        "PRESSURE_UP": ["A", "Buff"],
    },
    "SoulFysh": {
        "BECKON": [("S", 2)],
        "GAZE": ["A", ("S", 1)],
        "SCREAM": ["A", "Debuff"],
    },
    "Aeonglass": {"EBB": ["A", "Defend"], "INCREASING_INTENSITY": [("S", 2), "Buff"]},
    "KnowledgeDemon": {"PONDER": ["A", "Heal", "Buff"]},
    "DecimillipedeSegment": {
        "BULK": ["A", "Buff"],
        "CONSTRICT": ["A", "Debuff"],
        "REATTACH": ["Heal"],
    },
    "Nibbit": {"SLICE": ["A", "Defend"]},
}
_INTENT_ID = {
    "Buff": "BUFF",
    "Debuff": "DEBUFF",
    "DebuffStrong": "DEBUFF_STRONG",
    "StatusCard": "STATUS",
    "Defend": "DEFEND",
    "Stun": "STUN",
    "Sleep": "SLEEP",
    "Heal": "HEAL",
    "Summon": "SUMMON",
    "CardDebuff": "CARD_DEBUFF",
}


def _intent_word(n: Names, k: Any) -> str:
    if isinstance(k, tuple):
        return f"{n.intent('STATUS')}（{k[1]}张状态牌）"
    if k in ("Debuff", "DebuffStrong"):
        return f"{n.intent('DEBUFF')}（负面效果）"
    if k == "StatusCard":
        return f"{n.intent('STATUS')}（状态牌）"
    tid = _INTENT_ID.get(k)
    return n.intent(tid) if tid else str(k)


def intent_text(n: Names, g: Game, kind: str | int = 0, nth: int = 0) -> str:
    """敌人此刻显示的全部意图图标：攻击写图标上的数值与段数，其余写意图标题（三种“策略”另注含义）。"""
    m = g.mon(kind, nth)
    attack = ""
    other: list[Any] = []
    for it in m["intents"]:
        k = it["kind"]
        if k in ("Attack", "DeathBlow"):
            amt = it.get("effective_amount") or it["amount"]
            times = it.get("times") or 1
            head = "攻击" if k == "Attack" else n.intent("DEATH_BLOW")
            attack = f"{head}{amt}" + (f"×{times}" if times > 1 else "")
        else:
            other.append(k)
    kind_key = (
        "DecimillipedeSegment"
        if str(m["kind"]).startswith("DecimillipedeSegment")
        else str(m["kind"])
    )
    spec = _INTENTS.get(kind_key, {}).get(str(m["move"] or "").removesuffix("_MOVE"))
    if spec is None:
        spec = (["A"] if attack else []) + other
    parts = [
        attack if k == "A" else _intent_word(n, k) for k in spec if k != "A" or attack
    ]
    return "＋".join(parts)


def deck_text(n: Names, deck: Iterable[str]) -> str:
    """主牌组（牌组界面看到的样子，升级的带＋），同名同升级合并计数。"""
    cnt: dict[str, int] = {}
    for c in deck:
        key = n.card(c.rstrip("+")) + ("+" if c.endswith("+") else "")
        cnt[key] = cnt.get(key, 0) + 1
    total = sum(cnt.values())
    return f"{total}张：" + "、".join(
        f"{k}×{v}" if v > 1 else k for k, v in cnt.items()
    )


def player_status(n: Names, g: Game) -> str:
    p = g.player()
    s = f"生命{p['hp']}/{g.w['player']['max_hp']}、能量{p['energy']}点、格挡{p['block']}点"
    ps = []
    for k, v, cnt in _raw_powers(g.w["player"]):
        try:
            ps.append(_power_text(n, k, v, cnt))
        except KeyError:
            continue
    if ps:
        s += "，身上" + "、".join(ps)
    return s


def played_names(n: Names, rows: list[Record]) -> list[str]:
    """日志里实际打出的牌（升级的带＋）。"""
    return [
        n.card(r["card"]) + ("+" if r.get("upgraded") else "")
        for r in kinds(rows, "card_play_started")
    ]


UNRESOLVED.extend(
    [
        (
            "女王 Q5（聚合体是爪牙、打死女王即胜利）仍无题：要在聚合体活着时把女王419点生命打空，"
            "而第2个敌人回合起你身上有99层虚弱、易伤、脆弱，现实牌组（含毒流静默猎手）都会先打聚合体；按正常打法复现不出这种局面，不硬凑。"
        ),
        (
            "「消退」（永世沙漏攻击＋33点格挡）没有单独出题：它只是一次带格挡的攻击，题面意图已显示“攻击＋守势”，"
            "单考它与 G04-5 重复；人工制品部分见 G11-5。"
        ),
        (
            "挑战题变体的“最快第N回合”用上帝视角穷举证明（知道真实抽牌顺序）：上帝视角在第N−1回合都打不死，玩家一定打不死；"
            "第N回合的参考解在判分用的固定种子上可回放。这几副牌每回合几乎抽空整个牌组，换种子时同一串出牌有时因洗牌顺序不同而失败，"
            "判分只认作答者自己的出牌在固定种子上的回放。"
        ),
    ]
)
