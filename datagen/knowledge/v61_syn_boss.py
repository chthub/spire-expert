"""首领与精英机制 × 遗物／卡牌 的联动组。效果B＝敌人机制：去掉时换成对照遭遇（无特殊能力的敌人）。

每组：效果A＝玩家这边的遗物或牌（对照题去掉它）；效果B＝敌人机制（交互检查时换成对照遭遇）。
"""

from __future__ import annotations

from collections.abc import Callable

from datagen.knowledge.v61_engine import unit
from datagen.knowledge.v61_synergy import Ctx, Retry, group

CTRL = "OWL_MAGISTRATE_NORMAL"  # 猫头鹰法官：单个、开局无能力
CTRL2 = "TWO_TAILED_RATS_NORMAL"  # 多个敌人的对照


def mon_line(c: Ctx, i: int, *powers: str) -> str:
    assert c.b is not None
    ms = c.b.mons()
    if i >= len(ms):
        return ""
    m = ms[i]
    name = c.n.mon_engine(m["kind"])
    bits = [f"生命{m['hp']}"]
    if m["block"]:
        bits.append(f"格挡{m['block']}")
    for p in powers:
        if m["powers"].get(p):
            bits.append(f"「{c.n.power(p)}」{m['powers'][p]}{unit(p)}")
    return f"（此时{name}：{'，'.join(bits)}）"


def me_line(c: Ctx, *, block: bool = True, powers: tuple[str, ...] = ()) -> str:
    assert c.b is not None
    p = c.b.player()
    bits = [f"生命{p['hp']}"]
    if block:
        bits.append(f"格挡{p['block']}")
    for x in powers:
        if p["powers"].get(x):
            bits.append(f"「{c.n.power(x)}」{p['powers'][x]}")
    return f"（此时你：{'，'.join(bits)}）"


def wait_until(c: Ctx, cond: Callable[[Ctx], bool], turns: int = 8) -> None:
    """只结束回合，直到 cond(c) 成立；做不到就换种子。"""
    for _ in range(turns):
        if c.b is None or c.b.over:
            raise Retry
        pc = c.b.pending()
        if pc and pc.get("kind") == "monster_curse_select":
            c.b.choose("DISINTEGRATION")
            c.pre_ops.append(f"在知识的诅咒里选了{c.n.card('DISINTEGRATION')}")
        if cond(c):
            return
        c.end()
    if c.b is None or c.b.over or not cond(c):
        raise Retry


# ================================================================ 墨影幻灵：滑溜

VANTOM = "VANTOM_BOSS"
SLIP_RULE = "墨影幻灵的「滑溜」每层只挡一次失去生命：这一下不论多大都只掉1点，然后消耗1层。"


@group(
    "vantom_slippery_shiv",
    boss=VANTOM,
    char="Silent",
    cat="多段／低伤害次数",
    change="敌人失去的生命",
    mech="滑溜",
    a="刀刃之舞",
    b="滑溜",
    rule=SLIP_RULE + "小刀这类低伤害的牌先打上去，每张只浪费4点伤害就吃掉1层；层数磨完后，后面的大伤害牌才能全额生效；反过来，先打大伤害会被整下变成1点。",
    ids=["VANTOM", "SLIPPERY", "BLADE_DANCE", "SHIV", "BACKSTAB"],
    train=[(1, 0), (2, 0), (2, 10)],
    exam=[(3, 10)],
    ctrl=CTRL,
)
def _vantom_shiv(c: Ctx) -> None:
    k = c.v
    deck = ["BLADE_DANCE", "BACKSTAB"] if c.A else ["STRIKE_SILENT"] * k + ["BACKSTAB"]
    c.start(deck + ["DEFEND_SILENT"] * (5 - len(deck)), need=deck)
    c.mark()
    h0 = c.mhp()
    c.track(lambda b: mon_line(c, 0, "SLIPPERY"))
    if c.A:
        c.play("BLADE_DANCE")
        for _ in range(k):
            c.play("SHIV", 0)
    else:
        for _ in range(k):
            c.play("STRIKE_SILENT", 0)
    c.play("BACKSTAB", 0)
    c.done(h0 - c.mhp(), "这些牌打完后，敌人一共失去多少生命？")


@group(
    "vantom_slippery_poison",
    boss=VANTOM,
    char="Silent",
    cat="中毒（每回合结算）",
    change="敌人失去的生命",
    mech="滑溜",
    a="致命毒药",
    b="滑溜",
    rule=SLIP_RULE + "中毒在敌人回合开始时结算，每次结算也是一次失去生命：只掉1点并消耗1层滑溜，中毒层数照常减1。所以对墨影幻灵上毒，前几回合主要是在磨滑溜。",
    ids=["VANTOM", "SLIPPERY", "DEADLY_POISON", "POISON"],
    train=[(1, 0), (2, 10)],
    exam=[(3, 10)],
    ctrl=CTRL,
)
def _vantom_poison(c: Ctx) -> None:
    deck = ["DEADLY_POISON" if c.A else "DEFEND_SILENT"] + ["DEFEND_SILENT"] * 4
    c.start(deck, need=deck[:1], hp=200)
    c.mark()
    h0 = c.mhp()
    c.track(lambda b: mon_line(c, 0, "SLIPPERY", "POISON"))
    c.play("DEADLY_POISON" if c.A else "DEFEND_SILENT", 0 if c.A else None)
    for _ in range(c.v):
        c.end()
    c.done(h0 - c.mhp(), f"只算这{c.v}个回合里，敌人一共失去多少生命？" if c.v > 1 else "到你下个回合开始时，敌人一共失去多少生命？")


@group(
    "vantom_slippery_boomerang",
    boss=VANTOM,
    char="Ironclad",
    cat="多段／低伤害次数",
    change="敌人失去的生命",
    mech="滑溜",
    a="飞剑回旋镖",
    b="滑溜",
    rule=SLIP_RULE + "飞剑回旋镖一张牌打3段，每段都会消耗1层；先用它把层数磨掉，再打重锤这类大伤害，大伤害才不会被吞成1点。",
    ids=["VANTOM", "SLIPPERY", "SWORD_BOOMERANG", "BLUDGEON"],
    train=[(1, 0), (1, 10)],
    exam=[(2, 10)],
    ctrl=CTRL,
)
def _vantom_boomerang(c: Ctx) -> None:
    k = c.v
    first = "SWORD_BOOMERANG" if c.A else "STRIKE_IRONCLAD"
    deck = [first] * k + ["BLUDGEON"]
    c.start(deck + ["DEFEND_IRONCLAD"] * (5 - len(deck)), need=deck, energy=2)
    c.mark()
    h0 = c.mhp()
    c.track(lambda b: mon_line(c, 0, "SLIPPERY"))
    for _ in range(k):
        c.play(first, None if c.A else 0)
    c.play("BLUDGEON", 0)
    c.done(h0 - c.mhp(), "这些牌打完后，敌人一共失去多少生命？")


@group(
    "vantom_slippery_serpent",
    boss=VANTOM,
    char="Silent",
    cat="按出牌张数触发的伤害",
    change="敌人失去的生命",
    mech="滑溜",
    a="群蛇形态",
    b="滑溜",
    rule=SLIP_RULE + "群蛇形态每打出一张牌就造成4点伤害，这些小伤害各吃掉1层滑溜；在打出大伤害牌之前多打几张便宜的牌，大伤害就能少被吞。",
    ids=["VANTOM", "SLIPPERY", "SERPENT_FORM", "DEFLECT", "BACKSTAB"],
    train=[(1, 0), (2, 10)],
    exam=[(3, 10)],
    ctrl=CTRL,
)
def _vantom_serpent(c: Ctx) -> None:
    k = c.v
    first = "SERPENT_FORM" if c.A else "DEFEND_SILENT"
    deck = [first, "BACKSTAB"] + ["DEFLECT"] * 3
    c.start(deck, need=deck)
    c.mark()
    h0 = c.mhp()
    c.track(lambda b: mon_line(c, 0, "SLIPPERY"))
    c.play(first)
    for _ in range(k):
        c.play("DEFLECT")
    c.play("BACKSTAB", 0)
    c.done(h0 - c.mhp(), "这些牌打完后，敌人一共失去多少生命？")


@group(
    "vantom_slippery_kusarigama",
    boss=VANTOM,
    char="Ironclad",
    cat="按攻击牌张数计数的遗物",
    change="敌人失去的生命",
    mech="滑溜",
    a="锁镰",
    b="滑溜",
    rule=SLIP_RULE + "锁镰每满3张攻击牌就随机造成6点伤害，这一下同样只算一次失去生命、消耗1层；遗物的额外伤害在滑溜面前和小刀一样只值1点，但能替后面的重击挡掉一层。",
    ids=["VANTOM", "SLIPPERY", "KUSARIGAMA", "ANGER", "BLUDGEON"],
    train=[(3, 0), (4, 10)],
    exam=[(3, 10)],
    ctrl=CTRL,
)
def _vantom_kusa(c: Ctx) -> None:
    k = c.v
    deck = ["ANGER"] * k + ["BLUDGEON"]
    c.start(deck + ["DEFEND_IRONCLAD"] * (5 - len(deck)), relics=["KUSARIGAMA"] if c.A else [], need=deck)
    c.mark()
    h0 = c.mhp()
    c.track(lambda b: mon_line(c, 0, "SLIPPERY"))
    for _ in range(k):
        c.play("ANGER", 0)
    c.play("BLUDGEON", 0)
    c.done(h0 - c.mhp(), "这些牌打完后，敌人一共失去多少生命？")


# ================================================================ 永世沙漏：凋萎存在、人工制品

AEON = "AEONGLASS_BOSS"
WITHER_RULE = "永世沙漏的「凋萎存在」：你每累计打出6张牌（跨回合累计），就有一张凋萎加入你的手牌；凋萎不能被打出，回合结束时在手里会让你受到伤害。"


def _aeon_six(c: Ctx, first: list[str]) -> None:
    """刀刃之舞＋3张小刀＋2张牌：本场第6张牌打出时凋萎进手。"""
    c.play("BLADE_DANCE")
    for _ in range(3):
        c.play("SHIV", 0)
    for x in first:
        c.play(x, 0 if x in ("NEUTRALIZE", "STRIKE_SILENT") else None)


@group(
    "aeon_shiv_count",
    boss=AEON,
    char="Silent",
    cat="出牌张数计数",
    change="手里的凋萎张数",
    mech="凋萎存在",
    a="刀刃之舞",
    b="凋萎存在",
    rule=WITHER_RULE + "刀刃之舞一张牌变出3张0费小刀，一回合就能多打出好几张牌，凋萎来得也更快：出牌张数越多，凋萎越多。",
    ids=["AEONGLASS", "WITHERING_PRESENCE", "WITHER", "BLADE_DANCE", "SHIV", "DEFLECT"],
    train=[(2, 0), (3, 0)],
    exam=[(2, 10)],
    ctrl=CTRL,
)
def _aeon_shiv(c: Ctx) -> None:
    deck = (["BLADE_DANCE"] if c.A else ["DEFEND_SILENT"]) + ["DEFLECT"] * 4
    c.start(deck, need=deck)
    c.mark()
    c.extra = "（这是本场战斗的第一个回合，之前没有打出过牌。）"
    c.track(lambda b: f"（此时手里凋萎{b.hand().count('WITHER')}张）")
    if c.A:
        c.play("BLADE_DANCE")
        for _ in range(3):
            c.play("SHIV", 0)
    else:
        c.play("DEFEND_SILENT")
    for _ in range(c.v):
        c.play("DEFLECT")
    c.done(c.count("WITHER"), "这些牌打完后，你手里有几张凋萎？")


@group(
    "aeon_storm_of_steel",
    boss=AEON,
    char="Silent",
    cat="弃牌／手牌张数",
    change="生成的小刀张数",
    mech="凋萎存在",
    a="钢铁风暴",
    b="凋萎存在",
    rule=WITHER_RULE + "钢铁风暴按丢弃的手牌张数生成小刀，凋萎虽然不能被打出，却能被丢弃；手里多一张凋萎，就多一张小刀，同时把它从手里清掉，回合结束不再受伤。",
    ids=["AEONGLASS", "WITHERING_PRESENCE", "WITHER", "STORM_OF_STEEL", "BLADE_DANCE", "SHIV"],
    train=[(0, 0), (1, 10)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _aeon_sos(c: Ctx) -> None:
    sos = "STORM_OF_STEEL" if c.A else "DEFEND_SILENT"
    deck = ["BLADE_DANCE", "DEFLECT", "DEFLECT", "DEFLECT", sos]
    c.start(deck, need=deck)
    c.extra = ""
    _aeon_six(c, ["DEFLECT", "DEFLECT"])
    for _ in range(c.v):
        pass
    c.mark()
    c.track(lambda b: f"（此时手里小刀{b.hand().count('SHIV')}张、凋萎{b.hand().count('WITHER')}张）")
    c.play(sos)
    c.done(c.count("SHIV"), "打出后你手里有几张小刀？")


@group(
    "aeon_artifact_expose",
    boss=AEON,
    char="Silent",
    cat="减益（人工制品）",
    change="敌人身上的易伤层数",
    mech="人工制品",
    a="暴露",
    b="人工制品",
    rule="永世沙漏开局有3层人工制品，每层抵消一次负面效果：中和的虚弱、刺杀的易伤都会各吃掉1层而不生效。暴露直接去掉全部人工制品再给2层易伤，之后的负面效果才能挂上；对没有人工制品的敌人，暴露只是普通的2层易伤。",
    ids=["AEONGLASS", "ARTIFACT", "EXPOSE", "NEUTRALIZE", "ASSASSINATE", "VULNERABLE"],
    train=[(1, 0)],
    exam=[(1, 10)],
    ctrl=CTRL,
)
def _aeon_expose(c: Ctx) -> None:
    mid = "EXPOSE" if c.A else "DEFLECT"
    deck = ["NEUTRALIZE", mid, "ASSASSINATE", "DEFLECT", "DEFLECT"]
    c.start(deck, need=deck)
    c.mark()
    c.track(lambda b: mon_line(c, 0, "ARTIFACT", "VULNERABLE", "WEAK"))
    for _ in range(max(c.v, 1)):
        pass
    c.play("NEUTRALIZE", 0)
    if c.v:
        c.play(mid, 0 if c.A else None)
        c.play("ASSASSINATE", 0)
    else:
        c.play("ASSASSINATE", 0)
        c.play(mid, 0 if c.A else None)
    c.done(c.mpow("VULNERABLE"), "这些牌打完后，敌人身上有几层易伤？")


@group(
    "aeon_cloak_clasp",
    boss=AEON,
    char="Silent",
    cat="回合结束时按手牌张数",
    change="回合结束时你掉的生命",
    mech="凋萎存在",
    a="斗篷扣",
    b="凋萎存在",
    rule=WITHER_RULE + "斗篷扣在回合结束时按手牌张数给格挡，凋萎也算一张手牌；而凋萎的伤害能被格挡吸收，所以手里留着凋萎时，斗篷扣给的格挡正好替它挡伤害。",
    ids=["AEONGLASS", "WITHERING_PRESENCE", "WITHER", "CLOAK_CLASP", "BLADE_DANCE", "NEUTRALIZE"],
    train=[(0, 0), (1, 10)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _aeon_clasp(c: Ctx) -> None:
    deck = ["BLADE_DANCE", "NEUTRALIZE", "NEUTRALIZE", "STRIKE_SILENT", "STRIKE_SILENT"]
    c.start(deck, relics=["CLOAK_CLASP"] if c.A else [], need=deck)
    _aeon_six(c, ["NEUTRALIZE", "NEUTRALIZE"])
    if c.v:
        c.play("STRIKE_SILENT", 0)
    c.mark()
    c.track(lambda b: me_line(c))
    c.end()
    c.done(c.selfdmg(), "这个回合结束时，你因手里的牌（不算敌人的攻击）掉了多少生命？")


# ================================================================ 灵魂异鱼：呼唤、消逝（无实体）

FYSH = "SOUL_FYSH_BOSS"
BECKON_RULE = "灵魂异鱼塞给你的「呼唤」：回合结束时还在手里，每张让你失去6点生命（不被格挡）；它不是攻击牌。"


@group(
    "fysh_beckon_second_wind",
    boss=FYSH,
    char="Ironclad",
    cat="消耗非攻击牌",
    change="你获得的格挡",
    mech="呼唤",
    a="重振精神",
    b="呼唤",
    rule=BECKON_RULE + "重振精神消耗手里所有非攻击牌，每张给5点格挡；呼唤正好是非攻击牌，会被一起消耗：手里的呼唤越多，格挡越多，回合结束也不再因它失去生命。",
    ids=["SOUL_FYSH", "BECKON", "SECOND_WIND"],
    train=[(0, 0), (0, 10)],
    exam=[(1, 10)],
    ctrl=CTRL,
)
def _fysh_sw(c: Ctx) -> None:
    sw = "SECOND_WIND" if c.A else "DEFEND_IRONCLAD"
    deck = [sw] + ["STRIKE_IRONCLAD"] * 4 + ["DEFEND_IRONCLAD"] * 5
    c.start(deck, hp=200)
    wait_until(c, lambda c: sw in c.hand() and (c.hand().count("BECKON") == 1 + c.v if c.B else c.b.round() >= 3))
    c.mark()
    c.track(lambda b: me_line(c))
    b0 = c.blk()
    c.play(sw)
    c.done(c.blk() - b0, "这一步你获得了多少格挡？")


@group(
    "fysh_beckon_tungsten",
    boss=FYSH,
    char="Ironclad",
    cat="失去生命（每次）",
    change="回合结束时你掉的生命",
    mech="呼唤",
    a="钨合金棍",
    b="呼唤",
    rule=BECKON_RULE + "钨合金棍让你每次失去生命少1点；每张呼唤是单独的一次失去生命，所以手里有几张呼唤，钨合金棍就少掉几点。",
    ids=["SOUL_FYSH", "BECKON", "TUNGSTEN_ROD"],
    train=[(1, 0), (1, 10)],
    exam=[(2, 10)],
    ctrl=CTRL,
)
def _fysh_rod(c: Ctx) -> None:
    deck = ["DEFEND_IRONCLAD"] * 10
    c.start(deck, hp=250, relics=["TUNGSTEN_ROD"] if c.A else [])
    wait_until(c, lambda c: c.hand().count("BECKON") == c.v if c.B else c.b.round() >= 3)
    c.mark()
    c.track(lambda b: me_line(c))
    c.end()
    c.done(c.selfdmg(), "只算回合结束时手里的牌让你失去的生命，是多少？")


@group(
    "fysh_vanish_multihit",
    boss=FYSH,
    char="Silent",
    cat="多段／低伤害次数",
    change="敌人失去的生命",
    mech="无实体",
    a="刀刃之舞",
    b="无实体",
    rule="灵魂异鱼用「消逝」后获得「无实体」：你那个回合里它每次受到伤害最多掉1点。这时一张牌的伤害再高也只算1点，按次数算伤害的牌（小刀、多段）才划算；无实体回合结束后再打大伤害。",
    ids=["SOUL_FYSH", "INTANGIBLE", "BLADE_DANCE", "SHIV", "BACKSTAB"],
    train=[(1, 0), (2, 10)],
    exam=[(3, 10)],
    ctrl=CTRL,
)
def _fysh_intang(c: Ctx) -> None:
    deck = ["BLADE_DANCE" if c.A else "DEFEND_SILENT", "BACKSTAB"] + ["DEFEND_SILENT"] * 8
    c.start(deck, hp=200)
    for _ in range(8):
        if c.b is None or c.b.over:
            raise Retry
        if c.B and c.mpow("INTANGIBLE"):
            break
        if not c.B and c.b.round() == 3:
            break
        c.end()
    have = c.hand()
    if (c.A and "BLADE_DANCE" not in have) or "BACKSTAB" not in have or (c.B and not c.mpow("INTANGIBLE")):
        raise Retry
    c.mark()
    h0 = c.mhp()
    c.track(lambda b: mon_line(c, 0, "INTANGIBLE"))
    if c.A:
        c.play("BLADE_DANCE")
        for _ in range(c.v):
            c.play("SHIV", 0)
    c.play("BACKSTAB", 0)
    c.done(h0 - c.mhp(), "这些牌打完后，敌人一共失去多少生命？")


# ================================================================ 仪式兽：横冲直撞（击晕阈值）、昏眩

BEAST = "CEREMONIAL_BEAST_BOSS"




def grind(c: Ctx, target: int, until: int, cards: tuple[str, ...] = ("BLUDGEON+", "STRIKE_IRONCLAD"), turns: int = 12) -> None:
    """前置：每回合用指定牌打目标，直到它生命不高于 until（只作为“此前”的操作写进题面）。"""
    for _ in range(turns):
        if c.b is None or c.b.over:
            raise Retry
        if c.b.mons()[target]["hp"] <= until or c.b.mons()[target]["max_hp"] > 100000:
            return
        for _k in range(6):
            m = c.b.mons()[target]
            if m["hp"] <= until or m["dead"] or m["max_hp"] > 100000:
                break
            pick = next((x for x in cards if c.b.playable(x, target)), None)
            if pick is None:
                break
            c.play(pick, target)
        if c.b.mons()[target]["hp"] <= until or c.b.mons()[target]["max_hp"] > 100000:
            return
        c.end()
    raise Retry


@group(
    "beast_plow_bash",
    boss=BEAST,
    char="Ironclad",
    cat="伤害阈值（一次到位）",
    change="下一个敌人回合你受到的攻击伤害",
    mech="横冲直撞（能力）",
    a="痛击",
    b="横冲直撞（能力）",
    rule="仪式兽身上的能力「横冲直撞」写着一个层数：生命第一次降到这个数或以下时，它被击晕并失去所有力量，那个敌人回合不行动。所以关键是同一回合把它压过线；先上易伤再打重击，伤害乘1.5，往往正好能把它一回合打过阈值，省掉它这一下攻击。",
    ids=["CEREMONIAL_BEAST", "PLOW", "BASH", "BLUDGEON", "VULNERABLE"],
    train=[(40, 0), (44, 10)],
    exam=[(42, 10)],
    ctrl=CTRL,
)
def _beast_bash(c: Ctx) -> None:
    first = "BASH" if c.A else "DEFEND_IRONCLAD"
    deck = [first, "BLUDGEON", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"] + ["STRIKE_IRONCLAD"] * 5
    c.start(deck, hp=200, energy=2)
    thr = 160 if c.asc >= 8 else 150
    c.end()  # 跺地
    if c.B:
        grind(c, 0, thr + c.v, ("STRIKE_IRONCLAD",))
    wait_until(c, lambda c: first in c.hand() and "BLUDGEON" in c.hand() and c.b.player()["energy"] >= 5, turns=4)
    if c.B and (c.mhp() <= thr + 34 or c.mhp() > thr + c.v):
        raise Retry
    c.mark()
    c.track(lambda b: mon_line(c, 0, "PLOW", "STRENGTH", "VULNERABLE"))
    c.play(first, 0 if c.A else None)
    c.play("BLUDGEON", 0)
    c.end()
    c.done(c.hits_on_player(), "这个敌人回合，敌人的攻击一共打在你身上多少点伤害（含被格挡挡掉的）？")


# ================================================================ 同族小队：爪牙

KIN = "THE_KIN_BOSS"


# ================================================================ 知识恶魔：知识的诅咒（懒惰、瓦解）

DEMON = "KNOWLEDGE_DEMON_BOSS"


@group(
    "demon_sloth_whirlwind",
    boss=DEMON,
    char="Ironclad",
    cat="每回合可打出的牌数",
    change="敌人失去的生命",
    mech="懒惰",
    a="旋风斩",
    b="懒惰",
    rule="知识的诅咒里选「懒惰」后，你每回合最多打出3张牌。牌数被卡住时，单张就能吃掉全部能量的X费牌（旋风斩）不受影响，而一张张出的便宜牌会被卡在第3张。",
    ids=["KNOWLEDGE_DEMON", "SLOTH", "WHIRLWIND", "STRIKE_IRONCLAD"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _demon_sloth(c: Ctx) -> None:
    first = "WHIRLWIND" if c.A else "STRIKE_IRONCLAD"
    deck = [first] + ["STRIKE_IRONCLAD"] * 4
    c.start(deck, hp=200, need=deck)
    for _ in range(6):
        c.end()
        if c.B and c.b.pending():
            pc = c.b.pending() or {}
            ids = [x["id"] for x in pc.get("cards", [])]
            if "SLOTH_STATUS" in ids or "SLOTH" in ids:
                c.b.choose("SLOTH")
                c.pre_ops.append(f"在第二次知识的诅咒里选了{c.n.card('SLOTH')}")
                break
            c.b.choose("DISINTEGRATION")
            c.pre_ops.append(f"在第一次知识的诅咒里选了{c.n.card('DISINTEGRATION')}")
        if not c.B and c.b.round() >= 6:
            break
    if first not in c.hand() or c.hand().count("STRIKE_IRONCLAD") < 4:
        raise Retry
    c.mark()
    h0 = c.mhp()
    c.track(lambda b: mon_line(c, 0))
    strike = f"{c.n.card('STRIKE_IRONCLAD')}（造成6点伤害）"
    c.ops_text = (f"先打出{c.n.card('WHIRLWIND')}（对所有敌人造成5点伤害X次），再" if c.A else "") + f"一张接一张地打{strike}，直到打不出为止"
    if c.A:
        c.play("WHIRLWIND")
    for _ in range(5):
        if c.b.playable("STRIKE_IRONCLAD", 0):
            c.play("STRIKE_IRONCLAD", 0)
    c.done(h0 - c.mhp(), "敌人一共失去多少生命？")


# ================================================================ 女王：魂缚锁链

QUEEN = "QUEEN_BOSS"


@group(
    "queen_chains_drake",
    boss=QUEEN,
    char="Silent",
    cat="额外抽牌",
    change="你能打出的打击张数",
    mech="魂缚锁链",
    a="长蛇戒指",
    b="魂缚锁链",
    rule="女王的「魂缚锁链」让你每回合抽到的前3张牌带上魂缚，魂缚牌每回合只能打出1张。多抽的牌（第4张起）不受影响，所以额外抽牌的遗物在这场战斗里直接等于多出可以打的牌。",
    ids=["QUEEN", "CHAINS_OF_BINDING", "RING_OF_THE_DRAKE", "STRIKE_SILENT"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL2,
)
def _queen_drake(c: Ctx) -> None:
    deck = ["STRIKE_SILENT"] * 12
    c.start(deck, hp=200, relics=["RING_OF_THE_DRAKE"] if c.A else [], energy=2)
    c.end()
    c.mark()
    tgt = len(c.b.mons()) - 1
    c.ops_text = f"一张接一张地打{c.n.card('STRIKE_SILENT')}（造成6点伤害），都打向{c.n.mon_engine(c.b.mons()[tgt]['kind'])}，直到打不出为止"
    k = 0
    for _ in range(7):
        if c.b.playable("STRIKE_SILENT", tgt):
            c.play("STRIKE_SILENT", tgt)
            k += 1
    c.done(k, "一共能打出几张？")


@group(
    "queen_chains_bladedance",
    boss=QUEEN,
    char="Silent",
    cat="生成牌",
    change="你本回合造成的伤害",
    mech="魂缚锁链",
    a="刀刃之舞",
    b="魂缚锁链",
    rule="魂缚锁链只给你“抽到”的前3张牌加上魂缚；刀刃之舞这类直接生成进手牌的牌不是抽到的，不带魂缚，可以随便打。",
    ids=["QUEEN", "CHAINS_OF_BINDING", "BLADE_DANCE", "SHIV"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL2,
)
def _queen_bd(c: Ctx) -> None:
    first = "BLADE_DANCE" if c.A else "STRIKE_SILENT"
    deck = [first] * 6 + ["STRIKE_SILENT"] * 6
    c.start(deck, hp=200)
    c.end()
    wait_until(c, lambda c: first in c.hand(), turns=3)
    c.mark()
    tgt = len(c.b.mons()) - 1
    h0 = c.mhp(tgt)
    c.ops_text = f"尽量出牌，直到打不出为止（有{c.n.card('SHIV')}就先打{c.n.card('SHIV')}，攻击都打向{c.n.mon_engine(c.b.mons()[tgt]['kind'])}）"
    for _ in range(10):
        if c.b.playable("SHIV", tgt):
            c.play("SHIV", tgt)
        elif c.b.playable(first, tgt if first == "STRIKE_SILENT" else None):
            c.play(first, tgt if first == "STRIKE_SILENT" else None)
        elif c.b.playable("STRIKE_SILENT", tgt):
            c.play("STRIKE_SILENT", tgt)
    c.done(h0 - c.mhp(tgt), "这个敌人一共失去多少生命？")


# ================================================================ 实验体：激怒

TS = "TEST_SUBJECT_BOSS"


@group(
    "ts_enrage_ironwave",
    boss=TS,
    char="Ironclad",
    cat="按打出的牌类型计数",
    change="你受到的攻击伤害",
    mech="激怒",
    a="防御（技能）",
    b="激怒",
    rule="实验体第一形态的「激怒」：你每打出一张技能牌，它获得力量（进阶10每张3点）。所以拿格挡时，攻击牌附带的格挡（铁斩波）不会喂它力量，而防御这种技能每打一张都让它这回合的攻击更痛。",
    ids=["TEST_SUBJECT", "ENRAGE", "DEFEND_IRONCLAD", "IRON_WAVE"],
    train=[(1, 0), (2, 0)],
    exam=[(3, 10)],
    ctrl=CTRL,
    keys=("打防御", "改打铁斩波"),
)
def _ts_enrage(c: Ctx) -> None:
    card = "DEFEND_IRONCLAD" if c.A else "IRON_WAVE"
    deck = [card] * 3 + ["STRIKE_IRONCLAD"] * 2
    c.start(deck, hp=100, need=deck)
    c.mark()
    c.track(lambda b: mon_line(c, 0, "STRENGTH") + me_line(c))
    for _ in range(c.v):
        c.play(card, None if c.A else 0)
    c.end()
    c.done(sum(r["unblocked"] for r in c.rows if r.get("kind") == "damage" and (r.get("receiver") or {}).get("kind") == "player" and (r.get("dealer") or {}).get("kind") == "monster"), "这个敌人回合你因敌人攻击掉多少生命？")


# ================================================================ 旧日雕像：缓慢

EFFIGY = "BYGONE_EFFIGY_ELITE"
SLOW_RULE = "旧日雕像的「缓慢」：你本回合每打出一张牌，它这回合受到的攻击伤害增加10%，回合结束清零；"


@group(
    "effigy_slow_shivs",
    boss=EFFIGY,
    char="Silent",
    cat="出牌张数计数",
    change="最后一张牌造成的伤害",
    mech="缓慢",
    a="刀刃之舞",
    b="缓慢",
    rule=SLOW_RULE + "刀刃之舞一下子多出3张0费小刀，每打一张都给缓慢加一档，压轴的高伤害牌吃到的加成就越高。",
    ids=["BYGONE_EFFIGY", "SLOW", "BLADE_DANCE", "SHIV", "BACKSTAB"],
    train=[(1, 0), (2, 0)],
    exam=[(3, 10)],
    ctrl=CTRL,
)
def _effigy_shivs(c: Ctx) -> None:
    first = "BLADE_DANCE" if c.A else "DEFLECT"
    deck = [first, "BACKSTAB", "DEFLECT", "DEFLECT", "DEFLECT"]
    c.start(deck, need=deck)
    c.mark()
    if c.A:
        c.play("BLADE_DANCE")
        for _ in range(c.v):
            c.play("SHIV", 0)
    else:
        for _ in range(c.v):
            c.play("DEFLECT")
    h0 = c.mhp()
    c.play("BACKSTAB", 0)
    c.done(h0 - c.mhp(), "最后那张背刺让敌人失去多少生命？")


# ================================================================ 多尼斯异鸟：领地意识、啄击（多段）

BYRD = "BYRDONIS_ELITE"


def _byrd_peck(c: Ctx) -> bool:
    assert c.b is not None
    it = c.b.mons()[0]["intents"]
    return bool(it) and it[0].get("kind") == "Attack" and (it[0].get("times") or 1) >= 3


@group(
    "byrd_peck_flame_barrier",
    boss=BYRD,
    char="Ironclad",
    cat="按被攻击次数触发",
    change="敌人失去的生命",
    mech="啄击（3段）",
    a="火焰屏障",
    b="多段攻击",
    rule="多尼斯异鸟的啄击是3段攻击。火焰屏障是“每受到一次攻击”反伤4点，按段数算，所以对多段攻击特别有效：一次啄击就反伤12点。",
    ids=["BYRDONIS", "TERRITORIAL", "FLAME_BARRIER"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _byrd_fb(c: Ctx) -> None:
    card = "FLAME_BARRIER" if c.A else "DEFEND_IRONCLAD"
    deck = [card] * 3 + ["DEFEND_IRONCLAD"] * 7
    c.start(deck, hp=150)
    wait_until(c, lambda c: card in c.hand() and (_byrd_peck(c) if c.B else c.b.round() >= 2), turns=6)
    c.mark()
    h0 = c.mhp()
    c.play(card)
    c.end()
    c.done(h0 - c.mhp(), "到你下个回合开始时，敌人一共失去多少生命？")


@group(
    "byrd_peck_tungsten",
    boss=BYRD,
    char="Ironclad",
    cat="失去生命（每次）",
    change="你失去的生命",
    mech="啄击（3段）",
    a="钨合金棍",
    b="多段攻击",
    rule="钨合金棍让你每次失去生命少1点，按次数算；多尼斯异鸟的啄击3段各算一次，所以钨合金棍对它的每次啄击少掉3点。",
    ids=["BYRDONIS", "TUNGSTEN_ROD"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _byrd_rod(c: Ctx) -> None:
    deck = ["STRIKE_IRONCLAD"] * 10
    c.start(deck, hp=150, relics=["TUNGSTEN_ROD"] if c.A else [])
    wait_until(c, lambda c: _byrd_peck(c) if c.B else c.b.round() >= 2, turns=6)
    c.mark()
    h0 = c.php()
    c.end()
    c.done(h0 - c.php(), "这个敌人回合你一共失去多少生命？")


# ================================================================ 鬼祟珊瑚群：硬化外壳

COLONY = "SKULKING_COLONY_ELITE"


@group(
    "colony_shell_bludgeon",
    boss=COLONY,
    char="Ironclad",
    cat="单回合伤害上限",
    change="敌人失去的生命",
    mech="硬化外壳",
    a="重锤",
    b="硬化外壳",
    rule="鬼祟珊瑚群的「硬化外壳」让它每回合最多失去20点生命，超出的部分无效。一回合打出远超20点的爆发伤害会被浪费，把伤害分摊到多个回合才划算。",
    ids=["SKULKING_COLONY", "HARDENED_SHELL", "BLUDGEON"],
    train=[(1, 0)],
    exam=[(1, 10)],
    ctrl=CTRL,
)
def _colony(c: Ctx) -> None:
    big = "BLUDGEON" if c.A else "STRIKE_IRONCLAD"
    deck = [big, "STRIKE_IRONCLAD", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"]
    c.start(deck, need=deck, energy=1)
    c.mark()
    h0 = c.mhp()
    c.track(lambda b: mon_line(c, 0, "HARDENED_SHELL"))
    c.play(big, 0)
    c.play("STRIKE_IRONCLAD", 0)
    c.done(h0 - c.mhp(), "这两张牌打完后，敌人一共失去多少生命？")


# ================================================================ 花园幽灵鳗：胆小

GARD = "PHANTASMAL_GARDENERS_ELITE"


@group(
    "gardener_skittish_spray",
    boss=GARD,
    char="Silent",
    cat="群攻",
    change="所有敌人失去的生命",
    mech="胆小",
    a="匕首雨",
    b="胆小",
    rule="「胆小」是每只花园幽灵鳗各自计算的：群攻牌同时命中4只，就是4只各自本回合的第一张攻击牌，全部段数照吃，之后4只都带上格挡。",
    ids=["PHANTASMAL_GARDENER", "SKITTISH", "DAGGER_SPRAY"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL2,
)
def _gard_spray(c: Ctx) -> None:
    first = "DAGGER_SPRAY" if c.A else "STRIKE_SILENT"
    deck = [first, "STRIKE_SILENT", "STRIKE_SILENT", "DEFEND_SILENT", "DEFEND_SILENT"]
    c.start(deck, need=deck)
    c.mark()
    tot0 = sum(m["hp"] for m in c.b.mons())
    c.play(first, None if c.A else 0)
    c.play("STRIKE_SILENT", 0)
    c.play("STRIKE_SILENT", 0)
    c.done(tot0 - sum(m["hp"] for m in c.b.mons()), "这些牌打完后，所有敌人失去的生命加起来是多少？")


# ================================================================ 蜂群术士：人体蜂房

ENTO = "ENTOMANCER_ELITE"


@group(
    "ento_hive_multihit",
    boss=ENTO,
    char="Ironclad",
    cat="按命中次数触发",
    change="塞进你抽牌堆的晕眩张数",
    mech="人体蜂房",
    a="双重打击",
    b="人体蜂房",
    rule="蜂群术士的「人体蜂房」：它每被攻击命中一次（按段算），就往你抽牌堆塞入蜂房层数张晕眩。多段攻击每段都算，打它最好用单次高伤害的牌。",
    ids=["ENTOMANCER", "PERSONAL_HIVE", "DAZED", "TWIN_STRIKE"],
    train=[(1, 0)],
    exam=[(2, 10)],
    ctrl=CTRL,
)
def _ento(c: Ctx) -> None:
    card = "TWIN_STRIKE" if c.A else "STRIKE_IRONCLAD"
    deck = [card] * 2 + ["DEFEND_IRONCLAD"] * 3
    c.start(deck, need=[card] * c.v)
    c.mark()
    for _ in range(c.v):
        c.play(card, 0)
    c.done(c.count("DAZED", "draw_pile"), "这些牌打完后，你的抽牌堆里有几张晕眩？")


@group(
    "ento_hive_shivs",
    boss=ENTO,
    char="Silent",
    cat="按命中次数触发",
    change="塞进你抽牌堆的晕眩张数",
    mech="人体蜂房",
    a="刀刃之舞",
    b="人体蜂房",
    rule="「人体蜂房」按命中次数塞晕眩：小刀每张都是一次命中，刀刃之舞的3张小刀打出去就是3次触发，伤害不高却塞来一堆晕眩。",
    ids=["ENTOMANCER", "PERSONAL_HIVE", "DAZED", "BLADE_DANCE", "SHIV"],
    train=[(2, 0)],
    exam=[(3, 10)],
    ctrl=CTRL,
)
def _ento_shiv(c: Ctx) -> None:
    first = "BLADE_DANCE" if c.A else "DEFLECT"
    deck = [first, "BACKSTAB", "DEFLECT", "DEFLECT", "DEFLECT"]
    c.start(deck, need=deck)
    c.mark()
    c.play(first)
    if c.A:
        for _ in range(c.v):
            c.play("SHIV", 0)
    c.play("BACKSTAB", 0)
    c.done(c.count("DAZED", "draw_pile"), "这些牌打完后，你的抽牌堆里有几张晕眩？")


# ================================================================ 感染棱柱：活力火花／污染

PRISM = "INFESTED_PRISMS_ELITE"


@group(
    "prism_spark_defend",
    boss=PRISM,
    char="Ironclad",
    cat="按打出技能牌计数",
    change="你受到的攻击伤害",
    mech="活力火花",
    a="防御（技能）",
    b="活力火花",
    rule="感染棱柱的「活力火花」让你的技能牌带上污染：每打出一张技能，你获得污染，本回合每次受到的攻击伤害都增加污染层数。所以对它拿格挡要算账：防御给5点格挡，却让它这一下攻击变痛；攻击牌附带的格挡（铁斩波）不触发污染。",
    ids=["INFESTED_PRISM", "VITAL_SPARK", "TAINTED", "DEFEND_IRONCLAD", "IRON_WAVE"],
    train=[(1, 0), (2, 0)],
    exam=[(3, 10)],
    ctrl=CTRL,
    keys=("打防御", "改打铁斩波"),
)
def _prism(c: Ctx) -> None:
    card = "DEFEND_IRONCLAD" if c.A else "IRON_WAVE"
    deck = [card] * 3 + ["STRIKE_IRONCLAD"] * 2
    c.start(deck, hp=100, need=deck)
    c.mark()
    c.track(lambda b: me_line(c, powers=("TAINTED",)))
    for _ in range(c.v):
        c.play(card, None if c.A else 0)
    c.end()
    c.done(c.hits_on_player(), "这个敌人回合，敌人的攻击一共打在你身上多少点伤害（含被格挡挡掉的）？")


# ================================================================ 骑士团伙：恶咒、抑制

KNIGHTS = "KNIGHTS_ELITE"


@group(
    "knights_hex_fnp",
    boss=KNIGHTS,
    char="Ironclad",
    cat="消耗",
    change="回合结束时你获得的格挡",
    mech="恶咒（虚无）",
    a="无惧疼痛",
    b="恶咒",
    rule="幽灵骑士的「恶咒」让你所有牌带虚无：回合结束时手里剩下的牌全部被消耗。无惧疼痛每消耗一张牌给3点格挡，于是没打出去的手牌在回合结束时全部变成格挡，正好用来挡敌人这回合的攻击。",
    ids=["SPECTRAL_KNIGHT", "HEX", "FEEL_NO_PAIN"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL2,
)
def _kn_fnp(c: Ctx) -> None:
    first = "FEEL_NO_PAIN" if c.A else "DEFEND_IRONCLAD"
    deck = [first] + ["STRIKE_IRONCLAD"] * 9
    c.start(deck, hp=150)
    c.end()
    wait_until(c, lambda c: first in c.hand(), turns=1)
    c.mark()
    c.play(first)
    b0 = c.blk()
    c.track(lambda b: me_line(c))
    c.end()
    gained = sum(r["amount"] for r in c.rows if r.get("kind") == "block" and (r.get("receiver") or {}).get("kind") == "player")
    _ = b0
    c.done(gained, "从你结束回合到敌人行动前，你获得了多少格挡？")


@group(
    "knights_suppress_bash",
    boss=KNIGHTS,
    char="Ironclad",
    cat="依赖升级的牌",
    change="痛击+造成的伤害",
    mech="抑制（降级）",
    a="升级过的痛击",
    b="抑制",
    rule="魔法骑士的「抑制」在它存活时把你所有牌降级（手牌、牌堆都算）。依赖升级数值的牌在这期间按未升级结算；打死魔法骑士后才恢复。",
    ids=["MAGI_KNIGHT", "SUPPRESS", "BASH"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL2,
    keys=("痛击已升级", "痛击未升级"),
)
def _kn_sup(c: Ctx) -> None:
    card = "BASH+" if c.A else "BASH"
    deck = [card] * 4 + ["DEFEND_IRONCLAD"] * 6
    c.start(deck, hp=150)
    for _ in range(4):
        if c.B and c.b.player()["powers"].get("DAMPEN"):
            break
        c.end()
    if "BASH" not in c.hand() or (c.B and not c.b.player()["powers"].get("DAMPEN")) or (not c.B and c.b.round() < 3):
        raise Retry
    c.mark()
    h0 = c.mhp(0)
    c.play(card if c.b.playable(card, 0) else "BASH", 0)
    c.done(h0 - c.mhp(0), "这张痛击让目标失去多少生命？")


# ================================================================ 机甲骑士：喷火器（灼伤进手）

MECHA = "MECHA_KNIGHT_ELITE"


@group(
    "mecha_burn_second_wind",
    boss=MECHA,
    char="Ironclad",
    cat="消耗非攻击牌",
    change="你获得的格挡",
    mech="喷火器（灼伤）",
    a="重振精神",
    b="灼伤",
    rule="机甲骑士的喷火器把4张灼伤直接塞进你手牌。灼伤是非攻击牌，重振精神会把它们一起消耗、每张换5点格挡，同时免掉回合结束时灼伤的伤害。",
    ids=["MECHA_KNIGHT", "BURN", "SECOND_WIND"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _mecha_sw(c: Ctx) -> None:
    sw = "SECOND_WIND" if c.A else "DEFEND_IRONCLAD"
    deck = [sw] * 2 + ["STRIKE_IRONCLAD"] * 8
    c.start(deck, hp=200)
    wait_until(c, lambda c: sw in c.hand() and (c.hand().count("BURN") >= 2 if c.B else c.b.round() >= 3), turns=5)
    c.mark()
    b0 = c.blk()
    c.track(lambda b: me_line(c))
    c.play(sw)
    c.done(c.blk() - b0, "这一步你获得了多少格挡？")


@group(
    "mecha_artifact_bash",
    boss=MECHA,
    char="Ironclad",
    cat="减益（人工制品）",
    change="打击造成的伤害",
    mech="人工制品",
    a="痛击",
    b="人工制品",
    rule="机甲骑士开局有3层人工制品，痛击的易伤会被抵消掉一层而不生效；之后的攻击不会按易伤加成。对没有人工制品的敌人，痛击之后的攻击才吃到1.5倍。",
    ids=["MECHA_KNIGHT", "ARTIFACT", "BASH", "VULNERABLE"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _mecha_art(c: Ctx) -> None:
    first = "BASH" if c.A else "DEFEND_IRONCLAD"
    deck = [first, "STRIKE_IRONCLAD", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"]
    c.start(deck, need=deck)
    c.mark()
    c.track(lambda b: mon_line(c, 0, "ARTIFACT", "VULNERABLE"))
    c.play(first, 0 if c.A else None)
    h0 = c.mhp()
    c.play("STRIKE_IRONCLAD", 0)
    c.done(h0 - c.mhp(), "最后那张打击让敌人失去多少生命？")


# ================================================================ 异蛙寄生虫：感染

PHROG = "PHROG_PARASITE_ELITE"


@group(
    "phrog_infection_second_wind",
    boss=PHROG,
    char="Ironclad",
    cat="消耗非攻击牌",
    change="你获得的格挡",
    mech="感染（状态牌）",
    a="重振精神",
    b="感染",
    rule="异蛙寄生虫往你牌堆塞「感染」：不能被打出，回合结束在手里受到伤害。它是非攻击牌，重振精神能把手里的感染一起消耗，每张给5点格挡。",
    ids=["PHROG_PARASITE", "INFECTION", "SECOND_WIND"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _phrog_sw(c: Ctx) -> None:
    sw = "SECOND_WIND" if c.A else "DEFEND_IRONCLAD"
    deck = [sw] * 2 + ["STRIKE_IRONCLAD"] * 4
    c.start(deck, hp=200)
    wait_until(c, lambda c: sw in c.hand() and (c.hand().count("INFECTION") >= 1 if c.B else c.b.round() >= 3), turns=6)
    c.mark()
    b0 = c.blk()
    c.track(lambda b: me_line(c))
    c.play(sw)
    c.done(c.blk() - b0, "这一步你获得了多少格挡？")


# ================================================================ 瀑布巨兽：即将爆发 → 爆炸（攻击）

GIANT = "WATERFALL_GIANT_BOSS"


def _giant_ready(c: Ctx) -> bool:
    """它已“死亡”、下个敌人回合就爆炸（意图是攻击）。"""
    assert c.b is not None
    m = c.b.mons()[0]
    return m["max_hp"] > 100000 and bool(m["intents"]) and m["intents"][0].get("kind") in ("Attack", "DeathBlow")


@group(
    "giant_explode_weak",
    boss=GIANT,
    char="Ironclad",
    cat="减益（攻击伤害倍率）",
    change="爆炸打在你身上的伤害",
    mech="爆炸（蒸汽喷发层数）",
    a="虚弱药水",
    b="爆炸",
    rule="瀑布巨兽“死后”会即将爆发，再下个敌人回合爆炸：爆炸是一次攻击，伤害等于死亡时的蒸汽喷发层数。既然是攻击，在它即将爆发期间给它上虚弱，爆炸就只打75%（向下取整）；击杀前上的虚弱会在它“死亡”时被清掉。",
    ids=["WATERFALL_GIANT", "STEAM_ERUPTION", "WEAK_POTION", "WEAK"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _giant_weak(c: Ctx) -> None:
    deck = ["BLUDGEON+"] * 3 + ["STRIKE_IRONCLAD"] * 4 + ["DEFEND_IRONCLAD"] * 3
    c.start(deck, hp=400, potions=["WEAK_POTION"] if c.A else [], energy=1)
    if c.B:
        grind(c, 0, 0, ("BLUDGEON+", "STRIKE_IRONCLAD"), turns=14)
        wait_until(c, _giant_ready, turns=2)
    else:
        wait_until(c, lambda c: c.b.round() >= 3, turns=3)
    c.mark(hand=False, piles=False)
    if c.A:
        c.potion(0, 0)
    c.end()
    c.done(c.hits_on_player(), "这个敌人回合，敌人的攻击一共打在你身上多少点伤害（含被格挡挡掉的）？")


# ================================================================ 无厌沙虫：沙坑、狂乱逃离

SAND = "THE_INSATIABLE_BOSS"


@group(
    "insatiable_escape_energy",
    boss=SAND,
    char="Ironclad",
    cat="能量来源",
    change="打完后沙虫身上的沙坑",
    mech="沙坑与狂乱逃离",
    a="棱彩宝石",
    b="狂乱逃离",
    rule="无厌沙虫的沙坑在敌人回合开始时减1，归零你就输了；狂乱逃离每打出一张让沙坑＋1，但这张牌本场耗能也＋1。每回合多1点能量就能多打一张狂乱逃离，多续一回合。",
    ids=["THE_INSATIABLE", "SANDPIT", "FRANTIC_ESCAPE", "PRISMATIC_GEM"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _sand_energy(c: Ctx) -> None:
    deck = ["DEFEND_IRONCLAD"] * 10
    c.start(deck, hp=200, relics=["PRISMATIC_GEM"] if c.A else [], energy=0)
    wait_until(c, lambda c: c.hand().count("FRANTIC_ESCAPE") >= 4 if c.B else c.b.round() >= 3, turns=4)
    c.mark()
    c.track(lambda b: mon_line(c, 0, "SANDPIT") + f"（你剩{b.player()['energy']}点能量）")
    c.ops_text = f"只打{c.n.card('FRANTIC_ESCAPE')}，能打几张打几张"
    k = 0
    for _ in range(6):
        if c.B and c.b.playable("FRANTIC_ESCAPE"):
            c.play("FRANTIC_ESCAPE")
            k += 1
    c.done(c.mpow("SANDPIT") if c.B else k, f"打完后{c.n.mon('THE_INSATIABLE')}身上的「{c.n.power('SANDPIT')}」是几层？")


# ================================================================ 乐加维林族母：沉睡与覆甲、灵魂汲取

LAGA = "LAGAVULIN_MATRIARCH_BOSS"


@group(
    "laga_siphon_multihit",
    boss=LAGA,
    char="Ironclad",
    cat="力量（每段加成）",
    change="这张牌造成的伤害",
    mech="灵魂汲取（负力量）",
    a="重锤",
    b="灵魂汲取",
    rule="乐加维林族母的「灵魂汲取」让你失去力量，力量变成负数后，每一段攻击都要减掉这个数：多段攻击被扣好几次，单次大伤害只被扣一次。",
    ids=["LAGAVULIN_MATRIARCH", "SOUL_SIPHON", "BLUDGEON", "TWIN_STRIKE", "STRENGTH"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
    keys=("打重锤", "改打双重打击"),
)
def _laga_siphon(c: Ctx) -> None:
    card = "BLUDGEON" if c.A else "TWIN_STRIKE"
    deck = [card] * 3 + ["DEFEND_IRONCLAD"] * 4 + ["STRIKE_IRONCLAD"] * 3
    c.start(deck, hp=300)
    wait_until(c, lambda c: (c.b.player()["powers"].get("STRENGTH", 0) < 0 if c.B else c.b.round() >= 4) and card in c.hand() and c.b.player()["energy"] >= 3, turns=10)
    c.mark()
    h0 = c.mhp()
    c.play(card, 0)
    c.done(h0 - c.mhp(), "这张牌让敌人失去多少生命？")


@group(
    "laga_poison_wake",
    boss=LAGA,
    char="Silent",
    cat="中毒（失去生命）",
    change="两个敌人回合里你受到的攻击伤害",
    mech="沉睡（失去生命即醒）",
    a="扭曲漏斗",
    b="沉睡",
    rule="乐加维林族母开局沉睡、带12点覆甲：只要失去生命就立即苏醒（被叫醒的那个敌人回合不行动）。中毒每回合直接扣生命、无视格挡，所以开局上毒会在第1个敌人回合把它叫醒，第2个敌人回合它就开始攻击；不上毒它会多睡几回合。",
    ids=["LAGAVULIN_MATRIARCH", "ASLEEP", "PLATING", "TWISTED_FUNNEL", "POISON"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
)
def _laga_poison(c: Ctx) -> None:
    deck = ["DEFEND_SILENT"] * 10
    c.start(deck, hp=150, relics=["TWISTED_FUNNEL"] if c.A else [])
    c.mark()
    c.end()
    c.end()
    c.done(c.hits_on_player(), "这两个敌人回合里，敌人的攻击一共打在你身上多少点伤害（含被格挡挡掉的）？")


# ================================================================ 帝皇蟹：遭到包围（背后×1.5）

KAISER = "KAISER_CRAB_BOSS"


@group(
    "kaiser_surround_target",
    boss=KAISER,
    char="Ironclad",
    cat="有目标与无目标的牌",
    change="下个敌人回合你受到的攻击伤害",
    mech="遭到包围",
    a="打击（指定目标）",
    b="遭到包围",
    rule="帝皇蟹的「遭到包围」：你背后的那只钳子攻击伤害×1.5；开局你背对碾碎爪。打出有目标的牌（或药水）会转身面向目标；群攻牌没有目标，不会转身。所以想少挨背刺，就把一张有目标的牌打向背后那只。",
    ids=["CRUSHER", "ROCKET", "BACK_ATTACK_LEFT", "STRIKE_IRONCLAD", "THUNDERCLAP"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL2,
    keys=("打击打向碾碎爪", "改打闪电霹雳"),
)
def _kaiser(c: Ctx) -> None:
    card = "STRIKE_IRONCLAD" if c.A else "THUNDERCLAP"
    deck = [card, "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"]
    c.start(deck, hp=150, need=deck)
    c.mark()
    c.play(card, 0 if c.A else None)
    c.end()
    c.done(c.hits_on_player(), "这个敌人回合，敌人的攻击一共打在你身上多少点伤害（含被格挡挡掉的）？")


# ================================================================ 骇鳗：尖叫（击晕阈值）

EEL = "TERROR_EEL_ELITE"


@group(
    "eel_shriek_bash",
    boss=EEL,
    char="Ironclad",
    cat="伤害阈值（一次到位）",
    change="下一个敌人回合你受到的攻击伤害",
    mech="尖叫",
    a="痛击",
    b="尖叫",
    rule="骇鳗的「尖叫」写着一个生命阈值：第一次降到它或以下就被击晕一回合（那个敌人回合不攻击），随后用恐吓给你大量易伤。先上易伤再出重击，常能在同一回合压过阈值、白赚一个不挨打的敌人回合。",
    ids=["TERROR_EEL", "SHRIEK", "BASH", "BLUDGEON", "VULNERABLE"],
    train=[(40, 0), (44, 10)],
    exam=[(42, 10)],
    ctrl=CTRL,
)
def _eel(c: Ctx) -> None:
    first = "BASH" if c.A else "DEFEND_IRONCLAD"
    deck = [first, "BLUDGEON", "STRIKE_IRONCLAD", "STRIKE_IRONCLAD", "STRIKE_IRONCLAD"]
    c.start(deck, hp=200, energy=2, need=deck)
    thr = 75 if c.asc >= 8 else 70
    if c.B:
        grind(c, 0, thr + c.v, ("STRIKE_IRONCLAD",))
    c.end()
    if len(c.hand()) < 5:
        raise Retry
    if c.B and (c.mhp() <= thr + 34 or c.mhp() > thr + c.v):
        raise Retry
    c.mark()
    c.track(lambda b: mon_line(c, 0, "SHRIEK", "VULNERABLE"))
    c.play(first, 0 if c.A else None)
    c.play("BLUDGEON", 0)
    c.end()
    c.done(c.hits_on_player(), "这个敌人回合，敌人的攻击一共打在你身上多少点伤害（含被格挡挡掉的）？")


# ================================================================ 同族小队：爪牙



@group(
    "kin_minion_focus",
    boss=KIN,
    char="Silent",
    cat="敌人死亡时连带",
    change="所有敌人失去的生命",
    mech="爪牙",
    a="背刺（集中打神官）",
    b="爪牙",
    rule="两名同族信徒带「爪牙」：同族神官一死它们立刻随之死亡、战斗胜利。所以神官残血时，把单体高伤害集中打在神官身上，比用群攻平摊伤害有效得多。",
    ids=["KIN_PRIEST", "KIN_FOLLOWER", "MINION", "BACKSTAB", "DAGGER_SPRAY"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL2,
    keys=("背刺打神官", "改打匕首雨"),
)
def _kin_focus(c: Ctx) -> None:
    card = "BACKSTAB" if c.A else "DAGGER_SPRAY"
    deck = [card] * 2 + ["STRIKE_SILENT"] * 5 + ["SUCKER_PUNCH"] * 3
    c.start(deck, hp=300, energy=2)
    tgt = len(c.b.mons()) - 1
    grind(c, tgt, 10, ("SUCKER_PUNCH", "STRIKE_SILENT"))
    if c.mhp(tgt) < 6:
        raise Retry
    wait_until(c, lambda c: card in c.hand() and c.b.player()["energy"] >= 1, turns=4)
    c.mark()
    tot0 = sum(m["hp"] for m in c.b.mons())
    c.play(card, tgt if c.A else None)
    c.done(tot0 - sum(m["hp"] for m in c.b.mons()), "这张牌结算完后，所有敌人失去的生命加起来是多少？")


# ================================================================ 多段攻击 × 按次数结算的遗物与牌（各首领／精英的多段招式）


def _multi(c: Ctx) -> bool:
    assert c.b is not None
    return any(
        (i.get("kind") == "Attack" and (i.get("times") or 1) >= 2)
        for m in c.b.mons()
        if not m["dead"]
        for i in m["intents"]
    )


MULTI = {
    # 遭遇: (称呼, 对照遭遇, 题库进阶)
    "THE_KIN_BOSS": ("同族信徒的快斩", CTRL2),
    "KAISER_CRAB_BOSS": ("帝皇蟹的多段攻击", CTRL2),
    "QUEEN_BOSS": ("火炬头聚合体的光束", CTRL2),
    "KNOWLEDGE_DEMON_BOSS": ("知识恶魔的知识过载", CTRL),
    "ENTOMANCER_ELITE": ("蜂群术士的多段攻击", CTRL),
    "DECIMILLIPEDE_ELITE": ("残杀千足虫的扭动", CTRL2),
    "PHANTASMAL_GARDENERS_ELITE": ("花园幽灵鳗的多段攻击", CTRL2),
    "INFESTED_PRISMS_ELITE": ("感染棱柱的旋风", CTRL),
    "SOUL_NEXUS_ELITE": ("灵魂枢纽的多段攻击", CTRL),
    "TERROR_EEL_ELITE": ("骇鳗的撕扯", CTRL),
}


def _mk_multi(enc: str, label: str, ctrl: str) -> None:
    short = enc.lower().removesuffix("_boss").removesuffix("_elite")

    @group(
        f"{short}_multihit_tungsten",
        boss=enc,
        char="Ironclad",
        cat="失去生命（每次）",
        change="你失去的生命",
        mech=f"多段攻击（{label}）",
        a="钨合金棍",
        b="多段攻击",
        rule=f"钨合金棍让你每次失去生命少1点，按次数算；{label}是多段攻击，每一段打穿格挡都是单独的一次失去生命，所以段数越多，钨合金棍省下的生命越多。",
        ids=[enc, "TUNGSTEN_ROD"],
        train=[(0, 0)],
        exam=[(0, 10)],
        ctrl=ctrl,
    )
    def _t(c: Ctx) -> None:
        c.start(["STRIKE_IRONCLAD"] * 10, hp=150, relics=["TUNGSTEN_ROD"] if c.A else [])
        wait_until(c, lambda c: _multi(c) if c.B else c.b.round() >= 2, turns=8)
        c.mark(hand=False, piles=False)
        h0 = c.php()
        c.end()
        c.done(h0 - c.php(), "这个敌人回合你一共失去多少生命？")

    @group(
        f"{short}_multihit_flame_barrier",
        boss=enc,
        char="Ironclad",
        cat="按被攻击次数触发",
        change="敌人失去的生命",
        mech=f"多段攻击（{label}）",
        a="火焰屏障",
        b="多段攻击",
        rule=f"火焰屏障是“这个回合每受到一次攻击”就反伤4点，按段数算；{label}是多段攻击，每一段都会挨一次反伤。",
        ids=[enc, "FLAME_BARRIER"],
        train=[(0, 0)],
        exam=[(0, 10)],
        ctrl=ctrl,
    )
    def _f(c: Ctx) -> None:
        card = "FLAME_BARRIER" if c.A else "DEFEND_IRONCLAD"
        c.start([card] * 4 + ["DEFEND_IRONCLAD"] * 6, hp=150)
        wait_until(c, lambda c: card in c.hand() and (_multi(c) if c.B else c.b.round() >= 2), turns=8)
        c.mark()
        tot0 = sum(m["hp"] for m in c.b.mons() if not m["dead"])
        alive0 = [m["uid"] for m in c.b.mons() if not m["dead"]]
        c.play(card)
        c.end()
        tot1 = sum(m["hp"] for m in c.b.mons() if m["uid"] in alive0 and not m["dead"])
        c.done(tot0 - tot1, "到你下个回合开始时，所有敌人一共失去多少生命？")


for _enc, (_label, _ctrl) in MULTI.items():
    _mk_multi(_enc, _label, _ctrl)


@group(
    "effigy_slow_anger",
    boss=EFFIGY,
    char="Ironclad",
    cat="出牌张数计数",
    change="重锤造成的伤害",
    mech="缓慢",
    a="愤怒",
    b="缓慢",
    rule=SLOW_RULE + "0费的愤怒每打一张就给缓慢加一档，攒几张再打重锤这类大伤害牌，加成按百分比放大。",
    ids=["BYGONE_EFFIGY", "SLOW", "ANGER", "BLUDGEON"],
    train=[(1, 0), (2, 10)],
    exam=[(3, 10)],
    ctrl=CTRL,
)
def _effigy_anger(c: Ctx) -> None:
    deck = ["ANGER"] * c.v + ["BLUDGEON"] + ["DEFEND_IRONCLAD"] * (4 - c.v)
    c.start(deck, need=deck)
    c.mark()
    if c.A:
        for _ in range(c.v):
            c.play("ANGER", 0)
    h0 = c.mhp()
    c.play("BLUDGEON", 0)
    c.done(h0 - c.mhp(), "最后那张重锤让敌人失去多少生命？")


@group(
    "laga_plating_twin",
    boss=LAGA,
    char="Ironclad",
    cat="多段／格挡",
    change="她失去的生命",
    mech="沉睡与覆甲（开局12点格挡）",
    a="重锤",
    b="开局格挡",
    rule="乐加维林族母开局带覆甲、已有12点格挡，只有失去生命才会苏醒。多段小伤害先被格挡吃掉，不掉血也就不会叫醒她；一下大伤害打穿格挡才会让她掉血、立刻苏醒。",
    ids=["LAGAVULIN_MATRIARCH", "PLATING", "ASLEEP", "BLUDGEON", "TWIN_STRIKE"],
    train=[(0, 0)],
    exam=[(0, 10)],
    ctrl=CTRL,
    keys=("打重锤", "改打双重打击"),
)
def _laga_twin(c: Ctx) -> None:
    card = "BLUDGEON" if c.A else "TWIN_STRIKE"
    deck = [card, "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"]
    c.start(deck, need=deck)
    c.mark()
    h0 = c.mhp()
    c.track(lambda b: mon_line(c, 0, "PLATING", "ASLEEP"))
    c.play(card, 0)
    c.done(h0 - c.mhp(), "这张牌让她失去多少生命？")


@group(
    "insatiable_escape_afterimage",
    boss=SAND,
    char="Silent",
    cat="按出牌张数触发",
    change="你获得的格挡",
    mech="狂乱逃离（可打出的状态牌）",
    a="余像",
    b="狂乱逃离",
    rule="狂乱逃离虽然是沙虫塞进来的牌，打出它也算你打出了一张牌：余像这类“每打出一张牌”触发的效果照样触发。续沙坑的同时顺手拿格挡。",
    ids=["THE_INSATIABLE", "FRANTIC_ESCAPE", "AFTERIMAGE"],
    train=[(2, 0)],
    exam=[(2, 10)],
    ctrl=CTRL,
)
def _sand_ai(c: Ctx) -> None:
    first = "AFTERIMAGE" if c.A else "DEFEND_SILENT"
    deck = [first] * 3 + ["DEFEND_SILENT"] * 7
    c.start(deck, hp=200, energy=1)
    wait_until(c, lambda c: first in c.hand() and (c.hand().count("FRANTIC_ESCAPE") >= c.v if c.B else c.b.round() >= 3), turns=4)
    c.mark()
    c.play(first)
    b0 = c.blk()
    c.ops_text = ""
    for _ in range(c.v):
        if c.B and c.b.playable("FRANTIC_ESCAPE"):
            c.play("FRANTIC_ESCAPE")
        elif not c.B and c.b.playable("DEFLECT"):
            c.play("DEFLECT")
    c.done(c.blk() - b0, f"打出{c.n.card(first)}之后这几张牌一共让你获得多少格挡？")
