"""通用联动（不涉及首领）：遗物×卡牌，各角色都有。去掉的两个效果都是玩家这边的遗物或牌。"""

from __future__ import annotations

from datagen.knowledge.v61_engine import Battle
from datagen.knowledge.v61_synergy import Ctx, Retry, group

CTRL = "OWL_MAGISTRATE_NORMAL"


def blk_line(c: Ctx) -> str:
    assert c.b is not None
    return f"（此时你的格挡{c.b.player()['block']}）"


def mon_hp(c: Ctx) -> str:
    assert c.b is not None
    m = c.b.mons()[0]
    return f"（此时{c.n.mon_engine(m['kind'])}生命{m['hp']}）"


# ================================================================ 铁甲战士


@group(
    "ic_inflame_twin",
    boss=None,
    char="Ironclad",
    cat="力量（每段加成）",
    change="双重打击造成的伤害",
    mech="双重打击（多段）",
    a="燃烧",
    b="双重打击",
    rule="力量加在每一段伤害上：燃烧给的2点力量，单次攻击只多2点，双重打击打两段就多4点。力量越高，多段牌越占便宜。",
    ids=["INFLAME", "TWIN_STRIKE", "STRENGTH"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _ic_twin(c: Ctx) -> None:
    first = "INFLAME" if c.A else "DEFEND_IRONCLAD"
    atk = "TWIN_STRIKE" if c.B else "STRIKE_IRONCLAD"
    deck = [first, atk, "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"]
    c.start(deck, enc=CTRL, need=deck)
    c.mark()
    c.play(first)
    h0 = c.mhp()
    c.play(atk, 0)
    c.done(h0 - c.mhp(), f"最后那张{c.n.card(atk)}让敌人失去多少生命？")


@group(
    "ic_fnp_second_wind",
    boss=None,
    char="Ironclad",
    cat="消耗",
    change="你获得的格挡",
    mech="重振精神（批量消耗）",
    a="无惧疼痛",
    b="重振精神",
    rule="无惧疼痛按“每消耗一张牌”给格挡；重振精神一次消耗手里所有非攻击牌，每张都触发一次无惧疼痛，再加上它自己每张给的格挡，非攻击牌越多收益越高。",
    ids=["FEEL_NO_PAIN", "SECOND_WIND"],
    train=[(2, 0)],
    exam=[(3, 10)],
)
def _ic_fnp(c: Ctx) -> None:
    first = "FEEL_NO_PAIN" if c.A else "STRIKE_IRONCLAD"
    sw = "SECOND_WIND" if c.B else "DEFEND_IRONCLAD"
    deck = [first, sw] + ["DEFEND_IRONCLAD"] * c.v + ["STRIKE_IRONCLAD"] * (3 - c.v)
    c.start(deck, enc=CTRL, need=deck)
    c.mark()
    c.play(first, None if c.A else 0)
    b0 = c.blk()
    c.track(lambda b: blk_line(c))
    c.play(sw)
    c.done(c.blk() - b0, f"打出{c.n.card(sw)}这一步，你一共获得多少格挡？")


@group(
    "ic_cruelty_bash",
    boss=None,
    char="Ironclad",
    cat="易伤倍率",
    change="打击造成的伤害",
    mech="易伤",
    a="残酷",
    b="痛击",
    rule="残酷让有易伤的敌人额外受到25%伤害，它只在敌人身上有易伤时才起作用；与易伤的50%一起乘到伤害上，最后向下取整。",
    ids=["CRUELTY", "BASH", "VULNERABLE", "STRIKE_IRONCLAD"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _ic_cruelty(c: Ctx) -> None:
    first = "CRUELTY" if c.A else "DEFEND_IRONCLAD"
    second = "BASH" if c.B else "DEFEND_IRONCLAD"
    deck = [first, second, "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"]
    c.start(deck, enc=CTRL, need=[first, second, "STRIKE_IRONCLAD"], energy=1)
    c.mark()
    c.play(first)
    c.play(second, 0 if c.B else None)
    h0 = c.mhp()
    c.play("STRIKE_IRONCLAD", 0)
    c.done(h0 - c.mhp(), "最后那张打击让敌人失去多少生命？")


@group(
    "ic_charon_second_wind",
    boss=None,
    char="Ironclad",
    cat="消耗",
    change="敌人失去的生命",
    mech="重振精神（批量消耗）",
    a="卡戎之灰",
    b="重振精神",
    rule="卡戎之灰每消耗一张牌就对所有敌人造成3点伤害；重振精神一口气消耗手里所有非攻击牌，每张都触发一次。",
    ids=["CHARONS_ASHES", "SECOND_WIND"],
    train=[(2, 0)],
    exam=[(3, 10)],
)
def _ic_charon(c: Ctx) -> None:
    sw = "SECOND_WIND" if c.B else "DEFEND_IRONCLAD"
    deck = [sw] + ["DEFEND_IRONCLAD"] * c.v + ["STRIKE_IRONCLAD"] * (4 - c.v)
    c.start(deck, enc=CTRL, relics=["CHARONS_ASHES"] if c.A else [], need=deck)
    c.mark()
    h0 = c.mhp()
    c.play(sw)
    c.done(h0 - c.mhp(), "这一步敌人失去多少生命？")


@group(
    "ic_rupture_hemokinesis",
    boss=None,
    char="Ironclad",
    cat="失去生命（自伤）",
    change="之后打击造成的伤害",
    mech="御血术（自伤）",
    a="撕裂",
    b="御血术",
    rule="撕裂：你在自己回合失去生命时获得1点力量。御血术先让你失去2点生命，于是触发撕裂，之后的攻击都带上这1点力量。",
    ids=["RUPTURE", "HEMOKINESIS", "STRENGTH"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _ic_rupture(c: Ctx) -> None:
    first = "RUPTURE" if c.A else "DEFEND_IRONCLAD"
    second = "HEMOKINESIS" if c.B else "STRIKE_IRONCLAD"
    deck = [first, second, "STRIKE_IRONCLAD", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD"]
    c.start(deck, enc=CTRL, need=deck)
    c.mark()
    c.play(first)
    c.play(second, 0)
    h0 = c.mhp()
    c.play("STRIKE_IRONCLAD", 0)
    c.done(h0 - c.mhp(), "最后那张打击让敌人失去多少生命？")


# ================================================================ 静默猎手


@group(
    "si_accuracy_bladedance",
    boss=None,
    char="Silent",
    cat="生成牌（小刀）",
    change="敌人失去的生命",
    mech="刀刃之舞（生成小刀）",
    a="精准",
    b="刀刃之舞",
    rule="精准只加小刀的伤害（每张＋4）；刀刃之舞一次给3张小刀，所以精准的收益随你打出的小刀张数成倍增加。",
    ids=["ACCURACY", "BLADE_DANCE", "SHIV"],
    train=[(2, 0)],
    exam=[(3, 10)],
)
def _si_acc(c: Ctx) -> None:
    first = "ACCURACY" if c.A else "DEFLECT"
    bd = "BLADE_DANCE" if c.B else "STRIKE_SILENT"
    deck = [first, bd, "DEFLECT", "DEFLECT", "DEFLECT"]
    c.start(deck, enc=CTRL, need=deck)
    c.mark()
    c.play(first)
    h0 = c.mhp()
    if c.B:
        c.play(bd)
        for _ in range(c.v):
            c.play("SHIV", 0)
    else:
        c.play(bd, 0)
    c.done(h0 - c.mhp(), "这些牌打完后，敌人一共失去多少生命？")


@group(
    "si_snecko_skull_flask",
    boss=None,
    char="Silent",
    cat="中毒（施加次数）",
    change="敌人身上的中毒层数",
    mech="弹跳药瓶（多次施加）",
    a="异蛇头骨",
    b="弹跳药瓶",
    rule="异蛇头骨让你每次给予中毒多1层，按“施加次数”算；弹跳药瓶一张牌施加3次中毒，所以异蛇头骨对它多给3层，比对一次性给毒的牌收益高。",
    ids=["SNECKO_SKULL", "BOUNCING_FLASK", "POISON", "DEADLY_POISON"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _si_skull(c: Ctx) -> None:
    card = "BOUNCING_FLASK" if c.B else "DEADLY_POISON"
    deck = [card, "DEFLECT", "DEFLECT", "DEFLECT", "DEFLECT"]
    c.start(deck, enc=CTRL, relics=["SNECKO_SKULL"] if c.A else [], need=deck)
    c.mark()
    c.play(card, None if c.B else 0)
    c.done(c.mpow("POISON"), "打出后，敌人身上有几层中毒？")


@group(
    "si_envenom_spray",
    boss=None,
    char="Silent",
    cat="按命中次数触发",
    change="敌人身上的中毒层数",
    mech="多段攻击",
    a="涂毒",
    b="匕首雨",
    rule="涂毒按“每次造成未被格挡的攻击伤害”给1层中毒，多段攻击每段都算一次；匕首雨打两段，一张牌就能给两层。",
    ids=["ENVENOM", "DAGGER_SPRAY", "POISON"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _si_env(c: Ctx) -> None:
    first = "ENVENOM" if c.A else "DEFLECT"
    atk = "DAGGER_SPRAY" if c.B else "STRIKE_SILENT"
    deck = [first, atk, "DEFLECT", "DEFLECT", "DEFLECT"]
    c.start(deck, enc=CTRL, need=deck)
    c.mark()
    c.play(first)
    c.play(atk, None if c.B else 0)
    c.done(c.mpow("POISON"), "这些牌打完后，敌人身上有几层中毒？")


@group(
    "si_tingsha_gamble",
    boss=None,
    char="Silent",
    cat="弃牌",
    change="敌人失去的生命",
    mech="计算下注（丢弃整手）",
    a="铜钹",
    b="计算下注",
    rule="铜钹在你回合内每丢弃一张牌就造成3点伤害；计算下注把整手牌丢掉再抽回同样张数，手牌越多，丢弃的张数越多，铜钹打得越多。",
    ids=["TINGSHA", "CALCULATED_GAMBLE"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _si_ting(c: Ctx) -> None:
    card = "CALCULATED_GAMBLE" if c.B else "DEFLECT"
    deck = [card] + ["DEFEND_SILENT"] * 9
    c.start(deck, enc=CTRL, relics=["TINGSHA"] if c.A else [], need=[card])
    c.mark()
    h0 = c.mhp()
    c.play(card)
    c.done(h0 - c.mhp(), "打出后，敌人失去多少生命？")


@group(
    "si_bandages_gamble",
    boss=None,
    char="Silent",
    cat="弃牌",
    change="你获得的格挡",
    mech="计算下注（丢弃整手）",
    a="结实绷带",
    b="计算下注",
    rule="结实绷带在你回合内每丢弃一张牌给3点格挡；计算下注一次丢弃整手牌，每张都算。",
    ids=["TOUGH_BANDAGES", "CALCULATED_GAMBLE"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _si_band(c: Ctx) -> None:
    card = "CALCULATED_GAMBLE" if c.B else "DEFLECT"
    deck = [card] + ["STRIKE_SILENT"] * 9
    c.start(deck, enc=CTRL, relics=["TOUGH_BANDAGES"] if c.A else [], need=[card])
    c.mark()
    b0 = c.blk()
    c.play(card)
    c.done(c.blk() - b0, "打出后，你获得了多少格挡？")


# ================================================================ 故障机器人


@group(
    "de_defrag_zap",
    boss=None,
    char="Defect",
    cat="充能球与集中",
    change="回合结束时充能球造成的伤害",
    mech="闪电充能球",
    a="碎片整理",
    b="电击",
    rule="集中加在每个充能球的被动和激发数值上：有几个闪电充能球，1点集中就多几点伤害。",
    ids=["DEFRAGMENT", "ZAP", "LIGHTNING_ORB", "FOCUS"],
    train=[(1, 0)],
    exam=[(2, 10)],
)
def _de_focus(c: Ctx) -> None:
    first = "DEFRAGMENT" if c.A else "DEFEND_DEFECT"
    z = "ZAP" if c.B else "DEFEND_DEFECT"
    deck = [first] + [z] * c.v + ["DEFEND_DEFECT"] * (4 - c.v)
    c.start(deck, enc=CTRL, need=deck, char="Defect")
    c.mark()
    c.play(first)
    for _ in range(c.v):
        c.play(z)
    h0 = c.mhp()
    c.end()
    c.done(h0 - c.mhp(), "回合结束时，敌人因充能球失去多少生命？")


@group(
    "de_storm_powers",
    boss=None,
    char="Defect",
    cat="打出能力牌",
    change="你的充能球个数",
    mech="能力牌",
    a="雷暴",
    b="碎片整理",
    rule="雷暴：每打出一张能力牌生成1个闪电充能球；之后打出的每张能力牌（碎片整理等）都会额外带来一个充能球。",
    ids=["STORM", "DEFRAGMENT", "LIGHTNING_ORB"],
    train=[(1, 0)],
    exam=[(2, 10)],
)
def _de_storm(c: Ctx) -> None:
    first = "STORM" if c.A else "DEFEND_DEFECT"
    p = "DEFRAGMENT" if c.B else "DEFEND_DEFECT"
    deck = [first] + [p] * c.v + ["DEFEND_DEFECT"] * (4 - c.v)
    c.start(deck, enc=CTRL, need=deck, char="Defect")
    c.mark()
    c.play(first)
    for _ in range(c.v):
        c.play(p)
    assert c.b is not None
    c.done(len(c.b.w["player"].get("orbs") or []), "这些牌打完后，你有几个充能球？")


@group(
    "de_smokestack_overclock",
    boss=None,
    char="Defect",
    cat="生成状态牌",
    change="敌人失去的生命",
    mech="超频（加入灼伤）",
    a="烟囱",
    b="超频",
    rule="烟囱：每当你生成一张状态牌，对所有敌人造成5点伤害。超频抽2张牌的代价是往弃牌堆加一张灼伤——有烟囱时这张灼伤反而变成了伤害。",
    ids=["SMOKESTACK", "OVERCLOCK", "BURN"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _de_smoke(c: Ctx) -> None:
    first = "SMOKESTACK" if c.A else "DEFEND_DEFECT"
    oc = "OVERCLOCK" if c.B else "DEFEND_DEFECT"
    deck = [first, oc, "DEFEND_DEFECT", "DEFEND_DEFECT", "DEFEND_DEFECT"]
    c.start(deck, enc=CTRL, need=deck, char="Defect")
    c.mark()
    c.play(first)
    h0 = c.mhp()
    c.play(oc)
    c.done(h0 - c.mhp(), f"打出{c.n.card(oc)}这一步，敌人失去多少生命？")


# ================================================================ 储君


@group(
    "re_arsenal_bundle",
    boss=None,
    char="Regent",
    cat="生成牌",
    change="之后打击造成的伤害",
    mech="新生之喜（生成3张牌）",
    a="武器库",
    b="新生之喜",
    rule="武器库：每当你生成一张牌，获得1点力量。新生之喜一次生成3张无色牌，就是3点力量；生成的是什么牌不影响力量。",
    ids=["ARSENAL", "BUNDLE_OF_JOY", "STRENGTH"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _re_arsenal(c: Ctx) -> None:
    first = "ARSENAL" if c.A else "DEFEND_REGENT"
    b = "BUNDLE_OF_JOY" if c.B else "DEFEND_REGENT"
    deck = [first, b, "STRIKE_REGENT", "DEFEND_REGENT", "DEFEND_REGENT"]
    c.start(deck, enc=CTRL, need=deck, char="Regent")
    c.mark()
    c.play(first)
    c.play(b)
    h0 = c.mhp()
    c.play("STRIKE_REGENT", 0)
    c.done(h0 - c.mhp(), "最后那张打击让敌人失去多少生命？")


@group(
    "re_pillar_collision",
    boss=None,
    char="Regent",
    cat="生成牌",
    change="你获得的格挡",
    mech="碰撞轨迹（生成碎屑）",
    a="创世之柱",
    b="碰撞轨迹",
    rule="创世之柱：你每次生成卡牌时获得2点格挡。碰撞轨迹打完会往手里加一张碎屑，这也是生成牌，于是攻击牌顺手带来格挡。",
    ids=["PILLAR_OF_CREATION", "COLLISION_COURSE", "DEBRIS"],
    train=[(1, 0)],
    exam=[(2, 10)],
)
def _re_pillar(c: Ctx) -> None:
    first = "PILLAR_OF_CREATION" if c.A else "STRIKE_REGENT"
    cc = "COLLISION_COURSE" if c.B else "STRIKE_REGENT"
    deck = [first] + [cc] * c.v + ["STRIKE_REGENT"] * (4 - c.v)
    c.start(deck, enc=CTRL, need=deck, char="Regent")
    c.mark()
    c.play(first, None if c.A else 0)
    b0 = c.blk()
    for _ in range(c.v):
        c.play(cc, 0)
    c.done(c.blk() - b0, "这些牌打完后，你一共获得多少格挡？")


# ================================================================ 亡灵契约师


@group(
    "nb_spirit_of_ash_ethereal",
    boss=None,
    char="Necrobinder",
    cat="打出虚无牌",
    change="你获得的格挡",
    mech="虚无牌",
    a="灰烬之灵",
    b="恐惧（虚无）",
    rule="灰烬之灵：每当你打出一张虚无牌，获得4点格挡。恐惧、玷污这类自带虚无的攻击牌打出去也算，攻击顺手给格挡；不打它们的话回合结束还会被消耗。",
    ids=["SPIRIT_OF_ASH", "FEAR", "ETHEREAL"],
    train=[(1, 0)],
    exam=[(2, 10)],
)
def _nb_ash(c: Ctx) -> None:
    first = "SPIRIT_OF_ASH" if c.A else "STRIKE_NECROBINDER"
    atk = "FEAR" if c.B else "STRIKE_NECROBINDER"
    deck = [first] + [atk] * c.v + ["STRIKE_NECROBINDER"] * (4 - c.v)
    c.start(deck, enc=CTRL, need=deck, char="Necrobinder")
    c.mark()
    c.play(first, None if c.A else 0)
    b0 = c.blk()
    for _ in range(c.v):
        c.play(atk, 0)
    c.done(c.blk() - b0, "这些牌打完后，你一共获得多少格挡？")


@group(
    "nb_shroud_pulse",
    boss=None,
    char="Necrobinder",
    cat="施加灾厄（次数）",
    change="你获得的格挡",
    mech="负能量脉冲（对所有敌人）",
    a="厄运之衣",
    b="负能量脉冲",
    rule="厄运之衣：每当你给予灾厄时获得3点格挡。负能量脉冲对所有敌人各给一次灾厄，敌人越多，触发次数越多。",
    ids=["SHROUD", "NEGATIVE_PULSE", "DOOM"],
    train=[(0, 0)],
    exam=[(0, 10)],
)
def _nb_shroud(c: Ctx) -> None:
    first = "SHROUD" if c.A else "STRIKE_NECROBINDER"
    np_ = "NEGATIVE_PULSE" if c.B else "DEFEND_NECROBINDER"
    deck = [first, np_, "DEFEND_NECROBINDER", "DEFEND_NECROBINDER", "DEFEND_NECROBINDER"]
    c.start(deck, enc="TWO_TAILED_RATS_NORMAL", need=deck, char="Necrobinder")
    c.mark()
    c.play(first, None if c.A else 0)
    b0 = c.blk()
    c.play(np_)
    c.done(c.blk() - b0, f"打出{c.n.card(np_)}这一步，你一共获得多少格挡？")


@group(
    "nb_bone_flute_poke",
    boss=None,
    char="Necrobinder",
    cat="召唤物攻击",
    change="你获得的格挡",
    mech="奥斯提的攻击牌",
    a="骨笛",
    b="戳击",
    rule="骨笛：每当奥斯提攻击时获得2点格挡。戳击这类“奥斯提造成伤害”的牌由奥斯提出手，每张都触发一次骨笛；你自己的打击不算。",
    ids=["BONE_FLUTE", "POKE", "OSTY"],
    train=[(2, 0)],
    exam=[(3, 10)],
)
def _nb_flute(c: Ctx) -> None:
    atk = "POKE" if c.B else "STRIKE_NECROBINDER"
    deck = [atk] * c.v + ["DEFEND_NECROBINDER"] * (5 - c.v)
    c.start(deck, enc=CTRL, relics=["BOUND_PHYLACTERY"] + (["BONE_FLUTE"] if c.A else []), need=deck, char="Necrobinder")
    c.mark()
    b0 = c.blk()
    for _ in range(c.v):
        c.play(atk, 0)
    c.done(c.blk() - b0, "这些牌打完后，你一共获得多少格挡？")


def _cost_of(c: Ctx, card: str) -> list[int]:
    assert c.b is not None
    from datagen.knowledge.v61_engine import Battle_cid, cur_cost

    return [int(cur_cost(x) or 0) for x in c.b.w["deck"]["hand"] if Battle_cid(x["id"]) == card]


def _play_cost(c: Ctx, card: str, cost: int, target: int | None = None) -> None:
    """打出手里当前耗能为 cost 的那张牌（混乱下同名牌耗能不同）。"""
    assert c.b is not None
    from datagen.knowledge.v61_engine import Battle_cid, cur_cost

    hand = c.b.w["deck"]["hand"]
    idx = [i for i, x in enumerate(hand) if Battle_cid(x["id"]) == card and cur_cost(x) == cost]
    acts = [a for a in c.b.legal() if a.get("action") == "play_card" and a.get("hand_idx") in idx and (target is None or a.get("target_index") == target)]
    if not acts:
        raise Retry
    rows = c.b.take(acts[0], f"play {card}")
    c.ops.append(f"打出{c._say_card(card)}（耗能{cost}的那张）" if c.marked else "")
    c._record(rows)


@group(
    "ic_snecko_helmet_bodyslam",
    boss=None,
    char="Ironclad",
    cat="按耗能触发（打出时）",
    change="全身撞击造成的伤害",
    mech="异蛇之眼（混乱：耗能随机）",
    a="骇人头盔",
    b="异蛇之眼",
    rule="骇人头盔在你打出耗能≥2的牌时给4点格挡，而且是在“打出时”——牌离手后、自身效果结算前——就给。全身撞击按当前格挡造成伤害，所以头盔的4点格挡会先算进这张全身撞击的伤害里。平时全身撞击只要1费触发不了头盔；带异蛇之眼时混乱会把它的耗能随机到2或3，这时才会触发。",
    ids=["INTIMIDATING_HELMET", "SNECKO_EYE", "CONFUSED", "BODY_SLAM"],
    train=[(2, 0), (1, 10)],
    exam=[(2, 10)],
)
def _ic_helmet(c: Ctx) -> None:
    rel = (["SNECKO_EYE"] if c.B else []) + (["INTIMIDATING_HELMET"] if c.A else [])

    def ok(b: Battle) -> bool:
        from datagen.knowledge.v61_engine import Battle_cid, cur_cost

        hand = b.w["deck"]["hand"]
        bs = [cur_cost(x) for x in hand if Battle_cid(x["id"]) == "BODY_SLAM"]
        zero = [x for x in hand if Battle_cid(x["id"]) == "DEFEND_IRONCLAD" and cur_cost(x) == 0]
        if not c.B:
            return bool(bs)
        return bool(bs) and (bs[0] or 0) >= 2 and len(zero) >= c.v and (bs[0] or 0) <= 3

    c.start(["BODY_SLAM"] + ["DEFEND_IRONCLAD"] * 6, enc=CTRL, relics=rel, energy=0, accept=ok)
    c.mark()
    c.track(lambda b: f"（此时你的格挡{b.player()['block']}）")
    for _ in range(c.v):
        if c.B:
            _play_cost(c, "DEFEND_IRONCLAD", 0)
        else:
            c.play("DEFEND_IRONCLAD")
    h0 = c.mhp()
    cost = _cost_of(c, "BODY_SLAM")[0]
    _play_cost(c, "BODY_SLAM", cost, 0)
    c.done(h0 - c.mhp(), f"这张{c.n.card('BODY_SLAM')}让敌人失去多少生命？")
