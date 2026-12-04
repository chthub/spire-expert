"""真标准题 gold v1（进阶10）第一部分：仪式兽、感染棱柱、骑士团伙、乐加维林族母、异蛙寄生虫、女王、实验体。

每道题原生建局、只走合法动作；题面只写玩家此刻看得到的东西，手牌逐张列出；答案与过程取自引擎战斗日志。
"""

from __future__ import annotations

from collections.abc import Callable

from datagen.knowledge.gold_v1_core import (
    ASC,
    Record,
    advance,
    builder,
    dealt,
    deck_text,
    ehits,
    enemy_turn_lines,
    hand_list,
    has,
    intent_text,
    item,
    merge_same,
    mon_status,
    narrate,
    no_draw,
    played_names,
    player_lines,
    player_status,
    seek,
    sgn,
    total,
)
from datagen.knowledge.gold_v1_engine import Game, GoldError, kinds
from datagen.knowledge.gold_v1_names import PILE_ZH, Names

IC_ACT1 = (
    ["STRIKE_IRONCLAD"] * 4
    + ["DEFEND_IRONCLAD"] * 4
    + [
        "BASH",
        "BLUDGEON",
        "POMMEL_STRIKE+",
        "TWIN_STRIKE+",
        "SHRUG_IT_OFF+",
        "HEMOKINESIS",
        "HEMOKINESIS+",
        "UPPERCUT",
        "IRON_WAVE",
        "ANGER",
    ]
)
IC_ACT2 = (
    ["STRIKE_IRONCLAD+"] * 3
    + ["STRIKE_IRONCLAD"] * 2
    + ["DEFEND_IRONCLAD+"] * 2
    + ["DEFEND_IRONCLAD"] * 2
    + [
        "BASH+",
        "POMMEL_STRIKE+",
        "TWIN_STRIKE",
        "SHRUG_IT_OFF",
        "IRON_WAVE",
        "BLUDGEON",
        "INFLAME",
    ]
)
IC_ACT3 = (
    ["STRIKE_IRONCLAD+"] * 3
    + ["DEFEND_IRONCLAD+"] * 3
    + ["DEFEND_IRONCLAD"]
    + [
        "BASH+",
        "BLUDGEON+",
        "POMMEL_STRIKE+",
        "TWIN_STRIKE+",
        "SHRUG_IT_OFF+",
        "IRON_WAVE+",
        "INFLAME+",
        "BLUDGEON",
        "UPPERCUT",
    ]
)
IC_ACT3_STRONG = (
    ["STRIKE_IRONCLAD+"] * 2
    + ["DEFEND_IRONCLAD+"] * 3
    + ["BLUDGEON+"] * 2
    + [
        "TWIN_STRIKE+",
        "UPPERCUT+",
        "SHRUG_IT_OFF+",
        "SHRUG_IT_OFF+",
        "IRON_WAVE+",
        "BASH+",
        "HEMOKINESIS+",
        "FEED+",
    ]
)
BOSS_ENERGY = ["ECTOPLASM"]
# 第三幕局面的两件能量遗物：第二幕开局先古之民达弗给的灵体外质（只在第二幕出现，Darv.cs:191）
# ＋第三幕开局先古之民坦克斯给的带刺手甲（能力牌耗能＋1）。
TWO_BOSS = ["ECTOPLASM", "SPIKED_GAUNTLETS"]


def _try_damage(g: Game, card: str, target: str | int) -> int | None:
    """在副本里打出 card，返回目标掉的生命；打不出返回 None。"""
    if not g.playable(card, target):
        return None
    c = g.clone()
    before = c.mon(target)["hp"]
    c.play(card, target)
    return before - c.mon(target)["hp"]


def _autoplay(
    g: Game, target: str | int, floor: int, avoid: tuple[str, ...] = ()
) -> None:
    """铺垫回合：先用不会把目标打到 floor 及以下的攻击牌打它，剩下的能量打防御类。"""
    for c in (
        "BLUDGEON",
        "BASH",
        "TWIN_STRIKE",
        "POMMEL_STRIKE",
        "ANGER",
        "STRIKE_IRONCLAD",
        "UPPERCUT",
        "IRON_WAVE",
    ):
        if c in avoid:
            continue
        while True:
            d = _try_damage(g, c, target)
            if d is None or g.mon(target)["hp"] - d <= floor:
                break
            g.play(c, target)
    for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
        while g.playable(c):
            g.play(c)


# ====================================================================== 一、仪式兽

CB_USER = "仪式兽：第一回合招式「跺地」给自己加能力「横冲直撞」（进阶10为160层），生命第一次降到该值或以下即被击晕并失去所有力量；攻击招式也叫「横冲直撞」，要区分"


def _beast(seed: int) -> Game:
    return Game(
        "CEREMONIAL_BEAST_BOSS",
        character="Ironclad",
        deck=IC_ACT1,
        relics=["BURNING_BLOOD"],
        hp=80,
        asc=ASC,
        seed=seed,
    )


def _beast_exact(target_hp: int, seed: int) -> tuple[Game, str] | None:
    """推进到某回合：手里有一张单牌恰好把仪式兽打到 target_hp。"""
    g = _beast(seed)
    for _ in range(9):
        if g.over:
            return None
        if g.round() >= 3 and "PLOW" in g.mon()["powers"]:
            for c in (
                "STRIKE_IRONCLAD",
                "IRON_WAVE",
                "POMMEL_STRIKE",
                "ANGER",
                "TWIN_STRIKE",
            ):
                d = _try_damage(g, c, 0)
                if d is not None and g.mon()["hp"] - d == target_hp:
                    return g, c
        _autoplay(g, 0, target_hp + 12)
        g.end_turn()
    return None


def _cb_trigger(seq: int, target_hp: int) -> Record:
    n = Names()
    res: dict[str, tuple[Game, str]] = {}

    def mk(seed: int) -> Game | None:
        r = _beast_exact(target_hp, seed)
        if r is None:
            return None
        res["x"] = r
        return r[0]

    seek(mk, f"仪式兽打到{target_hp}")
    g, card = res["x"]
    beast, cap = n.mon("CEREMONIAL_BEAST"), n.power("PLOW")
    mv_plow = n.move("CEREMONIAL_BEAST", "PLOW")
    m0 = g.mon()
    st0 = m0["powers"].get("STRENGTH", 0)
    plow = m0["powers"]["PLOW"]
    rnd = g.round()
    hand = hand_list(n, g)
    status = mon_status(n, g)
    intent = intent_text(n, g)
    pstat = player_status(n, g)
    rows = g.play(card, 0)
    steps = player_lines(n, rows)
    m1 = g.mon()
    trig = "PLOW" not in m1["powers"]
    if trig:
        steps.append(
            f"{beast}的力量从{st0}点变为{m1['powers'].get('STRENGTH', 0)}点，能力「{cap}」移除，意图变为{n.intent('STUN')}"
        )
    blk = g.player()["block"]
    er = g.end_turn()
    steps += enemy_turn_lines(n, er, f"第{rnd}个敌人回合：")
    dmg, loss = total(er)
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{beast}，第{rnd}回合。{beast}：{status}，意图{intent}"
        f"（之前它已经用过{st0 // 2}次招式「{mv_plow}」）。你：{pstat}；手牌{hand}。"
        f"你只用{played_names(n, rows)[0]}打它一下，然后结束回合。这个敌人回合它做什么、打你多少？"
    )
    if trig:
        ans = (
            f"它被{n.intent('STUN')}，不行动，打你{dmg}点。{n.card(card)}让它从{m0['hp']}降到{m1['hp']}，"
            f"正好“降到{target_hp}或以下”，能力「{cap}」（{target_hp}层）当场触发：失去全部{st0}点力量、被{n.intent('STUN')}。"
        )
        gold = {
            "是否被击晕": True,
            "这个敌人回合伤害": dmg,
            "仪式兽剩余力量": m1["powers"].get("STRENGTH", 0),
        }
        covers = ["C1", "C2", "C4"]
        point = (
            f"能力「{cap}」的阈值含等于：降到{target_hp}就触发，力量清零、被击晕一回合"
        )
    else:
        ans = (
            f"它用攻击招式「{mv_plow}」打你{dmg}点（意图上的数值），你掉{loss}点，之后它再＋2点力量。"
            f"{n.card(card)}只让它降到{m1['hp']}，没有降到能力「{cap}」的{plow}或以下，能力不触发；"
            "同名的攻击招式照常出手"
            + (f"，格挡挡掉{min(blk, dmg)}点。" if blk else "。")
        )
        gold = {"是否被击晕": False, "这个敌人回合伤害": dmg, "你掉血": loss}
        covers = ["C1", "C3"]
        point = f"能力「{cap}」要降到{plow}或以下才触发；没触发时它照常用同名攻击招式「{mv_plow}」并叠力量"
    return item(
        "ceremonial",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold=gold,
        point=point,
        user=CB_USER,
        tags=["仪式兽", "横冲直撞"],
        g=g,
        covers=covers,
    )


def _beast_after_stun(seed: int, until_move: str) -> Game | None:
    """打到触发能力后推进，直到它的意图是 until_move。"""
    g = _beast(seed)
    for _ in range(14):
        if g.over:
            return None
        if (
            "PLOW" not in g.mon()["powers"]
            and g.round() > 1
            and g.mon()["move"] == until_move
        ):
            return g
        if "PLOW" in g.mon()["powers"]:
            _autoplay(g, 0, 0)
        else:
            for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
                while g.playable(c):
                    g.play(c)
        g.end_turn()
    return None


def _cb_ringing(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _beast_after_stun(seed, "STOMP")
        if g is None or "RINGING" not in g.player()["powers"] or g.player()["hp"] < 30:
            return None
        h = g.hand()
        return (
            g
            if sum(
                1
                for c in h
                if c
                in (
                    "STRIKE_IRONCLAD",
                    "TWIN_STRIKE",
                    "POMMEL_STRIKE",
                    "BASH",
                    "ANGER",
                    "IRON_WAVE",
                )
            )
            >= 2
            else None
        )

    g = seek(mk, "仪式兽昏眩回合")
    beast, rg = n.mon("CEREMONIAL_BEAST"), n.power("RINGING")
    rnd = g.round()
    hand = hand_list(n, g)
    pstat = player_status(n, g)
    q_status, q_intent = mon_status(n, g), intent_text(n, g)
    best = 0
    best_card = ""
    steps = []
    for c in dict.fromkeys(g.hand()):
        if not g.playable(c, 0) and not g.playable(c):
            continue
        cl = g.clone()
        tgt = 0 if cl.playable(c, 0) else None
        before = cl.mon()["hp"]
        cl.play(c, tgt)
        d = before - cl.mon()["hp"]
        more = [a for a in cl.legal() if a.get("action") == "play_card"]
        steps.append(
            f"若先打出「{n.card(c)}」：它掉{d}点；之后合法操作里{'仍有' if more else '已没有'}可打出的牌"
        )
        if more:
            raise GoldError("昏眩下还能出第二张")
        if d > best:
            best, best_card = d, c
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{beast}。上个敌人回合它用招式「{n.move('CEREMONIAL_BEAST', 'BEAST_CRY')}」，"
        f"给了你「{rg}」。现在第{rnd}回合，{beast}：{q_status}，意图{q_intent}。你：{pstat}；手牌{hand}。"
        f"这回合你最多能打出几张牌？最多能让它掉多少血？"
    )
    ans = (
        f"只能打出1张，最多让它掉{best}点（打{n.card(best_card)}）。「{rg}」让你这个回合只能打出1张牌，跟能量无关，"
        f"所以只能挑一张伤害最高的。"
    )
    return item(
        "ceremonial",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"最多打出张数": 1, "最多伤害": best},
        point=f"「{n.move('CEREMONIAL_BEAST', 'BEAST_CRY')}」给的「{rg}」：下一个玩家回合只能出1张牌",
        user="仪式兽：「野兽咆哮」给玩家「昏眩」，下一个玩家回合（它意图为「踩踏」的那个回合）只能打出1张牌",
        tags=["仪式兽", "昏眩"],
        g=g,
        covers=["C5"],
    )


def _cb_crush(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _beast_after_stun(seed, "CRUSH")
        return (
            g
            if g is not None and g.player()["hp"] > 22 and not g.player()["block"]
            else None
        )

    g = seek(mk, "仪式兽碾碎")
    beast = n.mon("CEREMONIAL_BEAST")
    rnd = g.round()
    status, intent, pstat = mon_status(n, g), intent_text(n, g), player_status(n, g)
    steps: list[str] = []
    dmg: list[int] = []
    for i in range(2):
        r = g.end_turn()
        steps += enemy_turn_lines(n, r, f"第{rnd + i}个敌人回合：")
        dmg.append(total(r)[0])
    it = g.mon()["intents"][0]
    stomp = int(it.get("effective_amount") or it["amount"])
    steps.append(
        f"第{rnd + 2}回合开始：{beast}意图{intent_text(n, g)}（招式「{n.move('CEREMONIAL_BEAST', 'STOMP')}」），身上{g.mon()['powers'].get('STRENGTH', 0)}点力量"
    )
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{beast}，它的能力「{n.power('PLOW')}」早已触发过。第{rnd}回合，{beast}：{status}，意图{intent}。"
        f"你：{pstat}。接下来两个回合你都不打牌、没有格挡，直接结束回合。这两个敌人回合它各打你多少？"
        f"第{rnd + 2}回合开始时，它的意图会显示什么？"
    )
    ans = (
        f"这两个敌人回合依次打你{dmg[0]}、{dmg[1]}点；第{rnd + 2}回合它的意图是攻击{stomp}（招式「{n.move('CEREMONIAL_BEAST', 'STOMP')}」）。"
        f"这回合是招式「{n.move('CEREMONIAL_BEAST', 'CRUSH')}」（攻击后自己＋4点力量），下回合「{n.move('CEREMONIAL_BEAST', 'BEAST_CRY')}」不攻击，"
        f"再下回合「{n.move('CEREMONIAL_BEAST', 'STOMP')}」带上刚加的4点力量。"
    )
    return item(
        "ceremonial",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"两个敌人回合伤害": dmg, "第三回合意图": f"攻击{stomp}"},
        point="击晕后进入第二套循环：碾碎每次＋4力量，力量继续叠加",
        user=CB_USER,
        tags=["仪式兽", "碾碎"],
        g=g,
        covers=["C6"],
    )


@builder
def ceremonial() -> list[Record]:
    return [_cb_trigger(1, 160), _cb_trigger(2, 161), _cb_ringing(3), _cb_crush(4)]


# ====================================================================== 二、感染棱柱


def _prism_case(seq: int, rnd: int, plays: list[str], covers: list[str]) -> Record:
    n = Names()
    need: dict[str, int] = {}
    for c in plays:
        need[c.rstrip("+")] = need.get(c.rstrip("+"), 0) + 1

    def mk(seed: int) -> Game | None:
        g = Game(
            "INFESTED_PRISMS_ELITE",
            character="Ironclad",
            deck=IC_ACT2,
            relics=["BURNING_BLOOD"],
            hp=75,
            asc=ASC,
            seed=seed,
            room="elite",
        )

        def act(x: Game) -> None:
            for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
                while x.playable(c):
                    x.play(c)

        advance(g, rnd, act)
        return g if has(g, need) and g.player()["hp"] > 30 else None

    g = seek(mk, "感染棱柱")
    pr, vs, tn = n.mon("INFESTED_PRISM"), n.power("VITAL_SPARK"), n.power("TAINTED")
    m0 = g.mon()
    spark = m0["powers"]["VITAL_SPARK"]
    it0 = m0["intents"][0]
    base, times = it0["amount"], it0["times"] or 1
    status, intent = mon_status(n, g), intent_text(n, g)
    hand, pstat = hand_list(n, g), player_status(n, g)
    hist = (
        f"上个敌人回合它用了招式「{n.move('INFESTED_PRISM', 'PULSATE')}」。"
        if rnd == 5
        else ""
    )
    steps: list[str] = []
    pl: list[str] = []
    for c in plays:
        r = g.play(c, 0 if c.startswith("STRIKE") else None)
        pl += played_names(n, r)
        steps += player_lines(n, r)
    taint = g.player()["powers"].get("TAINTED", 0)
    blk = g.player()["block"]
    rows = g.end_turn()
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    hits = ehits(rows)
    per = hits[0]["unblocked"] + hits[0]["blocked"]
    _, loss = total(rows)
    skills = sum(1 for c in plays if c.startswith("DEFEND"))
    played = "、".join(pl)
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{pr}，第{rnd}回合。{hist}{pr}：{status}，意图{intent}"
        f"。你：{pstat}；手牌{hand}。"
        f"你依次打出{played}，然后结束回合。它这招每段打你多少、你一共掉多少血？"
    )
    ans = (
        f"每段{per}点，你掉{loss}点。「{vs}」{spark}层让每张技能牌带「{tn}」{spark}，"
        f"你打出{skills}张技能牌，得到{taint}层「{tn}」，本回合每段攻击伤害＋{taint}"
        + ("（攻击牌不带污染）" if skills < len(plays) else "")
        + f"：{base}＋{taint}＝{per}"
        + (f"，共{times}段" if times > 1 else "")
        + f"；{blk}点格挡先吸收。"
    )
    return item(
        "prism",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"每段伤害": per, "掉血": loss},
        point=f"每张技能牌给你等于「{vs}」层数的「{tn}」，本回合每段攻击都加这么多；攻击牌不算；「脉动」让层数变大",
        user="感染棱柱：「活力火花」「污染」的具体效果；专门考本回合打出几张技能牌→它的攻击伤害怎么变",
        tags=["感染棱柱", "活力火花", "污染"],
        g=g,
        covers=covers,
    )


@builder
def prism() -> list[Record]:
    return [
        _prism_case(1, 1, ["DEFEND_IRONCLAD", "DEFEND_IRONCLAD"], ["P1", "P2"]),
        _prism_case(
            2,
            3,
            ["DEFEND_IRONCLAD", "STRIKE_IRONCLAD", "STRIKE_IRONCLAD"],
            ["P2", "P4"],
        ),
        _prism_case(3, 5, ["DEFEND_IRONCLAD"], ["P1", "P3"]),
    ]


# ====================================================================== 三、骑士团伙

KN_USER = "骑士团伙：幽灵骑士让所有手牌获得虚无；魔法骑士降级战斗中牌组里的所有牌；击杀对应骑士后效果消失"


def _knights(seed: int) -> Game:
    return Game(
        "KNIGHTS_ELITE",
        character="Ironclad",
        deck=IC_ACT3,
        relics=["BURNING_BLOOD"] + BOSS_ENERGY,
        hp=85,
        asc=ASC,
        seed=seed,
        room="elite",
    )


def _knights_status(n: Names, g: Game) -> str:
    out = []
    for kind, mid in (
        ("FlailKnight", "FLAIL_KNIGHT"),
        ("SpectralKnight", "SPECTRAL_KNIGHT"),
        ("MagiKnight", "MAGI_KNIGHT"),
    ):
        m = g.mon(kind)
        if m["dead"]:
            continue
        out.append(
            f"{n.mon(mid)}（{mon_status(n, g, kind)}，意图{intent_text(n, g, kind)}）"
        )
    return "；".join(out)


def _kn_hex(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _knights(seed)
        g.end_turn()
        return (
            g
            if has(g, {"STRIKE_IRONCLAD": 2}) and "HEX" in g.player()["powers"]
            else None
        )

    g = seek(mk, "恶咒")
    sk, hx = n.mon("SPECTRAL_KNIGHT"), n.power("HEX")
    hand, ks, pstat = hand_list(n, g), _knights_status(n, g), player_status(n, g)
    steps: list[str] = []
    pl: list[str] = []
    for _ in range(2):
        r = g.play("STRIKE_IRONCLAD", "FlailKnight")
        pl += played_names(n, r)
        steps += player_lines(n, r)
    left_cards = g.w["deck"]["hand"]
    left = hand_list(n, g, left_cards)
    ids = g.hand_ids()
    rows = g.end_turn()
    ex = [r for r in kinds(rows, "card_exhausted") if r.get("side") == "player"]
    where = g.locate(ids)
    steps.append(f"结束回合，手里还剩{left}")
    steps += narrate(n, [r for r in rows if r.get("kind") == "card_exhausted"])
    steps.append(
        "这些牌现在的位置：" + "，".join(f"{PILE_ZH[p]}{k}张" for p, k in where.items())
    )
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('KNIGHTS_ELITE')}。第1个敌人回合{sk}用了招式「{n.move('SPECTRAL_KNIGHT', 'HEX')}」，"
        f"你身上有了「{hx}」。第2回合：{ks}。你：{pstat}；手牌{hand}。"
        f"你打出{'、'.join(pl)}打{n.mon('FLAIL_KNIGHT')}，然后结束回合。剩下的牌去哪了？"
    )
    ans = (
        f"剩下{len(ids)}张全部进消耗牌堆。{sk}还活着，「{hx}」让你所有牌都带{n.kw('ETHEREAL')}，"
        f"回合结束时还在手里的牌被消耗，而不是进弃牌堆。"
    )
    return item(
        "knights",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"消耗牌堆": len(ex), "弃牌堆": where.get("discard_pile", 0)},
        point=f"「{hx}」让所有手牌带{n.kw('ETHEREAL')}，回合结束手里剩几张就消耗几张",
        user=KN_USER,
        tags=["骑士团伙", "恶咒"],
        g=g,
        covers=["K1"],
    )


def _damp(c: Record) -> bool:
    return bool((c.get("combat_vars") or {}).get("dampen_downgraded_marker"))


def _kn_dampen(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _knights(seed)
        for _ in range(2):
            for c in (
                "BLUDGEON",
                "TWIN_STRIKE",
                "POMMEL_STRIKE",
                "STRIKE_IRONCLAD",
                "IRON_WAVE",
            ):
                while g.playable(c, "MagiKnight") and g.mon("MagiKnight")["hp"] > 34:
                    cl = g.clone()
                    cl.play(c, "MagiKnight")
                    if cl.mon("MagiKnight")["hp"] <= 6:
                        break
                    g.play(c, "MagiKnight")
            g.end_turn()
        if "DAMPEN" not in g.player()["powers"] or g.mon("MagiKnight")["block"]:
            return None
        hand = g.w["deck"]["hand"]
        killer = None
        for c in hand:
            if not _damp(c) or c["base_damage"] <= 0:
                continue
            cid_ = c["id"]
            cl = g.clone()
            if not cl.playable(cid_, "MagiKnight"):
                continue
            cl.play(cid_, "MagiKnight")
            if cl.mon("MagiKnight")["dead"]:
                killer = cid_
                break
        if killer is None or g.mon("MagiKnight")["powers"]:
            return None
        rest = [
            c
            for c in hand
            if _damp(c)
            and c["id"] != killer
            and c["id"]
            in (
                "STRIKE_IRONCLAD",
                "DEFEND_IRONCLAD",
                "TWIN_STRIKE",
                "POMMEL_STRIKE",
                "IRON_WAVE",
            )
        ]
        if not rest:
            return None
        cost = {"BLUDGEON": 3, "UPPERCUT": 2}.get(killer, 1) + 1
        if g.player()["energy"] < cost:
            return None
        g.extra.update(killer=killer, follow=rest[0]["id"])
        return g

    g = seek(mk, "抑制")
    mg, dp = n.mon("MAGI_KNIGHT"), n.power("DAMPEN")
    killer, follow = g.extra["killer"], g.extra["follow"]
    hand, ks, pstat = hand_list(n, g), _knights_status(n, g), player_status(n, g)
    steps: list[str] = []
    r = g.play(killer, "MagiKnight")
    kname = played_names(n, r)[0]
    steps += player_lines(n, r)
    kd = dealt(r)
    if not g.mon("MagiKnight")["dead"]:
        raise GoldError("魔法骑士没死")
    after = hand_list(n, g)
    steps.append(f"{mg}死亡，「{dp}」消失；手牌当场变回升级版：{after}")
    is_attack = follow not in ("DEFEND_IRONCLAD",)
    b0 = g.player()["block"]
    r2 = g.play(follow, "FlailKnight" if is_attack else None)
    fname = played_names(n, r2)[0]
    steps += player_lines(n, r2)
    val = dealt(r2) if is_attack else g.player()["block"] - b0
    unit = "伤害" if is_attack else "格挡"
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('KNIGHTS_ELITE')}。第2个敌人回合{mg}用了招式「{n.move('MAGI_KNIGHT', 'DAMPEN')}」，"
        f"你身上有「{dp}」。你的牌组：{deck_text(n, g.params['deck'])}。第3回合：{ks}。你：{pstat}；手牌{hand}（手牌按游戏里此刻显示的样子写）。"
        f"你先用{kname}打{mg}，再打出手里的{n.card(follow)}"
        + (f"打{n.mon('FLAIL_KNIGHT')}" if is_attack else "")
        + f"。{kname}造成多少伤害？之后这张{n.card(follow)}打出来是什么牌、得到多少{unit}？"
    )
    ans = (
        f"{kname}造成{kd}点，打死了{mg}；之后那张牌是{fname}，{unit}{val}点。"
        f"{mg}活着时，牌组里升级过的牌在手里显示并结算为未升级的样子（你的打击全是升级过的）；它一死「{dp}」当场消失，"
        f"手里的牌立刻变回升级版，所以第二张按{fname}结算。"
    )
    return item(
        "knights",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"第一张伤害": kd, "第二张牌名": fname, f"第二张{unit}": val},
        point=f"「{dp}」期间手牌显示为降级后的样子；打死{mg}后当场变回升级版",
        user=KN_USER,
        tags=["骑士团伙", "抑制", "依赖升级的牌", "联动"],
        g=g,
        covers=["K2", "K3"],
    )


def _kn_kill_spectral(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _knights(seed)
        for c in (
            "BLUDGEON",
            "TWIN_STRIKE",
            "POMMEL_STRIKE",
            "STRIKE_IRONCLAD",
            "IRON_WAVE",
        ):
            while (
                g.playable(c, "SpectralKnight") and g.mon("SpectralKnight")["hp"] > 34
            ):
                g.play(c, "SpectralKnight")
        g.end_turn()
        if "HEX" not in g.player()["powers"]:
            return None
        seqs = [[c] for c in dict.fromkeys(g.hand())] + [
            [a, b] for a in dict.fromkeys(g.hand()) for b in dict.fromkeys(g.hand())
        ]
        for sq in seqs:
            cl = g.clone()
            ok = True
            for i, c in enumerate(sq):
                if (
                    not cl.playable(c, "SpectralKnight")
                    or cl.mon("SpectralKnight")["dead"]
                ):
                    ok = False
                    break
                cl.play(c, "SpectralKnight")
                if i < len(sq) - 1 and cl.mon("SpectralKnight")["dead"]:
                    ok = False
                    break
            if (
                ok
                and cl.mon("SpectralKnight")["dead"]
                and len(cl.hand()) >= 3
                and len(cl.pile("draw_pile")) >= 6
            ):
                g.extra["kill"] = sq
                return g
        return None

    g = seek(mk, "打死幽灵骑士")
    sk, hx = n.mon("SPECTRAL_KNIGHT"), n.power("HEX")
    hand, ks, pstat = hand_list(n, g), _knights_status(n, g), player_status(n, g)
    steps: list[str] = []
    knames: list[str] = []
    for kc in g.extra["kill"]:
        r = g.play(kc, "SpectralKnight")
        knames += played_names(n, r)
        steps += player_lines(n, r)
    kname = "、".join(knames)
    steps.append(
        f"{sk}死亡；你身上的能力「{hx}」{'已消失' if 'HEX' not in g.player()['powers'] else '仍在'}，手牌不再带{n.kw('ETHEREAL')}"
    )
    left = hand_list(n, g)
    ids = g.hand_ids()
    rows = g.end_turn()
    where = g.locate(ids)
    ex = [x for x in kinds(rows, "card_exhausted") if x.get("side") == "player"]
    steps.append(f"结束回合，手里还剩{left}")
    steps.append(
        "敌人回合结束后这些牌的位置："
        + "，".join(f"{PILE_ZH[p]}{k}张" for p, k in where.items())
    )
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('KNIGHTS_ELITE')}。第1个敌人回合{sk}给了你「{hx}」。"
        f"第2回合：{ks}。你：{pstat}；手牌{hand}。"
        f"你依次用{kname}打{sk}（最后一张打死了它），然后不再出牌、直接结束回合。手里剩下的牌去哪了？"
    )
    ans = (
        f"{len(ids)}张都进弃牌堆，没有被消耗。{sk}一死，「{hx}」当场消失；"
        f"剩下这几张本身都没有{n.kw('ETHEREAL')}，回合结束时照常弃到弃牌堆。"
    )
    return item(
        "knights",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"弃牌堆": where.get("discard_pile", 0), "消耗牌堆": len(ex)},
        point=f"打死{sk}后「{hx}」立即解除，本身不带虚无的手牌照常弃掉",
        user=KN_USER,
        tags=["骑士团伙", "恶咒"],
        g=g,
        covers=["K1", "K3"],
    )


def _kn_timing(seq: int) -> Record:
    n = Names()
    g = seek(lambda s: _knights(s), "骑士开局")
    ks = _knights_status(n, g)
    steps: list[str] = []
    moves: dict[int, dict[str, str]] = {}
    for t in (1, 2):
        rows = g.end_turn()
        steps += enemy_turn_lines(n, rows, f"第{t}个敌人回合：")
        moves[t] = {}
        for r in kinds(rows, "monster_move"):
            m = r["monster"]["id"]
            moves[t][m] = n.move_engine(m, r["move_id"]) or r["move_id"]
    hx, dp = n.power("HEX"), n.power("DAMPEN")
    sk, mg, fk = n.mon("SPECTRAL_KNIGHT"), n.mon("MAGI_KNIGHT"), n.mon("FLAIL_KNIGHT")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('KNIGHTS_ELITE')}，开局：{ks}。前两个回合你都不出牌。"
        f"你身上的「{hx}」和「{dp}」分别是第几个敌人回合、由谁给的？第1个敌人回合{fk}用什么招式？"
    )
    ans = (
        f"第1个敌人回合{sk}用招式「{moves[1]['SpectralKnight']}」给你「{hx}」，第2个敌人回合{mg}用招式「{moves[2]['MagiKnight']}」给你「{dp}」；"
        f"{fk}开局固定用招式「{moves[1]['FlailKnight']}」（之后才随机出招）。"
    )
    return item(
        "knights",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={
            "恶咒": f"第1个敌人回合·{sk}",
            "抑制": f"第2个敌人回合·{mg}",
            "连枷骑士首招": moves[1]["FlailKnight"],
        },
        point="施加时机固定：第1个敌人回合恶咒、第2个敌人回合抑制；连枷骑士开局撞击",
        user=KN_USER,
        tags=["骑士团伙", "恶咒", "抑制"],
        g=g,
        covers=["K4", "K5"],
    )


@builder
def knights() -> list[Record]:
    return [_kn_timing(1), _kn_hex(2), _kn_dampen(3), _kn_kill_spectral(4)]


# ====================================================================== 四、乐加维林族母

SI_ACT1 = (
    ["STRIKE_SILENT"] * 4
    + ["DEFEND_SILENT"] * 5
    + [
        "NEUTRALIZE",
        "SURVIVOR",
        "DEADLY_POISON",
        "BACKFLIP",
        "LEG_SWEEP",
        "DODGE_AND_ROLL",
        "CLOAK_AND_DAGGER",
    ]
)
LG_USER = "乐加维林族母：「灵魂汲取」吸取玩家的力量和敏捷、给自己加力量，要计算降低后的卡牌数值；带扭曲漏斗（或任何手段上毒）时她第一回合被毒伤唤醒、第二回合开始攻击"


def _laga(seed: int, relics: list[str]) -> Game:
    return Game(
        "LAGAVULIN_MATRIARCH_BOSS",
        character="Silent",
        deck=SI_ACT1,
        relics=["RING_OF_THE_SNAKE", *relics],
        hp=70,
        asc=ASC,
        seed=seed,
    )


def _silent_guard(g: Game) -> None:
    for c in (
        "LEG_SWEEP",
        "BACKFLIP",
        "DODGE_AND_ROLL",
        "CLOAK_AND_DAGGER",
        "DEFEND_SILENT",
        "SURVIVOR",
    ):
        while g.playable(c, 0) or g.playable(c):
            if c == "SURVIVOR":
                break
            g.play(c, 0 if c == "LEG_SWEEP" else None)


def _lg_wake(seq: int, mode: str) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _laga(seed, ["TWISTED_FUNNEL"] if mode == "funnel" else [])
        if mode == "strike" and g.hand().count("STRIKE_SILENT") < 2:
            return None
        return g

    g = seek(mk, "乐加维林族母")
    n.nodealer = n.power("POISON")
    lag = n.mon("LAGAVULIN_MATRIARCH")
    status, intent, hand = mon_status(n, g), intent_text(n, g), hand_list(n, g)
    steps: list[str] = []
    if mode == "strike":
        for _ in range(2):
            steps += player_lines(n, g.play("STRIKE_SILENT", 0))
    first = None
    for t in range(1, 7):
        before = g.mon()["powers"]
        rows = g.end_turn()
        after = g.mon()["powers"]
        lines = enemy_turn_lines(n, rows, f"第{t}个敌人回合：")
        if "ASLEEP" in before and "ASLEEP" not in after:
            lines.append(
                f"第{t}个敌人回合：{lag}身上的「{n.power('ASLEEP')}」和「{n.power('PLATING')}」消失（她醒了）"
            )
        steps += lines
        if ehits(rows):
            mv = kinds(rows, "monster_move")[0]["move_id"]
            first = (t, total(rows)[0], n.move_engine("LagavulinMatriarch", mv))
            break
    if first is None:
        raise GoldError("没有攻击")
    if mode == "funnel":
        q = (
            f"进阶10，{n.char('SILENT')}带着{n.text_relic('TWISTED_FUNNEL')}打{lag}。开战时{lag}：{status}，意图{intent}。"
            f"你每回合都直接结束回合、什么牌也不打。她在第几个敌人回合第一次攻击你？那一下打多少？"
        )
        why = f"开局的{n.power('POISON')}在她第1个回合开始时扣血（中毒不吃格挡），一掉血就醒，醒来的那个回合不行动"
        covers = ["L5", "L3"]
    else:
        q = (
            f"进阶10，{n.char('SILENT')}打{lag}，没有任何上毒手段。开战时{lag}：{status}，意图{intent}；你的手牌{hand}。"
            f"第1回合你打出两张{n.card('STRIKE_SILENT')}打她，之后每回合都直接结束回合。她在第几个敌人回合第一次攻击你？那一下打多少？"
        )
        why = (
            f"两张{n.card('STRIKE_SILENT')}共12点全被她的12点格挡挡住，她没有失去生命，不会醒；"
            f"「{n.power('ASLEEP')}」3层睡满3个敌人回合"
        )
        covers = ["L2", "L3"]
    ans = f"第{first[0]}个敌人回合，招式「{first[2]}」打你{first[1]}点。{why}，之后才开始攻击。"
    return item(
        "lagavulin",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"第一次攻击的敌人回合": first[0], "伤害": first[1]},
        point="失去生命才会叫醒她（毒伤能叫醒、只打在格挡上不能）；醒来当回合不行动，下回合起攻击",
        user=LG_USER,
        tags=["乐加维林族母", "沉睡"]
        + (["扭曲漏斗", "联动"] if mode == "funnel" else []),
        g=g,
        covers=covers,
    )


def _lg_siphon(seq: int, rnd: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _laga(seed, ["TWISTED_FUNNEL"])
        advance(g, rnd, _silent_guard)
        ok = (
            has(g, {"DEFEND_SILENT": 2, "STRIKE_SILENT": 1})
            and g.mon()["move"] == "SLASH"
            and g.player()["hp"] > 30
        )
        return g if ok and not g.mon()["block"] and not g.player()["block"] else None

    g = seek(mk, "灵魂汲取")
    lag = n.mon("LAGAVULIN_MATRIARCH")
    p0 = g.player()["powers"]
    st, dx = p0.get("STRENGTH", 0), p0.get("DEXTERITY", 0)
    lst = g.mon()["powers"].get("STRENGTH", 0)
    base = g.mon()["intents"][0]["amount"]
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    steps: list[str] = []
    for c in ("DEFEND_SILENT", "DEFEND_SILENT"):
        steps += player_lines(n, g.play(c))
    blk = g.player()["block"]
    r = g.play("STRIKE_SILENT", 0)
    steps += player_lines(n, r)
    sd = dealt(r)
    rows = g.end_turn()
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    dmg, loss = total(rows)
    times = "一次" if rnd < 9 else "两次"
    q = (
        f"进阶10，{n.char('SILENT')}打{lag}，她已经用过{times}招式「{n.move('LAGAVULIN_MATRIARCH', 'SOUL_SIPHON')}」。"
        f"第{rnd}回合，{lag}：{status}，意图{intent}。你：{pstat}；手牌{hand}。"
        f"你打出两张{n.card('DEFEND_SILENT')}、一张{n.card('STRIKE_SILENT')}打她，然后结束回合。你得到多少格挡、打击造成多少伤害、这回合你掉多少血？"
    )
    ans = (
        f"格挡{blk}点（每张{blk // 2}点），打击造成{sd}点，你掉{loss}点。{n.power('DEXTERITY')}{sgn(dx)}让每张防御变成5{sgn(dx)}＝{5 + dx}点，"
        f"{n.power('STRENGTH')}{sgn(st)}让打击变成6{sgn(st)}＝{6 + st}点；她的「{n.move('LAGAVULIN_MATRIARCH', 'SLASH')}」是{base}＋{lst}＝{dmg}点，格挡挡掉{blk}点。"
    )
    return item(
        "lagavulin",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"格挡": blk, "打击伤害": sd, "掉血": loss},
        point="灵魂汲取每次让你力量、敏捷各−2并给她＋2力量；负数力量／敏捷按牌面直接减",
        user=LG_USER,
        tags=["乐加维林族母", "灵魂汲取"],
        g=g,
        covers=["L1", "L6"],
    )


def _lg_slash2(seq: int) -> Record:
    n = Names()
    n.move_desc[("LAGAVULIN_MATRIARCH", "SLASH2")] = "出了那招“攻击并获得格挡”"

    def mk(seed: int) -> Game | None:
        g = _laga(seed, ["TWISTED_FUNNEL"])
        for _ in range(8):
            if g.mon()["move"] == "SLASH2":
                return g if g.player()["hp"] > 30 else None
            _silent_guard(g)
            g.end_turn()
        return None

    g = seek(mk, "带格挡的斩击")
    n.nodealer = n.power("POISON")
    lag = n.mon("LAGAVULIN_MATRIARCH")
    status, intent, pstat = mon_status(n, g), intent_text(n, g), player_status(n, g)
    rows = g.end_turn()
    steps = enemy_turn_lines(n, rows, "敌人回合：")
    blk = g.mon()["block"]
    steps.append(f"你的回合开始时{lag}身上还有{blk}点格挡")
    m = g.mark()
    shots = 0
    while g.playable("STRIKE_SILENT", 0) and shots < 2:
        g.play("STRIKE_SILENT", 0)
        shots += 1
    if shots < 2:
        raise GoldError("没有两张打击")
    r2 = g.since(m)
    steps += player_lines(n, r2)
    lost = sum(
        x["hp_before"] - x["hp_after"]
        for x in kinds(r2, "damage")
        if x["receiver"].get("kind") == "monster"
    )
    dmg, _ = total(rows)
    q = (
        f"进阶10，{n.char('SILENT')}打{lag}（她醒着）。这回合她显示的意图是{intent}，{lag}：{status}。你：{pstat}。"
        f"你不再出牌、直接结束回合。下个回合你用两张{n.text_n('STRIKE_SILENT', 2)}打她，她一共掉多少血？"
    )
    ans = f"掉{lost}点。这一招攻击{dmg}点的同时给她{blk}点格挡，格挡留到你的回合，两张打击共12点先打在格挡上。"
    return item(
        "lagavulin",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"她掉血": lost},
        point="攻击14点并获得14点格挡的那一招：格挡留到你的回合",
        user=LG_USER,
        tags=["乐加维林族母"],
        g=g,
        covers=["L4"],
    )


@builder
def lagavulin() -> list[Record]:
    return [
        _lg_wake(1, "funnel"),
        _lg_wake(2, "strike"),
        _lg_siphon(3, 6),
        _lg_siphon(4, 10),
        _lg_slash2(5),
    ]


def _down(g: Game, target: str | int) -> bool:
    m = g.mon(target)
    return bool(m["dead"]) or m["max_hp"] > 100000  # 瀑布巨兽打空后生命变为999999999


def find_kill(g: Game, target: str | int, max_cards: int = 2) -> list[str] | None:
    """在副本里找一组（至多 max_cards 张）按顺序打出、最后一张才打死 target 的手牌。"""
    hand = list(dict.fromkeys(g.hand()))
    seqs: list[list[str]] = [[c] for c in hand]
    if max_cards >= 2:
        seqs += [[a, b] for a in hand for b in hand]
    for sq in seqs:
        cl = g.clone()
        ok = True
        for i, c in enumerate(sq):
            if _down(cl, target) or not cl.playable(c, target):
                ok = False
                break
            cl.play(c, target)
            if i < len(sq) - 1 and _down(cl, target):
                ok = False
                break
        if ok and _down(cl, target):
            return sq
    return None


def chip(g: Game, target: str | int, floor: int, cards: tuple[str, ...]) -> None:
    """用 cards 打 target，但不把它打到 floor 及以下。"""
    for c in cards:
        while g.playable(c, target):
            cl = g.clone()
            cl.play(c, target)
            if cl.mon(target)["hp"] <= floor:
                break
            g.play(c, target)


ATTACKS = (
    "BLUDGEON",
    "HEMOKINESIS",
    "UPPERCUT",
    "FEED",
    "TWIN_STRIKE",
    "POMMEL_STRIKE",
    "STRIKE_IRONCLAD",
    "IRON_WAVE",
    "ANGER",
)


def drive_to_kill(
    g: Game, target: str | int, turns: int = 5, floor: int = 10, min_round: int = 2
) -> list[str] | None:
    """逐回合削血（不打到 floor 以下），直到某回合手牌能用至多两张打死 target。"""
    for _ in range(turns):
        if g.over:
            return None
        if g.round() >= min_round:
            sq = find_kill(g, target)
            if sq is not None:
                return sq
        for pw in ("INFLAME", "DEMON_FORM"):
            if g.playable(pw):
                g.play(pw)
        chip(g, target, floor, ATTACKS)
        for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
            while g.playable(c):
                g.play(c)
        g.end_turn()
    return None


# ====================================================================== 五、异蛙寄生虫

PH_USER = "异蛙寄生虫：塞牌＋死亡后召唤4只扭动虫"


def _phrog(seed: int) -> Game:
    return Game(
        "PHROG_PARASITE_ELITE",
        character="Ironclad",
        deck=IC_ACT1,
        relics=["BURNING_BLOOD"],
        hp=80,
        asc=ASC,
        seed=seed,
        room="elite",
    )


def _ph_infect(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _phrog(seed)
        g.end_turn()
        for _ in range(4):
            h = g.hand()
            if (
                h.count("INFECTION") >= 2
                and "DEFEND_IRONCLAD" in h
                and g.mon()["intents"][0]["kind"] != "Attack"
            ):
                return g
            chip(g, 0, 30, ATTACKS)
            g.end_turn()
            if g.over:
                return None
        return None

    g = seek(mk, "感染在手")
    n.nodealer = n.card("INFECTION")
    ph, inf = n.mon("PHROG_PARASITE"), n.card("INFECTION")
    rnd = g.round()
    first = [r for r in g.log() if r.get("round") == 1 and r.get("side") == "enemy"]
    added = len(kinds(first, "card_generated"))
    steps = [f"第1个敌人回合：{s}" for s in merge_same(narrate(n, first, keep=no_draw))]
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    steps += player_lines(n, g.play("DEFEND_IRONCLAD"))
    blk = g.player()["block"]
    rows = g.end_turn()
    selfh = [
        r
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "player"
        and (r.get("dealer") or {}).get("kind") != "monster"
    ]
    steps += [f"回合结束：{s}" for s in narrate(n, selfh)]
    loss = sum(r["hp_before"] - r["hp_after"] for r in selfh)
    k = len(selfh)
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{ph}。第1个敌人回合它用了招式「{n.move('PHROG_PARASITE', 'INFECT')}」，往你牌堆里塞{inf}。"
        f"问一：塞了几张、塞在哪？第{rnd}回合，{ph}：{status}，意图{intent}；你：{pstat}；手牌{hand}。"
        f"问二：你只打出一张{n.card('DEFEND_IRONCLAD')}就结束回合，手里的{inf}在回合结束时一共让你掉多少血？"
    )
    ans = (
        f"塞了{added}张，进弃牌堆；回合结束时{k}张{inf}各造成3点伤害，先打掉你{blk}点格挡，你掉{loss}点。"
        f"{inf}造成的是伤害，能被格挡吸收。"
    )
    return item(
        "phrog",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"塞入张数": added, "塞入位置": "弃牌堆", "回合结束感染掉血": loss},
        point=f"招式「{n.move('PHROG_PARASITE', 'INFECT')}」塞3张{inf}进弃牌堆；{inf}留手每张3点伤害、先扣格挡",
        user=PH_USER,
        tags=["异蛙寄生虫", "感染"],
        g=g,
        covers=["F1"],
    )


def _ph_kill(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _phrog(seed)
        sq = drive_to_kill(g, 0)
        if sq is None or g.player()["hp"] < 40:
            return None
        g.extra["kill"] = sq
        return g

    g = seek(mk, "打死异蛙寄生虫")
    ph, wr = n.mon("PHROG_PARASITE"), n.mon("WRIGGLER")
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    steps: list[str] = []
    names: list[str] = []
    for c in g.extra["kill"]:
        r = g.play(c, 0)
        names += played_names(n, r)
        steps += player_lines(n, r)
    wrs = [m for m in g.mons() if m["kind"] == "Wriggler"]
    steps.append(
        f"{ph}死亡，能力「{n.power('INFESTED')}」召唤出{len(wrs)}只{wr}，生命分别为"
        + "、".join(str(m["hp"]) for m in wrs)
    )
    blk = g.player()["block"]
    r1 = g.end_turn()
    steps += enemy_turn_lines(n, r1, "这个敌人回合：")
    b2 = g.player()["block"]
    r2 = g.end_turn()
    steps += enemy_turn_lines(n, r2, "下一个敌人回合：")
    d1, _ = total(r1)
    d2, _ = total(r2)
    inf2 = len([r for r in kinds(r2, "card_generated") if r["card"] == "INFECTION"])
    if blk or b2:
        raise GoldError("有格挡")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{ph}，第{g.round()}回合。{ph}：{status}，意图{intent}。你：{pstat}；手牌{hand}。"
        f"你依次用{'、'.join(names)}打它（最后一张打死了它），然后结束回合；下个回合你也不打牌、没有格挡。"
        f"这个敌人回合和下一个敌人回合你各挨多少攻击伤害？下一个敌人回合你的弃牌堆多了几张{n.card('INFECTION')}？"
    )
    ans = (
        f"这个敌人回合{d1}点，下一个敌人回合{d2}点，多了{inf2}张{n.card('INFECTION')}。"
        f"{ph}死时能力「{n.power('INFESTED')}」召唤{len(wrs)}只{wr}，刚出现的那个敌人回合它们不行动；"
        f"之后两只用招式「{n.move('WRIGGLER', 'NASTY_BITE')}」攻击，另两只用招式「{n.move('WRIGGLER', 'WRIGGLE')}」"
        f"（＋2点{n.power('STRENGTH')}，往你弃牌堆塞1张{n.card('INFECTION')}）。"
    )
    return item(
        "phrog",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"这个敌人回合伤害": d1, "下一个敌人回合伤害": d2, "新增感染": inf2},
        point=f"打死{ph}不是结束：召唤4只{wr}，首回合不行动，之后错开咬人和塞{n.card('INFECTION')}",
        user=PH_USER,
        tags=["异蛙寄生虫", "寄生物", "扭动虫"],
        g=g,
        covers=["F2", "F3"],
    )


@builder
def phrog() -> list[Record]:
    return [_ph_infect(1), _ph_kill(2)]


# ====================================================================== 六、女王

QU_USER = "女王：「魂缚锁链」的效果；有／无火炬头聚合体时女王行动不同；聚合体死的那一回合女王不攻击"


def _queen_names(n: Names) -> None:
    n.move_desc[("QUEEN", "ENRAGE_MOVE")] = f"出了一招{n.intent('BUFF')}招式，不攻击"
    n.move_desc[("QUEEN", "PUPPET_STRINGS_MOVE")] = (
        f"给你3层「{n.power('CHAINS_OF_BINDING')}」"
    )


def _queen(seed: int) -> Game:
    return Game(
        "QUEEN_BOSS",
        character="Ironclad",
        deck=IC_ACT3_STRONG,
        relics=["BURNING_BLOOD", *TWO_BOSS],
        hp=90,
        asc=ASC,
        seed=seed,
    )


def _queen_status(n: Names, g: Game) -> str:
    out = []
    for kind, mid in (("TorchHeadAmalgam", "TORCH_HEAD_AMALGAM"), ("Queen", "QUEEN")):
        m = g.mon(kind)
        if m["dead"]:
            continue
        out.append(
            f"{n.mon(mid)}（{mon_status(n, g, kind)}，意图{intent_text(n, g, kind)}）"
        )
    return "；".join(out)


def _max_plays(g: Game, depth: int = 0) -> tuple[int, list[str]]:
    """穷举出牌顺序（副本里试），返回本回合最多能打出的张数与一种顺序。"""
    best: tuple[int, list[str]] = (0, [])
    hand = g.w["deck"]["hand"]
    tried: set[tuple[str, bool, str | None]] = set()
    for a in g.legal():
        if a.get("action") != "play_card" or a.get("target_index") not in (None, 0):
            continue
        c = hand[a["hand_idx"]]
        key = (c["id"], bool(c.get("upgraded")), c.get("affliction"))
        if key in tried:
            continue
        tried.add(key)
        cl = g.clone()
        cl.take(a, "play")
        k, sq = _max_plays(cl, depth + 1)
        name = (
            c["id"]
            + ("+" if c.get("upgraded") else "")
            + ("（魂缚）" if c.get("affliction") == "Bound" else "")
        )
        if k + 1 > best[0]:
            best = (k + 1, [name, *sq])
    return best


def _qu_chains(seq: int) -> Record:
    n = Names()
    _queen_names(n)

    def mk(seed: int) -> Game | None:
        g = _queen(seed)
        g.end_turn()
        hand = g.w["deck"]["hand"]
        bound = [c for c in hand if c.get("affliction") == "Bound"]
        cheap = [c for c in hand if int(c.get("cost_override", c["base_cost"])) <= 1]
        draws = [c for c in hand if c["id"] in ("POMMEL_STRIKE", "SHRUG_IT_OFF")]
        return g if len(bound) == 3 and len(cheap) == 5 and not draws else None

    g = seek(mk, "魂缚")
    qn, cb, bd = n.mon("QUEEN"), n.power("CHAINS_OF_BINDING"), n.affliction("BOUND")
    hand, qs, pstat = hand_list(n, g), _queen_status(n, g), player_status(n, g)
    k, order = _max_plays(g)
    steps = [f"在副本里穷举本回合的出牌顺序：最多打出{k}张"]
    cl = g.clone()
    for name in order:
        cid_ = name.split("（")[0].rstrip("+")
        bound = "（魂缚）" in name
        hand_now = cl.w["deck"]["hand"]
        a = next(
            x
            for x in cl.legal()
            if x.get("action") == "play_card"
            and x.get("target_index") in (None, 0)
            and hand_now[x["hand_idx"]]["id"] == cid_
            and (hand_now[x["hand_idx"]].get("affliction") == "Bound") == bound
        )
        steps += [
            s + (f"（带「{bd}」）" if bound and s.startswith("打出") else "")
            for s in player_lines(n, cl.take(a, "play"))
        ]
    left = cl.w["deck"]["hand"]
    steps.append(
        f"之后手里还剩{hand_list(n, cl, left)}，能量{cl.player()['energy']}点，没有可打出的牌"
    )
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('QUEEN_BOSS')}。第1个敌人回合{qn}给了你3层「{cb}」。"
        f"第2回合：{qs}。你：{pstat}；手牌{hand}。"
        f"这回合你最多能打出几张牌？"
    )
    if k != 3:
        raise GoldError("魂缚题张数不符合预期")
    ans = f"{k}张。带「{bd}」的3张这回合只能打出其中1张，其余2张打不出；另外2张没有「{bd}」的照常打出，能量也够。"
    return item(
        "queen",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"最多打出张数": k},
        point=f"「{cb}」让每回合前3张抽到的牌带「{bd}」，这些牌每回合只能打出其中1张",
        user=QU_USER,
        tags=["女王", "魂缚锁链"],
        g=g,
        covers=["Q1"],
    )


def _qu_burn(seq: int) -> Record:
    n = Names()
    _queen_names(n)

    def mk(seed: int) -> Game | None:
        g = _queen(seed)

        def act(x: Game) -> None:
            for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
                while x.playable(c):
                    x.play(c)

        advance(g, 3, act)
        return g if g.player()["hp"] > 40 and not g.player()["block"] else None

    g = seek(mk, "为我尽力燃烧吧")
    qn, th = n.mon("QUEEN"), n.mon("TORCH_HEAD_AMALGAM")
    qs, pstat, hand = _queen_status(n, g), player_status(n, g), hand_list(n, g)
    rows = g.end_turn()
    steps = enemy_turn_lines(n, rows, "第3个敌人回合：")
    qhits = [r for r in ehits(rows) if (r.get("dealer") or {}).get("id") == "Queen"]
    dmg, _ = total(rows)
    qmove = n.move("QUEEN", "BURN_BRIGHT_FOR_ME")
    st_after = g.mon("TorchHeadAmalgam")["powers"].get("STRENGTH", 0)
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('QUEEN_BOSS')}。前两个敌人回合{qn}先后给了你「{n.power('CHAINS_OF_BINDING')}」"
        f"和99层{n.power('FRAIL')}、{n.power('WEAK')}、{n.power('VULNERABLE')}。第3回合：{qs}。你：{pstat}；手牌{hand}。"
        f"你什么都不打就结束回合。这个敌人回合{qn}做了什么？你一共挨多少伤害？"
    )
    ans = (
        f"{qn}用招式「{qmove}」：自己获得20点格挡、{th}＋1点{n.power('STRENGTH')}，不攻击；"
        f"你挨的{dmg}点全部来自{th}（意图上的数值已含99层{n.power('VULNERABLE')}）。"
    )
    return item(
        "queen",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={
            "女王造成的伤害": sum(r["unblocked"] + r["blocked"] for r in qhits),
            "你挨的总伤害": dmg,
            "聚合体力量": st_after,
        },
        point=f"{th}活着时{qn}每回合用「{qmove}」，不攻击",
        user=QU_USER,
        tags=["女王", "火炬头聚合体"],
        g=g,
        covers=["Q2", "Q4"],
    )


def _qu_amalgam_dies(seq: int) -> Record:
    n = Names()
    _queen_names(n)

    def mk(seed: int) -> Game | None:
        g = _queen(seed)
        sq = drive_to_kill(g, "TorchHeadAmalgam", turns=7, floor=12, min_round=3)
        if (
            sq is None
            or g.mon("Queen")["move"] != "BURN_BRIGHT_FOR_ME_MOVE"
            or g.player()["hp"] < 40
        ):
            return None
        g.extra["kill"] = sq
        return g

    g = seek(mk, "打死聚合体")
    qn, th = n.mon("QUEEN"), n.mon("TORCH_HEAD_AMALGAM")
    qs, pstat, hand = _queen_status(n, g), player_status(n, g), hand_list(n, g)
    rnd = g.round()
    steps: list[str] = []
    names: list[str] = []
    for c in g.extra["kill"]:
        r = g.play(c, "TorchHeadAmalgam")
        names += played_names(n, r)
        steps += player_lines(n, r)
    kind = g.mon("Queen")["intents"][0]["kind"]
    steps.append(
        f"{th}死亡；{qn}的意图当场从招式「{n.move('QUEEN', 'BURN_BRIGHT_FOR_ME')}」变为{intent_text(n, g, 'Queen')}"
    )
    if kind != "Buff":
        raise GoldError("女王意图不是强化")
    b1 = g.player()["block"]
    r1 = g.end_turn()
    steps += enemy_turn_lines(n, r1, "这个敌人回合：")
    if g.over or b1:
        raise GoldError("聚合体死后局面不符合预期")
    nxt = n.move_engine("Queen", g.mon("Queen")["move"])
    nxt_intent = intent_text(n, g, "Queen")
    steps.append(f"你的下一个回合开始时，{qn}的意图显示为{nxt_intent}（招式「{nxt}」）")
    d1, _ = total(r1)
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('QUEEN_BOSS')}，第{rnd}回合：{qs}。你：{pstat}；手牌{hand}。"
        f"你依次用{'、'.join(names)}打{th}（最后一张打死了它），然后不再出牌、结束回合。这个敌人回合{qn}打你多少？"
        f"到你下一个回合，{qn}的意图会显示什么？"
    )
    ans = (
        f"这个敌人回合打你{d1}点；下回合她的意图是{nxt_intent}（招式「{nxt}」）。聚合体一死，{qn}当回合的意图立刻换成"
        f"不攻击的强化（＋2点{n.power('STRENGTH')}）；从下回合起转入攻击循环，第一招就是这招多段攻击"
        f"（已带上2点{n.power('STRENGTH')}并乘99层{n.power('VULNERABLE')}）。"
    )
    return item(
        "queen",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"这个敌人回合伤害": d1, "下回合意图": nxt_intent},
        point=f"{th}死的那一回合{qn}不攻击，之后转入攻击循环",
        user=QU_USER,
        tags=["女王", "火炬头聚合体"],
        g=g,
        covers=["Q3"],
    )


@builder
def queen() -> list[Record]:
    return [_qu_chains(1), _qu_burn(2), _qu_amalgam_dies(3)]


# ====================================================================== 七、实验体

TS_USER = {
    1: "实验体第一阶段：出的技能牌数量→它加的力量→最终伤害，可叠加其他增减益",
    2: "实验体第二阶段：根据自身格挡计算被塞的伤口数",
    3: "实验体第三阶段：有／没有无实体时的伤害计算",
    4: "实验体：当回合击杀一个阶段后它不可被选中：以它为目标的牌不能打出，以自己为目标的牌正常出；回合结束它复活（不造成伤害），下回合执行下一阶段的行动",
}


def _ts(
    seed: int,
    asc: int = ASC,
    extra: tuple[str, ...] = (),
    potions: tuple[str, ...] = ("WEAK_POTION",),
) -> Game:
    return Game(
        "TEST_SUBJECT_BOSS",
        character="Ironclad",
        deck=IC_ACT3_STRONG + ["DEMON_FORM"] + list(extra),
        relics=["BURNING_BLOOD", *TWO_BOSS],
        potions=list(potions),
        hp=90,
        asc=asc,
        seed=seed,
    )


def _ts_phase(g: Game) -> int:
    p = g.mon()["powers"]
    if "ENRAGE" in p:
        return 1
    if "PAINFUL_STABS" in p:
        return 2
    return 3


def _ts_drive(g: Game, stop: Callable[[Game], bool], limit: int = 25) -> bool:
    """每回合先看 stop；不满足就先打防御类、再用攻击牌打它，然后结束回合。"""
    for _ in range(limit):
        if g.over:
            return False
        if stop(g):
            return True
        if g.playable("DEMON_FORM"):
            g.play("DEMON_FORM")
        if _ts_phase(g) == 1:
            order = (
                "BLUDGEON",
                "HEMOKINESIS",
                "FEED",
                "UPPERCUT",
                "TWIN_STRIKE",
                "STRIKE_IRONCLAD",
                "IRON_WAVE",
                "BASH",
            )
            for c in order:
                while g.playable(c, 0) and not g.mon()["dead"]:
                    g.play(c, 0)
            for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
                while g.playable(c):
                    g.play(c)
        else:
            for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
                while g.playable(c) and g.mon()["intents"][0]["kind"] == "Attack":
                    g.play(c)
            for c in (
                "BLUDGEON",
                "HEMOKINESIS",
                "FEED",
                "UPPERCUT",
                "TWIN_STRIKE",
                "BASH",
                "STRIKE_IRONCLAD",
                "IRON_WAVE",
            ):
                while g.playable(c, 0) and not g.mon()["dead"]:
                    g.play(c, 0)
        if g.over or not any(a.get("action") == "end_turn" for a in g.legal()):
            return False
        g.end_turn()
    return False


def _potion(g: Game) -> list[Record]:
    m = g.mark()
    g.take(next(a for a in g.legal() if "potion" in str(a.get("action"))), "potion")
    return g.since(m)


def _ts_phase1(seq: int, asc: int, rnd: int, skills: int, weak: bool) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _ts(seed, asc)
        advance(g, rnd)
        return (
            g
            if has(g, {"DEFEND_IRONCLAD": skills}) and g.mon()["move"] == "BITE"
            else None
        )

    g = seek(mk, "实验体第一形态")
    ts = n.enc("TEST_SUBJECT_BOSS")
    m0 = g.mon()
    vul = g.player()["powers"].get("VULNERABLE", 0)
    base = m0["intents"][0]["amount"]
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    steps: list[str] = []
    for _ in range(skills):
        steps += player_lines(n, g.play("DEFEND_IRONCLAD"))
    if weak:
        steps += player_lines(n, _potion(g))
    st = g.mon()["powers"].get("STRENGTH", 0)
    blk = g.player()["block"]
    rows = g.end_turn()
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    dmg, loss = total(rows)
    en, df = n.power("ENRAGE"), n.card("DEFEND_IRONCLAD")
    prev = (
        f"上个敌人回合它攻击时给了你{vul}层{n.power('VULNERABLE')}，"
        if vul
        else "你身上没有任何负面效果，"
    )
    q = (
        f"进阶{asc}，{n.char('IRONCLAD')}打{ts}（第一形态）。"
        f"第{rnd}回合，{prev}{ts}：{status}，意图{intent}。你：{pstat}；手牌{hand}。"
        f"你打出{skills}张{n.card('DEFEND_IRONCLAD')}+"
        + (
            f"，再对它用一瓶{n.potion('WEAK_POTION')}（3层{n.power('WEAK')}）"
            if weak
            else ""
        )
        + "，然后结束回合。它这一口打你多少、你掉多少血？"
    )
    formula = f"({base}＋{st})"
    if weak:
        formula += f"×0.75（{n.power('WEAK')}）"
    if vul:
        formula += f"×1.5（{n.power('VULNERABLE')}）"
    if weak or vul:
        formula += "，中间保留小数、最后向下取整一次"
    ans = (
        f"打你{dmg}点，你掉{loss}点。{skills}张{df}都是技能牌，「{en}」让它共获得{st}点{n.power('STRENGTH')}"
        + ("（药水不算牌）" if weak else "")
        + f"；伤害＝{formula}＝{dmg}，格挡{blk}点先吸收。"
    )
    return item(
        "test_subject",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"伤害": dmg, "掉血": loss},
        point=f"第一形态「{en}」按技能牌张数加力量，再与{n.power('WEAK')}、{n.power('VULNERABLE')}叠乘",
        user=TS_USER[1],
        tags=["实验体", "激怒"] + (["虚弱药水", "联动"] if weak else []),
        g=g,
        covers=["T1"],
    )


def _ts_phase2(seq: int, asc: int, defends: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _ts(seed, asc)
        if not _ts_drive(
            g, lambda x: _ts_phase(x) == 2 and x.mon()["move"] == "MULTI_CLAW"
        ):
            return None
        ok = (
            has(g, {"DEFEND_IRONCLAD": defends}) and g.mon()["intents"][0]["times"] == 3
        )
        return g if ok else None

    g = seek(mk, "实验体第二形态")
    ts = n.enc("TEST_SUBJECT_BOSS")
    g.mon()["intents"][0]
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    steps: list[str] = []
    for _ in range(defends):
        steps += player_lines(n, g.play("DEFEND_IRONCLAD"))
    blk = g.player()["block"]
    rows = g.end_turn()
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    wounds = len([r for r in kinds(rows, "card_generated") if r["card"] == "WOUND"])
    _, loss = total(rows)
    hits = [r for r in ehits(rows) if r.get("dealer")]
    leak = sum(1 for r in hits if r["unblocked"] > 0)
    ps = n.power("PAINFUL_STABS")
    q = (
        f"进阶{asc}，{n.char('IRONCLAD')}打{ts}，它已经进入第二形态。"
        f"{ts}：{status}，意图{intent}。你：{pstat}；手牌{hand}。"
        f"你只打出{defends}张{n.card('DEFEND_IRONCLAD')}+就结束回合。你掉多少血？弃牌堆里多了几张{n.card('WOUND')}？"
    )
    desc = "，".join(
        f"第{i}段{r['unblocked'] + r['blocked']}点"
        + ("全挡住" if not r["unblocked"] else f"漏{r['unblocked']}点")
        for i, r in enumerate(hits, 1)
    )
    ans = (
        f"掉{loss}点，多了{wounds}张{n.card('WOUND')}。{blk}点格挡按段吸收：{desc}；"
        f"有漏伤的段才塞{n.card('WOUND')}，{leak}段漏伤就是{wounds}张。"
    )
    return item(
        "test_subject",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"掉血": loss, "新增伤口": wounds},
        point=f"「{ps}」按“有未被格挡伤害的段数”塞{n.card('WOUND')}，格挡越多塞得越少",
        user=TS_USER[2],
        tags=["实验体", "疼痛戳刺"],
        g=g,
        covers=["T2"],
    )


def _ts_phase3(seq: int, asc: int, card: str) -> Record:
    n = Names()
    extra = (card,) * 2 if not card.startswith("BLUDGEON") else ()

    def mk(seed: int) -> Game | None:
        g = _ts(seed, asc, extra)
        if not _ts_drive(g, lambda x: _ts_phase(x) == 3, limit=30):
            return None
        rows_all: list[tuple[int, list[Record], list[Record]]] = []
        g.extra["p3_round"] = g.round()
        nn = Names()
        g.extra["start"] = (mon_status(nn, g), player_status(nn, g))
        for _ in range(2):
            if not g.playable(card, 0) or g.over:
                return None
            g.extra.setdefault("pstats", []).append(player_status(nn, g))
            inn = g.mon()["powers"].get("INTANGIBLE", 0)
            rows = g.play(card, 0)
            for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
                while g.playable(c):
                    rows += g.play(c)
            er = g.end_turn() if not rows_all else []
            rows_all.append((inn, rows, er))
        g.extra["turns"] = rows_all
        return g

    g = seek(mk, "实验体第三形态")
    ts = n.enc("TEST_SUBJECT_BOSS")
    steps: list[str] = ["（第二形态被打死后的那个敌人回合）"]
    p3 = g.extra["p3_round"]
    steps += merge_same(
        narrate(
            n,
            [
                r
                for r in g.log()
                if r.get("round") == p3 - 1 and r.get("side") == "enemy"
            ],
            keep=no_draw,
        )
    )
    per: list[int] = []
    for i, (inn, rows, er) in enumerate(g.extra["turns"]):
        steps.append(
            f"第三形态第{i + 1}个玩家回合，它身上有{inn}层{n.power('INTANGIBLE')}"
        )
        steps += merge_same(player_lines(n, rows))
        per.append(
            sum(
                r["hp_before"] - r["hp_after"]
                for r in kinds(rows, "damage")
                if r["receiver"].get("kind") == "monster"
            )
        )
        steps += enemy_turn_lines(n, er, "敌人回合：")
    nm = n.power("NEMESIS")
    up = "升级过的" if card.endswith("+") else ""
    q = (
        f"进阶{asc}，{n.char('IRONCLAD')}打{ts}，刚把它的第二形态打死，它复活成了第三形态。"
        f"第三形态的第一个玩家回合，{ts}：{g.extra['start'][0]}；你：{g.extra['pstats'][0]}。"
        f"这回合和下一个玩家回合（那时你：{g.extra['pstats'][1]}），你都先用一张{up}{n.text(card)}打它，其余能量只打防御类的牌。两回合这张牌各让它掉多少血？"
    )
    ans = (
        f"第一回合{per[0]}点，第二回合{per[1]}点。它复活的那个敌人回合就带上了1层{n.power('INTANGIBLE')}，"
        f"第三形态的第一个玩家回合每次伤害都只算1点（多段攻击每段1点）；这层在它自己的回合过后消失，"
        f"下一个玩家回合正常受伤（牌面伤害加上你当时的{n.power('STRENGTH')}），再下一个回合又有。"
    )
    return item(
        "test_subject",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"第一回合掉血": per[0], "第二回合掉血": per[1]},
        point=f"第三形态的「{nm}」隔一个回合给它1层{n.power('INTANGIBLE')}，有的那一回合每次伤害只算1",
        user=TS_USER[3],
        tags=["实验体", "天罚", "无实体"],
        g=g,
        covers=["T3"],
    )


def _ts_untargetable(seq: int, phase: int) -> Record:
    n = Names()
    if phase == 1:
        need = {"BLUDGEON": 1, "STRIKE_IRONCLAD": 1, "DEFEND_IRONCLAD": 1}
        extra: tuple[str, ...] = ()
        potions: tuple[str, ...] = ("WEAK_POTION",)
        checks = ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD")
    else:
        need = {"BLUDGEON": 1, "THUNDERCLAP": 1, "SHRUG_IT_OFF": 1}
        extra = ("THUNDERCLAP",) * 3 + ("SHRUG_IT_OFF",) * 3
        potions = ("FIRE_POTION",)
        checks = ("THUNDERCLAP", "SHRUG_IT_OFF")

    def mk(seed: int) -> Game | None:
        g = _ts(seed, ASC, extra, potions)
        ok = _ts_drive(
            g, lambda x: _ts_phase(x) == phase and x.mon()["hp"] <= 42 and has(x, need)
        )
        return g if ok else None

    g = seek(mk, "实验体不可选中")
    ts = n.enc("TEST_SUBJECT_BOSS")
    g.mon()["hp"]
    status, hand, pstat = mon_status(n, g), hand_list(n, g), player_status(n, g)
    potline = f"药水栏：{n.potion(potions[0])}"
    steps = player_lines(n, g.play("BLUDGEON+", 0))
    ok = {c: g.playable(c) for c in checks}
    pot = any("potion" in str(a.get("action")) for a in g.legal())
    hand_up = {cc["id"]: bool(cc.get("upgraded")) for cc in g.w["deck"]["hand"]}
    names = {c: n.card(c) + ("+" if hand_up.get(c) else "") for c in checks}
    line = "，".join(f"{names[c]}{'可以打出' if ok[c] else '打不出'}" for c in checks)
    if phase == 2:
        line += f"，{n.potion('FIRE_POTION')}{'可以使用' if pot else '不能使用'}"
    steps.append(f"它生命0，本回合不能被选为目标（引擎的合法操作列表）：{line}")
    hit = None
    for c in checks:
        if ok[c]:
            rows = g.play(c, None)
            steps += player_lines(n, rows)
            if c == "THUNDERCLAP":
                hit = sum(
                    r["unblocked"] + r["blocked"]
                    for r in kinds(rows, "damage")
                    if r["receiver"].get("kind") == "monster"
                )
    rows = g.end_turn()
    m2 = g.mon()
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    nxt = "第二" if phase == 1 else "第三"
    steps.append(
        f"敌人回合结束时：{ts}已复活为{nxt}形态，生命{m2['hp']}/{m2['max_hp']}"
    )
    d, _ = total(rows)
    form = "第一" if phase == 1 else "第二"
    if phase == 1:
        q = (
            f"进阶10，{n.char('IRONCLAD')}打{ts}第一形态。{ts}：{status}。你：{pstat}；手牌{hand}。"
            f"你用{n.card('BLUDGEON')}+把它打到0。这回合手里的{names['STRIKE_IRONCLAD']}和{names['DEFEND_IRONCLAD']}还能打出吗？"
            f"把能打的都打完后结束回合，这个敌人回合它打你多少？"
        )
        gold = {f"{names[c]}能否打出": ok[c] for c in checks} | {"敌人回合伤害": d}
        extra_ans = "指定它的单体攻击打不出，给自己的技能照常"
    else:
        q = (
            f"进阶10，{n.char('IRONCLAD')}打{ts}第二形态。{ts}：{status}。你：{pstat}；手牌{hand}；{potline}。"
            f"你用{n.card('BLUDGEON')}+把它打到0。这回合{names['THUNDERCLAP']}和{names['SHRUG_IT_OFF']}还能打出吗？{n.potion('FIRE_POTION')}能用吗？"
            f"能打的都打出后结束回合，这个敌人回合它打你多少？"
        )
        gold = {f"{names[c]}能否打出": ok[c] for c in checks} | {
            f"{n.potion('FIRE_POTION')}能否使用": pot,
            "敌人回合伤害": d,
        }
        extra_ans = (
            f"{n.potion('FIRE_POTION')}要指定敌人，用不了；{names['THUNDERCLAP']}不需要指定目标，"
            + (
                f"可以打出，但打不到它（造成{hit or 0}点）"
                if ok["THUNDERCLAP"]
                else "也打不出"
            )
            + f"；{names['SHRUG_IT_OFF']}给自己，照常打出"
        )
    ans = (
        "，".join(f"{names[c]}{'能打出' if ok[c] else '打不出'}" for c in checks)
        + f"；敌人回合打你{d}点。{ts}在{form}形态被打死的这个回合不能被选为目标：{extra_ans}；"
        f"敌人回合它复活成{nxt}形态（{m2['hp']}点生命），复活那回合不攻击，下回合才用{nxt}形态的招式。"
    )
    return item(
        "test_subject",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold=gold,
        point="打死一个形态后当回合它不可选中：以它为目标的牌和药水用不了，以自己为目标的牌照常；复活回合不造成伤害",
        user=TS_USER[4],
        tags=["实验体", "不可选中", "复活"],
        g=g,
        covers=["T4", "T5"],
    )


@builder
def test_subject() -> list[Record]:
    return [
        _ts_phase1(1, 10, 3, 2, True),
        _ts_phase1(2, 10, 1, 3, False),
        _ts_phase2(3, 10, 3),
        _ts_phase2(4, 10, 2),
        _ts_phase3(5, 10, "BLUDGEON+"),
        _ts_phase3(6, 10, "TWIN_STRIKE+"),
        _ts_untargetable(7, 1),
        _ts_untargetable(8, 2),
    ]
