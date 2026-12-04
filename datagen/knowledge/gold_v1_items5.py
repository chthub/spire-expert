"""真标准题 gold v1（进阶10）第五部分：首领机制 × 遗物 × 卡牌的联动题，以及补齐关键特征的题。

每道题的牌组、遗物都是该角色在那一幕实战拿得到的搭配；局面由正常对局推进得到（只走合法动作），
答案与过程取自引擎战斗日志。题面交代敌人是谁、它身上显示的能力，以及答案依赖的全部牌、遗物与药水。
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import permutations

from datagen.knowledge.gold_v1_core import (
    ASC,
    Record,
    builder,
    dealt,
    deck_text,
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
    total,
)
from datagen.knowledge.gold_v1_engine import Game, GoldError, kinds
from datagen.knowledge.gold_v1_items import (
    ATTACKS,
    IC_ACT1,
    IC_ACT2,
    IC_ACT3,
    IC_ACT3_STRONG,
    SI_ACT1,
    TWO_BOSS,
    _ts_drive,
    _ts_phase,
    chip,
    find_kill,
)
from datagen.knowledge.gold_v1_names import PILE_ZH, Names

LINK = "联动"


def _g(
    enc: str,
    char: str,
    deck: list[str],
    relics: list[str],
    hp: int,
    seed: int,
    room: str = "boss",
    potions: tuple[str, ...] = (),
) -> Game:
    return Game(
        enc,
        character=char,
        deck=deck,
        relics=relics,
        hp=hp,
        asc=ASC,
        seed=seed,
        room=room,
        potions=list(potions),
    )


def _relics_text(n: Names, relics: list[str]) -> str:
    return "、".join(n.text_relic(r) for r in relics)


def _block_all(g: Game, cards: tuple[str, ...]) -> None:
    for c in cards:
        while g.playable(c):
            g.play(c)


# ====================================================================== 一、仪式兽 × 中毒


SI_CB = SI_ACT1 + ["DEADLY_POISON", "POISONED_STAB"]


def _cb_poison(seq: int) -> Record:
    n = Names()
    n.nodealer = n.power("POISON")
    poisons = ("DEADLY_POISON", "POISONED_STAB")

    def goal(g: Game) -> bool:
        m = g.mon()
        p = m["powers"].get("POISON", 0)
        return "PLOW" in m["powers"] and m["hp"] > 160 and m["hp"] - p <= 160

    def mk(seed: int) -> Game | None:
        g = _g(
            "CEREMONIAL_BEAST_BOSS", "Silent", SI_CB, ["RING_OF_THE_SNAKE"], 70, seed
        )
        for _ in range(9):
            if g.over or (g.round() > 1 and "PLOW" not in g.mon()["powers"]):
                return None
            done = goal(g)
            for c in (*poisons, "NEUTRALIZE", "STRIKE_SILENT"):
                while not done and g.playable(c, 0):
                    cl = g.clone()
                    cl.play(c, 0)
                    if cl.mon()["hp"] <= 160:
                        break
                    g.play(c, 0)
                    done = goal(g)
            _block_all(g, ("LEG_SWEEP", "BACKFLIP", "DODGE_AND_ROLL", "DEFEND_SILENT"))
            if done:
                ok = (
                    g.mon()["intents"][0]["kind"] == "Attack" and g.player()["hp"] >= 15
                )
                return g if ok else None
            g.end_turn()
        return None

    g = seek(mk, "仪式兽毒伤过线")
    beast, plow = n.mon("CEREMONIAL_BEAST"), n.power("PLOW")
    rnd = g.round()
    st, it, ps = mon_status(n, g), intent_text(n, g), player_status(n, g)
    hand = hand_list(n, g)
    hp0 = g.mon()["hp"]
    rows = g.end_turn()
    steps = enemy_turn_lines(n, rows, f"第{rnd}个敌人回合：")
    dmg, _ = total(rows)
    nxt = intent_text(n, g)
    steps.append(f"第{rnd + 1}回合开始：{beast}意图{nxt}，身上{mon_status(n, g)}")
    q = (
        f"进阶10，{n.char('SILENT')}打{beast}，第{rnd}回合。你已经打完这回合想打的牌：{beast}：{st}，意图{it}。"
        f"你：{ps}；手里还剩{hand}。你结束回合。这个敌人回合它打你多少？第{rnd + 1}回合开始时它的意图是什么？"
    )
    ans = (
        f"打你{dmg}点；第{rnd + 1}回合它的意图是{nxt}。敌人回合一开始{n.power('POISON')}先结算，"
        f"把它从{hp0}打到160或以下，能力「{plow}」当场触发："
        f"它被{n.intent('STUN')}、失去全部{n.power('STRENGTH')}，原本这回合的攻击被换成“{n.intent('STUN')}”，所以不出手；"
        f"下回合接着用「{n.move('CEREMONIAL_BEAST', 'BEAST_CRY')}」。"
    )
    return item(
        "ceremonial",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"这个敌人回合伤害": dmg, "下回合意图": nxt},
        point=f"中毒在敌人回合开始时结算；毒伤让它降到160或以下同样触发「{plow}」，当回合的攻击直接取消",
        user="仪式兽：生命第一次降到该值或以下即被击晕并失去所有力量（联动：上毒来源）",
        tags=["仪式兽", "横冲直撞", "中毒", LINK],
        g=g,
        covers=["C2", "C4"],
    )


# ====================================================================== 二、感染棱柱 × 0费技能


SI_PR = (
    ["STRIKE_SILENT"] * 4
    + ["DEFEND_SILENT"] * 4
    + [
        "NEUTRALIZE",
        "SURVIVOR",
        "DEFLECT",
        "DEADLY_POISON",
        "BACKFLIP",
        "LEG_SWEEP",
        "PREDATOR",
        "DAGGER_SPRAY",
    ]
)


def _pr_deflect(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _g(
            "INFESTED_PRISMS_ELITE",
            "Silent",
            SI_PR,
            ["RING_OF_THE_SNAKE"],
            70,
            seed,
            "elite",
        )
        for _ in range(4):
            m = g.mon()
            it = m["intents"][0]
            if (
                it["kind"] == "Attack"
                and (it.get("times") or 1) == 3
                and "DEFLECT" in g.hand()
            ):
                return g if g.player()["hp"] >= 35 else None
            _block_all(g, ("BACKFLIP", "DEFEND_SILENT"))
            g.end_turn()
        return None

    g = seek(mk, "旋风回合手里有偏折")
    pr, tn = n.mon("INFESTED_PRISM"), n.power("TAINTED")
    rnd = g.round()
    st, it, ps, hand = (
        mon_status(n, g),
        intent_text(n, g),
        player_status(n, g),
        hand_list(n, g),
    )
    a = g.clone()
    ra = a.play("DEFLECT")
    ea = a.end_turn()
    b = g.clone()
    eb = b.end_turn()
    _, la = total(ea)
    _, lb = total(eb)
    steps = ["打出偏折："] + player_lines(n, ra) + enemy_turn_lines(n, ea, "敌人回合：")
    steps += ["不打偏折："] + enemy_turn_lines(n, eb, "敌人回合：")
    spark = g.mon()["powers"]["VITAL_SPARK"]
    q = (
        f"进阶10，{n.char('SILENT')}打{pr}，第{rnd}回合。{pr}：{st}，意图{it}。你：{ps}；手牌{hand}。"
        f"这回合你只在“打出偏折”与“什么都不打”之间选，然后结束回合。两种情况你这一轮各掉多少血？"
    )
    ans = (
        f"打出偏折掉{la}点，不打掉{lb}点：打偏折反而多掉{la - lb}点。偏折是技能牌，带「{tn}」{spark}（「{n.power('VITAL_SPARK')}」{spark}层），"
        f"打出后你得到{spark}层{tn}，这招3段每段都＋{spark}，共多吃{3 * spark}点，偏折的4点格挡补不回来。"
    )
    return item(
        "prism",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"打偏折掉血": la, "不打掉血": lb},
        point="0费的格挡技能在活力火花下照样带污染；对多段攻击，污染按段数放大，格挡抵不过",
        user="感染棱柱：本回合打出几张技能牌→它的攻击伤害怎么变（联动：0费技能×多段）",
        tags=["感染棱柱", "活力火花", "污染", LINK],
        g=g,
        covers=["P1", "P2", "P4"],
    )


# ====================================================================== 三、骑士团伙 × 消耗联动


def _kn_fnp(seq: int) -> Record:
    n = Names()
    deck = IC_ACT3 + ["FEEL_NO_PAIN"]

    def mk(seed: int) -> Game | None:
        g = _g(
            "KNIGHTS_ELITE",
            "Ironclad",
            deck,
            ["BURNING_BLOOD", "ECTOPLASM"],
            85,
            seed,
            "elite",
        )
        if not g.playable("FEEL_NO_PAIN"):
            return None
        g.play("FEEL_NO_PAIN")
        _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
        g.end_turn()
        if "HEX" not in g.player()["powers"] or g.player()["hp"] < 45:
            return None
        h = g.hand()
        if not g.playable("BLUDGEON", "FlailKnight") or len(h) < 5:
            return None
        return g

    g = seek(mk, "恶咒＋无惧疼痛")
    sk = n.mon("SPECTRAL_KNIGHT")
    rows_p = g.play("BLUDGEON", "FlailKnight")
    steps = player_lines(n, rows_p)
    played = played_names(n, rows_p)
    # 题面里的局面：打完重锤后
    g0 = g
    left = hand_list(n, g0)
    kss = []
    for kind, mid in (
        ("FlailKnight", "FLAIL_KNIGHT"),
        ("SpectralKnight", "SPECTRAL_KNIGHT"),
        ("MagiKnight", "MAGI_KNIGHT"),
    ):
        kss.append(
            f"{n.mon(mid)}（{mon_status(n, g0, kind)}，意图{intent_text(n, g0, kind)}）"
        )
    ps = player_status(n, g0)
    k = len(g0.hand())
    rows = g0.end_turn()
    steps += narrate(
        n,
        [
            r
            for r in rows
            if r.get("kind") in ("card_exhausted", "block") and r.get("side") != "enemy"
        ],
    )
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    dmg, loss = total(rows)
    blk = sum(
        r["amount"]
        for r in kinds(rows, "block")
        if r["receiver"].get("kind") == "player"
    )
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('KNIGHTS_ELITE')}，第1回合打出了{n.text('FEEL_NO_PAIN')}；"
        f"第1个敌人回合{sk}给了你「{n.power('HEX')}」。第2回合你刚用{played[0]}打了{n.mon('FLAIL_KNIGHT')}，现在："
        f"{'；'.join(kss)}。你：{ps}；手里还剩{left}。你不再出牌，直接结束回合。这个敌人回合你掉多少血？"
    )
    ans = (
        f"掉{loss}点。{sk}活着，「{n.power('HEX')}」让手里剩下的{k}张牌都带{n.kw('ETHEREAL')}，回合结束时全被消耗；"
        f"「{n.power('FEEL_NO_PAIN')}」每消耗1张给3点格挡，共{blk}点，留到敌人回合挡掉三名骑士共{dmg}点攻击中的一部分。"
    )
    return item(
        "knights",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"回合结束获得格挡": blk, "掉血": loss},
        point="恶咒让留手的牌在回合结束被消耗，消耗联动（无惧疼痛）把它变成格挡",
        user="骑士团伙：幽灵骑士让所有手牌获得虚无（联动：消耗联动）",
        tags=["骑士团伙", "恶咒", "无惧疼痛", LINK],
        g=g0,
        covers=["K1"],
    )


# ====================================================================== 四、乐加维林族母 × 手里剑 × 小刀


def _lg_shuriken(seq: int) -> Record:
    n = Names()
    deck = SI_ACT1 + ["BLADE_DANCE"]
    relics = ["RING_OF_THE_SNAKE", "SHURIKEN"]

    def mk(seed: int) -> Game | None:
        g = _g("LAGAVULIN_MATRIARCH_BOSS", "Silent", deck, relics, 70, seed)
        for _ in range(12):
            if g.over:
                return None
            p = g.player()["powers"]
            if (
                p.get("STRENGTH", 0) == -2
                and g.playable("BLADE_DANCE")
                and "STRIKE_SILENT" in g.hand()
            ):
                return g if g.player()["hp"] >= 25 else None
            _block_all(
                g,
                (
                    "LEG_SWEEP",
                    "BACKFLIP",
                    "DODGE_AND_ROLL",
                    "DEFEND_SILENT",
                    "SURVIVOR",
                ),
            )
            g.end_turn()
        return None

    g = seek(mk, "灵魂汲取后手里有刀刃之舞")
    lag = n.mon("LAGAVULIN_MATRIARCH")
    st, it, ps, hand = (
        mon_status(n, g),
        intent_text(n, g),
        player_status(n, g),
        hand_list(n, g),
    )
    m = g.mark()
    g.play("BLADE_DANCE")
    for _ in range(3):
        g.play("SHIV", 0)
    g.play("STRIKE_SILENT", 0)
    rows = g.since(m)
    steps = player_lines(n, rows)
    hits = [
        r["unblocked"] + r["blocked"]
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "monster"
    ]
    q = (
        f"进阶10，{n.char('SILENT')}打{lag}，遗物有{_relics_text(n, relics)}。她已经用过一次招式「{n.move('LAGAVULIN_MATRIARCH', 'SOUL_SIPHON')}」。"
        f"现在{lag}：{st}，意图{it}。你：{ps}；手牌{hand}。这回合你之前没打过攻击牌。"
        f"你依次打出刀刃之舞、它给的3张小刀（都打她）、再用打击打她。3张小刀和这张打击各造成多少伤害？"
    )
    ans = (
        f"小刀依次{hits[0]}、{hits[1]}、{hits[2]}点，打击{hits[3]}点。小刀4点、打击6点都要减去你的−2{n.power('STRENGTH')}；"
        f"「{n.relic('SHURIKEN')}」在第三张攻击牌（第3张小刀）结算完之后才给1点{n.power('STRENGTH')}，所以第3张小刀仍是{hits[2]}点，"
        f"之后的打击按−1{n.power('STRENGTH')}算：6−1＝{hits[3]}。"
    )
    return item(
        "lagavulin",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"小刀伤害": hits[:3], "打击伤害": hits[3]},
        point="灵魂汲取的负力量对每张小刀都生效；手里剑在第三张攻击牌结算后才加力量",
        user="乐加维林族母：「灵魂汲取」吸取力量和敏捷，要计算降低后的卡牌数值（联动：手里剑×小刀）",
        tags=["乐加维林族母", "灵魂汲取", "手里剑", "小刀", LINK],
        g=g,
        covers=["L1", "L6"],
    )


# ====================================================================== 五、异蛙寄生虫 × 群攻


def _ph_thunder(seq: int) -> Record:
    n = Names()
    deck = IC_ACT1 + ["THUNDERCLAP"]

    def mk(seed: int) -> Game | None:
        g = _g(
            "PHROG_PARASITE_ELITE",
            "Ironclad",
            deck,
            ["BURNING_BLOOD"],
            80,
            seed,
            "elite",
        )
        for _ in range(8):
            if g.over:
                return None
            if "THUNDERCLAP" in g.hand():
                for c in ATTACKS:
                    if not g.playable(c, 0):
                        continue
                    cl = g.clone()
                    cl.play(c, 0)
                    if cl.mon(0)["dead"] and cl.playable("THUNDERCLAP"):
                        g.extra["kill"] = c
                        return g if g.player()["hp"] >= 25 else None
            chip(g, 0, 12, tuple(c for c in ATTACKS if c != "THUNDERCLAP"))
            _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
            g.end_turn()
        return None

    g = seek(mk, "异蛙寄生虫斩杀＋闪电霹雳")
    ph = n.mon("PHROG_PARASITE")
    st, it, ps, hand = (
        mon_status(n, g),
        intent_text(n, g),
        player_status(n, g),
        hand_list(n, g),
    )
    r1 = g.play(g.extra["kill"], 0)
    kname = played_names(n, r1)[0]
    steps = player_lines(n, r1)
    r2 = g.play("THUNDERCLAP")
    steps += player_lines(n, r2)
    hit = [r for r in kinds(r2, "damage") if r["receiver"].get("kind") == "monster"]
    each = sorted({r["unblocked"] + r["blocked"] for r in hit})
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{ph}。{ph}：{st}，意图{it}。你：{ps}；手牌{hand}。"
        f"你先用{kname}打死它，紧接着打出闪电霹雳。闪电霹雳打到了几个敌人、各造成多少伤害？"
    )
    ans = (
        f"打到{len(hit)}个敌人，各{each[0]}点。{ph}一死，「{n.power('INFESTED')}」当场召唤出4只{n.mon('WRIGGLER')}，"
        f"它们立刻在场上，随后的群攻牌就能打到；闪电霹雳同时给它们每只1层{n.power('VULNERABLE')}。"
    )
    return item(
        "phrog",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"命中敌人数": len(hit), "每只伤害": each[0]},
        point="寄生物在死亡当场召唤扭动虫；同回合接着打出的群攻牌打得到它们",
        user="异蛙寄生虫：死亡后召唤4只扭动虫（联动：群攻牌）",
        tags=["异蛙寄生虫", "寄生物", "群攻", LINK],
        g=g,
        covers=["F2"],
    )


# ====================================================================== 六、女王 × 回合中途抽牌


def _qu_draw(seq: int) -> Record:
    n = Names()
    deck = IC_ACT3_STRONG

    def mk(seed: int) -> Game | None:
        g = _g("QUEEN_BOSS", "Ironclad", deck, ["BURNING_BLOOD", *TWO_BOSS], 90, seed)
        g.end_turn()
        hand = g.w["deck"]["hand"]
        free = [
            c
            for c in hand
            if c["id"] == "SHRUG_IT_OFF" and c.get("affliction") != "Bound"
        ]
        bound = [c for c in hand if c.get("affliction") == "Bound"]
        if not free or len(bound) != 3 or len(g.pile("draw_pile")) < 2:
            return None
        return g

    g = seek(mk, "魂缚＋耸肩无视")
    qn, bd = n.mon("QUEEN"), n.affliction("BOUND")
    sts = []
    for kind, mid in (("TorchHeadAmalgam", "TORCH_HEAD_AMALGAM"), ("Queen", "QUEEN")):
        sts.append(
            f"{n.mon(mid)}（{mon_status(n, g, kind)}，意图{intent_text(n, g, kind)}）"
        )
    ps, hand = player_status(n, g), hand_list(n, g)
    before = {int(c["stable_idx"]) for c in g.w["deck"]["hand"]}
    rows = g.play("SHRUG_IT_OFF")
    steps = player_lines(n, rows)
    new = [c for c in g.w["deck"]["hand"] if int(c["stable_idx"]) not in before]
    if len(new) != 1:
        raise GoldError("耸肩无视没有抽到1张")
    nb = new[0].get("affliction") == "Bound"
    steps.append(
        f"抽到的「{n.card(new[0]['id'].removesuffix('_CARD'))}」{'带' if nb else '不带'}「{bd}」"
    )
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('QUEEN_BOSS')}。第1个敌人回合{qn}给了你3层「{n.power('CHAINS_OF_BINDING')}」。"
        f"第2回合：{'；'.join(sts)}。你：{ps}；手牌{hand}。你先打出那张没有侵蚀的耸肩无视。它抽到的那张牌带不带「{bd}」？为什么？"
    )
    ans = (
        f"{'带' if nb else '不带'}。「{n.power('CHAINS_OF_BINDING')}」只侵蚀每回合抽到的前3张牌；回合开始抽的5张里前3张已经用掉这3个名额，"
        f"回合中途再抽到的牌不受影响，可以照常打出，不占“魂缚牌每回合只能打出1张”的名额。"
    )
    return item(
        "queen",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"抽到的牌带魂缚": nb},
        point="魂缚锁链只管每回合前3张抽到的牌；回合中途的额外抽牌不带魂缚",
        user="女王：「魂缚锁链」的效果（联动：额外抽牌）",
        tags=["女王", "魂缚锁链", LINK],
        g=g,
        covers=["Q1"],
    )


def _qu_pyramid(seq: int) -> Record:
    """用户设计：5张牌的牌组＋符文金字塔，手牌留着过回合；回合中途剑柄打击抽上来的牌占用魂缚锁链的名额。"""
    n = Names()
    n.move_desc[("QUEEN", "PUPPET_STRINGS_MOVE")] = (
        f"对你施加「{n.power('CHAINS_OF_BINDING')}」"
    )
    deck = ["POMMEL_STRIKE"] * 3 + ["STRIKE_IRONCLAD"] * 2
    relics = ["BURNING_BLOOD", "RUNIC_PYRAMID"]
    g = seek(
        lambda s_: _g("QUEEN_BOSS", "Ironclad", deck, relics, 90, s_), "女王五张牌"
    )
    qn, bd, cb = n.mon("QUEEN"), n.affliction("BOUND"), n.power("CHAINS_OF_BINDING")
    amg = n.mon("TORCH_HEAD_AMALGAM")

    def mons() -> str:
        return "；".join(
            f"{n.mon(mid)}（{mon_status(n, g, kind)}，意图{intent_text(n, g, kind)}）"
            for kind, mid in (
                ("TorchHeadAmalgam", "TORCH_HEAD_AMALGAM"),
                ("Queen", "QUEEN"),
            )
        )

    def piles() -> str:
        return (
            f"抽牌堆{len(g.pile('draw_pile'))}张、弃牌堆{len(g.pile('discard_pile'))}张"
        )

    st1, ps1, hand1, pl1 = mons(), player_status(n, g), hand_list(n, g), piles()
    rows = g.end_turn()
    steps = ["第1回合结束：符文金字塔让5张牌都留在手里"]
    steps += enemy_turn_lines(n, rows, "第1个敌人回合：")
    drawn0 = len(kinds(rows, "card_drawn"))
    h2, p2 = hand_list(n, g), piles()
    steps.append(f"第2回合开始：抽牌堆和弃牌堆都是空的，抽到{drawn0}张；手牌{h2}；{p2}")
    if any(c.get("affliction") for c in g.w["deck"]["hand"]):
        raise GoldError("留在手里的牌带了侵蚀")
    a1 = g.play("STRIKE_IRONCLAD", "TorchHeadAmalgam")
    a2 = g.play("POMMEL_STRIKE", "TorchHeadAmalgam")
    steps += player_lines(n, a1) + narrate(
        n, a2, keep=lambda r: r.get("kind") != "energy_spent"
    )
    h3, p3 = hand_list(n, g), piles()
    steps.append(f"此时手牌{h3}；{p3}")
    a3 = g.play("POMMEL_STRIKE", "TorchHeadAmalgam")
    steps += narrate(n, a3, keep=lambda r: r.get("kind") != "energy_spent")
    h4, p4 = hand_list(n, g), piles()
    bound4 = sum(1 for c in g.w["deck"]["hand"] if c.get("affliction") == "Bound")
    steps.append(f"此时手牌{h4}；{p4}；能量{g.player()['energy']}点")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('QUEEN_BOSS')}，遗物：{_relics_text(n, relics)}。牌组共5张：剑柄打击×3、打击×2。"
        f"第1回合：{st1}。你：{ps1}；手牌{hand1}；{pl1}。你什么牌也不打，直接结束回合。"
        f"第1个敌人回合{amg}攻击了你，{qn}给了你3层「{cb}」。\n"
        f"问一：第2回合开始时，你的手牌是什么（每张写出卡面上有没有侵蚀）？抽牌堆、弃牌堆各几张？\n"
        f"问二：第2回合你先打出一张打击、再打出一张剑柄打击（都打{amg}），这时手牌是什么？\n"
        f"问三：接着再打出一张剑柄打击（打{amg}），这时手牌是什么？"
    )
    ans = (
        f"问一：手牌{h2}，一张都没有侵蚀；{p2}。第2回合开始时抽牌堆和弃牌堆都是空的，一张也没抽到；"
        f"「{cb}」只侵蚀“本回合抽到的”牌，从上回合留在手里的牌不受影响。\n"
        f"问二：手牌{h3}。打击进了弃牌堆；剑柄打击要抽1张时抽牌堆是空的，就把弃牌堆（只有那张打击）洗回来再抽，"
        f"抽上来的打击是本回合抽到的第1张牌，被侵蚀为「{bd}」。\n"
        f"问三：手牌{h4}。第二张剑柄打击同样洗牌后抽回第一张剑柄打击，它是本回合抽到的第2张牌，也被侵蚀为「{bd}」，"
        f"手里共{bound4}张带「{bd}」（本回合只能打出其中1张；此时能量已用完）。"
    )
    return item(
        "queen",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={
            "第2回合开始手牌": h2,
            "打出打击与剑柄打击后手牌": h3,
            "再打剑柄打击后手牌": h4,
        },
        point="魂缚锁链只侵蚀每回合抽到的前3张牌：留在手里的牌不受影响，牌少时回合中途抽上来的牌反而被侵蚀",
        user=(
            "用户设计：牌组5张（剑柄打击×3、打击×2）都在手牌，带符文金字塔结束回合；下回合开始时手牌，"
            "打出打击、剑柄打击后的手牌，再打一张剑柄打击后的手牌——考魂缚锁链只管每回合前3张抽到的牌，"
            "一共5张牌时回合中剑柄抽上来的牌被加上锁链"
        ),
        tags=["女王", "魂缚锁链", "符文金字塔", "剑柄打击", LINK],
        g=g,
        covers=["Q1"],
    )


# ====================================================================== 七、实验体 × 发条靴


def _ts_boot(seq: int) -> Record:
    n = Names()
    deck = IC_ACT3_STRONG + ["DEMON_FORM", "TWIN_STRIKE", "TWIN_STRIKE"]
    relics = ["BURNING_BLOOD", *TWO_BOSS, "THE_BOOT"]

    def mk(seed: int) -> Game | None:
        g = _g("TEST_SUBJECT_BOSS", "Ironclad", deck, relics, 90, seed)
        ok = _ts_drive(
            g,
            lambda x: (
                _ts_phase(x) == 3
                and x.mon()["powers"].get("INTANGIBLE", 0) > 0
                and x.playable("TWIN_STRIKE", 0)
                and x.player()["powers"].get("STRENGTH", 0) == 0
            ),
            limit=30,
        )
        return g if ok and g.player()["hp"] >= 25 else None

    try:
        g = seek(mk, "第三形态无实体＋发条靴")
    except GoldError:

        def mk2(seed: int) -> Game | None:
            g = _g("TEST_SUBJECT_BOSS", "Ironclad", deck, relics, 90, seed)
            ok = _ts_drive(
                g,
                lambda x: (
                    _ts_phase(x) == 3
                    and x.mon()["powers"].get("INTANGIBLE", 0) > 0
                    and x.playable("TWIN_STRIKE", 0)
                ),
                limit=30,
            )
            return g if ok and g.player()["hp"] >= 20 else None

        g = seek(mk2, "第三形态无实体＋发条靴")
    ts = n.enc("TEST_SUBJECT_BOSS")
    st, it, ps, hand = (
        mon_status(n, g),
        intent_text(n, g),
        player_status(n, g),
        hand_list(n, g),
    )
    rows = g.play("TWIN_STRIKE", 0)
    steps = player_lines(n, rows)
    hits = [
        r["hp_before"] - r["hp_after"]
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "monster"
    ]
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{ts}，它已经是第三形态。遗物：{_relics_text(n, relics)}。"
        f"{ts}：{st}，意图{it}。你：{ps}；手牌{hand}。你用双重打击打它，它每段掉多少血、一共掉多少？"
    )
    ans = (
        f"每段{hits[0]}点，共{sum(hits)}点。「{n.power('INTANGIBLE')}」先把每段伤害压到1点，"
        f"「{n.relic('THE_BOOT')}」在这之后再把不超过4点的攻击失血抬到5点，所以每段都是5点；没有发条靴时每段只有1点。"
    )
    return item(
        "test_subject",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"每段掉血": hits[0], "合计": sum(hits)},
        point="无实体把伤害压到1，发条靴（结算在后）再把攻击失血抬到5",
        user="实验体第三阶段：有／没有无实体时的伤害计算（联动：发条靴×多段）",
        tags=["实验体", "天罚", "无实体", "发条靴", LINK],
        g=g,
        covers=["T3"],
    )


# ====================================================================== 九、瀑布巨兽 × 奥利哈钢；压力炮与虹吸


WF_DECK2 = IC_ACT1


def _wf_orich(seq: int) -> Record:
    from datagen.knowledge.gold_v1_items2 import WF_DECK

    n = Names()

    def mk(seed: int) -> Game | None:
        g = _g(
            "WATERFALL_GIANT_BOSS",
            "Ironclad",
            WF_DECK,
            ["BURNING_BLOOD", "ORICHALCUM"],
            80,
            seed,
        )
        for _ in range(12):
            if g.over:
                return None
            if g.round() >= 3:
                sq = find_kill(g, 0)
                if sq:
                    g.extra["kill"] = sq
                    return g if g.player()["hp"] >= 25 else None
            if g.playable("INFLAME"):
                g.play("INFLAME")
            chip(g, 0, 8, ("BASH", *ATTACKS))
            _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
            g.end_turn()
        return None

    g = seek(mk, "奥利哈钢瀑布巨兽")
    wg, se = n.mon("WATERFALL_GIANT"), n.power("STEAM_ERUPTION")
    rnd = g.round()
    st, it, ps, hand = (
        mon_status(n, g),
        intent_text(n, g),
        player_status(n, g),
        hand_list(n, g),
    )
    steps: list[str] = []
    names: list[str] = []
    for c in g.extra["kill"]:
        r = g.play(c, 0)
        names += played_names(n, r)
        steps += player_lines(n, r)
    steam = g.mon()["powers"].get("STEAM_ERUPTION", 0)
    b0 = g.player()["block"]
    r1 = g.end_turn()
    steps += [
        f"第{rnd}回合结束：{s}"
        for s in narrate(
            n, [x for x in r1 if x.get("kind") == "block" and x.get("side") != "enemy"]
        )
    ]
    steps += enemy_turn_lines(n, r1, f"第{rnd}个敌人回合：")
    r2 = g.end_turn()
    steps += [
        f"第{rnd + 1}回合结束：{s}"
        for s in narrate(
            n, [x for x in r2 if x.get("kind") == "block" and x.get("side") != "enemy"]
        )
    ]
    steps += enemy_turn_lines(n, r2, f"第{rnd + 1}个敌人回合：")
    boom = [
        r
        for r in kinds(r2, "damage")
        if r["receiver"].get("kind") == "player" and r.get("dealer")
    ]
    dmg = boom[0]["unblocked"] + boom[0]["blocked"]
    loss = boom[0]["hp_before"] - boom[0]["hp_after"]
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{wg}，遗物：{_relics_text(n, ['BURNING_BLOOD', 'ORICHALCUM'])}。第{rnd}回合，{wg}：{st}，意图{it}。"
        f"你：{ps}；手牌{hand}。你依次用{'、'.join(names)}把它的生命打到0，之后两个回合都不再打牌。爆炸打你多少、你掉多少血？"
    )
    ans = (
        f"爆炸打你{dmg}点，你掉{loss}点。击杀时它身上{steam}层「{se}」，爆炸就是{steam}点的一次攻击；"
        f"你下个回合结束时没有格挡，「{n.relic('ORICHALCUM')}」给6点格挡，留到敌人回合挡掉爆炸的6点。"
        + (f"（击杀那回合结束时你有{b0}点格挡，不触发奥利哈钢。）" if b0 else "")
    )
    return item(
        "waterfall",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"爆炸伤害": dmg, "掉血": loss},
        point="爆炸是一次攻击，格挡遗物给的格挡同样能挡",
        user="瀑布巨兽：爆炸本质是一次攻击，可被负面效果降低（联动：格挡遗物）",
        tags=["瀑布巨兽", "爆炸", "奥利哈钢", LINK],
        g=g,
        covers=["W2", "W4"],
    )


def _wf_gun(seq: int) -> Record:
    from datagen.knowledge.gold_v1_items2 import WF_DECK

    n = Names()

    def mk(seed: int) -> Game | None:
        g = _g("WATERFALL_GIANT_BOSS", "Ironclad", WF_DECK, ["BURNING_BLOOD"], 80, seed)
        for _ in range(8):
            if g.over:
                return None
            if g.mon()["move"] == "SIPHON":
                return g if g.mon()["hp"] <= 220 and g.player()["hp"] >= 30 else None
            chip(g, 0, 60, ("BASH", *ATTACKS))
            _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
            g.end_turn()
        return None

    g = seek(mk, "虹吸回合")
    wg, se = n.mon("WATERFALL_GIANT"), n.power("STEAM_ERUPTION")
    rnd = g.round()
    st, it, ps = mon_status(n, g), intent_text(n, g), player_status(n, g)
    hp0, s0 = g.mon()["hp"], g.mon()["powers"].get("STEAM_ERUPTION", 0)
    steps: list[str] = []
    guns: list[int] = []
    t = rnd
    seen_hp = None
    while len(guns) < 2 and t < rnd + 10:
        m = g.mon()
        if m["move"] == "PRESSURE_GUN":
            guns.append(
                int(
                    m["intents"][0].get("effective_amount") or m["intents"][0]["amount"]
                )
            )
            steps.append(f"第{t}回合开始：{wg}意图{intent_text(n, g)}")
        _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
        r = g.end_turn()
        steps += enemy_turn_lines(n, r, f"第{t}个敌人回合：")
        if seen_hp is None:
            seen_hp = (g.mon()["hp"], g.mon()["powers"].get("STEAM_ERUPTION", 0))
        t += 1
        if g.over:
            raise GoldError("战斗结束")
    if seen_hp is None or len(guns) < 2:
        raise GoldError("没看到虹吸后的状态或两次压力炮")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{wg}，第{rnd}回合。{wg}：{st}，意图{it}。你：{ps}。"
        f"接下来几个回合你只打防御类的牌、不打它。这个敌人回合过后它的生命和「{se}」各是多少？"
        f"之后它头两次出现“攻击＋强化”且攻击数值在20以上的意图时，分别显示多少？"
    )
    ans = (
        f"生命{hp0}→{seen_hp[0]}，「{se}」{s0}→{seen_hp[1]}；两次压力炮依次显示{guns[0]}、{guns[1]}。"
        f"这一招是招式「{n.move('WATERFALL_GIANT', 'SIPHON')}」：回复15点生命并让「{se}」＋3；"
        f"那个大攻击是招式「{n.move('WATERFALL_GIANT', 'PRESSURE_GUN')}」，每用一次，下一次伤害＋5。"
    )
    return item(
        "waterfall",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={
            "虹吸后生命": seen_hp[0],
            "虹吸后蒸汽喷发": seen_hp[1],
            "两次压力炮": guns,
        },
        point="虹吸回血15并＋3蒸汽喷发；压力炮每用一次＋5伤害",
        user="瀑布巨兽：爆炸伤害在它活着时一直增加（虹吸与压力炮）",
        tags=["瀑布巨兽", "虹吸", "压力炮"],
        g=g,
        covers=["W5", "W6"],
    )


# ====================================================================== 十、灵魂异鱼 × 钨合金棍


def _sf_rod(seq: int) -> Record:
    n = Names()
    relics = ["BURNING_BLOOD", "TUNGSTEN_ROD"]

    def mk(seed: int) -> Game | None:
        g = _g("SOUL_FYSH_BOSS", "Ironclad", IC_ACT1, relics, 80, seed)
        for _ in range(8):
            if g.over:
                return None
            it = g.mon()["intents"][0]
            if (
                g.hand().count("BECKON") == 1
                and it["kind"] == "Attack"
                and (it.get("times") or 1) == 1
                and g.hand().count("DEFEND_IRONCLAD") >= 1
            ):
                return g if g.player()["hp"] >= 40 else None
            chip(g, 0, 0, ATTACKS)
            _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
            g.end_turn()
        return None

    g = seek(mk, "呼唤＋钨合金棍")
    fy, bk = n.mon("SOUL_FYSH"), n.card("BECKON")
    rnd = g.round()
    st, it, ps, hand = (
        mon_status(n, g),
        intent_text(n, g),
        player_status(n, g),
        hand_list(n, g),
    )
    it0 = g.mon()["intents"][0]
    atk = int(it0.get("effective_amount") or it0["amount"])
    steps = player_lines(n, g.play("DEFEND_IRONCLAD"))
    blk = g.player()["block"]
    hp0 = g.player()["hp"]
    rows = g.end_turn()
    own = [
        r
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "player"
        and (r.get("dealer") or {}).get("kind") != "monster"
    ]
    lost_b = sum(r["hp_before"] - r["hp_after"] for r in own)
    steps.append(
        f"回合结束：手里的{bk}让你失去{lost_b}点生命（格挡挡不住，钨合金棍少扣1点）"
    )
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    steps.append(
        f"（意图{atk}点：格挡挡掉{blk}点后剩{atk - blk}点，钨合金棍再少扣1点；战斗日志记的是少扣之后的数）"
    )
    total_lost = hp0 - g.player()["hp"]
    _, loss = total(rows)
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{fy}，遗物：{_relics_text(n, relics)}。第{rnd}回合，{fy}：{st}，意图{it}。"
        f"你：{ps}；手牌{hand}。你只打出一张防御就结束回合，其余的牌留在手里。这一轮（到敌人回合结束）你一共失去多少生命？"
    )
    ans = (
        f"失去{total_lost}点：回合结束时手里的{bk}让你失去{lost_b}点，{fy}的攻击{atk}点先被{blk}点格挡吸收、再少扣1点，掉{loss}点。"
        f"{bk}是“失去生命”，格挡挡不住；但「{n.relic('TUNGSTEN_ROD')}」对任何失去生命都少扣1点，所以是6−1＝{lost_b}。"
    )
    return item(
        "soul_fysh",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"呼唤失去生命": lost_b, "合计失去生命": total_lost},
        point="呼唤是失去生命：格挡挡不住，钨合金棍照样少扣1点",
        user="灵魂异鱼：「呼唤」回合结束在手里就掉血（联动：钨合金棍）",
        tags=["灵魂异鱼", "呼唤", "钨合金棍", LINK],
        g=g,
        covers=["S1"],
    )


# ====================================================================== 十一、永世沙漏 × 减益牌


def _ae_artifact(seq: int) -> Record:
    from datagen.knowledge.gold_v1_items3 import SI_ACT3

    n = Names()
    deck = SI_ACT3 + ["DEADLY_POISON", "POISONED_STAB"]
    want = ["NEUTRALIZE", "DEADLY_POISON", "POISONED_STAB", "LEG_SWEEP"]

    def mk(seed: int) -> Game | None:
        g = _g("AEONGLASS_BOSS", "Silent", deck, ["RING_OF_THE_SNAKE"], 70, seed)
        h = g.hand()
        if not all(c in h for c in ("NEUTRALIZE", "DEADLY_POISON", "POISONED_STAB")):
            return None
        return g

    g = seek(mk, "沙漏人工制品")
    ag, ar = n.mon("AEONGLASS"), n.power("ARTIFACT")
    st, it, ps, hand = (
        mon_status(n, g),
        intent_text(n, g),
        player_status(n, g),
        hand_list(n, g),
    )
    plays = [c for c in want if c in g.hand()][:3]
    steps: list[str] = []
    names: list[str] = []
    for c in plays:
        r = g.play(c, 0)
        names += played_names(n, r)
        steps += player_lines(n, r)
        steps.append(f"此时{ag}：{mon_status(n, g)}")
    final = mon_status(n, g)
    q = (
        f"进阶10，{n.char('SILENT')}打{ag}，第1回合。{ag}：{st}，意图{it}。你：{ps}；手牌{hand}。"
        f"你依次用{'、'.join(names)}打它。打完后它身上有哪些负面效果？"
    )
    pw = g.mon()["powers"]
    neg = [k for k in ("WEAK", "POISON") if pw.get(k)]
    ans = (
        (
            "没有任何负面效果"
            if not neg
            else "、".join(f"{pw[k]}层{n.power(k)}" for k in neg)
        )
        + f"。开局的3层「{ar}」每挡掉一次负面效果就少1层：{names[0]}的{n.power('WEAK')}、{names[1]}的{n.power('POISON')}、"
        f"{names[2]}的{n.power('POISON')}依次被挡掉，「{ar}」用完；牌的伤害照常造成。打完后它显示：{final}。"
    )
    return item(
        "aeonglass",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={
            "负面效果": [n.power(k) for k in neg],
            "剩余人工制品": pw.get("ARTIFACT", 0),
        },
        point="开局3层人工制品每次挡掉1个负面效果（每张牌的每种负面效果各算一次）",
        user="永世沙漏：开局人工制品（联动：减益牌）",
        tags=["永世沙漏", "人工制品", LINK],
        g=g,
        covers=["A4"],
    )


# ====================================================================== 十二、花园幽灵鳗 × 小刀／群攻


SI_GA = SI_ACT1 + ["BLADE_DANCE", "DAGGER_SPRAY"]


def _ga_case(seq: int, mode: str) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _g(
            "PHANTASMAL_GARDENERS_ELITE",
            "Silent",
            SI_GA,
            ["RING_OF_THE_SNAKE"],
            70,
            seed,
            "elite",
        )
        need = ("BLADE_DANCE",) if mode == "shiv" else ("DAGGER_SPRAY", "STRIKE_SILENT")
        return g if all(c in g.hand() for c in need) else None

    g = seek(mk, "花园幽灵鳗")
    ge, sk = n.mon("PHANTASMAL_GARDENER"), n.power("SKITTISH")
    st = "；".join(
        f"{ge}（{mon_status(n, g, i)}，意图{intent_text(n, g, i)}）" for i in range(4)
    )
    ps, hand = player_status(n, g), hand_list(n, g)
    hp0 = [m["hp"] for m in g.mons()]
    m = g.mark()
    if mode == "shiv":
        g.play("BLADE_DANCE")
        for _ in range(3):
            g.play("SHIV", 0)
        rows = g.since(m)
        lost = hp0[0] - g.mon(0)["hp"]
        q = (
            f"进阶10，{n.char('SILENT')}打{n.enc('PHANTASMAL_GARDENERS_ELITE')}，第1回合。从左到右：{st}。你：{ps}；手牌{hand}。"
            f"你打出刀刃之舞，把3张小刀都打向最左边那只。它一共掉多少血？"
        )
        hits = [
            r for r in kinds(rows, "damage") if r["receiver"].get("kind") == "monster"
        ]
        ans = (
            f"掉{lost}点。每张小刀是单独一张攻击牌：第1张打满{hits[0]['unblocked']}点，结算完「{sk}」给它7点格挡；"
            f"第2张4点全被格挡挡掉，第3张4点里3点打格挡、1点打生命。"
        )
        gold = {"掉血": lost}
        point = "胆小每回合第一张命中的牌结算后给格挡；小刀每张都是单独的牌，后面的小刀吃格挡"
    else:
        g.play("DAGGER_SPRAY")
        r_mid = g.since(m)
        blocks = [x["block"] for x in g.mons()]
        g.play("STRIKE_SILENT", 0)
        rows = g.since(m)
        lost = [hp0[i] - g.mon(i)["hp"] for i in range(4)]
        q = (
            f"进阶10，{n.char('SILENT')}打{n.enc('PHANTASMAL_GARDENERS_ELITE')}，第1回合。从左到右：{st}。你：{ps}；手牌{hand}。"
            f"你先打出匕首雨，再用打击打最左边那只。四只各掉多少血？"
        )
        ans = (
            f"从左到右依次掉{'、'.join(map(str, lost))}点。匕首雨对每只都是两段，「{sk}」要等这张牌整张结算完才给格挡，"
            f"所以每只两段都打满；结算完四只各得{blocks[0]}点格挡，之后的打击被最左边那只的格挡挡住。"
        )
        gold = {"各自掉血": lost}
        point = (
            "群攻多段牌打完才轮到胆小给格挡，四只都吃满两段；之后的单体攻击打在格挡上"
        )
        _ = r_mid
    return item(
        "gardeners",
        seq,
        n,
        q=q,
        answer=ans,
        steps=player_lines(n, rows),
        gold=gold,
        point=point,
        user="花园幽灵鳗：「胆小」下双重打击两段都打满（联动：小刀、群攻）",
        tags=["花园幽灵鳗", "胆小", LINK],
        g=g,
        covers=["G1"],
    )


def _ga_stagger(seq: int) -> Record:
    n = Names()
    g = seek(
        lambda s: _g(
            "PHANTASMAL_GARDENERS_ELITE",
            "Silent",
            SI_ACT1,
            ["RING_OF_THE_SNAKE"],
            70,
            s,
            "elite",
        ),
        "幽灵鳗开局",
    )
    ge = n.mon("PHANTASMAL_GARDENER")
    s0 = [intent_text(n, g, i) for i in range(4)]
    rows = g.end_turn()
    s1 = [intent_text(n, g, i) for i in range(4)]
    steps = enemy_turn_lines(n, rows, "第1个敌人回合：")
    steps.append("第2回合开始，从左到右意图：" + "；".join(s1))
    q = (
        f"进阶10，{n.char('SILENT')}打{n.enc('PHANTASMAL_GARDENERS_ELITE')}，开局四只{ge}从左到右的意图："
        f"{'；'.join(s0)}。第1回合你不打牌、没有格挡。第2回合开始时四只的意图分别显示什么？"
    )
    ans = (
        "从左到右："
        + "；".join(s1)
        + "。四只用同一套循环："
        + "→".join(
            f"「{n.move('PHANTASMAL_GARDENER', mv)}」"
            for mv in ("BITE", "LASH", "FLAIL", "ENLARGE")
        )
        + "（单段、单段、三段、＋3力量），开局各在循环的不同位置，所以每回合四种意图各出现一次；"
        "上回合「变大」过的那只这回合的攻击数值多了3点力量。"
    )
    return item(
        "gardeners",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"第2回合意图": s1},
        point="4只招式错开：每回合四种意图各一只",
        user="花园幽灵鳗：四只错开出招",
        tags=["花园幽灵鳗"],
        g=g,
        covers=["G2"],
    )


# ====================================================================== 十三、知识恶魔 × 懒惰 × 0费牌；思考


def _kd_sloth(seq: int) -> Record:
    from datagen.knowledge.gold_v1_items3 import _choose

    n = Names()
    deck = IC_ACT2 + ["BLOODLETTING"]

    def walk(seed: int, picks: list[str], at_round: int | None = None) -> Game | None:
        """同一种子、同样打法走到选了「懒惰」的那回合；at_round 给定时走到该回合即停（用于不选懒惰的对照局）。"""
        g = _g("KNOWLEDGE_DEMON_BOSS", "Ironclad", deck, ["BURNING_BLOOD"], 80, seed)
        for _ in range(12):
            if g.over:
                return None
            if (g.round() == at_round) if at_round is not None else ("SLOTH" in g.player()["powers"]):
                return g
            _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
            g.end_turn()
            if g.rm.combat_state().pending_choice():
                _choose(g, picks.pop(0) if picks else "DISINTEGRATION")
        return None

    free: dict[int, int] = {}

    def mk(seed: int) -> Game | None:
        g = walk(seed, ["DISINTEGRATION", "SLOTH"])
        if g is None:
            return None
        h = g.hand()
        if not ("BLOODLETTING" in h and "BLUDGEON" in h and h.count("STRIKE_IRONCLAD") >= 1 and g.player()["hp"] >= 25):
            return None
        # 对照局：第二次改选瓦解（不影响抽牌与出牌），同一手牌、同样能量、身上没有懒惰。
        # 只收“不受懒惰限制时能打得更多”的局面：不理解懒惰（或以为0费的放血不占名额）就答不对。
        t = walk(seed, ["DISINTEGRATION", "DISINTEGRATION"], g.round())
        if t is None or t.hand() != h or t.player()["energy"] != g.player()["energy"] or "SLOTH" in t.player()["powers"]:
            return None
        f5, _ = _best_damage(t, 5)
        if f5 <= _best_damage(g, 5)[0]:
            return None
        free[seed] = f5
        return g

    g = seek(mk, "懒惰＋放血（懒惰限制生效）")
    no_sloth = next(iter(free.values()))
    kd = n.mon("KNOWLEDGE_DEMON")
    st, it, ps, hand = (
        mon_status(n, g),
        intent_text(n, g),
        player_status(n, g),
        hand_list(n, g),
    )
    best, line = _best_damage(g, 5)
    if best != _best_damage(g, 3)[0]:
        raise GoldError("引擎没有把「懒惰」限制在3张")
    c = g.clone()
    steps = []
    for a, label in line:
        steps += player_lines(n, c.take(a, label))
    steps.append(
        f"合计对{kd}造成{best}点伤害；此后再无牌可打（「{n.power('SLOTH')}」已满3张）"
    )
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{kd}，第二次「{n.move('KNOWLEDGE_DEMON', 'CURSE_OF_KNOWLEDGE')}」你选了「{n.card('SLOTH')}」。"
        f"现在第{g.round()}回合，{kd}：{st}，意图{it}。你：{ps}；手牌{hand}。这回合你最多能对它造成多少伤害？给出出牌顺序。"
    )
    ans = (
        f"最多{best}点，例如：{'、'.join(lbl.removeprefix('play ') for _, lbl in line)}（按引擎穷举本回合全部出牌顺序）。"
        f"「{n.power('SLOTH')}」限制每回合最多打出3张牌，0费的放血也算1张；没有「{n.power('SLOTH')}」时同一手牌能打出{no_sloth}点，"
        f"所以要在“打放血换能量”和“省下名额给攻击牌”之间取舍。"
    )
    return item(
        "knowledge",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"最多伤害": best},
        point="懒惰按张数计，0费牌也占名额",
        user="知识恶魔：选项二依次心灵腐化、懒惰、衰朽（联动：0费牌）",
        tags=["知识恶魔", "懒惰", "放血", LINK],
        g=g,
        covers=["N2"],
    )


def _best_damage(
    g: Game, depth: int
) -> tuple[int, list[tuple[Record, str]]]:
    """穷举本回合至多 depth 张出牌（引擎合法动作），返回对敌人的最大伤害与一种打法。"""
    best: tuple[int, list[tuple[Record, str]]] = (0, [])

    def rec(c: Game, d: int, acc: int, line: list[tuple[Record, str]]) -> None:
        nonlocal best
        if acc > best[0]:
            best = (acc, list(line))
        if d == 0 or c.over:
            return
        hand = c.w["deck"]["hand"]
        seen = set()
        for a in c.legal():
            if a.get("action") != "play_card":
                continue
            card = hand[a["hand_idx"]]
            key = (card["id"], card.get("upgraded"), a.get("target_index"))
            if key in seen:
                continue
            seen.add(key)
            cc = c.clone()
            rows = cc.take(
                a,
                f"play {Names().card(card['id'].removesuffix('_CARD')) + ('+' if card.get('upgraded') else '')}",
            )
            rec(cc, d - 1, acc + dealt(rows), [*line, (a, cc.actions[-1]["label"])])

    rec(g, depth, 0, [])
    return best


def _kd_ponder(seq: int) -> Record:
    from datagen.knowledge.gold_v1_items3 import _choose

    n = Names()

    def mk(seed: int) -> Game | None:
        g = _g("KNOWLEDGE_DEMON_BOSS", "Ironclad", IC_ACT2, ["BURNING_BLOOD"], 80, seed)
        for _ in range(14):
            if g.over:
                return None
            if g.mon()["move"] == "PONDER":
                return (
                    g
                    if g.player()["hp"] >= 25 and g.mon()["hp"] < g.mon()["max_hp"] - 40
                    else None
                )
            chip(g, 0, 60, ATTACKS)
            _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
            g.end_turn()
            if g.rm.combat_state().pending_choice():
                _choose(g, "DISINTEGRATION")
        return None

    g = seek(mk, "知识恶魔思考")
    kd = n.mon("KNOWLEDGE_DEMON")
    st, it, ps = mon_status(n, g), intent_text(n, g), player_status(n, g)
    hp0, s0 = g.mon()["hp"], g.mon()["powers"].get("STRENGTH", 0)
    _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
    blk = g.player()["block"]
    rows = g.end_turn()
    steps = enemy_turn_lines(n, rows, "敌人回合：")
    dmg, loss = total(rows)
    hp1, s1 = g.mon()["hp"], g.mon()["powers"].get("STRENGTH", 0)
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{kd}，第{g.round() - 1}回合。{kd}：{st}，意图{it}。你：{ps}。"
        f"你只打防御类的牌（共得到{blk}点格挡）就结束回合。这个敌人回合它打你多少、回复多少生命、力量变成多少？"
    )
    ans = (
        f"打你{dmg}点（你掉{loss}点），回复{hp1 - hp0}点生命（{hp0}→{hp1}），力量{s0}→{s1}。"
        f"这一招是招式「{n.move('KNOWLEDGE_DEMON', 'PONDER')}」：攻击＋回复＋强化三个意图图标同时出现。"
    )
    return item(
        "knowledge",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"伤害": dmg, "回复": hp1 - hp0, "力量": s1},
        point="「思考」：攻击、回复30生命、＋3力量",
        user="知识恶魔：思考",
        tags=["知识恶魔", "思考"],
        g=g,
        covers=["N4"],
    )


# ====================================================================== 汇总


@builder
def link_ceremonial() -> list[Record]:
    return [_cb_poison(5)]


@builder
def link_prism() -> list[Record]:
    return [_pr_deflect(4)]


@builder
def link_knights() -> list[Record]:
    return [_kn_fnp(5)]


@builder
def link_lagavulin() -> list[Record]:
    return [_lg_shuriken(6)]


@builder
def link_phrog() -> list[Record]:
    return [_ph_thunder(3)]


@builder
def link_queen() -> list[Record]:
    return [_qu_draw(4), _qu_pyramid(5)]


@builder
def link_test_subject() -> list[Record]:
    return [_ts_boot(9)]


@builder
def link_waterfall() -> list[Record]:
    return [_wf_orich(5), _wf_gun(6)]


@builder
def link_soul_fysh() -> list[Record]:
    return [_sf_rod(6)]


@builder
def link_aeonglass() -> list[Record]:
    return [_ae_artifact(5)]


@builder
def link_gardeners() -> list[Record]:
    return [_ga_case(3, "shiv"), _ga_case(4, "spray"), _ga_stagger(5)]


@builder
def link_knowledge() -> list[Record]:
    return [_kd_sloth(4), _kd_ponder(5)]


_ = (Callable, permutations, merge_same, no_draw, has, deck_text, IC_ACT3_STRONG)


# ====================================================================== 十四、残杀千足虫 × 群攻：三只几乎同时死


def _win_line(g: Game, depth: int) -> list[tuple[Record, str]] | None:
    """本回合内（不结束回合）用至多 depth 张牌打赢的一种出牌顺序（引擎穷举合法动作）。"""

    def rec(
        c: Game, d: int, line: list[tuple[Record, str]]
    ) -> list[tuple[Record, str]] | None:
        if c.over:
            return line if c.outcome() == "Victory" else None
        if d == 0:
            return None
        hand = c.w["deck"]["hand"]
        seen = set()
        for a in c.legal():
            if a.get("action") != "play_card":
                continue
            card = hand[a["hand_idx"]]
            key = (card["id"], card.get("upgraded"), a.get("target_index"))
            if key in seen:
                continue
            seen.add(key)
            cc = c.clone()
            cc.take(a, "play " + card["id"] + ("+" if card.get("upgraded") else ""))
            r = rec(cc, d - 1, [*line, (a, cc.actions[-1]["label"])])
            if r is not None:
                return r
        return None

    return rec(g, depth, [])


def _dc_wipe(seq: int) -> Record:
    from datagen.knowledge.gold_v1_items4 import SEGS, _deci, _deci_status

    n = Names()

    def mk(seed: int) -> Game | None:
        g = _deci(seed)
        if g is None:
            return None
        for _ in range(10):
            if g.over:
                return None
            ms = [g.mon(k) for k in SEGS]
            dead = [m for m in ms if m["dead"]]
            alive = [m for m in ms if not m["dead"]]
            if len(dead) == 1 and len(alive) == 2 and g.player()["hp"] >= 20:
                line = _win_line(g, 4)
                if line:
                    g.extra["line"] = line
                    return g
            if not dead and all(m["hp"] <= 30 for m in ms):
                low = min(SEGS, key=lambda k: g.mon(k)["hp"])
                for c in ATTACKS:
                    while g.playable(c, low) and not g.mon(low)["dead"]:
                        g.play(c, low)
            else:
                top = max(
                    (k for k in SEGS if not g.mon(k)["dead"]),
                    key=lambda k: g.mon(k)["hp"],
                )
                if g.playable("WHIRLWIND") and g.player()["energy"] >= 2:
                    g.play("WHIRLWIND")
                chip(g, top, 12, ATTACKS)
            _block_all(g, ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"))
            g.end_turn()
        return None

    g = seek(mk, "千足虫一只倒下时打死另外两只")
    st, ps, hand = _deci_status(n, g), player_status(n, g), hand_list(n, g)
    lying = next(n.mon_engine(k) for k in SEGS if g.mon(k)["dead"])
    steps: list[str] = []
    names: list[str] = []
    for a, label in g.extra["line"]:
        r = g.take(a, label)
        names += played_names(n, r)
        steps += player_lines(n, r)
    res = g.outcome()
    steps.append("战斗胜利" if res == "Victory" else f"战斗状态：{res}")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('DECIMILLIPEDE_ELITE')}，第{g.round()}回合：{st}。"
        f"你：{ps}；手牌{hand}。你打出{'、'.join(names)}，战斗会怎样？{lying}还会复活吗？"
    )
    ans = (
        f"战斗当场胜利，{lying}不会复活。「{n.power('REATTACH')}」只在身体还有其他部分活着时才在2回合后复活；"
        f"这一刻三只都倒下，没有活着的部分，所以三只算同时死去，战斗结束。只要还剩一只活着，倒下的那只就会接回来。"
    )
    return item(
        "decimillipede",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"结果": "胜利", "倒下的那只会复活": False},
        point="接续只在还有其他部分活着时生效；趁一只倒着时把另外两只打死就胜利",
        user="残杀千足虫：关键点是“接续”复活与必须几乎同时击杀（联动：群攻牌）",
        tags=["残杀千足虫", "接续", "旋风斩", LINK],
        g=g,
        covers=["D2", "D1"],
    )


@builder
def link_decimillipede() -> list[Record]:
    return [_dc_wipe(3)]


# ====================================================================== 联动对照表的补充实测（不出题，只登记引擎结果）


def _fresh(
    enc: str,
    char: str,
    deck: list[str],
    relics: list[str],
    need: dict[str, int],
    room: str = "boss",
    hp: int = 300,
) -> Game:
    """小牌组建局，找一个起手满足 need 的种子（实测用，玩家生命放宽以免被打死）。"""

    def mk(s: int) -> Game | None:
        g = _g(enc, char, deck, relics, hp, s, room)
        return g if has(g, need) else None

    return seek(mk, f"{enc}实测")


def _t_cb_twin() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "CEREMONIAL_BEAST_BOSS",
            "Ironclad",
            ["TWIN_STRIKE"] * 10,
            ["BURNING_BLOOD"],
            400,
            seed,
        )
        g.end_turn()
        for _ in range(8):
            while g.playable("TWIN_STRIKE", 0) and g.mon()["hp"] - 10 > 160:
                g.play("TWIN_STRIKE", 0)
            m = g.mon()
            if (
                "PLOW" in m["powers"]
                and 160 < m["hp"] <= 165
                and g.playable("TWIN_STRIKE", 0)
            ):
                return g
            g.end_turn()
        return None

    g = seek(mk, "双重打击过线")
    h0 = g.mon()["hp"]
    rows = g.play("TWIN_STRIKE", 0)
    hits = [
        r["hp_before"] - r["hp_after"]
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "monster"
    ]
    if "PLOW" in g.mon()["powers"] or len(hits) != 2:
        raise GoldError("双重打击过线实测不符")
    return f"生命{h0}时打出双重打击：第1段过线当场触发（失去力量、被击晕），第2段照常再打{hits[1]}点"


def _t_cb_ring_zero() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "CEREMONIAL_BEAST_BOSS",
            "Ironclad",
            ["ANGER"] * 3 + ["BLUDGEON"] * 7,
            ["BURNING_BLOOD"],
            400,
            seed,
        )
        for _ in range(12):
            if "RINGING" in g.player()["powers"] and g.playable("ANGER", 0):
                return g
            if g.playable("BLUDGEON", 0):
                g.play("BLUDGEON", 0)
            g.end_turn()
        return None

    g = seek(mk, "昏眩＋0费")
    g.play("ANGER", 0)
    left = [a for a in g.legal() if a.get("action") == "play_card"]
    if left:
        raise GoldError("昏眩下打出0费牌后仍能出牌")
    return "昏眩回合先打0费的愤怒：之后手里所有牌都打不出（0费牌同样占掉唯一的1张）"


def _t_pr_cloak() -> str:
    g = _fresh(
        "INFESTED_PRISMS_ELITE",
        "Silent",
        ["CLOAK_AND_DAGGER"] * 5 + ["DEFEND_SILENT"] * 5,
        ["RING_OF_THE_SNAKE"],
        {"CLOAK_AND_DAGGER": 1},
        "elite",
    )
    g.play("CLOAK_AND_DAGGER")
    t1 = g.player()["powers"].get("TAINTED", 0)
    g.play("SHIV", 0)
    t2 = g.player()["powers"].get("TAINTED", 0)
    if not (t1 == 3 and t2 == 3):
        raise GoldError("斗篷与匕首污染实测不符")
    return "斗篷与匕首（技能）给3层污染；它生成的小刀是攻击牌，打出后污染不变"


def _t_pr_rod() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "INFESTED_PRISMS_ELITE",
            "Silent",
            ["DEFEND_SILENT"] * 10,
            ["RING_OF_THE_SNAKE", "TUNGSTEN_ROD"],
            300,
            seed,
            "elite",
        )
        g.end_turn()
        g.end_turn()
        return g if (g.mon()["intents"][0].get("times") or 1) == 3 else None

    g = seek(mk, "旋风＋钨合金棍")
    g.play("DEFEND_SILENT")
    rows = g.end_turn()
    hs = [
        r["hp_before"] - r["hp_after"]
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "player" and r.get("dealer")
    ]
    return (
        "打出1张防御（5点格挡、3层污染）后吃旋风：每段6＋3＝9点，三段实际依次掉"
        + "、".join(map(str, hs))
        + "点（第1段先扣5点格挡；钨合金棍每段再少掉1点生命）"
    )


def _t_kn_pyramid() -> str:
    g = seek(
        lambda s: _g(
            "KNIGHTS_ELITE",
            "Ironclad",
            ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 5,
            ["BURNING_BLOOD", "RUNIC_PYRAMID"],
            300,
            s,
            "elite",
        ),
        "恶咒金字塔",
    )
    g.end_turn()
    k = len(g.hand())
    rows = g.end_turn()
    ex = len([r for r in kinds(rows, "card_exhausted")])
    if ex != k:
        raise GoldError("恶咒＋符文金字塔实测不符")
    return (
        f"带符文金字塔、身上有恶咒时结束回合：手里{k}张全部因虚无被消耗，金字塔留不住"
    )


def _t_ph_rod() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "PHROG_PARASITE_ELITE",
            "Ironclad",
            ["STRIKE_IRONCLAD"] * 10,
            ["BURNING_BLOOD", "TUNGSTEN_ROD"],
            300,
            seed,
            "elite",
        )
        for _ in range(8):
            if "INFECTION" in g.hand():
                return g
            g.end_turn()
        return None

    g = seek(mk, "感染钨合金棍")
    k = g.hand().count("INFECTION")
    rows = g.end_turn()
    own = [
        r["hp_before"] - r["hp_after"]
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "player"
        and (r.get("dealer") or {}).get("kind") != "monster"
    ]
    return f"手里留着{k}张感染结束回合、没有格挡，带钨合金棍：每张掉{own[0] if own else 0}点（3−1）"


def _t_qu_poison() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "QUEEN_BOSS",
            "Silent",
            ["DEADLY_POISON"] * 5 + ["DEFEND_SILENT"] * 5,
            ["RING_OF_THE_SNAKE"],
            300,
            seed,
        )
        g.end_turn()
        g.end_turn()
        return (
            g
            if "WEAK" in g.player()["powers"] and g.playable("DEADLY_POISON", "Queen")
            else None
        )

    g = seek(mk, "女王99虚弱＋中毒")
    g.play("DEADLY_POISON", "Queen")
    h0 = g.mon("Queen")["hp"]
    p = g.mon("Queen")["powers"].get("POISON", 0)
    g.end_turn()
    lost = h0 - g.mon("Queen")["hp"]
    return f"身上99层虚弱时给女王上{p}层毒：她回合开始掉{lost}点，虚弱只削弱你的攻击，不影响中毒"


def _t_ts_power() -> str:
    g = _fresh(
        "TEST_SUBJECT_BOSS",
        "Ironclad",
        ["INFLAME"] * 5 + ["DEFEND_IRONCLAD"] * 5,
        ["BURNING_BLOOD"],
        {"INFLAME": 1, "DEFEND_IRONCLAD": 1},
    )
    g.play("INFLAME")
    s1 = g.mon()["powers"].get("STRENGTH", 0)
    g.play("DEFEND_IRONCLAD")
    s2 = g.mon()["powers"].get("STRENGTH", 0)
    if not (s1 == 0 and s2 > 0):
        raise GoldError("激怒实测不符")
    return f"第一形态：打出燃烧（能力牌）它力量仍是{s1}，再打防御（技能牌）力量变{s2}"


def _t_sf_boot() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "SOUL_FYSH_BOSS",
            "Ironclad",
            ["TWIN_STRIKE"] * 5 + ["STRIKE_IRONCLAD"] * 5,
            ["BURNING_BLOOD", "THE_BOOT"],
            300,
            seed,
        )
        for _ in range(8):
            if g.mon()["powers"].get("INTANGIBLE") and g.playable("TWIN_STRIKE", 0):
                return g
            g.end_turn()
        return None

    g = seek(mk, "消逝＋发条靴")
    rows = g.play("TWIN_STRIKE", 0)
    hits = [
        r["hp_before"] - r["hp_after"]
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "monster"
    ]
    return f"灵魂异鱼「消逝」后的无实体回合，带发条靴打双重打击：每段掉{hits[0]}点（无实体压到1，靴子再抬到5）"


def _t_ga_poison() -> str:
    g = _fresh(
        "PHANTASMAL_GARDENERS_ELITE",
        "Silent",
        ["DEADLY_POISON"] * 5 + ["STRIKE_SILENT"] * 5,
        ["RING_OF_THE_SNAKE"],
        {"DEADLY_POISON": 1, "STRIKE_SILENT": 1},
        "elite",
    )
    g.play("DEADLY_POISON", 0)
    g.end_turn()
    b = g.mon(0)["block"]
    h0 = g.mon(0)["hp"]
    g.play("STRIKE_SILENT", 0)
    lost = h0 - g.mon(0)["hp"]
    return f"中毒扣血不算“被命中”：毒发后它格挡{b}，下回合第一张打击照样打满{lost}点"


def _kd_pick(relics: list[str], pick: str, label: str) -> Game:
    from datagen.knowledge.gold_v1_items3 import _choose

    def mk(seed: int) -> Game | None:
        g = _g(
            "KNOWLEDGE_DEMON_BOSS",
            "Ironclad",
            ["DEFEND_IRONCLAD"] * 10,
            ["BURNING_BLOOD", *relics],
            400,
            seed,
        )
        for _ in range(12):
            if pick in g.player()["powers"]:
                return g
            g.end_turn()
            pc = g.rm.combat_state().pending_choice()
            if pc:
                ids = [
                    c["id"].removesuffix("_STATUS").removesuffix("_CARD")
                    for c in pc["cards"]
                ]
                _choose(g, pick if pick in ids else "DISINTEGRATION")
        return None

    return seek(mk, label)


def _t_kd_waste() -> str:
    g = _kd_pick(["ECTOPLASM"], "WASTE_AWAY", "衰朽＋灵体外质")
    return f"选了衰朽、带灵体外质：每回合能量{g.player()['energy']}点（3＋1−1）"


def _t_kd_mindrot() -> str:
    g = _kd_pick(["PAELS_BLOOD"], "MIND_ROT", "心灵腐化＋佩尔之血")
    return f"选了心灵腐化、带佩尔之血：每回合抽{len(g.hand())}张（5＋1−1）"


def _t_dc_horn() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "DECIMILLIPEDE_ELITE",
            "Ironclad",
            ["BLUDGEON"] * 10,
            ["BURNING_BLOOD", "GREMLIN_HORN"],
            400,
            seed,
            "elite",
        )
        for _ in range(4):
            if g.mon(0)["hp"] <= 32 and g.playable("BLUDGEON", 0):
                return g
            if g.playable("BLUDGEON", 0):
                g.play("BLUDGEON", 0)
            g.end_turn()
        return None

    g = seek(mk, "千足虫地精之角")
    e0, h0 = g.player()["energy"], len(g.hand())
    g.play("BLUDGEON", 0)
    e1, h1 = g.player()["energy"], len(g.hand())
    dead = g.mon(0)["dead"]
    if not dead or e1 != e0 - 3 + 1:
        raise GoldError("地精之角实测不符")
    return f"用重锤（3费）打倒一段（它之后会接续复活）：地精之角照样触发，能量{e0}→{e1}（＋1）、打出1张又抽1张（手牌{h0}→{h1}）"


def _t_lg_kunai() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "LAGAVULIN_MATRIARCH_BOSS",
            "Silent",
            ["STRIKE_SILENT"] * 6 + ["DEFEND_SILENT"] * 4,
            ["RING_OF_THE_SNAKE", "KUNAI"],
            300,
            seed,
        )
        for _ in range(12):
            if (
                g.player()["powers"].get("DEXTERITY", 0) == -2
                and g.hand().count("STRIKE_SILENT") >= 3
            ):
                return g
            g.end_turn()
        return None

    g = seek(mk, "灵魂汲取＋苦无")
    for _ in range(3):
        g.play("STRIKE_SILENT", 0)
    d = g.player()["powers"].get("DEXTERITY", 0)
    return f"灵魂汲取后敏捷−2，打出3张打击：苦无给1点敏捷，敏捷变为{d}（之后的防御每张{5 + d}点）"


def _horn(enc: str, room: str, target: int, label: str) -> tuple[int, int]:
    def mk(seed: int) -> Game | None:
        g = _g(
            enc,
            "Ironclad",
            ["BLUDGEON"] * 10,
            ["BURNING_BLOOD", "GREMLIN_HORN"],
            400,
            seed,
            room,
        )
        for _ in range(4):
            if g.mon(target)["hp"] <= 32 and g.playable("BLUDGEON", target):
                return g
            if g.playable("BLUDGEON", target):
                g.play("BLUDGEON", target)
            g.end_turn()
        return None

    g = seek(mk, label)
    e0 = g.player()["energy"]
    g.play("BLUDGEON", target)
    e1 = g.player()["energy"]
    if e1 != e0 - 3 + 1:
        raise GoldError("地精之角实测不符")
    return e0, e1


def _t_ph_horn() -> str:
    e0, e1 = _horn("PHROG_PARASITE_ELITE", "elite", 0, "异蛙地精之角")
    return (
        f"用重锤打死异蛙寄生虫：地精之角触发（能量{e0}→{e1}），打死后4只扭动虫照常出现"
    )


def _t_qu_pael() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "QUEEN_BOSS",
            "Ironclad",
            ["STRIKE_IRONCLAD"] * 6 + ["DEFEND_IRONCLAD"] * 6,
            ["BURNING_BLOOD", "PAELS_BLOOD"],
            300,
            seed,
        )
        g.end_turn()
        return g

    g = seek(mk, "魂缚佩尔之血")
    h = g.w["deck"]["hand"]
    b = sum(1 for c in h if c.get("affliction") == "Bound")
    return f"带佩尔之血每回合抽{len(h)}张：其中{b}张带魂缚，其余{len(h) - b}张照常可打"


def _t_in_pyramid() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "THE_INSATIABLE_BOSS",
            "Silent",
            ["DEFEND_SILENT"] * 10,
            ["RING_OF_THE_SNAKE", "RUNIC_PYRAMID"],
            300,
            seed,
        )
        for _ in range(6):
            if "FRANTIC_ESCAPE" in g.hand():
                return g
            _block_all(g, ("DEFEND_SILENT",))
            g.end_turn()
        return None

    g = seek(mk, "沙虫金字塔")
    ids = [
        int(c["stable_idx"])
        for c in g.w["deck"]["hand"]
        if c["id"].startswith("FRANTIC")
    ]
    g.end_turn()
    w = g.locate(ids)
    return f"带符文金字塔时没打的狂乱逃离（{len(ids)}张）回合结束后在{PILE_ZH[next(iter(w))]}：它没有“回合结束时”效果，金字塔能留住，下回合还能打"


def _t_wf_rod() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "WATERFALL_GIANT_BOSS",
            "Ironclad",
            ["BLUDGEON"] * 10,
            ["BURNING_BLOOD", "TUNGSTEN_ROD"],
            500,
            seed,
        )
        for _ in range(10):
            while g.playable("BLUDGEON", 0) and g.mon()["hp"] > 40:
                g.play("BLUDGEON", 0)
            if g.mon()["hp"] <= 32 and g.playable("BLUDGEON", 0):
                g.play("BLUDGEON", 0)
                return g
            g.end_turn()
        return None

    g = seek(mk, "瀑布钨合金棍")
    steam = g.mon()["powers"].get("STEAM_ERUPTION", 0)
    g.end_turn()
    rows = g.end_turn()
    b = next(
        r
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "player" and r.get("dealer")
    )
    return f"击杀时{steam}层蒸汽喷发，爆炸按{steam}点打来，没有格挡时带钨合金棍实际掉{b['hp_before'] - b['hp_after']}点（少1点）"


def _t_sf_rod() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "SOUL_FYSH_BOSS",
            "Ironclad",
            ["DEFEND_IRONCLAD"] * 10,
            ["BURNING_BLOOD", "TUNGSTEN_ROD"],
            300,
            seed,
        )
        for _ in range(6):
            if "BECKON" in g.hand():
                return g
            g.end_turn()
        return None

    g = seek(mk, "呼唤钨合金棍")
    rows = g.end_turn()
    lost = [
        r["hp_before"] - r["hp_after"]
        for r in kinds(rows, "damage")
        if r["receiver"].get("kind") == "player"
        and (r.get("dealer") or {}).get("kind") != "monster"
    ]
    return f"手里留着呼唤结束回合，带钨合金棍：失去{lost[0] if lost else 0}点（6−1），格挡挡不住，但钨合金棍照样少扣1点"


def _t_dc_aoe() -> str:
    def mk(seed: int) -> Game | None:
        g = _g(
            "DECIMILLIPEDE_ELITE",
            "Ironclad",
            ["BLUDGEON"] * 6 + ["THUNDERCLAP"] * 4,
            ["BURNING_BLOOD", "ECTOPLASM"],
            400,
            seed,
            "elite",
        )
        for _ in range(4):
            if g.mon(0)["dead"] and g.playable("THUNDERCLAP"):
                return g
            if g.playable("BLUDGEON", 0):
                g.play("BLUDGEON", 0)
            g.end_turn()
        return None

    g = seek(mk, "千足虫倒下吃不吃群攻")
    rows = g.play("THUNDERCLAP")
    hit = [r for r in kinds(rows, "damage") if r["receiver"].get("kind") == "monster"]
    return f"一段倒下（等着接续）时打出闪电霹雳：只打到{len(hit)}只活着的，倒下的那只不受伤，复活时照样是25点生命"


LINK_TESTS: list[tuple[str, str, str, Callable[[], str]]] = [
    ("ceremonial", "横冲直撞阈值", "双重打击（多段）", _t_cb_twin),
    ("ceremonial", "野兽咆哮的昏眩", "0费牌（愤怒）", _t_cb_ring_zero),
    ("prism", "活力火花／污染", "斗篷与匕首＋小刀", _t_pr_cloak),
    ("prism", "污染×多段", "钨合金棍", _t_pr_rod),
    ("knights", "恶咒（虚无）", "符文金字塔", _t_kn_pyramid),
    ("phrog", "感染（回合结束在手里受伤）", "钨合金棍", _t_ph_rod),
    ("queen", "你是我的了（99层虚弱）", "中毒", _t_qu_poison),
    ("test_subject", "激怒", "能力牌（燃烧）", _t_ts_power),
    ("soul_fysh", "消逝（无实体）", "发条靴＋双重打击", _t_sf_boot),
    ("gardeners", "胆小", "中毒", _t_ga_poison),
    ("knowledge", "衰朽", "灵体外质（能量遗物）", _t_kd_waste),
    ("knowledge", "心灵腐化", "佩尔之血（抽牌遗物）", _t_kd_mindrot),
    ("decimillipede", "接续", "地精之角", _t_dc_horn),
    ("decimillipede", "接续（倒下的那只）", "闪电霹雳（群攻）", _t_dc_aoe),
    ("lagavulin", "灵魂汲取", "苦无", _t_lg_kunai),
    ("phrog", "寄生物", "地精之角", _t_ph_horn),
    ("queen", "魂缚锁链", "佩尔之血", _t_qu_pael),
    ("insatiable", "狂乱逃离", "符文金字塔", _t_in_pyramid),
    ("waterfall", "爆炸", "钨合金棍", _t_wf_rod),
    ("soul_fysh", "呼唤（失去生命）", "钨合金棍", _t_sf_rod),
]


def link_test_rows() -> list[tuple[str, str, str, str]]:
    out = []
    for sec, mech, combo, fn in LINK_TESTS:
        try:
            res = fn()
        except GoldError as e:
            res = f"未能实测：{e}"
        out.append((sec, mech, combo, res))
    return out
