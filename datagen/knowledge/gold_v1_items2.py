"""真标准题 gold v1（进阶10）第二部分：无厌沙虫、瀑布巨兽、灵魂异鱼、永世沙漏、花园幽灵鳗、知识恶魔、残杀千足虫。"""

from __future__ import annotations

from typing import Any

from datagen.knowledge.gold_v1_core import (
    ASC,
    Record,
    advance,
    builder,
    dealt,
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
    total,
)
from datagen.knowledge.gold_v1_engine import Game, GoldError, kinds
from datagen.knowledge.gold_v1_items import (
    ATTACKS,
    BOSS_ENERGY,
    IC_ACT1,
    IC_ACT2,
    TWO_BOSS,
    chip,
    find_kill,
)
from datagen.knowledge.gold_v1_names import PILE_ZH, Names

SI_ACT2 = (
    ["STRIKE_SILENT"] * 4
    + ["DEFEND_SILENT"] * 4
    + [
        "NEUTRALIZE",
        "SURVIVOR",
        "DEADLY_POISON+",
        "DEADLY_POISON+",
        "DEADLY_POISON",
        "BOUNCING_FLASK",
        "NOXIOUS_FUMES",
        "BACKFLIP",
        "LEG_SWEEP",
        "POISONED_STAB",
    ]
)


def _guard_silent(g: Game) -> None:
    for c in ("LEG_SWEEP", "BACKFLIP", "DEFEND_SILENT"):
        while g.playable(c, 0) or g.playable(c):
            g.play(c, 0 if c == "LEG_SWEEP" else None)


# ====================================================================== 八、无厌沙虫

IN_USER = "无厌沙虫：塞狂乱逃离、沙坑倒计时；计数变成0时直接强制杀死玩家；中毒始终先于沙坑结算（与上毒早晚无关），所以毒伤够时沙虫先死"


# 第二幕常见的毒流静默猎手：初始牌删掉两张打击、一张防御，拿了几张毒牌，升级3张。
SI_POISON = (
    ["STRIKE_SILENT"] * 3
    + ["DEFEND_SILENT"] * 4
    + [
        "NEUTRALIZE",
        "SURVIVOR",
        "DEADLY_POISON+",
        "DEADLY_POISON",
        "BOUNCING_FLASK+",
        "BOUNCING_FLASK",
        "NOXIOUS_FUMES+",
        "POISONED_STAB",
        "LEG_SWEEP",
        "BACKFLIP",
        "FOOTWORK",
    ]
)


def _worm(seed: int, deck: list[str] | None = None) -> Game:
    return Game(
        "THE_INSATIABLE_BOSS",
        character="Silent",
        deck=deck or SI_ACT2,
        relics=["RING_OF_THE_SNAKE", *BOSS_ENERGY],
        hp=70,
        asc=ASC,
        seed=seed,
    )


def _sand(g: Game) -> int:
    return int(g.mon()["powers"].get("SANDPIT", 0))


def _in_countdown(seq: int) -> Record:
    n = Names()
    g = seek(lambda s: _worm(s), "沙虫")
    worm, sp, fe = n.mon("THE_INSATIABLE"), n.power("SANDPIT"), n.card("FRANTIC_ESCAPE")
    status, intent = mon_status(n, g), intent_text(n, g)
    steps: list[str] = []
    first = g.end_turn()
    gen = kinds(first, "card_generated")
    piles: dict[str, int] = {}
    for r in gen:
        piles[PILE_ZH[r["pile"]]] = piles.get(PILE_ZH[r["pile"]], 0) + 1
    steps += enemy_turn_lines(n, first, "第1个敌人回合：")
    rnd = 1
    hp_end = 0
    for _ in range(8):
        rnd = g.round()
        s0 = _sand(g)
        hp0 = g.player()["hp"]
        rows = g.end_turn()
        if g.over:
            if kinds(rows, "monster_move"):
                raise GoldError("沙虫在玩家死前行动了")
            hp_end = hp0
            steps.append(
                f"第{rnd}个敌人回合开始：「{sp}」从{s0}减到0，你直接死亡（当时你还有{hp0}点生命），战斗失败"
            )
            break
        steps.append(
            f"第{rnd}个敌人回合：「{sp}」{s0}→{_sand(g)}；"
            + "；".join(enemy_turn_lines(n, rows))
        )
    if g.outcome() != "Defeat":
        raise GoldError("沙坑没有杀死玩家")
    q = (
        f"进阶10，{n.char('SILENT')}打{worm}，你有{g.params['hp']}点生命。开战时{worm}：{status}，意图{intent}。"
        f"从第1回合起你每回合都什么牌也不打、直接结束回合。第1个敌人回合它往你牌堆里塞了几张{fe}、分别塞在哪？"
        f"你会在第几个敌人回合死去？那时你身上还有多少生命？"
    )
    ans = (
        f"塞了{len(gen)}张："
        + "、".join(f"{k}{v}张" for k, v in piles.items())
        + f"。你在第{rnd}个敌人回合开始时死亡，当时还有{hp_end}点生命：「{sp}」在之后每个敌人回合开始时减1，减到0时直接杀死你，与生命和格挡无关；"
        f"之前三个敌人回合它依次出两段攻击、单段大攻击和强化，你不出牌也没有格挡，共掉{g.params['hp'] - hp_end}点。"
    )
    # 不出牌时局面与抽牌无关：换种子结论相同
    for sd in (1101, 1202, 1303):
        gg = _worm(sd)
        hp_x, r_x = -1, -1
        while not gg.over:
            hp_x = gg.player()["hp"]
            r_x = gg.round()
            gg.end_turn()
        if (r_x, hp_x) != (rnd, hp_end):
            raise GoldError("不出牌时换种子结论不同")
    return item(
        "insatiable",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={
            "塞入张数": len(gen),
            "塞入位置": piles,
            "死亡的敌人回合": rnd,
            "死时生命": hp_end,
        },
        point=f"「{sp}」归零是强制死亡，不看生命和格挡",
        user=IN_USER,
        tags=["无厌沙虫", "沙坑"],
        g=g,
        covers=["I1", "I2"],
    )


def _in_escape(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _worm(seed)
        g.end_turn()
        return g if g.hand().count("FRANTIC_ESCAPE") == 1 else None

    g = seek(mk, "狂乱逃离")
    worm, sp, fe = n.mon("THE_INSATIABLE"), n.power("SANDPIT"), n.card("FRANTIC_ESCAPE")
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    s0 = _sand(g)
    fe_id = next(
        int(c["stable_idx"])
        for c in g.w["deck"]["hand"]
        if c["id"].startswith("FRANTIC")
    )
    rows = g.play("FRANTIC_ESCAPE")
    steps = player_lines(n, rows)
    s1 = _sand(g)
    w = g.w["deck"]
    pile = next(
        p
        for p in ("discard_pile", "hand", "draw_pile", "exhaust_pile")
        if any(int(c["stable_idx"]) == fe_id for c in w[p])
    )
    card = next(c for c in w[pile] if int(c["stable_idx"]) == fe_id)
    cost = int(card.get("cost_override", card["base_cost"]))
    steps.append(
        f"{worm}的「{sp}」{s0}→{s1}；这张{fe}进入{PILE_ZH[pile]}，耗能变为{cost}"
    )
    g.end_turn()
    s2 = _sand(g)
    steps.append(f"敌人回合过后，回到你的第3回合：「{sp}」{s1}→{s2}")
    q = (
        f"进阶10，{n.char('SILENT')}打{worm}，第2回合。{worm}：{status}，意图{intent}。你：{pstat}；手牌{hand}。"
        f"你打出这张{fe}。打完后「{sp}」是几层？这张{fe}去了哪里、耗能变成多少？到你第3回合时「{sp}」又是几层？"
    )
    ans = (
        f"打完后{s1}层；{fe}进{PILE_ZH[pile]}（不消耗），耗能变成{cost}；第3回合时是{s2}层。"
        f"每打一张{fe}，「{sp}」＋1、这张牌本场耗能＋1；敌人回合开始时「{sp}」又减1。"
    )
    return item(
        "insatiable",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={
            "打出后沙坑": s1,
            "去向": PILE_ZH[pile],
            "新耗能": cost,
            "第3回合沙坑": s2,
        },
        point=f"{fe}＝「{sp}」＋1、本张耗能＋1、进弃牌堆；敌人回合「{sp}」照减1",
        user=IN_USER,
        tags=["无厌沙虫", "狂乱逃离", "沙坑"],
        g=g,
        covers=["I3", "I4"],
    )


def _in_poison(seq: int, mode: str, first: int) -> Record:
    n = Names()
    n.nodealer = n.power("POISON")
    poisons = (
        "ACCELERANT",
        "NOXIOUS_FUMES",
        "DEADLY_POISON",
        "BOUNCING_FLASK",
        "POISONED_STAB",
    )

    def attempt(seed: int, fa: int) -> Game | None:
        g = _worm(seed, SI_POISON)
        for t in range(1, 30):
            if g.over:
                return None
            spv = g.mon()["powers"].get("SANDPIT")
            if spv == 1:
                p = g.mon()["powers"].get("POISON", 0)
                acc = g.player()["powers"].get("ACCELERANT", 0)
                tick = p + sum(max(p - i, 0) for i in range(1, acc + 1))
                floor = tick if mode == "kill" else tick + 1
                while True:
                    cl = g.clone()
                    if not cl.playable("STRIKE_SILENT", 0):
                        break
                    cl.play("STRIKE_SILENT", 0)
                    if cl.mon()["hp"] < floor:
                        break
                    g.play("STRIKE_SILENT", 0)
                hp = g.mon()["hp"]
                if (
                    p == 0
                    or (mode == "kill" and hp > tick)
                    or (mode == "short" and not tick < hp <= tick + 40)
                ):
                    return None
                if g.player()["hp"] < 10:
                    return None
                g.extra.update(poison=p, hp=hp, round=g.round(), first=first, acc=acc)
                return g
            if t >= first:
                for c in poisons:
                    while g.playable(c, 0) or g.playable(c):
                        g.play(c, 0) if g.playable(c, 0) else g.play(c)
            if spv is not None and t < fa:
                while g.playable("FRANTIC_ESCAPE") and _sand(g) < 4:
                    g.play("FRANTIC_ESCAPE")
            _guard_silent(g)
            g.end_turn()
        return None

    def mk(seed: int) -> Game | None:
        for fa in range(4, 16):
            g = attempt(seed, fa)
            if g is not None:
                return g
        return None

    g = seek(mk, "沙虫中毒")
    worm, sp = n.mon("THE_INSATIABLE"), n.power("SANDPIT")
    p, hp, rnd = g.extra["poison"], g.extra["hp"], g.extra["round"]
    status, pstat, hand = mon_status(n, g), player_status(n, g), hand_list(n, g)
    rows = g.end_turn()
    res = g.outcome()
    steps = [
        f"第{rnd}回合结束时：{worm}生命{hp}、{p}层{n.power('POISON')}、「{sp}」1层"
    ]
    steps += [
        f"第{rnd}个敌人回合开始：{s}"
        for s in narrate(
            n, [r for r in rows if r.get("kind") == "damage" and not r.get("dealer")]
        )
    ]
    if kinds(rows, "monster_move"):
        raise GoldError("沙虫行动了")
    ticks = [r for r in kinds(rows, "damage") if not r.get("dealer")]
    tick = sum(r["hp_before"] - r["hp_after"] for r in ticks)
    acc_note = (
        f"（「{n.power('ACCELERANT')}」让中毒额外触发{len(ticks) - 1}次）"
        if len(ticks) > 1
        else ""
    )
    if res == "Victory":
        steps.append(f"{worm}死亡，战斗胜利；「{sp}」的倒数没有轮到结算")
        ans = f"你赢：敌人回合开始时{n.power('POISON')}先结算{acc_note}，毒伤打掉它全部{hp}点生命，沙虫先死，「{sp}」来不及归零。"
        gold = {"结果": "胜利"}
    else:
        steps.append(
            f"{worm}没死（剩{hp - tick}点生命），接着「{sp}」从1减到0，你直接死亡，战斗失败"
        )
        ans = f"你输：{n.power('POISON')}先结算{acc_note}，共{tick}点不够它的{hp}点生命（剩{hp - tick}点），紧接着「{sp}」归零，你被直接杀死。"
        gold = {"结果": "失败"}
    liq = n.move("THE_INSATIABLE", "LIQUIFY_GROUND")
    when = (
        f"第1回合（在它用「{liq}」之前）"
        if first == 1
        else f"第{first}回合（在它用过「{liq}」之后）"
    )
    q = (
        f"进阶10，{n.char('SILENT')}打{worm}，从{when}起每回合给它上毒。第{rnd}回合，你打完牌后：{worm}：{status}；"
        f"你：{pstat}；手牌{hand}。这回合你不再出牌，直接结束回合。结果如何？"
    )
    return item(
        "insatiable",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold=gold,
        point=f"敌人回合开始时{n.power('POISON')}先于「{sp}」结算，只看毒伤够不够它的剩余生命",
        user=IN_USER,
        tags=["无厌沙虫", "中毒", "沙坑", "联动"],
        g=g,
        covers=["I6", "I5"] if mode == "kill" else ["I6", "I1"],
    )


@builder
def insatiable() -> list[Record]:
    return [
        _in_countdown(1),
        _in_escape(2),
        _in_poison(3, "kill", 1),
        _in_poison(4, "short", 2),
    ]


# ====================================================================== 九、瀑布巨兽

WF_USER = "瀑布巨兽：血量为0时不立刻死亡，血量变成999999999（界面显示无限符号），下回合爆炸然后死亡；爆炸伤害在它活着时一直增加——第N回合击杀，下回合要承受多少爆炸伤害；爆炸本质是一次攻击，可被负面效果降低"


WF_DECK = (
    ["STRIKE_IRONCLAD"] * 4
    + ["DEFEND_IRONCLAD"] * 4
    + [
        "BASH",
        "BLUDGEON",
        "BLUDGEON",
        "INFLAME",
        "POMMEL_STRIKE+",
        "TWIN_STRIKE+",
        "SHRUG_IT_OFF+",
        "HEMOKINESIS+",
        "UPPERCUT",
    ]
)


def _giant(seed: int) -> Game:
    return Game(
        "WATERFALL_GIANT_BOSS",
        character="Ironclad",
        deck=WF_DECK,
        relics=["BURNING_BLOOD"],
        potions=["WEAK_POTION"],
        hp=80,
        asc=ASC,
        seed=seed,
    )


def guarded_kill(
    g: Game, target: str | int, turns: int, min_round: int, attacks: tuple[str, ...]
) -> list[str] | None:
    """先按敌人意图补够格挡、再用攻击牌削血（不打到8以下），直到某回合至多两张牌能打倒 target。"""
    for _ in range(turns):
        if g.over:
            return None
        if g.round() >= min_round:
            k = find_kill(g, target)
            if k:
                return k
        if g.playable("INFLAME"):
            g.play("INFLAME")
        it = g.mon(target)["intents"][0]
        inc = (
            (it.get("effective_amount") or it.get("amount") or 0)
            * (it.get("times") or 1)
            if it["kind"] == "Attack"
            else 0
        )
        for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD", "IRON_WAVE"):
            while g.player()["block"] < inc and (
                g.playable(c) or g.playable(c, target)
            ):
                g.play(c, target) if c == "IRON_WAVE" else g.play(c)
        chip(g, target, 8, attacks)
        if not any(a.get("action") == "end_turn" for a in g.legal()):
            return None
        g.end_turn()
    return None


def _wf_kill(seed: int, hold: int) -> Game | None:
    g = _giant(seed)
    for _ in range(hold):
        for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
            while g.playable(c):
                g.play(c)
        g.end_turn()
    sq = None
    for _ in range(12):  # 正常进攻节奏：先打攻击牌削血（不打到8以下），剩下的能量打防御
        if g.over:
            return None
        if g.round() >= 3:
            sq = find_kill(g, 0)
            if sq:
                break
        if g.playable("INFLAME"):
            g.play("INFLAME")
        chip(g, 0, 8, ("BASH", *ATTACKS))
        for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
            while g.playable(c):
                g.play(c)
        g.end_turn()
    if not sq or g.mon()["max_hp"] > 100000 or g.player()["hp"] < 25:
        return None
    g.extra["kill"] = sq
    return g


def _wf_case(seq: int, hold: int, mode: str) -> Record:
    n = Names()
    seeds = range(1001, 1500) if seq != 2 else range(1201, 1500)
    g = seek(lambda s: _wf_kill(s, hold), "瀑布巨兽", seeds)
    wg, se = n.mon("WATERFALL_GIANT"), n.power("STEAM_ERUPTION")
    rnd = g.round()
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    steam = g.mon()["powers"].get("STEAM_ERUPTION", 0)
    steps: list[str] = []
    names: list[str] = []
    if mode == "early_weak":
        m = g.mark()
        g.take(next(a for a in g.legal() if "potion" in str(a.get("action"))), "potion")
        steps += player_lines(n, g.since(m))
    for c in g.extra["kill"]:
        r = g.play(c, 0)
        names += played_names(n, r)
        steps += player_lines(n, r)
    m1 = g.mon()
    steps.append(
        f"{wg}生命归零但没有死：生命和上限变为{m1['hp']}（界面显示为无穷），身上「{se}」{m1['powers'].get('STEAM_ERUPTION', 0)}层"
        + (
            "，" + n.power("WEAK") + "已被清掉"
            if mode == "early_weak" and "WEAK" not in m1["powers"]
            else ""
        )
    )
    r1 = g.end_turn()
    steps += enemy_turn_lines(n, r1, f"第{rnd}个敌人回合：")
    blk = 0
    kdef = 0
    hand2 = ""
    if mode == "late_weak":
        hand2 = hand_list(n, g)
        m = g.mark()
        g.take(next(a for a in g.legal() if "potion" in str(a.get("action"))), "potion")
        steps += [f"第{rnd + 1}回合：{s}" for s in player_lines(n, g.since(m))]
        while g.playable("DEFEND_IRONCLAD") and kdef < 2:
            steps += [
                f"第{rnd + 1}回合：{s}"
                for s in player_lines(n, g.play("DEFEND_IRONCLAD"))
            ]
            kdef += 1
        blk = g.player()["block"]
    if mode != "late_weak":
        hand2 = ""
    r2 = g.end_turn()
    steps += enemy_turn_lines(n, r2, f"第{rnd + 1}个敌人回合：")
    boom = [r for r in ehits(r2) if r.get("dealer")]
    dmg = boom[0]["unblocked"] + boom[0]["blocked"]
    loss = boom[0]["hp_before"] - boom[0]["hp_after"]
    steps.append("战斗胜利" if g.outcome() == "Victory" else f"战斗状态：{g.outcome()}")
    ab, ex = (
        n.move("WATERFALL_GIANT", "ABOUT_TO_BLOW"),
        n.move("WATERFALL_GIANT", "EXPLODE"),
    )
    head = (
        f"进阶10，{n.char('IRONCLAD')}打{wg}，第{rnd}回合。{wg}：{status}，意图{intent}。你：{pstat}；手牌{hand}；"
        f"药水栏：{n.potion('WEAK_POTION')}。"
    )
    if mode == "plain":
        q = head + (
            f"你依次用{'、'.join(names)}打它，把它的生命打到0，之后不再打牌、也不获得格挡。"
            f"它什么时候爆炸？爆炸打你多少？你能活下来吗？"
        )
        alive = g.outcome() == "Victory"
        ans = (
            f"第{rnd + 1}个敌人回合爆炸，打你{dmg}点，你{'活下来了' if alive else '会被炸死'}。生命归零时它不死，生命变成{m1['hp']}；这个敌人回合用「{ab}」不行动，"
            f"下一个敌人回合「{ex}」，伤害等于它“死”时身上的「{se}」层数{steam}，之后才真正死亡。"
        )
        gold = {"爆炸的敌人回合": rnd + 1, "爆炸伤害": dmg, "能否存活": alive}
        covers = ["W1", "W2"]
    elif mode == "early_weak":
        q = (
            head
            + f"你先对它用掉{n.potion('WEAK_POTION')}（3层{n.power('WEAK')}），再依次用{'、'.join(names)}把它的生命打到0。"
            + "之后两回合你都不打牌、没有格挡。爆炸打你多少？"
        )
        ans = (
            f"{dmg}点，虚弱没起作用。它“死”的那一刻身上除「{se}」以外的状态都被清掉，先上的{n.power('WEAK')}也没了；"
            f"爆炸照「{se}」{steam}层全额打出。"
        )
        gold = {"爆炸伤害": dmg}
        covers = ["W3", "W2"]
    else:
        q = (
            head
            + f"你依次用{'、'.join(names)}把它的生命打到0，结束回合。下个回合你先对它用{n.potion('WEAK_POTION')}（3层{n.power('WEAK')}），"
            + f"再打出{kdef}张{n.card('DEFEND_IRONCLAD')}（那个回合开始时手牌{hand2}），然后结束回合。爆炸打你多少、你掉多少血？"
        )
        ans = (
            f"爆炸打你{dmg}点，你掉{loss}点。爆炸本来是{steam}点（击杀时的「{se}」层数），它是一次攻击："
            f"在「{ab}」之后上的{n.power('WEAK')}让它×0.75向下取整得{dmg}，再被{blk}点格挡吸收。"
        )
        gold = {"爆炸伤害": dmg, "掉血": loss}
        covers = ["W3", "W4"]
    return item(
        "waterfall",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold=gold,
        point="爆炸伤害＝击杀时的蒸汽喷发层数；爆炸是攻击，“即将爆发”之后上的虚弱有效、击杀前上的会被清掉，格挡能挡",
        user=WF_USER,
        tags=["瀑布巨兽", "蒸汽喷发", "爆炸"]
        + (["虚弱药水", "联动"] if mode != "plain" else []),
        g=g,
        covers=covers,
    )


@builder
def waterfall() -> list[Record]:
    return [
        _wf_case(1, 0, "plain"),
        _wf_case(3, 0, "early_weak"),
        _wf_case(4, 0, "late_weak"),
    ]


# ====================================================================== 十、灵魂异鱼

SF_USER = "灵魂异鱼：「呼唤」是状态牌，回合结束在手里就掉血，除非花费用打出去进弃牌堆；它给自己上的无实体只挡住玩家一个回合（同一回合玩家先动、敌人后动）"


def _fysh(seed: int) -> Game:
    return Game(
        "SOUL_FYSH_BOSS",
        character="Ironclad",
        deck=IC_ACT1,
        relics=["BURNING_BLOOD"],
        hp=80,
        asc=ASC,
        seed=seed,
    )


def _sf_hold(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _fysh(seed)
        for _ in range(6):
            h = g.hand()
            it0 = g.mon()["intents"][0]
            if (
                h.count("BECKON") >= 1
                and h.count("DEFEND_IRONCLAD") >= 2
                and it0["kind"] == "Attack"
                and (it0["times"] or 1) == 1
            ):
                return g if not g.player()["block"] else None
            g.end_turn()
            if g.over:
                return None
        return None

    g = seek(mk, "呼唤留手")
    fy, bk = n.mon("SOUL_FYSH"), n.card("BECKON")
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    k = g.hand().count("BECKON")
    steps: list[str] = []
    for _ in range(2):
        steps += player_lines(n, g.play("DEFEND_IRONCLAD"))
    blk = g.player()["block"]
    hp0 = g.player()["hp"]
    rows = g.end_turn()
    for r in rows:
        if (
            r.get("side") == "player"
            and r.get("kind") == "damage"
            and r["receiver"].get("kind") == "player"
        ):
            steps.append(
                f"回合结束：手里的{bk}让你失去{r['unblocked'] + r['blocked']}点生命（格挡不挡，掉{r['hp_before'] - r['hp_after']}点）"
            )
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    lost = hp0 - g.player()["hp"]
    atk = total(rows)[0]
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{fy}，第{g.round() - 1}回合。{fy}：{status}，意图{intent}。你：{pstat}；手牌{hand}。"
        f"你只打出两张{n.card('DEFEND_IRONCLAD')}，其余的牌留在手里，然后结束回合。这一轮你一共掉多少生命？"
    )
    ans = (
        f"掉{lost}点。{bk}在回合结束时让你“失去生命”，每张6点，格挡挡不住，{k}张共{6 * k}点；"
        f"{blk}点格挡只用来挡{fy}的{atk}点攻击。"
    )
    return item(
        "soul_fysh",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"掉血": lost},
        point=f"{bk}留手是失去生命，不吃格挡；格挡只挡攻击",
        user=SF_USER,
        tags=["灵魂异鱼", "呼唤"],
        g=g,
        covers=["S1"],
    )


def _sf_play(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _fysh(seed)
        for _ in range(6):
            if g.hand().count("BECKON") == 1 and g.playable("BECKON"):
                return g
            g.end_turn()
            if g.over:
                return None
        return None

    g = seek(mk, "打出呼唤")
    fy, bk = n.mon("SOUL_FYSH"), n.card("BECKON")
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    bid = next(
        int(c["stable_idx"])
        for c in g.w["deck"]["hand"]
        if c["id"].startswith("BECKON")
    )
    rows = g.play("BECKON")
    steps = player_lines(n, rows)
    loc = g.locate([bid])
    pile = next(iter(loc))
    steps.append(f"这张{bk}现在在{PILE_ZH[pile]}；能量{g.player()['energy']}点")
    rows = g.end_turn()
    self_loss = sum(
        r["hp_before"] - r["hp_after"]
        for r in kinds(rows, "damage")
        if r.get("side") == "player" and r["receiver"].get("kind") == "player"
    )
    steps.append(f"回合结束：手里没有{bk}，没有因它失去生命（{self_loss}点）")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{fy}。{fy}：{status}，意图{intent}。你：{pstat}；手牌{hand}。"
        f"你花1点能量把这张{bk}打出去。它打出后去了哪里？这回合结束时你还会因为它失去生命吗？"
    )
    ans = (
        f"进{PILE_ZH[pile]}，不会。{bk}打出后没有别的效果，只是离开手牌；回合结束时它不在手里就不触发。"
        f"它不会被消耗，之后洗牌还会再抽到。"
    )
    return item(
        "soul_fysh",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"去向": PILE_ZH[pile], "是否因它失去生命": self_loss > 0},
        point=f"花1点能量打出{bk}即可避免失去生命，它进弃牌堆、不消耗",
        user=SF_USER,
        tags=["灵魂异鱼", "呼唤"],
        g=g,
        covers=["S1"],
    )


def _sf_beckon_move(seq: int) -> Record:
    n = Names()
    g = seek(lambda s: _fysh(s), "呼唤招式")
    fy, bk = n.mon("SOUL_FYSH"), n.card("BECKON")
    status, intent = mon_status(n, g), intent_text(n, g)
    steps: list[str] = []
    out: dict[str, dict[str, int]] = {}
    for t in range(1, 4):
        rows = g.end_turn()
        steps += enemy_turn_lines(n, rows, f"第{t}个敌人回合：")
        mv = kinds(rows, "monster_move")
        name = n.move_engine("SoulFysh", mv[0]["move_id"]) if mv else ""
        gen = [r for r in kinds(rows, "card_generated") if r["card"] == "BECKON"]
        d: dict[str, int] = {}
        for r in gen:
            d[PILE_ZH[r["pile"]]] = d.get(PILE_ZH[r["pile"]], 0) + 1
        out[f"第{t}个敌人回合·{name}"] = d
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{fy}。开战时{fy}：{status}，意图{intent}。前三个回合你都只结束回合。"
        f"这三个敌人回合里，它一共往你的牌堆塞了几张{bk}、每次塞在哪？"
    )
    total_n = sum(sum(v.values()) for v in out.values())
    ans = (
        f"共{total_n}张："
        + "；".join(
            f"{k}：" + ("、".join(f"{p}{c}张" for p, c in v.items()) or "不塞")
            for k, v in out.items()
        )
        + f"。{bk}打出后进弃牌堆、不会消耗，所以越塞越多。"
    )
    return item(
        "soul_fysh",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"总张数": total_n, "逐回合": out},
        point=f"招式「{n.move('SOUL_FYSH', 'BECKON')}」塞2张（抽牌堆1、弃牌堆1），「{n.move('SOUL_FYSH', 'GAZE')}」塞1张进弃牌堆",
        user=SF_USER,
        tags=["灵魂异鱼", "呼唤"],
        g=g,
        covers=["S2"],
    )


def _sf_fade(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _fysh(seed)
        for _ in range(8):
            if "INTANGIBLE" in g.mon()["powers"]:
                if g.hand().count("STRIKE_IRONCLAD") < 2:
                    return None
                cl = g.clone()
                cl.play("STRIKE_IRONCLAD", 0)
                cl.play("STRIKE_IRONCLAD", 0)
                cl.end_turn()
                if cl.over or not cl.playable("STRIKE_IRONCLAD", 0):
                    return None
                return g
            g.end_turn()
            if g.over:
                return None
        return None

    g = seek(mk, "消逝")
    fy, it_ = n.mon("SOUL_FYSH"), n.power("INTANGIBLE")
    fade = n.move("SOUL_FYSH", "FADE")
    prev = [r for r in g.log() if r.get("round") == g.round() - 1]
    _gained = next(
        r["amount"]
        for r in prev
        if r.get("kind") == "power" and r.get("power") == "INTANGIBLE"
    )
    now = g.mon()["powers"].get("INTANGIBLE", 0)
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    steps = [
        f"第{g.round() - 1}个敌人回合：{s}"
        for s in merge_same(
            narrate(n, [r for r in prev if r.get("side") == "enemy"], keep=no_draw)
        )
    ]
    steps.append(f"敌人回合结束：{it_}减1层；你的回合开始时它身上{now}层")
    t1: list[int] = []
    for _ in range(2):
        rows = g.play("STRIKE_IRONCLAD", 0)
        steps += merge_same(player_lines(n, rows))
        d = kinds(rows, "damage")[0]
        t1.append(d["hp_before"] - d["hp_after"])
    rows = g.end_turn()
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    inn2 = g.mon()["powers"].get("INTANGIBLE", 0)
    rows = g.play("STRIKE_IRONCLAD", 0)
    steps.append(f"下一个玩家回合，它身上有{inn2}层{it_}：")
    steps += player_lines(n, rows)
    d = kinds(rows, "damage")[0]
    t2 = d["hp_before"] - d["hp_after"]
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{fy}。上个敌人回合它用了招式「{fade}」。"
        f"现在{fy}：{status}，意图{intent}。你：{pstat}；手牌{hand}。"
        f"这回合你用两张{n.card('STRIKE_IRONCLAD')}打它，各让它掉多少血？下一个玩家回合你再用一张{n.card('STRIKE_IRONCLAD')}打它呢？"
    )
    ans = (
        f"这回合每张{t1[0]}点，下一回合{t2}点。{it_}不论几层，每次伤害都压成1点；层数代表还剩几个敌人回合："
        f"施加的那个敌人回合结束减到{now}层，你这个回合受保护；下一个敌人回合结束再减1层就没了，所以只挡你接下来这一个回合。"
    )
    return item(
        "soul_fysh",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"这回合每张伤害": t1[0], "下回合伤害": t2},
        point=f"「{fade}」给2层{it_}，每个敌人回合结束减1层，只挡你接下来一个回合",
        user=SF_USER,
        tags=["灵魂异鱼", "消逝", "无实体"],
        g=g,
        covers=["S3"],
    )


def _sf_scream(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _fysh(seed)
        for _ in range(8):
            if g.mon()["move"] == "SCREAM":
                ok = (
                    g.player()["hp"] > 40
                    and has(g, {"DEFEND_IRONCLAD": 1})
                    and not g.player()["block"]
                )
                return g if ok else None
            g.end_turn()
            if g.over:
                return None
        return None

    g = seek(mk, "尖叫")
    fy = n.mon("SOUL_FYSH")
    status, intent, hand, pstat = (
        mon_status(n, g),
        intent_text(n, g),
        hand_list(n, g),
        player_status(n, g),
    )
    steps = player_lines(n, g.play("DEFEND_IRONCLAD"))
    r1 = g.end_turn()
    steps += enemy_turn_lines(n, r1, "这个敌人回合：")
    vul = g.player()["powers"].get("VULNERABLE", 0)
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{fy}。{fy}：{status}，意图{intent}。你：{pstat}；手牌{hand}。"
        f"你只打出一张{n.card('DEFEND_IRONCLAD')}就结束回合。这个敌人回合它打你多少？之后你身上多了什么？"
    )
    d, loss = total(r1)
    ans = f"打你{d}点（格挡先吸收，你掉{loss}点），并给你{vul}层{n.power('VULNERABLE')}，之后它的攻击都按{n.power('VULNERABLE')}放大。"
    return item(
        "soul_fysh",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"伤害": d, "掉血": loss, "易伤层数": vul},
        point=f"「{n.move('SOUL_FYSH', 'SCREAM')}」攻击并给你3层易伤",
        user=SF_USER,
        tags=["灵魂异鱼", "尖叫"],
        g=g,
        covers=["S4"],
    )


@builder
def soul_fysh() -> list[Record]:
    return [_sf_hold(1), _sf_play(2), _sf_beckon_move(3), _sf_fade(4), _sf_scream(5)]


_ = (dealt, advance, IC_ACT2, TWO_BOSS, chip, find_kill, ATTACKS, Any)
