"""真标准题 gold v1（进阶10）第三部分：永世沙漏、手牌上限与结算次序、花园幽灵鳗、知识恶魔、充能球与灾厄、疯狂科学、消耗与流星锤、静默猎手的防御。"""

from __future__ import annotations

from datagen.knowledge.gold_v1_core import (
    ASC,
    SECTION_INTRO,
    UNRESOLVED,
    Record,
    builder,
    ehits,
    enemy_turn_lines,
    hand_list,
    has,
    intent_text,
    item,
    mon_status,
    narrate,
    no_draw,
    played_names,
    player_lines,
    player_status,
    seek,
)
from datagen.knowledge.gold_v1_engine import Game, GoldError, kinds
from datagen.knowledge.gold_v1_items import IC_ACT1
from datagen.knowledge.gold_v1_names import PILE_ZH, Names

ENERGY_RELICS = ["ECTOPLASM", "SOZU"]

# ====================================================================== 十一、永世沙漏


# 第三幕静默猎手的常见牌组（带先古之民给的符文金字塔）：初始牌删掉一张打击，拿了几张常见技能与刀刃之舞／斗篷与匕首。
SI_ACT3 = (
    ["STRIKE_SILENT"] * 4
    + ["DEFEND_SILENT"] * 4
    + [
        "NEUTRALIZE+",
        "SURVIVOR",
        "BLADE_DANCE",
        "CLOAK_AND_DAGGER",
        "BACKFLIP+",
        "LEG_SWEEP",
        "DODGE_AND_ROLL",
        "DEADLY_POISON",
        "FOOTWORK",
        "PREDATOR",
    ]
)
_CHEAP = (
    "DEFEND_SILENT",
    "STRIKE_SILENT",
    "NEUTRALIZE",
    "SURVIVOR",
    "DEADLY_POISON",
    "LEG_SWEEP",
)


def _aeon_setup(size: int, card: str, seed: int) -> Game | None:
    """符文金字塔保留手牌；前几回合只打便宜的牌（不打 card），凑出：累计打出5张、手牌 size 张且有 card、能量够打它。"""
    for plays in (
        (3, 2, 0),
        (2, 3, 0),
        (2, 2, 1),
        (2, 1, 2),
        (1, 2, 2),
        (3, 1, 1),
        (1, 3, 1),
        (1, 1, 3),
    ):
        g = Game(
            "AEONGLASS_BOSS",
            character="Silent",
            deck=SI_ACT3,
            relics=["RING_OF_THE_SNAKE", "RUNIC_PYRAMID"],
            hp=70,
            seed=seed,
            asc=ASC,
        )
        ok = True
        for t, k in enumerate(plays):
            for _ in range(k):
                c = next((x for x in _CHEAP if g.playable(x, 0) or g.playable(x)), None)
                if c is None:
                    ok = False
                    break
                g.play(c, 0) if g.playable(c, 0) else g.play(c)
            if not ok:
                break
            if t < 2:
                g.end_turn()
        h = g.hand()
        if (
            ok
            and len(h) == size
            and card in h
            and g.playable(card)
            and h.count(card) == 1
        ):
            return g
    return None


@builder
def aeonglass() -> list[Record]:
    return _aeonglass_full() + [_aeon_intensity(4)]


def _aeonglass_full() -> list[Record]:
    out: list[Record] = []
    for seq, size in enumerate((10, 9, 8), 1):
        n = Names()
        g = seek(lambda s, k=size: _aeon_setup(k, "BLADE_DANCE", s), "刀刃之舞满手")
        h0 = len(g.hand())
        handtxt, st_ = hand_list(n, g), mon_status(n, g)
        rows = g.play("BLADE_DANCE")
        gen = kinds(rows, "card_generated")
        shiv_hand = sum(1 for r in gen if r["card"] == "SHIV" and r["pile"] == "hand")
        shiv_dis = sum(1 for r in gen if r["card"] == "SHIV" and r["pile"] == "discard")
        wither = next(r for r in gen if r["card"] == "WITHER")
        where = PILE_ZH[wither["pile"]]
        h1 = len(g.hand())
        bd, shiv, wi = n.card("BLADE_DANCE"), n.card("SHIV"), n.card("WITHER")
        wp = n.power("WITHERING_PRESENCE")
        intro = f"进阶10，{n.char('SILENT')}打{n.mon('AEONGLASS')}，带着{n.text_relic('RUNIC_PYRAMID')}。"
        q = (
            f"{intro}第3回合，{n.mon('AEONGLASS')}：{st_}。本场到现在你一共打出了5张牌，手牌{handtxt}。"
            f"现在打出{bd}。3张{shiv}各去了哪里？「{wp}」这次给的{wi}进了哪里？"
        )
        steps = narrate(n, rows, hand=h0, keep=no_draw)
        steps.append(f"结算结束：手牌{h1}张，{wi}在{where}")
        ans = (
            f"{wi}进{where}；{shiv}{shiv_hand}张进手牌、{shiv_dis}张进弃牌堆。"
            f"打出的{bd}先离手（剩{h0 - 1}张），{shiv}按空位进手牌、多出的进弃牌堆；"
            f"「{wp}」在{bd}结算完之后才触发，此时手牌{'已满' if where == '弃牌堆' else '还有空位'}。"
        )
        out.append(
            item(
                "aeonglass",
                seq,
                n,
                q=q,
                answer=ans,
                steps=steps,
                gold={
                    f"{wi}去向": where,
                    f"进手牌的{shiv}": shiv_hand,
                    f"进弃牌堆的{shiv}": shiv_dis,
                },
                point=f"打出的牌先离手→生成的牌按空位进手牌、溢出进弃牌堆→「{wp}」在整张牌结算完后才触发（当时手牌{h0 - 1 + shiv_hand}张）",
                user="永世沙漏：凋萎加入手牌时手牌已满就直接进弃牌堆；按“刀刃之舞先离手→1张小刀进手、2张进弃牌堆→结算完才触发凋萎存在”的过程",
                tags=["永世沙漏", "凋萎存在", "符文金字塔", "刀刃之舞", "联动"],
                g=g,
                covers=["A5", "A1"],
            )
        )
    return out


# ====================================================================== 十八、手牌上限与结算次序

SECTION_INTRO["hand_limit"] = (
    "规律（依据游戏源码核对，见 log/游戏本体导出校准.md 的 B1）：打出一张牌时，这张牌先离开手牌（进入打出区），"
    "接着结算“打出时”就生效的触发效果，然后才结算这张牌自身的效果，最后结算“打出后”生效的触发效果，牌才进弃牌堆或消耗牌堆。"
    "同样写着“每当你打出……”的能力或遗物，少数在牌自身效果之前就生效（杂耍、灰烬之灵、死亡之舞、骇人头盔、封印王座等），"
    "多数在之后才生效（劫难、狂怒、余像、凋萎存在等）。所以满手时谁先占掉空位、全身撞击能不能算上刚得的格挡，都取决于这个先后。"
)


def _pommel_setup(power: str, full: bool, seed: int) -> Game | None:
    g = Game(
        "INFESTED_PRISMS_ELITE",
        character="Ironclad",
        # 第二幕的铁甲战士常见牌组（符文金字塔是第二、三幕先古之民达弗给的遗物）（剑柄打击是普通牌，拿到3张很常见），外加这张能力牌
        deck=[power]
        + ["STRIKE_IRONCLAD"] * 4
        + ["DEFEND_IRONCLAD"] * 4
        + [
            "BASH",
            "POMMEL_STRIKE",
            "POMMEL_STRIKE",
            "POMMEL_STRIKE",
            "SHRUG_IT_OFF+",
            "IRON_WAVE",
            "TRUE_GRIT",
        ],
        relics=["BURNING_BLOOD", "RUNIC_PYRAMID"],
        hp=80,
        seed=seed,
        asc=ASC,
        room="elite",
    )
    if power not in g.hand():
        return None
    g.play(power)
    g.end_turn()
    g.end_turn()
    h = g.hand()
    if len(h) != 10 or h.count("POMMEL_STRIKE") < 3 or len(g.pile("draw_pile")) < 2:
        return None
    if not full:
        g.play("DEFEND_IRONCLAD")
    return g


def _juggling() -> Record:
    n = Names()
    g = seek(lambda s: _pommel_setup("JUGGLING", True, s), "杂耍满手")
    ps, jg = n.card("POMMEL_STRIKE"), n.power("JUGGLING")
    steps: list[str] = []
    handtxt = hand_list(n, g)
    foe = f"{n.mon('INFESTED_PRISM')}：{mon_status(n, g)}，意图{intent_text(n, g)}"
    for k in (1, 2):
        rows = g.play("POMMEL_STRIKE", 0)
        drawn = len(kinds(rows, "card_drawn"))
        steps.append(
            f"第{k}张{n.card('POMMEL_STRIKE')}：离手、造成9点伤害、抽{drawn}张，手牌回到{len(g.hand())}张"
        )
    h0 = len(g.hand())
    ids0 = set(g.hand_ids())
    draw0 = len(g.pile("draw_pile"))
    rows = g.play("POMMEL_STRIKE", 0)
    ids1 = g.hand_ids()
    new = [i for i in ids1 if i not in ids0]
    draw1 = len(g.pile("draw_pile"))
    copy_in_hand = bool(new)
    lines = narrate(n, rows, hand=h0, keep=lambda r: r.get("kind") != "energy_spent")
    out_lines: list[str] = []
    for s in lines:
        out_lines.append(s)
        if "能力「" in s and jg in s:
            out_lines.append(
                f"「{jg}」把这张{ps}的复制品加入手牌，手牌{h0}张（战斗日志不记录这一步，由打出前后手牌里多出一张新的{ps}得出）"
            )
        if s.startswith("你对") and "伤害" in s and not kinds(rows, "card_drawn"):
            out_lines.append(
                f"{ps}自己的“抽1张牌”：手牌已满10张，没有抽到（抽牌堆{draw0}→{draw1}张）"
            )
    steps += out_lines
    steps.append(f"结算结束：手牌{len(g.hand())}张")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.mon('INFESTED_PRISM')}，带着{n.text_relic('RUNIC_PYRAMID')}，"
        f"第1回合已经打出{n.text('JUGGLING')}。现在是第3回合，{foe}；你的手牌{handtxt}。"
        f"你连续打出其中3张{ps}（这回合之前没打过攻击牌）。第三张{ps}自己的“抽1张牌”抽到了吗？「{jg}」给的复制品去了哪里？"
    )
    ans = (
        f"没抽到；复制品进了手牌。前两张各自离手又抽1张，手牌保持10张。第三张离手后剩9张，"
        f"「{jg}」属于“打出时”就生效的效果，在{ps}自身效果之前把复制品放进手牌，补满第10格；"
        f"随后{ps}结算伤害和“抽1张牌”时手牌已满，这张牌没有抽到。"
    )
    if not copy_in_hand or draw1 != draw0:
        raise GoldError("杂耍局面与预期不符")
    return item(
        "hand_limit",
        1,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"第三张是否抽到牌": False, "复制品去向": "手牌"},
        point=f"「{jg}」在牌自身效果之前生效：复制品先占位，牌自己的抽牌因满手落空",
        user="手牌上限与结算次序：打出的牌先离手、生成的牌按空位进手牌、多出的进弃牌堆；触发类能力有的在该牌效果之前生效、有的在之后（换生成牌的牌与触发能力）",
        tags=["手牌上限", "结算次序", "杂耍"],
        g=g,
    )


def _calamity() -> Record:
    n = Names()
    g = seek(lambda s: _pommel_setup("CALAMITY", True, s), "劫难满手")
    h0 = len(g.hand())
    handtxt = hand_list(n, g)
    foe = f"{n.mon('INFESTED_PRISM')}：{mon_status(n, g)}，意图{intent_text(n, g)}"
    rows = g.play("POMMEL_STRIKE", 0)
    gen = kinds(rows, "card_generated")
    if len(kinds(rows, "card_drawn")) != 1 or len(gen) != 1:
        raise GoldError("剑柄打击＋劫难的日志不符合预期")
    where = PILE_ZH[gen[0]["pile"]]
    ps, cp = n.card("POMMEL_STRIKE"), n.power("CALAMITY")
    steps = narrate(n, rows, hand=h0, keep=lambda r: r.get("kind") != "energy_spent")
    steps = [s.replace("生成1张", f"「{cp}」生成1张") for s in steps]
    steps.append(f"结算结束：手牌{len(g.hand())}张")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.mon('INFESTED_PRISM')}，带着{n.text_relic('RUNIC_PYRAMID')}，"
        f"第1回合已经打出{n.text('CALAMITY')}。现在是第3回合，{foe}；你的手牌{handtxt}。"
        f"你打出一张{ps}，它抽到的那张牌和「{cp}」给的随机攻击牌分别进了哪里？"
    )
    ans = (
        f"抽到的牌进手牌，随机攻击牌进{where}。{ps}先离手（剩{h0 - 1}张），它自己的“抽1张牌”把手牌补回{h0}张；"
        f"「{cp}」是“打出后”才生效的效果，等{ps}结算完才生成随机攻击牌，这时手牌已满，只能进弃牌堆。"
        ""
    )
    return item(
        "hand_limit",
        2,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"抽到的牌去向": "手牌", "随机攻击牌去向": where},
        point=f"「{cp}」在牌结算完之后才生效：牌自己的抽牌先占位，能力生成的牌溢出进弃牌堆",
        user="手牌上限与结算次序：打出的牌先离手、生成的牌按空位进手牌、多出的进弃牌堆、触发类能力在该牌结算完之后触发（换生成牌的牌与触发能力）",
        tags=["手牌上限", "结算次序", "劫难"],
        g=g,
    )


def _cloak_wither() -> Record:
    n = Names()
    g = seek(lambda s: _aeon_setup(10, "CLOAK_AND_DAGGER", s), "斗篷与匕首满手")
    h0 = len(g.hand())
    handtxt, st0 = hand_list(n, g), mon_status(n, g)
    rows = g.play("CLOAK_AND_DAGGER")
    gen = kinds(rows, "card_generated")
    shiv = next(r for r in gen if r["card"] == "SHIV")
    wither = next(r for r in gen if r["card"] == "WITHER")
    cd, sv, wi = n.card("CLOAK_AND_DAGGER"), n.card("SHIV"), n.card("WITHER")
    wp = n.power("WITHERING_PRESENCE")
    q = (
        f"进阶10，{n.char('SILENT')}带着{n.text_relic('RUNIC_PYRAMID')}打{n.mon('AEONGLASS')}，"
        f"第3回合，{n.mon('AEONGLASS')}：{st0}。本场已经打出5张牌，手牌{handtxt}。"
        f"打出{cd}，{sv}和「{wp}」给的{wi}各进哪里？"
    )
    steps = narrate(n, rows, hand=h0, keep=no_draw)
    steps.append(f"结算结束：手牌{len(g.hand())}张")
    ans = (
        f"{sv}进{PILE_ZH[shiv['pile']]}，{wi}进{PILE_ZH[wither['pile']]}。{cd}离手后剩{h0 - 1}张，"
        f"它自己生成的{sv}正好补上第{h0}张；「{wp}」是“打出后”才生效的效果，这时手牌已满，{wi}进弃牌堆。"
    )
    return item(
        "hand_limit",
        3,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={f"{sv}去向": PILE_ZH[shiv["pile"]], f"{wi}去向": PILE_ZH[wither["pile"]]},
        point="满手打出一张自带生成1张牌的技能：先离手腾出1格给它生成的牌，之后“打出后”生效的能力再生成就没位置了",
        user="手牌上限与结算次序：打出的牌先离手、生成的牌按空位进手牌、多出的进弃牌堆、触发类能力在该牌结算完之后触发",
        tags=["手牌上限", "结算次序", "永世沙漏", "符文金字塔", "联动"],
        g=g,
    )


@builder
def hand_limit() -> list[Record]:
    return [_juggling(), _calamity(), _cloak_wither()]


# ====================================================================== 十二、花园幽灵鳗


@builder
def gardeners() -> list[Record]:
    out: list[Record] = []
    for seq, asc, order in (
        (1, 10, ("TWIN_STRIKE", "STRIKE_IRONCLAD")),
        (2, 10, ("STRIKE_IRONCLAD", "TWIN_STRIKE")),
    ):
        n = Names()

        def mk(seed: int, a: int = asc) -> Game | None:
            g = Game(
                "PHANTASMAL_GARDENERS_ELITE",
                character="Ironclad",
                deck=IC_ACT1,
                relics=["BURNING_BLOOD"],
                hp=80,
                asc=a,
                seed=seed,
                room="elite",
            )
            return g if has(g, {"TWIN_STRIKE": 1, "STRIKE_IRONCLAD": 1}) else None

        g = seek(mk, "花园幽灵鳗")
        ge, sk = n.mon("PHANTASMAL_GARDENER"), n.power("SKITTISH")
        m0 = g.mon(0)
        amt = m0["powers"]["SKITTISH"]
        handtxt, st_ = hand_list(n, g), mon_status(n, g)
        steps: list[str] = []
        pn: list[str] = []
        for c in order:
            r = g.play(c, 0)
            pn += played_names(n, r)
            steps += player_lines(n, r)
        lost = m0["hp"] - g.mon(0)["hp"]
        q = (
            f"进阶{asc}，{n.char('IRONCLAD')}打{n.enc('PHANTASMAL_GARDENERS_ELITE')}，第1回合。最左边那只{ge}：{st_}。"
            f"你的手牌{handtxt}。"
            f"这回合你先用{pn[0]}打它，再用{pn[1]}打它。它一共掉多少血？"
        )
        ans = f"掉{lost}点。「{sk}」在第一张命中它的牌整张结算完后才给格挡，" + (
            f"所以{n.card('TWIN_STRIKE')}两段都打满，之后的{n.card('STRIKE_IRONCLAD')}先打{amt}点格挡。"
            if order[0] == "TWIN_STRIKE"
            else f"所以{n.card('STRIKE_IRONCLAD')}打满，之后{n.card('TWIN_STRIKE')}的两段先打{amt}点格挡。"
        )
        out.append(
            item(
                "gardeners",
                seq,
                n,
                q=q,
                answer=ans,
                steps=steps,
                gold={"掉血": lost},
                point=f"「{sk}」的格挡在第一张命中牌结算完之后才加上，多段牌的每一段都吃满",
                user="花园幽灵鳗：「胆小」下双重打击两段都打满",
                tags=["花园幽灵鳗", "胆小"],
                g=g,
                covers=["G1"],
            )
        )
    return out


# ====================================================================== 十三、知识恶魔


def _choose(g: Game, pick: str) -> tuple[list[str], int]:
    """处理“知识的诅咒”选牌屏：选 pick（牌 id），返回（选项 id 列表, 回合）。"""
    pc = g.rm.combat_state().pending_choice()
    if not pc:
        raise GoldError("没有待选项")
    ids = [c["id"].removesuffix("_STATUS").removesuffix("_CARD") for c in pc["cards"]]
    i = ids.index(pick) if pick in ids else 1
    g.take({"action": "combat_resolve_choice", "option": i}, f"choose {ids[i]}")
    return ids, g.round()


def _demon(
    seed: int, picks: list[str], rounds: int, relics: list[str] | None = None
) -> tuple[Game, list[tuple[int, list[str], str]]]:
    from datagen.knowledge.gold_v1_items import IC_ACT2

    g = Game(
        "KNOWLEDGE_DEMON_BOSS",
        character="Ironclad",
        deck=IC_ACT2,
        relics=["BURNING_BLOOD", *(relics or ["ECTOPLASM"])],
        hp=80,
        seed=seed,
        asc=ASC,
    )
    seen: list[tuple[int, list[str], str]] = []
    while g.round() < rounds:
        r = g.round()
        if g.over:
            raise GoldError("知识恶魔局面中途结束")
        for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD", "IRON_WAVE"):
            while g.playable(c, 0) or g.playable(c):
                g.play(c, 0 if c == "IRON_WAVE" else None)
        g.end_turn()
        if g.rm.combat_state().pending_choice():
            want = picks[len(seen)] if len(seen) < len(picks) else "DISINTEGRATION"
            ids, _ = _choose(g, want)
            seen.append((r, ids, want if want in ids else ids[1]))
    return g, seen


@builder
def knowledge() -> list[Record]:
    out: list[Record] = []
    # 13-1 三次诅咒的回合与选项
    n = Names()

    def mk1(seed: int) -> Game | None:
        g, seen = _demon(seed, ["MIND_ROT", "SLOTH", "WASTE_AWAY"], 10)
        g.extra["seen"] = seen
        return g

    g = seek(mk1, "知识恶魔三次诅咒")
    seen = g.extra["seen"]
    kd = n.mon("KNOWLEDGE_DEMON")
    curse = n.move("KNOWLEDGE_DEMON", "CURSE_OF_KNOWLEDGE")
    steps = [
        f"第{r}个敌人回合：{kd}使用招式「{curse}」，选项为"
        + "、".join(f"「{n.card(c)}」" for c in ids)
        + f"，选「{n.card(p)}」"
        for r, ids, p in seen
    ]
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{kd}，前10回合里它一共用几次招式「{curse}」、分别在第几个敌人回合？"
        f"每次让你二选一的两个选项是什么？（每次你都选第二个选项。）"
    )
    ans = (
        f"{len(seen)}次，在第"
        + "、".join(str(r) for r, _, _ in seen)
        + "个敌人回合。选项一每次都是「"
        + n.card("DISINTEGRATION")
        + "」，选项二依次是"
        + "、".join(f"「{n.card(ids[1])}」" for _, ids, _ in seen)
        + "。两边都是负面效果，选中后给你同名能力，不进牌组。"
    )
    out.append(
        item(
            "knowledge",
            1,
            n,
            q=q,
            answer=ans,
            steps=steps,
            gold={
                "回合": [r for r, _, _ in seen],
                "选项二": [n.card(ids[1]) for _, ids, _ in seen],
            },
            point=f"「{curse}」在第1、5、9回合各一次，选项一恒为「{n.card('DISINTEGRATION')}」",
            user="知识恶魔：每隔几回合让玩家二选一，都是负面效果（第1、5、9回合，选项一恒为瓦解，选项二依次心灵腐化、懒惰、衰朽）",
            tags=["知识恶魔", "知识的诅咒"],
            g=g,
            covers=["N1"],
        )
    )
    # 13-2 连选两次瓦解：层数与回合结束伤害
    n = Names()

    def mk2(seed: int) -> Game | None:
        g, seen = _demon(seed, ["DISINTEGRATION", "DISINTEGRATION"], 6)
        g.extra["seen"] = seen
        return (
            g
            if g.hand().count("DEFEND_IRONCLAD") >= 2 and not g.player()["block"]
            else None
        )

    g = seek(mk2, "瓦解")
    kd, ds = n.mon("KNOWLEDGE_DEMON"), n.power("DISINTEGRATION")
    lay = g.player()["powers"].get("DISINTEGRATION", 0)
    handtxt, pst = hand_list(n, g), player_status(n, g)
    steps = []
    for _ in range(2):
        steps += player_lines(n, g.play("DEFEND_IRONCLAD"))
    blk = g.player()["block"]
    hp0 = g.player()["hp"]
    rows = g.end_turn()
    first = next(r for r in ehits(rows) if r.get("dealer"))
    dl = hp0 - first["hp_before"]
    left_blk = first["blocked"]
    used = blk - left_blk
    dd = dl + used
    steps.append(
        f"回合结束：「{ds}」对你造成{dd}点伤害，格挡挡掉{used}点，你掉{dl}点生命"
        f"（战斗日志不单列这一行，由回合结束前后你的生命少了{dl}点、格挡从{blk}变为{left_blk}得出）"
    )
    steps += enemy_turn_lines(n, rows, "敌人回合：")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{kd}，它前两次「{n.move('KNOWLEDGE_DEMON', 'CURSE_OF_KNOWLEDGE')}」你都选了「{n.card('DISINTEGRATION')}」。"
        f"现在第6回合，你：{pst}；手牌{handtxt}。你只打出两张{n.card('DEFEND_IRONCLAD')}就结束回合，「{ds}」让你掉多少血？"
    )
    ans = (
        f"掉{dl}点。{lay}层「{ds}」在你回合结束时造成{dd}点伤害，先被{blk}点格挡吸收。"
        f"「{ds}」是伤害，格挡能挡。"
    )
    out.append(
        item(
            "knowledge",
            2,
            n,
            q=q,
            answer=ans,
            steps=steps,
            gold={"瓦解层数": lay, "掉血": dl},
            point=f"连选「{ds}」层数依次＋6、＋7、＋8；它在你回合结束时造成伤害，能被格挡吸收",
            user="知识恶魔：二选一都是负面效果，选项一恒为瓦解",
            tags=["知识恶魔", "瓦解"],
            g=g,
            covers=["N3"],
        )
    )
    # 13-3 选心灵腐化、懒惰：抽牌数与可打出张数
    n = Names()

    def mk3(seed: int) -> Game | None:
        g, seen = _demon(seed, ["MIND_ROT", "SLOTH"], 6)
        g.extra["seen"] = seen
        hand = g.w["deck"]["hand"]
        costs = sorted(int(c.get("cost_override", c["base_cost"])) for c in hand)
        # 能量够把手里4张全打出：答案“3张”只能来自「懒惰」
        if len(hand) != 4 or sum(costs) > g.player()["energy"] or "WOUND" in g.hand():
            return None
        return g

    g = seek(mk3, "心灵腐化懒惰")
    kd = n.mon("KNOWLEDGE_DEMON")
    hand0 = len(g.hand())
    handtxt, pst = hand_list(n, g), player_status(n, g)
    steps = [f"第6回合开始：手里{hand0}张牌，能量{g.player()['energy']}点"]
    played = 0
    while True:
        legal = [a for a in g.legal() if a.get("action") == "play_card"]
        if not legal:
            break
        a = next((x for x in legal if x.get("target_index") in (0, None)), legal[0])
        steps += player_lines(n, g.take(a, "play"))
        played += 1
    steps.append(
        f"此时手里还有{len(g.hand())}张牌、{g.player()['energy']}点能量，但没有可打出的牌"
    )
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{kd}。第一次「{n.move('KNOWLEDGE_DEMON', 'CURSE_OF_KNOWLEDGE')}」你选了「{n.card('MIND_ROT')}」，"
        f"第二次选了「{n.card('SLOTH')}」。第6回合开始，你：{pst}；手牌{handtxt}。这回合你最多能打出几张牌？"
    )
    ans = (
        f"最多打出{played}张。能量够把手里{hand0}张全打出，但「{n.power('SLOTH')}」让你每回合不能打出超过3张牌；"
        f"手里只有{hand0}张是因为「{n.power('MIND_ROT')}」让你每回合少抽1张。"
    )
    out.append(
        item(
            "knowledge",
            3,
            n,
            q=q,
            answer=ans,
            steps=steps,
            gold={"抽牌数": hand0, "最多打出": played},
            point=f"选另一项得到的是整场持续的能力：「{n.power('MIND_ROT')}」少抽1张，「{n.power('SLOTH')}」每回合最多3张",
            user="知识恶魔：选项二依次心灵腐化、懒惰、衰朽，都是负面效果",
            tags=["知识恶魔", "心灵腐化", "懒惰"],
            g=g,
            covers=["N2"],
        )
    )
    return out


# ====================================================================== 十四、回合结束：充能球被动先于灾厄


def _orb_doom(seed: int, target: int, hp: int) -> Game | None:
    g = Game(
        "NIBBITS_WEAK",
        character="Defect",
        deck=["NEUROSURGE"] + ["STRIKE_DEFECT"] * 5 + ["DEFEND_DEFECT"] * 5,
        relics=["CRACKED_CORE"],
        hp=hp,
        seed=seed,
        room="monster",
        asc=ASC,
    )
    if not g.playable("NEUROSURGE"):
        return None
    g.play("NEUROSURGE")
    for _ in range(8):
        if g.over:
            return None
        p = g.player()
        doom = p["powers"].get("DOOM", 0)
        m = g.mon(0)
        decisive = doom >= p["hp"]
        if decisive:
            while (
                m["block"] == 0
                and m["hp"] - 6 >= target
                and g.playable("STRIKE_DEFECT", 0)
            ):
                g.play("STRIKE_DEFECT", 0)
                m = g.mon(0)
            if m["hp"] != target or m["block"]:
                return None
            g.extra.update(doom=doom, php=p["hp"], ehp=m["hp"], round=g.round())
            return g
        while m["hp"] - 6 > target + 3 + 6 and g.playable("STRIKE_DEFECT", 0):
            g.play("STRIKE_DEFECT", 0)
            m = g.mon(0)
        while g.playable("DEFEND_DEFECT"):
            g.play("DEFEND_DEFECT")
        g.end_turn()
    return None


@builder
def orb_doom() -> list[Record]:
    out: list[Record] = []
    for seq, target in ((1, 3), (2, 4)):
        n = Names()
        g = seek(lambda s, t=target: _orb_doom(s, t, 9), "充能球与灾厄")
        nb, dm = n.mon("NIBBIT"), n.power("DOOM")
        lo, ns = n.orb("LIGHTNING_ORB"), n.card("NEUROSURGE")
        doom, php, ehp, rnd = (g.extra[k] for k in ("doom", "php", "ehp", "round"))
        rows = g.end_turn()
        res = g.outcome()
        steps = [
            f"第{rnd}回合结束时：你生命{php}、身上{doom}层「{dm}」；{nb}生命{ehp}；你有1个{lo}充能球"
        ]
        for r in rows:
            if (
                r.get("kind") == "damage"
                and (r.get("dealer") or {}).get("kind") == "player"
                and r["receiver"].get("kind") == "monster"
            ):
                steps.append(
                    f"回合结束：{lo}充能球的被动对{nb}造成{r['unblocked'] + r['blocked']}点伤害，生命{r['hp_before']}→{r['hp_after']}"
                )
        if res == "Victory":
            steps.append(f"{nb}死亡，战斗胜利；「{dm}」没有结算")
            ans = f"你赢。回合结束时充能球的被动先结算：{lo}充能球打{nb}3点，它{ehp}点生命正好被打死，战斗当场结束，身上的「{dm}」来不及结算。"
            gold = {"结果": "胜利"}
        else:
            if kinds(rows, "monster_move") or res != "Defeat":
                raise GoldError("失败不是灾厄造成的")
            steps.append(
                f"{nb}还活着；随后「{dm}」结算：{doom}层不低于你的{php}点生命，你死亡，战斗失败"
            )
            ans = f"你输。充能球被动先结算，{lo}充能球只打3点，{nb}剩{ehp - 3}点没死；接着「{dm}」结算，{doom}层≥你的{php}点生命，你直接死亡。"
            gold = {"结果": "失败"}
        q = (
            f"进阶10，{n.char('DEFECT')}（开局涅奥给的遗物是{n.text_relic('KALEIDOSCOPE')}，在它给的卡牌奖励里拿了{n.char('NECROBINDER')}的{n.card('NEUROSURGE')}）"
            f"打一只{nb}，第1回合打出了{n.text('NEUROSURGE')}。"
            f"第{rnd}回合，你只剩{php}点生命，身上已有{doom}层「{dm}」（{ns}每回合开始时叠上来的），场上只有1个{lo}充能球（回合结束时对随机敌人造成3点伤害），"
            f"{nb}还剩{ehp}点生命、没有格挡。你不再打牌，直接结束回合。结果如何？"
        )
        out.append(
            item(
                "orb_doom",
                seq,
                n,
                q=q,
                answer=ans,
                steps=steps,
                gold=gold,
                point=f"回合结束时充能球被动先于你身上的「{dm}」结算；被动打死最后一个敌人就直接获胜",
                user="回合结束时充能球被动先于灾厄触发（官方公告）：会死于自身灾厄（如神经涌动）但闪电球被动能杀死最后一个敌人（如敌人剩 3 血）时，玩家获胜",
                tags=["充能球", "灾厄", "结算次序"],
                g=g,
                covers=[],
                natural="✔（跨角色牌：精神过载来自涅奥遗物万花筒给的其他角色卡牌奖励，题面已交代来源；生命9点是灾厄能致死的前提）",
            )
        )
    return out


# ====================================================================== 十七、疯狂科学


def _card_rarity(cid_: str) -> str:
    import json

    from datagen.knowledge.gold_v1_names import ROOT

    rows = json.loads((ROOT / "gamedb/v0.111.0/cards.json").read_text())
    return next(r["rarity_zhs"] for r in rows if r["id"] == cid_)


def _tinker(
    seed: int, ctype: str, rider: str, character: str = "Ironclad"
) -> Game | None:
    """正常开局（不经涅奥）→ 进入事件“打造时间”→ 选牌型与附加效果 → 走到第一场战斗，抽到疯狂科学为止。"""
    from sim.env import SpireEnv

    env = SpireEnv().reset(seed, character, ASC, neow_start=False)
    rm = env.rm
    assert rm is not None
    rm.debug_enter_event("TINKER_TIME")
    env.step(env.legal_actions()[0])
    picks: list[str] = []
    for want in (ctype, rider):
        infos = rm.event_option_infos()
        ids = [i["option_id"] for i in infos]
        picks.append("／".join(ids))
        if want not in ids:
            return None
        env.step({"action": "event_choice", "idx": ids.index(want)})
    deck = list(rm.master_deck())
    for _ in range(6):
        if rm.phase() == "combat":
            break
        env.step(env.legal_actions()[0])
    if rm.phase() != "combat":
        return None
    g = Game.from_run(
        rm,
        {
            "run_seed": seed,
            "character": character,
            "event": "TINKER_TIME",
            "card_type": ctype,
            "rider": rider,
            "mode": "SpireEnv(neow_start=False)＋debug_enter_event",
        },
    )
    g.extra.update(offered=picks, deck=deck)
    for _ in range(4):
        if "MAD_SCIENCE" in g.hand():
            return g
        g.end_turn()
        if g.over:
            return None
    return None


@builder
def mad_science() -> list[Record]:
    out: list[Record] = []
    specs = [
        ("skill", "energized", "SKILL", "ENERGIZED"),
        ("attack", "violence", "ATTACK", "VIOLENCE"),
    ]
    for seq, (ct, rd, ct_key, rd_key) in enumerate(specs, 1):
        n = Names()

        def mk(seed: int, c: str = ct, r: str = rd) -> Game | None:
            g = _tinker(seed, c, r)
            if g is None or len(g.mons()) != 1:
                return None
            m = g.mon(0)
            return g if m["hp"] > 40 and not m["powers"] and not m["block"] else None

        g = seek(mk, f"打造时间 {ct}/{rd}")
        ms, ev = n.card("MAD_SCIENCE"), n.event("TINKER_TIME")
        tname = n.opt(f"TINKER_TIME.CHOOSE_CARD_TYPE.{ct_key}")
        rname = n.opt(f"TINKER_TIME.CHOOSE_RIDER.{rd_key}")
        e0, b0 = g.player()["energy"], g.player()["block"]
        rows = g.play("MAD_SCIENCE", 0 if ct == "attack" else None)
        steps = [
            f"事件「{ev}」：选「{n.opt('TINKER_TIME.INITIAL.CHOOSE_CARD_TYPE')}」→ 牌型选「{tname}」→ 附加效果选「{rname}」，牌组里多了一张{ms}",
            f"进入第一场战斗，第{g.round()}回合抽到{ms}，能量{e0}点、格挡{b0}点",
        ]
        steps += player_lines(n, rows)
        p1 = g.player()
        hits = [
            r for r in kinds(rows, "damage") if r["receiver"].get("kind") == "monster"
        ]
        if ct == "skill":
            gained = p1["energy"] - e0 + 1  # 打出花1点
            steps.append(
                f"结算后：能量{p1['energy']}点（打出花1点），格挡{p1['block']}点"
            )
            q = (
                f"进阶10，{n.char('IRONCLAD')}在事件「{ev}」里牌型选「{tname}」、附加效果选「{rname}」，得到一张1费的{ms}。"
                f"战斗中你有{e0}点能量、没有格挡，打出这张{ms}，结算后你有多少格挡、多少能量？"
            )
            ans = (
                f"{p1['block']}点格挡、{p1['energy']}点能量。「{tname}」做出的是技能牌（获得8点格挡），"
                f"「{rname}」附加“获得2点能量”；扣掉打出的1点，能量净增{gained - 1}。牌名仍叫{ms}。"
            )
            gold = {"格挡": p1["block"], "能量": p1["energy"]}
        else:
            per = [r["unblocked"] + r["blocked"] for r in hits]
            steps.append(f"共命中{len(per)}次，每次{per[0]}点")
            q = (
                f"进阶10，{n.char('IRONCLAD')}在事件「{ev}」里牌型选「{tname}」、附加效果选「{rname}」，得到一张{ms}。"
                f"战斗中你没有力量，用它打一个没有格挡的敌人，造成几次伤害、每次多少？"
            )
            ans = (
                f"{len(per)}次，每次{per[0]}点。「{tname}」做出的是攻击牌（造成12点伤害），"
                f"「{rname}」让它额外命中2次。牌名仍叫{ms}。"
            )
            gold = {"命中次数": len(per), "每次伤害": per[0]}
        out.append(
            item(
                "mad_science",
                seq + 1,
                n,
                q=q,
                answer=ans,
                steps=steps,
                gold=gold,
                point=f"{ms}的效果由「{ev}」里选的牌型和附加效果决定，名字不变",
                user="疯狂科学只能在特殊事件（打造时间）中获得，选的选项不同、效果不同，牌名都叫疯狂科学",
                tags=["疯狂科学", "打造时间"],
                g=g,
            )
        )
    # 17-1 来源与名称：两次不同选项，牌名相同
    n = Names()
    ms, ev = n.card("MAD_SCIENCE"), n.event("TINKER_TIME")
    a = seek(lambda s: _tinker(s, "skill", "energized"), "打造时间 a")
    b = seek(lambda s: _tinker(s, "attack", "violence"), "打造时间 b")
    na = [c for c in a.extra["deck"] if "Mad" in c]
    nb = [c for c in b.extra["deck"] if "Mad" in c]

    def offered(x: Game) -> str:
        page = ("CHOOSE_CARD_TYPE", "CHOOSE_RIDER")
        parts = []
        for pg, ids in zip(page, x.extra["offered"], strict=True):
            parts.append(
                "／".join(
                    f"「{n.opt(f'TINKER_TIME.{pg}.{i.upper()}')}」"
                    for i in ids.split("／")
                )
            )
        return f"牌型给出{parts[0]}，附加效果给出{parts[1]}"

    steps = [
        f"第一局：{offered(a)}；选「{n.opt('TINKER_TIME.CHOOSE_CARD_TYPE.SKILL')}」＋「{n.opt('TINKER_TIME.CHOOSE_RIDER.ENERGIZED')}」，牌组新增的牌是{ms}",
        f"第二局：{offered(b)}；选「{n.opt('TINKER_TIME.CHOOSE_CARD_TYPE.ATTACK')}」＋「{n.opt('TINKER_TIME.CHOOSE_RIDER.VIOLENCE')}」，牌组新增的牌也是{ms}",
    ]
    steps.append(f"数据库中{ms}的稀有度为「{_card_rarity('MAD_SCIENCE')}」")
    if not (na and nb and na[0] == nb[0]):
        raise GoldError("两局的疯狂科学名称不同")
    q = f"{ms}这张牌从哪里来？两个人都拿到了{ms}，一个是技能、能给能量，另一个是攻击、能打三下，它们的牌名一样吗？"
    ans = (
        f"只能在事件「{ev}」里打造：先选牌型（{n.opt('TINKER_TIME.CHOOSE_CARD_TYPE.ATTACK')}＝攻击、{n.opt('TINKER_TIME.CHOOSE_CARD_TYPE.SKILL')}＝技能、"
        f"{n.opt('TINKER_TIME.CHOOSE_CARD_TYPE.POWER')}＝能力，随机给两种），再选附加效果（随机给两个）。选项不同效果就不同，但牌名都叫{ms}。"
    )
    out.append(
        item(
            "mad_science",
            1,
            n,
            q=q,
            answer=ans,
            steps=steps,
            gold={"来源事件": ev, "牌名是否相同": True},
            point=f"{ms}只出自事件「{ev}」，选项决定效果，名字不变",
            user="疯狂科学只能在特殊事件（打造时间）中获得，选的选项不同、效果不同，牌名都叫疯狂科学",
            tags=["疯狂科学", "打造时间"],
            g=[a, b],
        )
    )
    return out


# ====================================================================== 十五、消耗与否、流星锤回手时机


def _where(g: Game, sid: int) -> str:
    loc = g.locate([sid])
    if not loc:
        return "（不在任何牌堆）"
    return PILE_ZH[next(iter(loc))]


def _sid(g: Game, card: str) -> int:
    return next(
        int(c["stable_idx"]) for c in g.w["deck"]["hand"] if c["id"].startswith(card)
    )


@builder
def exhaust() -> list[Record]:
    out: list[Record] = []
    # 15-1 幻景（消耗）与大限已至（不消耗）
    n = Names()

    def mk1(seed: int) -> Game | None:
        g = Game(
            "THE_INSATIABLE_BOSS",
            character="Necrobinder",
            deck=["EIDOLON", "TIMES_UP"]
            + ["STRIKE_NECROBINDER"] * 4
            + ["DEFEND_NECROBINDER"] * 4,
            relics=["BOUND_PHYLACTERY", "ECTOPLASM"],
            hp=70,
            seed=seed,
            asc=ASC,
        )
        return g if has(g, {"EIDOLON": 1, "TIMES_UP": 1}) else None

    g = seek(mk1, "幻景与大限已至")
    ei, tu = _sid(g, "EIDOLON"), _sid(g, "TIMES_UP")
    steps = player_lines(n, g.play("EIDOLON"))
    steps.append(f"此时{n.card('EIDOLON')}在{_where(g, ei)}")
    steps += player_lines(n, g.play("TIMES_UP", 0))
    steps.append(f"此时{n.card('TIMES_UP')}在{_where(g, tu)}")
    w1, w2 = _where(g, ei), _where(g, tu)
    q = (
        f"进阶10，{n.char('NECROBINDER')}（遗物：{n.relic('BOUND_PHYLACTERY')}、{n.text_relic('ECTOPLASM')}）打{n.mon('THE_INSATIABLE')}，"
        f"第1回合先打出{n.text('EIDOLON')}，再打出{n.text('TIMES_UP')}。"
        f"这两张牌打出后分别进了哪个牌堆？"
    )
    ans = (
        f"{n.card('EIDOLON')}进{w1}，{n.card('TIMES_UP')}进{w2}。{n.card('EIDOLON')}带「{n.kw('EXHAUST')}」，打出后被消耗；"
        f"{n.card('TIMES_UP')}没有「{n.kw('EXHAUST')}」，打出后照常进弃牌堆。"
    )
    out.append(
        item(
            "exhaust",
            1,
            n,
            q=q,
            answer=ans,
            steps=steps,
            gold={n.card("EIDOLON"): w1, n.card("TIMES_UP"): w2},
            point=f"看牌面有没有「{n.kw('EXHAUST')}」：有就进消耗牌堆，没有就进弃牌堆",
            user="幻景、打碎带消耗，打出后进消耗牌堆；大限已至无消耗，打出后进弃牌堆",
            tags=["消耗", "幻景", "大限已至"],
            g=g,
        )
    )
    # 15-2 打碎
    n = Names()

    def mk2(seed: int) -> Game | None:
        g = Game(
            "CEREMONIAL_BEAST_BOSS",
            character="Defect",
            deck=["SHATTER"] + ["STRIKE_DEFECT"] * 4 + ["DEFEND_DEFECT"] * 4,
            relics=["CRACKED_CORE"],
            hp=75,
            seed=seed,
            asc=ASC,
        )
        return g if has(g, {"SHATTER": 1}) else None

    g = seek(mk2, "打碎")
    sh = _sid(g, "SHATTER")
    steps = player_lines(n, g.play("SHATTER"))
    w = _where(g, sh)
    steps.append(f"此时{n.card('SHATTER')}在{w}")
    q = (
        f"进阶10，{n.char('DEFECT')}带着{n.relic('CRACKED_CORE')}开局有1个{n.orb('LIGHTNING_ORB')}充能球，"
        f"第1回合打出{n.text('SHATTER')}。打出后这张{n.card('SHATTER')}去了哪里？"
    )
    ans = f"进{w}。{n.card('SHATTER')}带「{n.kw('EXHAUST')}」，打出后被消耗，本场战斗不会再抽到。"
    out.append(
        item(
            "exhaust",
            2,
            n,
            q=q,
            answer=ans,
            steps=steps,
            gold={"去向": w},
            point=f"{n.card('SHATTER')}有「{n.kw('EXHAUST')}」",
            user="幻景、打碎带消耗，打出后进消耗牌堆",
            tags=["消耗", "打碎"],
            g=g,
        )
    )
    # 15-3 流星锤：下回合开始时回手
    n = Names()

    def mk3(seed: int) -> Game | None:
        g = Game(
            "CEREMONIAL_BEAST_BOSS",
            character="Silent",
            deck=["BOLAS"] + ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5,
            hp=70,
            seed=seed,
            asc=ASC,
        )
        return g if has(g, {"BOLAS": 1}) else None

    g = seek(mk3, "流星锤")
    bo = _sid(g, "BOLAS")
    steps = player_lines(n, g.play("BOLAS", 0))
    w_after = _where(g, bo)
    steps.append(f"打出后{n.card('BOLAS')}在{w_after}")
    # 回合结束、敌人行动之后、新回合开始之前看不到中间状态；用日志定位“回到手牌”发生在哪一段
    m = g.mark()
    g.end_turn()
    rows = g.since(m)
    ret = [r for r in rows if r.get("card") == "BOLAS"]
    enemy_idx = max(
        (i for i, r in enumerate(rows) if r.get("side") == "enemy"), default=-1
    )
    ret_idx = next((i for i, r in enumerate(rows) if r.get("card") == "BOLAS"), -1)
    w_next = _where(g, bo)
    steps.append("结束回合；敌人回合：" + "；".join(enemy_turn_lines(n, rows)))
    _ = (ret_idx, enemy_idx)
    if ret:
        steps.append(f"日志记录到「{n.card('BOLAS')}」的移动：{len(ret)}行")
    steps.append(f"第{g.round()}回合开始后，{n.card('BOLAS')}在{w_next}")
    steps.append(
        "引擎不对外暴露“回合结束后、敌人回合中”的牌堆状态；回手时机依据上游实现："
        "下个玩家回合开始、抽牌之前把上回合打出的这张牌放回手牌（游戏源码 Bolas.cs:39-49 的 BeforeHandDraw）"
    )
    q = (
        f"进阶10，{n.char('SILENT')}打{n.mon('CEREMONIAL_BEAST')}，第1回合打出{n.text('BOLAS')}。打出后它在哪个牌堆？"
        f"到你第2回合开始时它在哪？为什么？"
    )
    ans = (
        f"打出后在{w_after}；第2回合开始时在{w_next}。{n.card('BOLAS')}没有「{n.kw('EXHAUST')}」，打出后照常进弃牌堆；"
        f"它的效果是在你下一个回合开始、抽牌之前把自己从弃牌堆放回手牌（回合结束时它还在弃牌堆），所以第2回合开始时它在手里，而且不占当回合的抽牌。"
    )
    out.append(
        item(
            "exhaust",
            3,
            n,
            q=q,
            answer=ans,
            steps=steps,
            gold={
                "打出后": w_after,
                "下回合开始": w_next,
                "回手时机": "下个回合开始时",
            },
            point=f"{n.card('BOLAS')}没有消耗，打出后进弃牌堆，下回合开始时才回到手牌",
            user="流星锤是下回合开始时加入手牌，不是回合结束",
            tags=["流星锤"],
            g=g,
        )
    )
    return out


# ====================================================================== 十六、静默猎手的防御不是固有


def _silent_opening(seed: int) -> list[str] | None:
    from sim.env import SpireEnv

    env = SpireEnv().reset(seed, "Silent", ASC, neow_start=False)
    rm = env.rm
    assert rm is not None
    for _ in range(6):
        if rm.phase() == "combat":
            break
        env.step(env.legal_actions()[0])
    if rm.phase() != "combat":
        return None
    from datagen.knowledge.gold_v1_engine import ENGINE, cid

    w = ENGINE.state_to_dict(rm.combat_state())
    return [cid(c["id"]) for c in w["deck"]["hand"]]


@builder
def silent_defend() -> list[Record]:
    out: list[Record] = []
    seeds = list(range(1001, 1201))
    hands = {s: _silent_opening(s) for s in seeds}
    ok = {s: h for s, h in hands.items() if h is not None}
    nodef = [s for s, h in ok.items() if "DEFEND_SILENT" not in h]
    sizes = sorted({len(h) for h in ok.values()})
    ex = ok[nodef[0]] if nodef else []

    repro1 = {
        "mode": "SpireEnv(neow_start=False) 正常开局，走到第一场战斗读起手手牌",
        "seeds": f"{seeds[0]}—{seeds[-1]}",
    }

    n = Names()
    df = n.card("DEFEND_SILENT")
    cnt: dict[str, int] = {}
    for c in ex:
        cnt[c] = cnt.get(c, 0) + 1
    ex_txt = "、".join(f"{n.card(c)}×{k}" for c, k in cnt.items())
    steps = [
        f"{n.char('SILENT')}正常开局（初始遗物{n.relic('RING_OF_THE_SNAKE')}），走到第一场战斗读第一回合手牌，共{len(ok)}局",
        f"第一回合手牌张数：{'、'.join(map(str, sizes))}张",
        f"一张{df}都没有的局：{len(nodef)}局；例如种子{nodef[0]}的起手是{ex_txt}"
        if nodef
        else f"一张{df}都没有的局：0局",
    ]
    q = f"{n.char('SILENT')}开局第一回合，手里一定会有{df}吗？"
    ans = (
        f"不一定。{df}没有「{n.kw('INNATE')}」，第一回合手牌是从洗过的牌组里随机抽的；"
        f"实测{len(ok)}局正常开局里有{len(nodef)}局第一回合一张{df}都没有。"
    )
    if not nodef:
        UNRESOLVED.append("静默猎手防御：200局正常开局里每局第一回合都有防御，未能出题")
        return out
    it1 = item(
        "silent_defend",
        1,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"一定有防御": False},
        point=f"{df}不是固有牌，起手可能一张都没有",
        user="静默猎手的防御不是开局一定在手（非固有）",
        tags=["静默猎手", "防御", "固有"],
        g=[],
    )
    it1["repro"] = [
        {"builder": "silent_defend", "scenario": repro1, "actions": [], "note": ""}
    ]
    out.append(it1)
    n = Names()
    df, bs = n.card("DEFEND_SILENT"), n.card("BACKSTAB")
    from datagen.knowledge.gold_v1_engine import ENGINE, VERSION, _reg, cid

    deck = (
        ["STRIKE_SILENT"] * 5
        + ["DEFEND_SILENT"] * 5
        + ["NEUTRALIZE", "SURVIVOR", "BACKSTAB"]
    )
    seeds2 = list(range(2001, 3001))
    no_bs = no_df = 0
    sz: set[int] = set()
    ex2: list[str] = []
    for sd in seeds2:
        cs = ENGINE.build_scenario_state(
            seed=sd,
            character="Silent",
            deck=[_reg(c) for c in deck],
            hp=70,
            max_hp=70,
            relics=["RING_OF_THE_SNAKE"],
            encounter="CEREMONIAL_BEAST_BOSS",
            ascension=ASC,
            potions=[],
            game_version=VERSION,
        )
        h = [cid(c["id"]) for c in ENGINE.state_to_dict(cs)["deck"]["hand"]]
        sz.add(len(h))
        no_bs += "BACKSTAB" not in h
        if "DEFEND_SILENT" not in h:
            no_df += 1
            ex2 = ex2 or h
    cnt2: dict[str, int] = {}
    for c in ex2:
        cnt2[c] = cnt2.get(c, 0) + 1
    steps = [
        f"{n.char('SILENT')}（{n.relic('RING_OF_THE_SNAKE')}）的初始牌组加一张{bs}，按{len(seeds2)}个不同种子开战，读第一回合手牌（{'、'.join(map(str, sorted(sz)))}张）",
        f"手里没有{bs}的局：{no_bs}局",
        f"手里没有{df}的局：{no_df}局"
        + (
            "；例如起手是" + "、".join(f"{n.card(c)}×{k}" for c, k in cnt2.items())
            if ex2
            else ""
        ),
    ]
    q = (
        f"{n.char('SILENT')}的初始牌组里加了一张{n.text('BACKSTAB')}。"
        f"第一回合手里一定有{bs}吗？一定有{df}吗？"
    )
    ans = (
        f"{bs}一定在（带「{n.kw('INNATE')}」，开战第一回合必定在手）；{df}不一定在，它没有「{n.kw('INNATE')}」，"
        f"实测{len(seeds2)}局里有{no_df}局第一回合一张{df}都没有。"
    )
    if no_bs or not no_df:
        raise GoldError("背刺对照不符合预期")
    it2 = item(
        "silent_defend",
        2,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"一定有背刺": True, "一定有防御": False},
        point=f"带「{n.kw('INNATE')}」的牌开局必在手，{df}没有这个关键词",
        user="静默猎手的防御不是开局一定在手（非固有）",
        tags=["静默猎手", "防御", "固有"],
        g=[],
    )
    it2["repro"] = [
        {
            "builder": "silent_defend",
            "scenario": {
                "mode": "build_scenario_state",
                "deck": deck,
                "relics": ["RING_OF_THE_SNAKE"],
                "seeds": f"{seeds2[0]}—{seeds2[-1]}",
            },
            "actions": [],
            "note": "",
        }
    ]
    out.append(it2)
    return out


def _aeon_intensity(seq: int) -> Record:
    """加大力度塞凋萎、加力量；凋萎留手的伤害随加大力度次数增长（能被格挡）。"""
    from datagen.knowledge.gold_v1_items import IC_ACT3_STRONG, TWO_BOSS

    n = Names()

    def mk(seed: int) -> Game | None:
        g = Game(
            "AEONGLASS_BOSS",
            character="Ironclad",
            deck=IC_ACT3_STRONG,
            relics=["BURNING_BLOOD", *TWO_BOSS],
            hp=90,
            seed=seed,
            asc=ASC,
        )
        for _ in range(8):
            if g.over:
                return None
            if g.mon()["move"] == "INCREASING_INTENSITY_MOVE":
                return (
                    g
                    if not g.hand().count("WITHER") and g.player()["hp"] > 40
                    else None
                )
            for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
                while g.playable(c):
                    g.play(c)
            g.end_turn()
        return None

    g = seek(mk, "加大力度")
    n.nodealer = f"「{n.card('WITHER')}」的"
    ag, wi = n.mon("AEONGLASS"), n.card("WITHER")
    ii = n.move("AEONGLASS", "INCREASING_INTENSITY")
    st0, it0, pst = mon_status(n, g), intent_text(n, g), player_status(n, g)
    s0 = g.mon()["powers"].get("STRENGTH", 0)
    rows = g.end_turn()
    steps = enemy_turn_lines(n, rows, "这个敌人回合：")
    added = [r for r in kinds(rows, "card_generated") if r["card"] == "WITHER"]
    s1 = g.mon()["powers"].get("STRENGTH", 0)
    for _ in range(6):
        if g.hand().count("WITHER") or g.over:
            break
        for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
            while g.playable(c):
                g.play(c)
        g.end_turn()
    if g.over or not g.hand().count("WITHER"):
        raise GoldError("没有抽到凋萎")
    g.hand().count("WITHER")
    hand2, pst2 = hand_list(n, g), player_status(n, g)
    rows2 = g.end_turn()
    selfh = [
        r
        for r in kinds(rows2, "damage")
        if r["receiver"].get("kind") == "player"
        and (r.get("dealer") or {}).get("kind") != "monster"
    ]
    _ = (hand2, pst2)
    steps.append(f"之后第一次抽到{wi}的那个回合，不打牌直接结束回合：")
    steps += [f"回合结束：{x}" for x in narrate(n, selfh)]
    per = selfh[0]["unblocked"] + selfh[0]["blocked"] if selfh else 0
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{ag}，本场它第一次出这样的意图。现在{ag}：{st0}，意图{it0}。你：{pst}。"
        f"你结束回合。这个敌人回合它往你的牌堆里塞了几张{wi}、塞在哪？它的{n.power('STRENGTH')}变成多少？"
        f"之后这些{wi}留在手里时，回合结束每张打你多少？"
    )
    piles = "、".join(sorted({PILE_ZH[r["pile"]] for r in added}))
    ans = (
        f"塞了{len(added)}张，进{piles}；它的{n.power('STRENGTH')}从{s0}变成{s1}。之后每张{wi}在回合结束时打你{per}点"
        f"（基础3点，「{ii}」每用一次所有{wi}＋3）；这是伤害，有格挡会先挡。"
    )
    return item(
        "aeonglass",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={
            "塞入张数": len(added),
            "塞入位置": piles,
            "力量": s1,
            "每张凋萎伤害": per,
        },
        point=f"「{ii}」塞凋萎、加力量，并让所有{wi}伤害＋3",
        user="永世沙漏：凋萎存在与加大力度",
        tags=["永世沙漏", "凋萎", "加大力度"],
        g=g,
        covers=["A2", "A3"],
    )
