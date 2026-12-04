"""第一幕首领（过度生长：仪式兽、同族小队、墨影幻灵；暗港：乐加维林族母、灵魂异鱼、瀑布巨兽）的讲解、核对、问答与题库。"""

from __future__ import annotations

from datagen.knowledge.boss_text import (
    CORE,
    SRC,
    A,
    Record,
    Sec,
    all_same,
    asc_pair,
    choice4,
    cycle_names,
    db_checks,
    describe,
    mname,
    mv,
    mvq,
    seq_of,
)

USER = "用户指出"
SRCF = "源码发现"


def _moves(
    sec: Sec,
    o: Record,
    kind: str,
    order: list[str],
    extra: dict[str, str] | None = None,
) -> None:
    extra = extra or {}
    for m in order:
        key = f"{kind}|{m}"
        sec.moves.append(
            f"{mname(kind)}"
            + describe(
                kind,
                m,
                A(o, 0)["moves"].get(key),
                A(o, 10)["moves"].get(key),
                extra.get(m, ""),
            )
        )


def _seq_check(sec: Sec, o: Record, idx: int, kind: str) -> list[str]:
    s0 = seq_of(o, 0, idx)
    s10 = seq_of(o, 10, idx)
    sec.check(
        f"{mname(kind)}只结束回合时3个种子的招式序列一致（进阶0）",
        "多种子原生对局",
        True,
        all_same(s0),
    )
    sec.check(
        f"{mname(kind)}只结束回合时3个种子的招式序列一致（进阶10）",
        "多种子原生对局",
        True,
        all_same(s10),
    )
    return s0[0]


# ---------------------------------------------------------------- 仪式兽


def ceremonial(o: Record) -> Sec:
    k = "CeremonialBeast"
    sec = Sec("CEREMONIAL_BEAST_BOSS", "仪式兽", "第一幕（过度生长）", "首领")
    plow = {
        a: A(o, a)["moves"][f"{k}|STAMP"]["self_powers"]["PLOW"][1] for a in (0, 10)
    }
    ok_amt = sec.check(
        "招式「跺地」给自己的能力「横冲直撞」层数（进阶0）",
        SRC + "act1_overgrowth.rs ceremonial_beast_stamp_effect（基础150）",
        150,
        plow[0],
    )
    ok_amt &= sec.check(
        "同上（进阶10）",
        SRC + "../ascension_scaling.rs（CeremonialBeast STAMP Plow 150→160）",
        160,
        plow[10],
    )
    runs = {a: A(o, a)["bludgeon_run"] for a in (0, 10)}
    trig = {a: next(r for r in runs[a] if r.get("next") == "STUN") for a in (0, 10)}
    ok_trig = all(
        t["powers_after"] == {}
        and t["hp_after"] <= plow[a]
        and t["hp_before"] > plow[a]
        for a, t in trig.items()
    )
    sec.check(
        "生命第一次降到阈值或以下时：失去全部力量与能力「横冲直撞」，下一招变为击晕",
        SRC + "act1_overgrowth.rs plow_after_damage",
        True,
        ok_trig,
    )
    stun_ok = all(
        next(r for r in runs[a] if r.get("enemy_did") == "STUN")["hits"] == []
        for a in (0, 10)
    )
    sec.check(
        "被击晕的那个敌人回合不行动",
        SRC + "act1_overgrowth.rs STUN（ceremonial_beast_stun_effect）",
        True,
        stun_ok,
    )
    {a: [r for r in runs[a] if r.get("enemy_did") == "PLOW"] for a in (0, 10)}
    ring = A(o, 0)["ringing"]
    ok_ring = sec.check(
        "野兽咆哮后的玩家回合只能打出1张牌",
        CORE + "monster_power_effects.rs ringing_after_applied",
        1,
        ring.get("played"),
    )
    sec.check(
        "昏眩在该玩家回合结束后消失",
        CORE + "monster_power_effects.rs ringing_after_removed",
        0,
        ring.get("after_end"),
    )
    after = {a: A(o, a)["after_stun"] for a in (0, 10)}
    seq_after = [x["move"] for x in after[0]]
    sec.check(
        "击晕后的循环（进阶0）",
        SRC + "act1_overgrowth.rs create_ceremonial_beast_ai",
        [
            "STUN",
            "BEAST_CRY",
            "STOMP",
            "CRUSH",
            "BEAST_CRY",
            "STOMP",
            "CRUSH",
            "BEAST_CRY",
        ],
        seq_after,
    )
    crush = {
        a: next(x["str"] for x in after[a] if x["move"] == "CRUSH") for a in (0, 10)
    }
    sec.check(
        "碾碎的力量（进阶0／10）",
        SRC + "../ascension_scaling.rs CRUSH 3→4",
        (3, 4),
        (crush[0][1] - crush[0][0], crush[10][1] - crush[10][0]),
    )
    passive = seq_of(o, 0, 0)[0]
    sec.check(
        "不触发时一直用招式「横冲直撞」",
        "多种子原生对局",
        ["STAMP"] + ["PLOW"] * (len(passive) - 1),
        passive,
    )
    db_checks(sec, o, k)

    p0, p10 = plow[0], plow[10]
    sec.summary = (
        f"第1回合用招式「跺地」给自己加{asc_pair(p0, p10, '层')}能力「横冲直撞」：生命第一次降到这个数值或以下时，"
        "它立刻被击晕、失去全部力量，能力随之消失，之后换成野兽咆哮→踩踏→碾碎的循环。"
    )
    sec.feat(
        f"能力「横冲直撞」（跺地给自己{asc_pair(p0, p10, '层')}）：生命第一次降到该值或以下即被击晕并失去所有力量；与招式「横冲直撞」同名，要区分",
        USER,
        ok_amt and ok_trig,
    )
    sec.feat(
        "触发前每回合都用招式「横冲直撞」（攻击并自身＋2力量），力量一直叠加",
        SRCF,
        True,
    )
    sec.feat(
        "击晕时清掉的力量包括之前招式「横冲直撞」叠的全部力量；被击晕的那个敌人回合不行动",
        SRCF,
        stun_ok,
    )
    sec.feat(
        "野兽咆哮给你1层「昏眩」：下一个玩家回合只能打出1张牌，回合结束后消失",
        SRCF,
        ok_ring,
    )
    sec.feat(
        f"之后碾碎每次自身＋{asc_pair(crush[0][1] - crush[0][0], crush[10][1] - crush[10][0], '点')}力量，循环里力量继续叠加",
        SRCF,
        True,
    )
    sec.rules = [
        (
            f"能力「横冲直撞」：第1回合招式「跺地」给自己{asc_pair(p0, p10, '层')}。它的生命第一次降到{p0}（进阶10为{p10}）或以下时立即生效："
            "失去全部力量、这个能力被移除、本来要用的招式被替换成“被击晕”——接下来的那个敌人回合它什么都不做。只触发一次。"
        ),
        "招式「横冲直撞」：能力没触发之前每回合都用它，攻击并让自己获得2点力量，所以伤害逐回合上涨2点。",
        "击晕之后进入第二套循环：野兽咆哮（给你1层昏眩：下一个玩家回合只能打出1张牌）→ 踩踏 → 碾碎（攻击并获得力量）→ 野兽咆哮……",
        "实测：打到阈值以下的那张牌结算完，意图立刻变成“击晕”，力量当场清零。",
    ]
    sec.moves.append(
        f"仪式兽「跺地」：不攻击；自身获得{asc_pair(p0, p10, '层')}能力「横冲直撞」"
    )
    _moves(sec, o, k, ["PLOW"], {"PLOW": "这是招式「横冲直撞」，不是能力"})
    am = A(o, 10)["after_stun"]
    sec.moves.append(
        f"仪式兽{mvq(k, 'BEAST_CRY')}：给你1层昏眩（该玩家回合只能打出1张牌）"
    )
    st0 = after[0][2]["hits"][0]
    st10 = am[2]["hits"][0]
    sec.moves.append(
        f"仪式兽{mvq(k, 'STOMP')}：攻击{asc_pair(st0, st10, '点')}（首次使用时，此前力量已被清零）"
    )
    sec.moves.append(
        f"仪式兽{mvq(k, 'CRUSH')}：攻击{asc_pair(after[0][3]['hits'][0], am[3]['hits'][0], '点')}；自身获得{asc_pair(crush[0][1] - crush[0][0], crush[10][1] - crush[10][0], '点')}力量"
    )
    sec.cycle = [
        "跺地 → 招式横冲直撞 → 招式横冲直撞 →……（能力触发前）",
        "能力触发 → 被击晕（不行动） → 野兽咆哮 → 踩踏 → 碾碎 → 野兽咆哮 → ……",
    ]

    # ---- 问答
    for a in (0, 10):
        t = trig[a]
        pb = t["powers_before"]
        s = f"进阶{a}"
        q_tr = (
            f"{s}，仪式兽生命{t['hp_before']}，身上有能力「横冲直撞」{pb.get('PLOW')}层、力量{pb.get('STRENGTH', 0)}点。"
            f"你打出升级重锤造成42点伤害，会发生什么？"
        )
        ans = (
            f"生命降到{t['hp_after']}，已经不高于{pb.get('PLOW')}，能力「横冲直撞」当场触发：它失去全部力量（{pb.get('STRENGTH', 0)}点）和这个能力，"
            "意图变成被击晕，下一个敌人回合不行动；之后改用野兽咆哮、踩踏、碾碎的循环。"
        )
        nt = next(r for r in runs[a] if r.get("enemy_did") == "PLOW")
        q_no = f"{s}，仪式兽生命{nt['hp_before']}，能力「横冲直撞」{plow[a]}层。你这回合打掉42点，它接下来用什么？"
        a_no = f"生命剩{nt['hp_after']}，仍高于{plow[a]}，能力不触发；它照常用招式「横冲直撞」：攻击{nt['hits'][0]}点并获得2点力量。"
        if a == 0:
            sec.q(
                f"trig/{a}",
                [
                    q_tr,
                    f"{s}仪式兽还有{t['hp_before']}血、横冲直撞能力{pb.get('PLOW')}层，一张42点的重锤打下去它会怎样？",
                ],
                ans,
                "application",
                sample=True,
            )
            sec.q(f"notrig/{a}", [q_no], a_no, "application")
        else:
            ch_t, ans_t = choice4(
                "被击晕，不行动",
                [
                    "照常用招式「横冲直撞」攻击并获得2点力量",
                    "用野兽咆哮给你昏眩，不攻击",
                    "用跺地重新获得能力「横冲直撞」",
                ],
                a,
            )
            sec.x(
                f"trig/{a}",
                q_tr + "它下一个敌人回合会做什么？",
                ans_t,
                "application",
                ch_t,
            )
            sec.x(
                f"notrig/{a}",
                f"{s}，仪式兽生命{nt['hp_before']}，能力「横冲直撞」{plow[a]}层，你本回合打掉42点。能力会触发吗？（回答会／不会）",
                "不会",
                "application",
            )
    dist = (
        "能力「横冲直撞」是仪式兽第1回合用招式「跺地」给自己加的状态，数值是触发阈值（进阶0为150、进阶10为160），"
        "生命第一次降到该值或以下时它被击晕并失去所有力量；招式「横冲直撞」是能力触发前它每回合用的攻击招式，攻击并获得2点力量。两者同名，作用完全不同。"
    )
    sec.q(
        "distinct",
        [
            "仪式兽的能力「横冲直撞」和招式「横冲直撞」有什么区别？",
            "仪式兽身上的“横冲直撞”数字和它的“横冲直撞”攻击是一回事吗？",
            "说清仪式兽两个都叫横冲直撞的东西：一个是能力，一个是招式。",
        ],
        dist,
        "distinguish",
        sample=True,
    )
    sec.q(
        "plow_amt",
        [f"进阶{a}，仪式兽的招式「跺地」给自己加多少层能力「横冲直撞」？" for a in (0,)]
        + ["仪式兽能力「横冲直撞」的阈值会随进阶变化吗？"],
        f"进阶0为{p0}层，进阶10为{p10}层（数值就是触发阈值）。",
        "number",
    )
    ch, ans = choice4(
        f"生命第一次降到{p10}或以下时被击晕并失去全部力量",
        [
            f"每回合开始时获得{p10}点格挡",
            f"受到{p10}点以上伤害时反击",
            f"每次攻击额外造成{p10}点伤害",
        ],
        1,
    )
    sec.x(
        "plow_effect/10",
        f"进阶10，仪式兽能力「横冲直撞」（{p10}层）的效果是？",
        ans,
        "choice",
        ch,
    )
    pl0 = [h[0] for h in A(o, 0)["passive_hits"] if h]
    sec.q(
        "plow_dmg/0",
        [
            "进阶0，仪式兽能力一直没触发、玩家不加格挡，它第1、2、3次招式「横冲直撞」各打多少？"
        ],
        f"依次{pl0[0]}、{pl0[1]}、{pl0[2]}点：每次招式都让它获得2点力量。",
        "application",
    )
    pl10 = [h[0] for h in A(o, 10)["passive_hits"] if h]
    sec.x(
        "plow_dmg/10",
        "进阶10，仪式兽能力一直未触发、你没有格挡，它第3次招式「横冲直撞」造成多少伤害？",
        str(pl10[2]),
        "application",
    )
    sec.q(
        "ringing",
        [
            "仪式兽用完野兽咆哮之后，你那个回合能打几张牌？",
            "昏眩是什么效果，持续多久？",
        ],
        "只能打出1张牌；昏眩在这个玩家回合结束时消失，下一个回合恢复正常。",
        "mechanism",
    )
    sec.x(
        "ringing2",
        "仪式兽野兽咆哮给你的昏眩，在你下下个回合还限制出牌吗？（回答是／否）",
        "否",
        "mechanism",
    )
    c0, _c10 = crush[0], crush[10]
    sec.q(
        "crush/0",
        ["进阶0，仪式兽被击晕之后第一次用碾碎，力量变成多少？"],
        f"{c0[1]}点：击晕时力量已清零，碾碎获得{c0[1] - c0[0]}点。",
        "application",
    )
    sec.x(
        "crush/10",
        "进阶10，仪式兽被击晕后第二次用碾碎时，碾碎结算后它的力量是多少？",
        str(after[10][6]["str"][1]),
        "application",
    )
    sec.q(
        "after_cycle",
        ["仪式兽能力「横冲直撞」触发后，招式顺序是什么？"],
        "被击晕（不行动）→ 野兽咆哮 → 踩踏 → 碾碎 → 野兽咆哮 → 踩踏 → 碾碎……",
        "cycle",
    )
    sec.q(
        "before_cycle",
        ["仪式兽在能力触发前的招式顺序？"],
        "第1回合跺地，之后每回合都是招式「横冲直撞」。",
        "cycle",
    )
    sec.samples.append(
        (
            "仪式兽能力触发前后的招式顺序？",
            "第1回合跺地，之后每回合招式「横冲直撞」；能力触发后：被击晕→野兽咆哮→踩踏→碾碎循环。",
        )
    )
    return sec


# ---------------------------------------------------------------- 同族小队


def kin(o: Record) -> Sec:
    sec = Sec(
        "THE_KIN_BOSS",
        "同族小队（同族神官＋2名同族信徒）",
        "第一幕（过度生长）",
        "首领",
    )
    kp = A(o, 0)["kill_priest"]
    ok_kill = sec.check(
        "击杀同族神官后两名信徒（爪牙）随之死亡、战斗胜利",
        CORE + "（爪牙 MINION）",
        "Victory",
        kp["phase"],
    )
    ok_kill &= sec.check(
        "同上（进阶10）",
        CORE + "（爪牙 MINION）",
        "Victory",
        A(o, 10)["kill_priest"]["phase"],
    )
    kf = A(o, 0)["kill_follower"]
    pri = [next(x[1] for x in row if x[0] == "KinPriest") for row in kf["after"]]
    ok_f = sec.check(
        "先杀一名信徒后神官循环不变",
        SRC + "act1_overgrowth.rs create_kin_priest_ai（无分支）",
        [
            "ORB_OF_WEAKNESS_MOVE",
            "BEAM_MOVE",
            "RITUAL_MOVE",
            "ORB_OF_FRAILTY_MOVE",
            "ORB_OF_WEAKNESS_MOVE",
        ],
        pri,
    )
    m0, m10 = A(o, 0)["moves"], A(o, 10)["moves"]
    fr = m0["KinPriest|ORB_OF_FRAILTY_MOVE"]["player_powers"]
    wk = m0["KinPriest|ORB_OF_WEAKNESS_MOVE"]["player_powers"]
    ok_orb = sec.check(
        "脆弱法球给你1层脆弱",
        SRC + "act1_overgrowth.rs kin_priest_orb_of_frailty_effect",
        1,
        fr["FRAIL"][1],
    )
    ok_orb &= sec.check(
        "虚弱法球给你1层虚弱",
        SRC + "act1_overgrowth.rs kin_priest_orb_of_weakness_effect",
        1,
        wk["WEAK"][1],
    )
    rit = (
        m0["KinPriest|RITUAL_MOVE"]["self_powers"]["STRENGTH"][1],
        m10["KinPriest|RITUAL_MOVE"]["self_powers"]["STRENGTH"][1],
    )
    sec.check(
        "黑暗仪式力量（进阶0／10）",
        SRC + "../ascension_scaling.rs KinPriest RITUAL 2→3",
        (2, 3),
        rit,
    )
    pdn = (
        m0["KinFollower|POWER_DANCE"]["self_powers"]["STRENGTH"][1],
        m10["KinFollower|POWER_DANCE"]["self_powers"]["STRENGTH"][1],
    )
    sec.check(
        "力量之舞力量（进阶0／10）",
        SRC + "../ascension_scaling.rs KinFollower POWER_DANCE 2→3",
        (2, 3),
        pdn,
    )
    db_checks(sec, o, "KinPriest")
    db_checks(sec, o, "KinFollower")
    s_f0 = seq_of(o, 0, 0)[0]
    s_f1 = seq_of(o, 0, 1)[0]
    _seq_check(sec, o, 2, "KinPriest")

    sec.summary = "同族神官带两名同族信徒（「爪牙」）：神官一死，信徒随之死亡，战斗直接胜利；神官的「脆弱法球」「虚弱法球」攻击时分别给你1层脆弱、1层虚弱。"
    sec.feat(
        "两名同族信徒带「爪牙」：击杀同族神官后信徒立即死亡，战斗胜利（不必打信徒）",
        SRCF,
        ok_kill,
    )
    sec.feat(
        "脆弱法球：攻击＋给你1层脆弱；虚弱法球：攻击＋给你1层虚弱（各持续你的下一个回合）",
        SRCF,
        ok_orb,
    )
    sec.feat(
        f"神官黑暗仪式＋{asc_pair(rit[0], rit[1], '点')}力量，信徒力量之舞＋{asc_pair(pdn[0], pdn[1], '点')}力量，都会一直叠加",
        SRCF,
        True,
    )
    sec.feat(
        "两名信徒错开出招：一名从力量之舞开始、另一名从快斩开始；先杀一名信徒不改变其他人的循环",
        SRCF,
        ok_f,
    )
    sec.rules = [
        "同族神官是本体，两名同族信徒带「爪牙」：神官死亡时信徒一起死亡，战斗立刻胜利。只打信徒不会结束战斗，也不会改变神官和另一名信徒的招式。",
        "脆弱法球与虚弱法球都是“攻击＋减益”：除了伤害，分别给你1层脆弱、1层虚弱，作用于你接下来那个回合。",
        f"力量来源：神官黑暗仪式＋{asc_pair(rit[0], rit[1], '点')}，信徒力量之舞＋{asc_pair(pdn[0], pdn[1], '点')}，每轮循环都叠加，拖得越久伤害越高。",
    ]
    _moves(
        sec,
        o,
        "KinPriest",
        ["ORB_OF_FRAILTY_MOVE", "ORB_OF_WEAKNESS_MOVE", "BEAM_MOVE", "RITUAL_MOVE"],
    )
    _moves(sec, o, "KinFollower", ["QUICK_SLASH", "BOOMERANG", "POWER_DANCE"])
    sec.cycle = [
        "同族神官：脆弱法球 → 虚弱法球 → 灵魂光束 → 黑暗仪式 → 循环",
        f"同族信徒：快斩 → 回旋镖 → 力量之舞 → 循环（一名从{mv('KinFollower', s_f0[0])}开始，另一名从{mv('KinFollower', s_f1[0])}开始）",
    ]

    sec.q(
        "kill_priest",
        [
            "打同族小队时，如果先把同族神官打死，两名信徒会怎样？",
            "同族神官本回合被击杀，信徒下回合用什么招式？",
        ],
        "不会再行动：信徒带爪牙，神官死亡时它们随之死亡，战斗直接胜利。",
        "mechanism",
        sample=True,
    )
    ch, ans = choice4(
        "两名信徒随之死亡，战斗胜利",
        [
            "信徒获得力量继续战斗",
            "信徒逃跑但战斗继续一回合",
            "其中一名信徒变成新的神官",
        ],
        2,
    )
    sec.x(
        "kill_priest_choice",
        "同族小队里同族神官死亡的那一刻会发生什么？",
        ans,
        "choice",
        ch,
    )
    sec.q(
        "orbs",
        [
            "同族神官的「脆弱法球」和「虚弱法球」除了伤害还有什么效果？",
            "进阶0，同族神官的脆弱法球打你一下，具体效果？",
        ],
        f"两者都是攻击{asc_pair(8, 9, '点')}：脆弱法球再给你1层脆弱，虚弱法球再给你1层虚弱，都影响你接下来那个回合。",
        "mechanism",
        sample=True,
    )
    sec.x("orb_weak", "同族神官的虚弱法球给你施加几层虚弱？", "1", "number")
    sec.q(
        "kill_follower/0",
        ["进阶0，第1回合你击杀了一名同族信徒，同族神官接下来三个回合用什么招式？"],
        "虚弱法球、灵魂光束、黑暗仪式——和不杀信徒时一样，神官的循环不受影响。",
        "application",
    )
    kf10 = A(o, 10)["kill_follower"]
    fol = [next(x for x in row if x[0] == "KinFollower") for row in kf10["after"]]
    ch_k, ans_k = choice4(
        mv("KinFollower", fol[1][1]),
        [
            mv("KinFollower", m)
            for m in ("QUICK_SLASH", "BOOMERANG", "POWER_DANCE")
            if m != fol[1][1]
        ]
        + ["黑暗仪式"],
        2,
    )
    sec.x(
        "kill_follower/10",
        "进阶10，第1回合击杀一名同族信徒后，剩下那名信徒第2次出手的招式是什么？",
        ans_k,
        "application",
        ch_k,
    )
    sec.q(
        "ritual",
        [f"进阶{a}，同族神官的黑暗仪式给它几点力量？" for a in (0,)],
        f"{rit[0]}点（进阶10为{rit[1]}点），可叠加。",
        "number",
    )
    sec.x(
        "dance/10",
        "进阶10，同族信徒的力量之舞一次获得几点力量？",
        str(pdn[1]),
        "number",
    )
    sec.q(
        "cycle",
        ["同族神官的招式循环？"],
        "脆弱法球 → 虚弱法球 → 灵魂光束 → 黑暗仪式，四回合一轮。",
        "cycle",
    )
    return sec


# ---------------------------------------------------------------- 墨影幻灵


def vantom(o: Record) -> Sec:
    k = "Vantom"
    sec = Sec("VANTOM_BOSS", "墨影幻灵", "第一幕（过度生长）", "首领")
    sl = {a: A(o, a)["slippery"] for a in (0, 10)}
    slip0 = {a: A(o, a)["start"][0]["powers"]["SLIPPERY"] for a in (0, 10)}
    ok_s = sec.check(
        "开局滑溜层数（进阶0／10）",
        "gamedb SLIPPERY 8／9；" + CORE + "monsters.rs on_spawn",
        (8, 9),
        (slip0[0], slip0[10]),
    )
    st = sl[0]["strike"]
    ok_1 = sec.check(
        "打击6点只失去1点生命、滑溜减1",
        CORE + "（滑溜 SLIPPERY）",
        (1, 1),
        (st["hp"][0] - st["hp"][1], st["slip"][0] - st["slip"][1]),
    )
    tw = sl[0]["twin"]
    ok_2 = sec.check(
        "双重打击两段各失去1点、滑溜减2",
        CORE + "（滑溜 SLIPPERY）",
        (2, 2),
        (tw["hp"][0] - tw["hp"][1], tw["slip"][0] - tw["slip"][1]),
    )
    po = sl[0]["poison"]
    ok_p = sec.check(
        "中毒结算也只失去1点并消耗1层滑溜",
        CORE + "（滑溜 SLIPPERY）",
        (1, 1),
        (
            po["hp"][0] - po["hp"][1],
            po["powers"]["SLIPPERY"][0] - po["powers"]["SLIPPERY"][1],
        ),
    )
    m0 = A(o, 0)["moves"]
    ok_w = sec.check(
        "肢解塞3张伤口",
        SRC + "act1_overgrowth.rs vantom_dismember_effect",
        {"WOUND": 3},
        m0[f"{k}|DISMEMBER"]["cards_total"],
    )
    wd = A(o, 0)["wound"]
    db_checks(sec, o, k)
    seq = _seq_check(sec, o, 0, k)

    sec.summary = (
        f"开局带{asc_pair(slip0[0], slip0[10], '层')}「滑溜」：之后每次要失去生命都只失去1点、消耗1层；"
        "多段攻击每段各算一次，中毒结算也算。"
    )
    sec.feat(
        f"滑溜{asc_pair(slip0[0], slip0[10], '层')}：每次失去生命（不论多少）只失去1点，每次消耗1层，用完后正常受伤",
        SRCF,
        ok_s and ok_1,
    )
    sec.feat("多段攻击的每一段、中毒的每次结算都各消耗1层滑溜", SRCF, ok_2 and ok_p)
    sec.feat(
        f"肢解：攻击{asc_pair(26, 30, '点')}并往你弃牌堆塞3张伤口（不能打出，可被消耗）",
        SRCF,
        ok_w,
    )
    sec.rules = [
        (
            f"滑溜：开局{asc_pair(slip0[0], slip0[10], '层')}。它每次要失去生命时只失去1点并消耗1层——6点的打击、42点的重锤都只掉1点。"
            "被格挡吸收的伤害不扣生命，不消耗滑溜（它没有格挡来源）。"
        ),
        "多段攻击每段单独计算：双重打击两段各掉1点、消耗2层。中毒结算同样只掉1点并消耗1层。",
        "滑溜耗尽后恢复正常受伤。最省的打法是用多段、低伤害的手段先把层数磨掉。",
        "肢解塞进弃牌堆的伤口：不能打出、留手无效果，只是占手牌位，可用燃烧契约等消耗。",
    ]
    _moves(sec, o, k, ["INK_BLOT", "INKY_LANCE", "DISMEMBER", "PREPARE"])
    sec.cycle = [cycle_names(k, seq[:4]) + " → 循环"]

    dr = {a: sl[a]["drain"] for a in (0, 10)}
    # 训练：进阶0 剩1层时打双重打击
    r1 = next(
        x
        for x in dr[0]
        if x["card"] == "TWIN_STRIKE" and x["hits"][0] == 1 and len(set(x["hits"])) > 1
    )
    left = r1["slip_after"] + sum(1 for h in r1["hits"] if h == 1)
    sec.q(
        "slip_last/0",
        [f"进阶0，墨影幻灵还剩{left}层滑溜，你打出一张双重打击（5点×2），它掉多少血？"],
        f"{sum(r1['hits'])}点：第一段被滑溜压成1点并用掉最后1层，第二段正常造成5点。",
        "application",
        sample=True,
    )
    seg = [x for x in dr[10] if x["card"] == "TWIN_STRIKE"]
    i = next(j for j, x in enumerate(seg) if x["slip_after"] == 0)
    before = seg[i - 1]["slip_after"] if i > 0 else None
    if before is not None and i + 1 < len(seg):
        tot = sum(seg[i]["hits"]) + sum(seg[i + 1]["hits"])
        sec.x(
            "slip_two/10",
            f"进阶10，墨影幻灵还剩{before}层滑溜，你连续打出两张双重打击（5点×2），它一共掉多少血？",
            str(tot),
            "application",
        )
    sec.q(
        "strike",
        [
            f"进阶{a}，开局对墨影幻灵打出一张打击（6点），它掉多少血？滑溜还剩几层？"
            for a in (0,)
        ],
        f"只掉1点，滑溜从{slip0[0]}层变成{slip0[0] - 1}层。",
        "application",
    )
    sec.x(
        "bludgeon/10",
        "进阶10开局，对墨影幻灵打出一张升级重锤（42点），它失去多少生命？",
        "1",
        "application",
    )
    sec.q(
        "poison",
        [
            "墨影幻灵身上有滑溜时，中毒能绕开吗？",
            "中毒结算对墨影幻灵的滑溜有什么影响？",
        ],
        "中毒绕不开滑溜：每次中毒结算也只让它失去1点生命，并消耗1层滑溜。",
        "mechanism",
    )
    ch, ans = choice4(
        "每段各只掉1点，共消耗3层",
        ["只算一次，消耗1层", "完全无效，不消耗", "第一段掉1点，其余正常"],
        3,
    )
    sec.x(
        "multi",
        "墨影幻灵有5层滑溜时，你用一张三段攻击打它，结果是？",
        ans,
        "choice",
        ch,
    )
    sec.q(
        "dismember",
        ["墨影幻灵的肢解有什么附加效果？", "肢解塞的牌进哪个牌堆？"],
        f"攻击{asc_pair(26, 30, '点')}，并往你的弃牌堆塞3张伤口。",
        "mechanism",
    )
    sec.q(
        "wound_hold",
        ["肢解塞给你的伤口留在手里结束回合会怎样？能打出吗？"],
        "不能打出，留手也没有任何效果（不掉血），只是占手牌；可以被燃烧契约之类的效果消耗掉。",
        "interaction",
    )
    if wd.get("exhaust", {}).get("exhausted"):
        sec.x(
            "wound_exhaust",
            "墨影幻灵塞给你的伤口能被燃烧契约选中消耗吗？（回答能／不能）",
            "能",
            "interaction",
        )
    sec.q(
        "cycle",
        ["墨影幻灵的招式循环？"],
        "墨迹 → 墨水长枪 → 肢解 → 准备（＋2力量），四回合一轮。",
        "cycle",
    )
    return sec


# ---------------------------------------------------------------- 乐加维林族母


def lagavulin(o: Record) -> Sec:
    k = "LagavulinMatriarch"
    sec = Sec("LAGAVULIN_MATRIARCH_BOSS", "乐加维林族母", "第一幕（暗港）", "首领")
    st = A(o, 0)["start"][0]
    ok_s = sec.check(
        "开局能力：覆甲12、沉睡3",
        "gamedb innate_powers",
        {"PLATING": 12, "ASLEEP": 3},
        st["powers"],
    )
    seq = _seq_check(sec, o, 0, k)
    ok_wake3 = sec.check(
        "不打它时前3回合沉睡，第4回合起行动",
        SRC + "act1_underdocks.rs SLEEP_CHECK",
        ["SLEEP", "SLEEP", "SLEEP", "SLASH"],
        seq[:4],
    )
    af = {a: A(o, a)["attack_from_start"] for a in (0, 10)}
    r1 = af[0][0]
    ok_wk = sec.check(
        "第1回合打到掉血：立即苏醒，覆甲与沉睡消失，本回合招式变为苏醒（不行动）",
        CORE + "hooks.rs AsleepPower damage wake（先去覆甲再去沉睡，转 WAKE_UP_MOVE）",
        ({}, "WAKE_UP_MOVE", []),
        (r1["after_play"][2], r1["after_play"][3], r1["hits"]),
    )
    bo = A(o, 0)["block_only"]
    ok_bo = sec.check(
        "只打掉格挡、不掉血时不苏醒",
        CORE + "（沉睡 ASLEEP：失去生命才苏醒）",
        ("SLEEP", bo["before"][0]),
        (bo["enemy_did"], bo["after"][0]),
    )
    sip = A(o, 0)["siphon"]
    ok_sip = sec.check(
        "灵魂汲取：你失去2力量2敏捷、它得2力量（两次累计）",
        SRC + "act1_underdocks.rs lagavulin_soul_siphon_effect",
        [{"STRENGTH": -2, "DEXTERITY": -2}, {"STRENGTH": -4, "DEXTERITY": -4}],
        [s["player"] for s in sip],
    )
    sip10 = A(o, 10)["siphon"]
    sec.check(
        "灵魂汲取进阶10数值不变",
        SRC + "act1_underdocks.rs（无进阶缩放）",
        [s["player"] for s in sip],
        [s["player"] for s in sip10],
    )
    s2 = (
        A(o, 0)["moves"][f"{k}|SLASH2"]["self_block"],
        A(o, 10)["moves"][f"{k}|SLASH2"]["self_block"],
    )
    sec.check(
        "无名称行动（攻击并获得格挡）的格挡（进阶0／10）",
        SRC + "../ascension_scaling.rs tough_block SLASH2 12→14",
        (12, 14),
        s2,
    )
    db_checks(sec, o, k)
    defb = A(o, 0)["siphon_effect"].get("defend_block")

    sec.summary = (
        "开局沉睡3回合、带12层覆甲和12点格挡；只要失去生命就立刻苏醒（那一回合不行动，覆甲随之消失）；"
        "醒来后的招式「灵魂汲取」每次让你失去2点力量和2点敏捷、自己获得2点力量，可叠加。"
    )
    sec.feat(
        "「灵魂汲取」：你失去2点力量和2点敏捷，它获得2点力量；每轮叠加（用户提到的灵魂汲取属于乐加维林族母，不是灵魂枢纽）",
        USER,
        ok_sip,
    )
    sec.feat(
        "开局沉睡3层＋覆甲12（开局已有12点格挡）；不打它时第4回合起行动",
        SRCF,
        ok_s and ok_wake3,
    )
    sec.feat(
        "只要失去生命就立即苏醒：覆甲和沉睡同时消失，被叫醒的那个敌人回合不行动；只打掉格挡不叫醒",
        SRCF,
        ok_wk and ok_bo,
    )
    sec.feat(
        f"另一个无名称的行动：攻击并获得{asc_pair(s2[0], s2[1], '点')}格挡（游戏里没有招式名）",
        SRCF,
        True,
    )
    sec.rules = [
        "开局：沉睡3层、覆甲12层，开战时身上已有12点格挡（覆甲给的）。",
        "沉睡期间它不行动。要叫醒它必须让它失去生命：伤害只打在格挡上不算。被叫醒时覆甲和沉睡一起消失，当回合招式变成“苏醒”，那个敌人回合不行动，下回合开始斩击。",
        "不去打它的话，前3个敌人回合都在沉睡，第4个回合起开始斩击循环（覆甲也在醒来时消失）。",
        f"灵魂汲取：不攻击，让你失去2点力量和2点敏捷（可以变成负数），它获得2点力量；每四回合一次，累计叠加。例如两次之后你敏捷为−4，防御（5点）只给{defb}点格挡。",
    ]
    _moves(sec, o, k, ["SLASH", "DISEMBOWEL", "SLASH2", "SOUL_SIPHON"])
    sec.cycle = [
        "沉睡（最多3回合，失去生命即醒）→ 斩击 → 开膛破肚 → 无名称的行动（攻击并获得格挡）→ 灵魂汲取 → 斩击 → ……"
    ]

    sec.q(
        "siphon",
        [
            "乐加维林族母的灵魂汲取具体做什么？",
            "灵魂汲取是哪个敌人的招式？效果是什么？",
        ],
        "乐加维林族母的招式：不攻击；你失去2点力量和2点敏捷，它获得2点力量。每次使用都叠加。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "siphon2",
        ["乐加维林族母用过两次灵魂汲取后，你的力量和敏捷各是多少（之前都是0）？"],
        "力量−4，敏捷−4；它自己累计＋4力量。",
        "application",
    )
    sec.x(
        "siphon_defend",
        "乐加维林族母已用过两次灵魂汲取（你原本没有敏捷），你打出一张防御（5点格挡）获得多少格挡？",
        str(defb),
        "application",
    )
    ch, ans = choice4("乐加维林族母", ["灵魂枢纽", "灵魂异鱼", "知识恶魔"], 0)
    sec.x(
        "siphon_owner",
        "招式「灵魂汲取」（让你失去力量与敏捷）属于哪个敌人？",
        ans,
        "choice",
        ch,
    )
    sec.q(
        "strike_sleep/0",
        ["乐加维林族母开局沉睡、有12点格挡，你打出一张打击（6点），它会醒吗？"],
        f"不会：6点全被格挡吸收（格挡剩{bo['after'][1]}），它没有失去生命，继续沉睡。",
        "application",
        sample=True,
    )
    r10 = af[10][0]
    sec.q(
        "bludgeon_wake/0",
        [
            "进阶0，第1回合对沉睡的乐加维林族母（222生命、12格挡）打出升级重锤（42点），结果如何？"
        ],
        f"格挡吸收12点，生命降到{r1['after_play'][0]}；它失去了生命，立即苏醒，覆甲与沉睡消失，这个敌人回合不行动，下回合斩击。",
        "application",
    )
    sec.x(
        "bludgeon_wake/10",
        f"进阶10，第1回合对沉睡的乐加维林族母（{r10['before'][0]}生命、{r10['before'][1]}格挡）打出42点的升级重锤，它这个敌人回合会攻击吗？（回答会／不会）",
        "不会",
        "application",
    )
    sec.q(
        "natural",
        ["一直不碰乐加维林族母，它第几个回合开始攻击？"],
        "第4个回合（前3个回合沉睡），醒来时覆甲消失。",
        "mechanism",
    )
    sec.x(
        "slash2/10",
        "进阶10，乐加维林族母在开膛破肚之后那个“攻击并获得格挡”的无名称行动，给自己多少格挡？",
        str(s2[1]),
        "number",
    )
    return sec


# ---------------------------------------------------------------- 灵魂异鱼


def soul_fysh(o: Record) -> Sec:
    k = "SoulFysh"
    sec = Sec("SOUL_FYSH_BOSS", "灵魂异鱼", "第一幕（暗港）", "首领")
    bk = {a: A(o, a)["beckon"] for a in (0, 10)}
    b0 = bk[0]
    ok_hold = sec.check(
        "呼唤留手结束回合：每张失去6点生命",
        "gamedb BECKON 牌面",
        [6] * b0["hold"]["copies"],
        b0["hold"]["self_hits"],
    )
    ok_play = sec.check(
        "呼唤花1能量可打出，进弃牌堆",
        SRC + "../cards/status/beckon.rs（无效果）",
        (True, 1, {"discard_pile": 1}),
        (b0["play"]["playable"], b0["play"].get("energy"), b0["play"].get("to")),
    )
    bb = A(o, 0)["beckon_block"]
    self_hit = [h for h in bb["hits"] if h["dealer"] == "player"]
    ok_blk = sec.check(
        "呼唤的失去生命不被格挡",
        "gamedb BECKON（失去生命）",
        (6, 0),
        (self_hit[0]["hp_loss"], self_hit[0]["blocked"]) if self_hit else None,
    )
    m0 = A(o, 0)["moves"]
    ok_c = sec.check(
        "招式呼唤塞2张、凝视塞1张呼唤",
        SRC + "act1_underdocks.rs soul_fysh_beckon_effect／gaze_effect",
        ({"BECKON": 2}, {"BECKON": 1}),
        (m0[f"{k}|BECKON"]["cards_total"], m0[f"{k}|GAZE"]["cards_total"]),
    )
    it = A(o, 0)["intangible_hit"]
    ok_it = sec.check(
        "消逝后你的下一个回合，重锤42点只造成1点",
        SRC + "act1_underdocks.rs soul_fysh_fade_effect（无实体）",
        1,
        it["hp_before"] - it["hp_after"],
    )
    ok_it2 = sec.check(
        "无实体在它下个回合结束前消失", "原生对局", 0, A(o, 0)["intangible_next"]
    )
    fade_vis = A(o, 0)["moves"][f"{k}|FADE"]["self_powers"]["INTANGIBLE"][1]
    sec.confirm.append(
        f"消逝：数据库与源码都写给自己2层无实体，引擎里到你的回合只剩{fade_vis}层，实际只保护你接下来那一个回合。真实游戏里是否也只挡一个玩家回合？"
    )
    db_checks(sec, o, k)
    seq = _seq_check(sec, o, 0, k)

    sec.summary = (
        "往你牌堆塞状态牌「呼唤」：回合结束时它还在你手里，每张让你失去6点生命（格挡挡不住）；"
        "花1点能量把它打出去就进弃牌堆、没有别的效果（之后还会再抽到）。"
    )
    sec.feat(
        "「呼唤」：回合结束时在手里，每张失去6点生命（不被格挡）；花1能量打出则进弃牌堆、无其他效果",
        USER,
        ok_hold and ok_play and ok_blk,
    )
    sec.feat(
        "招式「呼唤」塞2张（1张进抽牌堆随机位置、1张进弃牌堆），凝视再塞1张进弃牌堆；呼唤不会消耗，会在牌堆里越积越多",
        SRCF,
        ok_c,
    )
    sec.feat(
        "消逝：获得无实体，你接下来那个回合它每次受伤只掉1点", SRCF, ok_it and ok_it2
    )
    sec.feat(f"尖叫：攻击{asc_pair(13, 15, '点')}并给你3层易伤", SRCF, True)
    sec.rules = [
        "呼唤（状态牌，1费，可以打出）：回合结束时如果在你手里，每张让你失去6点生命——是“失去生命”，格挡挡不住。花1点能量打出它：进弃牌堆，没有任何其他效果。",
        "呼唤不会被打出消耗，打出后回弃牌堆，下一轮洗牌还会抽到；招式「呼唤」每次塞2张、凝视每次塞1张，越拖越多。可以用消耗类效果（如燃烧契约）永久处理。",
        "消逝：它获得无实体，在你接下来的那个回合里每次伤害都只造成1点（数据库写2层，引擎在你的回合显示1层，效果持续到它下个回合结束前）。",
        "尖叫：攻击并给你3层易伤。",
    ]
    _moves(
        sec,
        o,
        k,
        ["BECKON", "DE_GAS", "GAZE", "FADE", "SCREAM"],
        {"FADE": "自身获得无实体：你下一个回合它每次受伤只掉1点"},
    )
    sec.cycle = [cycle_names(k, seq[:5]) + " → 循环"]

    sec.q(
        "beckon_rule",
        ["灵魂异鱼塞的「呼唤」是什么牌？怎么处理？", "手里有呼唤结束回合会怎样？"],
        "状态牌，1费可打出。回合结束时还在手里，每张让你失去6点生命；花1点能量打出去，它进弃牌堆，没有其他效果。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "beckon_block",
        ["手里有一张呼唤、你有15点格挡，结束回合时呼唤造成的掉血能被格挡挡住吗？"],
        "挡不住：呼唤是失去6点生命，不消耗格挡。",
        "interaction",
        sample=True,
    )
    sec.q(
        "beckon_play",
        ["打出呼唤要花多少能量？打出后它去哪？"],
        "1点能量；打出后进弃牌堆，没有其他效果。",
        "interaction",
    )
    sec.x("beckon_cost", "灵魂异鱼的呼唤打出需要几点能量？", "1", "number")
    sec.q(
        "beckon_exhaust",
        ["呼唤能被燃烧契约消耗掉吗？消耗后还会回来吗？"],
        "能；被消耗后进消耗牌堆，本场战斗不会再出现（但它之后的招式还会塞新的）。",
        "interaction",
    )
    sec.q(
        "beckon_count",
        ["灵魂异鱼每轮循环往你牌堆里塞几张呼唤？"],
        "3张：招式「呼唤」塞2张（抽牌堆随机位置、弃牌堆各1张），凝视再塞1张进弃牌堆。",
        "mechanism",
    )
    ch, ans = choice4("1点", ["42点", "21点", "0点"], 1)
    sec.x(
        "fade_hit",
        "灵魂异鱼刚用完消逝，你在接下来的回合打出42点伤害的重锤，它掉多少血？",
        ans,
        "choice",
        ch,
    )
    sec.q(
        "fade",
        ["灵魂异鱼的消逝有什么效果？"],
        "它获得无实体：你接下来那个回合，它每次受到的伤害都只有1点。",
        "mechanism",
    )
    sec.q(
        "cycle",
        ["灵魂异鱼的招式循环？"],
        "呼唤 → 排气 → 凝视 → 消逝 → 尖叫，五回合一轮。",
        "cycle",
    )
    return sec


# ---------------------------------------------------------------- 瀑布巨兽


def waterfall(o: Record) -> Sec:
    k = "WaterfallGiant"
    sec = Sec("WATERFALL_GIANT_BOSS", "瀑布巨兽", "第一幕（暗港）", "首领")
    kills = {a: A(o, a)["kills"] for a in (0, 10)}
    k0 = kills[0][0]
    ok_inf = sec.check(
        "生命打空后不死：生命与上限变为999999999，下一招为即将爆发",
        SRC + "act1_underdocks.rs steam_eruption_death_interrupt",
        (999999999, 999999999, "ABOUT_TO_BLOW"),
        (k0["hp_after"], k0["max_hp_after"], k0["next"]),
    )
    ok_exp = all(
        x["explode_plain"]["phase"] == "Victory"
        and x["explode_plain"]["hits"][0]["dmg"] == x["steam_at_kill"]
        for a in (0, 10)
        for x in kills[a]
    )
    sec.check(
        "再下一个敌人回合爆炸：伤害＝死亡时蒸汽喷发层数，然后战斗胜利（全部击杀回合）",
        SRC + "act1_underdocks.rs waterfall_giant_about_to_blow_effect",
        True,
        ok_exp,
    )
    base = {
        a: A(o, a)["moves"][f"{k}|PRESSURIZE"]["self_powers"]["STEAM_ERUPTION"][1]
        for a in (0, 10)
    }
    sec.check(
        "增压蒸汽喷发（进阶0／10）",
        SRC + "../ascension_scaling.rs PRESSURIZE 15→20",
        (15, 20),
        (base[0], base[10]),
    )
    formula = all(
        x["steam_at_kill"] == base[a] + 3 * (x["kill_round"] - 2)
        for a in (0, 10)
        for x in kills[a]
    )
    sec.check(
        "第N回合（N≥2）击杀时蒸汽喷发＝增压值＋3×(N−2)",
        "原生对局（7个击杀回合×2进阶）",
        True,
        formula,
    )
    ew = {a: A(o, a)["explode_weak"] for a in (0, 10)}
    ok_weak = sec.check(
        "即将爆发期间给它上虚弱：爆炸伤害按虚弱×0.75",
        CORE + "（虚弱）",
        (22, 26),
        (ew[0]["hits_weak"][0], ew[10]["hits_weak"][0]),
    )
    wb = A(o, 0)["weak_before_kill"]
    ok_wb = sec.check(
        "击杀前上的虚弱在死亡时被清掉，不影响爆炸",
        SRC + "act1_underdocks.rs remove_all_powers_after_steam_eruption_death",
        (30, None),
        (
            wb["explode_tele"][0]["effective_amount"],
            wb["powers_after_kill"].get("WEAK"),
        ),
    )
    blk = [x["explode_block"] for x in kills[0] if x["explode_block"]["block"] > 0]
    ok_b: bool | None = None
    if blk:
        h = blk[0]["hits"][0]
        ok_b = sec.check(
            "爆炸可以被格挡吸收",
            CORE + "（攻击伤害）",
            min(blk[0]["block"], h["dmg"]),
            h["blocked"],
        )
    hd = k0["hit_during_about"]
    sec.check(
        "即将爆发期间继续攻击只扣999999999的生命，不会提前结束",
        "原生对局",
        (False, "PlayerPlayPhase"),
        (hd["dead"], hd["phase"]),
    )
    guns = {a: [g["tele"] for g in A(o, a)["pressure_gun"]] for a in (0, 10)}
    ok_g = sec.check(
        "压力炮每用一次伤害＋5",
        SRC + "act1_underdocks.rs waterfall_giant_pressure_gun_effect",
        ([20, 25, 30], [23, 28, 33]),
        (guns[0], guns[10]),
    )
    heal = {a: A(o, a)["siphon_heal"][0] for a in (0, 10)}
    ok_h = sec.check(
        "虹吸回血（进阶0／10）",
        SRC
        + "act1_underdocks.rs waterfall_giant_siphon_effect（ToughEnemies 15，否则10）",
        (10, 15),
        (heal[0][1] - heal[0][0], heal[10][1] - heal[10][0]),
    )
    db_checks(sec, o, k, skip=("PRESSURE_GUN",))
    seq = _seq_check(sec, o, 0, k)

    sec.summary = (
        "生命打到0时不会死：生命和上限变成999999999（界面显示无穷），下个敌人回合「即将爆发」（不行动），再下个敌人回合「爆炸」，"
        "伤害等于它死时身上的蒸汽喷发层数，然后战斗胜利；蒸汽喷发在它活着时每回合上涨，越晚击杀爆炸越疼。"
    )
    sec.feat(
        "生命为0时不立即死亡：生命／上限变为999999999，下个敌人回合即将爆发（不行动），再下个敌人回合爆炸后死亡、战斗胜利",
        USER,
        ok_inf and ok_exp,
    )
    sec.feat(
        f"爆炸伤害＝死亡时蒸汽喷发层数：增压给{asc_pair(base[0], base[10], '层')}，之后每个回合（除增压外每招）＋3；第N回合击杀＝{base[0]}+3×(N−2)",
        USER,
        formula,
    )
    sec.feat(
        "爆炸是一次攻击：即将爆发期间给它上虚弱可减为75%；击杀前上的虚弱会在它“死亡”时被清掉，不起作用",
        USER,
        ok_weak and ok_wb,
    )
    sec.feat("爆炸伤害可以被你的格挡吸收", USER, ok_b)
    sec.feat("压力炮每用一次伤害＋5（第一次20／进阶10为23）", SRCF, ok_g)
    sec.feat(
        f"虹吸：回复{asc_pair(10, 15, '点')}生命并＋3蒸汽喷发；践踏附带1层虚弱",
        SRCF,
        ok_h,
    )
    sec.rules = [
        f"蒸汽喷发：第1回合增压给自己{asc_pair(base[0], base[10], '层')}；之后践踏、撞击、虹吸、压力炮、增压攻击每招都＋3层。层数只增不减，代表“死时的爆炸伤害”。",
        "被打到0生命时不死：生命和上限都变成999999999，身上除蒸汽喷发外的增减益被清掉，意图变成“即将爆发”。在你击杀它的那个回合之后的敌人回合，它执行即将爆发（不行动、把当前蒸汽喷发层数记为爆炸伤害）；再过一个玩家回合，敌人回合执行爆炸，对你造成这么多伤害，随后它死亡，战斗胜利。",
        f"换算：在第N个玩家回合把它打死，爆炸伤害＝{base[0]}+3×(N−2)（进阶10为{base[10]}+3×(N−2)），在第N+1个敌人回合结算。",
        "爆炸本质是一次攻击：你的格挡能挡；在“即将爆发”那一回合给它上虚弱，伤害×0.75（例如30→22）。击杀之前上的虚弱会在它“死亡”时被清掉，没用。即将爆发期间再打它只是扣那999999999生命，不能提前结束。",
        "压力炮每用一次伤害＋5；虹吸回血（进阶0为10、进阶10为15）。",
        "注意：开局的「增压」（只加蒸汽喷发）和循环里的「增压」（攻击＋3蒸汽喷发）在中文里同名，英文分别是 Pressurize 和 Pressure Up。",
    ]
    _moves(
        sec,
        o,
        k,
        ["PRESSURIZE", "STOMP", "RAM", "SIPHON", "PRESSURE_GUN", "PRESSURE_UP"],
        {
            "SIPHON": f"回复{asc_pair(10, 15, '点')}生命",
            "PRESSURE_GUN": "之后每次使用伤害再＋5",
        },
    )
    sec.moves.append(
        f"瀑布巨兽{mvq(k, 'ABOUT_TO_BLOW')}：生命打空后的下一个敌人回合，不行动，记下爆炸伤害"
    )
    sec.moves.append(
        f"瀑布巨兽{mvq(k, 'EXPLODE')}：再下一个敌人回合，造成等于死亡时蒸汽喷发层数的伤害，然后死亡"
    )
    sec.cycle = [
        cycle_names(k, seq[:6]) + " → 践踏 → ……（增压只在开局用一次）",
        "生命打空 → 即将爆发 → 爆炸 → 战斗胜利",
    ]

    for a in (0, 10):
        for x in kills[a]:
            n = x["kill_round"]
            q = f"进阶{a}，你在第{n}个回合把瀑布巨兽的生命打到0，之后它爆炸会对你造成多少伤害（不考虑格挡和其他修正）？"
            train = (n % 2 == 1) == (a == 0)
            if train:
                sec.q(
                    f"explode/{a}/{n}",
                    [q],
                    f"{x['steam_at_kill']}点：它死时身上有{x['steam_at_kill']}层蒸汽喷发；第{n}个敌人回合即将爆发，第{n + 1}个敌人回合爆炸。",
                    "application",
                    sample=(a == 0 and n == 7),
                )
            else:
                sec.x(f"explode/{a}/{n}", q, str(x["steam_at_kill"]), "application")
    sec.q(
        "zero_hp",
        ["瀑布巨兽生命被打到0时会立刻死吗？", "瀑布巨兽“死”后生命显示成什么？"],
        "不会立刻死：生命和上限变成999999999（界面显示无穷），下个敌人回合即将爆发，再下个敌人回合爆炸，之后才真正死亡、战斗胜利。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "weak/0",
        [
            "进阶0，第7回合击杀瀑布巨兽，在它“即将爆发”之后的你的回合给它上虚弱，爆炸伤害变成多少？"
        ],
        f"{ew[0]['hits_weak'][0]}点：本来{ew[0]['tele_plain'][0]['amount']}点，虚弱让攻击伤害×0.75。",
        "application",
    )
    sec.x(
        "weak/10",
        f"进阶10，瀑布巨兽“即将爆发”记下的爆炸伤害是{ew[10]['tele_plain'][0]['amount']}点，你给它上了虚弱，爆炸实际伤害是多少？",
        str(ew[10]["hits_weak"][0]),
        "application",
    )
    sec.q(
        "weak_before",
        ["在瀑布巨兽生命归零之前给它上虚弱，能降低之后的爆炸伤害吗？"],
        "不能：它“死亡”时身上除蒸汽喷发外的效果都被清掉，虚弱也没了；要在即将爆发之后再上。",
        "mechanism",
    )
    ch, ans = choice4(
        "能，格挡照常吸收爆炸伤害",
        ["不能，爆炸无视格挡", "只能挡一半", "格挡会被翻倍消耗"],
        2,
    )
    sec.x("block", "瀑布巨兽的爆炸能用格挡挡吗？", ans, "choice", ch)
    sec.q(
        "block_q",
        ["瀑布巨兽爆炸的伤害能被格挡减少吗？"],
        "能：爆炸是一次攻击，格挡照常吸收。",
        "mechanism",
    )
    sec.q(
        "gun",
        ["瀑布巨兽的压力炮伤害会变吗？"],
        f"会：第一次{asc_pair(20, 23, '点')}，之后每用一次＋5。",
        "mechanism",
    )
    sec.x(
        "gun3/0",
        "进阶0，瀑布巨兽第三次使用压力炮（无力量变化）造成多少伤害？",
        str(guns[0][2]),
        "application",
    )
    sec.q(
        "siphon",
        ["瀑布巨兽的虹吸回多少血？"],
        "进阶0回10点，进阶10回15点；同时＋3蒸汽喷发。",
        "number",
    )
    return sec


SECTIONS = [ceremonial, kin, vantom, lagavulin, soul_fysh, waterfall]
