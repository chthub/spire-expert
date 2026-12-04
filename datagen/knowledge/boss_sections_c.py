"""精英遭遇（第一幕：旧日雕像、多尼斯异鸟、异蛙寄生虫、花园幽灵鳗、鬼祟珊瑚群、骇鳗；第二幕：残杀千足虫、蜂群术士、感染棱柱；
第三幕：骑士团伙、机甲骑士、灵魂枢纽）的讲解、核对、问答与题库。"""

from __future__ import annotations

import itertools
from collections import Counter

from datagen.knowledge import terminology as T
from datagen.knowledge.boss_sections_a import SRCF, USER, _moves, _seq_check
from datagen.knowledge.boss_text import (
    CORE,
    SRC,
    A,
    Record,
    Sec,
    asc_pair,
    choice4,
    cycle_names,
    db_checks,
    mname,
    mv,
    mvq,
    seq_of,
)


def bygone(o: Record) -> Sec:
    k = "BygoneEffigy"
    sec = Sec("BYGONE_EFFIGY_ELITE", "旧日雕像", "第一幕（过度生长）", "精英")
    sh = A(o, 0)["slow_hits"]
    ok_slow = sec.check(
        "缓慢：同回合第1、2、3张打击（6点）实际伤害",
        "gamedb SLOW（每打出一张牌本回合受攻击伤害＋10%）",
        [6, 6, 7],
        [h["dmg"][0] for h in sh],
    )
    seq = _seq_check(sec, o, 0, k)
    ok_seq = sec.check(
        "沉睡 → 苏醒（＋10力量）→ 之后一直斩击",
        SRC + "act1_overgrowth.rs create_bygone_effigy_ai",
        ["INITIAL_SLEEP", "WAKE", "SLASHES", "SLASHES"],
        seq[:4],
    )
    ok_att = sec.check(
        "第1回合就打它也不会提前苏醒",
        SRC + "（无沉睡能力，按固定顺序）",
        ["INITIAL_SLEEP", "WAKE", "SLASHES"],
        A(o, 0)["attacked_moves"],
    )
    wk = A(o, 0)["moves"][f"{k}|WAKE"]["self_powers"]["STRENGTH"][1]
    db_checks(sec, o, k)
    sec.summary = "前两回合不攻击（沉睡、苏醒＋10力量），第3回合起每回合斩击；自带「缓慢」：你本回合每打出一张牌，它这回合受到的攻击伤害＋10%。"
    sec.feat(
        "缓慢：你本回合每打出一张牌，它本回合受到的攻击伤害＋10%（第3张6点的打击变7点），回合结束清零",
        SRCF,
        ok_slow,
    )
    sec.feat(
        f"固定节奏：沉睡 → 苏醒（＋{wk}力量）→ 每回合斩击；提前打它不会让它早醒",
        SRCF,
        ok_seq and ok_att,
    )
    sec.rules = [
        "缓慢（开局自带1层）：你在一个回合里每打出一张牌，它这回合受到的攻击伤害＋10%（向下取整）。例：同一回合连打3张打击，伤害依次6、6、7（第3张时已＋20%）。回合结束后加成清零。",
        f"行动：第1回合沉睡（不行动）、第2回合苏醒（获得{wk}点力量）、第3回合起每回合斩击（{asc_pair(13, 15, '点')}＋10力量）。它没有“受伤苏醒”的能力，第1回合打它也不会提前醒。",
    ]
    _moves(sec, o, k, ["INITIAL_SLEEP", "WAKE", "SLASHES"])
    sec.cycle = ["沉睡 → 苏醒 → 斩击 → 斩击 → ……"]
    sec.q(
        "slow",
        [
            "旧日雕像的缓慢是什么效果？",
            "对旧日雕像同一回合连打3张打击，伤害分别是多少？",
        ],
        "你本回合每打出一张牌，它这回合受到的攻击伤害＋10%（向下取整）；连打3张打击依次是6、6、7点。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "wake",
        ["旧日雕像什么时候开始攻击？第1回合打它能让它提前醒吗？"],
        f"第3回合起：第1回合沉睡、第2回合苏醒（＋{wk}力量）；提前打它不会改变顺序。",
        "mechanism",
    )
    sec.x(
        "slash3",
        "进阶0，旧日雕像第一次斩击（基础13点，此时有10点力量）对没有格挡的你造成多少伤害？",
        "23",
        "application",
    )
    return sec


def byrdonis(o: Record) -> Sec:
    k = "Byrdonis"
    sec = Sec("BYRDONIS_ELITE", "多尼斯异鸟", "第一幕（过度生长）", "精英")
    tr = {a: A(o, a)["territorial"] for a in (0, 10)}
    ok = sec.check(
        "领地意识：每个它自己的回合结束时＋1力量",
        "gamedb TERRITORIAL",
        [1, 2, 3, 4],
        [x[1][1] for x in tr[0]],
    )
    db_checks(sec, o, k)
    seq = _seq_check(sec, o, 0, k)
    sec.summary = "自带「领地意识」：它每个回合结束时获得1点力量，不管用什么招式；飞扑与啄击（3段）交替，啄击每段都吃到力量。"
    sec.feat("领地意识：每个它自己的回合结束时＋1力量，力量一直涨", SRCF, ok)
    sec.feat("啄击是3段攻击，每段都加力量，后期伤害涨得最快", SRCF, True)
    sec.rules = [
        "领地意识：它每个回合结束时获得1点力量（先出招、后加力量），所以第n次出招时已有n−1点力量。",
        f"飞扑与啄击交替；啄击{asc_pair(3, 4, '点')}×3段，每段都加上当前力量。",
    ]
    _moves(sec, o, k, ["SWOOP", "PECK"])
    sec.moves = [m.replace("；自身获得1点力量", "") for m in sec.moves]
    sec.moves.append("多尼斯异鸟「领地意识」（能力）：每个它自己的回合结束时＋1力量")
    sec.cycle = [cycle_names(k, seq[:2]) + " → 循环"]
    pk0 = tr[0][3]
    sec.q(
        "terr",
        ["多尼斯异鸟的领地意识是什么？"],
        "它每个回合结束时获得1点力量，与招式无关。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "peck/0",
        ["进阶0，多尼斯异鸟第4次出手（啄击）每段打你多少？"],
        f"{pk0[2][0]}点：基础3点＋已有3点力量，共3段。",
        "application",
    )
    sec.x(
        "peck/10",
        "进阶10，多尼斯异鸟第4次出手是啄击，每段伤害是多少（你无格挡无减伤）？",
        str(tr[10][3][2][0]),
        "application",
    )
    return sec


def phrog(o: Record) -> Sec:
    sec = Sec("PHROG_PARASITE_ELITE", "异蛙寄生虫", "第一幕（过度生长）", "精英")
    m0 = A(o, 0)["moves"]
    ok_inf = sec.check(
        "感染：塞3张感染进弃牌堆",
        SRC + "act1_overgrowth.rs phrog_parasite_infect_effect",
        {"INFECTION": 3},
        m0["PhrogParasite|INFECT"]["cards_total"],
    )
    sp = A(o, 0)["spawn"]
    ok_sp = sec.check(
        "死亡时召唤4只扭动虫，首回合不行动",
        SRC + "act1_overgrowth.rs（寄生物 INFESTED）",
        (4, ["SPAWNED_MOVE"], "PlayerPlayPhase"),
        (len(sp["spawned"]), sorted({x[3] for x in sp["spawned"]}), sp["phase"]),
    )
    wr = A(o, 0)["wrigglers"]
    ok_w = sec.check(
        "扭动虫之后交替污秽啃咬与扭动（＋2力量并塞1张感染）",
        "monsters/shared.rs build_infested_wriggler_ai",
        2,
        wr[1]["infections_total"] - wr[0]["infections_total"],
    )
    hp = sorted(x[2] for x in sp["spawned"])
    hp10 = sorted(x[2] for x in A(o, 10)["spawn"]["spawned"])
    ih = A(o, 0)["infection"]["hold"]
    ok_h = sec.check(
        "感染留手：回合结束受到3点伤害", "gamedb INFECTION", [3], ih["self_hits"]
    )
    db_checks(sec, o, "PhrogParasite")
    sec.summary = "它会往你弃牌堆塞「感染」（留手回合结束受3点伤害）；死后召唤4只扭动虫（首回合不行动），扭动虫也会继续塞感染——打死它不是结束。"
    sec.feat(
        "感染：塞3张感染进弃牌堆；感染不能打出，回合结束在手里受到3点伤害",
        USER,
        ok_inf and ok_h,
    )
    sec.feat(
        f"寄生物：死亡时召唤4只扭动虫（生命{hp[0]}～{hp[-1]}，进阶10为{hp10[0]}～{hp10[-1]}），召唤出的那回合不行动",
        USER,
        ok_sp,
    )
    sec.feat(
        "扭动虫：污秽啃咬与扭动交替；扭动＋2力量并往你弃牌堆塞1张感染；四只错开，两只先咬、两只先扭动",
        SRCF,
        ok_w,
    )
    sec.rules = [
        "感染（招式）：往你弃牌堆塞3张感染。感染是不能打出的状态牌，回合结束时在手里受到3点伤害。",
        f"寄生物：异蛙寄生虫死亡时召唤4只扭动虫（各{hp[0]}～{hp[-1]}生命，进阶10为{hp10[0]}～{hp10[-1]}），它们出现的那个敌人回合不行动。全部打死才胜利。",
        "扭动虫：污秽啃咬（攻击）与扭动（＋2力量、塞1张感染进弃牌堆）交替；第2、4只先扭动，第1、3只先咬。",
    ]
    _moves(sec, o, "PhrogParasite", ["INFECT", "LASH"])
    sec.moves.append(
        f"扭动虫{mvq('Wriggler', 'NASTY_BITE')}：攻击{asc_pair(6, 7, '点')}"
    )
    sec.moves.append(
        f"扭动虫{mvq('Wriggler', 'WRIGGLE')}：自身获得2点力量；塞入1张「感染」（弃牌堆）"
    )
    sec.cycle = [
        "异蛙寄生虫：感染 → 甩动 → 循环",
        "扭动虫（死后召唤）：不行动 → 污秽啃咬／扭动交替",
    ]
    sec.q(
        "death",
        ["异蛙寄生虫死后会发生什么？", "打死异蛙寄生虫战斗就结束了吗？"],
        "战斗不会结束：它的寄生物能力会召唤4只扭动虫，召唤出来那回合不行动；要把扭动虫也全部打死才胜利。",
        "mechanism",
        sample=True,
    )
    ch, ans = choice4("4只", ["2只", "3只", "6只"], 3)
    sec.x("death_x", "异蛙寄生虫死亡时召唤几只扭动虫？", ans, "choice", ch)
    sec.q(
        "infection",
        ["异蛙寄生虫塞的感染是什么效果？"],
        "不能打出；回合结束时在手里，受到3点伤害。可以被消耗。",
        "interaction",
    )
    sec.q(
        "wriggle",
        ["扭动虫的扭动做什么？"],
        "获得2点力量，并往你弃牌堆塞1张感染。",
        "mechanism",
    )
    return sec


def gardeners(o: Record) -> Sec:
    k = "PhantasmalGardener"
    sec = Sec(
        "PHANTASMAL_GARDENERS_ELITE", "花园幽灵鳗（4只）", "第一幕（暗港）", "精英"
    )
    sk = {a: A(o, a)["skittish"] for a in (0, 10)}
    amt = {a: A(o, a)["start"][0]["powers"]["SKITTISH"] for a in (0, 10)}
    ok1 = sec.check(
        "胆小层数（进阶0／10）", "gamedb SKITTISH 6／7", (6, 7), (amt[0], amt[10])
    )
    ok2 = sec.check(
        "每回合第一次被命中：先吃伤害，再获得格挡；第二击被格挡吸收",
        SRC + "act1_underdocks.rs skittish_after_damage",
        ((6, 0, 6), 6, (6, 6, 0)),
        (tuple(sk[0][0]["dmg"][0]), sk[0][0]["block"], tuple(sk[0][1]["dmg"][0])),
    )
    nx = A(o, 0)["skittish_next_turn"]
    ok3 = sec.check("下一回合第一次命中再次触发", "gamedb SKITTISH", 6, nx["after"])
    seqs = [seq_of(o, 0, i)[0][:4] for i in range(4)]
    db_checks(sec, o, k)
    sec.summary = f"4只花园幽灵鳗各带{asc_pair(6, 7, '层')}「胆小」：每回合第一张命中它的攻击牌结算完后，它获得等量格挡（这张牌照常吃满伤害），之后的攻击先打格挡。"
    sec.feat(
        f"胆小：每回合第一张命中它的攻击牌结算完后获得{asc_pair(6, 7, '点')}格挡（这张牌的全部段数照吃），之后的攻击先打格挡；每回合重置",
        SRCF,
        ok1 and ok2 and ok3,
    )
    sec.confirm.append(
        "胆小：牌面写“每回合第一次被命中时获得格挡”，引擎里多段攻击（双重打击）两段都打满，格挡在整张牌结算完后才加上。真实游戏里第二段是否会被这份格挡挡住？"
    )
    sec.feat("4只的招式错开：分别从猛晃、啃咬、甩动、变大开始，同一循环", SRCF, True)
    sec.rules = [
        f"胆小：每只每回合第一次被你的攻击牌命中，这张牌结算完后它获得{asc_pair(6, 7, '点')}格挡（双重打击这类多段牌两段都打满）；这回合之后的攻击先打格挡。下个回合重新计算。",
        "四只共用循环 啃咬 → 甩动 → 猛晃 → 变大（＋2力量，进阶10＋3），开局各自从不同位置开始，所以每回合都有攻击和加力量。",
    ]
    _moves(sec, o, k, ["BITE", "LASH", "FLAIL", "ENLARGE"])
    sec.cycle = [
        "啃咬 → 甩动 → 猛晃 → 变大 → 循环；4只开局分别从"
        + "、".join(mv(k, s[0]) for s in seqs)
        + "开始"
    ]
    sec.q(
        "skittish",
        ["花园幽灵鳗的胆小是什么？", "同一回合对同一只花园幽灵鳗打两张打击会怎样？"],
        f"每回合第一张命中它的攻击牌结算完后获得{asc_pair(6, 7, '点')}格挡：第一张打击照常6点，第二张先打在格挡上。",
        "mechanism",
        sample=True,
    )
    s10 = sk[10]
    sec.x(
        "skittish10",
        "进阶10，同一回合对同一只花园幽灵鳗连打3张打击（各6点），它一共失去多少生命？",
        str(sum(h["dmg"][0][2] for h in s10)),
        "application",
    )
    sec.q(
        "skittish0",
        ["进阶0，同一回合对同一只花园幽灵鳗连打3张打击（各6点），它失去多少生命？"],
        f"{sum(h['dmg'][0][2] for h in sk[0])}点：第1张6点后它获得6格挡，第2张全被挡，第3张6点。",
        "application",
    )
    return sec


def skulking(o: Record) -> Sec:
    k = "SkulkingColony"
    sec = Sec("SKULKING_COLONY_ELITE", "鬼祟珊瑚群", "第一幕（暗港）", "精英")
    sh = A(o, 0)["shell"]
    ok = sec.check(
        "硬化外壳：每回合最多失去20点生命（升级重锤42点只扣20）",
        "gamedb HARDENED_SHELL",
        [20, 20, 20],
        [r["hp_before"] - r["hp_after"] for r in sh[:3]],
    )
    db_checks(sec, o, k)
    seq = _seq_check(sec, o, 0, k)
    sec.summary = "自带「硬化外壳」20：它每个回合最多失去20点生命，一回合打再多也只扣20；想速杀只能多回合稳定输出。"
    sec.feat("硬化外壳20：每回合最多失去20点生命（不分进阶），超出部分无效", SRCF, ok)
    sec.feat(f"惯性：攻击并获得{asc_pair(2, 4, '点')}力量", SRCF, True)
    hp = A(o, 0)["hp"]["SkulkingColony"][0]
    hp10 = A(o, 10)["hp"]["SkulkingColony"][0]
    sec.rules = [
        f"硬化外壳：每个回合最多失去20点生命，超过的伤害被吞掉。生命{asc_pair(hp, hp10)}，至少要{-(-hp // 20)}个回合（进阶10为{-(-hp10 // 20)}个）才能打死。",
        "猛冲 → 猛冲 → 惯性（攻击＋力量）→ 穿刺戳击（2段）循环。",
    ]
    _moves(sec, o, k, ["ZOOM_MOVE", "INERTIA_MOVE", "PIERCING_STABS_MOVE"])
    sec.cycle = [cycle_names(k, seq[:4]) + " → 循环"]
    sec.q(
        "shell",
        [
            "鬼祟珊瑚群的硬化外壳是什么？",
            "对鬼祟珊瑚群一回合打出42点伤害，它掉多少血？",
        ],
        "每个回合最多失去20点生命；一回合打42点也只掉20点。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "shell_min",
        [f"进阶0的鬼祟珊瑚群生命{hp}，最少几个回合能打死？"],
        f"{-(-hp // 20)}个回合：每回合最多掉20。",
        "application",
    )
    return sec


def terror_eel(o: Record) -> Sec:
    k = "TerrorEel"
    sec = Sec("TERROR_EEL_ELITE", "骇鳗", "第一幕（暗港）", "精英")
    sr = {a: A(o, a)["shriek_run"] for a in (0, 10)}
    th = {a: A(o, a)["start"][0]["powers"]["SHRIEK"] for a in (0, 10)}
    ok1 = sec.check(
        "尖叫阈值（进阶0／10）", "gamedb SHRIEK 70／75", (70, 75), (th[0], th[10])
    )
    trig = next(r for r in sr[0] if r["next"] == "STUN_MOVE")
    ok2 = sec.check(
        "生命第一次降到阈值或以下：被击晕（那个敌人回合不行动），之后恐吓给你99层易伤",
        SRC + "act1_underdocks.rs create_terror_eel_ai",
        ("STUN_MOVE", [], "TERROR_MOVE", 99),
        (
            trig["did"],
            trig["hits"],
            sr[0][sr[0].index(trig) + 1]["did"],
            sr[0][sr[0].index(trig) + 1]["pp"]["VULNERABLE"][1],
        ),
    )
    vg = A(o, 0)["vigor"]
    ok3 = sec.check(
        "撕扯给自己6层活力，下一次撞击＋6",
        SRC + "act1_underdocks.rs terror_eel_thrash_effect",
        (6, 22),
        (vg[1][2], vg[2][1][0]),
    )
    db_checks(sec, o, k)
    sec.summary = f"自带「尖叫」{asc_pair(70, 75)}：生命第一次降到这个值或以下时被击晕（那回合不行动），醒来先用「恐吓」给你99层易伤，之后恢复攻击循环。"
    sec.feat(
        f"尖叫：生命第一次降到{asc_pair(70, 75)}或以下被击晕一回合，紧接着恐吓给你99层易伤",
        SRCF,
        ok1 and ok2,
    )
    sec.feat("撕扯：3段攻击并给自己6层活力，下一次撞击伤害＋6", SRCF, ok3)
    sec.rules = [
        f"尖叫（开局自带，阈值{asc_pair(70, 75)}）：生命第一次降到阈值或以下时，意图立即变成被击晕，那个敌人回合不行动；下一个敌人回合用恐吓：给你99层易伤（基本持续整场）；然后回到撞击、撕扯循环。只触发一次。",
        "撕扯：攻击3段并获得6层活力；活力让它下一次攻击额外＋6，撞击用掉。",
    ]
    _moves(
        sec,
        o,
        k,
        ["CRASH_MOVE", "ThrashMove"],
        {"ThrashMove": "自身获得6层活力（下一次攻击额外＋6）"},
    )
    sec.moves.append(f"骇鳗{mvq(k, 'STUN_MOVE')}：尖叫触发后的那个敌人回合不行动")
    sec.moves.append(
        f"骇鳗{mvq(k, 'TERROR_MOVE')}：不攻击；给你99层易伤（只在尖叫触发后用一次）"
    )
    sec.cycle = ["撞击 → 撕扯 → 循环；尖叫触发后：被击晕 → 恐吓 → 撞击 → 撕扯 ……"]
    t10 = next(r for r in sr[10] if r["next"] == "STUN_MOVE")
    sec.q(
        "shriek/0",
        [
            f"进阶0，骇鳗生命{trig['hp_before']}，你本回合打掉42点，它接下来两个敌人回合做什么？"
        ],
        f"生命降到{trig['hp_after']}（≤70），尖叫触发：下个敌人回合被击晕不行动，再下一个回合用恐吓给你99层易伤。",
        "application",
        sample=True,
    )
    sec.x(
        "shriek/10",
        f"进阶10，骇鳗生命{t10['hp_before']}，你本回合打掉42点后，它下一个敌人回合会攻击吗？（回答会／不会）",
        "不会",
        "application",
    )
    sec.q(
        "vigor",
        ["骇鳗撕扯之后的撞击为什么更疼？"],
        f"撕扯给它6层活力，下一次撞击额外＋6（进阶0为16＋6＝{vg[2][1][0]}）。",
        "mechanism",
    )
    sec.x(
        "vigor10",
        "进阶10，骇鳗撕扯之后紧接着的撞击（无力量）造成多少伤害？",
        str(A(o, 10)["vigor"][2][1][0]),
        "application",
    )
    return sec


def decimillipede(o: Record) -> Sec:
    sec = Sec(
        "DECIMILLIPEDE_ELITE",
        "残杀千足虫（前段、中段、后段）",
        "第二幕（蜂巢）",
        "精英",
    )
    ra = A(o, 0)["reattach"]
    ok1 = sec.check(
        "一段死亡后：下一个敌人回合死亡，再下个回合以25生命接续复活",
        SRC + "act2_hive.rs decimillipede_reattach_effect",
        (["DEAD", "REATTACH"], 25),
        ([r["did"] for r in ra[:2]], ra[1]["hp"][1]),
    )
    ww = A(o, 0)["whirlwind_all"]
    ok2 = sec.check(
        "三段在同一张牌下全部死亡即胜利",
        SRC + "act2_hive.rs（另一段存活才接续）",
        "Victory",
        ww["phase"],
    )
    ka = A(o, 0)["kill_all"]
    ok3 = sec.check(
        "每回合只打死一段时，前一段已接续复活，战斗打不完",
        "原生对局",
        "PlayerPlayPhase",
        ka["phase"],
    )
    db_checks(sec, o, "DecimillipedeSegmentFront")
    sec.summary = "三段身体各带「接续」：一段被打死后，只要还有别的段活着，就会在两回合后以25点生命复活；必须让三段在很短时间内一起死。"
    sec.feat(
        "接续：一段死后，若别的段还活着，它在下一个敌人回合躺着（死亡），再下一个敌人回合以25生命复活",
        SRCF,
        ok1,
    )
    sec.feat(
        "三段几乎同时死（例如同一张群攻打死全部）才胜利；一回合只杀一段会被不停复活",
        SRCF,
        ok2 and ok3,
    )
    sec.feat(
        "三段错开出招：开局招式互不相同，起点随机（左段从三招中随机一招，中、右段依次后移一位）；每段按扭动（2段）→ 紧缠（给你1层虚弱）→ 胀大（＋2力量）循环；复活后随机选招（不连续重复）",
        SRCF,
        True,
    )
    sec.rules = [
        "接续（每段都有）：某段生命归零后，如果还有其他段活着，它会在下一个敌人回合保持死亡，再下一个敌人回合以25点生命复活（生命上限不变）。",
        "所以必须在一段复活前把其余段也打死：实测一张旋风斩同时打死三段即战斗胜利；每回合只打死一段时，先死的那段会复活，战斗一直打不完。",
        decimillipede_openers_rule(),
    ]
    weak = [
        m["player_powers"]["WEAK"][1]
        for key, m in A(o, 0)["moves"].items()
        if key.endswith("|CONSTRICT")
        and m.get("player_powers")
        and "WEAK" in m["player_powers"]
    ]
    ok_wk = sec.check(
        "紧缠给你1层虚弱",
        SRC + "act2_hive.rs decimillipede_constrict_effect",
        1,
        weak[0] if weak else None,
    )
    _moves(
        sec,
        o,
        "DecimillipedeSegmentFront",
        ["WRITHE", "CONSTRICT", "BULK"],
        {"CONSTRICT": "给你1层虚弱" if ok_wk else ""},
    )
    sec.moves = [
        m.replace(T.segment_label("FRONT"), T.monster_name("DECIMILLIPEDE_SEGMENT") + "（每段相同）") for m in sec.moves
    ]
    sec.cycle = [
        "每段：扭动 → 紧缠 → 胀大 → 循环（开局起点随机，见上）",
        "死亡 → 死亡（躺一回合）→ 接续（25生命）→ 随机招式",
    ]
    sec.q(
        "reattach",
        ["残杀千足虫的接续是什么？", "残杀千足虫打死一段后会怎样？"],
        "只要还有别的段活着，死掉的那段在下一个敌人回合继续躺着，再下一个敌人回合以25点生命复活。",
        "mechanism",
        sample=True,
    )
    ch, ans = choice4("25点", ["满血", "10点", "原生命的一半"], 2)
    sec.x("reattach_hp", "残杀千足虫的一段接续复活时有多少生命？", ans, "choice", ch)
    sec.q(
        "win",
        ["怎样才能打赢残杀千足虫？"],
        "让三段几乎同时死亡：一段复活前把其余段也打死；同一张群攻打死全部最稳。",
        "mechanism",
    )
    return sec


def decimillipede_openers() -> list[tuple[str, ...]]:
    """三段开局招式的全部可能（左、中、右）：遭遇开始时随机抽起点 0—2，左段＝起点，中段＝起点＋1，右段＝起点＋2（模3）；
    下标 0＝扭动、1＝胀大、2＝紧缠。夹具建局（build_scenario_state）跳过这次随机，固定为起点0。"""
    order = ("WRITHE", "BULK", "CONSTRICT")
    names = [mv("DecimillipedeSegmentFront", m) for m in order]
    return [tuple(names[(r + k) % 3] for k in range(3)) for r in range(3)]


def decimillipede_openers_rule() -> str:
    combos = "、".join("（" + "、".join(c) + "）" for c in decimillipede_openers())
    left, mid, right = (T.segment_label(p) for p in ("FRONT", "MIDDLE", "BACK"))
    return (
        f"三段开局招式互不相同，起点随机：遭遇开始时随机定一个起点，{left}、{mid}、{right}的开局招式依次是"
        f"{combos}三种排列之一，各1/3；之后每段按 扭动 → 紧缠 → 胀大 循环。复活后从三招中随机选，不会连续两次用同一招。"
    )


def entomancer(o: Record) -> Sec:
    k = "Entomancer"
    sec = Sec("ENTOMANCER_ELITE", "蜂群术士", "第二幕（蜂巢）", "精英")
    hh = A(o, 0)["hive_hits"]
    ok1 = sec.check(
        "人体蜂房：每次被攻击命中塞晕眩（打击1张、双重打击2张、防御0张）",
        "gamedb PERSONAL_HIVE",
        (1, 2, 0),
        (
            hh["STRIKE_IRONCLAD"]["dazed"],
            hh["TWIN_STRIKE"]["dazed"],
            hh["defend"]["dazed"],
        ),
    )
    sp = A(o, 0)["spit"]
    ok2 = sec.check(
        "喷射信息素：蜂房1→2→3，之后不再加；力量＋1、＋1、＋2、＋2……",
        SRC + "act2_hive.rs entomancer_pheromone_spit_effect",
        ([[1, 2], [2, 3], None, None], [1, 1, 2, 2]),
        (
            [x.get("PERSONAL_HIVE") for x in sp[:4]],
            [x["STRENGTH"][1] - x["STRENGTH"][0] for x in sp[:4]],
        ),
    )
    dz = A(o, 0)["dazed"]
    ok3 = sec.check(
        "晕眩：不能打出，回合结束在手里被消耗",
        "gamedb DAZED（虚无）",
        (False, dz.get("in_hand")),
        (dz.get("playable"), dz.get("exhausted")),
    )
    db_checks(sec, o, k)
    sec.summary = "自带「人体蜂房」：它每被你的攻击命中一次（多段攻击每段都算），就往你抽牌堆塞等同蜂房层数的晕眩；喷射信息素会把蜂房从1层涨到3层，之后改为加力量。"
    sec.feat(
        "人体蜂房：每被攻击命中一次（每段）往你抽牌堆塞「蜂房层数」张晕眩；技能牌不触发",
        SRCF,
        ok1,
    )
    sec.feat("喷射信息素：蜂房＋1（最多到3）并＋1力量；蜂房满3后每次＋2力量", SRCF, ok2)
    sec.feat("晕眩不能打出，回合结束留在手里会被消耗（虚无）", SRCF, ok3)
    sec.rules = [
        "人体蜂房（开局1层）：它每被你的攻击命中一次，就往你的抽牌堆塞N张晕眩（N＝当前层数）。双重打击这样的多段攻击每段都算；技能、能力牌不触发。",
        "喷射信息素：蜂房未满3层时＋1层蜂房并＋1力量；满3层后改为＋2力量。所以越往后，每次命中塞的晕眩越多。",
        "晕眩：不能打出，有虚无——回合结束时在手里就被消耗，主要是卡手。",
    ]
    _moves(
        sec,
        o,
        k,
        ["BEES", "SPEAR", "PHEROMONE_SPIT"],
        {"PHEROMONE_SPIT": "蜂房未满3层时另加1层人体蜂房；满3层后改为＋2力量"},
    )
    sec.cycle = ["蜜——蜂——！（3点×7段，进阶10为8段）→ 矛击！ → 喷射信息素 → 循环"]
    sec.q(
        "hive",
        [
            "蜂群术士的人体蜂房是什么效果？",
            "对蜂群术士打出双重打击会塞几张晕眩（蜂房1层）？",
        ],
        "它每被攻击命中一次，就往你抽牌堆塞等于蜂房层数的晕眩；蜂房1层时双重打击两段塞2张。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "hive_skill",
        ["对蜂群术士打防御会塞晕眩吗？"],
        "不会：只有攻击命中才触发。",
        "mechanism",
    )
    sec.q(
        "spit",
        ["蜂群术士的喷射信息素做什么？"],
        "蜂房未满3层时＋1层蜂房和＋1力量；满3层后改为＋2力量。",
        "mechanism",
    )
    return sec


def prisms(o: Record) -> Sec:
    k = "InfestedPrism"
    sec = Sec("INFESTED_PRISMS_ELITE", "感染棱柱", "第二幕（蜂巢）", "精英")
    t = {a: A(o, a)["taint"] for a in (0, 10)}
    vs = (t[0]["vital"], t[10]["vital"])
    ok1 = sec.check("活力火花层数（进阶0／10）", "gamedb VITAL_SPARK 2／3", (2, 3), vs)
    ok2 = sec.check(
        "打出技能：获得等于活力火花的污染；再打一张叠加；攻击不触发",
        "codex 污染（TAINTED）",
        (2, 4, {}),
        (
            t[0]["defend"]["pp"]["TAINTED"][1],
            t[0]["defend2"]["pp"]["TAINTED"][1],
            t[0]["strike"]["pp"],
        ),
    )
    e = t[0]["enemy"]
    ok3 = sec.check(
        "污染：本回合每次受到的攻击伤害＋污染层数，随后清零",
        "gamedb TAINTED",
        (t[0]["control_hits"][0] + e["tainted"], {}),
        (e["hits"][0][0], e["pp_after"]),
    )
    ok4 = sec.check(
        "脉动：活力火花＋2（进阶10＋3）",
        SRC + "act2_hive.rs infested_prism_pulsate_effect",
        (4, 6),
        (t[0]["vital_after_pulsate"], t[10]["vital_after_pulsate"]),
    )
    db_checks(sec, o, k)
    sec.summary = f"「活力火花」{asc_pair(2, 3)}层让你所有技能牌带「污染」：每打出一张技能，你获得等量污染，本回合每次受到的攻击伤害都多这么多点；脉动还会继续加活力火花。"
    sec.feat(
        f"活力火花：你所有技能牌都带污染N（N＝活力火花层数，开局{asc_pair(2, 3)}）",
        USER,
        ok1,
    )
    sec.feat(
        "污染：打出带污染的技能时获得N层污染，本回合每次受到的攻击伤害＋层数（多张技能叠加），回合过后清零；攻击牌不触发",
        USER,
        ok2 and ok3,
    )
    sec.feat(
        f"脉动：攻击、获得{asc_pair(20, 22, '点')}格挡、活力火花＋{asc_pair(2, 3, '层')}——技能惩罚越来越重",
        SRCF,
        ok4,
    )
    sec.rules = [
        f"活力火花（开局{asc_pair(2, 3, '层')}）：你所有技能牌被侵蚀为“污染N”，N等于活力火花层数。",
        "污染：打出这样的技能牌时你获得N层污染（能力）。污染让你本回合每次受到的攻击伤害＋层数——例如打了两张防御获得4层污染，它这回合15点的刺击就变成19点；多段攻击每段都加。敌人回合结束后污染清零。",
        f"脉动：攻击，获得{asc_pair(20, 22, '点')}格挡，并让活力火花＋{asc_pair(2, 3)}层；之后每张技能的污染更多。",
    ]
    _moves(sec, o, k, ["JAB", "RADIATE", "WHIRLWIND", "PULSATE"])
    sec.cycle = ["刺击 → 辐射 → 旋风 → 脉动 → 循环"]
    sec.q(
        "vital",
        ["感染棱柱的活力火花和污染分别是什么？", "对感染棱柱打防御有什么代价？"],
        "活力火花让你所有技能牌带污染N（N＝活力火花层数）；打出带污染的技能，你获得N层污染，本回合每次受到的攻击伤害＋N，回合过后清零。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "taint/0",
        [
            "进阶0开局，你对感染棱柱打出两张防御，它这回合的刺击（15点）打你多少（不算格挡）？"
        ],
        f"{e['hits'][0][0]}点：两张防御各给2层污染共4层，每次攻击伤害＋4。",
        "application",
    )
    e10 = t[10]["enemy"]
    sec.x(
        "taint/10",
        "进阶10开局，你对感染棱柱打出两张防御（共10点格挡），它的刺击（17点）让你失去多少生命？",
        str(e10["hits"][0][2]),
        "application",
    )
    sec.q(
        "taint_attack",
        ["对感染棱柱打攻击牌会得到污染吗？"],
        "不会，污染只在技能牌上。",
        "mechanism",
    )
    sec.x(
        "pulsate",
        "进阶0，感染棱柱用过一次脉动后，你打出一张技能获得几层污染？",
        str(t[0]["defend_after_pulsate"]["TAINTED"][1]),
        "application",
    )
    return sec


def knights(o: Record) -> Sec:
    sec = Sec(
        "KNIGHTS_ELITE",
        "骑士团伙（连枷骑士、魔法骑士、幽灵骑士）",
        "第三幕（荣耀）",
        "精英",
    )
    db_ = A(o, 0)["debuffs"]
    st = db_["states"]
    hex_r = next(s["round"] for s in st if "HEX" in s["pp"])
    dmp_r = next(s["round"] for s in st if "DAMPEN" in s["pp"])
    ok_t = sec.check(
        "幽灵骑士第1回合施加恶咒、魔法骑士第2回合施加抑制",
        SRC + "act3_glory.rs（HEX、DAMPEN 招式顺序）",
        (2, 3),
        (hex_r, dmp_r),
    )
    r3 = st[2]["cards"]
    allp = [c for p in ("hand", "draw_pile", "discard_pile") for c in r3[p]]
    ok_d = sec.check(
        "抑制：所有牌堆的牌都变回未升级（打击+9→6、防御+8→5）",
        CORE + "monster_power_effects.rs dampen_after_applied",
        True,
        all(not c[1] for c in allp),
    )
    gen = db_["generated"]["anger"]
    ok_g = sec.check(
        f"抑制期间新生成的牌（{T.card_name('ANGER')}的复制）也是未升级",
        CORE + "monster_power_effects.rs（after_card_entered_combat）",
        True,
        all(not c[1] for c in gen),
    )
    ee = A(o, 0)["ethereal_end"]
    ok_e = sec.check(
        "恶咒：回合结束时手里的牌全部被消耗（虚无）",
        "gamedb HEX",
        len(ee["hand_before"]),
        sum(ee["exhausted"].values()),
    )
    ke = A(o, 0)["kill_effects"]
    ok_ks = sec.check(
        "击杀幽灵骑士后恶咒消失",
        "gamedb HEX（幽灵骑士存活时）",
        False,
        "HEX" in ke["SpectralKnight"]["pp_after"],
    )
    km = ke["MagiKnight"]
    allm = [c for p in km["after"] for c in km["after"][p]]
    ok_km = sec.check(
        "击杀魔法骑士后抑制消失，牌恢复升级（重锤+ 32→42）",
        CORE + "monster_power_effects.rs dampen_after_removed",
        (False, True),
        ("DAMPEN" in km["pp_after"], all(c[1] and c[3] == 42 for c in allm)),
    )
    seq_of(o, 0, 0)
    seq_of(o, 0, 1)
    mseq = seq_of(o, 0, 2)[0]
    db_checks(sec, o, "FlailKnight")
    db_checks(sec, o, "MagiKnight")
    db_checks(sec, o, "SpectralKnight")
    sec.summary = "幽灵骑士第1回合给你「恶咒」（你所有牌都有虚无，回合结束留在手里就被消耗），魔法骑士第2回合给你「抑制」（战斗中所有牌被降级）；分别打死施加者，对应效果立刻解除、牌恢复原状。"
    sec.feat(
        "幽灵骑士「恶咒」：它存活时你的所有牌都有虚无——回合结束时手里剩下的牌全部被消耗",
        USER,
        ok_e,
    )
    sec.feat(
        "魔法骑士「抑制」：它存活时你所有牌被降级——手牌、抽牌堆、弃牌堆都算，期间新生成的牌也是未升级",
        USER,
        ok_d and ok_g,
    )
    sec.feat(
        "击杀对应骑士后效果解除：恶咒消失（不再虚无）；抑制消失，牌恢复升级",
        USER,
        ok_ks and ok_km,
    )
    sec.feat(
        "施加时机：幽灵骑士第1个敌人回合恶咒，魔法骑士第2个敌人回合抑制", SRCF, ok_t
    )
    sec.feat(
        "连枷骑士出招随机：撞击、连枷（2段）、战争吟唱（＋3力量）不定顺序（只在开局固定撞击）",
        SRCF,
        True,
    )
    sec.rules = [
        "幽灵骑士：第1个敌人回合用恶咒——你获得恶咒，只要幽灵骑士活着，你所有牌都有虚无：回合结束时还在手里的牌会被消耗（不是进弃牌堆）。打死幽灵骑士后恶咒立即消失。",
        "魔法骑士：第2个敌人回合用抑制——只要魔法骑士活着，你战斗中所有牌（手牌、抽牌堆、弃牌堆）都按未升级结算，之后新生成或复制出的牌也一样。打死魔法骑士后抑制消失，所有牌恢复升级状态和数值。",
        f"魔法骑士循环：{cycle_names('MagiKnight', mseq[:5])} → 撞击 → ……（魔法炸弹{asc_pair(35, 40, '点')}是大招）。",
        "连枷骑士：开局撞击，之后在撞击、连枷、战争吟唱（＋3力量）之间随机出招。幽灵骑士：恶咒后在灵魂斩击、灵魂火焰（3段）之间出招。",
    ]
    _moves(
        sec,
        o,
        "SpectralKnight",
        ["HEX", "SOUL_SLASH", "SOUL_FLAME"],
        {"HEX": "你所有牌获得虚无（它存活期间）"},  # 术语扫描：非名称
    )
    sec.moves = [m.replace("给你2层恶咒；", "给你恶咒：") for m in sec.moves]
    _moves(
        sec,
        o,
        "MagiKnight",
        ["FIRST_POWER_SHIELD", "DAMPEN", "RAM", "PREP", "BOMB"],
        {"DAMPEN": "你所有牌被降级（它存活期间）"},  # 术语扫描：非名称
    )
    sec.moves = [m.replace("给你1层抑制；", "给你抑制：") for m in sec.moves]
    _moves(sec, o, "FlailKnight", ["RAM", "FLAIL", "WAR_CHANT"])
    sec.cycle = [
        "幽灵骑士：恶咒 → 灵魂斩击 → 之后斩击与火焰（不定）",
        f"魔法骑士：{cycle_names('MagiKnight', mseq[:5])} → 循环（从撞击起）",
        "连枷骑士：撞击 → 之后撞击／连枷／战争吟唱随机",
    ]
    sec.q(
        "hex",
        [
            "幽灵骑士的恶咒是什么效果？",
            "被幽灵骑士上了恶咒，回合结束时手里没打的牌会怎样？",
        ],
        "幽灵骑士活着时，你所有牌都有虚无：回合结束时还在手里的牌全部被消耗。打死幽灵骑士后恢复正常。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "dampen",
        ["魔法骑士的抑制影响哪些牌？", "魔法骑士的抑制对新生成的牌有效吗？"],
        f"你战斗中所有牌：手牌、抽牌堆、弃牌堆都被降级；它活着期间新生成的牌（如{T.card_name('ANGER')}的复制）也是未升级。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "dampen_kill",
        ["打死魔法骑士后，被抑制降级的牌会恢复吗？"],
        "会：抑制消失，所有牌立刻恢复升级后的数值。",
        "mechanism",
    )
    ch, ans = choice4(
        "恢复为升级后的42点", ["保持未升级的32点", "被消耗", "变成0费"], 0
    )
    sec.x(
        "dampen_kill_x",
        "你有一张升级重锤（42点），魔法骑士抑制期间它是未升级状态。打死魔法骑士后这张牌？",
        ans,
        "choice",
        ch,
    )
    sec.x(
        "hex_kill",
        "打死幽灵骑士之后，你回合结束时手里剩下的牌还会被消耗吗？（回答会／不会）",
        "不会",
        "mechanism",
    )
    sec.q(
        "timing",
        ["骑士团伙里恶咒和抑制分别什么时候施加？"],
        "幽灵骑士在第1个敌人回合用恶咒，魔法骑士在第2个敌人回合用抑制。",
        "mechanism",
    )
    return sec


def mecha(o: Record) -> Sec:
    k = "MechaKnight"
    sec = Sec("MECHA_KNIGHT_ELITE", "机甲骑士", "第三幕（荣耀）", "精英")
    run = A(o, 0)["run"]
    m0 = A(o, 0)["moves"]
    ok1 = sec.check(
        "喷火器：塞4张灼伤进手牌",
        SRC + "act3_glory.rs mecha_knight_flamethrower_effect",
        {"BURN": 4},
        m0[f"{k}|FLAMETHROWER"]["cards_total"],
    )
    bh = A(o, 0)["burn"]["hold"]
    ok2 = sec.check(
        "灼伤留手回合结束每张受2点伤害",
        "gamedb BURN",
        [2] * bh["copies"],
        bh["self_hits"],
    )
    wu = m0[f"{k}|WINDUP"]
    ok3 = sec.check(
        "举起蓄力：15格挡＋5力量",
        SRC + "act3_glory.rs mecha_knight_windup_effect",
        (15, 5),
        (wu["self_block"], wu["self_powers"]["STRENGTH"][1]),
    )
    seq = _seq_check(sec, o, 0, k)
    db_checks(sec, o, k)
    sec.summary = "喷火器直接把4张灼伤塞进你的手牌（不先进抽牌堆），紧接着你那回合就得处理：留在手里每张回合结束受2点伤害；随后举起蓄力＋5力量、重斩。"
    sec.feat(
        "喷火器：攻击并把4张灼伤直接塞进手牌，当回合就占手；灼伤留手每张2点伤害",
        SRCF,
        ok1 and ok2,
    )
    sec.feat("举起蓄力：15格挡＋5力量（每轮叠加），之后重斩大伤害", SRCF, ok3)
    sec.feat("开局3层人工制品；冲锋只在开局用一次", SRCF, True)
    sec.rules = [
        "喷火器：攻击，并把4张灼伤直接加入你的手牌。灼伤不能打出，回合结束时在手里每张受2点伤害，之后照常弃掉、会再被抽到。",
        "举起蓄力：获得15点格挡和5点力量（每轮叠加）；下一回合重斩。",
        "冲锋只在第1回合，之后 喷火器 → 举起蓄力 → 重斩 循环。",
    ]
    _moves(sec, o, k, ["CHARGE", "FLAMETHROWER", "WINDUP", "HEAVY_CLEAVE"])
    sec.cycle = [cycle_names(k, seq[:4]) + " → 喷火器 → ……"]
    sec.q(
        "flame",
        [
            "机甲骑士的喷火器塞的灼伤进哪里？几张？",
            "机甲骑士喷火器之后你那个回合要注意什么？",
        ],
        "4张灼伤直接进你的手牌；不能打出，回合结束时在手里每张受2点伤害。",
        "mechanism",
        sample=True,
    )
    sec.x(
        "flame_x",
        "机甲骑士喷火器之后你一张灼伤都没处理就结束回合（无格挡），灼伤让你受多少伤害？",
        "8",
        "application",
    )
    sec.q(
        "windup",
        ["机甲骑士的举起蓄力做什么？"],
        "获得15点格挡和5点力量，下一回合是重斩。",
        "mechanism",
    )
    sec.x(
        "cleave",
        "进阶0，机甲骑士第一次重斩（基础35，此前举起蓄力＋5力量）对无格挡的你造成多少伤害？",
        str(next(h for h in run if h["did"] == "HEAVY_CLEAVE")["hits"][0][1]),
        "application",
    )
    return sec


def soul_nexus(o: Record) -> Sec:
    k = "SoulNexus"
    sec = Sec("SOUL_NEXUS_ELITE", "灵魂枢纽", "第三幕（荣耀）", "精英")
    many = A(o, 0)["many_seqs"]
    no_rep = all(a != b for s in many for a, b in itertools.pairwise(s))
    ok1 = sec.check(
        "首招灵魂灼烧，之后随机且不连续重复（12个种子）",
        SRC + "act3_glory.rs create_soul_nexus_ai（CannotRepeat）",
        (True, True),
        (all(s[0] == "SOUL_BURN_MOVE" for s in many), no_rep),
    )
    second = Counter(s[1] for s in many)
    dr = A(o, 0)["drain"]
    ok2 = sec.check(
        "汲取生命：攻击并给你2层易伤、2层虚弱",
        SRC + "act3_glory.rs soul_nexus_drain_life_effect",
        (2, 2),
        (dr["pp"]["VULNERABLE"][1], dr["pp"]["WEAK"][1]),
    )
    db_checks(sec, o, k)
    sec.summary = "第1回合灵魂灼烧，之后在灵魂灼烧、大漩涡（4段）、汲取生命（攻击＋2易伤＋2虚弱）中随机选，同一招不会连续两回合出现。"
    sec.feat("出招随机但不连续重复：第1回合必为灵魂灼烧", SRCF, ok1)
    sec.feat(
        "汲取生命：攻击并给你2层易伤和2层虚弱（只是名字叫汲取，不回血）", SRCF, ok2
    )
    if len(second) == 1:
        sec.confirm.append(
            f"源码第2回合起是三招随机（不重复），但实测12个种子第2回合全是{mv(k, next(iter(second)))}；真实游戏第2回合是否也固定？"
        )
    sec.rules = [
        "第1回合固定灵魂灼烧；之后每回合在三招中随机，不会和上一招相同。",
        "汲取生命：攻击，并给你2层易伤、2层虚弱；不会给自己回血。大漩涡是4段攻击。",
    ]
    _moves(sec, o, k, ["SOUL_BURN_MOVE", "MAELSTROM_MOVE", "DRAIN_LIFE_MOVE"])
    sec.cycle = ["灵魂灼烧 → 之后三招随机、不连续重复"]
    sec.q(
        "rand",
        ["灵魂枢纽的出招规律？", "灵魂枢纽会连续两回合用同一招吗？"],
        "第1回合灵魂灼烧，之后三招随机选，但不会连续两回合用同一招。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "drain",
        ["灵魂枢纽的汲取生命会给它回血吗？"],
        f"不会：攻击{asc_pair(18, 19, '点')}，并给你2层易伤和2层虚弱。",
        "mechanism",
    )
    ch, ans = choice4(
        "2层易伤和2层虚弱", ["2层脆弱", "回复18点生命", "你失去2点力量"], 1
    )
    sec.x("drain_x", "灵魂枢纽的汲取生命除伤害外还有什么效果？", ans, "choice", ch)
    return sec


SECTIONS = [
    bygone,
    byrdonis,
    phrog,
    gardeners,
    skulking,
    terror_eel,
    decimillipede,
    entomancer,
    prisms,
    knights,
    mecha,
    soul_nexus,
]
_ = (mname,)
