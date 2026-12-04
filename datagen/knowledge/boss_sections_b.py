"""第二、三幕首领（无厌沙虫、知识恶魔、帝皇蟹；永世沙漏、女王、实验体）的讲解、核对、问答与题库。"""

from __future__ import annotations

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
    pw,
)

# ---------------------------------------------------------------- 无厌沙虫


def insatiable(o: Record) -> Sec:
    k = "TheInsatiable"
    sec = Sec("THE_INSATIABLE_BOSS", "无厌沙虫", "第二幕（蜂巢）", "首领")
    tl = {a: A(o, a)["timeline"] for a in (0, 10)}
    sp0 = {a: tl[a][0]["after"] for a in (0, 10)}
    ok_sp = sec.check(
        "液化地面给自己的沙坑层数（进阶0／10）",
        SRC + "act2_hive.rs the_insatiable_liquify_ground_effect",
        (4, 4),
        (sp0[0], sp0[10]),
    )
    dec = [x["after"] for x in tl[0]]
    ok_dec = sec.check(
        "只结束回合时沙坑逐回合",
        CORE + "hooks.rs Sandpit countdown（敌人回合开始时−1）",
        [4, 3, 2, 1, None],
        dec,
    )
    death = (tl[0][-1]["phase"], tl[0][-1]["round"], tl[0][-1]["player_hp_after"])
    ok_death = sec.check(
        "沙坑归零：第5个敌人回合开始时玩家直接死亡（生命9999也一样）",
        CORE + "hooks.rs（Kill force=true）",
        ("Defeat", 5, 0),
        death,
    )
    ok_lz = sec.check(
        "蜥蜴尾巴不能阻止沙坑击杀",
        CORE + "hooks.rs（强制击杀不走免死判定）",
        "Defeat",
        A(o, 0)["lizard_tail"]["phase"],
    )
    m0 = A(o, 0)["moves"]
    ok_c = sec.check(
        "液化地面塞6张狂乱逃离",
        SRC + "act2_hive.rs（3张抽牌堆、3张弃牌堆）",
        {"FRANTIC_ESCAPE": 6},
        m0[f"{k}|LIQUIFY_GROUND"]["cards_total"],
    )
    pd = A(o, 0)["play_detail"]
    ok_play = sec.check(
        "打出一张狂乱逃离：沙坑＋1、花1能量、这张牌进弃牌堆且耗能变2",
        SRC + "../cards/status/frantic_escape.rs",
        (
            pd["sandpit"] + 1,
            pd["energy"] - 1,
            {"discard_pile": {"FRANTIC_ESCAPE": 1}},
            2,
        ),
        (
            pd["after"]["sandpit"],
            pd["after"]["energy"],
            pd["after"]["to"],
            max(pd["after"]["fe"]["discard_pile"]),
        ),
    )
    fr = A(o, 0)["frantic"]
    ok_hold = sec.check(
        "狂乱逃离留手结束回合：没有任何效果", "原生对局", [], fr["hold"]["self_hits"]
    )
    ok_ex = sec.check(
        "狂乱逃离可以被燃烧契约消耗", "原生对局", 1, fr["exhaust"]["exhausted"]
    )
    sv = {a: A(o, a)["survive"] for a in (0, 10)}
    rounds = {p: sv[0][p]["rounds"] for p in ("1", "2", "3")}
    sec.check(
        "基础3能量下每回合打1／2／3张狂乱逃离，最终死亡回合",
        "原生对局（每张逐次变贵）",
        ("Defeat", "Defeat", "Defeat"),
        tuple(sv[0][p]["phase"] for p in ("1", "2", "3")),
    )
    db_checks(sec, o, k)
    _seq_check(sec, o, 0, k)

    sec.summary = (
        "第1回合用「液化地面」给自己4层「沙坑」并往你牌堆塞6张「狂乱逃离」；沙坑在每个敌人回合开始时减1，"
        "减到0时你直接死亡（无视生命、格挡和免死遗物）；每打出一张狂乱逃离沙坑＋1，但那张牌本场耗能＋1。"
    )
    sec.feat(
        "沙坑计数在敌人回合开始时减1，变成0时直接强制杀死玩家（实测9999生命、蜥蜴尾巴都救不了）；只结束回合则第5个敌人回合开始时死亡",
        USER,
        ok_dec and ok_death and ok_lz,
    )
    sec.feat(
        "液化地面：自身4层沙坑（进阶0／10相同），塞6张狂乱逃离（3张洗进抽牌堆随机位置、3张进弃牌堆）",
        SRCF,
        ok_sp and ok_c,
    )
    sec.feat(
        "狂乱逃离（1费）：打出后沙坑＋1、这张牌本场耗能＋1，进弃牌堆（不消耗），之后还能再抽到再打；留在手里没有任何效果；可被消耗",
        SRCF,
        ok_play and ok_hold and ok_ex,
    )
    sec.feat(
        f"基础3能量下沙坑不能无限续：每张牌越打越贵，实测每回合尽量打，最多撑到第{max(rounds.values())}个回合左右",
        SRCF,
        True,
    )
    sec.feat("沙坑在沙虫自己身上；在沙坑归零前打死沙虫即胜利", SRCF, True)
    sec.rules = [
        "第1个敌人回合：液化地面——给自己4层沙坑（进阶0和10相同），往你牌堆塞6张狂乱逃离：3张洗进抽牌堆随机位置，3张进弃牌堆。这一招只用一次。",
        "沙坑：每个敌人回合开始时（在它出招之前）减1；减到0的那一刻你直接死亡，不看生命和格挡，蜥蜴尾巴之类的免死效果也不触发。什么都不做的话，第2、3、4个敌人回合开始时分别变成3、2、1，第5个敌人回合开始时归零。",
        "狂乱逃离（状态牌，初始1费，可打出）：打出后沙坑＋1，这张牌本场战斗耗能＋1（1→2→3……），然后进弃牌堆。留在手里结束回合没有任何效果；可以被消耗掉。",
        "因此每回合打1张狂乱逃离能让沙坑不降；但每张牌越打越贵，基础3能量下最多撑二十来个回合，本质上是在限时内打死它（它的生命 321，进阶10为341）。",
        "计算口诀：下回合敌人回合开始后的沙坑 = 当前沙坑 + 本回合打出的张数 − 1；结果为0就死。",
    ]
    _moves(
        sec,
        o,
        k,
        ["LIQUIFY_GROUND", "THRASH_1", "LUNGING_BITE", "SALIVATE"],
        {"LIQUIFY_GROUND": "自身获得4层沙坑"},
    )
    sec.cycle = [
        "液化地面（只用一次），之后四招一轮：撕扯 → 前扑啃咬 → 分泌唾液 → 撕扯 → 循环"
    ]

    # 应用题：从“每回合打 k 张”的对局里取连续两回合（沙坑起点、打出张数、下回合结果均为引擎实测）
    uniq: dict[tuple[int, int, int], int] = {}
    for a in (0, 10):
        for per in ("1", "2", "3"):
            plays = sv[a][per]["plays"]
            for i in range(1, len(plays)):
                n, _costs, after = plays[i]
                if plays[i - 1][2] is None or n == 0:
                    continue
                uniq.setdefault((a, plays[i - 1][2] - 1, n), after - 1)
    for j, ((a, start, n), nxt) in enumerate(sorted(uniq.items())):
        sit = f"sandpit/{a}/{start}/{n}"
        q = f"进阶{a}，无厌沙虫的沙坑现在是{start}，你本回合打出{n}张狂乱逃离后结束回合，下一个敌人回合开始后沙坑是多少？"
        ans = f"{nxt}：打出{n}张后变成{start + n}，敌人回合开始时减1。"
        if j % 3 == 2:
            sec.x(sit, q, str(nxt), "application")
        else:
            sec.q(sit, [q], ans, "application", sample=(j == 0))
    for a in (0, 10):
        plays = sv[a]["1"]["plays"]
        drop = next(
            i
            for i in range(1, len(plays))
            if plays[i][0] == 0 and plays[i - 1][2] is not None
        )
        start = plays[drop - 1][2] - 1
        q = (
            f"进阶{a}，无厌沙虫的沙坑现在是{start}，你本回合没有打出狂乱逃离（手里的都太贵或没抽到），"
            f"之后也一直打不出，你会在第几个敌人回合开始时被沙坑杀死（从下一个敌人回合算第1个）？"
        )
        if a == 0:
            sec.q(
                f"drop/{a}",
                [q],
                f"第{start}个：沙坑每个敌人回合开始时减1，{start}次后归零。",
                "application",
            )
        else:
            sec.x(f"drop/{a}", q, str(start), "application")
    sec.q(
        "death",
        [
            "无厌沙虫的沙坑减到0会怎样？",
            "沙坑归零时我有很多格挡和生命，能活下来吗？",
            "带着蜥蜴尾巴能扛过沙坑归零吗？",
        ],
        "你直接死亡：沙坑在敌人回合开始时减到0的那一刻强制击杀你，不看生命和格挡，蜥蜴尾巴等免死效果也不触发，所以多少血、多少格挡都活不下来。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "passive_death",
        ["打无厌沙虫，一张狂乱逃离都不打，你会在什么时候死？"],
        "第5个敌人回合开始时：沙坑4→3→2→1→0，归零即死，沙虫还没出招。",
        "mechanism",
    )
    sec.x(
        "passive_death_x",
        "对无厌沙虫一张狂乱逃离都不打、只结束回合，你在第几个敌人回合开始时被沙坑杀死？",
        "5",
        "mechanism",
    )
    sec.q(
        "fe_play",
        ["狂乱逃离打出后会发生什么？", "狂乱逃离耗能怎么变？打出后去哪？"],
        "沙坑＋1；这张牌本场耗能＋1（第一次1费，之后2费、3费……）；打出后进弃牌堆，不会被消耗，之后还会抽到。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "fe_cost",
        ["一张狂乱逃离已经打过两次了，现在它耗能多少？"],
        "3：初始1费，每打出一次耗能＋1。",
        "application",
    )
    sec.x(
        "fe_cost_x",
        "一张狂乱逃离已经被打出过一次，它现在的耗能是多少？",
        "2",
        "application",
    )
    sec.q(
        "fe_hold",
        ["狂乱逃离留在手里结束回合会怎样？"],
        "什么都不会发生：不掉血，也不改变沙坑，正常弃掉。",
        "interaction",
    )
    ch, ans = choice4("什么都不会发生", ["失去3点生命", "沙坑减1", "沙坑加1"], 0)
    sec.x("fe_hold_x", "回合结束时狂乱逃离还在手里，会怎样？", ans, "choice", ch)
    sec.q(
        "fe_exhaust",
        ["能用燃烧契约消耗掉狂乱逃离吗？"],
        "能；被消耗后它进消耗牌堆，本场不再出现（也就少了一张能续沙坑的牌）。",
        "interaction",
    )
    sec.q(
        "infinite",
        ["每回合打一张狂乱逃离，能永远不被沙坑杀死吗？"],
        f"不能（基础3能量）：沙坑能保持不降，但每张狂乱逃离每打一次贵1点，6张都变得太贵后沙坑开始下降；实测尽量打也只能撑到第{max(rounds.values())}个回合左右。",
        "mechanism",
    )
    sec.q(
        "liquify",
        ["无厌沙虫的液化地面塞几张狂乱逃离、进哪里？"],
        "6张：3张洗进抽牌堆的随机位置，3张进弃牌堆；同时给自己4层沙坑。",
        "mechanism",
    )
    sec.x("liquify_n", "无厌沙虫的液化地面一共往你牌堆塞几张狂乱逃离？", "6", "number")
    sec.q(
        "sandpit_owner",
        ["沙坑是加在谁身上的能力？"],
        "在无厌沙虫身上，它是倒计时；打死沙虫就不会被沙坑杀死。",
        "mechanism",
    )
    return sec


# ---------------------------------------------------------------- 知识恶魔


def knowledge(o: Record) -> Sec:
    k = "KnowledgeDemon"
    sec = Sec("KNOWLEDGE_DEMON_BOSS", "知识恶魔", "第二幕（蜂巢）", "首领")
    cu = {a: A(o, a)["curse"] for a in (0, 10)}
    ch0 = cu[0]["0"]["choices"]
    ok_opt = sec.check(
        "三次诅咒的选项",
        SRC + "act2_hive.rs knowledge_demon_curse_of_knowledge_effect",
        [
            ["DISINTEGRATION", "MIND_ROT"],
            ["DISINTEGRATION", "SLOTH_STATUS"],
            ["DISINTEGRATION", "WASTE_AWAY"],
        ],
        ch0,
    )
    turns = [
        i + 1
        for i, r in enumerate(cu[0]["0"]["rows"])
        if r["did"] == "CURSE_OF_KNOWLEDGE"
    ]
    ok_turn = sec.check(
        "诅咒出现在第1、5、9回合，之后不再出现",
        SRC + "act2_hive.rs CURSE_CHECK（计数<3）",
        [1, 5, 9],
        turns,
    )
    dis = [
        r["powers"].get("DISINTEGRATION")
        for r in cu[0]["0"]["rows"]
        if r["did"] == "CURSE_OF_KNOWLEDGE"
    ]
    ok_dis = sec.check(
        "连选瓦解：层数 6、13、21", "引擎（瓦解 6／7／8）", [6, 13, 21], dis
    )
    r1 = cu[0]["1"]["rows"]
    eff = (r1[0]["hand"], r1[4]["playable"], r1[8]["energy"])
    ok_eff = sec.check(
        "选另一项：心灵腐化手牌4张、懒惰最多打3张、衰朽能量2",
        "引擎（心灵腐化／懒惰／衰朽）",
        (4, 3, 2),
        eff,
    )
    db = A(o, 0)["disint_block"]
    ok_blk = sec.check(
        "瓦解的伤害可以被格挡吸收",
        "原生对局（15格挡先吸收6点瓦解）",
        9,
        db["hits"][0]["blocked"],
    )
    po = {a: A(o, a)["ponder"] for a in (0, 10)}
    ok_h = sec.check(
        "思考回复30生命（进阶0／10）",
        SRC + "act2_hive.rs knowledge_demon_ponder_effect",
        (30, 30),
        (
            po[0][0]["hp_after"] - po[0][0]["hp_before"],
            po[10][0]["hp_after"] - po[10][0]["hp_before"],
        ),
    )
    pstr = (po[0][0]["str"], po[10][0]["str"])
    sec.check(
        "思考力量（进阶0／10）",
        SRC + "../ascension_scaling.rs PONDER 2→3",
        (2, 3),
        pstr,
    )
    db_checks(sec, o, k)
    seq = _seq_check(sec, o, 0, k)

    sec.summary = (
        "第1、5、9回合用「知识的诅咒」让你二选一：一边恒为瓦解（连选依次加6、7、8层，回合结束受到等量伤害），"
        "另一边依次是心灵腐化（每回合少抽1张）、懒惰（每回合最多打3张牌）、衰朽（每回合少1能量）；选项只给能力，不进牌组。"
    )
    sec.feat(
        "知识的诅咒第1、5、9回合各一次，共3次：选项一恒为瓦解（层数6、7、8依次叠加），选项二依次为心灵腐化、懒惰、衰朽；不进牌组",
        USER,
        ok_opt and ok_turn and ok_dis,
    )
    sec.feat(
        "选另一项的实际效果：心灵腐化每回合少抽1张、懒惰每回合最多打出3张牌、衰朽每回合少1点能量，都持续整场",
        SRCF,
        ok_eff,
    )
    sec.feat("瓦解在你回合结束时造成伤害，能被格挡吸收", SRCF, ok_blk)
    sec.feat(
        f"思考：攻击＋回复30生命＋{asc_pair(pstr[0], pstr[1], '点')}力量（满血时回血无效）",
        SRCF,
        ok_h,
    )
    sec.rules = [
        "知识的诅咒：不攻击，弹出二选一。第1次（第1回合）：瓦解 或 心灵腐化；第2次（第5回合）：瓦解 或 懒惰；第3次（第9回合）：瓦解 或 衰朽。三次之后不再用。",
        "选瓦解：获得瓦解，三次分别＋6、＋7、＋8层（全选累计21）。瓦解在你每个回合结束时对你造成等于层数的伤害——是伤害，格挡能挡。",
        "选另一项：心灵腐化＝每回合少抽1张；懒惰＝每回合最多打出3张牌；衰朽＝每回合少获得1点能量。都持续到战斗结束。",
        "这四个名字在游戏里也是牌，但只是选择屏上的选项，选中后给你对应能力，不进牌组。",
        f"思考：攻击并回复30点生命、获得{asc_pair(pstr[0], pstr[1], '点')}力量；每轮叠加力量。",
    ]
    _moves(
        sec,
        o,
        k,
        ["CURSE_OF_KNOWLEDGE", "SLAP", "KNOWLEDGE_OVERWHELMING", "PONDER"],
        {"CURSE_OF_KNOWLEDGE": "让你二选一（见上）", "PONDER": "回复30点生命"},  # 术语扫描：非名称
    )
    sec.moves[0] = (
        "知识恶魔「知识的诅咒」：不攻击；让你在瓦解和另一项之间二选一（见上）"
    )
    sec.cycle = [
        cycle_names(k, seq[:4])
        + " → 知识的诅咒（共3次，第1、5、9回合）→ ……；三次用完后：抽打 → 知识过载 → 思考 → 抽打……"
    ]

    sec.q(
        "curse_rule",
        [
            "知识恶魔的知识的诅咒怎么运作？",
            "知识恶魔每隔几回合让你二选一？选项是什么？",
        ],
        "第1、5、9回合各一次：一个选项恒为瓦解（三次分别6、7、8层），另一个依次为心灵腐化、懒惰、衰朽。选中只给能力，不进牌组；三次后不再出现。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "dis_total",
        ["三次知识的诅咒都选瓦解，瓦解一共多少层？"],
        "21层（6＋7＋8），每个回合结束受到21点伤害（可被格挡）。",
        "application",
    )
    sec.x(
        "dis_two",
        "知识恶魔的前两次诅咒都选瓦解，此时瓦解是多少层？",
        "13",
        "application",
    )
    sec.q(
        "second_opt",
        ["知识恶魔第二次知识的诅咒，另一个选项是什么？效果？"],
        "懒惰：每回合最多只能打出3张牌，持续整场。",
        "mechanism",
    )
    ch, ans = choice4(
        "衰朽：每回合少获得1点能量",
        [
            "心灵腐化：每回合少抽1张牌",
            "懒惰：每回合最多打3张牌",
            "瓦解：回合结束受到8点伤害",
        ],
        3,
    )
    sec.x(
        "third_opt",
        "知识恶魔第三次知识的诅咒里，瓦解之外的另一个选项是什么？",
        ans,
        "choice",
        ch,
    )
    sec.q(
        "mindrot",
        ["第一次诅咒选了心灵腐化，之后每回合抽几张牌（没有其他抽牌效果）？"],
        "4张（少抽1张）。",
        "application",
    )
    sec.x(
        "wasteaway",
        "你选了衰朽、没有其他能量效果，之后每回合有几点能量？",
        "2",
        "application",
    )
    sec.q(
        "dis_block",
        ["瓦解造成的伤害能被格挡挡住吗？"],
        "能：瓦解在你回合结束时造成伤害，先扣格挡。",
        "mechanism",
    )
    sec.q(
        "not_deck",
        ["选了心灵腐化之后，牌组里会多一张心灵腐化吗？"],
        "不会：它只是诅咒选择屏上的选项，选中后给你同名能力，不进牌组。",
        "mechanism",
    )
    sec.q(
        "ponder",
        ["知识恶魔的思考有什么效果？"],
        f"攻击{asc_pair(11, 13, '点')}，回复30点生命，并获得{asc_pair(pstr[0], pstr[1], '点')}力量。",
        "mechanism",
    )
    sec.x(
        "ponder_heal",
        f"知识恶魔生命{po[10][0]['hp_before']}时用了思考，回血后生命是多少？",
        str(po[10][0]["hp_after"]),
        "application",
    )
    sec.q(
        "after3",
        ["知识恶魔用完三次诅咒后的循环？"],
        "抽打 → 知识过载 → 思考 → 抽打……，不再用知识的诅咒。",
        "cycle",
    )
    return sec


# ---------------------------------------------------------------- 帝皇蟹


def kaiser(o: Record) -> Sec:
    sec = Sec("KAISER_CRAB_BOSS", "帝皇蟹（碾碎爪＋火箭）", "第二幕（蜂巢）", "首领")
    pp = A(o, 0)["player_start_powers"]
    ok_s = sec.check("开局你身上有遭到包围", "gamedb SURROUNDED", {"SURROUNDED": 1}, pp)
    f0 = A(o, 0)["facing"]
    hit = {t: {d.split(":")[1]: v for d, v in f0[t]["hits"]} for t in f0}
    ok_face = sec.check(
        "不出牌时碾碎爪在你背后（撕扯12→18）",
        CORE + "（后方攻击／遭到包围 ×1.5）",
        18,
        hit["none"]["Crusher"],
    )
    ok_turn = sec.check(
        "打火箭后碾碎爪在背后；打碾碎爪后火箭在背后",
        CORE + "（打出有目标的牌改变朝向）",
        (18, 3, 12, 4),
        (
            hit["Rocket"]["Crusher"],
            hit["Rocket"]["Rocket"],
            hit["Crusher"]["Crusher"],
            hit["Crusher"]["Rocket"],
        ),
    )
    rg = {a: A(o, a)["crab_rage"] for a in (0, 10)}
    other = rg[0]["Rocket"]["other"]
    ok_rage = sec.check(
        "杀掉火箭后碾碎爪获得6力量与99格挡",
        "gamedb CRAB_RAGE",
        (6, True),
        (other[3].get("STRENGTH", 0) - 2, other[2] >= 99),
    )
    o2 = rg[0]["Crusher"]["other"]
    ok_rage2 = sec.check(
        "杀掉碾碎爪后火箭获得6力量与99格挡",
        "gamedb CRAB_RAGE",
        (6, 99),
        (o2[3].get("STRENGTH", 0) - 2, o2[2]),
    )
    m0, _m10 = A(o, 0)["moves"], A(o, 10)["moves"]
    bs = m0["Crusher|BUG_STING"]["player_powers"]
    ok_bs = sec.check(
        "虫蛰给你2层虚弱和2层脆弱",
        SRC + "act2_hive.rs crusher_bug_sting_effect",
        (2, 2),
        (bs["WEAK"][1], bs["FRAIL"][1]),
    )
    db_checks(sec, o, "Crusher")
    db_checks(sec, o, "Rocket")
    s0 = _seq_check(sec, o, 0, "Crusher")
    s1 = _seq_check(sec, o, 1, "Rocket")

    sec.summary = (
        "碾碎爪在左、火箭在右，你开局带「遭到包围」：在你背后的那只攻击伤害×1.5，打出带目标的牌会转身面向目标；"
        "其中一只死掉，另一只立刻获得6点力量和99点格挡（蟹之怒）。"
    )
    sec.feat(
        "遭到包围：你背后那只钳子攻击伤害×1.5；开局背对碾碎爪；打出有目标的牌（或药水）就转身面向目标",
        SRCF,
        ok_s and ok_face and ok_turn,
    )
    sec.feat(
        "蟹之怒：一只死亡时另一只立即获得6点力量和99点格挡", SRCF, ok_rage and ok_rage2
    )
    sec.feat("虫蛰：攻击两段并给你2层虚弱、2层脆弱", SRCF, ok_bs)
    sec.feat("火箭「重新充能」回合不行动；激光是全场最高的单次伤害", SRCF, True)
    sec.rules = [
        "站位：碾碎爪在左、火箭在右。你开局有「遭到包围」，并面向火箭——此时碾碎爪在你背后。",
        "后方攻击：在你背后的那只造成的攻击伤害×1.5（向下取整）。每次打出指定目标的牌或药水，你就转身面向那个目标，另一只变成在背后。例：打火箭后碾碎爪的撕扯12→18；打碾碎爪后火箭的瞄准十字3→4。",
        "蟹之怒：一只死亡时，另一只立即获得6点力量和99点格挡。",
        f"碾碎爪循环：{cycle_names('Crusher', s0[:5])}。火箭循环：{cycle_names('Rocket', s1[:5])}。",
    ]
    _moves(
        sec,
        o,
        "Crusher",
        ["THRASH", "ENLARGING_STRIKE", "BUG_STING", "ADAPT", "GUARDED_STRIKE"],
    )
    _moves(
        sec,
        o,
        "Rocket",
        [
            "TARGETING_RETICLE_MOVE",
            "PRECISION_BEAM_MOVE",
            "CHARGE_UP_MOVE",
            "LASER_MOVE",
            "RECHARGE_MOVE",
        ],
        {"RECHARGE_MOVE": "本回合不行动"},
    )
    sec.moves = [
        m.replace("攻击", "攻击（基础值，在背后时×1.5）", 1) if i == 0 else m
        for i, m in enumerate(sec.moves)
    ]
    sec.cycle = [
        f"碾碎爪：{cycle_names('Crusher', s0[:5])} → 循环",
        f"火箭：{cycle_names('Rocket', s1[:5])} → 循环",
    ]

    sec.q(
        "facing",
        [
            "帝皇蟹战斗里“遭到包围”是什么意思？",
            "打帝皇蟹时为什么有一只钳子打得特别疼？",
        ],
        "你开局有遭到包围：在你背后的那只钳子攻击伤害×1.5。打出指定目标的牌会转身面向目标，另一只就到了背后。开局你面向火箭，碾碎爪在背后。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "face_rocket/0",
        ["进阶0第1回合，你用打击打了火箭，碾碎爪的撕扯（基础12）打你多少？"],
        "18点：碾碎爪在你背后，伤害×1.5。",
        "application",
    )
    h10 = {
        t: {d.split(":")[1]: v for d, v in A(o, 10)["facing"][t]["hits"]}
        for t in ("Crusher",)
    }
    sec.x(
        "face_crusher/10",
        "进阶10第1回合，你用打击打了碾碎爪，火箭的瞄准十字（基础4）打你多少？",
        str(h10["Crusher"]["Rocket"]),
        "application",
    )
    sec.q(
        "rage",
        ["帝皇蟹的一只钳子死了，另一只会怎样？"],
        "另一只触发蟹之怒：立即获得6点力量和99点格挡。",
        "mechanism",
        sample=True,
    )
    rr = rg[10]["Rocket"]["other"]
    sec.x(
        "rage/10",
        f"进阶10，碾碎爪已有{rr[3].get('STRENGTH', 0) - 6}点力量时火箭被打死，碾碎爪的力量变成多少？",
        str(rr[3].get("STRENGTH", 0)),
        "application",
    )
    sec.q(
        "bug_sting",
        ["碾碎爪的虫蛰有什么效果？"],
        f"攻击{asc_pair(6, 7, '点')}×2段，并给你2层虚弱和2层脆弱。",
        "mechanism",
    )
    ch, ans = choice4(
        "打出以碾碎爪为目标的牌", ["打出以火箭为目标的牌", "结束回合", "打出防御牌"], 1
    )
    sec.x("turn", "想让碾碎爪在你面前、火箭到你背后，应该怎么做？", ans, "choice", ch)
    sec.q(
        "recharge",
        ["火箭的重新充能回合会攻击吗？"],
        "不会：重新充能那回合不行动，下一回合重新从瞄准十字开始。",
        "mechanism",
    )
    return sec


# ---------------------------------------------------------------- 永世沙漏


def aeonglass(o: Record) -> Sec:
    k = "Aeonglass"
    sec = Sec("AEONGLASS_BOSS", "永世沙漏", "第三幕（荣耀）", "首领")
    pr = A(o, 0)["presence"]
    first = next(i for i, x in enumerate(pr) if x["wither_to_hand"])
    ok_pres = sec.check(
        "凋萎存在：累计打出第6张牌时塞1张凋萎进手牌（跨回合累计）",
        "gamedb WITHERING_PRESENCE",
        (5, 2),
        (first, pr[first]["round"]),
    )
    pe = A(o, 0)["presence_ends"]
    ok_pd = sec.check(
        "凋萎存在给的凋萎（加大力度之前）留手造成3点",
        "gamedb WITHER 3点",
        [3],
        pe[1]["self_hits"],
    )
    wr = {a: A(o, a)["wither_run"] for a in (0, 10)}

    def dmg_after(a: int) -> list[tuple[int, int]]:
        out, n = [], 0
        for x in wr[a]:
            if x["self_hits"]:
                out.append((n, x["self_hits"][0]))
            if x["did"] == "INCREASING_INTENSITY_MOVE":
                n += 1
        return out

    d0 = dmg_after(0)
    ok_w = sec.check(
        "加大力度用过k次后凋萎伤害为3＋3k",
        SRC + "act3_glory.rs aeonglass_bump_existing_withers／cards/status/wither.rs",
        True,
        all(d == 3 + 3 * kk for kk, d in d0 + dmg_after(10)),
    )
    strs = {
        a: [x["str"] for x in wr[a] if x["did"] == "INCREASING_INTENSITY_MOVE"]
        for a in (0, 10)
    }
    ok_s = sec.check(
        "加大力度累计力量（进阶0／10）",
        SRC
        + "act3_glory.rs aeonglass_increasing_intensity_effect（基础3／4，每次＋1）",
        ([3, 7, 12, 18], [4, 9, 15, 22]),
        (strs[0][:4], strs[10][:4]),
    )
    m0, m10 = A(o, 0)["moves"], A(o, 10)["moves"]
    nw = (
        m0[f"{k}|INCREASING_INTENSITY_MOVE"]["cards_total"]["WITHER"],
        m10[f"{k}|INCREASING_INTENSITY_MOVE"]["cards_total"]["WITHER"],
    )
    ok_n = sec.check(
        "加大力度塞凋萎张数（进阶0／10）",
        SRC + "act3_glory.rs（DeadlyEnemies 2，否则1）",
        (1, 2),
        nw,
    )
    eb = m0[f"{k}|EBB_MOVE"]["self_block"]
    sec.check("消退格挡", SRC + "act3_glory.rs aeonglass_ebb_effect", 33, eb)
    db_checks(sec, o, k)
    seq = _seq_check(sec, o, 0, k)
    wh = A(o, 0)["wither"]

    sec.summary = (
        "「凋萎存在」：你每累计打出6张牌（跨回合累计），就有一张凋萎进你手牌；招式「加大力度」每用一次，"
        "所有凋萎（含之后新塞的）伤害＋3，它自己的力量增量也逐次＋1。"
    )
    sec.feat(
        "凋萎存在：你每累计打出6张牌（跨回合计数），一张凋萎加入手牌", SRCF, ok_pres
    )
    sec.feat(
        "凋萎：不能打出，回合结束在手里受到伤害；基础3点，加大力度每用一次所有凋萎＋3（含之后新塞的）",
        SRCF,
        ok_pd and ok_w,
    )
    sec.feat(
        f"加大力度：塞{asc_pair(nw[0], nw[1], '张')}凋萎进弃牌堆，并获得力量——进阶0依次＋3、＋4、＋5……，进阶10依次＋4、＋5、＋6……",
        SRCF,
        ok_s and ok_n,
    )
    sec.feat("开局3层人工制品；消退攻击并获得33点格挡", SRCF, True)
    sec.rules = [
        "凋萎存在（开局自带）：你每打出6张牌（整场累计，不按回合清零），就把一张凋萎加入你的手牌。",
        "凋萎（状态牌，不能打出）：回合结束时如果在手里，你受到伤害（是伤害，可被格挡）。基础3点；加大力度每用一次，场上所有凋萎＋3点，之后新塞的凋萎也按当前等级：用过k次后每张3＋3k点。",
        f"加大力度：往弃牌堆塞{asc_pair(nw[0], nw[1], '张')}凋萎，获得力量；力量增量每次多1（进阶0：3、4、5、6，累计3、7、12、18；进阶10：4、5、6、7，累计4、9、15、22）。",
        "消退：攻击并获得33点格挡（下个回合开始时消失）。开局有3层人工制品，前3个减益会被抵消。",
    ]
    _moves(
        sec,
        o,
        k,
        ["EBB_MOVE", "EYE_LASERS_MOVE", "INCREASING_INTENSITY_MOVE"],
        {"INCREASING_INTENSITY_MOVE": "所有凋萎伤害＋3；力量增量逐次＋1"},
    )
    sec.cycle = [cycle_names(k, seq[:3]) + " → 循环"]

    sec.q(
        "presence",
        [
            "永世沙漏的凋萎存在怎么计数？",
            "对永世沙漏，每回合打3张牌，第几回合会拿到凋萎？",
        ],
        "整场累计打出的牌数，每满6张就有一张凋萎进手牌，不按回合清零；每回合打3张的话，第2回合打出第3张（累计第6张）时拿到。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "wither_dmg",
        ["永世沙漏已经用过2次加大力度，手里一张凋萎回合结束造成多少伤害？"],
        "9点：基础3点，每次加大力度＋3。",
        "application",
        sample=True,
    )
    sec.q(
        "wither_new",
        ["永世沙漏用过1次加大力度后，新塞进来的凋萎从几点伤害开始？"],
        "6点：新凋萎直接按当前等级，和旧的一样都是3＋3×1。",
        "mechanism",
    )
    sec.q(
        "str/0",
        ["进阶0，永世沙漏第3次加大力度后力量是多少？"],
        f"{strs[0][2]}点（3＋4＋5）。",
        "application",
    )
    sec.x(
        "str/10",
        "进阶10，永世沙漏第2次加大力度后力量是多少？",
        str(strs[10][1]),
        "application",
    )
    sec.q(
        "ii_cards",
        ["永世沙漏的加大力度塞几张凋萎、进哪个牌堆？"],
        "进阶0塞1张、进阶10塞2张，都进弃牌堆。",
        "mechanism",
    )
    sec.q(
        "wither_hold",
        ["凋萎能打出吗？可以消耗掉吗？"],
        "不能打出；可以被燃烧契约之类的效果消耗。",
        "interaction",
    )
    if wh.get("exhaust", {}).get("exhausted"):
        sec.x(
            "wither_ex",
            "永世沙漏塞的凋萎能被燃烧契约消耗吗？（回答能／不能）",
            "能",
            "interaction",
        )
    sec.q("ebb", ["永世沙漏的消退除了攻击还有什么？"], "获得33点格挡。", "mechanism")
    return sec


# ---------------------------------------------------------------- 女王


def queen(o: Record) -> Sec:
    sec = Sec("QUEEN_BOSS", "女王（＋火炬头聚合体）", "第三幕（荣耀）", "首领")
    m0 = A(o, 0)["moves"]
    ch = A(o, 0)["chains"]
    ok_cb = sec.check(
        "Puppet Strings：给你3层魂缚锁链",
        SRC + "act3_glory.rs queen_puppet_strings_effect",
        3,
        m0["Queen|PUPPET_STRINGS_MOVE"]["player_powers"]["CHAINS_OF_BINDING"][1],
    )
    ok_b3 = sec.check(
        "每回合前3张抽到的牌带魂缚",
        "gamedb CHAINS_OF_BINDING",
        [True, True, True, False, False],
        ch["hand_bound"],
    )
    ok_b1 = sec.check(
        "魂缚牌每回合只能打1张（0费牌全部打完后剩2张魂缚打不出）",
        "codex 魂缚（BOUND）",
        (3, [True, True]),
        (ch["played"], ch["hand_left_bound"]),
    )
    ok_be = sec.check(
        "回合结束时牌失去魂缚，新回合新抽的前3张再带魂缚",
        "codex 魂缚（BOUND）",
        [True, True, True, False, False],
        ch["turn2_hand_bound"],
    )
    ym = m0["Queen|YOURE_MINE_MOVE"]["player_powers"]
    ok_ym = sec.check(
        "你是我的了：给你99层脆弱、虚弱、易伤",
        SRC + "act3_glory.rs queen_youre_mine_effect",
        (99, 99, 99),
        (ym["FRAIL"][1], ym["WEAK"][1], ym["VULNERABLE"][1]),
    )
    bb = m0["Queen|BURN_BRIGHT_FOR_ME_MOVE"]
    ok_bb = sec.check(
        "为我尽力燃烧吧：自身20格挡、聚合体＋1力量",
        SRC + "act3_glory.rs queen_burn_bright_effect",
        (20, 1),
        (
            bb["self_block"],
            (bb.get("ally_powers") or {})
            .get("TorchHeadAmalgam", {})
            .get("STRENGTH", [0, 1])[1]
            - (bb.get("ally_powers") or {})
            .get("TorchHeadAmalgam", {})
            .get("STRENGTH", [0, 0])[0],
        ),
    )
    ad = {a: A(o, a)["amalgam_dead"] for a in (0, 10)}
    ok_ad = sec.check(
        "聚合体死亡后女王立即改为 Enrage，再进入将头砍下→处决→Enrage循环",
        SRC + "act3_glory.rs queen_after_death",
        [
            "ENRAGE_MOVE",
            "ENRAGE_MOVE",
            "OFF_WITH_YOUR_HEAD_MOVE",
            "EXECUTION_MOVE",
            "ENRAGE_MOVE",
        ],
        [ad[0][0]["queen_next"]] + [x["did"] for x in ad[0][1:5]],
    )
    qd = A(o, 0)["queen_dead"]
    ok_qd = sec.check(
        "女王死亡时聚合体（爪牙）随之死亡，战斗胜利",
        CORE + "（爪牙 MINION）",
        "Victory",
        qd["phase"],
    )
    db_checks(sec, o, "Queen")
    db_checks(sec, o, "TorchHeadAmalgam")
    s_t = _seq_check(sec, o, 0, "TorchHeadAmalgam")
    _seq_check(sec, o, 1, "Queen")

    sec.summary = (
        "开场先给你3层「魂缚锁链」（每回合前3张抽到的牌带魂缚，魂缚牌每回合只能打出1张，回合结束解除），再给你99层脆弱、虚弱、易伤；"
        "火炬头聚合体活着时女王每回合「为我尽力燃烧吧」（聚合体＋1力量、自己20格挡），聚合体一死她立刻转为攻击循环。"
    )
    sec.feat(
        "魂缚锁链3层：每回合抽到的前3张牌被侵蚀为魂缚；魂缚牌每回合只能打出1张；回合结束时牌失去魂缚",
        USER,
        ok_cb and ok_b3 and ok_b1 and ok_be,
    )
    sec.feat(
        "有聚合体时：女王第3回合起每回合为我尽力燃烧吧（聚合体＋1力量，自身20格挡），不攻击",
        USER,
        ok_bb,
    )
    sec.feat(
        "聚合体死亡：女王本回合意图立即换成 Enrage（＋2力量），之后将头砍下（5段）→处决→Enrage循环",
        USER,
        ok_ad,
    )
    sec.feat("你是我的了：给你99层脆弱、虚弱、易伤（几乎持续整场）", SRCF, ok_ym)
    sec.feat("聚合体带爪牙：打死女王，聚合体随之死亡，战斗胜利", SRCF, ok_qd)
    sec.rules = [
        f"开局两回合：第1回合用一个无名称的行动给你3层魂缚锁链；第2回合{mvq('Queen', 'YOU_ARE_MINE')}，给你99层脆弱、99层虚弱、99层易伤。",
        "魂缚锁链：之后每个回合，你抽到的前3张牌被侵蚀为“魂缚”。魂缚牌每回合只能打出其中1张（其余魂缚牌留在手里打不出），回合结束时这些牌失去魂缚。没被侵蚀的牌不受限制。",
        "火炬头聚合体活着：女王每回合用为我尽力燃烧吧——不攻击，给聚合体（及其他同伴）＋1力量、自己20点格挡。聚合体是主要输出。",
        "聚合体死亡：女王当回合的意图立即换成 Enrage（＋2力量），之后将头砍下（5段攻击）→ 处决 → Enrage 循环。",
        "女王死亡：聚合体是爪牙，随之死亡，战斗胜利。",
    ]
    _moves(
        sec,
        o,
        "Queen",
        ["PUPPET_STRINGS_MOVE", "YOURE_MINE_MOVE", "BURN_BRIGHT_FOR_ME_MOVE"],
        {"BURN_BRIGHT_FOR_ME_MOVE": "所有同伴（火炬头聚合体）＋1力量"},
    )
    a0 = ad[0]
    a10 = ad[10]
    off0, _off10 = a0[2]["hits"], a10[2]["hits"]
    sec.moves.append(
        f"女王{mvq('Queen', 'OFF_WITH_YOUR_HEAD_MOVE')}：攻击{asc_pair(3, 4, '点')}×5段（聚合体死后才用）"
    )
    sec.moves.append(
        f"女王{mvq('Queen', 'EXECUTION_MOVE')}：攻击{asc_pair(15, 18, '点')}（聚合体死后才用）"
    )
    sec.moves.append(
        f"女王{mvq('Queen', 'ENRAGE_MOVE')}：自身获得2点力量（聚合体死后才用）"
    )
    _moves(
        sec,
        o,
        "TorchHeadAmalgam",
        ["STRONG_TACKLE", "TACKLE_2", "BEAM", "TACKLE_3", "TACKLE_4"],
    )
    sec.cycle = [
        "女王（聚合体活着）：Puppet Strings → 你是我的了 → 为我尽力燃烧吧 → 为我尽力燃烧吧 → ……",
        "女王（聚合体死后）：Enrage → 将头砍下 → 处决 → Enrage → ……",
        f"火炬头聚合体：{cycle_names('TorchHeadAmalgam', s_t[:6])} → ……",
    ]

    sec.q(
        "chains",
        ["女王的魂缚锁链是什么效果？", "被女王上了魂缚锁链，一回合能打几张牌？"],
        "每回合你抽到的前3张牌被侵蚀为魂缚，魂缚牌每回合只能打出1张；其余没被侵蚀的牌照常打。回合结束时牌失去魂缚，下回合新抽的前3张再被侵蚀。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "chains_app",
        ["魂缚锁链3层，你手里5张0费攻击牌（前3张带魂缚），本回合最多能打出几张？"],
        "3张：2张没被侵蚀的都能打，3张魂缚牌只能打其中1张。",
        "application",
    )
    sec.x(
        "chains_app_x",
        "女王给了你3层魂缚锁链。你本回合抽了5张0费牌（前3张带魂缚），全部打完能打的之后，手里还剩几张魂缚牌？",
        "2",
        "application",
    )
    sec.q(
        "amalgam_alive",
        ["火炬头聚合体活着时，女王每回合做什么？"],
        "从第3回合起每回合为我尽力燃烧吧：不攻击，给聚合体＋1力量，自己获得20点格挡。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "amalgam_dead/0",
        [
            "进阶0，你在女王意图是为我尽力燃烧吧的回合打死了火炬头聚合体，女王接下来三个回合做什么？"
        ],
        f"意图立即换成 Enrage：先＋2力量；然后将头砍下（5段，每段{off0[0]}点——含易伤×1.5和力量）；再处决。",
        "application",
    )
    ch_q, ans_q = choice4(
        mv("Queen", "ENRAGE_MOVE"),
        [mv("Queen", "OFF_WITH_YOUR_HEAD_MOVE"), "处决", "为我尽力燃烧吧"],
        1,
    )
    sec.x(
        "amalgam_dead/10",
        "进阶10，火炬头聚合体被打死后，女王的下一个招式是什么？",
        ans_q,
        "application",
        ch_q,
    )
    ch_, ans = choice4(
        "聚合体随之死亡，战斗胜利",
        [
            "聚合体获得力量继续战斗",
            "聚合体变成新的女王",
            "聚合体逃跑，战斗再持续一回合",
        ],
        2,
    )
    sec.x("queen_dead", "先打死女王，火炬头聚合体会怎样？", ans, "choice", ch_)
    sec.q(
        "youremine",
        ["女王的你是我的了做什么？"],
        "给你99层脆弱、99层虚弱、99层易伤，基本持续整场。",
        "mechanism",
    )
    sec.q(
        "diff",
        ["有没有火炬头聚合体，女王的行动有什么不同？"],
        "聚合体活着：女王不攻击，每回合为我尽力燃烧吧给聚合体加力量、自己加格挡；聚合体死后：女王先 Enrage，然后将头砍下、处决轮流打你。",
        "mechanism",
    )
    return sec


# ---------------------------------------------------------------- 实验体


def test_subject(o: Record) -> Sec:
    k = "TestSubject"
    sec = Sec("TEST_SUBJECT_BOSS", "实验体", "第三幕（荣耀）", "首领")
    ph = {a: A(o, a)["phases"] for a in (0, 10)}

    def forms(a: int) -> list[int]:
        out = [ph[a][0]["max_hp"]]
        for r in ph[a]:
            if r["dead_after_play"] and r["phase"] != "Victory":
                out.append(r["enemy_max"])
        return out

    fm = {a: forms(a) for a in (0, 10)}
    ok_hp = sec.check(
        "三个形态生命上限（进阶0／10）",
        CORE + "monsters.rs test_subject（100/200/300，Tough 111/212/313）",
        ([100, 200, 300], [111, 212, 313]),
        (fm[0], fm[10]),
    )
    deaths = {
        a: [i for i, r in enumerate(ph[a]) if r["dead_after_play"]] for a in (0, 10)
    }
    ok_3 = sec.check(
        "打死3次才胜利",
        "原生对局",
        (3, "Victory"),
        (len(deaths[0]), ph[0][-1]["phase"]),
    )
    rev = ph[0][deaths[0][0]]
    ok_rev = sec.check(
        "被打死的那个敌人回合复活（满新上限、不行动）",
        SRC + "act3_glory.rs adaptable_after_death（RESPAWN）",
        ([], 200, "MULTI_CLAW"),
        (rev["hits"], rev["enemy_hp"], rev["next"]),
    )
    en = A(o, 0)["enrage"]
    en10 = A(o, 10)["enrage"]
    ok_en = sec.check(
        "激怒：打出技能牌它获得2点力量（进阶10为3），攻击牌不触发",
        "gamedb ENRAGE",
        (2, 3, {}),
        (en["skill"]["STRENGTH"][1], en10["skill"]["STRENGTH"][1], en["attack"]),
    )
    p2 = [r for r in ph[0][deaths[0][0] + 1 : deaths[0][1] + 1] if r["hits"]]
    claws = [len(r["hits"]) for r in p2]
    ok_claw = sec.check(
        "第二形态多次爪击段数逐次＋1（从3段起）",
        SRC + "act3_glory.rs test_subject_multi_claw_effect",
        list(range(3, 3 + len(claws))),
        claws,
    )
    ok_ps = sec.check(
        "疼痛戳刺：每段未被格挡的伤害塞1张伤口",
        "gamedb PAINFUL_STABS",
        [len(r["hits"]) for r in p2],
        [r["wounds_added"] for r in p2],
    )
    p3 = ph[0][deaths[0][1] + 1 :]
    burns = {
        a: [r["burns_added"] for r in ph[a][deaths[a][1] + 1 :] if r["burns_added"]]
        for a in (0, 10)
    }
    ok_burn = sec.check(
        "燃烧之吼塞灼伤张数（进阶0／10）",
        CORE + "monsters.rs test_subject BURNING_GROWL_BURN_COUNT",
        (3, 5),
        (burns[0][0], burns[10][0]),
    )
    ok_w3 = sec.check(
        "第三形态不再塞伤口",
        SRC + "act3_glory.rs（第三形态移除疼痛戳刺）",
        0,
        sum(r["wounds_added"] for r in p3),
    )
    nem = [("INTANGIBLE" in r["powers_play"]) for r in p3[:6]]
    ok_nem = sec.check(
        "第三形态天罚：隔一个回合获得1层无实体（第三形态第一个玩家回合起）",
        "gamedb NEMESIS",
        [True, False, True, False, True, False],
        nem,
    )
    db_checks(sec, o, k)

    sec.summary = (
        "有三个形态：每次被打死，都在那个敌人回合原地复活成下一形态（满血、新上限、换能力换招式，那回合不行动），"
        "要打死3次才算胜利；第一形态「激怒」——你每打出一张技能牌它就获得力量。"
    )
    sec.feat(
        f"三个阶段：打死一次后在当回合敌人回合复活进入下一阶段，打死3次才胜利；生命上限依次{fm[0][0]}／{fm[0][1]}／{fm[0][2]}（进阶10为{fm[10][0]}／{fm[10][1]}／{fm[10][2]}）",
        USER,
        ok_hp and ok_3 and ok_rev,
    )
    sec.feat(
        f"第一形态：激怒——你每打出一张技能牌它获得{asc_pair(2, 3, '点')}力量；噬咬与颅骨重击（给你1层易伤）交替",
        USER,
        ok_en,
    )
    sec.feat(
        "第二形态：疼痛戳刺——你每受到一段未被格挡的攻击伤害，塞1张伤口进弃牌堆；只用多次爪击，段数从3开始每次＋1",
        USER,
        ok_claw and ok_ps,
    )
    sec.feat(
        f"第三形态：天罚——隔一个回合获得1层无实体；撕碎→大力猛扑(45)→燃烧之吼（塞{asc_pair(3, 5, '张')}灼伤并＋力量）循环；不再塞伤口",
        USER,
        ok_burn and ok_w3 and ok_nem,
    )
    sec.rules = [
        f"第一形态（生命{asc_pair(fm[0][0], fm[10][0])}）：能力适者生存＋激怒。激怒：你每打出一张技能牌，它获得{asc_pair(2, 3, '点')}力量（攻击牌、能力牌不触发）。招式：噬咬 → 颅骨重击（攻击并给你1层易伤）交替。",
        "被打死时不会真正死亡（适者生存）：在你打死它之后的那个敌人回合，它以下一形态满血复活，那个回合不行动；之前的力量被清掉（激怒也随第一形态消失）。",
        f"第二形态（生命{asc_pair(fm[0][1], fm[10][1])}）：疼痛戳刺——每受到一段未被格挡的攻击伤害，往你弃牌堆塞1张伤口。只用多次爪击，第一次3段，之后每次多1段（4、5、6……），每段{asc_pair(10, 11, '点')}。",
        f"第三形态（生命{asc_pair(fm[0][2], fm[10][2])}）：天罚——从第三形态的第一个玩家回合起，每隔一个回合它有1层无实体（那一回合它每次受伤只掉1点）；疼痛戳刺和适者生存移除，再打死就真正死亡、战斗胜利。招式：撕碎（3段）→ 大力猛扑（45点）→ 燃烧之吼（塞{asc_pair(3, 5, '张')}灼伤进弃牌堆并获得{asc_pair(2, 3, '点')}力量）循环。",
    ]
    _moves(sec, o, k, ["BITE", "SKULL_BASH"])
    sec.moves.append(
        f"实验体{mvq(k, 'RESPAWN')}：被打死后的那个敌人回合复活成下一形态，不攻击"
    )
    sec.moves.append(
        f"实验体{mvq(k, 'MULTI_CLAW')}：攻击{asc_pair(10, 11, '点')}×段数（第一次3段，每用一次＋1段）"
    )
    sec.moves.append(
        f"实验体{mvq(k, 'PHASE3_LACERATE')}：攻击{asc_pair(10, 11, '点')}×3段"
    )
    sec.moves.append(f"实验体{mvq(k, 'BIG_POUNCE')}：攻击45点（进阶10相同）")
    sec.moves.append(
        f"实验体{mvq(k, 'BURNING_GROWL')}：塞入{asc_pair(3, 5, '张')}「灼伤」（弃牌堆）；自身获得{asc_pair(2, 3, '点')}力量"
    )
    sec.cycle = [
        "第一形态：噬咬 ↔ 颅骨重击",
        "第二形态：多次爪击（3段、4段、5段……）",
        "第三形态：撕碎 → 大力猛扑 → 燃烧之吼 → 循环",
    ]

    sec.q(
        "phases",
        ["实验体有几个阶段？要打死几次？", "实验体被打死后会怎样？"],
        f"三个阶段，要打死3次。前两次被打死时，它在那个敌人回合以下一形态满血复活（不行动），生命上限依次{fm[0][1]}、{fm[0][2]}（进阶10为{fm[10][1]}、{fm[10][2]}）；第三次才真正死亡。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "enrage",
        ["实验体第一形态的激怒是什么？", "打实验体第一形态时打出防御会怎样？"],
        f"你每打出一张技能牌，它获得{asc_pair(2, 3, '点')}力量；打防御就会让它变强，攻击牌不触发。",
        "mechanism",
        sample=True,
    )
    sec.q(
        "claw/0",
        ["进阶0，实验体第二形态第3次使用多次爪击打几段、每段多少？"],
        f"{claws[2]}段，每段10点（第一次3段，每次多1段）。",
        "application",
    )
    sec.x(
        "claw/10",
        "进阶10，实验体第二形态第4次使用多次爪击打几段？",
        str(len([r for r in ph[10][deaths[10][0] + 1 :] if r["hits"]][3]["hits"])),
        "application",
    )
    sec.q(
        "stabs",
        [
            "实验体第二形态的疼痛戳刺是什么效果？",
            "实验体多次爪击打了你4段、都没挡住，你会得到几张伤口？",
        ],
        "每段未被格挡的攻击伤害往你弃牌堆塞1张伤口；4段都没挡住就是4张。",
        "mechanism",
    )
    sec.q(
        "phase3",
        ["实验体第三形态有什么能力和招式？"],
        f"天罚：隔一个回合获得1层无实体；招式撕碎（3段）→ 大力猛扑（45点）→ 燃烧之吼（塞{asc_pair(3, 5, '张')}灼伤并获得力量）循环；不再塞伤口，打死即胜利。",
        "mechanism",
    )
    sec.x("growl/10", "进阶10，实验体第三形态的燃烧之吼塞几张灼伤？", "5", "number")
    sec.q(
        "hp",
        [f"进阶{a}，实验体三个形态的生命上限各是多少？" for a in (0,)],
        f"{fm[0][0]}、{fm[0][1]}、{fm[0][2]}。",
        "number",
    )
    sec.x("hp/10", "进阶10，实验体第二形态的生命上限是多少？", str(fm[10][1]), "number")
    sec.q(
        "revive_turn",
        ["你在自己的回合把实验体第一形态打死，它那个敌人回合会攻击吗？"],
        "不会：那个敌人回合它复活成第二形态（满血），不行动；下个敌人回合开始多次爪击。",
        "mechanism",
    )
    return sec


SECTIONS = [insatiable, knowledge, kaiser, aeonglass, queen, test_subject]
_ = (pw, mname)
