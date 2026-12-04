"""首领专题第二轮：用户补充机制的核对与特征条目、已确认事项的处理、手工精选题入库。

读取 ``observations.json`` 中各遭遇的 ``extra``（boss_extra）与 ``hand``（boss_hand）。
与用户说法不一致的条目只记为“引擎疑点”，不出题。
"""

from __future__ import annotations

from datagen.knowledge import terminology as T
from datagen.knowledge.boss_text import CORE, SRC, A, Record, Sec

USER = "用户指出"
# 局面要靠异常生命才能推进、因而从题库改放训练的手工题（题面），构建报告引用
MOVED_FROM_EXAM: list[str] = []


def _hand(sec: Sec, o: Record) -> None:
    seen: set[str] = set()
    for asc in ("0", "10"):
        for h in o[asc].get("hand", []):
            sit = "hand/" + h["sit"]
            if sit in seen:
                continue
            seen.add(sit)
            if h["exam"] and h.get("exam_unnatural"):
                MOVED_FROM_EXAM.append(h["q"])
            if h["exam"] and not h.get("exam_unnatural"):
                sec.x(sit, h["q"], h["short"], "handcrafted")
                sec.exam[-1]["intent"] = h["intent"]
                sec.exam[-1]["steps"] = h.get("steps") or []
            else:
                sec.q(sit, [h["q"]], h["a"], "handcrafted", short=h["short"])
                sec.qa[-1]["intent"] = h["intent"]
                sec.handpicked.append((h["q"], h["a"], h["intent"]))


def round2(sec: Sec, o: Record) -> None:
    enc = sec.enc
    ex0, ex10 = A(o, 0).get("extra") or {}, A(o, 10).get("extra") or {}
    if enc == "SOUL_FYSH_BOSS":
        sec.confirm = [c for c in sec.confirm if not c.startswith("消逝")]
        sec.rules.append(
            "已确认：消逝给的无实体只挡住你接下来那一个回合（同一回合你先动、它后动，设计如此）。"
        )
    if enc == "PHANTASMAL_GARDENERS_ELITE":
        sec.confirm = [c for c in sec.confirm if not c.startswith("胆小")]
    if enc == "QUEEN_BOSS":
        hk = [h for h in A(o, 0).get("hand", []) if h["sit"].startswith("kill/0/1")]
        ok = bool(hk) and hk[0]["short"] == "0"
        sec.check(
            "聚合体死亡的那一回合女王不攻击（换成 Enrage）",
            SRC + "act3_glory.rs queen_after_death",
            True,
            ok,
        )
    if enc == "LAGAVULIN_MATRIARCH_BOSS":
        f0 = ex0["funnel"]
        first = next(r["round"] for r in f0 if r["hits"])
        ok = sec.check(
            "扭曲漏斗开局上毒：第1个敌人回合被毒醒（不行动），第2个敌人回合开始攻击",
            CORE + "hooks.rs AsleepPower damage wake（中毒是生命损失）",
            (2, {}),
            (
                first,
                {
                    k: v
                    for k, v in f0[0]["powers_after"].items()
                    if k in ("ASLEEP", "PLATING")
                },
            ),
        )
        pc = ex0["poison_card"]
        ok2 = sec.check(
            "第1／2／3回合打出致命毒药：下一个敌人回合被毒醒，再下一回合攻击",
            "原生对局",
            ([], [], []),
            tuple(pc[w]["rows"][0]["hits"] for w in ("1", "2", "3")),
        )
        plain = ex0["plain"]
        first_plain = next(r["round"] for r in plain if r["hits"])
        sec.check(
            "不上毒、不打她：第4个敌人回合才攻击（对照）", "原生对局", 4, first_plain
        )
        calc = ex0["siphon_calc"]
        ok3 = sec.check(
            "被汲取k次后升级打击伤害＝9−2k、升级防御格挡＝8−2k（下限0）",
            "原生对局",
            ([7, 5, 3], [6, 4, 2]),
            (
                [r["dmg"][0] for r in calc["STRIKE_IRONCLAD+"]],
                [r["block"] for r in calc["DEFEND_IRONCLAD+"]],
            ),
        )
        sec.feat(
            "中毒会唤醒她：带扭曲漏斗开局上毒，第1个敌人回合毒伤掉血即醒（不行动），第2回合开始攻击；任何时候上毒都一样，格挡挡不住毒",
            USER,
            ok and ok2,
        )
        sec.feat(
            "灵魂汲取叠加后你的力量／敏捷为负：每张攻击、防御都按负值结算（打击6点在−6力量下为0，防御5点在−4敏捷下为1）",
            USER,
            ok3,
        )
        sec.rules.append(
            f"中毒唤醒：中毒在她的回合开始时扣生命（无视格挡），只要掉血就醒。带扭曲漏斗开局（4层中毒）时，第1个敌人回合就被毒醒、那回合不行动，第{first}个敌人回合开始攻击；在第2、3回合打出致命毒药也一样，都是下一个敌人回合被毒醒。"
        )
    if enc == "THE_INSATIABLE_BOSS":
        cases = ex0["cases"] + ex10["cases"]
        before = [c for c in cases if c["first_poison_round"] == 1]
        after = [c for c in cases if c["first_poison_round"] >= 2]
        ok1 = sec.check(
            "沙坑归零与中毒致死同一敌人回合：第1回合（液化地面之前）上毒的局面",
            CORE + "hooks.rs:19317（沙坑在回合开始钩子之后单独一遍）",
            "Victory",
            before[0]["phase"] if before else None,
        )
        ok2 = sec.check(
            "同上，中毒在第2回合及以后（沙坑之后）才上：仍是中毒先结算、沙虫先死",
            "用户真实游戏实测（中毒始终先于沙坑）",
            "Victory",
            after[0]["phase"] if after else None,
        )
        ok3 = sec.check(
            f"全部{len(cases)}个同回合局面都是胜利",
            "原生对局（3个上毒时机×进阶0与10×3个种子）",
            True,
            all(c["phase"] == "Victory" for c in cases),
        )
        sec.feat(
            "中毒在敌人回合开始时先于沙坑倒计时结算，与毒是哪回合上的无关：沙坑要归零的那个敌人回合开始时毒伤不少于沙虫剩余生命，就是沙虫先死、你赢",
            USER,
            ok1 and ok2 and ok3,
        )
        sec.rules.append(
            "结算顺序：敌人回合开始时先结算沙虫身上的中毒，再结算沙坑倒计时，与毒是哪回合上的无关。所以沙坑要归零的那个回合，只要中毒层数不少于它的剩余生命，它先被毒死、你赢；毒伤哪怕只差几点，它活下来，紧接着沙坑归零把你吞掉——这时那回合再打一张狂乱逃离就能把沙坑顶住。"
        )
    if enc == "TEST_SUBJECT_BOSS":
        t = ex0
        cards = t.get("cards", {})
        ok = sec.check(
            "打死一个形态后同回合：单体攻击与指定目标药水不能用；群攻、技能、能力能打出",
            "原生对局",
            (False, True, True, True, [1]),
            (
                cards.get("STRIKE_IRONCLAD", {}).get("playable"),
                cards.get("THUNDERCLAP", {}).get("playable"),
                cards.get("SHRUG_IT_OFF", {}).get("playable"),
                cards.get("INFLAME", {}).get("playable"),
                t.get("potion_slots_legal"),
            ),
        )
        ok2 = sec.check(
            "群攻打出但打不到它；溢出伤害不带入下一形态；复活回合不造成伤害",
            "原生对局",
            (0, 200, 0),
            (
                cards.get("THUNDERCLAP", {}).get("enemy_hits"),
                t["revive"]["hp"],
                t["revive"]["hits_on_player"],
            ),
        )
        sec.feat(
            "不可选中：当回合打死一个形态后，它在本回合不能被选为目标——单体攻击、指定目标的药水打不出，群攻打出也打不到它，技能和能力照常；回合结束它复活（不造成伤害），溢出伤害不带过去，下一回合执行下一形态的招式",
            USER,
            ok and ok2,
        )
        sec.rules.append(
            f"不可选中：打死一个形态的那个玩家回合里，它不能被选为目标——打击这类单体攻击、火焰药水这类指定敌人的药水都打不出；{T.card_name('THUNDERCLAP')}这类群攻能打出但打不到它；耸肩无视、燃烧这类不指定敌人的牌照常。溢出的伤害不会带到下一形态。"
        )
    if enc == "INFESTED_PRISMS_ELITE":
        rows = ex0["rows"]
        jab = {r["k"]: r["hits"][0][0] for r in rows if r["move"] == "JAB"}
        ok = sec.check(
            "打出k张技能后刺击每段伤害＝15＋2k（活力火花2）",
            "原生对局",
            {0: 15, 1: 17, 2: 19, 3: 21},
            jab,
        )
        sec.feat(
            "你本回合每打一张技能，它这回合每段攻击都＋活力火花层数；多段攻击每段都加",
            USER,
            ok,
        )
    if enc == "AEONGLASS_BOSS":
        fh = ex0["full_hand"]
        ok = sec.check(
            "手牌已满10张时凋萎存在给的凋萎进弃牌堆；手牌未满时进手牌",
            f"原生对局（{T.card_name('BLADE_DANCE')}作第6张让手牌保持10张）",
            ({"BLADE_DANCE": 1, "DEFEND_SILENT": 0}),
            {r["sixth"]: r["wither_discard"] for r in fh},
        )
        sec.feat("凋萎进手牌时若手牌已满10张，直接进弃牌堆", USER, ok)
        sec.rules.append(
            "手牌满了：凋萎存在要往手牌里加凋萎时，若你手牌已有10张，这张凋萎直接进弃牌堆（不会在回合结束时伤你，但之后可能被抽到）。"
        )
    if enc == "MECHA_KNIGHT_ELITE":
        fh = ex0["full_hand"]
        ok = sec.check(
            "手牌已满10张时喷火器的4张灼伤进弃牌堆",
            "原生对局（符文金字塔保留手牌）",
            {"BURN": 4},
            fh[1]["added"].get("discard_pile"),
        )
        sec.feat("喷火器塞灼伤时若手牌已满10张，灼伤直接进弃牌堆", USER, ok)
        sec.rules.append(
            "手牌满了：喷火器要塞进手牌的灼伤，在你手牌已有10张时直接进弃牌堆。"
        )
    _hand(sec, o)
