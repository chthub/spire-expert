"""首领／精英应用题的原生对局：给具体局面问结果，答案一律读引擎执行后的状态。

每个函数返回若干条 ``{"sit", "qs", "a", "short"}``：``sit`` 为局面键（遭遇内唯一）、``qs`` 为问法、``a`` 为训练答案（含简短理由）、
``short`` 为题库短答案。局面参数（打几张牌、第几回合击杀、手里几张状态牌……）由原生对局逐一跑出，不做手算。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.boss_cases import BIG, kill, pick_card
from datagen.knowledge.boss_observe import ProbeError, Run, with_character

Record = dict[str, Any]


def _app(sit: str, qs: list[str], a: str, short: Any) -> Record:
    return {
        "sit": sit,
        "qs": [with_character(q) for q in qs],
        "a": a,
        "short": short if isinstance(short, (dict, list, bool)) else str(short),
    }


def _count(r: Run, card: str) -> int:
    return sum(
        1
        for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
        for x in r.pile(p)
        if x[0] == card
    )


# ---------------------------------------------------------------- 第一幕


def apps_ceremonial(asc: int) -> list[Record]:
    out = []
    seen = set()
    for deck, label in (
        (["BLUDGEON+"] * 10, "升级重锤（42点）"),
        (["BLUDGEON"] * 10, "重锤（32点）"),
        (["STRIKE_IRONCLAD"] * 10, "打击（6点）"),
    ):
        for seed in (1001, 1002):
            r = Run("CEREMONIAL_BEAST_BOSS", asc=asc, seed=seed, deck=deck)
            for _ in range(12):
                if r.over or "PLOW" not in r.mon(0)["powers"] and r.s["round"] > 1:
                    break
                m0 = r.mon(0)
                card = deck[0].rstrip("+")
                n = 0
                while r.can_play(card) and n < 3:
                    r.play(card, target=0)
                    n += 1
                m1 = r.mon(0)
                plow = m0["powers"].get("PLOW")
                if plow and n:
                    key = (m0["hp"], m1["hp"] if not m1["dead"] else 0)
                    if key not in seen:
                        seen.add(key)
                        trig = m1["move"] == "STUN"
                        q = (
                            f"进阶{asc}，仪式兽生命{m0['hp']}，身上有能力「横冲直撞」{plow}层、力量{m0['powers'].get('STRENGTH', 0)}点。"
                            f"你本回合打出{n}张{label}后，它的能力「横冲直撞」会触发吗？"
                        )
                        if trig:
                            a = f"会：生命降到{m1['hp']}（≤{plow}），能力「横冲直撞」触发，力量清零，下一个敌人回合被击晕不行动。"
                        else:
                            a = f"不会：生命还有{m1['hp']}（>{plow}），下一个敌人回合照常用招式「横冲直撞」攻击并获得2点力量。"
                        out.append(
                            _app(
                                f"plow/{asc}/{m0['hp']}/{m1['hp']}",
                                [q],
                                a,
                                trig,
                            )
                        )
                if r.over:
                    break
                r.end_turn()
    return out


def apps_kin(asc: int) -> list[Record]:
    out = []
    r = Run("THE_KIN_BOSS", asc=asc, seed=1001)
    for t in range(1, 9):
        d = r.end_turn()
        f = [m for m in r.s["mons"] if m["kind"] == "KinFollower"]
        p = r.mon("KinPriest")
        q = f"进阶{asc}，同族小队开战后你只结束回合，第{t}个敌人回合结束后，同族神官有几点力量？"
        out.append(
            _app(
                f"priest_str/{asc}/{t}",
                [q],
                f"{p['powers'].get('STRENGTH', 0)}点（黑暗仪式每四回合一次）。",
                p["powers"].get("STRENGTH", 0),
            )
        )
        q2 = f"进阶{asc}，你只结束回合，第{t}个敌人回合结束后，左边和右边两名同族信徒的力量分别是多少？"
        vals = [m["powers"].get("STRENGTH", 0) for m in f]
        out.append(
            _app(
                f"fol_str/{asc}/{t}",
                [q2],
                f"{vals[0]}点和{vals[1]}点（力量之舞每三回合一次，两人错开）。",
                {"左边信徒力量": vals[0], "右边信徒力量": vals[1]},
            )
        )
        _ = d
    return out


def apps_vantom(asc: int) -> list[Record]:
    out = []
    seen = set()
    for seed, deck in (
        (1001, ["STRIKE_IRONCLAD"] * 5 + ["TWIN_STRIKE"] * 5),
        (1002, ["TWIN_STRIKE"] * 6 + ["BLUDGEON+"] * 4),
        (1003, ["STRIKE_IRONCLAD"] * 6 + ["BLUDGEON+"] * 4),
    ):
        r = Run("VANTOM_BOSS", asc=asc, seed=seed, deck=deck)
        for _ in range(10):
            if r.over:
                break
            for _ in range(3):
                card = next(
                    (
                        c
                        for c in ("TWIN_STRIKE", "STRIKE_IRONCLAD", "BLUDGEON")
                        if r.can_play(c)
                    ),
                    None,
                )
                if card is None:
                    break
                s0 = r.mon(0)["powers"].get("SLIPPERY", 0)
                h0 = r.mon(0)["hp"]
                r.play(card, target=0)
                s1 = r.mon(0)["powers"].get("SLIPPERY", 0)
                lost = h0 - r.mon(0)["hp"]
                name = {
                    "TWIN_STRIKE": "双重打击（5点×2）",
                    "STRIKE_IRONCLAD": "打击（6点）",
                    "BLUDGEON": "升级重锤（42点）",
                }[card]
                key = (s0, card)
                if key in seen or s0 > 4:
                    continue
                seen.add(key)
                q = f"进阶{asc}，墨影幻灵身上还有{s0}层滑溜，你打出一张{name}，它失去多少生命？"
                out.append(
                    _app(
                        f"slip/{asc}/{s0}/{card}",
                        [q],
                        f"失去{lost}点，滑溜剩{s1}层。",
                        lost,
                    )
                )
            if r.mon(0)["powers"].get("SLIPPERY", 0) == 0:
                break
            r.end_turn()
    return out


def apps_lagavulin(asc: int) -> list[Record]:
    out = []
    for k in (1, 2, 3):
        r = Run(
            "LAGAVULIN_MATRIARCH_BOSS",
            asc=asc,
            seed=1001,
            deck=["STRIKE_IRONCLAD"] * 10,
        )
        m0 = r.mon(0)
        for _ in range(k):
            r.play("STRIKE_IRONCLAD", target=0)
        m1 = r.mon(0)
        d = r.end_turn()
        woke = m1["move"] == "WAKE_UP_MOVE"
        q = f"进阶{asc}，第1回合乐加维林族母沉睡、有{m0['block']}点格挡，你打出{k}张打击（每张6点），它会醒吗？"
        a = (
            f"会：格挡被打穿，它失去{m0['hp'] - m1['hp']}点生命，立即苏醒（覆甲消失），这个敌人回合不行动。"
            if woke
            else f"不会：伤害全打在格挡上（剩{m1['block']}点），没失去生命，继续沉睡。"
        )
        out.append(_app(f"wake/{asc}/{k}", [q], a, woke))
        _ = d
    r = Run(
        "LAGAVULIN_MATRIARCH_BOSS",
        asc=asc,
        seed=1003,
        deck=["DEFEND_IRONCLAD"] * 5 + ["STRIKE_IRONCLAD"] * 5,
    )
    n = 0
    for _ in range(16):
        d = r.end_turn()
        if d["mons"][0]["performed"] == "SOUL_SIPHON":
            n += 1
            p = r.s["player"]["powers"]
            c = r.clone()
            if c.can_play("DEFEND_IRONCLAD"):
                dd = c.play("DEFEND_IRONCLAD")
                blk = dd["player_block"][1] - dd["player_block"][0]
                q = f"进阶{asc}，乐加维林族母已经用了{n}次灵魂汲取（你本来没有力量、敏捷），你打出一张防御（5点），获得多少格挡？"
                out.append(
                    _app(
                        f"siphon_def/{asc}/{n}",
                        [q],
                        f"{blk}点：你的敏捷为{p.get('DEXTERITY', 0)}。",
                        blk,
                    )
                )
            q2 = f"进阶{asc}，乐加维林族母第{n}次灵魂汲取之后，你的力量是多少？它自己有几点力量？"
            out.append(
                _app(
                    f"siphon_str/{asc}/{n}",
                    [q2],
                    f"你{p.get('STRENGTH', 0)}点，它{r.mon(0)['powers'].get('STRENGTH', 0)}点。",
                    p.get("STRENGTH", 0),
                )
            )
    return out


def apps_soul_fysh(asc: int) -> list[Record]:
    out = []
    seen = set()
    for seed in (1001, 1002, 1003):
        r = Run("SOUL_FYSH_BOSS", asc=asc, seed=seed, deck=["DEFEND_IRONCLAD"] * 6)
        for _ in range(10):
            n = r.hand().count("BECKON")
            k = 0
            while r.can_play("DEFEND_IRONCLAD") and k < (seed - 1000):
                r.play("DEFEND_IRONCLAD")
                k += 1
            blk = r.s["player"]["block"]
            d = r.end_turn()
            loss = sum(
                h["hp_loss"] for h in d["hits_on_player"] if h["dealer"] == "player"
            )
            if n and (n, blk) not in seen:
                seen.add((n, blk))
                q = f"进阶{asc}，回合结束时你手里有{n}张呼唤、身上有{blk}点格挡，呼唤让你失去多少生命？"
                out.append(
                    _app(
                        f"beckon/{asc}/{n}/{blk}",
                        [q],
                        f"{loss}点：每张6点，是失去生命，格挡挡不住。",
                        loss,
                    )
                )
    return out


def apps_waterfall(asc: int) -> list[Record]:
    out = []
    for start in range(7):
        r = Run(
            "WATERFALL_GIANT_BOSS",
            asc=asc,
            seed=1002,
            deck=["BLUDGEON+"] * 5 + ["DEFEND_IRONCLAD"] * 5,
            potions=["WEAK_POTION"],
        )
        for _ in range(start):
            r.end_turn()
        while r.mon(0)["hp"] < 100000 and not r.over:
            r.play_all(["BLUDGEON"], target=0)
            if r.mon(0)["hp"] > 100000:
                break
            r.end_turn()
        n = r.s["round"]
        r.end_turn()  # 即将爆发
        dmg = r.telegraph()[0][0]["amount"]
        # 格挡
        b = r.clone()
        while b.can_play("DEFEND_IRONCLAD"):
            b.play("DEFEND_IRONCLAD")
        blk = b.s["player"]["block"]
        d = b.end_turn()
        h = d["hits_on_player"][0]
        if blk:
            q = f"进阶{asc}，瀑布巨兽在第{n}回合被打空生命，即将爆发后的你的回合你叠了{blk}点格挡，爆炸让你失去多少生命？"
            out.append(
                _app(
                    f"blk/{asc}/{n}",
                    [q],
                    f"{h['hp_loss']}点：爆炸{dmg}点，格挡吸收{h['blocked']}点。",
                    h["hp_loss"],
                )
            )
        w = r.clone()
        try:
            w.potion(0, target=0)
            d = w.end_turn()
            q = f"进阶{asc}，瀑布巨兽在第{n}回合被打空生命，它用完「即将爆发」之后你给它喝了虚弱药水，爆炸伤害是多少（无格挡）？"
            out.append(
                _app(
                    f"weak/{asc}/{n}",
                    [q],
                    f"{d['hits_on_player'][0]['dmg']}点：原本{dmg}点，虚弱×0.75向下取整。",
                    d["hits_on_player"][0]["dmg"],
                )
            )
        except ProbeError:
            pass
    return out


# ---------------------------------------------------------------- 第二幕


def apps_knowledge(asc: int) -> list[Record]:
    out = []
    names = {0: ("瓦解", "心灵腐化"), 1: ("瓦解", "懒惰"), 2: ("瓦解", "衰朽")}
    for mask in range(8):
        picks = [(mask >> i) & 1 for i in range(3)]
        it = iter(picks)

        def ch(pc: Record, legal: list[Record], it: Any = it) -> Record:
            p = next(it, 0)
            return next((a for a in legal if a.get("selection") == [p]), legal[0])

        r = Run(
            "KNOWLEDGE_DEMON_BOSS", asc=asc, seed=1001, deck=["ANGER"] * 10, choose=ch
        )
        for _ in range(9):
            r.end_turn()
        p = r.s["player"]
        c = r.clone()
        n = 0
        while c.can_play("ANGER") and n < 9:
            c.play("ANGER", target=0)
            n += 1
        chosen = "、".join(names[i][picks[i]] for i in range(3))
        q = (
            f"进阶{asc}，知识恶魔三次知识的诅咒你依次选了{chosen}。之后（没有其他相关效果时）你每回合抽几张、有几点能量，"
            f"回合结束受到多少瓦解伤害？"
        )
        a = (
            f"抽{len(r.hand())}张，{p['energy']}点能量，最多打{n if n < 9 else '不限'}张（0费牌测试），"
            f"瓦解{p['powers'].get('DISINTEGRATION', 0)}点。"
        )
        out.append(
            _app(
                f"curse/{asc}/{mask}",
                [q],
                a,
                {
                    "每回合抽牌": len(r.hand()),
                    "能量": p["energy"],
                    "瓦解伤害": p["powers"].get("DISINTEGRATION", 0),
                },
            )
        )
        q2 = f"进阶{asc}，三次知识的诅咒依次选了{chosen}，你身上的瓦解是多少层？"
        out.append(
            _app(
                f"dis/{asc}/{mask}",
                [q2],
                f"{p['powers'].get('DISINTEGRATION', 0)}层。",
                p["powers"].get("DISINTEGRATION", 0),
            )
        )
    return out


def apps_kaiser(asc: int) -> list[Record]:
    out = []
    for turn in range(1, 6):
        for tgt in ("Rocket", "Crusher", None):
            r = Run(
                "KAISER_CRAB_BOSS", asc=asc, seed=1001, deck=["STRIKE_IRONCLAD"] * 10
            )
            for _ in range(turn - 1):
                r.end_turn()
            if tgt:
                r.play("STRIKE_IRONCLAD", target=tgt)
            tele = r.telegraph()
            mv_c, mv_r = r.mon("Crusher")["move"], r.mon("Rocket")["move"]
            d = r.end_turn()
            hits: dict[str, list[int]] = {}
            for h in d["hits_on_player"]:
                hits.setdefault(h["dealer"].split(":")[1], []).append(h["dmg"])
            who = {"Rocket": "火箭", "Crusher": "碾碎爪", None: "谁都不打（不出牌）"}[
                tgt
            ]
            act = f"用打击打了{who}" if tgt else who
            if not hits:
                continue
            parts = []
            for k, zh in (("Crusher", "碾碎爪"), ("Rocket", "火箭")):
                parts.append(
                    f"{zh}{'＋'.join(map(str, hits[k]))}点"
                    if k in hits
                    else f"{zh}不攻击"
                )
            desc = "；".join(parts)
            behind = "碾碎爪" if tgt in ("Rocket", None) else "火箭"
            q = f"进阶{asc}，帝皇蟹战第{turn}回合，你{act}后结束回合，两只钳子分别打你多少（无格挡，不攻击记0）？"
            out.append(
                _app(
                    f"face/{asc}/{turn}/{tgt}",
                    [q],
                    desc + f"（此时{behind}在你背后，它的攻击×1.5）。",
                    {
                        "碾碎爪伤害": sum(hits.get("Crusher", [])),
                        "火箭伤害": sum(hits.get("Rocket", [])),
                    },
                )
            )
            _ = (tele, mv_c, mv_r)
    return out


def apps_entomancer(asc: int) -> list[Record]:
    out = []
    for wait in (0, 3, 6, 9):
        for card in ("STRIKE_IRONCLAD", "TWIN_STRIKE"):
            r = Run("ENTOMANCER_ELITE", asc=asc, seed=1001, deck=[card] * 10)
            for _ in range(wait):
                r.end_turn()
            hive = r.mon(0)["powers"].get("PERSONAL_HIVE", 0)
            d0 = _count(r, "DAZED")
            r.play(card, target=0)
            n = _count(r, "DAZED") - d0
            name = {"STRIKE_IRONCLAD": "打击（1段）", "TWIN_STRIKE": "双重打击（2段）"}[
                card
            ]
            q = f"进阶{asc}，蜂群术士的人体蜂房是{hive}层，你打出一张{name}命中它，会往你抽牌堆塞几张晕眩？"
            out.append(
                _app(
                    f"hive/{asc}/{hive}/{card}", [q], f"{n}张：每段命中塞{hive}张。", n
                )
            )
    return out


def apps_prism(asc: int) -> list[Record]:
    out = []
    for k in (0, 1, 2, 3):
        r = Run(
            "INFESTED_PRISMS_ELITE", asc=asc, seed=1001, deck=["DEFEND_IRONCLAD"] * 10
        )
        for _ in range(k):
            r.play("DEFEND_IRONCLAD")
        t = r.s["player"]["powers"].get("TAINTED", 0)
        blk = r.s["player"]["block"]
        d = r.end_turn()
        h = d["hits_on_player"][0]
        q = f"进阶{asc}开局，你对感染棱柱打出{k}张防御（共{blk}点格挡）后结束回合，它的刺击让你失去多少生命？"
        out.append(
            _app(
                f"taint/{asc}/{k}",
                [q],
                f"{h['hp_loss']}点：你有{t}层污染，刺击变成{h['dmg']}点，格挡吸收{h['blocked']}点。",
                h["hp_loss"],
            )
        )
    return out


def apps_insatiable(asc: int) -> list[Record]:
    out = []
    r = Run("THE_INSATIABLE_BOSS", asc=asc, seed=1002, deck=["DEFEND_IRONCLAD"] * 2)
    r.end_turn()
    plays = {}
    for _ in range(14):
        if r.over:
            break
        hand = [x for x in r.pile("hand") if x[0] == "FRANTIC_ESCAPE"]
        if hand and r.can_play("FRANTIC_ESCAPE"):
            c0 = min(x[2] for x in hand)
            e0 = r.s["player"]["energy"]
            r.play("FRANTIC_ESCAPE")
            paid = e0 - r.s["player"]["energy"]
            after = sorted(
                x[2]
                for p in ("discard_pile",)
                for x in r.pile(p)
                if x[0] == "FRANTIC_ESCAPE"
            )
            plays[c0] = (paid, max(after))
        else:
            r.end_turn()
    for c0, (paid, nxt) in sorted(plays.items()):
        q = f"进阶{asc}，你打出一张当前耗能{c0}的狂乱逃离，花了几点能量？它进弃牌堆后耗能变成多少？"
        out.append(
            _app(
                f"cost/{asc}/{c0}",
                [q],
                f"花{paid}点；之后耗能{nxt}（每打出一次这张牌耗能＋1）。",
                {"花费能量": paid, "之后耗能": nxt},
            )
        )
    return out


# ---------------------------------------------------------------- 第三幕


def apps_aeonglass(asc: int) -> list[Record]:
    out = []
    for per in (1, 2, 3):
        r = Run("AEONGLASS_BOSS", asc=asc, seed=1001, deck=["STRIKE_IRONCLAD"] * 10)
        got = None
        for t in range(1, 8):
            for _ in range(per):
                d = r.play("STRIKE_IRONCLAD", target=0)
                if d["cards_added"].get("hand", {}).get("WITHER") and got is None:
                    got = t
            if got:
                break
            r.end_turn()
        q = f"进阶{asc}，打永世沙漏时你每回合只打出{per}张牌，第几个回合会第一次因凋萎存在拿到凋萎？"
        out.append(
            _app(
                f"presence/{asc}/{per}", [q], f"第{got}个回合：累计打出第6张牌时。", got
            )
        )
    seen = set()
    for seed in (1001, 1002, 1003):
        r = Run("AEONGLASS_BOSS", asc=asc, seed=seed)
        uses = 0
        for _ in range(13):
            n = r.hand().count("WITHER")
            d = r.end_turn()
            hits = [
                h["dmg"]
                for h in d["hits_on_player"]
                if not str(h["dealer"]).startswith("enemy:")
            ]
            if n and (uses, n) not in seen:
                seen.add((uses, n))
                q = f"进阶{asc}，永世沙漏已经用过{uses}次加大力度，回合结束时你手里有{n}张凋萎（无格挡），一共受到多少伤害？"
                out.append(
                    _app(
                        f"wither/{asc}/{uses}/{n}",
                        [q],
                        f"{sum(hits)}点：每张{hits[0]}点。",
                        sum(hits),
                    )
                )
            if d["mons"][0]["performed"] == "INCREASING_INTENSITY_MOVE":
                uses += 1
    return out


def apps_queen(asc: int) -> list[Record]:
    out = []
    for kturn in range(3, 7):
        r = Run("QUEEN_BOSS", asc=asc, seed=1001, deck=BIG)
        for _ in range(kturn - 1):
            r.end_turn()
        try:
            kill(r, "TorchHeadAmalgam", max_turns=12)
        except ProbeError:
            continue
        q0 = r.mon("Queen")
        seq = []
        for _ in range(3):
            d = r.end_turn()
            m = next(x for x in d["mons"] if x["kind"] == "Queen")
            seq.append(m["performed"])
        from datagen.knowledge.boss_text import mv

        names = "、".join(mv("Queen", x) for x in seq)
        q = (
            f"进阶{asc}，女王战你从第{kturn}回合开始集中攻击火炬头聚合体，把它打死时女王有{q0['powers'].get('STRENGTH', 0)}点力量。"
            f"女王接下来三个回合的招式依次是？"
        )
        seq_names = [mv("Queen", x) for x in seq]
        wrong = [
            "、".join(seq_names[i] for i in order)
            for order in ((1, 0, 2), (2, 1, 0), (0, 2, 1), (1, 2, 0))
            if [seq_names[i] for i in order] != seq_names
        ]
        out.append(
            _app(
                f"after_amalgam/{asc}/{kturn}",
                [q],
                f"{names}。",
                ["choice", names, wrong[:3]],
            )
        )
    return out


def apps_test_subject(asc: int) -> list[Record]:
    out = []
    for k in (1, 2, 3):
        r = Run("TEST_SUBJECT_BOSS", asc=asc, seed=1001, deck=["DEFEND_IRONCLAD"] * 10)
        for _ in range(k):
            r.play("DEFEND_IRONCLAD")
        s = r.mon(0)["powers"].get("STRENGTH", 0)
        d = r.end_turn()
        q = f"进阶{asc}，实验体第一形态，你第1回合打出{k}张防御后结束回合，它的噬咬（基础{20 if asc < 8 else 22}点）打你多少（不算格挡）？"
        out.append(
            _app(
                f"enrage/{asc}/{k}",
                [q],
                f"{d['hits_on_player'][0]['dmg']}点：激怒让它获得{s}点力量。",
                d["hits_on_player"][0]["dmg"],
            )
        )
    r = Run("TEST_SUBJECT_BOSS", asc=asc, seed=1001, deck=BIG)
    form = 1
    use = 0
    for _ in range(30):
        if r.over:
            break
        r.play_all(["BLUDGEON"], target=0)
        dead = r.mon(0)["dead"]
        w0 = _count(r, "WOUND")
        d = r.end_turn()
        if dead:
            form += 1
            continue
        if form == 2 and d["mons"][0]["performed"] == "MULTI_CLAW":
            use += 1
            n = len(d["hits_on_player"])
            w = _count(r, "WOUND") - w0
            q = f"进阶{asc}，实验体第二形态第{use}次用多次爪击，你没有格挡，会受到几段攻击、得到几张伤口？"
            out.append(
                _app(
                    f"claw/{asc}/{use}",
                    [q],
                    f"{n}段，{w}张伤口（疼痛戳刺：每段未被格挡的伤害1张）。",
                    {"段数": n, "伤口张数": w},
                )
            )
    return out


def apps_bygone(asc: int) -> list[Record]:
    out = []
    for k in range(5):
        r = Run("BYGONE_EFFIGY_ELITE", asc=asc, seed=1001, deck=["ANGER"] * 10)
        for _ in range(k):
            r.play("ANGER", target=0)
        d = r.play("ANGER", target=0)
        dmg = d["hits_on_enemies"][0]["dmg"]
        q = f"进阶{asc}，你本回合已经打出{k}张牌，再对旧日雕像打出一张{T.card_name("ANGER")}（6点），造成多少伤害？"
        out.append(
            _app(
                f"slow/{asc}/{k}",
                [q],
                f"{dmg}点：缓慢让它本回合受到的攻击伤害＋{10 * k}%。",
                dmg,
            )
        )
    return out


def apps_gardeners(asc: int) -> list[Record]:
    out = []
    for k in (1, 2, 3):
        for card in ("STRIKE_IRONCLAD", "TWIN_STRIKE"):
            r = Run("PHANTASMAL_GARDENERS_ELITE", asc=asc, seed=1001, deck=[card] * 10)
            h0 = r.mon(0)["hp"]
            for _ in range(k):
                r.play(card, target=0)
            lost = h0 - r.mon(0)["hp"]
            name = {
                "STRIKE_IRONCLAD": "打击（6点）",
                "TWIN_STRIKE": "双重打击（5点×2）",
            }[card]
            q = f"进阶{asc}，同一回合对同一只花园幽灵鳗打出{k}张{name}，它一共失去多少生命？"
            out.append(
                _app(
                    f"skittish/{asc}/{k}/{card}",
                    [q],
                    f"{lost}点（第一次被命中后它获得格挡，后面的伤害先打格挡）。",
                    lost,
                )
            )
    return out


def apps_skulking(asc: int) -> list[Record]:
    out = []
    for deck, label in (
        (["STRIKE_IRONCLAD"] * 10, "打击"),
        (["TWIN_STRIKE"] * 10, "双重打击"),
        (["BLUDGEON+"] * 10, "升级重锤"),
    ):
        r = Run("SKULKING_COLONY_ELITE", asc=asc, seed=1001, deck=deck)
        h0 = r.mon(0)["hp"]
        ds = r.play_all([deck[0].rstrip("+")], target=0)
        dealt = sum(h["dmg"] for d in ds for h in d["hits_on_enemies"])
        lost = h0 - r.mon(0)["hp"]
        q = f"进阶{asc}，第1回合你用{len(ds)}张{label}对鬼祟珊瑚群打出共{dealt}点伤害，它失去多少生命？"
        out.append(
            _app(
                f"shell/{asc}/{label}",
                [q],
                f"{lost}点：硬化外壳每回合最多失去20点。",
                lost,
            )
        )
    return out


def apps_terror(asc: int) -> list[Record]:
    out = []
    for deck in (["BLUDGEON+"] * 10, ["BLUDGEON"] * 10):
        r = Run("TERROR_EEL_ELITE", asc=asc, seed=1001, deck=deck)
        for _ in range(8):
            if r.over:
                break
            m0 = r.mon(0)
            r.play_all(["BLUDGEON"], target=0)
            m1 = r.mon(0)
            if "SHRIEK" in m0["powers"] and not m1["dead"]:
                trig = m1["move"] == "STUN_MOVE"
                q = f"进阶{asc}，骇鳗生命{m0['hp']}、尖叫{m0['powers']['SHRIEK']}，你这回合打掉{m0['hp'] - m1['hp']}点，下一个敌人回合它会攻击吗？"
                out.append(
                    _app(
                        f"shriek/{asc}/{m0['hp']}/{m1['hp']}",
                        [q],
                        "不会：生命降到阈值以下，被击晕不行动，再下回合恐吓。"
                        if trig
                        else "会：生命仍高于阈值，照常出招。",
                        not trig,
                    )
                )
            if r.over:
                break
            r.end_turn()
    return out


def apps_byrdonis(asc: int) -> list[Record]:
    out = []
    r = Run("BYRDONIS_ELITE", asc=asc, seed=1001)
    for t in range(1, 7):
        tele = r.telegraph()[0][0]
        d = r.end_turn()
        q = f"进阶{asc}，多尼斯异鸟第{t}次出手（你无格挡、无减伤），这招打几段、每段多少？"
        hits = [h["dmg"] for h in d["hits_on_player"]]
        txt = "＋".join(map(str, hits))
        out.append(
            _app(
                f"terr/{asc}/{t}",
                [q],
                f"{txt}点（{'啄击3段' if len(hits) == 3 else '飞扑'}，已有{t - 1}点领地意识力量）。",
                {"段数": len(hits), "每段伤害": hits[0]}
                if len(set(hits)) == 1
                else sum(hits),
            )
        )
        _ = tele
    return out


def run_apps(args: tuple[str, int]) -> tuple[str, int, list[Record] | str]:
    enc, asc = args
    try:
        return enc, asc, APPS[enc](asc)
    except Exception as exc:  # noqa: BLE001 - 记录失败，交由汇总报错
        import traceback

        return (
            enc,
            asc,
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}",
        )


APPS: dict[str, Callable[[int], list[Record]]] = {
    "CEREMONIAL_BEAST_BOSS": apps_ceremonial,
    "THE_KIN_BOSS": apps_kin,
    "VANTOM_BOSS": apps_vantom,
    "LAGAVULIN_MATRIARCH_BOSS": apps_lagavulin,
    "SOUL_FYSH_BOSS": apps_soul_fysh,
    "WATERFALL_GIANT_BOSS": apps_waterfall,
    "KNOWLEDGE_DEMON_BOSS": apps_knowledge,
    "KAISER_CRAB_BOSS": apps_kaiser,
    "ENTOMANCER_ELITE": apps_entomancer,
    "INFESTED_PRISMS_ELITE": apps_prism,
    "THE_INSATIABLE_BOSS": apps_insatiable,
    "AEONGLASS_BOSS": apps_aeonglass,
    "QUEEN_BOSS": apps_queen,
    "TEST_SUBJECT_BOSS": apps_test_subject,
    "BYGONE_EFFIGY_ELITE": apps_bygone,
    "PHANTASMAL_GARDENERS_ELITE": apps_gardeners,
    "SKULKING_COLONY_ELITE": apps_skulking,
    "TERROR_EEL_ELITE": apps_terror,
    "BYRDONIS_ELITE": apps_byrdonis,
}
_ = pick_card


def apps_knights(asc: int) -> list[Record]:
    out = []
    for card, label in (
        ("STRIKE_IRONCLAD+", "升级打击（9点）"),
        ("BLUDGEON+", "升级重锤（42点）"),
        ("TWIN_STRIKE+", "升级双重打击（7点×2）"),
    ):
        r = Run("KNIGHTS_ELITE", asc=asc, seed=1001, deck=[card] * 12)
        for _ in range(2):
            r.end_turn()
        c = card.rstrip("+")
        if not r.can_play(c):
            continue
        d = r.play(c, target="FlailKnight")
        dmg = [h["dmg"] for h in d["hits_on_enemies"]]
        txt = "＋".join(map(str, dmg))
        q = (
            f"进阶{asc}，魔法骑士已经对你用了抑制且还活着，你对连枷骑士打出一张{label}，"
            + ("造成几段伤害、每段多少？" if len(dmg) > 1 else "造成多少伤害？")
        )
        out.append(
            _app(
                f"dampen/{asc}/{c}",
                [q],
                f"{txt}点：抑制让它按未升级结算。",
                {"段数": len(dmg), "每段伤害": dmg[0]} if len(dmg) > 1 else dmg[0],
            )
        )
    for k in (0, 1, 2):
        r = Run("KNIGHTS_ELITE", asc=asc, seed=1002, deck=["STRIKE_IRONCLAD"] * 12)
        r.end_turn()
        for _ in range(k):
            r.play("STRIKE_IRONCLAD", target="FlailKnight")
        n = len(r.hand())
        d = r.end_turn()
        ex = sum(d["cards_added"].get("exhaust_pile", {}).values())
        q = f"进阶{asc}，幽灵骑士已用恶咒且还活着，你这回合打了{k}张牌，回合结束时手里还剩{n}张，会有几张被消耗？"
        out.append(
            _app(
                f"hex/{asc}/{k}",
                [q],
                f"{ex}张：恶咒让你所有牌都有虚无，手里剩的全部被消耗。",
                ex,
            )
        )
    return out


def apps_decimillipede(asc: int) -> list[Record]:
    out = []
    for wait in (0, 1, 2):
        r = Run("DECIMILLIPEDE_ELITE", asc=asc, seed=1001, deck=BIG)
        for _ in range(wait):
            r.end_turn()
        t0 = r.s["round"]
        kill(r, 0)
        died = r.s["round"]
        back = None
        for _ in range(4):
            r.end_turn()
            if not r.mon(0)["dead"]:
                back = (r.s["round"], r.mon(0)["hp"])
                break
        if back:
            q = f"进阶{asc}，你在第{died}回合打死了残杀千足虫的一段（另外两段还活着），它在第几个回合开始时已经复活？有多少生命？"
            out.append(
                _app(
                    f"reattach/{asc}/{died}",
                    [q],
                    f"第{back[0]}个回合开始时已复活（中间躺了一个敌人回合），生命{back[1]}。",
                    {"复活回合": back[0], "复活生命": back[1]},
                )
            )
        _ = t0
    return out


def apps_soul_nexus(asc: int) -> list[Record]:
    out = []
    r = Run(
        "SOUL_NEXUS_ELITE",
        asc=asc,
        seed=1001,
        deck=["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 5,
    )
    for _ in range(10):
        mv = r.mon(0)["move"]
        r.end_turn()
        if mv == "DRAIN_LIFE_MOVE":
            p = r.s["player"]["powers"]
            if r.can_play("STRIKE_IRONCLAD"):
                d = r.clone().play("STRIKE_IRONCLAD", target=0)
                dmg = d["hits_on_enemies"][0]["dmg"]
                q = f"进阶{asc}，灵魂枢纽刚用完汲取生命，你在接下来的回合打出一张打击（6点），造成多少伤害？"
                out.append(
                    _app(
                        f"drain_strike/{asc}",
                        [q],
                        f"{dmg}点：汲取生命给了你{p.get('WEAK', 0)}层虚弱，攻击伤害×0.75。",
                        dmg,
                    )
                )
            break
    return out


def apps_mecha(asc: int) -> list[Record]:
    out = []
    r = Run("MECHA_KNIGHT_ELITE", asc=asc, seed=1001)
    n = 0
    for _ in range(10):
        d = r.end_turn()
        if d["mons"][0]["performed"] == "HEAVY_CLEAVE":
            n += 1
            dmg = next(
                h["dmg"]
                for h in d["hits_on_player"]
                if str(h["dealer"]).startswith("enemy:")
            )
            q = f"进阶{asc}，你一直不打机甲骑士，它第{n}次重斩打你多少（无格挡）？"
            out.append(
                _app(
                    f"cleave/{asc}/{n}",
                    [q],
                    f"{dmg}点：每次举起蓄力＋5力量，力量逐轮叠加。",
                    dmg,
                )
            )
    return out


APPS.update(
    {
        "KNIGHTS_ELITE": apps_knights,
        "DECIMILLIPEDE_ELITE": apps_decimillipede,
        "SOUL_NEXUS_ELITE": apps_soul_nexus,
        "MECHA_KNIGHT_ELITE": apps_mecha,
    }
)
