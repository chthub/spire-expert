"""首领／精英手工精选题：每道题是一个具体战斗局面，围绕“这个敌人独有的机制会让哪个数值随玩家操作而变”出题。

设计方式：先写出题意图（考哪条机制、常见错答），再用原生对局（合法动作推进）构造局面并读出答案；题面数字全部来自引擎。
自变量是玩家可控的东西（打几张某类牌、多少格挡、哪回合击杀、先杀谁、选哪个选项、何时上毒），因变量是引擎结算结果。

每个函数返回 ``{"sit", "intent", "q", "a", "short", "exam"}`` 列表；``exam=True`` 的局面只进题库。
``short`` 是可判分的金标：整数、布尔、``{键: 值}``（题库按 JSON 对象作答，一键一值），或
``["choice", 正确项, [干扰项…]]``（题库出成选择题）；不写“12/11”这类需要猜格式的拼接文字。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import partial
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.boss_cases import BIG, kill
from datagen.knowledge.boss_observe import (
    TOUCHED,
    ProbeError,
    Run,
    replay_spec,
    with_character,
)
from datagen.knowledge.boss_text import mvq

Record = dict[str, Any]
ENERGY = ["ECTOPLASM", "SOZU"]  # 不用贤者之石：它会给敌人＋1力量
PILES_ZH = ("手牌", "弃牌堆", "抽牌堆", "消耗牌堆")


ENERGY_RELICS = ("SOZU", "ECTOPLASM")
NATURAL_HP = 100  # 题面不写生命时，按正常对局的生命上限看：走完这局失去的生命超过它，局面就靠了异常生命


def _energy_needed(r: Run) -> bool:
    """这局有没有哪个回合花掉超过3点能量（基础能量），即靠了额外能量遗物。"""
    spent = 0
    for d in r.history:
        if d["kind"] == "end_turn":
            spent = 0
            continue
        if d["kind"] == "play":
            a, b = d["player_energy"]
            spent += max(0, a - b)
            if spent > 3:
                return True
    return False


def _hp_lost(r: Run) -> int:
    return max(0, r.start["player"]["hp"] - min([r.start["player"]["hp"]] + [d["after"]["player"]["hp"] for d in r.history]))


def _with_relics(q: str, relics: list[str]) -> str:
    """题面写明给能量的遗物（官方名＋效果），插在“进阶N，（你是X，）”之后。"""
    from datagen.knowledge.gold_v1_names import relic_text

    if not relics or all(str(T.official_name(x, "relic")) in q for x in relics):
        return q
    text = "、".join(f"{T.official_name(x, 'relic')}（{relic_text(x)}）" for x in relics)
    m = re.match(r"^(实战局面：)?进阶\d+，(你是[^，。]+[，。])?", q)
    if m:
        return q[: m.end()] + f"带着{text}，" + q[m.end():]
    return f"你带着{text}。" + q


def it(sit: str, intent: str, q: str, a: str, short: Any, exam: bool = False) -> Record:
    runs = [r for r in TOUCHED[-2:] if r.trail]
    specs = [replay_spec(r) for r in runs]
    TOUCHED.clear()
    q = with_character(q)
    energy = sorted({x for r in runs if _energy_needed(r) for x in r.init_kw.get("relics", []) if x in ENERGY_RELICS})
    q = _with_relics(q, energy)
    hp_lost = max([_hp_lost(r) for r in runs] + [0])
    unnatural = hp_lost > NATURAL_HP
    return {
        "unnatural_hp": unnatural,
        # 题面叙述的是“长期只结束回合／一直推进”的打法，而正常生命撑不到：不能进题库（训练里留着）
        "exam_unnatural": unnatural and bool(re.search(r"一直(只结束回合|不出手)|每回合最多|会在第几个回合|能打死", q)),
        "energy_relics_shown": energy,
        "sit": sit,
        "intent": intent,
        "q": q,
        "a": a,
        "short": short if isinstance(short, (dict, list, bool)) else str(short),
        "exam": exam,
        "replay": specs,
    }


def attach_steps(items: list[Record]) -> list[Record]:
    """按动作轨迹在 RunManager 里重放出逐步日志，写进答案（结论＋引擎逐步结算过程）。"""
    from datagen.knowledge.boss_observe import replay_steps

    for h in items:
        blocks: list[list[str]] = []
        ok_all = True
        for spec in h.pop("replay", []):
            lines, ok = replay_steps(spec)
            ok_all &= ok
            if ok and lines:
                blocks.append(lines)
        h["steps_ok"] = ok_all
        if not blocks:
            h["steps"] = []
            continue
        if len(blocks) == 1:
            h["steps"] = blocks[0]
            text = "；".join(f"{i}. {x}" for i, x in enumerate(blocks[0], 1))
        else:
            h["steps"] = [x for b in blocks for x in b]
            text = "；".join(
                f"情形{'一二'[j]}：" + "；".join(f"{i}. {x}" for i, x in enumerate(b, 1)) for j, b in enumerate(blocks[:2])
            )
        h["a"] = f"{h['a']}\n过程（引擎逐步记录）：{text}。"
    return items


def ehits(d: Record) -> list[Record]:
    return [h for h in d["hits_on_player"] if str(h["dealer"]).startswith("enemy:")]


def plus(xs: list[int]) -> str:
    return "＋".join(map(str, xs))


# ---------------------------------------------------------------- 实验体


def hand_test_subject(asc: int) -> list[Record]:
    out: list[Record] = []
    bite = 22 if asc >= 8 else 20
    gain = 3 if asc >= 8 else 2
    # 第一形态：激怒 × 打出的技能牌数 × 易伤（颅骨重击）× 格挡
    for k in (1, 2, 3):
        r = Run(
            "TEST_SUBJECT_BOSS",
            asc=asc,
            seed=1001,
            deck=["DEFEND_IRONCLAD"] * 12,
            relics=ENERGY,
        )
        r.end_turn()  # 第1回合：噬咬
        r.end_turn()  # 第2回合：颅骨重击，给你易伤
        vul = r.s["player"]["powers"].get("VULNERABLE", 0)
        s_before = r.mon(0)["powers"].get("STRENGTH", 0)
        for _ in range(k):
            r.play("DEFEND_IRONCLAD")
        s = r.mon(0)["powers"].get("STRENGTH", 0) - s_before
        blk = r.s["player"]["block"]
        d = r.end_turn()
        h = ehits(d)[0]
        out.append(
            it(
                f"enrage_vuln/{asc}/{k}",
                "激怒随技能牌数加力量，再叠加易伤与格挡；常错：忘了技能也会让它变强，或忘了易伤乘在加完力量之后",
                f"进阶{asc}，实验体第一形态刚用颅骨重击给了你{vul}层易伤，下一招是噬咬（基础{bite}）。这回合你打了{k}张防御，共{blk}点格挡，然后结束回合。噬咬打你多少、你实际掉多少血？",
                f"噬咬造成{h['dmg']}点，你掉{h['hp_loss']}点血。{k}张防御是技能，激怒让它获得{s}点力量（每张{gain}点）；(基础{bite}＋{s})×1.5易伤后再扣{h['blocked']}点格挡。",
                {"噬咬伤害": h["dmg"], "掉血": h["hp_loss"]},
                exam=(k == 2),
            )
        )
    for weak in (False, True):
        r = Run(
            "TEST_SUBJECT_BOSS",
            asc=asc,
            seed=1001,
            deck=["DEFEND_IRONCLAD"] * 12,
            relics=ENERGY,
            potions=["WEAK_POTION"],
        )
        for _ in range(2):
            r.play("DEFEND_IRONCLAD")
        if weak:
            r.potion(0, target=0)
        s = r.mon(0)["powers"].get("STRENGTH", 0)
        blk = r.s["player"]["block"]
        d = r.end_turn()
        h = ehits(d)[0]
        cond = "又给它喝了虚弱药水" if weak else "没给它上虚弱"
        out.append(
            it(
                f"enrage_weak/{asc}/{int(weak)}",
                "激怒加的力量与虚弱的先后：先加力量再×0.75",
                f"进阶{asc}，实验体第一形态第1回合，你打出2张防御（共{blk}点格挡），{cond}，它的噬咬（基础{bite}）打你多少？",
                f"{h['dmg']}点，格挡挡掉{h['blocked']}点。2张技能让它得到{s}点力量"
                + ("，再按虚弱×0.75向下取整。" if weak else "。"),
                h["dmg"],
                exam=(weak and asc == 10),
            )
        )
    # 第二形态：疼痛戳刺 × 格挡 × 爪击段数
    r = Run(
        "TEST_SUBJECT_BOSS",
        asc=asc,
        seed=1002,
        deck=["BLUDGEON+"] * 5 + ["DEFEND_IRONCLAD"] * 7,
        relics=ENERGY,
    )
    form, claw = 1, 0
    for _ in range(40):
        if r.over or form > 2:
            break
        if form == 1:
            while r.can_play("BLUDGEON") and not r.mon(0)["dead"]:
                r.play("BLUDGEON", target=0)
            dead = r.mon(0)["dead"]
            r.end_turn()
            if dead:
                form = 2
            continue
        claw += 1
        n = 0
        while r.can_play("DEFEND_IRONCLAD") and n < [2, 4, 0, 3][(claw - 1) % 4]:
            r.play("DEFEND_IRONCLAD")
            n += 1
        blk = r.s["player"]["block"]
        w0 = sum(
            1
            for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
            for x in r.pile(p)
            if x[0] == "WOUND"
        )
        d = r.end_turn()
        hs = ehits(d)
        w1 = sum(
            1
            for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
            for x in r.pile(p)
            if x[0] == "WOUND"
        )
        through = sum(1 for h in hs if h["hp_loss"] > 0)
        out.append(
            it(
                f"stabs/{asc}/{claw}/{blk}",
                "疼痛戳刺按“未被格挡的段数”塞伤口，段数随爪击次数＋1；常错：按爪击次数或总伤害算",
                f"进阶{asc}，实验体第二形态第{claw}次用多次爪击（每段{hs[0]['dmg']}点），你这回合有{blk}点格挡。你会挨几段穿透格挡的伤害、得到几张伤口？",
                f"这次爪击共{len(hs)}段；{blk}点格挡从第一段开始吸收，完全挡住{len(hs) - through}段，其余{through}段有伤害穿透，所以塞{w1 - w0}张伤口进弃牌堆（每段未被格挡的伤害1张）。",
                {"穿透段数": through, "伤口张数": w1 - w0},
                exam=(claw == 3),
            )
        )
        if claw >= 4:
            break
    # 第三形态：天罚的无实体回合与普通回合
    for card, label in (
        ("BLUDGEON+", "升级重锤（42点）"),
        ("TWIN_STRIKE", "双重打击（5点×2）"),
    ):
        r = Run(
            "TEST_SUBJECT_BOSS",
            asc=asc,
            seed=1003,
            deck=["BLUDGEON+"] * 6 + [card] * 4,
            relics=ENERGY,
        )
        form = 1
        rows: dict[bool, list[int]] = {}
        for _ in range(40):
            if r.over:
                break
            m = r.mon(0)
            if form == 3:
                inta = "INTANGIBLE" in m["powers"]
                base = card.rstrip("+")
                if inta not in rows and r.can_play(base):
                    d = r.clone().play(base, target=0)
                    rows[inta] = [h["hp_loss"] for h in d["hits_on_enemies"]]
                if len(rows) == 2:
                    break
                r.end_turn()
                continue
            while r.can_play("BLUDGEON") and not r.mon(0)["dead"]:
                r.play("BLUDGEON", target=0)
            dead = r.mon(0)["dead"]
            r.end_turn()
            if dead:
                form += 1
        if len(rows) == 2:
            out.append(
                it(
                    f"nemesis/{asc}/{card}",
                    "天罚隔回合给无实体：同一张牌在两种回合差距巨大；多段攻击每段都压成1",
                    f"进阶{asc}，实验体第三形态。你手里有一张{label}：在它身上有无实体的回合打出，和在没有无实体的回合打出，它各掉多少血？",
                    f"有无实体时掉{sum(rows[True])}点（无实体让每次伤害最多1点：{plus(rows[True])}），没有无实体时掉{sum(rows[False])}点（{plus(rows[False])}）。天罚让它每隔一个回合获得1层无实体。",
                    {
                        "有无实体时掉血": sum(rows[True]),
                        "没有无实体时掉血": sum(rows[False]),
                    },
                    exam=(card == "TWIN_STRIKE" and asc == 10),
                )
            )
    # 击杀后不可选中
    deck = ["BLUDGEON+"] * 4 + [
        "STRIKE_IRONCLAD",
        "THUNDERCLAP",
        "INFLAME",
        "INFLAME",
        "ANGER",
        "SHRUG_IT_OFF",
    ]
    for seed in range(1001, 1400):
        r = Run(
            "TEST_SUBJECT_BOSS",
            asc=asc,
            seed=seed,
            deck=deck,
            potions=["FIRE_POTION", "BLOCK_POTION"],
            relics=ENERGY,
        )
        for _ in range(8):
            while r.can_play("BLUDGEON") and not r.mon(0)["dead"]:
                r.play("BLUDGEON", target=0)
            if r.mon(0)["dead"]:
                break
            r.end_turn()
        hand = r.hand()
        if not r.mon(0)["dead"] or not {
            "STRIKE_IRONCLAD",
            "INFLAME",
            "THUNDERCLAP",
            "SHRUG_IT_OFF",
        } <= set(hand):
            continue
        ok = {
            c: r.can_play(c)
            for c in (
                "STRIKE_IRONCLAD",
                "ANGER",
                "THUNDERCLAP",
                "SHRUG_IT_OFF",
                "INFLAME",
            )
            if c in hand
        }
        cant = [c for c, v in ok.items() if not v]
        can = [c for c, v in ok.items() if v]
        zh = {c: T.card_name(c) for c in ok}
        {
            a["slot"]
            for a in r.cs.legal_actions()
            if a["action"] in ("potion", "drink_potion")
        }
        out.append(
            it(
                f"untarget/{asc}",
                "击杀一个形态后同回合它不可被选中：指定它为目标的牌和药水都打不出；常错：以为溢出伤害或继续攻击能打下一形态",
                f"进阶{asc}，你用升级重锤把实验体第一形态打死了，手里还剩{'、'.join(zh[c] for c in hand if c in zh)}，药水栏有火焰药水和格挡药水。这回合剩下的哪些还能用？",
                f"能用：{'、'.join(zh[c] for c in can)}和格挡药水；不能用：{'、'.join(zh[c] for c in cant)}和火焰药水。它在本回合不可被选中，需要它当目标的牌和药水都打不出；{T.card_name("THUNDERCLAP")}这类群攻能打出但打不到它，不指定敌人的技能、能力照常。",
                {
                    **{zh[c]: c in can for c in ok},
                    "火焰药水": False,
                    "格挡药水": True,
                },
                exam=(asc == 10),
            )
        )
        c = r.clone()
        c.end_turn()
        m = c.mon(0)
        d = c.end_turn()
        out.append(
            it(
                f"overkill/{asc}",
                "溢出伤害不带到下一形态、复活回合不行动",
                f"进阶{asc}，实验体第一形态只剩{16 if asc < 8 else 27}点生命，你用升级重锤（42点）打死它。下一个敌人回合它做什么？再下一个敌人回合呢？",
                f"下一个敌人回合它以第二形态满血复活（{m['hp']}／{m['max_hp']}），不攻击；溢出伤害不带过去。再下一个敌人回合它用多次爪击，打你{plus([h['dmg'] for h in ehits(d)])}。",
                m["hp"],
            )
        )
        break
    return out


# ---------------------------------------------------------------- 无厌沙虫


def hand_insatiable(asc: int) -> list[Record]:
    out: list[Record] = []
    for per in (1, 3):
        r = Run("THE_INSATIABLE_BOSS", asc=asc, seed=1001, deck=["DEFEND_IRONCLAD"] * 5)
        for _ in range(60):
            if r.over:
                break
            n = 0
            while n < per and r.can_play("FRANTIC_ESCAPE"):
                r.play("FRANTIC_ESCAPE")
                n += 1
            r.end_turn()
        out.append(
            it(
                f"budget/{asc}/{per}",
                "狂乱逃离每打一次自身耗能＋1，3能量下续命有上限；常错：以为每回合打1张就能无限续",
                f"进阶{asc}，打无厌沙虫时你从第2回合起每回合最多打{per}张狂乱逃离（每次挑最便宜的，只有3点能量，不打别的），会在第几个回合被沙坑吞掉？",
                f"第{r.s['round']}个回合（结局：{'被沙坑杀死' if r.phase == 'Defeat' else r.phase}）。6张狂乱逃离每打一次都贵1点，最后全都打不起，沙坑开始倒数归零。",
                r.s["round"],
                exam=(per == 3),
            )
        )
    for frantic in (False, True):
        r = Run(
            "THE_INSATIABLE_BOSS",
            asc=asc,
            seed=1003,
            deck=["BLUDGEON+"] * 8,
            relics=ENERGY,
        )
        for _ in range(40):
            if r.over:
                break
            if frantic:
                while (
                    r.can_play("FRANTIC_ESCAPE")
                    and r.mon(0)["powers"].get("SANDPIT", 9) < 3
                ):
                    r.play("FRANTIC_ESCAPE")
            while r.can_play("BLUDGEON"):
                r.play("BLUDGEON", target=0)
            r.end_turn()
        hp0 = 341 if asc >= 8 else 321
        out.append(
            it(
                f"race/{asc}/{int(frantic)}",
                "沙坑是限时：不续命必须在第5个敌人回合开始前打出全部生命",
                f"进阶{asc}，你每回合有5点能量、牌组全是升级重锤（42点），{'沙坑低于3时就打狂乱逃离续命' if frantic else '一张狂乱逃离都不打'}。能打死{hp0}血的无厌沙虫吗？",
                (
                    "能，第" + str(r.s["round"]) + "回合胜利。"
                    if r.phase == "Victory"
                    else f"不能，第{r.s['round']}个敌人回合开始时沙坑归零，你直接死亡。"
                )
                + (
                    "沙坑第5个敌人回合开始时才归零，在那之前打出的伤害够不够它的生命，决定了结局。"
                    if not frantic
                    else "用狂乱逃离把沙坑维持住，换来足够的回合把它打死。"
                ),
                r.phase == "Victory",
                exam=(frantic and asc == 10),
            )
        )
    return out


# ---------------------------------------------------------------- 乐加维林族母


def hand_lagavulin(asc: int) -> list[Record]:
    out: list[Record] = []
    for relic in (True, False):
        r = Run(
            "LAGAVULIN_MATRIARCH_BOSS",
            asc=asc,
            seed=1001,
            character="Silent",
            deck=["DEFEND_SILENT"] * 10,
            relics=["TWISTED_FUNNEL"] if relic else [],
        )
        first: tuple[int, list[int]] = (0, [0])
        for t in range(1, 7):
            d = r.end_turn()
            if ehits(d) and first[0] == 0:
                first = (t, [h["dmg"] for h in ehits(d)])
        out.append(
            it(
                f"funnel/{asc}/{int(relic)}",
                "中毒造成的生命损失会叫醒她（格挡挡不住毒）；扭曲漏斗开局就上毒",
                f"进阶{asc}，静默猎手{'带着扭曲漏斗（开局给所有敌人4层中毒）' if relic else '没有任何上毒手段'}，对乐加维林族母一直只结束回合，她在第几个敌人回合第一次攻击你？",
                f"第{first[0]}个敌人回合（斩击{first[1][0]}点）。"
                + (
                    "开局的中毒在她第一个回合开始时掉血，掉血就醒，那回合不行动，下回合起攻击。"
                    if relic
                    else "没人打她，就睡满3回合，第4回合开始攻击。"
                ),
                first[0],
                exam=(asc == 10 and relic),
            )
        )
    for when in (2, 3):
        r = Run(
            "LAGAVULIN_MATRIARCH_BOSS",
            asc=asc,
            seed=1001,
            character="Silent",
            deck=["DEADLY_POISON"] * 10,
        )
        for _ in range(when - 1):
            r.end_turn()
        blk = r.mon(0)["block"]
        r.play("DEADLY_POISON", target=0)
        first_turn = 0
        for t in range(when, when + 4):
            d = r.end_turn()
            if ehits(d):
                first_turn = t
                break
        out.append(
            it(
                f"poison_card/{asc}/{when}",
                "上毒牌不受她的格挡影响，毒伤一掉血就叫醒",
                f"进阶{asc}，乐加维林族母还在沉睡、身上有{blk}点格挡，你在第{when}回合打出一张致命毒药（5层中毒），之后只结束回合。她第几个回合开始攻击？",
                f"第{first_turn}个回合。中毒在她回合开始时直接扣生命、无视格挡，第{when}个敌人回合就被毒醒（那回合不行动），下一回合攻击。",
                first_turn,
                exam=(when == 3 and asc == 0),
            )
        )
    # 汲取后的实际数值与能否挡住
    for k_target in (1, 2, 3):
        r = Run(
            "LAGAVULIN_MATRIARCH_BOSS",
            asc=asc,
            seed=1003,
            deck=["DEFEND_IRONCLAD+"] * 5 + ["STRIKE_IRONCLAD+"] * 5,
            relics=ENERGY,
        )
        k = 0
        for _ in range(20):
            d = r.end_turn()
            if d["mons"][0]["performed"] == "SOUL_SIPHON":
                k += 1
                if k == k_target:
                    break
        if k != k_target:
            continue
        p = r.s["player"]["powers"]
        tele = r.telegraph()[0][0]
        c = r.clone()
        nd = 0
        while c.can_play("DEFEND_IRONCLAD"):
            c.play("DEFEND_IRONCLAD")
            nd += 1
        blk = c.s["player"]["block"]
        ns = 0
        dmg = []
        while c.can_play("STRIKE_IRONCLAD"):
            dd = c.play("STRIKE_IRONCLAD", target=0)
            dmg += [h["dmg"] for h in dd["hits_on_enemies"]]
            ns += 1
        d = c.end_turn()
        h = ehits(d)
        lost = sum(x["hp_loss"] for x in h)
        out.append(
            it(
                f"siphon_turn/{asc}/{k_target}",
                "灵魂汲取叠加后力量／敏捷为负：每张防御、打击都按负值结算，再和她涨了力量的攻击对比",
                f"进阶{asc}，乐加维林族母已经用了{k_target}次灵魂汲取（你力量{p.get('STRENGTH', 0)}、敏捷{p.get('DEXTERITY', 0)}）。这回合你打出{nd}张升级防御和{ns}张升级打击，下一招是{tele.get('amount')}基础伤害的攻击。你能挡多少、打出多少伤害、最后掉多少血？",
                f"共{blk}点格挡（每张{blk // nd if nd else 0}点），打击每张{dmg[0] if dmg else 0}点；她那下打{plus([x['dmg'] for x in h])}，你掉{lost}点。升级防御8点、升级打击9点都被负的敏捷、力量扣掉，而她的攻击加上了汲取来的力量。",
                {
                    "格挡": blk,
                    "每张打击伤害": dmg[0] if dmg else 0,
                    "掉血": lost,
                },
                exam=(k_target == 2),
            )
        )
    return out


# ---------------------------------------------------------------- 瀑布巨兽


def hand_waterfall(asc: int) -> list[Record]:
    out: list[Record] = []
    kills: dict[int, int] = {}
    for start in range(7):
        r = Run(
            "WATERFALL_GIANT_BOSS",
            asc=asc,
            seed=1002,
            deck=["BLUDGEON+"] * 10,
            relics=ENERGY,
        )
        for _ in range(start):
            r.end_turn()
        while r.mon(0)["hp"] < 100000 and not r.over:
            r.play_all(["BLUDGEON"], target=0)
            if r.mon(0)["hp"] > 100000:
                break
            r.end_turn()
        n = r.s["round"]
        r.end_turn()
        kills.setdefault(n, r.telegraph()[0][0]["amount"])
    ns = sorted(kills)
    for i, n in enumerate(ns[:-1]):
        m = ns[i + 1]
        out.append(
            it(
                f"delay/{asc}/{n}/{m}",
                "蒸汽喷发活着时每回合＋3，晚杀一回合爆炸就多3点；常错：以为爆炸是固定值",
                f"进阶{asc}，你第{n}回合就能把瀑布巨兽打空，也可以拖到第{m}回合再打空。两种选择之后的爆炸各打你多少？",
                f"第{n}回合击杀爆炸{kills[n]}点，第{m}回合击杀爆炸{kills[m]}点。它每多活一回合蒸汽喷发就＋3，爆炸伤害等于死时的层数。",
                {
                    f"第{n}回合击杀时爆炸伤害": kills[n],
                    f"第{m}回合击杀时爆炸伤害": kills[m],
                },
                exam=(i % 3 == 2),
            )
        )
    # 虚弱时机
    r = Run(
        "WATERFALL_GIANT_BOSS",
        asc=asc,
        seed=1001,
        deck=BIG,
        potions=["WEAK_POTION", "WEAK_POTION"],
    )
    while r.mon(0)["hp"] < 100000 and not r.over:
        r.play_all(["BLUDGEON"], target=0)
        if r.mon(0)["hp"] > 100000:
            break
        r.end_turn()
    n = r.s["round"]
    r.end_turn()
    raw = r.telegraph()[0][0]["amount"]
    w = r.clone()
    w.potion(0, target=0)
    weak_hit = ehits(w.end_turn())[0]["dmg"]
    out.append(
        it(
            f"weak_timing/{asc}",
            "虚弱要在“即将爆发”之后上才有效；击杀前上的会在它假死时被清掉",
            f"进阶{asc}，瀑布巨兽在第{n}回合被你打空生命，随后它用{mvq('WaterfallGiant', 'ABOUT_TO_BLOW')}，记下的爆炸伤害是{raw}点。做法A：在打空它的前一个玩家回合给它上虚弱；做法B：在它用完{mvq('WaterfallGiant', 'ABOUT_TO_BLOW')}之后的那个玩家回合给它上虚弱。两种做法下爆炸各打你多少？",
            f"做法A仍是{raw}点（虚弱在它生命被打空时被清掉），做法B是{weak_hit}点（攻击×0.75，向下取整）。",
            {"做法A爆炸伤害": raw, "做法B爆炸伤害": weak_hit},
        )
    )
    # 手里的格挡够不够
    for nd in (2, 4):
        r = Run(
            "WATERFALL_GIANT_BOSS",
            asc=asc,
            seed=1001,
            deck=["BLUDGEON+"] * 6 + ["DEFEND_IRONCLAD"] * 6,
            relics=ENERGY,
        )
        while r.mon(0)["hp"] < 100000 and not r.over:
            r.play_all(["BLUDGEON"], target=0)
            if r.mon(0)["hp"] > 100000:
                break
            r.end_turn()
        n = r.s["round"]
        r.end_turn()
        amt = r.telegraph()[0][0]["amount"]
        k = 0
        while r.can_play("DEFEND_IRONCLAD") and k < nd:
            r.play("DEFEND_IRONCLAD")
            k += 1
        blk = r.s["player"]["block"]
        h = ehits(r.end_turn())[0]
        out.append(
            it(
                f"block/{asc}/{k}",
                "爆炸是攻击，格挡照常吸收",
                f"进阶{asc}，瀑布巨兽第{n}回合被打空，爆炸会打{amt}点。你在它爆炸前的回合打出{k}张防御（共{blk}点格挡），最后掉多少血？",
                f"掉{h['hp_loss']}点：格挡吸收{h['blocked']}点。",
                h["hp_loss"],
                exam=(nd == 4 and asc == 0),
            )
        )
    return out


# ---------------------------------------------------------------- 仪式兽


def hand_ceremonial(asc: int) -> list[Record]:
    out: list[Record] = []
    thr = 160 if asc >= 8 else 150
    for waits in (1, 2, 3):
        r = Run(
            "CEREMONIAL_BEAST_BOSS",
            asc=asc,
            seed=1001,
            deck=["BLUDGEON+"] * 10,
            relics=ENERGY,
        )
        for _ in range(waits):
            r.end_turn()
        uses = waits - 1
        s0, hp0 = 0, 0
        for _ in range(8):
            s0 = r.mon(0)["powers"].get("STRENGTH", 0)
            hp0 = r.mon(0)["hp"]
            while r.can_play("BLUDGEON") and r.mon(0)["move"] != "STUN":
                r.play("BLUDGEON", target=0)
            if r.mon(0)["move"] == "STUN":
                break
            r.end_turn()
            uses += 1
        h1 = [h["dmg"] for h in ehits(r.end_turn())]
        h2 = [h["dmg"] for h in ehits(r.end_turn())]
        out.append(
            it(
                f"strip/{asc}/{waits}",
                "能力「横冲直撞」触发时清掉之前招式「横冲直撞」叠的全部力量；被击晕回合不打人",
                f"进阶{asc}，仪式兽已经用了{uses}次招式「横冲直撞」，身上{s0}点力量、生命{hp0}。这回合你把它打到{thr}以下，接下来两个敌人回合它各打你多少？它的力量变成多少？",
                f"第一个敌人回合{sum(h1)}点（被击晕不行动），第二个回合{sum(h2)}点（野兽咆哮不攻击，给你昏眩）；它的{s0}点力量在能力触发时当场清零。",
                {
                    "第一个敌人回合伤害": sum(h1),
                    "第二个敌人回合伤害": sum(h2),
                    "力量": r.mon(0)["powers"].get("STRENGTH", 0),
                },
                exam=(waits == 2),
            )
        )
    r = Run(
        "CEREMONIAL_BEAST_BOSS", asc=asc, seed=1002, deck=["ANGER"] * 10, relics=ENERGY
    )
    for _ in range(25):
        if r.over:
            break
        if r.s["player"]["powers"].get("RINGING"):
            n = 0
            while r.can_play("ANGER") and n < 9:
                r.play("ANGER", target=0)
                n += 1
            out.append(
                it(
                    f"ringing/{asc}",
                    "昏眩只看张数不看能量",
                    f"进阶{asc}，仪式兽用野兽咆哮给了你昏眩，你手里全是0费的{T.card_name("ANGER")}、能量也够。这回合能打出几张？",
                    f"{n}张：昏眩让你这回合只能打出1张牌，跟费用无关。",
                    n,
                    exam=(asc == 10),
                )
            )
            break
        if "PLOW" in r.mon(0)["powers"] or r.mon(0)["move"] == "STAMP":
            r.play_all(["ANGER"], target=0, limit=10)
        r.end_turn()
    return out


# ---------------------------------------------------------------- 同族小队


def hand_kin(asc: int) -> list[Record]:
    out: list[Record] = []
    r = Run(
        "THE_KIN_BOSS",
        asc=asc,
        seed=1001,
        deck=["DEFEND_IRONCLAD"] * 5 + ["STRIKE_IRONCLAD"] * 5,
    )
    r.end_turn()  # 脆弱法球
    fr = r.s["player"]["powers"].get("FRAIL", 0)
    c = r.clone()
    if c.can_play("DEFEND_IRONCLAD"):
        dd = c.play("DEFEND_IRONCLAD")
        out.append(
            it(
                f"frail/{asc}",
                "脆弱法球让防御的格挡×0.75",
                f"进阶{asc}，同族神官刚用脆弱法球打了你（你有{fr}层脆弱），这回合你打一张防御（5点），得到多少格挡？",
                f"{dd['player_block'][1] - dd['player_block'][0]}点：脆弱让卡牌给的格挡×0.75向下取整。",
                dd["player_block"][1] - dd["player_block"][0],
            )
        )
    r.end_turn()  # 虚弱法球
    c = r.clone()
    if c.can_play("STRIKE_IRONCLAD"):
        dd = c.play("STRIKE_IRONCLAD", target="KinPriest")
        dmg = dd["hits_on_enemies"][0]["dmg"]
        out.append(
            it(
                f"weak/{asc}",
                "虚弱法球让你的攻击×0.75",
                f"进阶{asc}，同族神官刚用虚弱法球打了你，这回合你用打击（6点）打神官，造成多少伤害？",
                f"{dmg}点：虚弱让你的攻击伤害×0.75向下取整。",
                dmg,
                exam=(asc == 10),
            )
        )
    for t in (4, 7):
        r = Run("THE_KIN_BOSS", asc=asc, seed=1001)
        d = r.end_turn()
        for _ in range(t - 1):
            d = r.end_turn()
        hits = {}
        for h in ehits(d):
            hits.setdefault(h["dealer"].split(":")[1], []).append(h["dmg"])
        out.append(
            it(
                f"stack/{asc}/{t}",
                "力量之舞与黑暗仪式不停叠力量，拖得越久伤害越高",
                f"进阶{asc}，同族小队你一直不出手，第{t}个敌人回合三人一共打你多少？",
                f"共{sum(sum(v) for v in hits.values())}点：{T.monster_name('KIN_FOLLOWER')}这回合的攻击{plus(hits.get('KinFollower', [])) or '为0'}，{T.monster_name('KIN_PRIEST')}{plus(hits.get('KinPriest', [])) or '不攻击'}。",
                sum(sum(v) for v in hits.values()),
                exam=(t == 7),
            )
        )
    return out


# ---------------------------------------------------------------- 灵魂异鱼


def hand_soul_fysh(asc: int) -> list[Record]:
    out: list[Record] = []
    for card, label in (
        ("BLUDGEON+", "升级重锤（42点）"),
        ("TWIN_STRIKE", "双重打击（5点×2）"),
        ("STRIKE_IRONCLAD", "打击（6点）"),
    ):
        r = Run("SOUL_FYSH_BOSS", asc=asc, seed=1002, deck=[card] * 10, relics=ENERGY)
        base = card.rstrip("+")
        for _ in range(6):
            if r.mon(0)["powers"].get("INTANGIBLE"):
                break
            r.end_turn()
        h0 = r.mon(0)["hp"]
        n = 0
        while r.can_play(base) and n < 3:
            r.play(base, target=0)
            n += 1
        lost = h0 - r.mon(0)["hp"]
        out.append(
            it(
                f"intangible/{asc}/{base}",
                "无实体把每次伤害压成1，多段每段都是1",
                f"进阶{asc}，灵魂异鱼刚用完消逝。这回合你打出{n}张{label}，它一共掉多少血？",
                f"{lost}点：它有无实体，每次伤害只算1点（多段攻击每段1点）。下个回合无实体就没了。",
                lost,
                exam=(base == "TWIN_STRIKE"),
            )
        )
    return out


# ---------------------------------------------------------------- 帝皇蟹


def hand_kaiser(asc: int) -> list[Record]:
    out: list[Record] = []
    for first in ("Rocket", "Crusher"):
        r = Run("KAISER_CRAB_BOSS", asc=asc, seed=1001, deck=BIG, relics=ENERGY)
        for _ in range(3):
            r.end_turn()
        kill(r, first)
        other = next(m for m in r.s["mons"] if m["kind"] != first)
        d = r.end_turn()
        hs = [h["dmg"] for h in ehits(d)]
        zh = {"Rocket": "火箭", "Crusher": "碾碎爪"}
        out.append(
            it(
                f"rage/{asc}/{first}",
                "蟹之怒：另一只立刻＋6力量＋99格挡，再叠上它原有的力量与背后×1.5",
                f"进阶{asc}，帝皇蟹战你先集中打死了{zh[first]}。另一只钳子的力量和格挡当时分别变成多少？",
                f"{zh[other['kind']]}立刻获得6点力量（现在共{other['powers'].get('STRENGTH', 0)}点）和99点格挡（现有{other['block']}点）；下一招打你{plus(hs) or '0（不攻击）'}。",
                {"力量": other["powers"].get("STRENGTH", 0), "格挡": other["block"]},
                exam=(first == "Crusher"),
            )
        )
    return out


# ---------------------------------------------------------------- 永世沙漏


def hand_aeonglass(asc: int) -> list[Record]:
    out: list[Record] = []
    for sixth, label in (
        ("BLADE_DANCE", f"{T.card_name('BLADE_DANCE')}（将3张{T.card_name('SHIV')}加入手牌）"),
        ("DEFEND_SILENT", "防御"),
    ):
        for seed in (1001, 1002, 1003):
            r = Run(
                "AEONGLASS_BOSS",
                asc=asc,
                seed=seed,
                character="Silent",
                deck=["BLADE_DANCE"] * 10 + ["DEFEND_SILENT"] * 10,
                relics=["RUNIC_PYRAMID"],
            )
            plays = 0
            for _ in range(3):
                while plays < 5:
                    c = next(
                        (x for x in ("SHIV", "DEFEND_SILENT") if r.can_play(x)), None
                    )
                    if (
                        c is None
                        and r.hand().count("BLADE_DANCE") > 1
                        and r.can_play("BLADE_DANCE")
                    ):
                        c = "BLADE_DANCE"
                    if c is None:
                        break
                    r.play(c, target=0)
                    plays += 1
                if plays == 5 and len(r.hand()) == 10 and r.can_play(sixth):
                    break
                r.end_turn()
            if plays != 5 or not r.can_play(sixth):
                continue
            d = r.play(sixth, target=0)
            where = (
                "手牌" if d["cards_added"].get("hand", {}).get("WITHER") else "弃牌堆"
            )
            out.append(
                it(
                    f"fullhand/{asc}/{sixth}",
                    "手牌满10张时凋萎直接进弃牌堆",
                    f"进阶{asc}，本场你已经打出5张牌，手里正好10张。现在打出{label}作为本场第6张牌，凋萎存在因此加入的那张凋萎会进入哪里？",
                    f"进{where}。"
                    + (
                        f"{T.card_name('BLADE_DANCE')}打出后手牌剩9张，加入的{T.card_name('SHIV')}把手牌补到10张（多出的进入弃牌堆）；手牌已满，凋萎也进入弃牌堆。"
                        if where == "弃牌堆"
                        else "防御打出后手牌只剩9张，凋萎正常进手牌。"
                    ),
                    ["choice", where, [w for w in PILES_ZH if w != where]],
                    exam=(sixth == "DEFEND_SILENT" and asc == 10),
                )
            )
            break
    for blocks in (0, 2):
        r = Run(
            "AEONGLASS_BOSS",
            asc=asc,
            seed=1002,
            deck=["DEFEND_IRONCLAD"] * 10,
            relics=ENERGY,
        )
        uses = 0
        for _ in range(14):
            n = r.hand().count("WITHER")
            if n >= 1 and uses >= 2:
                k = 0
                while r.can_play("DEFEND_IRONCLAD") and k < blocks:
                    r.play("DEFEND_IRONCLAD")
                    k += 1
                blk = r.s["player"]["block"]
                d = r.end_turn()
                self_h = [
                    h
                    for h in d["hits_on_player"]
                    if not str(h["dealer"]).startswith("enemy:")
                ]
                lost = sum(h["hp_loss"] for h in self_h)
                out.append(
                    it(
                        f"wither_block/{asc}/{blocks}",
                        "凋萎是伤害（可被格挡），伤害随加大力度次数增长",
                        f"进阶{asc}，永世沙漏已经用过{uses}次加大力度，你回合结束时手里有{n}张凋萎、身上{blk}点格挡。凋萎让你掉多少血？",
                        f"{lost}点：每张凋萎{self_h[0]['dmg']}点（3＋3×{uses}），先扣格挡。",
                        lost,
                        exam=(blocks == 2 and asc == 0),
                    )
                )
                break
            d = r.end_turn()
            if d["mons"][0]["performed"] == "INCREASING_INTENSITY_MOVE":
                uses += 1
    return out


# ---------------------------------------------------------------- 女王


def hand_queen(asc: int) -> list[Record]:
    out: list[Record] = []
    done: set[bool] = set()
    for do_kill, seed in [(k, s_) for s_ in range(1001, 1031) for k in (True, False)]:
        if do_kill in done:
            continue
        r = Run(
            "QUEEN_BOSS",
            asc=asc,
            seed=seed,
            deck=["BLUDGEON+"] * 6 + ["STRIKE_IRONCLAD"] * 6,
            relics=ENERGY,
        )
        r.end_turn()
        r.end_turn()
        for _ in range(12):
            if r.mon("TorchHeadAmalgam")["hp"] <= 35:
                break
            if r.mon("TorchHeadAmalgam")["hp"] > 66 and r.can_play("BLUDGEON"):
                r.play("BLUDGEON", target="TorchHeadAmalgam")
            elif r.can_play("STRIKE_IRONCLAD"):
                r.play("STRIKE_IRONCLAD", target="TorchHeadAmalgam")
            r.end_turn()
        hp = r.mon("TorchHeadAmalgam")["hp"]
        if do_kill:
            for c in ("BLUDGEON", "STRIKE_IRONCLAD", "STRIKE_IRONCLAD"):
                if r.can_play(c) and not r.mon("TorchHeadAmalgam")["dead"]:
                    r.play(c, target="TorchHeadAmalgam")
            if not r.mon("TorchHeadAmalgam")["dead"]:
                continue
        done.add(do_kill)
        qmove = r.mon("Queen")["move"]
        d = r.end_turn()
        hs = [h["dmg"] for h in ehits(d)]
        q = next(m for m in d["mons"] if m["kind"] == "Queen")
        from datagen.knowledge.boss_text import mv

        out.append(
            it(
                f"kill/{asc}/{int(do_kill)}",
                "聚合体死亡的那一回合女王立即换成 Enrage、不攻击；不杀则聚合体照打、女王继续加格挡加力量",
                f"进阶{asc}，女王战里火炬头聚合体只剩{hp}血，这回合你{'把它打死' if do_kill else '不打它'}。这个敌人回合你一共挨多少伤害？",
                f"女王用{mv('Queen', q['performed'])}"
                + (
                    "（获得2点力量，不攻击）"
                    if do_kill
                    else "（给聚合体＋1力量、自己20格挡）"
                )
                + f"；你挨{sum(hs) if hs else 0}点"
                + (
                    "——聚合体死了，女王这回合也不打人。"
                    if do_kill
                    else f"（聚合体{plus(hs)}；你有99层易伤，受到的攻击伤害×1.5）。"
                ),
                sum(hs) if hs else 0,
                exam=(not do_kill and asc == 10),
            )
        )
        _ = qmove
    return out


# ---------------------------------------------------------------- 知识恶魔


def hand_knowledge(asc: int) -> list[Record]:
    out: list[Record] = []
    names = {0: ("瓦解", "心灵腐化"), 1: ("瓦解", "懒惰"), 2: ("瓦解", "衰朽")}
    for mask in (0, 7, 2, 5):
        picks = [(mask >> i) & 1 for i in range(3)]
        itr = iter(picks)

        def ch(pc: Record, legal: list[Record], itr: Any = itr) -> Record:
            p = next(itr, 0)
            return next((a for a in legal if a.get("selection") == [p]), legal[0])

        r = Run(
            "KNOWLEDGE_DEMON_BOSS",
            asc=asc,
            seed=1001,
            deck=["DEFEND_IRONCLAD"] * 10,
            choose=ch,
            relics=["RUNIC_PYRAMID"],
        )
        for _ in range(9):
            r.end_turn()
        p = r.s["player"]
        k = 0
        while r.can_play("DEFEND_IRONCLAD") and k < 1:
            r.play("DEFEND_IRONCLAD")
            k += 1
        blk = r.s["player"]["block"]
        hp0 = r.s["player"]["hp"]
        d = r.end_turn()
        lost = -d["player_hp"] - sum(h["hp_loss"] for h in ehits(d))
        chosen = "、".join(names[i][picks[i]] for i in range(3))
        out.append(
            it(
                f"curse/{asc}/{mask}",
                "三次二选一的累计后果：瓦解层数、少抽、限张、少能量；瓦解可被格挡",
                f"进阶{asc}，知识恶魔三次诅咒你依次选了{chosen}。到第10回合，你每回合有几点能量、瓦解多少层？这回合你出了{k}张防御（{blk}格挡），回合结束瓦解让你掉多少血？",
                f"能量{p['energy']}点，瓦解{p['powers'].get('DISINTEGRATION', 0)}层；回合结束瓦解掉{lost}点（瓦解是伤害，先扣格挡）。",
                {
                    "能量": p["energy"],
                    "瓦解层数": p["powers"].get("DISINTEGRATION", 0),
                    "掉血": lost,
                },
                exam=(mask == 5),
            )
        )
        _ = hp0
    return out


# ---------------------------------------------------------------- 墨影幻灵


def hand_vantom(asc: int) -> list[Record]:
    out: list[Record] = []
    zh = {
        "TWIN_STRIKE": "双重打击（5点×2）",
        "BLUDGEON": "升级重锤（42点）",
        "STRIKE_IRONCLAD": "打击（6点）",
    }
    for card, want in (("TWIN_STRIKE", 3), ("BLUDGEON+", 1), ("STRIKE_IRONCLAD", 3)):
        r = Run("VANTOM_BOSS", asc=asc, seed=1001, deck=[card] * 10)
        base = card.rstrip("+")
        h0 = r.mon(0)["hp"]
        s0 = r.mon(0)["powers"]["SLIPPERY"]
        n = 0
        while n < want and r.can_play(base):
            r.play(base, target=0)
            n += 1
        out.append(
            it(
                f"slip/{asc}/{base}",
                "滑溜按“失去生命的次数”计：多段攻击比大伤害更快磨掉层数",
                f"进阶{asc}，开局墨影幻灵有{s0}层滑溜。你第一回合打出{n}张{zh[base]}，它掉多少血、滑溜还剩几层？",
                f"掉{h0 - r.mon(0)['hp']}点，滑溜剩{r.mon(0)['powers'].get('SLIPPERY', 0)}层：每次掉血不论多少都只算1点并消耗1层。",
                {
                    "掉血": h0 - r.mon(0)["hp"],
                    "滑溜剩余层数": r.mon(0)["powers"].get("SLIPPERY", 0),
                },
                exam=(base == "BLUDGEON"),
            )
        )
    return out


# ---------------------------------------------------------------- 精英


def hand_elites(enc: str, asc: int) -> list[Record]:
    out: list[Record] = []
    if enc == "INFESTED_PRISMS_ELITE":
        for move, k in (("JAB", 1), ("JAB", 3), ("WHIRLWIND", 2), ("WHIRLWIND", 3)):
            r = Run(
                "INFESTED_PRISMS_ELITE",
                asc=asc,
                seed=1001,
                deck=["DEFEND_IRONCLAD"] * 12,
                relics=ENERGY,
            )
            for _ in range(6):
                if r.mon(0)["move"] == move:
                    break
                r.end_turn()
            for _ in range(k):
                r.play("DEFEND_IRONCLAD")
            t = r.s["player"]["powers"].get("TAINTED", 0)
            blk = r.s["player"]["block"]
            hs = ehits(r.end_turn())
            zh = T.move_label("INFESTED_PRISM", move) + ("（3段）" if move == "WHIRLWIND" else "")
            out.append(
                it(
                    f"taint/{asc}/{move}/{k}",
                    "每张技能给污染（＝活力火花层数），污染加在每一段上；格挡按段消耗",
                    f"进阶{asc}，感染棱柱这回合要用{zh}。你打出{k}张防御（共{blk}点格挡），它这招每段打多少、你掉多少血？",
                    f"每段{hs[0]['dmg']}点（{len(hs)}段），你掉{sum(h['hp_loss'] for h in hs)}点。{k}张技能给你{t}层污染，每段攻击都＋{t}。",
                    {"每段伤害": hs[0]["dmg"], "掉血": sum(h["hp_loss"] for h in hs)},
                    exam=(move == "WHIRLWIND" and k == 2),
                )
            )
    elif enc == "KNIGHTS_ELITE":
        for first in ("SpectralKnight", "MagiKnight"):
            r = Run(
                "KNIGHTS_ELITE",
                asc=asc,
                seed=1001,
                deck=["BLUDGEON+"] * 40,
                relics=ENERGY,
            )
            for _ in range(2):
                r.end_turn()
            kill(r, first, max_turns=12)
            r.s["player"]["powers"]
            c = r.clone()
            dmg = None
            if c.can_play("BLUDGEON"):
                dmg = c.play("BLUDGEON", target="FlailKnight")["hits_on_enemies"][0][
                    "dmg"
                ]
            n = len(r.hand())
            d = r.end_turn()
            ex = sum(d["cards_added"].get("exhaust_pile", {}).values())
            zh = {"SpectralKnight": "幽灵骑士", "MagiKnight": "魔法骑士"}
            out.append(
                it(
                    f"order/{asc}/{first}",
                    "杀掉哪个骑士就解除哪个效果：恶咒（虚无）或抑制（降级）",
                    f"进阶{asc}，恶咒和抑制都已上身，你先打死了{zh[first]}。"
                    + (
                        f"这时你的升级重锤（原42点）打连枷骑士多少？回合结束手里剩的{n}张牌会被消耗几张？"
                        if dmg is not None
                        else f"回合结束手里剩的{n}张牌会被消耗几张？"
                    ),
                    (f"重锤打{dmg}点，" if dmg is not None else "")
                    + f"回合结束消耗{ex}张。"
                    + (
                        ("抑制还在，重锤按未升级的32点算；" if dmg is not None else "抑制还在；")
                        + "恶咒解除，手牌不再虚无。"
                        if first == "SpectralKnight"
                        else ("抑制解除，重锤恢复42点；" if dmg is not None else "抑制解除；")
                        + "恶咒还在，剩下的手牌都是虚无，回合结束全部被消耗。"
                    ),
                    {"重锤伤害": dmg, "消耗张数": ex} if dmg is not None else ex,
                    exam=(first == "MagiKnight" and asc == 10),
                )
            )
    elif enc == "MECHA_KNIGHT_ELITE":
        for full in (False, True):
            r = Run(
                "MECHA_KNIGHT_ELITE",
                asc=asc,
                seed=1001,
                deck=["DEFEND_IRONCLAD"] * 20,
                relics=["RUNIC_PYRAMID"] if full else [],
            )
            r.end_turn()
            n = len(r.hand())
            d = r.end_turn()
            out.append(
                it(
                    f"full/{asc}/{int(full)}",
                    "直接塞进手牌的灼伤在手牌满时改进弃牌堆",
                    f"进阶{asc}，机甲骑士要用喷火器了，你手里现在有{n}张牌（结束回合{'不弃手牌，有符文金字塔' if full else '正常弃牌'}）。4张灼伤去哪？",
                    ("全部进弃牌堆：手牌已满10张。" if full else "全部进手牌。"),
                    [
                        "choice",
                        "弃牌堆" if full else "手牌",
                        [w for w in PILES_ZH if w != ("弃牌堆" if full else "手牌")],
                    ],
                    exam=(full and asc == 10),
                )
            )
            _ = d
    elif enc == "SKULKING_COLONY_ELITE":
        for cards in (
            ["BLUDGEON+"],
            ["BLUDGEON+", "BLUDGEON+"],
            ["STRIKE_IRONCLAD"] * 3,
        ):
            r = Run(
                "SKULKING_COLONY_ELITE",
                asc=asc,
                seed=1001,
                deck=cards * 5,
                relics=ENERGY,
            )
            h0 = r.mon(0)["hp"]
            tot = 0
            for c in cards:
                if r.can_play(c.rstrip("+")):
                    tot += sum(
                        h["dmg"]
                        for h in r.play(c.rstrip("+"), target=0)["hits_on_enemies"]
                    )
            r.end_turn()
            h1 = r.mon(0)["hp"]
            tot2 = 0
            for c in cards:
                if r.can_play(c.rstrip("+")):
                    tot2 += sum(
                        h["dmg"]
                        for h in r.play(c.rstrip("+"), target=0)["hits_on_enemies"]
                    )
            out.append(
                it(
                    f"shell/{asc}/{len(cards)}{cards[0]}",
                    "硬化外壳按回合封顶20，下回合重置",
                    f"进阶{asc}，鬼祟珊瑚群满血{h0}。第1、2回合你各打出{tot}点伤害，两回合后它还剩多少血？",
                    f"剩{r.mon(0)['hp']}点：每回合最多失去20点。",
                    r.mon(0)["hp"],
                    exam=(cards[0] == "STRIKE_IRONCLAD"),
                )
            )
            _ = (h1, tot2)
    elif enc == "BYGONE_EFFIGY_ELITE":
        for k in (2, 4):
            r = Run(
                "BYGONE_EFFIGY_ELITE",
                asc=asc,
                seed=1001,
                deck=["DEFEND_IRONCLAD"] * 6 + ["BLUDGEON+"] * 6,
                relics=ENERGY,
            )
            n = 0
            while n < k and r.can_play("DEFEND_IRONCLAD"):
                r.play("DEFEND_IRONCLAD")
                n += 1
            if not r.can_play("BLUDGEON"):
                continue
            dmg = r.play("BLUDGEON", target=0)["hits_on_enemies"][0]["dmg"]
            out.append(
                it(
                    f"slow/{asc}/{k}",
                    "缓慢按本回合打出的所有牌计数，技能也算",
                    f"进阶{asc}，打旧日雕像时你本回合先打了{n}张防御，再打升级重锤（42点），造成多少伤害？",
                    f"{dmg}点：缓慢让它本回合每多一张已打出的牌就多受10%攻击伤害，防御也算。",
                    dmg,
                    exam=(k == 4),
                )
            )
    elif enc == "ENTOMANCER_ELITE":
        for card, label in (
            ("TWIN_STRIKE", "双重打击"),
            ("SWORD_BOOMERANG", "飞剑回旋镖（3段随机）"),
        ):
            r = Run("ENTOMANCER_ELITE", asc=asc, seed=1001, deck=[card] * 10)
            for _ in range(6):
                r.end_turn()
            hive = r.mon(0)["powers"].get("PERSONAL_HIVE", 0)
            if not r.can_play(card):
                continue
            d = r.play(card, target=0)
            n = d["cards_added"].get("draw_pile", {}).get("DAZED", 0)
            out.append(
                it(
                    f"hive/{asc}/{card}",
                    "人体蜂房按命中段数×蜂房层数塞晕眩",
                    f"进阶{asc}，蜂群术士的人体蜂房已经{hive}层，你打出一张{label}，它往你抽牌堆塞几张晕眩？",
                    f"{n}张：{len(d['hits_on_enemies'])}段命中，每段塞{hive}张。",
                    n,
                    exam=(card == "SWORD_BOOMERANG"),
                )
            )
    elif enc == "TERROR_EEL_ELITE":
        r = Run(
            "TERROR_EEL_ELITE",
            asc=asc,
            seed=1001,
            deck=["BLUDGEON+"] * 10,
            relics=ENERGY,
        )
        for _ in range(8):
            r.play_all(["BLUDGEON"], target=0)
            if r.mon(0)["move"] == "STUN_MOVE" or r.over:
                break
            r.end_turn()
        r.end_turn()
        d = r.end_turn()
        v = r.s["player"]["powers"].get("VULNERABLE", 0)
        d2 = r.end_turn()
        hs = [h["dmg"] for h in ehits(d2)]
        out.append(
            it(
                f"terror/{asc}",
                "尖叫触发后：击晕一回合→恐吓99易伤→之后攻击都×1.5",
                f"进阶{asc}，骇鳗的尖叫已经触发（被击晕过一回合），接着它用了恐吓。再下一招它打你多少？",
                f"{plus(hs)}点：恐吓给了你{v}层易伤，之后每次攻击都×1.5。",
                plus(hs),
            )
        )
        _ = d
    elif enc == "DECIMILLIPEDE_ELITE":
        r = Run("DECIMILLIPEDE_ELITE", asc=asc, seed=1002, deck=["WHIRLWIND+"] * 10)
        hp = [m["hp"] for m in r.s["mons"]]
        r.play("WHIRLWIND")
        mid = [m["hp"] for m in r.s["mons"]]
        r.end_turn()
        r.play("WHIRLWIND")
        out.append(
            it(
                f"aoe/{asc}",
                "三段同时死才不触发接续",
                f"进阶{asc}，残杀千足虫三段生命{'、'.join(map(str, hp))}。你连续两回合各打一张升级旋风斩（对所有敌人每次8点、共3次），第二回合结束前战斗结束了吗？",
                f"第一张打完三段剩{'、'.join(map(str, mid))}；第二张之后三段生命{'、'.join(str(m['hp']) for m in r.s['mons'])}，"
                + (
                    "全部同时死亡，战斗胜利（没有活着的段，接续不触发）。"
                    if r.phase == "Victory"
                    else "还有一段活着，已死的段会在两回合后以25生命接续，战斗没结束。"
                ),
                "胜利" if r.phase == "Victory" else "未结束",
            )
        )
    elif enc == "PHANTASMAL_GARDENERS_ELITE":
        for cards in (
            ["TWIN_STRIKE", "STRIKE_IRONCLAD"],
            ["STRIKE_IRONCLAD", "TWIN_STRIKE"],
        ):
            r = Run(
                "PHANTASMAL_GARDENERS_ELITE",
                asc=asc,
                seed=1001,
                deck=cards * 5,
                relics=ENERGY,
            )
            h0 = r.mon(0)["hp"]
            for c in cards:
                if r.can_play(c):
                    r.play(c, target=0)
            zh = {"TWIN_STRIKE": "双重打击", "STRIKE_IRONCLAD": "打击"}
            out.append(
                it(
                    f"order/{asc}/{cards[0]}",
                    "胆小在第一张命中的牌结算完后才给格挡：第一张牌全部段数打满，第二张先打格挡",
                    f"进阶{asc}，同一回合对同一只花园幽灵鳗先打{zh[cards[0]]}再打{zh[cards[1]]}，它一共掉多少血？",
                    f"{h0 - r.mon(0)['hp']}点：第一张牌全部打满，结算完它获得格挡，第二张先打格挡。",
                    h0 - r.mon(0)["hp"],
                    exam=(cards[0] == "STRIKE_IRONCLAD" and asc == 10),
                )
            )
    elif enc == "BYRDONIS_ELITE":
        for blocks in (1, 2):
            r = Run("BYRDONIS_ELITE", asc=asc, seed=1001, deck=["DEFEND_IRONCLAD"] * 10)
            for _ in range(3):
                r.end_turn()
            k = 0
            while r.can_play("DEFEND_IRONCLAD") and k < blocks:
                r.play("DEFEND_IRONCLAD")
                k += 1
            blk = r.s["player"]["block"]
            hs = ehits(r.end_turn())
            out.append(
                it(
                    f"peck/{asc}/{blocks}",
                    "领地意识让多段啄击每段都吃力量",
                    f"进阶{asc}，多尼斯异鸟第4次出手是啄击（3段，它已有3点力量），你有{blk}点格挡，掉多少血？",
                    f"{sum(h['hp_loss'] for h in hs)}点：每段{hs[0]['dmg']}点，格挡按段吸收。",
                    sum(h["hp_loss"] for h in hs),
                    exam=(blocks == 2),
                )
            )
    elif enc == "PHROG_PARASITE_ELITE":
        r = Run("PHROG_PARASITE_ELITE", asc=asc, seed=1001, deck=BIG, relics=ENERGY)
        kill(r, "PhrogParasite")
        n = len([m for m in r.s["mons"] if m["kind"] == "Wriggler"])
        d = r.end_turn()
        d2 = r.end_turn()
        out.append(
            it(
                f"spawn/{asc}",
                "寄生物：死后4只扭动虫，首回合不行动",
                f"进阶{asc}，你刚打死异蛙寄生虫。接下来两个敌人回合你各挨多少攻击伤害（无格挡）？",
                f"召唤了{n}只扭动虫：第一个敌人回合0点（刚生成不行动），第二个回合{sum(h['dmg'] for h in ehits(d2))}点。",
                sum(h["dmg"] for h in ehits(d2)),
            )
        )
        _ = d
    elif enc == "SOUL_NEXUS_ELITE":
        r = Run(
            "SOUL_NEXUS_ELITE",
            asc=asc,
            seed=1001,
            deck=["DEFEND_IRONCLAD"] * 5 + ["STRIKE_IRONCLAD"] * 5,
        )
        for _ in range(10):
            mv_ = r.mon(0)["move"]
            r.end_turn()
            if mv_ == "DRAIN_LIFE_MOVE":
                break
        nxt = r.mon(0)["move"]
        c = r.clone()
        k = 0
        while c.can_play("DEFEND_IRONCLAD") and k < 2:
            c.play("DEFEND_IRONCLAD")
            k += 1
        blk = c.s["player"]["block"]
        hs = ehits(c.end_turn())
        from datagen.knowledge.boss_text import mv

        out.append(
            it(
                f"drain/{asc}",
                "汲取生命的易伤让下一招更疼",
                f"进阶{asc}，灵魂枢纽刚用了汲取生命，下一招是{mv('SoulNexus', nxt)}。你打出{k}张防御（{blk}格挡），这招你掉多少血？",
                f"{sum(h['hp_loss'] for h in hs)}点：每段{hs[0]['dmg']}点，汲取生命给的2层易伤让它×1.5。",
                sum(h["hp_loss"] for h in hs),
            )
        )
    return out


HAND: dict[str, Callable[[int], list[Record]]] = {
    "TEST_SUBJECT_BOSS": hand_test_subject,
    "THE_INSATIABLE_BOSS": hand_insatiable,
    "LAGAVULIN_MATRIARCH_BOSS": hand_lagavulin,
    "WATERFALL_GIANT_BOSS": hand_waterfall,
    "CEREMONIAL_BEAST_BOSS": hand_ceremonial,
    "THE_KIN_BOSS": hand_kin,
    "SOUL_FYSH_BOSS": hand_soul_fysh,
    "KAISER_CRAB_BOSS": hand_kaiser,
    "AEONGLASS_BOSS": hand_aeonglass,
    "QUEEN_BOSS": hand_queen,
    "KNOWLEDGE_DEMON_BOSS": hand_knowledge,
    "VANTOM_BOSS": hand_vantom,
}
for _e in (
    "INFESTED_PRISMS_ELITE",
    "KNIGHTS_ELITE",
    "MECHA_KNIGHT_ELITE",
    "SKULKING_COLONY_ELITE",
    "BYGONE_EFFIGY_ELITE",
    "ENTOMANCER_ELITE",
    "TERROR_EEL_ELITE",
    "DECIMILLIPEDE_ELITE",
    "PHANTASMAL_GARDENERS_ELITE",
    "BYRDONIS_ELITE",
    "PHROG_PARASITE_ELITE",
    "SOUL_NEXUS_ELITE",
):
    HAND[_e] = partial(hand_elites, _e)


def _chain(
    a: Callable[[int], list[Record]], b: Callable[[int], list[Record]], asc: int
) -> list[Record]:
    return a(asc) + b(asc)


def more_kaiser(asc: int) -> list[Record]:
    out: list[Record] = []
    zh = {"Rocket": "火箭", "Crusher": "碾碎爪"}
    for turn, tgt, nd in (
        (1, "Rocket", 1),
        (1, "Crusher", 1),
        (2, "Crusher", 2),
        (2, "Rocket", 0),
        (3, None, 2),
    ):
        r = Run(
            "KAISER_CRAB_BOSS",
            asc=asc,
            seed=1001,
            deck=["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 5,
            relics=ENERGY,
        )
        for _ in range(turn - 1):
            r.end_turn()
        k = 0
        while k < nd and r.can_play("DEFEND_IRONCLAD"):
            r.play("DEFEND_IRONCLAD")
            k += 1
        if tgt:
            if not r.can_play("STRIKE_IRONCLAD"):
                continue
            r.play("STRIKE_IRONCLAD", target=tgt)
        blk = r.s["player"]["block"]
        d = r.end_turn()
        by: dict[str, list[int]] = {}
        for h in ehits(d):
            by.setdefault(h["dealer"].split(":")[1], []).append(h["dmg"])
        lost = sum(h["hp_loss"] for h in ehits(d))
        behind = "碾碎爪" if tgt in ("Rocket", None) else "火箭"
        guard = f"打出{k}张防御（共{{blk}}点格挡）" if k else "不打防御（没有格挡）"
        act = f"{guard}，再用打击攻击{zh[tgt]}" if tgt else f"只{guard}"
        desc = "；".join(
            f"{zh[c]}{plus(by[c])}" if c in by else f"{zh[c]}不攻击"
            for c in ("Crusher", "Rocket")
        )
        out.append(
            it(
                f"facing/{asc}/{turn}/{tgt}/{k}",
                "遭到包围：背后那只×1.5，最后一张有目标的牌决定朝向，再扣格挡",
                f"进阶{asc}，帝皇蟹战第{turn}回合，你{act.format(blk=blk)}，然后结束回合。这个敌人回合你一共掉多少血？",
                f"{desc}，你掉{lost}点。此时{behind}在你背后，它的攻击×1.5；格挡先吸收。",
                f"{lost}",
                exam=(turn == 2 and tgt == "Rocket"),
            )
        )
    return out


def more_queen(asc: int) -> list[Record]:
    out: list[Record] = []
    for nd in (1, 3):
        r = Run(
            "QUEEN_BOSS",
            asc=asc,
            seed=1001,
            deck=["DEFEND_IRONCLAD"] * 12,
            relics=ENERGY,
        )
        r.end_turn()
        r.end_turn()
        mv_a = r.mon("TorchHeadAmalgam")["move"]
        k = 0
        while k < nd and r.can_play("DEFEND_IRONCLAD"):
            r.play("DEFEND_IRONCLAD")
            k += 1
        blk = r.s["player"]["block"]
        d = r.end_turn()
        hs = ehits(d)
        from datagen.knowledge.boss_text import mv

        out.append(
            it(
                f"vuln_block/{asc}/{nd}",
                "你是我的了：99层脆弱让防御变少、99层易伤让每段攻击×1.5；魂缚锁链只允许打出1张魂缚牌",
                f"进阶{asc}，女王已经用过你是我的了。第3回合你只能打出{k}张防御（共{blk}点格挡），火炬头聚合体用{mv('TorchHeadAmalgam', mv_a)}，你掉多少血？",
                f"掉{sum(h['hp_loss'] for h in hs)}点：每张防御只给{blk // k if k else 0}点（脆弱），聚合体每段{hs[0]['dmg'] if hs else 0}点（易伤×1.5，还加上女王给的力量）。",
                sum(h["hp_loss"] for h in hs),
                exam=(nd == 3 and asc == 0),
            )
        )
    r = Run("QUEEN_BOSS", asc=asc, seed=1001, deck=["ANGER"] * 12)
    r.end_turn()
    bound = sum(1 for c in r.w["deck"]["hand"] if c.get("affliction"))
    n = 0
    while r.can_play("ANGER") and n < 9:
        r.play("ANGER", target="Queen")
        n += 1
    out.append(
        it(
            f"chains/{asc}",
            "魂缚锁链：前3张抽到的牌带魂缚，魂缚牌每回合只能打1张",
            f"进阶{asc}，女王给了你魂缚锁链。第2回合你抽了5张0费的{T.card_name("ANGER")}，其中{bound}张带魂缚，能量足够。这回合最多打出几张？",
            f"{n}张：没被侵蚀的都能打，带魂缚的{bound}张里只能打1张。",
            n,
        )
    )
    return out


def more_vantom(asc: int) -> list[Record]:
    out: list[Record] = []
    for n in (1, 2):
        r = Run(
            "VANTOM_BOSS",
            asc=asc,
            seed=1002,
            character="Silent",
            deck=["DEADLY_POISON"] * 10,
        )
        for _ in range(n):
            r.play("DEADLY_POISON", target=0)
        p = r.mon(0)["powers"].get("POISON", 0)
        s0 = r.mon(0)["powers"]["SLIPPERY"]
        h0 = r.mon(0)["hp"]
        r.end_turn()
        out.append(
            it(
                f"poison/{asc}/{n}",
                "中毒每次结算也只掉1点并消耗1层滑溜",
                f"进阶{asc}，开局你对墨影幻灵打出{n}张致命毒药（共{p}层中毒）。它回合开始中毒结算后掉多少血、滑溜还剩几层？",
                f"掉{h0 - r.mon(0)['hp']}点，滑溜{s0}→{r.mon(0)['powers'].get('SLIPPERY', 0)}：{p}点毒伤也被滑溜压成1点。",
                {
                    "掉血": h0 - r.mon(0)["hp"],
                    "滑溜剩余层数": r.mon(0)["powers"].get("SLIPPERY", 0),
                },
                exam=(n == 2),
            )
        )
    return out


def more_soul_fysh(asc: int) -> list[Record]:
    out: list[Record] = []
    seen = set()
    for seed in (1001, 1002, 1003, 1004):
        r = Run("SOUL_FYSH_BOSS", asc=asc, seed=seed, deck=["DEFEND_IRONCLAD"] * 6)
        for _ in range(10):
            n = r.hand().count("BECKON")
            if n >= 1:
                k = 0
                while r.can_play("DEFEND_IRONCLAD") and k < 2:
                    r.play("DEFEND_IRONCLAD")
                    k += 1
                blk = r.s["player"]["block"]
                r.telegraph()[0]
                d = r.end_turn()
                lost_total = -d["player_hp"]
                if (n, blk) in seen:
                    continue
                seen.add((n, blk))
                atk = [h["dmg"] for h in ehits(d)]
                out.append(
                    it(
                        f"beckon/{asc}/{n}/{blk}",
                        "呼唤是失去生命：格挡只挡它的攻击、挡不住呼唤",
                        f"进阶{asc}，回合结束时你手里还有{n}张呼唤，身上{blk}点格挡，灵魂异鱼这回合{'攻击' + plus(atk) + '点' if atk else '不攻击'}。从你结束回合到它行动完，你一共掉多少血？",
                        f"{lost_total}点：呼唤每张6点、无视格挡，共{6 * n}点；格挡只用来挡它的攻击。",
                        lost_total,
                        exam=(len(seen) == 3),
                    )
                )
                if len(seen) >= 3:
                    return out
                break
            r.end_turn()
    return out


for _e, _f in (
    ("KAISER_CRAB_BOSS", more_kaiser),
    ("QUEEN_BOSS", more_queen),
    ("VANTOM_BOSS", more_vantom),
    ("SOUL_FYSH_BOSS", more_soul_fysh),
):
    HAND[_e] = partial(_chain, HAND[_e], _f)


def more_insatiable(asc: int) -> list[Record]:
    """中毒先于沙坑结算：同一敌人回合开始时毒伤≥剩余生命就是沙虫先死，与上毒早晚无关。"""
    out: list[Record] = []

    def go(first_poison: int, finish_at: int, seed: int, mode: str) -> Record | None:
        r = Run(
            "THE_INSATIABLE_BOSS",
            asc=asc,
            seed=seed,
            character="Silent",
            deck=["DEADLY_POISON+"] * 6 + ["BLUDGEON+"] * 4 + ["STRIKE_SILENT"] * 4,
            relics=ENERGY,
        )
        for t in range(1, 40):
            if r.over:
                return None
            m = r.mon(0)
            sp = m["powers"].get("SANDPIT")
            if t < finish_at:
                if t >= first_poison:
                    while r.can_play("DEADLY_POISON"):
                        r.play("DEADLY_POISON", target=0)
                if sp is not None:
                    while (
                        r.can_play("FRANTIC_ESCAPE")
                        and r.mon(0)["powers"].get("SANDPIT", 0) < 4
                    ):
                        r.play("FRANTIC_ESCAPE")
            elif sp == 1:
                p = m["powers"].get("POISON", 0)
                floor = p if mode == "kill" else p + 1
                for card in ("BLUDGEON", "STRIKE_SILENT"):
                    dmg = 42 if card == "BLUDGEON" else 6
                    while r.mon(0)["hp"] - dmg >= floor and r.can_play(card):
                        r.play(card, target=0)
                if mode == "kill":
                    while r.mon(0)["hp"] > p and r.can_play("STRIKE_SILENT"):
                        r.play("STRIKE_SILENT", target=0)
                hp = r.mon(0)["hp"]
                fe = False
                if mode == "escape" and r.can_play("FRANTIC_ESCAPE"):
                    r.play("FRANTIC_ESCAPE")
                    fe = True
                if (
                    (mode == "kill" and hp > p)
                    or (mode != "kill" and not p < hp <= p + 6)
                    or p == 0
                    or (mode == "escape" and not fe)
                ):
                    return None
                sp2 = r.mon(0)["powers"].get("SANDPIT")
                r.end_turn()
                return {
                    "round": t,
                    "poison": p,
                    "hp": hp,
                    "sandpit_after_plays": sp2,
                    "phase": r.phase,
                    "boss_hp_after": r.mon(0)["hp"],
                    "first_poison": first_poison,
                }
            r.end_turn()
        return None

    seen: set[tuple[str, int]] = set()
    for mode in ("kill", "short", "escape"):
        for fp in (1, 2, 3):
            if (mode, fp) in seen:
                continue
            for fa in range(5, 16):
                c = None
                for seed in (1001, 1002, 1003):
                    c = go(fp, fa, seed, mode)
                    if c:
                        break
                if not c:
                    continue
                seen.add((mode, fp))
                when = (
                    "第1回合（液化地面之前）"
                    if fp == 1
                    else f"第{fp}回合（液化地面之后）"
                )
                if mode == "kill":
                    q = (
                        f"进阶{asc}，你从{when}开始给无厌沙虫上毒并一直续着。第{c['round']}回合结束时沙坑还剩1，"
                        f"沙虫有{c['poison']}层中毒、{c['hp']}点生命，你没再打狂乱逃离就结束回合。结果如何？"
                    )
                    a = (
                        "战斗胜利：下一个敌人回合开始时中毒先结算，"
                        + f"{c['poison']}点毒伤≥{c['hp']}点生命，沙虫先死；"
                        "沙坑倒计时排在中毒之后，还没轮到就结束了。与毒是哪回合上的无关。"
                    )
                    short = [
                        "choice",
                        "战斗胜利",
                        ["你被沙坑吞掉，战斗失败", "双方都活着，战斗继续"],
                    ]
                elif mode == "short":
                    q = (
                        f"进阶{asc}，你从{when}开始给无厌沙虫上毒。第{c['round']}回合结束时沙坑还剩1，沙虫有{c['poison']}层中毒、"
                        f"{c['hp']}点生命，你结束回合。结果如何？"
                    )
                    a = (
                        f"你被沙坑杀死：中毒先结算，但{c['poison']}点毒伤不够它的{c['hp']}点生命（结算后剩{c['boss_hp_after']}），"
                        f"接着沙坑归零，把你直接吞掉。只差{c['hp'] - c['poison']}点也不行。"
                    )
                    short = [
                        "choice",
                        "你被沙坑吞掉，战斗失败",
                        ["战斗胜利", "双方都活着，战斗继续"],
                    ]
                else:
                    q = (
                        f"进阶{asc}，同样的局面：沙坑还剩1，沙虫{c['poison']}层中毒、{c['hp']}点生命（毒伤不够），"
                        "但你这回合先打出一张狂乱逃离再结束回合。结果如何？"
                    )
                    a = (
                        f"活下来了：狂乱逃离让沙坑变成{c['sandpit_after_plays']}，敌人回合开始时中毒先结算（它剩{c['boss_hp_after']}），"
                        "沙坑减到1没归零，战斗继续。"
                    )
                    short = [
                        "choice",
                        "双方都活着，战斗继续",
                        ["战斗胜利", "你被沙坑吞掉，战斗失败"],
                    ]
                out.append(
                    it(
                        f"order/{asc}/{mode}/{fp}",
                        "中毒在敌人回合开始时先于沙坑倒计时结算；常错：以为看上毒先后，或以为沙坑先结算",
                        q,
                        a,
                        short,
                        exam=(fp == 2 and mode != "escape"),
                    )
                )
                break
    out.append(
        it(
            f"order_rule/{asc}",
            "结算顺序讲解",
            f"进阶{asc}，无厌沙虫身上同时有中毒和沙坑，敌人回合开始时谁先结算？毒是在液化地面之前还是之后上的有关系吗？",
            "中毒先结算，沙坑倒计时在后；与毒是哪回合上的无关。所以沙坑要归零的那个敌人回合开始时，只要毒伤不少于它的剩余生命，就是沙虫先死、你赢。",
            "中毒先",
        )
    )
    return out


def more_test_subject(asc: int) -> list[Record]:
    out: list[Record] = []
    r = Run(
        "TEST_SUBJECT_BOSS",
        asc=asc,
        seed=1003,
        deck=["BLUDGEON+"] * 6 + ["TWIN_STRIKE"] * 6,
        relics=ENERGY,
        potions=["STRENGTH_POTION"],
    )
    form = 1
    rows: dict[bool, Record] = {}
    for _ in range(90):
        if r.over:
            break
        if form == 3:
            inta = "INTANGIBLE" in r.mon(0)["powers"]
            if inta not in rows and r.can_play("TWIN_STRIKE"):
                c = r.clone()
                c.potion(0)
                st = c.s["player"]["powers"].get("STRENGTH", 0)
                d = c.play("TWIN_STRIKE", target=0)
                rows[inta] = {
                    "str": st,
                    "loss": [h["hp_loss"] for h in d["hits_on_enemies"]],
                }
            if len(rows) == 2:
                break
            r.end_turn()
            continue
        while r.can_play("BLUDGEON") and not r.mon(0)["dead"]:
            r.play("BLUDGEON", target=0)
        dead = r.mon(0)["dead"]
        r.end_turn()
        if dead:
            form += 1
    if len(rows) == 2:
        out.append(
            it(
                f"nemesis_str/{asc}",
                "天罚：力量照样加，但无实体时每段仍只算1",
                f"进阶{asc}，实验体第三形态。你先喝力量药水（＋2力量）再打双重打击：在它有无实体的回合和没有无实体的回合，它各掉多少血？",
                f"有无实体时掉{sum(rows[True]['loss'])}点（{plus(rows[True]['loss'])}），没有时掉{sum(rows[False]['loss'])}点（{plus(rows[False]['loss'])}）。力量把每段从5加到7，但无实体把每段压成1。",
                {
                    "有无实体时掉血": sum(rows[True]["loss"]),
                    "没有无实体时掉血": sum(rows[False]["loss"]),
                },
                exam=(asc == 0),
            )
        )
    return out


def more_elites(enc: str, asc: int) -> list[Record]:
    out: list[Record] = []
    if enc == "BYGONE_EFFIGY_ELITE":
        for k, card in (
            (1, "BLUDGEON"),
            (3, "BLUDGEON"),
            (5, "BLUDGEON"),
            (2, "TWIN_STRIKE"),
        ):
            r = Run(
                "BYGONE_EFFIGY_ELITE",
                asc=asc,
                seed=1001,
                deck=["ANGER"] * 6 + [card + ("+" if card == "BLUDGEON" else "")] * 6,
                relics=ENERGY,
            )
            n = 0
            while n < k and r.can_play("ANGER"):
                r.play("ANGER", target=0)
                n += 1
            if n < k or not r.can_play(card):
                continue
            dd = [h["dmg"] for h in r.play(card, target=0)["hits_on_enemies"]]
            label = "升级重锤（42点）" if card == "BLUDGEON" else "双重打击（5点×2）"
            out.append(
                it(
                    f"slow2/{asc}/{k}/{card}",
                    f"缓慢按本回合已打出的牌数累计（{T.card_name('ANGER')}这种0费牌也算），多段每段都加",
                    f"进阶{asc}，打旧日雕像时你本回合已经打了{k}张{T.card_name("ANGER")}，接着打{label}，造成多少伤害？",
                    f"{plus(dd)}点：缓慢让它本回合每多一张已打出的牌就多受10%攻击伤害（向下取整）。",
                    plus(dd),
                    exam=(k == 3),
                )
            )
    elif enc == "DECIMILLIPEDE_ELITE":
        for wait in (0, 1, 2):
            r = Run("DECIMILLIPEDE_ELITE", asc=asc, seed=1001, deck=BIG, relics=ENERGY)
            for _ in range(wait):
                r.end_turn()
            kill(r, 0)
            died = r.s["round"]
            back = None
            for _ in range(4):
                r.end_turn()
                if not r.mon(0)["dead"]:
                    back = (r.s["round"], r.mon(0)["hp"], r.mon(0)["max_hp"])
                    break
            if back:
                out.append(
                    it(
                        f"reattach/{asc}/{died}",
                        "接续：躺一个敌人回合，再下一个敌人回合以25生命复活（上限不变）",
                        f"进阶{asc}，你在第{died}回合打死了残杀千足虫的一段（另两段活着）。你最晚要在第几个玩家回合把其余两段也打死，才能让这一段来不及复活？它复活时生命是多少？",
                        f"要在第{back[0] - 1}个玩家回合内打死：它在第{back[0]}个回合开始前已经复活，生命{back[1]}／{back[2]}。",
                        {"最晚击杀回合": back[0] - 1, "复活生命": back[1]},
                        exam=(wait == 1),
                    )
                )
    elif enc == "PHROG_PARASITE_ELITE":
        for nd in (0, 2):
            r = Run(
                "PHROG_PARASITE_ELITE", asc=asc, seed=1001, deck=["DEFEND_IRONCLAD"] * 8
            )
            for _ in range(8):
                if r.hand().count("INFECTION"):
                    break
                r.end_turn()
            n = r.hand().count("INFECTION")
            k = 0
            while k < nd and r.can_play("DEFEND_IRONCLAD"):
                r.play("DEFEND_IRONCLAD")
                k += 1
            blk = r.s["player"]["block"]
            d = r.end_turn()
            selfh = [
                h
                for h in d["hits_on_player"]
                if not str(h["dealer"]).startswith("enemy:")
            ]
            out.append(
                it(
                    f"infection/{asc}/{nd}",
                    "感染是伤害（可被格挡），先结算感染再挨敌人攻击",
                    f"进阶{asc}，回合结束时你手里有{n}张感染、身上{blk}点格挡。感染让你掉多少血？",
                    f"{sum(h['hp_loss'] for h in selfh)}点：每张3点伤害，格挡先吸收。",
                    sum(h["hp_loss"] for h in selfh),
                    exam=(nd == 2 and asc == 10),
                )
            )
    elif enc == "SOUL_NEXUS_ELITE":
        for card, label in (
            ("STRIKE_IRONCLAD", "打击（6点）"),
            ("BLUDGEON+", "升级重锤（42点）"),
        ):
            r = Run("SOUL_NEXUS_ELITE", asc=asc, seed=1001, deck=[card] * 10)
            for _ in range(10):
                mv_ = r.mon(0)["move"]
                r.end_turn()
                if mv_ == "DRAIN_LIFE_MOVE":
                    break
            base = card.rstrip("+")
            if not r.can_play(base):
                continue
            dmg = r.play(base, target=0)["hits_on_enemies"][0]["dmg"]
            out.append(
                it(
                    f"drainweak/{asc}/{base}",
                    "汲取生命给你2层虚弱：你的攻击×0.75",
                    f"进阶{asc}，灵魂枢纽刚用完汲取生命，你接着打出一张{label}，造成多少伤害？",
                    f"{dmg}点：汲取生命给了你2层虚弱，攻击×0.75向下取整。",
                    dmg,
                    exam=(base == "BLUDGEON" and asc == 10),
                )
            )
    elif enc == "TERROR_EEL_ELITE":
        for deck, label in (
            (["BLUDGEON+"] * 10, "升级重锤"),
            (["BLUDGEON"] * 10, "重锤"),
        ):
            r = Run("TERROR_EEL_ELITE", asc=asc, seed=1001, deck=deck)
            for _ in range(6):
                m0 = r.mon(0)
                r.play_all(["BLUDGEON"], target=0)
                m1 = r.mon(0)
                if (
                    "SHRIEK" in m0["powers"]
                    and not m1["dead"]
                    and m1["move"] == "STUN_MOVE"
                ):
                    out.append(
                        it(
                            f"shriek2/{asc}/{label}",
                            "尖叫阈值：生命第一次降到阈值或以下立刻换成被击晕",
                            f"进阶{asc}，骇鳗生命{m0['hp']}，你用一张{label}打掉{m0['hp'] - m1['hp']}点。它下一个敌人回合会攻击你吗？",
                            f"不会：生命降到{m1['hp']}，不高于尖叫阈值{m0['powers']['SHRIEK']}，它被击晕一回合；再下一招是恐吓，给你99层易伤。",
                            False,
                            exam=(label == "重锤" and asc == 0),
                        )
                    )
                    break
                if r.over:
                    break
                r.end_turn()
        r = Run("TERROR_EEL_ELITE", asc=asc, seed=1002, deck=["DEFEND_IRONCLAD"] * 10)
        r.end_turn()
        r.end_turn()
        k = 0
        while k < 2 and r.can_play("DEFEND_IRONCLAD"):
            r.play("DEFEND_IRONCLAD")
            k += 1
        blk = r.s["player"]["block"]
        hs = ehits(r.end_turn())
        out.append(
            it(
                f"vigor/{asc}",
                "撕扯给6层活力，下一次撞击＋6",
                f"进阶{asc}，骇鳗上一招是撕扯，这回合要撞击。你有{blk}点格挡，撞击打你多少、你掉多少血？",
                f"撞击{hs[0]['dmg']}点（含撕扯给的6点活力），你掉{hs[0]['hp_loss']}点。",
                hs[0]["hp_loss"],
            )
        )
    return out


for _e, _f in (
    ("THE_INSATIABLE_BOSS", more_insatiable),
    ("TEST_SUBJECT_BOSS", more_test_subject),
):
    HAND[_e] = partial(_chain, HAND[_e], _f)
for _e in (
    "BYGONE_EFFIGY_ELITE",
    "DECIMILLIPEDE_ELITE",
    "PHROG_PARASITE_ELITE",
    "SOUL_NEXUS_ELITE",
    "TERROR_EEL_ELITE",
):
    HAND[_e] = partial(_chain, HAND[_e], partial(more_elites, _e))


def run_hand(args: tuple[str, int]) -> tuple[str, int, list[Record] | str]:
    enc, asc = args
    try:
        TOUCHED.clear()
        return enc, asc, attach_steps(HAND[enc](asc))
    except Exception as exc:  # noqa: BLE001 - 记录失败，交由汇总报错
        import traceback

        return (
            enc,
            asc,
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1800:]}",
        )


_ = ProbeError
