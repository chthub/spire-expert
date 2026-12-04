"""敌人／生物机制断言的引擎检查。"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from typing import Any

from .harness import Fight, FixtureError, Result, failed, rarity, verdict
from .registry import COOP, HIDDEN, RANDOM, cannot, check

C = "monsters"
SEEDS = list(range(1001, 1013))


def _runs(
    monsters: list[str], turns: int, seeds: Iterable[int] = SEEDS, **kw: Any
) -> list[Fight]:
    return [Fight(monsters, seed=s, **kw).run(turns) for s in seeds]


def _seq_fixture(monsters: list[str], turns: int, seeds: Iterable[int] = SEEDS) -> str:
    s = list(seeds)
    return f"敌人={monsters}，玩家9999生命只结束回合，记录{turns}回合行动；种子{s[0]}—{s[-1]}"


def cycle(
    monsters: list[str],
    prefix: list[str],
    loop: list[str],
    turns: int = 14,
    tag: int = 0,
    seeds: Iterable[int] = SEEDS,
) -> Result:
    seeds = list(seeds)
    seqs = {
        s: f.moves(tag)
        for s, f in zip(seeds, _runs(monsters, turns, seeds), strict=True)
    }
    bad = {}
    for s, seq in seqs.items():
        exp = (prefix + loop * (turns // max(1, len(loop)) + 2))[: len(seq)]
        if seq != exp:
            bad[s] = seq
    obs = {"示例": seqs[seeds[0]], "不符种子": bad}
    return verdict(
        not bad,
        _seq_fixture(monsters, turns, seeds),
        obs,
        f"实际行动序列与断言的固定顺序不符：{bad}",
    )


def first_move(
    monsters: list[str], expected: str | dict[int, str], seeds: Iterable[int] = SEEDS
) -> Result:
    seeds = list(seeds)
    exp = expected if isinstance(expected, dict) else {0: expected}
    got = {}
    for s in seeds:
        f = Fight(monsters, seed=s)
        got[s] = {t: f.rows[0]["tags"][t]["move_state"] for t in exp}
    bad = {s: g for s, g in got.items() if g != exp}
    return verdict(
        not bad,
        f"敌人={monsters}，读取开局首招；种子{seeds[0]}—{seeds[-1]}",
        {"期望": exp, "示例": got[seeds[0]], "不符": bad},
        f"首招与断言不符：{bad}",
    )


def _ppow(w: dict[Any, Any], name: str) -> int:
    return sum(p["amount"] for p in w["player"]["powers"] if p["name"] == name)


def _mpow(m: dict[Any, Any] | None, name: str) -> int:
    if m is None:
        return 0
    return sum(p["amount"] for p in m["powers"] if p["name"] == name)


def debuff_skip(
    monsters: list[str],
    move: str,
    power: str,
    applied: int,
    tag: int = 0,
    seeds: Iterable[int] = SEEDS,
    turns: int = 12,
) -> Result:
    """新施加：下回合层数=applied（跳过当次敌方回合末递减）；
    已有层数（注入、已正常递减过）再施加：下回合=原层数+applied-1。"""
    seeds = list(seeds)
    fresh, stacked = [], []
    for s in seeds:
        f = Fight(monsters, seed=s).run(turns)
        for i, r in enumerate(f.rows[:-1]):
            m = r["tags"].get(tag)
            if m and m["move_state"] == move and _ppow(r["w"], power) == 0:
                fresh.append((s, i, _ppow(f.rows[i + 1]["w"], power)))
                break
        # 已有：开局注入大层数，确认先正常递减后再遇到该招
        g = Fight(monsters, seed=s, player_powers={power: 9})
        g.run(turns)
        for i, r in enumerate(g.rows[:-1]):
            m = r["tags"].get(tag)
            if m and m["move_state"] == move and i > 0:
                prev, before, after = (
                    _ppow(g.rows[i - 1]["w"], power),
                    _ppow(r["w"], power),
                    _ppow(g.rows[i + 1]["w"], power),
                )
                stacked.append((s, i, prev, before, after))
                break
    if not fresh or not stacked:
        raise FixtureError(f"{turns}回合内未观察到{move}")
    ok_fresh = all(a == applied for _, _, a in fresh)
    ok_stack = all(after == before + applied - 1 for *_, before, after in stacked)
    obs = {
        "新施加(种子,回合,下回合层数)": fresh,
        "已有层数(种子,回合,前一回合,施加前,下回合)": stacked,
        "施加量": applied,
    }
    fx = (
        f"敌人={monsters}；新施加：玩家原无{power}，观察{move}后下回合开始层数；已有：开局注入{power}9层"
        f"（注入层先经一次敌方回合末正常递减），观察再次施加后的层数；种子{seeds[0]}—{seeds[-1]}"
    )
    return verdict(
        ok_fresh and ok_stack,
        fx,
        obs,
        f"新施加跳过={ok_fresh}，已有不刷新={ok_stack}；与断言不符",
    )


# ---------------- 源码复核 60 条 ----------------


@check(C, "AXEBOT")
def axebot() -> Result:
    f = Fight(["AXEBOT"], deck=["STRIKE_IRONCLAD"] * 5)
    stocks = [_mpow(f.tags()[0], "STOCK")]
    f.kill(0)
    t = f.tags()
    obs: dict[Any, Any] = {
        "初始库存": stocks[0],
        "第一次死亡后": [
            (k, m["kind"], m["is_dead"], _mpow(m, "STOCK")) for k, m in t.items()
        ],
    }
    f.kill(1)
    t = f.tags()
    obs["第二次死亡后"] = [
        (k, m["kind"], m["is_dead"], _mpow(m, "STOCK")) for k, m in t.items()
    ]
    alive = [k for k, m in t.items() if not m["is_dead"]]
    res = f.kill(alive[0]) if alive else ""
    obs["第三次击杀结果"] = res
    obs["第三次后敌人数"] = len(f.tags())
    ok = (
        stocks[0] == 2
        and _mpow(f.rows[0]["tags"][0], "STOCK") == 2
        and obs["第一次死亡后"][0][3] == 1
        and obs["第二次死亡后"][0][3] == 0
        and res == "combat_won"
        and obs["第三次后敌人数"] == 3
    )
    return verdict(
        ok,
        "单只巨斧机器人（库存2），依次用打击击杀新生替代者",
        obs,
        "替代者库存或接续终止与断言不符",
    )


@check(C, "BATTLE_FRIEND_V1")
def bf1() -> Result:
    return _nothing("BATTLE_FRIEND_V1")


@check(C, "BATTLE_FRIEND_V3")
def bf3() -> Result:
    return _nothing("BATTLE_FRIEND_V3")


def _nothing(name: str) -> Result:
    f = Fight([name], seed=1001)
    f.run(10)
    rows = [r for r in f.rows if r["phase"] not in {"Victory", "Defeat"}]
    seq = [(r["tags"][0]["move_state"], r["tags"][0]["intents"]) for r in rows]
    hp = [r["w"]["player"]["hp"] for r in rows]
    ok = (
        len(seq) >= 3
        and all(m == "NOTHING_MOVE" and not i for m, i in seq)
        and len(set(hp)) == 1
    )
    return verdict(
        ok,
        f"敌人=[{name}]，只结束回合直至计时结束",
        {"行动与意图": seq, "玩家生命": hp},
        "出现非空行动或伤害",
    )


@check(C, "CEREMONIAL_BEAST")
def beast1() -> Result:
    obs: dict[Any, Any] = {}

    def prep() -> Fight:
        f = Fight(["CEREMONIAL_BEAST"], deck=["STRIKE_IRONCLAD"] * 5)
        f.run(3)  # STAMP 后获得 PLOW 150，并已有力量
        return f

    base = prep()
    m0 = base.tags()[0]
    plow, strength = _mpow(m0, "PLOW"), _mpow(m0, "STRENGTH")
    obs["前提"] = {"PLOW": plow, "力量": strength, "行动": m0["move_state"]}
    cases = {
        "伤后=阈值": (plow + 6, 0),
        "伤后=阈值+1": (plow + 7, 0),
        "完全格挡且生命已低于阈值": (plow - 10, 20),
    }
    for name, (hp, block) in cases.items():
        f = prep()
        f.set_hp(0, hp, block)
        f.fx.play("STRIKE_IRONCLAD", target=0)
        m = f.tags()[0]
        obs[name] = {
            "生命": m["hp"],
            "格挡": m["block"],
            "PLOW": _mpow(m, "PLOW"),
            "力量": _mpow(m, "STRENGTH"),
            "行动": m["move_state"],
        }
    ok = (
        plow > 0
        and strength > 0
        and obs["伤后=阈值"]["行动"] == "STUN"
        and obs["伤后=阈值"]["PLOW"] == 0
        and obs["伤后=阈值"]["力量"] == 0
        and obs["伤后=阈值+1"]["行动"] == "PLOW"
        and obs["伤后=阈值+1"]["PLOW"] == plow
        and obs["完全格挡且生命已低于阈值"]["行动"] == "PLOW"
        and obs["完全格挡且生命已低于阈值"]["PLOW"] == plow
    )
    return verdict(
        ok,
        "仪式兽STAMP后（PLOW层数与力量为正），设置生命／格挡后打出打击（6伤）",
        obs,
        "阶段中断条件与断言不符",
    )


@check(C, "CEREMONIAL_BEAST", "2")
def beast2() -> Result:
    seqs = {}
    for s in SEEDS[:6]:
        f = Fight(["CEREMONIAL_BEAST"], seed=s, deck=["STRIKE_IRONCLAD"] * 5)
        f.run(2)
        m = f.tags()[0]
        f.set_hp(0, _mpow(m, "PLOW") + 6)
        f.fx.play("STRIKE_IRONCLAD", target=0)
        start = len(f.rows)
        f.snap()
        f.run(9)
        seqs[s] = f.moves(0)[start:]
    exp = ["STUN"] + ["BEAST_CRY", "STOMP", "CRUSH"] * 3
    bad = {s: q for s, q in seqs.items() if q != exp[: len(q)]}
    # 验证效果分类：吼叫施加昏眩、STOMP仅攻击、CRUSH加力量
    f = Fight(["CEREMONIAL_BEAST"], seed=1001, deck=["STRIKE_IRONCLAD"] * 5)
    f.run(2)
    f.set_hp(0, _mpow(f.tags()[0], "PLOW") + 6)
    f.fx.play("STRIKE_IRONCLAD", target=0)
    f.snap()
    f.run(4)
    tail = f.rows[-5:]
    eff = [
        (
            r["tags"][0]["move_state"],
            _mpow(r["tags"][0], "STRENGTH"),
            sum(
                1
                for c in r["w"]["deck"]["discard_pile"]
                + r["w"]["deck"]["draw_pile"]
                + r["w"]["deck"]["hand"]
                if c["id"] == "DAZED"
            ),
        )
        for r in tail
    ]
    return verdict(
        not bad,
        "仪式兽PLOW阶段用打击打到阈值触发STUN，此后只结束回合",
        {"序列": seqs, "行动/力量/昏眩数": eff, "不符": bad},
        "眩晕后循环与断言不符",
    )


cannot(
    C,
    "CHOMPER",
    "2",
    COOP,
    "断言区分的是多人时每名玩家各自生成，单人夹具只能观察到3张晕眩，无法检验按玩家独立生成。",
)


def _reattach(front: str, others: list[str], case: str) -> dict[Any, Any]:
    mons = [front, *others]
    kw: dict[Any, Any] = {}
    if case == "others_no_reattach":

        def edit(d: dict[Any, Any]) -> None:
            for m in d["encounter"][1:]:
                m["powers"] = [p for p in m["powers"] if p["name"] != "REATTACH"]

        kw["edit"] = edit
    if case == "zero_reattach":

        def edit0(d: dict[Any, Any]) -> None:
            for p in d["encounter"][0]["powers"]:
                if p["name"] == "REATTACH":
                    p["amount"] = 0

        kw["edit"] = edit0
    if case == "big_reattach":

        def edit2(d: dict[Any, Any]) -> None:
            for p in d["encounter"][0]["powers"]:
                if p["name"] == "REATTACH":
                    p["amount"] = 999

        kw["edit"] = edit2
    f = Fight(mons, deck=["STRIKE_IRONCLAD"] * 6, **kw)
    if case == "other_dead":
        f.kill(1)
    f.kill(0)
    f.run(3)
    return {
        "本体": [(r["tags"][0]["hp"], r["tags"][0]["move_state"]) for r in f.rows],
        "最大生命": f.rows[0]["tags"][0]["max_hp"],
        "接续": _mpow(f.rows[0]["tags"][0], "REATTACH"),
        "结局": f.fx.phase,
    }


def _decimillipede(front: str) -> Result:
    segs = [
        "DECIMILLIPEDE_SEGMENT_FRONT",
        "DECIMILLIPEDE_SEGMENT_MIDDLE",
        "DECIMILLIPEDE_SEGMENT_BACK",
    ]
    others = [s for s in segs if s != front][:1]
    obs = {
        "另一节存活带接续": _reattach(front, others, "normal"),
        "仅有不带接续的存活敌人": _reattach(front, ["NIBBIT"], "normal"),
        "另一节存活但移除其接续": _reattach(front, others, "others_no_reattach"),
        "带接续的同伴已倒下+不带接续敌人存活": _reattach(
            front, [others[0], "NIBBIT"], "other_dead"
        ),
        "自身接续999（大于最大生命）": _reattach(front, others, "big_reattach"),
        "自身接续0层": _reattach(front, others, "zero_reattach"),
    }
    revived = {k: any(h > 0 for h, _ in v["本体"][1:]) for k, v in obs.items()}
    ok = (
        revived["另一节存活带接续"]
        and not revived["仅有不带接续的存活敌人"]
        and not revived["自身接续0层"]
        and not revived["另一节存活但移除其接续"]
        and not revived["带接续的同伴已倒下+不带接续敌人存活"]
        and max(h for h, _ in obs["另一节存活带接续"]["本体"][1:])
        == min(obs["另一节存活带接续"]["接续"], obs["另一节存活带接续"]["最大生命"])
        and max(h for h, _ in obs["自身接续999（大于最大生命）"]["本体"][1:])
        == obs["自身接续999（大于最大生命）"]["最大生命"]
    )
    return verdict(
        ok,
        f"{front}被打击击杀，分别构造另一名敌人的存活／接续状态，观察接续结算",
        {"复起": revived, **obs},
        f"复起条件与断言不符：{revived}",
    )


@check(C, "DECIMILLIPEDE_SEGMENT")
def deci0() -> Result:
    return _decimillipede("DECIMILLIPEDE_SEGMENT")


@check(C, "DECIMILLIPEDE_SEGMENT_BACK", "2")
def deci_b() -> Result:
    return _decimillipede("DECIMILLIPEDE_SEGMENT_BACK")


@check(C, "DECIMILLIPEDE_SEGMENT_FRONT", "2")
def deci_f() -> Result:
    return _decimillipede("DECIMILLIPEDE_SEGMENT_FRONT")


@check(C, "DECIMILLIPEDE_SEGMENT_MIDDLE", "2")
def deci_m() -> Result:
    return _decimillipede("DECIMILLIPEDE_SEGMENT_MIDDLE")


@check(C, "DEVOTED_SCULPTOR")
def sculptor() -> Result:
    r = cycle(["DEVOTED_SCULPTOR"], ["FORBIDDEN_INCANTATION"], ["SAVAGE"], turns=12)
    f = Fight(["DEVOTED_SCULPTOR"]).run(6)
    ritual = [_mpow(x["tags"][0], "RITUAL") for x in f.rows]
    r.observed["仪式层数"] = ritual
    if r.verdict == "pass" and not (
        ritual[0] == 0 and len(set(ritual[1:])) == 1 and ritual[1] > 0
    ):
        return failed(r.fixture, r.observed, "仪式层数在开场后仍变化")
    return r


@check(C, "ENTOMANCER", "2")
def entomancer2() -> Result:
    # 先让蜂群术士获得人体蜂房，再分别由玩家本体与奥斯提攻击
    obs = {}
    for who in ("player", "osty"):
        f = Fight(
            ["ENTOMANCER"],
            character="Necrobinder",
            deck=["STRIKE_NECROBINDER"] * 4 + ["POKE"] * 3 + ["BODYGUARD"],
        )
        f.run(3)
        m = f.tags()[0]
        hive = _mpow(m, "PERSONAL_HIVE")

        def edit(d: dict[Any, Any]) -> None:
            d["player"]["energy"] = 5
            hand = d["deck"]["hand"]
            for p in ("draw_pile", "discard_pile"):
                for c in list(d["deck"][p]):
                    if c["id"] in {"BODYGUARD", "POKE", "STRIKE_NECROBINDER"}:
                        d["deck"][p].remove(c)
                        hand.append(c)
            d["deck"]["hand"] = hand[:10]

        f.rebuild(edit)
        if who == "osty":
            f.fx.play("BODYGUARD", target=None)
        before = f.fx.w
        card = "POKE" if who == "osty" else "STRIKE_NECROBINDER"
        f.fx.play(card, target=0)
        after = f.fx.w
        piles = lambda w: sorted(
            c["id"] for p in ("hand", "draw_pile", "discard_pile") for c in w["deck"][p]
        )
        obs[who] = {
            "蜂房": hive,
            "出牌": card,
            "玩家生命变化": after["player"]["hp"] - before["player"]["hp"],
            "新增牌": sorted(set(piles(after)) - set(piles(before)))
            or [
                x
                for x in piles(after)
                if piles(after).count(x) > piles(before).count(x)
            ],
            "奥斯提": after["player"].get("osty"),
        }
    if obs["player"]["蜂房"] <= 0:
        raise FixtureError("3回合内蜂群术士未获得人体蜂房")
    same = (
        obs["player"]["新增牌"] == obs["osty"]["新增牌"]
        and obs["player"]["玩家生命变化"] == obs["osty"]["玩家生命变化"]
    )
    triggered = bool(obs["player"]["新增牌"]) or obs["player"]["玩家生命变化"] != 0
    return verdict(
        same and triggered,
        "亡灵契约师对持人体蜂房的蜂群术士：本体用打击攻击 vs 召唤奥斯提后用戳击由奥斯提攻击",
        obs,
        "宠物攻击与本体攻击的蜂房触发结果不同",
    )


@check(C, "EXOSKELETON")
def exo() -> Result:
    mons = ["EXOSKELETON"] * 4
    firsts = {}
    for s in range(1001, 1031):
        f = Fight(mons, seed=s)
        firsts[s] = [f.rows[0]["tags"][i]["move_state"] for i in range(4)]
    fixed = all(v[:3] == ["SKITTER", "MANDIBLE", "ENRAGE"] for v in firsts.values())
    fourth = {v[3] for v in firsts.values()}
    ok = fixed and fourth == {"SKITTER", "MANDIBLE"}
    return verdict(
        ok,
        "四只外骨骼虫同场，读取各槽位首招；种子1001—1030",
        {
            "前三槽": sorted({tuple(v[:3]) for v in firsts.values()}),
            "第四槽集合": sorted(fourth),
        },
        "槽位首招与断言不符",
    )


@check(C, "FABRICATOR")
def fabricator() -> Result:
    obs, bad = {}, []
    for s in SEEDS[:6]:
        f = Fight(["FABRICATOR"], seed=s)
        f.run(10)
        for i in range(1, len(f.rows)):
            r = f.rows[i]
            if r["phase"] in {"Victory", "Defeat"}:
                break
            n = len(f.alive(f.rows[i]["w"]))
            mv = r["tags"][0]["move_state"]
            ok = (
                mv == "DISINTEGRATE"
                if n >= 4
                else mv in {"FABRICATE", "FABRICATING_STRIKE"}
            )
            if not ok:
                bad.append((s, i, n, mv))
        obs[s] = [(len(f.alive(r["w"])), r["tags"][0]["move_state"]) for r in f.rows]
    # 阵亡不计：4只时击杀1只召唤物，下一次选择应恢复召唤类
    f = Fight(["FABRICATOR"], seed=1001, deck=["STRIKE_IRONCLAD"] * 5)
    f.run(4)
    victims = [k for k, m in f.tags().items() if k != 0 and not m["is_dead"]]
    killed = []
    while len(f.alive()) >= 4 and victims:
        v = victims.pop()
        f.kill(v)
        killed.append(v)
    f.run(1)
    after = (len(f.alive(f.rows[-2]["w"])), f.rows[-1]["tags"][0]["move_state"])
    obs["击杀后"] = {"击杀": killed, "上回合存活数/本回合行动": after}
    ok2 = after[1] in {"FABRICATE", "FABRICATING_STRIKE"}
    return verdict(
        not bad and ok2,
        "组装师单独开场，只结束回合；每回合按开始时存活敌人数核对行动，另击杀召唤物至3只后再观察",
        {"不符": bad, **obs},
        "行动与存活数门槛不符",
    )


@check(C, "FAKE_MERCHANT_MONSTER", "2")
def merchant2() -> Result:
    pairs, bad = [], []
    for s in range(1001, 1021):
        seq = Fight(["FAKE_MERCHANT_MONSTER"], seed=s).run(16).moves(0)
        for a, b in itertools.pairwise(seq):
            if a == "THROW_RELIC":
                pairs.append(b)
                if b not in {"SWIPE", "SPEW_COINS"}:
                    bad.append((s, seq))
    ok = not bad and pairs and set(pairs) == {"SWIPE", "SPEW_COINS"}
    return verdict(
        bool(ok),
        "商人？？？单独，16回合；种子1001—1020",
        {"投掷后下一招": sorted(set(pairs)), "次数": len(pairs), "不符": bad[:3]},
        "投掷遗物后的下一招与断言不符",
    )


@check(C, "FAT_GREMLIN")
def fat_gremlin() -> Result:
    seqs = {
        s: Fight(["FAT_GREMLIN", "NIBBIT"], seed=s).run(4).moves(0) for s in SEEDS[:6]
    }
    intents = Fight(["FAT_GREMLIN", "NIBBIT"]).rows[0]["tags"][0]["intents"]
    ok = all(q[:2] == ["SPAWNED", "FLEE"] for q in seqs.values()) and all(
        i["kind"] != "Attack" for i in intents
    )
    return verdict(
        ok,
        "胖地精＋小啃兽同场，只结束回合",
        {"序列": seqs, "首招意图": intents},
        "入场后行动与断言不符",
    )


@check(C, "FOGMOG")
def fogmog1() -> Result:
    seqs = {s: Fight(["FOGMOG"], seed=s).run(16).moves(0) for s in range(1001, 1021)}
    ok = all(q[0] == "ILLUSION" and "ILLUSION" not in q[1:] for q in seqs.values())
    eyes = Fight(["FOGMOG"]).run(1).tags()
    return verdict(
        ok,
        "雾菇单独，16回合；种子1001—1020",
        {"示例": seqs[1001], "首招后召唤": [m["kind"] for m in eyes.values()]},
        "召唤不止开场一次",
    )


@check(C, "FOGMOG", "2")
def fogmog2() -> Result:
    follows, bad = [], []
    for s in range(1001, 1041):
        seq = Fight(["FOGMOG"], seed=s).run(16).moves(0)
        for i in range(1, len(seq) - 1):
            if seq[i] == "SWIPE_RANDOM" and seq[i - 1] == "SWIPE":
                follows.append(seq[i + 1])
                if seq[i + 1] != "HEADBUTT":
                    bad.append((s, seq))
    ok = bool(follows) and not bad
    return verdict(
        ok,
        "雾菇单独，16回合；种子1001—1040",
        {
            "挥击→随机挥击后的下一招": sorted(set(follows)),
            "样本": len(follows),
            "不符": bad[:3],
        },
        "随机追加挥击后不是固定头槌",
    )


@check(C, "FOSSIL_STALKER")
def fossil1() -> Result:
    obs, bad = {}, []
    moves_seen = set()
    for s in range(1001, 1021):
        f = Fight(["FOSSIL_STALKER"], seed=s).run(12)
        seq = f.moves(0)
        moves_seen |= set(seq[1:])
        frail1 = _ppow(f.rows[1]["w"], "FRAIL")
        intents = f.rows[0]["tags"][0]["intents"]
        if (
            seq[0] != "LATCH"
            or frail1 != 0
            or len(intents) != 1
            or intents[0].get("times")
        ):
            bad.append((s, seq[0], frail1, intents))
        obs[s] = seq
    ok = not bad and moves_seen >= {"LATCH", "LASH", "TACKLE"}
    return verdict(
        ok,
        "化石追踪者单独，12回合；种子1001—1020",
        {"不符": bad, "后续出现行动": sorted(moves_seen), "示例": obs[1001]},
        "开场或后续随机池与断言不符",
    )


@check(C, "FOSSIL_STALKER", "2")
def fossil2() -> Result:
    return debuff_skip(
        ["FOSSIL_STALKER"], "TACKLE", "FRAIL", 1, seeds=range(1001, 1021), turns=16
    )


@check(C, "FROG_KNIGHT")
def frog1() -> Result:
    obs = {}
    # 开局即低于门槛：仍先舌击、普通攻击，强化后才冲锋
    f = Fight(["FROG_KNIGHT"], deck=["DEFEND_IRONCLAD"] * 5)
    m = f.tags()[0]
    half = m["max_hp"] // 2
    f.set_hp(0, half - 1)
    f.run(5)
    obs["开局低于门槛"] = f.moves(0)
    # 门槛边界：强化回合开始前设为 half 与 half-1
    for name, hp in (("恰为门槛", half), ("门槛-1", half - 1)):
        g = Fight(["FROG_KNIGHT"], deck=["DEFEND_IRONCLAD"] * 5)
        g.run(2)  # 第3回合（索引2）行动为 FOR_THE_QUEEN
        g.set_hp(0, hp)
        g.run(2)
        obs[name] = g.moves(0)
    ok = (
        obs["开局低于门槛"][:4]
        == ["TONGUE_LASH", "STRIKE_DOWN_EVIL", "FOR_THE_QUEEN", "BEETLE_CHARGE"]
        and obs["恰为门槛"][2:4] == ["FOR_THE_QUEEN", "TONGUE_LASH"]
        and obs["门槛-1"][2:4] == ["FOR_THE_QUEEN", "BEETLE_CHARGE"]
    )
    return verdict(
        ok,
        f"青蛙骑士最大生命{m['max_hp']}，门槛{half}；改写生命后只结束回合",
        obs,
        "冲锋检查时点或门槛与断言不符",
    )


@check(C, "FROG_KNIGHT", "2")
def frog2() -> Result:
    f = Fight(["FROG_KNIGHT"])
    half = f.tags()[0]["max_hp"] // 2
    f.set_hp(0, half - 5)
    f.run(12)
    seq = f.moves(0)
    n = seq.count("BEETLE_CHARGE")
    after = [seq[i + 1] for i in range(len(seq) - 1) if seq[i] == "FOR_THE_QUEEN"]
    ok = (
        n == 1
        and all(a in {"BEETLE_CHARGE", "TONGUE_LASH"} for a in after)
        and after.count("TONGUE_LASH") >= 1
    )
    return verdict(
        ok,
        "青蛙骑士开局即设为低于门槛，12回合",
        {"序列": seq, "强化后下一招": after},
        "冲锋次数与断言不符",
    )


@check(C, "GREMLIN_MERC", "2")
def merc2() -> Result:
    obs = {}
    for name, gold in (("有偷窃", 99), ("零金币", 0)):
        f = Fight(["GREMLIN_MERC"], deck=["STRIKE_IRONCLAD"] * 5, gold=gold)
        f.run(2)
        stolen = gold - f.fx.w["player"]["gold"]
        f.kill(0)
        t = f.tags()
        obs[name] = {
            "实际被偷": stolen,
            "新生": [
                (m["kind"], [(p["name"], p["amount"]) for p in m["powers"]])
                for k, m in t.items()
                if k != 0
            ],
        }
    fat = [x for x in obs["有偷窃"]["新生"] if x[0] == "FatGremlin"]
    sneaky = [x for x in obs["有偷窃"]["新生"] if x[0] == "SneakyGremlin"]
    fat0 = [x for x in obs["零金币"]["新生"] if x[0] == "FatGremlin"]
    ok = (
        bool(fat)
        and dict(fat[0][1]).get("HEIST") == obs["有偷窃"]["实际被偷"]
        and obs["有偷窃"]["实际被偷"] > 0
        and all("HEIST" not in dict(x[1]) for x in sneaky)
        and fat0
        and "HEIST" not in dict(fat0[0][1])
    )
    return verdict(
        bool(ok),
        "地精佣兵偷窃两回合后用打击击杀；对照组玩家金币为0",
        obs,
        "偷窃记录转移与断言不符",
    )


@check(C, "HUNTER_KILLER", "2")
def hunter2() -> Result:
    bad, runs = [], 0
    for s in range(1001, 1031):
        seq = Fight(["HUNTER_KILLER"], seed=s).run(16).moves(0)[1:]
        for i in range(2, len(seq)):
            if seq[i - 2] == seq[i - 1] == "PUNCTURE_MOVE":
                runs += 1
                if seq[i] != "BITE_MOVE":
                    bad.append((s, seq))
    ok = runs > 0 and not bad
    return verdict(
        ok,
        "猎人杀手单独，16回合；种子1001—1030",
        {"连续两次三连击样本": runs, "不符": bad[:3]},
        "连续三连击超过两次",
    )


@check(C, "INFESTED_PRISM")
def prism() -> Result:
    r = cycle(
        ["INFESTED_PRISM"], [], ["JAB", "RADIATE", "WHIRLWIND", "PULSATE"], turns=12
    )
    f = Fight(["INFESTED_PRISM"]).run(5)
    eff = []
    for i in range(4):
        m0, m1 = f.rows[i]["tags"][0], f.rows[i + 1]["tags"][0]
        eff.append(
            (
                m0["move_state"],
                [(x["kind"], x.get("amount"), x.get("times")) for x in m0["intents"]],
                m1["block"],
                _mpow(m1, "VITAL_SPARK") - _mpow(m0, "VITAL_SPARK"),
            )
        )
    r.observed["行动/意图/行动后格挡/活力火花变化"] = eff
    ok_eff = (
        eff[0][2] == 0
        and eff[0][3] == 0
        and eff[1][2] > 0
        and eff[1][3] == 0
        and eff[2][1][0][2] == 3
        and eff[3][2] > 0
        and eff[3][3] > 0
        and len(eff[0][1]) == 1
    )
    if r.verdict == "pass" and not ok_eff:
        return failed(r.fixture, r.observed, "各步效果与断言描述不符")
    return r


@check(C, "INKLET")
def inklet1() -> Result:
    return first_move(
        ["INKLET", "INKLET", "INKLET"], {0: "JAB", 1: "WHIRLWIND", 2: "JAB"}
    )


@check(C, "KIN_FOLLOWER")
def kin1() -> Result:
    return first_move(
        ["KIN_FOLLOWER"] * 4,
        {0: "QUICK_SLASH", 1: "QUICK_SLASH", 2: "POWER_DANCE", 3: "POWER_DANCE"},
    )


@check(C, "KNOWLEDGE_DEMON")
def kdemon() -> Result:
    seqs = {s: Fight(["KNOWLEDGE_DEMON"], seed=s).run(20).moves(0) for s in SEEDS[:6]}
    counts = {s: q.count("CURSE_OF_KNOWLEDGE") for s, q in seqs.items()}
    ok = all(c == 3 for c in counts.values()) and all(
        len(q) >= 18 for q in seqs.values()
    )
    return verdict(
        ok,
        "知识恶魔单独，20回合（待选项自动选第一项）",
        {"诅咒选择次数": counts, "示例": seqs[SEEDS[0]]},
        "诅咒选择次数不是恰好三次",
    )


cannot(
    C,
    "LEAF_SLIME_S",
    "1",
    RANDOM,
    "需要抽签值恰为0的随机极端值，无法固定随机流；普通种子下攻击后从未连续攻击，不能区分。",
)


@check(C, "LIVING_FOG")
def fog1() -> Result:
    seqs = {s: Fight(["LIVING_FOG"], seed=s).run(12).moves(0) for s in SEEDS[:6]}
    exp = ["ADVANCED_GAS"] + ["BLOAT", "SUPER_GAS_BLAST"] * 6
    bad = {s: q for s, q in seqs.items() if q != exp[: len(q)]}
    f = Fight(["LIVING_FOG"]).run(3)
    kinds = [[m["kind"] for m in r["tags"].values()] for r in f.rows]
    return verdict(
        not bad and all(len(q) >= 10 for q in seqs.values()),
        "活雾单独，12回合",
        {"序列": seqs, "敌方构成": kinds, "不符": bad},
        "活雾行动顺序与断言不符",
    )


cannot(
    C,
    "LIVING_FOG",
    "2",
    HIDDEN,
    "场景夹具不建立真实敌方站位（同场额外敌人不占用last_free_enemy_slot计数，如直飞产卵虫在已有5名敌人时仍产3卵），且预置炸弹在首个敌方回合即自爆，无法构造“已有至少五个炸弹”时活雾召唤的局面。",
)


@check(C, "MAWLER")
def mawler1() -> Result:
    seqs = {s: Fight(["MAWLER"], seed=s).run(20).moves(0) for s in range(1001, 1021)}
    counts = {s: q.count("ROAR") for s, q in seqs.items()}
    ok = all(c <= 1 for c in counts.values()) and any(c == 1 for c in counts.values())
    return verdict(
        ok, "蛮兽单独，20回合；种子1001—1020", {"咆哮次数": counts}, "咆哮超过一次"
    )


@check(C, "MAWLER", "2")
def mawler2() -> Result:
    return debuff_skip(
        ["MAWLER"], "ROAR", "VULNERABLE", 3, seeds=range(1001, 1021), turns=12
    )


@check(C, "OVICOPTER")
def ovi1() -> Result:
    obs = {}
    # 自然：产卵后4只存活，TENDERIZER后应加力量
    f = Fight(["OVICOPTER"], deck=["STRIKE_IRONCLAD"] * 5)
    f.run(4)
    obs["自然"] = [(len(f.alive(r["w"])), r["tags"][0]["move_state"]) for r in f.rows]
    # 在TENDERIZER回合开始前击杀卵至总数≤3
    g = Fight(["OVICOPTER"], deck=["STRIKE_IRONCLAD"] * 5)
    g.run(2)
    eggs = [k for k, m in g.tags().items() if k != 0 and not m["is_dead"]]
    g.kill(eggs[0])
    g.run(1)
    obs["击杀1卵(总3)"] = [
        (len(g.alive(r["w"])), r["tags"][0]["move_state"]) for r in g.rows
    ]
    # 换成非卵敌人：小啃兽×3＋直飞，TENDERIZER后>3
    h = Fight(["OVICOPTER", "NIBBIT", "NIBBIT"])
    h.run(4)
    obs["含非卵(总数随产卵变化)"] = [
        (len(h.alive(r["w"])), r["tags"][0]["move_state"]) for r in h.rows
    ]
    nat_ok = (
        obs["自然"][2][1] == "TENDERIZER_MOVE"
        and obs["自然"][3][1] == "NUTRITIONAL_PASTE_MOVE"
        and obs["自然"][2][0] == 4
    )
    kill_ok = (
        obs["击杀1卵(总3)"][2][1] == "TENDERIZER_MOVE"
        and obs["击杀1卵(总3)"][3][1] == "LAY_EGGS_MOVE"
    )
    nonegg = obs["含非卵(总数随产卵变化)"]
    ne_ok = nonegg[2][0] > 3 and nonegg[3][1] == "NUTRITIONAL_PASTE_MOVE"
    return verdict(
        nat_ok and kill_ok and ne_ok,
        "直飞产卵虫：自然产卵／在附带易伤攻击回合前击杀一卵／与小啃兽同场",
        obs,
        "按存活数选择后续行动与断言不符",
    )


cannot(
    C,
    "OVICOPTER",
    "2",
    HIDDEN,
    "场景夹具不建立真实敌方站位：与4只小啃兽同场时仍产3卵（共8名敌人），说明额外敌人未占用站位，无法检验“只用五个站位中的空位”。",
)


@check(C, "QUEEN")
def queen1() -> Result:
    f = Fight(["TORCH_HEAD_AMALGAM", "QUEEN"], deck=["STRIKE_IRONCLAD"] * 5)
    q = 1
    for _ in range(6):
        if f.tags()[q]["move_state"] == "BURN_BRIGHT_FOR_ME_MOVE":
            break
        f.run(1)
    before = f.tags()[q]["move_state"]
    f.kill(0)
    after = f.tags()[q]
    f.snap()
    f.run(1)
    st = _mpow(f.tags()[q], "STRENGTH") - _mpow(after, "STRENGTH")
    ok = (
        before == "BURN_BRIGHT_FOR_ME_MOVE"
        and after["move_state"] == "ENRAGE_MOVE"
        and st > 0
    )
    return verdict(
        ok,
        "女王＋火炬头聚合体，女王准备支援时用打击击杀聚合体",
        {
            "击杀前女王行动": before,
            "击杀后": after["move_state"],
            "意图": after["intents"],
            "执行后女王力量增量": st,
        },
        "女王意图未立即替换",
    )


@check(C, "SCROLL_OF_BITING")
def scroll1() -> Result:
    return first_move(
        ["SCROLL_OF_BITING"] * 5,
        {0: "CHOMP", 1: "CHEW", 2: "MORE_TEETH", 3: "CHOMP", 4: "CHEW"},
    )


@check(C, "SHRINKER_BEETLE", "2")
def shrinker2() -> Result:
    obs = {}
    for victim in (0, 1):
        f = Fight(
            ["SHRINKER_BEETLE", "SHRINKER_BEETLE"],
            deck=["STRIKE_IRONCLAD"] * 5,
            player_powers={"STRENGTH": 900},
        )
        f.run(1)
        before = _ppow(f.fx.w, "SHRINK")
        f.fx.play("STRIKE_IRONCLAD", target=f.index_of(victim))
        obs[f"击杀甲虫{victim}"] = {
            "击杀前缩小": before,
            "击杀后缩小": _ppow(f.fx.w, "SHRINK"),
            "首回合行动": f.moves(victim)[0],
        }
    cleared = [obs[k]["击杀后缩小"] == 0 for k in obs]
    ok = obs["击杀甲虫0"]["击杀前缩小"] != 0 and cleared == [True, False]
    return verdict(
        ok,
        "两只缩小甲虫同场（玩家注入力量900以便一击击杀，无中途重建），首回合两只都执行缩小（先行动者施加，后者因已有缩小直接返回），再分别击杀其中一只",
        obs,
        "缩小清除与施加者不对应",
    )


@check(C, "SLUDGE_SPINNER")
def sludge1() -> Result:
    return first_move(["SLUDGE_SPINNER"], "OIL_SPRAY", seeds=range(1001, 1031))


@check(C, "SLUMBERING_BEETLE", "2")
def slumber2() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        for p in d["encounter"][0]["powers"]:
            if p["name"] == "SLUMBER":
                p["amount"] = 1
        d["encounter"][0]["block"] = 0

    f = Fight(["SLUMBERING_BEETLE"], deck=["STRIKE_IRONCLAD"] * 5, edit=edit)
    f.fx.play("STRIKE_IRONCLAD", target=0)
    m = f.tags()[0]
    pre = (m["move_state"], _mpow(m, "PLATING"))
    f.snap()
    f.run(2)
    rows = [
        (
            r["tags"][0]["move_state"],
            _mpow(r["tags"][0], "PLATING"),
            r["tags"][0]["block"],
        )
        for r in f.rows
    ]
    ok = (
        pre[0] == "WAKE_UP_MOVE"
        and pre[1] > 1
        and rows[2][1] == 0
        and rows[2][0] == "ROLL_OUT_MOVE"
    )
    return verdict(
        ok,
        "熟睡甲虫开局把沉睡改为1、格挡清零，打击造成未格挡伤害使其转入苏醒行动，再结束回合执行苏醒行动",
        {"受击后(行动,覆甲)": pre, "行动/覆甲/格挡": rows},
        "苏醒行动后覆甲未清零",
    )


@check(C, "SOUL_FYSH")
def fysh1() -> Result:
    r = cycle(
        ["SOUL_FYSH"], [], ["BECKON", "DE_GAS", "GAZE", "FADE", "SCREAM"], turns=12
    )
    f = Fight(["SOUL_FYSH"]).run(6)
    eff = []
    for i in range(5):
        w0, w1 = f.rows[i]["w"], f.rows[i + 1]["w"]
        allc = lambda w: [
            c["id"] for p in ("hand", "draw_pile", "discard_pile") for c in w["deck"][p]
        ]
        eff.append(
            (
                f.rows[i]["tags"][0]["move_state"],
                [x["kind"] for x in f.rows[i]["tags"][0]["intents"]],
                allc(w1).count("BECKON") - allc(w0).count("BECKON"),
                _mpow(f.rows[i + 1]["tags"][0], "INTANGIBLE"),
                _ppow(w1, "VULNERABLE"),
            )
        )
    r.observed["行动/意图/新增呼唤/无实体/玩家易伤"] = eff
    ok = (
        eff[0][2] > 0
        and eff[1][1] == ["Attack"]
        and eff[1][2] == 0
        and "Attack" in eff[2][1]
        and eff[2][2] > 0
        and eff[3][3] > 0
        and "Attack" in eff[4][1]
        and eff[4][4] > 0
    )
    if r.verdict == "pass" and not ok:
        return failed(r.fixture, r.observed, "各步效果与断言描述不符")
    return r


@check(C, "SOUL_NEXUS", "2")
def nexus2() -> Result:
    a = debuff_skip(
        ["SOUL_NEXUS"], "DRAIN_LIFE_MOVE", "WEAK", 2, seeds=range(1001, 1031), turns=16
    )
    b = debuff_skip(
        ["SOUL_NEXUS"],
        "DRAIN_LIFE_MOVE",
        "VULNERABLE",
        2,
        seeds=range(1001, 1031),
        turns=16,
    )
    obs = {"虚弱": a.observed, "易伤": b.observed}
    return verdict(
        a.verdict == b.verdict == "pass",
        "灵魂枢纽单独；" + a.fixture,
        obs,
        f"虚弱:{a.note} 易伤:{b.note}",
    )


@check(C, "TERROR_EEL", "2")
def eel2() -> Result:
    obs = {}
    f = Fight(["TERROR_EEL"], deck=["STRIKE_IRONCLAD"] * 5)
    m = f.tags()[0]
    shriek = _mpow(m, "SHRIEK")
    f.set_hp(0, shriek + 3)
    f.fx.play("STRIKE_IRONCLAD", target=0)
    f.snap()
    f.run(5)
    seq = f.moves(0)
    obs["SHRIEK"] = shriek
    obs["序列"] = seq
    i = seq.index("STUN_MOVE") if "STUN_MOVE" in seq else -1
    ok = i >= 0 and seq[i + 1 : i + 3] == ["TERROR_MOVE", "CRASH_MOVE"]
    if ok:
        obs["TERROR后玩家易伤"] = _ppow(f.rows[i + 2]["w"], "VULNERABLE")
        ok = obs["TERROR后玩家易伤"] > 0
    return verdict(
        ok,
        "骇鳗单独，打到尖啸阈值以下触发眩晕后只结束回合",
        obs,
        "眩晕后顺序与断言不符",
    )


@check(C, "TEST_SUBJECT")
def subject1() -> Result:
    f = Fight(
        ["TEST_SUBJECT"], deck=["STRIKE_IRONCLAD"] * 5, player_powers={"STRENGTH": 900}
    )
    log = []
    res = ""
    kills = 0
    for _ in range(12):
        res = f.fx.play("STRIKE_IRONCLAD", target=0)
        m = f.tags()[0]
        log.append(
            (
                "打击后",
                res,
                m["hp"],
                m["is_dead"],
                sorted(p["name"] for p in m["powers"]),
                m["move_state"],
            )
        )
        if res == "combat_won":
            break
        if m["is_dead"] or m["hp"] <= 0:
            kills += 1
        f.snap()
        f.run(1)
        m = f.tags()[0]
        log.append(
            ("回合后", m["hp"], sorted(p["name"] for p in m["powers"]), m["move_state"])
        )
    revives = [x for x in log if x[0] == "回合后"]
    first_revive = next((x for x in revives if x[1] == 200), None)
    second_revive = next((x for x in revives if x[1] == 300), None)
    ok = (
        first_revive is not None
        and "ADAPTABLE" in first_revive[2]
        and second_revive is not None
        and "ADAPTABLE" not in second_revive[2]
        and res == "combat_won"
        and kills == 2
    )
    return verdict(
        ok,
        "实验体单独，玩家注入力量900，每回合打出打击（无中途重建），观察每次复活后的能力与第三次击杀结果",
        {"过程": log},
        "适者生存移除时点与断言不符",
    )


def _possess(victim: int, power: str, pname: str) -> Result:
    obs = {}
    for name, extra in (("自然", 0), (f"开局另加其自身{pname}7", 7)):

        def edit(d: dict[Any, Any], extra: int = extra) -> None:
            if extra:
                d["encounter"][victim]["powers"].append(
                    {"name": power, "amount": extra}
                )

        f = Fight(
            ["THE_LOST", "THE_FORGOTTEN"],
            deck=["STRIKE_IRONCLAD"] * 5,
            player_powers={"STRENGTH": 900},
            edit=edit,
        )
        f.run(3)  # 两者各夺取两次
        m = f.tags()[victim]
        b = _ppow(f.fx.w, power)
        f.fx.play("STRIKE_IRONCLAD", target=f.index_of(victim))
        obs[name] = {
            "行动": f.moves(victim),
            "死亡时其自身" + pname: _mpow(m, power),
            "击杀前玩家" + pname: b,
            "击杀后玩家" + pname: _ppow(f.fx.w, power),
            "另一敌人存活": not f.tags()[1 - victim]["is_dead"],
        }
    gain = {
        k: v["击杀后玩家" + pname] - v["击杀前玩家" + pname] for k, v in obs.items()
    }
    steals = obs["自然"]["行动"][:3].count(
        "DEBILITATING_SMOG" if victim == 0 else "MIASMA"
    )
    ok = (
        steals == 2
        and all(g == 2 * steals for g in gain.values())
        and all(v["另一敌人存活"] for v in obs.values())
    )
    return verdict(
        ok,
        f"真实遭遇‘失落之物＋遗忘之物’，各夺取两次后击杀其一（另一只存活，玩家注入力量900，无中途重建）；对照组开局另加被击杀者自身{pname}7",
        {**obs, "返还量": gain, "偷取次数": steals},
        "返还量不等于累计记录",
    )


@check(C, "THE_FORGOTTEN", "2")
def forgotten2() -> Result:
    return _possess(1, "DEXTERITY", "敏捷")


@check(C, "THE_INSATIABLE")
def insatiable1() -> Result:
    seqs = {}
    for s in SEEDS[:4]:
        f = Fight(["THE_INSATIABLE"], seed=s)

        def keep(fg: Fight, t: int) -> None:
            idx = fg.index_of(0)

            def edit(d: dict[Any, Any]) -> None:
                for p in d["encounter"][idx]["powers"]:
                    if p["name"] == "SANDPIT":
                        p["amount"] = 4

            if any(p["name"] == "SANDPIT" for p in fg.tags()[0]["powers"]):
                fg.rebuild(edit)

        f.run(12, before=keep)
        seqs[s] = f.moves(0)
    exp = ["LIQUIFY_GROUND"] + ["THRASH_1", "LUNGING_BITE", "SALIVATE", "THRASH_2"] * 4
    bad = {s: q for s, q in seqs.items() if q != exp[: len(q)] or len(q) < 10}
    return verdict(
        not bad,
        "无厌沙虫单独；每回合把沙坑层数重置为4以免玩家被沙坑淘汰，只结束回合12回合",
        {"序列": seqs, "不符": bad},
        "行动循环与断言不符",
        "THRASH_2与THRASH_1为同一双段攻击(8×2)的两个状态。",
    )


cannot(
    C,
    "THE_INSATIABLE",
    "2",
    COOP,
    "断言比较联机人数对首领沙坑层数的影响，单人夹具无法改变玩家人数。",
)


@check(C, "THE_LOST", "2")
def lost2() -> Result:
    return _possess(0, "STRENGTH", "力量")


@check(C, "THE_OBSCURA", "c1")
def obscura1() -> Result:
    seqs = {s: Fight(["THE_OBSCURA"], seed=s).run(16).moves(0) for s in SEEDS[:8]}
    ok = all(
        q[0] == "ILLUSION_MOVE" and "ILLUSION_MOVE" not in q[1:] and len(q) >= 12
        for q in seqs.values()
    )
    return verdict(ok, "胧光怪单独，16回合", {"示例": seqs[SEEDS[0]]}, "召唤不止开场")


@check(C, "THE_OBSCURA", "c2")
def obscura2() -> Result:
    f = Fight(["THE_OBSCURA", "NIBBIT", "NIBBIT"], deck=["STRIKE_IRONCLAD"] * 5)
    for _ in range(6):
        if f.tags()[0]["move_state"] == "SAIL_MOVE":
            break
        f.run(1)
    if f.tags()[0]["move_state"] != "SAIL_MOVE":
        raise FixtureError("未等到SAIL_MOVE")
    f.kill(2)
    before = {
        k: (m["kind"], m["is_dead"], _mpow(m, "STRENGTH")) for k, m in f.tags().items()
    }
    pb = _ppow(f.fx.w, "STRENGTH")
    f.snap()
    f.run(1)
    after = {
        k: (m["kind"], m["is_dead"], _mpow(m, "STRENGTH")) for k, m in f.tags().items()
    }
    gain = {k: after[k][2] - before[k][2] for k in before}
    alive = [k for k in before if not before[k][1]]
    dead = [k for k in before if before[k][1]]
    ok = (
        all(gain[k] > 0 for k in alive)
        and all(gain[k] == 0 for k in dead)
        and _ppow(f.fx.w, "STRENGTH") == pb
        and 0 in alive
    )
    return verdict(
        ok,
        "胧光怪＋两只小啃兽，在胧光怪执行SAIL前击杀一只小啃兽",
        {"前": before, "后": after, "增量": gain},
        "增益目标范围与断言不符",
    )


@check(C, "THIEVING_HOPPER", "c1")
def hopper1() -> Result:
    stolen_from: dict[str, int] = {}
    for s in range(1001, 1021):

        def edit(d: dict[Any, Any]) -> None:
            cards = d["deck"]["hand"] + d["deck"]["draw_pile"]
            d["deck"]["hand"] = [
                c for c in cards if c["id"] in {"BASH", "BLUDGEON", "OFFERING"}
            ]
            d["deck"]["draw_pile"] = [c for c in cards if c["id"] == "DAZED"]
            d["deck"]["discard_pile"] = [c for c in cards if c["id"] == "ANGER"]

        f = Fight(
            ["THIEVING_HOPPER"],
            seed=s,
            deck=["BASH", "BLUDGEON", "OFFERING", "DAZED", "ANGER"],
            relics=["RUNIC_PYRAMID"],
            edit=edit,
        )
        f.fx.end_turn()
        for x in f.fx.w["encounter"][0].get("stolen_cards", []):
            stolen_from[x["id"]] = stolen_from.get(x["id"], 0) + 1
    # 战斗中生成的牌：打出愤怒，原牌与生成的复制品同在弃牌堆，按stable_idx区分
    gen: dict[str, int] = {}
    for s in range(1001, 1021):

        def edit2(d: dict[Any, Any]) -> None:
            cards = d["deck"]["hand"] + d["deck"]["draw_pile"]
            d["deck"]["hand"] = cards
            d["deck"]["draw_pile"] = []

        f = Fight(["THIEVING_HOPPER"], seed=s, deck=["ANGER"], edit=edit2)
        orig = f.fx.cards("hand")[0]["stable_idx"]
        f.fx.play("ANGER", target=0)
        f.fx.end_turn()
        left = {c["stable_idx"] for _, c in f.fx.all_cards()}
        if f.fx.w["encounter"][0].get("stolen_cards"):
            k = (
                "原牌"
                if orig not in left
                else ("生成复制品" if len(left) == 1 else "未知")
            )
            gen[k] = gen.get(k, 0) + 1
    ok = (
        set(stolen_from) == {"ANGER"}
        and sum(stolen_from.values()) == 20
        and gen == {"原牌": 20}
    )
    return verdict(
        ok,
        "偷窃草蜢首回合偷牌，玩家持金字塔（回合结束保留手牌）：手牌=痛击／重锤／祭品，抽牌堆=晕眩，弃牌堆=愤怒；"
        "另一组只带一张愤怒并打出，弃牌堆为原牌＋战斗中生成的复制品；种子1001—1020",
        {"被偷牌计数": stolen_from, "生成牌对照": gen},
        "偷牌候选范围与断言不符",
    )


@check(C, "THIEVING_HOPPER", "c2")
def hopper2() -> Result:
    deck = [
        "STRIKE_IRONCLAD",
        "ANGER",
        "OFFERING",
        "UPPERCUT",
        "BLUDGEON",
        "DEFEND_IRONCLAD",
        "IMPERVIOUS",
    ]
    rar = {c: rarity(c) for c in deck}
    got: dict[str, int] = {}
    for s in range(1001, 1031):

        def edit(d: dict[Any, Any]) -> None:
            cards = d["deck"]["hand"] + d["deck"]["draw_pile"]
            d["deck"]["hand"] = []
            d["deck"]["draw_pile"] = cards[:4]
            d["deck"]["discard_pile"] = cards[4:]

        f = Fight(["THIEVING_HOPPER"], seed=s, deck=deck, edit=edit)
        f.fx.end_turn()
        for x in f.fx.w["encounter"][0].get("stolen_cards", []):
            got[x["id"]] = got.get(x["id"], 0) + 1
    unc = {c for c, r in rar.items() if r == "Uncommon"}
    ok = set(got) <= unc and len(set(got)) >= 2
    return verdict(
        ok,
        "偷窃草蜢：抽牌／弃牌堆为基础、普通、罕见、稀有各若干（稀有度取自gamedb），无附魔；种子1001—1030",
        {"稀有度": rar, "被偷牌计数": got},
        "罕见优先抽选与断言不符",
    )


@check(C, "TOUGH_EGG")
def egg1() -> Result:
    vals = []
    for s in range(1001, 1031):
        f = Fight(["TOUGH_EGG"], seed=s)
        f.set_hp(0, 5)
        f.run(1)
        m = f.tags()[0]
        vals.append((m["kind"], m["hp"], m["max_hp"]))
    ok = (
        all(hp == mx and 19 <= mx <= 22 for _, hp, mx in vals)
        and len({v[2] for v in vals}) > 1
    )
    return verdict(
        ok,
        "结实的卵单独，开局把生命改为5后只结束回合让其孵化；种子1001—1030",
        {"孵化后(种类,生命,最大生命)": sorted(set(vals))},
        "孵化后生命不符",
    )


@check(C, "TRACKER_RUBY_RAIDER", "c1")
def tracker() -> Result:
    r = cycle(["TRACKER_RUBY_RAIDER"], ["TRACK"], ["HOUNDS"], turns=14)
    f = Fight(["TRACKER_RUBY_RAIDER"]).run(2)
    r.observed["首招后玩家脆弱"] = _ppow(f.rows[1]["w"], "FRAIL")
    if r.verdict == "pass" and r.observed["首招后玩家脆弱"] <= 0:
        return failed(r.fixture, r.observed, "开场未施加脆弱")
    return r


@check(C, "TUNNELER", "c2")
def tunneler2() -> Result:
    f = Fight(["TUNNELER"], deck=["STRIKE_IRONCLAD"] * 5)
    f.run(2)  # BELOW, 格挡32 + BURROWED
    m = f.tags()[0]
    f.set_hp(0, m["hp"], 1)  # 只剩1点格挡，打击击破
    f.fx.play("STRIKE_IRONCLAD", target=0)
    mv = f.tags()[0]["move_state"]
    f.snap()
    f.run(3)
    seq = f.moves(0)
    i = seq.index("DIZZY_MOVE") if "DIZZY_MOVE" in seq else -1
    ok = i >= 0 and seq[i + 1] == "BITE_MOVE"
    return verdict(
        ok,
        "地道虫钻地后把格挡改为1，用打击击破触发眩晕，之后只结束回合",
        {"击破后行动": mv, "序列": seq},
        "眩晕后未回到咬击",
    )


@check(C, "TWO_TAILED_RAT")
def rat1() -> Result:
    first_call, bad = {}, []
    third = set()
    for s in range(1001, 1041):
        seq = Fight(["TWO_TAILED_RAT"], seed=s).run(12).moves(0)
        idx = seq.index("CALL_FOR_BACKUP") if "CALL_FOR_BACKUP" in seq else None
        first_call[s] = idx
        if idx is not None and idx < 2:
            bad.append((s, seq))
        third.add(seq[2])
    ok = not bad and "CALL_FOR_BACKUP" in third and len(third) > 1
    return verdict(
        ok,
        "双尾鼠单独，12回合；种子1001—1040",
        {"首次召唤序号": first_call, "第三次行动集合": sorted(third), "不符": bad[:3]},
        "召唤等待与断言不符",
    )


@check(C, "TWO_TAILED_RAT", "2")
def rat2() -> Result:
    both, dead_ok = [], []
    for s in range(1001, 1041):
        f = Fight(["TWO_TAILED_RAT", "TWO_TAILED_RAT"], seed=s).run(10)
        for r in f.rows:
            if r["phase"] not in {"Victory", "Defeat"} and all(
                r["tags"][k]["move_state"] == "CALL_FOR_BACKUP"
                and not r["tags"][k]["is_dead"]
                for k in (0, 1)
            ):
                both.append(s)
    # 已死亡的召唤准备者不阻挡：在1号准备召唤时击杀它，0号此后仍可选召唤
    for s in range(1001, 1041):
        f = Fight(
            ["TWO_TAILED_RAT", "TWO_TAILED_RAT"], seed=s, deck=["STRIKE_IRONCLAD"] * 5
        )
        for _ in range(8):
            if (
                f.tags()[1]["move_state"] == "CALL_FOR_BACKUP"
                and f.tags()[0]["move_state"] != "CALL_FOR_BACKUP"
            ):
                f.kill(1)
                f.snap()
                f.run(6)
                dead_ok.append("CALL_FOR_BACKUP" in f.moves(0)[-6:])
                break
            f.run(1)
    ok = not both and dead_ok and any(dead_ok)
    return verdict(
        bool(ok),
        "两只双尾鼠同场，10回合；另在1号准备召唤时击杀它后观察0号；种子1001—1040",
        {"两只同时准备召唤的种子": both, "击杀准备者后0号再召唤": dead_ok},
        "召唤阻挡与断言不符",
    )


@check(C, "VINE_SHAMBLER", "2")
def vine2() -> Result:
    f = Fight(["VINE_SHAMBLER", "VINE_SHAMBLER"]).run(3)
    rows = [
        (
            r["tags"][0]["move_state"],
            r["tags"][1]["move_state"],
            _ppow(r["w"], "TANGLED"),
        )
        for r in f.rows
    ]
    i = next(i for i, x in enumerate(rows) if x[0] == x[1] == "GRASPING_VINES")
    ok = rows[i + 1][2] == 2 and rows[i][2] == 0
    return verdict(
        ok,
        "两只藤蔓蹒跚者同场且行动同步，同一敌方回合内先后施加缠结（缠结在玩家回合末移除，只能在同一敌方回合内构造已有层数）",
        {"行动/行动/缠结": rows},
        "第二次施加未在已有层数上加一",
    )


@check(C, "WATERFALL_GIANT")
def giant1() -> Result:
    f = Fight(["WATERFALL_GIANT"], deck=["STRIKE_IRONCLAD"] * 5)
    f.run(4)
    steam = _mpow(f.tags()[0], "STEAM_ERUPTION")
    f.kill(0)
    m = f.tags()[0]
    obs: dict[Any, Any] = {
        "击杀前蒸汽": steam,
        "击杀后": (
            m["hp"],
            m["is_dead"],
            m["move_state"],
            m["intents"],
            [(p["name"], p["amount"]) for p in m["powers"]],
        ),
    }
    f.snap()
    f.run(1)
    m2 = f.tags()[0]
    obs["下一回合"] = (
        m2["move_state"],
        m2["intents"],
        [(p["name"], p["amount"]) for p in m2["powers"]],
    )
    hp0 = f.fx.w["player"]["hp"]
    f.snap()
    f.run(1)
    obs["自爆伤害"] = hp0 - f.fx.w["player"]["hp"]
    ok = (
        obs["下一回合"][0] == "EXPLODE"
        and _mpow(m2, "STEAM_ERUPTION") == 0
        and any(i.get("amount") == steam for i in m2["intents"])
        and obs["自爆伤害"] == steam
    )
    return verdict(
        ok,
        "瀑布巨兽4回合后蒸汽喷发层数为正，用打击击杀进入自爆准备，再结束回合",
        obs,
        "自爆伤害锁定与断言不符",
    )


cannot(
    C, "WRIGGLER", "2", COOP, "断言区分多人时每位玩家各得一张感染，单人夹具无法检验。"
)


# ---------------- 部分实证 69 条：补完整 ----------------


@check(C, "AEONGLASS")
def aeon() -> Result:
    f = Fight(["AEONGLASS"]).run(12)
    rows = [
        (r["tags"][0]["move_state"], _mpow(r["tags"][0], "STRENGTH")) for r in f.rows
    ]
    gains = [
        rows[i + 1][1] - rows[i][1]
        for i in range(len(rows) - 1)
        if rows[i][0] == "INCREASING_INTENSITY_MOVE"
    ]
    ok = len(gains) >= 3 and all(
        gains[i + 1] - gains[i] == 1 for i in range(len(gains) - 1)
    )
    return verdict(
        ok,
        "永世沙漏单独，12回合",
        {"行动/力量": rows, "各次强化力量增量": gains},
        "强化增量不随次数递增",
    )


@check(C, "ASSASSIN_RUBY_RAIDER")
def assassin() -> Result:
    return cycle(["ASSASSIN_RUBY_RAIDER"], [], ["KILLSHOT"], turns=14)


@check(C, "AXE_RUBY_RAIDER")
def axe_raider() -> Result:
    return cycle(["AXE_RUBY_RAIDER"], [], ["SWING_1", "SWING_2", "BIG_SWING"], turns=14)


@check(C, "BOWLBUG_EGG")
def bowl_egg() -> Result:
    r = cycle(["BOWLBUG_EGG"], [], ["BITE"], turns=12)
    f = Fight(["BOWLBUG_EGG"]).run(2)
    r.observed["咬后格挡"] = f.rows[1]["tags"][0]["block"]
    return r


@check(C, "BOWLBUG_NECTAR")
def bowl_nectar() -> Result:
    return cycle(["BOWLBUG_NECTAR"], ["THRASH", "BUFF"], ["THRASH2"], turns=14)


@check(C, "BYGONE_EFFIGY")
def effigy() -> Result:
    return cycle(["BYGONE_EFFIGY"], ["INITIAL_SLEEP", "WAKE"], ["SLASHES"], turns=14)


@check(C, "BYRDPIP")
def byrdpip_m() -> Result:
    f = Fight(["BYRDPIP", "NIBBIT"]).run(10)
    seq = [
        (r["tags"][0]["move_state"], r["tags"][0]["intents"])
        for r in f.rows
        if r["phase"] not in {"Victory", "Defeat"}
    ]
    ok = len(seq) >= 8 and all(m == "NOTHING_MOVE" and not i for m, i in seq)
    return verdict(
        ok,
        "异鸟宝宝＋小啃兽同场，10回合",
        {"序列": seq[:4], "回合数": len(seq)},
        "出现非空行动",
    )


@check(C, "CALCIFIED_CULTIST")
def calc_cult() -> Result:
    return cycle(["CALCIFIED_CULTIST"], ["INCANTATION"], ["DARK_STRIKE"], turns=14)


@check(C, "CHOMPER")
def chomper1() -> Result:
    a = cycle(["CHOMPER"], [], ["CLAMP", "SCREECH"], turns=12)
    seqs = {}
    for s in SEEDS[:6]:
        f = Fight([], encounter="CHOMPERS_NORMAL", seed=s).run(10)
        seqs[s] = (f.moves(0), f.moves(1))
    b_ok = all(
        x == (["CLAMP", "SCREECH"] * 6)[: len(x)]
        and y == (["SCREECH", "CLAMP"] * 6)[: len(y)]
        and len(y) >= 8
        for x, y in seqs.values()
    )
    obs = {"默认单只": a.observed, "真实遭遇两只啃咬机(第二只出生指定尖啸开场)": seqs}
    return verdict(
        a.verdict == "pass" and b_ok,
        "单只啃咬机12回合；另用真实遭遇CHOMPERS_NORMAL，10回合",
        obs,
        "开场或交替与断言不符",
    )


@check(C, "CORPSE_SLUG")
def slug() -> Result:
    return debuff_skip(["CORPSE_SLUG"], "GOOP", "FRAIL", 2, turns=12)


@check(C, "CROSSBOW_RUBY_RAIDER")
def crossbow() -> Result:
    return cycle(["CROSSBOW_RUBY_RAIDER"], [], ["RELOAD", "FIRE"], turns=14)


@check(C, "CRUSHER")
def crusher() -> Result:
    f = Fight(["CRUSHER", "ROCKET"]).run(6)
    rows = [
        (r["tags"][0]["move_state"], _ppow(r["w"], "WEAK"), _ppow(r["w"], "FRAIL"))
        for r in f.rows
    ]
    i = [m for m, *_ in rows].index("BUG_STING")
    ok = rows[i + 1][1] > rows[i][1] and rows[i + 1][2] > rows[i][2]
    intents = f.rows[i]["tags"][0]["intents"]
    return verdict(
        ok,
        "碾碎爪＋火箭同场，只结束回合，比较双段虫刺执行前后玩家虚弱／脆弱",
        {"行动/虚弱/脆弱": rows, "虫刺意图": intents},
        "虫刺未同时施加两种减益",
    )


@check(C, "CUBEX_CONSTRUCT")
def cubex() -> Result:
    return cycle(
        ["CUBEX_CONSTRUCT"],
        ["CHARGE_UP"],
        ["REPEATER", "REPEATER_2", "EXPEL_BLAST"],
        turns=14,
    )


@check(C, "DAMP_CULTIST")
def damp() -> Result:
    return cycle(["DAMP_CULTIST"], ["INCANTATION"], ["DARK_STRIKE"], turns=14)


def _deci_cycle(name: str) -> Result:
    obs, bad = {}, {}
    for s in SEEDS[:6]:
        seq = Fight([name, "NIBBIT"], seed=s).run(12).moves(0)
        obs[s] = seq
        cyc = ["WRITHE", "CONSTRICT", "BULK"]
        k = cyc.index(seq[0]) if seq[0] in cyc else -1
        exp = [cyc[(k + i) % 3] for i in range(len(seq))]
        if k < 0 or seq != exp:
            bad[s] = seq
    return verdict(
        not bad,
        f"{name}＋小啃兽，12回合",
        {"序列": obs, "不符": bad},
        "普通行动不是固定循环",
    )


@check(C, "DECIMILLIPEDE_SEGMENT_BACK")
def deci_b1() -> Result:
    return _deci_cycle("DECIMILLIPEDE_SEGMENT_BACK")


@check(C, "DECIMILLIPEDE_SEGMENT_FRONT")
def deci_f1() -> Result:
    return _deci_cycle("DECIMILLIPEDE_SEGMENT_FRONT")


@check(C, "DECIMILLIPEDE_SEGMENT_MIDDLE")
def deci_m1() -> Result:
    return _deci_cycle("DECIMILLIPEDE_SEGMENT_MIDDLE")


@check(C, "DENSE_VEGETATION_WRIGGLER")
def dvw() -> Result:
    return first_move(
        ["DENSE_VEGETATION_WRIGGLER"] * 4,
        {0: "NASTY_BITE", 1: "WRIGGLE", 2: "NASTY_BITE", 3: "WRIGGLE"},
    )


@check(C, "ENTOMANCER")
def entomancer1() -> Result:
    f = Fight(["ENTOMANCER"]).run(16)
    rows = [
        (
            r["tags"][0]["move_state"],
            _mpow(r["tags"][0], "PERSONAL_HIVE"),
            _mpow(r["tags"][0], "STRENGTH"),
        )
        for r in f.rows
    ]
    steps = [
        (rows[i][1], rows[i + 1][1] - rows[i][1], rows[i + 1][2] - rows[i][2])
        for i in range(len(rows) - 1)
        if rows[i][0] == "PHEROMONE_SPIT"
    ]

    def strip(d: dict[Any, Any]) -> None:
        d["encounter"][0]["powers"] = [
            p for p in d["encounter"][0]["powers"] if p["name"] != "PERSONAL_HIVE"
        ]

    g = Fight(["ENTOMANCER"], edit=strip).run(4)
    rows0 = [
        (
            r["tags"][0]["move_state"],
            _mpow(r["tags"][0], "PERSONAL_HIVE"),
            _mpow(r["tags"][0], "STRENGTH"),
        )
        for r in g.rows
    ]
    steps += [
        (rows0[i][1], rows0[i + 1][1] - rows0[i][1], rows0[i + 1][2] - rows0[i][2])
        for i in range(len(rows0) - 1)
        if rows0[i][0] == "PHEROMONE_SPIT"
    ]
    ok = all(
        (dh, ds) == ((1, 1) if h in (1, 2) else (0, 2)) for h, dh, ds in steps
    ) and {h for h, *_ in steps} >= {0, 1, 2, 3}
    return verdict(
        ok,
        "蜂群术士单独，16回合，记录每次强化前蜂房层数与蜂房／力量增量；另开局移除其人体蜂房以观察0层分支",
        {"(强化前蜂房,蜂房增量,力量增量)": steps},
        "强化分支与断言不符",
    )


@check(C, "FAKE_MERCHANT_MONSTER")
def merchant1() -> Result:
    return first_move(["FAKE_MERCHANT_MONSTER"], "SWIPE", seeds=range(1001, 1031))


@check(C, "FLAIL_KNIGHT")
def flail() -> Result:
    firsts = {
        s: Fight(["FLAIL_KNIGHT"], seed=s).run(8).moves(0) for s in range(1001, 1031)
    }
    later = {m for q in firsts.values() for m in q[1:]}
    ok = all(q[0] == "RAM" for q in firsts.values()) and later >= {"WAR_CHANT", "FLAIL"}
    return verdict(
        ok,
        "连枷骑士单独，8回合；种子1001—1030",
        {"后续行动集合": sorted(later)},
        "开场不是冲撞",
    )


@check(C, "GLOBE_HEAD")
def globe1() -> Result:
    return cycle(
        ["GLOBE_HEAD"],
        [],
        ["SHOCKING_SLAP", "THUNDER_STRIKE", "GALVANIC_BURST"],
        turns=12,
    )


@check(C, "GLOBE_HEAD", "2")
def globe2() -> Result:
    return debuff_skip(
        ["GLOBE_HEAD"], "SHOCKING_SLAP", "FRAIL", 2, seeds=SEEDS[:4], turns=8
    )


@check(C, "GREMLIN_MERC")
def merc1() -> Result:
    return cycle(["GREMLIN_MERC"], [], ["GIMME", "DOUBLE_SMASH", "HEHE"], turns=12)


@check(C, "GUARDBOT")
def guardbot() -> Result:
    obs = {}
    f = Fight(["FABRICATOR", "GUARDBOT", "STABBOT"])
    f.run(1)
    obs["组装师在场"] = {k: (m["kind"], m["block"]) for k, m in f.tags().items()}
    g = Fight(["GUARDBOT", "STABBOT"])
    g.run(1)
    obs["无组装师"] = {k: (m["kind"], m["block"]) for k, m in g.tags().items()}
    fab = [b for k, b in obs["组装师在场"].values() if k == "Fabricator"]
    others = [b for k, b in obs["组装师在场"].values() if k != "Fabricator"] + [
        b for _, b in obs["无组装师"].values()
    ]
    ok = fab == [15] and all(b == 0 for b in others)
    return verdict(
        ok,
        "守护机器人与组装师／刺击机器人同场或无组装师，执行一次防御",
        obs,
        "防御目标与断言不符",
    )


@check(C, "HAUNTED_SHIP")
def ship1() -> Result:
    r = cycle(["HAUNTED_SHIP"], ["HAUNT_MOVE"], ["SWIPE_MOVE", "STOMP_MOVE"], turns=14)
    return r


@check(C, "HAUNTED_SHIP", "2")
def ship2() -> Result:
    return (
        debuff_skip(["HAUNTED_SHIP"], "HAUNT_MOVE", "WEAK", 3, seeds=SEEDS[:4], turns=3)
        if False
        else _ship2()
    )


def _ship2() -> Result:
    # 幽灵船只在开场施加虚弱：新施加看第0回合；已有层数用注入（已正常递减）验证不刷新
    fresh = Fight(["HAUNTED_SHIP"]).run(2)
    new = (
        _ppow(fresh.rows[0]["w"], "WEAK"),
        _ppow(fresh.rows[1]["w"], "WEAK"),
        _ppow(fresh.rows[2]["w"], "WEAK"),
    )
    g = Fight(["HAUNTED_SHIP"], player_powers={"WEAK": 5}).run(2)
    old = (_ppow(g.rows[0]["w"], "WEAK"), _ppow(g.rows[1]["w"], "WEAK"))
    applied = 3
    ok = new[1] == applied and new[2] == applied - 1 and old[1] == old[0] + applied - 1
    return verdict(
        ok,
        "幽灵船开场施加3层虚弱：玩家原无虚弱 vs 开局注入5层（注入层无免扣标记）",
        {"新施加(前,下回合,再下回合)": new, "已有(前,下回合)": old},
        "虚弱免扣与断言不符",
        "注入的旧虚弱视为已过首次免扣时点。",
    )


@check(C, "HUNTER_KILLER")
def hunter1() -> Result:
    seqs = {
        s: Fight(["HUNTER_KILLER"], seed=s).run(14).moves(0) for s in range(1001, 1021)
    }
    ok = all(
        q[0] == "TENDERIZING_GOOP_MOVE" and "TENDERIZING_GOOP_MOVE" not in q[1:]
        for q in seqs.values()
    )
    return verdict(
        ok, "猎人杀手单独，14回合；种子1001—1020", {"示例": seqs[1001]}, "柔嫩重复出现"
    )


@check(C, "INKLET", "2")
def inklet2() -> Result:
    bad, n = [], 0
    for s in range(1001, 1021):
        seq = Fight(["INKLET"], seed=s).run(14).moves(0)
        for a, b in itertools.pairwise(seq):
            if a in {"WHIRLWIND", "PIERCING_GAZE"}:
                n += 1
                if b != "JAB":
                    bad.append((s, seq))
    return verdict(
        n > 0 and not bad,
        "墨宝单独，14回合；种子1001—1020",
        {"样本": n, "不符": bad[:3]},
        "特殊攻击后不是轻刺",
    )


@check(C, "KIN_FOLLOWER", "2")
def kin2() -> Result:
    return cycle(
        ["KIN_FOLLOWER"], [], ["QUICK_SLASH", "BOOMERANG", "POWER_DANCE"], turns=12
    )


@check(C, "KIN_PRIEST")
def kinp1() -> Result:
    return cycle(
        ["KIN_PRIEST"],
        [],
        ["ORB_OF_FRAILTY_MOVE", "ORB_OF_WEAKNESS_MOVE", "BEAM_MOVE", "RITUAL_MOVE"],
        turns=12,
    )


@check(C, "KIN_PRIEST", "2")
def kinp2() -> Result:
    a = debuff_skip(
        ["KIN_PRIEST"], "ORB_OF_FRAILTY_MOVE", "FRAIL", 1, seeds=SEEDS[:3], turns=6
    )
    b = debuff_skip(
        ["KIN_PRIEST"], "ORB_OF_WEAKNESS_MOVE", "WEAK", 1, seeds=SEEDS[:3], turns=6
    )
    # 同一敌方回合两只神官先后施加：第一次新建（带免扣），第二次叠加不应取消免扣
    f = Fight(["KIN_PRIEST", "KIN_PRIEST"]).run(2)
    pair = [
        (r["tags"][0]["move_state"], r["tags"][1]["move_state"], _ppow(r["w"], "FRAIL"))
        for r in f.rows
    ]
    c_ok = pair[0][0] == pair[0][1] == "ORB_OF_FRAILTY_MOVE" and pair[1][2] == 2
    return verdict(
        a.verdict == b.verdict == "pass" and c_ok,
        "同族神官单独（新施加/注入已有层）；另两只神官同一敌方回合先后施加脆弱",
        {"脆弱": a.observed, "虚弱": b.observed, "两只同回合(行动,行动,脆弱)": pair},
        f"脆弱:{a.note} 虚弱:{b.note} 同回合叠加={c_ok}",
    )


@check(C, "LEAF_SLIME_M")
def leafm() -> Result:
    return cycle(["LEAF_SLIME_M"], [], ["STICKY_SHOT", "CLUMP_SHOT"], turns=12)


@check(C, "LIVING_SHIELD", "2")
def shield2() -> Result:
    f = Fight(["LIVING_SHIELD", "NIBBIT"], deck=["STRIKE_IRONCLAD"] * 5)
    f.kill(1)
    f.snap()
    f.run(3)
    pre = f.moves(0)
    # 重新出现存活盟友：把已死小啃兽改回存活
    idx = f.index_of(1)

    def edit(d: dict[Any, Any]) -> None:
        d["encounter"][idx]["hp"] = 20
        d["encounter"][idx]["is_dead"] = False

    try:
        f.rebuild(edit)
    except FixtureError as exc:
        raise FixtureError(f"无法让盟友重新存活：{exc}") from exc
    alive_again = len(f.alive())
    f.snap()
    f.run(4)
    post = f.moves(0)[len(pre) + 1 :]
    ok = "SMASH" in pre and alive_again == 2 and all(m == "SMASH" for m in post)
    return verdict(
        ok,
        "活体盾＋小啃兽，击杀小啃兽使其独自存活；之后改写小啃兽重新存活",
        {"独存后": pre, "盟友复活后存活数": alive_again, "之后": post},
        "强化攻击阶段未保持",
    )


@check(C, "LOUSE_PROGENITOR")
def louse() -> Result:
    return cycle(
        ["LOUSE_PROGENITOR"],
        [],
        ["WEB_CANNON_MOVE", "CURL_AND_GROW_MOVE", "POUNCE_MOVE"],
        turns=12,
    )


@check(C, "MAGI_KNIGHT")
def magi() -> Result:
    return cycle(
        ["MAGI_KNIGHT"],
        ["FIRST_POWER_SHIELD", "DAMPEN"],
        ["RAM", "PREP", "BOMB"],
        turns=14,
    )


@check(C, "MECHA_KNIGHT")
def mecha() -> Result:
    return cycle(
        ["MECHA_KNIGHT"],
        ["CHARGE"],
        ["FLAMETHROWER", "WINDUP", "HEAVY_CLEAVE"],
        turns=14,
    )


@check(C, "MYSTERIOUS_KNIGHT")
def myst() -> Result:
    return first_move(["MYSTERIOUS_KNIGHT"], "RAM", seeds=range(1001, 1031))


@check(C, "MYTE")
def myte() -> Result:
    r = first_move(
        ["MYTE", "MYTE", "MYTE"], {0: "TOXIC_MOVE", 1: "SUCK_MOVE", 2: "SUCK_MOVE"}
    )
    f = Fight(["MYTE", "MYTE"]).run(1)
    m0, m1 = f.rows[0]["tags"][1], f.rows[1]["tags"][1]
    r.observed["第二槽首招意图/力量增量"] = (
        m0["intents"],
        _mpow(m1, "STRENGTH") - _mpow(m0, "STRENGTH"),
    )
    toxic = Fight(["MYTE"]).run(1).rows[1]["w"]["deck"]
    r.observed["第一槽首招后牌堆中毒素数"] = sum(
        1
        for p in ("hand", "draw_pile", "discard_pile")
        for c in toxic[p]
        if c["id"] == "TOXIC"
    )
    if r.verdict == "pass" and not (
        m0["intents"][0]["kind"] == "Attack"
        and r.observed["第二槽首招意图/力量增量"][1] > 0
        and r.observed["第一槽首招后牌堆中毒素数"] > 0
    ):
        return failed(r.fixture, r.observed, "首招效果与断言描述不符")
    return r


@check(C, "NIBBIT")
def nibbit() -> Result:
    a = first_move(["NIBBIT"], "BUTT")
    b = first_move(["NIBBIT", "NIBBIT", "NIBBIT"], {0: "SLICE", 1: "HISS", 2: "HISS"})
    obs = {"单独": a.observed, "三只": b.observed}
    return verdict(
        a.verdict == b.verdict == "pass",
        "小啃兽单独 vs 三只同场，读取首招",
        obs,
        f"{a.note} {b.note}",
    )


@check(C, "PAELS_LEGION")
def legion_m() -> Result:
    f = Fight(["PAELS_LEGION", "NIBBIT"]).run(10)
    seq = [
        (r["tags"][0]["move_state"], r["tags"][0]["intents"])
        for r in f.rows
        if r["phase"] not in {"Victory", "Defeat"}
    ]
    ok = len(seq) >= 8 and all(m == "NOTHING_MOVE" and not i for m, i in seq)
    return verdict(
        ok,
        "佩尔的士兵＋小啃兽同场，10回合",
        {"序列": seq[:3], "回合数": len(seq)},
        "出现非空行动",
    )


@check(C, "PHANTASMAL_GARDENER")
def gardener() -> Result:
    return cycle(
        ["PHANTASMAL_GARDENER"], [], ["FLAIL", "ENLARGE", "BITE", "LASH"], turns=12
    )


@check(C, "SEWER_CLAM")
def clam() -> Result:
    return cycle(["SEWER_CLAM"], [], ["JET", "PRESSURIZE"], turns=12)


@check(C, "SHRINKER_BEETLE")
def shrinker1() -> Result:
    return cycle(["SHRINKER_BEETLE"], ["SHRINK"], ["CHOMP", "STOMP"], turns=13)


@check(C, "SKULKING_COLONY")
def colony() -> Result:
    return cycle(
        ["SKULKING_COLONY"],
        [],
        ["ZOOM_MOVE", "ZOOM_MOVE_2", "INERTIA_MOVE", "PIERCING_STABS_MOVE"],
        turns=12,
    )


@check(C, "SLIMED_BERSERKER")
def berserker1() -> Result:
    return cycle(
        ["SLIMED_BERSERKER"],
        [],
        [
            "VOMIT_ICHOR_MOVE",
            "FURIOUS_PUMMELING_MOVE",
            "LEECHING_HUG_MOVE",
            "SMOTHER_MOVE",
        ],
        turns=12,
    )


@check(C, "SLIMED_BERSERKER", "2")
def berserker2() -> Result:
    return debuff_skip(
        ["SLIMED_BERSERKER"], "LEECHING_HUG_MOVE", "WEAK", 3, seeds=SEEDS[:3], turns=8
    )


@check(C, "SLITHERING_STRANGLER")
def strangler() -> Result:
    bad = []
    for s in range(1001, 1021):
        seq = Fight(["SLITHERING_STRANGLER"], seed=s).run(14).moves(0)
        if seq[0] != "CONSTRICT" or any(
            (a == "CONSTRICT") == (b == "CONSTRICT") for a, b in itertools.pairwise(seq)
        ):
            bad.append((s, seq))
    return verdict(
        not bad,
        "蛇行扼杀者单独，14回合；种子1001—1020",
        {"不符": bad[:3]},
        "紧缠与攻击未交替",
    )


@check(C, "SNEAKY_GREMLIN")
def sneaky() -> Result:
    return cycle(["SNEAKY_GREMLIN", "NIBBIT"], ["SPAWNED"], ["TACKLE"], turns=12)


@check(C, "SOUL_NEXUS")
def nexus1() -> Result:
    firsts = {
        s: Fight(["SOUL_NEXUS"], seed=s).run(10).moves(0) for s in range(1001, 1031)
    }
    pairs = {tuple(q[1:4]) for q in firsts.values()}
    ok = all(q[0] == "SOUL_BURN_MOVE" for q in firsts.values()) and len(pairs) > 1
    intents = Fight(["SOUL_NEXUS"]).rows[0]["tags"][0]["intents"]
    return verdict(
        ok and len(intents) == 1,
        "灵魂枢纽单独，10回合；种子1001—1030",
        {"首招意图": intents, "后续不同组合数": len(pairs)},
        "开场或后续随机与断言不符",
    )


@check(C, "SPECTRAL_KNIGHT")
def spectral() -> Result:
    seqs = {
        s: Fight(["SPECTRAL_KNIGHT"], seed=s).run(4).moves(0) for s in range(1001, 1031)
    }
    ok = all(q[:2] == ["HEX", "SOUL_SLASH"] for q in seqs.values())
    return verdict(
        ok,
        "幽灵骑士单独；种子1001—1030",
        {
            "示例": seqs[1001],
            "前两招集合": sorted({tuple(q[:2]) for q in seqs.values()}),
        },
        "开局顺序与断言不符",
    )


@check(C, "SPINY_TOAD", "2")
def toad2() -> Result:
    obs = {}
    for thorns in (None, 8, 3):
        kw = {}
        if thorns is not None:

            def edit(d: dict[Any, Any], t: int = thorns) -> None:
                d["encounter"][0]["powers"].append({"name": "THORNS", "amount": t})

            kw["edit"] = edit
        f = Fight(["SPINY_TOAD"], **kw).run(3)
        obs[f"注入荆棘{thorns}"] = [
            (r["tags"][0]["move_state"], _mpow(r["tags"][0], "THORNS")) for r in f.rows
        ]

    def delta(rows: list[Any]) -> tuple[int, int] | None:
        for i, (m, t) in enumerate(rows):
            if m == "EXPLOSION":
                return t, rows[i + 1][1]
        return None

    d = {k: delta(v) for k, v in obs.items()}
    ok = all(x is not None and x[1] == max(0, x[0] - 5) for x in d.values()) and any(
        x and x[0] > 5 for x in d.values()
    )
    return verdict(
        bool(ok),
        "棘刺蟾蜍：自然／预置额外荆棘，比较爆炸前后荆棘",
        {"行动/荆棘": obs, "爆炸前后": d},
        "荆棘扣除不是5层",
    )


@check(C, "TERROR_EEL")
def eel1() -> Result:
    return cycle(["TERROR_EEL"], [], ["CRASH_MOVE", "ThrashMove"], turns=12)


@check(C, "THE_ADVERSARY_MK_ONE")
def mk1() -> Result:
    return cycle(["THE_ADVERSARY_MK_ONE"], [], ["SMASH", "BEAM", "BARRAGE"], turns=12)


@check(C, "THE_ADVERSARY_MK_THREE")
def mk3() -> Result:
    r = cycle(
        ["THE_ADVERSARY_MK_THREE"], [], ["CRASH", "FLAME_BEAM", "BARRAGE"], turns=12
    )
    m = Fight(["THE_ADVERSARY_MK_THREE"]).run(2)
    r.observed["前两招意图"] = [x["tags"][0]["intents"] for x in m.rows[:2]]
    amounts = [x["tags"][0]["intents"][0].get("amount") for x in m.rows[:2]]
    if r.verdict == "pass" and amounts != [15, 18]:
        return failed(r.fixture, r.observed, f"基础伤害不是15/18：{amounts}")
    return r


@check(C, "THE_ADVERSARY_MK_TWO")
def mk2() -> Result:
    r = cycle(["THE_ADVERSARY_MK_TWO"], [], ["BASH", "FLAME_BEAM", "BARRAGE"], turns=12)
    m = Fight(["THE_ADVERSARY_MK_TWO"]).run(2)
    amounts = [x["tags"][0]["intents"][0].get("amount") for x in m.rows[:2]]
    r.observed["前两招基础伤害"] = amounts
    if r.verdict == "pass" and amounts != [13, 16]:
        return failed(r.fixture, r.observed, f"基础伤害不是13/16：{amounts}")
    return r


@check(C, "THE_FORGOTTEN")
def forgotten1() -> Result:
    f = Fight(["THE_FORGOTTEN"]).run(4)
    rows = [
        (
            r["tags"][0]["move_state"],
            _mpow(r["tags"][0], "DEXTERITY"),
            [i.get("amount") for i in r["tags"][0]["intents"] if i["kind"] == "Attack"],
        )
        for r in f.rows
    ]
    # MIASMA 后的下一招 DREAD 伤害 = 自身敏捷 + 13
    pairs = [
        (rows[i + 1][1], rows[i + 1][2])
        for i in range(len(rows) - 1)
        if rows[i][0] == "MIASMA"
    ]
    ok = (
        pairs
        and all(dmg == [13 + dex] for dex, dmg in pairs)
        and all(dex > 0 for dex, _ in pairs)
    )
    return verdict(
        bool(ok),
        "遗忘之物单独，A0，4回合",
        {"行动/自身敏捷/攻击意图": rows},
        "攻击值不等于敏捷+基础值",
    )


@check(C, "TOADPOLE", "c1")
def toadpole1() -> Result:
    return first_move(
        ["TOADPOLE", "TOADPOLE", "TOADPOLE"],
        {0: "SPIKEN_MOVE", 1: "WHIRL_MOVE", 2: "WHIRL_MOVE"},
    )


@check(C, "TOADPOLE", "c2")
def toadpole2() -> Result:
    obs = {}
    for extra in (0, 5):
        kw = {}
        if extra:

            def edit(d: dict[Any, Any], t: int = extra) -> None:
                d["encounter"][0]["powers"].append({"name": "THORNS", "amount": t})

            kw["edit"] = edit
        f = Fight(["TOADPOLE"], **kw).run(4)
        obs[f"预置{extra}"] = [
            (r["tags"][0]["move_state"], _mpow(r["tags"][0], "THORNS")) for r in f.rows
        ]
    ds = []
    for rows in obs.values():
        for i, (m, t) in enumerate(rows[:-1]):
            if m == "SPIKE_SPIT_MOVE":
                ds.append((t, rows[i + 1][1]))
    ok = ds and all(b == max(0, a - 2) for a, b in ds) and any(a > 2 for a, _ in ds)
    return verdict(
        bool(ok),
        "蟾蜍蝌蚪：自然／预置5层荆棘，比较三连击前后荆棘",
        {"行动/荆棘": obs, "三连击前后": ds},
        "荆棘扣除不是2层",
    )


@check(C, "TORCH_HEAD_AMALGAM")
def torch() -> Result:
    f = Fight(["TORCH_HEAD_AMALGAM"]).run(10)
    rows = [
        (
            r["tags"][0]["move_state"],
            [
                (i.get("amount"), i.get("times"))
                for i in r["tags"][0]["intents"]
                if i["kind"] == "Attack"
            ],
        )
        for r in f.rows
    ]
    seq = [m for m, _ in rows]
    exp = ["STRONG_TACKLE", "TACKLE_2", "BEAM"] + ["TACKLE_3", "TACKLE_4", "BEAM"] * 3
    amounts = [a for _, a in rows]
    exp_a = [[(26, None)], [(18, None)], [(8, 3)]] + [
        [(14, None)],
        [(14, None)],
        [(8, 3)],
    ] * 3
    ok = seq == exp[: len(seq)] and amounts == exp_a[: len(amounts)]
    return verdict(
        ok, "火炬头聚合体单独，A0，10回合", {"行动/攻击": rows}, "行动或数值与断言不符"
    )


@check(C, "TOUGH_EGG", "2")
def egg2() -> Result:
    return cycle(["TOUGH_EGG"], ["HATCH_MOVE"], ["NIBBLE_MOVE"], turns=12)


@check(C, "TUNNELER", "c1")
def tunneler1() -> Result:
    return cycle(["TUNNELER"], ["BITE_MOVE", "BURROW_MOVE"], ["BELOW_MOVE_1"], turns=12)


@check(C, "TURRET_OPERATOR", "c1")
def turret() -> Result:
    return cycle(
        ["TURRET_OPERATOR"],
        [],
        ["UNLOAD_MOVE_1", "UNLOAD_MOVE_2", "RELOAD_MOVE"],
        turns=12,
    )


@check(C, "TWIG_SLIME_S")
def twig() -> Result:
    return cycle(["TWIG_SLIME_S"], [], ["BUTT"], turns=14)


@check(C, "VANTOM")
def vantom1() -> Result:
    return cycle(
        ["VANTOM"], [], ["INK_BLOT", "INKY_LANCE", "DISMEMBER", "PREPARE"], turns=12
    )


cannot(C, "VANTOM", "2", COOP, "断言区分多人时每位玩家各得三张伤口，单人夹具无法检验。")


@check(C, "VINE_SHAMBLER")
def vine1() -> Result:
    return cycle(["VINE_SHAMBLER"], [], ["SWIPE", "GRASPING_VINES", "CHOMP"], turns=12)


@check(C, "WATERFALL_GIANT", "2")
def giant2() -> Result:
    f = Fight(["WATERFALL_GIANT"]).run(16)
    guns = [
        r["tags"][0]["intents"][0].get("amount")
        for r in f.rows
        if r["phase"] not in {"Victory", "Defeat"}
        and r["tags"][0]["move_state"] == "PRESSURE_GUN"
    ]
    ok = len(guns) >= 2 and all(b - a == 5 for a, b in itertools.pairwise(guns))
    return verdict(
        ok,
        "瀑布巨兽单独，16回合，读取每次水枪意图伤害",
        {"水枪伤害": guns},
        "水枪伤害增长不符",
    )


@check(C, "WRIGGLER")
def wriggler1() -> Result:
    return cycle(
        ["WRIGGLER", "NIBBIT"], ["SPAWNED_MOVE"], ["NASTY_BITE", "WRIGGLE"], turns=12
    )


_unused: Callable[..., Any] = HIDDEN.__str__
