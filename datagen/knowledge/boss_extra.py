"""首领专题第二轮：用户补充的关键机制的原生对局实验，以及手工精选题所需的具体局面（答案全部读引擎）。

结果并入 ``observations.json`` 中各遭遇的 ``extra`` 键。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from datagen.knowledge.boss_cases import BIG, kill
from datagen.knowledge.boss_observe import ProbeError, Run

Record = dict[str, Any]
ENERGY = ["ECTOPLASM", "SOZU"]  # 不用贤者之石：它会给敌人＋1力量


def _enemy_hits(d: Record) -> list[int]:
    return [
        h["dmg"] for h in d["hits_on_player"] if str(h["dealer"]).startswith("enemy:")
    ]


# ---------------------------------------------------------------- 乐加维林族母


def extra_lagavulin(asc: int) -> Record:
    out: Record = {}
    # 扭曲漏斗开局上毒
    tl = []
    r = Run(
        "LAGAVULIN_MATRIARCH_BOSS",
        asc=asc,
        seed=1001,
        character="Silent",
        deck=["DEFEND_SILENT"] * 10,
        relics=["TWISTED_FUNNEL"],
    )
    out["funnel_start"] = r.mon(0)["powers"]
    for t in range(1, 4):
        m0 = r.mon(0)
        d = r.end_turn()
        m = d["mons"][0]
        tl.append(
            {
                "round": t,
                "hp": m["hp"],
                "powers_before": m0["powers"],
                "powers_after": r.mon(0)["powers"],
                "next": m["next"],
                "hits": _enemy_hits(d),
            }
        )
    out["funnel"] = tl
    # 不带漏斗：只结束回合
    r = Run(
        "LAGAVULIN_MATRIARCH_BOSS",
        asc=asc,
        seed=1001,
        character="Silent",
        deck=["DEFEND_SILENT"] * 10,
    )
    out["plain"] = [
        {"round": t, "hits": _enemy_hits(r.end_turn()), "next": r.mon(0)["move"]}
        for t in range(1, 6)
    ]
    # 第1／2回合打出致命毒药
    pois = {}
    for when in (1, 2, 3):
        r = Run(
            "LAGAVULIN_MATRIARCH_BOSS",
            asc=asc,
            seed=1001,
            character="Silent",
            deck=["DEADLY_POISON"] * 10,
        )
        for _ in range(when - 1):
            r.end_turn()
        r.play("DEADLY_POISON", target=0)
        p = r.mon(0)["powers"]
        rows = []
        for _ in range(3):
            d = r.end_turn()
            rows.append(
                {
                    "hits": _enemy_hits(d),
                    "next": r.mon(0)["move"],
                    "hp": r.mon(0)["hp"],
                    "powers": r.mon(0)["powers"],
                }
            )
        pois[str(when)] = {"powers_after_play": p, "rows": rows}
    out["poison_card"] = pois
    # 灵魂汲取之后各牌的实际数值（每种牌单独一副牌，原生对局推进到第k次汲取之后）
    cards = [
        "STRIKE_IRONCLAD",
        "STRIKE_IRONCLAD+",
        "TWIN_STRIKE",
        "BLUDGEON+",
        "DEFEND_IRONCLAD",
        "DEFEND_IRONCLAD+",
        "SHRUG_IT_OFF",
    ]
    calc: dict[str, list[Record]] = {}
    for card in cards:
        r = Run("LAGAVULIN_MATRIARCH_BOSS", asc=asc, seed=1003, deck=[card] * 10)
        rows = []
        k = 0
        for _ in range(16):
            d = r.end_turn()
            if d["mons"][0]["performed"] != "SOUL_SIPHON":
                continue
            k += 1
            p = r.s["player"]["powers"]
            c = r.clone()
            base = card.rstrip("+")
            if not c.can_play(base):
                continue
            tele = c.telegraph()[0]
            dd = c.play(base, target=0)
            rows.append(
                {
                    "k": k,
                    "str": p.get("STRENGTH", 0),
                    "dex": p.get("DEXTERITY", 0),
                    "dmg": [h["dmg"] for h in dd["hits_on_enemies"]],
                    "block": dd["player_block"][1] - dd["player_block"][0],
                    "next_intent": tele,
                }
            )
            if k >= 3:
                break
        calc[card] = rows
    out["siphon_calc"] = calc
    return out


# ---------------------------------------------------------------- 无厌沙虫：中毒与沙坑的结算先后


def extra_insatiable(asc: int) -> Record:
    out: Record = {"cases": []}

    def go(first_poison: int, finish_at: int, seed: int) -> Record | None:
        r = Run(
            "THE_INSATIABLE_BOSS",
            asc=asc,
            seed=seed,
            character="Silent",
            deck=["DEADLY_POISON+"] * 6 + ["BLUDGEON+"] * 4,
            relics=ENERGY,
        )
        crit = None
        order_hist = []
        for t in range(1, 40):
            if r.over:
                break
            m = r.mon(0)
            s = m["powers"].get("SANDPIT")
            if t < finish_at:
                if t >= first_poison:
                    while r.can_play("DEADLY_POISON"):
                        r.play("DEADLY_POISON", target=0)
                if s is not None:
                    while (
                        r.can_play("FRANTIC_ESCAPE")
                        and r.mon(0)["powers"].get("SANDPIT", 0) < 4
                    ):
                        r.play("FRANTIC_ESCAPE")
            elif s == 1:
                p = m["powers"].get("POISON", 0)
                while r.mon(0)["hp"] > p and r.can_play("BLUDGEON"):
                    r.play("BLUDGEON", target=0)
                m = r.mon(0)
                crit = {
                    "round": t,
                    "sandpit": s,
                    "poison": m["powers"].get("POISON", 0),
                    "hp": m["hp"],
                }
            order_hist.append(list(r.mon(0)["powers"]))
            r.end_turn()
            if crit:
                crit["phase"] = r.phase
                crit["first_poison_round"] = first_poison
                return crit
        return None

    for fp in (1, 2, 3):
        for fa in range(4, 12):
            for seed in (1001, 1002, 1003):
                c = go(fp, fa, seed)
                if c and 0 < c["hp"] <= c["poison"]:
                    out["cases"].append({**c, "seed": seed, "finish_at": fa})
    return out


# ---------------------------------------------------------------- 实验体：击杀后不可选中


def extra_test_subject(asc: int) -> Record:
    out: Record = {}
    deck = ["BLUDGEON+"] * 4 + [
        "STRIKE_IRONCLAD",
        "THUNDERCLAP",
        "INFLAME",
        "INFLAME",
        "ANGER",
        "SHRUG_IT_OFF",
    ]
    for seed in range(1001, 1400):
        hp0 = 0
        r = Run(
            "TEST_SUBJECT_BOSS",
            asc=asc,
            seed=seed,
            deck=deck,
            potions=["FIRE_POTION", "BLOCK_POTION"],
            relics=ENERGY,
        )
        for _ in range(8):
            hp0 = r.mon(0)["hp"]
            while r.can_play("BLUDGEON") and not r.mon(0)["dead"]:
                hp0 = r.mon(0)["hp"]
                r.play("BLUDGEON", target=0)
            if r.mon(0)["dead"]:
                break
            r.end_turn()
        if not r.mon(0)["dead"]:
            continue
        hand = r.hand()
        if not {"STRIKE_IRONCLAD", "INFLAME", "THUNDERCLAP", "SHRUG_IT_OFF"} <= set(
            hand
        ):
            continue
        res: dict[str, Any] = {}
        for c in (
            "STRIKE_IRONCLAD",
            "THUNDERCLAP",
            "DEFEND_IRONCLAD",
            "INFLAME",
            "ANGER",
            "SHRUG_IT_OFF",
            "BLUDGEON",
        ):
            if c not in hand:
                continue
            cl = r.clone()
            if cl.can_play(c):
                d = cl.play(c, target=0)
                res[c] = {
                    "playable": True,
                    "enemy_hits": len(d["hits_on_enemies"]),
                    "block": d["player_block"][1] - d["player_block"][0],
                    "powers": d["player_powers"],
                }
            else:
                res[c] = {"playable": False}
        pots = [
            a for a in r.cs.legal_actions() if a["action"] in ("potion", "drink_potion")
        ]
        d = r.end_turn()
        m = r.mon(0)
        d2 = r.end_turn()
        out = {
            "hp_before_kill": hp0,
            "kill_dmg": 42,
            "hand": hand,
            "cards": res,
            "potion_slots_legal": sorted({p["slot"] for p in pots}),
            "revive": {
                "hp": m["hp"],
                "max_hp": m["max_hp"],
                "hits_on_player": len(d["hits_on_player"]),
                "next": m["move"],
            },
            "next_turn": {"did": d2["mons"][0]["performed"], "hits": _enemy_hits(d2)},
            "seed": seed,
        }
        break
    return out


# ---------------------------------------------------------------- 感染棱柱：打 k 张技能后的伤害


def extra_prism(asc: int) -> Record:
    out: list[Record] = []
    for move in ("JAB", "WHIRLWIND", "JAB_AFTER_PULSATE"):
        for k in (0, 1, 2, 3):
            r = Run(
                "INFESTED_PRISMS_ELITE",
                asc=asc,
                seed=1001,
                deck=["DEFEND_IRONCLAD"] * 12,
                relics=ENERGY if k == 3 else [],
            )
            want = "JAB" if move.startswith("JAB") else move
            skip = 4 if move == "JAB_AFTER_PULSATE" else 0
            for _ in range(skip):
                r.end_turn()
            for _ in range(6):
                if r.mon(0)["move"] == want:
                    break
                r.end_turn()
            vs = r.mon(0)["powers"].get("VITAL_SPARK", 0)
            n = 0
            while n < k and r.can_play("DEFEND_IRONCLAD"):
                r.play("DEFEND_IRONCLAD")
                n += 1
            if n < k:
                continue
            taint = r.s["player"]["powers"].get("TAINTED", 0)
            blk = r.s["player"]["block"]
            d = r.end_turn()
            hs = [(h["dmg"], h["blocked"], h["hp_loss"]) for h in d["hits_on_player"]]
            out.append(
                {
                    "move": move,
                    "k": k,
                    "vital": vs,
                    "tainted": taint,
                    "block": blk,
                    "hits": hs,
                }
            )
    return {"rows": out}


# ---------------------------------------------------------------- 永世沙漏：手牌已满时的凋萎


def extra_aeonglass(asc: int) -> Record:
    rows = []
    for sixth in ("BLADE_DANCE", "DEFEND_SILENT"):
        for seed in (1001, 1002):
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
            h = len(r.hand())
            d = r.play(sixth, target=0)
            rows.append(
                {
                    "sixth": sixth,
                    "hand_before": h,
                    "hand_after": len(r.hand()),
                    "wither_hand": d["cards_added"].get("hand", {}).get("WITHER", 0),
                    "wither_discard": d["cards_added"]
                    .get("discard_pile", {})
                    .get("WITHER", 0),
                    "seed": seed,
                }
            )
            break
    return {"full_hand": rows}


def extra_mecha(asc: int) -> Record:
    r = Run(
        "MECHA_KNIGHT_ELITE",
        asc=asc,
        seed=1001,
        deck=["DEFEND_IRONCLAD"] * 20,
        relics=["RUNIC_PYRAMID"],
    )
    rows = []
    for _ in range(2):
        n = len(r.hand())
        d = r.end_turn()
        rows.append(
            {
                "hand_before": n,
                "did": d["mons"][0]["performed"],
                "added": d["cards_added"],
                "hand_after": len(r.hand()),
            }
        )
    return {"full_hand": rows}


# ---------------------------------------------------------------- 女王：聚合体杀与不杀


def extra_queen(asc: int) -> Record:
    rows = []
    for kturn in (3, 4, 5):
        for do_kill in (True, False):
            r = Run("QUEEN_BOSS", asc=asc, seed=1001, deck=BIG, relics=ENERGY)
            for _ in range(kturn - 1):
                r.end_turn()
            # 先把聚合体打到能一回合杀死的程度：之前回合也打它
            amal = r.mon("TorchHeadAmalgam")
            if do_kill:
                try:
                    kill(r, "TorchHeadAmalgam", max_turns=12)
                except ProbeError:
                    continue
            q = r.mon("Queen")
            rnd = r.s["round"]
            d = r.end_turn()
            perf = {m["kind"]: m["performed"] for m in d["mons"] if not m["dead"][0]}
            rows.append(
                {
                    "kill": do_kill,
                    "round": rnd,
                    "queen_move_shown": q["move"],
                    "queen_did": perf.get("Queen"),
                    "amalgam_did": perf.get("TorchHeadAmalgam"),
                    "hits": _enemy_hits(d),
                    "amalgam_hp0": amal["hp"],
                    "queen_block_after": r.mon("Queen")["block"],
                }
            )
    return {"kill_or_not": rows}


EXTRA: dict[str, Callable[[int], Record]] = {
    "LAGAVULIN_MATRIARCH_BOSS": extra_lagavulin,
    "THE_INSATIABLE_BOSS": extra_insatiable,
    "TEST_SUBJECT_BOSS": extra_test_subject,
    "INFESTED_PRISMS_ELITE": extra_prism,
    "AEONGLASS_BOSS": extra_aeonglass,
    "MECHA_KNIGHT_ELITE": extra_mecha,
    "QUEEN_BOSS": extra_queen,
}


def run_extra(args: tuple[str, int]) -> tuple[str, int, Record | str]:
    enc, asc = args
    try:
        return enc, asc, EXTRA[enc](asc)
    except Exception as exc:  # noqa: BLE001 - 记录失败，交由汇总报错
        import traceback

        return (
            enc,
            asc,
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}",
        )
