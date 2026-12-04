"""首领／精英特殊机制的原生对局实验（v0.111.0）。

每个遭遇一个 ``obs_*`` 函数：按源码列出的条件分支与能力钩子设计原生对局（自选牌组、遗物、角色），
只走合法动作推进，返回引擎实测数值。``boss_mechanics`` 用这些数值写一览、核对表和问答。
多数实验跑进阶0与进阶10；行动循环另用多个种子交叉核对。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from datagen.knowledge.boss_observe import ProbeError, Run, cycle, move_profiles

Record = dict[str, Any]
SEEDS = (1001, 1002, 1003)
ASCS = (0, 10)
BIG = ["BLUDGEON+"] * 10


# ---------------------------------------------------------------- 通用


def pick_card(card: str) -> Callable[[Record, list[Record]], Record]:
    """选择屏优先选指定牌，否则第一项。"""

    def fn(pc: Record, legal: list[Record]) -> Record:
        opts = pc.get("cards") or pc.get("options") or []
        for i, o in enumerate(opts):
            oid = (
                (o.get("id") or o.get("card_id") or "")
                .removesuffix("_STATUS")
                .removesuffix("_CARD")
            )
            if oid == card:
                hit = [
                    a for a in legal if a.get("selection") == [i] or a.get("index") == i
                ]
                if hit:
                    return hit[0]
        return legal[0]

    return fn


def seqs(enc: str, asc: int, turns: int = 10, **kw: Any) -> dict[str, list[list[str]]]:
    """玩家只结束回合时，每个敌人（按开局站位）在各种子下执行的招式序列。"""
    out: dict[str, list[list[str]]] = {}
    for seed in SEEDS:
        c = cycle(enc, asc, seed, turns, **kw)
        kinds = [m["kind"] for m in c["start"]["mons"]]
        for i, k in enumerate(kinds):
            key = f"{i}:{k}"
            sq = []
            for t in c["turns"]:
                m = next(
                    (
                        x
                        for x in t["mons"]
                        if not x.get("new") and x["uid"] == c["start"]["mons"][i]["uid"]
                    ),
                    None,
                )
                if m is None or m["dead"][0] or m["escaped"][0]:
                    break
                sq.append(m["performed"])
            out.setdefault(key, []).append(sq)
    return out


def start_state(enc: str, asc: int, seed: int = 1001) -> list[Record]:
    r = Run(enc, asc=asc, seed=seed)
    return [
        {"kind": m["kind"], "hp": m["hp"], "powers": m["powers"], "move": m["move"]}
        for m in r.start["mons"]
    ]


def hp_ranges(enc: str, asc: int) -> dict[str, list[int]]:
    out: dict[str, set[int]] = {}
    for seed in range(1001, 1013):
        for m in start_state(enc, asc, seed):
            out.setdefault(m["kind"], set()).add(m["hp"])
    return {k: sorted(v) for k, v in out.items()}


def base(enc: str, asc: int, turns: int = 10) -> Record:
    prof = move_profiles(enc, asc, SEEDS, turns)
    moves = {}
    for key, v in prof["profiles"].items():
        moves[key] = {
            "tele": [
                {k: i.get(k) for k in ("kind", "amount", "times")}
                for i in v["telegraph"]
            ],
            "hits": v["hits"],
            "str_before": v["str_before"],
            "self_block": v["self_block"],
            "self_powers": v["self_powers"],
            "player_powers": v["player_powers"],
            "cards": v["cards"],
            "cards_total": v.get("cards_total"),
            "heal": v["heal"],
            "ally_powers": v.get("ally_powers"),
        }
    return {
        "start": start_state(enc, asc),
        "hp": hp_ranges(enc, asc),
        "moves": moves,
        "seqs": seqs(enc, asc, turns),
    }


def kill(
    r: Run,
    key: int | str,
    cards: tuple[str, ...] = ("BLUDGEON",),
    max_turns: int = 40,
    nth: int = 0,
) -> int:
    """每回合用指定攻击牌打目标直到它死亡（或离开），返回经过的玩家回合数。"""
    uid = r.mon(key, nth)["uid"]
    for t in range(max_turns):
        if r.over:
            return t
        m = next(x for x in r.s["mons"] if x["uid"] == uid)
        if m["dead"] or m["escaped"]:
            return t
        idx = [x["uid"] for x in r.s["mons"]].index(uid)
        for _ in range(10):
            if r.over:
                break
            m = next(x for x in r.s["mons"] if x["uid"] == uid)
            if m["dead"] or m["escaped"]:
                break
            card = next((c for c in cards if r.can_play(c)), None)
            if card is None:
                break
            r.play(card, target=idx)
        m = next(x for x in r.s["mons"] if x["uid"] == uid)
        if m["dead"] or m["escaped"] or r.over:
            return t + 1
        r.end_turn()
    raise ProbeError(f"{key}在{max_turns}回合内没死")


def hold_test(
    enc: str, asc: int, card: str, setup_turns: int, deck: list[str], seed: int = 1001
) -> Record:
    """塞入牌的相互作用：等它进手牌后分别（a）留手结束回合（b）打出（c）用燃烧契约消耗（d）带符文金字塔保留。"""
    out: Record = {}
    r = Run(
        enc,
        asc=asc,
        seed=seed,
        deck=deck + ["BURNING_PACT"] * 2,
        choose=pick_card(card),
    )
    for _ in range(setup_turns + 8):
        if card in r.hand():
            break
        r.end_turn()
    if card not in r.hand():
        return {"error": f"{card}未进手牌"}
    out["round"] = r.s["round"]
    base_hand = r.hand()
    # (a) 留手
    a = r.clone()
    n_in_hand = a.hand().count(card)
    blk = a.s["player"]["block"]
    d = a.end_turn()
    out["hold"] = {
        "copies": n_in_hand,
        "hp": d["player_hp"],
        "self_hits": [
            h["dmg"]
            for h in d["hits_on_player"]
            if not (h["dealer"] or "").startswith("enemy:")
        ],
        "where": {
            p: sum(1 for x in a.pile(p) if x[0] == card)
            for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
        },
        "block_before": blk,
    }
    # (b) 打出
    b = r.clone()
    if b.can_play(card):
        e0 = b.s["player"]["energy"]
        d = b.play(card)
        out["play"] = {
            "playable": True,
            "energy": e0 - d["after"]["player"]["energy"],
            "to": {
                p: n
                for p, cs in d["cards_added"].items()
                for c, n in cs.items()
                if c == card
            },
            "player_hp": d["player_hp"],
            "player_powers": d["player_powers"],
            "mon_powers": [m.get("powers") for m in d["mons"] if not m.get("new")],
        }
    else:
        out["play"] = {"playable": False}
    # (c) 燃烧契约消耗
    c = r.clone()
    if c.can_play("BURNING_PACT"):
        d = c.play("BURNING_PACT")
        out["exhaust"] = {
            "exhausted": d["cards_added"].get("exhaust_pile", {}).get(card, 0),
            "player_hp": d["player_hp"],
        }
    out["hand"] = base_hand
    # (d) 符文金字塔：回合结束不弃手牌（保留）
    rr = Run(enc, asc=asc, seed=seed, deck=deck, relics=["RUNIC_PYRAMID"])
    for _ in range(setup_turns + 8):
        if card in rr.hand():
            break
        rr.end_turn()
    if card in rr.hand():
        n = rr.hand().count(card)
        d = rr.end_turn()
        out["retain"] = {
            "copies": n,
            "self_hits": [
                h["dmg"]
                for h in d["hits_on_player"]
                if not (h["dealer"] or "").startswith("enemy:")
            ],
            "still_in_hand": rr.hand().count(card),
        }
    # (e) 静默猎手的生存者：弃掉这张牌
    rs = Run(
        enc,
        asc=asc,
        seed=seed,
        deck=["DEFEND_SILENT"] * 4 + ["SURVIVOR"] * 4,
        character="Silent",
        choose=pick_card(card),
    )
    for _ in range(setup_turns + 8):
        if card in rs.hand() and rs.can_play("SURVIVOR"):
            break
        rs.end_turn()
    if card in rs.hand() and rs.can_play("SURVIVOR"):
        n0 = rs.hand().count(card)
        d = rs.play("SURVIVOR")
        disc = d["cards_added"].get("discard_pile", {}).get(card, 0)
        n1 = rs.hand().count(card)
        d2 = rs.end_turn()
        out["discard"] = {
            "discarded": disc,
            "left_in_hand": n1,
            "copies_before": n0,
            "self_hits": [
                h["dmg"]
                for h in d2["hits_on_player"]
                if not (h["dealer"] or "").startswith("enemy:")
            ],
            "player_hp_on_discard": d["player_hp"],
            "mon_powers": [m.get("powers") for m in d["mons"] if not m.get("new")],
        }
    return out


# ---------------------------------------------------------------- 第一幕


def obs_ceremonial(asc: int) -> Record:
    o = base("CEREMONIAL_BEAST_BOSS", asc)
    # 能力「横冲直撞」的触发：每回合一张升级重锤
    r = Run("CEREMONIAL_BEAST_BOSS", asc=asc, seed=1001, deck=BIG)
    rows = []
    for t in range(1, 12):
        if r.over:
            break
        m0 = r.mon(0)
        r.play_all(["BLUDGEON"], target=0)
        m1 = r.mon(0)
        tele = r.telegraph()[0]
        row: Record = {
            "round": t,
            "hp_before": m0["hp"],
            "hp_after": m1["hp"],
            "powers_before": m0["powers"],
            "powers_after": m1["powers"],
            "next": m1["move"],
            "tele": [i.get("kind") for i in tele],
        }
        if r.over:
            rows.append(row)
            break
        d = r.end_turn()
        row["enemy_did"] = d["mons"][0]["performed"]
        row["player_powers"] = d["player_powers"]
        row["hits"] = [h["dmg"] for h in d["hits_on_player"]]
        row["self_powers"] = d["mons"][0]["powers"]
        rows.append(row)
    o["bludgeon_run"] = rows
    # 不触发时：生命保持在阈值以上，循环一直是招式「横冲直撞」
    # 昏眩：野兽咆哮之后的玩家回合能打几张牌（打击牌组）
    r = Run(
        "CEREMONIAL_BEAST_BOSS",
        asc=asc,
        seed=1002,
        deck=["BLUDGEON+"] * 5 + ["STRIKE_IRONCLAD"] * 10,
    )
    ring: Record = {}
    for _ in range(25):
        if r.over:
            break
        if (
            r.mon(0)["move"] == "BEAST_CRY"
            or "PLOW" not in r.mon(0)["powers"]
            and r.mon(0)["move"] in ("STOMP", "CRUSH")
        ):
            pass
        if r.s["player"]["powers"].get("RINGING"):
            n = 0
            hand0 = r.hand()
            while r.can_play("STRIKE_IRONCLAD") and n < 6:
                r.play("STRIKE_IRONCLAD", target=0)
                n += 1
            ring = {
                "played": n,
                "hand": hand0,
                "energy_left": r.s["player"]["energy"],
                "ringing": r.s["player"]["powers"].get("RINGING"),
            }
            d = r.end_turn()
            ring["after_end"] = r.s["player"]["powers"].get("RINGING", 0)
            break
        if "PLOW" in r.mon(0)["powers"] or r.mon(0)["move"] in ("STAMP",):
            r.play_all(["BLUDGEON", "STRIKE_IRONCLAD"], target=0)
        r.end_turn()
    o["ringing"] = ring
    # 后半循环（不再打它）：触发后连续结束回合
    r = Run("CEREMONIAL_BEAST_BOSS", asc=asc, seed=1003, deck=BIG)
    for _ in range(6):
        for _ in range(3):
            if r.mon(0)["move"] == "STUN" or not r.can_play("BLUDGEON"):
                break
            r.play("BLUDGEON", target=0)
        if r.mon(0)["move"] == "STUN":
            break
        r.end_turn()
    after = []
    for _ in range(8):
        if r.over:
            break
        d = r.end_turn()
        after.append(
            {
                "move": d["mons"][0]["performed"],
                "str": d["mons"][0]["powers"].get("STRENGTH"),
                "hits": [h["dmg"] for h in d["hits_on_player"]],
                "pp": d["player_powers"],
            }
        )
    o["after_stun"] = after
    r = Run("CEREMONIAL_BEAST_BOSS", asc=asc, seed=1001)
    o["passive_hits"] = [
        [h["dmg"] for h in r.end_turn()["hits_on_player"]] for _ in range(6)
    ]
    return o


def obs_kin(asc: int) -> Record:
    o = base("THE_KIN_BOSS", asc)
    # 只打神官：神官死后信徒（爪牙）的去向
    r = Run("THE_KIN_BOSS", asc=asc, seed=1001, deck=BIG)
    turns = kill(r, "KinPriest")
    o["kill_priest"] = {
        "turns": turns,
        "phase": r.phase,
        "mons": [(m["kind"], m["hp"], m["dead"], m["escaped"]) for m in r.s["mons"]],
    }
    # 先杀一个信徒：神官与另一个信徒是否变化
    r = Run("THE_KIN_BOSS", asc=asc, seed=1002, deck=BIG)
    before = [m["move"] for m in r.s["mons"]]
    kill(r, "KinFollower")
    rows = []
    for _ in range(5):
        if r.over:
            break
        d = r.end_turn()
        rows.append(
            [
                (m["kind"], m.get("performed"), m["powers"])
                for m in d["mons"]
                if not m["dead"][0]
            ]
        )
    o["kill_follower"] = {"before": before, "after": rows, "phase": r.phase}
    return o


def obs_vantom(asc: int) -> Record:
    o = base("VANTOM_BOSS", asc)
    out: Record = {}
    # 单段攻击：打击6点 → 只掉1
    r = Run(
        "VANTOM_BOSS",
        asc=asc,
        seed=1001,
        deck=["STRIKE_IRONCLAD"] * 5 + ["TWIN_STRIKE"] * 5,
    )
    s0 = r.mon(0)
    if r.can_play("STRIKE_IRONCLAD"):
        d = r.play("STRIKE_IRONCLAD", target=0)
        out["strike"] = {
            "hp": d["mons"][0]["hp"],
            "slip": d["mons"][0]["powers"].get("SLIPPERY"),
            "hits": d["hits_on_enemies"],
        }
    if r.can_play("TWIN_STRIKE"):
        d = r.play("TWIN_STRIKE", target=0)
        out["twin"] = {
            "hp": d["mons"][0]["hp"],
            "slip": d["mons"][0]["powers"].get("SLIPPERY"),
            "hits": d["hits_on_enemies"],
        }
    # 打到滑溜耗尽
    seq = []
    for _ in range(12):
        if r.over:
            break
        for _ in range(3):
            card = next(
                (c for c in ("TWIN_STRIKE", "STRIKE_IRONCLAD") if r.can_play(c)), None
            )
            if card is None:
                break
            d = r.play(card, target=0)
            seq.append(
                {
                    "card": card,
                    "hits": [h["hp_loss"] for h in d["hits_on_enemies"]],
                    "slip_after": r.mon(0)["powers"].get("SLIPPERY", 0),
                    "hp_after": r.mon(0)["hp"],
                }
            )
        if r.mon(0)["powers"].get("SLIPPERY", 0) == 0 and len(seq) > 3:
            break
        r.end_turn()
    out["drain"] = seq
    out["start_hp"] = s0["hp"]
    # 中毒（静默猎手致命毒药）：毒伤是否也只掉1并消耗滑溜
    r = Run(
        "VANTOM_BOSS",
        asc=asc,
        seed=1002,
        deck=["DEADLY_POISON"] * 10,
        character="Silent",
    )
    if r.can_play("DEADLY_POISON"):
        r.play("DEADLY_POISON", target=0)
        p0 = r.mon(0)
        d = r.end_turn()
        out["poison"] = {
            "poison_before": p0["powers"].get("POISON"),
            "slip_before": p0["powers"].get("SLIPPERY"),
            "hp": d["mons"][0]["hp"],
            "powers": d["mons"][0]["powers"],
        }
    o["slippery"] = out
    o["wound"] = hold_test("VANTOM_BOSS", asc, "WOUND", 3, ["DEFEND_IRONCLAD"] * 6)
    return o


def obs_bygone(asc: int) -> Record:
    o = base("BYGONE_EFFIGY_ELITE", asc)
    # 缓慢：同一回合连打打击
    r = Run("BYGONE_EFFIGY_ELITE", asc=asc, seed=1001, deck=["STRIKE_IRONCLAD"] * 10)
    hits = []
    while r.can_play("STRIKE_IRONCLAD"):
        d = r.play("STRIKE_IRONCLAD", target=0)
        hits.append(
            {
                "dmg": [h["dmg"] for h in d["hits_on_enemies"]],
                "slow": r.mon(0)["powers"].get("SLOW"),
            }
        )
    o["slow_hits"] = hits
    d = r.end_turn()
    o["slow_next_turn"] = r.mon(0)["powers"].get("SLOW")
    # 第1回合就攻击：是否提前苏醒
    r = Run("BYGONE_EFFIGY_ELITE", asc=asc, seed=1002, deck=BIG)
    moves = []
    for _ in range(4):
        r.play_all(["BLUDGEON"], target=0)
        if r.over:
            break
        d = r.end_turn()
        moves.append(d["mons"][0]["performed"])
    o["attacked_moves"] = moves
    return o


def obs_byrdonis(asc: int) -> Record:
    o = base("BYRDONIS_ELITE", asc)
    r = Run("BYRDONIS_ELITE", asc=asc, seed=1001)
    strs = []
    for _ in range(4):
        d = r.end_turn()
        strs.append(
            (
                d["mons"][0]["performed"],
                d["mons"][0]["powers"].get("STRENGTH"),
                [h["dmg"] for h in d["hits_on_player"]],
            )
        )
    o["territorial"] = strs
    return o


def obs_phrog(asc: int) -> Record:
    o = base("PHROG_PARASITE_ELITE", asc)
    r = Run("PHROG_PARASITE_ELITE", asc=asc, seed=1001, deck=BIG)
    kill(r, "PhrogParasite")
    spawned = [m for m in r.s["mons"] if m["kind"] != "PhrogParasite"]
    o["spawn"] = {
        "phase": r.phase,
        "spawned": [
            (m["kind"], m["hp"], m["max_hp"], m["move"], m["powers"]) for m in spawned
        ],
    }
    rows = []
    for _ in range(5):
        if r.over:
            break
        d = r.end_turn()
        tot = sum(
            1
            for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
            for x in r.pile(p)
            if x[0] == "INFECTION"
        )
        rows.append(
            {
                "moves": [
                    (m["kind"], m.get("performed"), m["powers"])
                    for m in d["mons"]
                    if not m.get("new") and not m["dead"][0]
                ],
                "hits": [h["dmg"] for h in d["hits_on_player"]],
                "infections_total": tot,
            }
        )
    o["wrigglers"] = rows
    o["infection"] = hold_test(
        "PHROG_PARASITE_ELITE", asc, "INFECTION", 1, ["DEFEND_IRONCLAD"] * 6
    )
    return o


def obs_vantom_dummy(asc: int) -> Record:  # pragma: no cover - 保留占位
    return {}


def obs_lagavulin(asc: int) -> Record:
    o = base("LAGAVULIN_MATRIARCH_BOSS", asc)
    # 第1回合把它打到掉血：是否立刻醒、覆甲与沉睡怎样变
    r = Run("LAGAVULIN_MATRIARCH_BOSS", asc=asc, seed=1001, deck=BIG)
    rows = []
    for t in range(1, 7):
        if r.over:
            break
        m0 = r.mon(0)
        r.play_all(["BLUDGEON"], target=0)
        m1 = r.mon(0)
        d = r.end_turn()
        rows.append(
            {
                "round": t,
                "before": (m0["hp"], m0["block"], m0["powers"], m0["move"]),
                "after_play": (m1["hp"], m1["block"], m1["powers"], m1["move"]),
                "enemy_did": d["mons"][0]["performed"],
                "after_enemy": (r.mon(0)["block"], r.mon(0)["powers"]),
                "hits": [h["dmg"] for h in d["hits_on_player"]],
            }
        )
    o["attack_from_start"] = rows
    # 只打掉格挡不掉血（打击6点，覆甲给的格挡更多）是否叫醒
    r = Run(
        "LAGAVULIN_MATRIARCH_BOSS", asc=asc, seed=1002, deck=["STRIKE_IRONCLAD"] * 10
    )
    r.end_turn()
    m0 = r.mon(0)
    if r.can_play("STRIKE_IRONCLAD"):
        r.play("STRIKE_IRONCLAD", target=0)
    m1 = r.mon(0)
    d = r.end_turn()
    o["block_only"] = {
        "before": (m0["hp"], m0["block"], m0["powers"]),
        "after": (m1["hp"], m1["block"], m1["powers"], m1["move"]),
        "enemy_did": d["mons"][0]["performed"],
    }
    # 灵魂汲取叠加：被动跑到第二次汲取
    r = Run("LAGAVULIN_MATRIARCH_BOSS", asc=asc, seed=1003)
    sip = []
    for _ in range(12):
        d = r.end_turn()
        if d["mons"][0]["performed"] == "SOUL_SIPHON":
            sip.append(
                {
                    "player": dict(r.s["player"]["powers"]),
                    "self_str": r.mon(0)["powers"].get("STRENGTH"),
                }
            )
    o["siphon"] = sip
    # 汲取后玩家打出防御的格挡、打击的伤害
    r2 = r.clone()
    vals: Record = {}
    if r2.can_play("DEFEND_IRONCLAD"):
        d = r2.play("DEFEND_IRONCLAD")
        vals["defend_block"] = d["player_block"][1] - d["player_block"][0]
    o["siphon_effect"] = vals
    return o


def obs_soul_fysh(asc: int) -> Record:
    o = base("SOUL_FYSH_BOSS", asc)
    o["beckon"] = hold_test("SOUL_FYSH_BOSS", asc, "BECKON", 1, ["DEFEND_IRONCLAD"] * 6)
    # 留手时有格挡：呼唤掉血是否被格挡
    r = Run("SOUL_FYSH_BOSS", asc=asc, seed=1001, deck=["DEFEND_IRONCLAD"] * 6)
    for _ in range(8):
        if "BECKON" in r.hand():
            break
        r.end_turn()
    n = r.hand().count("BECKON")
    while r.can_play("DEFEND_IRONCLAD"):
        r.play("DEFEND_IRONCLAD")
    blk = r.s["player"]["block"]
    tele = r.telegraph()[0]
    d = r.end_turn()
    o["beckon_block"] = {
        "copies": n,
        "block": blk,
        "hp": d["player_hp"],
        "hits": d["hits_on_player"],
        "enemy": d["mons"][0]["performed"],
        "tele": tele,
    }
    # 消逝：无实体期间攻击只造成1点
    r = Run("SOUL_FYSH_BOSS", asc=asc, seed=1002, deck=BIG)
    for _ in range(6):
        if r.mon(0)["powers"].get("INTANGIBLE"):
            break
        r.end_turn()
    it = r.mon(0)["powers"].get("INTANGIBLE")
    hp0 = r.mon(0)["hp"]
    if r.can_play("BLUDGEON"):
        d = r.play("BLUDGEON", target=0)
        o["intangible_hit"] = {
            "intangible": it,
            "hp_before": hp0,
            "hp_after": r.mon(0)["hp"],
            "hits": d["hits_on_enemies"],
        }
    r.end_turn()
    o["intangible_next"] = r.mon(0)["powers"].get("INTANGIBLE", 0)
    return o


def obs_waterfall(asc: int) -> Record:
    o = base("WATERFALL_GIANT_BOSS", asc, turns=13)
    kills = []
    for start in (0, 1, 2, 3, 4, 5, 6):
        r = Run(
            "WATERFALL_GIANT_BOSS",
            asc=asc,
            seed=1001,
            deck=["BLUDGEON+"] * 6 + ["DEFEND_IRONCLAD"] * 6,
        )
        for _ in range(start):
            r.end_turn()
        t = 0
        steam0 = 0
        while not r.mon(0)["dead"] and t < 30:
            hp0 = r.mon(0)["hp"]
            steam0 = r.mon(0)["powers"].get("STEAM_ERUPTION", 0)
            r.play_all(["BLUDGEON"], target=0)
            m = r.mon(0)
            if m["hp"] > 100000:
                break
            r.end_turn()
            t += 1
        m = r.mon(0)
        rec: Record = {
            "kill_round": r.s["round"],
            "steam_at_kill": steam0,
            "hp_after": m["hp"],
            "max_hp_after": m["max_hp"],
            "next": m["move"],
            "powers": m["powers"],
            "tele": r.telegraph()[0],
        }
        # 即将爆发回合：玩家结束回合 → 它执行即将爆发
        a = r.clone()
        d = a.end_turn()
        rec["about"] = {
            "did": d["mons"][0]["performed"],
            "next": a.mon(0)["move"],
            "hp": a.mon(0)["hp"],
            "powers": a.mon(0)["powers"],
            "tele": a.telegraph()[0],
            "player_hp": d["player_hp"],
        }
        # 爆炸：什么都不做
        b = a.clone()
        d = b.end_turn()
        rec["explode_plain"] = {
            "hits": d["hits_on_player"],
            "hp": d["player_hp"],
            "phase": b.phase,
        }
        # 爆炸：先打满防御格挡
        c = a.clone()
        while c.can_play("DEFEND_IRONCLAD"):
            c.play("DEFEND_IRONCLAD")
        blk = c.s["player"]["block"]
        d = c.end_turn()
        rec["explode_block"] = {
            "block": blk,
            "hits": d["hits_on_player"],
            "phase": c.phase,
        }
        # 即将爆发期间继续攻击它
        e = a.clone()
        hp_e = e.mon(0)["hp"]
        if e.can_play("BLUDGEON"):
            e.play("BLUDGEON", target=0)
        rec["hit_during_about"] = {
            "hp_before": hp_e,
            "hp_after": e.mon(0)["hp"],
            "dead": e.mon(0)["dead"],
            "phase": e.phase,
        }
        kills.append(rec)
    o["kills"] = kills
    # 爆炸伤害的修正：给它上虚弱（静默猎手中和），玩家有格挡
    mods = []
    for weak_card in ("NEUTRALIZE",):
        r = Run(
            "WATERFALL_GIANT_BOSS",
            asc=asc,
            seed=1002,
            deck=["BLUDGEON+"] * 8,
            character="Ironclad",
        )
        while not r.mon(0)["dead"] and r.mon(0)["hp"] < 100000 and not r.over:
            r.play_all(["BLUDGEON"], target=0)
            if r.mon(0)["hp"] > 100000:
                break
            r.end_turn()
        r.end_turn()  # 即将爆发
        steam = r.telegraph()[0]
        mods.append({"note": "ironclad_base", "tele": steam})
    o["explode_mods"] = mods
    o["explode_weak"] = _waterfall_weak(asc)
    # 击杀前就给它上虚弱：死亡时能力被清掉
    r = Run(
        "WATERFALL_GIANT_BOSS", asc=asc, seed=1001, deck=BIG, potions=["WEAK_POTION"]
    )
    for _ in range(4):
        r.play_all(["BLUDGEON"], target=0)
        r.end_turn()
    r.potion(0, target=0)
    pre = r.mon(0)["powers"]
    while r.mon(0)["hp"] < 100000 and not r.over:
        r.play_all(["BLUDGEON"], target=0)
        if r.mon(0)["hp"] > 100000:
            break
        r.end_turn()
    o["weak_before_kill"] = {
        "powers_before_kill": pre,
        "powers_after_kill": r.mon(0)["powers"],
        "tele": r.clone().telegraph()[0],
    }
    a = r.clone()
    a.end_turn()
    o["weak_before_kill"]["explode_tele"] = a.telegraph()[0]
    # 虹吸回血：先打掉一些血再看
    r = Run("WATERFALL_GIANT_BOSS", asc=asc, seed=1003, deck=BIG)
    heals = []
    for _ in range(5):
        if r.mon(0)["move"] == "SIPHON":
            hp0 = r.mon(0)["hp"]
            d = r.end_turn()
            heals.append((hp0, r.mon(0)["hp"]))
            break
        r.play_all(["BLUDGEON"], target=0)
        r.end_turn()
    o["siphon_heal"] = heals
    # 压力炮逐次增长
    r = Run("WATERFALL_GIANT_BOSS", asc=asc, seed=1001)
    guns = []
    for _ in range(19):
        tele = r.telegraph()[0]
        d = r.end_turn()
        if d["mons"][0]["performed"] == "PRESSURE_GUN":
            guns.append(
                {
                    "tele": tele[0].get("amount"),
                    "hits": [h["dmg"] for h in d["hits_on_player"]],
                }
            )
    o["pressure_gun"] = guns
    return o


def _waterfall_weak(asc: int) -> Record:
    """静默猎手：用中和给即将爆发的巨兽上虚弱，再看爆炸伤害；另测玩家有易伤时。"""
    out: Record = {}
    r = Run(
        "WATERFALL_GIANT_BOSS",
        asc=asc,
        seed=1001,
        deck=["NEUTRALIZE"] * 3 + ["DEFEND_SILENT"] * 3,
        character="Silent",
        relics=[],
    )
    # 静默伤害低，不能自然击杀；改用铁甲战士击杀后用药水上虚弱
    r = Run(
        "WATERFALL_GIANT_BOSS", asc=asc, seed=1001, deck=BIG, potions=["WEAK_POTION"]
    )
    while r.mon(0)["hp"] < 100000 and not r.over:
        r.play_all(["BLUDGEON"], target=0)
        if r.mon(0)["hp"] > 100000:
            break
        r.end_turn()
    a = r.clone()
    a.end_turn()  # 即将爆发
    tele0 = a.telegraph()[0]
    try:
        a.potion(0, target=0)
        out["weak_applied"] = a.mon(0)["powers"]
        out["tele_after_weak"] = a.telegraph()[0]
        d = a.end_turn()
        out["hits_weak"] = [h["dmg"] for h in d["hits_on_player"]]
    except ProbeError as exc:
        out["error"] = str(exc)
    out["tele_plain"] = tele0
    return out


def obs_phantasmal(asc: int) -> Record:
    o = base("PHANTASMAL_GARDENERS_ELITE", asc)
    r = Run(
        "PHANTASMAL_GARDENERS_ELITE", asc=asc, seed=1001, deck=["STRIKE_IRONCLAD"] * 10
    )
    hits = []
    for _ in range(3):
        if not r.can_play("STRIKE_IRONCLAD"):
            break
        d = r.play("STRIKE_IRONCLAD", target=0)
        m = r.mon(0)
        hits.append(
            {
                "hp": m["hp"],
                "block": m["block"],
                "powers": m["powers"],
                "dmg": [
                    (h["dmg"], h["blocked"], h["hp_loss"]) for h in d["hits_on_enemies"]
                ],
            }
        )
    o["skittish"] = hits
    r.end_turn()
    m = r.mon(0)
    d = r.play("STRIKE_IRONCLAD", target=0) if r.can_play("STRIKE_IRONCLAD") else None
    o["skittish_next_turn"] = {
        "block_before": m["block"],
        "after": r.mon(0)["block"],
        "dmg": d and [(h["dmg"], h["blocked"]) for h in d["hits_on_enemies"]],
    }
    return o


def obs_skulking(asc: int) -> Record:
    o = base("SKULKING_COLONY_ELITE", asc)
    r = Run(
        "SKULKING_COLONY_ELITE",
        asc=asc,
        seed=1001,
        deck=["BLUDGEON+"] * 3 + ["STRIKE_IRONCLAD"] * 7,
    )
    rows = []
    for _ in range(4):
        if r.over:
            break
        hp0 = r.mon(0)["hp"]
        dd = r.play_all(["BLUDGEON", "STRIKE_IRONCLAD"], target=0)
        rows.append(
            {
                "hp_before": hp0,
                "hp_after": r.mon(0)["hp"],
                "dealt": [h["dmg"] for d in dd for h in d["hits_on_enemies"]],
                "lost": [h["hp_loss"] for d in dd for h in d["hits_on_enemies"]],
                "powers": r.mon(0)["powers"],
            }
        )
        r.end_turn()
    o["shell"] = rows
    return o


def obs_terror_eel(asc: int) -> Record:
    o = base("TERROR_EEL_ELITE", asc)
    r = Run("TERROR_EEL_ELITE", asc=asc, seed=1001, deck=BIG)
    rows = []
    for _ in range(8):
        if r.over:
            break
        hp0 = r.mon(0)["hp"]
        r.play_all(["BLUDGEON"], target=0)
        m = r.mon(0)
        row = {
            "hp_before": hp0,
            "hp_after": m["hp"],
            "powers": m["powers"],
            "next": m["move"],
        }
        if r.over:
            rows.append(row)
            break
        d = r.end_turn()
        row["did"] = d["mons"][0]["performed"]
        row["pp"] = d["player_powers"]
        row["hits"] = [h["dmg"] for h in d["hits_on_player"]]
        row["self_powers"] = d["mons"][0]["powers"]
        rows.append(row)
    o["shriek_run"] = rows
    # 活力：撕扯之后的撞击
    r = Run("TERROR_EEL_ELITE", asc=asc, seed=1002)
    v = []
    for _ in range(4):
        d = r.end_turn()
        v.append(
            (
                d["mons"][0]["performed"],
                [h["dmg"] for h in d["hits_on_player"]],
                r.mon(0)["powers"].get("VIGOR", 0),
            )
        )
    o["vigor"] = v
    return o


# ---------------------------------------------------------------- 第二幕


def obs_insatiable(asc: int) -> Record:
    o = base("THE_INSATIABLE_BOSS", asc, turns=6)
    # 只结束回合：沙坑逐回合
    r = Run("THE_INSATIABLE_BOSS", asc=asc, seed=1001)
    tl = []
    for _ in range(8):
        if r.over:
            break
        sp0 = r.mon(0)["powers"].get("SANDPIT")
        d = r.end_turn()
        tl.append(
            {
                "round": d["before"]["round"],
                "sandpit_player_turn": sp0,
                "after": r.mon(0)["powers"].get("SANDPIT"),
                "did": d["mons"][0]["performed"],
                "phase": r.phase,
                "player_hp_after": r.s["player"]["hp"],
            }
        )
    o["timeline"] = tl
    # 蜥蜴尾巴能否救命
    r = Run("THE_INSATIABLE_BOSS", asc=asc, seed=1001, relics=["LIZARD_TAIL"])
    for _ in range(8):
        if r.over:
            break
        r.end_turn()
    o["lizard_tail"] = {"phase": r.phase, "round": r.s["round"]}
    # 每回合打 k 张狂乱逃离
    survive = {}
    for per in (1, 2, 3):
        r = Run("THE_INSATIABLE_BOSS", asc=asc, seed=1001, deck=["DEFEND_IRONCLAD"] * 5)
        plays = []
        for _ in range(40):
            if r.over:
                break
            n = 0
            costs = []
            while n < per and r.can_play("FRANTIC_ESCAPE"):
                hand = [x for x in r.pile("hand") if x[0] == "FRANTIC_ESCAPE"]
                costs.append(min(x[2] for x in hand))
                r.play("FRANTIC_ESCAPE")
                n += 1
            plays.append((n, costs, r.mon(0)["powers"].get("SANDPIT")))
            r.end_turn()
        survive[per] = {
            "rounds": r.s["round"],
            "phase": r.phase,
            "plays": plays,
            "costs_end": sorted(
                x[2]
                for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
                for x in r.pile(p)
                if x[0] == "FRANTIC_ESCAPE"
            ),
        }
    o["survive"] = survive
    # 单张打出细节
    r = Run(
        "THE_INSATIABLE_BOSS",
        asc=asc,
        seed=1001,
        deck=["DEFEND_IRONCLAD"] * 5 + ["BURNING_PACT"] * 2,
        choose=pick_card("FRANTIC_ESCAPE"),
    )
    r.end_turn()
    det: Record = {
        "hand": r.pile("hand"),
        "sandpit": r.mon(0)["powers"].get("SANDPIT"),
        "energy": r.s["player"]["energy"],
    }
    d = r.play("FRANTIC_ESCAPE")
    det["after"] = {
        "sandpit": r.mon(0)["powers"].get("SANDPIT"),
        "energy": r.s["player"]["energy"],
        "to": d["cards_added"],
        "fe": {
            p: [x[2] for x in r.pile(p) if x[0] == "FRANTIC_ESCAPE"]
            for p in ("hand", "discard_pile", "draw_pile", "exhaust_pile")
        },
    }
    if r.can_play("FRANTIC_ESCAPE"):
        r.play("FRANTIC_ESCAPE")
        det["second"] = {
            "sandpit": r.mon(0)["powers"].get("SANDPIT"),
            "energy": r.s["player"]["energy"],
        }
    d = r.end_turn()
    det["next_turn_sandpit"] = r.mon(0)["powers"].get("SANDPIT")
    o["play_detail"] = det
    o["frantic"] = hold_test(
        "THE_INSATIABLE_BOSS", asc, "FRANTIC_ESCAPE", 1, ["DEFEND_IRONCLAD"] * 6
    )
    # 同一张牌连续打出：耗能 1→2→3
    r = Run("THE_INSATIABLE_BOSS", asc=asc, seed=1002, deck=["DEFEND_IRONCLAD"] * 2)
    chain = []
    for _ in range(12):
        if r.over:
            break
        fes = [x for x in r.pile("hand") if x[0] == "FRANTIC_ESCAPE"]
        if fes and r.can_play("FRANTIC_ESCAPE"):
            c0 = min(x[2] for x in fes)
            e0 = r.s["player"]["energy"]
            r.play("FRANTIC_ESCAPE")
            chain.append({"cost_paid": e0 - r.s["player"]["energy"], "cost_shown": c0})
        else:
            r.end_turn()
    o["cost_chain"] = chain
    # 击杀沙虫
    r = Run("THE_INSATIABLE_BOSS", asc=asc, seed=1003, deck=BIG)
    try:
        kill(r, 0, max_turns=12)
    except ProbeError:
        pass
    o["kill"] = {"phase": r.phase, "round": r.s["round"]}
    return o


def obs_knowledge(asc: int) -> Record:
    o = base("KNOWLEDGE_DEMON_BOSS", asc)
    res: Record = {}
    for pick in (0, 1):

        def ch(pc: Record, legal: list[Record], pick: int = pick) -> Record:
            return next((a for a in legal if a.get("selection") == [pick]), legal[0])

        r = Run(
            "KNOWLEDGE_DEMON_BOSS", asc=asc, seed=1001, deck=["ANGER"] * 10, choose=ch
        )
        rows = []
        for _ in range(11):
            if r.over:
                break
            d = r.end_turn()
            p = r.s["player"]
            # 本回合手牌数、能量、可打出的张数
            c = r.clone()
            n = 0
            while c.can_play("ANGER") and n < 8:
                c.play("ANGER", target=0)
                n += 1
            rows.append(
                {
                    "did": d["mons"][0]["performed"],
                    "powers": dict(p["powers"]),
                    "hand": len(r.hand()),
                    "energy": p["energy"],
                    "playable": n,
                    "hp_delta": d["player_hp"],
                    "hits": [h["dmg"] for h in d["hits_on_player"]],
                }
            )
        res[str(pick)] = {
            "rows": rows,
            "choices": [
                [o_.get("id") for o_ in c_["pending"].get("cards", [])]
                for c_ in r.choices
            ],
        }
    o["curse"] = res
    # 瓦解伤害能否被格挡
    r = Run("KNOWLEDGE_DEMON_BOSS", asc=asc, seed=1001, deck=["DEFEND_IRONCLAD"] * 10)
    r.end_turn()
    while r.can_play("DEFEND_IRONCLAD"):
        r.play("DEFEND_IRONCLAD")
    blk = r.s["player"]["block"]
    d = r.end_turn()
    o["disint_block"] = {
        "block": blk,
        "hits": d["hits_on_player"],
        "hp": d["player_hp"],
    }
    # 思考回血：先打掉血
    r = Run("KNOWLEDGE_DEMON_BOSS", asc=asc, seed=1002, deck=BIG)
    heal = []
    for _ in range(9):
        if r.over:
            break
        if r.mon(0)["move"] == "PONDER":
            hp0 = r.mon(0)["hp"]
            d = r.end_turn()
            heal.append(
                {
                    "hp_before": hp0,
                    "hp_after": r.mon(0)["hp"],
                    "str": r.mon(0)["powers"].get("STRENGTH"),
                }
            )
            continue
        r.play_all(["BLUDGEON"], target=0)
        r.end_turn()
    o["ponder"] = heal
    return o


def obs_kaiser(asc: int) -> Record:
    o = base("KAISER_CRAB_BOSS", asc)
    st = Run("KAISER_CRAB_BOSS", asc=asc, seed=1001)
    o["player_start_powers"] = st.s["player"]["powers"]
    # 朝向：攻击火箭后，碾碎爪的伤害；攻击碾碎爪后，火箭的伤害
    face: Record = {}
    for tgt in ("Rocket", "Crusher"):
        r = Run("KAISER_CRAB_BOSS", asc=asc, seed=1001, deck=["STRIKE_IRONCLAD"] * 10)
        r.play("STRIKE_IRONCLAD", target=tgt)
        tele = r.telegraph()
        d = r.end_turn()
        face[tgt] = {
            "tele": tele,
            "hits": [(h["dealer"], h["dmg"]) for h in d["hits_on_player"]],
            "pp": r.s["player"]["powers"],
        }
    r = Run("KAISER_CRAB_BOSS", asc=asc, seed=1001)
    d = r.end_turn()
    face["none"] = {"hits": [(h["dealer"], h["dmg"]) for h in d["hits_on_player"]]}
    o["facing"] = face
    # 蟹之怒：先杀一边
    rage: Record = {}
    for tgt in ("Rocket", "Crusher"):
        r = Run("KAISER_CRAB_BOSS", asc=asc, seed=1001, deck=BIG)
        kill(r, tgt)
        other = next(m for m in r.s["mons"] if m["kind"] != tgt)
        rage[tgt] = {
            "phase": r.phase,
            "other": (
                other["kind"],
                other["hp"],
                other["block"],
                other["powers"],
                other["move"],
            ),
        }
        d = r.end_turn()
        rage[tgt]["next_turn"] = [
            (m["kind"], m.get("performed"), m["powers"], m["block"])
            for m in d["mons"]
            if not m["dead"][0]
        ]
    o["crab_rage"] = rage
    return o


def obs_decimillipede(asc: int) -> Record:
    o = base("DECIMILLIPEDE_ELITE", asc)
    r = Run("DECIMILLIPEDE_ELITE", asc=asc, seed=1001, deck=BIG)
    kill(r, 0)
    rows = []
    for _ in range(5):
        d = r.end_turn()
        m = d["mons"][0]
        rows.append(
            {
                "did": m["performed"],
                "hp": m["hp"],
                "max_hp": m["max_hp"],
                "next": m["next"],
                "dead": m["dead"],
            }
        )
        if not r.mon(0)["dead"] and m["performed"] == "REATTACH":
            break
    o["reattach"] = rows
    # 旋风斩同时打三段：同一张牌打死全部
    r = Run("DECIMILLIPEDE_ELITE", asc=asc, seed=1002, deck=["WHIRLWIND+"] * 10)
    ww = []
    for _ in range(6):
        if r.over:
            break
        if r.can_play("WHIRLWIND"):
            r.play("WHIRLWIND")
        ww.append([(m["hp"], m["dead"]) for m in r.s["mons"]])
        if r.over:
            break
        r.end_turn()
    o["whirlwind_all"] = {"phase": r.phase, "trace": ww}
    # 依次杀光：最后一段死时是否胜利
    r = Run("DECIMILLIPEDE_ELITE", asc=asc, seed=1002, deck=BIG)
    order = []
    for _ in range(30):
        if r.over:
            break
        alive = [i for i, m in enumerate(r.s["mons"]) if not m["dead"]]
        if not alive:
            break
        tgt = min(alive, key=lambda i: r.s["mons"][i]["hp"])
        r.play_all(["BLUDGEON"], target=tgt)
        order.append([(m["kind"], m["hp"], m["dead"], m["move"]) for m in r.s["mons"]])
        if r.over:
            break
        r.end_turn()
    o["kill_all"] = {"phase": r.phase, "round": r.s["round"], "trace": order[-6:]}
    return o


def obs_entomancer(asc: int) -> Record:
    o = base("ENTOMANCER_ELITE", asc, turns=13)
    out: Record = {}
    for card in ("STRIKE_IRONCLAD", "TWIN_STRIKE"):
        r = Run("ENTOMANCER_ELITE", asc=asc, seed=1001, deck=[card] * 10)
        d = r.play(card, target=0)
        out[card] = {
            "dazed": d["cards_added"].get("draw_pile", {}).get("DAZED", 0),
            "hive": r.mon(0)["powers"].get("PERSONAL_HIVE"),
        }
    # 技能不触发
    r = Run("ENTOMANCER_ELITE", asc=asc, seed=1001, deck=["DEFEND_IRONCLAD"] * 10)
    d = r.play("DEFEND_IRONCLAD")
    out["defend"] = {"dazed": d["cards_added"].get("draw_pile", {}).get("DAZED", 0)}
    o["hive_hits"] = out
    r = Run("ENTOMANCER_ELITE", asc=asc, seed=1001)
    spit = []
    for _ in range(15):
        d = r.end_turn()
        if d["mons"][0]["performed"] == "PHEROMONE_SPIT":
            spit.append(d["mons"][0]["powers"])
    o["spit"] = spit
    r = Run("ENTOMANCER_ELITE", asc=asc, seed=1001, deck=["STRIKE_IRONCLAD"] * 6)
    dz: Record = {}
    for _ in range(8):
        if "DAZED" in r.hand():
            n = r.hand().count("DAZED")
            dz = {"in_hand": n, "playable": r.can_play("DAZED")}
            d = r.end_turn()
            dz["exhausted"] = d["cards_added"].get("exhaust_pile", {}).get("DAZED", 0)
            break
        r.play_all(["STRIKE_IRONCLAD"], target=0)
        r.end_turn()
    o["dazed"] = dz
    return o


def obs_prism(asc: int) -> Record:
    o = base("INFESTED_PRISMS_ELITE", asc)
    r = Run(
        "INFESTED_PRISMS_ELITE",
        asc=asc,
        seed=1001,
        deck=["DEFEND_IRONCLAD"] * 5 + ["STRIKE_IRONCLAD"] * 5,
    )
    out: Record = {"vital": r.mon(0)["powers"].get("VITAL_SPARK")}
    if r.can_play("DEFEND_IRONCLAD"):
        d = r.play("DEFEND_IRONCLAD")
        out["defend"] = {
            "pp": d["player_powers"],
            "hp": d["player_hp"],
            "block": d["player_block"],
        }
    if r.can_play("DEFEND_IRONCLAD"):
        d = r.play("DEFEND_IRONCLAD")
        out["defend2"] = {"pp": d["player_powers"]}
    if r.can_play("STRIKE_IRONCLAD"):
        d = r.play("STRIKE_IRONCLAD", target=0)
        out["strike"] = {"pp": d["player_powers"]}
    tele = r.telegraph()[0]
    taint = r.s["player"]["powers"].get("TAINTED", 0)
    d = r.end_turn()
    out["enemy"] = {
        "tele": tele,
        "tainted": taint,
        "hits": [(h["dmg"], h["blocked"], h["hp_loss"]) for h in d["hits_on_player"]],
        "pp_after": r.s["player"]["powers"],
    }
    # 对照：不打技能
    r = Run(
        "INFESTED_PRISMS_ELITE",
        asc=asc,
        seed=1001,
        deck=["DEFEND_IRONCLAD"] * 5 + ["STRIKE_IRONCLAD"] * 5,
    )
    d = r.end_turn()
    out["control_hits"] = [h["dmg"] for h in d["hits_on_player"]]
    # 脉动之后污染层数
    r = Run("INFESTED_PRISMS_ELITE", asc=asc, seed=1002, deck=["DEFEND_IRONCLAD"] * 10)
    for _ in range(4):
        r.end_turn()
    out["vital_after_pulsate"] = r.mon(0)["powers"].get("VITAL_SPARK")
    if r.can_play("DEFEND_IRONCLAD"):
        d = r.play("DEFEND_IRONCLAD")
        out["defend_after_pulsate"] = d["player_powers"]
    o["taint"] = out
    return o


# ---------------------------------------------------------------- 第三幕


def obs_aeonglass(asc: int) -> Record:
    o = base("AEONGLASS_BOSS", asc, turns=12)
    # 凋萎存在：打出牌数计数（每回合3张0费……用打击：每回合3张）
    r = Run("AEONGLASS_BOSS", asc=asc, seed=1001, deck=["STRIKE_IRONCLAD"] * 10)
    plays = []
    ends = []
    for _ in range(3):
        for _ in range(3):
            if not r.can_play("STRIKE_IRONCLAD"):
                break
            d = r.play("STRIKE_IRONCLAD", target=0)
            plays.append(
                {
                    "wither_to_hand": d["cards_added"].get("hand", {}).get("WITHER", 0),
                    "presence": r.mon(0)["powers"].get("WITHERING_PRESENCE"),
                    "round": r.s["round"],
                }
            )
        n = r.hand().count("WITHER")
        d = r.end_turn()
        ends.append(
            {
                "withers_in_hand": n,
                "self_hits": [
                    h["dmg"]
                    for h in d["hits_on_player"]
                    if not str(h["dealer"]).startswith("enemy:")
                ],
                "enemy_did": d["mons"][0]["performed"],
            }
        )
    o["presence"] = plays
    o["presence_ends"] = ends
    # 凋萎伤害逐次加码
    r = Run("AEONGLASS_BOSS", asc=asc, seed=1002)
    w = []
    for _ in range(12):
        hand_w = r.hand().count("WITHER")
        d = r.end_turn()
        w.append(
            {
                "did": d["mons"][0]["performed"],
                "withers_in_hand": hand_w,
                "self_hits": [
                    h["dmg"]
                    for h in d["hits_on_player"]
                    if h["dealer"] in (None, "", "player")
                    or not str(h["dealer"]).startswith("enemy:")
                ],
                "all_hits": [(h["dealer"], h["dmg"]) for h in d["hits_on_player"]],
                "str": r.mon(0)["powers"].get("STRENGTH"),
                "added": d["cards_added"],
            }
        )
    o["wither_run"] = w
    o["wither"] = hold_test("AEONGLASS_BOSS", asc, "WITHER", 3, ["DEFEND_IRONCLAD"] * 6)
    return o


def obs_queen(asc: int) -> Record:
    o = base("QUEEN_BOSS", asc)
    # 魂缚锁链：开局后第2回合起，前3张抽到的牌带魂缚
    r = Run("QUEEN_BOSS", asc=asc, seed=1001, deck=["ANGER"] * 10)
    r.end_turn()
    w = r.w
    bound = [bool(c.get("affliction")) for c in w["deck"]["hand"]]
    n = 0
    plays = []
    while r.can_play("ANGER") and n < 8:
        r.play("ANGER", target="Queen")
        plays.append(r.s["round"])
        n += 1
    hand_aff = [bool(c.get("affliction")) for c in r.w["deck"]["hand"]]
    d = r.end_turn()
    after_end = {
        p: sum(1 for c in r.w["deck"][p] if c.get("affliction"))
        for p in ("hand", "draw_pile", "discard_pile")
    }
    o["chains"] = {
        "hand_bound": bound,
        "played": n,
        "energy_left": r.s["player"]["energy"],
        "hand_left_bound": hand_aff,
        "pp": r.s["player"]["powers"],
        "after_end_bound": after_end,
        "turn2_hand_bound": [bool(c.get("affliction")) for c in r.w["deck"]["hand"]],
    }
    # 杀聚合体（第一位）→ 女王改变
    r = Run("QUEEN_BOSS", asc=asc, seed=1001, deck=BIG)
    kill(r, "TorchHeadAmalgam")
    q = r.mon("Queen")
    rows = [
        {
            "queen_next": q["move"],
            "tele": r.telegraph()[[m["kind"] for m in r.s["mons"]].index("Queen")],
        }
    ]
    for _ in range(5):
        if r.over:
            break
        d = r.end_turn()
        m = next(x for x in d["mons"] if x["kind"] == "Queen")
        rows.append(
            {
                "did": m["performed"],
                "str": r.mon("Queen")["powers"].get("STRENGTH"),
                "hits": [h["dmg"] for h in d["hits_on_player"]],
            }
        )
    o["amalgam_dead"] = rows
    # 杀女王 → 聚合体
    r = Run("QUEEN_BOSS", asc=asc, seed=1002, deck=BIG)
    kill(r, "Queen")
    o["queen_dead"] = {
        "phase": r.phase,
        "mons": [(m["kind"], m["dead"], m["escaped"]) for m in r.s["mons"]],
    }
    return o


def obs_test_subject(asc: int) -> Record:
    o = base("TEST_SUBJECT_BOSS", asc)
    # 激怒：打出技能
    r = Run(
        "TEST_SUBJECT_BOSS",
        asc=asc,
        seed=1001,
        deck=["DEFEND_IRONCLAD"] * 5 + ["STRIKE_IRONCLAD"] * 5,
    )
    en: Record = {}
    if r.can_play("DEFEND_IRONCLAD"):
        d = r.play("DEFEND_IRONCLAD")
        en["skill"] = d["mons"][0]["powers"]
    if r.can_play("STRIKE_IRONCLAD"):
        d = r.play("STRIKE_IRONCLAD", target=0)
        en["attack"] = d["mons"][0]["powers"]
    o["enrage"] = en

    # 三阶段：每回合一张升级重锤，逐回合记录
    def count(rr: Run, card: str) -> int:
        return sum(
            1
            for p in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
            for x in rr.pile(p)
            if x[0] == card
        )

    r = Run("TEST_SUBJECT_BOSS", asc=asc, seed=1001, deck=BIG)
    rows = []
    for _ in range(40):
        if r.over:
            break
        m0 = r.mon(0)
        r.play_all(["BLUDGEON"], target=0)
        m1 = r.mon(0)
        w0, b0 = count(r, "WOUND"), count(r, "BURN")
        d = r.end_turn()
        m2 = r.mon(0)
        rows.append(
            {
                "hp_start": m0["hp"],
                "hp_after_play": m1["hp"],
                "dead_after_play": m1["dead"],
                "max_hp": m1["max_hp"],
                "powers_play": m1["powers"],
                "intent_move": m1["move"],
                "enemy_hp": m2["hp"],
                "enemy_max": m2["max_hp"],
                "powers_after": m2["powers"],
                "next": m2["move"],
                "hits": [
                    (h["dmg"], h["blocked"], h["hp_loss"]) for h in d["hits_on_player"]
                ],
                "wounds_added": count(r, "WOUND") - w0,
                "burns_added": count(r, "BURN") - b0,
                "phase": r.phase,
            }
        )
    o["phases"] = rows
    # 第一形态叠的力量与激怒，复活后是否保留
    r = Run(
        "TEST_SUBJECT_BOSS",
        asc=asc,
        seed=1001,
        deck=["BLUDGEON+"] * 6 + ["DEFEND_IRONCLAD"] * 3,
    )
    if r.can_play("DEFEND_IRONCLAD"):
        r.play("DEFEND_IRONCLAD")
    pre = r.mon(0)["powers"]
    r.end_turn()
    for _ in range(8):
        r.play_all(["BLUDGEON"], target=0)
        if r.mon(0)["dead"]:
            break
        r.end_turn()
    r.end_turn()
    o["revive_powers"] = {"before": pre, "after": r.mon(0)["powers"]}
    # 第二形态：疼痛戳刺（玩家未格挡的伤害塞伤口）
    return o


def obs_knights(asc: int) -> Record:
    o = base("KNIGHTS_ELITE", asc)
    deck = ["STRIKE_IRONCLAD+"] * 4 + ["DEFEND_IRONCLAD+"] * 3 + ["ANGER+"] * 3
    r = Run("KNIGHTS_ELITE", asc=asc, seed=1001, deck=deck)

    def cards(rr: Run) -> Record:
        w = rr.w
        return {
            p: [
                (
                    c["id"],
                    bool(c.get("upgraded")),
                    bool(c.get("ethereal")),
                    c.get("base_damage"),
                    c.get("base_block"),
                )
                for c in w["deck"][p]
            ]
            for p in ("hand", "draw_pile", "discard_pile")
        }

    states = [{"round": 1, "cards": cards(r), "pp": r.s["player"]["powers"]}]
    for t in range(2, 4):
        r.end_turn()
        states.append({"round": t, "cards": cards(r), "pp": r.s["player"]["powers"]})
    # 新生成的牌：愤怒把复制放进弃牌堆
    gen: Record = {}
    if r.can_play("ANGER"):
        d = r.play("ANGER", target=0)
        gen["anger"] = cards(r)["discard_pile"]
    o["debuffs"] = {"states": states, "generated": gen}
    # 回合结束时手里的牌（虚无）
    hand_before = r.hand()
    d = r.end_turn()
    o["ethereal_end"] = {
        "hand_before": hand_before,
        "exhausted": d["cards_added"].get("exhaust_pile", {}),
    }
    # 击杀幽灵骑士 / 魔法骑士后
    after: Record = {}
    for tgt in ("SpectralKnight", "MagiKnight"):
        rr = Run("KNIGHTS_ELITE", asc=asc, seed=1001, deck=["BLUDGEON+"] * 40)
        for _ in range(3):
            rr.end_turn()
        before = cards(rr)
        pp0 = rr.s["player"]["powers"]
        kill(rr, tgt, cards=("BLUDGEON",), max_turns=12)
        after[tgt] = {
            "pp_before": pp0,
            "pp_after": rr.s["player"]["powers"],
            "before": before,
            "after": cards(rr),
        }
    o["kill_effects"] = after
    return o


def obs_mecha(asc: int) -> Record:
    o = base("MECHA_KNIGHT_ELITE", asc)
    o["burn"] = hold_test("MECHA_KNIGHT_ELITE", asc, "BURN", 1, ["DEFEND_IRONCLAD"] * 6)
    r = Run("MECHA_KNIGHT_ELITE", asc=asc, seed=1001)
    rows = []
    for _ in range(6):
        d = r.end_turn()
        rows.append(
            {
                "did": d["mons"][0]["performed"],
                "cards": d["cards_added"],
                "hits": [(h["dealer"], h["dmg"]) for h in d["hits_on_player"]],
                "powers": r.mon(0)["powers"],
                "block": r.mon(0)["block"],
            }
        )
    o["run"] = rows
    return o


def obs_soul_nexus(asc: int) -> Record:
    o = base("SOUL_NEXUS_ELITE", asc, turns=14)
    many = []
    for seed in range(1001, 1013):
        c = cycle("SOUL_NEXUS_ELITE", asc, seed, 14)
        many.append([t["mons"][0]["performed"] for t in c["turns"]])
    o["many_seqs"] = many
    r = Run("SOUL_NEXUS_ELITE", asc=asc, seed=1001)
    for _ in range(14):
        mv = r.mon(0)["move"]
        d = r.end_turn()
        if mv == "DRAIN_LIFE_MOVE":
            o["drain"] = {
                "pp": d["player_powers"],
                "hits": [h["dmg"] for h in d["hits_on_player"]],
            }
            break
    return o


CASES: dict[str, Callable[[int], Record]] = {
    "CEREMONIAL_BEAST_BOSS": obs_ceremonial,
    "THE_KIN_BOSS": obs_kin,
    "VANTOM_BOSS": obs_vantom,
    "LAGAVULIN_MATRIARCH_BOSS": obs_lagavulin,
    "SOUL_FYSH_BOSS": obs_soul_fysh,
    "WATERFALL_GIANT_BOSS": obs_waterfall,
    "THE_INSATIABLE_BOSS": obs_insatiable,
    "KNOWLEDGE_DEMON_BOSS": obs_knowledge,
    "KAISER_CRAB_BOSS": obs_kaiser,
    "AEONGLASS_BOSS": obs_aeonglass,
    "QUEEN_BOSS": obs_queen,
    "TEST_SUBJECT_BOSS": obs_test_subject,
    "BYGONE_EFFIGY_ELITE": obs_bygone,
    "BYRDONIS_ELITE": obs_byrdonis,
    "PHROG_PARASITE_ELITE": obs_phrog,
    "PHANTASMAL_GARDENERS_ELITE": obs_phantasmal,
    "SKULKING_COLONY_ELITE": obs_skulking,
    "TERROR_EEL_ELITE": obs_terror_eel,
    "DECIMILLIPEDE_ELITE": obs_decimillipede,
    "ENTOMANCER_ELITE": obs_entomancer,
    "INFESTED_PRISMS_ELITE": obs_prism,
    "KNIGHTS_ELITE": obs_knights,
    "MECHA_KNIGHT_ELITE": obs_mecha,
    "SOUL_NEXUS_ELITE": obs_soul_nexus,
}


def run_case(args: tuple[str, int]) -> tuple[str, int, Record]:
    enc, asc = args
    try:
        return enc, asc, CASES[enc](asc)
    except Exception as exc:  # noqa: BLE001 - 记录失败，交由汇总报错
        import traceback

        return (
            enc,
            asc,
            {
                "error": f"{type(exc).__name__}: {exc}",
                "tb": traceback.format_exc()[-2000:],
            },
        )
