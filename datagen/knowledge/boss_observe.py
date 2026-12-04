"""首领／精英机制的原生观测工具（v0.111.0）。

一律用 ``build_scenario_state`` 原生建局（遭遇、牌组、遗物、药水、进阶），之后只走合法动作；
不经 ``state_to_dict→state_from_dict`` 重建（见 log/状态重建失真审计.md）。

- :class:`Run`：一场原生战斗。``play``／``end_turn``／``potion`` 走合法动作，每步返回前后差分
  （玩家生命、格挡、能量、能力，各牌堆增减与耗能，敌人生命、上限、格挡、能力、招式、死亡／逃离、新出现的生物），
  并按伤害追踪统计每个敌人的出手段数与伤害。
- :func:`cycle`：玩家只结束回合，记录每回合每个敌人执行的招式与回合差分，用于行动循环与招式效果核对。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import sts2_rs

ENGINE: Any = sts2_rs
Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.111.0"
TERMINAL = {"Victory", "Defeat"}
PILES = ("hand", "draw_pile", "discard_pile", "exhaust_pile")


class ProbeError(RuntimeError):
    """动作不合法或局面达不到；结论不得记为通过。"""


def cid(wire_id: str) -> str:
    for suf in ("_CARD", "_STATUS"):
        if wire_id.endswith(suf):
            return wire_id[: -len(suf)]
    return wire_id


_REG: set[str] = set()


def reg_name(card: str) -> str:
    up = card.endswith("+")
    c = card.rstrip("+")
    if not _REG:
        _REG.update(ENGINE.list_registry_names("card"))
    if c not in _REG:
        for suf in ("_CARD", "_STATUS"):
            if c + suf in _REG:
                c = c + suf
                break
    return f"{c}+1" if up else c


def powers_of(owner: Record) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in owner.get("powers", []):
        out[p["name"]] = out.get(p["name"], 0) + p["amount"]
    return out


def card_cost(c: Record) -> int:
    v = c.get("cost_override")
    return int(v if v is not None else c.get("base_cost", 0))


def snap(w: Record) -> Record:
    """战斗状态的紧凑快照（只含玩家可见量与引擎实值）。"""
    return {
        "round": w.get("round"),
        "phase": w["phase"],
        "player": {
            "hp": w["player"]["hp"],
            "max_hp": w["player"]["max_hp"],
            "block": w["player"]["block"],
            "energy": w["player"]["energy"],
            "powers": powers_of(w["player"]),
        },
        "piles": {
            p: [
                (cid(c["id"]), bool(c.get("upgraded")), card_cost(c))
                for c in w["deck"].get(p, [])
            ]
            for p in PILES
        },
        "mons": [
            {
                "uid": m["uid"],
                "kind": m["kind"],
                "hp": m["hp"],
                "max_hp": m["max_hp"],
                "block": m["block"],
                "powers": powers_of(m),
                "move": m.get("move_state"),
                "dead": bool(m.get("is_dead")) or m["hp"] <= 0,
                "escaped": bool(m.get("is_escaped")),
                "log": list((m.get("ai") or {}).get("log") or []),
                "intents": [
                    {
                        k: i.get(k)
                        for k in ("kind", "amount", "times", "effective_amount")
                    }
                    for i in m.get("intents", [])
                ],
            }
            for m in w["encounter"]
        ],
    }


def _pdelta(a: dict[str, int], b: dict[str, int]) -> dict[str, tuple[int, int]]:
    return {
        k: (a.get(k, 0), b.get(k, 0))
        for k in sorted(set(a) | set(b))
        if a.get(k, 0) != b.get(k, 0)
    }


def diff(a: Record, b: Record) -> Record:
    out: Record = {
        "player_hp": b["player"]["hp"] - a["player"]["hp"],
        "player_block": (a["player"]["block"], b["player"]["block"]),
        "player_energy": (a["player"]["energy"], b["player"]["energy"]),
        "player_powers": _pdelta(a["player"]["powers"], b["player"]["powers"]),
        "cards_added": {},
        "cards_removed": {},
        "phase": b["phase"],
    }
    for p in PILES:
        ca = Counter(x[0] for x in a["piles"][p])
        cb = Counter(x[0] for x in b["piles"][p])
        if cb - ca:
            out["cards_added"][p] = dict(cb - ca)
        if ca - cb:
            out["cards_removed"][p] = dict(ca - cb)
    ma = {m["uid"]: m for m in a["mons"]}
    mons = []
    for m in b["mons"]:
        o = ma.get(m["uid"])
        if o is None:
            mons.append(
                {
                    "uid": m["uid"],
                    "kind": m["kind"],
                    "new": True,
                    "hp": m["hp"],
                    "max_hp": m["max_hp"],
                    "powers": m["powers"],
                    "move": m["move"],
                }
            )
            continue
        mons.append(
            {
                "uid": m["uid"],
                "kind": m["kind"],
                "hp": (o["hp"], m["hp"]),
                "max_hp": (o["max_hp"], m["max_hp"]),
                "block": (o["block"], m["block"]),
                "powers": _pdelta(o["powers"], m["powers"]),
                "performed": o["move"],
                "next": m["move"],
                "dead": (o["dead"], m["dead"]),
                "escaped": (o["escaped"], m["escaped"]),
            }
        )
    out["mons"] = mons
    return out


# 本进程里自上次出题以来走过动作的对局（手工题把它们的动作轨迹交给 replay_steps 重放出逐步日志）。
TOUCHED: list[Run] = []


# 最近一次建局的角色：手工题题面里出现“打击／防御”时据此交代是哪个角色的牌（各角色同名牌数值相同，但题面要交代前提）。
CURRENT: dict[str, str] = {"character": "Ironclad"}


def with_character(q: str) -> str:
    """题面提到打击／防御而没说角色时，在开头交代角色（取最近一次建局的角色，按 id 从术语表取名）。"""
    from datagen.knowledge import terminology as T

    if not re.search(r"打击|防御", q):
        return q
    names = [T.character_name(c) for c in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER")]
    if any(n in q for n in names):
        return q
    who = T.character_name(CURRENT["character"])
    m = re.match(r"^(实战局面：)?(进阶\d+)(，|开局，)", q)
    if m:
        return q[: m.end()] + f"你是{who}，" + q[m.end():]
    return f"你是{who}。" + q


class Run:
    """一场原生战斗：只走合法动作。"""

    def __init__(
        self,
        encounter: str,
        *,
        asc: int = 0,
        seed: int = 1000,
        deck: Iterable[str] = ("DEFEND_IRONCLAD",) * 10,
        character: str = "Ironclad",
        relics: Iterable[str] = (),
        potions: Iterable[str] = (),
        hp: int = 9999,
        monsters: Iterable[str] | None = None,
        choose: Callable[[Record, list[Record]], Record] | None = None,
    ) -> None:
        if seed < 20:
            raise ProbeError("评测保留种子0—19不得用于观测")
        kw: Record = {
            "seed": seed,
            "character": character,
            "deck": [reg_name(c) for c in deck],
            "hp": hp,
            "max_hp": hp,
            "relics": list(relics),
            "encounter": encounter,
            "ascension": asc,
            "potions": list(potions),
            "game_version": VERSION,
        }
        if monsters is not None:
            kw["monsters"] = list(monsters)
        self.cs = ENGINE.build_scenario_state(**kw)
        CURRENT["character"] = character
        if self.w["game_version"] != VERSION:
            raise ProbeError("版本不是 v0.111.0")
        self.encounter = encounter
        self.asc = asc
        self.seed = seed
        self.choose_fn = choose
        self.choices: list[Record] = []
        self.history: list[Record] = []
        self.start = snap(self.w)
        self.init_kw = kw
        self.trail: list[Record] = []

    # ---------- 观测 ----------
    @property
    def w(self) -> Record:
        return ENGINE.state_to_dict(self.cs)

    @property
    def s(self) -> Record:
        return snap(self.w)

    @property
    def phase(self) -> str:
        return self.w["phase"]

    @property
    def over(self) -> bool:
        return self.phase in TERMINAL

    def hand(self) -> list[str]:
        return [cid(c["id"]) for c in self.w["deck"]["hand"]]

    def pile(self, p: str) -> list[tuple[str, bool, int]]:
        return self.s["piles"][p]

    def mon(self, key: int | str = 0, nth: int = 0) -> Record:
        mons = self.s["mons"]
        if isinstance(key, int):
            return mons[key]
        hits = [m for m in mons if m["kind"] == key]
        if len(hits) <= nth:
            raise ProbeError(f"没有第{nth}个{key}")
        return hits[nth]

    def index(self, key: int | str, nth: int = 0) -> int:
        if isinstance(key, int):
            return key
        uid = self.mon(key, nth)["uid"]
        return [m["uid"] for m in self.s["mons"]].index(uid)

    def alive(self) -> list[Record]:
        return [m for m in self.s["mons"] if not m["dead"] and not m["escaped"]]

    def telegraph(self) -> list[list[Record]]:
        return self.cs.telegraph()

    def power(self, name: str, who: int | str = "player") -> int:
        if who == "player":
            return self.s["player"]["powers"].get(name, 0)
        return self.mon(who)["powers"].get(name, 0)

    # ---------- 动作 ----------
    def _resolve(self) -> None:
        for _ in range(20):
            pc = self.cs.pending_choice()
            if not pc:
                return
            legal = [a for a in self.cs.legal_actions() if a["action"] == "choose"]
            if not legal:
                return
            pick = self.choose_fn(pc, legal) if self.choose_fn else legal[0]
            self.choices.append(
                {"round": self.w.get("round"), "pending": pc, "picked": pick}
            )
            self.cs.apply_step(pick)
            self.trail.append({"kind": "choose", "action": dict(pick)})

    def _step(self, action: Record, kind: str, label: str) -> Record:
        a = self.s
        ENGINE.set_damage_trace(True)
        ENGINE.take_damage_trace()
        self.trail.append({"kind": kind, "action": dict(action)})
        if self in TOUCHED:
            TOUCHED.remove(self)
        TOUCHED.append(self)
        try:
            self.cs.apply_step(action)
            self._resolve()
            trace = list(ENGINE.take_damage_trace())
        finally:
            ENGINE.set_damage_trace(False)
        b = self.s
        d = diff(a, b)
        d["kind"] = kind
        d["label"] = label
        d["hits_on_player"] = [
            {
                "dealer": t.get("dealer"),
                "dmg": t.get("final_damage"),
                "blocked": t.get("blocked"),
                "hp_loss": t.get("hp_loss"),
            }
            for t in trace
            if t.get("target_id") == "player"
        ]
        d["hits_on_enemies"] = [
            {
                "uid": t.get("target_uid"),
                "dmg": t.get("final_damage"),
                "blocked": t.get("blocked"),
                "hp_loss": t.get("hp_loss"),
                "source": t.get("source"),
            }
            for t in trace
            if t.get("target_id") != "player"
        ]
        d["before"] = a
        d["after"] = b
        self.history.append(d)
        return d

    def can_play(self, card: str) -> bool:
        c = card.rstrip("+")
        hand = self.w["deck"]["hand"]
        idx = {i for i, x in enumerate(hand) if cid(x["id"]) == c}
        return any(
            a["action"] == "play" and a["card_index"] in idx
            for a in self.cs.legal_actions()
        )

    def play(
        self, card: str, target: int | str | None = None, nth_target: int = 0
    ) -> Record:
        c = card.rstrip("+")
        up = card.endswith("+")
        hand = self.w["deck"]["hand"]
        idxs = [
            i
            for i, x in enumerate(hand)
            if cid(x["id"]) == c and (not up or x.get("upgraded"))
        ]
        idxs.sort(key=lambda i: card_cost(hand[i]))
        legal = [
            a
            for a in self.cs.legal_actions()
            if a["action"] == "play" and a["card_index"] in idxs
        ]
        legal.sort(key=lambda a: idxs.index(a["card_index"]))
        if not legal:
            raise ProbeError(
                f"{card}不可打出；手牌={self.hand()} 能量={self.w['player']['energy']}"
            )
        if target is not None:
            ti = self.index(target, nth_target)
            legal = [a for a in legal if a.get("target_index") == ti] or legal
        return self._step(legal[0], "play", card)

    def end_turn(self) -> Record:
        legal = [a for a in self.cs.legal_actions() if a["action"] == "end_turn"]
        if not legal and self.over:
            s = self.s
            d = diff(s, s)
            d.update(
                kind="noop",
                label="over",
                hits_on_player=[],
                hits_on_enemies=[],
                before=s,
                after=s,
            )
            for m in d["mons"]:
                m["performed"] = None
            return d
        if not legal:
            raise ProbeError(f"不能结束回合：{self.cs.legal_actions()[:3]}")
        return self._step(legal[0], "end_turn", "end_turn")

    def potion(self, slot: int = 0, target: int | str | None = None) -> Record:
        legal = [
            a
            for a in self.cs.legal_actions()
            if a["action"] in {"potion", "drink_potion"} and a.get("slot") == slot
        ]
        if target is not None:
            ti = self.index(target)
            legal = [a for a in legal if a.get("target_index") == ti] or legal
        if not legal:
            raise ProbeError("药水不可用")
        return self._step(legal[0], "potion", f"potion{slot}")

    def clone(self) -> Run:
        r = object.__new__(Run)
        r.__dict__.update(self.__dict__)
        r.cs = self.cs.clone()
        r.history = list(self.history)
        r.trail = list(self.trail)
        r.choices = list(self.choices)
        return r

    def play_all(
        self, cards: Iterable[str], target: int | str | None = None, limit: int = 12
    ) -> list[Record]:
        """按顺序尝试打出可打出的指定牌，直到能量或手牌不够。"""
        out = []
        for _ in range(limit):
            if self.over:
                break
            pick = next((c for c in cards if self.can_play(c)), None)
            if pick is None:
                break
            tgt = target
            if tgt is not None and isinstance(tgt, int) and tgt >= len(self.s["mons"]):
                tgt = None
            out.append(self.play(pick, target=tgt))
        return out


def cycle(encounter: str, asc: int, seed: int, turns: int = 12, **kw: Any) -> Record:
    """玩家只结束回合：每回合每个敌人执行的招式与回合差分。"""
    r = Run(encounter, asc=asc, seed=seed, **kw)
    rows = []
    for _ in range(turns):
        if r.over:
            break
        tele = r.telegraph()
        d = r.end_turn()
        d["telegraph"] = tele
        rows.append(d)
    return {
        "encounter": encounter,
        "asc": asc,
        "seed": seed,
        "start": r.start,
        "turns": rows,
        "choices": r.choices,
    }


def encounters(room: str) -> list[str]:
    rows = json.loads((ROOT / f"gamedb/{VERSION}/encounters.json").read_text())
    return sorted(r["id"] for r in rows if r["zhs"]["room_type"] == room)


def _segments(hits: list[Record]) -> list[tuple[str, list[int]]]:
    """伤害追踪按出手者分段（敌人按站位顺序依次行动）。"""
    out: list[tuple[str, list[int]]] = []
    for h in hits:
        dealer = (h.get("dealer") or "").removeprefix("enemy:")
        if out and out[-1][0] == dealer:
            out[-1][1].append(h["dmg"])
        else:
            out.append((dealer, [h["dmg"]]))
    return out


def _total_new(a: Record, b: Record) -> dict[str, int]:
    ca = Counter(x[0] for p in PILES for x in a["piles"][p])
    cb = Counter(x[0] for p in PILES for x in b["piles"][p])
    return {k: v for k, v in (cb - ca).items()}


def move_profiles(
    encounter: str, asc: int, seeds: Iterable[int], turns: int = 12, **kw: Any
) -> Record:
    """玩家只结束回合时，每个敌人每个招式的实际效果（取每个招式首次干净出现的那一回合）。

    - hits：该敌人本回合对玩家的各段伤害；str_before：出手前力量（伤害减去力量即基础值）；
    - player_powers：玩家能力变化（只在该回合唯一一个有减益意图的敌人上归因）；
    - cards：塞入的牌（牌堆→张数）；self_block／self_powers／heal：对自身；ally_powers：对同伴。
    同种敌人有多只时伤害按站位顺序分段归因。
    """
    prof: dict[tuple[str, str], Record] = {}
    seqs: dict[str, list[list[str]]] = {}
    for seed in seeds:
        c = cycle(encounter, asc, seed, turns, **kw)
        per_kind_seq: dict[str, list[str]] = {}
        for t in c["turns"]:
            acting = [
                m
                for m in t["mons"]
                if not m.get("new") and not m["dead"][0] and not m["escaped"][0]
            ]
            segs = _segments(t["hits_on_player"])
            debuffers = []
            for m, tele in zip(acting, t["telegraph"], strict=False):
                if any(
                    i.get("kind") in ("Debuff", "DebuffStrong", "StatusCard")
                    for i in tele
                ):
                    debuffers.append(m["uid"])
            for k, m in enumerate(acting):
                key = f"{m['kind']}#{k}"
                per_kind_seq.setdefault(key, []).append(m["performed"])
                pk = (m["kind"], m["performed"])
                hits: list[int] = []
                if segs and segs[0][0] == m["kind"]:
                    same = [x for x in acting if x["kind"] == m["kind"]]
                    if len(same) == 1:
                        hits = segs.pop(0)[1]
                    else:
                        hits = segs.pop(0)[1] if len(acting) == len(same) else []
                str_before = t["before"]["mons"][
                    [x["uid"] for x in t["before"]["mons"]].index(m["uid"])
                ]["powers"].get("STRENGTH", 0)
                rec = {
                    "hits": hits,
                    "str_before": str_before,
                    "self_block": max(m["block"][1], 0),
                    "self_powers": {p: v for p, v in m["powers"].items()},
                    "heal": m["hp"][1] - m["hp"][0],
                    "player_powers": t["player_powers"]
                    if debuffers == [m["uid"]]
                    else None,
                    "cards": {
                        p: {c_: n for c_, n in cs.items() if c_ != "DEFEND_IRONCLAD"}
                        for p, cs in t["cards_added"].items()
                    }
                    if (debuffers == [m["uid"]] or len(acting) == 1)
                    else None,
                    "ally_powers": {
                        x["kind"]: x["powers"]
                        for x in acting
                        if x["uid"] != m["uid"] and x["powers"]
                    },
                    "cards_total": _total_new(t["before"], t["after"])
                    if (debuffers == [m["uid"]] or len(acting) == 1)
                    else None,
                    "telegraph": t["telegraph"][k] if k < len(t["telegraph"]) else [],
                    "seed": seed,
                    "round": t["before"]["round"],
                }
                old = prof.get(pk)
                clean = not t["before"]["player"]["powers"]
                if old is None or (clean and not old.get("_clean")):
                    rec["_clean"] = clean
                    prof[pk] = rec
        for key, sq in per_kind_seq.items():
            seqs.setdefault(key, []).append(sq)
    return {
        "profiles": {f"{k}|{m}": v for (k, m), v in prof.items()},
        "sequences": seqs,
    }


# ---------------------------------------------------------------- 逐步日志：按动作轨迹在 RunManager 里重放


def replay_spec(r: Run) -> Record:
    """出题这一刻的重放规格：建局参数、动作轨迹、此刻的关键状态（用于核对重放是否一致）。"""
    s = r.s
    return {
        "init": dict(r.init_kw),
        "encounter": r.encounter,
        "trail": [dict(x) for x in r.trail],
        "check": {
            "hp": s["player"]["hp"],
            "block": s["player"]["block"],
            "mons": [(m["hp"], m["dead"]) for m in s["mons"]],
            "phase": s["phase"],
        },
    }


def _rm_action(step: Record, legal: list[Record]) -> Record | None:
    a = step["action"]
    k = a.get("action")
    if k == "play":
        want = {"action": "play_card", "hand_idx": a.get("card_index"), "target_index": a.get("target_index")}
    elif k == "end_turn":
        want = {"action": "end_turn"}
    elif k in ("potion", "drink_potion"):
        want = {"action": "drink_potion", "potion_slot": a.get("slot"), "target_index": a.get("target_index")}
    elif k == "choose":
        sel = a.get("selection") or [a.get("option", 0)]
        want = {"action": "combat_resolve_choice", "option": sel[0] if sel else 0}
    else:
        return None
    for x in legal:
        if all(x.get(kk) == vv for kk, vv in want.items()):
            return x
    return None


def replay_steps(spec: Record, max_lines: int = 40) -> tuple[list[str], bool]:
    """在 RunManager（战斗日志打开）里按轨迹重放，返回最后一个回合（含结束回合）的逐步叙述；
    重放后的关键状态与原局面不一致时返回 ([], False)。"""
    from datagen.knowledge.gold_v1_names import Names

    kw = dict(spec["init"])
    cs = ENGINE.build_scenario_state(**kw)
    room = {"Boss": "boss", "Elite": "elite"}.get(
        next(
            (
                e["zhs"]["room_type"]
                for e in json.loads((ROOT / f"gamedb/{VERSION}/encounters.json").read_text())
                if e["id"] == spec["encounter"]
            ),
            "Monster",
        ),
        "monster",
    )
    rm = ENGINE.RunManager(seed=kw["seed"], character=kw["character"], ascension_level=kw["ascension"], game_version=VERSION, neow_start=False)
    rm.debug_enter_combat(cs, room)
    rm.set_record_combat_log(True)
    per_step: list[tuple[str, list[Record]]] = []
    for step in spec["trail"]:
        legal = list(rm.available_actions())
        act = _rm_action(step, legal)
        if act is None:
            return [], False
        m = len(rm.combat_log())
        rm.take_action(act)
        rows = list(rm.combat_log())[m:] if rm.combat_state() is not None else []
        per_step.append((step["kind"], rows))
    c = rm.combat_state()
    chk = spec["check"]
    if c is not None:
        w = ENGINE.state_to_dict(c)
        got = {
            "hp": w["player"]["hp"],
            "block": w["player"]["block"],
            "mons": [(m["hp"], bool(m.get("is_dead")) or m["hp"] <= 0) for m in w["encounter"]],
        }
        if got["hp"] != chk["hp"] or got["block"] != chk["block"] or [tuple(x) for x in got["mons"]] != [tuple(x) for x in chk["mons"]]:
            return [], False
    elif chk["phase"] not in TERMINAL:
        return [], False
    # 最后一个回合：上一个“结束回合”之后的动作，加上末尾的结束回合
    ends = [i for i, (k, _) in enumerate(per_step) if k == "end_turn"]
    last_end = len(per_step) - 1 if per_step and per_step[-1][0] == "end_turn" else None
    prev = [i for i in ends if last_end is None or i < last_end]
    start = prev[-1] + 1 if prev else 0
    n = Names()
    lines: list[str] = []
    for _k, rows in per_step[start:]:
        for r in rows:
            try:
                x = n.line(r)
            except KeyError:
                x = None
            if x:
                lines.append(x)
    while lines and lines[-1].startswith("抽到"):
        lines.pop()  # 下个回合开始的抽牌与本题无关
    skipped = sum(1 for k, _ in per_step[:start] if k == "end_turn")
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
        skipped = max(skipped, 1)
    if skipped:
        lines.insert(0, f"（前面{skipped}个回合的过程略）")
    return lines, True
