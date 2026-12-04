"""机制断言引擎实证的夹具与观测工具。

夹具只通过公开绑定建立：`build_scenario_state` 以 v0.111.0 创建原生战斗，
需要精确牌堆／状态时再用 `state_to_dict`→编辑→`state_from_dict` 重建；之后
状态只由合法动作改变，观测一律读 `state_to_dict` 与伤害追踪。不读取断言文本。
评测保留种子 0—19 不用于夹具，默认种子从 1000 起。
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sts2_rs as _engine

ENGINE: Any = _engine
VERSION = "v0.111.0"
Record = dict[str, Any]
FIRST_SEED = 1000
PILES = ("hand", "draw_pile", "discard_pile", "exhaust_pile")


class FixtureError(RuntimeError):
    """夹具无法按要求建立或动作不合法；结论不得记为通过或不符。"""


class NeedsNativeFixture(FixtureError):
    """局面含状态重建失真实体：拒绝经 state_from_dict 重建，需原生建局并用合法动作推进。"""


ROUNDTRIP_AUDIT = (
    Path(__file__).resolve().parents[3] / "data/knowledge/v0/roundtrip_audit.json"
)
# 只在簿记字段上不同、三回合内不影响结果的差分路径（见 log/状态重建失真审计.md）。
_BOOKKEEPING = ("ethereal_this_combat",)


def _bookkeeping_only(paths: list[str]) -> bool:
    return all(
        any(b in p for b in _BOOKKEEPING) or p.endswith(".combat_vars") for p in paths
    )


_LOSSY: dict[str, frozenset[str]] = {}


def lossy_entities() -> dict[str, frozenset[str]]:
    """``audit_roundtrip`` 结果中影响行为的失真实体：卡牌 id、敌人 kind、能力名。

    簿记差分（重建后多出 ``combat_vars={'ethereal_this_combat':…}``）不计。审计文件缺失时报错，
    不静默放行；升级模拟器后重跑 ``uv run python -m datagen.knowledge.audit_roundtrip``。
    """
    if _LOSSY:
        return _LOSSY
    rows = json.loads(ROUNDTRIP_AUDIT.read_text())
    cards: set[str] = set()
    monsters: set[str] = set()
    for r in rows:
        if r.get("status") != "diverged":
            continue
        paths = [p for ps in (r.get("diverged") or {}).values() for p in ps]
        if _bookkeeping_only(paths):
            continue
        if r["kind"] == "card":
            cards.add(r["entity"])
        elif r["kind"] == "monster":
            monsters.add(r["entity"])
    # 失真卡牌留下的同名能力（吞噬生命、紧追不放、追踪之刃）在重建后同样失真。
    _LOSSY.update(
        cards=frozenset(cards), monsters=frozenset(monsters), powers=frozenset(cards)
    )
    return _LOSSY


def lossy_hits(d: Record) -> list[str]:
    """状态字典中出现的失真实体（牌堆、能力、敌人）。"""
    lossy = lossy_entities()
    hits: set[str] = set()
    for pile in (*PILES, "play_pile"):
        for c in d.get("deck", {}).get(pile, []) or []:
            if cid(str(c.get("id"))) in lossy["cards"]:
                hits.add(cid(str(c["id"])))
    for p in d.get("player", {}).get("powers", []) or []:
        if p.get("name") in lossy["powers"]:
            hits.add(str(p["name"]))
    for m in d.get("encounter", []) or []:
        if m.get("kind") in lossy["monsters"]:
            hits.add(str(m["kind"]))
        for p in m.get("powers", []) or []:
            if p.get("name") in lossy["powers"]:
                hits.add(str(p["name"]))
    return sorted(hits)


def safe_state_from_dict(d: Record) -> Any:
    """统一的安全重建入口：局面含 ``lossy_entities`` 中的实体就拒绝重建（需原生夹具）。"""
    hits = lossy_hits(d)
    if hits:
        raise NeedsNativeFixture(
            f"局面含状态重建失真实体{hits}，需原生夹具（见 log/状态重建失真审计.md）"
        )
    return ENGINE.state_from_dict(d)


def _norm(card: str) -> tuple[str, bool]:
    if card.endswith("+"):
        return card[:-1], True
    return card, False


_REG: set[str] = set()


def cid(wire_id: str) -> str:
    """引擎卡牌 id 去掉与能力同名时附加的 _CARD/_STATUS 后缀，与 gamedb 对齐。"""
    for suf in ("_CARD", "_STATUS"):
        if wire_id.endswith(suf):
            return wire_id[: -len(suf)]
    return wire_id


def reg_name(card_id: str) -> str:
    if not _REG:
        _REG.update(ENGINE.list_registry_names("card"))
    if card_id in _REG:
        return card_id
    for suf in ("_CARD", "_STATUS"):
        if card_id + suf in _REG:
            return card_id + suf
    return card_id


def _build_name(card: str) -> str:
    c, up = _norm(card)
    c = reg_name(c)
    return f"{c}+1" if up else c


@dataclass
class Result:
    """单条断言的检查结果。"""

    verdict: str  # pass / fail / unverifiable / untestable
    fixture: str = ""
    observed: Record = field(default_factory=dict)
    note: str = ""
    reason_kind: str = ""


def passed(fixture: str, observed: Record, note: str = "") -> Result:
    return Result("pass", fixture, observed, note)


def failed(fixture: str, observed: Record, note: str) -> Result:
    return Result("fail", fixture, observed, note)


def partial(
    res: Result, missing: str, kind: str = "绑定未暴露所需状态或无法构造所需前提"
) -> Result:
    """可构造的分句已实证，但仍有分句无法构造：通过的结果降为无法实证；不符保持不符。"""
    if res.verdict != "pass":
        return res
    return Result(
        "unverifiable",
        res.fixture,
        res.observed,
        f"部分分句已实证，以下分句无法构造：{missing}",
        kind,
    )


def verdict(
    ok: bool, fixture: str, observed: Record, fail_note: str, note: str = ""
) -> Result:
    return (
        passed(fixture, observed, note) if ok else failed(fixture, observed, fail_note)
    )


class Fx:
    """一个可执行的战斗夹具。"""

    def __init__(self, cs: Any, desc: str) -> None:
        self.cs = cs
        self.desc = desc
        self.log: list[Record] = []

    # ---------- 构造 ----------
    @classmethod
    def new(
        cls,
        character: str = "Ironclad",
        *,
        hand: Iterable[str] = (),
        draw: Iterable[str] = (),
        discard: Iterable[str] = (),
        exhaust: Iterable[str] = (),
        relics: Iterable[str] = (),
        monsters: Iterable[str] | None = None,
        encounter: str = "NIBBITS_WEAK",
        hp: int = 80,
        max_hp: int | None = None,
        seed: int = FIRST_SEED,
        potions: Iterable[str] = (),
        potion_slots: int | None = None,
        ascension: int = 0,
        energy: int | None = None,
        player_powers: dict[str, int] | None = None,
        enemy_powers: list[dict[str, int]] | None = None,
        enemy_hp: list[int] | None = None,
        enemy_block: list[int] | None = None,
        player_block: int | None = None,
        gold: int | None = None,
        edit: Callable[[Record], object] | None = None,
        raw: bool = False,
    ) -> Fx:
        if seed < 20:
            raise FixtureError("评测保留种子0—19不得用于夹具")
        hand, draw, discard, exhaust = (list(x) for x in (hand, draw, discard, exhaust))
        deck = hand + draw + discard + exhaust
        if not deck:
            deck = ["STRIKE_IRONCLAD"]
        kwargs: Record = {
            "seed": seed,
            "character": character,
            "deck": [_build_name(c) for c in deck],
            "hp": hp,
            "max_hp": max_hp if max_hp is not None else max(hp, 80),
            "relics": list(relics),
            "encounter": encounter,
            "ascension": ascension,
            "potions": list(potions),
            "game_version": VERSION,
        }
        if monsters is not None:
            kwargs["monsters"] = list(monsters)
        if potion_slots is not None:
            kwargs["potion_slots"] = potion_slots
        try:
            cs = ENGINE.build_scenario_state(**kwargs)
        except (ValueError, TypeError) as exc:
            raise FixtureError(f"场景构造失败：{exc}") from exc
        desc = (
            f"{character} seed={seed} 遗物={list(relics)} 敌人={kwargs.get('monsters', encounter)}"
            f" 手牌={hand} 抽牌堆(顶在前)={draw} 弃牌堆={discard} 消耗堆={exhaust}"
        )
        if raw:
            return cls(cs, desc + "（原生开局，未重排）")
        d = ENGINE.state_to_dict(cs)
        pool = [c for p in PILES for c in d["deck"][p]]
        for p in PILES:
            d["deck"][p] = []
        for pile, cards in zip(PILES, (hand, draw, discard, exhaust), strict=True):
            for name in cards:
                card_id, up = _norm(name)
                idx = next(
                    (
                        i
                        for i, c in enumerate(pool)
                        if cid(c["id"]) == card_id and bool(c.get("upgraded")) == up
                    ),
                    None,
                )
                if idx is None:
                    raise FixtureError(f"牌{name}未能放入{pile}")
                d["deck"][pile].append(pool.pop(idx))
        for m in d["encounter"]:
            # 只做空行动的木偶敌人默认3回合后结束战斗；多回合观察时延长到99回合
            for p in m["powers"]:
                if p["name"] == "BATTLEWORN_DUMMY_TIME_LIMIT":
                    p["amount"] = 99
        if energy is not None:
            d["player"]["energy"] = energy
        if player_block is not None:
            d["player"]["block"] = player_block
        if gold is not None:
            d["player"]["gold"] = gold
        for name, amount in (player_powers or {}).items():
            d["player"]["powers"].append({"name": name, "amount": amount})
        for i, powers in enumerate(enemy_powers or []):
            for name, amount in powers.items():
                d["encounter"][i]["powers"].append({"name": name, "amount": amount})
        for i, v in enumerate(enemy_hp or []):
            d["encounter"][i]["max_hp"] = max(v, d["encounter"][i]["max_hp"])
            d["encounter"][i]["hp"] = v
        for i, v in enumerate(enemy_block or []):
            d["encounter"][i]["block"] = v
        if edit is not None:
            edit(d)
        try:
            cs2 = safe_state_from_dict(d)
        except NeedsNativeFixture:
            raise
        except Exception as exc:
            raise FixtureError(f"状态重建失败：{type(exc).__name__}: {exc}") from exc
        extra = []
        if player_powers:
            extra.append(f"玩家状态={player_powers}")
        if enemy_powers:
            extra.append(f"敌人状态={enemy_powers}")
        if enemy_hp:
            extra.append(f"敌人生命={enemy_hp}")
        if enemy_block:
            extra.append(f"敌人格挡={enemy_block}")
        if energy is not None:
            extra.append(f"能量={energy}")
        if player_block is not None:
            extra.append(f"玩家格挡={player_block}")
        if gold is not None:
            extra.append(f"金币={gold}")
        return cls(cs2, desc + (" " + " ".join(extra) if extra else ""))

    def clone(self) -> Fx:
        f = Fx(self.cs.clone(), self.desc)
        f.log = list(self.log)
        return f

    def rebuild(self, edit: Callable[[Record], object]) -> None:
        d = self.w
        edit(d)
        try:
            self.cs = safe_state_from_dict(d)
        except NeedsNativeFixture:
            raise
        except Exception as exc:
            raise FixtureError(f"状态重建失败：{type(exc).__name__}: {exc}") from exc

    # ---------- 观测 ----------
    @property
    def w(self) -> Record:
        return ENGINE.state_to_dict(self.cs)

    def ids(self, pile: str = "hand") -> list[str]:
        return [cid(c["id"]) for c in self.w["deck"][pile]]

    def cards(self, pile: str = "hand") -> list[Record]:
        return [{**c, "id": cid(c["id"])} for c in self.w["deck"][pile]]

    def all_cards(self) -> list[tuple[str, Record]]:
        w = self.w
        return [
            (p, {**c, "id": cid(c["id"])})
            for p in (*PILES, "play_pile")
            for c in w["deck"].get(p, [])
        ]

    def power(self, name: str, who: int | str = "player") -> int:
        w = self.w
        owner = w["player"] if who == "player" else w["encounter"][int(who)]
        return sum(p["amount"] for p in owner.get("powers", []) if p["name"] == name)

    def powers(self, who: int | str = "player") -> dict[str, int]:
        w = self.w
        owner = w["player"] if who == "player" else w["encounter"][int(who)]
        out: dict[str, int] = {}
        for p in owner.get("powers", []):
            out[p["name"]] = out.get(p["name"], 0) + p["amount"]
        return out

    def ehp(self, i: int = 0) -> int:
        return self.w["encounter"][i]["hp"]

    def eblock(self, i: int = 0) -> int:
        return self.w["encounter"][i]["block"]

    @property
    def player(self) -> Record:
        return self.w["player"]

    def pending(self) -> Record | None:
        return self.cs.pending_choice()

    @property
    def phase(self) -> str:
        return self.w["phase"]

    # ---------- 动作 ----------
    def _apply(self, action: Record) -> str:
        res = self.cs.apply_step(action)
        self.log.append({"action": action, "result": res})
        return res

    def play(
        self,
        card: str,
        target: int | None = 0,
        occ: int = 0,
        ally: int | None = None,
    ) -> str:
        card_id, up = _norm(card)
        hand = self.w["deck"]["hand"]
        idxs = [
            i
            for i, c in enumerate(hand)
            if cid(c["id"]) == card_id and (not up or c.get("upgraded"))
        ]
        if len(idxs) <= occ:
            raise FixtureError(
                f"手牌中没有可打出的{card}（第{occ}张）；手牌={[c['id'] for c in hand]}"
            )
        index = idxs[occ]
        legal = [
            a
            for a in self.cs.legal_actions()
            if a["action"] == "play" and a["card_index"] == index
        ]
        if not legal:
            raise FixtureError(f"{card}当前不可打出")
        if ally is not None:
            legal = [a for a in legal if a.get("ally_index") == ally]
        elif len(legal) > 1:
            legal = [a for a in legal if a.get("target_index") == target]
        if len(legal) != 1:
            raise FixtureError(f"{card}合法打出匹配{len(legal)}项")
        return self._apply(legal[0])

    def can_play(self, card: str) -> bool:
        hand = self.w["deck"]["hand"]
        idxs = {i for i, c in enumerate(hand) if cid(c["id"]) == _norm(card)[0]}
        return any(
            a["action"] == "play" and a["card_index"] in idxs
            for a in self.cs.legal_actions()
        )

    def choose(self, *indices: int) -> str:
        sel = list(indices)
        legal = [
            a
            for a in self.cs.legal_actions()
            if a["action"] == "choose" and a.get("selection", [a.get("index")]) == sel
        ]
        if len(legal) != 1:
            raise FixtureError(
                f"选择{sel}合法匹配{len(legal)}项；pending={self.pending()}"
            )
        return self._apply(legal[0])

    def choose_card(self, card: str, occ: int = 0) -> str:
        pc = self.pending()
        if not pc:
            raise FixtureError("没有待选项")
        # 合法动作中的 choose 序号是选项列表中的位置，不是选项自带的牌堆 index 字段
        opts = [
            i
            for i, o in enumerate(pc.get("cards", []))
            if cid(o["id"]) == _norm(card)[0]
        ]
        if len(opts) <= occ:
            raise FixtureError(f"待选项中没有{card}：{pc}")
        return self.choose(opts[occ])

    def end_turn(self, n: int = 1) -> str:
        res = ""
        for _ in range(n):
            legal = [a for a in self.cs.legal_actions() if a["action"] == "end_turn"]
            if len(legal) != 1:
                raise FixtureError(f"当前不能结束回合：{self.cs.legal_actions()[:4]}")
            res = self._apply(legal[0])
        return res

    def drink(
        self, slot: int = 0, target: int | None = None, ally: int | None = None
    ) -> str:
        legal = [
            a
            for a in self.cs.legal_actions()
            if a["action"] in {"potion", "drink_potion"} and a.get("slot") == slot
        ]
        if ally is not None:
            legal = [a for a in legal if a.get("ally_index") == ally]
        elif len(legal) > 1:
            legal = [a for a in legal if a.get("target_index") == target]
        if len(legal) != 1:
            raise FixtureError(
                f"药水槽{slot}合法匹配{len(legal)}项：{self.cs.legal_actions()}"
            )
        return self._apply(legal[0])

    def traced(self, fn: Callable[[], Any]) -> list[Record]:
        """执行fn并返回期间的伤害追踪行。"""
        ENGINE.set_damage_trace(True)
        try:
            fn()
            return list(ENGINE.take_damage_trace())
        finally:
            ENGINE.set_damage_trace(False)


def seeds(n: int, start: int = FIRST_SEED) -> list[int]:
    return list(range(start, start + n))


TERMINAL = {"Victory", "Defeat"}


class Fight:
    """敌人行动观测：玩家只结束回合（或执行回调）。敌人用稳定标签跟踪：
    开局按位置编号0..n-1，之后新出现的生物按出现顺序续编；重建状态后按位置重映射。"""

    def __init__(
        self,
        monsters: Iterable[str],
        *,
        seed: int = FIRST_SEED + 1,
        hp: int = 9999,
        character: str = "Ironclad",
        deck: Iterable[str] | None = None,
        ascension: int = 0,
        relics: Iterable[str] = (),
        edit: Callable[[Record], object] | None = None,
        player_powers: dict[str, int] | None = None,
        gold: int | None = None,
        potions: Iterable[str] = (),
        encounter: str | None = None,
    ) -> None:
        deck = list(deck) if deck is not None else ["DEFEND_IRONCLAD"] * 5
        if encounter is not None:
            self.fx = Fx.new(
                character,
                encounter=encounter,
                hand=deck,
                hp=hp,
                max_hp=hp,
                seed=seed,
                ascension=ascension,
                relics=relics,
                potions=potions,
                raw=True,
            )
        else:
            self.fx = Fx.new(
                character,
                monsters=list(monsters),
                hand=deck,
                hp=hp,
                max_hp=hp,
                seed=seed,
                ascension=ascension,
                relics=relics,
                potions=potions,
                raw=True,
            )
        self.tag_of: dict[int, int] = {}
        self._tags(self.fx.w)
        mods = []
        if player_powers:
            mods.append(f"玩家状态注入{player_powers}")
        if gold is not None:
            mods.append(f"金币={gold}")
        if edit is not None or mods:

            def composite(d: Record) -> object:
                for name, amount in (player_powers or {}).items():
                    d["player"]["powers"].append({"name": name, "amount": amount})
                if gold is not None:
                    d["player"]["gold"] = gold
                if edit is not None:
                    edit(d)

            self.rebuild(composite)
        self.rows: list[Record] = []
        self.snap()

    def _tags(self, w: Record) -> dict[int, Record]:
        out = {}
        for m in w["encounter"]:
            if m["uid"] not in self.tag_of:
                self.tag_of[m["uid"]] = len(self.tag_of)
            out[self.tag_of[m["uid"]]] = m
        return out

    def tags(self) -> dict[int, Record]:
        return self._tags(self.fx.w)

    def index_of(self, tag: int) -> int:
        w = self.fx.w
        self._tags(w)
        uid = next(
            u
            for u, t in self.tag_of.items()
            if t == tag and any(m["uid"] == u for m in w["encounter"])
        )
        return [m["uid"] for m in w["encounter"]].index(uid)

    def alive(self, w: Record | None = None) -> list[Record]:
        w = w or self.fx.w
        return [
            m
            for m in w["encounter"]
            if not m["is_dead"] and not m.get("is_escaped") and m["hp"] > 0
        ]

    def snap(self) -> Record:
        w = self.fx.w
        row = {
            "turn": len(self.rows),
            "w": w,
            "phase": w["phase"],
            "tags": self._tags(w),
        }
        self.rows.append(row)
        return row

    def resolve(self) -> None:
        guard = 0
        while self.fx.pending() and guard < 20:
            pc = self.fx.pending() or {}
            n = max(1, pc.get("min_select", 1))
            self.fx.choose(*range(n))
            guard += 1

    def step(self) -> bool:
        self.resolve()
        if self.fx.phase in TERMINAL:
            return False
        self.fx.end_turn()
        self.resolve()
        self.snap()
        return self.fx.phase not in TERMINAL

    def run(
        self, turns: int, before: Callable[[Fight, int], None] | None = None
    ) -> Fight:
        for t in range(turns):
            if before is not None:
                before(self, t)
                if self.fx.phase in TERMINAL:
                    break
            if not self.step():
                break
        return self

    def moves(self, tag: int = 0) -> list[str]:
        out = []
        for r in self.rows:
            if r["phase"] in TERMINAL:
                break
            m = r["tags"].get(tag)
            out.append(
                "DEAD" if m is None or m["is_dead"] or m["hp"] <= 0 else m["move_state"]
            )
        return out

    def rebuild(self, edit: Callable[[Record], object]) -> None:
        """重建后引擎可能重排敌人顺序：按(种类, 最大生命, 同类序号)匹配回标签。"""

        def keys(enc: list[Record]) -> list[tuple[str, int, int]]:
            seen: dict[tuple[str, int], int] = {}
            out = []
            for m in enc:
                k = (m["kind"], m["max_hp"])
                out.append((m["kind"], m["max_hp"], seen.get(k, 0)))
                seen[k] = seen.get(k, 0) + 1
            return out

        before = self.fx.w["encounter"]
        bkeys = {k: m["uid"] for k, m in zip(keys(before), before, strict=True)}
        self.fx.rebuild(edit)
        after = self.fx.w["encounter"]
        new_tags: dict[int, int] = {}
        for k, m in zip(keys(after), after, strict=True):
            old_uid = bkeys.get(k)
            if old_uid is None or old_uid not in self.tag_of:
                raise FixtureError(f"重建后无法匹配敌人{k}")
            new_tags[m["uid"]] = self.tag_of[old_uid]
        self.tag_of = new_tags | {
            u: t
            for u, t in self.tag_of.items()
            if t not in new_tags.values() and u not in new_tags
        }

    def kill(self, tag: int, card: str = "STRIKE_IRONCLAD") -> str:
        """用一张真实攻击牌击杀，触发真实死亡结算。玩家力量≥500时直接打出；
        否则先把目标生命设为1（重建状态）再打出。"""
        if self.fx.power("STRENGTH") >= 500 and self.fx.can_play(card):
            return self.fx.play(card, target=self.index_of(tag))
        idx = self.index_of(tag)

        def edit(d: Record) -> None:
            m = d["encounter"][idx]
            m["hp"] = 1
            m["block"] = 0
            d["player"]["energy"] = max(d["player"]["energy"], 3)
            if not any(h["id"] == card for h in d["deck"]["hand"]):
                for p in ("draw_pile", "discard_pile"):
                    hit = next(
                        (i for i, c in enumerate(d["deck"][p]) if c["id"] == card), None
                    )
                    if hit is not None:
                        d["deck"]["hand"].append(d["deck"][p].pop(hit))
                        break

        self.rebuild(edit)
        return self.fx.play(card, target=self.index_of(tag))

    def set_hp(self, tag: int, hp: int, block: int | None = None) -> None:
        idx = self.index_of(tag)

        def edit(d: Record) -> None:
            d["encounter"][idx]["hp"] = hp
            if block is not None:
                d["encounter"][idx]["block"] = block

        self.rebuild(edit)


def monster_moves(
    monster: str,
    turns: int,
    *,
    seed: int = FIRST_SEED + 1,
    others: Iterable[str] = (),
    position: int = 0,
    ascension: int = 0,
) -> list[str]:
    mons = list(others)
    mons.insert(position, monster)
    f = Fight(mons, seed=seed, ascension=ascension)
    f.run(turns - 1)
    return f.moves(position)


def copy_record(x: Any) -> Any:
    return copy.deepcopy(x)


_DB: dict[str, Record] = {}


def gamedb(kind: str = "cards") -> dict[str, Record]:
    """版本化数据库只用于选夹具（稀有度、类型），不作为答案依据。"""
    if kind not in _DB:
        import json
        from pathlib import Path

        path = Path(__file__).resolve().parents[3] / f"gamedb/{VERSION}/{kind}.json"
        _DB[kind] = {r["id"]: r for r in json.loads(path.read_text())}
    return _DB[kind]


def rarity(card: str) -> str:
    return gamedb()[_norm(card)[0]]["rarity"]
