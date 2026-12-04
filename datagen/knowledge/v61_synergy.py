"""遗物×卡牌×敌人机制的联动题（merged_v6_1）。

每组联动写成一个局面函数（``Ctx`` 上只走合法动作），框架负责：
- 玩家视角的题面：进阶、角色、遗物（原文）、敌人（名称、生命、显示的能力与层数、当前意图）、你的状态与手牌、
  牌堆张数、接下来的操作（牌面原文只在第一次出现时写）；
- 引擎逐步过程：本题操作期间的战斗日志逐行叙述，加上框架记录的关键状态；
- 实测“联动成立”：同一变体分别去掉效果A、去掉效果B（换成对照遭遇或去掉第二件遗物／牌）、两者都去掉，
  交互项 f(A,B)−f(¬A,B)−f(A,¬B)+f(¬A,¬B)≠0 才收；
- 隐藏信息检查：换种子重建同一题面，结果必须相同（题面相同而结果不同说明答案依赖看不到的抽牌顺序等，整组不收）。
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from datagen.knowledge.v61_engine import (
    Battle,
    GoldError,
    Narr,
    char_name,
    enemy_text,
    face,
    player_text,
    relic_face,
)

Record = dict[str, Any]
SEED_BASES = (6101, 7301, 8501)
SEARCH = 300


class Skip(Exception):
    """这个变体在引擎里达不到题设局面：不出题。"""


@dataclass
class Group:
    gid: str
    boss: str | None
    char: str
    cat: str  # 联动对照表：触发条件类别
    change: str  # 改变的量
    mech: str  # 敌人机制（或第二个效果）
    a_label: str  # 对照题去掉的效果
    b_label: str  # 交互检查去掉的另一个效果
    rule: str
    ids: list[str]
    fn: Callable[[Ctx], None]
    train: list[tuple[Any, int]]
    exam: list[tuple[Any, int]]
    ctrl: str | None = None  # 去掉敌人机制时改用的遭遇
    keys: tuple[str, str] = ("", "")  # 对照题 JSON 键（带A、不带A）


GROUPS: list[Group] = []


def group(
    gid: str,
    *,
    boss: str | None,
    char: str,
    cat: str,
    change: str,
    mech: str,
    a: str,
    b: str,
    rule: str,
    ids: list[str],
    train: list[tuple[Any, int]],
    exam: list[tuple[Any, int]],
    ctrl: str | None = None,
    keys: tuple[str, str] | None = None,
) -> Callable[[Callable[[Ctx], None]], Callable[[Ctx], None]]:
    def deco(fn: Callable[[Ctx], None]) -> Callable[[Ctx], None]:
        GROUPS.append(
            Group(gid, boss, char, cat, change, mech, a, b, rule, ids, fn, train, exam, ctrl, keys or (f"带{a}", f"不带{a}"))
        )
        return fn

    return deco


@dataclass
class Ctx:
    g: Group
    v: Any
    asc: int
    A: bool = True
    B: bool = True
    seed_base: int = SEED_BASES[0]
    n: Narr = field(default_factory=Narr)
    b: Battle = None  # pyright: ignore[reportAssignmentType]  # start() 之后才有
    intro: str = ""
    situation: str = ""
    pre_ops: list[str] = field(default_factory=list)
    ops: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    marked: bool = False
    value: Any = None
    ask: str = ""
    extra: str = ""  # 题面补充条件（如“只看本回合”）
    tracker: Callable[[Battle], str] | None = None
    seed: int = 0
    relics: list[str] = field(default_factory=list)
    rows: list[Record] = field(default_factory=list)
    pre_plays: int = 0
    ops_text: str = ""  # 非空时代替逐条操作叙述（“尽量出牌”这类题不把出了几张写进题面）

    # ---------- 建局 ----------
    @property
    def enc(self) -> str:
        assert self.g.boss and self.g.ctrl
        return self.g.boss if self.B else self.g.ctrl

    def start(
        self,
        deck: list[str],
        *,
        enc: str | None = None,
        relics: list[str] | None = None,
        potions: list[str] | None = None,
        hp: int = 80,
        need: list[str] | None = None,
        floor: int | None = None,
        char: str | None = None,
        energy: int = 0,
        accept: Callable[[Battle], bool] | None = None,
    ) -> Battle:
        """建局；``need`` 为开局手牌必须包含的牌（按种子搜索）；``energy`` 为额外能量遗物件数（添水、灵体外质），
        和其他遗物一样按官方名与效果写进题面。生命不超过100（局面自然）。"""
        energy_relics = ["SOZU", "ECTOPLASM"][:energy] if not potions else ["ECTOPLASM"][: min(energy, 1)]
        rel = energy_relics + list(relics or [])
        hp = min(hp, 100)
        want = [x.rstrip("+") for x in (need or [])]
        e = enc or self.enc
        for s in range(self.seed_base, self.seed_base + SEARCH):
            b = Battle(e, character=char or self.g.char, deck=deck, asc=self.asc, seed=s, relics=rel, potions=potions or [], hp=hp, floor=floor)
            hand = b.hand()
            if all(hand.count(c) >= want.count(c) for c in set(want)) and (accept is None or accept(b)):
                self.b, self.seed, self.relics = b, s, rel
                self.n = Narr()
                who = char_name(self.n, char or self.g.char)
                have = "、".join(relic_face(self.n, r) for r in rel)
                pots = "、".join(self.n.potion(p) for p in (potions or []))
                self.intro = f"进阶{self.asc}，你是{who}" + (f"，带着{have}" if have else "") + (f"，药水栏有{pots}" if pots else "")
                return b
        raise Skip(f"{self.g.gid}: 找不到满足手牌要求的种子 {need}")

    # ---------- 操作 ----------
    def _target_name(self, t: int | None) -> str:
        if t is None or self.b is None:
            return ""
        ms = self.b.mons()
        alive = [m for m in ms if not m["dead"]]
        if len(alive) <= 1:
            return ""
        m = ms[t]
        same = [x for x in ms if x["kind"] == m["kind"]]
        name = self.n.mon_engine(m["kind"])
        if len(same) > 1:
            pos = [x["uid"] for x in same].index(m["uid"]) + 1
            name = f"第{pos}只{name}"
        return f"打向{name}"

    def _say_card(self, card: str) -> str:
        key = card
        if key in self.seen:
            return self.n.card(card) + ("+" if card.endswith("+") else "")
        self.seen.add(key)
        return face(self.n, card)

    def _record(self, rows: list[Record]) -> None:
        if not self.marked:
            return
        self.rows += rows
        for r in rows:
            x = self.n.line(r)
            if x:
                self.steps.append(x)
        if self.tracker and self.b is not None and not self.b.over:
            t = self.tracker(self.b)
            if t:
                self.steps.append(t)

    def play(self, card: str, target: int | None = None, choose: str | None = None) -> None:
        assert self.b is not None
        try:
            rows = self.b.play(card, target)
            if choose is not None:
                rows += self.b.choose(choose)
        except GoldError as e:
            raise Skip(str(e)) from e
        tn = self._target_name(target)
        desc = f"打出{self._say_card(card)}" + (f"，{tn}" if tn else "") + (f"，选择{self.n.card(choose)}" if choose else "")
        if self.marked:
            self.ops.append(desc)
        else:
            self.pre_plays += 1
        self._record(rows)

    def end(self) -> None:
        assert self.b is not None
        try:
            rows = self.b.end_turn()
        except GoldError as e:
            raise Skip(str(e)) from e
        if self.marked:
            self.ops.append("结束回合")
        self._record(rows)

    def potion(self, slot: int = 0, target: int | None = None) -> None:
        assert self.b is not None
        pots = self.b.w["player"].get("potions") or []
        pid = pots[slot] if slot < len(pots) else None
        pid = pid.get("id") if isinstance(pid, dict) else pid
        name = self.n.potion(str(pid)) if pid else "药水"
        try:
            rows = self.b.potion(slot, target)
        except GoldError as e:
            raise Skip(str(e)) from e
        tn = self._target_name(target)
        if self.marked:
            self.ops.append(f"使用{name}" + (f"，{tn}" if tn else ""))
        self._record(rows)

    def mark(self, *, hand: bool = True, piles: bool = True, enemy_hp: bool = True) -> None:
        """从这里开始是题目要问的操作；记录此刻的局面。"""
        assert self.b is not None
        self.marked = True
        if self.g.boss == "AEONGLASS_BOSS" and self.pre_plays:
            self.extra = f"（本场战斗到现在你一共打出了{self.pre_plays}张牌。）"
        self.situation = f"现在是{player_text(self.n, self.b, hand=hand, piles=piles)}。敌人：{enemy_text(self.n, self.b, with_hp=enemy_hp)}"

    def track(self, fn: Callable[[Battle], str]) -> None:
        self.tracker = fn

    def note(self, line: str) -> None:
        self.steps.append(line)

    def done(self, value: Any, ask: str) -> None:
        self.value = value
        self.ask = ask
        while self.steps and (self.steps[-1].startswith("抽到") or (self.steps[-1].startswith("（此时") and len(self.steps) > 1 and self.steps[-2].startswith("抽到"))):
            last = self.steps.pop()
            if last.startswith("（此时"):
                while self.steps and self.steps[-1].startswith("抽到"):
                    self.steps.pop()
                self.steps.append(last)
                break
        if self.b is not None:
            self.steps.append("结算后：" + final_state(self))

    # ---------- 读数 ----------
    def mhp(self, i: int = 0) -> int:
        assert self.b is not None
        return int(self.b.mons()[i]["hp"])

    def php(self) -> int:
        assert self.b is not None
        return int(self.b.player()["hp"])

    def blk(self) -> int:
        assert self.b is not None
        return int(self.b.player()["block"])

    def ppow(self, p: str) -> int:
        assert self.b is not None
        return int(self.b.player()["powers"].get(p, 0))

    def mpow(self, p: str, i: int = 0) -> int:
        assert self.b is not None
        return int(self.b.mons()[i]["powers"].get(p, 0))

    def selfdmg(self, *, unblocked: bool = True) -> int:
        """本题操作期间你受到的、不是敌人打出的伤害（状态牌、诅咒、自伤）。"""
        tot = 0
        for r in self.rows:
            if r.get("kind") != "damage" or (r.get("receiver") or {}).get("kind") != "player":
                continue
            d = r.get("dealer")
            if d is None or d.get("kind") == "player":
                tot += r["unblocked"] if unblocked else r["unblocked"] + r["blocked"]
        return tot

    def hits_on_player(self) -> int:
        """本题操作期间敌人打在你身上的伤害（含被格挡挡掉的）。"""
        return sum(
            r["unblocked"] + r["blocked"]
            for r in self.rows
            if r.get("kind") == "damage" and (r.get("receiver") or {}).get("kind") == "player" and (r.get("dealer") or {}).get("kind") == "monster"
        )

    def count(self, card: str, pile: str = "hand") -> int:
        assert self.b is not None
        return self.b.pile(pile).count(card) if pile != "hand" else self.b.hand().count(card)

    def hand(self) -> list[str]:
        assert self.b is not None
        return self.b.hand()

    def question(self) -> str:
        pre = f"此前你{'，'.join(self.pre_ops)}。" if self.pre_ops else ""
        ops = self.ops_text or "，".join(squash(self.ops))
        extra = f"{self.extra}" if self.extra else ""
        return f"{self.intro}。{pre}{self.situation}。接下来你{ops}。{extra}{self.ask}"


def final_state(c: Ctx) -> str:
    assert c.b is not None
    if c.b.over:
        return "战斗结束（" + ("你获胜" if c.b.outcome() == "Victory" else "你被击败") + "）"
    bits = []
    for m in c.b.mons():
        name = c.n.mon_engine(m["kind"])
        if m["dead"]:
            bits.append(f"{name}已死亡")
        elif m["max_hp"] > 100000:
            bits.append(f"{name}已被打倒")
        else:
            bits.append(f"{name}生命{m['hp']}" + (f"、格挡{m['block']}" if m["block"] else ""))
    p = c.b.player()
    bits.append(f"你生命{p['hp']}" + (f"、格挡{p['block']}" if p["block"] else ""))
    return "；".join(bits)


def squash(ops: list[str]) -> list[str]:
    """连续相同的操作合并：“打出小刀，打出小刀”→“再打出2张小刀”。第一次出现带牌面的不合并进后面。"""
    out: list[str] = []
    i = 0
    while i < len(ops):
        j = i
        while j + 1 < len(ops) and ops[j + 1] == ops[i]:
            j += 1
        k = j - i + 1
        op = ops[i]
        if k == 1:
            out.append(op)
        elif op == "结束回合":
            out.append(f"连续结束{k}个回合")
        elif op.startswith("打出"):
            head, _, tail = op[2:].partition("，")
            out.append(f"打出{k}张{head}" + (f"，都{tail}" if tail else ""))
        else:
            out.append(f"{op}（{k}次）")
        i = j + 1
    return out


# ---------------------------------------------------------------- 实测


class Retry(Exception):
    """局面没到题设（如第2回合手牌不对）：换种子重来。"""


def run_case(g: Group, v: Any, asc: int, A: bool = True, B: bool = True, seed_base: int = SEED_BASES[0]) -> Record:
    for k in range(40):
        c = Ctx(g, v, asc, A, B, seed_base + 1000 * k if k else seed_base)
        try:
            g.fn(c)
            break
        except Retry:
            continue
    else:
        raise Skip(f"{g.gid}: 换40次种子都达不到题设局面")
    if c.value is None:
        raise Skip(f"{g.gid}: 没有给出结果")
    return {
        "q": c.question(),
        "value": c.value,
        "steps": list(c.steps),
        "seed": c.seed,
        "names": c.n.used,
        "ask": c.ask,
    }


def interaction(vals: dict[str, Any]) -> Any:
    f = vals
    if all(isinstance(f[k], int) for k in ("AB", "aB", "Ab", "ab")):
        return f["AB"] - f["aB"] - f["Ab"] + f["ab"]
    if all(isinstance(f[k], dict) for k in ("AB", "aB", "Ab", "ab")):
        return {k: f["AB"][k] - f["aB"][k] - f["Ab"][k] + f["ab"][k] for k in f["AB"] if all(isinstance(f[x].get(k), int) for x in f)}
    return None


def nonzero(x: Any) -> bool:
    if isinstance(x, int):
        return x != 0
    if isinstance(x, dict):
        return any(v != 0 for v in x.values())
    return False


def measure_group(g: Group) -> Record:
    """一组的全部变体：主局面、去掉A、去掉B、都去掉；换种子核对；出错的变体记原因。"""
    out: Record = {"gid": g.gid, "variants": [], "errors": []}
    for split, vs in (("train", g.train), ("exam", g.exam)):
        for v, asc in vs:
            try:
                full = run_case(g, v, asc)
                corners = {"AB": full["value"]}
                cases = {"AB": full}
                for key, a_on, b_on in (("aB", False, True), ("Ab", True, False), ("ab", False, False)):
                    r = run_case(g, v, asc, a_on, b_on)
                    corners[key] = r["value"]
                    cases[key] = r
                inter = interaction(corners)
                # 隐藏信息：换种子，同题面必须同结果
                hidden = []
                for sb in SEED_BASES[1:]:
                    for key, a_on in (("AB", True), ("aB", False)):
                        try:
                            r2 = run_case(g, v, asc, a_on, True, sb)
                        except Skip:
                            continue
                        if r2["q"] == cases[key]["q"] and r2["value"] != cases[key]["value"]:
                            hidden.append({"seed_base": sb, "case": key, "value": r2["value"], "expected": cases[key]["value"]})
                out["variants"].append(
                    {
                        "split": split,
                        "v": v,
                        "asc": asc,
                        "full": cases["AB"],
                        "noA": cases["aB"],
                        "corners": corners,
                        "interaction": inter,
                        "ok": nonzero(inter) and not hidden,
                        "hidden": hidden,
                    }
                )
            except Skip as e:
                out["errors"].append({"split": split, "v": v, "asc": asc, "error": str(e)})
            except Exception as e:  # noqa: BLE001 - 记录引擎或局面错误，交由汇总
                out["errors"].append({"split": split, "v": v, "asc": asc, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]})
    vs = out["variants"]
    out["accepted"] = bool(vs) and all(x["ok"] for x in vs) and any(x["split"] == "exam" for x in vs) and any(x["split"] == "train" for x in vs)
    return out


# ---------------------------------------------------------------- 出题

CHAR_KEY = {"Ironclad": "ironclad", "Silent": "silent", "Defect": "defect", "Regent": "regent", "Necrobinder": "necrobinder"}


def _steps(xs: list[str]) -> str:
    return "；".join(f"{i}. {s}" for i, s in enumerate(xs, 1))


def _boss_name(g: Group) -> str:
    from datagen.knowledge import terminology as T

    return str(T.official_name(g.boss, "encounter")) if g.boss else ""


def synergy_rows(measured: list[Record]) -> tuple[list[Record], list[Record], Record]:
    """只用实测成立（交互项≠0、无隐藏信息）的组出题；各组须已注册（见 ``v61_syn_run``）。"""
    from datagen.knowledge.merged_v5 import exam_record, natural_row, protocol_row

    by = {g.gid: g for g in GROUPS}
    rows: list[Record] = []
    items: list[Record] = []
    table: list[Record] = []
    for res in measured:
        g = by.get(res["gid"])
        if g is None or not res["accepted"]:
            continue
        boss = _boss_name(g)
        base_meta: Record = {
            "source_class": "mechanism",
            "origin": "merged_v6_1/synergy",
            "category": "rules",
            "entity_id": g.ids[0],
            "question_type": "synergy",
            "card_ids": g.ids,
            "boss": g.boss,
            "synergy_group": g.gid,
            "synergy_category": g.cat,
            "source": "engine_execution",
        }
        ntrain = nexam = 0
        first = next(v for v in res["variants"] if v["split"] == "train")
        cs = first["corners"]
        who = f"对战{boss}时，" if boss else ""
        rule_q = [
            f"{who}{g.a_label}和{g.b_label}叠在一起，结算上会发生什么？为什么？",
            f"为什么说{g.a_label}和{g.b_label}之间有联动？举个具体局面说明。",
        ]
        ints = all(isinstance(cs[k], int) for k in cs)
        if ints and boss:
            ex_text = (
                f"以引擎实测的局面为例（{first['full']['ask']}）：带{g.a_label}是{cs['AB']}，不带是{cs['aB']}；"
                f"同样的打法换成没有{g.b_label}的普通敌人，{g.a_label}带来的差别是{cs['Ab'] - cs['ab']}，而这里是{cs['AB'] - cs['aB']}，说明两者叠加不是各算各的。"
            )
        elif ints:
            ex_text = (
                f"以引擎实测的局面为例（{first['full']['ask']}）：有{g.b_label}时，带{g.a_label}是{cs['AB']}、不带是{cs['aB']}；"
                f"没有{g.b_label}时，带与不带分别是{cs['Ab']}和{cs['ab']}。{g.a_label}带来的差别从{cs['Ab'] - cs['ab']}变成{cs['AB'] - cs['aB']}，说明两者叠加不是各算各的。"
            )
        else:
            ex_text = ""
        for j, q in enumerate(rule_q):
            rows.append(
                natural_row(
                    f"merged_v6_1/synergy/{g.gid}/rule/{j}",
                    q,
                    f"规则：{g.rule}\n应用：{ex_text}\n结论：{g.a_label}的效果要和{g.b_label}放在一起按结算顺序算，不能分开估计。",
                    base_meta | {"fact_key": f"synergy/{g.gid}/rule", "answer_value": None, "synergy_kind": "rule"},
                )
            )
            ntrain += 1
        for v in res["variants"]:
            key = f"{g.gid}/{v['v']}/{v['asc']}"
            full, noa = v["full"], v["noA"]
            meta = base_meta | {"fact_key": f"synergy/{key}", "ascension": v["asc"], "contrast": False, "steps_reference": full["steps"]}
            ans = f"规则：{g.rule}\n应用：{_steps(full['steps'])}。\n结论：{full['value']}。"
            dv = full["value"] - noa["value"] if isinstance(full["value"], int) and isinstance(noa["value"], int) else None
            cmp_q = f"下面两种情况只差在{g.a_label}上。\n情况一：{full['q']}\n情况二：{noa['q']}\n两种情况的结果各是多少？"
            cmp_ans = (
                f"规则：{g.rule}\n应用：情况一——{_steps(full['steps'])}。情况二——{_steps(noa['steps'])}。\n"
                f"结论：情况一（{g.keys[0]}）是{full['value']}，情况二（{g.keys[1]}）是{noa['value']}" + (f"，相差{abs(dv)}。" if dv else "，两者相同。")
            )
            gold_pair = {g.keys[0]: full["value"], g.keys[1]: noa["value"]}
            if v["split"] == "train":
                rows.append(natural_row(f"merged_v6_1/synergy/{key}/natural", full["q"], ans, meta | {"answer_value": full["value"], "synergy_kind": "application"}))
                rows.append(protocol_row(f"merged_v6_1/synergy/{key}/number", full["q"], full["value"], "number", meta | {"synergy_kind": "application"}))
                rows.append(natural_row(f"merged_v6_1/synergy/{key}/contrast", cmp_q, cmp_ans, meta | {"contrast": True, "answer_value": gold_pair, "synergy_kind": "contrast"}))
                rows.append(protocol_row(f"merged_v6_1/synergy/{key}/contrast_json", cmp_q, gold_pair, "json_object", meta | {"contrast": True, "synergy_kind": "contrast"}))
                ntrain += 4
            else:
                em = {k: x for k, x in meta.items() if k not in ("category", "entity_id", "question_type")} | {"exam_skill": "synergy"}
                items.append(
                    exam_record(f"merged_v6_1/exam/synergy/{key}", full["q"], full["value"], "calc", em | {"synergy_kind": "application"}, category="rules", entity=g.ids[0], qtype="synergy", character=CHAR_KEY[g.char])
                )
                items.append(
                    exam_record(
                        f"merged_v6_1/exam/synergy/{key}/contrast",
                        cmp_q,
                        gold_pair,
                        "json_object",
                        em | {"contrast": True, "synergy_kind": "contrast", "steps_reference_noA": noa["steps"]},
                        category="rules",
                        entity=g.ids[0],
                        qtype="synergy",
                        character=CHAR_KEY[g.char],
                    )
                )
                nexam += 2
        table.append(
            {
                "gid": g.gid,
                "boss": g.boss,
                "boss_name": boss,
                "char": g.char,
                "cat": g.cat,
                "change": g.change,
                "mech": g.mech,
                "a": g.a_label,
                "b": g.b_label,
                "ids": g.ids,
                "corners": cs,
                "train": ntrain,
                "exam": nexam,
            }
        )
    rejected = [
        {"gid": r["gid"], "reason": "交互项为0或有隐藏信息" if r["variants"] else (r["errors"][0]["error"][:120] if r["errors"] else "无变体")}
        for r in measured
        if not r["accepted"]
    ]
    return rows, items, {"groups": table, "rejected": rejected, "train_rows": len(rows), "exam_items": len(items)}
