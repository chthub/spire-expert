"""结算时机（merged_v6）：能力在“牌打出、离手但效果尚未结算”时生效，还是在“这张牌全部结算完之后”生效。

每个能力（或遗物）在原生对局里实测（``gold_v1_engine.Game``：建局→装进 RunManager→只走合法动作→读引擎战斗日志）：
先打出／持有该能力，再打出一张触发牌，按日志里能力效果那一行相对于触发牌“开始打出”“自身效果”“结算完毕”的位置判定时机。
训练与题库用不同的触发牌（局面不重叠）；名称一律按 id 从术语表取。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.gold_v1_engine import Game, GoldError
from datagen.knowledge.gold_v1_names import Names

Record = dict[str, Any]
ENERGY = ["SOZU", "ECTOPLASM"]


@dataclass(frozen=True)
class Spec:
    key: str  # 能力或遗物 id
    kind: str  # "power" 或 "relic"
    character: str
    setup: tuple[str, ...]  # 先打出的牌（第一张通常是能力来源牌）
    train: tuple[str, ...]  # 训练用触发牌
    exam: tuple[str, ...]  # 题库用触发牌


SPECS: tuple[Spec, ...] = (
    Spec("JUGGLING", "power", "Ironclad", ("JUGGLING", "STRIKE_IRONCLAD", "STRIKE_IRONCLAD"), ("HEMOKINESIS",), ("TWIN_STRIKE",)),
    Spec("DANSE_MACABRE", "power", "Necrobinder", ("DANSE_MACABRE",), ("SEVERANCE",), ("DELAY",)),
    Spec("SPIRIT_OF_ASH", "power", "Necrobinder", ("SPIRIT_OF_ASH",), ("FEAR",), ("DEFY",)),
    Spec("VEILPIERCER", "power", "Necrobinder", ("VEILPIERCER",), ("FEAR",), ("DEFILE",)),
    Spec("CALAMITY", "power", "Ironclad", ("CALAMITY",), ("STRIKE_IRONCLAD",), ("BASH",)),
    Spec("AFTERIMAGE", "power", "Silent", ("AFTERIMAGE",), ("STRIKE_SILENT",), ("DEFEND_SILENT",)),
    Spec("SUBROUTINE", "power", "Defect", ("SUBROUTINE",), ("DEFRAGMENT",), ("CAPACITOR",)),
    Spec("RUPTURE", "power", "Ironclad", ("RUPTURE",), ("HEMOKINESIS",), ("BLOODLETTING",)),
    Spec("OBLIVION", "power", "Necrobinder", ("OBLIVION",), ("STRIKE_NECROBINDER",), ("DEFEND_NECROBINDER",)),
    Spec("MONOLOGUE", "power", "Regent", ("MONOLOGUE",), ("STRIKE_REGENT",), ("DEFEND_REGENT",)),
    Spec("STRANGLE", "power", "Silent", ("STRANGLE",), ("STRIKE_SILENT",), ("DEFEND_SILENT",)),
    Spec("SERPENT_FORM", "power", "Silent", ("SERPENT_FORM",), ("STRIKE_SILENT",), ("DEFEND_SILENT",)),
    Spec("STORM", "power", "Defect", ("STORM",), ("DEFRAGMENT",), ("CAPACITOR",)),
    Spec("INTIMIDATING_HELMET", "relic", "Ironclad", (), ("BLOOD_WALL",), ("BASH",)),
    Spec("MUSIC_BOX", "relic", "Ironclad", (), ("STRIKE_IRONCLAD",), ("BASH",)),
)
ENCOUNTER = "SHRINKER_BEETLE_WEAK"
SKIP = {"energy_spent", "card_play_started", "card_play_finished", "card_drawn"}


def _play(spec: Spec, trigger: str, seed: int, *, with_source: bool) -> tuple[Game, list[Record]]:
    setup = list(spec.setup) if with_source or spec.kind == "relic" else list(spec.setup[1:])
    deck = [*setup, trigger]
    relics = ENERGY + ([spec.key] if spec.kind == "relic" and with_source else [])
    g = Game(ENCOUNTER, character=spec.character, deck=deck, relics=relics, seed=seed, hp=80, room="monster")
    for c in setup:
        g.play(c, 0) if g.playable(c, 0) else g.play(c)
    target: int | None = 0 if g.playable(trigger, 0) else None
    return g, g.play(trigger, target)


def _sig(r: Record) -> tuple[Any, ...]:
    return (r.get("kind"), r.get("amount"), r.get("card"), r.get("power"), r.get("text"))


def measure(spec: Spec, trigger: str, seed: int = 3001) -> Record:
    """实测一次：同一局面带／不带该能力（或遗物）各打一次触发牌，多出来的日志行就是它的效果；
    按这些行相对于触发牌“开始打出”“结算完毕”的位置判定时机（before／after）。"""
    _, rows = _play(spec, trigger, seed, with_source=True)
    _, ctrl = _play(spec, trigger, seed, with_source=False)
    trig = trigger.rstrip("+")
    left = [_sig(r) for r in ctrl]
    extra: list[int] = []
    for i, r in enumerate(rows):
        sig = _sig(r)
        if sig in left:
            left.remove(sig)
        else:
            extra.append(i)
    start = next(i for i, r in enumerate(rows) if r["kind"] == "card_play_started")
    finish = next(i for i, r in enumerate(rows) if r["kind"] == "card_play_finished" and r.get("card") == trig)
    own = [i for i, r in enumerate(rows) if start < i < finish and i not in extra and r["kind"] not in SKIP]
    if not extra:
        timing = "none"
    elif all(i > finish for i in extra):
        timing = "after"
    elif all(i < finish and (not own or i < own[0]) for i in extra):
        timing = "before"
    else:
        timing = "mixed"
    names = Names()
    lines = [x for x in (names.line(r) for r in rows) if x]
    extra_lines = [x for x in (names.line(rows[i]) for i in extra) if x]
    return {
        "key": spec.key,
        "kind": spec.kind,
        "character": spec.character,
        "setup": list(spec.setup),
        "trigger": trigger,
        "timing": timing,
        "lines": lines,
        "extra_lines": extra_lines,
        "extra_kinds": [rows[i]["kind"] for i in extra],
        "seed": seed,
        "encounter": ENCOUNTER,
    }


def measure_all() -> list[Record]:
    out = []
    for spec in SPECS:
        for split, trigs in (("train", spec.train), ("exam", spec.exam)):
            for t in trigs:
                try:
                    r = measure(spec, t)
                except (GoldError, StopIteration) as e:
                    r = {"key": spec.key, "trigger": t, "timing": "error", "error": str(e)}
                r["split"] = split
                out.append(r)
    return out


def source_name(key: str, kind: str) -> str:
    return str(T.official_name(key, "relic")) if kind == "relic" else T.power_name(key)


# ---------------------------------------------------------------- 配对应用题：满手时“打出时生效”与“打出后生效”的差别

PAIR_BEFORE, PAIR_AFTER = "JUGGLING", "CALAMITY"


def _pair_game(power: str, trigger: str, drop_one: bool, seed: int) -> Game | None:
    """铁甲战士带符文金字塔（手牌留到下回合）：第1回合打出能力牌，攒到第3回合满手，
    先打2张打击，再打献祭（失去6点生命、获得2点能量、抽3张）把手牌补满，最后打出触发牌（本回合第3张攻击牌）。"""
    deck = [power, "STRIKE_IRONCLAD", "STRIKE_IRONCLAD", "OFFERING", trigger] + ["DEFEND_IRONCLAD"] * 14
    g = Game(ENCOUNTER, character="Ironclad", deck=deck, relics=["RUNIC_PYRAMID", "SOZU"], seed=seed, hp=80, room="monster")
    if power not in g.hand():
        return None
    g.play(power)
    g.end_turn()
    g.end_turn()
    h = g.hand()
    if len(h) != 10 or h.count("STRIKE_IRONCLAD") < 2 or "OFFERING" not in h:
        return None
    g.play("STRIKE_IRONCLAD", 0)
    g.play("STRIKE_IRONCLAD", 0)
    if drop_one:
        g.play("DEFEND_IRONCLAD")
    g.play("OFFERING")
    if trigger not in g.hand() or not g.pile("draw_pile"):
        return None
    return g


def pair_case(power: str, trigger: str, drop_one: bool) -> Record:
    """同一局面（同一种子）分别带“之前生效”与“之后生效”的能力打出触发牌，返回引擎实测与逐步过程。"""
    for seed in range(5001, 5400):
        g = _pair_game(power, trigger, drop_one, seed)
        if g is None:
            continue
        n = Names()
        h0 = len(g.hand())
        draw0 = len(g.pile("draw_pile"))
        disc0 = len(g.pile("discard_pile"))
        rows = g.play(trigger, 0)
        steps: list[str] = []
        hand = h0
        for r in rows:
            k = r["kind"]
            line = n.line(r)
            if k == "card_play_started":
                hand -= 1
            elif k == "card_drawn" or (k == "card_generated" and r.get("pile") == "hand"):
                hand += 1
            elif k == "power_flash" and r.get("power") == "JUGGLING":
                hand += 1
                line = f"{line}：把这张牌的复制品加入手牌"
            if line:
                steps.append(f"{line}（手牌{hand}张）" if k in ("card_play_started", "card_drawn", "card_generated", "power_flash") else line)
        h1 = len(g.hand())
        if h1 != hand:
            raise GoldError(f"手牌计数与引擎不符：{h1}≠{hand}")
        return {
            "power": power,
            "trigger": trigger,
            "drop_one": drop_one,
            "seed": seed,
            "hand_before": h0,
            "hand_after": h1,
            "drew": len([r for r in rows if r["kind"] == "card_drawn"]),
            "draw_pile_change": len(g.pile("draw_pile")) - draw0,
            "discard_change": len(g.pile("discard_pile")) - disc0,
            "generated": [(r["card"], r["pile"]) for r in rows if r["kind"] == "card_generated"],
            "steps": steps,
            "names": n.used,
        }
    raise GoldError(f"找不到局面：{power} {trigger} {drop_one}")


# ---------------------------------------------------------------- 出题

FLOW = (
    "牌先离手（从手牌移出）",
    "“打出时”的效果触发（如杂耍、死亡之舞）",
    "这张牌自身的效果结算（含附魔、侵蚀）",
    "“打出后”的效果触发（如劫难、余像）",
    "这张牌进入结果牌堆（弃牌堆、消耗牌堆等）",
)
BEFORE_TXT = "打出时就生效（牌已离手、自身效果还没结算）"
AFTER_TXT = "这张牌全部结算完之后才生效"
TIMING_CHOICES = (BEFORE_TXT, AFTER_TXT, "回合结束时才生效", "下个回合开始时才生效")


def _face(n: Names, key: str, kind: str) -> str:
    """牌面或遗物原文（不含名称）。"""
    full = n.text_relic(key) if kind == "relic" else n.text(key)
    return full.split("（", 1)[1].removesuffix("）")


def timing_rows(measured: list[Record], pairs: list[Record]) -> tuple[list[Record], list[Record], Record]:
    from datagen.knowledge.merged_v5 import (
        choices_for,
        exam_record,
        natural_row,
        protocol_row,
    )

    rows: list[Record] = []
    items: list[Record] = []
    by: dict[str, list[Record]] = {}
    for r in measured:
        by.setdefault(r["key"], []).append(r)
    verified: dict[str, str] = {}
    report: Record = {"measured": [], "unverified": []}
    for key, rs in by.items():
        ts = {r["timing"] for r in rs}
        if len(ts) == 1 and ts <= {"before", "after"}:
            verified[key] = ts.pop()
        else:
            report["unverified"].append({"key": key, "timings": sorted(ts)})
        report["measured"] += [{k: r.get(k) for k in ("key", "split", "trigger", "timing")} for r in rs]
    flow = "；".join(f"{i}. {s}" for i, s in enumerate(FLOW, 1))
    base = {
        "source_class": "mechanism",
        "category": "rules",
        "question_type": "play_timing",
        "source": "engine_execution",
    }
    # 1) 五步流程
    m = base | {"origin": "merged_v6/play_timing", "entity_id": "PLAY_FLOW", "fact_key": "play_timing/flow"}
    for j, q in enumerate(
        ("打出一张牌时，游戏按什么顺序结算？", "“打出时”触发和“打出后”触发的效果，相对牌自身效果分别在什么时候？")
    ):
        rows.append(
            natural_row(
                f"merged_v6/play_timing/flow/{j}",
                q,
                f"规则：打出一张牌依次是：{flow}。\n应用：“打出时”的效果在牌离手后、自身效果之前；“打出后”的效果要等这张牌（含附魔、侵蚀）全部结算完。\n结论：先离手→打出时触发→自身结算→打出后触发→进结果牌堆。",
                m | {"answer_value": None},
            )
        )
    em = {k: v for k, v in m.items() if k not in ("category", "entity_id", "question_type")} | {
        "exam_skill": "play_timing",
        "situation_in_train_by_design": True,
    }
    ch, letter = choices_for(
        "这张牌自身的效果结算",
        ["这张牌进入弃牌堆", "“打出后”的效果触发", "抽一张牌"],
        "flow",
    )
    items.append(
        exam_record(
            "merged_v6/exam/play_timing/flow",
            "打出一张牌时，“打出时”的效果触发之后、“打出后”的效果触发之前，发生的是哪一步？",
            letter,
            "choice",
            em,
            choices=ch,
            category="rules",
            entity="PLAY_FLOW",
            qtype="play_timing",
        )
    )
    # 2) 每个能力／遗物属于哪一类（引擎实测一致才出）
    spec_by = {s.key: s for s in SPECS}
    for key, timing in sorted(verified.items()):
        spec = spec_by[key]
        n = Names()
        name = source_name(key, spec.kind)
        face = _face(n, key, spec.kind)
        tr = next(r for r in by[key] if r["split"] == "train")
        gold = BEFORE_TXT if timing == "before" else AFTER_TXT
        fact = f"play_timing/{key}"
        m = base | {"origin": "merged_v6/play_timing", "entity_id": key, "fact_key": fact, "timing": timing}
        what = "能力" if spec.kind == "power" else "遗物"
        trig = n.card(tr["trigger"])
        steps = "；".join(f"{i}. {s}" for i, s in enumerate(tr["lines"], 1))
        rows.append(
            natural_row(
                f"merged_v6/play_timing/{key}/natural",
                f"{what}「{name}」（{face}）的效果，是在你打出牌时就生效，还是在那张牌结算完之后才生效？",
                f"规则：{flow}。\n应用：引擎实测打出{trig}：{steps}。\n结论：「{name}」{gold}。",
                m | {"answer_value": timing},
            )
        )
        ch, letter = choices_for(gold, [x for x in TIMING_CHOICES if x != gold], fact)
        rows.append(
            protocol_row(
                f"merged_v6/play_timing/{key}/choice",
                f"「{name}」（{what}）的效果在什么时候生效？",
                letter,
                "choice",
                m,
                choices=ch,
            )
        )
        rows.append(
            protocol_row(
                f"merged_v6/play_timing/{key}/yes_no",
                f"判断：打出一张触发「{name}」的牌时，「{name}」的效果在这张牌自身效果结算之前就生效。成立吗？",
                timing == "before",
                "yes_no",
                m,
            )
        )
        ex = next(r for r in by[key] if r["split"] == "exam")
        ech, eletter = choices_for(gold, [x for x in TIMING_CHOICES if x != gold], "x" + fact)
        em = {k: v for k, v in m.items() if k not in ("category", "entity_id", "question_type")} | {
            "exam_skill": "play_timing",
            "situation_in_train_by_design": True,
            "trigger": ex["trigger"],
        }
        items.append(
            exam_record(
                f"merged_v6/exam/play_timing/{key}",
                f"你有{what}「{name}」（{face}），打出{n.card(ex['trigger'])}（{n.text(ex['trigger']).split('（', 1)[1].rstrip('）')}）。「{name}」的效果在什么时候生效？",
                eletter,
                "choice",
                em,
                choices=ech,
                category="rules",
                entity=key,
                qtype="play_timing",
            )
        )
    # 3) 配对应用题：同一局面分别配“打出时生效”与“打出后生效”的能力
    for p in pairs:
        n = Names()
        pw = n.power(p["power"])
        trig = n.card(p["trigger"])
        relic = n.relic("RUNIC_PYRAMID")
        strike = n.card("STRIKE_IRONCLAD")
        q = (
            f"{n.char('IRONCLAD')}对战{n.mon('SHRINKER_BEETLE')}，带着{relic}（{n.text_relic('RUNIC_PYRAMID').split('（', 1)[1].rstrip('）')}），"
            f"身上有能力「{pw}」（{n.text(p['power']).split('（', 1)[1].rstrip('）')}）。这回合你已经打出2张{strike}，"
            f"现在手里有{p['hand_before']}张牌（手牌上限10张），抽牌堆里还有牌。"
            f"你打出本回合第3张攻击牌{n.text(p['trigger'])}。{trig}抽到了几张牌？结算完后手里有几张牌？"
        )
        gold = {"抽到的牌数": p["drew"], "最后手牌张数": p["hand_after"]}
        timing = "before" if p["power"] == PAIR_BEFORE else "after"
        gen = "；".join(f"「{n.card(c)}」进入{'手牌' if pile == 'hand' else '弃牌堆'}" for c, pile in p["generated"])
        concl = (
            f"「{pw}」在打出时就生效，复制品先占了手牌空位，{trig}自己的抽牌"
            + ("落空" if p["drew"] == 0 else f"抽到{p['drew']}张")
            if timing == "before"
            else f"「{pw}」要等{trig}结算完才生效：先抽到{p['drew']}张牌，随后加入的随机攻击牌" + (f"（{gen}）" if gen else "")
        )
        steps = "；".join(f"{i}. {s}" for i, s in enumerate(p["steps"], 1))
        key = f"{p['power']}/{p['trigger']}/{int(p['drop_one'])}"
        fact = f"play_timing_pair/{key}"
        m = base | {
            "origin": "merged_v6/play_timing_pair",
            "entity_id": p["power"],
            "card_ids": [p["power"], p["trigger"], "OFFERING", "STRIKE_IRONCLAD"],
            "fact_key": fact,
            "timing": timing,
            "seed": p["seed"],
        }
        ans = (
            f"规则：{flow}。\n应用：{steps}。\n"
            f"结论：{concl}；{trig}抽到{p['drew']}张，最后手里{p['hand_after']}张。"
        )
        if p["split"] == "train":
            rows.append(natural_row(f"merged_v6/play_timing_pair/{key}/natural", q, ans, m | {"answer_value": gold}))
            rows.append(protocol_row(f"merged_v6/play_timing_pair/{key}/json", q, gold, "json_object", m))
        else:
            em = {k: v for k, v in m.items() if k not in ("category", "entity_id", "question_type")} | {
                "exam_skill": "play_timing",
                "steps_reference": p["steps"],
            }
            items.append(
                exam_record(
                    f"merged_v6/exam/play_timing_pair/{key}",
                    q,
                    gold,
                    "json_object",
                    em,
                    category="rules",
                    entity=p["power"],
                    qtype="play_timing",
                    character="ironclad",
                )
            )
    report["verified"] = verified
    report["train_rows"] = len(rows)
    report["exam_items"] = len(items)
    return rows, items, report


PAIR_CASES = (
    ("train", "FLASH_OF_STEEL", False),
    ("train", "FLASH_OF_STEEL", True),
    ("exam", "PILLAGE", False),
    ("exam", "PILLAGE", True),
)


def all_pairs() -> list[Record]:
    out = []
    for split, trig, drop in PAIR_CASES:
        for power in (PAIR_BEFORE, PAIR_AFTER):
            r = pair_case(power, trig, drop)
            r["split"] = split
            out.append(r)
    return out
