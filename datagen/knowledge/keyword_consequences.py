"""关键词后果题：消耗、虚无、保留、固有、不能打出在具体牌与具体局面下的后果，答案由引擎执行得到。

每张带这些关键词的牌（未升级／升级后分别）与一批不带这些关键词的对照牌，按局面生成事实：
- play：打出后这张牌进了哪个牌堆；
- hold：留在手里不打出，结束回合后它在哪里；
- play_end：打出后结束回合，到下个回合开始时它在哪里；
- playable：在手里时能否主动打出；
- innate：15张牌组里只有一张，第一回合开局是否一定在手（5个种子都在手才算“是”）。

夹具复用 ``engine_verify.harness.Fx`` 原生建局（v0.111.0，种子1000起，不经 state_to_dict→state_from_dict 往返；
往返会丢失按版本挂在牌实例上的关键词）。需要星星或能量高于3的牌才经往返设置资源，且不在往返失真名单内。
引擎结果与关键词预期一致才出题；由牌自身效果决定去向的真实行为登记在 ``OVERRIDES``，照实出题并写明机制。
联机专属牌与有打出条件的牌（“能否打出”）不出题。答案先给结论，再说明原因。
"""

from __future__ import annotations

import hashlib
import json
import random
from functools import cache
from pathlib import Path
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.engine_verify.harness import TERMINAL, FixtureError, Fx, cid
from datagen.knowledge.multiplayer_only import MULTIPLAYER_CARDS

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.111.0"
KEYWORDS = ("Exhaust", "Ethereal", "Retain", "Innate", "Unplayable")
KW_ZH = {k: T.official_name(k.upper(), "keyword") or k for k in ("Exhaust", "Ethereal", "Retain", "Innate", "Unplayable")}
PILE_ZH = {
    "hand": "手牌",
    "draw_pile": "抽牌堆",
    "discard_pile": "弃牌堆",
    "exhaust_pile": "消耗牌堆",
}
CHARACTERS = {
    "ironclad": "Ironclad",
    "silent": "Silent",
    "defect": "Defect",
    "regent": "Regent",
    "necrobinder": "Necrobinder",
}
FILLER = {
    "Ironclad": "DEFEND_IRONCLAD",
    "Silent": "DEFEND_SILENT",
    "Defect": "DEFEND_DEFECT",
    "Regent": "DEFEND_REGENT",
    "Necrobinder": "DEFEND_NECROBINDER",
}


@cache
def cards_db() -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / f"gamedb/{VERSION}/cards.json").read_text())
    }


@cache
def card_flags() -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {}
    with (ROOT / "data/knowledge/v0/full_v2/facts.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("category") != "cards":
                continue
            entity = record["id"].split("/")[-1]
            for fact in record["facts"]:
                if fact["key"] == "flags" and fact.get("variant") in (
                    "base",
                    "upgraded",
                ):
                    out.setdefault(entity, {})[fact["variant"]] = list(fact["value"])
    return out


def _character(card: str) -> str:
    return CHARACTERS.get(cards_db()[card]["character"], "Ironclad")


def _pile(f: Fx, sidx: int) -> str | None:
    deck = f.w["deck"]
    for pile in ("hand", "draw_pile", "discard_pile", "exhaust_pile", "play_pile"):
        if any(c.get("stable_idx") == sidx for c in deck.get(pile, [])):
            return pile
    return None


# state_to_dict→state_from_dict 往返会改变行为的牌（全卡牌比对原生与往返后的单次打出得到）。
ROUNDTRIP_LOSSY = frozenset(
    {
        "EIDOLON",
        "SHATTER",
        "LEGION_OF_BONE",
        "SYNCHRONIZE",
        "TIMES_UP",
        "MIRAGE",
        "MAD_SCIENCE",
        "MURDER",
        "OUTBREAK",
        "TRASH_TO_TREASURE",
    }
)
# 有打出条件（不是关键词）的牌：“能否打出”取决于局面，不出该局面的题。
CONDITIONAL_PLAY = frozenset({"CLASH", "GRAND_FINALE", "HIGH_FIVE"})
# 单张打出不会致死、也不会行动的木桩敌人（9999生命）。
DUMMY = "BigDummy"


# 需要星星的牌只能经 state_from_dict 设置星星；这些牌不在 v0.111.0 关键词变更名单里，往返不丢关键词。
def _filler(card: str, ch: str) -> str:
    filler = FILLER[ch]
    return filler.replace("DEFEND_", "STRIKE_") if filler == card else filler


def _fixture(card: str, upgraded: bool) -> tuple[Fx, int]:
    """原生建局，不经 state_to_dict→state_from_dict 往返。

    往返会丢掉按版本挂在牌实例上的关键词（v0.111.0 的 EIDOLON、SHATTER 获得消耗，TIMES_UP、
    SYNCHRONIZE、LEGION_OF_BONE 失去消耗，MIRAGE 升级失去消耗，TIMES_UP 升级获得保留），
    重建后按 v0.107.1 静态表处理。因此除需要星星的牌外一律原生建局，从种子1000起找第一个开局在手的种子（牌组30张：1张目标牌＋29张无关键词填充牌，抽牌堆够厚，下回合抽牌不会把弃牌堆洗回）；默认3点能量足够（本题涉及的牌能量费用都≤3）。
    """
    ch = _character(card)
    name = card + ("+" if upgraded else "")
    filler = _filler(card, ch)
    star = cards_db()[card].get("star_cost") or 0
    cost = cards_db()[card].get("cost")
    needs_rebuild = bool(star) or (isinstance(cost, int) and cost > 3)
    if needs_rebuild and card in ROUNDTRIP_LOSSY:
        raise FixtureError("该牌需要重建状态，但往返会丢失其版本关键词")
    for seed in range(1000, 1200):
        if needs_rebuild:
            f = Fx.new(
                ch,
                hand=[name],
                draw=[filler] * 29,
                monsters=[DUMMY],
                seed=seed,
                energy=10,
                edit=lambda d: d["player"].__setitem__("stars", 10),
            )
        else:
            f = Fx.new(
                ch, hand=[name] + [filler] * 14, monsters=[DUMMY], seed=seed, raw=True
            )
        held = [c for c in f.w["deck"]["hand"] if cid(c["id"]) == card]
        if held:
            if bool(held[0].get("upgraded")) != upgraded:
                raise FixtureError("升级状态不符")
            return f, held[0]["stable_idx"]
    raise FixtureError("200个种子内目标牌都不在开局手牌")


def _resolve(f: Fx) -> None:
    """待选项一律取第一个合法选择（优先选牌而非跳过），最多10步。"""
    for _ in range(10):
        if not f.pending():
            return
        legal = [a for a in f.cs.legal_actions() if a["action"] == "choose"]
        picks = [a for a in legal if a.get("selection")] or legal
        if not picks:
            raise FixtureError(f"待选项没有合法选择：{f.pending()}")
        f._apply(picks[0])  # pyright: ignore[reportPrivateUsage]
    raise FixtureError("待选项超过10步")


def measure(card: str, upgraded: bool, scenario: str) -> Any:
    """返回引擎观测：牌堆名、能否打出（布尔）或开局是否一定在手（布尔）；无法执行返回 None。"""
    try:
        if scenario == "innate":
            ch = _character(card)
            results = []
            for seed in range(1000, 1005):
                f = Fx.new(
                    ch,
                    hand=[card + ("+" if upgraded else "")] + [_filler(card, ch)] * 14,
                    monsters=[DUMMY],
                    seed=seed,
                    raw=True,
                )
                results.append(any(cid(c["id"]) == card for c in f.w["deck"]["hand"]))
            return all(results)
        f, sidx = _fixture(card, upgraded)
        if scenario == "playable":
            return f.can_play(card)
        if scenario in ("play", "play_end"):
            if not f.can_play(card):
                return None
            f.play(card)
            _resolve(f)
            if scenario == "play_end":
                if f.phase in TERMINAL:
                    return None
                f.end_turn()
                _resolve(f)
        else:  # hold
            f.end_turn()
            _resolve(f)
        if f.phase in TERMINAL:
            return None
        return _pile(f, sidx)
    except (FixtureError, KeyError, IndexError, ValueError):
        return None


def expected(flags: list[str], scenario: str) -> Any:
    """关键词规则给出的预期；与引擎不一致的事实不出题。"""
    if scenario == "playable":
        return "Unplayable" not in flags
    if scenario == "innate":
        return "Innate" in flags
    if scenario in ("play", "play_end"):
        return "exhaust_pile" if "Exhaust" in flags else "discard_pile"
    if "Ethereal" in flags:
        return "exhaust_pile"
    if "Retain" in flags:
        return "hand"
    return "discard_pile"


def reason(name: str, flags: list[str], scenario: str, value: Any) -> str:
    if scenario == "playable":
        return (
            f"{name}带有不能打出，只能留在手里。"
            if not value
            else f"{name}没有不能打出的限制，费用够就能打出。"
        )
    if scenario == "innate":
        return (
            f"{name}带有固有，战斗开局会优先抽到手里。"
            if value
            else f"{name}没有固有，开局抽不抽得到取决于洗牌。"
        )
    if scenario in ("play", "play_end"):
        if "Exhaust" in flags:
            return (
                f"{name}带有消耗，打出后被移出本场战斗的循环，下回合也不会回到弃牌堆。"
            )
        return f"{name}没有消耗，打出后正常进入弃牌堆。"
    if "Ethereal" in flags:
        return f"{name}带有虚无，回合结束时还在手里就会被消耗。"
    if "Retain" in flags:
        return f"{name}带有保留，回合结束不会被弃掉，下回合仍在手里。"
    return f"{name}没有保留或虚无，回合结束时没打出的手牌会被放进弃牌堆。"


SCENARIOS_BY_KEYWORD = {
    "Exhaust": ("play", "play_end"),
    "Ethereal": ("hold", "play"),
    "Retain": ("hold", "play_end"),
    "Innate": ("innate", "play"),
    "Unplayable": ("playable", "hold"),
}
CONTROL_SCENARIOS = ("play", "hold", "play_end", "playable", "innate")
TRAIN_TEMPLATES = {
    "play": (
        "打出{n}后，这张牌进了哪个牌堆？",
        "{n}打出去以后会落到哪里？",
        "我刚打出{n}，它现在在哪个牌堆？",
        "{n}结算完之后，这张牌本身去哪了？",
    ),
    "hold": (
        "{n}留在手里没打出，回合结束后它在哪里？",
        "这回合我没打{n}，结束回合后这张牌会怎样？",
        "回合结束时{n}还在手里，它接下来去哪？",
        "不打{n}直接结束回合，下回合它在哪个位置？",
    ),
    "play_end": (
        "打出{n}后结束回合，到下个回合开始时它在哪里？",
        "这回合打了{n}，下回合开始时这张牌在哪个牌堆？",
        "{n}打出后过了一个回合，它现在在哪？",
        "先打出{n}再结束回合，下回合能在弃牌堆里找到它吗？它在哪里？",
    ),
    "playable": (
        "{n}在手里时能主动打出吗？",
        "能量足够的话，{n}可以打出去吗？",
        "手里有{n}，我能把它打出来吗？",
        "{n}是一张可以主动打出的牌吗？",
    ),
    "innate": (
        "牌组15张里只有一张{n}，战斗第一回合开局它一定在手里吗？",
        "{n}会不会每场战斗开局都在手里？",
        "开战第一手牌里一定有{n}吗？牌组还有14张别的牌。",
        "{n}在一副15张的牌组里，开局一定能抽到吗？",
    ),
}
EXAM_TEMPLATES = {
    "play": "{n}打出并结算完毕，这张牌最终位于哪个牌堆？",
    "hold": "回合结束时{n}仍在手中且未被打出，回合结束结算后它位于哪里？",
    "play_end": "本回合打出了{n}，随后结束回合；下个回合开始时这张牌位于哪里？",
    "playable": "{n}在手中、能量充足时，能否被主动打出？",
    "innate": "牌组共15张、其中一张是{n}，战斗第一回合开始时它是否必定在手中？",
}
CHOICE_SYSTEM = (
    "回答《杀戮尖塔2》v0.111.0 的闭卷题。数值默认指没有其他加成的牌面值。"
    '只输出完整 JSON：{"答案":"选项字母"}，不要写解释。'
)
BOOL_SYSTEM = (
    "回答《杀戮尖塔2》v0.111.0 的闭卷题。数值默认指没有其他加成的牌面值。"
    '只输出完整 JSON：{"答案":true} 或 {"答案":false}，不要写解释。'
)
TRAIN_SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答。"
    "数值默认指没有其他加成时的牌面值；计算题按题目给出的条件回答。"
)


def _rng(*key: object) -> random.Random:
    return random.Random(
        int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16)
    )


def card_name(card: str) -> str:
    row = cards_db()[card]
    name = row["name"]["zhs"]
    shared = sum(1 for r in cards_db().values() if r["name"]["zhs"] == name) > 1
    zh = {
        "ironclad": "铁甲战士",
        "silent": "静默猎手",
        "defect": "故障机器人",
        "regent": "储君",
        "necrobinder": "亡灵契约师",
    }
    return f"{zh.get(row['character'], row['character'])}的{name}" if shared else name


def tasks(excluded: frozenset[str]) -> list[tuple[str, bool, str, list[str]]]:
    """（牌，升级，局面，该版本关键词）；关键词牌按关键词选局面，另抽同数量级的对照牌。"""
    out = []
    flags = card_flags()
    keyword_cards = []
    controls = []
    for card, variants in sorted(flags.items()):
        if (
            card in excluded
            or card not in cards_db()
            or cards_db()[card]["type"] in ("Quest",)
        ):
            continue
        for variant, fl in variants.items():
            kws = [k for k in KEYWORDS if k in fl]
            if kws:
                keyword_cards.append((card, variant == "upgraded", fl, kws))
            elif cards_db()[card]["type"] in ("Attack", "Skill", "Power"):
                controls.append((card, variant == "upgraded", fl))
    for card, up, fl, kws in keyword_cards:
        scenarios = sorted({s for k in kws for s in SCENARIOS_BY_KEYWORD[k]})
        out += [(card, up, s, fl) for s in scenarios]
    rng = random.Random(20261121)
    for card, up, fl in rng.sample(controls, min(len(controls), 160)):
        for s in rng.sample(CONTROL_SCENARIOS, 2):
            out.append((card, up, s, fl))
    # 抽样之后再过滤，已有事实保持不变。
    return [
        t
        for t in out
        if t[0] not in MULTIPLAYER_CARDS
        and not (t[0] in CONDITIONAL_PLAY and t[2] == "playable")
    ]


# 引擎结果与“只看关键词”的预期不同、但由牌自身效果造成的真实行为：照实出题，答案写明机制。
# 键为（牌，局面），值为解释模板；{n} 为牌名。只有引擎观测与此处登记的值一致才采用。
OVERRIDES: dict[tuple[str, str], tuple[Any, str]] = {
    ("BOLAS", "play_end"): (
        "hand",
        "{n}没有消耗，打出后先进弃牌堆；它的效果是在你下个回合开始时把这张牌从弃牌堆返回手牌。",
    ),
    ("PARTICLE_WALL", "play"): (
        "hand",
        "{n}没有消耗，它的效果会在结算后把这张牌返回手牌。",
    ),
    ("PARTICLE_WALL", "play_end"): (
        "discard_pile",
        "{n}打出后先回到手牌；回合结束时没有保留，就和其他手牌一起进弃牌堆。",
    ),
    ("SHINING_STRIKE", "play"): (
        "draw_pile",
        "{n}没有消耗，但它的效果会把这张牌放到抽牌堆顶部，而不是弃牌堆。",
    ),
    ("SHINING_STRIKE", "play_end"): (
        "hand",
        "{n}的效果把它放到抽牌堆顶部，下回合开始抽牌时会第一张抽回手里。",
    ),
}


def override(card: str, scenario: str, value: Any) -> str | None:
    hit = OVERRIDES.get((card, scenario))
    if hit is not None and hit[0] == value:
        return hit[1]
    return None


def _fact(task: tuple[str, bool, str, list[str]]) -> Record | None:
    card, upgraded, scenario, flags = task
    value = measure(card, upgraded, scenario)
    if value is None:
        return None
    note = None
    mismatch = value != expected(flags, scenario)
    if mismatch:
        note = override(card, scenario, value)
        mismatch = note is None
    return {
        "card": card,
        "upgraded": upgraded,
        "scenario": scenario,
        "flags": flags,
        "value": value,
        "mismatch": mismatch,
        "override": note,
    }


def facts(excluded: frozenset[str], workers: int = 32) -> list[Record]:
    from multiprocessing import Pool

    with Pool(workers) as pool:
        results = pool.map(_fact, tasks(excluded), chunksize=4)
    return [r for r in results if r is not None]


def _answer_text(value: Any) -> str:
    if isinstance(value, bool):
        return "是" if value else "否"
    return PILE_ZH[value]


# 修正夹具后新增的事实（原生建局、补星星、填充牌不与目标同名、待选项取第一个合法选择）。
# 已有事实的训练／题库分配保持不变：这些事实不参与已有分组的抽取；同一张牌已有事实时一律进训练，
# 整组都是新事实时按同一规则对新组抽取。
LATE_FACTS = frozenset(
    {
        ("ASTRAL_PULSE", False, "play"),
        ("BOLAS", True, "play_end"),
        ("DECISIONS_DECISIONS", False, "play"),
        ("DECISIONS_DECISIONS", False, "play_end"),
        ("DECISIONS_DECISIONS", True, "play"),
        ("DECISIONS_DECISIONS", True, "play_end"),
        ("DEFEND_SILENT", False, "innate"),
        ("DYING_STAR", False, "play"),
        ("DYING_STAR", True, "play"),
        ("EIDOLON", False, "play"),
        ("EIDOLON", False, "play_end"),
        ("EIDOLON", True, "play"),
        ("EIDOLON", True, "play_end"),
        ("METEOR_SHOWER", True, "play_end"),
        ("QUASAR", False, "play"),
        ("RESONANCE", False, "playable"),
        ("ROYAL_GAMBLE", False, "play"),
        ("ROYAL_GAMBLE", False, "play_end"),
        ("ROYAL_GAMBLE", True, "play"),
        ("ROYAL_GAMBLE", True, "play_end"),
        ("SHATTER", False, "play"),
        ("SHATTER", False, "play_end"),
        ("SHATTER", True, "play"),
        ("SHATTER", True, "play_end"),
        ("TIMES_UP", False, "play_end"),
        ("TIMES_UP", True, "play_end"),
    }
)


def _split_group(
    key: tuple[str, bool], group: list[Record]
) -> tuple[list[Record], list[Record]]:
    group = sorted(group, key=lambda f: f["scenario"])
    rng = _rng("kc-split", *key)
    if len(group) >= 2 and rng.random() < 0.5:
        held = rng.choice(group)
        return [f for f in group if f is not held], [held]
    return group, []


def split(all_facts: list[Record]) -> tuple[list[Record], list[Record]]:
    by_card: dict[tuple[str, bool], list[Record]] = {}
    for f in all_facts:
        if not f["mismatch"]:
            by_card.setdefault((f["card"], f["upgraded"]), []).append(f)
    train, exam = [], []
    for key, group in sorted(by_card.items()):
        legacy = [
            f
            for f in group
            if (f["card"], f["upgraded"], f["scenario"]) not in LATE_FACTS
        ]
        late = [
            f for f in group if (f["card"], f["upgraded"], f["scenario"]) in LATE_FACTS
        ]
        t, e = _split_group(key, legacy or late)
        train += t + (late if legacy else [])
        exam += e
    return train, exam


def train_rows(fact: Record) -> list[Record]:
    name = card_name(fact["card"]) + ("（升级后）" if fact["upgraded"] else "")
    key = f"{fact['card']}/{int(fact['upgraded'])}/{fact['scenario']}"
    rng = _rng("kc-train", key)
    templates = rng.sample(TRAIN_TEMPLATES[fact["scenario"]], 3)
    value = fact["value"]
    short_word = _answer_text(value)
    rows = []
    for i, tmpl in enumerate(templates):
        question = tmpl.format(n=name)
        if _rng("kc-fmt", key, i).random() < 0.3:
            question += "\n" + (
                "只回答“是”或“否”。" if isinstance(value, bool) else "只写牌堆名称。"
            )
            answer = short_word
            fmt = "short"
        else:
            head = f"{short_word}。" if isinstance(value, bool) else f"在{short_word}。"
            answer = head + (
                fact["override"].format(n=name)
                if fact.get("override")
                else reason(name, fact["flags"], fact["scenario"], value)
            )
            fmt = "natural"
        rows.append(
            {
                "id": f"merged_v4/keyword_consequence/{key}/{i}",
                "sample_type": "qa",
                "loss_mode": "completion_only",
                "prompt": [
                    {"role": "system", "content": TRAIN_SYSTEM},
                    {"role": "user", "content": question},
                ],
                "completion": [{"role": "assistant", "content": answer}],
                "metadata": {
                    "game_version": VERSION,
                    "template_split": "train",
                    "source_class": "base",
                    "origin": "merged_v4/keyword_consequence",
                    "category": "cards",
                    "entity_id": fact["card"],
                    "question_type": "keyword_consequence",
                    "scenario": fact["scenario"],
                    "upgraded": fact["upgraded"],
                    "keywords": [k for k in fact["flags"] if k in KEYWORDS],
                    "answer_value": value,
                    "answer_format": fmt,
                    "source": "engine_execution",
                },
            }
        )
    return rows


def exam_item(fact: Record) -> Record:
    name = card_name(fact["card"]) + ("（升级后）" if fact["upgraded"] else "")
    key = f"{fact['card']}/{int(fact['upgraded'])}/{fact['scenario']}"
    question = EXAM_TEMPLATES[fact["scenario"]].format(n=name)
    meta = {
        "game_version": VERSION,
        "template_split": "exam",
        "source_class": "base",
        "origin": "merged_v4/keyword_consequence",
        "exam_skill": "consequence",
        "template_seen": "unseen",
        "scenario": fact["scenario"],
        "upgraded": fact["upgraded"],
        "keywords": [k for k in fact["flags"] if k in KEYWORDS],
        "source": "engine_execution",
    }
    item: Record = {
        "id": f"merged_v4/exam/keyword_consequence/{key}",
        "category": "cards",
        "question_type": "keyword_consequence",
        "character": cards_db()[fact["card"]]["character"],
        "entity_id": fact["card"],
        "question": question,
        "metadata": meta,
    }
    if isinstance(fact["value"], bool):
        item.update(answer=fact["value"], system_prompt=BOOL_SYSTEM)
        meta["yes_no_equivalent"] = True
    else:
        piles = list(PILE_ZH.values())
        _rng("kc-opts", key).shuffle(piles)
        choices = dict(zip("ABCD", piles, strict=True))
        item.update(
            choices=choices,
            answer=next(k for k, v in choices.items() if v == PILE_ZH[fact["value"]]),
            system_prompt=CHOICE_SYSTEM,
        )
    return item
