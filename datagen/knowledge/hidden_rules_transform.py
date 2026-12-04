"""在冻结的 hidden_rules_v1 六组后追加变化题、U33 与 U32 补题。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any

from datagen.knowledge import hidden_rules_v1 as base
from datagen.knowledge import merged_v5 as v5
from datagen.knowledge import terminology
from datagen.knowledge.merged_v3.build import write_jsonl
from sim.env import SpireEnv

Record = dict[str, Any]
PREFIX = {
    "qa.jsonl": "815268b0fc57bd31298dea229a65e2fee2c676eea12b7d2116ea346efb632392",
    "exam.jsonl": "1c4fc28109dd1c1d985b71d2c21f0ce32caca7228135979de009e279f0e99f1a",
}
SEEDS = {"train": 52100, "exam": 52200}
SAMPLE_SEED = 53000
ENTROPY = "熵（在你的回合开始时，变化你手牌中的1张牌。）"
TIERS = {"Common", "Uncommon", "Rare"}
CHARACTERS = {"ironclad": "铁甲战士", "silent": "静默猎手", "defect": "故障机器人", "regent": "储君", "necrobinder": "亡灵契约师"}
POOL_NAMES = {**CHARACTERS, "colorless": "无色", "status": "状态", "curse": "诅咒"}
SOURCES = {
    "transform": ("CardFactory.cs:170–211", "CardModel.cs:738–752", "CardSelectCmd.cs:589–599", "CardCmd.cs:385–451", "EntropyPower.cs:20–32", "Astrolabe.cs:19–27", "cards/colorless/helpers.rs:837–1064", "cards/spec_index.rs:1834–1885,2384–2386", "run_callbacks.rs:118–185"),
    "hopper_recovery": ("SpecialCardReward.cs:86–105", "SwipePower.cs:50–78", "sim/patches/README.md:109–116", "tests/test_stolen_card_reward.py"),
    "event_eligibility": ("docs/U32事件资格核对.md", "tests/test_event_eligibility_patch.py", "sim/patches/0007-event-eligibility.patch"),
}


def card_db() -> dict[str, Record]:
    return v5.gamedb("cards")


def name(cid: str) -> str:
    value = terminology.official_name(cid, "card")
    assert value, cid
    row = card_db()[cid]
    return f"{CHARACTERS[row['character']]}的{value}" if row['rarity'] == "Basic" else value


def pool(cid: str) -> str:
    row = card_db()[cid]
    rarity = row["rarity"]
    if rarity == "Status":
        return "status"
    if rarity == "Curse":
        return "curse"
    if rarity in {"Event", "Ancient", "Token", "Quest"}:
        return "colorless"
    return row["character"]


# 名称题限双方可逐项核对的候选。不能在战斗中生成的例子另外列明。
EXAMPLES = (
    "ANGER", "ARMAMENTS", "FLAME_BARRIER", "DEMON_FORM", "FEED",
    "ACROBATICS", "DASH", "NIGHTMARE", "FINESSE", "PANACHE", "JACKPOT", "ENTROPY", "HAND_OF_GREED",
    "WOUND", "DAZED", "BURN", "SOOT", "FRANTIC_ESCAPE", "DOUBT", "DECAY", "CLUMSY", "ASCENDERS_BANE",
    "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "STRIKE_SILENT", "BREAK", "DUAL_WIELD", "LANTERN_KEY", "SOUL",
)
NO_COMBAT = {"ASCENDERS_BANE", "FEED", "NIGHTMARE", "HAND_OF_GREED", "SOOT", "FRANTIC_ESCAPE"}


def possible(original: str, result: str, combat: bool) -> bool:
    """只判本组题目的示例；本组不出战斗外状态牌目标题。"""
    if not combat and (pool(original) == "status" or original in {"LANTERN_KEY", "ASCENDERS_BANE"}):
        raise ValueError("该原牌不在此组的战斗外默认变化题范围")
    row = card_db()[result]
    tiers = {"Status"} if pool(original) == "status" else {"Curse"} if pool(original) == "curse" else TIERS
    return result != original and row["character"] == pool(original) and row["rarity"] in tiers and not (combat and result in NO_COMBAT)


def facts() -> list[tuple[str, str, str, str, str, tuple[str, ...]]]:
    return [
        ("transform", "owner", "铁甲战士牌组中混有一张静默猎手普通牌。默认随机变化用谁的牌池？", "持有者与普通角色牌的所属角色不同时，默认变化按哪个角色取池？", "原牌所属角色的牌池", ("持有者的角色牌池", "所有角色的牌池", "只用无色池")),
        ("transform", "basic", "普通的打击和防御被随机变化时，结果仍是基础牌吗？", "默认随机变化基础打击时，候选稀有度是哪三档？", "同角色的普通、罕见、稀有牌", ("同角色的基础牌", "只限同角色普通牌", "先古、事件、任务牌")),
        ("transform", "colorless", "普通、罕见或稀有的无色牌默认变成什么颜色？", "默认随机变化一张稀有无色牌，保留哪类牌池？", "无色牌池", ("本角色牌池", "诅咒牌池", "所有角色的牌池")),
        ("transform", "special", "先古、事件和衍生牌默认随机变化走哪个池？", "不自定义结果的变化，先古牌、事件牌、衍生牌会变成哪类牌？", "无色池中的普通、罕见或稀有牌", ("各自原稀有度的牌", "当前角色的基础牌", "所有颜色的稀有牌")),
        ("transform", "curse", "默认变化一张可选的诅咒，会得到哪类牌？", "诅咒参与默认变化时，应该在哪个池里找替换牌？", "诅咒牌池", ("状态牌池", "同角色牌池", "无色牌池")),
        ("transform", "status", f"{ENTROPY}让伤口变化，走哪类池？", f"{ENTROPY}变化一张状态牌，输出会属于什么牌池？", "本场可生成的状态牌池", ("无色牌池", "诅咒牌池", "当前角色的普通牌池")),
        ("transform", "selection_weight", "默认变化抽结果时，先抽稀有度还是直接抽牌？", "默认变化如何在有普通、罕见、稀有三个档的合格池中取样？", "直接等概率抽一张候选牌；各稀有度的机会由候选张数决定", ("三个稀有度各三分之一", "沿用战斗稀有牌保底", "先抽原牌的稀有度")),
        ("transform", "self", "默认随机变化会抽回原牌吗？", "战斗内外的默认变化怎样处理与原牌同名同牌种的候选？", "排除原牌的卡牌身份，连不同升级状态也排除", ("只排除相同升级状态", "仍可以抽回原牌", "排除原牌所属池的全部牌")),
        ("transform", "eternal", "牌组中带永恒的牌能被普通变化选牌选中吗？", "战斗外普通变化选牌怎么对待永恒牌？", "排除永恒牌", ("只排除永恒诅咒", "只有升级后才能选择", "允许选择所有永恒牌")),
        ("transform", "quest", f"灯火钥匙在战斗外的普通变化选牌里不能选；若在战斗内被{ENTROPY}变化会走哪个池？", f"{ENTROPY}变化手中的任务牌会得到哪类结果？", "普通、罕见或稀有的无色牌", ("另一张任务牌", "当前角色的基础牌", "只会变成诅咒")),
        ("transform", "copy", "默认变化带升级和附魔的牌，结果会继承原牌的升级与附魔吗？", "没有后续额外效果时，默认变化怎样处理原牌的升级和附魔？", "用新牌替换，不继承原牌的升级或附魔", ("全部继承", "只继承升级", "只继承附魔")),
        ("transform", "combat_filter", "同一张普通角色牌在战斗内变化，候选比战斗外多哪条限制？", "战斗中默认变化与战斗外默认变化的候选资格有什么区别？", "战斗内额外排除不能在战斗中生成的牌", ("战斗内只接受罕见牌", "战斗外只接受稀有牌", "两者都会排除任何攻击牌")),
        ("transform", "astrolabe", "选择星盘的变化时，结果为什么会升级？", "星盘的变化结果升级，是继承原牌升级还是星盘额外升级？", "星盘在变化时另外升级结果牌", ("只继承原牌的升级", "所有变化都自动升级", "只给原牌附魔")),
        ("transform", "scope", f"{ENTROPY}把一张牌变掉后，整局牌组里的原牌会被替换吗？", "在战斗中被变化的那张手牌，会连同牌组原牌一起永久变化吗？", "只替换本场战斗中的牌，主牌组不受影响", ("主牌组同时永久变化", "本场手牌不变，只改牌组", "原牌永久移除且不加入新牌")),
        ("hopper_recovery", "skip", "击杀持牌的偷窃草蜢后，若跳过取回奖励，原牌和金币怎样结算？", "偷窃草蜢已击杀，决定在专属奖励中放弃取回，金币会跟着消失吗？", "原牌永久移除，金币照拿", ("原牌自动回到牌组", "原牌移除且金币取消", "只退还原牌但不给金币")),
        ("hopper_recovery", "take", "击杀持牌的偷窃草蜢后，点取回拿到的是原牌还是随机牌？", "领取偷窃草蜢专属返还时，被偷牌原有的升级和附魔怎样处理？", "取回带原升级与附魔的原牌", ("只拿一张随机牌", "只保留升级", "只保留附魔")),
    ] + event_facts()


def event_facts() -> list[tuple[str, str, str, str, str, tuple[str, ...]]]:
    rows = (
        ("choir", "冷光合唱团", "至少149金币，且玩家遗物袋至少有一件当前可用的遗物", ("只要149金币", "只要有可用遗物", "至少100金币且有药水")),
        ("grove", "变形灵林谷", "至少100金币，且牌组至少两张可变化的牌", ("至少100金币且牌组至少两张任意牌", "只要有100金币", "只要有一张可变化的牌")),
        ("wood", "木雕", "牌组至少一张可移除的基础牌", ("牌组至少一张普通稀有度牌", "任意基础牌均可，包括永恒", "只要有可接受蛇行的牌")),
        ("bridge", "滑脚木桥", "已通过楼层数大于6，且牌组至少有一张可移除牌", ("已通过楼层数达到6就行", "只要有至少一张可移除牌", "只要牌组有牌且经过7层")),
        ("whirlpool", "螺旋漩涡", "至少一张能接受涡旋的基础打击或防御", ("任意一张名称含打击的牌", "任意一张未附魔的基础牌", "只要有一张普通攻击牌")),
        ("holes", "人形洞穴之地", "至少一张能接受完美契合的牌，合格X费牌也算", ("必须有固定费用牌", "必须有稀有能力牌", "必须有至少一张已附魔牌")),
    )
    return [("event_eligibility", key, f"{event}的完整入池资格是什么？",
             f"仅看事件自身的资格检查，{event}满足什么条件才有资格进入抽选？", correct, wrong)
            for key, event, correct, wrong in rows] + [
        ("event_eligibility", "wood_targets", "木雕的鸟、圆环与蛇使用同一批目标吗？", "木雕的两个变化选项和蛇行选项分别筛哪类牌？",
         "鸟和圆环选可变化的基础牌；蛇按蛇行资格选，未必是基础牌", ("三个选项都只允许基础牌", "三个选项都允许永恒基础牌", "蛇只允许X费牌")),
        ("event_eligibility", "whirlpool_targets", "螺旋漩涡的观察选项能给任意未附魔牌加涡旋吗？", "螺旋漩涡的观察使用什么选牌资格？",
         "与入池筛选相同，只允许能接受涡旋的基础打击或防御", ("允许任意基础牌", "允许任意未附魔攻击或技能", "只允许非基础牌")),
    ]


# 同一组涉及相同原牌／目标的一对条件（战斗内外）归同一份数据。
def case_rows():
    for original, result, combat in product(EXAMPLES, EXAMPLES, (False, True)):
        if not combat and (pool(original) == "status" or original in {"LANTERN_KEY", "ASCENDERS_BANE"}):
            continue
        # 状态原牌只在熵的真实战斗路径出现；衍生牌不写进常规牌组。
        if not combat and card_db()[original]["rarity"] == "Token":
            continue
        truth = possible(original, result, combat)
        context = f"{ENTROPY}生效，你本次变化手牌中的{name(original)}。" if combat else f"战斗外对牌组中的{name(original)}执行一次默认随机变化。"
        yield "transform", "possible", (original, result), (
            f"{context}候选里可能出现{name(result)}吗？",
            f"{context}判断：这次可以得到{name(result)}。"), truth
    bases = ("STRIKE_IRONCLAD", "STRIKE_SILENT", "DEFEND_IRONCLAD", "DEFEND_SILENT", "STRIKE_DEFECT", "DEFEND_DEFECT", "STRIKE_REGENT", "DEFEND_REGENT", "STRIKE_NECROBINDER", "DEFEND_NECROBINDER")
    for cid, size, replace in product(bases, (11, 13, 18, 22, 26, 31), (False, True)):
        operation = "默认变化" if replace else "移除"
        yield "transform", "size", (cid, size), (
            f"牌组有{size}张。你想让牌组少一张且不新增任何牌。单独{operation}一张{name(cid)}能做到吗？",
            f"牌组原有{size}张，没有额外效果。选择{operation}一张{name(cid)}，能只删原牌而让总数减一吗？"), not replace
    for cid, wanted in product(("DOUBT", "DECAY", "CLUMSY", "INJURY", "REGRET", "DASH", "ACROBATICS", "BASH", "FINESSE", "PANACHE", "BREAK", "DUAL_WIELD"), ("诅咒", "无色", "铁甲战士", "静默猎手")):
        yield "transform", "plan", (cid, wanted), (
            f"你是铁甲战士，牌组中有{name(cid)}。想用一次默认变化确保新牌来自{wanted}池，选这张原牌可行吗？",
            f"铁甲战士可变化{name(cid)}，目标是保证结果在{wanted}牌池。只考虑默认变化，判断这个计划能否达成。"), POOL_NAMES[pool(cid)] == wanted
    for cid, gold, skip in product(("BATTLE_TRANCE", "BLUDGEON", "DEMON_FORM", "BASH", "ANGER", "DOUBT", "ACROBATICS", "FINESSE"), (85, 93, 107, 124, 152, 181), (False, True)):
        action = "跳过取回" if skip else "取回原牌"
        yield "hopper_recovery", "gold", (cid, gold), (
            f"击杀偷窃草蜢、已结算金币后，你有{gold}金币。它偷的是{name(cid)}。{action}后，你能保留这笔金币并让这张牌永久离开牌组吗？",
            f"偷窃草蜢已经被击杀。专属奖励对应{name(cid)}，钱包显示{gold}金币。判断：{action}将永久少这张牌，且金币不变。"), skip
    for gold, available in product((140, 145, 148, 149, 150, 156, 161, 170), (0, 1, 2, 3, 4, 5)):
        yield "event_eligibility", "choir", (gold, available), (f"你有{gold}金币，玩家遗物袋还有{available}件当前可用的遗物。你满足冷光合唱团的入池条件吗？", f"金币{gold}，遗物袋可用件数{available}。判断：冷光合唱团自身的入池检查通过。"), gold >= 149 and available > 0
    for gold, valid, eternal in product((91, 97, 99, 100, 101, 110, 120), (0, 1, 2, 3, 4), (1, 2)):
        yield "event_eligibility", "grove", (gold, valid, eternal), (f"你有{gold}金币，牌组只有{valid}张可变化的非任务牌和{eternal}张永恒牌。变形灵林谷能通过入池检查吗？", f"钱包{gold}金币，牌组由{valid}张可变的普通目标和{eternal}张永恒牌组成。判断：变形灵林谷满足自身入池门槛。"), gold >= 100 and valid >= 2
    for floor, valid in product(range(4, 15), (0, 1, 2, 4)):
        yield "event_eligibility", "bridge", (floor, valid), (f"你已通过{floor}层，牌组里只有{valid}张可移除牌，其余都是永恒。够资格遇见滑脚木桥吗？", f"已通过楼层数为{floor}，可移除牌有{valid}张。判断：滑脚木桥的门槛已经满足。"), floor > 6 and valid > 0
    for cid, enchant, spare in product(("WHIRLWIND", "SKYE", "DEFEND_IRONCLAD", "STRIKE_IRONCLAD", "BASH", "DAZED", "DOUBT", "LANTERN_KEY"), (True, False), (1, 2, 3, 4)):
        if cid not in card_db() or (enchant and card_db()[cid]["type"] not in {"Attack", "Skill", "Power"}):
            continue
        tag = "（已附魔）" if enchant else "（未附魔）"
        text = f"牌组有{name(cid)}{tag}，此外只有{spare}张已附魔的防御。"
        yield "event_eligibility", "holes", (cid, enchant, spare), (text + "人形洞穴之地能通过入池检查吗？", text + "判断：此时至少有一张牌能满足人形洞穴之地的入池要求。"), not enchant and cid not in {"DAZED", "DOUBT", "LANTERN_KEY"}


def records() -> tuple[list[Record], list[Record], list[tuple[Record, str]]]:
    train, exam, refs = [], [], []

    def add(group, kind, split, key, prompt, form, answer, wrong=(), scene=None):
        sid = f"{base.NAME}/extension/{group}/{kind}/{split}/{key}"
        qtype = "rule" if kind == "recall" else "application"
        meta: Record = {"category": "hidden_rules", "rule_group": group, "rule_kind": kind,
                "origin": "hidden_rules_transform", "source_class": "base", "entity_id": None, "character": None,
                "template_id": f"extension/{group}/{kind}/{split}",
                "question_type": qtype,
                "answer_sources": [{"kind": "rule_reference", "path": p} for p in SOURCES[group]]}
        if scene:
            meta.update(scenario_key=scene, seed=SEEDS[split])
        choices = None
        if form == "choice":
            choices, answer = v5.choices_for(answer, list(wrong), sid)
        row = v5.protocol_row(sid, prompt, answer, form, meta, choices=choices)
        item = v5.exam_record(sid, prompt, answer, form, meta, category="hidden_rules", entity=None,
                              qtype=qtype, choices=choices)
        (train if split == "train" else exam).append(row if split == "train" else item)
        refs.append((item, row["completion"][0]["content"]))

    for group, key, q, e, answer, wrong in facts():
        add(group, "recall", "train", key, q, "choice", answer, wrong)
        add(group, "recall", "exam", key, e, "choice", answer, wrong)
    buckets = {}
    for group, kind, state, prompts, truth in case_rows():
        scene = base.digest(("extension", group, kind, state))
        split = "exam" if int(scene, 16) % 4 == 0 else "train"
        buckets.setdefault((group, kind, split, truth), []).append((scene, prompts))
    for (group, kind, split, truth), options in sorted(buckets.items()):
        size = (40 if split == "train" else 16) if kind == "possible" else (8 if split == "train" else 3)
        size = min(size, len(options), len(buckets[group, kind, split, not truth]))
        if size == 0:
            raise ValueError(f"没有平衡样本：{group}/{kind}/{split}")
        rng = random.Random(f"{SEEDS[split]}:{group}:{kind}:{truth}")
        for scene, prompts in rng.sample(options, size):
            prompt = prompts[split == "exam"]
            add(group, kind, split, base.digest(prompt), prompt, "yes_no", truth, scene=scene)
    random.Random(SEEDS["train"]).shuffle(train)
    random.Random(SEEDS["exam"]).shuffle(exam)
    return train, exam, refs


@cache
def by_engine_id() -> dict[str, str]:
    mapping = {base.canonical_id(cid): cid for cid in card_db()}
    mapping.update({key + "card": cid for key, cid in list(mapping.items()) if key + "card" not in mapping})
    return mapping


def combat_transform(seed: int, cid: str, *, enhanced: bool = False) -> Record:
    import sts2_rs

    native: Any = sts2_rs
    cs = native.build_scenario_state(seed=seed, character="Ironclad", deck=["ENTROPY", cid + ("+1" if enhanced else "")],
                                     hp=100, max_hp=100, relics=[], encounter="SHRINKER_BEETLE_WEAK", game_version=base.VERSION)
    raw = native.state_to_dict(cs)
    original = next(c for c in raw["deck"]["hand"] if c["id"] != "ENTROPY")
    if enhanced:
        original.update(enchantment="SWIFT", enchantment_amount=1)
    raw["deck"]["hand"] = [c for c in raw["deck"]["hand"] if c["id"] == "ENTROPY"]
    raw["deck"]["draw_pile"] = [original]
    cs = native.state_from_dict(raw)
    cs.apply_step(next(a for a in cs.legal_actions() if a["action"] == "play"))
    cs.apply_step({"action": "end_turn"})
    hand = native.state_to_dict(cs)["deck"]["hand"]
    assert len(hand) == 1
    return hand[0]


def deck_transform(seed: int, cid: str, *, enhanced: bool = False) -> Record | None:
    env = SpireEnv().reset(seed, mode="agent", neow_start=False)
    rm: Any = env.rm
    original: Record = {"id": cid}
    if enhanced:
        original.update(upgraded=True, enchantment="SWIFT", enchantment_amount=1)
    assert rm.debug_set_master_deck([original, "BASH", "ANGER", "DEFEND_IRONCLAD"]) == []
    rm.debug_queue_deck_transforms(1)
    indices = rm.transform_select_deck_indices()
    if 0 not in indices:
        return None
    rm.take_action({"action": "transform_deck_card", "idx": indices.index(0)})
    assert len(rm.master_deck_detailed()) == 4
    cid, upgraded = rm.master_deck_detailed()[-1]
    return {"id": cid, "upgraded": upgraded, "enchantment": rm.master_deck_enchantments()[-1]}


SAMPLE_CARDS = ("ANGER", "ACROBATICS", "DASH", "FINESSE", "WOUND", "DAZED", "DOUBT", "DECAY", "STRIKE_IRONCLAD", "BREAK", "DUAL_WIELD", "LANTERN_KEY", "SOUL", "ASCENDERS_BANE")


def verify(samples: int = 600) -> Record:
    rows = []
    support: dict[tuple[bool, str], set[str]] = {}
    for combat, cid in product((True, False), SAMPLE_CARDS):
        counts: Counter[str] = Counter()
        blocked = 0
        for seed in range(SAMPLE_SEED, SAMPLE_SEED + samples):
            row = combat_transform(seed, cid) if combat else deck_transform(seed, cid)
            if row is None:
                blocked += 1
                continue
            result = by_engine_id()[base.canonical_id(row["id"])]
            card = card_db()[result]
            assert cid != result and not row["upgraded"] and not row.get("enchantment")
            expected = pool(cid)
            assert card["character"] == expected, (cid, result, combat)
            assert card["rarity"] in ({"Curse"} if expected == "curse" else {"Status"} if expected == "status" else TIERS)
            assert not (combat and result in NO_COMBAT)
            counts[card["rarity"]] += 1
            support.setdefault((combat, expected), set()).add(result)
        assert blocked == (samples if not combat and cid in {"LANTERN_KEY", "ASCENDERS_BANE"} else 0)
        rows.append({"card": name(cid), "combat": combat, "samples": samples, "blocked": blocked,
                     "observed_pool": POOL_NAMES[pool(cid)] if counts else None,
                     "rarities": dict(counts)})
    # 样本量充足时，所有可能性题的正例目标至少在同一模式、同一输出池出现过。
    if samples >= 600:
        for cid, target, combat in product(EXAMPLES, EXAMPLES, (True, False)):
            if not combat and (pool(cid) == "status" or cid in {"LANTERN_KEY", "ASCENDERS_BANE", "SOUL"}):
                continue
            if possible(cid, target, combat):
                assert target in support[combat, pool(cid)], (cid, target, combat)
    for transform in (combat_transform, deck_transform):
        replacement = transform(SAMPLE_SEED, "STRIKE_IRONCLAD", enhanced=True)
        assert replacement and not replacement["upgraded"] and not replacement.get("enchantment")
    return {"samples_per_row": samples, "seed_start": SAMPLE_SEED, "cells": rows}


def _prefixes(train: list[Record], exam: list[Record]) -> dict[str, str]:
    values = {}
    for fname, rows in (("qa.jsonl", train), ("exam.jsonl", exam)):
        value = hashlib.sha256("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()).hexdigest()
        if value != PREFIX[fname]:
            raise ValueError(f"前六组的 {fname} 与冻结版本不同：{value}")
        values[fname] = value
    return values


def build(out: Path = base.OUT, samples: int = 600) -> Record:
    prior_path = base.OUT / "build_report.json"
    prior = json.loads(prior_path.read_text()) if prior_path.is_file() else {}
    train, exam, refs = base.make_records()
    prefixes = _prefixes(train, exam)
    new_train, new_exam, new_refs = records()
    # 基础门禁保留原种子策略；独立扩展的种子范围单独核对。
    for split, rows in (("train", new_train), ("exam", new_exam)):
        assert all("seed" not in row["metadata"] or row["metadata"]["seed"] == SEEDS[split] for row in rows)
    train += new_train
    exam += new_exam
    refs += new_refs
    # 旧门禁只接受旧题库的两个种子区间。只在校验副本中映射，落盘不变。
    audit_exam = [row if row["metadata"].get("seed") != SEEDS["exam"] else
                  {**row, "metadata": {**row["metadata"], "seed": base.HOLDOUT.start}} for row in exam]
    audit = base.validate(train, audit_exam, refs)
    result = {**audit, "qa_rows": len(train), "exam_rows": len(exam), "prior_prefix_sha256": prefixes,
              "distribution": base.summarize(train, exam), "verification": {**prior.get("verification", {}), "transform": verify(samples)}}
    result["sha256"] = {name: write_jsonl(out / name, rows) for name, rows in (("qa.jsonl", train), ("exam.jsonl", exam))}
    (out / "build_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=base.OUT)
    parser.add_argument("--samples", type=int, default=600)
    args = parser.parse_args()
    result = build(args.out, args.samples)
    print(json.dumps({k: result[k] for k in ("qa_rows", "exam_rows", "strict_passed", "checks", "sha256")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
