"""十五个基础术语；正常v111场景、合法动作、只读观察。人工预览不入训。"""

from __future__ import annotations

from release_config import path as release_path

import json
import re
from pathlib import Path
from typing import Any

from datagen.knowledge.lean_checks import VERSION, _action, _scenario, _wire

CORE = "third_party/spire-mentor/sts2-rs/crates/sts2-core/src/"


def _play(card: str, target: bool = False) -> dict[str, Any]:
    return {"op": "play", "card": card, **({"target": 0} if target else {})}


END = {"op": "end_turn"}


def _run(config: dict[str, Any], steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    state = _scenario({**config, "game_version": VERSION})
    result = [_wire(state)]
    for step in steps:
        state.apply(_action(state, step))
        result.append(_wire(state))
    return result


def _power(w: dict[str, Any], name: str, enemy: bool = False) -> int:
    owner = w["encounter"][0] if enemy else w["player"]
    return sum(p["amount"] for p in owner["powers"] if p["name"] == name)


def execute_checks() -> dict[str, Any]:
    """断言写死预期，输出实际观测；任意不符即拒绝生成。"""
    checks: dict[str, Any] = {}

    def save(key: str, actual: Any, expected: Any) -> None:
        if actual != expected:
            raise AssertionError(f"{key}: {actual!r} != {expected!r}")
        checks[key] = {"status": "passed", "actual": actual, "expected": expected}

    w = _run(
        {"deck": ["BASH", "STRIKE_IRONCLAD"]},
        [_play("BASH", True), _play("STRIKE_IRONCLAD", True), END],
    )
    save(
        "vulnerable",
        [
            w[0]["encounter"][0]["hp"] - w[1]["encounter"][0]["hp"],
            w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"],
            _power(w[1], "VULNERABLE", True),
            _power(w[3], "VULNERABLE", True),
        ],
        [8, 9, 2, 1],
    )
    w = _run(
        {"deck": ["ANGER"], "potions": ["WEAK_POTION"]}, [{"op": "drink"}, END, END]
    )
    save(
        "weak",
        [
            w[1]["encounter"][0]["intents"][0]["effective_amount"],
            w[1]["player"]["hp"] - w[2]["player"]["hp"],
            _power(w[1], "WEAK", True),
            _power(w[2], "WEAK", True),
            _power(w[3], "WEAK", True),
        ],
        [9, 9, 3, 2, 1],
    )
    # Doubt applies Weak naturally at hand turn-end; a 6-point Strike rounds down.
    w = _run(
        {"deck": ["DOUBT", "STRIKE_IRONCLAD"]}, [END, _play("STRIKE_IRONCLAD", True)]
    )
    save("weak_rounding", w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"], 4)
    save("weak_new_at_turn_end", _power(w[1], "WEAK"), 1)
    w = _run(
        {"deck": ["DEFEND_IRONCLAD"], "monsters": ["FROG_KNIGHT"]},
        [END, _play("DEFEND_IRONCLAD"), END],
    )
    save(
        "frail",
        [_power(w[1], "FRAIL"), w[2]["player"]["block"], _power(w[3], "FRAIL")],
        [2, 3, 1],
    )
    for key, potion, card, power, expected in [
        ("strength", "STRENGTH_POTION", "STRIKE_IRONCLAD", "STRENGTH", 8),
        ("dexterity", "DEXTERITY_POTION", "DEFEND_IRONCLAD", "DEXTERITY", 7),
    ]:
        w = _run(
            {"deck": [card], "potions": [potion]},
            [{"op": "drink"}, _play(card, key == "strength"), END],
        )
        value = (
            w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"]
            if key == "strength"
            else w[2]["player"]["block"]
        )
        save(key, [value, _power(w[1], power), _power(w[3], power)], [expected, 2, 2])
    w = _run(
        {"character": "Silent", "deck": ["DEADLY_POISON"]},
        [_play("DEADLY_POISON", True), END, END],
    )
    save(
        "poison",
        [[x["encounter"][0]["hp"], _power(x, "POISON", True)] for x in w],
        [[43, 0], [43, 5], [38, 4], [34, 3]],
    )
    # 再次正常施毒核验首次结算量。
    w = _run(
        {
            "character": "Silent",
            "deck": ["DEADLY_POISON"] * 3,
            "monsters": ["NIBBIT"],
            "potions": ["ENERGY_POTION"],
        },
        [_play("DEADLY_POISON", True), END],
    )
    save(
        "poison_first_tick",
        [
            w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"],
            _power(w[2], "POISON", True),
        ],
        [5, 4],
    )
    w = _run(
        {"character": "Silent", "deck": ["DEADLY_POISON"], "monsters": ["FROG_KNIGHT"]},
        [_play("DEADLY_POISON", True), END],
    )
    save(
        "poison_bypasses_block",
        [
            w[1]["encounter"][0]["block"],
            w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"],
            w[2]["encounter"][0]["block"],
        ],
        [15, 5, 15],
    )
    w = _run(
        {"character": "Necrobinder", "deck": ["NO_ESCAPE"]},
        [_play("NO_ESCAPE", True), END, END],
    )
    save(
        "doom",
        [[x["encounter"][0]["hp"], _power(x, "DOOM", True)] for x in w[1:]],
        [[43, 10], [43, 10], [43, 10]],
    )
    w = _run(
        {"character": "Necrobinder", "deck": ["NO_ESCAPE+1"] * 3},
        [
            _play("NO_ESCAPE", True),
            _play("NO_ESCAPE", True),
            _play("NO_ESCAPE", True),
            END,
        ],
    )
    save(
        "doom_lethal",
        [
            w[3]["encounter"][0]["is_dead"],
            w[4]["encounter"][0]["is_dead"],
            w[4]["player"]["hp"],
        ],
        [False, True, 68],
    )
    for card, kind, initial, later, damage, block, energy in [
        ("ZAP", "Lightning", [3, 8], [3, 8], 16, 0, 2),
        ("COLD_SNAP", "Frost", [2, 5], [2, 5], 0, 10, 2),
        ("DARKNESS", "Dark", [6, 12], [6, 18], 36, 0, 2),
        ("FUSION", "Plasma", [1, 2], [1, 2], 0, 0, 7),
        ("GLASSWORK", "Glass", [4, 8], [3, 6], 12, 0, 2),
    ]:
        w = _run(
            {"character": "Defect", "deck": [card, "DUALCAST"]},
            [_play(card, card == "COLD_SNAP"), END, _play("DUALCAST")],
        )
        values = [
            [x["player"]["orbs"][0]["passive"], x["player"]["orbs"][0]["evoke"]]
            for x in w[1:3]
        ]
        save(
            f"orb/{kind}",
            [
                *values,
                w[2]["encounter"][0]["hp"] - w[3]["encounter"][0]["hp"],
                w[3]["player"]["block"],
                w[3]["player"]["energy"],
                w[3]["player"]["orbs"],
            ],
            [initial, later, damage, block, energy, []],
        )
    w = _run(
        {"character": "Defect", "deck": ["DEFRAGMENT", "GLASSWORK", "DUALCAST"]},
        [_play("DEFRAGMENT"), _play("GLASSWORK"), _play("DUALCAST")],
    )
    save(
        "focus_glass",
        [
            [w[2]["player"]["orbs"][0]["passive"], w[2]["player"]["orbs"][0]["evoke"]],
            w[2]["encounter"][0]["hp"] - w[3]["encounter"][0]["hp"],
        ],
        [[5, 10], 20],
    )
    w = _run({"character": "Defect", "deck": ["RAINBOW"]}, [_play("RAINBOW")])
    save("dark_initial", w[1]["player"]["orbs"][2]["evoke"], 6)
    save("orb_slots", w[0]["player"]["orb_slots"], 3)
    w = _run(
        {"character": "Defect", "deck": ["RAINBOW", "COLD_SNAP"]},
        [_play("RAINBOW"), _play("COLD_SNAP", True)],
    )
    save(
        "orb_fifo",
        [[o["type"] for o in x["player"]["orbs"]] for x in w],
        [[], ["Lightning", "Frost", "Dark"], ["Frost", "Dark", "Frost"]],
    )
    save(
        "orb_fifo_energy_damage",
        [
            [x["player"]["energy"] for x in w],
            w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"],
        ],
        [[3, 1, 0], 14],
    )
    w = _run(
        {"character": "Defect", "deck": ["GLASSWORK"], "hp": 200, "max_hp": 200},
        [_play("GLASSWORK")] + [END] * 5,
    )
    save(
        "glass_zero_floor",
        [
            [x["player"]["orbs"][0]["passive"], x["player"]["orbs"][0]["evoke"]]
            for x in w[1:]
        ],
        [[4, 8], [3, 6], [2, 4], [1, 2], [0, 0], [0, 0]],
    )
    save(
        "glass_zero_no_damage",
        [w[-2]["encounter"][0]["hp"], w[-1]["encounter"][0]["hp"]],
        [35, 35],
    )
    for card, kind, expected in [
        ("ZAP", "Lightning", [4, 9]),
        ("COLD_SNAP", "Frost", [3, 6]),
        ("DARKNESS", "Dark", [7, 13]),
        ("FUSION", "Plasma", [1, 2]),
    ]:
        w = _run(
            {"character": "Defect", "deck": ["DEFRAGMENT", card]},
            [_play("DEFRAGMENT"), _play(card, card == "COLD_SNAP")],
        )
        orb = w[2]["player"]["orbs"][0]
        save(f"focus/{kind}", [orb["passive"], orb["evoke"]], expected)
    w = _run({"deck": ["APPARITION"] + ["ANGER"] * 12}, [END])
    save("ethereal", [c["id"] for c in w[1]["deck"]["exhaust_pile"]], ["APPARITION"])
    w = _run({"deck": ["BOOT_SEQUENCE"] + ["ANGER"] * 12}, [_play("BOOT_SEQUENCE")])
    save(
        "innate_exhaust",
        [
            any(c["id"] == "BOOT_SEQUENCE" for c in w[0]["deck"]["hand"]),
            any(c["id"] == "BOOT_SEQUENCE" for c in w[1]["deck"]["exhaust_pile"]),
        ],
        [True, True],
    )
    w = _run({"character": "Necrobinder", "deck": ["FADE"] + ["ANGER"] * 12}, [END])
    before = next(
        c["stable_idx"] for c in w[0]["deck"]["hand"] if c["id"] == "FADE_CARD"
    )
    save("retain", any(c["stable_idx"] == before for c in w[1]["deck"]["hand"]), True)
    w = _run({"deck": ["DEFEND_IRONCLAD"]}, [_play("DEFEND_IRONCLAD"), END])
    save("energy", [x["player"]["energy"] for x in w], [3, 2, 3])
    return checks


# 文本只承载已执行数值；附魔和侵蚀限生产定义，不给未经执行的量值。
TERMS = [
    (
        "vulnerable",
        "易伤",
        "易伤让持有者受到的攻击伤害提高50%，层数表示持续回合，不会每层再增加50%。没有其他效果时，先按倍率计算，再向下取整。痛击先造成8点伤害再施加2回合易伤，随后6点的打击造成9点伤害。易伤在持有者的回合结束时减少；敌人在玩家回合被施加2层，完成自己的回合后剩1层。",
        "敌人已有易伤，6点攻击造成多少伤害？",
        "9点。",
        "2层易伤会使伤害翻倍吗？",
        "不会；层数决定持续时间，基础倍率仍为1.5倍。",
        "9点",
        ["6点", "12点", "18点"],
        "hooks.rs",
        3998,
        4048,
        ["vulnerable"],
    ),
    (
        "weak",
        "虚弱",
        "虚弱让持有者造成的攻击伤害降低25%，计算后向下取整。6点攻击降为4点，12点攻击降为9点。层数表示持续回合，在持有者回合结束时减少；虚弱药水施加3层，敌人完成一个回合后剩2层。原本没有虚弱时，疑虑在玩家回合结束施加的虚弱会跳过首次持续时间递减，下一玩家回合仍有1层。虚弱不降低中毒等非攻击失血。",
        "没有其他效果时，虚弱下的6点攻击造成多少伤害？",
        "4点。",
        "虚弱会按层数继续降低攻击倍率吗？",
        "不会；层数表示持续回合。",
        "4点",
        ["5点", "3点", "6点"],
        "hooks.rs",
        4119,
        4152,
        ["weak", "weak_rounding", "weak_new_at_turn_end"],
    ),
    (
        "frail",
        "脆弱",
        "脆弱使持有者从受其影响的卡牌效果获得的格挡减少25%，向下取整。青蛙骑士首招施加2回合脆弱，下一玩家回合打出基础5格挡的防御只能获得3格挡；该玩家回合结束后剩1层。层数表示持续时间，脆弱不等于易伤，也不会直接增加受到的攻击伤害。",
        "受到脆弱时，基础5格挡的防御获得多少格挡？",
        "3点。",
        "脆弱直接提高受到的伤害吗？",
        "不会；它减少相关卡牌提供的格挡。",
        "3点",
        ["4点", "5点", "2点"],
        "hooks.rs",
        4953,
        4959,
        ["frail"],
    ),
    (
        "strength",
        "力量",
        "力量按点数增加攻击伤害；多段攻击会分别计算每段。力量药水提供2点力量，基础6伤害的打击变为8伤害。普通力量在回合结束后仍保留，本场战斗中的力量不自动成为下场战斗的永久属性。具有另行移除效果的临时力量须按其效果结算。",
        "喝下力量药水后，基础6伤害的打击造成多少伤害？",
        "8点。",
        "力量每次攻击后都会消耗吗？",
        "不会；普通力量不会因攻击或回合结束自动消耗。",
        "8点",
        ["6点", "12点", "2点"],
        "hooks.rs",
        3685,
        3704,
        ["strength"],
    ),
    (
        "dexterity",
        "敏捷",
        "敏捷按点数增加受其影响的卡牌格挡。敏捷药水提供2点敏捷，基础5格挡的防御提供7格挡，下一回合敏捷仍为2点。敏捷本身不提供即时格挡，也不把所有来源的格挡一概增加；充能球的格挡使用充能球自己的规则。",
        "喝下敏捷药水后，基础5格挡的防御获得多少格挡？",
        "7点。",
        "获得敏捷就立即获得相同数量格挡吗？",
        "不会；敏捷改变相关格挡效果。",
        "7点",
        ["5点", "2点", "10点"],
        "hooks.rs",
        4856,
        4869,
        ["dexterity"],
    ),
    (
        "doom",
        "灾厄",
        "灾厄是处决阈值，敌人在自己的回合结束时，若当前生命不高于灾厄层数，就会死亡。灾厄不按层数造成每回合伤害，也不会自然逐回合减少。对43生命敌人施加10灾厄，经过两个敌方回合后仍为43生命与10灾厄。达到阈值并不会在施加的一刻立刻处决，敌人仍可能先行动。玩家的灾厄在玩家回合结束时检查。",
        "43生命敌人有10灾厄且没有其他失血，下一回合会损失10生命吗？",
        "不会，生命仍为43。",
        "灾厄达到当前生命后会立即处决吗？",
        "不会；要等持有者自己的回合结束检查。",
        "生命仍为43",
        ["生命变为33", "立即死亡", "灾厄变为9"],
        "hooks.rs",
        6732,
        6806,
        ["doom", "doom_lethal"],
    ),
    (
        "poison",
        "中毒",
        "中毒在持有者一方回合开始时，按当前层数造成失血并减少1层；失血不受格挡阻挡。没有其他效果时，5层中毒第一次造成5点失血并剩4层，下一次造成4点并剩3层。致命毒药只施加中毒，不在打出的一刻直接扣除这部分生命。中毒会自然递减，和灾厄的处决阈值不同。",
        "敌人刚被施加5层中毒，尚未到它的回合，是否已失去5生命？",
        "没有；到敌方回合开始才结算。",
        "5层中毒会每次固定造成5点失血吗？",
        "不会；第一次5点，下一次通常4点。",
        "先失去5生命，剩4层",
        ["先失去4生命，剩5层", "立即死亡", "不失血，剩4层"],
        "hooks.rs",
        8934,
        9019,
        ["poison", "poison_first_tick", "poison_bypasses_block"],
    ),
    (
        "orbs",
        "充能球",
        "充能球共有闪电、冰霜、黑暗、等离子和玻璃五类；空槽不是第六类球。故障机器人初始有3个槽。生成球填空槽，槽满时先激发最早的球，再把新球放到末尾。被动触发通常保留球，激发通常移除球；双重释放能把最前球的激发效果结算两次。无集中时，闪电在回合结束随机对一名敌人造成3伤害，激发造成8伤害；冰霜回合结束给2格挡，激发给5格挡。黑暗初始储存6伤害，回合结束增加6，激发攻击生命最低的敌人；漆黑还会立即触发黑暗被动，所以刚打出漆黑后是12，经过回合结束为18。等离子在回合开始给1能量，激发给2能量，不受集中影响。玻璃初始被动对所有敌人造成4伤害，每次有效被动后基础值减1，最低到0；激发为当前受集中修正后被动值的两倍。集中加到闪电、冰霜的被动与激发、黑暗的每次增长以及玻璃的被动与激发；黑暗激发直接使用已储存值，不再额外重复加集中。1集中下新玻璃的被动为5、激发为10。力量与敏捷不替代集中。",
        "1集中下，新生成玻璃球的被动和激发各是多少？",
        "被动5，激发10。",
        "玻璃球激发是否只在基础值翻倍后加一次集中？",
        "不会；它把受集中修正后的被动值整体翻倍。",
        "被动5，激发10",
        ["被动5，激发9", "被动4，激发8", "被动4，激发9"],
        "orbs.rs",
        650,
        1027,
        [
            "orb/Lightning",
            "orb/Frost",
            "orb/Dark",
            "orb/Plasma",
            "orb/Glass",
            "focus_glass",
            "dark_initial",
            "orb_slots",
            "orb_fifo",
            "orb_fifo_energy_damage",
            "glass_zero_floor",
            "glass_zero_no_damage",
            "focus/Lightning",
            "focus/Frost",
            "focus/Dark",
            "focus/Plasma",
        ],
    ),
    (
        "exhaust",
        "消耗",
        "消耗使牌进入消耗牌堆，在本场战斗通常不再通过普通抽牌与洗牌返回。带消耗的牌通常在打出结算后消耗，其他效果也能直接消耗牌。启动流程打出后进入消耗堆。消耗不等于从整局主牌组永久删除，也不等于花费能量；特定效果仍能与消耗堆互动。",
        "启动流程打出后进入哪个牌堆？",
        "消耗牌堆。",
        "消耗会永久删除主牌组中的牌吗？",
        "不会；消耗通常只影响本场战斗。",
        "消耗牌堆",
        ["弃牌堆", "抽牌堆顶", "永久删除"],
        "combat_loop.rs",
        3615,
        3678,
        ["innate_exhaust"],
    ),
    (
        "ethereal",
        "虚无",
        "虚无使仍留在手中的牌在回合结束时消耗。它不表示不能打出，也不表示打出后一定因为虚无而消耗；打出后的去向还要看牌本身与其他效果。没有打出的灵体会在回合结束进入消耗堆。虚无的回合末处理先于普通弃牌与保留处理。",
        "灵体留在手中没有打出，回合结束会去哪里？",
        "消耗牌堆。",
        "虚无表示这张牌不能打出吗？",
        "不表示；能否打出取决于牌的其他条件。",
        "消耗牌堆",
        ["必定保留手中", "永久删牌", "抽牌堆顶"],
        "combat_loop.rs",
        3623,
        3678,
        ["ethereal"],
    ),
    (
        "retain",
        "保留",
        "保留让牌在回合结束时不因普通弃牌而离开手牌。没有打出的消影能留到下一回合；判断同一张牌是否保留，要区别于弃掉之后又抽回。保留不免除费用，也不保证跨战斗保留手牌；另有回合末消耗等效果时，保留不会自动阻止那些处理。",
        "没有其他效果时，带保留的消影在回合结束如何处理？",
        "仍留在手中。",
        "保留会让牌下一回合免费吗？",
        "不会；费用仍按牌与当时效果计算。",
        "仍留手中",
        ["自动打出", "免费打出", "永久删除"],
        "combat_loop.rs",
        3973,
        4045,
        ["retain"],
    ),
    (
        "innate",
        "固有",
        "固有让牌在战斗开始的起手抽牌时优先进入手牌。即使牌组中还有许多其他牌，启动流程也出现在起手。固有不等于保留，不会使这张牌每回合都回到手中，也不替代它自身的消耗规则。",
        "牌组中的启动流程带有固有，会优先出现在哪里？",
        "战斗起手。",
        "固有代表每回合都会自动抽到这张牌吗？",
        "不会；它针对战斗起手。",
        "战斗起手",
        ["每回合手牌", "消耗堆底", "永久删除区"],
        "combat_loop.rs",
        1430,
        1506,
        ["innate_exhaust"],
    ),
    (
        "enchantment",
        "附魔",
        "附魔是附着在具体卡牌上的修饰。例如，锋利（Sharp）附魔会增加这张牌的攻击伤害。附魔效果在结算相应卡牌时读取，锋利本身不会直接给角色增加力量或立即获得格挡。",
        "锋利附魔改变这张牌的什么效果？",
        "增加这张牌的攻击伤害。",
        "锋利附魔会直接给角色增加力量吗？",
        "锋利增加附着卡牌的攻击伤害，角色的力量保持原样。",
        "增加这张牌的攻击伤害",
        ["直接增加角色力量", "立即获得格挡", "立即回复生命"],
        "cards.rs",
        1157,
        1183,
        [],
    ),
    (
        "affliction",
        "侵蚀",
        "侵蚀是附着在卡牌上的效果，与角色状态和附魔分别记录。它会影响出牌或结算，具体作用取决于侵蚀类型。例如，魂缚（Bound）是其中一种，会配合魂缚锁链限制出牌。部分侵蚀限制可施加的卡牌类型。",
        "侵蚀是角色身上的中毒的别称吗？",
        "侵蚀附在卡牌；中毒施加给生物。",
        "所有侵蚀都可以无条件附到任意类型的牌吗？",
        "不可以；部分种类限制卡牌类型。",
        "附着在卡牌上的效果",
        ["中毒的别称", "所有牌的统一升级", "每回合固定失血"],
        "card_afflictions.rs",
        83,
        131,
        [],
    ),
    (
        "energy",
        "能量",
        "能量是打出大多数卡牌需要支付的战斗资源，消耗数量取决于当时实际费用。普通开局有3能量，打出1费防御后剩2，下个玩家回合重新获得通常的3能量；没有额外效果时未花完的能量不会累计到下回合。等离子等效果可以额外增加能量，因此3不是不可超过的上限。能量和储君使用的星星分别记账。",
        "普通3能量回合打出1费防御后剩多少能量？",
        "2点。",
        "本回合剩2能量，下一回合是否通常变为5？",
        "不会；没有额外效果时通常重新获得3点。",
        "2点",
        ["3点", "1点", "5点"],
        "combat_loop.rs",
        981,
        997,
        ["energy", "orb/Plasma"],
    ),
]


def keyword_inventory() -> dict[str, Any]:
    """只读生产常量目录；保留内部兼容位，不冒称全部v111可用。"""
    path = "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards/types.rs"
    source = Path(path).read_text()
    block = source.split("impl CardKeywords {", 1)[1].split("impl std::ops::BitOr", 1)[
        0
    ]
    scopes = {
        "NONE": ("无标记", "空集合哨兵，不是关键词"),
        "UNPLAYABLE": ("不能打出", "手牌打出合法性"),
        "ETHEREAL": ("虚无", "手牌回合末消耗"),
        "RETAIN": ("保留", "手牌回合末普通弃牌豁免"),
        "EXHAUST": ("消耗", "打出后牌堆去向"),
        "NON_REMOVABLE": ("不可移除兼容标记", "旧内部属性位；不得与永恒重复计数"),
        "NON_UPGRADEABLE": ("不可升级属性", "升级资格；内部属性位"),
        "INNATE": ("固有", "战斗起手"),
        "ETERNAL": ("永恒", "主牌组移除资格"),
        "SLY": ("奇巧", "弃牌触发；具体行为由各牌实现"),
    }
    names = re.findall(r"pub const ([A-Z_]+): Self = Self\(([^;]+)\);", block)
    directory = [
        {
            "name": name,
            "title": scopes[name][0],
            "scope": scopes[name][1],
            "expression": expression,
            "availability": "生产目录；未逐项核验v111卡牌可用性",
        }
        for name, expression in names
    ]
    return {
        "source": {"path": path, "start_line": 57, "end_line": 93},
        "directory": directory,
        "constant_count": len(directory),
        "nonzero_flag_count": len(directory) - 1,
        "count_status": "目录上限，包含内部属性及兼容位，不能作为精确v111可用关键词总量",
        "deduplicated_topic_upper_bound": len(directory) - 1 - 1 + 7 + 4,
        "estimate_basis": "非零位去掉不可移除与永恒的重复概念，加7核心状态及球、能量、附魔、侵蚀4主题；不可升级仍算目录上限。",
    }


def build() -> dict[str, Any]:
    checks = execute_checks()
    records = []
    supplementary = {
        "vulnerable": [("hooks.rs", 8706, 8713)],
        "weak": [
            ("hooks.rs", 8706, 8713),
            ("hooks.rs", 1744, 1789),
            ("card_effects.rs", 1888, 1899),
            ("card_effects.rs", 1923, 1926),
            ("card_effects.rs", 1538, 1542),
            ("combat_loop.rs", 4749, 4754),
            ("combat_loop.rs", 13764, 13781),
        ],
        "frail": [("hooks.rs", 8706, 8713)],
        "doom": [("hooks.rs", 8576, 8602)],
        "orbs": [
            ("orbs.rs", 402, 410),
            ("orbs.rs", 420, 493),
            ("../sts2-content/src/cards/defect/darkness.rs", 12, 33),
        ],
        "exhaust": [("card_effects.rs", 5138, 5210)],
        "ethereal": [
            ("combat_loop.rs", 3680, 3698),
            ("combat_loop.rs", 3828, 3828),
            ("combat_loop.rs", 3919, 3945),
            ("combat_loop.rs", 3973, 4030),
            ("combat_loop.rs", 4228, 4243),
        ],
        "enchantment": [("enchantment_hooks.rs", 103, 111), ("hooks.rs", 12745, 12766)],
        "affliction": [
            ("cards.rs", 1025, 1055),
            ("combat_loop.rs", 11679, 11691),
            ("combat_loop.rs", 11739, 11761),
            ("combat_loop.rs", 9069, 9073),
            ("combat_loop.rs", 12593, 12597),
            ("lib.rs", 4477, 4479),
            ("lib.rs", 4500, 4506),
            ("combat_loop.rs", 630, 635),
        ],
    }
    for (
        slug,
        title,
        explanation,
        q,
        a,
        misconception,
        correction,
        right,
        wrong,
        path,
        start,
        end,
        keys,
    ) in TERMS:
        records.append(
            {
                "id": f"term/{slug}",
                "category": "terms",
                "title": title,
                "text": explanation,
                "qa": [
                    {"question": q, "answer": a},
                    {"question": misconception, "answer": correction},
                ],
                "exam": [
                    {
                        "question": "没有其他额外效果，敌人有5层中毒，其回合开始时如何结算？"
                        if slug == "poison"
                        else q,
                        "choices": dict(zip("ABCD", [right, *wrong], strict=True)),
                        "answer": "A",
                    }
                ],
                "metadata": {
                    "game_version": VERSION,
                    "sources": [
                        {"path": CORE + path, "start_line": start, "end_line": end},
                        *[
                            {
                                "path": str(Path(CORE) / p)
                                if not p.startswith("../")
                                else "third_party/spire-mentor/sts2-rs/crates/"
                                + p.removeprefix("../"),
                                "start_line": lo,
                                "end_line": hi,
                            }
                            for p, lo, hi in supplementary.get(slug, [])
                        ],
                    ],
                    "engine_checks": {k: checks[k] for k in keys},
                },
            }
        )
    return {
        "records": records,
        "inventory": {
            "terms": [r["title"] for r in records],
            "card_keywords": keyword_inventory(),
            "orbs": {
                "types": ["Lightning", "Frost", "Dark", "Plasma", "Glass"],
                "titles": ["闪电", "冰霜", "黑暗", "等离子", "玻璃"],
                "count": 5,
                "excluded": ["Empty为空槽"],
                "source": {
                    "path": CORE + "orbs.rs",
                    "start_line": 402,
                    "end_line": 410,
                },
            },
            "selection": {
                "core": ["易伤", "虚弱", "脆弱", "力量", "敏捷", "灾厄", "中毒"],
                "boundary": "仅通用高频基础战斗规则，加充能球、关键词、卡牌修饰与能量；其余能力状态留第二批，不全量覆盖265状态。",
                "preview_only": True,
                "training_eligible": False,
            },
        },
        "differences": [
            "充能球实际有五类，含玻璃；空槽不计为球类型。",
            "玻璃激发把受集中修正后的被动值整体翻倍；源码旧注释有相异公式，按生产函数与实际执行纠正。",
            "漆黑会立即触发黑暗被动，不能把打出后的12误当黑暗初始储存值。",
            "侵蚀指卡牌附着效果，不是角色的持续失血状态。",
        ],
        "verification": {
            "game_version": VERSION,
            "factory": "lean_checks._scenario -> build_scenario_state(game_version='v0.111.0')",
            "checks": checks,
            "definition_only": [
                "附魔与侵蚀的具体量值、跨战斗持久性未执行；只给分类定义，不提供量值答案。"
            ],
            "limits": [
                "负集中下限未执行，正文不提供该下限断言；十槽上限未作数值教学；源代码定义的目标与时点补充于数值执行。",
                "玩家灾厄的回合结束检查来自生产分支，未构造玩家灾厄夹具；正文不细分与手牌处理的先后顺序。",
            ],
        },
    }


if __name__ == "__main__":
    destination = release_path('STRUCTURE_TERMS_DATA_KNOWLEDGE_V0_PREVIEW_STRUCTURE_TERMS_JSON', 'data/knowledge/v0/preview/structure/terms.json')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n")
