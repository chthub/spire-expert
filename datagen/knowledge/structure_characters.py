"""五角色基础样例；只读正常版本化建局与合法动作，不恢复状态。"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import sts2_rs

from sim.descriptions import Descriptions
from sim.env import SpireEnv

VERSION = "v0.111.0"
CHARACTERS = ("Ironclad", "Silent", "Defect", "Necrobinder", "Regent")
SEEDS = (21, 37, 83)
ROOT = Path(__file__).resolve().parents[2]
RUST = "third_party/spire-mentor/sts2-rs/crates/"
TITLES = ("铁甲战士", "静默猎手", "故障机器人", "亡灵契约师", "储君")
HP = (80, 70, 75, 66, 75)
SPECIAL = {
    "Ironclad": "燃烧之血在战斗胜利后回复6点生命，回复不超过最大生命。",
    "Silent": "蛇之戒指使每场战斗的第一回合额外抽2张牌，因此通常首回合抽7张，后续回合抽5张。",
    "Defect": "破损核心使每场战斗开始时生成1颗闪电球。初始有3个充能球槽，第一回合已有1颗闪电球，另有2个空槽。",
    "Necrobinder": "缚魂命匣在战斗开始时召唤1点奥斯提，此后每回合开始时再召唤1点。第一回合奥斯提已经在场，当前和最大生命均为1。召唤会使存活的奥斯提增加相应的最大生命并回复同量生命；奥斯提死亡后再次召唤会以召唤量重建生命。初始护卫消耗1点能量、召唤5点，因此第一回合使用后奥斯提可达到6点当前和最大生命。",
    "Regent": "天赋君权在每场战斗第一回合给予3颗星星。星星和能量是两种独立资源：每回合能量恢复至3点，未用星星跨回合保留，后续回合不会自动补回3颗星星。初始陨星消耗2颗星星、消耗0点能量。",
}


def initial(character: str, ascension: int, seed: int) -> dict[str, Any]:
    """定义时点：正常涅奥选择之前，读取主牌组而非手牌。"""
    env = SpireEnv().reset(
        seed, character, ascension, game_version=VERSION, neow_start=True
    )
    rm = env.rm
    assert rm is not None
    assert rm.game_version == VERSION and rm.current_event_name() == "Neow"
    assert not env.in_combat
    return {
        "hp": rm.current_hp,
        "max_hp": rm.max_hp,
        "gold": rm.gold,
        "deck": dict(Counter(rm.master_deck())),
        "relics": rm.relics(),
        "potion_slots": rm.max_potion_slots(),
    }


def _combat(
    character: str, ascension: int = 0, *, seed: int = 21, cards: tuple[str, ...] = ()
) -> Any:
    # 战斗夹具跳过涅奥，避免奖励污染；地图移动和战斗均使用真实合法动作。
    env = SpireEnv().reset(
        seed, character, ascension, game_version=VERSION, neow_start=False, mode="agent"
    )
    rm = env.rm
    assert rm is not None
    for card in cards:
        rm.force_add_card(card)
    action = rm.available_actions()[0]
    assert action["action"] == "move"
    rm.take_action(action)
    assert rm.phase() == "combat" and rm.combat_state().game_version == VERSION
    return rm


def _visible(rm: Any) -> dict[str, Any]:
    # 仅保留当前公开字段；不输出真实抽牌顺序或随机数游标。
    binding: Any = sts2_rs
    state = binding.state_to_dict(rm.combat_state())
    return {"player": state["player"], "hand": state["deck"]["hand"]}


def mechanics() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for character in CHARACTERS:
        rm = _combat(character, 2 if character == "Ironclad" else 0)
        before = _visible(rm)
        entry: dict[str, Any] = {
            "first": before["player"],
            "hand_count": len(before["hand"]),
        }
        if character in ("Necrobinder", "Regent"):
            card = "BODYGUARD" if character == "Necrobinder" else "FALLING_STAR"
            idx = next(i for i, c in enumerate(before["hand"]) if c["id"] == card)
            action = next(
                a
                for a in rm.available_actions()
                if a["action"] == "play_card" and a["hand_idx"] == idx
            )
            rm.take_action(action)
            entry["after_card"] = _visible(rm)["player"]
        if character == "Ironclad":
            for _ in range(200):
                if rm.phase() != "combat":
                    break
                state = _visible(rm)
                actions = rm.available_actions()
                plays = [a for a in actions if a["action"] == "play_card"]
                # 优先有伤害的牌；所有动作来自当步引擎合法列表。
                plays.sort(
                    key=lambda a: state["hand"][a["hand_idx"]].get("base_damage", 0),
                    reverse=True,
                )
                action = (
                    plays[0]
                    if plays
                    else next(a for a in actions if a["action"] == "end_turn")
                )
                last_hp = state["player"]["hp"]
                rm.take_action(action)
                if rm.phase() != "combat":
                    entry["victory_hp_before"] = last_hp
                    entry["victory_hp_after"] = rm.current_hp
                    entry["victory_phase"] = rm.phase()
                    assert rm.current_hp == min(last_hp + 6, rm.max_hp)
            assert "victory_hp_after" in entry
        else:
            if character == "Regent":
                view = _visible(rm)
                idx = next(
                    i
                    for i, card in enumerate(view["hand"])
                    if card["id"] == "DEFEND_REGENT"
                )
                rm.take_action(
                    next(
                        a
                        for a in rm.available_actions()
                        if a["action"] == "play_card" and a["hand_idx"] == idx
                    )
                )
                entry["energy_spent"] = _visible(rm)["player"]
            rm.take_action(
                next(a for a in rm.available_actions() if a["action"] == "end_turn")
            )
            entry["second"] = _visible(rm)["player"]
            entry["second_hand_count"] = len(_visible(rm)["hand"])
            if character == "Necrobinder":
                rm.take_action(
                    next(a for a in rm.available_actions() if a["action"] == "end_turn")
                )
                entry["third"] = _visible(rm)["player"]
                assert entry["second"]["osty"]["max_hp"] == 7
                assert (
                    entry["third"]["osty"]["hp"]
                    == entry["third"]["osty"]["max_hp"]
                    == 1
                )
        checks[character] = entry
    assert checks["Silent"]["hand_count"] == 7
    assert checks["Silent"]["second_hand_count"] == 5
    assert checks["Defect"]["first"]["orb_slots"] == 3
    assert len(checks["Defect"]["first"]["orbs"]) == 1
    assert checks["Necrobinder"]["first"]["osty"]["hp"] == 1
    assert checks["Necrobinder"]["after_card"]["osty"]["hp"] == 6
    assert checks["Regent"]["first"]["stars"] == 3
    assert checks["Regent"]["after_card"]["stars"] == 1
    assert checks["Regent"]["after_card"]["energy"] == 3
    assert checks["Regent"]["second"]["stars"] == 1
    checks["Regent"]["forge"] = _forge_check()
    checks["Silent"]["sly"] = _sly_check()
    return checks


def _play(rm: Any, card_id: str) -> None:
    idx = next(
        i for i, card in enumerate(_visible(rm)["hand"]) if card["id"] == card_id
    )
    rm.take_action(
        next(
            a
            for a in rm.available_actions()
            if a["action"] == "play_card" and a["hand_idx"] == idx
        )
    )


def _forge_check() -> dict[str, Any]:
    rm = _combat("Regent", seed=22, cards=("RefineBlade",))
    before = _visible(rm)
    assert not any(c["id"] == "SOVEREIGN_BLADE" for c in before["hand"])
    _play(rm, "REFINE_BLADE")
    forged = _visible(rm)
    blade = next(c for c in forged["hand"] if c["id"] == "SOVEREIGN_BLADE")
    assert blade["base_damage"] == 18 and blade["base_cost"] == 2
    binding: Any = sts2_rs
    hp_before = binding.state_to_dict(rm.combat_state())["encounter"][0]["hp"]
    _play(rm, "SOVEREIGN_BLADE")
    hp_after = binding.state_to_dict(rm.combat_state())["encounter"][0]["hp"]
    assert hp_before - hp_after == 18
    return {
        "seed": 22,
        "added_cards": ["RefineBlade"],
        "game_version": rm.game_version,
        "forge_amount": 8,
        "generated_blade": blade,
        "target_hp_before": hp_before,
        "target_hp_after": hp_after,
        "energy_before": before["player"]["energy"],
        "energy_after_forge": forged["player"]["energy"],
        "energy_after_blade": _visible(rm)["player"]["energy"],
    }


def _sly_check() -> dict[str, Any]:
    rm = _combat("Silent", seed=22, cards=("SneakyCard", "Prepared"))
    end_turn_control = rm.clone()
    end_turn_control.take_action(
        next(
            a for a in end_turn_control.available_actions() if a["action"] == "end_turn"
        )
    )
    control = _visible(end_turn_control)["player"]
    assert not any(p["name"] == "SNEAKY" for p in control["powers"])
    _play(rm, "PREPARED")
    choice = rm.combat_state().pending_choice()
    assert choice["kind"] == "discard_from_hand"
    option = next(
        i for i, card in enumerate(choice["cards"]) if card["id"] == "SNEAKY_CARD"
    )
    before = _visible(rm)
    card = next(c for c in before["hand"] if c["id"] == "SNEAKY_CARD")
    assert "sly" in card["flags"] and card["base_cost"] == 2
    action = {"action": "combat_resolve_choice", "option": option}
    assert action in rm.available_actions()
    rm.take_action(action)
    after = _visible(rm)
    assert before["player"]["energy"] == after["player"]["energy"] == 3
    assert any(
        p["name"] == "SNEAKY" and p["amount"] == 1 for p in after["player"]["powers"]
    )
    assert not any(c["id"] == "SNEAKY_CARD" for c in after["hand"])
    return {
        "seed": 22,
        "game_version": rm.game_version,
        "added_cards": ["SneakyCard", "Prepared"],
        "discarded_card": card,
        "before": before["player"],
        "after": after["player"],
        "end_turn_control": control,
        "executed": True,
        "compatibility_flag_only": False,
    }


def _source(path: str, start: int, end: int) -> list[dict[str, Any]]:
    """登记生产代码的无注释连续区间，不复制源码或引用测试。"""
    lines = (ROOT / path).read_text().splitlines()
    end = min(end, len(lines))
    result: list[dict[str, Any]] = []
    begin: int | None = None
    for number in range(start, end + 2):
        ok = (
            number <= end
            and bool(lines[number - 1].strip())
            and "//" not in lines[number - 1]
        )
        if ok and begin is None:
            begin = number
        if not ok and begin is not None:
            result.append({"path": path, "start_line": begin, "end_line": number - 1})
            begin = None
    return result


def build() -> dict[str, Any]:
    """只生成五条样例，交叉核对五角色×十一进阶×三个种子。"""
    names = Descriptions()
    inventory: dict[str, Any] = {}
    checks = mechanics()
    records = []
    relic_files = (
        "burning_blood",
        "ring_of_the_snake",
        "cracked_core",
        "bound_phylactery",
        "divine_right",
    )
    for character, title, hp, relic_file in zip(
        CHARACTERS, TITLES, HP, relic_files, strict=True
    ):
        rows = []
        for ascension in range(11):
            values = [initial(character, ascension, seed) for seed in SEEDS]
            assert values[0] == values[1] == values[2]
            rows.append({"ascension": ascension, **values[0]})
        inventory[character] = rows
        base = rows[0]

        def card_name(card: str) -> str:
            key = re.sub(r"(?<!^)(?=[A-Z])", "_", card).upper()
            return names.name("cards", key)

        deck = "、".join(
            f"{card_name(card)}{count}张" for card, count in base["deck"].items()
        )
        relic = names.name("relics", base["relics"][0].removeprefix("RELIC."))
        text = (
            f"{title}初始当前生命在进阶0和1为{hp}，"
            f"最大生命为{hp}；进阶2至10的当前生命为{hp * 4 // 5}，最大生命仍为{hp}。"
            f"进阶0至10初始金币均为99，初始遗物为{relic}。"
            f"进阶0至4的完整初始牌组共{sum(base['deck'].values())}张：{deck}。"
            f"进阶5至10额外加入1张进阶之灾，牌组共{sum(base['deck'].values()) + 1}张。"
            "进阶0至3有3个药水槽，进阶4至10有2个药水槽。"
            "初始每回合有3点能量。" + SPECIAL[character]
        )
        if character == "Regent":
            text += (
                "储君还可以通过铸造强化君王之剑。首次铸造时，如果战斗中没有可用的君王之剑，"
                "就会生成一张到手牌；铸造量会增加剑的基础伤害，后续铸造继续累加。"
                "例如，未升级的淬炼刀刃消耗1点能量并铸造8点，生成的君王之剑基础伤害为18，"
                "打出剑需要2点能量。淬炼刀刃和君王之剑都不在初始牌组中。"
            )
        elif character == "Silent":
            text += (
                "静默相关牌还使用奇巧：带有奇巧的牌在回合结束前从手牌被丢弃时，会免费打出。"
                "例如，用早有准备丢弃鬼祟，会自动触发鬼祟且不支付其通常的2点能量费用。"
                "回合结束时的常规弃牌不触发奇巧。奇巧是相关牌的机制，"
                "不能把中毒或弃牌本身视作静默独占的资源。早有准备和鬼祟不在初始牌组中。"
            )
        path = RUST + f"sts2-core/src/relic_effects/{relic_file}.rs"
        # 仅截取生产实现，文件中的注释不进入引用区间。
        end = {
            "burning_blood": 25,
            "ring_of_the_snake": 25,
            "cracked_core": 25,
            "bound_phylactery": 31,
            "divine_right": 28,
        }[relic_file]
        sources = (
            _source(RUST + "sts2-core/src/characters.rs", 54, 96)
            + _source(RUST + "sts2-core/src/run_manager.rs", 933, 979)
            + _source("sim/env.py", 109, 132)
            + _source(path, 7, end)
        )
        if character == "Necrobinder":
            sources += _source(RUST + "sts2-core/src/lib.rs", 6883, 6957)
            sources += _source(
                RUST + "sts2-content/src/cards/necrobinder/bodyguard.rs", 16, 23
            )
        if character == "Regent":
            sources += _source(
                RUST + "sts2-content/src/cards/regent/refine_blade.rs", 8, 25
            )
            sources += _source(
                RUST + "sts2-content/src/cards/regent/helpers.rs", 145, 227
            )
            sources += _source(
                RUST + "sts2-content/src/cards/status/sovereign_blade.rs", 12, 44
            )
        elif character == "Silent":
            sources += _source(RUST + "sts2-content/src/cards/silent/sneaky.rs", 10, 31)
            sources += _source(
                RUST + "sts2-content/src/cards/silent/prepared.rs", 14, 22
            )
            sources += _source(RUST + "sts2-core/src/card_effects.rs", 2966, 3012)
            sources += _source(RUST + "sts2-core/src/card_effects.rs", 5374, 5379)
        records.append(
            {
                "id": f"character/{character.lower()}",
                "category": "character_basics",
                "title": f"{title}的开局与专属机制",
                "text": text,
                "qa": [
                    {
                        "question": f"{title}进阶0的完整初始牌组是什么？",
                        "answer": f"共{sum(base['deck'].values())}张：{deck}。",
                    },
                    {
                        "question": f"{title}的初始遗物有什么效果？",
                        "answer": SPECIAL[character],
                    },
                ],
                "exam": [
                    {
                        "question": f"{title}进阶3在涅奥选择前有多少金币？",
                        "choices": {
                            "A": "99金币",
                            "B": "75金币",
                            "C": "0金币",
                            "D": "100金币",
                        },
                        "answer": "A",
                    }
                ],
                "metadata": {
                    "game_version": VERSION,
                    "sources": sources,
                    "engine_checks": {
                        "seeds": list(SEEDS),
                        "ascensions": list(range(11)),
                        "initial": rows,
                        "combat": checks[character],
                    },
                },
            }
        )
        mechanism_qa = {
            "Silent": [
                {
                    "question": "带有奇巧的牌在回合结束前被主动丢弃，与回合结束时常规弃牌有什么区别？",
                    "answer": "回合结束前从手牌被丢弃会触发奇巧，免费打出该牌；回合结束时的常规弃牌不触发。例如，额外获得早有准备和鬼祟后，用早有准备丢弃鬼祟会免费执行鬼祟。这两张演示牌不在初始牌组中。",
                }
            ],
            "Defect": [
                {
                    "question": "故障机器人未获得其他效果时，第一回合有几个充能球槽、几颗球？",
                    "answer": "有3个充能球槽。破损核心生成1颗闪电球，占用1个槽，另外2个槽为空。",
                }
            ],
            "Necrobinder": [
                {
                    "question": "召唤奥斯提时，它仍存活和已经死亡分别如何结算？第一回合使用初始牌组中的护卫会怎样？",
                    "answer": "奥斯提存活时，召唤会增加相应的最大生命并回复同量生命；死亡后再次召唤，以召唤量重建当前和最大生命。第一回合它已有1点当前和最大生命，使用未升级的护卫召唤5点后，两者均变为6。",
                }
            ],
            "Regent": [
                {
                    "question": "储君第一回合的3颗星星使用陨星后剩多少？不再获得或消耗星星时，下回合会恢复到3颗吗？",
                    "answer": "陨星消耗2颗星星，剩下1颗；这1颗跨回合保留，下回合不会自动恢复到3颗。星星与能量独立，陨星消耗0点能量，每回合恢复的能量不会补充星星。",
                },
                {
                    "question": "额外获得未升级的淬炼刀刃后，首次铸造会生成什么剑，其伤害和费用是多少？这两张牌属于初始牌组吗？",
                    "answer": "战斗中没有可用的君王之剑时，淬炼刀刃消耗1点能量、铸造8点，生成一张基础伤害为18的君王之剑到手牌；打出剑需要2点能量。后续铸造继续增加剑的基础伤害。淬炼刀刃和君王之剑都不在初始牌组中。",
                },
            ],
        }
        records[-1]["qa"].extend(mechanism_qa.get(character, []))
        if character == "Silent":
            records[-1]["exam"].append(
                {
                    "question": "静默额外获得早有准备和鬼祟，两者均非初始牌组中的牌。哪种操作会触发鬼祟的奇巧？",
                    "choices": {
                        "A": "回合结束前，用早有准备从手牌丢弃鬼祟",
                        "B": "回合结束时，让鬼祟随手牌常规弃置",
                        "C": "仅抽到鬼祟而不使用或丢弃",
                        "D": "只丢弃一张没有奇巧的防御",
                    },
                    "answer": "A",
                }
            )
        elif character == "Regent":
            records[-1]["exam"].append(
                {
                    "question": "储君额外获得未升级的淬炼刀刃，战斗中尚无君王之剑。打出淬炼刀刃后生成的剑是什么？",
                    "choices": {
                        "A": "基础伤害18、打出消耗2点能量的君王之剑",
                        "B": "基础伤害8、打出消耗0点能量的君王之剑",
                        "C": "初始牌组自带的一张打击",
                        "D": "消耗2颗星星的陨星",
                    },
                    "answer": "A",
                }
            )
    return {
        "records": records,
        "inventory": inventory,
        "differences": [
            {"ascension": 2, "change": "当前生命变为最大生命的80%，向下取整"},
            {"ascension": 4, "change": "药水槽由3减为2"},
            {"ascension": 5, "change": "主牌组增加1张进阶之灾"},
        ],
        "verification": {
            "game_version": VERSION,
            "initial_runs": 165,
            "seeds": list(SEEDS),
            "timing": "涅奥选择前，无涅奥收益",
            "combat_fixture": "固定版本正常建局，显式跳过涅奥，合法地图移动进入真实战斗",
            "checks": checks,
            "mechanism_names": {
                "forge": {"eng": "Forge", "zhs": "铸造"},
                "sly": {"eng": "Sly", "zhs": "奇巧"},
                "cards": [
                    {
                        "id": key,
                        "zhs": names.name("cards", key),
                        "eng": Descriptions("eng").name("cards", key),
                    }
                    for key in ("REFINE_BLADE", "SOVEREIGN_BLADE", "SNEAKY", "PREPARED")
                ],
            },
            "issues": [],
        },
    }
