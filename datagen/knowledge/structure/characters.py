"""五角色初始资源与专属机制：版本化建局读取，独立自然问答模板。"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import lru_cache
from typing import Any

from datagen.knowledge import structure_characters as original
from sim.env import SpireEnv


@lru_cache(maxsize=1)
def _bundle() -> dict[str, Any]:
    return original.build()


def inventory() -> dict[str, Any]:
    bundle = _bundle()
    return {
        "category": "character_basics",
        "total_entities": 5,
        "preview_entities": 5,
        "full_estimate_documents": 5,
        "full_estimate_qa": sum(len(r["qa"]) for r in build_records()),
        "full_estimate_exam": 30,
        "initial_states": bundle["inventory"],
        "verification": bundle["verification"],
        "coverage": "五角色、进阶0至10，种子21、37、83；每组初始值三种子一致。",
    }


def _variants(subject: str, fact: str, answer: str) -> list[dict[str, str]]:
    return [
        {"question": f"{subject}{fact}？", "answer": answer},
        {"question": f"介绍{subject}时，{fact}该怎样说明？", "answer": answer},
        {"question": f"我想了解{subject}：{fact}。", "answer": answer},
    ]


def build_records() -> list[dict[str, Any]]:
    records = []
    for record in deepcopy(_bundle()["records"]):
        key = record["id"].split("/")[1]
        character = next(c for c in original.CHARACTERS if c.lower() == key)
        index = original.CHARACTERS.index(character)
        title = original.TITLES[index]
        states = _bundle()["inventory"][character]
        base = states[0]
        maximum = base["max_hp"]
        reduced = states[2]["hp"]
        count = sum(base["deck"].values())
        deck = record["qa"][0]["answer"]
        special = original.SPECIAL[character]
        # 文档保留初始资源与专属机制，具体演示另保留在复核元数据中。
        record["text"] = (
            record["text"]
            .split("储君还可以通过铸造")[0]
            .split("静默相关牌还使用奇巧")[0]
        )
        if character == "Regent":
            record["text"] += (
                "铸造会强化君王之剑的基础伤害；首次铸造且战斗中没有可用的剑时，"
                "生成基础伤害10的君王之剑到手牌，再加上铸造量。"
            )
        qa = []
        for fact, answer in (
            ("进阶0的完整初始牌组有哪些牌", deck),
            (
                "初始生命随进阶怎样变化",
                f"进阶0和1的当前与最大生命均为{maximum}；进阶2至10当前生命为{reduced}，最大生命仍为{maximum}。",
            ),
            ("进阶0至10开局有多少金币", "开局99金币。"),
            ("初始遗物与专属机制是什么", special),
            (
                "进阶之灾何时加入初始牌组",
                f"进阶5至10加入1张进阶之灾，牌组由{count}张变为{count + 1}张。",
            ),
            (
                "初始药水槽随进阶怎样变化",
                "进阶0至3有3个药水槽；进阶4至10有2个药水槽。",
            ),
            ("通常每回合开始有多少能量", "通常每回合开始恢复至3点能量。"),
        ):
            qa.extend(_variants(title, fact, answer))
        # 保留独立机制问法，对同一事实补足三个问法。
        for item in record["qa"][2:]:
            qa.extend(
                [
                    item,
                    {
                        "question": "请解释这一机制：" + item["question"],
                        "answer": item["answer"],
                    },
                    {
                        "question": "这个局面应该怎样结算？" + item["question"],
                        "answer": item["answer"],
                    },
                ]
            )
        record["qa"] = qa
        record["exam"] = [
            {
                "question": f"在进阶8进入涅奥房间时，{title}的当前生命是多少？",
                "answer": reduced,
            },
            {
                "question": f"{title}在进阶1进入涅奥房间时，生命上限是多少？",
                "answer": maximum,
            },
            {
                "question": f"在进阶7创建{title}的一局游戏，涅奥尚未给予奖励，持有金币数是多少？",
                "answer": 99,
            },
            {
                "question": f"进阶6的{title}在接受涅奥馈赠前，完整牌组共有几张牌？",
                "answer": count + 1,
            },
            {"question": f"进阶3的{title}开局能同时存放几瓶药水？", "answer": 3},
            {"question": f"进阶9的{title}开局能同时存放几瓶药水？", "answer": 2},
        ]
        record["metadata"]["seeds"] = list(original.SEEDS)
        records.append(record)
    return records


def build_full_records() -> list[dict[str, Any]]:
    """五角色本身即完整范围；训练问法由全量导出入口独立组织。"""
    return build_records()


def audit_sampling() -> dict[str, Any]:
    """独立种子抽查五角色与三个进阶档，不保存抽牌堆顺序。"""
    cases: list[dict[str, Any]] = []
    record_ids = []
    seed = 311
    for character in original.CHARACTERS:
        record_id = f"character/{character.lower()}"
        record_ids.append(record_id)
        expected_states = _bundle()["inventory"][character]
        for ascension in (0, 5, 10):
            env = SpireEnv().reset(
                seed, character, ascension, game_version=original.VERSION, mode="agent"
            )
            rm = env.rm
            assert rm is not None and rm.game_version == original.VERSION
            actual = {
                "hp": rm.current_hp,
                "max_hp": rm.max_hp,
                "gold": rm.gold,
                "deck": dict(Counter(rm.master_deck())),
                "relics": rm.relics(),
                "potion_slots": rm.max_potion_slots(),
            }
            expected = {k: expected_states[ascension][k] for k in actual}
            checks = [
                {
                    "field": key,
                    "actual": value,
                    "expected": expected[key],
                    "passed": value == expected[key],
                }
                for key, value in actual.items()
            ]
            # 机制夹具显式跳过涅奥；仍通过正常地图动作进入第一场战斗。
            combat_env = SpireEnv().reset(
                seed,
                character,
                ascension,
                game_version=original.VERSION,
                mode="agent",
                neow_start=False,
            )
            combat = combat_env.rm
            assert combat is not None
            action = combat.available_actions()[0]
            assert action["action"] == "move"
            combat.take_action(action)
            view = original._visible(combat)
            expected_mechanics: dict[str, Any] = {
                "energy": 3,
                "hand_count": 7 if character == "Silent" else 5,
            }
            observed: dict[str, Any] = {
                "energy": view["player"]["energy"],
                "hand_count": len(view["hand"]),
            }
            if character == "Defect":
                expected_mechanics.update(
                    orb_slots=3, orb_count=1, orb_type="Lightning"
                )
                observed.update(
                    orb_slots=view["player"]["orb_slots"],
                    orb_count=len(view["player"]["orbs"]),
                    orb_type=view["player"]["orbs"][0]["type"],
                )
            elif character == "Necrobinder":
                expected_mechanics.update(osty_hp=1, osty_max_hp=1)
                observed.update(
                    osty_hp=view["player"]["osty"]["hp"],
                    osty_max_hp=view["player"]["osty"]["max_hp"],
                )
            elif character == "Regent":
                expected_mechanics["stars"] = 3
                observed["stars"] = view["player"]["stars"]
            checks.extend(
                {
                    "field": key,
                    "actual": value,
                    "expected": expected_mechanics[key],
                    "passed": value == expected_mechanics[key],
                }
                for key, value in observed.items()
            )
            case = {
                "record_id": record_id,
                "seed": seed,
                "ascension": ascension,
                "checks": checks,
                "status": "passed" if all(c["passed"] for c in checks) else "failed",
            }
            if case["status"] != "passed":
                raise AssertionError(case)
            cases.append(case)
    count = sum(len(case["checks"]) for case in cases)
    return {
        "status": "passed",
        "sampled_records": len(record_ids),
        "passed_records": len(record_ids),
        "checks": count,
        "passed_checks": count,
        "record_ids": record_ids,
        "cases": cases,
        "seeds": [seed],
        "game_version": original.VERSION,
        "initial_states": len(cases),
        "method": "独立种子、每角色进阶0/5/10；涅奥前资源和正常入战的初始机制分别读取比较。",
    }
