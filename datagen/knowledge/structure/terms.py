"""状态、关键词与充能球目录；小规模机制预览和可扩展的逐事实问答。

目录从生产枚举抽取，本地化仅用来命名。未审阅语义的项目只列目录，
绝不将本地化效果描述当成引擎行为。固定夹具显式使用非评测种子。
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from typing import Any

from datagen.knowledge import source
from datagen.knowledge import terminology as T
from datagen.knowledge.lean_checks import VERSION, _action, _scenario, _wire
from sim.env import SpireEnv

CORE = source.CORE
CONTENT = source.CONTENT
SEED = 20
# 用户决定：该状态在真实游戏与模拟器中均无获得途径，不输出条目。
EXCLUDED_POWER_IDS = frozenset({"GRAVITY"})


def _cite(path: str, start: int, end: int) -> dict[str, Any]:
    item = source._source(path, start, end)
    return {"path": path, "start_line": start, "end_line": end, "quote": item["code"]}


def _symbol(path: str, symbol: str) -> dict[str, Any]:
    item = source._symbol(path, symbol)
    return _cite(path, item["start_line"], item["end_line"])


def _run(config: dict[str, Any], steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """公开固定战斗夹具；不读取未来牌序，不改写或恢复状态。"""
    seed = config.get("seed", SEED)
    if type(seed) is not int or seed < 20:
        raise ValueError("机制夹具种子必须至少为20")
    state = _scenario({**config, "seed": seed, "game_version": VERSION})
    observations = [_wire(state)]
    for step in steps:
        state.apply(_action(state, step))
        observations.append(_wire(state))
    return observations


def _play(card: str, target: bool = False) -> dict[str, Any]:
    return {"op": "play", "card": card, **({"target": 0} if target else {})}


def _power(wire: dict[str, Any], name: str, enemy: bool = False) -> int:
    owner = wire["encounter"][0] if enemy else wire["player"]
    return sum(p["amount"] for p in owner["powers"] if p["name"] == name)


@lru_cache(maxsize=1)
def execute_checks() -> dict[str, Any]:
    """先经SpireEnv确认真实建局版本，再执行明确区分的公开固定夹具。"""
    checks: dict[str, Any] = {}
    for character in ("Ironclad", "Defect", "Necrobinder"):
        env = SpireEnv().reset(SEED, character, game_version=VERSION, mode="agent")
        if env.game_version != VERSION or env.phase != "event":
            raise AssertionError("真实建局版本或涅奥入口错误")
        checks[f"initial/{character}"] = {
            "status": "passed",
            "seed": SEED,
            "game_version": env.game_version,
            "kind": "SpireEnv.reset",
            "phase": env.phase,
        }

    def save(key: str, actual: Any, expected: Any) -> None:
        if actual != expected:
            raise AssertionError(f"{key}: {actual!r} != {expected!r}")
        checks[key] = {
            "status": "passed",
            "actual": actual,
            "expected": expected,
            "seed": SEED,
            "game_version": VERSION,
            "kind": "public_scenario",
        }

    end = {"op": "end_turn"}
    w = _run(
        {"deck": ["BASH", "STRIKE_IRONCLAD"]},
        [_play("BASH", True), _play("STRIKE_IRONCLAD", True), end],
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
        {"deck": ["DOUBT", "STRIKE_IRONCLAD"]}, [end, _play("STRIKE_IRONCLAD", True)]
    )
    save(
        "weak",
        [w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"], _power(w[1], "WEAK")],
        [4, 1],
    )
    w = _run(
        {"deck": ["DEFEND_IRONCLAD"], "monsters": ["FROG_KNIGHT"]},
        [end, _play("DEFEND_IRONCLAD"), end],
    )
    save(
        "frail",
        [_power(w[1], "FRAIL"), w[2]["player"]["block"], _power(w[3], "FRAIL")],
        [2, 3, 1],
    )
    for slug, potion, card, power, expected in [
        ("strength", "STRENGTH_POTION", "STRIKE_IRONCLAD", "STRENGTH", 8),
        ("dexterity", "DEXTERITY_POTION", "DEFEND_IRONCLAD", "DEXTERITY", 7),
    ]:
        w = _run(
            {"deck": [card], "potions": [potion]},
            [{"op": "drink"}, _play(card, slug == "strength"), end],
        )
        value = (
            w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"]
            if slug == "strength"
            else w[2]["player"]["block"]
        )
        save(slug, [value, _power(w[1], power), _power(w[3], power)], [expected, 2, 2])
    w = _run(
        {"character": "Silent", "deck": ["DEADLY_POISON"], "monsters": ["FROG_KNIGHT"]},
        [_play("DEADLY_POISON", True), end, end],
    )
    save(
        "poison",
        [
            w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"],
            w[2]["encounter"][0]["hp"] - w[3]["encounter"][0]["hp"],
            _power(w[2], "POISON", True),
            _power(w[3], "POISON", True),
            w[1]["encounter"][0]["block"],
            w[2]["encounter"][0]["block"],
        ],
        [5, 4, 4, 3, 15, 15],
    )
    w = _run(
        {"character": "Necrobinder", "deck": ["NO_ESCAPE"]},
        [_play("NO_ESCAPE", True), end, end],
    )
    save(
        "doom",
        [[x["encounter"][0]["hp"], _power(x, "DOOM", True)] for x in w[1:]],
        [[w[0]["encounter"][0]["hp"], 10]] * 3,
    )
    w = _run(
        {
            "character": "Necrobinder",
            "deck": ["NO_ESCAPE+1"] * 4,
            "potions": ["ENERGY_POTION"],
        },
        [{"op": "drink"}] + [_play("NO_ESCAPE", True)] * 4 + [end],
    )
    save(
        "doom_lethal",
        [w[-2]["encounter"][0]["is_dead"], w[-1]["encounter"][0]["is_dead"]],
        [False, True],
    )
    for card, kind, initial, later, damage, block, energy in [
        ("ZAP", "lightning", [3, 8], [3, 8], 16, 0, 2),
        ("COLD_SNAP", "frost", [2, 5], [2, 5], 0, 10, 2),
        ("DARKNESS", "dark", [6, 12], [6, 18], 36, 0, 2),
        ("FUSION", "plasma", [1, 2], [1, 2], 0, 0, 7),
        ("GLASSWORK", "glass", [4, 8], [3, 6], 12, 0, 2),
    ]:
        w = _run(
            {"character": "Defect", "deck": [card, "DUALCAST"]},
            [_play(card, card == "COLD_SNAP"), end, _play("DUALCAST")],
        )
        values = [
            [x["player"]["orbs"][0]["passive"], x["player"]["orbs"][0]["evoke"]]
            for x in w[1:3]
        ]
        save(
            kind,
            [
                *values,
                w[2]["encounter"][0]["hp"] - w[3]["encounter"][0]["hp"],
                w[3]["player"]["block"],
                w[3]["player"]["energy"],
                w[3]["player"]["orbs"],
            ],
            [initial, later, damage, block, energy, []],
        )
    for card, kind, expected in [
        ("ZAP", "Lightning", [4, 9]),
        ("COLD_SNAP", "Frost", [3, 6]),
        ("DARKNESS", "Dark", [7, 13]),
        ("FUSION", "Plasma", [1, 2]),
        ("GLASSWORK", "Glass", [5, 10]),
    ]:
        w = _run(
            {"character": "Defect", "deck": ["DEFRAGMENT", card]},
            [_play("DEFRAGMENT"), _play(card, card == "COLD_SNAP")],
        )
        orb = w[-1]["player"]["orbs"][0]
        save(f"focus/{kind}", [orb["passive"], orb["evoke"]], expected)
    w = _run(
        {"character": "Defect", "deck": ["RAINBOW", "COLD_SNAP"]},
        [_play("RAINBOW"), _play("COLD_SNAP", True)],
    )
    save(
        "orbs",
        [
            w[0]["player"]["orb_slots"],
            [o["type"] for o in w[1]["player"]["orbs"]],
            [o["type"] for o in w[2]["player"]["orbs"]],
            w[1]["encounter"][0]["hp"] - w[2]["encounter"][0]["hp"],
        ],
        [3, ["Lightning", "Frost", "Dark"], ["Frost", "Dark", "Frost"], 14],
    )
    w = _run({"deck": ["APPARITION"]}, [end])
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
    w = _run({"character": "Necrobinder", "deck": ["FADE"] * 14}, [end])
    before = w[0]["deck"]["hand"][0]["stable_idx"]
    save("retain", any(c["stable_idx"] == before for c in w[1]["deck"]["hand"]), True)
    w = _run({"deck": ["DEFEND_IRONCLAD"]}, [_play("DEFEND_IRONCLAD"), end])
    save("energy", [x["player"]["energy"] for x in w], [3, 2, 3])
    w = _run(
        {"character": "Necrobinder", "deck": ["BODYGUARD"] * 2},
        [_play("BODYGUARD"), _play("BODYGUARD"), end, _play("BODYGUARD")],
    )
    save(
        "summon",
        [
            [
                x["player"].get("osty", {}).get("hp", 0),
                x["player"].get("osty", {}).get("max_hp", 0),
            ]
            for x in w
        ],
        [[0, 0], [5, 5], [10, 10], [0, 10], [5, 5]],
    )
    w = _run({"deck": ["APPARITION"]}, [_play("APPARITION"), end])
    save(
        "intangible",
        [
            w[1]["player"]["hp"] - w[2]["player"]["hp"],
            _power(w[1], "INTANGIBLE"),
            _power(w[2], "INTANGIBLE"),
        ],
        [1, 1, 0],
    )
    return checks


# 每个原子事实有三个自然问法；闭卷使用独立措辞和未用于训练的计算条件。
Fact = tuple[str, tuple[str, str, str]]


def _fact(answer: str, q1: str, q2: str, q3: str) -> Fact:
    return answer, (q1, q2, q3)


def _spec(
    slug: str,
    title: str,
    facts: list[Fact],
    citations: list[dict[str, Any]],
    exam: list[dict[str, Any]],
    checks: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "id": f"term/{slug}",
        "category": "terms",
        "title": title,
        "text": "".join(answer for answer, _ in facts),
        "qa": [
            {"question": question, "answer": answer}
            for answer, questions in facts
            for question in questions
        ],
        "exam": exam,
        "metadata": {
            "game_version": VERSION,
            "sources": citations,
            "fact_groups": [
                {
                    "answer": answer,
                    "questions": list(questions),
                    "source_indices": list(range(len(citations))),
                }
                for answer, questions in facts
            ],
            "check_keys": list(checks),
            "semantic_basis": "production_source_and_runtime"
            if checks
            else "production_source_review",
        },
    }


def _choice(
    question: str, answers: tuple[str, str, str, str], correct: str = "B"
) -> dict[str, Any]:
    return {
        "question": question,
        "choices": dict(zip("ABCD", answers, strict=True)),
        "answer": correct,
    }


def _arithmetic(title: str, base: int, amount: int, answer: int, kind: str) -> Fact:
    context = f"基础{kind}{base}点，持有{amount}点{title}，没有其他修正"
    return _fact(
        f"{context}，实际{kind}为{answer}点。",
        f"{context}，最终{kind}是多少？",
        f"只考虑{amount}点{title}，{base}点基础{kind}会变成多少？",
        f"若基础{kind}是{base}点且有{amount}点{title}，计算结果如何？",
    )


@lru_cache(maxsize=1)
def _specs() -> list[dict[str, Any]]:
    hooks = CORE + "hooks.rs"
    loop = CORE + "combat_loop.rs"
    orb = CORE + "orbs.rs"
    records = []
    for slug, title, noun, numerator, start, end in [
        ("vulnerable", "易伤", "受到的攻击伤害", 150, 3998, 4048),
        ("weak", "虚弱", "造成的攻击伤害", 75, 4119, 4152),
        ("frail", "脆弱", "受其影响的卡牌格挡", 75, 4953, 4959),
    ]:
        facts = [
            _fact(
                f"{title}使持有者{noun}变为原来的{numerator}%，层数表示持续回合数；没有其他修正时，乘倍率后向下取整。"
                "无论玩家还是敌人持有，均在敌方回合结束时减少1层，减到0时移除。"
                "新施加给原本没有该状态的玩家时，第一次敌方回合结束不会减层，从再下一次敌方回合结束起正常减层；"
                "新施加给敌人时，第一次敌方回合结束就正常减层。已有同种状态再增加层数，不会重新延后减层时间。",
                f"{title}改变什么数值，如何取整，何时减层，新施加时怎样处理？",
                f"请说明{title}的倍率、持续时间及玩家和敌人的首次减层差别。",
                f"增加{title}层数会怎样影响倍率与期限，已有状态追加层数会重置首次跳过吗？",
            )
        ]
        base_values = (6, 10, 14) if slug != "frail" else (5, 7, 9)
        for base in base_values:
            result = base * numerator // 100
            context = f"没有其他修正，基础{noun}为{base}点，相关持有者有{title}"
            facts.append(
                _fact(
                    f"{context}，结算为{result}点。",
                    f"{context}，最终多少点？",
                    f"只受{title}影响，{base}点{noun}变成多少？",
                    f"{title}作用于{base}点{noun}，取整后的结果是什么？",
                )
            )
        held_base = 18 if slug != "frail" else 15
        records.append(
            _spec(
                slug,
                title,
                facts,
                [
                    _cite(hooks, start, end),
                    _cite(hooks, 8706, 8713),
                    _cite(hooks, 19111, 19114),
                    _cite(hooks, 1744, 1789),
                    _symbol(CORE + "card_effects.rs", "fn:arm_skip_next_tick"),
                    _symbol(CORE + "card_effects.rs", "fn:side_gate_arms_skip"),
                    _cite(CORE + "card_effects.rs", 1472, 1512),
                    _cite(CORE + "card_effects.rs", 1530, 1542),
                ],
                [
                    {
                        "question": f"仅按{title}修正，原本{held_base}点{noun}的本次结算值是多少？",
                        "answer": held_base * numerator // 100,
                    }
                ],
                (slug,),
            )
        )
    for slug, title, noun, start, end in [
        ("strength", "力量", "攻击伤害", 3685, 3704),
        ("dexterity", "敏捷", "受其影响的卡牌格挡", 4856, 4869),
    ]:
        facts = [
            _fact(
                f"{title}按点数加到{noun}上；普通{title}不会在每次使用或回合结束时自动消耗。",
                f"{title}怎样修正{noun}，何时自动消耗？",
                f"介绍{title}的加成和跨回合保留规则。",
                f"一次结算会花掉{title}吗，它如何参与计算？",
            )
        ]
        facts += [
            _arithmetic(title, base, amount, base + amount, noun)
            for base, amount in [(6, 2), (9, 3), (5, 4)]
        ]
        records.append(
            _spec(
                slug,
                title,
                facts,
                [_cite(hooks, start, end)],
                [
                    {
                        "question": f"只计算{title}：{noun}原值11点，{title}为5点，最后是多少点？",
                        "answer": 16,
                    }
                ],
                (slug,),
            )
        )
    records.append(
        _spec(
            "poison",
            "中毒",
            [
                _fact(
                    "中毒在持有者一方回合开始时造成等于当前层数的失血，然后减少1层；失血不扣格挡。",
                    "中毒在何时触发，生命、格挡和层数如何变化？",
                    "说明中毒一次结算的时点和顺序。",
                    "中毒怎样穿过格挡，结算后会剩几层？",
                ),
                *[
                    _fact(
                        f"没有其他效果，{n}层中毒连续两次共造成{2 * n - 1}点失血，之后剩{n - 2}层。",
                        f"{n}层中毒连续结算两次，共失血多少、还剩几层？",
                        f"中毒初始{n}层，无额外施加，两次之后总失血与层数如何？",
                        f"把{n}层中毒往后推两个触发时点，累计效果是什么？",
                    )
                    for n in (3, 5, 7)
                ],
            ],
            [_cite(hooks, 8934, 9019)],
            [
                {
                    "question": "某敌人有9层中毒且始终存活，无其他效果，经过两个中毒触发时点一共损失多少生命？",
                    "answer": 17,
                }
            ],
            ("poison",),
        )
    )
    records.append(
        _spec(
            "doom",
            "灾厄",
            [
                _fact(
                    "灾厄在持有者自己的回合结束时检查；当前生命不高于灾厄层数时死亡。施加时不会立即处决，灾厄本身不逐回合扣除等量生命，也不自然递减。",
                    "灾厄何时处决，是否持续伤害或自然递减？",
                    "介绍灾厄阈值与触发时点。",
                    "灾厄达到生命值会如何处理，层数会自动下降吗？",
                ),
                *[
                    _fact(
                        f"没有其他效果，持有{n}层灾厄的敌人在自己的回合结束时，{n}点生命会死亡，{n + 1}点生命会存活。",
                        f"敌人有{n}层灾厄，回合结束时生命为{n}或{n + 1}分别会怎样？",
                        f"{n}层灾厄的处决边界包含{n}点生命吗，{n + 1}点呢？",
                        f"比较{n}和{n + 1}生命面对{n}灾厄的回合末结果。",
                    )
                    for n in (8, 12, 20)
                ],
            ],
            [_cite(hooks, 6732, 6806), _cite(hooks, 8576, 8602)],
            [
                _choice(
                    "一名敌人有17点生命和17层灾厄，刚被施加后还没有结束自己的回合。下列时间顺序正确的是？",
                    (
                        "施加瞬间死亡",
                        "先可行动，自己的回合结束检查死亡",
                        "下次回合开始失去17生命",
                        "只能等生命低于17才可能死亡",
                    ),
                )
            ],
            ("doom", "doom_lethal"),
        )
    )
    for slug, title, text, questions, lines, right, wrong, check in [
        (
            "exhaust",
            "消耗",
            "带消耗的牌打出结算后进入消耗牌堆；普通抽牌和洗牌不会把它送回手牌。消耗只影响本场战斗中的牌堆去向，不会永久删掉主牌组中的牌。",
            (
                "消耗牌打出后去哪里，会永久删牌吗？",
                "说明消耗与普通弃牌、整局移除的区别。",
                "一张消耗牌结算后如何处理，普通洗牌能抽回它吗？",
            ),
            (3615, 3678),
            "进入消耗牌堆",
            ("进入普通弃牌堆", "从主牌组永久删除", "保留到下一回合"),
            "innate_exhaust",
        ),
        (
            "ethereal",
            "虚无",
            "虚无牌若在回合结束时仍在手中，就会被消耗；这项处理先于普通弃牌与保留处理。虚无本身不禁止打出。",
            (
                "虚无在何时、什么条件下消耗牌，是否禁止打出？",
                "手中虚无牌到回合末怎样处理，顺序如何？",
                "请解释虚无的触发条件和与保留的先后关系。",
            ),
            (3623, 3698),
            "回合结束时消耗",
            ("自动打出", "因为保留而免除虚无", "永久删牌"),
            "ethereal",
        ),
        (
            "retain",
            "保留",
            "保留牌不会因回合结束时的普通弃牌而离开手牌；保留不抵消更早发生的虚无消耗。",
            (
                "保留能阻止哪种弃牌，能阻止虚无吗？",
                "说明保留在回合末的作用及与虚无的关系。",
                "同时保留和虚无的牌，回合末还能留下吗？",
            ),
            (3973, 4045),
            "不因普通回合末弃牌而离手",
            ("下一回合必定免费", "阻止一切消耗", "战斗结束后仍保留手牌"),
            "retain",
        ),
        (
            "innate",
            "固有",
            "固有牌在战斗起手抽牌时优先进入手牌；固有不保证之后每回合再次抽到，也不改变打出后的消耗规则。",
            (
                "固有作用于哪个抽牌时点，会改变消耗吗？",
                "请说明固有与每回合抽牌、打出后去向的关系。",
                "固有牌是否每回合自动回手，为什么？",
            ),
            (1430, 1506),
            "战斗起手优先入手",
            ("每回合自动回手", "自动免费打出", "不能被消耗"),
            "innate_exhaust",
        ),
    ]:
        citations = [_cite(loop, *lines)]
        if slug in ("ethereal", "retain"):
            citations += [
                _cite(loop, 3623, 3698),
                _cite(loop, 3919, 3945),
                _cite(loop, 4228, 4243),
            ]
        records.append(
            _spec(
                slug,
                title,
                [_fact(text, *questions)],
                citations,
                [
                    _choice(
                        f"关于{title}，哪项符合牌堆处理规则？",
                        (wrong[0], right, wrong[1], wrong[2]),
                    )
                ],
                (check,),
            )
        )
    orb_citations = [
        _symbol(orb, "fn:resolve_evoke"),
        _symbol(orb, "fn:passive_tick"),
        _symbol(orb, "fn:focus_scaled"),
    ]
    for slug, title, answer, questions, exam in [
        (
            "lightning",
            "闪电充能球",
            "无其他修正时，闪电球在回合结束对随机一名敌人造成3点伤害，激发造成8点伤害；集中分别加到被动与激发数值上。",
            (
                "闪电球被动与激发的时点、目标和数值是什么？",
                "说明闪电球怎样选择目标及集中怎样加成。",
                "无加成的闪电球何时打多少伤害，集中会改什么？",
            ),
            {
                "question": "有4点集中且无其他修正，闪电球单次激发造成多少伤害？",
                "answer": 12,
            },
        ),
        (
            "frost",
            "冰霜充能球",
            "无其他修正时，冰霜球在回合结束提供2点格挡，激发提供5点格挡；集中分别加到这两个数值上，敏捷不替代集中。",
            (
                "冰霜球何时给多少格挡，集中如何加成？",
                "列出冰霜球的被动和激发格挡规则。",
                "冰霜球的两种触发各给多少格挡，敏捷是否替代集中？",
            ),
            {"question": "只增加4点集中，一次冰霜球激发获得多少格挡？", "answer": 9},
        ),
        (
            "dark",
            "黑暗充能球",
            "黑暗球初始储存6点伤害，回合结束增加6加集中点伤害，增长最低为0；激发对生命最低的敌人造成储存值的伤害，不再额外加一次集中。",
            (
                "黑暗球初始多少，怎样增长，激发选谁？",
                "说明黑暗球的储存、集中和目标选择规则。",
                "黑暗球回合末如何积累伤害，激发还会再次加集中吗？",
            ),
            {
                "question": "刚生成的黑暗球有4点集中，无其他效果，经过两个回合结束的增长后激发，伤害是多少？",
                "answer": 26,
            },
        ),
        (
            "plasma",
            "等离子充能球",
            "等离子球在回合开始提供1点能量，激发提供2点能量；集中不改变这两项数值。",
            (
                "等离子球被动何时给能量，激发给多少，受集中影响吗？",
                "说明等离子球的两种回能和集中关系。",
                "等离子球怎样补充能量，与其他球的集中加成有何差别？",
            ),
            {
                "question": "有4点集中且无其他效果，同时激发三颗等离子球会获得多少能量？",
                "answer": 6,
            },
        ),
        (
            "glass",
            "玻璃充能球",
            "玻璃球初始被动基础值为4。回合结束时，集中修正后的被动伤害大于0才触发，对所有敌人造成该伤害并减少1点被动基础值，基础值最低为0；格挡是否吸收不改变衰减。集中修正后的被动值小于或等于0时不触发，也不衰减。激发伤害是集中修正后的被动值的两倍，最低为0。",
            (
                "玻璃球怎样造成伤害、衰减与激发？",
                "说明玻璃球目标范围、集中计算顺序及衰减条件。",
                "玻璃球何时减基础值，激发怎样利用集中？",
            ),
            {
                "question": "新玻璃球只有4点集中、未触发过被动，其单次激发对每名敌人造成多少伤害？",
                "answer": 16,
            },
        ),
    ]:
        facts = [_fact(answer, *questions)]
        if slug in ("lightning", "frost", "glass"):
            base = {"lightning": 8, "frost": 5, "glass": 4}[slug]
            for focus in (0, 1, 2):
                value = (base + focus) * (2 if slug == "glass" else 1)
                unit = "格挡" if slug == "frost" else "伤害"
                facts.append(
                    _fact(
                        f"未衰减的{title}在{focus}点集中且无其他修正时，单次激发的{unit}为{value}点。",
                        f"{title}未衰减，有{focus}点集中，单次激发多少{unit}？",
                        f"只考虑{focus}点集中，初始{title}激发数值是多少？",
                        f"对新生成的{title}应用{focus}点集中后，激发给出什么数值？",
                    )
                )
        elif slug == "dark":
            for focus in (0, 1, 2):
                value = 6 + 2 * (6 + focus)
                facts.append(
                    _fact(
                        f"新黑暗球在{focus}点集中且无其他效果时，经过两次回合末增长储存{value}点伤害。",
                        f"黑暗球初始生成后，以{focus}点集中增长两次，储存多少伤害？",
                        f"有{focus}点集中，新黑暗球过两个回合末会累积多少？",
                        f"只考虑{focus}点集中，黑暗球从初始到第二次增长后的激发伤害为多少？",
                    )
                )
        else:
            for count in (1, 2, 4):
                facts.append(
                    _fact(
                        f"无其他效果，激发{count}颗等离子球共获得{count * 2}点能量。",
                        f"激发{count}颗等离子球共回多少能量？",
                        f"将{count}颗等离子球全部激发，能量增加多少？",
                        f"只考虑等离子球，{count}次激发的总回能是多少？",
                    )
                )
        citations = list(orb_citations)
        if slug == "plasma":
            citations.append(_symbol(loop, "fn:plasma_turn_start_passive"))
        if slug == "frost":
            citations.append(_symbol(orb, "fn:frost_block"))
        if slug == "glass":
            citations.append(_symbol(orb, "fn:trigger_orb_passive_at"))
        records.append(_spec(slug, title, facts, citations, [exam], (slug,)))
    records.append(
        _spec(
            "orbs",
            "充能球与球槽",
            [
                _fact(
                    "充能球有闪电、冰霜、黑暗、等离子和玻璃五类；空槽不算球。故障机器人初始有3个球槽，槽满再生成球时先激发最早的球，新球放到末尾。",
                    "有哪些充能球，初始几个槽，槽满后怎样处理？",
                    "说明充能球种类、空槽及满槽生成规则。",
                    "列出五种球并解释球槽容量和先后顺序。",
                ),
            ],
            [
                _symbol(orb, "enum:OrbKind"),
                _symbol(orb, "const:DEFAULT_ORB_SLOTS"),
                _symbol(orb, "fn:channel_orb"),
            ],
            [
                _choice(
                    "球槽依次为闪电、冰霜、黑暗且没有空槽，再生成一颗冰霜球，最终顺序是哪一项？",
                    (
                        "闪电、冰霜、冰霜",
                        "冰霜、黑暗、冰霜",
                        "冰霜、闪电、黑暗",
                        "黑暗、冰霜、冰霜",
                    ),
                )
            ],
            ("orbs",),
        )
    )
    records.append(
        _spec(
            "focus",
            "集中",
            [
                _fact(
                    "集中改变闪电与冰霜的被动和激发值、黑暗球每次增长值，以及玻璃球的被动值；相关值最低为0。玻璃激发先加集中再乘2，黑暗激发直接使用储存值，等离子不受集中影响。",
                    "集中对五种充能球分别怎样生效？",
                    "说明集中加成顺序、最低值以及不受影响的球。",
                    "比较集中对玻璃、黑暗和等离子的作用。",
                ),
                *[
                    _fact(
                        f"新玻璃球在{n}点集中时被动为{4 + n}，激发为{2 * (4 + n)}。",
                        f"新玻璃球有{n}点集中，被动与激发各是多少？",
                        f"把{n}点集中加入新玻璃球后，两项数值怎么变？",
                        f"集中为{n}，尚未衰减的玻璃球两种触发值为何？",
                    )
                    for n in (0, 1, 2)
                ],
            ],
            orb_citations + [_symbol(orb, "fn:focus_bonus")],
            [
                {
                    "question": "新玻璃球有3点集中且无其他修正，激发对每名敌人造成多少伤害？",
                    "answer": 14,
                }
            ],
            tuple(
                f"focus/{kind}"
                for kind in ("Lightning", "Frost", "Dark", "Plasma", "Glass")
            ),
        )
    )
    records.append(
        _spec(
            "summon",
            "召唤",
            [
                _fact(
                    "召唤奥斯提时，若尚未出现，则以召唤量建立当前和最大生命；若仍存活，则当前和最大生命同时增加召唤量；若已经死亡，则当前和最大生命重设为本次召唤量。非正数召唤量不改变生命。",
                    "召唤奥斯提在初次、存活、死亡后分别怎样改变生命？",
                    "说明召唤与奥斯提生命的三个分支及零值处理。",
                    "召唤已存活或已经死亡的奥斯提，当前和最大生命怎样计算？",
                ),
                *[
                    _fact(
                        f"存活的奥斯提现有3点当前生命和8点最大生命，召唤{n}点后变成{3 + n}点当前生命和{8 + n}点最大生命。",
                        f"奥斯提当前3、最大8，存活时召唤{n}点后两项生命是多少？",
                        f"已有3／8生命的奥斯提受到{n}点召唤，结果如何？",
                        f"计算存活奥斯提从3点当前、8点最大生命增加{n}点召唤后的状态。",
                    )
                    for n in (2, 5, 7)
                ],
            ],
            [
                _symbol(CORE + "lib.rs", "fn:summon_osty"),
                _symbol(CORE + "lib.rs", "fn:gain_max_hp"),
            ],
            [
                {
                    "question": "奥斯提已经死亡，原最大生命为12；现在召唤4点，没有其他效果，复活后最大生命是多少？",
                    "answer": 4,
                }
            ],
            ("summon",),
        )
    )
    records.append(
        _spec(
            "energy",
            "能量",
            [
                _fact(
                    "普通回合起始获得3点能量，打牌支付当时的能量费用；没有保能量等额外效果时，未用能量不会累积到下一回合。额外回能可以使能量超过3点。",
                    "普通每回合的能量如何重置，能超过3点吗？",
                    "说明能量支付、跨回合结转和通常数值。",
                    "剩余能量会自动累积吗，3点是不是上限？",
                ),
                *[
                    _fact(
                        f"没有其他效果，{n}点能量支付1费牌后剩{n - 1}点。",
                        f"当前{n}能量，打出1费牌后剩多少？",
                        f"从{n}点能量支付1点费用，余量为何？",
                        f"只有一次1费支出，{n}点能量的余额怎么计算？",
                    )
                    for n in (2, 3, 5)
                ],
            ],
            [_cite(loop, 981, 997), _symbol(loop, "fn:plasma_turn_start_passive")],
            [
                {
                    "question": "无保能量或其他回能效果，本回合结束还剩7点能量；下个普通回合起始能量是多少？",
                    "answer": 3,
                }
            ],
            ("energy",),
        )
    )
    records.append(
        _spec(
            "intangible",
            "无实体",
            [
                _fact(
                    "无实体将持有者每次受到的伤害上限设为1；多段伤害逐段应用上限。无实体在敌方回合结束时减少1层，玩家与敌人持有时都按这一时点递减。",
                    "无实体怎样限制多段伤害，何时减少层数？",
                    "说明无实体的逐次伤害上限和持续时间递减时点。",
                    "持有无实体时多段伤害如何结算，层数在哪一方回合末减少？",
                ),
                *[
                    _fact(
                        f"没有格挡与其他效果，无实体下受到{n}段、每段12点的攻击，总共失去{n}点生命。",
                        f"无实体且无格挡，{n}段12点攻击共失去多少生命？",
                        f"只考虑无实体，每段12点的{n}连击总失血是多少？",
                        f"{n}次12点伤害逐段被无实体限制后，合计几生命？",
                    )
                    for n in (1, 2, 3)
                ],
            ],
            [_cite(hooks, 4647, 4667), _cite(hooks, 7256, 7291)],
            [
                {
                    "question": "无实体且没有格挡或其他修正，面对四段各9点攻击，累计失去多少生命？",
                    "answer": 4,
                }
            ],
            ("intangible",),
        )
    )
    records.append(
        _spec(
            "artifact",
            "人工制品",
            [
                _fact(
                    "人工制品在阻挡一次减益施加时消耗1层；同次施加的减益层数不会逐层消耗人工制品。",
                    "人工制品阻挡一次多层减益要消耗几层？",
                    "说明人工制品按施加次数还是减益层数消耗。",
                    "一次施加多层减益，人工制品的拦截和消耗单位是什么？",
                ),
            ],
            [
                _symbol(CORE + "card_effects.rs", "fn:consume_one_artifact_stack"),
                _symbol(CORE + "card_effects.rs", "fn:try_consume_artifact_for_debuff"),
                _cite(CORE + "card_effects.rs", 1389, 1391),
            ],
            [
                _choice(
                    "持有1层人工制品，受到一次3层虚弱的减益施加，结果是哪项？",
                    (
                        "只挡1层虚弱，留下2层",
                        "整次施加被阻挡，人工制品消耗1层",
                        "需要3层人工制品才能阻挡",
                        "人工制品保留且虚弱生效",
                    ),
                )
            ],
        )
    )
    return records


@lru_cache(maxsize=1)
def _additional_specs() -> list[dict[str, Any]]:
    """已明确生产语义、可按标识生成，但不纳入默认22项预览的核心状态。"""
    hooks = CORE + "hooks.rs"
    lib = CORE + "lib.rs"
    rows = [
        (
            "unplayable",
            "不能被打出",
            "带有不能被打出关键词的牌不能主动打出，即使能量足够也一样。",
            (
                "不能被打出对使用手牌有什么限制？",
                "能量充足能否使用带不能被打出关键词的牌？",
                "不能被打出的牌能当普通手牌主动使用吗？",
            ),
            [
                _symbol(CORE + "card_effects.rs", "fn:card_unplayable_inst"),
                _cite(lib, 16320, 16324),
            ],
            _choice(
                "玩家有足够能量与可选目标，手中一张牌带有不能被打出关键词，且没有其他允许打出它的效果，能否主动使用？",
                (
                    "支付双倍费用打出",
                    "不能主动打出这张牌",
                    "只要费用为0就能打出",
                    "每回合限打一次",
                ),
            ),
        ),
        (
            "eternal",
            "永恒",
            "永恒使牌不能从主牌组移除，也不能作为主牌组变化的目标；因附魔获得永恒的牌同样受这两项限制。",
            (
                "永恒限制哪些主牌组操作？",
                "带永恒的牌能移除或变化吗？",
                "附魔赋予永恒后，卡牌的移除与变化资格如何改变？",
            ),
            [
                _symbol(
                    CONTENT + "cards/spec_index.rs", "fn:card_is_removable_instance"
                ),
                _symbol(
                    CONTENT + "cards/spec_index.rs", "fn:card_is_transformable_in_deck"
                ),
            ],
            _choice(
                "一张原本能移除的基础牌因附魔获得永恒，没有其他例外，它的主牌组操作资格如何？",
                (
                    "仍可移除但不可变化",
                    "既不可移除，也不可变化",
                    "不可移除但可以变化",
                    "两项都仍可进行",
                ),
            ),
        ),
        (
            "sly",
            "奇巧",
            "奇巧牌从手牌被主动弃掉后会自动打出；同一效果同时弃牌和抽牌时，先弃牌并抽牌，再自动打出奇巧牌。牌自带的奇巧和仅在本回合或本场战斗获得的奇巧都有这一效果。",
            (
                "奇巧怎样被主动弃牌触发，与同时抽牌的顺序如何？",
                "说明奇巧的三种来源及弃牌抽牌后的自动打出顺序。",
                "临时授予的奇巧是否生效，弃牌抽牌时先抽还是先自动出？",
            ),
            [
                _symbol(CORE + "card_effects.rs", "fn:card_is_sly"),
                _symbol(CORE + "card_effects.rs", "fn:discard_and_draw_then"),
                _symbol(CORE + "card_effects.rs", "fn:play_discarded_sly"),
            ],
            _choice(
                "一个效果主动弃掉手中奇巧牌后还要抽牌，战斗持续且没有其他阻止效果，正确的执行顺序是哪项？",
                (
                    "先自动打出，再弃牌，最后抽牌",
                    "先弃牌，再抽牌，最后自动打出奇巧牌",
                    "先抽牌，再自动打出，最后弃牌",
                    "奇巧牌只留在弃牌堆",
                ),
            ),
        ),
        (
            "barricade",
            "壁垒",
            "壁垒让持有者在回合开始时保留已有格挡，其他生物不受影响。",
            (
                "壁垒保留谁的格挡？",
                "壁垒怎样保留回合之间的格挡？",
                "一个生物的壁垒能替其他生物保留格挡吗？",
            ),
            [_cite(hooks, 5249, 5270)],
            _choice(
                "玩家有壁垒且当前17格挡，无其他变化，下个回合开始时这些格挡怎样变化？",
                ("清空至0", "保留17格挡", "翻倍至34", "转为17点生命"),
            ),
        ),
        (
            "blur",
            "残影",
            "残影让持有者在回合开始时保留已有格挡；持有者一方回合开始时减少1层。",
            (
                "残影怎样处理格挡，何时减层？",
                "说明残影的保格挡与递减时点。",
                "残影会替谁保留格挡、在哪一方回合开始减少？",
            ),
            [_cite(hooks, 5270, 5277), _cite(hooks, 9317, 9337)],
            {
                "question": "玩家有3层残影，无其他变化，经历一次自己的回合开始后剩几层？",
                "answer": 2,
            },
        ),
        (
            "no_draw",
            "不可抽牌",
            "不可抽牌阻止持有者的卡牌效果抽牌，不影响正常回合开始的手牌抽取；它在施加后的第一个回合结束时移除。",
            (
                "不可抽牌阻止哪类抽牌，什么时候移除？",
                "不可抽牌对回合起始抽牌和效果抽牌有何区别？",
                "说明不可抽牌的适用范围和移除时点。",
            ),
            [
                _symbol(CORE + "cards.rs", "fn:card_effect_draw_blocked"),
                _symbol(lib, "fn:draw_into_hand_card_effect"),
                _cite(hooks, 8430, 8440),
            ],
            {
                "question": "不可抽牌仍生效，抽牌堆有牌且手牌未满，尝试通过卡牌效果抽4张，实际抽几张？",
                "answer": 0,
            },
        ),
        (
            "no_energy_gain",
            "无法获得能量",
            "无法获得能量生效时，持有者不能通过增加能量的效果获得能量；状态在施加后的第一个回合结束时移除。",
            (
                "无法获得能量如何影响回能，何时移除？",
                "说明无法获得能量的效果与持续时点。",
                "回能被哪个状态阻止，它什么时候消失？",
            ),
            [_symbol(lib, "fn:gain_energy"), _cite(hooks, 8441, 8449)],
            {
                "question": "玩家现有2点能量，无法获得能量仍生效；一个效果尝试增加3能量，无其他变化，最终有几能量？",
                "answer": 2,
            },
        ),
        (
            "demon_form",
            "恶魔形态",
            "恶魔形态在持有者一方回合开始时给予等于层数的力量；这一触发不消耗恶魔形态层数。",
            (
                "恶魔形态何时给多少力量，是否消耗层数？",
                "介绍恶魔形态每次触发的数值和时点。",
                "恶魔形态怎样逐回合增加力量？",
            ),
            [_cite(hooks, 9424, 9456)],
            {
                "question": "原本0力量，恶魔形态为3层，之后连续两个自己的回合开始都正常触发，无其他变化，最终几力量？",
                "answer": 6,
            },
        ),
        (
            "ritual",
            "仪式",
            "仪式在持有者一方回合结束时给予等于层数的力量。敌人新获得仪式时，第一个自己的回合结束不会增加力量，之后正常触发；玩家新获得仪式时，第一次自己的回合结束就正常触发。",
            (
                "仪式在哪个时点给力量，首次有什么跳过条件？",
                "说明仪式增力时点、数值与刚施加的例外。",
                "仪式是否总在施加当回合立即增加力量？",
            ),
            [_cite(hooks, 8509, 8553), _cite(CORE + "card_effects.rs", 1888, 1905)],
            {
                "question": "4层仪式已经度过首次跳过，当前0力量，之后两次自己的回合结束都正常触发，最后多少力量？",
                "answer": 8,
            },
        ),
        (
            "regen",
            "再生",
            "再生在持有者一方回合结束时，先于手中卡牌的回合结束效果回复等于当前层数的生命，然后减少1层；持有者已经死亡时不触发。",
            (
                "再生何时回复多少生命，层数如何变化？",
                "说明再生触发时点、回复量与存活条件。",
                "再生在回合结束时如何先回复再减层？",
            ),
            [_cite(hooks, 6759, 6774), _symbol(hooks, "fn:regen_tick_effects")],
            {
                "question": "有5层再生，始终存活、缺失生命足够且没有其他效果，连续两个自己的回合末一共回复多少生命？",
                "answer": 9,
            },
        ),
        (
            "draw_cards_next_turn",
            "下回合抽牌",
            "下回合抽牌按层数增加持有者下一次回合开始的抽牌数量，随后移除，只作用一次。",
            (
                "下回合抽牌增加多少，持续几次？",
                "说明下回合抽牌的层数和移除时点。",
                "下回合抽牌是每回合永久增加抽牌吗？",
            ),
            [_cite(hooks, 5641, 5645), _cite(hooks, 9338, 9363)],
            {
                "question": "通常起手抽5张，玩家有3层下回合抽牌，牌足够、手牌未满且没有其他修正，下个回合起始抽多少张？",
                "answer": 8,
            },
        ),
        (
            "buffer",
            "缓冲",
            "本来会失去至少1点生命时，缓冲阻止这次失血并消耗1层；格挡已经完全吸收的伤害不消耗缓冲。直接处决无法用缓冲抵挡。",
            (
                "缓冲何时消耗，完全格挡和直接处决如何处理？",
                "说明缓冲对生命损失的防护与例外。",
                "缓冲是否会被完全格挡的攻击消耗，能挡直接处决吗？",
            ),
            [
                _symbol(hooks, "fn:power_modify_hp_lost_multiplicative"),
                _symbol(CORE + "damage.rs", "fn:hp_lost_after_osty"),
                _cite(CORE + "damage.rs", 856, 875),
            ],
            {
                "question": "2层缓冲、没有格挡或其他防护，先后承受三次各7点、均非处决的攻击，最终累计失去多少生命？",
                "answer": 7,
            },
        ),
    ]
    return [
        _spec(slug, title, [_fact(answer, *questions)], citations, [exam])
        for slug, title, answer, questions, citations, exam in rows
    ]


def _validate_record(record: dict[str, Any]) -> None:
    """全量合并前校验模块边界；不把开发元数据送入正文。"""
    if record["category"] != "terms" or len(record["qa"]) < 3 or not record["exam"]:
        raise ValueError(f"术语记录不符合接口：{record['id']}")
    metadata = record["metadata"]
    if not metadata.get("sources") or "engine_checks" not in metadata:
        raise ValueError(f"术语记录缺少来源或执行状态：{record['id']}")
    if metadata.get("game_version", VERSION) != VERSION:
        raise ValueError(f"术语记录版本错误：{record['id']}")
    text = [record["title"], record["text"]]
    text.extend(
        value for row in record["qa"] for value in (row["question"], row["answer"])
    )
    for exam in record["exam"]:
        text.append(exam["question"])
        if "choices" in exam:
            choices = exam["choices"]
            if (
                set(choices) != set("ABCD")
                or len(set(choices.values())) != 4
                or exam["answer"] not in choices
            ):
                raise ValueError(f"术语闭卷四选项错误：{record['id']}")
            text.extend(choices.values())
        elif type(exam["answer"]) is not int:
            raise ValueError(f"术语闭卷须为数值或四选一：{record['id']}")
    if any(re.search(r"[A-Za-z_]", value) for value in text):
        raise ValueError(f"正文残留内部标识：{record['id']}")
    if {row["question"] for row in record["qa"]} & {
        row["question"] for row in record["exam"]
    }:
        raise ValueError(f"术语训练与闭卷题面重复：{record['id']}")


def _complete_records(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    checks = execute_checks()
    records = copy.deepcopy(specs)
    for record in records:
        keys = record["metadata"]["check_keys"]
        record["metadata"]["engine_checks"] = {key: checks[key] for key in keys}
        record["metadata"]["initial_version_checks"] = {
            key: value for key, value in checks.items() if key.startswith("initial/")
        }
        record["metadata"]["runtime_scope"] = (
            "仅列出的固定夹具；其他数值由同一生产规则计算，未宣称逐例执行"
        )
        record["metadata"]["target_scope"] = "full_structure"
        _validate_record(record)
    return records


def build_records() -> list[dict[str, Any]]:
    """只生成22项代表预览，不批量生成完整目录。"""
    return _complete_records(_specs())


def _load_modifier_records(*, required: bool = False) -> list[dict[str, Any]]:
    """延迟载入独立修饰模块；目录缺失前不声称其记录已完成。"""
    module_name = "datagen.knowledge.structure.modifiers"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        if required:
            raise RuntimeError("附魔与侵蚀生成模块尚未就绪") from exc
        return []
    return copy.deepcopy(_validated_modifiers(module.build_records))


@lru_cache(maxsize=4)
def _validated_modifiers(
    builder: Callable[[], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    records = builder()
    expected = {row["id"] for row in _modifier_catalog()}
    identifiers = [row["id"] for row in records]
    if len(identifiers) != len(set(identifiers)) or set(identifiers) != expected:
        raise ValueError(
            f"修饰模块记录集合错误：缺少{sorted(expected - set(identifiers))}，多出{sorted(set(identifiers) - expected)}"
        )
    for record in records:
        _validate_record(record)
    return copy.deepcopy(records)


def build_full_records() -> list[dict[str, Any]]:
    """本轮完整范围：34项核心术语，以及7侵蚀、22附魔；不写产物。"""
    core = _complete_records([*_specs(), *_additional_specs()])
    modifiers = _load_modifier_records(required=True)
    records = [*core, *modifiers]
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("核心术语与修饰模块出现重复记录ID")
    for record in records:
        record["metadata"]["target_scope"] = "full_structure"
    return records


def build_record(term_id: str) -> dict[str, Any]:
    """按核心或修饰目录ID生成；范围外状态明确指向第二批。"""
    ready = {row["id"]: row for row in [*_specs(), *_additional_specs()]}
    if term_id in ready:
        return _complete_records([ready[term_id]])[0]
    directory = inventory()["directory"]
    matches = [
        row
        for row in directory
        if row["id"] == term_id or row["id"].split("/")[-1] == term_id
    ]
    if not matches:
        raise KeyError(f"目录中不存在术语：{term_id}")
    if len(matches) != 1:
        raise ValueError(f"术语标识不唯一，请使用带类别的目录ID：{term_id}")
    row = matches[0]
    if not row["target_version_eligible"]:
        raise NotImplementedError(f"该目录项不属于目标版本或属于兼容哨兵：{term_id}")
    if row["target_scope"] == "delegated":
        raise NotImplementedError(
            f"{row['title']}已委派至 datagen/knowledge/batch2/：{term_id}"
        )
    if not row["record_ids"]:
        raise NotImplementedError(f"{row['title']}的生产语义尚未实现：{term_id}")
    record_id = row["record_ids"][0]
    if record_id in ready:
        return _complete_records([ready[record_id]])[0]
    return next(
        record
        for record in _load_modifier_records(required=True)
        if record["id"] == record_id
    )


# 无官方中文名的引擎项使用直白的说明性中文名，命名状态单列；不据此推断语义。
_INTERNAL_NAMES = {
    "DIAMOND_DIADEM": T.official_name("DIAMOND_DIADEM", "relic") or "DIAMOND_DIADEM",
    "GRAPPLE": "抓取",
    "TEMPORARY_DEXTERITY": "临时敏捷",
    "TEMPORARY_FOCUS": "临时集中",
    "TEMPORARY_STRENGTH": "临时力量",
    "BLADE_OF_INK": "墨之刃",
    "FREE": "免费",
    "DOOR_REVIVAL": "门的复活",
    "OUTBREAK": T.official_name("OUTBREAK", "card") or "OUTBREAK",
    "ELECTRODYNAMICS": "电动力学",
    "METALLICIZE": "金属化",
    "ENTANGLED": T.official_name("ENTANGLED") or "ENTANGLED",
    "GRAPPLE_POWER": "抓取状态",
    "MANGLE_POWER": T.official_name("MANGLE", "card") or "MANGLE_POWER",
    "GENERIC": "通用内部状态",
    "FAVORED": "受眷顾",
    "DEVOURED": "吞噬",
    "WEIGHTED": "负重",
}
_TEMP_NAMES = {
    "Temporary Dexterity": "临时敏捷",
    "Temporary Strength": "临时力量",
    "Temporary Strength Down": "临时力量降低",
    "Temporary Focus": "临时集中",
    "Temporary Focus Down": "临时集中降低",
}
_LATER_NAMES = dict(
    zip(
        (
            "AIM",
            "ALL_IS_WELL",
            "ARCHERY",
            "CHO_BARBS",
            "COMPOST",
            "CONDUCTORS_BATON",
            "COVERING_FIRE",
            "DISLIKE_YOU",
            "ECSTASY",
            "ENCORE",
            "ENNUI",
            "ENSEMBLE",
            "EXPLOSIVE_ARROWS",
            "FREE_CARD",
            "HIDDEN_ROOTS",
            "HONING",
            "IMPALED",
            "KI_VERSE",
            "LOST_LUTE",
            "LULLABY",
            "MOTIF",
            "MYTHIC_FORM",
            "QUIETUS",
            "SERRATED_ARROWS",
            "SHOW_OFF",
            "SIMPLETON",
            "SONG_PATH",
            "STRETCH",
            "TUNE",
            "VIOLENT_CHORD",
            "YAH",
            "GOD_BYRD",
        ),
        (
            "瞄准",
            "万事顺遂",
            "箭术",
            "尖刺",
            "堆肥",
            "指挥棒",
            "掩护射击",
            "厌恶",
            "狂喜",
            "返场",
            "倦怠",
            "合奏",
            "爆炸箭",
            "免费卡牌",
            "隐藏根系",
            "磨砺",
            "刺穿",
            "诗节",
            "遗失鲁特琴",
            "摇篮曲",
            "主题乐句",
            "神话形态",
            "终结",
            "锯齿箭",
            "炫耀",
            "愚者",
            "歌曲路径",
            "伸展",
            "调音",
            "猛烈和弦",
            "呼喊",
            "神鸟",
        ),
        strict=True,
    )
)


def _names(category: str) -> dict[str, str]:
    path = source.ROOT / f"gamedb/raw/codex_entities/v0.111.0/zhs/{category}.json"
    return {row["id"]: row["name"] for row in json.loads(path.read_text())}


def _enum_rows(path: str, enum: str) -> list[tuple[str, dict[str, Any]]]:
    definition = source._symbol(path, f"enum:{enum}")
    lines = source._file(path).splitlines()
    rows = []
    for i in range(definition["start_line"], definition["end_line"]):
        match = re.fullmatch(r"\s*(\w+),\s*", lines[i - 1])
        if match:
            rows.append((match[1], _cite(path, i, i)))
    return rows


def _snake(value: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", value).upper()


@lru_cache(maxsize=1)
def _modifier_catalog() -> list[dict[str, Any]]:
    """独立生产目录，不调用inventory或修饰模块，避免相互递归。"""
    rows = []
    for category, path, enum in [
        ("afflictions", CORE + "card_afflictions.rs", "CardAfflictionKind"),
        ("enchantments", CORE + "cards.rs", "EnchantmentId"),
    ]:
        names = _names(category)
        for variant, citation in _enum_rows(path, enum):
            ident = _snake(variant)
            if ident in names:
                rows.append(
                    {
                        "id": f"{category}/{ident}",
                        "title": names[ident],
                        "sources": [citation],
                    }
                )
    return rows


def inventory() -> dict[str, Any]:
    """生产目录与本轮目标；其余精确状态仅登记第二批归属。"""
    specs = _specs()
    core_specs = [*specs, *_additional_specs()]
    modifier_records = _load_modifier_records()
    modifier_by_id = {record["id"]: record for record in modifier_records}
    ready_specs = [*core_specs, *modifier_records]
    preview = {r["id"].split("/")[1]: r for r in core_specs}
    preview_ids = {r["id"] for r in specs}
    directory: list[dict[str, Any]] = []

    def add(
        group: str,
        ident: str,
        title: str,
        citations: list[dict[str, Any]],
        slug: str = "",
        eligible: bool = True,
        name_status: str = "已有本地化中文名",
        note: str = "",
    ) -> None:
        record = preview.get(slug)
        directory.append(
            {
                "id": f"{group}/{ident}",
                "category": group,
                "title": title,
                "sources": citations,
                "name_status": name_status,
                "target_version_eligible": eligible,
                "semantic_status": (
                    "preview_generated"
                    if record["id"] in preview_ids
                    else "semantics_ready"
                )
                if record
                else "pending_semantics",
                "record_ids": [record["id"]] if record else [],
                "engine_checked": bool(record and record["metadata"]["check_keys"]),
                "note": note
                or (
                    "已按生产规则生成预览"
                    if record
                    else "只有生产目录定位；具体触发、叠加和版本语义尚待审阅"
                ),
            }
        )

    path = CORE + "power_ids_generated.rs"
    mapping = dict(
        re.findall(
            r'Self::(\w+)\s*=>\s*"([A-Z_0-9]+)"',
            source._symbol(path, "fn:python_name")["code"],
        )
    )
    later = set(
        re.findall(r"Self::(\w+)", source._symbol(path, "const:V0113_ONLY")["code"])
    )
    removed = set(
        re.findall(
            r"Self::(\w+)", source._symbol(path, "const:REMOVED_IN_V0111")["code"]
        )
    )
    power_names = _names("powers")
    seen_power_ids: set[str] = set()
    for variant, citation in _enum_rows(path, "PowerKind"):
        ident = mapping[variant]
        if ident in EXCLUDED_POWER_IDS:
            continue
        alias = ident in seen_power_ids
        seen_power_ids.add(ident)
        raw_name = power_names.get(ident, "")
        title = (
            _TEMP_NAMES.get(raw_name, raw_name)
            or _INTERNAL_NAMES.get(ident)
            or _LATER_NAMES.get(ident)
        )
        if not title or not re.search(r"[\u4e00-\u9fff]", title):
            raise ValueError(f"缺少目录中文名：{ident}")
        status = (
            "已有本地化中文名"
            if title == raw_name
            else "说明性中文名；不声称官方本地化"
        )
        note = (
            "后续版本引入，不计入目标版本目录分母"
            if variant in later
            else "目标版本已移除，不计入分母"
            if variant in removed
            else "仅引擎注册，目标版本265项状态目录未收；兼容或内部项单列，不计入分母"
            if ident not in power_names
            else ""
        )
        add(
            "powers",
            ident,
            title,
            [citation],
            ident.lower(),
            variant not in later | removed and ident in power_names and not alias,
            status,
            "同名兼容枚举，按导出标识归并；不重复计入分母" if alias else note,
        )
        if alias:
            directory[-1]["id"] += "#" + variant
            directory[-1]["alias_of"] = f"powers/{ident}"
        directory[-1]["name_source"] = (
            f"gamedb/raw/codex_entities/{VERSION}/zhs/powers.json"
            if ident in power_names
            else None
        )
        directory[-1]["version_membership"] = (
            "alias"
            if alias
            else "future"
            if variant in later
            else "removed"
            if variant in removed
            else "registry_only"
            if ident not in power_names
            else "v0.111.0_catalog_and_engine"
        )
    keyword_path = CONTENT + "cards/types.rs"
    keyword_names = _names("keywords")
    keyword_extra = {
        "NONE": "无标记",
        "NON_REMOVABLE": "不可移除兼容标记",
        "NON_UPGRADEABLE": "不可升级属性",
    }
    block = source._symbol(keyword_path, "impl:CardKeywords")
    for ident in re.findall(r"pub const ([A-Z_]+): Self", block["code"]):
        refs = source._lines(keyword_path, f"pub const {ident}:")
        ref = refs[0]
        add(
            "keywords",
            ident,
            keyword_names.get(ident) or keyword_extra[ident],
            [_cite(keyword_path, ref["start_line"], ref["end_line"])],
            ident.lower(),
            ident in keyword_names,
            note="空集合哨兵，不是游戏关键词"
            if ident == "NONE"
            else "旧不可移除兼容位；与永恒分列但不重复计入目标分母"
            if ident == "NON_REMOVABLE"
            else "内部不可升级属性位，不计入七种游戏关键词分母"
            if ident == "NON_UPGRADEABLE"
            else "",
        )
    orb_names = {
        "Empty": "空槽",
        "Lightning": "闪电充能球",
        "Frost": "冰霜充能球",
        "Dark": "黑暗充能球",
        "Plasma": "等离子充能球",
        "Glass": "玻璃充能球",
    }
    for variant, citation in _enum_rows(CORE + "orbs.rs", "OrbKind"):
        add(
            "orbs",
            variant,
            orb_names[variant],
            [citation],
            variant.lower(),
            variant != "Empty",
            note="空槽哨兵，不是第六种充能球" if variant == "Empty" else "",
        )
    for category, path, enum in [
        ("afflictions", CORE + "card_afflictions.rs", "CardAfflictionKind"),
        ("enchantments", CORE + "cards.rs", "EnchantmentId"),
    ]:
        names = _names(category)
        for variant, citation in _enum_rows(path, enum):
            ident = _snake(variant)
            title = names.get(ident) or _INTERNAL_NAMES.get(ident)
            if not title:
                raise ValueError(f"缺少目录中文名：{ident}")
            add(
                category,
                ident,
                title,
                [citation],
                eligible=ident in names,
                name_status="已有本地化中文名"
                if ident in names
                else "说明性中文名；不声称官方本地化",
                note="生产实现与目标版本目录均有此修饰类型；逐项可获得性与语义待审阅"
                if ident in names
                else "仅生产注册，目标版本目录无此项；兼容或内部项单列，不计入分母",
            )
    for slug in ("orbs", "summon", "energy"):
        record = preview[slug]
        add("mechanics", slug, record["title"], record["metadata"]["sources"], slug)
    for row in directory:
        if not row["target_version_eligible"]:
            row["target_scope"] = "excluded"
        elif row["category"] == "powers" and not row["record_ids"]:
            row["target_scope"] = "delegated"
            row["semantic_status"] = "delegated"
            row["delegated_to"] = "datagen/knowledge/batch2/"
            row["metadata"] = {"delegated_to": row["delegated_to"]}
            row["note"] = "精确状态语义由第二批负责，不计入本轮目标或缺口"
        else:
            row["target_scope"] = "full_structure"
            if row["category"] in {"afflictions", "enchantments"}:
                row["metadata"] = {"provider": "datagen.knowledge.structure.modifiers"}
                record = modifier_by_id.get(row["id"])
                if record is not None:
                    row["record_ids"] = [record["id"]]
                    row["semantic_status"] = "semantics_ready"
                    row["engine_checked"] = bool(record["metadata"]["engine_checks"])
                    row["note"] = "已读取独立修饰模块的真实记录"
        row["in_target"] = row["target_scope"] == "full_structure"
    eligible = [row for row in directory if row["in_target"]]
    covered = [row for row in eligible if row["record_ids"]]
    delegated = [row for row in directory if row["target_scope"] == "delegated"]
    pending = [row for row in eligible if not row["record_ids"]]
    qa = sum(len(r["qa"]) for r in specs)
    exam = sum(len(r["exam"]) for r in specs)
    ready_qa = sum(len(record["qa"]) for record in ready_specs)
    ready_exam = sum(len(record["exam"]) for record in ready_specs)
    return {
        "game_version": VERSION,
        "directory": directory,
        "total_entities": len(eligible),
        "total": len(eligible),
        "target": eligible,
        "target_scope": "34核心术语、7侵蚀、22附魔；精确状态另由第二批负责",
        "core_entities": len(core_specs),
        "modifier_entities": len(_modifier_catalog()),
        "modifier_ready_count": len(modifier_records),
        "delegated": delegated,
        "delegated_count": len(delegated),
        "version_eligible_entities": sum(
            row["target_version_eligible"] for row in directory
        ),
        "semantics_ready": covered,
        "semantics_ready_count": len(covered),
        "pending": pending,
        "pending_count": len(pending),
        "engine_directory_entries": len(directory),
        "power_catalog_count": len(power_names),
        "engine_v111_power_registry_count": sum(
            row["category"] == "powers"
            and row.get("version_membership") not in {"future", "removed"}
            for row in directory
        ),
        "power_alias_entries": [
            row for row in directory if row.get("version_membership") == "alias"
        ],
        "power_registry_only": [
            row for row in directory if row.get("version_membership") == "registry_only"
        ],
        "future_power_entries": [
            row for row in directory if row.get("version_membership") == "future"
        ],
        "removed_power_entries": [
            row for row in directory if row.get("version_membership") == "removed"
        ],
        "preview_records": len(specs),
        "preview_qa": qa,
        "preview_exam": exam,
        "covered_entities": len(covered),
        "coverage_denominator": f"本轮{len(eligible)}项：34核心术语与7侵蚀、22附魔；{len(delegated)}项精确状态、兼容/内部/未来/移除项不计",
        "full_estimate_documents": len(eligible),
        "full_estimate_qa": ready_qa + len(pending) * 3,
        "full_estimate_exam": ready_exam + len(pending),
        "estimate_basis": "已就绪记录按真实问答与闭卷数统计；尚未就绪模块仅按每项3问1题下界计数，并非已生成",
        "readiness_basis": "真实核心事实定义及独立修饰模块返回记录；尚未返回的模块记录仍列pending",
        "covered_semantics": [
            {
                "id": r["id"],
                "title": r["title"],
                "facts": [f["answer"] for f in r["metadata"].get("fact_groups", [])]
                or [r["text"]],
                "basis": r["metadata"].get("semantic_basis", "modifier_module_records"),
            }
            for r in ready_specs
        ],
        "pending_semantics": [row["id"] for row in eligible if not row["record_ids"]],
        "excluded_version_or_alias_entries": [
            row["id"] for row in directory if not row["target_version_eligible"]
        ],
        "version_sources": [
            _symbol(CORE + "power_ids_generated.rs", f"fn:{name}")
            for name in ("introduced_in", "exists_in", "all_for")
        ],
        "scope": f"保留本轮适用的生产目录供审计；本轮全量仅含34核心术语和29卡牌修饰。{len(delegated)}项精确状态只登记第二批归属，不纳入本轮目标、问答预算或缺口。",
        "semantic_gaps": [row["id"] for row in pending],
        "runtime": {
            "seeds": [SEED],
            "version": VERSION,
            "initial": "SpireEnv真实涅奥开局",
            "fixtures": "公开build_scenario_state；显式版本和种子；只用合法动作",
        },
    }
