"""全量事件的逐事实源码复核及明确限定范围的执行检查。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from datagen.knowledge.batch2.event_rules import as_records
from datagen.knowledge.batch2.event_support import (
    VERSION,
    entity_sources,
    fixture,
    function_source,
    pool_locations,
    settle,
    snapshot,
)
from datagen.knowledge.batch2.source_layout import clean_code
from datagen.knowledge.source import CONTENT, CORE, ROOT, production_rust
from sim.descriptions import Descriptions


def clean_prose(text: str) -> str:
    """去掉空值式说明，保留会影响动作或结果的条件。"""
    text = text.replace("不支付金币，", "免费").replace("直接把", "将")
    text = text.replace("拿走地图没有随机性；", "").replace("休息没有随机数值。", "")
    text = text.replace("拿走地图寻找出口", "寻找出口")
    removals = (
        "无额外资源门槛；两个选项均可用。",
        "无额外资源门槛。",
        "两个选项均可用。",
        "没有随机数值。",
        "没有随机范围。",
        "没有随机性；",
        "没有随机性。",
        "，不损失生命",
        "，不改变牌组数量",
        "，不添加卡牌或失去生命",
        "，不删除卡牌",
        "，不获得金币财宝",
        "，也不改变牌组数量",
        "不支付金币，",
        "不经过选牌奖励",
        "没有其他遗物时，",
        "没有其他遗物时",
        "并不删除卡牌",
        "直接把",
    )
    for fragment in removals:
        text = text.replace(fragment, "")
    text = re.sub(
        r"(?:没有随机范围|没有随机数值|没有随机性|无额外资源门槛|两个选项均可用)[；，。]?",
        "",
        text,
    )
    text = text.replace("不掷升级", "不随机升级")
    text = re.sub(r"(?:^|。)休息[。]?$", "", text)
    text = (
        text.replace("直接把", "把")
        .replace("；。", "。")
        .replace("，。", "。")
        .replace("。。", "。")
    )
    return text.strip("；，。 ") + ("。" if text.strip("；，。 ") else "")


def render_document(
    name: str,
    location: str,
    condition: str,
    choices: list[dict[str, Any]],
    random_rule: str,
    sources: list[dict[str, Any]],
) -> str:
    parts = [f"# {name}", location]
    if (condition := clean_prose(condition)) and condition.rstrip("。") not in location:
        parts.append(condition)
    parts.extend(
        f"{choice['label']}：{clean_prose(choice['effect'])}" for choice in choices
    )
    if random_rule := clean_prose(random_rule):
        parts.append(random_rule)
    for source in sources:
        parts.extend(
            [
                Path(source["path"]).name,
                "```rust\n" + clean_code(source["code"]) + "\n```",
            ]
        )
    return "\n".join(part for part in parts if part)


def locations_for(ident: str, python_name: str, condition: str) -> list[str]:
    locations = pool_locations(python_name)
    if "只在第二幕" in condition:
        locations = [p for p in locations if p.startswith("第二幕")]
    elif "第二幕或第三幕" in condition:
        locations = [p for p in locations if not p.startswith("第一幕")]
    if ident == "WAR_HISTORIAN_REPY":
        return ["第三幕持有灯火钥匙后的事件房"]
    if ident in {"NEOW", "NONUPEIPE", "OROBAS", "PAEL", "TANX", "TEZCATARA", "VAKUU"}:
        return [condition.rstrip("。")]
    if not locations:
        return [condition.rstrip("。")]
    return locations


def source_checks(
    ident: str, facts: dict[str, Any], sources: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    code = re.sub(r"\s+", "", "\n".join(s["code"] for s in sources))
    results = []
    for choice in facts["choices"]:
        for anchor in choice["anchors"]:
            assert re.sub(r"\s+", "", anchor) in code, (
                ident,
                choice["option_id"],
                anchor,
            )
            results.append(
                {
                    "option_id": choice["option_id"],
                    "semantic_statement": anchor,
                    "passed": True,
                }
            )
    for anchor in facts.get("source_assertions", []):
        assert re.sub(r"\s+", "", anchor) in code, (ident, anchor)
        results.append(
            {"option_id": "event_rules", "semantic_statement": anchor, "passed": True}
        )
    return results


def eligibility_checks(ident: str, item: dict[str, Any]) -> list[dict[str, Any]]:
    predicate = item["predicate"]
    guards = {
        "always_allowed": ("fn always_allowed(_state: &RunState) -> bool { true }",),
        "never_allowed": ("fn never_allowed(_state: &RunState) -> bool { false }",),
        "amalgamator_allowed": ("strikes >= 2 && defends >= 2",),
        "crystal_sphere_allowed": ("state.act_index > 1 && state.gold >= 100",),
        "allowed_act_2_only": ("state.act_index == 2",),
        "endless_conveyor_allowed": ("state.gold >= 120",),
        "any_enchantable_deck_card": (
            "c.enchantments.is_empty()",
            "c.base_cost() >= 0",
            "!c.is_quest()",
        ),
        "grave_of_the_forgotten_allowed": (
            "souls_power_can_enchant(c, state.game_version)",
        ),
        "luminous_choir_allowed": ("state.gold >= 149",),
        "morphic_grove_allowed": ("state.gold >= 100 && state.master_deck.len() >= 2",),
        "allowed_act_2_plus": ("state.act_index > 1",),
        "ranwid_the_elder_allowed": (
            "state.act_index > 1",
            "state.gold >= 100",
            "!state.potions.is_empty()",
            "relic_is_tradable_in(state, id)",
        ),
        "relic_trader_allowed": (
            "state.act_index > 1",
            ".count() >= 5",
            "relic_is_tradable_in(state, id)",
        ),
        "round_tea_party_allowed": ("state.current_hp >= 12",),
        "slippery_bridge_allowed": (
            "event_pick_total_floor(state) > 6",
            "!state.master_deck.is_empty()",
        ),
        "stone_of_all_time_allowed": (
            "state.act_index == 2 && !state.potions.is_empty()",
        ),
        "future_of_potions_allowed": ("state.potions.len() >= 2",),
        "trash_heap_allowed": ("state.current_hp > 5",),
        "whispering_is_allowed": ("state.gold >= WHISPERING_MIN_GOLD",),
        "zen_weaver_allowed": ("state.gold >= ZEN_WEAVER_MIN_GOLD",),
    }
    if predicate not in guards:
        raise ValueError((ident, "尚未复核的出现谓词", predicate))
    for path in (item["path"], CONTENT + "events/mod.rs"):
        if re.search(rf"fn {predicate}\b", production_rust((ROOT / path).read_text())):
            ref = function_source(path, predicate)
            break
    else:
        raise ValueError((ident, predicate))
    code = re.sub(r"\s+", "", ref["code"])
    checks = []
    for anchor in guards[predicate]:
        assert re.sub(r"\s+", "", anchor) in code, (ident, anchor)
        checks.append(
            {"option_id": "eligibility", "semantic_statement": anchor, "passed": True}
        )
    return checks


def _rich_fixture(ident: str, act: int) -> Any:
    env = fixture(120, act=act, gold=500)
    rm: Any = env.rm
    deck = (
        ["STRIKE_IRONCLAD"] * 4
        + ["DEFEND_IRONCLAD"] * 4
        + ["BURNING_PACT", "INFLAME", "ANGER"]
    )
    if ident == "WAR_HISTORIAN_REPY":
        deck += ["LANTERN_KEY", "LANTERN_KEY"]
    rm.debug_set_master_deck(deck)
    if ident in {"THE_FUTURE_OF_POTIONS", "STONE_OF_ALL_TIME", "RANWID_THE_ELDER"}:
        rm.debug_set_potion_state(["FIRE_POTION", "BLOCK_POTION"])
    if ident in {"RELIC_TRADER", "RANWID_THE_ELDER"}:
        for relic in (
            "VAJRA",
            "ANCHOR",
            "BAG_OF_PREPARATION",
            "RED_SKULL",
            "LETTER_OPENER",
        ):
            rm.force_add_relic(relic)
    rm.set_player(hp=40, max_hp=80, gold=500)
    return env


def _check_outcome(
    ident: str, option: str, before: dict[str, Any], after: dict[str, Any]
) -> list[dict[str, Any]]:
    """只核对列出的可独立断言事实；其余分支不计 engine_checks。"""
    checks: list[tuple[str, Any, Any]] = []

    def delta(field: str) -> int:
        return after[field] - before[field]

    def add(field: str, expected: Any, actual: Any) -> None:
        checks.append((field, expected, actual))

    old_size, size = len(before["deck"]), len(after["deck"])
    upgraded = sum(c[1] for c in after["deck"]) - sum(c[1] for c in before["deck"])
    if ident == "AROMA_OF_CHAOS":
        add("牌组张数", old_size, size)
        if option == "maintain_control":
            add("升级张数", 1, upgraded)
        else:
            add("牌组发生变化", True, after["deck"] != before["deck"])
    if ident == "AMALGAMATOR":
        add("牌组张数", old_size - 1, size)
    if ident == "DOORS_OF_LIGHT_AND_DARK":
        add(
            "升级张数" if option == "light" else "牌组张数",
            2 if option == "light" else old_size - 1,
            upgraded if option == "light" else size,
        )
    if ident in {"FIELD_OF_MAN_SIZED_HOLES", "LUMINOUS_CHOIR"} and option in {
        "resist",
        "reach",
    }:
        add("牌组张数", old_size - 1, size)
        curse = "Normality" if ident == "FIELD_OF_MAN_SIZED_HOLES" else "SporeMind"
        add("新诅咒", True, any(c[0] == curse for c in after["deck"]))
    if ident == "MORPHIC_GROVE":
        if option == "group":
            add("金币", 0, after["gold"])
        else:
            add("生命上限变化", 5, delta("max_hp"))
            add("当前生命变化", 5, delta("hp"))
    if ident == "POTION_COURIER":
        add("药水张数", 3 if option == "grab" else 1, len(after["potions"]))
    if ident == "REFLECTIONS":
        add(
            "升级张数" if option == "touch" else "牌组张数",
            4 if option == "touch" else old_size * 2 + 1,
            upgraded if option == "touch" else size,
        )
    if ident == "STONE_OF_ALL_TIME":
        if option == "lift":
            add("药水数变化", -1, len(after["potions"]) - len(before["potions"]))
            add("生命上限变化", 10, delta("max_hp"))
        else:
            add("生命变化", -6, delta("hp"))
            add("活力附魔", True, any(e == ("VIGOROUS", 8) for e in after["enchants"]))
    if ident == "SELF_HELP_BOOK":
        expected = {
            "read_back": "SHARP",
            "read_passage": "NIMBLE",
            "read_entire": "SWIFT",
        }.get(option)
        if expected:
            add("附魔", True, any(e == (expected, 2) for e in after["enchants"]))
    if ident == "ZEN_WEAVER":
        expected = {
            "breathing": (-50, 2),
            "emotional": (-125, -1),
            "acupuncture": (-250, -2),
        }[option]
        add("金币变化", expected[0], delta("gold"))
        add("牌组张数变化", expected[1], size - old_size)
    if ident == "WHISPERING_HOLLOW":
        if option == "hug":
            add("生命变化", -9, delta("hp"))
        else:
            add("药水数量", 2, len(after["potions"]))
    if ident == "THE_FUTURE_OF_POTIONS":
        add("药水变化", -1, len(after["potions"]) - len(before["potions"]))
        add("新增牌已升级", 1, upgraded)
    if ident == "SYMBIOTE":
        if option == "approach":
            add("腐化附魔", True, any(e == ("CORRUPTED", 1) for e in after["enchants"]))
        else:
            add("变化后张数", old_size, size)
    if ident == "TABLET_OF_TRUTH" and option == "smash":
        add("回复生命", 20, delta("hp"))
    if ident == "TRASH_HEAP":
        if option == "grab":
            add("金币变化", 100, delta("gold"))
            add("牌组张数", old_size + 1, size)
        else:
            add("生命变化", -8, delta("hp"))
    if ident == "THE_LANTERN_KEY" and option == "return_key":
        add("金币变化", 100, delta("gold"))
    if ident == "TINKER_TIME":
        add("牌组张数", old_size + 1, size)
    if ident == "ROUND_TEA_PARTY" and option == "enjoy_tea":
        add("生命", after["max_hp"], after["hp"])
    return [
        {
            "fact": field,
            "expected": expected,
            "actual": actual,
            "passed": actual == expected,
        }
        for field, expected, actual in checks
    ]


def probe_branches(ident: str, act: int) -> list[dict[str, Any]]:
    env = _rich_fixture(ident, act)
    rm: Any = env.rm
    rm.debug_enter_event(ident)
    options = rm.event_options() or []
    legal = {a["idx"] for a in rm.available_actions() if a["action"] == "event_choice"}
    records = []
    for index, (option, _) in enumerate(options):
        if index not in legal:
            continue
        clone = env.clone()
        manager: Any = clone.rm
        before = snapshot(manager)
        actions = [{"action": "event_choice", "idx": index}]
        clone.step(actions[0])
        suffixes = {
            "DOLL_ROOM": None,
            "ROUND_TEA_PARTY": "continue_fight",
            "THE_LANTERN_KEY": "fight",
            "ENDLESS_CONVEYOR": "leave",
            "SLIPPERY_BRIDGE": "overcome",
            "TABLET_OF_TRUTH": "give_up",
            "WAR_HISTORIAN_REPY": None,
            "TINKER_TIME": None,
            "DENSE_VEGETATION": "fight",
        }
        for _ in range(4):
            settle(clone)
            if manager.phase() != "event" or ident not in suffixes:
                break
            next_options = manager.event_options() or []
            if not next_options:
                break
            wanted = suffixes[ident]
            idx = next(
                (
                    i
                    for i, item in enumerate(next_options)
                    if wanted is None or item[0] == wanted
                ),
                None,
            )
            if idx is None:
                break
            action = {"action": "event_choice", "idx": idx}
            actions.append(action)
            clone.step(action)
        settle(clone)
        after = snapshot(manager)
        checks = (
            _check_outcome(ident, option, before, after)
            if after["phase"] not in {"combat", "event", "game_over"}
            else []
        )
        records.append(
            {
                "kind": "engine_branch_probe",
                "game_version": VERSION,
                "seed": 120,
                "option_id": option,
                "fixture": {
                    "character": "Ironclad",
                    "act": act,
                    "hp": 40,
                    "max_hp": 80,
                    "gold": 500,
                    "deck": before["deck"],
                    "potions": before["potions"],
                    "relics": before["relics"],
                },
                "before": before,
                "after": after,
                "actions": actions,
                "checks": checks,
                "terminal": after["phase"] not in {"combat", "event", "game_over"},
            }
        )
    return records


def pending_reason(ident: str) -> tuple[str, str]:
    if ident == "THE_ARCHITECT":
        return (
            "生产实现仅结束会面",
            "前进处理函数仅结束事件，尚未实现建筑师的后续奖励；只保留现有生产事实，不构造奖励计算题。",
        )
    if ident in {"BATTLEWORN_DUMMY", "DENSE_VEGETATION", "THE_LANTERN_KEY"}:
        return (
            "事件战斗尚未核对",
            "已检查入场和可用分支，尚未执行战斗胜利及奖励恢复链；不生成战斗结果计算题。",
        )
    if ident == "CRYSTAL_SPHERE":
        return (
            "小游戏操作接口受限",
            "占卜涉及网格、工具和翻开物品；当前事件调试入口自动代走小游戏，尚未逐格核对物品及奖励。",
        )
    if ident in {
        "NEOW",
        "DARV",
        "NONUPEIPE",
        "OROBAS",
        "PAEL",
        "TANX",
        "TEZCATARA",
        "VAKUU",
    }:
        return (
            "先古候选及获取联动未穷尽",
            "只检查展示分支或生产授予规则，未枚举正常先古候选生成及每件遗物的获取联动。",
        )
    if ident in {"ENDLESS_CONVEYOR", "SLIPPERY_BRIDGE", "TABLET_OF_TRUTH"}:
        return (
            "多轮状态未穷尽",
            "执行了首轮及退出路径，尚未遍历所有轮数、菜品或随机目标与边界条件。",
        )
    if ident == "TINKER_TIME":
        return (
            "构造牌变体未穷尽",
            "执行了一条牌型和附加效果路径，未核对全部疯狂科学实例字段及其打出结果。",
        )
    if ident in {
        "RELIC_TRADER",
        "RANWID_THE_ELDER",
        "LUMINOUS_CHOIR",
        "THIS_OR_THAT",
        "ROUND_TEA_PARTY",
        "TRASH_HEAP",
    }:
        return (
            "随机奖励与获取联动未穷尽",
            "执行记录只覆盖所列夹具中的分支和检查项，尚未遍历随机奖励、可交易对象与获取联动。",
        )
    return (
        "目标和前提边界未穷尽",
        "已逐事实核对生产规则；执行检查只覆盖记录中的目标和前提，尚未穷尽卡牌资格、随机结果及资源边界。",
    )


def build_source_entity(
    ident: str, catalog: dict[str, dict[str, Any]], *, run_probes: bool = True
) -> dict[str, Any]:
    facts = as_records()[ident]
    name = Descriptions().name("events", ident)
    sources = [] if facts.get("normal_ancient_pool") else entity_sources(ident, catalog)
    for path, function in facts.get("extra_sources", []):
        sources.append(function_source(CORE + path, function))
    if facts.get("normal_ancient_pool"):
        sources.append(
            function_source(CORE + "runstate.rs", "compute_ancient_conditions")
        )
    if ident == "OROBAS":
        sources.append(function_source(CORE + "runstate.rs", "orobas_pool3"))
    if ident == "NEOW":
        sources.append(function_source(CORE + "run_manager.rs", "with_neow_start"))
        sources.append(function_source(CORE + "neow_offers.rs", "roll_neow_offers_for"))
    if ident == "GRAVE_OF_THE_FORGOTTEN":
        sources.append(
            function_source(CONTENT + "events/mod.rs", "souls_power_can_enchant")
        )
    if ident == "CRYSTAL_SPHERE":
        path = CONTENT + "events/crystal_sphere.rs"
        raw = (ROOT / path).read_text()
        end = raw.find("#[cfg(test)]")
        from datagen.knowledge.batch2.event_support import source_record

        sources.append(source_record(path, 0, end if end >= 0 else len(raw)))
    checks = source_checks(ident, facts, sources)
    if not facts.get("normal_ancient_pool"):
        checks.extend(eligibility_checks(ident, catalog[ident]))
    locations = locations_for(ident, catalog[ident]["python_name"], facts["condition"])
    location = "出现：" + "、".join(locations) + "。"
    choices = [{**c, "effect": clean_prose(c["effect"])} for c in facts["choices"]]
    qa = []
    overview = " ".join(
        [
            clean_prose(facts["condition"]),
            *(c["label"] + "：" + c["effect"] for c in choices),
            clean_prose(facts["random_rule"]),
        ]
    )
    for question in (f"{name}有哪些选择？", f"介绍一下{name}的选择和结果。"):
        qa.append(
            {
                "question": question,
                "answer": overview.strip(),
                "support_level": "source",
            }
        )
    appearance = location
    if clean_prose(facts["condition"]).rstrip("。") not in location:
        appearance += clean_prose(facts["condition"])
    for question in (f"在哪里会遇到{name}？", f"{name}的出现条件是什么？"):
        qa.append(
            {"question": question, "answer": appearance, "support_level": "source"}
        )
    for c in choices:
        for question in (
            f"{name}中“{c['label']}”有什么效果？",
            f"在{name}选择“{c['label']}”会发生什么？",
        ):
            qa.append(
                {
                    "question": question,
                    "answer": c["effect"],
                    "fact_group": c["option_id"],
                    "support_level": "source",
                }
            )
    if facts["random_rule"]:
        for question in (
            f"{name}有哪些随机结果或多步规则？",
            f"{name}的选择按什么顺序结算？",
        ):
            qa.append(
                {
                    "question": question,
                    "answer": clean_prose(facts["random_rule"]),
                    "support_level": "source",
                }
            )
    act = (
        3
        if any(p.startswith("第三幕") for p in locations)
        and not any(p.startswith(("第一幕", "第二幕")) for p in locations)
        else 2
        if any(p.startswith("第二幕") for p in locations)
        else 1
    )
    error = ""
    try:
        probes = probe_branches(ident, act) if run_probes else []
    except (ValueError, RuntimeError, AssertionError) as exc:
        probes = []
        error = str(exc)
    engine_count = sum(len(r["checks"]) for r in probes)
    engine_passed = sum(c["passed"] for r in probes for c in r["checks"])
    failures = [
        {"option_id": r["option_id"], **c}
        for r in probes
        for c in r["checks"]
        if not c["passed"]
    ]
    if failures:
        error = repr(failures)
    category, reason = pending_reason(ident)
    if error:
        category, reason = "引擎执行或断言失败", error
    return {
        "category": "events",
        "entity_id": ident,
        "name": name,
        "document": render_document(
            name, location, facts["condition"], choices, facts["random_rule"], sources
        ),
        "qa": qa,
        "exams": [],
        "evidence": sources
        + [{"kind": "source_fact_checks", "checks": checks}]
        + probes,
        "audit": {
            "support_level": "source_and_partial_engine" if engine_count else "source",
            "check_summary": {
                "engine_checks": engine_count,
                "engine_passed": engine_passed,
                "source_checks": len(checks),
                "source_passed": len(checks),
            },
            "source_option_count": len(choices),
            "executed_first_page_branches": [r["option_id"] for r in probes],
            "engine_checked_branches": [r["option_id"] for r in probes if r["checks"]],
            "fixture_seeds": [120] if probes else [],
            "source_units": len(sources),
            "game_version": VERSION,
            "calculation_qa_count": 0,
            "unverified_scope": reason,
            "pending_category": category,
            "probe_error": error,
            "verification_unit": "源码分母为逐事实语义语句；执行分母为记录中独立结果断言，首屏冒烟不计为规则通过",
        },
    }
