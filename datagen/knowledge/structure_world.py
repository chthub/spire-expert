"""v0.111.0 世界结构：生产池清单、位置反向索引与 CPU 原生建局核对。

不保存种子未来队列；generated_rooms 只在内存用于断言。debug 放置只选择
原生地图已有房间的父节点，随后 move 真正进入房间，既不配置池也不恢复状态。
"""

from __future__ import annotations

import ast
import itertools
import json
import re
from collections import Counter, defaultdict
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

import sts2_rs as _sts2_rs

from datagen.knowledge.constraints import EXCLUDED_EVENT_IDS, GAME_VERSION
from sim.env import EXCLUDED_EVENT_IDS as SIM_EXCLUDED_EVENT_IDS
from sim.env import SpireEnv

# 扩展模块的随附类型存根未列出这些已核对的运行时入口。
engine: Any = _sts2_rs
ROOT = Path(__file__).resolve().parents[2]
CORE = "third_party/spire-mentor/sts2-rs/crates/sts2-core/src/"
CONTENT = "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/"
GEN = CORE + "run_room_gen.rs"
MAPS = (
    ("overgrowth", "Overgrowth", 1, "ACT1", "ACT1_OWN_EVENTS", "act1_overgrowth.rs"),
    (
        "underdocks",
        "Underdocks",
        1,
        "ACT1_UNDERDOCKS",
        "ACT1_UNDERDOCKS_OWN_EVENTS",
        "act1_underdocks.rs",
    ),
    ("hive", "Hive", 2, "ACT2", "ACT2_OWN_EVENTS", "act2_hive.rs"),
    ("glory", "Glory", 3, "ACT3", "ACT3_OWN_EVENTS", "act3_glory.rs"),
)
TARGETS = (
    "ShrinkerBeetle",
    "Nibbit",
    "FuzzyWurmCrawler",
    "LagavulinMatriarch",
    "Aeonglass",
    "SludgeSpinner",
    "TwigSlimeM",
    "FrogKnight",
    "CubexConstruct",
    "Entomancer",
)
LABELS = {
    "weak": "弱小普通战斗",
    "strong": "强大普通战斗",
    "elite": "精英战斗",
    "boss": "首领战斗",
    "event": "事件战斗",
}
SEEDS = (*range(8), 13)


def snake(value: str) -> str:
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", value)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value).upper()


def name(value: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", value)


@cache
def production(path: str) -> str:
    """去测试和注释，保留换行与字符位置以生成生产源码引用。"""
    raw = (ROOT / path).read_text()
    # 各文件尾部测试模块整体丢弃；lib.rs 中间还存在单独的测试辅助函数。
    module = re.search(r"#\[cfg\(test\)\](?:\s*#\[[^\n]*\])*\s*mod\b", raw)
    if module:
        raw = raw[: module.start()]
    code = re.sub(
        r"//[^\n]*|/\*[\s\S]*?\*/", lambda m: re.sub(r"[^\n]", " ", m[0]), raw
    )
    cursor = 0
    while match := re.search(
        r"#\[cfg\(test\)\]\s*(?:pub(?:\([^)]*\))?\s+)?fn\b", code[cursor:]
    ):
        start = cursor + match.start()
        opening = code.index("{", cursor + match.end())
        end, depth = opening + 1, 1
        while depth and end < len(code):
            depth += (code[end] == "{") - (code[end] == "}")
            end += 1
        assert depth == 0, path
        code = code[:start] + re.sub(r"[^\n]", " ", code[start:end]) + code[end:]
        cursor = end
    return code


def source(path: str, start: int, end: int) -> dict[str, Any]:
    code = production(path)
    return {
        "path": path,
        "start_line": code.count("\n", 0, start) + 1,
        "end_line": code.count("\n", 0, end) + 1,
    }


def block(path: str, pattern: str) -> tuple[str, dict[str, Any]]:
    code = production(path)
    match = re.search(pattern, code)
    if not match:
        raise ValueError((path, pattern))
    opening = code.find("{", match.start())
    depth = 0
    for end in range(opening, len(code)):
        if code[end] == "{":
            depth += 1
        elif code[end] == "}":
            depth -= 1
            if depth == 0:
                return code[match.start() : end + 1], source(path, match.start(), end)
    raise ValueError(pattern)


def const(name_: str) -> tuple[str, dict[str, Any]]:
    code = production(GEN)
    match = re.search(rf"const {name_}: [\s\S]*?= &[\[]([\s\S]*?)\];", code)
    if not match:
        raise ValueError(name_)
    return match[1], source(GEN, match.start(), match.end())


def strings(name_: str) -> list[str]:
    return re.findall(r'"([A-Za-z0-9_]+)"', const(name_)[0])


@lru_cache(maxsize=1)
def event_specs() -> dict[str, dict[str, Any]]:
    specs = {}
    for path in sorted((ROOT / CONTENT / "events").glob("*.rs")):
        relative = str(path.relative_to(ROOT))
        code = production(relative)
        for match in re.finditer(
            r"pub (?:static|const) \w+: EventSpec = EventSpec \{([\s\S]*?)\n\};", code
        ):
            item = match[1]
            python = re.search(r'python_name: "(\w+)"', item)
            allowed = re.search(r"is_allowed: (\w+)", item)
            if python and allowed:
                refs = [source(relative, match.start(), match.end())]
                for candidate in sorted((ROOT / CONTENT / "events").glob("*.rs")):
                    candidate_path = str(candidate.relative_to(ROOT))
                    if re.search(
                        rf"(?:pub )?fn {allowed[1]}\(", production(candidate_path)
                    ):
                        refs.append(
                            block(candidate_path, rf"(?:pub )?fn {allowed[1]}\(")[1]
                        )
                        break
                specs[python[1]] = {"predicate": allowed[1], "sources": refs}
    return specs


def eligible_acts(event: str) -> list[int]:
    predicate = event_specs()[event]["predicate"]
    if predicate == "never_allowed":
        return []
    if predicate in {"allowed_act_1_or_2", "tea_master_is_allowed"}:
        return [1, 2]
    if predicate in {"allowed_act_2_only", "stone_of_all_time_allowed"}:
        return [2]
    if predicate == "the_legends_is_allowed":
        return [1]
    if predicate in {
        "allowed_act_2_plus",
        "crystal_sphere_allowed",
        "ranwid_the_elder_allowed",
        "relic_trader_allowed",
        "fake_merchant_allowed",
    }:
        return [2, 3]
    return [1, 2, 3]


def scenario_roster(encounter: str, seed: int) -> tuple[str, ...]:
    state = engine.build_scenario_state(
        seed=seed,
        character="Ironclad",
        deck=["STRIKE_IRONCLAD"] * 5,
        hp=80,
        max_hp=80,
        relics=[],
        encounter=encounter,
        game_version=GAME_VERSION,
        run_seed=seed,
        encounter_floor=2,
    )
    # 只读取敌人，不序列化、保存抽牌或 RNG 状态。
    return tuple(enemy["kind"] for enemy in engine.state_to_dict(state)["encounter"])


def expected_rosters(encounter: str, canonical: list[str]) -> set[tuple[str, ...]]:
    """只枚举生产 randomizer 的物种编组；不将 AI 起手排列算成另一种遭遇。"""
    small = ["LeafSlimeS", "TwigSlimeS"]
    medium = ["LeafSlimeM", "TwigSlimeM"]
    if encounter == "SLIMES_WEAK":
        return {(a, m, b) for a, b in itertools.permutations(small) for m in medium}
    if encounter == "SLIMES_NORMAL":
        return {
            ("TwigSlimeM", "LeafSlimeM", a, b) for a, b in itertools.permutations(small)
        }
    if encounter == "FLYCONID_NORMAL":
        return {(m, "Flyconid") for m in medium}
    if encounter == "RUBY_RAIDERS_NORMAL":
        return set(
            itertools.permutations(
                [
                    "AxeRubyRaider",
                    "AssassinRubyRaider",
                    "BruteRubyRaider",
                    "CrossbowRubyRaider",
                    "TrackerRubyRaider",
                ],
                3,
            )
        )
    if encounter == "SLITHERING_STRANGLER_NORMAL":
        return {(m, "SlitheringStrangler") for m in ["SnappingJaxfruit", *medium]} | {
            (a, b, "SlitheringStrangler") for a, b in itertools.product(small, repeat=2)
        }
    if encounter == "BOWLBUGS_WEAK":
        return {("BowlbugRock", x) for x in ["BowlbugEgg", "BowlbugNectar"]}
    if encounter == "BOWLBUGS_NORMAL":
        return {
            ("BowlbugRock", a, b)
            for a, b in itertools.permutations(
                ["BowlbugEgg", "BowlbugSilk", "BowlbugNectar"], 2
            )
        }
    return {tuple(canonical)}


def encounter_inventory(filename: str) -> dict[str, dict[str, Any]]:
    path = CONTENT + "encounters/" + filename
    code = production(path)
    catalog = {item["id"]: item for item in engine.list_encounters()}
    entries = {}
    for match in re.finditer(r"EncounterDef \{", code):
        id_match = re.search(r'id: "(\w+)"', code[match.end() :])
        assert id_match is not None
        identifier = id_match[1]
        body, ref = block(path, rf'EncounterDef \{{\s*id: "{identifier}"')
        randomizer = re.search(r"randomize: Some\((\w+)\)", body)
        refs = [ref]
        if randomizer:
            refs.append(block(path, rf"pub fn {randomizer[1]}\(")[1])
        canonical = catalog[identifier]["monsters"]
        variants = expected_rosters(identifier, canonical)
        # 随机物种编组逐一覆盖；固定物种也经正常版本化工厂核对。
        seen = {
            scenario_roster(identifier, seed)
            for seed in range(512 if len(variants) > 10 else 64 if randomizer else 1)
        }
        assert seen == variants, (identifier, seen ^ variants)
        entries[identifier] = {
            "id": identifier,
            "name": catalog[identifier]["display"],
            "rosters": [list(v) for v in sorted(variants)],
            "sources": refs,
            "engine_checks": {
                "factory": "build_scenario_state",
                "game_version": GAME_VERSION,
                "roster_variants": len(seen),
            },
        }
    return entries


def target_summon_audit() -> dict[str, Any]:
    """只审计生产怪物召唤点；泛型/debug 召唤接口不算正常来源。"""
    sites = []
    for path in sorted((ROOT / CONTENT / "monsters").glob("*.rs")):
        if "test" in path.stem:
            continue
        relative = str(path.relative_to(ROOT))
        code = production(relative)
        for call in re.finditer(r"\.(?:spawn_enemy\w*|summon_monster\w*)\(", code):
            # 定位包含调用的最近函数，作为生产路径证据。
            functions = list(re.finditer(r"(?:pub )?fn \w+\(", code[: call.start()]))
            assert functions
            function = functions[-1]
            pattern = re.escape(function[0])
            body, ref = block(relative, pattern)
            kinds = set(re.findall(r"MonsterKind::(\w+)", body))
            if "fabricator_spawn_bot" in function[0]:
                kinds = {"Zapbot", "Stabbot", "Guardbot", "Noisebot"}
            assert kinds and not kinds.intersection(TARGETS), (
                relative,
                function[0],
                kinds,
            )
            sites.append(
                {
                    "function": function[0]
                    .removeprefix("pub ")
                    .removeprefix("fn ")
                    .removesuffix("("),
                    "possible_species": sorted(kinds),
                    "sources": [ref],
                }
            )
    assert len(sites) == 12
    return {
        "scope": "生产怪物行动与死亡效果；排除测试、enum 引用和任意物种 debug 接口。Fabricator 的动态参数来自四种机器人池。",
        "initial_roster_index": True,
        "target_summoned_locations": {enemy: [] for enemy in TARGETS},
        "production_spawn_calls": sites,
        "dynamic_pool_sources": [
            source(
                CONTENT + "monsters/act3_glory.rs",
                production(CONTENT + "monsters/act3_glory.rs").index(
                    "const FABRICATOR_AGGRO"
                ),
                production(CONTENT + "monsters/act3_glory.rs").index(
                    "const FABRICATOR_DEFENSE"
                )
                + len(
                    "const FABRICATOR_DEFENSE: [sts2_core::MonsterKind; 2] = [\n    sts2_core::MonsterKind::Guardbot,\n    sts2_core::MonsterKind::Noisebot,\n];"
                ),
            )
        ],
    }


def combat_origin_graph() -> dict[str, Any]:
    """经实际 effect/注册链确认的 v111 来源边，不从 enum 引用推边。"""
    definitions = [
        (
            "Fogmog",
            "EyeWithTeeth",
            "summon",
            "act1_overgrowth.rs",
            "fogmog_illusion_effect",
            "create_fogmog_ai",
        ),
        (
            "PhrogParasite",
            "Wriggler",
            "death_spawn",
            "act1_overgrowth.rs",
            "infested_after_death_spawn",
            None,
        ),
        (
            "GremlinMerc",
            "FatGremlin",
            "death_spawn",
            "act1_underdocks.rs",
            "surprise_after_death_spawn_v0111",
            None,
        ),
        (
            "GremlinMerc",
            "SneakyGremlin",
            "death_spawn",
            "act1_underdocks.rs",
            "surprise_after_death_spawn_v0111",
            None,
        ),
        (
            "LivingFog",
            "GasBomb",
            "summon",
            "act1_underdocks.rs",
            "living_fog_bloat_effect",
            "create_living_fog_ai",
        ),
        (
            "TwoTailedRat",
            "TwoTailedRat",
            "summon",
            "act1_underdocks.rs",
            "two_tailed_rat_call_for_backup_effect",
            "build_two_tailed_rat_ai",
        ),
        (
            "TheObscura",
            "Parafright",
            "summon",
            "act2_hive.rs",
            "the_obscura_illusion_effect",
            "create_the_obscura_ai",
        ),
        (
            "Ovicopter",
            "ToughEgg",
            "summon",
            "act2_hive.rs",
            "ovicopter_lay_eggs_effect",
            "create_ovicopter_ai",
        ),
        (
            "Axebot",
            "Axebot",
            "death_respawn",
            "act3_glory.rs",
            "axebot_stock_after_death",
            None,
        ),
        *[
            (
                "Fabricator",
                child,
                "summon",
                "act3_glory.rs",
                "fabricator_spawn_bot",
                "create_fabricator_ai",
            )
            for child in ("Zapbot", "Stabbot", "Guardbot", "Noisebot")
        ],
        (
            "ToughEgg",
            "ToughEgg",
            "hatch_same_species",
            "act2_hive.rs",
            "tough_egg_hatch_effect",
            "build_tough_egg_ai",
        ),
        (
            "TestSubject",
            "TestSubject",
            "revive_same_species",
            "act3_glory.rs",
            "adaptable_after_death",
            None,
        ),
        *[
            (
                segment,
                segment,
                "revive_same_species",
                "act2_hive.rs",
                "decimillipede_reattach_effect",
                None,
            )
            for segment in (
                "DecimillipedeSegmentFront",
                "DecimillipedeSegmentMiddle",
                "DecimillipedeSegmentBack",
            )
        ],
    ]
    edges = []
    for parent, child, mechanism, filename, effect, constructor in definitions:
        path = CONTENT + "monsters/" + filename
        body, ref = block(path, rf"(?:pub(?:\([^)]*\))? )?fn {effect}\(")
        refs = [ref]
        if constructor:
            constructor_body, constructor_ref = block(
                path, rf"(?:pub(?:\([^)]*\))? )?fn {constructor}\("
            )
            # Fabricator 经两个 effect 包装函数调用动态池。
            if parent == "Fabricator":
                for wrapper in (
                    "fabricator_fabricate_effect",
                    "fabricator_fabricating_strike_effect",
                ):
                    wrapper_body, wrapper_ref = block(path, rf"fn {wrapper}\(")
                    assert effect in wrapper_body and wrapper in constructor_body
                    refs.append(wrapper_ref)
                refs.extend(target_summon_audit()["dynamic_pool_sources"])
                assert (
                    child
                    in production(path)[
                        production(path).index("const FABRICATOR_AGGRO") : production(
                            path
                        ).index("fn fabricator_bot_code")
                    ]
                )
            else:
                assert effect in constructor_body
            refs.append(constructor_ref)
        if mechanism in {
            "death_spawn",
            "death_respawn",
            "revive_same_species",
        } and parent not in {
            "DecimillipedeSegmentFront",
            "DecimillipedeSegmentMiddle",
            "DecimillipedeSegmentBack",
        }:
            dispatch = CONTENT + "cards/dispatch.rs"
            registration = production(dispatch)
            position = registration.index(
                "crate::monsters::"
                + filename.removesuffix(".rs")
                + "::"
                + effect.removesuffix("_v0111")
            )
            refs.append(
                source(
                    dispatch,
                    position,
                    position
                    + len(
                        "crate::monsters::"
                        + filename.removesuffix(".rs")
                        + "::"
                        + effect.removesuffix("_v0111")
                    ),
                )
            )
            # 实际怪物自带该死亡能力，不将可强行附加的能力传播给全部物种。
            buffs = CORE + "monsters.rs"
            buff_body, buff_ref = block(buffs, r"pub fn on_spawn_self_buffs\(")
            assert re.search(rf"MonsterKind::{parent}\s*=>", buff_body)
            refs.append(buff_ref)
        if (
            mechanism in {"summon", "death_spawn", "death_respawn"}
            and parent != "Fabricator"
        ):
            assert f"MonsterKind::{child}" in body
        edges.append(
            {
                "parent": parent,
                "child": child,
                "mechanism": mechanism,
                "game_version": GAME_VERSION,
                "sources": refs,
            }
        )
    # 全量扫描执行调用而非 enum：core 的泛型工厂不构成独立来源。
    scan_files = []
    for base in (CORE, CONTENT):
        for candidate in sorted((ROOT / base).rglob("*.rs")):
            if "test" in candidate.stem or "tests" in candidate.parts:
                continue
            relative = str(candidate.relative_to(ROOT))
            code = production(relative)
            calls = list(re.finditer(r"\.(?:spawn_enemy\w*|summon_monster\w*)\(", code))
            if calls:
                assert relative == CORE + "lib.rs" or relative in {
                    CONTENT + "monsters/" + row[3] for row in definitions
                }, relative
                scan_files.append(
                    {
                        "path": relative,
                        "call_lines": [
                            code.count("\n", 0, call.start()) + 1 for call in calls
                        ],
                        "generic_factory_only": relative == CORE + "lib.rs",
                    }
                )
    # 对扫描到的每个实际生成点登记归属；仅两个旧版本分支剔除。
    sites = target_summon_audit()["production_spawn_calls"]
    covered = {definition[4] for definition in definitions}
    assert all(
        site["function"] in covered or site["function"] == "surprise_after_death_spawn"
        for site in sites
    )
    return {
        "edges": edges,
        "unresolved": [],
        "excluded_non_v111_sites": [
            "surprise_after_death_spawn 内 v0.107.1 直接 spawn 分支",
            "axebot_stock_after_death 内 v0.107.1 无 HP bonus 分支",
        ],
        "same_species_notes": "ToughEgg 孵化保留 MonsterKind；TestSubject 与 Decimillipede 复活不新增物种。未发现生产分裂为其他物种的执行体。",
        "species_identity": "模拟器 MonsterKind；不凭名称合并 Wriggler 与 DenseVegetationWriggler 等不同引擎类型。",
        "scan": {
            "production_monster_spawn_calls": len(sites),
            "classified_v111_spawn_calls": len(sites) - 2,
            "non_v111_calls": 2,
            "generic_spawn_apis": "core/lib.rs 接受物种参数的公开工厂不独立构成来源；Intent::Summon 本身仅为意图标记。",
            "enum_references_are_not_edges": True,
            "files_with_spawn_calls": scan_files,
        },
    }


def propagate_combat_origins(
    maps: list[dict[str, Any]], locations: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    graph = combat_origin_graph()
    origins: dict[str, set[str]] = {
        enemy: {loc["map"] for loc in rows} for enemy, rows in locations.items()
    }
    for _ in range(len(graph["edges"]) + 1):
        changed = False
        for edge in graph["edges"]:
            previous = set(origins.get(edge["child"], set()))
            origins.setdefault(edge["child"], set()).update(
                origins.get(edge["parent"], set())
            )
            changed |= previous != origins[edge["child"]]
        if not changed:
            break
    for edge in graph["edges"]:
        edge["maps"] = sorted(origins.get(edge["parent"], set()))
    # 所有未定项先从专属候选中剔除，不以“未发现”充当专属依据。
    unresolved = {
        enemy for issue in graph["unresolved"] for enemy in issue["possible_children"]
    }
    for item in maps:
        exclusive = sorted(
            enemy
            for enemy, sources in origins.items()
            if sources == {item["id"]} and enemy not in unresolved
        )
        item["exclusive_enemies"] = [
            {
                "enemy": enemy,
                "name": name(enemy),
                "initial_member": any(
                    loc["map"] == item["id"] for loc in locations.get(enemy, [])
                ),
                "parents": sorted(
                    {
                        edge["parent"]
                        for edge in graph["edges"]
                        if edge["child"] == enemy and item["id"] in edge["maps"]
                    }
                ),
            }
            for enemy in exclusive
        ]
        original = {
            entry["enemy"] for entry in item["standard_initial_exclusive_enemies"]
        }
        item["exclusive_enemy_changes"] = {
            "added": sorted(set(exclusive) - original),
            "removed": sorted(original - set(exclusive)),
            "unresolved_removed": sorted(original & unresolved),
        }
        item["exclusive_enemy_scope"] = (
            "模拟器 v0.111.0 正常四图与允许事件战斗：初始成员及生产召唤、死亡生成、同物种复活/孵化的来源闭包；剔除未定项，按 MonsterKind 计数。"
        )
    graph["enemy_maps"] = {
        enemy: sorted(sources) for enemy, sources in sorted(origins.items())
    }
    return graph


@lru_cache(maxsize=1)
def verify_combat_origins() -> list[dict[str, Any]]:
    cases = [
        ("FOGMOG_NORMAL", "summon"),
        ("THE_OBSCURA_NORMAL", "summon"),
        ("OVICOPTER_NORMAL", "summon"),
        ("FABRICATOR_NORMAL", "summon"),
        ("LIVING_FOG_NORMAL", "summon"),
        ("PHROG_PARASITE_ELITE", "death"),
        ("GREMLIN_MERC_NORMAL", "death"),
        ("AXEBOTS_NORMAL", "death"),
    ]
    checks = []
    for encounter, kind in cases:
        for seed in range(8 if encounter == "FABRICATOR_NORMAL" else 1):
            state = engine.build_scenario_state(
                seed=seed,
                character="Ironclad",
                deck=(["BLUDGEON"] if kind == "death" else ["DEFEND_IRONCLAD"]) * 10,
                hp=999,
                max_hp=999,
                relics=[],
                encounter=encounter,
                game_version=GAME_VERSION,
            )
            trace = []
            for _ in range(24 if kind == "death" else 8):
                enemies = engine.state_to_dict(state)["encounter"]
                trace.append(
                    [
                        {
                            "kind": e["kind"],
                            "hp": e["hp"],
                            "max_hp": e["max_hp"],
                            "move_state": e["move_state"],
                        }
                        for e in enemies
                    ]
                )
                actions = state.legal_actions()
                if not actions:
                    break
                action = (
                    next(
                        (a for a in actions if a["action"] == "play"),
                        next(
                            (a for a in actions if a["action"] == "end_turn"),
                            actions[0],
                        ),
                    )
                    if kind == "death"
                    else next(a for a in actions if a["action"] == "end_turn")
                )
                state.apply_step(action)
            checks.append(
                {
                    "encounter": encounter,
                    "seed": seed,
                    "game_version": GAME_VERSION,
                    "legal_action_only": True,
                    "actual_enemy_trajectory": trace,
                }
            )
    return checks


@lru_cache(maxsize=1)
def default_event_configuration() -> dict[str, Any]:
    assert len(SIM_EXCLUDED_EVENT_IDS) == len(EXCLUDED_EVENT_IDS) == 9
    assert frozenset(SIM_EXCLUDED_EVENT_IDS) == EXCLUDED_EVENT_IDS
    wrapper_path = "sim/env.py"
    tree = ast.parse((ROOT / wrapper_path).read_text())
    declaration = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "EXCLUDED_EVENT_IDS"
            for target in node.targets
        )
    )
    environment = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SpireEnv"
    )
    reset = next(
        node
        for node in environment.body
        if isinstance(node, ast.FunctionDef) and node.name == "reset"
    )
    refs = [
        {"path": wrapper_path, "start_line": node.lineno, "end_line": node.end_lineno}
        for node in (declaration, reset)
    ]
    binding_path = "third_party/spire-mentor/sts2-rs/crates/sts2-py/src/run_manager.rs"
    binding = production(binding_path)
    start = binding.index("if let Some(events) = excluded_events {")
    refs.append(source(binding_path, start, binding.index("Ok(Self {", start)))
    return {
        "profile": "SpireEnv.reset 默认配置",
        "excluded_event_ids": sorted(EXCLUDED_EVENT_IDS),
        "exactly_default_nine": True,
        "additional_excluded_event_ids": [],
        "war_historian_excluded": False,
        "dispatch_branch": "pick_event_with_exclusions",
        "empty_exclusion_fallback_used": False,
        "sources": refs,
    }


def quest_events() -> list[dict[str, Any]]:
    dispatch = CONTENT + "events/dispatch.rs"
    legacy, legacy_ref = block(dispatch, r"pub fn pick_event\(")
    strict, strict_ref = block(dispatch, r"fn pick_event_with_exclusions\(")
    # 两条生产分支唯一的身份替换均为 LanternKey；caller pool 是池覆盖参数。
    overrides = set(re.findall(r"\bid\s*=\s*EventId::(\w+)", legacy + strict))
    assert overrides == {"WarHistorianRepy"}
    assert "WAR_HISTORIAN_REPY" not in EXCLUDED_EVENT_IDS
    return [
        {
            "id": "WAR_HISTORIAN_REPY",
            "python_name": "WarHistorianRepy",
            "name": "战史学家 付袭",
            "source_name": "War Historian Repy",
            "category": "quest_event",
            "act": 3,
            "map": "glory",
            "random_pool_candidate": False,
            "replacement_conditions": {"act": 3, "master_deck_contains": "LANTERN_KEY"},
            "mechanism": "正常选择合法事件后，灯笼钥匙任务将事件身份替换为 WarHistorianRepy；不计入随机事件数。",
            "other_pick_event_identity_overrides": [],
            "sources": [
                *event_specs()["WarHistorianRepy"]["sources"],
                *default_event_configuration()["sources"],
                block(
                    CORE + "unknown_room_odds.rs",
                    r"pub fn lantern_key_redirects_to_war_historian\(",
                )[1],
                legacy_ref,
                strict_ref,
            ],
        }
    ]


@lru_cache(maxsize=1)
def verify_quest_event() -> dict[str, Any]:
    env = SpireEnv().reset(13, mode="agent")
    assert env.excluded_events == SIM_EXCLUDED_EVENT_IDS
    assert frozenset(env.excluded_events) == EXCLUDED_EVENT_IDS
    rm = env.rm
    assert rm is not None
    # 正常版本化牌工厂建立持有任务牌的公开 debug 夹具，不导入状态。
    rm.debug_set_loadout(deck=["STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "LANTERN_KEY"])
    points = rm.act_map_for(3)
    destination = min(
        (p for p in points if p["point_type"] == "unknown"),
        key=lambda p: (p["row"], p["col"]),
    )
    parent = next(
        p for p in points if (destination["col"], destination["row"]) in p["children"]
    )
    rm.debug_place_on_map(3, parent["col"], parent["row"], [], 0, 0)
    rm.take_action({"action": "move", "col": destination["col"]})
    rm.materialize_event()
    assert rm.current_event_name() == "WarHistorianRepy"
    return {
        "seed": 13,
        "game_version": GAME_VERSION,
        "act": 3,
        "map": "glory",
        "versioned_factory_quest_card": "LANTERN_KEY",
        "actual_excluded_events": sorted(env.excluded_events),
        "uses_exactly_default_nine_exclusions": True,
        "actual_room": {
            "map_coord": [destination["col"], destination["row"]],
            "room_type": rm.current_room()["room_type"],
        },
        "actual_event": rm.current_event_name(),
        "method": "SpireEnv 正常建局；公开 debug 设置牌组和位置，原生 move 进入问号房并 materialize_event。",
    }


def event_fights() -> list[dict[str, Any]]:
    ref = block(CONTENT + "run_bridge.rs", r"pub fn build_event_combat\(")[1]
    return [
        {
            "event": "DenseVegetation",
            "name": "Dense Vegetation",
            "rosters": [["DenseVegetationWriggler"] * 4],
            "sources": [ref],
        },
        {
            "event": "TheLanternKey",
            "name": "The Lantern Key",
            "rosters": [["MysteriousKnight"]],
            "sources": [ref],
        },
        {
            "event": "BattlewornDummy",
            "name": "Battleworn Dummy",
            "rosters": [["BattleFriendV1"], ["BattleFriendV2"], ["BattleFriendV3"]],
            "sources": [ref],
        },
    ]


@lru_cache(maxsize=1)
def inventory() -> dict[str, Any]:
    maps = []
    locations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    shared: dict[str, dict[str, Any]] = {}
    for key, title, act, table, own, filename in MAPS:
        entries = encounter_inventory(filename)
        categories: dict[str, list[dict[str, Any]]] = {
            k: [] for k in ("weak", "strong", "elite", "boss")
        }
        for identifier, room, weak in re.findall(
            r'id: "(\w+)",\s*room: RoomKind::(\w+),\s*weak: (true|false)',
            const(table)[0],
        ):
            kind = (
                "weak"
                if weak == "true"
                else "strong"
                if room == "Monster"
                else room.lower()
            )
            entry = entries[identifier]
            categories[kind].append(entry)
            for enemy in sorted({x for roster in entry["rosters"] for x in roster}):
                locations[enemy].append(
                    {
                        "act": act,
                        "map": key,
                        "category": kind,
                        "encounter": identifier,
                        "name": entry["name"],
                        "rosters": [r for r in entry["rosters"] if enemy in r],
                        "sources": entry["sources"],
                    }
                )
        events = []
        for event in strings(own) + strings("SHARED_EVENTS"):
            if snake(event) in EXCLUDED_EVENT_IDS:
                continue
            spec = event_specs()[event]
            item = {
                "id": snake(event),
                "python_name": event,
                "name": name(event),
                "act_eligible": act in eligible_acts(event),
                "predicate": spec["predicate"],
                "sources": spec["sources"],
            }
            events.append(item)
            aggregate = shared.setdefault(
                event, {"name": name(event), "pool_maps": [], "eligible_maps": []}
            )
            aggregate["pool_maps"].append(key)
            if item["act_eligible"]:
                aggregate["eligible_maps"].append(key)
        fights = [
            f
            for f in event_fights()
            if any(e["python_name"] == f["event"] and e["act_eligible"] for e in events)
        ]
        for fight in fights:
            for enemy in {x for r in fight["rosters"] for x in r}:
                locations[enemy].append(
                    {
                        "act": act,
                        "map": key,
                        "category": "event",
                        "event": fight["event"],
                        "name": fight["name"],
                        "rosters": [r for r in fight["rosters"] if enemy in r],
                        "sources": fight["sources"],
                    }
                )
        data_const = {
            "overgrowth": "ACT1_OVERGROWTH_DATA",
            "underdocks": "ACT1_UNDERDOCKS_DATA",
            "hive": "ACT2_DATA",
            "glory": "ACT3_DATA",
        }[key]
        ancient_const = "ACT1_ANCIENTS" if act == 1 else f"ACT{act}_ANCIENTS"
        ancient_names = re.findall(r"AncientId::(\w+)", const(ancient_const)[0])
        maps.append(
            {
                "event_pool_kind": "random_event_pool_after_exclusions_and_allowed_acts_before_player_state_gates",
                "metadata": {
                    "configured_events_after_exclusions": events,
                    "configured_event_count_after_exclusions": len(events),
                },
                "ancient_pool": {
                    "own": ancient_names,
                    "shared_candidates": [] if act == 1 else ["Darv"],
                    "shared_distribution": "Darv 在第二、三幕间分配一次，不能视为两个独立固定池成员。",
                    "sources": [
                        const(ancient_const)[1],
                        block(GEN, r"pub fn generate_all_rooms_for\(")[1],
                    ],
                },
                "id": key,
                "name": title,
                "act": act,
                "weak_first": 3 if act == 1 else 2,
                "normal_queue_length": 16 - act,
                "events": [e for e in events if e["act_eligible"]],
                "event_battles": fights,
                "special_events": [
                    event for event in quest_events() if event["map"] == key
                ],
                "encounters": categories,
                "counts": {
                    **{k: len(v) for k, v in categories.items()},
                    "events": sum(e["act_eligible"] for e in events),
                    "act_eligible_events": sum(e["act_eligible"] for e in events),
                    "event_battles": len(fights),
                },
                "sources": [
                    const(table)[1],
                    const(own)[1],
                    const("SHARED_EVENTS")[1],
                    block(GEN, rf"const {data_const}: ActGenData")[1],
                ],
            }
        )
    for item in maps:
        standard_enemies = {
            enemy
            for entries in item["encounters"].values()
            for entry in entries
            for roster in entry["rosters"]
            for enemy in roster
        }
        item["standard_initial_exclusive_enemies"] = [
            {"enemy": enemy, "name": name(enemy)}
            for enemy in sorted(standard_enemies)
            if {location["map"] for location in locations[enemy]} == {item["id"]}
        ]
        item["exclusive_enemy_scope"] = (
            "标准遭遇初始编组专属；比较全部4张地图及其允许事件战斗的初始成员，不包含完整召唤来源比较。"
        )
    origin_graph = propagate_combat_origins(maps, locations)
    event_locations = {
        event: {
            "name": aggregate["name"],
            "maps": aggregate["eligible_maps"],
            "acts": sorted(
                {
                    next(m[2] for m in MAPS if m[0] == key)
                    for key in aggregate["eligible_maps"]
                }
            ),
        }
        for event, aggregate in sorted(shared.items())
        if aggregate["eligible_maps"]
    }
    return {
        "combat_origin_graph": origin_graph,
        "event_locations": event_locations,
        "enemy_locations_scope": "全部正常遭遇与事件战斗的初始编组索引；完整位置另见 combat_origin_graph.enemy_maps，其包含生产召唤、死亡生成与同物种形态变化的传递来源。",
        "target_summon_audit": target_summon_audit(),
        "maps": maps,
        "enemy_locations": dict(sorted(locations.items())),
        "shared_events": {
            k: {**v, "pool_maps": v["eligible_maps"]}
            for k, v in shared.items()
            if len(
                {next(m[2] for m in MAPS if m[0] == key) for key in v["eligible_maps"]}
            )
            > 1
        },
        "metadata": {
            "event_inclusion_policy": "采用用户指定且已成为 SpireEnv.reset 生产默认值的恰好九项排除，无其它禁项；AllowedActs 按模拟器生产调用链应用。",
            "default_event_configuration": default_event_configuration(),
            "event_pool_call_chain_sources": event_pool_chain_sources(),
            "configured_shared_events_after_exclusions": {
                k: v for k, v in shared.items() if len(v["pool_maps"]) > 1
            },
        },
    }


def enter(
    rm: Any, act: int, room_type: str, serial: int, *, second: bool = False
) -> dict[str, Any]:
    """实际原生房间进入；重复放置允许压测队列耗尽，无战斗求解。"""
    points = rm.act_map_for(act)
    candidates = sorted(
        (p for p in points if p["point_type"] == room_type),
        key=lambda p: (p["row"], p["col"]),
    )
    destination = candidates[-1] if second else candidates[0]
    parent = next(
        p for p in points if (destination["col"], destination["row"]) in p["children"]
    )
    rm.debug_place_on_map(act, parent["col"], parent["row"], [], serial, serial)
    rm.take_action({"action": "move", "col": destination["col"]})
    state = rm.combat_state()
    assert state is not None, (act, room_type, rm.phase())
    return {
        "act": act,
        "room_type": room_type,
        "coord": [destination["col"], destination["row"]],
        "encounter": state.encounter_id,
        "enemies": [e["kind"] for e in engine.state_to_dict(state)["encounter"]],
    }


def enter_event_fight(rm: Any, event: str, choices: list[str]) -> dict[str, Any]:
    rm.debug_enter_event(snake(event))
    for option in choices:
        options = rm.event_options()
        index = next(i for i, x in enumerate(options) if x[0] == option)
        rm.take_action({"action": "event_choice", "idx": index})
    state = rm.combat_state()
    assert state is not None
    return {
        "event": event,
        "enemies": [e["kind"] for e in engine.state_to_dict(state)["encounter"]],
    }


def validate_bags(ids: list[str], item: dict[str, Any], *, elite: bool = False) -> None:
    """核验不放回袋、补满和相邻标签排除；跨弱/强边界保留上一项。"""
    table = next(m[3] for m in MAPS if m[0] == item["id"])
    tags = {
        identifier: set(re.findall(r"\b[A-Z][A-Z_]*\b", raw))
        for identifier, raw in re.findall(
            r'id: "(\w+)"[^\n]*tags: &\[([^]]*)\]', const(table)[0]
        )
    }
    if item["id"] == "overgrowth":
        tags["SLITHERING_STRANGLER_NORMAL"] = {"JAXFRUIT", "SLIMES"}
        tags["SNAPPING_JAXFRUIT_NORMAL"] = {"MUSHROOM", "JAXFRUIT"}
    remaining: set[str] = set()
    last = None
    previous_category = None
    for index, identifier in enumerate(ids):
        category = (
            "elite" if elite else "weak" if index < item["weak_first"] else "strong"
        )
        if not remaining or category != previous_category:
            remaining = {e["id"] for e in item["encounters"][category]}
        assert identifier in remaining
        valid = {
            candidate
            for candidate in remaining
            if candidate != last and (last is None or not tags[candidate] & tags[last])
        }
        assert not valid or identifier in valid, (item["id"], last, identifier)
        remaining.remove(identifier)
        last, previous_category = identifier, category


def verify_unknown_rooms() -> list[dict[str, Any]]:
    """问号实际判房与普通计数；只保存已经进入的房间。"""
    probes = []
    for seed, ascension in itertools.product(SEEDS, (0, 10)):
        env = SpireEnv().reset(seed, ascension=ascension, mode="agent")
        rm = env.rm
        assert rm is not None
        normal = rm.generated_rooms()[0]["normal"]
        points = rm.act_map()
        destination = min(
            (p for p in points if p["point_type"] == "unknown"),
            key=lambda p: (p["row"], p["col"]),
        )
        parent = next(
            p
            for p in points
            if (destination["col"], destination["row"]) in p["children"]
        )
        trace = []
        for index in range(20):
            rm.debug_place_on_map(1, parent["col"], parent["row"], [], index, index)
            rm.take_action({"action": "move", "col": destination["col"]})
            room = rm.current_room()
            item = {
                "coord": [destination["col"], destination["row"]],
                "resolved_room_type": room["room_type"],
            }
            state = rm.combat_state()
            if state is not None:
                assert room["room_type"] == "monster"
                assert state.encounter_id == normal[0]
                item["encounter"] = state.encounter_id
                item["enemies"] = [
                    e["kind"] for e in engine.state_to_dict(state)["encounter"]
                ]
                trace.append(item)
                next_normal = enter(rm, 1, "monster", index + 1)
                assert next_normal["encounter"] == normal[1]
                probes.append(
                    {
                        "seed": seed,
                        "ascension": ascension,
                        "act1": rm.act1,
                        "actual_unknown_entries": trace,
                        "next_normal": next_normal,
                    }
                )
                break
            trace.append(item)
        else:
            raise AssertionError(("未实际遇到问号转普通战斗", seed, ascension))
    return probes


@lru_cache(maxsize=1)
def verify_engine() -> dict[str, Any]:
    maps = {m["id"]: m for m in inventory()["maps"]}
    runs = []
    for seed, ascension in itertools.product(SEEDS, (0, 10)):
        env = SpireEnv().reset(seed, ascension=ascension, mode="agent")
        rm = env.rm
        assert rm is not None
        assert env.neow_start
        assert env.excluded_events == SIM_EXCLUDED_EVENT_IDS
        assert frozenset(env.excluded_events) == EXCLUDED_EVENT_IDS
        # 未发生队列严格只在局部内存断言；产物不保留其顺序。
        queues = rm.generated_rooms()
        trace = []
        for act, key in enumerate((rm.act1, "hive", "glory"), 1):
            item = maps[key]
            queue = queues[act - 1]
            assert set(queue["events_shuffled"]) == {
                e["python_name"]
                for e in item["metadata"]["configured_events_after_exclusions"]
            }
            for kind in ("normal", "elite"):
                ids = queue[kind]
                validate_bags(ids, item, elite=kind == "elite")
                if kind == "normal":
                    assert len(ids) == item["normal_queue_length"]
                    weak = {x["id"] for x in item["encounters"]["weak"]}
                    strong = {x["id"] for x in item["encounters"]["strong"]}
                    assert all(x in weak for x in ids[: item["weak_first"]])
                    assert all(x in strong for x in ids[item["weak_first"] :])
                else:
                    assert len(ids) == 15
                    assert set(ids) == {x["id"] for x in item["encounters"]["elite"]}
            # 六次普通之间插入精英与真实事件战斗，随后跨完整队列再回绕。
            for i in range(item["normal_queue_length"] + 1):
                if i == 1:
                    elite = enter(rm, act, "elite", len(trace))
                    assert elite["encounter"] == queue["elite"][0]
                    trace.append(elite)
                    if item["event_battles"]:
                        event = item["event_battles"][0]["event"]
                        choices = {
                            "DenseVegetation": ["rest", "fight"],
                            "TheLanternKey": ["keep_key", "fight"],
                            "BattlewornDummy": ["setting_1"],
                        }[event]
                        event_trace = enter_event_fight(rm, event, choices)
                        event_trace["act"] = act
                        trace.append(event_trace)
                        # 放弃事件战斗前清理请求；debug_place 本身不清事件战斗请求。
                        # debug_enter_event 不改普通/精英计数，不手工重置计数。
                        rm.debug_enter_event("AROMA_OF_CHAOS")
                result = enter(rm, act, "monster", len(trace))
                assert (
                    result["encounter"] == queue["normal"][i % len(queue["normal"])]
                ), (seed, ascension, act, i)
                entry = next(
                    e
                    for kind in ("weak", "strong")
                    for e in item["encounters"][kind]
                    if e["id"] == result["encounter"]
                )
                assert result["enemies"] in entry["rosters"]
                trace.append(result)
            for i in range(1, 16):
                elite = enter(rm, act, "elite", len(trace))
                assert elite["encounter"] == queue["elite"][i % 15]
                trace.append(elite)
            boss = enter(rm, act, "boss", len(trace))
            assert boss["encounter"] == queue["boss"]
            trace.append(boss)
            boss_again = enter(rm, act, "boss", len(trace))
            assert boss_again["encounter"] == boss["encounter"]
            trace.append(boss_again)
            if act == 3 and ascension == 10:
                second = enter(rm, act, "boss", len(trace), second=True)
                assert second["encounter"] == queue["second_boss"] != queue["boss"]
                trace.append(second)
            after_boss = enter(rm, act, "monster", len(trace))
            assert after_boss["encounter"] == queue["normal"][1]
            trace.append(after_boss)
        runs.append(
            {
                "seed": seed,
                "ascension": ascension,
                "act1": rm.act1,
                "actual_entries": trace,
            }
        )
    return {
        "game_version": GAME_VERSION,
        "seeds": list(SEEDS),
        "ascensions": [0, 10],
        "normal_reset_neow_start": True,
        "actual_event_configuration": default_event_configuration(),
        "mode": "agent",
        "maps": sorted(maps),
        "method": "SpireEnv 正常建局；公开 debug 换幕和放置父节点；move 实际进入原生房间。事件通过 debug_enter_event 后选择选项实际开战，再 debug_enter_event 清除未结算请求。跳过战斗结算，不是完整通关。队列仅内存比对，落盘只留实际进入轨迹及集合计数。",
        "runs": runs,
        "factory_roster_checks": "全部正常遭遇使用版本化工厂；随机物种编组与生产分支枚举精确相等。",
        "queue_wrap_scope": "源码边界与重复进入原生房间探针；不作为标准地图可达战斗场数的应用题。",
        "unknown_room_probes": verify_unknown_rooms(),
        "combat_origin_checks": verify_combat_origins(),
        "special_event_checks": [verify_quest_event()],
    }


def group_text(roster: list[str]) -> str:
    return "、".join(
        f"{name(enemy)}×{count}" for enemy, count in Counter(roster).items()
    )


def encounter_text(entry: dict[str, Any]) -> str:
    # 保留所有物种组合，忽略同种编组的槽位排列，便于自然语言阅读。
    groups = sorted({group_text(sorted(r)) for r in entry["rosters"]})
    return entry["name"] + "（" + "；或".join(groups) + "）"


def record(
    identifier: str,
    category: str,
    title: str,
    text: str,
    qa: list[tuple[str, str]],
    question: str,
    correct: str,
    wrong: list[str],
    sources: list[dict[str, Any]],
    checks: Any,
) -> dict[str, Any]:
    unique = {json.dumps(s, sort_keys=True): s for s in sources}
    return {
        "id": identifier,
        "category": category,
        "title": title,
        "text": text,
        "qa": [{"question": q, "answer": a} for q, a in qa],
        "exam": [
            {
                "question": question,
                "choices": dict(zip("ABCD", [correct, *wrong], strict=True)),
                "answer": "A",
            }
        ],
        "metadata": {
            "game_version": GAME_VERSION,
            "sources": list(unique.values()),
            "engine_checks": checks,
        },
    }


def event_pool_chain_sources() -> list[dict[str, Any]]:
    """v111 池选择、正常预生成及运行时 AllowedActs 调用链。"""
    dispatch = CONTENT + "events/dispatch.rs"
    refs = [
        block(GEN, r"fn event_pools_for\(")[1],
        block(GEN, r"fn generate_act_rooms\(")[1],
        block(GEN, r"pub fn generate_all_rooms_for\(")[1],
        block(CONTENT + "run_callbacks.rs", r"pub fn initialize_run_setup\(")[1],
        block(dispatch, r"pub fn bind_pending_event_callback\(")[1],
        block(dispatch, r"pub fn pick_event\(")[1],
        block(dispatch, r"fn pick_event_with_exclusions\(")[1],
        block(dispatch, r"pub fn spec_for\(")[1],
    ]
    code = production(GEN)
    declaration = "const SHARED_ANCIENT: AncientId = AncientId::Darv;"
    start = code.index(declaration)
    refs.append(source(GEN, start, start + len(declaration)))
    refs.extend(event_specs()["WarHistorianRepy"]["sources"])
    refs.extend(default_event_configuration()["sources"])
    refs.append(
        block(
            CORE + "unknown_room_odds.rs",
            r"pub fn lantern_key_redirects_to_war_historian\(",
        )[1]
    )
    return refs


def rule_records(checks: dict[str, Any]) -> list[dict[str, Any]]:
    refs = [
        *[m["sources"][-1] for m in inventory()["maps"]],
        block(CONTENT + "run_bridge.rs", r"pub fn build_event_combat\(")[1],
        block(GEN, r"fn generate_act_rooms\(")[1],
        block(GEN, r"fn add_without_repeating_tags\(")[1],
        block(GEN, r"impl GrabBag")[1],
        block(GEN, r"pub fn generate_all_rooms_for\(")[1],
        block(CORE + "runstate.rs", r"pub fn advance_act\(")[1],
        block(CORE + "run_manager.rs", r"fn do_map_move\(")[1],
    ]
    callback = CONTENT + "run_callbacks.rs"
    code = production(callback)
    start = code.index("let gen_enc = gen_act.and_then")
    end = code.index("rs.current_encounter_idx", start)
    refs += [
        source(callback, start, end),
        source(
            callback,
            code.index("RoomType::Monster => rs.monster_combats_this_act += 1"),
            code.index("RoomType::Elite => rs.elite_combats_this_act += 1")
            + len("RoomType::Elite => rs.elite_combats_this_act += 1,"),
        ),
    ]
    manager = CORE + "run_manager.rs"
    manager_code = production(manager)
    flag = manager_code.index("run_state.has_double_boss = ascension_level >= 10;")
    refs.append(
        source(
            manager,
            flag,
            flag + len("run_state.has_double_boss = ascension_level >= 10;"),
        )
    )
    first = "第一幕的 Overgrowth 与 Underdocks 都按本幕普通战斗的进入次数取遭遇：前3场取弱小池，第4场起取强大池。第二幕 Hive、第三幕 Glory 都是前2场弱小，第3场起强大。这里数的是进入普通战斗的次数，既不按楼层也不按击败敌人数计数；战斗开始就计数。精英、首领与事件自带战斗各走自己的来源，不消耗普通遭遇。问号若实际变成普通战斗，则消耗一次普通遭遇。进阶不会改变上述弱小场数，第一幕两张地图也不会改变场数。进入下一幕时普通和精英计数各自清零，本幕从自己的弱小段开始。普通队列的预生成长度依次为15、14、13；若通过额外进入用完队列，取遭遇时按队列长度回绕，因此回绕到开头后会再次遇到弱小遭遇。"
    second = "普通遭遇在开局时按幕预生成，弱小与强大分别使用等权、不放回的抽取袋。各自袋空后装回该类全池继续抽；从弱小转强大时另建强大袋。每次优先排除与前一遭遇同名或共享标签的候选，找不到合格候选时允许无约束兜底。带筛选的抽取若袋中没有合格项，先返回空结果，不移除条目，也不进行随机抽取；随后无约束兜底才实际取走一项。筛选尝试中被拒绝的候选不从袋中移除。因而同一轮袋内同一遭遇不重复，跨轮可以再次出现；同种敌人出现在两个不同遭遇中，也不等于同一遭遇重复。精英另生成15项队列，使用相同的袋空补满与优先避免相邻重复规则；取完15项后按原队列回绕，不在进入房间时重新洗牌。首领从本幕首领池等概率预选并固定，同一个首领节点重复进入仍是同一个首领。进阶10的第三幕有第二首领，另从排除第一首领后的池中选取，因此两场首领不同。普通、精英、首领彼此不共用取遭遇次数。"
    common = {
        "seeds": checks["seeds"],
        "ascensions": checks["ascensions"],
        "actual_entry_runs": len(checks["runs"]),
        "all_normal_and_elite_queues_exhausted_and_wrapped": True,
        "boss_node_reentry_and_A10_second_boss": True,
    }
    return [
        record(
            "encounter/normal_distribution",
            "encounter_rules",
            "普通战斗强弱按本幕进入次数分段",
            first,
            [
                (
                    "第二幕第3场普通战斗属于哪类？",
                    "强大普通战斗；第二幕只有前2场属于弱小段。",
                ),
                (
                    "第一幕已进入两场普通，再进入精英，然后进入普通，属于哪类？",
                    "仍是本幕第3场普通，属于弱小段；精英不消耗普通计数。",
                ),
                (
                    "进阶10会让第一幕只剩两场弱小普通吗？",
                    "不会。两张第一幕地图仍是前3场普通弱小。",
                ),
                (
                    "第三幕开头沿用第二幕普通战斗次数吗？",
                    "进入新幕后重新计数，第三幕前2场普通仍是弱小段。",
                ),
            ],
            "第二幕先进入2场普通、1场事件自带战斗和1场精英，接着的普通属于哪类？",
            "强大普通战斗",
            ["弱小普通战斗", "必为首领战斗", "由精英战斗的敌人数决定"],
            refs,
            common,
        ),
        record(
            "encounter/draw_and_repetition",
            "encounter_rules",
            "遭遇抽取、重复与首领固定规则",
            second,
            [
                (
                    "同一幕普通战斗能再次出现同一遭遇吗？",
                    "可以。该类抽取袋用尽后会补满；完整普通队列用尽后也会回绕。",
                ),
                (
                    "精英遭遇取完后会现场重洗全部遭遇吗？",
                    "不会。精英预生成15项，进入时沿原队列取项，耗尽后回绕。",
                ),
                (
                    "进阶10第三幕两场首领会抽到同一首领吗？",
                    "不会，第二首领从排除第一首领的池中选择。",
                ),
                (
                    "避免相邻标签重复是绝对保证吗？",
                    "候选中没有合格项时会无约束抽取，因而只是优先避免。",
                ),
            ],
            "同一类遭遇袋已抽空，下一次生成该类遭遇怎样处理？",
            "补回该类完整池，继续不放回抽取",
            ["永久禁用该类战斗", "从精英池补充普通遭遇", "强制选上一场同名遭遇"],
            refs,
            common,
        ),
    ]


def build() -> dict[str, Any]:
    inv = inventory()
    checks = verify_engine()
    records = []
    for item in inv["maps"]:
        counts = item["counts"]
        parts = [
            f"第{item['act']}幕的 {item['name']}：可能出现的随机事件共有{counts['events']}项；部分事件还要求生命、金币、药水或牌组满足条件。"
        ]
        events = "、".join(e["name"] for e in item["events"])
        parts.append("下列遭遇编组列出战斗开始时的初始敌人；战斗中召唤的敌人另算。")
        parts.append(
            "先古池单列：本幕自身候选为"
            + "、".join(item["ancient_pool"]["own"])
            + ("；另可能分到跨幕共享的 Darv" if item["act"] > 1 else "")
            + "。先古不计入随机事件清单，事件内部战斗也另列。"
        )
        parts.append("完整随机事件池：" + events + "。")
        special_qa = []
        for special in item["special_events"]:
            parts.append(
                f"默认排除配置下，任务事件：{special['name']}。普通随机事件池不会抽到该事件；在第三幕，牌组持有灯笼钥匙时，正常选出的下一次事件会被任务替换为该事件。它不计入本地图的{counts['events']}个随机事件。"
            )
            special_qa.append(
                (
                    f"{special['name']} 会从 Glory 的普通随机事件池抽到吗，怎样遇到？",
                    "普通随机事件池不会抽到战史学家 付袭。第三幕牌组持有灯笼钥匙时，任务会把下一次正常选出的事件替换为战史学家 付袭；不增加随机事件池数量。",
                )
            )
        refs = (
            list(item["sources"])
            + item["ancient_pool"]["sources"]
            + event_pool_chain_sources()
        )
        for kind, entries in item["encounters"].items():
            parts.append(
                f"{LABELS[kind]}有{len(entries)}种遭遇："
                + "；".join(encounter_text(e) for e in entries)
                + "。"
            )
            refs.extend(s for e in entries for s in e["sources"])
        fights = item["event_battles"]
        parts.append(
            "事件自带战斗单列为："
            + ("；".join(encounter_text(f) for f in fights) if fights else "无")
            + "。它们不占普通、精英或首领遭遇池的数量。"
        )
        sharing = [
            v["name"]
            for v in inv["shared_events"].values()
            if item["id"] in v["eligible_maps"]
        ]
        parts.append("可跨幕共享的事件包括：" + "、".join(sharing) + "。")
        exclusive = item["exclusive_enemies"]
        parts.append(
            f"本地图专属敌人共{len(exclusive)}种（按模拟器敌人类型计数）："
            + ("、".join(enemy["name"] for enemy in exclusive) or "无")
            + "。这里同时比较全部地图及事件战斗的初始成员、召唤、死亡生成与形态变化来源。"
        )
        reverse_events = [
            "ThisOrThat",
            next(
                event["python_name"]
                for event in item["events"]
                if len(inv["event_locations"][event["python_name"]]["acts"]) == 1
            ),
        ]
        reverse_qa = []
        for event in reverse_events:
            location = inv["event_locations"][event]
            destinations = "、".join(
                f"第{other['act']}幕 {other['name']}"
                for other in inv["maps"]
                if other["id"] in location["maps"]
            )
            reverse_qa.append(
                (
                    f"{location['name']} 可能在哪些地图及幕的随机事件中出现？",
                    f"{location['name']} 可在{destinations}的随机事件中出现，仍需满足该事件自身的出现条件。",
                )
            )
        # 反向题及专属判断同时引用全部地图，避免只从当前地图推出唯一性。
        refs.extend(source_ for other in inv["maps"] for source_ in other["sources"])
        refs.extend(
            s for edge in inv["combat_origin_graph"]["edges"] for s in edge["sources"]
        )
        refs.extend(s for e in item["events"] for s in e["sources"])
        refs.extend(s for f in fights for s in f["sources"])
        refs.extend(s for event in item["special_events"] for s in event["sources"])
        records.append(
            record(
                "map/" + item["id"],
                "map_contents",
                f"第{item['act']}幕 {item['name']} 的完整内容",
                "\n".join(parts),
                [
                    (
                        f"{item['name']} 可能出现哪些随机事件，共有多少项？",
                        f"共有{counts['events']}项："
                        + events
                        + "。部分事件还有生命、金币等出现条件。",
                    ),
                    (
                        f"{item['name']} 的弱小、强大普通、精英和首领各有多少种遭遇？",
                        f"分别是{counts['weak']}、{counts['strong']}、{counts['elite']}和{counts['boss']}种。",
                    ),
                    (
                        f"{item['name']} 的事件战斗算入普通遭遇清单吗？",
                        "事件战斗按事件来源单列，不算入普通遭遇池。",
                    ),
                    *reverse_qa,
                    *special_qa,
                ],
                f"{item['name']} 的首领池有多少种遭遇？",
                str(counts["boss"]) + "种",
                ["1种", "2种", "6种"],
                refs,
                {
                    "normal_runs": len(checks["runs"]),
                    "event_pool_exact_match": True,
                    "all_rosters_factory_checked": True,
                    "exclusive_enemy_scope": item["exclusive_enemy_scope"],
                    "standard_initial_exclusive_enemy_count": len(
                        item["standard_initial_exclusive_enemies"]
                    ),
                    "exclusive_enemy_count": len(exclusive),
                    "reverse_event_qa_count": len(reverse_qa),
                },
            )
        )
    for enemy in TARGETS:
        locations = inv["enemy_locations"][enemy]
        title = name(enemy)
        sentences = []
        refs = []
        for loc in locations:
            map_name = next(m["name"] for m in inv["maps"] if m["id"] == loc["map"])
            companions = sorted(
                {name(other) for r in loc["rosters"] for other in r if other != enemy}
            )
            sentences.append(
                f"第{loc['act']}幕 {map_name} 的{LABELS[loc['category']]}：{encounter_text(loc)}。"
                + (
                    "同伴种类为" + "、".join(companions) + "。"
                    if companions
                    else "没有其他物种同伴。"
                )
            )
            refs.extend(loc["sources"])
        cats = "、".join(
            LABELS[c] for c in dict.fromkeys(loc["category"] for loc in locations)
        )
        where = "、".join(
            dict.fromkeys(
                f"第{x['act']}幕 {next(m['name'] for m in inv['maps'] if m['id'] == x['map'])}"
                for x in locations
            )
        )
        summary = f"{title} 出现在{where}，分类包括{cats}。"
        text = (
            summary
            + "\n"
            + "\n".join(sentences)
            + "\n该敌人在这些遭遇开始时已是初始成员，没有额外通过其他敌人召唤出现的位置。"
        )
        refs.extend(
            s
            for site in inv["target_summon_audit"]["production_spawn_calls"]
            for s in site["sources"]
        )
        refs.extend(inv["target_summon_audit"]["dynamic_pool_sources"])
        extra_qa = []
        if enemy == "Nibbit":
            extra_qa.append(
                (
                    "小啃兽是否只在密林的弱小普通战斗中出现？",
                    "小啃兽 Nibbit 在第一幕 Overgrowth 既有单只的弱小遭遇，也有两只同行的强大普通遭遇。",
                )
            )
        if enemy == "Aeonglass":
            extra_qa.append(
                (
                    "永世沙漏能在第三幕以外或普通战斗中出现吗？",
                    "永世沙漏 Aeonglass 只在第三幕 Glory 作为首领出现。",
                )
            )
        records.append(
            record(
                "enemy/" + snake(enemy).lower(),
                "enemy_locations",
                title + " 的出现位置",
                text,
                [
                    (f"在哪里可以遇到 {title}？", summary),
                    (
                        f"{where} 的 "
                        + "、".join(dict.fromkeys(x["name"] for x in locations))
                        + (
                            " 遭遇在包含树枝史莱姆（中）时，由哪些初始敌人组成？"
                            if enemy == "TwigSlimeM"
                            else " 遭遇由哪些初始敌人组成？"
                        ),
                        "；".join(encounter_text(x) for x in locations),
                    ),
                    *extra_qa,
                ],
                f"哪一项完整描述了 {title} 的出现位置与分类？",
                where + "；" + cats,
                ["所有幕的首领战斗", "只在第二幕事件战斗", "所有地图的精英战斗"],
                refs,
                {
                    "factory_all_encounter_rosters": True,
                    "actual_room_seeds": checks["seeds"],
                    "actual_enemy_entries": sum(
                        enemy in x["enemies"]
                        for run in checks["runs"]
                        for x in run["actual_entries"]
                    ),
                    "ascensions": checks["ascensions"],
                    "normal_maps_and_event_sources_indexed": 4,
                    "exclusive_to_one_map": len({x["map"] for x in locations}) == 1,
                },
            )
        )
    records.extend(rule_records(checks))
    evidence = [
        const("ACT1")[1],
        const("ACT3")[1],
        *[s for x in inv["enemy_locations"]["Nibbit"] for s in x["sources"]],
    ]
    differences = [
        {
            "user_statement": "永世沙漏只在第三幕作首领",
            "simulator_rule": "相符。Aeonglass 只在第三幕 Glory 的首领遭遇中，全部正常地图及事件来源均无其他位置。",
            "evidence": evidence[:2],
        },
        {
            "user_statement": "小啃兽只在第一幕密林作弱小敌人",
            "simulator_rule": "幕与地图相符，分类不完整。Nibbit 在第一幕 Overgrowth 既有单只弱小遭遇，也有两只同行的强大普通遭遇。",
            "evidence": evidence[2:],
        },
        {
            "user_statement": "第一幕前3场普通弱、之后强；第二、三幕前2场弱、之后强",
            "simulator_rule": "常规队列首轮相符。计数基于本幕普通战斗进入次数；精英、首领和事件自带战斗不占用。若用完预生成队列则回绕，不能把之后永远强大当作无限规则。",
            "evidence": records[-2]["metadata"]["sources"],
        },
    ]
    return {
        "records": records,
        "inventory": inv,
        "differences": differences,
        "verification": checks,
    }


if __name__ == "__main__":
    output = ROOT / "data/knowledge/v0/preview/structure/world.json"
    result = build()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "path": str(output.relative_to(ROOT)),
                "records": len(result["records"]),
                "maps": [
                    {"map": m["name"], **m["counts"]}
                    for m in result["inventory"]["maps"]
                ],
            },
            ensure_ascii=False,
        )
    )
