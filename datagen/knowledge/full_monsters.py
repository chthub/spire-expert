"""第一批全量敌人基础事实；只返回内存记录，不导出、不生成第二批问答。

分母是生产 MonsterKind，不是地图可达类型：115 条 DB 身份加一个 DB 漏项。
五个明确测试夹具逐条排除。HP 来自 v0.111.0 生产表达式，三个独立原生
种子只验证落区间；出生格挡及自身状态层数来自正常场景工厂的可见结果。
不恢复/修改状态，不保存抽牌序、AI 状态、随机数游标或未来行动。
"""

from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from hashlib import sha256
from typing import Any

import sts2_rs as _native

from datagen.knowledge import source
from datagen.knowledge import terminology as T
from datagen.knowledge.batch2.monster_hp import bounds
from datagen.knowledge.structure import world

Record = dict[str, Any]
ENGINE: Any = _native
VERSION = "v0.111.0"
SEEDS = (20, 21, 22)
CORE = source.CORE
CONTENT = source.CONTENT
DB_PATH = f"gamedb/{VERSION}/monsters.json"
SEGMENTS = frozenset(
    {
        "DECIMILLIPEDE_SEGMENT",
        *(f"DECIMILLIPEDE_SEGMENT_{part}" for part in ("FRONT", "MIDDLE", "BACK")),
    }
)
TEST_EXCLUSIONS = {
    "BIG_DUMMY": "明确的测试用高生命木桩；不含事件中的战斗好伙伴。",
    "ONE_HP_MONSTER": "明确的测试用固定 1 生命怪物。",
    "TEN_HP_MONSTER": "明确的测试用固定 10 生命怪物。",
    "SINGLE_ATTACK_MOVE_MONSTER": "明确的测试用单次攻击状态机夹具。",
    "MULTI_ATTACK_MOVE_MONSTER": "明确的测试用多段攻击状态机夹具。",
}
# 这些类型有生产构造器；没有位置索引不构成第一批基础知识的排除理由。
OUTSIDE_LOCATIONS = {
    "ARCHITECT": (
        "registered_inert_entity",
        "生产工厂明确构造不行动实体；四图、允许事件及召唤闭包未收录。",
    ),
    "BYRDPIP": (
        "registered_inert_entity",
        "生产工厂明确构造不行动实体；四图、允许事件及召唤闭包未收录。",
    ),
    "DECIMILLIPEDE_SEGMENT": (
        "base_template",
        "可原生构造的共用节段基类模板；正常遭遇使用前、中、后节三个不同枚举。",
    ),
    "FAKE_MERCHANT_MONSTER": (
        "registered_outside_location_scope",
        "有生产工厂及攻击实现，当前四图、允许事件及召唤闭包无来源。",
    ),
    "OSTY": (
        "pet_template",
        "奥斯提宠物的生产模板；不将独立敌侧夹具当作自然敌人遭遇。",
    ),
    "PAELS_LEGION": (
        "registered_inert_entity",
        "生产工厂明确构造不行动实体；四图、允许事件及召唤闭包未收录。",
    ),
    **{
        f"THE_ADVERSARY_MK_{part}": (
            "registered_outside_location_scope",
            "有生产工厂及攻击实现，当前四图、允许事件及召唤闭包无来源。",
        )
        for part in ("ONE", "TWO", "THREE")
    },
}
NAME_ZH = {
    "DECIMILLIPEDE_SEGMENT_FRONT": T.segment_label("FRONT"),
    "DECIMILLIPEDE_SEGMENT_MIDDLE": T.segment_label("MIDDLE"),
    "DECIMILLIPEDE_SEGMENT_BACK": T.segment_label("BACK"),
    "DENSE_VEGETATION_WRIGGLER": T.monster_name("DENSE_VEGETATION_WRIGGLER"),
}
MODULES = (
    "act1_weak",
    "act1_overgrowth",
    "act1_underdocks",
    "act2_hive",
    "act3_glory",
    "shared",
)
SCOPE_ZH = (
    "单人独立正常生成的初始生命模板、出生格挡和出生自身状态层数；"
    "不含行为树、行动数值、状态规则、召唤时覆写、复活或后续阶段。"
)
SCOPE_EN = (
    "Single-player independent native spawn: initial HP template, opening block "
    "and initial self-power amounts. Excludes behavior trees, move values, power "
    "rules, summon overrides, revivals and later phases."
)


def _snake(value: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value).upper()


@lru_cache(maxsize=1)
def _variants() -> dict[str, str]:
    code = source._symbol(CORE + "monsters.rs", "enum:MonsterKind")["code"]
    return {_snake(v): v for v in re.findall(r"^\s*(\w+),\s*$", code, re.MULTILINE)}


def _database() -> dict[str, Record]:
    # 下游只能用身份/分类；不得用 hp、moves、innate_powers、attack_pattern。
    return {
        row["id"]: {key: row[key] for key in ("id", "name", "type")}
        for row in json.loads((source.ROOT / DB_PATH).read_text())
    }


@lru_cache(maxsize=64)
def _file_sha(path: str) -> str:
    return sha256((source.ROOT / path).read_bytes()).hexdigest()


def _cite(row: Record) -> Record:
    return {
        "path": row["path"],
        "start_line": row["start_line"],
        "end_line": row["end_line"],
        "sha256": _file_sha(row["path"]),
        "game_version": VERSION,
    }


@lru_cache(maxsize=512)
def _fn(path: str, name: str) -> Record:
    return _cite(dict(source._fn(path, name)))


@lru_cache(maxsize=1)
def _factory_locations() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for module in MODULES:
        path = CONTENT + f"monsters/{module}.rs"
        for symbol in source._catalog(path):
            if symbol.startswith("fn:"):
                out.setdefault(symbol[3:], []).append(path)
    return out


@lru_cache(maxsize=116)
def _factory(ident: str) -> Record:
    suffix = "_v0111_ai" if ident in {"MECHA_KNIGHT", "TORCH_HEAD_AMALGAM"} else "_ai"
    name = "create_" + ident.lower() + suffix
    paths = _factory_locations().get(name, [])
    if not paths:
        raise ValueError(f"缺少生产构造器，禁止默默减分母：{ident}")
    # MysteriousKnight 的旧同名工厂位于 shared，生产 dispatch 使用 act3。
    path = next((p for p in paths if "act3_glory" in p), paths[0])
    return {**_fn(path, name), "symbol": name}


def inventory() -> Record:
    """完整枚举、DB/位置目录对账、逐条排除理由；不运行模型或导出文件。"""
    variants, db = _variants(), _database()
    ids = sorted(variants.keys() - TEST_EXCLUSIONS.keys())
    locations = {
        _snake(kind) for kind in world._catalog()["combat_origin_graph"]["enemy_maps"]
    }
    if set(ids) - locations != OUTSIDE_LOCATIONS.keys():
        raise ValueError("生产目录/107位置目录差异已变化，须逐条重新审阅")
    if db.keys() - variants.keys() or set(ids) - db.keys() != {
        "DENSE_VEGETATION_WRIGGLER"
    }:
        raise ValueError("DB/生产枚举差异已变化，须逐条重新审阅")
    enum_ref = _cite(dict(source._symbol(CORE + "monsters.rs", "enum:MonsterKind")))
    entries = []
    for ident in ids:
        row = db.get(ident, db["WRIGGLER"])
        status, reason = OUTSIDE_LOCATIONS.get(
            ident, ("location_catalog", "四图、允许事件及召唤闭包内的生产类型。")
        )
        entries.append(
            {
                "id": ident,
                "variant": variants[ident],
                "name_zh": NAME_ZH.get(ident, row["name"]["zhs"]),
                "name_en": row["name"]["eng"],
                "display_kind": (
                    "伙伴"
                    if ident == "OSTY"
                    else "生物"
                    if ident in OUTSIDE_LOCATIONS
                    else {"Normal": "普通敌人", "Elite": "精英", "Boss": "首领"}.get(
                        row["type"], "生物"
                    )
                ),
                "in_database": ident in db,
                "in_location_catalog": ident in locations,
                "status": status,
                "reason": reason,
                "included": True,
                "sources": [enum_ref, copy.deepcopy(_factory(ident))],
            }
        )
    return {
        "category": "monsters",
        "game_version": VERSION,
        "counts": {
            "engine_enum": len(variants),
            "database": len(db),
            "location_catalog": len(locations),
            "included": len(ids),
            "excluded_test_fixtures": len(TEST_EXCLUSIONS),
            "database_missing": 1,
            "outside_location_catalog": len(OUTSIDE_LOCATIONS),
            "unimplemented": 0,
            "unexplained": 0,
        },
        "ids": ids,
        "entries": entries,
        "excluded": [
            {
                "id": ident,
                "included": False,
                "reason": reason,
                "classification": "test_fixture",
                "sources": [enum_ref],
            }
            for ident, reason in sorted(TEST_EXCLUSIONS.items())
        ],
        "database_missing": [
            {
                "id": "DENSE_VEGETATION_WRIGGLER",
                "included": True,
                "reason": "真实DB漏项；与WRIGGLER是不同生产枚举，共用已验证双语物种名并加中文来源限定。",
            }
        ],
        "aliases": [],
        "base_templates": ["DECIMILLIPEDE_SEGMENT"],
        "production_aliases": {ident: variants[ident] for ident in ids},
        "identity_notes": [
            "115条DB全部纳入，无DB排除；107位置类型加9个范围外生产模板为116。",
            "前、中、后节共享生命实现但各自保留；共用基类模板亦保留，禁止按中文同名合并。",
            "unimplemented=0仅指116项都有生产构造器，不评价第二批行为实现的完整性。",
        ],
        "scope": SCOPE_ZH,
        "seeds": list(SEEDS),
    }


def _hp(ident: str, ascension: int) -> tuple[int, int, list[Record]]:
    low, high = bounds(ident, _variants()[ident], ascension)
    name = "hp_roll_for" if ident in {"ENTOMANCER", "EXOSKELETON"} else "hp_roll"
    threshold = source._symbol(CORE + "ascension.rs", "enum:AscensionLevel")
    if not re.search(r"ToughEnemies\s*=\s*8", threshold["code"]):
        raise ValueError("HP进阶阈值已变化，须重新审阅")
    refs = [
        _fn(CORE + "monsters.rs", name),
        _cite(dict(threshold)),
        _fn(CORE + "ascension.rs", "get_value_if_ascension"),
    ]
    if ident in SEGMENTS:
        # 实际出生值经过向上取偶及同伴碰撞处理；不能把原始roll当出生值。
        code = source._fn(CORE + "monsters.rs", "finalize_spawn_max_hp")["code"]
        if "rolled % 2 == 1" not in code or "rolled + 1" not in code:
            raise ValueError("节段出生生命修正规则已变化")
        low, high = low + low % 2, high + high % 2
        refs.append(_fn(CORE + "monsters.rs", "finalize_spawn_max_hp"))
    return low, high, refs


def _native_probe(ident: str, ascension: int, seed: int) -> Record:
    """工厂构建原始玩家及指定类型；只保留基础可见标量，不保留原始wire。"""
    if seed < 20 or not 0 <= ascension <= 10:
        raise ValueError("仅允许种子>=20，进阶0..10")
    state = ENGINE.build_scenario_state(
        seed=seed,
        character="Ironclad",
        deck=["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH"],
        hp=80,
        max_hp=80,
        relics=[],
        potions=[],
        encounter="NIBBITS_WEAK",
        monsters=[ident],
        ascension=ascension,
        game_version=VERSION,
    )
    if state.game_version != VERSION or not state.legal_actions():
        raise AssertionError("原生构造版本漂移或初始场景没有合法动作")
    enemy = ENGINE.state_to_dict(state)["encounter"][0]
    if enemy["kind"] != _variants()[ident] or enemy["hp"] != enemy["max_hp"]:
        raise AssertionError(f"初始敌人类型或生命异常：{ident}")
    return {
        "seed": seed,
        "ascension": ascension,
        "hp": enemy["hp"],
        "block": enemy["block"],
        "powers": {p["name"]: p["amount"] for p in enemy["powers"]},
    }


@lru_cache(maxsize=2)
def _power_names(lang: str = "zhs") -> dict[str, str]:
    rows = json.loads((source.ROOT / f"gamedb/{VERSION}/powers.json").read_text())
    return {row["id"]: row["name"][lang] for row in rows}


def _execution_source(ident: str) -> Record:
    primary = _fn(
        source.BASE + "sts2-wire/src/scenario.rs", "build_scenario_state_with_run_rng"
    )
    return {
        **primary,
        "kind": "engine_execution",
        "detail": "三个独立正常原生场景，固定v0.111.0；无状态恢复或数值写入。",
        "sources": [
            _factory(ident),
            *[
                _fn(CORE + "monsters.rs", name)
                for name in (
                    "on_spawn_self_buffs",
                    "on_spawn_self_buff_amount",
                    "on_spawn_block",
                )
            ],
            _fn(CORE + "combat_loop.rs", "start_combat"),
            _fn(CORE + "combat_loop.rs", "start_player_turn"),
        ],
        "seeds": list(SEEDS),
    }


def load_records(ids: tuple[str, ...] | None = None) -> list[Record]:
    """默认116项；指定ID保留请求顺序，每次独立实测全部11档×3种子。"""
    catalog = inventory()
    selected = tuple(catalog["ids"]) if ids is None else ids
    if len(set(selected)) != len(selected):
        raise ValueError("敌人ID不可重复")
    unknown = set(selected) - set(catalog["ids"])
    if unknown:
        raise ValueError(f"未知或已排除的敌人ID：{sorted(unknown)}")
    entries = {row["id"]: row for row in catalog["entries"]}
    db, records = _database(), []
    build = ENGINE.build_info()
    for ident in selected:
        entry = entries[ident]
        execution = _execution_source(ident)
        facts: list[Record] = []
        samples: list[Record] = []
        for ascension in range(11):
            low, high, refs = _hp(ident, ascension)
            measured = [_native_probe(ident, ascension, seed) for seed in SEEDS]
            for sample in measured:
                if not low <= sample["hp"] <= high:
                    raise AssertionError(
                        f"出生HP超出生产区间：{ident} A{ascension} {sample}"
                    )
                if ident in SEGMENTS and sample["hp"] % 2:
                    raise AssertionError("千足虫节段出生生命不是偶数")
                if (sample["block"], sample["powers"]) != (
                    measured[0]["block"],
                    measured[0]["powers"],
                ):
                    raise ValueError(
                        f"出生基础数值随种子变化，不能取单点：{ident} A{ascension}"
                    )
            samples.extend(measured)
            hp_source = {
                **refs[0],
                "kind": "engine_source",
                "sources": refs,
                "detail": "生产HP表达式求闭区间；原生种子只核验落区间，不推断端点。",
                "native_checks": [{"seed": p["seed"], "hp": p["hp"]} for p in measured],
            }
            values = [
                ("hp_min", "初始生命下限", low, hp_source),
                ("hp_max", "初始生命上限", high, hp_source),
                ("initial_block", "出生格挡", measured[0]["block"], execution),
            ]
            if ident in SEGMENTS:
                values.append(
                    (
                        "hp_values",
                        "初始生命可取偶数值",
                        list(range(low, high + 1, 2)),
                        hp_source,
                    )
                )
            for power, amount in sorted(measured[0]["powers"].items()):
                label = _power_names().get(power)
                if label is None:
                    raise ValueError(f"缺少出生状态中文名称：{power}")
                values.append(
                    (
                        f"initial_power.{power}",
                        f"出生时{label}的层数",
                        amount,
                        execution,
                    )
                )
            facts.extend(
                {
                    "key": key,
                    "label": label,
                    "value": value,
                    "source": evidence,
                    "ascension": ascension,
                }
                for key, label, value, evidence in values
            )
        if entry["display_kind"] == "伙伴":
            lines_zh = [f"{entry['name_zh']}是伙伴（宠物）。"]
            lines_en = [f"{entry['name_en']} is a companion (pet)."]
        else:
            lines_zh = [f"{entry['name_zh']}。"]
            lines_en = [f"{entry['name_en']}."]
        for ascension in range(11):
            by_key = {
                f["key"]: f["value"] for f in facts if f["ascension"] == ascension
            }
            parts_zh = [
                f"初始生命{by_key['hp_min']}—{by_key['hp_max']}",
                f"出生格挡{by_key['initial_block']}",
            ]
            parts_en = [
                f"initial HP {by_key['hp_min']}–{by_key['hp_max']}",
                f"opening block {by_key['initial_block']}",
            ]
            if ident in SEGMENTS:
                parts_zh.append("生命可取值" + "、".join(map(str, by_key["hp_values"])))
                parts_en.append(
                    "possible HP " + ", ".join(map(str, by_key["hp_values"]))
                )
            for key, value in by_key.items():
                if key.startswith("initial_power."):
                    power = key.split(".", 1)[1]
                    parts_zh.append(f"出生时{_power_names()[power]}的层数{value}")
                    parts_en.append(
                        f"initial {_power_names('eng')[power]} amount {value}"
                    )
            lines_zh.append(f"A{ascension}：" + "；".join(parts_zh) + "。")
            lines_en.append(f"A{ascension}: " + "; ".join(parts_en) + ".")
        records.append(
            {
                "category": "monsters",
                "id": ident,
                "name_zh": entry["name_zh"],
                "name_en": entry["name_en"],
                "display_kind": entry["display_kind"],
                "character": "shared",
                "rarity": None,
                "type": db.get(ident, db["WRIGGLER"])["type"],
                "target": None,
                "game_version": VERSION,
                "facts": facts,
                "descriptions": {
                    "zhs": {"base": "\n".join(lines_zh)},
                    "eng": {"base": "\n".join(lines_en)},
                },
                "metadata_source": {
                    "kind": "database_metadata",
                    "path": DB_PATH,
                    "sha256": _file_sha(DB_PATH),
                    "detail": "DB仅已验证名称/分类；中文节段与事件物种用显式映射，数值全部来自生产及原生构造。",
                    "name_override": ident in NAME_ZH,
                    "inventory_status": entry["status"],
                    "scope_reason": entry["reason"],
                    "scope": {"zhs": SCOPE_ZH, "eng": SCOPE_EN},
                    "sources": entry["sources"],
                },
                "engine_build": copy.deepcopy(build),
                "verification": {
                    "factory": "build_scenario_state(game_version='v0.111.0')",
                    "independent_native_builds": len(samples),
                    "seeds": list(SEEDS),
                    "samples": samples,
                    "scope": SCOPE_ZH,
                },
            }
        )
    # 对外记录不暴露内部源码引用缓存，调用者可安全编辑其返回副本。
    return copy.deepcopy(records)
