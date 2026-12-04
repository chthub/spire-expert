"""敌人第二批的只读源码抽取与 CPU 实战夹具，不读取未来随机状态。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from functools import lru_cache
from typing import Any

import sts2_rs as _engine

from datagen.knowledge import facts, source
from sim.env import SpireEnv

ENGINE: Any = _engine
VERSION = "v0.111.0"
Record = dict[str, Any]
CORE = source.CORE
CONTENT = source.CONTENT
ROOT = source.ROOT
TEST_FIXTURES = frozenset(
    {
        "BIG_DUMMY",
        "ONE_HP_MONSTER",
        "TEN_HP_MONSTER",
        "SINGLE_ATTACK_MOVE_MONSTER",
        "MULTI_ATTACK_MOVE_MONSTER",
    }
)


@lru_cache(maxsize=1)
def database() -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / f"gamedb/{VERSION}/monsters.json").read_text())
    }


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).upper()


@lru_cache(maxsize=1)
def inventory_variants() -> dict[str, str]:
    code = source._symbol(CORE + "monsters.rs", "enum:MonsterKind")["code"]
    return {snake(v): v for v in re.findall(r"^\s*(\w+),\s*$", code, re.MULTILINE)}


def fixture(
    ids: str | list[str],
    ascension: int = 0,
    seed: int = 20,
    *,
    deck: list[str] | None = None,
) -> SpireEnv:
    if seed < 20:
        raise ValueError("训练夹具种子必须大于等于20")
    ids = [ids] if isinstance(ids, str) else ids
    # encounter 为绑定所必需；monsters 显式覆盖其中的成员与站位。
    cs = ENGINE.build_scenario_state(
        seed=seed,
        character="Ironclad",
        encounter="NIBBITS_WEAK",
        monsters=ids,
        deck=deck if deck is not None else ["DEFEND_IRONCLAD"] * 5,
        hp=10000,
        max_hp=10000,
        relics=[],
        potions=[],
        ascension=ascension,
        game_version=VERSION,
    )
    if cs.game_version != VERSION:
        raise AssertionError("战斗版本发生漂移")
    env = SpireEnv().reset(
        seed, ascension=ascension, game_version=VERSION, neow_start=False, mode="agent"
    )
    assert env.rm is not None
    env.rm.debug_enter_combat(cs, "monster")
    assert env.game_version == VERSION
    return env


def wire(env: SpireEnv) -> Record:
    cs = env.combat_state()
    assert cs is not None, "夹具已结束战斗"
    return ENGINE.state_to_dict(cs)


def resolve_choices(env: SpireEnv) -> list[Record]:
    resolved = []
    for _ in range(16):
        if not env.in_combat:
            return resolved
        actions = env.legal_actions()
        if any(a["action"] == "end_turn" for a in actions):
            return resolved
        choice = next(
            (a for a in actions if a["action"] == "combat_resolve_choice"), None
        )
        if choice is None:
            raise RuntimeError("战斗选择无法通过公开动作继续")
        env.step(choice)
        resolved.append(choice)
    raise RuntimeError("连续战斗选择超过16次")


def end_turn(env: SpireEnv) -> None:
    resolve_choices(env)
    env.step(next(a for a in env.legal_actions() if a["action"] == "end_turn"))
    resolve_choices(env)


def play(env: SpireEnv, target: int = 0) -> None:
    env.step(
        next(
            a
            for a in env.legal_actions()
            if a["action"] == "play_card" and a.get("target_index") == target
        )
    )


def patch(
    env: SpireEnv,
    *,
    enemy: Record | None = None,
    player: Record | None = None,
    empty_deck: bool = False,
    enemy_index: int = 0,
) -> None:
    """仅设置题面前提；保留真实AI、招式、版本与已经发生的历史。"""
    w = wire(env)
    if enemy:
        w["encounter"][enemy_index].update(copy.deepcopy(enemy))
    if player:
        w["player"].update(copy.deepcopy(player))
    if empty_deck:
        for pile in w["deck"].values():
            if isinstance(pile, list):
                pile.clear()
    cs = ENGINE.state_from_dict(w)
    assert cs.game_version == VERSION
    assert env.rm is not None
    env.rm.debug_enter_combat(cs, "monster")


def powers(c: Record) -> dict[str, int]:
    return {p["name"]: p["amount"] for p in c["powers"]}


def cards(w: Record) -> dict[str, int]:
    return dict(
        Counter(
            c["id"]
            for pile in w["deck"].values()
            if isinstance(pile, list)
            for c in pile
            if isinstance(c, dict)
        )
    )


def snapshot(env: SpireEnv) -> Record:
    w = wire(env)
    # 不保存真实抽牌顺序、RNG状态或游标；这里只记录公开的聚合观测。
    return {
        "turn": w.get("turn"),
        "player_hp": w["player"]["hp"],
        "player_powers": powers(w["player"]),
        "cards": cards(w),
        "card_piles": {
            pile: dict(Counter(card["id"] for card in values if isinstance(card, dict)))
            for pile, values in w["deck"].items()
            if isinstance(values, list)
        },
        "player_block": w["player"]["block"],
        "enemies": [
            {
                "uid": c["uid"],
                "is_dead": c["is_dead"],
                "kind": c["kind"],
                "hp": c["hp"],
                "max_hp": c["max_hp"],
                "block": c["block"],
                "move": c["move_state"],
                "powers": powers(c),
                "intents": c["intents"],
            }
            for c in w["encounter"]
        ],
    }


def trace(
    ids: str | list[str], ascension: int = 0, seed: int = 20, turns: int = 8
) -> Record:
    env = fixture(ids, ascension, seed)
    opening = snapshot(env)
    steps = []
    for _ in range(turns):
        if not env.in_combat:
            break
        before = snapshot(env)
        end_turn(env)
        after = snapshot(env) if env.in_combat else None
        steps.append(
            {
                "before": before,
                "after": after,
                "hp_loss": before["player_hp"] - after["player_hp"] if after else None,
            }
        )
    return {
        "kind": "engine_execution",
        "version": VERSION,
        "seed": seed,
        "ascension": ascension,
        "monsters": ids,
        "setup": "无遗物、不出牌、只结束回合；生命上限10000",
        "opening": opening,
        "steps": steps,
    }


def scan_inventory() -> tuple[list[str], list[Record]]:
    """全生产枚举做三回合冒烟；逃跑/自爆结束与不能创建分开记录。"""
    result = []
    for ident in inventory_variants():
        name = (
            database()
            .get(ident, {})
            .get("name", {})
            .get(
                "zhs",
                "茂密的植被中的扭动虫"
                if ident == "DENSE_VEGETATION_WRIGGLER"
                else "测试模板敌人",
            )
        )
        try:
            env = fixture(ident)
            seen = []
            choices = []
            for _ in range(3):
                if not env.in_combat:
                    break
                seen.append([c["move_state"] for c in wire(env)["encounter"]])
                for _choice in range(16):
                    actions = env.legal_actions()
                    if any(a["action"] == "end_turn" for a in actions):
                        break
                    choice = next(
                        (a for a in actions if a["action"] == "combat_resolve_choice"),
                        None,
                    )
                    if choice is None:
                        raise RuntimeError("仍在战斗但没有结束回合或可执行的选择动作")
                    choices.append(copy.deepcopy(choice))
                    env.step(choice)
                else:
                    raise RuntimeError("战斗中选择连续超过16次")
                env.step(
                    next(a for a in env.legal_actions() if a["action"] == "end_turn")
                )
                choices.extend(resolve_choices(env))
            result.append(
                {
                    "entity_id": ident,
                    "name": name,
                    "spawned": True,
                    "turns_executed": len(seen),
                    "moves": seen,
                    "combat_ended": not env.in_combat,
                    "choices_resolved": choices,
                    "version": VERSION,
                    "seed": 20,
                }
            )
        except (ValueError, RuntimeError, StopIteration) as exc:
            result.append(
                {
                    "entity_id": ident,
                    "name": name,
                    "spawned": False,
                    "reason": str(exc),
                    "error_type": type(exc).__name__,
                    "version": VERSION,
                    "seed": 20,
                }
            )
    for row in result:
        row["test_fixture"] = row["entity_id"] in TEST_FIXTURES
    return sorted(set(inventory_variants()) - TEST_FIXTURES), result


@lru_cache(maxsize=256)
def function(path: str, name: str) -> Record:
    return dict(source._fn(path, name))


def source_bundle(ident: str, module: str, extra: tuple[str, ...] = ()) -> list[Record]:
    """复用已审阅五实体接口；其他实体用同一词法定位器扩展，不改原模块。"""
    path = CONTENT + "monsters/" + module
    out: list[Record]
    if ident in source.SUPPORTED_ENTITIES["monsters"]:
        out = [dict(s) for s in source.extract_entity("monsters", ident)]
    else:
        out = [function(path, "create_" + ident.lower() + "_ai")]
    if ident == "MECHA_KNIGHT":
        out.insert(0, function(path, "create_mecha_knight_v0111_ai"))
    if ident == "PHROG_PARASITE":
        out.append(function(path, "infested_after_death_spawn"))
    known = {
        key.split(":", 1)[1] for key in source._catalog(path) if key.startswith("fn:")
    }
    queue = [r["code"] for r in out if r["path"] == path]
    picked = {m[1] for r in out if (m := re.search(r"fn\s+(\w+)", r["code"]))}
    for name in extra:
        p, symbol = name.split("::", 1)
        out.append(function(CORE + p + ".rs", symbol))
    while queue:
        code = queue.pop()
        # 同文件效果/条件/辅助函数的传递闭包，包含函数指针注册。
        for name in sorted(set(re.findall(r"\b[a-z_]\w*\b", code)) & known - picked):
            picked.add(name)
            record = function(path, name)
            out.append(record)
            queue.append(record["code"])
    variant = inventory_variants()[ident]
    out += [
        dict(s) for s in source._table_rows(CONTENT + "ascension_scaling.rs", variant)
    ]
    # 生命范围用源码端点，绝不把样本极值当边界。
    hp_code = source._file(CORE + "monsters.rs")
    match = re.search(r"MonsterKind::" + variant + r"\s*=>\s*HpRoll::Range\(", hp_code)
    if match and ident != "ENTOMANCER":
        tokens = source._tokens(hp_code)
        pairs = source._pairs(tokens)
        start = next(i for i, t in enumerate(tokens) if t.start >= match.end() - 1)
        end = tokens[pairs[start]].end
        out.append(
            dict(
                source._source(
                    CORE + "monsters.rs",
                    hp_code.count("\n", 0, match.start()) + 1,
                    hp_code.count("\n", 0, end) + 1,
                )
            )
        )
    if ident == "ENTOMANCER":
        out.append(function(CORE + "monsters.rs", "hp_roll_for"))
    # 新实体注册、出生能力片段保留定位，执行观测核验其最终结果。
    for field in (
        "on_spawn_self_buffs",
        "on_spawn_self_buff_deadly",
        "on_spawn_self_buff_tough",
    ):
        record = function(CORE + "monsters.rs", field)
        code = record["code"]
        if variant in code:
            # 抽取包含本实体的完整match分支，避免把其他敌人带入文档。
            raw = source._file(CORE + "monsters.rs")
            lines = raw.splitlines()
            a, b = record["start_line"], record["end_line"]
            for index in range(a - 1, b):
                if "MonsterKind::" + variant + " =>" in lines[index]:
                    tail = "\n".join(lines[index:b])
                    ts = source._tokens(tail)
                    pos = next(i for i, t in enumerate(ts) if t.text == "=>") + 1
                    depth = 0
                    while pos < len(ts):
                        token = ts[pos].text
                        if token == "," and depth == 0:
                            break
                        depth += int(token in {"(", "[", "{"}) - int(
                            token in {")", "]", "}"}
                        )
                        pos += 1
                    stop = index + tail.count("\n", 0, ts[pos].end)
                    out.append(
                        dict(source._source(CORE + "monsters.rs", index + 1, stop + 1))
                    )
    # 同一数值键只留v0.111最终覆盖行，避免已被覆盖的旧伤害进入材料。
    tables: dict[tuple[tuple[str, str], ...], Record] = {}
    other: list[Record] = []
    for r in out:
        if r["path"].endswith("ascension_scaling.rs"):
            code = r["code"]
            key = tuple(re.findall(r'"([A-Z_0-9]+)"|PowerKind::(\w+)', code))
            tables[key] = r
        else:
            other.append(r)
    unique = {
        (r["path"], r["start_line"], r["end_line"]): r
        for r in other + list(tables.values())
    }
    return list(unique.values())


def hp_bounds(ident: str, ascension: int) -> tuple[int, int]:
    if ident in {
        "EXOSKELETON",
        "TURRET_OPERATOR",
        "AXEBOT",
        "ARCHITECT",
        "BYRDPIP",
        "PAELS_LEGION",
        "DECIMILLIPEDE_SEGMENT_FRONT",
        "DECIMILLIPEDE_SEGMENT_MIDDLE",
    }:
        from datagen.knowledge.batch2.monster_hp import bounds

        return bounds(ident, inventory_variants()[ident], ascension)
    if ident != "ENTOMANCER":
        return facts._hp_bounds(inventory_variants()[ident], ascension)[:2]
    # v0.111的版本覆盖有局部变量，复用源码specializer后受限识别表达式。
    code = function(CORE + "monsters.rs", "hp_roll_for")["code"]
    match = re.search(
        r"MonsterKind::Entomancer\s*=>\s*\{\s*let hp = get_value_if_ascension\(ascension, ToughEnemies, (\d+), (\d+)\)",
        code,
    )
    assert match, "蜂群术士v0.111生命覆盖漂移"
    hp = int(match[1 if ascension >= 8 else 2])
    return hp, hp
