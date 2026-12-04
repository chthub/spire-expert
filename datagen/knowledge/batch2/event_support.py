"""事件样例的 CPU 执行夹具与生产源码定位；不读写上游文件。"""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from typing import Any

from datagen.knowledge.source import (
    CONTENT,
    CORE,
    ROOT,
    production_rust,
    scan_rust,
    specialize_v0111,
)
from sim.env import EXCLUDED_EVENT_IDS, SpireEnv

VERSION = "v0.111.0"
EVENT_DIR = CONTENT + "events/"


def internal_id(name: str) -> str:
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).upper()


@lru_cache(maxsize=32)
def production_text(raw: str) -> str:
    return production_rust(raw)


def compact(code: str) -> str:
    """保留生产代码的换行和缩进，只去行尾空白及首尾空行。"""
    return "\n".join(line.rstrip() for line in code.splitlines()).strip("\n")


def specialize_version_matches(code: str) -> tuple[str, int]:
    """仅选择完整 match version 中明确标记的 v0.111.0 分支。"""
    changed = 0
    while True:
        tokens = scan_rust(code)
        match_index = next(
            (
                i
                for i in range(len(tokens) - 2)
                if tokens[i].text == "match"
                and tokens[i + 1].text == "version"
                and tokens[i + 2].text == "{"
            ),
            None,
        )
        if match_index is None:
            return code, changed
        opening = match_index + 2
        depth = 1
        closing = opening + 1
        while depth:
            token = tokens[closing]
            if token.kind == "code":
                depth += (token.text == "{") - (token.text == "}")
            closing += 1
        closing -= 1
        cursor = opening + 1
        chosen = None
        while cursor < closing:
            pattern_start = cursor
            while tokens[cursor].text != "=>":
                cursor += 1
            pattern = "".join(token.text for token in tokens[pattern_start:cursor])
            cursor += 1
            body_start = cursor
            stack = []
            while cursor < closing:
                token = tokens[cursor]
                if token.kind == "code":
                    if token.text in {"(", "[", "{"}:
                        stack.append(token.text)
                    elif token.text in {")", "]", "}"}:
                        stack.pop()
                cursor += 1
                if not stack:
                    break
            body_end = cursor
            if "V0_111_0" in pattern:
                chosen = code[tokens[body_start].start : tokens[body_end - 1].end]
            if cursor < closing and tokens[cursor].text == ",":
                cursor += 1
        if chosen is None:
            raise ValueError("match version 未提供明确的v0.111.0分支")
        code = code[: tokens[match_index].start] + chosen + code[tokens[closing].end :]
        changed += 1


def source_record(path: str, start: int, end: int) -> dict[str, Any]:
    raw = (ROOT / path).read_text()
    clean = production_text(raw)
    code, branches = specialize_v0111(clean[start:end])
    code, matches = specialize_version_matches(code)
    branches += matches
    code = re.sub(
        r"\(state\.game_version >= sts2_core::GameVersion::V0_113_0\)\.then_some\(rng\)",
        "None",
        code,
    )
    code = re.sub(r"^pub const \w+_V0113: [^\n]+\n", "", code, flags=re.MULTILINE)
    return {
        "kind": "source",
        "path": path,
        "start_line": raw.count("\n", 0, start) + 1,
        "end_line": raw.count("\n", 0, end) + 1,
        "code": compact(code),
        "game_version": VERSION,
        "specialized_branches": branches,
    }


def function_source(path: str, name: str) -> dict[str, Any]:
    """用公共 Rust 词法扫描器定位完整函数，避免注释或字符串的花括号误配。"""
    raw = (ROOT / path).read_text()
    clean = production_text(raw)
    match = re.search(rf"(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?fn {name}\b", clean)
    if match is None:
        raise ValueError(f"生产函数不存在：{path}/{name}")
    tokens = scan_rust(clean[match.start() :])
    depth = 0
    opened = False
    for token in tokens:
        if token.kind != "code":
            continue
        if token.text == "{":
            opened = True
            depth += 1
        elif token.text == "}":
            depth -= 1
            if opened and depth == 0:
                return source_record(path, match.start(), match.start() + token.end)
    raise ValueError(f"生产函数未闭合：{path}/{name}")


def event_catalog() -> dict[str, dict[str, Any]]:
    """扫全目标版规格，与66项数据库对齐后排除辅助桩和统一9事件。"""
    records: dict[str, dict[str, Any]] = {}
    for path in sorted((ROOT / EVENT_DIR).glob("*.rs")):
        if path.name == "v0113.rs":
            continue
        relative = str(path.relative_to(ROOT))
        code = production_text(path.read_text())
        for match in re.finditer(
            r"pub (?:static|const) (\w+): EventSpec = EventSpec \{([\s\S]*?)\n\};", code
        ):
            body = match[2]
            python_name = re.search(r'python_name: "(\w+)"', body)
            predicate = re.search(r"is_allowed: (\w+)", body)
            assert python_name and predicate, relative
            ident = internal_id(python_name[1])
            records[ident] = {
                "python_name": python_name[1],
                "predicate": predicate[1],
                "path": relative,
                "spec_source": source_record(relative, match.start(), match.end()),
            }
    database_ids = {
        item["id"]
        for item in json.loads((ROOT / "gamedb/v0.111.0/events.json").read_text())
    }
    auxiliary = {"DEPRECATED_EVENT", "DEPRECATED_ANCIENT_EVENT", "NEOWS_BLESSING"}
    assert set(records) - database_ids == auxiliary, (
        "源码辅助事件桩发生变化，须重新审计"
    )
    assert not database_ids - set(records), "数据库事件缺少生产规格"
    assert len(database_ids) == 66, "目标版数据库实体范围发生变化，须重新审计"
    return {
        ident: records[ident]
        for ident in sorted(database_ids - set(EXCLUDED_EVENT_IDS))
    }


def entity_sources(
    ident: str, catalog: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """完整事件实现区段，附实际调用的门槛与专用获取钩子。"""
    item = catalog[ident]
    path = item["path"]
    raw = (ROOT / path).read_text()
    marker = re.search(rf"^// ── {item['python_name']} ─+.*$", raw, re.MULTILINE)
    if marker is None:
        raise ValueError(f"尚未审阅的源码分节：{ident}")
    end = sum(
        len(line)
        for line in raw.splitlines(keepends=True)[: item["spec_source"]["end_line"]]
    )
    sources = [source_record(path, marker.start(), end)]
    predicate = item["predicate"]
    for candidate in (path, EVENT_DIR + "mod.rs"):
        if re.search(
            rf"fn {predicate}\b", production_text((ROOT / candidate).read_text())
        ):
            if candidate != path:
                sources.append(function_source(candidate, predicate))
            break
    else:
        raise ValueError(f"未定位事件出现条件：{ident}/{predicate}")
    if ident == "LOST_WISP":
        sources.append(function_source(path, "event_rng"))
    if ident == "HUNGRY_FOR_MUSHROOMS":
        for name in ("listener_big_mushroom", "listener_fragrant_mushroom"):
            sources.append(function_source(CONTENT + "relics/event_reward.rs", name))
    if ident == "UNREST_SITE":
        sources.append(function_source(EVENT_DIR + "mod.rs", "event_relic_rarity"))
    return sources


def pool_locations(python_name: str) -> list[str]:
    code = production_text((ROOT / (CORE + "run_room_gen.rs")).read_text())
    pools = {}
    for key in (
        "SHARED_EVENTS",
        "ACT1_OWN_EVENTS",
        "ACT1_UNDERDOCKS_OWN_EVENTS",
        "ACT2_OWN_EVENTS",
        "ACT3_OWN_EVENTS",
    ):
        match = re.search(rf"const {key}: [\s\S]*?= &\[([\s\S]*?)\];", code)
        assert match, key
        pools[key] = re.findall(r'"(\w+)"', match[1])
    acts = {
        item["id"]: item["zhs"]["name"]
        for item in json.loads((ROOT / "gamedb/v0.111.0/misc.json").read_text())["acts"]
    }
    locations = []
    for key, map_id, act in (
        ("ACT1_OWN_EVENTS", "OVERGROWTH", "第一幕"),
        ("ACT1_UNDERDOCKS_OWN_EVENTS", "UNDERDOCKS", "第一幕"),
        ("ACT2_OWN_EVENTS", "HIVE", "第二幕"),
        ("ACT3_OWN_EVENTS", "GLORY", "第三幕"),
    ):
        if python_name in pools[key] or python_name in pools["SHARED_EVENTS"]:
            locations.append(act + "的" + acts[map_id])
    return locations


def fixture(
    seed: int,
    *,
    hp: int = 40,
    max_hp: int = 80,
    gold: int = 300,
    deck_size: int = 10,
    act: int = 1,
    character: str = "Ironclad",
) -> SpireEnv:
    if seed < 20:
        raise ValueError("种子0—19保留评测，事件训练夹具必须从20开始")
    env = SpireEnv().reset(
        seed, character=character, game_version=VERSION, mode="agent", neow_start=False
    )
    rm: Any = env.rm
    assert rm.game_version == VERSION
    if act > 1:
        # 使用真实地图节点换幕，只设置夹具位置，不完成战斗或调用老师。
        nodes = rm.act_map_for(act)
        node = next(n for n in nodes if n["row"] >= 0)
        rm.debug_place_on_map(act, node["col"], node["row"], [], 1, 18 * (act - 1))
    rm.debug_set_master_deck(
        ["STRIKE_IRONCLAD"] * (deck_size - 1) + ["DEFEND_IRONCLAD"]
    )
    rm.set_player(hp=hp, max_hp=max_hp, gold=gold)
    return env


def snapshot(rm: Any) -> dict[str, Any]:
    """只落盘已公开的资源／主牌组，不输出抽牌堆或随机数游标。"""
    return {
        "hp": rm.current_hp,
        "max_hp": rm.max_hp,
        "gold": rm.gold,
        "deck": rm.master_deck_detailed(),
        "enchants": rm.master_deck_enchantments(),
        "relics": rm.relics(),
        "potions": rm.potions(),
        "phase": rm.phase(),
    }


def settle(env: SpireEnv) -> list[dict[str, Any]]:
    """只完成事件触发的选牌；遇到选路立即停止，绝不进入新房间。"""
    rm: Any = env.rm
    trace = []
    allowed = {
        "pick_card_reward",
        "pick_card_select",
        "pick_card_grant",
        "grant_deck_card",
        "upgrade_deck_card",
        "remove_deck_card",
        "transform_deck_card",
        "enchant_deck_card",
        "pick_relic_reward",
        "take_relic",
        "pick_relic",
    }
    for _ in range(30):
        actions = rm.available_actions()
        if not actions or actions[0]["action"] not in allowed:
            assert not any(a["action"] in allowed for a in actions), actions
            return trace
        trace.append(
            {"phase": rm.phase(), "offered": len(actions), "action": actions[0]}
        )
        env.step(actions[0])
    raise AssertionError("事件后续选择未在30步内结束")


def execute(
    ident: str, path: tuple[str, ...], seed: int, **kwargs: Any
) -> dict[str, Any]:
    if ident in EXCLUDED_EVENT_IDS:
        raise ValueError(f"正常对局排除的事件禁止入训：{ident}")
    env = fixture(seed, **kwargs)
    rm: Any = env.rm
    before = snapshot(rm)
    rm.debug_enter_event(ident)
    trace = []
    for option in path:
        options = rm.event_options()
        assert options, (ident, option, rm.phase())
        idx = next(i for i, item in enumerate(options) if item[0] == option)
        legal = {
            a["idx"] for a in rm.available_actions() if a["action"] == "event_choice"
        }
        assert idx in legal, (ident, option)
        action = {"action": "event_choice", "idx": idx}
        infos = rm.event_option_infos()
        assert infos is not None
        trace.append(
            {
                "phase": rm.phase(),
                "option_id": option,
                "vars": infos[idx]["vars"],
                "action": action,
            }
        )
        env.step(action)
    immediate = snapshot(rm)
    followups = settle(env)
    after = snapshot(rm)
    assert after["phase"] not in {"event", "combat", "game_over"}, (ident, path, after)
    return {
        "kind": "engine_execution",
        "advance_via": "SpireEnv.step",
        "game_version": VERSION,
        "seed": seed,
        "fixture": kwargs,
        "before": before,
        "immediate": immediate,
        "after": after,
        "event_actions": trace,
        "followups": followups,
    }


def added_cards(record: dict[str, Any]) -> Counter[str]:
    return Counter(c[0] for c in record["after"]["deck"]) - Counter(
        c[0] for c in record["before"]["deck"]
    )
