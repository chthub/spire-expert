"""世界结构预览、全量记录及独立源码／执行抽查；所有接口均不写文件。

旧模块的解析与中文映射可复用，旧执行入口含保留种子，故不调用其
inventory/build/verify_engine/encounter_inventory；执行探针统一经 SpireEnv。
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from functools import cache
from itertools import pairwise
from typing import Any

from datagen.knowledge import source
from datagen.knowledge import structure as legacy
from datagen.knowledge import structure_world as old
from datagen.knowledge import terminology as T
from sim import env as sim_env

PREVIEW_ENEMIES = ("Aeonglass", "Nibbit", "TwigSlimeM")
DATA_CONSTANTS = (
    "ACT1_OVERGROWTH_DATA",
    "ACT1_UNDERDOCKS_DATA",
    "ACT2_DATA",
    "ACT3_DATA",
)


@cache
def _production_lines(path: str) -> list[str]:
    raw = (old.ROOT / path).read_text()
    return (source.production_rust(raw) if path.endswith(".rs") else raw).splitlines()


def _sources(refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """使用公共源码清洗器，行号保持原始文件的闭区间。"""
    unique = {(r["path"], r["start_line"], r["end_line"]): r for r in refs}
    result = []
    for ref in unique.values():
        lines = _production_lines(ref["path"])
        quote = "\n".join(lines[ref["start_line"] - 1 : ref["end_line"]])
        if not quote.strip():
            raise ValueError(f"生产证据为空：{ref}")
        result.append({**ref, "quote": quote})
    return result


def _exclusion_source() -> dict[str, Any]:
    lines = (old.ROOT / "sim/env.py").read_text().splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith("EXCLUDED_EVENT_IDS =")
    )
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == ")")
    return {"path": "sim/env.py", "start_line": start + 1, "end_line": end + 1}


def _encounters(filename: str) -> dict[str, dict[str, Any]]:
    path = old.CONTENT + "encounters/" + filename
    catalog = {e["id"]: e for e in old.engine.list_encounters()}
    entries = {}
    for ident in re.findall(r'EncounterDef \{\s*id: "(\w+)"', old.production(path)):
        body, ref = old.block(path, rf'EncounterDef \{{\s*id: "{ident}"')
        randomizer = re.search(r"randomize: Some\((\w+)\)", body)
        refs = [ref]
        if randomizer:
            refs.append(old.block(path, rf"pub fn {randomizer[1]}\(")[1])
        entries[ident] = {
            "id": ident,
            "name": catalog[ident]["display"],
            "rosters": [
                list(r)
                for r in sorted(old.expected_rosters(ident, catalog[ident]["monsters"]))
            ],
            "sources": refs,
        }
    return entries


def _catalog() -> dict[str, Any]:
    """全生产池，无种子采样；九事件名单每次从 sim.env 读取。"""
    return _catalog_for(tuple(sim_env.EXCLUDED_EVENT_IDS))


@cache
def _catalog_for(excluded_events: tuple[str, ...]) -> dict[str, Any]:
    maps = []
    locations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    event_locations: dict[str, list[str]] = defaultdict(list)
    for config, data in zip(old.MAPS, DATA_CONSTANTS, strict=True):
        key, title, act, table, own, filename = config
        entries = _encounters(filename)
        categories: dict[str, list[dict[str, Any]]] = {
            k: [] for k in ("weak", "strong", "elite", "boss")
        }
        table_ref = old.const(table)[1]
        for ident, room, weak in re.findall(
            r'id: "(\w+)",\s*room: RoomKind::(\w+),\s*weak: (true|false)',
            old.const(table)[0],
        ):
            kind = (
                "weak"
                if weak == "true"
                else "strong"
                if room == "Monster"
                else room.lower()
            )
            entry = {
                **entries[ident],
                "sources": [table_ref, *entries[ident]["sources"]],
            }
            categories[kind].append(entry)
            for enemy in sorted({e for roster in entry["rosters"] for e in roster}):
                locations[enemy].append(
                    {
                        "act": act,
                        "map": key,
                        "category": kind,
                        "encounter": ident,
                        "name": entry["name"],
                        "rosters": [r for r in entry["rosters"] if enemy in r],
                        "sources": entry["sources"],
                    }
                )
        configured = []
        for event in old.strings(own) + old.strings("SHARED_EVENTS"):
            if old.snake(event) in excluded_events:
                continue
            spec = old.event_specs()[event]
            configured.append(
                {
                    "id": old.snake(event),
                    "python_name": event,
                    "name": old.name(event),
                    "act_eligible": act in old.eligible_acts(event),
                    "predicate": spec["predicate"],
                    "sources": spec["sources"],
                }
            )
        events = [e for e in configured if e["act_eligible"]]
        for event in events:
            event_locations[event["python_name"]].append(key)
        fights = [
            f
            for f in old.event_fights()
            if any(e["python_name"] == f["event"] for e in events)
        ]
        for fight in fights:
            for enemy in sorted({e for r in fight["rosters"] for e in r}):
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
        body, data_ref = old.block(old.GEN, rf"const {data}: ActGenData")
        weak_match = re.search(r"num_weak: (\d+)", body)
        rooms_match = re.search(r"base_rooms: (\d+)", body)
        assert weak_match and rooms_match
        ancient_const = "ACT1_ANCIENTS" if act == 1 else f"ACT{act}_ANCIENTS"
        maps.append(
            {
                "id": key,
                "name": title,
                "act": act,
                "weak_first": int(weak_match[1]),
                "normal_queue_length": int(rooms_match[1]),
                "events": events,
                "configured_events": configured,
                "event_battles": fights,
                "encounters": categories,
                "ancients": re.findall(
                    r"AncientId::(\w+)", old.const(ancient_const)[0]
                ),
                "sources": [
                    table_ref,
                    old.const(own)[1],
                    old.const("SHARED_EVENTS")[1],
                    data_ref,
                    old.const(ancient_const)[1],
                    _exclusion_source(),
                ],
            }
        )
    for item in maps:
        standard = {
            e
            for entries in item["encounters"].values()
            for entry in entries
            for r in entry["rosters"]
            for e in r
        }
        item["standard_initial_exclusive_enemies"] = [
            {"enemy": e, "name": old.name(e)}
            for e in sorted(standard)
            if {loc["map"] for loc in locations[e]} == {item["id"]}
        ]
    graph = old.propagate_combat_origins(maps, dict(locations))
    return {
        "maps": maps,
        "enemy_locations": dict(sorted(locations.items())),
        "event_locations": dict(event_locations),
        "combat_origin_graph": graph,
    }


def _translator(catalog: dict[str, Any]) -> Any:
    aliases = legacy.name_aliases({"inventory": catalog})
    acts = legacy.load(old.ROOT / "gamedb/raw/codex_entities/v0.111.0/zhs/acts.json")
    aliases.update({m["id"].casefold(): m["name"] for m in acts})
    if "dense vegetation wriggler" in aliases:
        aliases["densevegetationwriggler"] = aliases["dense vegetation wriggler"]
    # 中文库有三段虫的英文占位，含拉丁字母的展示名用中文释义；原名仍可由元数据反查。
    aliases.update(
        {
            "decimillipedesegmentfront": T.segment_label("FRONT"),
            "decimillipedesegmentmiddle": T.segment_label("MIDDLE"),
            "decimillipedesegmentback": T.segment_label("BACK"),
            "battlefriendv1": "战斗好伙伴1.0版",
            "battlefriendv2": "战斗好伙伴2.0版",
            "battlefriendv3": "战斗好伙伴3.0版",
            "testsubject": T.monster_name("TEST_SUBJECT"),
        }
    )
    for alias, value in list(aliases.items()):
        aliases[alias] = {
            "实验体 #C14": T.monster_name("TEST_SUBJECT"),  # 术语扫描：非名称
            "战斗好伙伴V1.0": "战斗好伙伴1.0版",
            "战斗好伙伴V2.0": "战斗好伙伴2.0版",
            "战斗好伙伴V3.0": "战斗好伙伴3.0版",
        }.get(value, value)
    return legacy.localizer(aliases)


def _zh(value: str, translate: Any) -> str:
    result = translate(value)
    if re.search(r"[A-Za-z_]", result):
        raise ValueError(f"缺少中文映射：{value} -> {result}")
    return result


def _rosters(entry: dict[str, Any], translate: Any) -> str:
    groups = set()
    for roster in entry["rosters"]:
        counts = Counter(roster)
        groups.add(
            "、".join(f"{_zh(e, translate)}×{n}" for e, n in sorted(counts.items()))
        )
    return "；或".join(sorted(groups))


def _entry(entry: dict[str, Any], translate: Any) -> str:
    return _zh(entry["name"], translate) + "（" + _rosters(entry, translate) + "）"


def _qa(facts: list[tuple[str, str]]) -> list[dict[str, str]]:
    """每一组事实三种训练问法，闭卷单独设计，不复用这些句式。"""
    return [
        {"question": prefix + topic + suffix, "answer": answer}
        for topic, answer in facts
        for prefix, suffix in (
            ("请说明", "。"),
            ("关于", "，具体规则是什么？"),
            ("帮我核对", "的完整信息。"),
        )
    ]


def _record(
    ident: str,
    category: str,
    title: str,
    facts: list[tuple[str, str]],
    exam: list[dict[str, Any]],
    refs: list[dict[str, Any]],
    **metadata: Any,
) -> dict[str, Any]:
    return {
        "id": ident,
        "category": category,
        "title": title,
        "text": title + "\n" + "\n".join(answer for _, answer in facts),
        "qa": _qa(facts),
        "exam": exam,
        "metadata": {
            "sources": _sources(refs),
            "game_version": sim_env.GAME_VERSION,
            "facts": len(facts),
            **metadata,
        },
    }


def _choice(
    question: str, correct: str, wrong: list[str], position: int = 0
) -> dict[str, Any]:
    options = wrong.copy()
    options.insert(position, correct)
    assert len(options) == len(set(options)) == 4
    return {
        "question": question,
        "answer": "ABCD"[position],
        "choices": dict(zip("ABCD", options, strict=True)),
    }


def _rule_sources(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    callback = old.CONTENT + "run_callbacks.rs"
    code = old.production(callback)
    start = code.index("let gen_enc = gen_act.and_then")
    end = code.index("rs.current_encounter_idx", start)
    increment = code.index("RoomType::Monster => rs.monster_combats_this_act += 1")
    return [
        *[m["sources"][3] for m in catalog["maps"]],
        old.block(old.GEN, r"fn generate_act_rooms\(")[1],
        old.block(old.GEN, r"fn add_without_repeating_tags\(")[1],
        old.block(old.GEN, r"impl GrabBag")[1],
        old.block(old.GEN, r"fn tags_for\(")[1],
        old.block(old.GEN, r"pub fn generate_all_rooms_for\(")[1],
        old.block(old.CORE + "runstate.rs", r"pub fn advance_act\(")[1],
        old.block(old.CORE + "run_manager.rs", r"fn do_map_move\(")[1],
        old.block(old.CONTENT + "run_bridge.rs", r"pub fn build_event_combat\(")[1],
        old.source(callback, start, end),
        old.source(callback, increment, increment + 130),
    ]


MECHANISMS = {
    "summon": "召唤",
    "death_spawn": "死亡后生成",
    "death_respawn": "死亡后再生",
    "hatch_same_species": "同种孵化",
    "revive_same_species": "同种复活",
}


def _encounter_details(
    enemy: str, catalog: dict[str, Any], translate: Any
) -> list[dict[str, Any]]:
    """逐条展开初始来源与完整生成路径；自环展开一次，避免无限复活路径。"""
    maps = {m["id"]: m for m in catalog["maps"]}
    edges = catalog["combat_origin_graph"]["edges"]
    details = []

    def visit(
        current: str, reverse_path: list[dict[str, Any]], visited: set[int]
    ) -> None:
        path = list(reversed(reverse_path))
        for row in catalog["enemy_locations"].get(current, []):
            refs = [*row["sources"], *[s for edge in path for s in edge["sources"]]]
            details.append(
                {
                    "act": row["act"],
                    "map": row["map"],
                    "map_name": _zh(maps[row["map"]]["name"], translate),
                    "category": row["category"],
                    "category_name": old.LABELS[row["category"]],
                    "encounter": row.get("encounter", row.get("event")),
                    "event": row.get("event"),
                    "encounter_name": _zh(row["name"], translate),
                    "rosters": row["rosters"],
                    "origin_enemy": current,
                    "source_kind": "generated" if path else "initial",
                    "generation_path": [
                        {k: edge[k] for k in ("parent", "child", "mechanism")}
                        for edge in path
                    ],
                    "sources": _sources(refs),
                }
            )
        for index, edge in enumerate(edges):
            if edge["child"] == current and index not in visited:
                visit(edge["parent"], [*reverse_path, edge], visited | {index})

    visit(enemy, [], set())
    return details


def _detail_text(detail: dict[str, Any], translate: Any) -> str:
    text = (
        f"第{detail['act']}幕{detail['map_name']}的{detail['category_name']}，"
        + detail["encounter_name"]
        + "遭遇：初始敌人为"
        + _rosters(detail, translate)
    )
    for edge in detail["generation_path"]:
        text += (
            "；"
            + _zh(edge["parent"], translate)
            + "通过"
            + MECHANISMS[edge["mechanism"]]
            + "产生"
            + _zh(edge["child"], translate)
        )
    return text + "。"


def enemy_record(monster_id: str) -> dict[str, Any]:
    """按需生成完整逆索引中任一敌人；支持生产驼峰名和下划线标识，不落盘。"""
    catalog = _catalog()
    translate = _translator(catalog)
    maps = {m["id"]: m for m in catalog["maps"]}
    universe = catalog["combat_origin_graph"]["enemy_maps"]
    candidates = [
        e
        for e in universe
        if monster_id.casefold() in {e.casefold(), old.snake(e).casefold()}
    ]
    if len(candidates) != 1:
        raise ValueError(f"敌人不在完整生产来源索引中：{monster_id}")
    enemy = candidates[0]
    enemy_name = _zh(enemy, translate)
    rows = catalog["enemy_locations"].get(enemy, [])
    graph_edges = catalog["combat_origin_graph"]["edges"]
    ancestors = {enemy}
    while True:
        expanded = ancestors | {
            e["parent"] for e in graph_edges if e["child"] in ancestors
        }
        if expanded == ancestors:
            break
        ancestors = expanded
    details = _encounter_details(enemy, catalog, translate)
    contexts = {(r["map"], r["category"]) for r in details}
    places = "；".join(
        f"第{maps[key]['act']}幕{_zh(maps[key]['name'], translate)}的{old.LABELS[kind]}"
        for key, kind in sorted(contexts)
    )
    facts = [
        (
            enemy_name + "的出现位置与分类",
            enemy_name + "可出现在" + places + "。",
        )
    ]
    for index, detail in enumerate(details, 1):
        facts.append(
            (
                enemy_name + f"的第{index}种遭遇及其出现方式",
                _detail_text(detail, translate),
            )
        )
    incoming = [edge for edge in graph_edges if edge["child"] == enemy]
    generation = "；".join(
        _zh(e["parent"], translate) + "通过" + MECHANISMS[e["mechanism"]] + "产生该敌人"
        for e in incoming
    )
    facts.append(
        (
            enemy_name + "的战斗内生成途径",
            (generation + "。")
            if incoming
            else "该敌人从遭遇初始编组直接进入战斗，没有战斗内生成来源。",
        )
    )
    if enemy == "Nibbit":
        facts.append(
            (
                "小啃兽的弱小与强大遭遇变化",
                "小啃兽的弱小遭遇为1只，强大遭遇为2只；数量增加1只，变为原来的2倍。",
            )
        )
    absent = [
        f"仅在第{m['act']}幕{_zh(m['name'], translate)}的{old.LABELS[kind]}"
        for m in maps.values()
        for kind in ("weak", "strong", "elite", "boss")
        if (m["id"], kind) not in contexts
    ]
    exam = [
        _choice(
            "哪份作战记录符合" + enemy_name + "的全部出现分类？",
            places,
            absent[:3],
            sorted(universe).index(enemy) % 4,
        )
    ]
    if enemy == "Nibbit":
        exam.append(
            {
                "question": "分别进入一次含小啃兽的弱小遭遇和强大遭遇，开战时总共出现几只小啃兽？",
                "answer": 3,
            }
        )
    refs = [s for m in maps.values() for s in m["sources"]]
    refs.extend(s for detail in details for s in detail["sources"])
    refs.extend(s for edge in graph_edges for s in edge["sources"])
    return _record(
        "world/enemy/" + old.snake(enemy).lower(),
        "enemy_locations",
        enemy_name + "的出现位置",
        facts,
        exam,
        refs,
        enemy_id=enemy,
        initial_member=bool(rows),
        generation_ancestors=sorted(ancestors),
        encounter_details=details,
        source_status="source_checked",
    )


def build_records() -> list[dict[str, Any]]:
    """四张地图、三个代表敌人、两篇分配规则；无写盘和模型调用。"""
    catalog = _catalog()
    translate = _translator(catalog)
    maps = {m["id"]: m for m in catalog["maps"]}
    all_map_refs = [s for m in maps.values() for s in m["sources"]]
    graph_refs = [
        s for e in catalog["combat_origin_graph"]["edges"] for s in e["sources"]
    ]
    records = []
    for item in maps.values():
        title = f"第{item['act']}幕{_zh(item['name'], translate)}"
        facts = [
            (
                title + "的随机事件",
                "随机事件候选共"
                + str(len(item["events"]))
                + "项："
                + "、".join(_zh(e["name"], translate) for e in item["events"])
                + "；事件还按生命、金币、药水和牌组条件筛选。",
            )
        ]
        refs = [*all_map_refs, *graph_refs, *old.event_pool_chain_sources()]
        for kind, entries in item["encounters"].items():
            facts.append(
                (
                    title + "的" + old.LABELS[kind],
                    old.LABELS[kind]
                    + f"共{len(entries)}种："
                    + "；".join(_entry(e, translate) for e in entries)
                    + "。",
                )
            )
            refs.extend(s for e in entries for s in e["sources"])
        fights = item["event_battles"]
        facts.append(
            (
                title + "的事件战斗",
                "事件自带战斗："
                + ("；".join(_entry(f, translate) for f in fights) or "无")
                + "。按事件来源单列，不占普通、精英或首领池。",
            )
        )
        refs.extend(s for f in fights for s in f["sources"])
        refs.extend(s for e in item["events"] for s in e["sources"])
        exclusive = item["exclusive_enemies"]
        facts.append(
            (
                title + "的专属敌人",
                "本图专属敌人共"
                + str(len(exclusive))
                + "种："
                + "、".join(_zh(e["enemy"], translate) for e in exclusive)
                + "。这些敌人只在本图出现，包括开战时出现、战斗中召唤或死亡后生成的敌人，每种敌人分别计数。",
            )
        )
        facts.append(
            (
                title + "的先古候选",
                "先古自身候选："
                + "、".join(_zh(a, translate) for a in item["ancients"])
                + (
                    "；达弗在第二、三幕之间只分配一次，本图可能获得该共享候选"
                    if item["act"] > 1
                    else ""
                )
                + "。先古与随机事件分开统计。",
            )
        )
        counts = {k: len(v) for k, v in item["encounters"].items()}
        facts.append(
            (
                title + "的普通遭遇数量计算",
                f"弱小{counts['weak']}种、强大{counts['strong']}种，合计{counts['weak'] + counts['strong']}种普通遭遇；强大比弱小多{counts['strong'] - counts['weak']}种。",
            )
        )
        records.append(
            _record(
                "world/map/" + item["id"],
                "map_contents",
                title + "的内容",
                facts,
                [
                    {
                        "question": title + "的普通战斗池与精英池合计包含几种遭遇？",
                        "answer": counts["weak"] + counts["strong"] + counts["elite"],
                    },
                    {
                        "question": title
                        + "列出全部普通、精英和首领遭遇后，总数是多少？",
                        "answer": sum(counts.values()),
                    },
                ],
                refs,
                map_id=item["id"],
                counts=counts,
            )
        )
    records.extend(enemy_record(enemy) for enemy in PREVIEW_ENEMIES)
    refs = _rule_sources(catalog)
    facts = [
        (
            "每幕普通战斗的强弱分段",
            "第一幕密林和暗港前3场普通弱小，第4场起强大；第二幕巢穴和第三幕荣耀前2场普通弱小，第3场起强大。进阶不改变这组场数。",
        ),
        (
            "普通战斗计数与换幕",
            "按本幕进入普通战斗的次数计数，战斗开始就计数；不按楼层或敌人数计数。精英、首领和事件自带战斗不消耗普通计数；问号变成普通战斗则消耗一次。换幕后普通与精英计数各自清零。",
        ),
        (
            "前若干场普通战斗的分组计算",
            "本幕前4、5、6场普通战斗中：第一幕的弱小均为3场，强大依次为1、2、3场；第二和第三幕的弱小均为2场，强大依次为2、3、4场。",
        ),
        (
            "预定普通遭遇取完后的规则",
            "三幕预定普通遭遇场数分别为15、14、13场，按预先排好的顺序取遭遇；取完后从开头重新取，开头的弱小战斗会再次出现。",
        ),
    ]
    records.append(
        _record(
            "world/rule/distribution",
            "encounter_rules",
            "普通战斗的强弱分配与计数",
            facts,
            [
                {
                    "question": "第二幕共进入7场普通战斗，另有2场精英和1场事件自带战斗，普通战斗中强大的有几场？",
                    "answer": 5,
                },
                {
                    "question": "第一幕共进入8场普通战斗，弱小与强大两类的场数相差多少？",
                    "answer": 2,
                },
                _choice(
                    "第三幕首场战斗前，上一幕已进入9场普通战斗；当前幕第一场普通属于哪类？",
                    "弱小普通战斗",
                    ["强大普通战斗", "精英战斗", "首领战斗"],
                    2,
                ),
            ],
            refs,
        )
    )
    facts = [
        (
            "普通遭遇袋的抽取和补充",
            "弱小与强大分别使用等权、不放回抽取袋；袋空后补回该类完整池。弱小转强大时另建袋，并保留上一遭遇作相邻筛选。一个袋轮次内同遭遇不重复，补满后可以再次出现。",
        ),
        (
            "相邻遭遇的重复限制",
            "优先避免与上一场同名或共享敌人标签的遭遇；剩余遭遇全部不合要求时，不再限制相邻遭遇。每次只取走最终选中的一项，其余项继续留在袋内。",
        ),
        (
            "精英遭遇顺序和首领选择",
            "精英预定遭遇场数为15场，按单独预先排好的顺序取遭遇，也使用袋空补满及相邻筛选；取完后从开头重新取。本幕首领提前从候选中等概率选定，同一首领房间的敌人身份固定。进阶10第三幕有两场不同首领，第二场从排除第一场后的候选中选择。",
        ),
        (
            "首领候选数的变化计算",
            "四张地图各有3种首领候选。进阶10第三幕选完第一首领，第二首领剩2种候选，比原池少1种。",
        ),
    ]
    records.append(
        _record(
            "world/rule/draw",
            "encounter_rules",
            "遭遇抽取、相邻筛选和首领选择",
            facts,
            [
                _choice(
                    "同类遭遇袋还有条目，但它们都与上一场共享标签，此时如何生成下一遭遇？",
                    "从剩余遭遇中选择，不再限制相邻标签",
                    ["立即补满并丢弃剩余项", "禁止再生成本类遭遇", "从首领池借用一项"],
                    1,
                ),
                {
                    "question": "进阶10第三幕的两场首领总共有多少种不同的有序配对？",
                    "answer": 6,
                },
            ],
            [*refs, *all_map_refs],
        )
    )
    return records


def build_full_records() -> list[dict[str, Any]]:
    """完整107种敌人、四图、两篇规则；仅返回内存记录，不写产物。"""
    catalog = _catalog()
    enemies = [
        enemy_record(enemy) for enemy in catalog["combat_origin_graph"]["enemy_maps"]
    ]
    return enemies + [r for r in build_records() if r["category"] != "enemy_locations"]


@cache
def _runtime_checks() -> dict[str, Any]:
    """CPU 实际进房；队列仅内存比对，不返回未来顺序或随机数游标。"""
    catalog = _catalog()
    maps = {m["id"]: m for m in catalog["maps"]}
    runs = []
    observed_maps: set[str] = set()
    seen_encounters: set[str] = set()
    actual_samples: list[dict[str, Any]] = []
    map_samples: list[dict[str, Any]] = []
    rule_samples: list[dict[str, Any]] = []

    def note(
        actual: dict[str, Any],
        item: dict[str, Any],
        kind: str,
        seed: int,
        ascension: int,
    ) -> None:
        entry = next(
            e for e in item["encounters"][kind] if e["id"] == actual["encounter"]
        )
        assert actual["enemies"] in entry["rosters"]
        actual_samples.append(
            {
                "seed": seed,
                "ascension": ascension,
                "act": item["act"],
                "map": item["id"],
                "category": kind,
                "encounter": actual["encounter"],
                "enemies": actual["enemies"],
                "passed": True,
            }
        )

    for seed in range(20, 25):
        for ascension in (0, 10):
            env = sim_env.SpireEnv().reset(
                seed, ascension=ascension, mode="agent", game_version="v0.111.0"
            )
            assert env.game_version == "v0.111.0" and env.neow_start
            rm = env.rm
            assert rm is not None
            queues = rm.generated_rooms()
            entries = 0
            for act, key in enumerate((rm.act1, "hive", "glory"), 1):
                observed_maps.add(key)
                item, queue = maps[key], queues[act - 1]
                assert set(queue["events_shuffled"]) == {
                    e["python_name"] for e in item["configured_events"]
                }
                assert len(queue["normal"]) == item["normal_queue_length"]
                old.validate_bags(queue["normal"], item)
                old.validate_bags(queue["elite"], item, elite=True)
                map_samples.append(
                    {
                        "seed": seed,
                        "ascension": ascension,
                        "map": key,
                        "configured_event_pool_exact": True,
                        "normal_queue_length_exact": True,
                        "actual": {
                            "configured_events": sorted(set(queue["events_shuffled"])),
                            "normal_length": len(queue["normal"]),
                        },
                        "expected": {
                            "configured_events": sorted(
                                e["python_name"] for e in item["configured_events"]
                            ),
                            "normal_length": item["normal_queue_length"],
                        },
                        "passed": True,
                    }
                )
                normal_categories = []
                for index in range(item["normal_queue_length"] + 1):
                    if index == 1:
                        elite = old.enter(rm, act, "elite", entries)
                        assert elite["encounter"] == queue["elite"][0]
                        elite_entry = next(
                            e
                            for e in item["encounters"]["elite"]
                            if e["id"] == elite["encounter"]
                        )
                        assert elite["enemies"] in elite_entry["rosters"]
                        seen_encounters.add(elite["encounter"])
                        note(elite, item, "elite", seed, ascension)
                        entries += 1
                    actual = old.enter(rm, act, "monster", entries)
                    ident = actual["encounter"]
                    assert ident == queue["normal"][index % len(queue["normal"])]
                    kind = (
                        "weak"
                        if index % len(queue["normal"]) < item["weak_first"]
                        else "strong"
                    )
                    entry = next(
                        e for e in item["encounters"][kind] if e["id"] == ident
                    )
                    assert actual["enemies"] in entry["rosters"]
                    seen_encounters.add(ident)
                    note(actual, item, kind, seed, ascension)
                    normal_categories.append(kind)
                    entries += 1
                boss = old.enter(rm, act, "boss", entries)
                assert boss["encounter"] == queue["boss"]
                repeated = old.enter(rm, act, "boss", entries + 1)
                assert repeated["encounter"] == boss["encounter"]
                note(boss, item, "boss", seed, ascension)
                note(repeated, item, "boss", seed, ascension)
                seen_encounters.add(boss["encounter"])
                boss_entry = next(
                    e
                    for e in item["encounters"]["boss"]
                    if e["id"] == boss["encounter"]
                )
                assert boss["enemies"] in boss_entry["rosters"]
                entries += 2
                second_distinct = None
                if act == 3 and ascension == 10:
                    other = old.enter(rm, act, "boss", entries + 2, second=True)
                    assert (
                        other["encounter"] == queue["second_boss"] != boss["encounter"]
                    )
                    seen_encounters.add(other["encounter"])
                    note(other, item, "boss", seed, ascension)
                    second_distinct = other["encounter"] != boss["encounter"]
                    entries += 1
                rule_samples.append(
                    {
                        "seed": seed,
                        "ascension": ascension,
                        "map": key,
                        "distribution_passed": True,
                        "draw_passed": True,
                        "normal_entries": item["normal_queue_length"] + 1,
                        "distribution_actual": {
                            "categories": normal_categories,
                            "normal_entries": len(normal_categories),
                            "elite_insertions": 1,
                            "wrap_category": normal_categories[-1],
                        },
                        "distribution_expected": {
                            "categories": ["weak"] * item["weak_first"]
                            + ["strong"]
                            * (item["normal_queue_length"] - item["weak_first"])
                            + ["weak"],
                            "normal_entries": item["normal_queue_length"] + 1,
                            "elite_insertions": 1,
                            "wrap_category": "weak",
                        },
                        "draw_actual": {
                            "normal_bag_valid": True,
                            "elite_bag_valid": True,
                            "boss_fixed": repeated["encounter"] == boss["encounter"],
                            "second_boss_distinct": second_distinct,
                        },
                        "draw_expected": {
                            "normal_bag_valid": True,
                            "elite_bag_valid": True,
                            "boss_fixed": True,
                            "second_boss_distinct": True
                            if act == 3 and ascension == 10
                            else None,
                        },
                    }
                )
            runs.append(
                {
                    "seed": seed,
                    "ascension": ascension,
                    "first_map": rm.act1,
                    "actual_entries": entries,
                }
            )
    assert observed_maps == set(maps), observed_maps
    return {
        "game_version": "v0.111.0",
        "seeds": list(range(20, 25)),
        "ascensions": [0, 10],
        "runs": runs,
        "observed_maps": sorted(observed_maps),
        "encounters_seen": sorted(seen_encounters),
        "actual_samples": actual_samples,
        "map_samples": map_samples,
        "rule_samples": rule_samples,
        "method": "SpireEnv正常先古建局；调试放置到原生房间父节点后实际移动。跳过结算，仅检查分配与编组，不构成完整通关。未来队列仅在内存断言，不输出顺序。",
        "not_runtime_checked": [
            "每种随机编组的逐一执行覆盖",
            "所有玩家状态下事件门槛",
            "战斗内生成边的逐一执行",
            "问号转普通与事件战斗计数隔离（本轮仅源码复核）",
        ],
    }


def _audit_sampling(records: list[dict[str, Any]]) -> dict[str, Any]:
    catalog = _catalog()
    runtime = _runtime_checks()
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)
        for ref in record["metadata"]["sources"]:
            lines = _production_lines(ref["path"])
            assert 1 <= ref["start_line"] <= ref["end_line"] <= len(lines)
            assert ref["quote"] == "\n".join(
                lines[ref["start_line"] - 1 : ref["end_line"]]
            )
        if record["category"] == "enemy_locations":
            for detail in record["metadata"]["encounter_details"]:
                row = next(
                    r
                    for r in catalog["enemy_locations"][detail["origin_enemy"]]
                    if (r["map"], r["category"], r.get("encounter", r.get("event")))
                    == (detail["map"], detail["category"], detail["encounter"])
                )
                assert detail["rosters"] == row["rosters"]
                path = detail["generation_path"]
                if path:
                    assert path[0]["parent"] == detail["origin_enemy"]
                    assert path[-1]["child"] == record["metadata"]["enemy_id"]
                    assert all(a["child"] == b["parent"] for a, b in pairwise(path))
    enemies = {r["metadata"]["enemy_id"]: r for r in by_category["enemy_locations"]}
    sampled_enemies: set[str] = set()
    sampled_variants: set[tuple[Any, ...]] = set()
    enemy_cases = 0
    cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in runtime["actual_samples"]:
        for enemy in set(sample["enemies"]):
            details = enemies[enemy]["metadata"]["encounter_details"]
            matched = next(
                d
                for d in details
                if d["source_kind"] == "initial"
                and d["map"] == sample["map"]
                and d["category"] == sample["category"]
                and d["encounter"] == sample["encounter"]
                and sample["enemies"] in d["rosters"]
            )
            cases["enemy_locations"].append(
                {
                    "category": "enemy_locations",
                    "record_id": enemies[enemy]["id"],
                    "seed": sample["seed"],
                    "ascension": sample["ascension"],
                    "actual": {
                        k: sample[k]
                        for k in ("map", "category", "encounter", "enemies")
                    },
                    "expected": {
                        "map": matched["map"],
                        "category": matched["category"],
                        "encounter": matched["encounter"],
                        "allowed_rosters": matched["rosters"],
                    },
                    "status": "passed",
                    "checks": 4,
                }
            )
            sampled_enemies.add(enemy)
            sampled_variants.add(
                (
                    enemy,
                    sample["map"],
                    sample["category"],
                    sample["encounter"],
                    tuple(sorted(sample["enemies"])),
                )
            )
            enemy_cases += 1
    total_variants = sum(
        len({tuple(sorted(roster)) for roster in detail["rosters"]})
        for r in enemies.values()
        for detail in r["metadata"]["encounter_details"]
    )
    categories: dict[str, dict[str, Any]] = {}
    for category, group in by_category.items():
        categories[category] = {
            "total_entities": len(group),
            "source_checked": len(group),
            "source_passed": len(group),
            "source_status": "source_checked",
            "source_denominator": "该类别全部文档；敌人文档逐条核对分类、编组、生成路径及源码片段",
        }
    categories["enemy_locations"].update(
        {
            "execution_sampled": len(sampled_enemies),
            "execution_passed": len(sampled_enemies),
            "execution_denominator": "至少一条初始来源在原生房间实际开战的不同敌人类型；不是该敌人的所有来源均执行",
            "execution_cases": enemy_cases,
            "execution_cases_passed": enemy_cases,
            "execution_case_denominator": "每次真实进房按出现的不同敌人类型各计一次初始来源匹配",
            "source_only_entities": sorted(set(enemies) - sampled_enemies),
            "source_detail_variants": total_variants,
            "execution_detail_variants": len(sampled_variants),
            "source_only_detail_variants": total_variants - len(sampled_variants),
            "detail_denominator": "每敌人、每来源路径、每遭遇的一种初始物种数量组合；不把槽位排列另计",
            "source_only_facts": ["所有战斗内生成路径", "未被抽中的初始编组变体"],
        }
    )
    categories["map_contents"].update(
        {
            "execution_sampled": len(runtime["observed_maps"]),
            "execution_passed": len(runtime["observed_maps"]),
            "execution_denominator": "抽查过事件配置池、普通长度和实际遭遇编组的不同地图；四张地图为总体",
            "execution_cases": len(runtime["map_samples"]),
            "execution_cases_passed": len(runtime["map_samples"]),
            "execution_case_denominator": "每个种子、进阶和幕组合计一次地图抽查",
            "source_only_entities": [],
            "source_only_facts": [
                "玩家状态下的事件出现门槛",
                "地图专属敌人的全部生成路径",
                "未实际抽到的遭遇及随机编组",
            ],
        }
    )
    categories["encounter_rules"].update(
        {
            "execution_sampled": 2,
            "execution_passed": 2,
            "execution_denominator": "有执行探针覆盖的规则主题：分段计数、抽取重复；总体为两篇主题文档",
            "execution_cases": len(runtime["rule_samples"]) * 2,
            "execution_cases_passed": len(runtime["rule_samples"]) * 2,
            "execution_case_denominator": "每个种子、进阶、幕和规则主题组合计一次；分段检查普通段界与回绕，抽取检查袋、首领固定及双首领",
            "source_only_entities": [],
            "source_only_facts": [
                "问号变成普通战斗的计数",
                "事件战斗的计数隔离",
                "正常完成一幕后的计数清零",
                "无合格候选时的兜底分支并非每次抽查都触发",
            ],
        }
    )
    for sample in runtime["map_samples"]:
        assert sample["actual"] == sample["expected"]
        cases["map_contents"].append(
            {
                "category": "map_contents",
                "record_id": "world/map/" + sample["map"],
                "seed": sample["seed"],
                "ascension": sample["ascension"],
                "actual": sample["actual"],
                "expected": sample["expected"],
                "status": "passed",
                "checks": 2,
            }
        )
    for sample in runtime["rule_samples"]:
        for key in ("distribution", "draw"):
            assert sample[key + "_actual"] == sample[key + "_expected"]
            cases["encounter_rules"].append(
                {
                    "category": "encounter_rules",
                    "record_id": "world/rule/" + key,
                    "seed": sample["seed"],
                    "ascension": sample["ascension"],
                    "map": sample["map"],
                    "actual": sample[key + "_actual"],
                    "expected": sample[key + "_expected"],
                    "status": "passed",
                    "checks": 4,
                }
            )
    for category, row in categories.items():
        record_ids = sorted({case["record_id"] for case in cases[category]})
        count = sum(case["checks"] for case in cases[category])
        assert len(record_ids) == row["execution_sampled"]
        row.update(
            {
                "status": "passed",
                "sampled_records": len(record_ids),
                "passed_records": len(record_ids),
                "checks": count,
                "passed_checks": count,
                "record_ids": record_ids,
                "cases": cases[category],
                "source_checked_records": row["source_checked"],
                "seeds": runtime["seeds"],
                "sampled_records_denominator": "被至少一个实际执行用例复核的不同文档实体；只定位源码的文档不计入",
                "checks_denominator": "cases中checks之和：敌人每例核对地图、分类、遭遇及编组四项；地图每例核对事件配置池和普通长度两项；规则每例核对actual所列四项",
                "execution_method": runtime["method"],
                "game_version": "v0.111.0",
            }
        )
    return categories


def audit_sampling() -> dict[str, Any]:
    """三类的源码核对与CPU执行抽样分开报告，不写数据文件。"""
    return _audit_sampling(build_full_records())


def inventory() -> dict[str, Any]:
    """全面事实清单与样例覆盖分母；独立报告三条口述及源码证据。"""
    catalog = _catalog()
    records = build_records()
    full_records = build_full_records()
    checks = _runtime_checks()
    total_enemies = len(catalog["combat_origin_graph"]["enemy_maps"])
    selected = set(PREVIEW_ENEMIES)
    all_encounters = {
        e["id"]
        for m in catalog["maps"]
        for entries in m["encounters"].values()
        for e in entries
    }
    oral = [
        {
            "claim": "第一幕前3普通弱、二三幕前2弱",
            "actual": "常规首轮相符；以本幕普通进入次数计数。三幕队列长度15、14、13，额外耗尽后回绕弱小段。",
            "result": "相符（首轮）",
            "evidence": _sources(_rule_sources(catalog)),
        },
        {
            "claim": "沙漏只第三幕首领",
            "actual": "永世沙漏只在第三幕荣耀首领遭遇；四图、允许事件和生产生成来源均无额外位置。",
            "result": "相符",
            "evidence": _sources(
                [s for m in catalog["maps"] for s in m["sources"]]
                + [
                    s
                    for r in catalog["enemy_locations"]["Aeonglass"]
                    for s in r["sources"]
                ]
            ),
        },
        {
            "claim": "小啃兽只第一幕密林弱",
            "actual": "幕和地图相符，分类不完整：密林弱小遭遇1只，强大遭遇2只。",
            "result": "有差异",
            "evidence": _sources(
                [s for r in catalog["enemy_locations"]["Nibbit"] for s in r["sources"]]
            ),
        },
    ]
    return {
        **catalog,
        "oral_checks": oral,
        "runtime_checks": checks,
        "audit_sampling": _audit_sampling(full_records),
        "full_coverage": {
            category: {
                "records": sum(r["category"] == category for r in full_records),
                "source_status": "source_checked",
            }
            for category in ("enemy_locations", "map_contents", "encounter_rules")
        },
        "excluded_events": list(sim_env.EXCLUDED_EVENT_IDS),
        "exclusion_source": _sources([_exclusion_source()])[0],
        "scope": "完整生产池、初始编组及战斗内生成来源闭包；build_records返回九篇预览，build_full_records返回全部113篇。事件候选按统一排除名单和允许幕筛选；玩家状态门槛另做源码核对。",
        "coverage": {
            "map_documents": {"selected": 4, "total": 4, "denominator": "四张地图"},
            "enemy_documents": {
                "selected": len(selected),
                "total": total_enemies,
                "denominator": "初始成员及生产生成来源闭包中的不同敌人类型",
                "uncovered": sorted(
                    set(catalog["combat_origin_graph"]["enemy_maps"]) - selected
                ),
            },
            "encounter_combinations_in_map_documents": {
                "selected": len(all_encounters),
                "total": len(all_encounters),
                "denominator": "四图生产遭遇标识；编组完整列举，槽位排列不重复展示",
            },
            "runtime_encounters": {
                "selected": len(set(checks["encounters_seen"]) & all_encounters),
                "total": len(all_encounters),
                "uncovered": sorted(all_encounters - set(checks["encounters_seen"])),
                "denominator": "四图生产遭遇标识；抽样执行不等同全部随机编组执行",
            },
            "rule_documents": {
                "selected": 2,
                "total": 2,
                "denominator": "本轮分段计数及抽取重复两主题",
            },
            "training_qa": sum(len(r["qa"]) for r in records),
            "exam": sum(len(r["exam"]) for r in records),
        },
        "category_estimates": {
            "enemy_locations": {
                "total_entities": total_enemies,
                "full_estimate_qa": sum(
                    len(r["qa"])
                    for r in full_records
                    if r["category"] == "enemy_locations"
                ),
                "full_estimate_exam": sum(
                    len(r["exam"])
                    for r in full_records
                    if r["category"] == "enemy_locations"
                ),
                "method": "位置汇总、每条遭遇来源、生成方式各为独立事实；每事实三问法，小啃兽另有数量变化组。全量计数来自内存记录，无产物写入。",
            },
            "map_contents": {
                "total_entities": 4,
                "full_estimate_qa": sum(
                    len(r["qa"]) for r in records if r["category"] == "map_contents"
                ),
                "full_estimate_exam": 8,
            },
            "encounter_rules": {
                "total_entities": 2,
                "full_estimate_qa": sum(
                    len(r["qa"]) for r in records if r["category"] == "encounter_rules"
                ),
                "full_estimate_exam": 5,
            },
        },
        "uncovered": [
            "预览之外的104种敌人只由build_full_records返回（见enemy_documents.uncovered）",
            "每种事件的选项、玩家状态门槛与结果",
            "随机编组概率、完整槽位排列和所有随机分支执行",
            "敌人生命、伤害和行为树",
            "地图几何、路线与房型计数",
        ],
        "estimate": {
            "method": "敌人位置每类型一篇、地图每图一篇、规则两篇；全量接口返回内存记录，不写数据产物。",
            "on_demand_generator": "datagen.knowledge.structure.world.enemy_record",
            "full_documents": total_enemies + 4 + 2,
            "preview_documents": len(records),
        },
    }
