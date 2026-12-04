"""v0.111.0 全量机制材料，只读源码及 full 已审数值缓存，不运行游戏或模型。

调用：build_materials() / prepare_materials() -> lean 兼容 list；
entity_material("cards", "BASH") -> 单项；inventory(materials) -> 计数及 >35KB 清单。
可选 ids={"cards": ["BASH"]} 缩小范围，未知类别/实体立即失败。
无 CLI 导出和写盘副作用，尤其不写 full/full_v1。

统一 schema：entity_id/category/name_zh/name_en/description/facts/evidence/
check_catalog/rule_seeds/notes，以及 descriptions/referenced_names/scenario_hint/
short_answer_count/common_fixture_cards。跨类别身份用(category, entity_id)，
BYRDPIP及PAELS_LEGION各有两个类别，不能放进同一个按ID索引的lean批次。
description 为 full.description 的中文基础及升级效果；
facts 按 base/upgraded 存已审参数（POD 基数不冒充实际伤害）。证据含原文件闭区间
行号、文件 SHA256、版本/父作用域信息，可由 verify_evidence 重建并逐字校验code。
check_catalog 与 rule_seeds 初始为空，不冒充已执行检查；scenario_hint 可直接
供 auto_checks.bind_checks 合并 inline spec。用 {"materials": rows,
"auto_checks": True} 交给 lean_pipeline.prompt，绑定后再 validate_draft。

精简边界：保留实体实现、注册、版本覆盖、实体引用的局部 helper、延迟效果分支
及实体专用公共规则，不递归复制通用伤害/抽牌/状态分发的整个调用图。公共调用
边界记录在 notes；Osty入口、零格挡快照顺序、随机端点和状态持续时间按实际引用
补齐公共证据。相邻已选代码仅在token完全等价时合并，保留全部证据；超过35KB只报告。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from collections.abc import Collection, Mapping
from functools import cache
from typing import Any

from datagen.knowledge import full, full_items, source
from datagen.knowledge import full_source as fs
from datagen.knowledge.material_dependencies import names_and_dependencies

Record = dict[str, Any]
ROOT = source.ROOT
VERSION = "v0.111.0"
COUNTS = {"cards": 595, "relics": 298, "potions": 64, "monsters": 116}
SOFT_LIMIT_BYTES = 35_000
SCHEMA_VERSION = "mechanism_materials_v1"
_ALIASES = {
    "card": "cards",
    "relic": "relics",
    "potion": "potions",
    "monster": "monsters",
    "creatures": "monsters",
}
# 这些入口只负责共享的结算/调度；实体材料不复制它们的跨实体调用图。
_PUBLIC_HELPERS = re.compile(
    r"^(?:play_|current_card_|resolving_card_|should_owner_death_trigger_fatal|"
    r"fatal_with$|is_osty_attack$|gain_block_player_unpowered$|"
    r"effective_weight$|resolve_random_branch$|owner_of_listener$|creature_ref_side$|"
    r"osty_dealer_ref$|deal_damage_from_osty_to_enemy$|side_gate_arms_skip$)"
)
_GENERIC = {
    "spec",
    "upgrade",
    "spec_for",
    "all",
    "install_pool",
    "install_default_registry",
    "new",
    "default",
    "run",
    "specs",
    "card_pod_for",
    "v0111_spec",
    "v0111_upgrade_delta",
}
_RULE_PATHS = tuple(
    source.CORE + name
    for name in (
        "hooks.rs",
        "combat_loop.rs",
        "card_effects.rs",
        "damage.rs",
        "runstate.rs",
        "monster_power_effects.rs",
        "enemy_death_effects.rs",
    )
)


def _category(category: str) -> str:
    category = _ALIASES.get(category, category)
    if category not in COUNTS:
        raise KeyError(category)
    return category


@cache
def _catalog(path: str) -> dict[str, list[tuple[int, int]]]:
    return fs._catalog(path)


@cache
def _items() -> dict[tuple[str, str], Record]:
    # full_items 校验观测/审计版本及整个生产源码指纹（含登记补丁）。
    return {(row["category"], row["id"]): row for row in full_items.load_records()}


@cache
def _creatures() -> dict[str, Record]:
    from datagen.knowledge.full_monsters import inventory

    return {row["id"]: row for row in inventory()["entries"]}


@cache
def _names() -> dict[str, Record]:
    # 复用原有交叉名称识别及随机分支公共依赖，避免对1073项重复读五个数据库。
    ids = [
        ident
        for category in (*COUNTS, "powers")
        for ident in (
            fs.entity_ids(category)
            if category in COUNTS
            else [
                row["id"]
                for row in json.loads(
                    (ROOT / f"gamedb/{VERSION}/powers.json").read_text()
                )
            ]
        )
    ]
    probe: Record = {"evidence": [{"code": " ".join(ids)}]}
    names_and_dependencies(probe)
    return probe["referenced_names"]


def _identifiers(code: str) -> set[str]:
    return {token.text for token in source._tokens(code) if token.kind == "code"}


def _canonical(token: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z][a-z])", "_", token).upper()


@cache
def _helper_index() -> dict[str, tuple[tuple[str, str], ...]]:
    """非公共实体代码的函数/常量索引；解析过的生产目录不含测试与未来角色。"""
    paths = set()
    for directory in ("cards", "monsters", "potions/dispatch"):
        for path in (ROOT / source.CONTENT / directory).rglob("*.rs"):
            if "fool" in path.parts or path.stem in {
                "tests",
                "prelude",
                "spec_index",
                "pool_order_generated",
                "types",
                "specs",
            }:
                continue
            paths.add(path.relative_to(ROOT).as_posix())
    paths.add(source.CORE + "relic_effects/helpers.rs")
    out: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(paths):
        for key in _catalog(path):
            kind, name = key.split(":", 1)
            if (
                kind in {"fn", "const"}
                and name not in _GENERIC
                and not re.search(
                    r"(?:^|_)(?:SPECS|POOL|POOL_V0111|POOL_V0113|ORDER)$", name
                )
                and not fs._excluded(name)
            ):
                out.setdefault(name, []).append((path, key))
    return {key: tuple(value) for key, value in out.items()}


@cache
def _public_index() -> dict[tuple[str, str], tuple[Record, ...]]:
    """只索引完整实体 match arm；避免复制巨型 hooks/combat_loop 全函数。"""
    out: dict[tuple[str, str], list[Record]] = {}
    for path in _RULE_PATHS:
        if not (ROOT / path).is_file():
            continue
        for key in _catalog(path):
            if not key.startswith("fn:") or fs._excluded(key[3:]):
                continue
            for pattern, a, b in fs._arms(path, key):
                refs = re.findall(r"\b(CardId|PowerKind|MonsterKind)::(\w+)", pattern)
                if not refs:
                    continue
                guard = re.search(r"\bif\b", pattern)
                truth = (
                    fs._truth(pattern[guard.end() :], {"v0111": True, "v0113": False})
                    if guard
                    else None
                )
                if truth is False:
                    continue
                row = fs._offset_record(path, a, b, parent=key)
                if truth is True and guard:
                    row["code"] = row["code"].replace(
                        pattern, pattern[: guard.start()].rstrip(), 1
                    )
                    row["code_sha256"] = hashlib.sha256(
                        row["code"].encode()
                    ).hexdigest()
                for ref in refs:
                    out.setdefault(ref, []).append(row)
    return {key: tuple(value) for key, value in out.items()}


def _variant(category: str, ident: str, rows: list[Record]) -> str:
    enum = {
        "cards": "CardId",
        "relics": "RelicId",
        "potions": "PotionKind",
        "monsters": "MonsterKind",
    }[category]
    if category == "monsters":
        return _creatures()[ident]["variant"]
    for row in rows:
        found = re.search(r"\bid:\s*" + enum + r"::(\w+)", row["code"])
        if found:
            return found[1]
    return "".join(word.title() for word in ident.split("_"))


def _supplement(category: str, ident: str, rows: list[Record]) -> list[Record]:
    rows = fs._dedup([_closed_record(row) for row in rows])
    variant = _variant(category, ident, rows)
    if category == "cards":
        # 四个 core starter 的 content 文件只有 spec，无 on-play 实现。
        rows += [
            row
            for row in fs._registrations(
                source.CORE + "card_effects.rs", "CardId", variant
            )
            if "as PlayCardFn" in row["code"]
        ]
        # 普通factory(CardId, ...)不是dispatch注册，不能当作实体实现材料。
    enum = {"cards": "CardId", "monsters": "MonsterKind"}.get(category)
    if enum:
        rows += [dict(row) for row in _public_index().get((enum, variant), ())]
    # 能力牌的效果通常在公共钩子里；只补同名能力，不展开所有施加过的状态。
    if category == "cards":
        primary = variant.removesuffix("Card").removesuffix("Status")
        rows += [dict(row) for row in _public_index().get(("PowerKind", primary), ())]
    if category == "monsters":
        # 出生能力的死亡/复活/召唤回调在 content 全局注册表。
        code = "\n".join(row["code"] for row in rows)
        for power in sorted(set(re.findall(r"PowerKind::(\w+)", code))):
            rows += fs._registrations(
                source.CONTENT + "cards/dispatch.rs", "PowerKind", power
            )
        if "RandomBranch" in code or "random_branch" in code:
            rows += [
                fs._symbol(source.CORE + "monster_ai.rs", "fn:" + name)
                for name in ("effective_weight", "resolve_random_branch")
            ]
            rows += [
                fs._symbol(source.CORE + "monster_ai.rs", key)
                for key in ("struct:WeightedBranch", "enum:MoveRepeatType")
            ]
    return _dependencies(rows, ident)


@cache
def _statement_span(path: str, symbol: str, first: str, last_call: str) -> Record:
    """完整函数内从语义锚点取到指定调用的结尾；保留原行号及父函数。"""
    spans = _catalog(path)[symbol]
    if len(spans) != 1:
        raise ValueError(f"父定义不唯一：{path}:{symbol}")
    text = fs._text(path)
    offsets = fs._line_offsets(path)
    low, high = offsets[spans[0][0] - 1], offsets[spans[0][1]]
    start = text.find(first, low, high)
    stop = text.find(last_call, start, high)
    if start < 0 or stop < 0:
        raise ValueError(f"缺少必要调用时序锚点：{symbol}/{first}/{last_call}")
    opening = text.find("(", stop, high)
    tokens, pairs, starts = fs._lex(path)
    index = starts.index(opening)
    end = tokens[pairs[index]].end
    if end < len(text) and text[end] == ";":
        end += 1
    row = fs._offset_record(
        path,
        start,
        end,
        parent=symbol,
        kind="ordered_statements",
        note="完整调用语句及其原始顺序；仅覆盖所示阶段，未展开其他公共规则。",
    )
    return _closed_record(row)


@cache
def _rng_method(owner: str, name: str) -> Record:
    path = source.CORE + "dotnet_rng.rs"
    rows = [
        row
        for row in fs._units(path)
        if row["symbol"] == "fn:" + name
        and row.get("parent_signature") == "impl " + owner
    ]
    if len(rows) != 1:
        raise ValueError(f"RNG生产方法不唯一：{owner}::{name}")
    return rows[0]


@cache
def _random_endpoint_sources() -> tuple[Record, ...]:
    # 显式使用当前Rng的MegaRandom，不能误选同文件旧DotNetRandom::sample。
    path = source.CORE + "dotnet_rng.rs"
    return (
        fs._symbol(path, "struct:Rng"),
        _rng_method("Rng", "next_float_f32_max"),
        _rng_method("MegaRandom", "sample"),
        _rng_method("MegaRandom", "next_u64"),
    )


@cache
def _turn_end_block_sources() -> tuple[Record, ...]:
    core, hooks = source.CORE + "combat_loop.rs", source.CORE + "hooks.rs"
    rows = [
        _statement_span(
            core,
            "fn:end_player_turn_phase_one_after_auto_post_play_stampede",
            "state.combat_log.block_zero_at_turn_end =",
            "crate::run_when_all_hook(",
        )
    ]
    rows += [
        fs._symbol(hooks, key)
        for key in (
            "enum:TurnEndPass",
            "fn:dispatch_before_turn_end_pass",
            "fn:is_before_turn_end_early",
            "fn:dispatch_before_turn_end_seated",
            "fn:creature_power_amount_le",
            "fn:gain_block_creature",
        )
    ]
    rows += fs._entity_arms(hooks, "fn:before_turn_end", "PowerKind", "Plating")
    return tuple(rows)


@cache
def _duration_sources() -> tuple[Record, ...]:
    core, hooks = source.CORE + "combat_loop.rs", source.CORE + "hooks.rs"
    a = _catalog(hooks)["fn:dispatch_after_turn_end"][0][0]
    b = _catalog(hooks)["fn:dispatch_after_turn_end_seated"][0][1]
    rows = [
        _statement_span(
            core,
            "fn:enemy_turn_end",
            "clear_per_turn_card_vars(state);",
            "hooks::dispatch_after_turn_end_late(",
        ),
        fs._record(hooks, a, b),
        _statement_span(
            hooks,
            "fn:dispatch_after_turn_end_body",
            "if ctx.side == Side::Enemy {",
            "apply_effects(state, &effects)",
        ),
        fs._symbol(hooks, "fn:collect_on_turn_end_enemy_side"),
        fs._symbol(hooks, "const:ON_TURN_END_ENEMY_SIDE_KINDS"),
        _statement_span(
            hooks,
            "fn:iter_power_listeners",
            "let enemy_uids:",
            ".map(ListenerRef::Power)",
        ),
        fs._symbol(hooks, "fn:apply_effects"),
    ]
    rows += fs._entity_arms(
        hooks, "fn:on_turn_end_enemy_side", "PowerKind", "Vulnerable"
    )
    return tuple(rows)


@cache
def _duration_application_sources() -> tuple[Record, ...]:
    path = source.CORE + "card_effects.rs"
    return (
        fs._symbol(path, "fn:apply_power_to_creature"),
        _statement_span(
            path,
            "fn:apply_power_to_creature_inner",
            "state.powers.push(Power {",
            "state.creatures[creature_idx].powers.push(",
        ),
        fs._symbol(path, "fn:arm_skip_next_tick"),
        fs._symbol(path, "fn:target_is_player"),
        fs._symbol(path, "fn:side_gate_arms_skip"),
    )


def _closed_record(row: Record) -> Record:
    """行窗口可跨半个语法节点；只向外扩展，不删证据或补造括号。"""
    try:
        source._pairs(source._tokens(row["code"]))
        return row
    except ValueError:
        pass
    path = row["path"]
    tokens, pairs, _ = fs._lex(path)
    offsets = fs._line_offsets(path)
    first, last = row["start_line"], row["end_line"]
    while True:
        low, high = offsets[first - 1], offsets[last]
        linked = [
            pairs[i]
            for i, token in enumerate(tokens)
            if low <= token.start < high and i in pairs
        ]
        start = min([low] + [tokens[i].start for i in linked])
        stop = max([high] + [tokens[i].end for i in linked])
        text = fs._text(path)
        a, b = text.count("\n", 0, start) + 1, text.count("\n", 0, stop - 1) + 1
        if (a, b) == (first, last):
            break
        first, last = a, b
    result = fs._record(
        path,
        first,
        last,
        kind="production_fragment",
        parent=row.get("parent_signature", ""),
        note=f"所选行窗口{row['start_line']}—{row['end_line']}向外扩展到完整语法边界。",
    )
    source._pairs(source._tokens(result["code"]))
    return result


def _qualified_helpers(
    candidates: list[tuple[str, str]], name: str, code: str
) -> list[tuple[str, str]]:
    scored = []
    for path, key in candidates:
        modules = path.removesuffix(".rs").split("/")
        score = max(
            (
                n
                for n in range(1, min(4, len(modules)) + 1)
                if "::".join(modules[-n:] + [name]) in code
            ),
            default=0,
        )
        if score:
            scored.append((score, path, key))
    best = max((score for score, _, _ in scored), default=0)
    return [(path, key) for score, path, key in scored if score == best]


def _dependencies(rows: list[Record], ident: str) -> list[Record]:
    todo = list(rows)
    seen = {(row["path"], row["start_line"], row["end_line"]) for row in rows}
    public = (
        source.CORE + "card_effects.rs",
        source.CORE + "cards.rs",
        source.CORE + "hooks.rs",
    )
    index = _helper_index()
    while todo:
        row = todo.pop()
        names = _identifiers(row["code"])
        shared: list[Record] = []
        if "next_float_f32_max" in names:
            shared += _random_endpoint_sources()
        if "block_zero_at_turn_end" in names:
            shared += _turn_end_block_sources()
        if re.search(r"\bPowerKind::(?:Vulnerable|Weak|Frail)\b", row["code"]):
            shared += _duration_sources()
            if names & {"apply_power_to_creature", "apply_power_to_enemy"}:
                shared += _duration_application_sources()
            if "apply_power_to_enemy" in names:
                path = source.CORE + "card_effects.rs"
                shared += [
                    dict(_definition(path, a, b))
                    for a, b in _catalog(path)["fn:apply_power_to_enemy"]
                ]
        for dep in shared:
            identity = dep["path"], dep["start_line"], dep["end_line"]
            if identity not in seen:
                seen.add(identity)
                rows.append(dep)
                todo.append(dep)
        for name in sorted(names):
            if name in _GENERIC:
                continue
            candidates = list(index.get(name, ()))
            local = [
                (path, key)
                for path, key in candidates
                if path == row["path"]
                or path == row["path"].rsplit("/", 1)[0] + "/helpers.rs"
            ]
            if local:
                candidates = local
            elif len(candidates) > 1:
                # 同名 helper 必须由当前模块或显式模块路径定位，禁止随便取第一项。
                candidates = _qualified_helpers(candidates, name, row["code"])
            if _PUBLIC_HELPERS.search(name) or ident.lower() in name.lower():
                candidates += [
                    (path, "fn:" + name)
                    for path in public
                    if "fn:" + name in _catalog(path)
                ]
            for path, key in candidates:
                # 不由随机生成等公共接口遍历其他实体的全部工厂。
                if name.startswith("create_") and path != row["path"]:
                    continue
                for a, b in _catalog(path)[key]:
                    identity = path, a, b
                    if identity in seen:
                        continue
                    seen.add(identity)
                    dep = dict(_definition(path, a, b))
                    rows.append(dep)
                    todo.append(dep)
        # 钩子产生Effect值之后，保留相应执行分支，不能把队列描述当作已执行。
        for effect in sorted(set(re.findall(r"\bEffect::(\w+)", row["code"]))):
            for dep in _dispatch_arms("Effect", effect):
                identity = dep["path"], dep["start_line"], dep["end_line"]
                if identity not in seen:
                    seen.add(identity)
                    rows.append(dep)
                    todo.append(dep)
        # draw_then::after_draw/exhaust_then 的尾部才有实际效果，不只给注册调用。
        for tail in sorted(set(re.findall(r"DrawThen::(\w+)", row["code"]))):
            for dep in _dispatch_arms("DrawThen", tail):
                identity = dep["path"], dep["start_line"], dep["end_line"]
                if identity not in seen:
                    seen.add(identity)
                    rows.append(dep)
                    todo.append(dep)
    return fs._dedup(rows)


@cache
def _definition(path: str, first: int, last: int) -> Record:
    return fs._record(path, first, last, note="实体引用的必要 helper。")


@cache
def _dispatch_arms(enum: str, variant: str) -> tuple[Record, ...]:
    path, symbol = (
        (source.CORE + "hooks.rs", "fn:apply_effect")
        if enum == "Effect"
        else (source.CONTENT + "cards/draw_then.rs", "fn:run")
    )
    return tuple(fs._entity_arms(path, symbol, enum, variant))


@cache
def _merged_record(
    path: str, first: int, last: int, kind: str, parent: str, note: str
) -> Record:
    return fs._record(path, first, last, kind=kind, parent=parent, note=note)


def _merge_adjacent(rows: list[Record]) -> list[Record]:
    """只合并同作用域且中间全为空白的已选代码；归一化token必须逐个相同。"""
    merged: list[Record] = []
    for row in sorted(fs._dedup(rows), key=lambda r: (r["path"], r["start_line"])):
        if merged:
            prev = merged[-1]
            same_scope = (
                prev.get("parent_signature", ""),
                prev.get("unit_kind", "definition"),
            ) == (row.get("parent_signature", ""), row.get("unit_kind", "definition"))
            gap = (
                fs._body(row["path"], prev["end_line"] + 1, row["start_line"] - 1)
                if prev["path"] == row["path"]
                else "nonadjacent"
            )
            if same_scope and not gap.strip():
                notes = " ".join(
                    dict.fromkeys(
                        r.get("version_note", "")
                        .replace(
                            "目标 v0.111.0；本片段为去注释、去测试后的生产代码。", ""
                        )
                        .strip()
                        for r in (prev, row)
                    )
                )
                combined = _merged_record(
                    row["path"],
                    prev["start_line"],
                    row["end_line"],
                    prev.get("unit_kind", "definition"),
                    prev.get("parent_signature", ""),
                    notes,
                )
                actual = [t.text for t in source._tokens(_normalize(combined["code"]))]
                expected = [
                    t.text
                    for t in source._tokens(
                        _normalize(prev["code"]) + "\n" + _normalize(row["code"])
                    )
                ]
                if actual == expected:
                    merged[-1] = combined
                    continue
        merged.append(row)
    return merged


def _evidence(rows: list[Record], category: str, ident: str) -> list[Record]:
    out = []
    for index, row in enumerate(_merge_adjacent(rows), 1):
        # 重新从生产行区间固定版本，也将 material_dependencies 的补充纳入相同合同。
        item = {
            key: row[key]
            for key in (
                "path",
                "start_line",
                "end_line",
                "code",
                "unit_kind",
                "parent_signature",
            )
            if key in row
        }
        item["code"] = _normalize(item["code"])
        note = (
            row.get("version_note", "")
            .replace("目标 v0.111.0；本片段为去注释、去测试后的生产代码。", "")
            .replace("实体引用的必要 helper。", "")
            .strip()
        )
        if note:
            item["version_note"] = note
        if item.get("parent_signature") == "":
            item.pop("parent_signature")
        if item.get("unit_kind") in {"definition", "file"}:
            item.pop("unit_kind")
        item["id"] = f"{category}.{ident.lower()}.e{index}"
        item["sha256"] = fs._sha(item["path"])
        item["game_version"] = VERSION
        # 文件SHA与原行范围足以重建并逐字校验；不重复发送可由code计算的散列。
        out.append(item)
    return out


def _fixed_version_matches(code: str) -> str:
    """对纯GameVersion的match选v111分支；其他游戏条件不猜测。"""
    while True:
        tokens = source._tokens(code)
        pairs = source._pairs(tokens)
        changed = False
        for i, token in enumerate(tokens):
            if token.text != "match" or token.kind != "code":
                continue
            j = i + 1
            while j < len(tokens) and tokens[j].text != "{":
                if tokens[j].text in {"(", "["}:
                    j = pairs[j]
                j += 1
            if j == len(tokens):
                continue
            subject = "".join(t.text for t in tokens[i + 1 : j]).strip("()")
            if not re.fullmatch(
                r"(?:(?:state|self|rs|cs|run_state|combat_state)\.)?(?:game_version|version)",
                subject,
            ):
                continue
            segment = code[token.start : tokens[pairs[j]].end]
            arms = fs._match_spans(segment)
            outer = [
                arm
                for arm in arms
                if not any(a < arm[1] and b >= arm[2] for _, a, b, _ in arms)
            ]
            selected = None
            valid = True
            for pattern, _, stop, arrow in outer:
                if pattern == "_":
                    if selected is None:
                        selected = (
                            segment[arrow + 2 : stop].strip().removesuffix(",").strip()
                        )
                    continue
                variants = re.findall(r"(?:GameVersion|Self)::(V\d+_\d+_\d+)", pattern)
                if not variants or re.search(r"\bif\b", pattern):
                    valid = False
                    break
                if selected is None and "V0_111_0" in variants:
                    selected = (
                        segment[arrow + 2 : stop].strip().removesuffix(",").strip()
                    )
            if valid and selected is not None:
                code = code[: token.start] + selected + code[tokens[pairs[j]].end :]
                changed = True
                break
        if not changed:
            return code


@cache
def _normalize(code: str) -> str:
    code = fs._specialize(fs._prune_future(code))
    return source._compact(_fixed_version_matches(code))


@cache
def _rebuilt(path: str, first: int, last: int) -> str:
    return _normalize(fs._record(path, first, last)["code"])


def verify_evidence(evidence: Record) -> None:
    """核对文件SHA、原行范围及版本裁剪，逐字比较代码；来源变化立即报错。"""
    path = (ROOT / evidence["path"]).resolve()
    if not path.is_relative_to((ROOT / source.BASE).resolve()) or path.suffix != ".rs":
        raise ValueError("证据必须来自模拟器生产 Rust")
    if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["sha256"]:
        raise ValueError("证据文件 SHA256 已变化")
    if (
        evidence.get("code_sha256")
        and hashlib.sha256(evidence["code"].encode()).hexdigest()
        != evidence["code_sha256"]
    ):
        raise ValueError("证据 code SHA256 不符")
    rebuilt = _rebuilt(evidence["path"], evidence["start_line"], evidence["end_line"])
    if evidence["code"] == rebuilt:
        return
    # entity_sources 对 v111=true 的 match guard 会做局部删除；重跑同一语义提取。
    parent = evidence.get("parent_signature", "")
    if parent.startswith("fn:"):
        for pattern, a, b in fs._arms(evidence["path"], parent):
            row = fs._offset_record(evidence["path"], a, b, parent=parent)
            guard = re.search(r"\bif\b", pattern)
            if (
                guard
                and fs._truth(pattern[guard.end() :], {"v0111": True, "v0113": False})
                is True
            ):
                row["code"] = row["code"].replace(
                    pattern, pattern[: guard.start()].rstrip(), 1
                )
                if _normalize(row["code"]) == evidence["code"] and (
                    row["start_line"],
                    row["end_line"],
                ) == (evidence["start_line"], evidence["end_line"]):
                    return
    raise ValueError("证据代码不能从生产行范围重建")


@cache
def _common_fixture_cards() -> Record:
    result = {}
    for ident in ("DEFEND_IRONCLAD", "STRIKE_IRONCLAD", "ANGER"):
        row = _items()["cards", ident]
        values = full._facts(row)
        result[ident] = {
            "name_zh": row["name_zh"],
            "name_en": row["name_en"],
            "cost": values["base_cost"],
            "damage": values["base_damage"],
            "block": values["base_block"],
            "upgraded": False,
            "source": "full已审建牌基数；非本次执行结果",
        }
    return result


def _scenario(category: str, ident: str, entity: Record) -> Record:
    role = {
        "ironclad": "Ironclad",
        "silent": "Silent",
        "defect": "Defect",
        "regent": "Regent",
        "necrobinder": "Necrobinder",
    }.get(str(entity.get("character", "")).lower(), "Ironclad")
    relics = [ident] if category == "relics" else []
    if role == "Necrobinder" and "BOUND_PHYLACTERY" not in relics:
        relics.append("BOUND_PHYLACTERY")
    return {
        "game_version": VERSION,
        "seed": 20,
        "character": role,
        "deck": ([ident] if category == "cards" else []) + ["DEFEND_IRONCLAD", "ANGER"],
        "hp": 78,
        "max_hp": 80,
        "relics": relics,
        "potions": [ident] if category == "potions" else [],
        "encounter": "NIBBITS_WEAK",
        "monsters": [ident] if category == "monsters" else ["NIBBIT"],
        "ascension": 0,
    }


def entity_material(category: str, ident: str) -> Record:
    """返回可独立修改的 lean 材料；只抽取，不调用场景构造器。"""
    category, ident = _category(category), ident.upper()
    if ident not in fs.entity_ids(category):
        raise KeyError(f"未知 v0.111.0 实体：{category}/{ident}")
    entity = (
        _creatures()[ident] if category == "monsters" else _items()[category, ident]
    )
    rows = _supplement(category, ident, fs.entity_sources(category, ident))
    evidence = _evidence(rows, category, ident)
    facts: Record = {}
    notes: Record = {
        "game_version": VERSION,
        "schema": SCHEMA_VERSION,
        "verification": "仅源码复核；本次未执行检查",
        "verified_checks": 0,
        "public_boundary": "不展开通用结算调用图与全局卡池/规格索引；材料未给出的公共效果或候选池不能当作已知保证，证据不足判无法判断。",
    }
    if category == "monsters":
        descriptions = {
            "zhs": {
                "base": f"{entity['display_kind']}；生命、出生状态、行动及条件见生产代码。"
            },
            "eng": {
                "base": "Production creature; HP, spawn effects and AI are supplied as source evidence."
            },
        }
        notes["creature_scope"] = {
            key: entity[key]
            for key in ("display_kind", "status", "reason", "in_database")
        }
    else:
        descriptions = copy.deepcopy(entity["descriptions"])
        for variant in ("base", "upgraded") if entity.get("can_upgrade") else ("base",):
            facts[variant] = {
                key: value
                for key, value in full._facts(entity, variant).items()
                if key not in {"identity", "probe_executed_damage", "native_registered"}
            }
        facts["classification"] = {
            key: entity.get(key)
            for key in ("type", "rarity", "character", "can_upgrade")
            if entity.get(key) is not None
        }
        notes["facts_scope"] = (
            "full已审参数；base_damage/base_block为建牌基数，动态或条件效果只按源码判断。本次未把直接dispatch probe当成合法出牌实证。"
        )
        notes["description_source"] = {
            "path": f"gamedb/{VERSION}/{category}.json",
            "sha256": _data_sha(f"gamedb/{VERSION}/{category}.json"),
        }
        notes["description_omissions"] = entity["metadata"].get(
            "description_omissions", []
        )
        notes["numeric_sources"] = [
            {
                "path": f"gamedb/{VERSION}/{name}.json",
                "sha256": _data_sha(f"gamedb/{VERSION}/{name}.json"),
            }
            for name in ("engine_observations", "numeric_audit", "binding_observations")
        ]
        if ident == "SQUEEZE":
            notes["preview_discrepancy"] = entity["metadata"]["preview_discrepancy"]
    description = full.description({"descriptions": descriptions})
    if category == "cards" and entity.get("can_upgrade"):
        description += "\n升级：" + full.description(entity, variant="upgraded")
    code = "\n".join(row["code"] for row in evidence)
    names = _names()
    referenced = {_canonical(token) for token in _identifiers(code)} & names.keys()
    material: Record = {
        "entity_id": ident,
        "category": category,
        "name_zh": entity["name_zh"],
        "name_en": entity["name_en"],
        "description": description,
        "descriptions": descriptions,
        "facts": facts,
        "evidence": evidence,
        "check_catalog": [],
        "rule_seeds": [],
        "notes": notes,
        "referenced_names": {key: names[key] for key in sorted(referenced)},
        "scenario_hint": _scenario(category, ident, entity),
        "common_fixture_cards": _common_fixture_cards(),
        "short_answer_count": 2 if category in {"cards", "monsters"} else 1,
    }
    return copy.deepcopy(material)


@cache
def _data_sha(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def build_materials(ids: Mapping[str, Collection[str]] | None = None) -> list[Record]:
    """默认1073项；筛选只接受类别到ID集合的映射，保持生产清单顺序。"""
    selected: dict[str, set[str]] | None = None
    if ids is not None:
        selected = {}
        for category, values in ids.items():
            category = _category(category)
            if isinstance(values, str):
                raise TypeError("IDs必须是集合或列表，不能是字符串")
            wanted = {value.upper() for value in values}
            unknown = wanted - set(fs.entity_ids(category))
            if unknown:
                raise KeyError(f"未知实体：{category}/{sorted(unknown)}")
            selected.setdefault(category, set()).update(wanted)
    result = [
        entity_material(category, ident)
        for category in COUNTS
        for ident in fs.entity_ids(category)
        if selected is None or ident in selected.get(category, set())
    ]
    if selected is None and Counter(row["category"] for row in result) != COUNTS:
        raise ValueError("全量实体计数变化，须重新审计")
    return result


def prepare_materials(ids: Mapping[str, Collection[str]] | None = None) -> list[Record]:
    """build_materials 的同义接口，匹配 lean_materials 调用方式。"""
    return build_materials(ids)


def inventory(materials: list[Record]) -> Record:
    """紧凑 JSON UTF-8 实际字节；35KB为软限制，不截断/丢弃证据。"""
    sizes = [
        {
            "category": row["category"],
            "entity_id": row["entity_id"],
            "bytes": len(
                json.dumps(
                    row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ).encode()
            ),
            "evidence": len(row["evidence"]),
        }
        for row in materials
    ]
    return {
        "game_version": VERSION,
        "schema": SCHEMA_VERSION,
        "counts": dict(Counter(row["category"] for row in materials)),
        "total": len(materials),
        "soft_limit_bytes": SOFT_LIMIT_BYTES,
        "over_limit": [row for row in sizes if row["bytes"] > SOFT_LIMIT_BYTES],
        "max_bytes": max((row["bytes"] for row in sizes), default=0),
    }
