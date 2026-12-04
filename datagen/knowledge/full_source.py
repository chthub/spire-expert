"""v0.111.0 全量生产源码候选；不运行游戏、不调用模型、不写数据目录。

公开接口 entity_sources(category, id) 与 engine_documents(token_count)。
沿用 source 的词法清理、版本裁剪和行号语义；全量候选独立于历史样例审批。
未知实体或缺少真实生产实现时明确失败，inventory 显式登记不能分段的定义。
"""

from __future__ import annotations

import json
import re
from bisect import bisect_left
from collections.abc import Callable
from functools import cache, lru_cache
from hashlib import sha256
from typing import Any

from datagen.knowledge import source as s

Record = dict[str, Any]
MAX_ENGINE_TOKENS = 6000
VERSION = "v0.111.0"
_ALIASES = {
    "card": "cards",
    "relic": "relics",
    "potion": "potions",
    "monster": "monsters",
    "enemy": "monsters",
    "enemies": "monsters",
}


@cache
def _text(path: str) -> str:
    return s._file(path)


@cache
def _lines(path: str) -> list[str]:
    return _text(path).splitlines()


@cache
def _body(path: str, a: int, b: int) -> str:
    return "\n".join(_lines(path)[a - 1 : b])


@cache
def _lex(path: str) -> tuple[list[s.Token], dict[int, int], list[int]]:
    tokens = s._tokens(_text(path))
    return tokens, s._pairs(tokens), [t.start for t in tokens]


@cache
def _line_offsets(path: str) -> list[int]:
    offsets = [0]
    for line in _text(path).splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


@cache
def _catalog(path: str) -> dict[str, list[tuple[int, int]]]:
    return s._catalog(path)


@cache
def _sha(path: str) -> str:
    return sha256((s.ROOT / path).read_bytes()).hexdigest()


@lru_cache(maxsize=4)
def entity_ids(category: str) -> tuple[str, ...]:
    """实体枚举；怪物按事实代理生产116项（DB115及其明确漏项），保留全部别名。"""
    category = _ALIASES.get(category, category)
    if category not in {"cards", "relics", "potions", "monsters"}:
        raise KeyError(category)
    if category == "monsters":
        return tuple(_monster_aliases())
    rows = json.loads((s.ROOT / f"gamedb/{VERSION}/{category}.json").read_text())
    return tuple(row["id"] for row in rows)


@lru_cache(maxsize=1)
def _future_variants() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for enum, file in (
        ("CardId", "card_ids_generated.rs"),
        ("RelicId", "relic_ids_generated.rs"),
        ("PowerKind", "power_ids_generated.rs"),
    ):
        path = s.CORE + file
        out[enum] = set()
        for _, a, b in _arms(path, "fn:introduced_in"):
            code = _text(path)[a:b]
            if "GameVersion::V0_113_0" in code:
                out[enum].update(re.findall(r"Self::(\w+)", code))
    potion = _text(s.CORE + "potions.rs")
    match = re.search(r"pub const V0113_ONLY[^=]*=\s*\[(.*?)\];", potion, re.DOTALL)
    out["PotionKind"] = (
        set(re.findall(r"(?:Self|PotionKind)::(\w+)", match[1])) if match else set()
    )
    out["CharacterId"] = {"Fool"}
    return out


def _match_spans(code: str) -> list[tuple[str, int, int, int]]:
    """(模式, arm起点, arm终点, =>起点)，仅完整语法节点。"""
    ts = s._tokens(code)
    pairs = s._pairs(ts)
    out = []
    for k, token in enumerate(ts):
        if token.kind != "code" or token.text != "match":
            continue
        body = k + 1
        while body < len(ts) and ts[body].text != "{":
            if ts[body].text in {"(", "["}:
                body = pairs[body]
            body += 1
        if body == len(ts):
            continue
        end = pairs[body]
        i = body + 1
        while i < end:
            start = i
            while i < end and ts[i].text != "=>":
                if ts[i].text in {"(", "[", "{"}:
                    i = pairs[i]
                i += 1
            if i >= end:
                break
            arrow = ts[i].start
            pattern = code[ts[start].start : arrow].strip()
            i += 1
            if ts[i].text == "{":
                i = pairs[i] + 1
            else:
                while i < end and ts[i].text != ",":
                    if ts[i].text in {"(", "[", "{"}:
                        i = pairs[i]
                    i += 1
            if i < end and ts[i].text == ",":
                i += 1
            out.append((pattern, ts[start].start, ts[i - 1].end, arrow))
    return out


def _prune_future(code: str) -> str:
    future = _future_variants()
    all_names = set().union(*future.values())
    changes: list[tuple[int, int, str]] = []
    try:
        arms = _match_spans(code)
    except ValueError:
        return code
    for pattern, a, b, arrow in arms:
        guard = re.search(r"\bif\b", pattern)
        base = pattern[: guard.start()] if guard else pattern
        condition = pattern[guard.end() :] if guard else ""
        if condition and (
            _truth(condition, {}) is False
            or "crate::fool::AFTER_CARD_PLAYED_KINDS" in condition
        ):
            changes.append((a, b, ""))
            continue
        alternatives = base.split("|")
        kept = []
        for alt in alternatives:
            refs = re.findall(r"\b([A-Z]\w*)::(\w+)", alt)
            if refs and all(
                name in (future.get(enum.replace("RelicKind", "RelicId"), all_names))
                for enum, name in refs
            ):
                continue
            kept.append(alt)
        if len(kept) != len(alternatives):
            replacement = " | ".join(kept)
            if condition and _truth(condition, {}) is not True:
                replacement += " if " + condition
            changes.append((a, b, "") if not kept else (a, arrow, replacement + " "))
    # 删除外层 arm 时，无需再次处理其嵌套 arm。
    changes = [
        r
        for r in changes
        if not any(x[0] <= r[0] and x[1] >= r[1] and x != r for x in changes)
    ]
    for a, b, replacement in sorted(changes, reverse=True):
        code = code[:a] + replacement + code[b:]
    ts = s._tokens(code)
    pairs = s._pairs(ts)
    spans = []
    for i, token in enumerate(ts[:-2]):
        if token.text != "enum" or ts[i + 1].text not in future:
            continue
        names = future[ts[i + 1].text]
        j = i + 2
        while j < len(ts) and ts[j].text != "{":
            j += 1
        if j == len(ts):
            continue
        end = pairs[j]
        for k in range(j + 1, end):
            if ts[k].text in names and ts[k + 1].text == ",":
                spans.append((ts[k].start, ts[k + 1].end))
    # 生产注册/快速分发集合中的未来枚举元素同样不属于 v111。
    for i, token in enumerate(ts):
        if token.text != "[" or token.kind != "code":
            continue
        end = pairs[i]
        j = i + 1
        while j < end:
            start = j
            while j < end and ts[j].text != ",":
                if ts[j].text in {"(", "[", "{"}:
                    j = pairs[j]
                j += 1
            value = "".join(t.text for t in ts[start:j])
            match = re.fullmatch(
                r"(?:crate::)?(CardId|RelicId|RelicKind|PowerKind|PotionKind|CharacterId)::(\w+)",
                value,
            )
            if match and match[2] in future.get(
                match[1].replace("RelicKind", "RelicId"), set()
            ):
                stop = ts[j].end if j < end else ts[j - 1].end
                spans.append((ts[start].start, stop))
            j += 1
    for a, b in sorted(set(spans), reverse=True):
        code = code[:a] + code[b:]
    return code


def _truth(expr: str, bindings: dict[str, bool]) -> bool | None:
    """只求值纯版本叶子与布尔恒等式；未知游戏条件保持未知。"""
    ts = s._tokens(expr)
    if not ts:
        return None
    try:
        pairs = s._pairs(ts)
    except ValueError:
        return None
    if ts[0].text == "(" and pairs[0] == len(ts) - 1:
        return _truth(expr[ts[0].end : ts[-1].start], bindings)
    for op in ("||", "&&"):
        i = 0
        while i < len(ts):
            if ts[i].text in {"(", "[", "{"}:
                i = pairs[i] + 1
                continue
            if ts[i].text == op:
                left = _truth(expr[: ts[i].start], bindings)
                right = _truth(expr[ts[i].end :], bindings)
                if op == "&&":
                    return (
                        False
                        if False in (left, right)
                        else (True if left is right is True else None)
                    )
                return (
                    True
                    if True in (left, right)
                    else (False if left is right is False else None)
                )
            i += 1
    compact = "".join(t.text for t in ts)
    if compact in {"true", "false"}:
        return compact == "true"
    if compact in bindings:
        return bindings[compact]
    if compact.startswith("!"):
        value = _truth(expr[ts[0].end :], bindings)
        return None if value is None else not value
    future_comparison = re.fullmatch(
        r".+?(==|!=)(?:Some\()?((?:CardId|RelicId|PowerKind|PotionKind|CharacterId))::(\w+)\)?",
        compact,
    )
    if future_comparison and future_comparison[3] in _future_variants().get(
        future_comparison[2], set()
    ):
        return future_comparison[1] == "!="
    compact = re.sub(
        r"\b(?:self|rs|cs|run_state|combat_state)\.game_version",
        "state.game_version",
        compact,
    )
    compact = compact.replace("super::v0111::", "").replace("v0111::", "")
    return s._condition_value(compact)


def _constant_versions(code: str) -> str:
    pattern = re.compile(
        r"\b(?:(?:state|self|rs|cs|run_state|combat_state)\s*\.\s*game_version|game_version|version)\s*(?:>=|<=|==|!=|>|<)\s*(?:(?:sts2_core|crate)::)?GameVersion::V\d+_\d+_\d+"
    )
    literals = [(t.start, t.end) for t in s._tokens(code) if t.kind == "literal"]
    for match in reversed(list(pattern.finditer(code))):
        if any(a <= match.start() < b for a, b in literals):
            continue
        value = _truth(match[0], {})
        if value is not None:
            code = code[: match.start()] + str(value).lower() + code[match.end() :]
    return code


def _specialize(code: str) -> str:
    """复用历史裁剪，再补 self/rs 版本条件和纯版本局部布尔量。"""
    code, _ = s.specialize_v0111(code)
    code = _constant_versions(code)
    # native lib.rs 明确约定该标记仅由私有搜索根克隆设置，真实游戏恒为 false。
    code = re.sub(
        r"\b(?:player|state\.player|self\.player)\.deferred_draw_order\b(?!\s*=(?!=))",
        "false",
        code,
    )
    code = re.sub(r"(?m)^\s*pub deferred_draw_order: bool,\s*$", "", code)
    code = _strip_fool_calls(code)
    while True:
        ts = s._tokens(code)
        try:
            pairs = s._pairs(ts)
        except ValueError:
            return code
        bindings: dict[str, bool] = {}
        for m in re.finditer(r"\blet\s+(\w+)\s*=\s*(true|false)\s*;", code):
            value = _truth(m[2], {})
            if value is not None:
                bindings[m[1]] = value
        changed = False
        for i, token in enumerate(ts):
            if token.kind != "code" or token.text != "if":
                continue
            j = i + 1
            while j < len(ts) and ts[j].text != "{":
                if ts[j].text in {"(", "["}:
                    j = pairs[j]
                j += 1
            if j == len(ts):
                continue
            condition = code[ts[i + 1].start : ts[j].start]
            value = _truth(condition, bindings)
            if value is None:
                continue
            end = pairs[j]
            final = end
            alternative = ""
            if end + 1 < len(ts) and ts[end + 1].text == "else":
                k = end + 2
                if ts[k].text != "{":
                    continue
                final = pairs[k]
                alternative = code[ts[k].start : ts[final].end]
            replacement = code[ts[j].start : ts[end].end] if value else alternative
            tail = ts[final].end
            if value and (i == 0 or ts[i - 1].text in {"{", ";", "}"}):
                # 目标路径的无条件 early return 使该作用域后续代码不可达。
                k = j + 1
                returns = False
                while k < end:
                    if ts[k].text in {"(", "[", "{"}:
                        k = pairs[k] + 1
                        continue
                    if ts[k].text == "return":
                        returns = True
                        break
                    k += 1
                if returns:
                    enclosing = [
                        p for p in range(i) if ts[p].text == "{" and pairs[p] > final
                    ]
                    if enclosing:
                        tail = ts[pairs[enclosing[-1]]].start
            code = code[: token.start] + replacement + code[tail:]
            changed = True
            break
        if not changed:
            # 纯版本布尔 tail（例如 dowsing_strips_fights）也固定目标值。
            if any(t.text == "fn" for t in ts):
                body = next((j for j, t in enumerate(ts) if t.text == "{"), None)
                if body is not None and pairs[body] == len(ts) - 1:
                    expr = code[ts[body].end : ts[-1].start]
                    value = _truth(expr, bindings)
                    if value is not None:
                        return (
                            code[: ts[body].end]
                            + "\n    "
                            + str(value).lower()
                            + "\n"
                            + code[ts[-1].start :]
                        )
            return code


@lru_cache(maxsize=1)
def _fool_returns() -> dict[str, str]:
    path = s.CORE + "fool.rs"
    out = {}
    for key, spans in _catalog(path).items():
        if key.startswith("fn:") and len(spans) == 1:
            code = _body(path, *spans[0])
            header = code.split("{", 1)[0]
            out[key[3:]] = header.split("->", 1)[1].strip() if "->" in header else "()"
    return out


def _strip_fool_calls(code: str) -> str:
    """Fool 整个模块从 v0.113 才生效；只移除 unit 回调或固定 bool 谓词。"""
    ts = s._tokens(code)
    try:
        pairs = s._pairs(ts)
    except ValueError:
        return code
    changes = []
    returns = _fool_returns()
    for i in range(len(ts) - 6):
        if [t.text for t in ts[i : i + 4]] != ["crate", "::", "fool", "::"]:
            continue
        name = ts[i + 4].text
        if ts[i + 5].text != "(":
            continue
        end = pairs[i + 5]
        result = returns.get(name)
        if result == "bool":
            changes.append((ts[i].start, ts[end].end, "false"))
        elif (
            result == "()"
            and end + 1 < len(ts)
            and ts[end + 1].text == ";"
            and (i == 0 or ts[i - 1].text in {";", "{", "}"})
        ):
            changes.append((ts[i].start, ts[end + 1].end, ""))
    for a, b, replacement in sorted(changes, reverse=True):
        code = code[:a] + replacement + code[b:]
    return re.sub(
        r"(?m)^\s*pub fool:\s*Option<Box<crate::fool::FoolState>>,\s*$", "", code
    )


def _record(
    path: str,
    a: int,
    b: int,
    *,
    kind: str = "definition",
    parent: str = "",
    note: str = "",
) -> Record:
    row: Record = dict(s._source(path, a, b, note))
    before = row["code"]
    row["code"] = s._compact(_specialize(_prune_future(before)))
    if row["code"] != before:
        remaining = s.version_branch_count(row["code"])
        counts = row["version_branches"]
        counts["full_source_evaluated_or_pruned_if_count"] = (
            counts["remaining_if_count"] - remaining
        )
        counts["remaining_if_count"] = remaining
        row["version_note"] += (
            " 全量阶段补充求值版本/生产条件并删除未来专用分支；固定 v0.111.0，真实游戏 deferred_draw_order=false。"
        )
        parameters = any(
            t.text in {"version", "game_version"} for t in s._tokens(row["code"])
        )
        row["version_status"] = (
            "contains_other_versions"
            if remaining
            else ("version_parameter_fixed" if parameters else "v0.111.0")
        )
    row.update(
        source_sha256=_sha(path),
        sha256=_sha(path),
        unit_kind=kind,
        parent_signature=parent,
        is_fragment=kind not in {"definition", "file"},
    )
    row["code_sha256"] = sha256(row["code"].encode()).hexdigest()
    return row


def _symbol(path: str, symbol: str, note: str = "") -> Record:
    spans = _catalog(path).get(symbol, [])
    if len(spans) != 1:
        raise ValueError(f"定义不唯一：{path}:{symbol} ({len(spans)})")
    return _record(path, *spans[0], note=note)


def _offset_record(
    path: str,
    start: int,
    end: int,
    *,
    parent: str,
    kind: str = "match_arm",
    note: str = "",
) -> Record:
    text = _text(path)
    return _record(
        path,
        text.count("\n", 0, start) + 1,
        text.count("\n", 0, end - 1) + 1,
        kind=kind,
        parent=parent,
        note=note,
    )


@cache
def _arms(path: str, symbol: str) -> tuple[tuple[str, int, int], ...]:
    """返回完整 match arm 的模式及原文件字符区间；跳过嵌套表达式。"""
    spans = _catalog(path).get(symbol, [])
    out = []
    text = _text(path)
    ts, pairs, starts = _lex(path)
    offsets = _line_offsets(path)
    for a, b in spans:
        low, high = offsets[a - 1], offsets[b]
        for k in range(bisect_left(starts, low), bisect_left(starts, high)):
            token = ts[k]
            if token.text != "match":
                continue
            body = k + 1
            while body < len(ts) and ts[body].text != "{":
                if ts[body].text in {"(", "["}:
                    body = pairs[body]
                body += 1
            if body == len(ts):
                continue
            end = pairs[body]
            i = body + 1
            while i < end:
                start = i
                while i < end and ts[i].text != "=>":
                    if ts[i].text in {"(", "[", "{"}:
                        i = pairs[i]
                    i += 1
                if i >= end:
                    break
                pattern = text[ts[start].start : ts[i].start].strip()
                i += 1
                if ts[i].text == "{":
                    i = pairs[i] + 1
                else:
                    while i < end and ts[i].text != ",":
                        if ts[i].text in {"(", "[", "{"}:
                            i = pairs[i]
                        i += 1
                if i < end and ts[i].text == ",":
                    i += 1
                out.append((pattern, ts[start].start, ts[i - 1].end))
    return tuple(out)


def _entity_arms(
    path: str, symbol: str, enum: str, variant: str, note: str = ""
) -> list[Record]:
    pattern = re.compile(r"\b(?:" + enum + r"|Self)::" + variant + r"\b")
    out = []
    for key, a, b in _arms(path, symbol):
        if not pattern.search(key):
            continue
        guard = re.search(r"\bif\b", key)
        truth = (
            _truth(key[guard.end() :], {"v0111": True, "v0113": False})
            if guard
            else None
        )
        if truth is False:
            continue
        row = _offset_record(path, a, b, parent=symbol, note=note)
        if truth is True and guard:
            row["code"] = row["code"].replace(key, key[: guard.start()].rstrip(), 1)
            row["code_sha256"] = sha256(row["code"].encode()).hexdigest()
            row["version_note"] += " match guard 在 v0.111.0 为 true。"
        out.append(row)
        if symbol == "fn:build_ai_for_version" and (not guard or truth is True):
            break
    return out


def _dedup(rows: list[Record]) -> list[Record]:
    out = []
    seen = set()
    for row in rows:
        key = (row["path"], row["start_line"], row["end_line"], row["code"])
        if row["code"] and key not in seen:
            seen.add(key)
            out.append(row)
    return [
        r
        for r in out
        if not any(
            other["path"] == r["path"]
            and other["start_line"] <= r["start_line"]
            and other["end_line"] >= r["end_line"]
            and (other["start_line"], other["end_line"])
            != (r["start_line"], r["end_line"])
            for other in out
        )
    ]


def _dependencies(
    rows: list[Record], paths: list[str], *, entity_stem: str = ""
) -> list[Record]:
    """追踪实体模块内辅助定义；公共引擎仅补实体专用定义，不展开通用调用图。

    公共 dispatch/hook 的实现归 engine_documents。即使它们由实体直接调用，
    也不能作为递归入口；公共路径只允许名称明确属于本实体的函数和常量。
    """
    public_paths = set(s._public_paths())
    entity_name = (
        re.compile(r"(?:^|_)" + re.escape(entity_stem.lower()) + r"(?:_|$)")
        if entity_stem
        else None
    )
    todo = list(rows)
    seen = {(r["path"], r["start_line"], r["end_line"]) for r in rows}
    while todo:
        row = todo.pop(0)
        names = {t.text for t in s._tokens(row["code"]) if t.kind == "code"}
        for path in paths:
            for key, spans in _catalog(path).items():
                kind, name = key.split(":", 1)
                if kind not in {"fn", "const"} or name not in names:
                    continue
                if path in public_paths and (
                    entity_name is None or not entity_name.search(name.lower())
                ):
                    continue
                if name in {
                    "install_pool",
                    "install_default_registry",
                    "spec",
                    "spec_for",
                }:
                    continue
                if name.startswith(("v0113", "create_")) or s._EXCLUDED_FUNCTION.search(
                    name
                ):
                    continue
                for a, b in spans:
                    if (path, a, b) in seen:
                        continue
                    seen.add((path, a, b))
                    dep = _record(path, a, b, note="所选实现引用的生产辅助定义。")
                    rows.append(dep)
                    todo.append(dep)
    return rows


@lru_cache(maxsize=1)
def _card_files() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for path in sorted((s.ROOT / s.CONTENT / "cards").glob("*/*.rs")):
        if path.parent.name == "fool" or path.stem in {
            "tests",
            "mod",
            "helpers",
            "prelude",
        }:
            continue
        rel = path.relative_to(s.ROOT).as_posix()
        names = re.findall(r'\bname:\s*"([A-Z][A-Z_0-9]+)"', _text(rel))
        if names or "fn:spec" in _catalog(rel):
            for ident in set(
                names
                + [
                    path.stem.upper(),
                    path.stem.removesuffix("_card").removesuffix("_status").upper(),
                ]
            ):
                out.setdefault(ident, []).append(rel)
    return out


def _card(ident: str) -> list[Record]:
    paths = _card_files().get(ident, [])
    rows: list[Record] = []
    for path in paths:
        rows.append(_record(path, 1, len(_text(path).splitlines()), kind="file"))
    generated = s.CONTENT + "cards/status_specs_generated.rs"
    for name in (ident.lower(), ident.lower() + "_status"):
        if "fn:" + name in _catalog(generated):
            rows.append(_symbol(generated, "fn:" + name))
    if not rows:
        raise ValueError(f"缺少静态卡牌规格：{ident}")
    for path in paths:
        helper = path.rsplit("/", 1)[0] + "/helpers.rs"
        if (s.ROOT / helper).is_file():
            rows = _dependencies(rows, [helper])
    code = "\n".join(r["code"] for r in rows)
    match = re.search(r"\bid:\s*CardId::(\w+)", code)
    if match is None:
        raise ValueError(f"缺少生产 CardId：{ident}")
    variant = match[1]
    overlay = s.CONTENT + "cards/v0111.rs"
    patches = []
    for fn in ("v0111_spec", "v0111_upgrade_delta"):
        patches += _entity_arms(
            overlay,
            "fn:" + fn,
            "CardId",
            variant,
            "v0.111.0 生效覆盖，优先于基础 spec/upgrade。",
        )
    if patches:
        for row in rows:
            row["version_status"] = "contains_other_versions"
            row["version_note"] += " 基础规格须应用后附 v0.111.0 专用覆盖。"
        rows += _dependencies(patches, [overlay])
    rows += _entity_arms(
        s.CONTENT + "cards/card_upgrades_generated.rs",
        "fn:upgrade_delta",
        "CardId",
        variant,
        "基础升级规格；v0111 覆盖优先。",
    )
    for path in paths:
        module = path.rsplit("/", 1)[0] + "/mod.rs"
        if (s.ROOT / module).is_file():
            rows += _registrations(module, "CardId", variant)
            helpers = path.rsplit("/", 1)[0] + "/helpers.rs"
            rows = _dependencies(
                rows, [path] + ([helpers] if (s.ROOT / helpers).is_file() else [])
            )
    if ident == "DOWSING":
        for fn in ("tick_dowsing_quests_v0111", "dowsing_max_rooms"):
            rows.append(
                _symbol(
                    s.CORE + "runstate.rs",
                    "fn:" + fn,
                    "不可打出的任务牌，真实进度与完成变换在整局规则中执行。",
                )
            )
    # 历史样例补充的跨文件时序仍复用原审阅范围，不改变其审批。
    if ident in s.SUPPORTED_ENTITIES["cards"]:
        rows += [dict(r) for r in s.extract_entity("cards", ident)]
    return _dedup(rows)


@cache
def _registrations(path: str, enum: str, variant: str) -> list[Record]:
    ts, pairs, _ = _lex(path)
    out = []
    for i in range(len(ts) - 3):
        if ts[i].text != enum or ts[i + 1].text != "::" or ts[i + 2].text != variant:
            continue
        # 注册 tuple 或 register_* 调用，只提取最近的完整参数表。
        enclosing = [
            j for j in range(max(0, i - 12), i) if ts[j].text == "(" and pairs[j] > i
        ]
        if enclosing:
            j = enclosing[-1]
            out.append(
                _offset_record(
                    path,
                    ts[j].start,
                    ts[pairs[j]].end,
                    parent="生产注册表",
                    kind="registration",
                )
            )
    return out


@lru_cache(maxsize=1)
def _relic_specs() -> dict[str, list[Record]]:
    out: dict[str, list[Record]] = {}
    for p in sorted((s.ROOT / s.CONTENT / "relics").glob("*.rs")):
        if p.stem in {"fool", "dispatch", "mod"}:
            continue
        path = p.relative_to(s.ROOT).as_posix()
        text = _text(path)
        for key in _catalog(path):
            if not key.startswith("fn:"):
                continue
            for a, b in _catalog(path)[key]:
                code = "\n".join(text.splitlines()[a - 1 : b])
                if "-> RelicSpec" not in code:
                    continue
                for ident in re.findall(r'\bname:\s*"([A-Z][A-Z_0-9]+)"', code):
                    out.setdefault(ident, []).append(_record(path, a, b))
        ts = s._tokens(text)
        pairs = s._pairs(ts)
        for i in range(len(ts) - 2):
            if ts[i].kind != "code" or ts[i + 1].text != "!" or ts[i + 2].text != "(":
                continue
            end = pairs[i + 2]
            code = text[ts[i].start : ts[end].end]
            for ident in re.findall(r'"([A-Z][A-Z_0-9]+)"', code):
                out.setdefault(ident, []).append(
                    _offset_record(
                        path,
                        ts[i].start,
                        ts[end].end,
                        parent="macro:" + ts[i].text,
                        kind="macro_invocation",
                    )
                )
    return out


@cache
def _macro(path: str, name: str) -> Record:
    ts, pairs, _ = _lex(path)
    for i in range(len(ts) - 3):
        if [t.text for t in ts[i : i + 3]] == ["macro_rules", "!", name]:
            end = pairs[i + 3]
            return _offset_record(
                path,
                ts[i].start,
                ts[end].end,
                parent="",
                kind="definition",
                note="实体规格工厂宏的生产定义；后附实体专用调用。",
            )
    raise ValueError(f"缺少生产工厂宏：{path}:{name}")


def _relic(ident: str) -> list[Record]:
    rows = list(_relic_specs().get(ident, []))
    rows += [
        _macro(row["path"], row["parent_signature"].removeprefix("macro:"))
        for row in tuple(rows)
        if row["unit_kind"] == "macro_invocation"
    ]
    variant = "".join(part.title() for part in ident.split("_"))
    path = s.CORE + f"relic_effects/{ident.lower()}.rs"
    if (s.ROOT / path).is_file():
        rows.append(_record(path, 1, len(_text(path).splitlines()), kind="file"))
        rows += _registrations(s.CORE + "relic_effects/mod.rs", "RelicId", variant)
    spec_paths = sorted({r["path"] for r in rows})
    # Neow 的新增遗物以及部分整局遗物仅有核心枚举规格。
    for p in sorted((s.ROOT / s.CONTENT / "relics").glob("*.rs")):
        if p.stem in {"fool", "dispatch", "mod"}:
            continue
        file = p.relative_to(s.ROOT).as_posix()
        for key, spans in _catalog(file).items():
            if not key.startswith("fn:") or key in {"fn:install_pool", "fn:specs"}:
                continue
            for a, b in spans:
                body = _body(file, a, b)
                if re.search(r"\b(?:RelicId|RelicKind)::" + variant + r"\b", body):
                    if ident.lower() in key or (
                        len(body.splitlines()) <= 80
                        and key not in {"fn:all", "fn:all_for"}
                    ):
                        rows.append(_record(file, a, b))
                    else:
                        rows += _entity_arms(file, key, "RelicId", variant)
                    if file not in spec_paths:
                        spec_paths.append(file)
        rows += _registrations(file, "RelicId", variant)
    has_implementation = bool(rows)
    for file, functions in (
        (s.CORE + "relic_ids_generated.rs", ("to_python_name", "introduced_in")),
        (s.CORE + "relics.rs", ("to_relic_kind", "initial_counter")),
    ):
        for fn in functions:
            rows += _entity_arms(
                file, "fn:" + fn, "RelicId", variant, "生产遗物静态身份与初始状态。"
            )
    if not (s.ROOT / path).is_file():
        core_rows = _core_relic_references(variant)
        has_implementation |= bool(core_rows)
        rows += core_rows
        spec_paths = sorted(set(spec_paths) | {r["path"] for r in core_rows})
    if not has_implementation:
        raise ValueError(f"缺少遗物生产实现（仅有枚举身份，不能充当行为来源）：{ident}")
    return _dedup(_dependencies(rows, spec_paths, entity_stem=ident.lower()))


@lru_cache(maxsize=1)
def _core_relic_index() -> dict[str, list[Record]]:
    out: dict[str, list[Record]] = {}
    for path in (
        s.CORE + "hooks.rs",
        s.CORE + "combat_loop.rs",
        s.CORE + "runstate.rs",
        s.CORE + "run_manager.rs",
        s.CONTENT + "run_bridge.rs",
    ):
        text = _text(path)
        ts, pairs, starts = _lex(path)
        offsets = _line_offsets(path)
        for key, spans in _catalog(path).items():
            if not key.startswith("fn:") or _excluded(key[3:]):
                continue
            for a, b in spans:
                low, high = offsets[a - 1], offsets[b]
                body = text[low:high]
                variants = set(re.findall(r"\b(?:RelicKind|RelicId)::(\w+)", body))
                for variant in variants:
                    rows = _entity_arms(path, key, "RelicKind|RelicId", variant)
                    if not rows and b - a <= 80:
                        rows = [_record(path, a, b)]
                    elif not rows:
                        # 长函数里以 if 直接判断遗物时，取完整条件块而非整个函数。
                        for i in range(
                            bisect_left(starts, low), bisect_left(starts, high)
                        ):
                            if ts[i].text != "if":
                                continue
                            j = i + 1
                            while j < len(ts) and ts[j].text != "{":
                                if ts[j].text in {"(", "["}:
                                    j = pairs[j]
                                j += 1
                            condition = text[ts[i].start : ts[j].start]
                            if re.search(
                                r"\b(?:RelicKind|RelicId)::" + variant + r"\b",
                                condition,
                            ):
                                rows.append(
                                    _offset_record(
                                        path,
                                        ts[i].start,
                                        ts[pairs[j]].end,
                                        parent=key,
                                        kind="conditional_block",
                                    )
                                )
                    out.setdefault(variant, []).extend(rows)
    return out


def _core_relic_references(variant: str) -> list[Record]:
    return list(_core_relic_index().get(variant, []))


def _potion(ident: str) -> list[Record]:
    variant = "".join(part.title() for part in ident.split("_"))
    path = s.CONTENT + f"potions/dispatch/{ident.lower()}.rs"
    if not (s.ROOT / path).is_file():
        raise ValueError(f"缺少药水生产实现：{ident}")
    rows = [_record(path, 1, len(_text(path).splitlines()), kind="file")]
    rows.append(
        _symbol(
            s.CONTENT + "potions/all.rs",
            "fn:spec",
            "实体饮用规格的静态构造器；参数由后附专用 match arm 提供。",
        )
    )
    rows += _entity_arms(
        s.CONTENT + "potions/all.rs", "fn:spec_for", "PotionKind", variant
    )
    rows += _registrations(s.CONTENT + "potions/dispatch/mod.rs", "PotionKind", variant)
    return _dedup(
        _dependencies(
            rows,
            [
                path,
                s.CONTENT + "potions/dispatch/helpers.rs",
                s.CONTENT + "potions/all.rs",
            ],
        )
    )


@lru_cache(maxsize=1)
def _monster_aliases() -> dict[str, str]:
    from datagen.knowledge.full_monsters import inventory

    return inventory()["production_aliases"]


def _monster(ident: str) -> list[Record]:
    # 导入仅复用只读解析器；不创建其战斗夹具。
    from datagen.knowledge.batch2 import monster_source as ms

    canonical = ident
    variant = _monster_aliases().get(ident)
    if variant is None:
        raise ValueError(f"数据库敌人没有生产 MonsterKind 映射：{ident}")
    rows = [
        _record(r["path"], r["start_line"], r["end_line"]) for r in ms.bundle(canonical)
    ]
    rows += [
        _record(
            r["path"],
            r["start_line"],
            r["end_line"],
            kind="match_arm",
            parent="hp_roll/进阶生效表",
            note=r.get("version_note", ""),
        )
        for r in ms.numeric_sources(canonical)
    ]
    rows += _entity_arms(
        s.CONTENT + "monster_dispatch.rs",
        "fn:build_ai_for_version",
        "MonsterKind",
        variant,
        "生产 AI 分发；v0111 固定为 true。",
    )
    for fn in (
        "on_spawn_self_buffs",
        "on_spawn_opponent_debuffs",
        "on_spawn_block",
        "on_spawn_self_buff_deadly_for",
        "on_spawn_self_buff_tough",
    ):
        rows += _entity_arms(s.CORE + "monsters.rs", "fn:" + fn, "MonsterKind", variant)
    if ident in s.SUPPORTED_ENTITIES["monsters"]:
        rows += [dict(r) for r in s.extract_entity("monsters", ident)]
    return _dedup(rows)


def entity_sources(category: str, id: str) -> list[Record]:
    """实体真实生产实现、注册、静态规格及 v0111 覆盖；未知 ID 抛 KeyError。"""
    category = _ALIASES.get(category, category)
    ident = id.upper()
    if ident not in entity_ids(category):
        raise KeyError(f"未知 v0.111.0 实体：{category}/{ident}")
    rows = {"cards": _card, "relics": _relic, "potions": _potion, "monsters": _monster}[
        category
    ](ident)
    for row in rows:
        row.setdefault("source_sha256", _sha(row["path"]))
        row.setdefault("sha256", _sha(row["path"]))
        row.setdefault("code_sha256", sha256(row["code"].encode()).hexdigest())
        row.setdefault("unit_kind", "reviewed_fragment")
        row.setdefault("parent_signature", "")
        row.setdefault("is_fragment", row["unit_kind"] not in {"definition", "file"})
    if not rows:
        raise ValueError(f"实体缺少真实生产源码：{category}/{ident}")
    return rows


def engine_documents(token_count: Callable[[str], int]) -> tuple[list[Record], Record]:
    """公共生产规则全量候选；文档正文 <=6000 tokens，未收录项逐一定义报告。"""
    return _engine_documents(token_count)


_TOOL_FUNCTION = re.compile(
    r"(?:^|_)(?:mcts|ppo|belief|clairvoyant|rollout|fingerprint|serialize|deserialize|"
    r"wire|json|python|trace|debug|diagnostic|benchmark|forecast)(?:_|$)"
    r"|^(?:dump_|write_|read_|save_|load_|export_|import_|from_str$|to_str$|"
    r"to_string$|recommended_|set_.*callback|set_.*factory)"
)


def _excluded(name: str) -> bool:
    return bool(
        s._EXCLUDED_FUNCTION.search(name.lower())
        or _TOOL_FUNCTION.search(name.lower())
        or name
        in {
            "scored_hp",
            "clone_with_seed",
            "insert_into_unknown_sorted",
            "is_zero_cost_buff_prior",
            "unknown_middle_uids",
            "drop_sampled_top_pin",
            "side_channel_recorders_armed",
            "SRC_HASH",
            "include",
        }
    )


def _search_evaluation(row: Record) -> bool:
    if row["path"] != s.CORE + "lib.rs":
        return False
    # 由完整语义定义定位边界，包含区域内辅助函数/权重/类型；不依赖硬编码行号。
    first = _catalog(row["path"])["fn:nonminion_enemy_hp_totals"][0][0]
    last = _catalog(row["path"])["fn:terminal_value"][0][1]
    return first <= row["start_line"] <= row["end_line"] <= last


@cache
def _event_aliases(event_ids: tuple[str, ...]) -> dict[str, str]:
    """canonical ID 的三种源码拼写；不复制或自行维护事件名单。"""
    return {
        alias: ident
        for ident in event_ids
        for alias in (
            ident,
            ident.lower(),
            "".join(word.title() for word in ident.split("_")),
        )
    }


def _event_scope_matches(
    row: Record, event_ids: tuple[str, ...] | None = None
) -> dict[str, list[str]]:
    """只识别专用标识，不以子串误删 FakeMerchantMonster/关联物品。

    普通路径只匹配完整 Rust identifier 或完整字符串值。事件模块内部还匹配
    snake/UPPER_SNAKE 词段，覆盖 fake_merchant_allowed 一类专用辅助定义。
    调用方在公共候选完整定义级排除；实体来源不经过此过滤。
    """
    if event_ids is None:
        from sim.env import EXCLUDED_EVENT_IDS

        event_ids = tuple(EXCLUDED_EVENT_IDS)
    aliases = _event_aliases(event_ids)
    namespace = (
        row["path"].startswith(s.CONTENT + "events/")
        or row["path"] == s.CORE + "events.rs"
    )
    found: dict[str, set[str]] = {}
    code = row["code"] + "\n" + row.get("parent_signature", "")
    for token in s.scan_rust(code):
        value = token.text
        if token.kind == "literal":
            plain = re.fullmatch(r'(?:b|c)?"([A-Za-z_]\w*)"', value)
            raw = re.fullmatch(
                r'(?:b|c)?r(?P<hashes>#{0,255})"(?P<value>[A-Za-z_]\w*)"(?P=hashes)',
                value,
            )
            if plain:
                value = plain[1]
            elif raw:
                value = raw["value"]
            else:
                continue
        elif token.kind != "code":
            continue
        if value in aliases:
            found.setdefault(aliases[value], set()).add(value)
        elif namespace and token.kind == "code":
            for alias, ident in aliases.items():
                if alias not in (ident, ident.lower()):
                    continue
                if re.search(r"(?:^|_)" + re.escape(alias) + r"(?:_|$)", value):
                    found.setdefault(ident, set()).add(value)
    return {ident: sorted(values) for ident, values in sorted(found.items())}


@cache
def _units(path: str) -> tuple[Record, ...]:
    """按词法项边界枚举，impl 只保留独立方法和其父签名，不重复整个 impl。"""
    text = _text(path)
    ts = s._tokens(text)
    pairs = s._pairs(ts)
    out: list[Record] = []

    def walk(first: int, last: int, parent: str = "") -> None:
        i = first
        while i < last:
            start = i
            while i < last and ts[i].text in {"#", "pub", "async", "unsafe", "default"}:
                if ts[i].text == "#":
                    i += 1
                    if ts[i].text == "!":
                        i += 1
                    i = pairs[i] + 1
                else:
                    i += 1
                    if i < last and ts[i].text == "(":
                        i = pairs[i] + 1
            if i >= last:
                break
            kind = ts[i].text
            if kind == "const" and i + 1 < last and ts[i + 1].text == "fn":
                i += 1
                kind = "fn"
            name = ts[i + 1].text if i + 1 < last else kind
            if kind in {"impl", "mod", "trait", "extern"}:
                j = i + 1
                while j < last and ts[j].text not in {"{", ";"}:
                    if ts[j].text in {"(", "["}:
                        j = pairs[j]
                    j += 1
                if j == last:
                    break
                end = pairs[j] if ts[j].text == "{" else j
                if ts[j].text == "{" and kind in {"impl", "mod", "extern"}:
                    signature = " ".join(text[ts[i].start : ts[j].start].split())
                    walk(j + 1, end, signature)
                elif kind == "trait":
                    row = _offset_record(
                        path,
                        ts[start].start,
                        ts[end].end,
                        parent=parent,
                        kind="definition",
                    )
                    row["symbol"] = f"{kind}:{name}"
                    out.append(row)
                i = end + 1
                continue
            if kind == "use":
                while i < last and ts[i].text != ";":
                    if ts[i].text in {"(", "[", "{"}:
                        i = pairs[i]
                    i += 1
                i += 1
                continue
            if kind in {"fn", "struct", "enum", "const", "static", "type", "union"}:
                end = s._item_end(ts, pairs, i)
            elif kind == "macro_rules" and i + 3 < last:
                name = ts[i + 2].text
                end = pairs[i + 3]
                kind = "macro"
            elif (
                i + 2 < last
                and ts[i + 1].text == "!"
                and ts[i + 2].text in {"(", "{", "["}
            ):
                name = ts[i].text
                end = pairs[i + 2]
                kind = "macro_invocation"
            else:
                i += 1
                continue
            if end + 1 < last and ts[end + 1].text == ";":
                end += 1
            row = _offset_record(
                path,
                ts[start].start,
                ts[end].end,
                parent=parent,
                kind="impl_method" if parent and kind == "fn" else "definition",
            )
            row["symbol"] = f"{kind}:{name}"
            out.append(row)
            i = end + 1

    walk(0, len(ts))
    return tuple(out)


def _engine_parts(row: Record, token_count: Callable[[str], int]) -> list[Record]:
    if s._count(token_count, row["code"]) <= MAX_ENGINE_TOKENS - 500:
        return [row]
    # 历史分段器只在完整顶层语句后切分；超大单语句明确留作缺口。
    typed: s.Source = {  # full_source 附加字段在分段后重新合并。
        "path": row["path"],
        "start_line": row["start_line"],
        "end_line": row["end_line"],
        "code": row["code"],
        "version_status": row["version_status"],
        "version_note": row["version_note"],
        "version_branches": row["version_branches"],
    }
    try:
        parts = s._split_function(typed, token_count, MAX_ENGINE_TOKENS - 500)
        return [
            dict(
                row,
                **part,
                is_fragment=True,
                code_sha256=sha256(part["code"].encode()).hexdigest(),
            )
            for part in parts
        ]
    except ValueError:
        # 巨大 tail match 只能在完整 arm 后切分；前置语句单列，父作用域留在 metadata。
        code = row["code"]
        arms = _match_spans(code)
        outer = [
            (p, a, b, arrow)
            for p, a, b, arrow in arms
            if not any(x < a and y >= b for _, x, y, _ in arms)
        ]
        if not outer:
            raise
        ts = s._tokens(code)
        pairs = s._pairs(ts)
        matches = [
            i for i, t in enumerate(ts) if t.text == "match" and t.start < outer[0][1]
        ]
        if not matches:
            raise
        match_start = matches[-1]
        body = match_start + 1
        while ts[body].text != "{":
            if ts[body].text in {"(", "["}:
                body = pairs[body]
            body += 1
        if ts[pairs[body]].start < outer[-1][2]:
            raise ValueError(
                f"多个顶层 match 需单独审阅：{row['path']}:{row['symbol']}"
            )
        fn_body = next(i for i, t in enumerate(ts) if t.text == "{")
        prefix = s._compact(code[ts[fn_body].end : ts[match_start].start])
        suffix = s._compact(code[ts[pairs[body]].end : ts[-1].start])
        groups: list[tuple[str, str]] = []
        if prefix:
            groups.append((prefix, "function_body_statements"))
        current = ""
        for _, a, b, _ in outer:
            arm = code[a:b]
            if s._count(token_count, arm) > MAX_ENGINE_TOKENS - 500:
                raise ValueError(
                    f"完整 match arm 超过5500 tokens：{row['path']}:{row['symbol']}"
                )
            if (
                current
                and s._count(token_count, current + "\n" + arm)
                > MAX_ENGINE_TOKENS - 500
            ):
                groups.append((current, "match_arms"))
                current = ""
            current += ("\n" if current else "") + arm
        if current:
            groups.append((current, "match_arms"))
        if suffix:
            groups.append((suffix, "function_body_statements"))
        signature = code[: ts[fn_body].start].strip()
        scope = code[ts[match_start].start : ts[body].start].strip()
        return [
            dict(
                row,
                code=fragment,
                unit_kind=kind,
                parent_signature=signature,
                parent_scope=scope if kind == "match_arms" else "",
                is_fragment=True,
                part=i,
                parts=len(groups),
                code_sha256=sha256(fragment.encode()).hexdigest(),
            )
            for i, (fragment, kind) in enumerate(groups, 1)
        ]


def _render(topic: Record, rows: list[Record]) -> str:
    sections = []
    for row in rows:
        heading = s._short_path(row["path"])
        if row["is_fragment"] or row.get("unit_kind") == "impl_method":
            signature = " ".join(row.get("parent_signature", "").split())
            if signature:
                heading += f"\n父签名：{signature}"
            if row.get("parent_scope"):
                heading += "\n父作用域：" + " ".join(row["parent_scope"].split())
            if row.get("parts"):
                heading += f"；第{row['part']}/{row['parts']}段。"
        sections.append(f"{heading}\n\n```rust\n{row['code']}\n```")
    return topic["description"] + "\n\n" + "\n\n".join(sections)


def _engine_documents(token_count: Callable[[str], int]) -> tuple[list[Record], Record]:
    from sim.env import EXCLUDED_EVENT_IDS

    excluded_event_ids = tuple(EXCLUDED_EVENT_IDS)
    docs: list[Record] = []
    files: list[Record] = []
    excluded: list[Record] = []
    scope_exclusions: list[Record] = []
    missing: list[Record] = []
    seen: set[tuple[str, int, int, str]] = set()
    for path in s._public_paths():
        file_scope_exclusions: list[Record] = []
        included: list[Record] = []
        included_candidates: list[Record] = []
        candidates: list[Record] = []
        groups: list[list[Record]] = []
        group: list[Record] = []
        topic = {"description": f"公共游戏规则：{s._short_path(path)}。"}
        for row in _units(path):
            name = row["symbol"].split(":", 1)[1]
            if (
                _excluded(name)
                or _search_evaluation(row)
                or "v0113" in name.lower()
                or "fool" in name.lower()
            ):
                excluded.append(
                    {
                        "path": path,
                        "symbol": row["symbol"],
                        "start_line": row["start_line"],
                        "end_line": row["end_line"],
                        "reason": "诊断、搜索、IO、协议或 v0.113 专用定义",
                    }
                )
                continue
            event_matches = _event_scope_matches(row, excluded_event_ids)
            if event_matches:
                exclusion = {
                    "path": path,
                    "symbol": row["symbol"],
                    "start_line": row["start_line"],
                    "end_line": row["end_line"],
                    "source_sha256": row["source_sha256"],
                    "code_sha256": row["code_sha256"],
                    "exclusion_type": "scope_exclusion",
                    "scope": "incomplete_events",
                    "event_ids": list(event_matches),
                    "matched_identifiers": event_matches,
                    "tokens": s._count(token_count, row["code"]),
                    "reason": "命中 sim.env.EXCLUDED_EVENT_IDS 的未完成事件专用标识；整项定义作 scope exclusion，不截断或改写，coverage 分母在过滤后。",
                }
                excluded.append(exclusion)
                scope_exclusions.append(exclusion)
                file_scope_exclusions.append(exclusion)
                continue
            if not row["code"]:
                continue
            candidates.append(row)
            try:
                parts = _engine_parts(row, token_count)
            except ValueError as exc:
                missing.append(
                    {
                        "path": path,
                        "symbol": row["symbol"],
                        "start_line": row["start_line"],
                        "end_line": row["end_line"],
                        "tokens": s._count(token_count, row["code"]),
                        "reason": str(exc),
                    }
                )
                continue
            included_candidates.append(row)
            for part in parts:
                key = (path, part["start_line"], part["end_line"], part["code"])
                if key in seen:
                    continue
                seen.add(key)
                if (
                    s._count(token_count, _render(topic, group + [part]))
                    > MAX_ENGINE_TOKENS
                ):
                    if group:
                        groups.append(group)
                        group = []
                    if (
                        s._count(token_count, _render(topic, [part]))
                        > MAX_ENGINE_TOKENS
                    ):
                        raise ValueError(
                            f"文档头及完整源码段超过6000 tokens：{path}:{part['symbol']}"
                        )
                group.append(part)
                included.append(part)
        if group:
            groups.append(group)
        for n, parts in enumerate(groups, 1):
            text = _render(topic, parts)
            status = (
                "contains_other_versions"
                if any(p["version_status"] == "contains_other_versions" for p in parts)
                else "v0.111.0"
            )
            identifier = (
                "engine_"
                + s._short_path(path).replace("/", "_").removesuffix(".rs")
                + f"_{n}"
            )
            docs.append(
                {
                    "id": identifier,
                    "sample_type": "engine_document",
                    "loss_mode": "full_text",
                    "topic": s._short_path(path),
                    "text": text,
                    "tokens": s._count(token_count, text),
                    "sources": parts,
                    "version_status": status,
                    "metadata": {
                        "target_version": VERSION,
                        "game_version": VERSION,
                        "version_status": status,
                        "sources": parts,
                    },
                }
            )
        candidate_code = "\n\n".join(r["code"] for r in candidates)
        included_code = "\n\n".join(r["code"] for r in included)
        budget, budget_excluded = s._candidate_code(path)
        production = s._compact(_text(path))
        files.append(
            {
                "path": path,
                "short_path": s._short_path(path),
                "source_sha256": _sha(path),
                "candidate_units": len(candidates),
                "scope_excluded_units": len(file_scope_exclusions),
                "scope_excluded_tokens": sum(
                    r["tokens"] for r in file_scope_exclusions
                ),
                "included_candidate_units": len(included_candidates),
                "uncovered_units": len(candidates) - len(included_candidates),
                "included_candidate_tokens": s._count(
                    token_count, "\n\n".join(r["code"] for r in included_candidates)
                ),
                "included_units": len(included),
                "candidate_tokens": s._count(token_count, candidate_code),
                "included_tokens": s._count(token_count, included_code),
                "production_tokens": s._count(token_count, production),
                "public_source_budget_tokens": s._count(token_count, budget),
                "public_source_budget_excluded_functions": budget_excluded,
                "reason": "仅含注释，无生产代码"
                if not production
                else "按完整定义纳入；imports/模块声明不作为规则正文；排除及缺口逐项登记。",
            }
        )
    inventory: Record = {
        "target_version": VERSION,
        "scope": "source._public_paths 生产游戏规则候选，独立于历史预览主题；未完成事件命中的完整定义作 scope exclusions，coverage 只对范围过滤后定义计数。",
        "excluded_event_ids": list(excluded_event_ids),
        "scope_exclusions": scope_exclusions,
        "files": files,
        "excluded": excluded,
        "uncovered": missing,
        "coverage": [
            {
                "path": r["short_path"],
                "code_tokens_included": r["included_tokens"],
                "production_tokens": r["production_tokens"],
                "candidate_tokens": r["candidate_tokens"],
                "inclusion_ratio": r["included_candidate_units"] / r["candidate_units"]
                if r["candidate_units"]
                else None,
                "ratio_denominator": "该文件已过滤的完整候选定义数量（不按分段数计数）",
                "reason": r["reason"],
            }
            for r in files
        ],
        "license": {
            "path": "third_party/spire-mentor/sts2-rs/LICENSE",
            "notice": (s.ROOT / "third_party/spire-mentor/sts2-rs/LICENSE").read_text(),
        },
        "documents": [
            {
                "id": d["id"],
                "topic": d["topic"],
                "code_lines": sum(len(p["code"].splitlines()) for p in d["sources"]),
                "code_chars": sum(len(p["code"]) for p in d["sources"]),
                "version_status": d["version_status"],
                "document_tokens": d["tokens"],
                "code_tokens": s._count(
                    token_count, "\n\n".join(p["code"] for p in d["sources"])
                ),
            }
            for d in docs
        ],
        "coverage_totals": {
            "candidate_tokens": sum(r["candidate_tokens"] for r in files),
            "candidate_units": sum(r["candidate_units"] for r in files),
            "included_candidate_units": sum(
                r["included_candidate_units"] for r in files
            ),
            "scope_excluded_units": len(scope_exclusions),
            "scope_excluded_tokens": sum(r["tokens"] for r in scope_exclusions),
            "included_tokens": sum(r["included_tokens"] for r in files),
            "code_tokens_included": sum(r["included_tokens"] for r in files),
            "production_tokens": sum(r["production_tokens"] for r in files),
            "denominator": "按公共路径枚举并经过 scope exclusions 及其他范围过滤后的 v0.111.0 完整生产定义 tokens；不含未完成事件命中的完整定义、imports/模块声明。",
        },
    }
    return docs, inventory
