"""v0.111.0 敌人生产状态表的受限词法读取；未知语法明确保留缺口。"""

from __future__ import annotations

import re
from fractions import Fraction
from functools import lru_cache
from typing import Any

from datagen.knowledge import source
from datagen.knowledge.batch2 import monster_support as s

Record = dict[str, Any]
MODULES = (
    "act1_weak",
    "act1_overgrowth",
    "act1_underdocks",
    "act2_hive",
    "act3_glory",
    "shared",
)


def arguments(text: str) -> list[str]:
    tokens = source._tokens(text)
    depth = 0
    start = 0
    out = []
    for t in tokens:
        if t.text == "," and depth == 0:
            out.append(text[start : t.start].strip())
            start = t.end
        depth += int(t.text in {"(", "[", "{"}) - int(t.text in {")", "]", "}"})
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def calls(code: str, name: str) -> list[list[str]]:
    tokens = source._tokens(code)
    pairs = source._pairs(tokens)
    out = []
    for i, t in enumerate(tokens[:-1]):
        if t.text == name and tokens[i + 1].text == "(":
            end = pairs[i + 1]
            out.append(arguments(code[tokens[i + 1].end : tokens[end].start]))
    return out


def quoted(value: str) -> str:
    match = re.fullmatch(r'"([^"\n]+)"', value.strip())
    if match is None:
        raise ValueError(f"状态名称不是字符串常量：{value}")
    return match[1]


@lru_cache(maxsize=1)
def locations() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for module in MODULES:
        path = s.CONTENT + f"monsters/{module}.rs"
        for key in source._catalog(path):
            if key.startswith("fn:"):
                out.setdefault(key[3:], []).append(path)
    return out


@lru_cache(maxsize=512)
def definition(path: str, name: str) -> Record:
    record = dict(s.function(path, name))
    original = "\n".join(
        source._file(path).splitlines()[record["start_line"] - 1 : record["end_line"]]
    )
    record["code"] = source.specialize_v0111(original)[0].rstrip()
    record["symbol"] = name
    return record


def factory(ident: str) -> tuple[str, str]:
    name = "create_" + ident.lower() + "_ai"
    if ident in {"MECHA_KNIGHT", "TORCH_HEAD_AMALGAM"}:
        name = "create_" + ident.lower() + "_v0111_ai"
    paths = locations().get(name, [])
    if not paths:
        raise ValueError(f"找不到生产AI工厂：{ident}")
    # MysteriousKnight 同名旧实现位于shared，生产dispatch从act3导入。
    path = next((p for p in paths if "act3_glory" in p), paths[0])
    return path, name


@lru_cache(maxsize=116)
def bundle(ident: str) -> tuple[Record, ...]:
    path, name = factory(ident)
    todo = [(path, name)]
    seen: set[tuple[str, str]] = set()
    out = []
    while todo:
        file, symbol = todo.pop(0)
        if (file, symbol) in seen:
            continue
        seen.add((file, symbol))
        record = definition(file, symbol)
        out.append(record)
        # 同文件辅助函数与传入函数指针；不把其他实体的整个工厂递归展开。
        for token in sorted(set(re.findall(r"\b[a-z_]\w*\b", record["code"]))):
            if token == symbol or (
                token.startswith("create_")
                and token != name.removesuffix("_v0111_ai") + "_ai"
                and not (
                    ident.startswith("DECIMILLIPEDE_SEGMENT_")
                    and token == "create_decimillipede_segment_ai"
                )
            ):
                continue
            candidates = locations().get(token, [])
            if file in candidates:
                todo.append((file, token))
    constants = set()
    for record in tuple(out):
        catalog = source._catalog(record["path"])
        for token in set(re.findall(r"\b[A-Z][A-Z_0-9]+\b", record["code"])):
            key = "const:" + token
            if key in catalog and (record["path"], token) not in constants:
                constants.add((record["path"], token))
                extra: Record = dict(source._symbol(record["path"], key))
                original = "\n".join(
                    source._file(extra["path"]).splitlines()[
                        extra["start_line"] - 1 : extra["end_line"]
                    ]
                )
                extra["code"] = source.specialize_v0111(original)[0].rstrip()
                extra["symbol"] = token
                out.append(extra)
    return tuple(out)


def weight(value: str) -> float:
    parts = value.strip().split("/")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        return float(Fraction(parts[0].strip()) / Fraction(parts[1].strip()))
    raise ValueError(f"未支持权重表达式：{value}")


def _branches(expr: str) -> list[Record]:
    out = []
    for args in calls(expr, "br"):
        if len(args) == 4:
            out.append(
                {
                    "target": quoted(args[0]),
                    "repeat": args[1].split("::")[-1],
                    "max_times": int(args[2]),
                    "weight": weight(args[3]),
                    "cooldown": 0,
                }
            )
    for args in calls(expr, "br_cd"):
        out.append(
            {
                "target": quoted(args[0]),
                "repeat": args[1].split("::")[-1],
                "max_times": 1,
                "weight": 1.0,
                "cooldown": int(args[2]),
            }
        )
    for args in calls(expr, "br_w"):
        out.append(
            {
                "target": quoted(args[0]),
                "repeat": args[1].split("::")[-1],
                "max_times": int(args[2]),
                "weight": weight(args[3]),
                "cooldown": int(args[4]),
            }
        )
    # smallvec里的显式结构体，字段顺序不影响读取。
    for match in re.finditer(r"WeightedBranch\s*\{([^{}]+)\}", expr):
        fields = dict(re.findall(r"(\w+)\s*:\s*([^,]+)", match[1]))
        out.append(
            {
                "target": quoted(fields["state_id"]),
                "repeat": fields["repeat_type"].split("::")[-1],
                "max_times": int(fields["max_times"]),
                "weight": weight(fields["weight"]),
                "cooldown": int(fields.get("cooldown", "0")),
            }
        )
    # br调用与显式结构体可交错出现；源码顺序决定零权重时的首分支兜底。
    return sorted(out, key=lambda row: expr.find('"' + row["target"] + '"'))


def _conditional(expr: str) -> list[Record]:
    out = []
    for builder in ("cb", "cb_owner"):
        for args in calls(expr, builder):
            out.append({"condition": args[0], "target": quoted(args[1])})
    for match in re.finditer(r"ConditionalBranch\s*\{(.*?)\}", expr, re.DOTALL):
        target = re.search(r'state_id:\s*"([^"]+)"', match[1])
        condition = re.search(
            r"condition:\s*ConditionFn::\w+\((.*?)\),", match[1], re.DOTALL
        )
        if target and condition:
            out.append({"condition": condition[1].strip(), "target": target[1]})
    # 保持分支的源顺序，兜底条件必须在末尾。
    return sorted(out, key=lambda row: expr.find('"' + row["target"] + '"'))


def node(key: str, expr: str) -> Record:
    if "MonsterState::RandomBranch" in expr:
        return {"id": key, "type": "random", "branches": _branches(expr)}
    if "MonsterState::ConditionalBranch" in expr:
        return {"id": key, "type": "conditional", "branches": _conditional(expr)}
    for builder in ("mv", "mv_eff", "stun_mv"):
        found = calls(expr, builder)
        if found:
            args = found[0]
            return {
                "id": key,
                "type": "move",
                "next": quoted(args[1 if builder == "stun_mv" else 2]),
                "effect": args[3] if builder == "mv_eff" else None,
                "expression": expr,
            }
    if "MonsterState::Move" in expr:
        following = re.search(r'follow_up:\s*Some\("([^"]+)"\)', expr)
        effect = re.search(r"effect:\s*(\w+)", expr)
        return {
            "id": key,
            "type": "move",
            "next": following[1] if following else None,
            "effect": effect[1] if effect else None,
            "expression": expr,
        }
    return {"id": key, "type": "unparsed", "expression": expr}


@lru_cache(maxsize=116)
def graph(ident: str) -> Record:
    records = bundle(ident)
    nodes: dict[str, Record] = {}
    initial = []
    for record in reversed(records):
        # 只有返回MonsterAi的建表函数决定本实体状态表；效果函数不混入。
        code = record["code"]
        if not re.search(r"->\s*(MonsterAi|BTreeMap<[^\n]+MonsterState)", code):
            continue
        for args in calls(code, "insert"):
            if len(args) != 2 or not args[0].startswith('"'):
                continue
            key = quoted(args[0])
            nodes[key] = node(key, args[1])
        for args in calls(code, "new"):
            if len(args) == 2 and args[1].startswith('"'):
                initial.append(quoted(args[1]))
    if not nodes:
        for record in records:
            for helper in ("silent_ai_with_state", "hidden_intent_ai_with_state"):
                for args in calls(record["code"], helper):
                    if len(args) == 1 and args[0].startswith('"'):
                        state = quoted(args[0])
                        nodes[state] = {
                            "id": state,
                            "type": "move",
                            "next": state,
                            "effect": None,
                            "expression": helper,
                        }
                        initial.append(state)
    return {
        "nodes": nodes,
        "initial_literals": list(dict.fromkeys(initial)),
        "factory": records[0]["symbol"],
        "module": records[0]["path"].rsplit("/", 1)[-1],
    }


@lru_cache(maxsize=1276)
def initial_hp_bounds(ident: str, ascension: int) -> tuple[int, int]:
    from datagen.knowledge.batch2.monster_hp import bounds

    return bounds(ident, s.inventory_variants()[ident], ascension)


@lru_cache(maxsize=116)
def numeric_sources(ident: str) -> tuple[Record, ...]:
    variant = s.inventory_variants()[ident]
    rows: list[Record] = []
    if ident in {"ENTOMANCER", "EXOSKELETON"}:
        rows.append(dict(s.function(s.CORE + "monsters.rs", "hp_roll_for")))
    else:
        raw = source._file(s.CORE + "monsters.rs")
        declaration = s.function(s.CORE + "monsters.rs", "hp_roll")
        first, last = declaration["start_line"], declaration["end_line"]
        code = "\n".join(raw.splitlines()[first - 1 : last])
        pattern = r"((?:MonsterKind::\w+\s*\|\s*)*MonsterKind::\w+)\s*=>\s*(?:\{\s*)?HpRoll::(Range|Fixed)\("
        for match in re.finditer(pattern, code):
            if variant not in re.findall(r"MonsterKind::(\w+)", match[1]):
                continue
            tail = code[match.end() - 1 :]
            depth = 0
            end = None
            for token in source._tokens(tail):
                depth += int(token.text == "(") - int(token.text == ")")
                if depth == 0:
                    end = match.end() - 1 + token.end
                    break
            assert end is not None
            rows.append(
                dict(
                    source._source(
                        s.CORE + "monsters.rs",
                        first + code.count("\n", 0, match.start()),
                        first + code.count("\n", 0, end),
                    )
                )
            )
            break
    chosen = {}
    for row in source._table_rows(s.CONTENT + "ascension_scaling.rs", variant):
        key = tuple(re.findall(r'"([A-Z_0-9]+)"|PowerKind::(\w+)', row["code"]))
        chosen[key] = dict(row)
    return tuple(rows + list(chosen.values()))
