"""敌人中文规则、紧凑数值表与保持缩进的生产源码展示。"""

from __future__ import annotations

import json
import re
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from typing import Any

from datagen.knowledge import source
from datagen.knowledge import terminology as T
from datagen.knowledge.batch2 import monster_engine as eng
from datagen.knowledge.batch2 import monster_source as src
from datagen.knowledge.batch2 import monster_support as s
from datagen.knowledge.batch2.source_layout import clean_code

Record = dict[str, Any]

def enemy_name(ident: str) -> str:
    """敌人名称一律按 id 从术语表取（残杀千足虫各段、实验体的称呼见 terminology）。"""
    return T.monster_name(ident)


def move_name(ident: str, move: str) -> str:
    """招式按命名规则取名：有标题用标题，无标题写“无名称的行动（意图与效果）”。"""
    return T.move_label(ident, move)


@lru_cache(maxsize=1)
def labels() -> dict[str, str]:
    result = {}
    for kind in ("powers", "cards"):
        for row in json.loads((s.ROOT / f"gamedb/{s.VERSION}/{kind}.json").read_text()):
            result[row["id"]] = row["name"]["zhs"]
    return result


_labels = labels


def _effect_code(ident: str, move: str) -> str:
    graph = src.graph(ident)
    name = graph["nodes"].get(move, {}).get("effect")
    records = {r["symbol"]: r["code"] for r in src.bundle(ident)}
    queue = [name] if name in records else []
    seen: set[str] = set()
    out = []
    while queue:
        symbol = queue.pop()
        if symbol in seen:
            continue
        seen.add(symbol)
        code = records[symbol]
        out.append(code)
        queue.extend(
            token
            for token in re.findall(r"\b[a-z_]\w*\b", code)
            if token in records and token not in seen
        )
    return "\n".join(out)


def _pile(code: str, card: str) -> str:
    for args in src.calls(code, "spawn_" + card.lower()):
        for arg in args:
            if "PileKind::" in arg:
                kind = arg.rsplit("::", 1)[-1]
                return {
                    "Discard": "弃牌堆",
                    "Hand": "手牌",
                    "Draw": "抽牌堆",
                    "DrawPile": "抽牌堆",
                }.get(kind, "")
    kinds = set(re.findall(r"PileKind::(\w+)", code))
    if len(kinds) == 1:
        return {
            "Discard": "弃牌堆",
            "Hand": "手牌",
            "Draw": "抽牌堆",
            "DrawPile": "抽牌堆",
        }.get(next(iter(kinds)), "")
    return ""


def action_cell(ident: str, move: str, step: Record) -> str:
    if "subject" in step["before"]:
        before = step["before"]["subject"]
        after = step["after"]["subject"] if step["after"] else None
    else:
        before = step["before"]["enemies"][0]
        after = step["after"]["enemies"][0] if step["after"] else None
    parts = [
        f"{i['amount']}×{i.get('times', 1)}"
        for i in before["intents"]
        if i["kind"] == "Attack"
    ]
    code = _effect_code(ident, move)
    if after:
        if after["block"] > 0 and (
            any(i["kind"] == "Defend" for i in before["intents"]) or "GainBlock" in code
        ):
            parts.append(f"获得{after['block']}格挡")
        if (
            any(i["kind"] == "Buff" for i in before["intents"])
            or "apply_power_to_creature" in code
        ):
            for power, amount in after["powers"].items():
                gain = amount - before["powers"].get(power, 0)
                if gain > 0:
                    parts.append(f"自身{_labels()[power]}＋{gain}")
        for power, amount in step["after"]["player_powers"].items():
            change = amount - step["before"]["player_powers"].get(power, 0)
            if change:
                parts.append(
                    f"玩家{_labels()[power]}{'＋' if change > 0 else '－'}{abs(change)}"
                )
        for card, amount in step["after"]["cards"].items():
            count = amount - step["before"]["cards"].get(card, 0)
            if count > 0 and ("spawn_" + card.lower() in code or not code):
                where = _pile(code, card)
                parts.append(
                    f"放{count}张{_labels()[card]}到{where}"
                    if where
                    else f"加入{count}张{_labels()[card]}"
                )
        old_uids = {e["uid"] for e in step["before"]["enemies"]}
        spawned = Counter(
            e["kind"]
            for e in step["after"]["enemies"]
            if e["uid"] not in old_uids and e["hp"] > 0
        )
        if "spawn_enemy" in code or "spawn_bot" in code or "spawn_egg" in code:
            parts.extend(
                f"召唤{n}只{enemy_name(s.snake(kind))}" for kind, n in spawned.items()
            )
        if after["hp"] > before["hp"]:
            parts.append(f"生命恢复至{after['hp']}")
    if not parts:
        kinds = {i["kind"] for i in before["intents"]}
        if "Sleep" in kinds:
            return "沉睡"
        if "Stun" in kinds:
            return "眩晕"
        if "Escape" in kinds:
            return "逃跑"
        if not kinds or kinds <= {"Unknown", "Hidden"}:
            return "不行动"
    return "；".join(dict.fromkeys(parts))


def numeric_rows(
    ident: str, data: Record | None = None
) -> tuple[list[str], list[list[str]], list[str]]:
    data = eng.collect(ident) if data is None else data
    moves = list(dict.fromkeys(data["declared"] + data["observed"]))
    names = ["生命"] + [move_name(ident, move) for move in moves]
    columns = []
    for a in range(11):
        low, high = src.initial_hp_bounds(ident, a)
        values = [str(low) if low == high else f"{low}—{high}"]
        for move in moves:
            step = data["samples"][a].get(move)
            if ident == "TEST_SUBJECT" and move == "RESPAWN":
                restored = list(
                    dict.fromkeys(
                        event["after"]["hp"]
                        for record in data["records"]
                        if record["ascension"] == a
                        for event in record["phase_events"]
                        if event.get("internal_state") == "RESPAWN"
                    )
                )
                values.append(
                    "复活至" + "／".join(map(str, restored)) + "生命"
                    if restored
                    else ""
                )
            else:
                value = action_cell(ident, move, step) if step else ""
                if step and ident == "THE_FORGOTTEN" and move == "DREAD":
                    value = (
                        f"敏捷{step['before']['subject']['powers'].get('DEXTERITY', 0)}时"
                        + value
                    )
                elif value and ident == "WATERFALL_GIANT" and move == "PRESSURE_GUN":
                    value = "首次" + value
                values.append(value)
        columns.append(values)
    # 只按整个数值列的真实变化切分进阶组。
    groups: list[tuple[int, int, list[str]]] = []
    for a, values in enumerate(columns):
        if groups and values == groups[-1][2]:
            first, _, old = groups[-1]
            groups[-1] = first, a, old
        else:
            groups.append((a, a, values))
    headers = [f"进阶{a}" if a == b else f"进阶{a}—{b}" for a, b, _ in groups]
    rows = [[values[i] for _, _, values in groups] for i in range(len(names))]
    keep = [i for i, row in enumerate(rows) if any(row)]
    return [names[i] for i in keep], [rows[i] for i in keep], headers


def number_table(ident: str, data: Record | None = None) -> str:
    names, rows, headers = numeric_rows(ident, data)
    lines = [
        "| 生命／招式 | " + " | ".join(headers) + " |",
        "|---|" + "---|" * len(headers),
    ]
    lines.extend(
        "| " + name + " | " + " | ".join(row) + " |"
        for name, row in zip(names, rows, strict=True)
    )
    return "\n".join(lines)


def natural_numbers(ident: str, data: Record | None = None) -> str:
    names, rows, headers = numeric_rows(ident, data)
    return "\n".join(
        name
        + "："
        + "；".join(
            f"{group}：{value}"
            for group, value in zip(headers, row, strict=True)
            if value
        )
        + "。"
        for name, row in zip(names, rows, strict=True)
    )


def source_text(records: list[Record] | tuple[Record, ...]) -> str:
    blocks = []
    seen = set()
    for record in records:
        key = record["path"], record["start_line"], record["end_line"]
        if key in seen:
            continue
        seen.add(key)
        if record.get(
            "layout"
        ) == "production_indentation_and_line_breaks" or record.get("symbol"):
            code = record["code"].rstrip()
        else:
            code = "\n".join(
                source._file(record["path"]).splitlines()[
                    record["start_line"] - 1 : record["end_line"]
                ]
            )
            code = source.specialize_v0111(code)[0].rstrip()
        code = clean_code(code)
        blocks.append(f"{record['path'].rsplit('/', 1)[-1]}\n```rust\n{code}\n```")
    return "\n\n".join(blocks)


def probability(value: float) -> str:
    ratio = Fraction(value).limit_denominator(1200)
    return (
        str(ratio.numerator)
        if ratio.denominator == 1
        else f"{ratio.numerator}/{ratio.denominator}"
    )


def real_moves(ident: str) -> list[str]:
    own = [
        move_name(ident, key)
        for key, n in src.graph(ident)["nodes"].items()
        if n["type"] == "move"
    ]
    module = src.graph(ident)["module"]
    act = module.split("_", 1)[0]
    for other in sorted(set(s.inventory_variants()) - s.TEST_FIXTURES):
        if other == ident or src.graph(other)["module"].split("_", 1)[0] != act:
            continue
        own.extend(
            move_name(other, key)
            for key, n in src.graph(other)["nodes"].items()
            if n["type"] == "move"
        )
    # shared事件怪没有足够不同招式时，使用同一事件区存在的真实攻击。
    if len(set(own)) < 4:
        for other in ("NIBBIT", "AEONGLASS", "FROG_KNIGHT"):
            own.extend(
                move_name(other, key)
                for key, n in src.graph(other)["nodes"].items()
                if n["type"] == "move"
            )
    return list(dict.fromkeys(own))
