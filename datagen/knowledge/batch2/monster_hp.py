"""敌人v0.111.0生命区间的受限生产表达式求值。"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from datagen.knowledge import source

CORE = source.CORE


def function(path: str, name: str) -> dict[str, Any]:
    return dict(source._fn(path, name))


def arguments(text: str) -> list[str]:
    return [value.strip() for value in text.split(",") if value.strip()]


@lru_cache(maxsize=1276)
def bounds(ident: str, variant: str, ascension: int) -> tuple[int, int]:
    # 仅这两种实体在v0.111生效覆盖；v0.113的Axebot分支已由公共specializer裁掉。
    if ident in {"EXOSKELETON", "ENTOMANCER"}:
        override = function(CORE + "monsters.rs", "hp_roll_for")["code"]
        if ident == "EXOSKELETON":
            assert (
                "ToughEnemies, 26, 24" in override
                and "ToughEnemies, 30, 28" in override
            )
            return (26, 30) if ascension >= 8 else (24, 28)
        assert "ToughEnemies, 165, 145" in override
        return (165, 165) if ascension >= 8 else (145, 145)
    code = function(CORE + "monsters.rs", "hp_roll")["code"]
    pattern = r"((?:MonsterKind::\w+\s*\|\s*)*MonsterKind::\w+)\s*=>\s*(?:\{\s*)?HpRoll::(Range|Fixed)\("
    for match in re.finditer(pattern, code):
        if variant not in re.findall(r"MonsterKind::(\w+)", match[1]):
            continue
        tail = code[match.end() - 1 :]
        ts = source._tokens(tail)
        # 这里只需要第一个平衡圆括号，不要求后面的match尾部自成语法块。
        depth = 0
        end = None
        for t in ts:
            depth += int(t.text == "(") - int(t.text == ")")
            if depth == 0:
                end = t.start
                break
        assert end is not None
        expression = tail[1:end]
        expression = re.sub(
            r"get_value_if_ascension\(\s*ascension,\s*ToughEnemies,\s*(\d+),\s*(\d+)\s*\)",
            lambda m: m[1 if ascension >= 8 else 2],
            expression,
        )
        values = arguments(expression)
        assert all(re.fullmatch(r"\d+", v) for v in values), (ident, values)
        numbers = tuple(map(int, values))
        return (
            (numbers[0], numbers[0])
            if match[2] == "Fixed"
            else (numbers[0], numbers[1])
        )
    raise ValueError(f"尚未支持的生产生命表达式：{ident}")
