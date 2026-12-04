"""公开路线文本的显示规范化；只改已知路线字段，不读取环境或解析私有 AST。

路线 DSL 忽略空白。公开 snapshot 先把路线换行规范为空格，两种序列化共享该值；
文本端再以标准 YAML plain 续行展示，引N定义之间的单空格由 YAML 自然折叠还原。
非路线的真实换行不在这里处理，也不能由 renderer 偷换为空格。
"""
from __future__ import annotations

import re
from typing import Any

_ROUTE_FIELDS = frozenset({
    "expression", "表达式", "planned_route", "当前计划路线",
    "remaining_expression", "剩余表达式",
})
_NATIVE_FIELDS = frozenset({"native_routes", "原生路线"})
_DEFINITION = re.compile(r"引\d+[:：]")
_DEFINITION_BOUNDARY = re.compile(r" (?=引\d+[:：])")


def _canonical_route(value: str) -> str:
    value = " ".join(value.split())
    definitions = list(_DEFINITION.finditer(value))
    main = value[:definitions[0].start()].rstrip() if definitions else value
    # 裸 '[' 会被 YAML 当作 flow sequence；圆括号属于同一 DSL 且不改变绑定。
    if main.startswith("["):
        main = f"({main})"
    parts = [main]
    for index, match in enumerate(definitions):
        end = definitions[index + 1].start() if index + 1 < len(definitions) else len(value)
        # ASCII冒号后不留空格，避免定义行被 YAML 识别为 mapping。
        parts.append(match[0] + value[match.end():end].strip())
    return " ".join(parts)


def normalize_route_scalars(snapshot: dict[str, Any]) -> dict[str, Any]:
    """返回深层新容器，规范化已知路线字段／原生表达式行；不改输入及其他值。"""
    def visit(value: Any, *, native: bool = False) -> Any:
        if isinstance(value, dict):
            result = {}
            for key, child in value.items():
                if key in _ROUTE_FIELDS and isinstance(child, str):
                    result[key] = _canonical_route(child)
                elif (key == "表达式行" or native and key == "lines") and isinstance(child, list):
                    result[key] = [_canonical_route(line) if isinstance(line, str) else visit(line, native=native)
                                   for line in child]
                else:
                    result[key] = visit(child, native=native or key in _NATIVE_FIELDS)
            return result
        if isinstance(value, list):
            return [visit(child, native=native) for child in value]
        return value

    return visit(snapshot)


def split_route_scalar(value: str) -> tuple[str, ...]:
    """仅拆 canonical 单空格分隔的引N定义；各行以空格重连必须逐字符还原原值。

    未规范化的换行／缩进／多空格原样保留，交给普通 YAML 字符串表示。
    此函数不归一化输入、不展开引用，也不增加任何解析协议。
    """
    if any(c in value for c in "\t\r\n\x85\u2028\u2029"):
        return (value,)
    parts = tuple(_DEFINITION_BOUNDARY.split(value))
    if len(parts) < 2 or any(not part or part != part.strip() for part in parts):
        return (value,)
    return parts
