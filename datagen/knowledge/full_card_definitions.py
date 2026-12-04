"""合并两个不相交的卡牌生产定义补充；保持证据层级，不代替执行检查。"""

from __future__ import annotations

from typing import Any

from datagen.knowledge import full_card_definitions_a, full_card_definitions_b


def overrides() -> dict[tuple[str, str, bool], dict[str, Any]]:
    result = {}
    for module in (full_card_definitions_a, full_card_definitions_b):
        for key, value in module.overrides().items():
            if key in result:
                raise ValueError(f"卡牌生产定义分片重复：{key}")
            if (
                value["evidence_kind"] != "production_definition"
                or not value["sources"]
            ):
                raise ValueError(f"卡牌生产定义缺少来源：{key}")
            if any(source["game_version"] != "v0.111.0" for source in value["sources"]):
                raise ValueError(f"卡牌生产定义版本不符：{key}")
            if type(value["value"]) not in (int, float):
                raise ValueError(f"卡牌生产定义不是数值：{key}")
            result[key] = {**value, "game_version": "v0.111.0", "value_kind": "numeric"}
    return result


def unresolved() -> list[dict[str, Any]]:
    return full_card_definitions_a.unresolved() + full_card_definitions_b.unresolved()
