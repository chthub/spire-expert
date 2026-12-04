"""595身份的类别、分层准入和实际手牌／题意覆盖；不启动模拟器。"""

from __future__ import annotations

from collections import Counter
from typing import Any

Record = dict[str, Any]
RARITY_LABELS = {
    "Basic": "基础",
    "Common": "普通",
    "Uncommon": "罕见",
    "Rare": "稀有",
    "Ancient": "先古",
    "Event": "事件",
    "Curse": "诅咒",
    "Status": "状态",
    "Token": "衍生",
    "Quest": "任务",
}
SPECIAL_PREVIEW_RARITIES = {"Ancient", "Event", "Curse", "Status"}


def normalize_card(identifier: str, catalog: dict[str, Record]) -> str:
    identifier = identifier.split("+", 1)[0]
    if identifier in catalog:
        return identifier
    alias = {"SLOTH_STATUS": "SLOTH"}.get(identifier, identifier.removesuffix("_CARD"))
    if alias in catalog:
        return alias
    raise ValueError(f"覆盖记录存在未登记卡牌：{identifier}")


def sample_card_ids(row: Record, catalog: dict[str, Record]) -> set[str]:
    """只计题意和当前完整手牌，不以整副牌组或无关选项充覆盖。"""
    meta = row["metadata"]
    identifiers = list(meta.get("card_ids", [])) + list(meta.get("hand_card_ids", []))
    if row["layer"] == 2:
        identifiers += [
            c["id"]
            for c in meta.get("initial_state", {}).get("deck", {}).get("hand", [])
        ]
    return {normalize_card(i, catalog) for i in identifiers}


def availability_sets(
    availability: Record, catalog: dict[str, Record]
) -> tuple[set[str], dict[str, str], set[str]]:
    usable = {normalize_card(i, catalog) for i in availability["usable_card_ids"]}
    reasons = {
        normalize_card(i, catalog): str(reason)
        for i, reason in availability["unavailable_reasons"].items()
    }
    if usable & reasons.keys() or usable | reasons.keys() != catalog.keys():
        raise ValueError("分层准入必须完整且互斥地覆盖全部卡牌身份")
    if any(not reason.strip() for reason in reasons.values()):
        raise ValueError("不可用卡牌缺少原因分类")
    inert = {
        normalize_card(i, catalog)
        for i, role in availability.get("roles", {}).items()
        if role == "inert"
    }
    if not inert <= usable:
        raise ValueError("占位身份未列入可用集合")
    return usable, reasons, inert


def rarity_statistics(
    rows: list[Record],
    catalog: dict[str, Record],
    layer_availability: dict[str, Record],
) -> Record:
    unknown = {c["rarity"] for c in catalog.values()} - RARITY_LABELS.keys()
    if unknown:
        raise ValueError(f"未登记的稀有度类别：{sorted(unknown)}")
    audited = {
        layer: availability_sets(layer_availability[layer], catalog)
        for layer in ("1", "2", "3", "4")
    }
    samples = {
        layer: set().union(
            *(
                sample_card_ids(row, catalog)
                for row in rows
                if str(row["layer"]) == layer
            )
        )
        for layer in audited
    }
    for layer, (usable, _, _) in audited.items():
        if missing := samples[layer] - usable:
            raise ValueError(f"第{layer}层样例出现未准入身份：{sorted(missing)}")
    categories = []
    for rarity, label in RARITY_LABELS.items():
        identities = {i for i, card in catalog.items() if card["rarity"] == rarity}
        layers = {}
        for layer, (usable, reasons, inert) in audited.items():
            layers[layer] = {
                "usable": len(identities & usable),
                "inert": len(identities & inert),
                "sample": len(identities & samples[layer]),
                "sample_card_ids": sorted(identities & samples[layer]),
                "unavailable_reasons": dict(
                    Counter(reasons[i] for i in identities & reasons.keys())
                ),
            }
        categories.append(
            {
                "rarity": rarity,
                "label": label,
                "total": len(identities),
                "layers": layers,
            }
        )
    return {
        "identities": len(catalog),
        "scope": "各层已验证的原生执行、合法性或占位能力，具体组合另核；样例计手牌和题意卡，升级合并，不计整副牌组背景",
        "categories": categories,
    }


def rarity_table(stats: Record) -> str:
    lines = [
        "| 稀有度类别 | 总张数 | 第1层可用／样例 | 第2层可用／样例 | 第3层可用／样例 | 第4层可用／样例 | 不可用原因分类 |",
        "|---|---|---|---|---|---|---|",
    ]
    for category in stats["categories"]:
        layers = category["layers"]
        cells = [
            f"{layers[layer]['usable']}／{layers[layer]['sample']}"
            for layer in ("1", "2", "3", "4")
        ]
        reasons = []
        grouped: dict[tuple[tuple[str, int], ...], list[str]] = {}
        for layer in ("1", "2", "3", "4"):
            counts = tuple(sorted(layers[layer]["unavailable_reasons"].items()))
            if counts:
                grouped.setdefault(counts, []).append(layer)
        for counts, owners in grouped.items():
            reasons.append(
                "层"
                + "、".join(owners)
                + "："
                + "、".join(f"{reason}{n}张" for reason, n in counts)
            )
        lines.append(
            "| "
            + " | ".join(
                [
                    category["label"],
                    str(category["total"]),
                    *cells,
                    "；".join(reasons) or "—",
                ]
            )
            + " |"
        )
    return "\n".join(lines)
