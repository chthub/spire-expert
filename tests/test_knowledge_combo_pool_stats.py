"""类别表使用实测准入和实际手牌，不把全牌组库存当作样例覆盖。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagen.knowledge.combo.pool_stats import (
    RARITY_LABELS,
    availability_sets,
    normalize_card,
    rarity_statistics,
    rarity_table,
    sample_card_ids,
)


def _catalog():
    return {
        "BASH": {"rarity": "Basic"},
        "BURN": {"rarity": "Status"},
        "SOUL": {"rarity": "Token"},
        "PARASITE": {"rarity": "Curse"},
    }


def _availability():
    return {
        "usable_card_ids": ["BASH", "BURN", "SOUL"],
        "unavailable_reasons": {"PARASITE": "绑定不支持"},
        "roles": {"BASH": "playable", "BURN": "inert", "SOUL": "playable"},
    }


def test_aliases_upgrades_and_actual_hand_occupants():
    catalog = _catalog()
    assert normalize_card("SOUL_CARD+1", catalog) == "SOUL"
    assert normalize_card("SLOTH_STATUS", {"SLOTH": {"rarity": "Status"}}) == "SLOTH"
    row = {
        "layer": 2,
        "metadata": {
            "card_ids": ["BASH+1"],
            "hand_card_ids": ["BURN"],
            "initial_state": {
                "deck": {
                    "hand": [{"id": "SOUL_CARD"}],
                    "draw_pile": [{"id": "PARASITE"}],
                }
            },
        },
    }
    assert sample_card_ids(row, catalog) == {"BASH", "BURN", "SOUL"}
    with pytest.raises(ValueError, match="未登记卡牌"):
        normalize_card("UNKNOWN", catalog)


def test_availability_is_exhaustive_disjoint_and_accepts_inert():
    usable, reasons, inert = availability_sets(_availability(), _catalog())
    assert usable == {"BASH", "BURN", "SOUL"}
    assert reasons == {"PARASITE": "绑定不支持"}
    assert inert == {"BURN"}
    missing = _availability()
    missing["unavailable_reasons"] = {}
    with pytest.raises(ValueError, match="完整且互斥"):
        availability_sets(missing, _catalog())
    duplicate = _availability()
    duplicate["usable_card_ids"] = ["BASH", "BURN", "SOUL", "PARASITE"]
    with pytest.raises(ValueError, match="完整且互斥"):
        availability_sets(duplicate, _catalog())


def test_rarity_table_recomputes_each_layer_and_shares_no_inventory_counts():
    catalog = _catalog()
    rows = [
        {"layer": 2, "metadata": {"hand_card_ids": ["BURN", "BURN+1", "SOUL_CARD"]}}
    ]
    stats = rarity_statistics(
        rows, catalog, {str(i): _availability() for i in range(1, 5)}
    )
    assert len(stats["categories"]) == 10
    assert sum(c["total"] for c in stats["categories"]) == 4
    categories = {c["rarity"]: c for c in stats["categories"]}
    assert categories["Status"]["layers"]["2"]["sample"] == 1
    assert categories["Status"]["layers"]["2"]["inert"] == 1
    assert categories["Status"]["layers"]["1"]["sample"] == 0
    assert categories["Curse"]["layers"]["3"]["unavailable_reasons"] == {
        "绑定不支持": 1
    }
    text = rarity_table(stats)
    assert len(text.splitlines()) == 12
    assert "层1、2、3、4：绑定不支持1张" in text
    assert "| 状态 | 1 | 1／0 | 1／1 | 1／0 | 1／0 |" in text


def test_sample_cannot_count_an_unavailable_identity():
    rows = [{"layer": 3, "metadata": {"hand_card_ids": ["PARASITE"]}}]
    with pytest.raises(ValueError, match="样例出现未准入身份"):
        rarity_statistics(
            rows, _catalog(), {str(i): _availability() for i in range(1, 5)}
        )


def test_catalog_has_all_ten_categories_with_595_identities():
    root = Path(__file__).resolve().parents[1]
    catalog = json.loads((root / "gamedb/v0.111.0/cards.json").read_text())
    assert len(catalog) == 595
    assert {card["rarity"] for card in catalog} == set(RARITY_LABELS)
    expected = {
        "Basic": 19,
        "Common": 100,
        "Uncommon": 230,
        "Rare": 160,
        "Ancient": 19,
        "Event": 19,
        "Curse": 18,
        "Status": 16,
        "Token": 10,
        "Quest": 4,
    }
    assert {
        rarity: sum(c["rarity"] == rarity for c in catalog) for rarity in expected
    } == expected
