"""组合题统一格式与本地统计回归；不运行对局或调用模型。"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from datagen.knowledge.combo import SYSTEM
from datagen.knowledge.combo.pool_stats import (
    SPECIAL_PREVIEW_RARITIES,
    normalize_card,
    sample_card_ids,
)
from datagen.knowledge.combo.report import (
    canonical_card_id,
    coverage_statistics,
    distribution,
    load_rows,
    render_preview,
    select_examples,
    support_statistics,
    validate_rows,
)
from datagen.knowledge.combo.turn_support import allowed_for_character


def _rows():
    rows = []
    for layer in range(1, 5):
        for split in ("train", "exam"):
            for index in range(10):
                label = "闭卷" if split == "exam" else "训练"
                question = f"第{layer}层{label}第{index}题，伤害是多少？"
                answer = {"伤害": index}
                answer_text = f"造成{index}点伤害，计算为{index}＋0＝{index}。"
                rows.append(
                    {
                        "id": f"{layer}.{split}.{index}",
                        "layer": layer,
                        "split": split,
                        "question": question,
                        "answer": answer,
                        "answer_text": answer_text,
                        "messages": [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": question},
                            {
                                "role": "assistant",
                                "content": answer_text
                                if split == "train"
                                else json.dumps(answer, ensure_ascii=False),
                            },
                        ],
                        "metadata": {
                            "game_version": "v0.111.0",
                            "preview_only": True,
                            "character": (
                                "Ironclad",
                                "Silent",
                                "Defect",
                                "Necrobinder",
                                "Regent",
                            )[index % 5],
                            "card_ids": [],
                            "relic_ids": [],
                            "source_count": 0,
                            "influence_sources": [],
                        },
                    }
                )
    return rows


def test_distribution_nearest_rank_and_empty_guard():
    assert distribution([5, 1, 3, 4, 2]) == {
        "count": 5,
        "min": 1,
        "median": 3,
        "p95": 5,
        "max": 5,
        "total": 15,
    }
    with pytest.raises(ValueError, match="为空"):
        distribution([])


def test_schema_validates_fixed_json_and_disjoint_questions():
    rows = _rows()
    validate_rows(rows)
    broken = copy.deepcopy(rows)
    broken[0]["id"] = broken[1]["id"]
    with pytest.raises(ValueError, match="重复"):
        validate_rows(broken)
    broken = copy.deepcopy(rows)
    broken[10]["messages"][2]["content"] = '{"伤害": 999}'
    with pytest.raises(ValueError, match="闭卷答案不一致"):
        validate_rows(broken)


def test_json_format_name_is_allowed_in_question():
    rows = _rows()
    rows[0]["question"] += "请用JSON回答。"
    rows[0]["messages"][1]["content"] = rows[0]["question"]
    validate_rows(rows)


@pytest.mark.parametrize("untranslated", ["STRIKE_IRONCLAD", "Temporary Strength"])
def test_preview_rejects_internal_identifiers_and_wrong_version(untranslated):
    rows = _rows()
    rows[0]["question"] += " " + untranslated
    with pytest.raises(ValueError, match="内部标识"):
        validate_rows(rows)
    rows = _rows()
    rows[0]["metadata"]["game_version"] = "v0.107.1"
    with pytest.raises(ValueError, match="版本"):
        validate_rows(rows)


def test_recorded_hand_limit_uses_engine_result():
    rows = _rows()
    rows[0]["metadata"]["initial_hand_size"] = 11
    with pytest.raises(ValueError, match="超过10张"):
        validate_rows(rows)
    rows = _rows()
    rows[0]["metadata"]["engine_state"] = {
        "deck": {"hand": [{}] * 11, "draw_pile": [], "discard_pile": []}
    }
    with pytest.raises(ValueError, match="超过10张"):
        validate_rows(rows)


def _summary_for_render():
    tokens = {
        f"{layer}.{split}": {"median": 123, "p95": 170}
        for layer in range(1, 5)
        for split in ("train", "exam")
    }
    return {
        "tokens": tokens,
        "pairs": {
            "hits": 20,
            "screened": 80,
            "attempted": 100,
            "screening_wall_seconds": 0.5,
            "full_estimate": {"total_attempts": 1000, "estimated_cpu_seconds": 120},
        },
    }


def test_preview_shows_four_verbatim_examples_per_layer_under_200_lines():
    rows = _rows()
    text, ids = render_preview(rows, _summary_for_render())
    assert len(text.splitlines()) <= 200
    assert len(ids) == len(set(ids)) == 16
    assert text.count("### ") == 16
    assert text.count("|---|---|---|---|---|") == 1
    assert "20/80（分母为成功四格夹具，25.00%）" in text
    assert "metadata" not in text and "uv run" not in text and "## 文件" not in text
    for layer in range(1, 5):
        selected = select_examples(rows, layer)
        assert len(selected) == 4
        assert [r["split"] for r in selected] == ["train"] * 3 + ["exam"]
        for row in selected:
            assert row["question"] in text
            assert row["messages"][2]["content"] in text


def test_coverage_counts_effective_entities_not_displayed_inventory():
    rows = _rows()
    rows[0]["metadata"].update(
        {
            "card_ids": ["BASH", "BASH+1", "ECHO_FORM_CARD"],
            "relic_ids": ["VAJRA", "VAJRA"],
            "source_count": 2,
            "complete_deck": ["STRIKE_IRONCLAD"] * 40,
            "displayed_relics": ["ANCHOR", "ORICHALCUM"],
        }
    )
    coverage = coverage_statistics(rows)
    assert coverage["1"]["distinct_cards"] == 2
    assert coverage["1"]["card_ids"] == ["BASH", "ECHO_FORM"]
    assert coverage["1"]["distinct_relics"] == 1
    assert coverage["1"]["multiple_sources"] == 1
    assert coverage["1"]["characters"] == dict.fromkeys(
        ("Ironclad", "Silent", "Defect", "Necrobinder", "Regent"), 4
    )


def test_support_counts_executions_and_rejects_silent_upgrade_fallback():
    variants = []
    for card in ("BASH", "WOUND", "ANGER"):
        for upgraded in (False, True):
            supported = card == "BASH" or (card == "ANGER" and not upgraded)
            variants.append(
                {
                    "card_id": card,
                    "upgraded_request": upgraded,
                    "supported": supported,
                    "native_card": {"upgraded": upgraded if supported else False},
                    "reason": None if supported else "missing_production_source",
                }
            )
    report = {
        "variants": variants,
        "identities": 3,
        "variant_requests": 6,
        "supported_identities": 999,
    }
    summary = support_statistics(report)
    assert summary["supported_identities"] == 2
    assert summary["supported_variant_requests"] == 3
    assert summary["unsupported_identities"] == 1
    assert summary["unsupported_identity_reasons"] == {"未找到生产实现": 1}
    initial = support_statistics(
        report,
        {
            "BASH": {"character": "ironclad"},
            "WOUND": {"character": "status"},
            "ANGER": {"character": "token"},
        },
        {
            "usable_card_ids": ["BASH", "WOUND", "ANGER"],
            "unavailable_reasons": {},
            "roles": {"BASH": "playable", "WOUND": "inert", "ANGER": "playable"},
        },
    )["initial_hand"]
    assert initial["usable_identities"] == initial["identities"] == 3
    assert initial["inert_identities"] == 1
    assert initial["unavailable_identities"] == 0
    inert_variants = copy.deepcopy(variants)
    inert_variants[2].update(supported=True, role="inert")
    with_inert = support_statistics({**report, "variants": inert_variants})
    assert with_inert["supported_identities"] == 3
    assert with_inert["executed_identities"] == 2
    assert with_inert["inert_only_identities"] == 1
    assert with_inert["executed_variant_requests"] == 3
    variants[1]["native_card"]["upgraded"] = False
    with pytest.raises(ValueError, match="静默退为基础牌"):
        support_statistics(report)


def test_preview_refuses_to_truncate_long_source_questions():
    rows = _rows()
    rows[0]["question"] = "局面原文\n" * 201
    with pytest.raises(ValueError, match="超过200行"):
        render_preview(rows, _summary_for_render())


def test_preview_keeps_requested_kinds_when_preferred_role_has_no_match():
    rows = _rows()
    for row in rows:
        row["metadata"]["fixture"] = {"kind": "card_card"}
    rows[1]["metadata"]["fixture"]["kind"] = "card_status"
    rows[2]["metadata"]["fixture"]["kind"] = "relic_relic"
    rows[10]["metadata"]["fixture"]["kind"] = "card_relic"
    assert [r["metadata"]["fixture"]["kind"] for r in select_examples(rows, 1)] == [
        "card_card",
        "card_status",
        "relic_relic",
        "card_relic",
    ]


def test_active_relics_excludes_supplementary_effects():
    rows = _rows()
    rows[0]["metadata"].update(
        relic_ids=["VAJRA", "ODDLY_SMOOTH_STONE"],
        influence_sources=[{"kind": "relic", "entity_id": "VAJRA"}],
        supplementary_sources=[{"kind": "relic", "entity_id": "ODDLY_SMOOTH_STONE"}],
    )
    coverage = coverage_statistics(rows)["1"]
    assert coverage["distinct_relics"] == 2
    assert coverage["active_relic_ids"] == ["VAJRA"]


def test_preview_includes_special_card_without_rewriting_the_question():
    rows = _rows()
    special = rows[7]
    special["metadata"]["hand_card_ids"] = ["BURN"]
    rows[0]["metadata"]["card_ids"] = ["CORRUPTION"]
    catalog = {"BURN": {"rarity": "Status"}, "CORRUPTION": {"rarity": "Ancient"}}
    selected = select_examples(rows, 1, catalog)
    assert special in selected
    assert len(selected) == 4
    assert [r["split"] for r in selected] == ["train", "train", "train", "exam"]


def test_early_quest_example_is_shown_without_losing_special_card_example():
    rows = _rows()
    early = rows[47]
    early["metadata"].update(scale_exception="early_quest", hand_card_ids=["EGG"])
    rows[46]["metadata"]["hand_card_ids"] = ["BURN"]
    catalog = {"EGG": {"rarity": "Quest"}, "BURN": {"rarity": "Status"}}
    selected = select_examples(rows, 3, catalog)
    assert early in selected
    assert any("BURN" in sample_card_ids(r, catalog) for r in selected)
    assert [r["split"] for r in selected] == ["train", "train", "train", "exam"]


@pytest.mark.parametrize("phrase", ["非最终预览", "完成一次公开选牌", "目标牌未升级"])
def test_preview_rejects_removed_annotations(phrase):
    rows = _rows()
    rows[0]["question"] += phrase
    with pytest.raises(ValueError):
        validate_rows(rows)


@pytest.mark.parametrize("phrase", ["＋敏捷0", "＋活力0", "1击共11×1＝11"])
def test_preview_rejects_redundant_calculation_terms(phrase):
    rows = _rows()
    rows[0]["answer_text"] += phrase
    with pytest.raises(ValueError):
        validate_rows(rows)


def test_multiple_hits_are_not_confused_with_one_hit():
    rows = _rows()
    rows[0]["answer_text"] = "11击共1×11＝11。"
    rows[0]["messages"][2]["content"] = rows[0]["answer_text"]
    validate_rows(rows)


def _saved_rows():
    root = Path(__file__).resolve().parents[1] / "data/knowledge/v0/preview_combo"
    expected = [
        root / f"{name}_{split}.jsonl"
        for name in ("pairs", "turns", "real", "identify")
        for split in ("train", "exam")
    ]
    if not all(path.exists() for path in expected):
        pytest.skip("本地组合样例尚未生成")
    return load_rows(root)


def test_saved_pair_diversity_and_negative_share():
    rows = _saved_rows()
    mechanisms = {"伤害", "格挡", "费用", "抽牌", "能量", "状态"}
    for layer in (1, 4):
        selected = [r for r in rows if r["layer"] == layer]
        assert mechanisms <= {r["metadata"]["interaction_type"] for r in selected}
        for split in ("train", "exam"):
            subset = [r for r in selected if r["split"] == split]
            negative = sum(r["metadata"]["negative_or_waste"] for r in subset)
            assert negative * 4 >= len(subset)


def test_saved_pair_comparisons_use_player_language():
    for row in _saved_rows():
        if row["layer"] not in (1, 4):
            continue
        assert "变化多少" not in row["question"]
        assert "比较值" not in row["answer_text"]
        assert "变化为" not in row["answer_text"]
        assert "实际补入手牌几张伤口" not in row["question"]
        assert "目标牌未升级" not in row["question"]
        assert "升级后的" not in row["question"]
        if (
            "FIDDLE" in row["metadata"]["relic_ids"]
            and row["metadata"]["interaction_type"] == "抽牌"
        ):
            answer = row["answer_text"]
            assert "小提琴" in answer and "抽牌" in answer and "回合" in answer
            assert any(term in answer for term in ("不能", "禁止", "无法"))


def test_saved_turn_hand_sizes_and_true_optimal_solutions():
    rows = [r for r in _saved_rows() if r["layer"] == 2]
    maximal = {"maximum_damage", "constrained_maximum_damage"}
    for split in ("train", "exam"):
        subset = [r for r in rows if r["split"] == split]
        assert sum(r["metadata"]["task"] in maximal for r in subset) * 2 > len(subset)
        assert (
            sum(r["metadata"]["task"] == "constrained_maximum_damage" for r in subset)
            >= 2
        )
    for row in rows:
        meta = row["metadata"]
        assert 4 <= len(meta["initial_state"]["deck"]["hand"]) <= 6
        assert meta["initial_state"]["player"]["energy"] == 3
        assert len(meta["fixture"]["relics"]) <= 3
        assert meta["search"]["global_complete"] is True
        if meta["task"] in maximal:
            solutions = meta["all_optimal_solutions"]
            assert solutions
            for solution in solutions:
                assert solution["damage"] == meta["search"]["maximum_damage"]
                assert solution["block"] >= meta["minimum_block"]
            if row["split"] == "exam":
                assert set(row["answer"]) == {"总伤害"}


def test_saved_five_character_and_entity_coverage():
    rows = _saved_rows()
    roles = {"Ironclad", "Silent", "Defect", "Necrobinder", "Regent"}
    for layer in (1, 2, 3, 4):
        selected = [r for r in rows if r["layer"] == layer]
        assert {r["metadata"]["character"] for r in selected} == roles
        for row in selected:
            meta = row["metadata"]
            assert isinstance(meta["source_count"], int)
            assert 0 <= meta["source_count"] <= len(meta["influence_sources"])
            assert (
                len(
                    {
                        json.dumps(source, sort_keys=True, ensure_ascii=False)
                        for source in meta["influence_sources"]
                    }
                )
                >= meta["source_count"]
            )
    for layer in (1, 4):
        selected = [r for r in rows if r["layer"] == layer]
        kinds = Counter(r["metadata"]["fixture"]["kind"] for r in selected)
        assert all(
            kinds[kind] >= 4 for kind in ("card_card", "card_status", "relic_relic")
        )
        for character in roles:
            groups = set()
            for row in selected:
                meta = row["metadata"]
                if meta["character"] != character:
                    continue
                fixture = meta["fixture"]
                identities = tuple(
                    sorted(canonical_card_id(fixture[key]) for key in ("a", "b"))
                )
                groups.add((fixture["kind"], identities))
            assert len(groups) >= 4


def test_saved_turn_pool_and_nonbasic_frequency():
    root = Path(__file__).resolve().parents[1]
    catalog = {
        r["id"]: r
        for r in json.loads((root / "gamedb/v0.111.0/cards.json").read_text())
    }
    seen: Counter[str] = Counter()
    rarity_slots: Counter[str] = Counter()
    card_ids = set()
    for row in _saved_rows():
        if row["layer"] != 2:
            continue
        meta = row["metadata"]
        assert meta["task"] in {"maximum_damage", "constrained_maximum_damage"}
        assert meta["search"]["global_complete"] is True
        for card in meta["initial_state"]["deck"]["hand"]:
            identifier = normalize_card(card["id"], catalog)
            card_ids.add(identifier)
            entity = catalog[identifier]
            rarity_slots[entity["rarity"]] += 1
            assert allowed_for_character(identifier, meta["character"])
            if entity["rarity"] != "Basic":
                seen[identifier] += 1
    assert len(card_ids) >= 35
    assert max(seen.values()) <= 3
    assert sum(rarity_slots.values()) == 125
    assert rarity_slots["Status"] == rarity_slots["Curse"] == 3


def test_event_visual_owner_and_shared_special_cards():
    assert allowed_for_character("CLASH", "Ironclad")
    assert not allowed_for_character("CLASH", "Silent")
    assert allowed_for_character("HELLO_WORLD", "Defect")
    assert not allowed_for_character("HELLO_WORLD", "Regent")
    assert allowed_for_character("BREAK", "Ironclad")
    assert not allowed_for_character("BREAK", "Silent")
    assert allowed_for_character("FEEDING_FRENZY", "Regent")
    assert allowed_for_character("SHIV", "Silent")


def test_saved_real_multisource_and_turn_questions():
    rows = [r for r in _saved_rows() if r["layer"] == 3]
    assert sum(r["metadata"]["source_count"] >= 2 for r in rows) * 2 > len(rows)
    assert sum(r["metadata"].get("trivial", False) for r in rows) <= 2
    kinds = Counter(r["metadata"]["question_type"] for r in rows)
    assert (
        7
        <= kinds["turn_maximum_damage"] + kinds["turn_constrained_maximum_damage"]
        <= 10
    )
    assert kinds["inactive_relics"] >= 1 and kinds["conflict"] >= 1
    early = [r for r in rows if r["metadata"].get("scale_exception") == "early_quest"]
    assert len(early) == 1
    assert "BYRDONIS_EGG" in early[0]["metadata"]["hand_card_ids"]
    for row in rows:
        meta = row["metadata"]
        if row not in early:
            assert 20 <= meta["deck_size"] <= 40
            assert 5 <= meta["relic_count"] <= 20
    for row in rows:
        assert "这张牌让敌人的生命减少" not in row["answer_text"]
        if row["metadata"]["question_type"].startswith("turn_"):
            assert row["metadata"]["search"]["global_complete"] is True


def test_saved_real_questions_use_player_language():
    for row in _saved_rows():
        if row["layer"] != 3:
            continue
        visible = row["question"] + row["answer_text"]
        for phrase in (
            "初始手牌",
            "目标为0号",
            "完全相同的当前时刻",
            "保留已生效状态",
            "与实际生命损失一致",
            "按引擎取整得",
            "基础伤害0，基础格挡0",
        ):
            assert phrase not in visible


def test_saved_preview_schema_when_present():
    root = Path(__file__).resolve().parents[1] / "data/knowledge/v0/preview_combo"
    expected = [
        root / f"{name}_{split}.jsonl"
        for name in ("pairs", "turns", "real", "identify")
        for split in ("train", "exam")
    ]
    if not all(p.exists() for p in expected):
        pytest.skip("本地组合样例尚未生成")
    validate_rows(load_rows(root))


def test_saved_document_is_current_compact_and_verbatim():
    root = Path(__file__).resolve().parents[1]
    output = root / "data/knowledge/v0/preview_combo"
    report = root / "log/提示词预览/知识组合题样例_v0.md"
    if not report.exists() or not (output / "summary.json").exists():
        pytest.skip("组合预览页尚未生成")
    rows = {r["id"]: r for r in _saved_rows()}
    summary = json.loads((output / "summary.json").read_text())
    text = report.read_text()
    assert len(text.splitlines()) <= 200
    assert text.count("### ") == 16
    assert text.count("| 项目 | 统计 |") == 1
    for layer in range(1, 5):
        assert (
            len([key for key in summary["preview_ids"] if rows[key]["layer"] == layer])
            == 4
        )
    catalog = {
        r["id"]: r
        for r in json.loads((root / "gamedb/v0.111.0/cards.json").read_text())
    }
    assert len(summary["rarities"]["categories"]) == 10
    assert sum(c["total"] for c in summary["rarities"]["categories"]) == 595
    assert "| 稀有度类别 | 总张数 |" in text
    assert all(
        c["layers"][str(layer)]["sample"] > 0
        for c in summary["rarities"]["categories"]
        for layer in range(1, 5)
    )
    for layer in range(1, 5):
        examples = [
            rows[i] for i in summary["preview_ids"] if rows[i]["layer"] == layer
        ]
        assert any(
            catalog[identifier]["rarity"] in SPECIAL_PREVIEW_RARITIES
            for row in examples
            for identifier in sample_card_ids(row, catalog)
        )
    for identifier in summary["preview_ids"]:
        assert rows[identifier]["question"] in text
        assert rows[identifier]["messages"][2]["content"] in text
    for method_section in ("uv run", "## 文件", "## 方法", "Y_AB", "metadata"):
        assert method_section not in text
