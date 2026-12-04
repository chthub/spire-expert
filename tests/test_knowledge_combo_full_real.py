"""第三层全量接口及真实小规模端到端验收；不调用LLM或重跑Teacher。"""

from __future__ import annotations

import json
import stat
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.combo import full_real as full
from datagen.knowledge.combo.turn_support import canonical

SMOKE = Path("data/knowledge/v0/full_combo_real_smoke_v2")
Record = dict[str, Any]


@pytest.fixture(scope="module")
def rows() -> list[Record]:
    paths = [SMOKE / f"real_{split}.jsonl" for split in ("train", "exam")]
    if not all(p.exists() for p in paths):
        pytest.skip("先运行第三层小规模真实生成验收")
    return [
        json.loads(line) for path in paths for line in path.read_text().splitlines()
    ]


def test_hand_key_ignores_order_upgrade_and_keeps_multiplicity() -> None:
    assert full.hand_key(["CLAW+1", "DEFEND_DEFECT", "CLAW"]) == full.hand_key(
        ["CLAW", "CLAW", "DEFEND_DEFECT+1"]
    )
    assert full.hand_key(["CLAW", "CLAW"]) != full.hand_key(["CLAW"])


def test_canonical_public_ids_and_exact_rarity_targets() -> None:
    assert full._cid("DOWSING_ROD") == "DOWSING_ROD"
    assert full._cid("DowsingRod") == "DOWSING_ROD"
    assert full._cid("STRIKE_IRONCLAD+1") == "STRIKE_IRONCLAD"
    ids = ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "APPARITION", "DOWSING"]
    targets = full._rarity_targets(7, ids)
    assert sum(targets.values()) == 7 and targets["Basic"] >= 3


def test_localization_preserves_meaning_and_longest_power_name() -> None:
    text = full._localize_full_text(
        "Temporary Strength Down 3；Temporary Strength 2；Temporary Focus 1；Temporary Dexterity 4；DenseVegetationWriggler"
    )
    assert text == "临时失去力量 3；临时力量 2；临时集中 1；临时敏捷 4；扭动虫"


def test_coverage_replacement_increases_missing_identity_count() -> None:
    def row(seed: int, hand: list[str]) -> Record:
        return {
            "split": "train",
            "metadata": {
                "seed": seed,
                "action_prefix": [],
                "public_state_key": str(seed),
                "primary_card_id": "DEFEND_DEFECT",
                "question_type": "single",
                "source_count": 2,
                "character": "Defect",
                "card_ids": ["DEFEND_DEFECT"],
                "hand_card_ids": hand,
            },
        }

    rows = [row(i, ["SHAME"] if i < 2 else ["STRIKE_DEFECT"]) for i in range(6)]
    selected = {"train": rows, "exam": []}
    full._ensure_context_coverage(
        selected,
        rows + [row(99, ["SHAME"])],
        {"usable_card_ids": ["SHAME"], "protocol_applicable_ids": ["SHAME"]},
    )
    assert sum("SHAME" in full._coverage_ids(r) for r in selected["train"]) == 3


def test_full_coverage_counts_union_once_and_choice_is_not_hand() -> None:
    row = {
        "metadata": {
            "card_ids": ["SLOTH", "STRIKE_IRONCLAD"],
            "hand_card_ids": ["STRIKE_IRONCLAD", "STRIKE_IRONCLAD", "MURDER"],
        }
    }
    assert full._coverage_ids(row) == {"SLOTH", "STRIKE_IRONCLAD", "MURDER"}
    assert "SLOTH" not in row["metadata"]["hand_card_ids"]
    assert full.canonical("SLOTH_STATUS") == "SLOTH"


def test_choice_only_native_effect_replay_without_fake_hand_slot() -> None:
    paths = sorted((full.DEFAULT_OUTPUT / "real_candidates").glob("*_choice_*.json"))
    if not paths:
        pytest.skip("真实知识恶魔选择后样本尚未生成")
    found = set()
    for path in paths:
        for row in json.loads(path.read_text())["rows"]:
            m = row["metadata"]
            found.add(m["primary_card_id"])
            assert m["question_type"] == "choice_effect"
            assert m["primary_card_id"] not in m["hand_card_ids"]
            assert m["primary_card_id"] in m["card_ids"]
            result = full.replay_record(row)
            assert result["ok"], result
    assert found == {"DISINTEGRATION", "MIND_ROT", "SLOTH", "WASTE_AWAY"}


def test_background_calculated_card_uses_clean_static_rule() -> None:
    actual = {"id": "STACK", "upgraded": False, "base_damage": 0, "base_block": 0}
    public = full.real._printed_card(actual, {"效果说明": "", "关键词": []})
    assert "弃牌堆" in public["效果说明"] and "Calculated" not in public["效果说明"]


def test_relic_count_and_cooldown_share_current_combat_list() -> None:
    row = {
        "metadata": {
            "numeric_parameters": {
                "cards": [],
                "player_relics": [
                    {"id": "PAELS_LEGION", "counter": 1},
                    {"id": "ETERNAL_FEATHER"},
                ],
            }
        }
    }
    text = full._localized_question_for_row(row, "遗物（6件）：旧清单。\n手牌：无。")
    assert "遗物（2件）" in text and "冷却计数1" in text
    assert "每次玩家回合开始减1" in text and "1回合" not in text
    assert "佩尔的士兵" in text and "永恒羽毛" in text


def test_tender_prefix_change_explains_followup_dexterity() -> None:
    path = full.DEFAULT_OUTPUT / "real_candidates/train_Defect_74200017.json"
    if not path.exists():
        pytest.skip("原始定向帧尚未生成")
    rows = json.loads(path.read_text())["rows"]
    row = next(
        r
        for r in rows
        if "先内存清理、消耗打碎，再引雷针" in r["question"]
        and len(r["metadata"]["action_prefix"]) == 424
    )
    m = row["metadata"]
    snapshot = json.loads(Path(m["private_snapshot"]).read_text())["snapshots"][
        m["snapshot_index"]
    ]
    text = full._prefix_change_text(row, snapshot)
    assert "敏捷由1变为0" in text and "柔嫩" in text


def test_forged_sword_uses_current_instance_damage_in_all_formats() -> None:
    row = {
        "metadata": {
            "numeric_parameters": {
                "cards": [{"id": "SOVEREIGN_BLADE", "base_damage": 16}]
            }
        }
    }
    question = "手牌：君王之剑（2费）：造成10点伤害。"
    assert (
        full._localized_question_for_row(row, question)
        == "手牌：君王之剑（2费）：造成16点伤害。"
    )
    actual = {
        "id": "SOVEREIGN_BLADE",
        "upgraded": False,
        "base_damage": 16,
        "base_block": 0,
    }
    assert full.formula.printed_description(actual) == "造成16点伤害。"


def test_early_quest_does_not_allow_late_or_oversized_cache() -> None:
    bad = {
        "metadata": {
            "deck_size": 42,
            "relic_count": 10,
            "act": 3,
            "scale_exception": "early_quest",
            "hand_card_ids": ["DOWSING"],
            "question_type": "single",
        }
    }
    assert full._expanded_rows([{"rows": [bad]}]) == []


def test_text_simplifies_only_tautologies_and_preserves_single_rounding() -> None:
    assert (
        full._localize_full_text("打击（升级）：7＝7。14－7＝7。")
        == "打击+：7。14－7＝7。"
    )
    text = "9×虚弱0.75×易伤1.5＝10.125，向下取整为10"
    assert full._localize_full_text(text) == text
    assert "乘区合成后一次向下取整" in full._localize_full_text("12×易伤1.5＝18")


def test_formal_counts_rarity_and_coverage_stats_when_present() -> None:
    path = full.DEFAULT_OUTPUT / "real_stats.json"
    if not path.exists():
        pytest.skip("正式数据尚未生成")
    stats = json.loads(path.read_text())
    assert (stats["train"], stats["exam"]) == (6000, 300)
    for split in ("train", "exam"):
        assert len(stats["rarity_quotas"][split]) == 10
        assert all(
            v["target"] == v["actual"] for v in stats["rarity_quotas"][split].values()
        )
        assert set(stats["ascension_counts"][split]) == {str(a) for a in range(11)}
    assert stats["protocol_applicable_identities"] == 468
    assert 447 <= stats["identities_at_least_three"] <= 468
    assert len(stats["coverage_shortfalls"]) == 490 - stats["identities_at_least_three"]


def test_replay_checks_initial_hand_not_only_final_number(rows: list[Record]) -> None:
    row = json.loads(json.dumps(rows[0]))
    row["metadata"]["hand_card_ids"] = ["WRONG_ID"]
    result = full.replay_record(row)
    assert not result["ok"] and "初手" in result["reason"]


def test_protocol_keeps_baseline_and_explains_inapplicable_ids() -> None:
    path = full.DEFAULT_OUTPUT / "real_initial_availability.json"
    if not path.exists():
        pytest.skip("正式协议审计尚未落盘")
    manifest = json.loads(path.read_text())
    if "protocol_applicable_ids" not in manifest:
        pytest.skip("可达性审计尚未合并")
    assert len(manifest["usable_card_ids"]) == 490
    assert len(manifest["protocol_applicable_ids"]) == 468
    assert len(manifest["protocol_inapplicable"]) == 22
    assert set(manifest["protocol_applicable_ids"]) | set(
        manifest["protocol_inapplicable"]
    ) == set(manifest["usable_card_ids"])
    assert all(
        r["status"] in {"multiplayer_only", "excluded_event"}
        for r in manifest["protocol_inapplicable"].values()
    )


def test_worker_bounds_do_not_start_generation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="workers"):
        full.generate(tmp_path, workers=33)
    with pytest.raises(ValueError, match="workers"):
        full.generate(tmp_path, workers=0)


def test_full_rows_schema_and_messages(rows: list[Record]) -> None:
    for row in rows:
        m = row["metadata"]
        assert row["layer"] == 3 and m["preview_only"] is False
        assert m["source_seed"] == m["seed"] > 19
        assert m["source_character"] == m["character"]
        assert m["neow_start"] and m["game_version"] == "v0.111.0"
        assert 0 <= m["ascension"] <= 10
        assert m["mechanism_group"] and m["variation_group"] and m["numeric_parameters"]
        assert row["messages"][1]["content"] == row["question"]
        assert row["messages"][2]["content"] == (
            row["answer_text"]
            if row["split"] == "train"
            else json.dumps(row["answer"], ensure_ascii=False)
        )
        assert m["source_count"] == len(m["influence_sources"])
        assert len(m["hand_card_ids"]) <= 10
        assert "完成一次公开选牌" not in row["question"]
        if not m.get("scale_exception"):
            assert 20 <= m["deck_size"] <= 40 and 5 <= m["relic_count"] <= 20
        for key in ('"wire"', '"rng"', '"rng_counters"', '"draw_pile"'):
            assert key not in json.dumps(row, ensure_ascii=False)


def test_seed_and_initial_hand_split_isolation(rows: list[Record]) -> None:
    train = [r for r in rows if r["split"] == "train"]
    exam = [r for r in rows if r["split"] == "exam"]
    assert {r["metadata"]["source_seed"] for r in train}.isdisjoint(
        {r["metadata"]["source_seed"] for r in exam}
    )
    assert {full.hand_key(r["metadata"]["hand_card_ids"]) for r in train}.isdisjoint(
        {full.hand_key(r["metadata"]["hand_card_ids"]) for r in exam}
    )
    assert all(len(r["metadata"]["hand_card_ids"]) >= 5 for r in exam)
    preview_seeds = {spec[2] for spec in full.real.RUNS}
    assert not any(r["metadata"]["source_seed"] in preview_seeds for r in rows)


def test_hand_metadata_is_all_real_initial_slots(rows: list[Record]) -> None:
    cache: dict[str, Record] = {}
    for row in rows:
        m = row["metadata"]
        path = m["private_snapshot"]
        if path not in cache:
            cache[path] = json.loads(Path(path).read_text())
        snapshot = cache[path]["snapshots"][m["snapshot_index"]]
        assert m["hand_card_ids"] == [
            canonical(c["id"]) for c in snapshot["wire"]["deck"]["hand"]
        ]
        assert m["action_prefix"] == snapshot["metadata"]["action_prefix"]
        assert snapshot["metadata"]["source_seed"] == m["source_seed"]


def test_all_smoke_records_replay_from_normal_runs(rows: list[Record]) -> None:
    for row in rows:
        result = full.replay_record(row)
        assert result["ok"], (row["id"], result)
        assert result["actual"] == result["expected"] == row["answer"]


def test_maxima_are_complete_not_best_seen(rows: list[Record]) -> None:
    for row in rows:
        m = row["metadata"]
        if m["question_type"].startswith("turn_"):
            assert m["search"]["global_complete"] is True
            assert (
                not m["search"]["play_limit_reached"] and not m["search"]["known_draw"]
            )
            assert m["search"]["maximum_damage"] == row["answer"]["最大伤害"]
            assert m["search_evidence"]["global_complete"] is True
            assert all(
                s["evidence"].get("global_complete") for s in m["influence_sources"]
            )


def test_number_option_does_not_ask_sequence(rows: list[Record]) -> None:
    for row in rows:
        option = row.get("format_options", {}).get("number")
        if option:
            assert isinstance(option["answer"], int)
            assert "只输出一个整数" in option["question"]
            assert "说明一种出牌顺序" not in option["question"]
            assert len(row["answer"]) == 1


def test_private_source_permissions_and_frozen_coverage(rows: list[Record]) -> None:
    assert stat.S_IMODE((SMOKE / "real_private").stat().st_mode) == 0o700
    assert all(
        stat.S_IMODE(Path(r["metadata"]["private_snapshot"]).stat().st_mode) == 0o600
        for r in rows
    )
    initial = json.loads((SMOKE / "real_initial_availability.json").read_text())
    stats = json.loads((SMOKE / "real_stats.json").read_text())
    assert initial["frozen"] is True
    assert set(initial["usable_card_ids"]) == set(stats["identity_coverage"])
    assert stats["initial_usable_identities"] == len(initial["usable_card_ids"])
    assert all(
        v["reason"]
        for v in stats["identity_coverage"].values()
        if v["train_questions"] < 3
    )
    counts = Counter(
        r["metadata"]["primary_card_id"] for r in rows if r["split"] == "train"
    )
    assert all(
        stats["identity_coverage"][k]["train_questions"] == counts[k]
        for k in initial["usable_card_ids"]
    )


def test_quest_directed_choices_only_use_legal_masked_options() -> None:
    class RM:
        def current_event_name(self) -> str:
            return "ByrdonisNest"

        def event_option_infos(self, masked: bool) -> list[Record]:
            assert masked
            return [
                {"loc_key": "ByrdonisNest.pages.INITIAL.options.LEAVE"},
                {"loc_key": "ByrdonisNest.pages.INITIAL.options.TAKE"},
            ]

    class Env:
        phase = "event"
        rm = RM()

    legal = [{"action": "event_choice", "idx": 0}, {"action": "event_choice", "idx": 1}]
    action, _ = full._strategic_override(Env(), legal, {}, Counter())
    assert action == legal[1]
