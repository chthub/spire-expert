"""116敌人真实执行、源码规则、紧凑教材和可判定训练题的端到端回归。"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

import pytest

from datagen.knowledge import source
from datagen.knowledge.batch2 import monster_engine as engine
from datagen.knowledge.batch2 import monster_source as src
from datagen.knowledge.batch2 import monster_support as s
from datagen.knowledge.batch2 import monster_text as text
from datagen.knowledge.batch2 import monsters

Record = dict[str, Any]
REAL_IDS = sorted(set(s.inventory_variants()) - s.TEST_FIXTURES)


@pytest.fixture(scope="module")
def full() -> Record:
    return monsters.generate(full=True)


@pytest.fixture(scope="module")
def entities(full: Record) -> dict[str, Record]:
    return {r["entity_id"]: r for r in full["entities"]}


def test_full_delivers_all_real_entities_and_real_gap_reasons(full: Record) -> None:
    print(
        "full_monsters_coverage",
        json.dumps(full["inventory_audit"]["coverage"], ensure_ascii=False),
    )
    print("full_monsters_pending", json.dumps(full["pending"], ensure_ascii=False))
    assert len(full["entities"]) == len(full["inventory"]) == 116
    assert set(full["inventory"]) == set(REAL_IDS)
    assert {r["entity_id"] for r in full["entities"]} == set(REAL_IDS)
    for p in full["pending"]:
        assert p["entity_id"] in REAL_IDS
        assert p["status"] in {"partial", "blocked"}
        assert "未选" not in p["reason"] and "样例外" not in p["reason"]
        assert p["reason_category"] != "fixture_not_implemented"
    assert not full["inventory_audit"]["cannot_simulate"]
    # 允许完整JSON序列化；不容许NaN或私有对象混入证据。
    json.dumps(full, ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize("ident", REAL_IDS)
def test_every_entity_has_source_rules_questions_and_honest_audit(
    entities: dict[str, Record], ident: str
) -> None:
    entity = entities[ident]
    assert entity["document"] and entity["qa"] and entity["exams"]
    assert entity["category"] == "monsters"
    # 官方中文名本身含拉丁字母的（如“战斗好伙伴V1.0”）按游戏原文保留。
    assert not re.search(r"[A-Za-z_]", re.sub(r"V\d\.0$", "", entity["name"]))
    audit = entity["audit"]
    assert audit["ascensions_checked"] == list(range(11))
    assert audit["executed_move_count"] <= audit["declared_move_count"]
    assert audit["engine_turn_count"] > 0
    assert not audit["engine_errors"]
    assert not audit["unverified_innate_powers"]
    count = audit["check_summary"]
    assert count["engine_checks"] == count["engine_passed"] > 0
    assert count["source_checks"] == count["source_passed"] >= 0
    assert "不计源码位置" in audit["check_summary_scope"]
    records = engine.collect(ident)["records"]
    comparable = any(
        step["after"] is not None and not step["after"]["subject"]["is_dead"]
        for r in records
        for step in r["steps"]
    )
    assert (audit["transition_checks"] > 0) == comparable
    assert count["engine_checks"] == engine.collect(ident)["engine_checks"]
    assert audit["declared_move_count"] == len(engine.collect(ident)["declared"])
    assert set(audit["unexecuted_moves"]) == set(audit["declared_moves"]) - set(
        audit["executed_moves"]
    )
    assert count["source_checks"] == len(audit["source_assertions"])
    for row in entity["qa"]:
        assert not re.search(r"[A-Za-z_]", re.sub(r"V\d\.0", "", row["question"] + row["answer"]))
        assert "能力层数无变化" not in row["answer"]
        assert "力量为0点" not in row["answer"]
        if "answer_value" in row:
            value = row["answer_value"]
            assert (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ) or (isinstance(value, str) and value in "ABCD" and "options" in row)
    grouped: dict[str, list[Record]] = {}
    for row in entity["qa"]:
        grouped.setdefault(row["fact_id"], []).append(row)
    for group in grouped.values():
        assert len(group) == 3
        assert len({r["question"] for r in group}) == 3
        assert all(group[0]["question"] not in r["question"] for r in group[1:])
        for row in group[1:]:
            assert Counter(re.findall(r"\d+", group[0]["question"])) == Counter(
                re.findall(r"\d+", row["question"])
            )


@pytest.mark.parametrize("ident", REAL_IDS)
def test_new_seed_replays_engine_instead_of_own_constants(ident: str) -> None:
    for a in (0, 9):
        record = engine.probe(ident, a, 38, turns=3)
        assert record["version"] == "v0.111.0" and record["seed"] >= 20
        assert record["error"] is None
        low, high = src.initial_hp_bounds(ident, a)
        actual = record["opening"]["subject"]
        assert low <= actual["hp"] == actual["max_hp"] <= high
        declared = {
            key for key, n in src.graph(ident)["nodes"].items() if n["type"] == "move"
        }
        assert all(
            step["before"]["subject"]["move"] in declared for step in record["steps"]
        )


@pytest.mark.parametrize("ident", REAL_IDS)
def test_public_document_is_sparse_table_and_original_code(
    entities: dict[str, Record], ident: str
) -> None:
    doc = entities[ident]["document"]
    prose = re.sub(r"```rust\n.*?```", "", doc, flags=re.DOTALL)
    assert "third_party/" not in prose
    assert not re.search(r"\.rs:\d", prose)
    for banned in (
        "段数不含状态牌损血",
        "首次出现",
        "基础工厂",
        "版本参数固定",
        "净变化",
        "能力层数无变化",
    ):
        assert banned not in prose
    table = [line for line in doc.splitlines() if line.startswith("|")]
    assert table and table[0].startswith("| 生命／招式 |")
    for line in table[2:]:
        for cell in line.split("|")[2:-1]:
            assert cell.strip() not in {"0", "无", "—"}
    for code in re.findall(r"```rust\n(.*?)\n```", doc, flags=re.DOTALL):
        assert source.strip_comments(code) == code
        assert "#[test]" not in code and "#[cfg(test)]" not in code
        # 非空行仍按Rust原结构缩进，禁止连接成单行源码。
        if "fn " in code and "{" in code and "\n" not in code:
            assert code.endswith("{}"), "只有原本的空函数允许单行"
            assert any(
                code in source._file(r["path"])
                for r in entities[ident]["evidence"]
                if r.get("code", "").strip() == code
            ), "单行空函数必须逐字来自真实生产源码"
    for q in entities[ident]["exams"]:
        if "options" in q:
            assert len(q["options"]) == len(set(q["options"])) == 4
            correct = q["options"]["ABCD".index(q["answer"])]
            assert all(
                option in text.real_moves(ident)
                for option in q["options"]
                if option != correct
            )
            assert not any(
                "恢复全部生命" in option or "立即逃跑" == option
                for option in q["options"]
                if option != correct
            )


def test_review_examples_are_compact_and_non_redundant(
    entities: dict[str, Record],
) -> None:
    bird = entities["BYRDONIS"]["document"]
    prose = bird.split("```rust", 1)[0]
    assert "飞扑与啄击交替，首回合飞扑" in prose
    assert "飞扑之后啄击" not in prose and "啄击之后飞扑" not in prose
    assert "按领地意识数值增加力量" not in prose
    assert "每次敌方回合结束时力量＋1" in prose
    assert "17×1" in bird and "3×3" in bird
    leaf = entities["LEAF_SLIME_M"]["document"]
    assert "放2张黏液到弃牌堆" in leaf
    assert "act1_weak.rs\n```rust\npub fn create_leaf_slime_m_ai()" in leaf
    assert "\n    let mut s = BTreeMap::new();\n" in leaf
    # 数值列只在实际变化处分组，不能重复十一列相同结果。
    assert text.numeric_rows("BYRDONIS")[2] == ["进阶0—7", "进阶8", "进阶9—10"]
    assert text.numeric_rows("ARCHITECT")[2] == ["进阶0—10"]


def test_special_phase_and_multi_enemy_triggers_are_really_executed() -> None:
    for ident, expected in {
        "AXEBOT": {"BOOT_UP"},
        "BOWLBUG_ROCK": {"DIZZY"},
        "CORPSE_SLUG": {"STUNNED"},
        "DECIMILLIPEDE_SEGMENT_FRONT": {"DEAD", "REATTACH"},
        "LAGAVULIN_MATRIARCH": {"WAKE_UP_MOVE"},
        "SLUMBERING_BEETLE": {"WAKE_UP_MOVE"},
        "QUEEN": {"OFF_WITH_YOUR_HEAD_MOVE", "EXECUTION_MOVE", "ENRAGE_MOVE"},
        "TERROR_EEL": {"STUN_MOVE", "TERROR_MOVE"},
        "TEST_SUBJECT": {"PHASE3_LACERATE", "BIG_POUNCE", "BURNING_GROWL"},
        "TUNNELER": {"DIZZY_MOVE"},
    }.items():
        assert expected <= set(engine.collect(ident)["observed"]), ident
    for ident in ("AXEBOT", "TEST_SUBJECT"):
        assert any(r["phase_events"] for r in engine.collect(ident)["records"])


def test_personal_hive_places_dazed_in_draw_even_when_fully_blocked() -> None:
    for a in (0, 9):
        for block in (0, 6):
            env = s.fixture("ENTOMANCER", a, 36, deck=["ANGER"] * 5)
            s.patch(env, enemy={"block": block})
            before = s.wire(env)
            hive = s.powers(before["encounter"][0])["PERSONAL_HIVE"]
            s.play(env)
            after = s.wire(env)
            created = [
                card for card in after["deck"]["draw_pile"] if card["id"] == "DAZED"
            ]
            assert len(created) == hive
            assert not [
                card for card in after["deck"]["discard_pile"] if card["id"] == "DAZED"
            ]
            assert (
                before["encounter"][0]["hp"] - after["encounter"][0]["hp"] == 6 - block
            )


def test_source_probabilities_include_fraction_weights_not_empirical_frequencies() -> (
    None
):
    graph = src.graph("TWO_TAILED_RAT")
    branches = graph["nodes"]["RAND_SUMMON"]["branches"]
    assert [b["weight"] for b in branches] == [1 / 12, 1 / 12, 1 / 12, 0.75]
    assert text.probability(branches[-1]["weight"]) == "3/4"
    raw = next(
        r["code"]
        for r in src.bundle("TWO_TAILED_RAT")
        if r["symbol"] == "build_two_tailed_rat_ai"
    )
    assert raw.count("1.0 / 12.0") == 3
    assert src.graph("FLAIL_KNIGHT")["nodes"]["RAND"]["branches"][1]["max_times"] == 2
