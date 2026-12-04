"""复用落盘原记录做自然化回归；不建局、不调用模型、不写训练产物。"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.batch2 import monster_natural as natural
from datagen.knowledge.batch2.answer_format import short_answer
from datagen.knowledge.batch2.monster_flow import rewrite_document
from datagen.knowledge.batch2.qa_natural import BAD_QUESTIONS, rewrite_domain

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data/knowledge/v0/full_batch2/monsters/entities.jsonl"
DEFAULT = ROOT / "data/knowledge/v0/preview_batch2/monsters/entities.jsonl"
Record = dict[str, Any]


@pytest.fixture(scope="module")
def originals() -> list[Record]:
    with FULL.open() as stream:
        entities = [json.loads(line) for line in stream]
    assert len(entities) == 116
    for entity in entities:
        # 正式重导出后qa已自然化；事实引用仍相对冻结的qa_basis。
        if "qa_basis" in entity:
            entity["qa"] = entity.pop("qa_basis")
    return entities


@pytest.fixture(scope="module")
def revised(originals: list[Record]) -> list[Record]:
    return [natural.rewrite_entity(e) for e in originals]


@pytest.mark.parametrize("index", range(116))
def test_all_records_have_exactly_six_natural_questions(
    index: int, originals: list[Record], revised: list[Record]
) -> None:
    old, new = originals[index], revised[index]
    assert {k: v for k, v in new.items() if k != "qa"} == {
        k: v for k, v in old.items() if k != "qa"
    }
    assert new is not old and new["evidence"] is not old["evidence"]
    assert set(Counter(q["fact_id"] for q in new["qa"]).values()) == {6}
    assert len({q["question"] for q in new["qa"]}) == len(new["qa"])
    assert {q["question"] for q in new["qa"]}.isdisjoint(
        q["question"] for q in old["exams"]
    )
    covered = set()
    claims = set()
    for q in new["qa"]:
        assert q["question_style"] in natural._STYLES
        assert not any(bad in q["question"] for bad in BAD_QUESTIONS)
        assert not any(
            bad in q["question"]
            for bad in (
                "具体按什么规则处理",
                "说的是",
                "原先的问题",
                "这个数描述的是",
                "触发条件和最后效果分别",
            )
        )
        assert not re.search(
            r"\b[A-Z]+_[A-Z0-9_]+\b|PowerKind::|fact_id", q["question"] + q["answer"]
        )
        assert not re.search(
            r"每段基础伤害0点|力量为0点|无数值变化|无变化", q["answer"]
        )
        assert q["answer"].strip()
        basis = q["natural_basis"]
        covered.update(basis["original_qa_indices"])
        for i in basis["original_qa_indices"]:
            assert 0 <= i < len(old["qa"])
        for i in basis["source_evidence_indices"]:
            assert "code" in old["evidence"][i] and "path" in old["evidence"][i]
        if "claim" in basis:
            claims.add(basis["claim"])
            assert any(
                basis["claim"] in old["qa"][i]["answer"]
                for i in basis["original_qa_indices"]
            )
        table = basis.get("document_table")
        if table:
            cells = [
                v.strip()
                for v in old["document"]
                .splitlines()[table["line"]]
                .strip("|")
                .split("|")
            ]
            assert cells[table["column"]] == table["cell"]
        if q["question_style"] == "reverse":
            assert q["reverse_basis"]["original_qa_indices"]
        if "short_answer" in q:
            assert short_answer(q) == (q["answer_kind"], q["short_answer"])
            if q["answer_kind"] == "number":
                assert not isinstance(q["short_answer"], bool) and math.isfinite(
                    q["short_answer"]
                )
            if q["answer_kind"] == "boolean":
                assert q["short_answer"] in {"是", "否"}
        if "answer_value" in q:
            assert q.get("answer_kind") == "number"
    assert covered == set(range(len(old["qa"])))
    # 每条旧源码规则的正文保留；条件树允许整段归并，数字串以同记录表格替代。
    for row in old["qa"]:
        if row.get("question_variant") != 0 or row["fact_id"] not in {
            "transitions",
            "effects",
        }:
            continue
        for line in row["answer"].splitlines():
            if re.match(r"[^：]+：进阶", line):
                continue
            assert all(
                any(part in claim for claim in claims)
                for part in line.rstrip("。").split("。")
                if part
            )


def test_default_saved_sample_records() -> None:
    with DEFAULT.open() as stream:
        samples = [json.loads(line) for line in stream]
    assert len(samples) == 18
    for old in samples:
        new = natural.rewrite_entity(old)
        assert set(Counter(q["fact_id"] for q in new["qa"]).values()) == {6}
        assert new["document"] == old["document"]
        assert new["evidence"] == old["evidence"]


def test_central_wrapper_accepts_all_existing_entities(originals: list[Record]) -> None:
    output = rewrite_domain("monsters", {"entities": originals})
    assert len(output["entities"]) == 116
    for old, new in zip(originals, output["entities"], strict=True):
        assert new["qa_basis"] == old["qa"]
        assert new["audit"]["check_summary"] == old["audit"]["check_summary"]


def test_repeated_rules_merge_but_different_parameters_do_not(
    originals: list[Record],
) -> None:
    bird = next(e for e in originals if e["entity_id"] == "BYRDONIS")
    output = natural.rewrite_entity(bird)
    blocks: dict[str, list[Record]] = defaultdict(list)
    for q in output["qa"]:
        blocks[q["fact_id"]].append(q)
    for block in blocks.values():
        assert len(block) == 6
    merged = [
        b
        for b in blocks.values()
        if set(b[0]["natural_basis"]["original_fact_ids"]) >= {"transitions", "effects"}
    ]
    assert merged
    assert {
        q["fact_id"] for q in output["qa"] if q["fact_id"].startswith("calculation_")
    } == {"calculation_0", "calculation_8", "calculation_9"}
    assert (
        len(
            natural._groups(
                [
                    {"fact_id": "one", "parameters": {"block": 1}},
                    {"fact_id": "one", "parameters": {"block": 2}},
                ]
            )
        )
        == 2
    )


def test_true_inverse_questions_recover_only_original_positive_damage_cases(
    originals: list[Record], revised: list[Record]
) -> None:
    count = 0
    for old, new in zip(originals, revised, strict=True):
        for q in new["qa"]:
            if q["question_style"] != "reverse" or not q["fact_id"].startswith(
                "calculation_"
            ):
                continue
            count += 1
            basis = old["qa"][q["natural_basis"]["original_qa_indices"][0]]
            assert basis["answer_value"] > 0
            assert q["short_answer"] == basis["parameters"]["block"]
            assert q["parameters"] == basis["parameters"]
            assert f"我方{basis['parameters']['block']}点格挡" not in q["question"]
    assert count > 0


def test_fact_ids_alternative_and_idempotency(originals: list[Record]) -> None:
    old = deepcopy(next(e for e in originals if e["entity_id"] == "LEAF_SLIME_M"))
    for row in old["qa"]:
        row["fact_ids"] = [row.pop("fact_id")]
        row["fact_group"] = "已有知识"
    first = natural.rewrite_entity(old)
    assert first["qa"]
    assert natural.rewrite_entity(first) == first
    first["qa_basis"] = deepcopy(old["qa"])
    assert natural.rewrite_entity(first)["qa"] == first["qa"]


def test_source_only_record_uses_only_existing_rules(originals: list[Record]) -> None:
    old = deepcopy(next(e for e in originals if e["entity_id"] == "LEAF_SLIME_M"))
    old["source_only"] = True
    old["qa"] = [q for q in old["qa"] if q["fact_id"] == "transitions"]
    old["evidence"] = [e for e in old["evidence"] if "path" in e and "code" in e]
    new = natural.rewrite_entity(old)
    assert new["qa"]
    assert all(q["natural_basis"]["support"] == "source" for q in new["qa"])
    assert all(q["natural_basis"]["source_evidence_indices"] for q in new["qa"])
    assert not any(q["fact_id"].startswith("calculation_") for q in new["qa"])
    assert new["audit"]["check_summary"] == old["audit"]["check_summary"]


def test_waterfall_display_fix_freezes_everything_except_chinese_document(
    originals: list[Record],
) -> None:
    cached = next(e for e in originals if e["entity_id"] == "WATERFALL_GIANT")
    old = deepcopy(cached)
    # 明确构造修正前的显示：旧散句＋两行同名增压；保留缓存的数值及Rust。
    top, marker, suffix = cached["document"].partition("\n\n| 生命／招式")
    assert marker
    behavior = next(q["answer"] for q in cached["qa"] if q["fact_id"] == "transitions")
    table, fence, rust = suffix.partition("```rust")
    assert fence
    table = table.replace("| 增压（开场） |", "| 增压 |").replace(
        "| 增压（循环） |", "| 增压 |"
    )
    old["document"] = (
        top.split("\n\n", 1)[0] + "\n\n" + behavior + marker + table + fence + rust
    )
    assert old["document"].count("| 增压 |") == 2
    new = natural.fix_waterfall_display(old)
    assert new["document"] != old["document"]
    assert natural.fix_waterfall_display(new) == new
    assert {k: v for k, v in old.items() if k != "document"} == {
        k: v for k, v in new.items() if k != "document"
    }
    assert (
        new["document"].partition("```rust")[2]
        == old["document"].partition("```rust")[2]
    )
    assert "增压（开场）和增压（循环）之后都使用践踏" in new["document"]
    assert "| 增压（循环） | 13×1；自身蒸汽喷发＋3" in new["document"]
    assert "| 增压（开场） | 自身蒸汽喷发＋15" in new["document"]
    revised = rewrite_domain("monsters", {"entities": [new]})["entities"][0]
    # 中央随后会把合法旧散句改成流程链，不能再要求它保留旧句式。
    assert revised["document"] == rewrite_document(new)
    assert "开场：使用增压（开场）→践踏" in revised["document"]
    assert "压力炮→增压（循环）" in revised["document"]
    assert "回到践踏，继续这一循环" in revised["document"]
    assert revised["document"].partition("```rust")[2] == rust
    assert natural.fix_waterfall_display(cached) == cached
    for other in originals:
        if other["entity_id"] != "WATERFALL_GIANT":
            assert natural.fix_waterfall_display(other) == other


def test_waterfall_scalar_qualifies_attack_using_recorded_move(
    originals: list[Record],
) -> None:
    old = next(e for e in originals if e["entity_id"] == "WATERFALL_GIANT")
    record = next(
        r
        for r in old["evidence"]
        if r.get("mode") == "natural" and r.get("ascension") == 0
    )
    sample = next(
        r
        for r in record["clean_actions"]
        if r["before"]["subject"]["move"] == "PRESSURE_UP"
    )
    intent = next(
        i for i in sample["before"]["subject"]["intents"] if i["kind"] == "Attack"
    )
    amount, hits = intent["amount"], intent.get("times", 1)
    base: Record = {
        "question": "进阶0的瀑布巨兽使用增压，每段基础伤害是多少？",
        "answer": f"每段基础伤害{amount}点，共{hits}段。",
        "answer_value": amount,
        "scalar_evidence": {
            "ascension": 0,
            "move": "PRESSURE_UP",
            "base_damage": amount,
            "hits": hits,
            "seed": record["seed"],
        },
    }
    assert all(
        "压力炮之后的增压" in v[0]
        for v in natural._scalar(old["name"], "attack_base_0_0", base)
    )
    block = sample["before"]["player_block"]
    strength = sample["before"]["subject"]["powers"].get("STRENGTH", 0)
    loss = sample["before"]["player_hp"] - sample["after"]["player_hp"]
    calculation = {
        "question": f"进阶0的瀑布巨兽将使用增压，当前力量恰为{strength}。玩家有{block}点格挡、无状态、所有牌堆为空。只结算这次攻击会损失多少生命？",
        "answer": f"损失{loss}点生命。每段基础伤害{amount}，共{hits}段。",
        "answer_value": loss,
        "parameters": {"ascension": 0, "block": block, "strength": strength},
    }
    assert all(
        "压力炮之后的增压" in v[0]
        for v in natural._scalar(old["name"], "calculation_0", calculation)
    )
    base["scalar_evidence"]["move"] = "PRESSURIZE"
    with pytest.raises(ValueError, match="开场增压"):
        natural._scalar(old["name"], "attack_base_0_0", base)


def test_no_ambiguous_or_concept_only_numeric_reverse(revised: list[Record]) -> None:
    for entity in revised:
        for q in entity["qa"]:
            assert not any(
                s in q["question"]
                for s in (
                    "还是额外力量",
                    "n表示扣血",
                    "挨打后的当前生命",
                    "说的是开场，还是挨打后",
                )
            )
            if (
                entity["entity_id"] == "WATERFALL_GIANT"
                and q["fact_id"].startswith("effects.table_")
                and q["natural_basis"]["document_table"]["move"] == "增压"
            ):
                assert (
                    "开场的增压" in q["question"] or "压力炮之后的增压" in q["question"]
                )


def test_reviewed_documents_and_exams_exclude_gravity(originals: list[Record]) -> None:
    for entity in originals:
        assert "引力" not in entity["document"] and "GRAVITY" not in entity["document"]
        assert not re.search(r"(?<!\d)0×\d+", entity["document"])
        assert "力量0" not in entity["document"] and "无变化" not in entity["document"]
        assert not any(
            line.startswith("来源：third_party")
            for line in entity["document"].splitlines()
        )
        for exam in entity["exams"]:
            if "options" in exam:
                assert len(exam["options"]) == 4 and len(set(exam["options"])) == 4
                assert exam["answer"] in "ABCD"
