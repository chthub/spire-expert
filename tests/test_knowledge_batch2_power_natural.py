"""对落盘全264状态的纯文本改写回归；不建局、不重跑任何夹具。"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.batch2 import power_natural as natural
from datagen.knowledge.batch2.source_layout import clean_code

Record = dict[str, Any]
ENTITIES_PATH = (
    Path(__file__).resolve().parents[1]
    / "data/knowledge/v0/full_batch2/powers/entities.jsonl"
)
BANNED = (
    "请说明：",
    "换个说法问",
    "请围绕",
    "帮我核对",
    "请根据本次结算帮我算一下：",
    "从这个事实出发",
    "关于上述事实",
    "请介绍一下",
)
INTERNAL = re.compile(
    r"\b[A-Z]+_[A-Z_]+\b|PowerKind::|(?:state|power)\.|fact_id|evidence_indices|observed_answer|状态族"
)


@pytest.fixture(scope="module")
def originals() -> list[Record]:
    # 正式导出后的qa已自然化，qa_basis才是含原始真值的已核对原稿。
    # 测试统一恢复canonical原稿形状，不调用generate，也不写回正式数据。
    entities = [json.loads(line) for line in ENTITIES_PATH.read_text().splitlines()]
    for entity in entities:
        basis = entity.pop("qa_basis", None)
        if basis is not None:
            entity["qa"] = deepcopy(basis)
    return entities


@pytest.fixture(scope="module")
def rewritten(originals: list[Record]) -> list[Record]:
    return [natural.rewrite_entity(e) for e in originals]


def test_full_inventory_and_six_questions_per_independent_fact(
    originals: list[Record], rewritten: list[Record]
) -> None:
    assert len(originals) == len(rewritten) == 264
    assert "GRAVITY" not in {e["entity_id"] for e in rewritten}
    expected_rules = expected_source = expected_calculations = 0
    for before, after in zip(originals, rewritten, strict=True):
        source_facts = before["audit"].get("source_facts")
        if source_facts is not None:
            source_ids = {
                f"{before['entity_id']}.source.{i}" for i in range(len(source_facts))
            }
            expected_source += len(source_ids)
            assert source_ids == {q["fact_id"] for q in after["qa"]}
        else:
            old_rule_ids = {
                q["fact_id"]
                for q in before.get("qa_basis", before["qa"])
                if ".rule." in q.get("fact_id", "")
            }
            expected_rules += len(old_rule_ids)
            assert old_rule_ids == {
                q["fact_id"] for q in after["qa"] if q["basis_kind"] == "rule"
            }
            parameters = {
                json.dumps(q["parameters"], sort_keys=True)
                for q in before.get("qa_basis", before["qa"])
                if q.get("question_type") == "calculation"
            }
            expected_calculations += len(parameters)
            assert len(parameters) == len(
                {q["fact_id"] for q in after["qa"] if q["basis_kind"] == "calculation"}
            )
        counts = Counter(q["fact_id"] for q in after["qa"])
        assert all(n == 6 for n in counts.values())
        assert len({q["question"] for q in after["qa"]}) == len(after["qa"])
    assert (expected_source, expected_rules, expected_calculations) == (516, 72, 54)
    assert sum(len(e["qa"]) for e in rewritten) == 6 * (
        expected_source + expected_rules + expected_calculations
    )


def test_document_exam_evidence_and_entire_audit_are_frozen(
    originals: list[Record], rewritten: list[Record]
) -> None:
    for before, after in zip(originals, rewritten, strict=True):
        assert before is not after
        for key in set(before) - {"qa"}:
            assert after[key] == before[key], (before["entity_id"], key)
        assert after["audit"]["check_summary"] == before["audit"]["check_summary"]
        assert after["evidence"] is not before["evidence"]
        assert after["audit"] is not before["audit"]
    # 实际修改返回值的嵌套对象，检查没有共享回原始记录的可变引用。
    copied = natural.rewrite_entity(originals[0])
    copied["evidence"][0]["code"] = "修改后的临时值"
    copied["audit"]["check_summary"]["source_checks"] = -1
    assert originals[0]["evidence"][0]["code"] != "修改后的临时值"
    assert originals[0]["audit"]["check_summary"]["source_checks"] > 0


def test_style_diversity_no_wrappers_no_internal_titles_and_no_exam_collision(
    originals: list[Record], rewritten: list[Record]
) -> None:
    all_questions: set[str] = set()
    all_styles: set[str] = set()
    for before, after in zip(originals, rewritten, strict=True):
        exams = {q["question"] for q in before["exams"]}
        styles: dict[str, set[str]] = {}
        for q in after["qa"]:
            assert q["question_style"] in natural.STYLES
            styles.setdefault(q["fact_id"], set()).add(q["question_style"])
            all_styles.add(q["question_style"])
            assert q["question"] not in exams
            assert q["question"] not in all_questions
            all_questions.add(q["question"])
            assert not q["question"].startswith(BANNED)
            assert not re.match(
                r"(?:触发|效果|层数|叠加|持续|边界|来源|规则)[：:]", q["question"]
            )
            assert not INTERNAL.search(q["question"] + q["answer"])
            assert "JSON" not in q["question"] and "只答" not in q["question"]
            assert q["answer"].strip() not in {"", "无", "暂无", "待核验", "未实现"}
        assert all(len(group) >= 3 for group in styles.values())
    assert all_styles == natural.STYLES


def test_merged_source_fact_ids_are_split_with_exact_original_evidence(
    originals: list[Record], rewritten: list[Record]
) -> None:
    saw_merged = False
    for before, after in zip(originals, rewritten, strict=True):
        facts = before["audit"].get("source_facts")
        if facts is None:
            continue
        original_qa = before.get("qa_basis", before["qa"])
        saw_merged |= any(len(q.get("fact_ids", [])) > 1 for q in original_qa)
        for q in after["qa"]:
            i = q["source_fact_index"]
            assert q["fact_id"] == f"{before['entity_id']}.source.{i}"
            assert q["fact_ids"] == [q["fact_id"]]
            assert q["basis_fact_text"] == facts[i]["text"]
            assert q["evidence_indices"] == facts[i]["evidence_indices"]
            assert q["origin_qa_indices"]
            for original_index, metadata in zip(
                q["origin_qa_indices"], q["origin_qa_metadata"], strict=True
            ):
                original = original_qa[original_index]
                assert q["fact_id"] in natural._declared_ids(original)
                for key in (
                    "evidence_indices",
                    "fact_ids",
                    "fact_group",
                    "seed",
                    "parameters",
                ):
                    if key in original:
                        assert metadata[key] == original[key]
    assert saw_merged


def test_calculation_parameters_seeds_and_labels_depend_on_saved_execution(
    originals: list[Record], rewritten: list[Record]
) -> None:
    groups: set[str] = set()
    for before, after in zip(originals, rewritten, strict=True):
        for q in after["qa"]:
            if q["basis_kind"] != "calculation":
                continue
            groups.add(q["fact_id"])
            evidence = before["evidence"][q["engine_evidence_index"]]
            assert (
                evidence["kind"] == "engine_execution" and evidence["assertions_passed"]
            )
            assert q["parameters"] == evidence["parameters"]
            assert q["seed"] == evidence["seed"] >= 20
            assert (
                q["observed_answer"]
                == evidence["observed_answer"]
                == evidence["source_expected"]
            )
            if q.get("answer_kind") == "number":
                assert q["short_answer"] == evidence["observed_answer"]
            if q["question_style"] == "yes_no":
                # 这些是同一已执行条件下的候选答案判断，不改变游戏参数另算一题。
                proposed = float(re.findall(r"\d+(?:\.\d+)?", q["question"])[-1])
                expected = "是" if proposed == evidence["observed_answer"] else "否"
                assert q["short_answer"] == expected
    assert len(groups) == 54


def test_source_only_scalars_are_existing_literals_not_new_parameter_calculations(
    rewritten: list[Record],
) -> None:
    for entity in rewritten:
        for q in entity["qa"]:
            if q["basis_kind"] != "source":
                continue
            assert q.get("question_type") != "calculation"
            assert "parameters" not in q and "engine_evidence_index" not in q
            if q.get("answer_kind") != "number":
                continue
            text = q["basis_fact_text"]
            numbers = {
                float(s) for s in re.findall(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?", text)
            }
            for word, value in zip(
                "零一二三四五六七八九十两", (*range(11), 2), strict=True
            ):
                if word in text:
                    numbers.add(value)
            assert q["short_answer"] in numbers, (q["fact_id"], q["short_answer"], text)


def test_short_answer_contract_and_reverse_bases(rewritten: list[Record]) -> None:
    for entity in rewritten:
        for q in entity["qa"]:
            assert q["basis_fact_ids"] == [q["fact_id"]]
            assert q["evidence_indices"] and all(
                0 <= i < len(entity["evidence"]) for i in q["evidence_indices"]
            )
            if q["question_style"] == "reverse":
                assert q["reverse_basis"]["fact_ids"] == [q["fact_id"]]
                assert q["reverse_basis"]["text"] == q["basis_fact_text"]
                assert q["reverse_basis"]["evidence_indices"] == q["evidence_indices"]
            if "short_answer" not in q:
                assert "answer_kind" not in q
                continue
            kind, value = q["answer_kind"], q["short_answer"]
            assert kind in natural.SHORT_KINDS
            if kind == "number":
                assert type(value) in (int, float) and math.isfinite(value)
            elif kind == "boolean":
                assert value in ("是", "否") and q["answer"].startswith(value)
            elif kind == "choice":
                assert (
                    value in "ABCD" and len(q["options"]) == len(set(q["options"])) == 4
                )
            else:
                names = value if kind == "names" else [value]
                assert 1 <= len(names) <= 8 and sum(map(len, names)) <= 80
                assert all(
                    isinstance(name, str) and not re.search(r"[，,。！？；：\n]", name)
                    for name in names
                )
                assert all(
                    name in q["basis_fact_text"] + entity["name"] for name in names
                )
                assert not set(names) & {"保留", "移除", "不变", "清除", "相加"}


def test_preview_removal_keeps_four_to_six_actual_training_questions_per_fact(
    rewritten: list[Record],
) -> None:
    for entity in rewritten:
        original = Counter(q["fact_id"] for q in entity["qa"])
        # 比真实“本类别仅展示两条”更严：模拟每个实体都留出两条。
        training = Counter(q["fact_id"] for q in entity["qa"][2:])
        assert set(original) == set(training)
        assert all(4 <= n <= 6 for n in training.values())


def test_default_eighteen_record_shapes_are_supported_without_catalog(
    originals: list[Record], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden() -> Any:
        pytest.fail("默认18状态不应等待新增状态问法或调用生成器")

    monkeypatch.setattr(natural, "_catalog", forbidden)
    native = [e for e in originals if "source_facts" not in e["audit"]]
    assert len(native) == 18
    assert sum(len(natural.rewrite_entity(e)["qa"]) for e in native) == (72 + 54) * 6


def test_qa_basis_and_idempotent_deepcopy(originals: list[Record]) -> None:
    for original in (
        originals[0],
        next(e for e in originals if e["entity_id"] == "VIGOR"),
    ):
        basis = deepcopy(original)
        basis["qa_basis"] = deepcopy(original["qa"])
        once = natural.rewrite_entity(basis)
        assert once["qa_basis"] == original["qa"]
        assert natural.rewrite_entity(once) == once
        assert natural.rewrite_entity(once) is not once
        assert len(natural.fact_records(once)) * 6 == len(once["qa"])


def test_fact_group_spelling_preserves_the_same_native_facts(
    originals: list[Record],
) -> None:
    original = deepcopy(next(e for e in originals if e["entity_id"] == "VIGOR"))
    before = natural.rewrite_entity(original)
    for q in original["qa"]:
        if "fact_id" in q:
            q["fact_group"] = q.pop("fact_id")
    after = natural.rewrite_entity(original)
    assert [(q["fact_id"], q["question"], q["answer"]) for q in after["qa"]] == [
        (q["fact_id"], q["question"], q["answer"]) for q in before["qa"]
    ]


def test_corrupt_calculation_cannot_be_expanded_into_six_labels(
    originals: list[Record],
) -> None:
    broken = deepcopy(next(e for e in originals if e["entity_id"] == "VIGOR"))
    row = next(q for q in broken["qa"] if q.get("question_type") == "calculation")
    row["answer_value"] += 1
    with pytest.raises(ValueError, match="未经原执行记录支持"):
        natural.rewrite_entity(broken)


def test_missing_catalog_fails_explicitly_without_fallback(
    originals: list[Record], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(natural, "CATALOG_FILES", (tmp_path / "missing.json",))
    natural._catalog.cache_clear()
    with pytest.raises(FileNotFoundError, match="自然问法尚未到齐"):
        natural.rewrite_entity(originals[0])
    natural._catalog.cache_clear()


@pytest.mark.parametrize(
    "spec",
    [
        {"short_answer": float("nan"), "answer_kind": "number"},
        {"short_answer": float("inf"), "answer_kind": "number"},
        {"short_answer": True, "answer_kind": "number"},
        {"short_answer": "是的", "answer_kind": "boolean"},
        {"short_answer": "这里是需要解释的一整句话。", "answer_kind": "name"},
        {"short_answer": ["甲"] * 9, "answer_kind": "names"},
        {"short_answer": ["甲" * 81], "answer_kind": "names"},
        {"short_answer": "A", "answer_kind": "choice", "options": ["甲"] * 4},
    ],
)
def test_invalid_short_answers_are_rejected(spec: Record) -> None:
    with pytest.raises(ValueError):
        natural._short_fields(spec)


def test_weak_and_temporary_attribute_wording_is_player_facing(
    rewritten: list[Record],
) -> None:
    weak = next(e for e in rewritten if e["entity_id"] == "WEAK")
    assert all("本版本" not in q["question"] for q in weak["qa"])
    mangle = next(e for e in rewritten if e["entity_id"] == "MANGLE")
    assert all("状态族" not in q["question"] + q["answer"] for q in mangle["qa"])
    assert mangle["audit"]["support_level"] == "classification_only"
    assert not any(q["basis_kind"] == "calculation" for q in mangle["qa"])


def test_existing_document_layout_and_closed_choice_integrity(
    originals: list[Record],
) -> None:
    for entity in originals:
        document = entity["document"]
        prose = "\n".join(document.split("```")[::2])
        assert "third_party/" not in prose
        assert not re.search(r"\.rs:\d+", prose)
        for evidence in entity["evidence"]:
            if evidence["kind"] != "source":
                continue
            # 仅允许已批准的源码空白清理；有效代码缩进、词法内容与字符串不可改变。
            assert f"```rust\n{clean_code(evidence['code'])}\n```" in document
            assert Path(evidence["path"]).name in prose.splitlines()
        for exam in entity["exams"]:
            if "options" in exam:
                assert len(exam["options"]) == len(set(exam["options"])) == 4
                assert all(
                    re.search("[\u4e00-\u9fff]", option) for option in exam["options"]
                )
                assert not any(
                    option.strip() in {"无", "以上都对", "以上都不对", "没有效果"}
                    for option in exam["options"]
                )
