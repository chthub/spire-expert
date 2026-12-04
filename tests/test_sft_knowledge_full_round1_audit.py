"""R1人审薄辅助：只用冻结exam或合成评分，绝不读取实际full评测目录。"""

import builtins
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

import train.sft.knowledge.full_round1_audit as audit


def item(
    entity, qtype, suffix, question, answer, indices=(), category="cards", choices=None
) -> audit.Record:
    row = {
        "id": f"exam/{category}/{entity}/shared/full/{qtype}/{suffix}",
        "entity_id": entity,
        "category": category,
        "character": "shared",
        "question_type": qtype,
        "question": question,
        "answer": answer,
        "metadata": {
            "category": category,
            "entity_id": entity,
            "character": "shared",
            "game_version": "v0.111.0",
            "fact_indices": list(indices),
        },
    }
    if choices is not None:
        row["choices"] = choices
    return row


def wrap(row) -> audit.Record:
    return {
        "record": row,
        "path": "synthetic-only",
        "line": 1,
        "raw_line": json.dumps(row, ensure_ascii=False) + "\n",
    }


def upgrade(entity="TEST") -> list[audit.Record]:
    before = item(
        entity,
        "number",
        "0",
        "没有其他加成时，测试未升级时的伤害基础值是多少？",
        10,
        [0],
    )
    after = item(
        entity, "number", "1", "没有其他加成时，测试升级后的伤害基础值是多少？", 13, [1]
    )
    delta = item(
        entity,
        "upgrade",
        "base_damage",
        "没有其他加成时，对比测试的两个版本，升级后的伤害基础值变化了多少？增加记正数，减少记负数。",
        3,
        [0, 1],
    )
    return [before, after, delta]


def hp(entity="ENEMY") -> list[audit.Record]:
    rows = []
    for ascension, low, high, start in [(7, 10, 20, 0), (8, 15, 25, 2)]:
        rows.append(
            item(
                entity,
                "hp_min",
                str(start),
                f"进阶{ascension}时，测试初始生命最低可以是多少？",
                low,
                [start],
                "monsters",
            )
        )
        rows.append(
            item(
                entity,
                "hp_max",
                str(start + 1),
                f"进阶{ascension}时，测试初始生命最高可以是多少？",
                high,
                [start + 1],
                "monsters",
            )
        )
    rows.append(
        item(
            entity,
            "hp_change",
            "8",
            "测试在进阶8的初始生命上限，比进阶7增加了多少？",
            5,
            [0, 1, 2, 3],
            "monsters",
        )
    )
    return rows


def scored(item_row, value, correct=True, loose=None) -> audit.Record:
    return {
        "id": item_row["id"],
        "item": item_row,
        "content": json.dumps({"答案": value}, ensure_ascii=False),
        "finish_reason": "stop",
        "truncated": False,
        "strict": {
            "correct": correct,
            "error": None if correct else {"type": "wrong_answer"},
        },
        "loose": {"correct": correct if loose is None else loose},
    }


def inputs(
    rows,
) -> tuple[dict[str, audit.Record], dict[str, audit.Record], dict[str, audit.Record]]:
    exam = {row["id"]: wrap(row) for row in rows}
    scores = {row["id"]: wrap(scored(row, row["answer"])) for row in rows}
    return exam, scores, audit.fact_links(exam)


def test_real_frozen_only_all_calculations_link_without_number_guessing():
    exam = audit.read_exam(audit.EXAM)
    links = audit.fact_links(exam)
    assert len(exam) == 23668
    assert Counter(exam[key]["record"]["question_type"] for key in links) == {
        "upgrade": 1366,
        "hp_change": 100,
    }
    assert len(links) == 1466
    assert all(
        link["resolved"] and link["gold_difference_consistent"]
        for link in links.values()
    )
    for link in links.values():
        before, after = link["endpoints"]
        assert before["id"] != after["id"]
        assert before["context"]["entity_id"] == after["context"]["entity_id"]
        assert before["context"]["field"] == after["context"]["field"] == link["field"]
        if link["field"] == "hp_max":
            assert (
                before["context"]["ascension"] == 7
                and after["context"]["ascension"] == 8
            )
        else:
            assert (
                before["context"]["upgraded"] is False
                and after["context"]["upgraded"] is True
            )


@pytest.mark.parametrize("basic_wrong", [None, 0, 1])
def test_calculation_candidate_needs_two_independent_correct_basics(basic_wrong):
    rows = upgrade()
    exam, scores, links = inputs(rows)
    scores[rows[-1]["id"]] = wrap(scored(rows[-1], 2, False))
    if basic_wrong is not None:
        scores[rows[basic_wrong]["id"]] = wrap(scored(rows[basic_wrong], 999, False))
    signal = audit.calculation_signal(rows[-1]["id"], exam, scores, links)
    assert signal["candidate"] is (basic_wrong is None)
    assert signal["target_whole_numeric_match"] is False


def test_numerically_right_bad_type_is_not_calculation_error():
    rows = upgrade()
    exam, scores, links = inputs(rows)
    scores[rows[-1]["id"]] = wrap(scored(rows[-1], "3", False, True))
    signal = audit.calculation_signal(rows[-1]["id"], exam, scores, links)
    assert signal["candidate"] is False
    assert signal["target_whole_numeric_match"] is True
    assert audit.stratum(rows[-1], scores[rows[-1]["id"]]["record"]) == "升级差"


@pytest.mark.parametrize(
    "text",
    [
        '{"答案":2,"理由":"10和13的差是2"}',
        "答案是2，因为13-10=2",
        '{"答案":3,"答案":2}',
        '{"答案":true}',
    ],
)
def test_no_partial_number_or_contradictory_explanation_extraction(text):
    row = {"content": text, "finish_reason": "stop"}
    assert audit.numeric_reply(row, 3) is None


def test_truncated_scalar_does_not_prove_fact_memory():
    assert (
        audit.numeric_reply(
            {"content": '{"答案":10}', "finish_reason": "length", "truncated": True}, 10
        )
        is None
    )


@pytest.mark.parametrize(
    "mutation", ["character", "field", "upgraded", "duplicate", "indices"]
)
def test_link_requires_identity_field_variant_and_unique_fact(mutation):
    rows = upgrade()
    if mutation == "character":
        rows[1]["character"] = rows[1]["metadata"]["character"] = "silent"
    elif mutation == "field":
        rows[1]["question"] = rows[1]["question"].replace("伤害基础值", "格挡基础值")
    elif mutation == "upgraded":
        rows[1]["metadata"]["upgraded"] = False
    elif mutation == "indices":
        rows[-1]["metadata"]["fact_indices"] = [0]
    else:
        duplicate = copy.deepcopy(rows[1])
        duplicate["id"] += "/duplicate"
        rows.append(duplicate)
    exam = {row["id"]: wrap(row) for row in rows}
    link = audit.fact_links(exam)[next(key for key in exam if "/upgrade/" in key)]
    assert link["resolved"] is False


def test_hp_links_use_upper_bound_and_exact_ascension():
    rows = hp()
    exam, _, links = inputs(rows)
    link = links[rows[-1]["id"]]
    assert [entry["id"] for entry in link["endpoints"]] == [
        rows[1]["id"],
        rows[3]["id"],
    ]
    rows[3]["metadata"]["ascension"] = 7
    changed = {row["id"]: wrap(row) for row in rows}
    assert not audit.fact_links(changed)[rows[-1]["id"]]["resolved"]
    assert exam[rows[0]["id"]]["record"]["question_type"] == "hp_min"


def test_inconsistent_gold_is_flagged_not_declared_bad_question():
    rows = upgrade()
    rows[-1]["answer"] = 999
    exam, scores, links = inputs(rows)
    assert links[rows[-1]["id"]]["gold_difference_consistent"] is False
    assert (
        audit.calculation_signal(rows[-1]["id"], exam, scores, links)["candidate"]
        is False
    )


@pytest.fixture
def fake_full(tmp_path):
    items = []
    predictions: dict[str, tuple[Any, bool, bool]] = {}

    def add(row, value, strict=False, loose=False):
        items.append(row)
        predictions[row["id"]] = (value, strict, loose)

    choices = {"A": "正确项", "B": "另一项", "C": "第三项", "D": "第四项"}
    for i in range(12):
        add(
            item(
                f"FACT{i}", "attribute", "type", "它是什么类型？", "A", choices=choices
            ),
            "B",
        )
    for i in range(12):
        rows = upgrade(f"CARD{i}")
        for row in rows[:-1]:
            add(row, row["answer"], True, True)
        add(rows[-1], 2)
    for i in range(8):
        rows = hp(f"MONSTER{i}")
        for row in rows[:-1]:
            add(row, row["answer"], True, True)
        add(rows[-1], 4)
    for i in range(10):
        add(
            item(f"BOOL{i}", "rule", "0", "这条规则是否成立？", False),
            "否",
            False,
            True,
        )
        add(
            item(
                f"TEXT{i}",
                "effect",
                "base",
                "完整效果是什么？",
                "造成10点伤害并获得4点格挡。",
            ),
            "伤害10，格挡4。",
        )
    for identifier in audit.OSTY:
        qtype, suffix = identifier.split("/")[-2:]
        row = item(
            "OSTY",
            qtype,
            suffix,
            "合成Osty质量候选，不作金标判决",
            "Osty",
            category="monsters",
        )
        assert row["id"] == identifier
        add(row, "Osty", True, True)
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    exam_path = input_dir / "exam.jsonl"
    exam_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items)
    )
    full = tmp_path / "synthetic-full"
    full.mkdir()
    raw_rows, graded_rows = [], []
    for row in items:
        value, strict, loose = predictions[row["id"]]
        grade = scored(row, value, strict, loose)
        raw = {key: grade[key] for key in ("id", "content", "finish_reason")}
        raw.update(
            messages=[{"role": "user", "content": row["question"]}],
            checkpoint="synthetic-best",
            generation={"phase": "all", "temperature": 0.0},
            snapshot={"global_step": 8},
            kind="full",
        )
        raw_rows.append(raw)
        graded_rows.append({**raw, **grade})
    for filename, rows in [
        ("predictions.jsonl", raw_rows),
        ("summary.graded.jsonl", graded_rows),
    ]:
        (full / filename).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
    audit.write_json(
        full / "summary.json",
        {
            "complete": True,
            "expected": len(items),
            "observed": len(items),
            "input_sha256": audit.sha(exam_path),
        },
    )
    return exam_path, full, tmp_path / "review"


def test_synthetic_sample_40_preserves_every_source_and_leaves_semantics_blank(
    fake_full,
):
    exam_path, full, output = fake_full
    hashes = {path.name: audit.sha(path) for path in full.iterdir()}
    manifest = audit.sample(full, exam_path, output)
    assert manifest["selected"] == len(set(manifest["selected_ids"])) == 40
    assert {
        key: row["selected"] for key, row in manifest["allocation"].items()
    } == audit.QUOTAS
    assert manifest["population_estimate"] is False
    assert all(value is None for value in manifest["class_counts"].values())
    rows = [source["record"] for source in audit.sources(output / "candidates40.jsonl")]
    assert all(not row["strict"]["correct"] for row in rows)
    assert all(row["manual_review"]["class"] is None for row in rows)
    for row in rows:
        assert row["prediction_source"]["record"]["content"] == row["complete_output"]
        assert (
            audit.parse(row["scored_source"]["raw_line"])
            == row["scored_source"]["record"]
        )
        for basic in row["basic_fact_responses"]:
            assert basic["response"]["prediction_source"]["path"] == str(
                full / "predictions.jsonl"
            )
            assert (
                basic["response"]["scored_source"]["record"]["checkpoint"]
                == "synthetic-best"
            )
            assert basic["response"]["id"] not in manifest["selected_ids"]
    osty = audit.parse((output / "osty_independent.json").read_text())
    assert len(osty) == 4
    assert all(
        row["strict"]["correct"]
        and not row["counts_in_40"]
        and row["manual_quality_verdict"] is None
        for row in osty
    )
    assert hashes == {path.name: audit.sha(path) for path in full.iterdir()}
    assert (
        "完整标量"
        in next(row for row in rows if row["stratum"] == "升级差")[
            "calculation_signal"
        ]["reason"]
    )
    assert all(
        "training_protocol_issue_reference" in row
        for row in rows
        if type(row["gold"]) is bool
    )


def test_fixed_seed_is_order_independent(fake_full):
    exam_path, full, _ = fake_full
    exam = audit.read_exam(exam_path)
    scores = audit.load_full(full, exam_path, exam)
    links = audit.fact_links(exam)
    first, _ = audit.choose(exam, scores, links)
    second, _ = audit.choose(
        dict(reversed(list(exam.items()))), dict(reversed(list(scores.items()))), links
    )
    assert first == second


@pytest.mark.parametrize(
    "change", ["checkpoint", "gold_type", "incomplete", "raw_content"]
)
def test_mixed_or_unaligned_full_rejected_before_artifacts(fake_full, change):
    exam_path, full, output = fake_full
    if change == "incomplete":
        summary = audit.parse((full / "summary.json").read_text())
        summary["complete"] = False
        audit.write_json(full / "summary.json", summary)
    else:
        path = full / (
            "predictions.jsonl" if change == "raw_content" else "summary.graded.jsonl"
        )
        rows = [source["record"] for source in audit.sources(path)]
        if change == "checkpoint":
            rows[0]["checkpoint"] = "another-model"
        elif change == "gold_type":
            row = next(row for row in rows if type(row["item"]["answer"]) is bool)
            row["item"]["answer"] = 0  # False与0必须按JSON类型区分。
        else:
            rows[0]["content"] += "被改动"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
    with pytest.raises(ValueError):
        audit.sample(full, exam_path, output)
    assert not (output / "candidates40.jsonl").exists()


def test_no_overwrite_review_or_read_full_v1(fake_full):
    exam_path, full, output = fake_full
    audit.sample(full, exam_path, output)
    with pytest.raises(ValueError, match="禁止覆盖"):
        audit.sample(full, exam_path, output)
    with pytest.raises(ValueError, match="full_v1"):
        audit.sample(Path("/does-not-exist/full_v1/best"), exam_path, output)


def test_prepare_only_reads_exam_and_does_not_import_runtime(tmp_path, monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"sim", "eval", "torch", "httpx", "vllm", "datagen"}:
            raise AssertionError(f"不得导入运行模块{name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    result = audit.prepare(audit.EXAM, tmp_path)
    assert result["sampled"] == 0
    assert result["resolved_links"] == 1466
    assert result["unresolved"] == result["gold_difference_inconsistencies"] == []
    assert not (tmp_path / "candidates40.jsonl").exists()


def test_loose_conflict_is_not_auto_labelled_pure_format():
    rows = upgrade()
    exam, scores, links = inputs(rows)
    target = rows[-1]["id"]
    reply = scored(rows[-1], 2, False, True)
    reply["content"] = '{"答案":2,"理由":"13-10=2"}'
    scores[target] = wrap(reply)
    result = audit.review_row(target, exam, scores, scores, links)
    assert result["stratum"] == "升级差"
    assert result["loose"]["correct"] is True
    assert result["calculation_signal"]["candidate"] is False
    assert result["manual_review"]["class"] is None
    assert result["manual_review"]["whole_reply_fact_or_derivation_conflict"] is None
    assert result["manual_review"]["secondary_flags"] == []
    assert any("不能仅因loose通过" in rule for rule in result["review_rules"])


def test_missing_basic_pair_is_explicit_not_replaced_by_new_question():
    rows = upgrade()
    rows[1]["question"] = rows[1]["question"].replace("伤害基础值", "格挡基础值")
    exam, scores, links = inputs(rows)
    target = rows[-1]["id"]
    scores[target] = wrap(scored(rows[-1], 2, False))
    result = audit.review_row(target, exam, scores, scores, links)
    assert result["missing_basic_pair"] is True
    assert result["calculation_signal"]["candidate"] is False
    assert result["manual_review"]["class"] is None
    assert len(result["basic_fact_responses"]) == 1
