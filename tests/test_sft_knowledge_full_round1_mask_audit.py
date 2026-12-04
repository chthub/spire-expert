"""用隔离训练环境的真实tokenizer和TRL collator做CPU回归，不加载权重。"""

import json
from pathlib import Path
from typing import Any, cast

import pytest

from train.sft.knowledge import full_round1_mask_audit as audit


@pytest.fixture(scope="module")
def runtime():
    return audit.cpu_runtime(audit.MODEL)


@pytest.fixture(scope="module")
def corpus(runtime):
    from train.sft.knowledge_data import load_rows, tokenize_row

    tokenizer, _ = runtime
    rows, _ = load_rows(audit.DATA, "qa_entity_code")
    chosen = [
        row
        for row in rows
        if row["sample_type"] == "qa"
        and row["metadata"].get("answer_format") == "natural"
    ][:4]
    for fmt in ("number", "choice", "boolean", "json"):
        chosen.append(
            next(
                row
                for row in rows
                if row["sample_type"] == "qa"
                and row["metadata"].get("answer_format") == fmt
            )
        )
    chosen.append(
        next(
            row
            for row in rows
            if row["sample_type"] == "qa"
            and row["metadata"].get("answer_format") == "json"
            and type(row["metadata"].get("answer_value")) is bool
        )
    )
    chosen.extend([row for row in rows if row["sample_type"] == "entity_document"][:4])
    return chosen, [tokenize_row(row, tokenizer, 8192) for row in chosen]


def collect(indices, corpus, runtime):
    from datasets import Dataset
    from torch.utils.data import DataLoader

    rows, features = corpus
    tokenizer, collator = runtime
    dataset = Dataset.from_list([features[index] for index in indices])
    actual = next(
        iter(
            DataLoader(
                cast(Any, dataset), batch_size=4, collate_fn=collator, num_workers=0
            )
        )
    )
    assert all(value.device.type == "cpu" for value in actual.values())
    values = {
        key: actual[key].tolist() for key in ("input_ids", "attention_mask", "labels")
    }
    results = [
        audit.row_audit(
            rows[index],
            features[index],
            {key: value[position] for key, value in values.items()},
            tokenizer,
        )
        for position, index in enumerate(indices)
    ]
    return actual, results


def test_real_tokenizer_and_collator_configuration(runtime):
    tokenizer, collator = runtime
    assert tokenizer.eos_token_id == 151645
    assert tokenizer.pad_token_id == 151643
    assert tokenizer.eos_token_id != tokenizer.pad_token_id
    assert collator.completion_only_loss is True
    assert collator.padding_free is False
    assert tokenizer.padding_side == "right"


@pytest.mark.parametrize("case", list(range(5)))
def test_five_cases_have_exact_actual_labels_and_complete_text(case, corpus, runtime):
    from train.sft.knowledge_data import BatchMaskAudit

    rows, features = corpus
    chosen = audit.selections(rows, features)[case]
    actual, results = collect(chosen["indices"], corpus, runtime)
    checker = BatchMaskAudit(features, [row["sample_type"] for row in rows])
    checker.check(actual)
    assert len(results) == 4
    assert all(not row["errors"] for row in results)
    assert all(
        row["decoded_active_input"] == row["expected_complete_input"] for row in results
    )
    assert all(
        row["source_replacement_chars"] == row["decoded_replacement_chars"]
        for row in results
    )
    assert sum(row["padding_tokens"] for row in results) > 0


def test_qa_roles_completion_eos_and_newline_are_exact(corpus, runtime):
    cases = audit.selections(*corpus)
    _, results = collect(cases[1]["indices"], corpus, runtime)
    tokenizer, _ = runtime
    assert any(
        type(row["source_row"]["metadata"]["answer_value"]) is bool
        and row["source_row"]["metadata"]["answer_format"] == "json"
        for row in results
    )
    for row in results:
        assert (
            row["supervised_spans"][0]["decoded"]
            == row["source_row"]["completion"][0]["content"] + "<|im_end|>\n"
        )
        assert [entry["supervised"] for entry in row["eos"]] == [False, False, True]
        assert all(not header["any_header_supervised"] for header in row["role_starts"])
        assert row["prompt_length"] > 0
        assert all(label == -100 for label in row["labels"][: row["prompt_length"]])
        assert row["labels"][row["eos"][-1]["position"]] == tokenizer.eos_token_id


def test_documents_full_text_eos_no_chat_and_causal_first_token(corpus, runtime):
    _, results = collect(audit.selections(*corpus)[2]["indices"], corpus, runtime)
    for row in results:
        assert row["prompt_length"] == 0 and row["role_starts"] == []
        assert (
            row["supervised_spans"][0]["decoded"]
            == row["source_row"]["text"] + "<|im_end|>"
        )
        assert row["stored_supervised_tokens"] == row["active_length"]
        assert row["causal_supervised_tokens"] == row["active_length"] - 1
        assert row["first_token_label"] == row["input_ids"][0]
        assert row["first_token_is_causal_target"] is False
        assert row["eos"][-1]["supervised"] is True


def test_mixed_first_example_type_does_not_change_any_mask(corpus, runtime):
    cases = audit.selections(*corpus)
    _, qa_first = collect(cases[3]["indices"], corpus, runtime)
    _, doc_first = collect(cases[4]["indices"], corpus, runtime)
    assert qa_first[0]["sample_type"] == "qa"
    assert doc_first[0]["sample_type"] == "entity_document"
    by_id = {row["id"]: row for row in qa_first}
    for row in doc_first:
        assert row["labels"] == by_id[row["id"]]["labels"]
        assert row["input_ids"] == by_id[row["id"]]["input_ids"]
        assert row["attention_mask"] == by_id[row["id"]]["attention_mask"]


@pytest.mark.parametrize(
    "corruption", ["prompt", "padding", "eos", "attention", "input"]
)
def test_audit_detects_actual_batch_corruption(corruption, corpus, runtime):
    rows, features = corpus
    tokenizer, _ = runtime
    indices = audit.selections(*corpus)[3]["indices"]
    actual, results = collect(indices, corpus, runtime)
    target_position = next(
        index for index, row in enumerate(results) if row["sample_type"] == "qa"
    )
    index = indices[target_position]
    altered: dict[str, Any] = {
        key: actual[key][target_position].tolist()
        for key in ("input_ids", "labels", "attention_mask")
    }
    length = len(features[index]["input_ids"])
    if corruption == "prompt":
        altered["labels"][0] = altered["input_ids"][0]
    elif corruption == "padding":
        altered["labels"][length] = tokenizer.pad_token_id
    elif corruption == "eos":
        eos = [
            position
            for position, token in enumerate(altered["input_ids"][:length])
            if token == tokenizer.eos_token_id
        ][-1]
        altered["labels"][eos] = -100
    elif corruption == "attention":
        altered["attention_mask"][length] = 1
    else:
        altered["input_ids"][0] = tokenizer.pad_token_id
    result = audit.row_audit(rows[index], features[index], altered, tokenizer)
    assert result["errors"]


def test_full_artifact_keeps_arrays_sources_spans_and_each_token(
    tmp_path, corpus, runtime
):
    tokenizer, _ = runtime
    indices = audit.selections(*corpus)[3]["indices"]
    actual, results = collect(indices, corpus, runtime)
    batch = {
        "name": "mock_named_but_real_CPU_collator",
        "shape": list(actual["input_ids"].shape),
        "rows": results,
    }
    audit.print_batch(tmp_path, batch, tokenizer)
    saved = json.loads((tmp_path / f"{batch['name']}.json").read_text())
    assert saved["rows"][0]["source_row"] == corpus[0][indices[0]]
    assert saved["rows"][0]["labels"] == results[0]["labels"]
    table = (tmp_path / f"{batch['name']}.tokens.tsv").read_text().splitlines()
    assert len(table) == 1 + actual["input_ids"].numel()
    text = (tmp_path / f"{batch['name']}.md").read_text()
    assert all(row["decoded_active_input"] in text for row in results)


def test_reject_full_v1_before_loading_tokenizer(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("不得加载full_v1 tokenizer或collator")

    monkeypatch.setattr(audit, "cpu_runtime", forbidden)
    with pytest.raises(ValueError, match="full_v1"):
        audit.audit(Path("not-read/full_v1"), tmp_path)


def test_ranges_preserve_every_supervised_position():
    positions = [1, 2, 6, 8, 9]
    spans = audit.ranges(positions)
    assert spans == [(1, 3), (6, 7), (8, 10)]
    assert [
        position for start, end in spans for position in range(start, end)
    ] == positions
