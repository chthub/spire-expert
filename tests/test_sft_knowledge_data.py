"""知识训练 schema、无截断分词、混合 loss masks 的离线回归。"""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from train.sft.knowledge_data import (
    DATASET_CONFIGS,
    BatchMaskAudit,
    load_rows,
    prepare_features,
    tokenize_row,
    validate_row,
)


class CharacterTokenizer:
    eos_token_id = ord("!")

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        text = "|".join(message["content"] for message in messages)
        return text + ("|" if add_generation_prompt else "!")

    def __call__(self, text, **kwargs):
        assert kwargs.get("truncation") is not True
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


@pytest.fixture
def qa():
    return {
        "id": "train/test/0",
        "sample_type": "qa",
        "loss_mode": "completion_only",
        "prompt": [
            {"role": "system", "content": "系统"},
            {"role": "user", "content": "问题"},
        ],
        "completion": [{"role": "assistant", "content": "答案"}],
        "metadata": {"game_version": "v0.111.0", "template_split": "train"},
    }


@pytest.fixture
def document():
    return {
        "id": "entity/test",
        "sample_type": "entity_document",
        "loss_mode": "full_text",
        "text": "正文 rust code",
        "metadata": {"game_version": "v0.111.0", "private_audit": "不进入模型"},
    }


def write_dataset(directory, qa, document, *, manifest=True):
    rows_by_file = {
        "qa.jsonl": [qa],
        "entity_documents.jsonl": [document],
        "engine_documents.jsonl": [
            {**document, "id": "engine/test", "sample_type": "engine_document"}
        ],
    }
    for filename, rows in rows_by_file.items():
        (directory / filename).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    # 故意放入不可解析的闭卷题；加载器只允许训练文件。
    (directory / "exam.jsonl").write_text("not training JSON\n")
    if manifest:
        qa_hash = hashlib.sha256(
            json.dumps(qa, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        configs = {
            name: {"files": list(files), "qa_sha256": qa_hash, "stage": "preview"}
            for name, files in DATASET_CONFIGS.items()
        }
        (directory / "config_manifests.json").write_text(json.dumps(configs))


@pytest.mark.parametrize(
    "name,count", [("qa_only", 1), ("qa_entity_code", 2), ("qa_entity_engine_code", 3)]
)
def test_load_only_selected_training_files(tmp_path, qa, document, name, count):
    write_dataset(tmp_path, qa, document)
    rows, report = load_rows(tmp_path, name)
    assert len(rows) == count
    assert report["evaluation_files_loaded"] is False
    assert len(report["sources"]) == count
    assert (
        report["sources"][0]["sha256"]
        == hashlib.sha256((tmp_path / "qa.jsonl").read_bytes()).hexdigest()
    )
    assert report["sources"][0]["sha256"] != report["source_manifest"]["qa_sha256"]


def test_canonical_hash_ignores_json_key_order_and_newlines(tmp_path, qa, document):
    write_dataset(tmp_path, qa, document)
    (tmp_path / "qa.jsonl").write_text(json.dumps(qa, sort_keys=True) + "\n\n")
    assert len(load_rows(tmp_path, "qa_only")[0]) == 1
    qa["completion"][0]["content"] = "被改写的答案"
    (tmp_path / "qa.jsonl").write_text(json.dumps(qa) + "\n")
    with pytest.raises(ValueError, match="canonical SHA256"):
        load_rows(tmp_path, "qa_only")


def test_manifest_cannot_add_exam(tmp_path, qa, document):
    write_dataset(tmp_path, qa, document)
    path = tmp_path / "config_manifests.json"
    manifests = json.loads(path.read_text())
    manifests["qa_only"]["files"].append("exam.jsonl")
    path.write_text(json.dumps(manifests))
    with pytest.raises(ValueError, match="禁止引入评测题"):
        load_rows(tmp_path, "qa_only")


@pytest.mark.parametrize(
    "field,value", [("sample_type", "exam"), ("loss_mode", "full_text"), ("id", "")]
)
def test_reject_invalid_qa(qa, field, value):
    qa[field] = value
    with pytest.raises(ValueError):
        validate_row(qa)


def test_reject_held_out_question(qa):
    qa["metadata"]["template_split"] = "exam"
    with pytest.raises(ValueError, match="留出"):
        validate_row(qa)


def test_qa_and_doc_masks_differ_without_metadata(qa, document):
    tokenizer = CharacterTokenizer()
    q = tokenize_row(qa, tokenizer, 1000)
    d = tokenize_row(document, tokenizer, 1000)
    assert q["completion_mask"] == [0] * len("系统|问题|") + [1] * len("答案!")
    assert tokenizer.decode(d["input_ids"]) == document["text"] + "!"
    assert d["completion_mask"] == [1] * len(d["input_ids"])
    assert set(q) == set(d) == {"input_ids", "completion_mask"}


@pytest.mark.parametrize("kind", ["qa", "document"])
def test_refuses_truncation_and_accepts_exact_limit(qa, document, kind):
    row = qa if kind == "qa" else document
    feature = tokenize_row(row, CharacterTokenizer(), 1000)
    length = len(feature["input_ids"])
    assert tokenize_row(row, CharacterTokenizer(), length) == feature
    with pytest.raises(ValueError, match="禁止截断"):
        tokenize_row(row, CharacterTokenizer(), length - 1)


def test_prepare_token_report_includes_eos_and_causal_shift(tmp_path, qa, document):
    write_dataset(tmp_path, qa, document)
    features, report, kinds = prepare_features(
        tmp_path, "qa_entity_engine_code", CharacterTokenizer(), 1000
    )
    assert kinds == ["qa", "entity_document", "engine_document"]
    assert report["rows"] == 3
    assert report["truncated_rows"] == 0
    assert report["tokens"]["input_tokens"] == sum(
        len(f["input_ids"]) for f in features
    )
    assert (
        report["tokens"]["supervised_tokens"] - report["tokens"]["causal_loss_tokens"]
        == 2
    )


def test_duplicate_ids_rejected(tmp_path, qa, document):
    write_dataset(tmp_path, qa, document, manifest=False)
    path = tmp_path / "qa.jsonl"
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="重复样本 id"):
        load_rows(tmp_path, "qa_only")


class FakeTensor:
    def __init__(self, rows):
        self.rows = rows

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.rows


def batch_from(features):
    width = max(len(f["input_ids"]) for f in features)
    batch = {key: [] for key in ("input_ids", "labels", "attention_mask")}
    for feature in features:
        ids, mask = feature["input_ids"], feature["completion_mask"]
        padding = width - len(ids)
        batch["input_ids"].append(ids + [0] * padding)
        batch["attention_mask"].append([1] * len(ids) + [0] * padding)
        batch["labels"].append(
            [i if k else -100 for i, k in zip(ids, mask, strict=True)]
            + [-100] * padding
        )
    return {key: FakeTensor(value) for key, value in batch.items()}


def test_real_batch_matching_checks_each_token_and_padding(qa, document):
    features = [tokenize_row(row, CharacterTokenizer(), 1000) for row in (qa, document)]
    audit = BatchMaskAudit(features, ["qa", "entity_document"])
    batch = batch_from(features)
    audit.check(batch)
    assert audit.report()["rows_checked"] == 2
    assert audit.report()["padding_tokens_masked"] > 0
    corrupted = copy.deepcopy(batch)
    corrupted["labels"].rows[0][0] = features[0]["input_ids"][0]
    with pytest.raises(ValueError, match="逐项 loss mask"):
        audit.check(corrupted)
    corrupted = copy.deepcopy(batch)
    corrupted["labels"].rows[0][-1] = 0
    with pytest.raises(ValueError, match="逐项 loss mask"):
        audit.check(corrupted)
    corrupted = copy.deepcopy(batch)
    corrupted["input_ids"].rows[1][0] = 999
    with pytest.raises(ValueError, match="不对应"):
        audit.check(corrupted)


def test_same_tokens_with_conflicting_mask_rejected():
    with pytest.raises(ValueError, match="冲突"):
        BatchMaskAudit(
            [
                {"input_ids": [1, 2], "completion_mask": mask}
                for mask in ([0, 1], [1, 1])
            ],
            ["qa", "qa"],
        )


def test_frozen_preview_schema_and_canonical_hash_when_available():
    path = Path("outputs/sft/knowledge-preview-validation/input")
    if not path.exists():
        pytest.skip("冻结验收样例未安装")
    rows, report = load_rows(path, "qa_entity_engine_code")
    assert len(rows) == 231
    assert report["sample_types"] == {
        "qa": 198,
        "entity_document": 20,
        "engine_document": 13,
    }
