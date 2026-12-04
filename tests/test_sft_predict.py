"""知识离线评测单测：替身生成器和 CPU 张量替身，禁止 GPU／联网。"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from eval import knowledge_exam as exam
from train.sft.knowledge import predict


def question(identifier="q1", **extra):
    return {
        "id": identifier,
        "category": "cards",
        "question_type": "numeric",
        "character": "ironclad",
        "question": "基础伤害？",
        "answer": 6,
        "entity_id": "STRIKE",
        **extra,
    }


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


@pytest.fixture
def data_dir(tmp_path):
    write_jsonl(
        tmp_path / "qa.jsonl",
        [
            {"metadata": {"entity_id": "STRIKE"}},
            {"metadata": {"entity_id": "STRIKE"}},
            {"entity_id": "IGNORE_ROOT_ID", "metadata": {}},
        ],
    )
    write_jsonl(tmp_path / "entities.jsonl", [{"metadata": {"entity_id": "DEFEND"}}])
    write_jsonl(tmp_path / "engine.jsonl", [{"metadata": {"category": "engine"}}])
    (tmp_path / "config_manifests.json").write_text(
        json.dumps(
            {
                "qa_only": {"files": ["qa.jsonl"]},
                "qa_entity_code": {"files": ["qa.jsonl", "entities.jsonl"]},
                "qa_entity_engine_code": {
                    "files": ["qa.jsonl", "entities.jsonl", "engine.jsonl"]
                },
            }
        )
    )
    write_jsonl(tmp_path / "exam.jsonl", [question()])
    write_jsonl(
        tmp_path / "explanation_exam.jsonl",
        [
            question(
                "explanation",
                question_type="mechanism_explanation",
                answer="A",
                choices={"A": "六点"},
            )
        ],
    )
    return tmp_path


class Generator:
    def __init__(self, completions=None):
        self.calls = []
        self.completions = completions

    def generate(self, messages, max_new_tokens):
        self.calls.append((messages, max_new_tokens))
        if self.completions is not None:
            result, self.completions = (
                self.completions[: len(messages)],
                self.completions[len(messages) :],
            )
            return result
        return [
            exam.Completion(
                '{"答案":6}',
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            )
            for _ in messages
        ]

    def resources(self):
        return {
            "load_seconds": 1,
            "peak_cuda_allocated_bytes": 100,
            "peak_cuda_reserved_bytes": 200,
        }


def test_manifest_entities_come_only_from_configured_training_metadata(data_dir):
    assert predict.load_training_entities(data_dir, "qa_only") == {"STRIKE"}
    assert predict.load_training_entities(data_dir, "qa_entity_code") == {
        "STRIKE",
        "DEFEND",
    }
    assert predict.load_training_entities(data_dir, "qa_entity_engine_code") == {
        "STRIKE",
        "DEFEND",
    }
    assert predict.load_training_entities(data_dir / "nonexistent", None) == set()
    with pytest.raises(ValueError, match="无配置"):
        predict.load_training_entities(data_dir, "bad")


@pytest.mark.parametrize(
    "files", [[], ["../outside.jsonl"], ["local/outside"], [1], ["absent.jsonl"]]
)
def test_manifest_rejects_invalid_files(data_dir, files):
    (data_dir / "config_manifests.json").write_text(
        json.dumps({"bad": {"files": files}})
    )
    with pytest.raises(ValueError):
        predict.training_files(data_dir, "bad")


def test_engine_scope_independent_of_seen_id_and_no_id_rules():
    tags = predict.entity_tags(
        question(category="engine", entity_id="ENGINE_DAMAGE"), {"STRIKE"}
    )
    assert tags == {
        "entity_id": "ENGINE_DAMAGE",
        "training_entity_seen": False,
        "content_scope": "public_engine",
    }
    assert (
        predict.entity_tags(question(entity_id=None), set())["content_scope"]
        == "rule_or_public_engine"
    )
    assert (
        predict.entity_tags(question(category="engine", entity_id=None), set())[
            "training_entity_seen"
        ]
        is None
    )


def test_batch_whitelist_shared_protocol_and_all_group_denominators():
    generator = Generator()
    questions = [
        question(answer_sources="PRIVATE SOURCE"),
        question("q2", entity_id="DEFEND", choices={"A": "选项"}),
        question("q3", category="engine", entity_id="ENGINE_DAMAGE"),
        question("q4", entity_id=None),
        question("q5", question_type="mechanism_explanation"),
    ]
    rows, summary = predict.run_prediction(
        questions, generator, trained_entities={"STRIKE"}, model="test", batch_size=2
    )
    assert [len(messages) for messages, _ in generator.calls] == [2, 2, 1]
    assert [row["messages"] for row in rows] == [
        exam.build_messages(item) for item in questions
    ]
    for messages, _ in generator.calls:
        for item in messages:
            assert set(json.loads(item[1]["content"])) <= {"question", "choices"}
            assert "PRIVATE SOURCE" not in json.dumps(item)
    assert summary["correct"] == summary["accuracy_denominator"] == 5
    assert summary["usage"]["total_tokens"] == 75
    assert summary["peak_cuda_allocated_bytes"] == 100
    assert {
        row["training_entity_seen"]: row["total"]
        for row in summary["by_training_entity_seen"]
    } == {True: 2, False: 2, None: 1}
    assert {
        row["content_scope"]: row["total"] for row in summary["by_content_scope"]
    } == {"entity": 3, "public_engine": 1, "rule_or_public_engine": 1}
    assert (
        sum(
            row["total"]
            for row in summary[
                "by_category_and_question_type_and_training_entity_seen_and_content_scope"
            ]
        )
        == 5
    )
    assert sum(row["elapsed_seconds"] for row in rows) == pytest.approx(
        summary["elapsed_seconds_sum"]
    )


def test_truncation_format_and_wrong_answer_count_in_denominator():
    completions = [
        exam.Completion('{"答案":6}', finish_reason="length"),
        exam.Completion("bad"),
        exam.Completion('{"答案":7}'),
    ]
    rows, summary = predict.run_prediction(
        [question(str(i)) for i in range(3)],
        Generator(completions),
        trained_entities=set(),
        model="test",
    )
    assert [row["error"]["type"] for row in rows] == [
        "response_error",
        "format_error",
        "wrong_answer",
    ]
    assert summary["accuracy_denominator"] == 3 and summary["correct"] == 0
    assert summary["usage"]["total_tokens"] is None


def test_cli_offline_two_exams_and_no_overwrite(data_dir, tmp_path, monkeypatch):
    generator = Generator(
        [exam.Completion('{"答案":6}'), exam.Completion('{"答案":"A"}')]
    )
    monkeypatch.setattr(predict, "TransformersGenerator", lambda *args: generator)
    output = tmp_path / "result"
    argv = [
        "--data-dir",
        str(data_dir),
        "--dataset-config",
        "qa_entity_engine_code",
        "--output",
        str(output),
        "--device",
        "cpu",
    ]
    assert predict.main(argv) == 0
    report = json.loads((output / "summary.json").read_text())
    assert set(report["exams"]) == {"exam", "explanation_exam"}
    assert all(summary["correct"] == 1 for summary in report["exams"].values())
    assert report["config"]["training_entity_ids"] == ["DEFEND", "STRIKE"]
    records = [
        json.loads(line)
        for line in (output / "exam.results.jsonl").read_text().splitlines()
    ]
    assert [record["record_type"] for record in records] == ["question", "summary"]
    with pytest.raises(SystemExit):
        predict.main(argv)


def test_cli_endpoint_does_not_load_transformers_or_log_key(
    data_dir, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        predict, "TransformersGenerator", lambda *args: pytest.fail("HTTP 不可加载模型")
    )
    seen = []

    def completion(messages, **kwargs):
        seen.append(kwargs["api_key"])
        return exam.Completion('{"答案":6}')

    monkeypatch.setattr(exam, "request_completion", completion)
    key = tmp_path / "secret"
    key.write_text("private-secret\n")
    output = tmp_path / "http"
    assert (
        predict.main(
            [
                "--input",
                str(data_dir / "exam.jsonl"),
                "--output",
                str(output),
                "--base-url",
                "http://localhost/v1",
                "--api-key-file",
                str(key),
            ]
        )
        == 0
    )
    assert seen == ["private-secret"]
    assert "private-secret" not in (output / "summary.json").read_text()
    assert "private-secret" not in (output / "exam.results.jsonl").read_text()


class Tensor:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def __getitem__(self, index):
        a, b = index
        return Tensor([row[b] for row in self.rows[a]])

    def sum(self, dim):
        assert dim == 1
        return SimpleNamespace(tolist=lambda: [sum(row) for row in self.rows])

    def tolist(self):
        return self.rows


class Batch(dict[str, Any]):
    def to(self, device):
        assert device == "cpu"
        return self


@pytest.mark.parametrize("model_do_sample", [False, True])
def test_transformers_generation_greedy_padding_eos_and_context(
    monkeypatch, model_do_sample
):
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(GenerationConfig=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    seen = {}

    class Tokenizer:
        eos_token_id = 9
        pad_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": False, "add_generation_prompt": True}
            return messages[1]["content"]

        def __call__(self, prompts, **kwargs):
            assert kwargs == {
                "padding": True,
                "return_tensors": "pt",
                "add_special_tokens": False,
            }
            return Batch(
                input_ids=Tensor([[9, 1, 2], [1, 2, 3]]),
                attention_mask=Tensor([[0, 1, 1], [1, 1, 1]]),
            )

        def decode(self, tokens, **kwargs):
            seen.setdefault("tokens", []).append(tokens)
            return '{"答案":6}'

    def generate(**kwargs):
        seen.update(kwargs)
        return Tensor([[9, 1, 2, 5, 9, 9], [1, 2, 3, 5, 6, 7]])

    generator: Any = predict.TransformersGenerator.__new__(
        predict.TransformersGenerator
    )
    generator.device = "cpu"
    generator.torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
    generator.tokenizer = Tokenizer()
    generator.model = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=30),
        generation_config=SimpleNamespace(
            eos_token_id=[9, 10],
            do_sample=model_do_sample,
            temperature=0.7,
            num_beams=4,
        ),
        generate=generate,
    )
    result = generator.generate([exam.build_messages(question())] * 2, 3)
    assert [item.finish_reason for item in result] == ["stop", "length"]
    assert seen["tokens"] == [[5, 9], [5, 6, 7]]
    assert result[0].usage == {
        "prompt_tokens": 2,
        "completion_tokens": 2,
        "total_tokens": 4,
        "padded_prompt_tokens": 3,
    }
    assert result[1].usage is not None
    assert result[1].usage["prompt_tokens"] == 3
    assert seen["use_model_defaults"] is False
    assert seen["do_sample"] is False
    assert seen["num_beams"] == 1
    assert generator.model.generation_config.do_sample is model_do_sample
    config = seen["generation_config"]
    assert (
        config.do_sample is False
        and config.num_beams == 1
        and config.max_new_tokens == 3
    )
    with pytest.raises(ValueError, match="禁止截断"):
        generator.generate([exam.build_messages(question())], 28)


def test_installed_transformers_sampling_defaults_cannot_override_greedy():
    python = predict.ROOT / "train/sft/.venv/bin/python"
    if not python.is_file():
        pytest.skip("未安装隔离训练环境；kwargs 回归仍由张量替身测试覆盖")
    script = """
from types import SimpleNamespace
from transformers import GenerationConfig
from transformers.generation import GenerationMixin, GenerationMode
model = SimpleNamespace(generation_config=GenerationConfig(
    do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
    transformers_version="4.56.2",
))
legacy, _ = GenerationMixin._prepare_generation_config(
    model, GenerationConfig(do_sample=False, num_beams=1), use_model_defaults=None,
)
assert legacy.do_sample is True, "须先复现模型默认值覆盖显式 False 的原始问题"
fixed, _ = GenerationMixin._prepare_generation_config(
    model, GenerationConfig(do_sample=False, num_beams=1),
    use_model_defaults=False, do_sample=False, num_beams=1,
)
assert fixed.do_sample is False and fixed.num_beams == 1
assert fixed.temperature == 1.0 and fixed.top_p == 1.0
assert fixed.get_generation_mode() == GenerationMode.GREEDY_SEARCH
assert model.generation_config.do_sample is True
"""
    result = subprocess.run(
        [str(python), "-c", script],
        check=False,
        cwd=predict.ROOT,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("kind", ["base", "adapter", "full"])
def test_local_only_checkpoint_loading_without_gpu(tmp_path, monkeypatch, kind):
    model, checkpoint = tmp_path / "base", tmp_path / "checkpoint"
    model.mkdir()
    checkpoint.mkdir()
    if kind == "adapter":
        (checkpoint / "adapter_config.json").write_text("{}")
    if kind != "base":
        (checkpoint / "tokenizer_config.json").write_text("{}")
    calls = []
    fake_model = SimpleNamespace(
        to=lambda device: calls.append(("device", device)), eval=lambda: None
    )

    def load_model(path, **kwargs):
        calls.append(("model", path, kwargs))
        return fake_model

    def load_tokenizer(path, **kwargs):
        calls.append(("tokenizer", path, kwargs))
        return SimpleNamespace(pad_token_id=0)

    def load_adapter(model, path, **kwargs):
        calls.append(("adapter", path, kwargs))
        return model

    monkeypatch.setattr(predict, "configure_cache", lambda: None)
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(float32="fp32", bfloat16="bf16")
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
            AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=load_adapter)),
    )
    generator = predict.TransformersGenerator(
        model, None if kind == "base" else checkpoint, "cpu"
    )
    loading = {call[0]: call for call in calls if call[0] != "device"}
    assert loading["model"][1] == (checkpoint if kind == "full" else model)
    assert loading["tokenizer"][1] == (model if kind == "base" else checkpoint)
    assert all(call[2]["local_files_only"] is True for call in loading.values())
    assert ("adapter" in loading) == (kind == "adapter")
    assert generator.resources()["peak_cuda_allocated_bytes"] is None


def test_optional_explanation_missing_is_recorded_but_explicit_missing_fails(
    data_dir, tmp_path, monkeypatch
):
    (data_dir / "explanation_exam.jsonl").unlink()
    monkeypatch.setattr(predict, "TransformersGenerator", lambda *args: Generator())
    output = tmp_path / "basic-only"
    assert (
        predict.main(
            ["--data-dir", str(data_dir), "--output", str(output), "--device", "cpu"]
        )
        == 0
    )
    report = json.loads((output / "summary.json").read_text())
    assert set(report["exams"]) == {"exam"}
    assert report["config"]["skipped_optional_exams"] == ["explanation_exam.jsonl"]
    with pytest.raises(SystemExit):
        predict.main(
            [
                "--input",
                str(data_dir / "explanation_exam.jsonl"),
                "--output",
                str(tmp_path / "missing"),
            ]
        )
