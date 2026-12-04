import argparse
import json
import shutil
from types import SimpleNamespace
from typing import Any

import pytest

from train.sft.knowledge import full_round1_eval as evaluation
from train.sft.knowledge.full_round1_data import ROOT, sha256


@pytest.fixture
def frozen(tmp_path):
    data_dir = tmp_path / "input"
    scoring = data_dir / "scoring/knowledge_exam.py"
    scoring.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "eval/knowledge_exam.py", scoring)
    (data_dir / "freeze_manifest.json").write_text(
        json.dumps(
            {"files": {"scoring/knowledge_exam.py": {"sha256": sha256(scoring)}}}
        )
    )
    return data_dir, evaluation.frozen_grader(data_dir)


def item(answer, choices=None) -> dict[str, Any]:
    row = {
        "id": "q",
        "category": "cards",
        "character": "silent",
        "question_type": "rule",
        "question": "独立问题",
        "answer": answer,
    }
    if choices:
        row["choices"] = choices
    return row


@pytest.mark.parametrize(
    ("content", "answer", "correct"),
    [
        ('{"答案":"false"}', False, True),
        ("false", False, True),
        ("答案：不成立。", False, True),
        ("成立", True, True),
        ('{"答案":0}', False, False),
        ('{"答案":1}', True, False),
        ("false or true", False, False),
        ('{"答案":[40,42,44,46]}', [40, 42, 44, 46], True),
        ("[40,42,44,46]", [40, 42, 44, 46], True),
        ('{"答案":"[40,42,44,46]"}', [40, 42, 44, 46], True),
        ("40、42、44、46", [40, 42, 44, 46], True),
        ("先列出[1,2]，另一种是[3,4]", [3, 4], False),
        ("答案：[1,2]\n最终答案：[3,4]", [3, 4], False),
        ("[1,true]", [1, 1], False),
        ("[2,1]", [1, 2], False),
        ("Abrasive", "Abrasive", True),
        ('```json\n{"答案":false}\n```', False, True),
        ('{"答案":false,"理由":"abc"}', False, False),
        ('{"答案":false,"答案":true}', True, False),
        ('{"答案":[NaN]}', [1], False),
    ],
)
def test_typed_loose(frozen, content, answer, correct):
    _, grader = frozen
    assert evaluation.loose_answer(grader, content, item(answer))["correct"] is correct


def test_bool_and_list_extraction_never_select_by_gold(frozen):
    _, grader = frozen
    for answer in (True, False):
        result = evaluation.loose_answer(
            grader, "答案：true\n最终答案：false", item(answer)
        )
        assert result["correct"] is False
        assert result["parsed_answer"] is None
    results = [
        evaluation.loose_answer(grader, "先[1,2]，又[3,4]", item(answer))
        for answer in ([1, 2], [3, 4])
    ]
    assert [r["parsed_answer"] for r in results] == [None, None]


@pytest.mark.parametrize(
    ("answer", "content", "choices"),
    [
        (6, '{"答案":"6"}', None),
        (6, "最终答案：6点", None),
        ("B", "最终答案：B", {"A": "甲", "B": "乙"}),
        ("B", "乙", {"A": "甲", "B": "乙"}),
    ],
)
def test_number_choice_loose_exactly_preserves_frozen_grader(
    frozen, answer, content, choices
):
    _, grader = frozen
    question = item(answer, choices)
    assert evaluation.loose_answer(
        grader, content, question
    ) == grader.grade_answer_loose(
        content, answer, choices, question=question["question"]
    )


def test_frozen_loader_imports_independent_module_and_checks_sha(frozen):
    data_dir, grader = frozen
    assert grader.__name__.startswith("_sts2_full_r1_frozen_knowledge_exam_")
    assert grader.__name__ != "eval.knowledge_exam"
    path = data_dir / "scoring/knowledge_exam.py"
    path.write_text(path.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="SHA"):
        evaluation.frozen_grader(data_dir)


def prepare_exam(data_dir, rows):
    path = data_dir / "tiny.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return path


def test_score_reports_types_overlap_missing_and_preserves_raw(frozen, tmp_path):
    data_dir, grader = frozen
    first, second = item(False), item("B", {"A": "甲", "B": "乙"})
    second.update(id="choice", question_type="reverse")
    source = prepare_exam(data_dir, [first, second])
    raw = tmp_path / "raw.jsonl"
    raw.write_text(
        json.dumps(
            {
                "id": first["id"],
                "messages": grader.build_messages(first),
                "content": '{"答案":"false"}',
                "finish_reason": "stop",
            }
        )
        + "\n"
    )
    before = raw.read_bytes()
    summary = evaluation.score_predictions(
        data_dir, source, raw, tmp_path / "summary.json"
    )
    assert summary["strict"]["correct"] == 0
    assert summary["loose"]["correct"] == 1
    assert summary["observed"] == 1 and summary["expected"] == 2
    assert summary["complete"] is False
    assert raw.read_bytes() == before
    assert summary["by_question_type"][0]["question_type"] == "rule"
    assert "重叠" in summary["report_dimension_note"]


def test_truncated_strict_fails_but_unique_loose_can_pass(frozen, tmp_path):
    data_dir, grader = frozen
    question = item(False)
    source = prepare_exam(data_dir, [question])
    raw = tmp_path / "raw.jsonl"
    raw.write_text(
        json.dumps(
            {
                "id": "q",
                "messages": grader.build_messages(question),
                "content": '{"答案":false}',
                "finish_reason": "length",
            }
        )
        + "\n"
    )
    summary = evaluation.score_predictions(
        data_dir, source, raw, tmp_path / "summary.json"
    )
    assert summary["strict"]["correct"] == 0
    assert summary["loose"]["correct"] == 1
    assert summary["truncated"] == 1


def test_inputs_do_not_expose_metadata_or_gold(frozen):
    _, grader = frozen
    question = item(987654321)
    question["metadata"] = {"secret": "DO_NOT_RENDER"}
    text = json.dumps(grader.build_messages(question), ensure_ascii=False)
    assert "987654321" not in text
    assert "DO_NOT_RENDER" not in text


def test_gpu3_disallowed_and_exact_container_mounts():
    args = argparse.Namespace(
        gpu=2,
        data_dir=ROOT / "outputs/input",
        base_model=ROOT / "models/base",
        output=ROOT / "outputs/eval",
        input="mid",
        checkpoint=ROOT / "outputs/checkpoint-500",
        jobs_file=None,
        max_model_len=8192,
        enforce_eager=True,
        allow_unmarked_checkpoint=False,
        limit=None,
    )
    command = evaluation.docker_command(args)
    assert command[command.index("--gpus") + 1] == "device=2"
    assert command[command.index("--entrypoint") + 1] == "python3"
    assert ["--network", "none"] == command[
        command.index("--network") : command.index("--network") + 2
    ]
    assert f"{ROOT}/models:{ROOT}/models:ro" in command
    assert f"{ROOT}/outputs:{ROOT}/outputs:rw" in command
    assert "train.sft.knowledge.full_round1_eval" in command
    args.gpu = 3
    with pytest.raises(ValueError):
        evaluation.docker_command(args)


def test_adapter_jobs_require_ready_and_full_separate(tmp_path):
    checkpoint = tmp_path / "adapter"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text('{"r":64}')
    args = argparse.Namespace(
        checkpoint=checkpoint,
        jobs_file=None,
        output=tmp_path / "out",
        allow_unmarked_checkpoint=False,
    )
    with pytest.raises(ValueError, match="snapshot-ready"):
        evaluation.jobs(args)
    (checkpoint / "snapshot-ready.json").write_text(
        '{"global_step":500,"kind":"adapter"}'
    )
    assert evaluation.jobs(args)[0]["kind"] == "adapter"
    manifest = tmp_path / "jobs.json"
    manifest.write_text(
        json.dumps(
            [
                {"name": "a", "checkpoint": str(checkpoint)},
                {"name": "baseline", "checkpoint": None},
            ]
        )
    )
    args.jobs_file = manifest
    assert len(evaluation.jobs(args)) == 2
    full = tmp_path / "full"
    full.mkdir()
    (full / "snapshot-ready.json").write_text('{"kind":"full"}')
    manifest.write_text(
        json.dumps(
            [{"name": "a", "checkpoint": str(full)}, {"name": "b", "checkpoint": None}]
        )
    )
    with pytest.raises(ValueError, match="独立worker"):
        evaluation.jobs(args)


def test_final_phase_rejects_unmerged_accepts_merged_without_native_marker(tmp_path):
    checkpoint = tmp_path / "adapter"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text('{"r":64}')
    args = argparse.Namespace(
        phase="full-eval",
        checkpoint=checkpoint,
        jobs_file=None,
        output=tmp_path / "out",
        allow_unmarked_checkpoint=False,
    )
    with pytest.raises(ValueError, match="禁止unmerged"):
        evaluation.jobs(args)
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_text('{"dtype":"bfloat16"}')
    (merged / "model.safetensors").touch()
    args.checkpoint = merged
    assert evaluation.jobs(args)[0]["kind"] == "full"


def test_cpu_score_cannot_overwrite_raw_or_frozen_input(frozen, tmp_path):
    data_dir, _ = frozen
    source = prepare_exam(data_dir, [item(False)])
    raw = tmp_path / "raw.jsonl"
    raw.write_text("")
    for target in (raw, source, data_dir / "summary.json"):
        with pytest.raises(ValueError, match="禁止覆盖"):
            evaluation.score_predictions(data_dir, source, raw, target)


def test_idle_guard_rejects_busy_card_without_launch(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="123, 5000\n")

    monkeypatch.setattr(evaluation.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="禁止并占"):
        evaluation.require_idle_gpu(2)
    assert len(calls) == 1 and calls[0][0] == "nvidia-smi"


def test_worker_reuses_one_engine_switches_adapters_and_batches_128(
    frozen, tmp_path, monkeypatch
):
    data_dir, _ = frozen
    questions = [
        {**item(False), "id": f"q{i}", "metadata": {"secret": "DO_NOT_RENDER"}}
        for i in range(130)
    ]
    source = prepare_exam(data_dir, questions)
    checkpoints = []
    for name in ("a", "b"):
        path = tmp_path / name
        path.mkdir()
        (path / "adapter_config.json").write_text('{"r":64}')
        (path / "snapshot-ready.json").write_text(
            '{"global_step":500,"kind":"adapter"}'
        )
        checkpoints.append(path)
    manifest = tmp_path / "jobs.json"
    manifest.write_text(
        json.dumps(
            [
                {"name": "baseline", "checkpoint": None},
                *[
                    {"name": str(i), "checkpoint": str(path)}
                    for i, path in enumerate(checkpoints)
                ],
            ]
        )
    )
    constructors, sampling, calls = [], [], []

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert "DO_NOT_RENDER" not in json.dumps(messages)
            assert kwargs == {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_dict": False,
            }
            # Transformers 5的缺省返回BatchEncoding；显式关闭才给token ID列表。
            return (
                [10, 11, 12]
                if kwargs.get("return_dict") is False
                else {"input_ids": [10, 11, 12]}
            )

    class FakeEngine:
        def __init__(self, **kwargs):
            constructors.append(kwargs)

        def get_tokenizer(self):
            return FakeTokenizer()

        def generate(self, prompts, params, *, lora_request, use_tqdm):
            calls.append((len(prompts), lora_request))
            assert all(set(prompt) == {"prompt_token_ids"} for prompt in prompts)
            assert all(
                isinstance(prompt["prompt_token_ids"], list)
                and all(type(token) is int for token in prompt["prompt_token_ids"])
                for prompt in prompts
            )
            return [
                SimpleNamespace(
                    prompt_token_ids=prompt["prompt_token_ids"],
                    outputs=[
                        SimpleNamespace(
                            text='{"答案":false}',
                            token_ids=[1, 2],
                            finish_reason="stop",
                            stop_reason=None,
                        )
                    ],
                )
                for prompt in prompts
            ]

    def fake_params(**kwargs):
        sampling.append(kwargs)
        return kwargs

    modules = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(
                device_count=lambda: 1,
                max_memory_allocated=lambda: 0,
                max_memory_reserved=lambda: 0,
            )
        ),
        "vllm": SimpleNamespace(LLM=FakeEngine, SamplingParams=fake_params),
        "vllm.lora.request": SimpleNamespace(
            LoRARequest=lambda name, identifier, path: (name, identifier, path)
        ),
    }
    monkeypatch.setattr(evaluation, "import_module", modules.__getitem__)
    monkeypatch.setenv("STS2_FULL_R1_CONTAINER", "1")
    args = argparse.Namespace(
        input=str(source),
        data_dir=data_dir,
        limit=None,
        jobs_file=manifest,
        checkpoint=None,
        output=tmp_path / "output",
        allow_unmarked_checkpoint=False,
        base_model=tmp_path / "base",
        max_model_len=8192,
        enforce_eager=True,
        gpu=2,
        phase="smoke",
        source_adapter=None,
    )
    evaluation.worker(args)
    assert len(constructors) == 1
    assert constructors[0]["generation_config"] == "vllm"
    assert constructors[0]["dtype"] == "bfloat16"
    assert constructors[0]["safetensors_load_strategy"] == "eager"
    assert constructors[0]["enable_lora"] is True
    assert constructors[0]["max_lora_rank"] == 64
    assert sampling[0]["temperature"] == 0
    assert sampling[0]["max_tokens"] == 1024
    assert sampling[0]["repetition_penalty"] == 1
    assert constructors[0]["max_num_seqs"] == 128
    assert [n for n, _ in calls] == [130, 130, 130]
    assert calls[0][1] is None
    assert calls[1][1][1] == 2 and calls[2][1][1] == 3
    for name in ("baseline", "0", "1"):
        report = json.loads((args.output / name / "summary.json").read_text())
        assert report["strict"]["correct"] == 130
        assert report["phase"] == "smoke"
        assert (args.output / name / "DONE.json").is_file()
